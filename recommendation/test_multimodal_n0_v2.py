"""Small synthetic tests only; no original dataset fitting, CUDA, or full experiment."""
from __future__ import annotations

import copy
import json
import tempfile
import tarfile
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse
from threadpoolctl import threadpool_limits

from multimodal_n0_data_v2 import (CF_NAMES, cf_rows, dev_users, diagnose, digest,
                               prediction_record, validate_sample)
from multimodal_n0_model import (N0, batch_tensors, fit_scaler, seed_all,
                                top20, user_record, weighted_loss)


class N0Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(13)

    def fixture(self):
        n, items = 4, 64
        x = sparse.csr_matrix((np.ones(8, np.float32),
            (np.repeat(np.arange(n), 2), [0, 1, 2, 3, 4, 5, 6, 7])), shape=(n, items))
        samples = {'offsets': np.arange(0, 5 * 24, 24), 'items': np.tile(np.arange(20, 44), n).astype(np.int32),
                   'features': self.rng.normal(size=(n * 24, 13)).astype(np.float32),
                   'labels': np.tile(np.r_[True, np.zeros(23, bool)], n), 'weights': np.ones(n * 24, np.float32)}
        text = self.rng.normal(size=(items, 12)).astype(np.float32); text[-1] = 0
        return x, samples, text

    def test_dev_rule_stable_and_disjoint(self):
        a, b = dev_users(36043, 3604, 'multimodal_attention_v2_dev|')
        c, d = dev_users(36043, 3604, 'multimodal_attention_v2_dev|')
        np.testing.assert_array_equal(a, c); np.testing.assert_array_equal(b, d)
        self.assertEqual((len(a), len(b), len(np.intersect1d(a, b))), (32439, 3604, 0))
        self.assertEqual(len(np.union1d(a, b)), 36043)

    def test_user_batch_loss_is_unbiased_for_unequal_sizes(self):
        logits = torch.tensor([.2, -.5, 1., -.7, 1.5], requires_grad=True)
        labels = torch.tensor([1., 0., 0., 0., 1.]); weights = torch.tensor([1., 3., 2., 4., 1.])
        direct = (torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='none') * weights).sum() / weights.sum()
        a, _ = weighted_loss(logits[:2], labels[:2], weights[:2], 2, 1, float(weights.sum()))
        b, _ = weighted_loss(logits[2:], labels[2:], weights[2:], 2, 1, float(weights.sum()))
        torch.testing.assert_close((a + b) / 2, direct)
        gd = torch.autograd.grad(direct, logits, retain_graph=True)[0]
        gb = torch.autograd.grad((a + b) / 2, logits)[0]
        torch.testing.assert_close(gb, gd)

    def test_scaler_and_gradient_exclude_dev_targets(self):
        from run_multimodal_n0_v2 import optimizer_for, train_epoch
        x, samples, text = self.fixture(); train = np.array([0, 1])
        changed = {k: v.copy() for k, v in samples.items()}
        start = samples['offsets'][2]
        changed['labels'][start:] = ~changed['labels'][start:]
        changed['features'][start:] = 9999
        changed['weights'][start:] = 9
        self.assertEqual(fit_scaler(samples, train), fit_scaler(changed, train))
        config = {'model': {'dimension': 8, 'dropout': 0.}, 'training': {'seed': 9, 'learning_rate': .001,
            'weight_decay': .0001, 'user_batch_size': 1, 'gradient_clip': 1., 'cf_standardized_clip': 10.}}
        states = []
        for data in [samples, changed]:
            seed_all(9); scaler = fit_scaler(data, train)
            model = N0(text, config['model'], scaler['output_bias'])
            record = train_epoch(model, optimizer_for(model, config), data, x, train, scaler, config,
                                 torch.device('cpu'), 1, lambda *a, **k: None, 'test')
            self.assertTrue(np.isfinite(record['loss']))
            self.assertIsNone(model.text.grad)
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        for key in states[0]:
            torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)

    def test_unordered_history_padding_missing_and_checkpoint(self):
        x, samples, text = self.fixture(); users = np.array([0, 1])
        scaler = fit_scaler(samples, users)
        seed_all(7); model = N0(text, {'dimension': 8, 'dropout': 0.})
        tensors, _ = batch_tensors(x, users, [user_record(samples, u) for u in users], scaler, 'cpu', 10.)
        model.eval(); first = model(*tensors)
        permuted = list(tensors); permuted[0] = tensors[0].flip(1); permuted[1] = tensors[1].flip(1)
        torch.testing.assert_close(first, model(*permuted), rtol=1e-5, atol=1e-6)
        padded = list(tensors)
        padded[0] = torch.cat([tensors[0], torch.full((2, 2), 63, dtype=torch.long)], dim=1)
        padded[1] = torch.cat([tensors[1], torch.zeros((2, 2))], dim=1)
        torch.testing.assert_close(first, model(*padded), rtol=1e-5, atol=1e-6)
        missing = model.items(torch.tensor([63])); self.assertTrue(torch.isfinite(missing).all())
        self.assertNotIn('text', model.state_dict())
        with tempfile.TemporaryDirectory(prefix='multimodal_n0_test_') as tmp:
            self.assertTrue(Path(tmp).resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()))
            p = Path(tmp) / 'small.pt'; torch.save(model.state_dict(), p)
            other = N0(text, {'dimension': 8, 'dropout': 0.})
            other.load_state_dict(torch.load(p, weights_only=True)); other.eval()
            torch.testing.assert_close(first, other(*tensors), rtol=0, atol=0)
        bad = list(tensors); bad[-1] = torch.zeros((len(first), 42))
        with self.assertRaises(ValueError): model(*bad)
        bad = list(tensors); bad[1] = torch.zeros_like(tensors[1])
        with self.assertRaises(ValueError): model(*bad)

    def test_official_metric_full_truth_and_ties(self):
        from benchmark_protocol import metrics
        x = sparse.csr_matrix((np.ones(2, np.float32), ([0, 1], [63, 63])), shape=(2, 64))
        y = sparse.csr_matrix((np.ones(26, np.float32), (np.r_[0, np.ones(25, int)], np.r_[0, np.arange(25)])), shape=(2, 64))
        top = np.stack([np.arange(20), np.arange(20, 40)]).astype(np.int32)
        arrays, measured = prediction_record(top, np.zeros_like(top, dtype=np.float32), np.arange(2), x, y,
                                             np.array([20, 20]), np.array([1, 5]))
        reference, hits = metrics(top, y, x)
        self.assertEqual(measured['official_denominator'], 21)
        self.assertEqual(measured['official_recall20'], 6 / 21)
        self.assertEqual(measured['official_recall20'], reference['official_recall20'])
        np.testing.assert_array_equal(arrays['hits'], hits)
        ids = np.arange(40)[::-1]; chosen, _ = top20(ids, np.zeros(40))
        np.testing.assert_array_equal(chosen, np.arange(20))
        with self.assertRaises(ValueError): top20(np.zeros(20, int), np.zeros(20))

    def test_source_diagnostics_exclusive_and_capped_oracle(self):
        d = diagnose(np.array([30, 30]), np.array([0, 25]), np.array([1, 25]),
                     np.array([[0, 0, 0], [10, 15, 5]]), np.array([[0, 0, 0], [5, 10, 0]]),
                     np.array([[0, 0, 0], [10, 25, 25]]), np.arange(2))
        self.assertEqual(d['oracle_recall20'], 20 / 21)
        self.assertEqual(d['zero_hit_users'], 1)
        self.assertEqual(d['source_exclusive_hits'], [5, 10, 0])

    def test_sample_corruption_and_positive_coverage(self):
        pool = np.arange(30, dtype=np.int32)
        labels = pool == 0
        features = np.zeros((30, 42), np.float32)
        c = {'first_user': np.int32(0), 'offsets': np.array([0, 30]), 'items': pool,
             'labels': labels, 'weights': np.ones(30, np.float32), 'negative_pool_counts': np.array([29])}
        f = {'features': features, 'labels': labels.copy(), 'weights': np.ones(30, np.float32)}
        cm = {'sha256': 'sample-hash', 'base_features_sha256': digest(features[:, :22])}
        fm = {'parent_sample_sha256': 'sample-hash', 'baseline_features_sha256': cm['base_features_sha256'], 'features_sha256': digest(features)}
        y = sparse.csr_matrix(([1.], ([0], [0])), shape=(1, 64))
        args = (f, cm, fm, [pool], [features[:, :13]], y, 0, {'rtol': 1e-4, 'atol': 1e-5})
        validate_sample(c, *args)
        changed = copy.deepcopy(c); changed['weights'][1] = 2
        with self.assertRaises(ValueError): validate_sample(changed, *args)
        changed = copy.deepcopy(c); changed['items'][0] = 63
        with self.assertRaises(ValueError): validate_sample(changed, *args)
        changed = copy.deepcopy(c); changed['labels'][0] = False
        with self.assertRaises(ValueError): validate_sample(changed, *args)

    def test_tiny_candidate_arithmetic_matches_legacy(self):
        # 4 users / 256 synthetic items: verifies actual legacy score and tie paths.
        from run_itemset_reranker import feature_batches
        from multimodal_n0_data_v2 import candidate_batches
        histories = [np.arange(u * 3, u * 3 + 16) for u in range(4)]
        x = sparse.csr_matrix((np.ones(64, np.float32),
            (np.repeat(np.arange(4), 16), np.concatenate(histories))), shape=(4, 256))
        a = self.rng.random((256, 256), dtype=np.float32); np.fill_diagonal(a, 0)
        graph = sparse.csr_matrix(a / a.sum(1, keepdims=True))
        settings = {'ease_lambda': 300., 'itemknn': {'name': 'test', 'neighbors': 200, 'shrinkage': 10., 'target_exponent': .3, 'user_exponent': 0.}}
        with threadpool_limits(limits=1):
            old = list(feature_batches(x, graph, settings))
            new = list(candidate_batches(Path('.'), x, settings, graph))
        self.assertEqual(len(old), len(new))
        for (lo, features, pools, _), (start, newpools, newfeatures, masks, controls) in zip(old, new):
            self.assertEqual(lo, start); self.assertIsNone(controls)
            for a, b, f, g, mask in zip(pools, newpools, features, newfeatures, masks):
                np.testing.assert_array_equal(a, b); np.testing.assert_array_equal(f[:, :13], g)
                self.assertTrue(np.all(mask > 0)); self.assertEqual(len(CF_NAMES), 13)

    def test_tiny_training_refit_metric_verification_and_export(self):
        # End-to-end orchestration on 4 synthetic users; never opens project data.
        import pandas as pd
        import run_multimodal_n0_v2 as runner
        from multimodal_n0_data_v2 import save, sha
        x, samples, text = self.fixture()
        n, ni = x.shape
        with tempfile.TemporaryDirectory(prefix='multimodal_n0_integration_') as tmp:
            self.assertTrue(Path(tmp).resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()))
            root = Path(tmp) / 'TP'; root.mkdir()
            original_root = runner.ROOT
            config = copy.deepcopy(runner.read(original_root / 'configs/multimodal_n0_20261125_v2.json'))
            config.update(shape=[n, ni], dev_count=2)
            config['model'] = {'dimension': 8, 'dropout': 0.}
            config['training'].update(max_epochs=2, patience=2, user_batch_size=2, eval_user_batch_size=2)
            records = []
            for user in range(n):
                # Low ratings on every target must still give interaction labels 1.
                records.extend([(user, user * 2, 5), (user, user * 2 + 1, 4), (user, 20, 1), (user, 21, 2)])
            df = pd.DataFrame(records, columns=['user_id', 'item_id', 'rating'])
            raw = root / 'ssu-data-science-amazon-top-k-recommendation'; raw.mkdir()
            df.to_csv(raw / 'train.csv', index=False)
            rowsets = {'inner_fit': np.array([4 * u + j for u in range(n) for j in [0, 1]], np.int64),
                       'inner_val': np.array([4 * u + 2 for u in range(n)], np.int64),
                       'outer_fit': np.array([4 * u + j for u in range(n) for j in [0, 1, 2]], np.int64),
                       'outer_val': np.array([4 * u + 3 for u in range(n)], np.int64)}
            old = root / 'experiments/rating_reranker_v1_compact/seed42'; old.mkdir(parents=True)
            np.savez_compressed(old / 'split_rows.npz', **rowsets)
            save(old / 'split_manifest.json', {'archive_sha256': sha(old / 'split_rows.npz'),
                'row_hashes': {k: digest(v.astype('<i8')) for k, v in rowsets.items()},
                'row_counts': {k: len(v) for k, v in rowsets.items()}})
            embedding = root / 'experiments/metadata_embeddings'; embedding.mkdir()
            np.save(embedding / 'item_minilm.npy', text)
            save(root / 'configs/fixed_validation_v1.json', {'embeddings': {'minilm256': sha(embedding / 'item_minilm.npy')}})
            prepared = root / 'experiments/multimodal_prepared_test'
            analysis, cache = prepared / 'analysis', prepared / 'cache'
            analysis.mkdir(parents=True); cache.mkdir()
            train, dev = dev_users(n, 2, config['dev_prefix'])
            np.savez_compressed(analysis / 'users.npz', train_users=train, dev_users=dev)
            np.savez_compressed(analysis / 'split_rows.npz', **rowsets)
            matrices = {}
            for key, rows in rowsets.items():
                part = df.iloc[rows]
                matrices[key] = sparse.csr_matrix((np.ones(len(part), np.float32), (part.user_id, part.item_id)), shape=(n, ni))
                sparse.save_npz(cache / f'{key}.npz', matrices[key])
            np.savez_compressed(cache / 'samples.npz', **samples)
            np.savez_compressed(analysis / 'training_signal.npz', positive_count=np.ones(n, int))
            for name in ['split_contract.json', 'candidate_diagnostics.json']:
                save(analysis / name, {'synthetic': True})
            for stage in ['inner', 'outer']:
                folder = cache / stage; folder.mkdir()
                ids = np.tile(np.arange(20, 44) if stage == 'inner' else np.arange(21, 45), n)
                np.savez_compressed(folder / 'batch_00000.npz', first_user=np.int32(0), offsets=samples['offsets'],
                    items=ids, features=samples['features'], source=np.ones(n * 24, np.uint8))
                save(folder / 'manifest.json', {'blocks': [{'file': 'batch_00000.npz', 'first_user': 0, 'users': n,
                    'sha256': sha(folder / 'batch_00000.npz')}], 'features': CF_NAMES})
                np.savez_compressed(analysis / f'candidate_{stage}.npz', candidate_count=np.full(n, 24),
                    candidate_hits=np.ones(n, int), truth_count=np.ones(n, int))
            top = np.tile(np.arange(21, 41), (n, 1)).astype(np.int32)
            arrays, metric = prediction_record(top, np.zeros((n, 20), np.float32), np.arange(n),
                matrices['outer_fit'], matrices['outer_val'], np.full(n, 24), np.ones(n, int))
            for arm in ['hgb', 'lambdarank']:
                np.savez_compressed(analysis / f'baseline_{arm}.npz', **arrays)
            save(analysis / 'baseline_reproduction.json', {a: {'metrics': metric, 'saved_top20_equal': True} for a in ['hgb', 'lambdarank']})
            save(analysis / 'run.json', {'status': 'PASSED', 'command': 'prepare', 'split': 'seed42'})
            save(analysis / 'source_manifest.json', {'files': []})
            save(analysis / 'config_snapshot.json', config)
            runner.artifact_manifest(prepared)
            out = root / 'experiments/multimodal_training_test'
            (out / 'analysis').mkdir(parents=True)
            save(out / 'analysis/run.json', {'status': 'RUNNING', 'command': 'train', 'split': 'seed42'})
            save(out / 'analysis/config_snapshot.json', config)
            with patch.object(runner, 'ROOT', root):
                result = runner.train_n0(out, prepared, config, lambda *a, **k: None, device=torch.device('cpu'))
                verified = runner.verify_predictions(out)
                self.assertEqual(result['metrics']['hits'], verified['outer_n0.npz']['hits'])
                self.assertTrue(result['reloaded_checkpoint_sample_identical'])
                phases = runner.read(out / 'analysis/training_log.json')
                self.assertEqual(sum(p['phase'] == 'all_inner_refit' for p in phases), result['selected_epoch'])
                runner.artifact_manifest(out)
                runner.verify_artifacts(out)
                archive = runner.export_run(out)
                with tarfile.open(archive, 'r:gz') as bundle:
                    self.assertTrue(any(m.name.endswith('/outer_n0.npz') for m in bundle.getmembers()))
                    self.assertFalse(any('/checkpoints/' in m.name or '/cache/' in m.name for m in bundle.getmembers()))
                bad = out / 'analysis/results.json'
                bad.write_bytes(bad.read_bytes() + b' ')
                with self.assertRaises(ValueError): runner.verify_artifacts(out)

    def test_tiny_p0_cache_and_control_reproduction(self):
        # Real tiny CF/itemset/rating/review/HGB paths; a deterministic stub stands
        # in for LightGBM, which is installed on the lab but not this Windows env.
        import joblib
        import pandas as pd
        from sklearn.ensemble import HistGradientBoostingClassifier
        from multimodal_n0_data_v2 import candidate_batches, prepare, save, sha
        import run_multimodal_n0_v2 as runner
        class FakeBooster:
            def __init__(self, **kwargs): pass
            def predict(self, features, **kwargs): return features[:, 10].astype(np.float64)
        with tempfile.TemporaryDirectory(prefix='multimodal_p0_test_') as tmp:
            self.assertTrue(Path(tmp).resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()))
            root = Path(tmp); n, ni = 4, 256
            config = copy.deepcopy(runner.read(runner.ROOT / 'configs/multimodal_n0_20261125_v2.json'))
            config.update(shape=[n, ni], dev_count=2)
            records = [(u, item, rating) for u in range(n) for item, rating in [(u * 2, 5), (u * 2 + 1, 4), (20, 1), (21, 2)]]
            df = pd.DataFrame(records, columns=['user_id', 'item_id', 'rating'])
            raw = root / 'ssu-data-science-amazon-top-k-recommendation'; raw.mkdir()
            df.to_csv(raw / 'train.csv', index=False)
            rows = {'inner_fit': np.array([4*u+j for u in range(n) for j in [0, 1]], np.int64),
                    'inner_val': np.arange(2, n*4, 4), 'outer_fit': np.array([4*u+j for u in range(n) for j in [0, 1, 2]], np.int64),
                    'outer_val': np.arange(3, n*4, 4)}
            compact = root / 'experiments/rating_reranker_v1_compact/seed42'; (compact / 'training').mkdir(parents=True)
            review = root / 'experiments/review_relation_v1/seed42'; (review / 'training').mkdir(parents=True)
            (review / 'evaluation').mkdir(); (review / 'text_outer').mkdir()
            np.savez_compressed(compact / 'split_rows.npz', **rows)
            save(compact / 'split_manifest.json', {'archive_sha256': sha(compact / 'split_rows.npz'),
                'row_hashes': {k: digest(v.astype('<i8')) for k, v in rows.items()}, 'row_counts': {k: len(v) for k, v in rows.items()}})
            matrices = {}
            for key, indices in rows.items():
                part = df.iloc[indices]
                matrices[key] = sparse.csr_matrix((np.ones(len(part), np.float32), (part.user_id, part.item_id)), shape=(n, ni))
            settings = {'ease_lambda': 300., 'itemknn': {'name': 'test', 'neighbors': 200, 'shrinkage': 10., 'target_exponent': .3, 'user_exponent': 0.}}
            save(root / 'configs/fixed_validation_v1.json', settings)
            save(root / 'configs/rating_reranker_v1.json', {'rating_features': {'prior_count': 5., 'low_max': 2., 'high_min': 4.}})
            graph = sparse.csr_matrix(self.rng.random((ni, ni), dtype=np.float32))
            (root / 'experiments/metadata_v1').mkdir()
            sparse.save_npz(root / 'experiments/metadata_v1/graph_title_features_categories.npz', graph)
            (root / 'recommendation').mkdir()
            source = runner.ROOT / 'recommendation/review_features.py'
            (root / 'recommendation/review_features.py').write_bytes(source.read_bytes())
            profiles = review / 'text_outer'
            np.savez_compressed(profiles / 'profiles.npz', users=np.zeros((n, 4), np.float32), items=np.zeros((ni, 4), np.float32))
            (profiles / 'encoder.joblib').write_bytes(b'synthetic provenance only; never deserialized')
            fitting = df.iloc[rows['outer_fit']]
            keys = fitting.user_id.to_numpy(np.int64) * ni + fitting.item_id.to_numpy(np.int64)
            save(profiles / 'manifest.json', {'request': {'fitting_keys_sha256': digest(np.sort(keys)), 'source_sha256': sha(source)},
                'files': {p.name: sha(p) for p in [profiles / 'profiles.npz', profiles / 'encoder.joblib']}})
            from run_itemset_reranker import sample_candidates
            inner = list(candidate_batches(root, matrices['inner_fit'], settings, graph))[0]
            lo, pools, features, _, _ = inner
            selected_items, selected_features, labels, weights, lengths, negatives = [], [], [], [], [], []
            for pool, cf in zip(pools, features):
                target = pool == 20
                selected, weight = sample_candidates(target, 64, self.rng)
                selected_items.append(pool[selected]); selected_features.append(np.column_stack([cf[selected], np.zeros((len(selected), 29), np.float32)]))
                labels.append(target[selected]); weights.append(weight); lengths.append(len(selected)); negatives.append(int((~target).sum()))
            filename = 'batch_00000.npz'
            cpath, fpath = compact / 'training' / filename, review / 'training' / filename
            ff = np.concatenate(selected_features); yy, ww = np.concatenate(labels), np.concatenate(weights)
            np.savez_compressed(cpath, first_user=np.int32(0), offsets=np.r_[0, np.cumsum(lengths)], items=np.concatenate(selected_items),
                                labels=yy, weights=ww, negative_pool_counts=np.array(negatives))
            np.savez_compressed(fpath, features=ff, labels=yy, weights=ww)
            cb = {'file': filename, 'sha256': sha(cpath), 'base_features_sha256': digest(ff[:, :22])}
            fb = {'file': filename, 'sha256': sha(fpath), 'parent_sample_sha256': cb['sha256'],
                  'features_sha256': digest(ff), 'baseline_features_sha256': cb['base_features_sha256']}
            save(compact / 'training/manifest.json', {'blocks': [cb], 'sampled_rows': len(yy), 'positive_rows': int(yy.sum()), 'candidate_rows': sum(map(len, pools))})
            feature_names = CF_NAMES + [f'control_{i}' for i in range(29)]
            save(review / 'training/manifest.json', {'blocks': [fb], 'features': feature_names,
                'request': {'parent_training_manifest_sha256': sha(compact / 'training/manifest.json')}})
            outer = list(candidate_batches(root, matrices['outer_fit'], settings, graph, fitting, 'seed42'))[0]
            _, pools, _, _, ff = outer
            yy = np.concatenate([p == 21 for p in pools]); self.assertTrue(yy.any())
            with threadpool_limits(limits=1):
                hgb = HistGradientBoostingClassifier(max_iter=2, max_leaf_nodes=3, min_samples_leaf=2).fit(ff, yy)
            joblib.dump({'model': hgb, 'features': feature_names}, review / 'reviews_relations.joblib')
            offset = np.r_[0, np.cumsum([len(p) for p in pools])]
            expected = {}
            with threadpool_limits(limits=1):
                scores_by_arm = {'hgb': hgb.predict_proba(ff)[:, 1], 'lambdarank': FakeBooster().predict(ff)}
            for arm, values in scores_by_arm.items():
                expected[arm] = np.stack([top20(pool, values[offset[i]:offset[i+1]])[0] for i, pool in enumerate(pools)])
            np.savez_compressed(review / 'predictions_reviews_relations.npz', top20=expected['hgb'])
            lgbdir = root / 'experiments/lgbm_ranker_v1/seed42'; lgbdir.mkdir(parents=True)
            np.savez_compressed(lgbdir / 'predictions_lgbm_ranker.npz', top20=expected['lambdarank'])
            (lgbdir / 'lgbm_ranker.txt').write_text('synthetic stub', encoding='utf-8')
            ep = review / 'evaluation' / filename
            np.savez_compressed(ep, sizes=np.array([len(p) for p in pools]), pool_hits=np.array([(p == 21).sum() for p in pools]))
            save(review / 'evaluation/manifest.json', {'blocks': [{'file': filename, 'sha256': sha(ep)}]})
            out = root / 'experiments/multimodal_p0_test'; (out / 'analysis').mkdir(parents=True)
            with patch.dict(sys.modules, {'lightgbm': types.SimpleNamespace(Booster=FakeBooster)}), threadpool_limits(limits=1):
                summary = prepare(root, out, config, 'seed42', lambda *a, **k: None)
            self.assertEqual(summary['training_signal']['all']['positive_pairs'], 4)
            self.assertEqual(summary['training_signal']['dev']['positive_pairs'], 2)
            self.assertTrue((out / 'cache/samples.npz').is_file())
            self.assertTrue(all(v['saved_top20_equal'] for v in runner.read(out / 'analysis/baseline_reproduction.json').values()))


class ExactTieValidationTests(unittest.TestCase):
    def setUp(self):
        from multimodal_cf_validation import validate_cf
        self.validate = validate_cf
        self.comparison = {'rtol': 1e-4, 'atol': 1e-5}
        with np.load(Path(__file__).parent / 'fixtures/multimodal_cf_tie_1053.npz', allow_pickle=False) as z:
            self.old, self.new, self.items = z['old'], z['new'], z['items']
            self.user = int(z['user'])
            self.context = {'items': z['ranked'], 'scores': z['scores']}

    def check(self, context=None):
        return self.validate(self.new, self.old, self.items, self.user, self.comparison, context)

    def test_recovered_exact_tie_is_explained_without_rewriting_features(self):
        old, new = self.old.copy(), self.new.copy()
        self.assertFalse(np.allclose(new, old, **self.comparison))
        records = []
        self.validate(new, old, self.items, self.user, self.comparison, self.context, records)
        self.assertEqual((records[0]['old_rank'], records[0]['new_rank']), (17, 16))
        self.assertEqual(records[0]['interval_items'], [650, 9464])
        np.testing.assert_array_equal(new, self.new)
        np.testing.assert_array_equal(old, self.old)

    def test_one_ulp_near_tie_and_missing_evidence_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'no retrieval score evidence'):
            self.check()
        self.context['scores'][16] = np.nextafter(self.context['scores'][16], np.float32(-np.inf))
        with self.assertRaisesRegex(ValueError, 'not within an exact'):
            self.check(self.context)

    def test_raw_score_and_other_features_remain_locked(self):
        for col in [0, 1, 4, 6, 8, 9, 10, 11, 12]:
            with self.subTest(column=col):
                changed = self.new.copy(); changed[0, col] += .1
                with self.assertRaisesRegex(ValueError, 'outside EASE rank'):
                    self.validate(changed, self.old, self.items, self.user, self.comparison, self.context)

    def test_membership_and_non_tied_rank_changes_are_rejected(self):
        for value in [0., 1. / 15, 1. / 18, .123456]:
            with self.subTest(old_rank_value=value):
                self.old[0, 7] = value
                with self.assertRaises(ValueError):
                    self.check(self.context)

    def test_corrupt_new_rank_or_nonfinite_evidence_is_rejected(self):
        self.context['items'][15], self.context['items'][16] = self.context['items'][16], self.context['items'][15]
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            self.check(self.context)
        self.context['scores'][15] = np.nan
        with self.assertRaisesRegex(ValueError, 'Invalid EASE retrieval scores'):
            self.check(self.context)

    def test_failure_capture_keeps_comparison_and_evidence(self):
        from multimodal_cf_validation import save_failure
        with tempfile.TemporaryDirectory(prefix='multimodal_cf_failure_') as tmp:
            c = {'items': self.items, 'offsets': np.array([0, 1]), 'labels': np.array([False]),
                 'weights': np.array([3.], np.float32)}
            save_failure(Path(tmp), c, {'features': self.old}, [self.items], [self.new],
                {1053: self.context}, 1053, self.comparison, ValueError('controlled failure'))
            with np.load(Path(tmp) / 'failed_cf_block.npz') as z:
                np.testing.assert_array_equal(z['old_cf'], self.old)
                np.testing.assert_array_equal(z['new_cf'], self.new)
                self.assertEqual(z['outside_tolerance'].sum(), 1)
            self.assertEqual(json.loads((Path(tmp) / 'failed_cf_block.json').read_text())['affected_users'], [1053])


if __name__ == '__main__':
    unittest.main()
