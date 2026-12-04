"""Tiny synthetic cache adoption and actual N0 training; never fit project data."""
import copy
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy import sparse

import multimodal_n0_lab_data as lab
import run_multimodal_n0_v2 as runtime
from multimodal_n0_data_v2 import CF_NAMES, dev_users, digest, prediction_record, read, save, sha


class LabAdoptionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory(prefix='multimodal_lab_adoption_test_')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'TP'; self.root.mkdir()
        n, ni = 4, 256
        config = read(Path(__file__).resolve().parents[1] / 'configs/multimodal_n0_lab_20261125_v1.json')
        config.update(shape=[n, ni], dev_count=2)
        config['model'] = {'dimension': 8, 'dropout': 0.}
        config['training'].update(max_epochs=2, patience=2, user_batch_size=2, eval_user_batch_size=2)
        self.config = config
        rows = [(u, i, r) for u in range(n) for i, r in [(u * 2, 5), (u * 2 + 1, 4), (20, 1), (21, 2)]]
        df = pd.DataFrame(rows, columns=['user_id', 'item_id', 'rating'])
        raw = self.root / 'ssu-data-science-amazon-top-k-recommendation'; raw.mkdir()
        df.to_csv(raw / 'train.csv', index=False)
        rowsets = {'inner_fit': np.array([4 * u + j for u in range(n) for j in [0, 1]], np.int64),
                   'inner_val': np.array([4 * u + 2 for u in range(n)], np.int64),
                   'outer_fit': np.array([4 * u + j for u in range(n) for j in [0, 1, 2]], np.int64),
                   'outer_val': np.array([4 * u + 3 for u in range(n)], np.int64)}
        old = self.root / 'experiments/rating_reranker_v1_compact/seed42'; old.mkdir(parents=True)
        np.savez_compressed(old / 'split_rows.npz', **rowsets)
        save(old / 'split_manifest.json', {'archive_sha256': sha(old / 'split_rows.npz'),
            'row_hashes': {k: digest(v.astype('<i8')) for k, v in rowsets.items()},
            'row_counts': {k: len(v) for k, v in rowsets.items()}})
        emb = self.root / 'experiments/metadata_embeddings'; emb.mkdir()
        rng = np.random.default_rng(13)
        text = rng.normal(size=(ni, 12)).astype(np.float32); text[-1] = 0
        np.save(emb / 'item_minilm.npy', text)
        save(self.root / 'configs/fixed_validation_v1.json', {'embeddings': {'minilm256': sha(emb / 'item_minilm.npy')}})
        self.audit = self.root / 'experiments/multimodal_synthetic_audit'
        a, cache = self.audit / 'analysis', self.audit / 'cache'
        a.mkdir(parents=True); cache.mkdir()
        train, dev = dev_users(n, 2, config['dev_prefix'])
        np.savez_compressed(a / 'users.npz', train_users=train, dev_users=dev)
        np.savez_compressed(a / 'split_rows.npz', **rowsets)
        save(a / 'split_contract.json', read(old / 'split_manifest.json'))
        matrices = {}
        for key, ids in rowsets.items():
            part = df.iloc[ids]
            matrices[key] = sparse.csr_matrix((np.ones(len(part), np.float32), (part.user_id, part.item_id)), shape=(n, ni))
            sparse.save_npz(cache / f'{key}.npz', matrices[key])
        summary = {'stages': {}, 'baselines': {}}
        for stage in ['inner', 'outer']:
            folder = cache / stage; folder.mkdir()
            blocks, counts = [], np.full(n, 96, np.int32)
            if stage == 'inner': counts[0] += 1  # Current pool gained an unsampled negative.
            for lo in [0, 2]:
                pools = [np.arange(20 if stage == 'inner' else 21, (20 if stage == 'inner' else 21) + counts[u]) for u in range(lo, lo + 2)]
                ids = np.concatenate(pools).astype(np.int32)
                path = folder / f'batch_{lo:05}.npz'
                np.savez_compressed(path, first_user=np.int32(lo), offsets=np.r_[0, np.cumsum([len(p) for p in pools])],
                    items=ids, features=rng.normal(size=(len(ids), 13)).astype(np.float32), source=np.ones(len(ids), np.uint8))
                blocks.append({'file': path.name, 'first_user': lo, 'users': 2, 'sha256': sha(path)})
            save(folder / 'manifest.json', {'blocks': blocks, 'features': CF_NAMES, 'scope': 'audit only'})
            np.savez_compressed(a / f'candidate_{stage}.npz', user_ids=np.arange(n), candidate_count=counts,
                candidate_hits=np.ones(n, np.int32), truth_count=np.ones(n, np.int32))
            summary['stages'][stage] = {'all': {'candidates': int(counts.sum()), 'candidate_hits': n}}
        top = np.tile(np.arange(21, 41), (n, 1)).astype(np.int32)
        arrays, metric = prediction_record(top, np.zeros((n, 20), np.float32), np.arange(n),
            matrices['outer_fit'], matrices['outer_val'], np.full(n, 96), np.ones(n, int))
        for arm in ['hgb', 'lambdarank']:
            np.savez_compressed(a / f'baseline_{arm}_current.npz', **arrays)
            summary['baselines'][arm] = {'current_metrics': metric, 'old_top20_exactly_reproduced': False}
        save(a / 'audit_summary.json', summary)
        save(a / 'config_snapshot.json', config)
        save(a / 'source_manifest.json', {'files': []})
        save(a / 'run.json', {'command': 'full_cf_audit', 'status': 'AUDIT_COMPLETE_REVIEW_REQUIRED',
                             'exit_code': 0, 'split': 'seed42', 'training_started': False})
        self.review = {'audit_run': self.audit.name, 'split': 'seed42', 'recovered_archive_sha256': 'synthetic',
                       'artifacts': runtime.artifact_manifest(self.audit)}

    def prepared(self, name='multimodal_prepared_test'):
        out = self.root / 'experiments' / name; (out / 'analysis').mkdir(parents=True)
        lab.adopt(self.root, out, self.audit, self.config, self.review, lambda *a, **k: None)
        save(out / 'analysis/config_snapshot.json', self.config)
        save(out / 'analysis/source_manifest.json', {'files': []})
        save(out / 'analysis/run.json', {'status': 'PASSED', 'command': 'prepare', 'split': 'seed42'})
        runtime.artifact_manifest(out)
        return out

    def test_adoption_uniform_weights_and_frozen_reference(self):
        original = sha(self.audit / 'artifact_manifest.json')
        out = self.prepared()
        sample = runtime.load_arrays(out / 'cache/samples.npz')
        for u in range(4):
            sl = slice(sample['offsets'][u], sample['offsets'][u + 1]); target = sample['labels'][sl]
            self.assertEqual(target.sum(), 1)
            self.assertEqual(sample['items'][sl][target].tolist(), [20])  # Rating 1 remains positive.
            self.assertEqual((~target).sum(), 64)
            np.testing.assert_array_equal(sample['weights'][sl][~target], (96 if u == 0 else 95) / 64)
            self.assertEqual(sample['weights'][sl].sum(dtype=np.float64), 97 if u == 0 else 96)
        second = self.prepared('multimodal_repeat_test')
        repeated = runtime.load_arrays(second / 'cache/samples.npz')
        for key in sample: np.testing.assert_array_equal(sample[key], repeated[key])
        self.assertEqual(sha(self.audit / 'artifact_manifest.json'), original)
        self.assertFalse(read(self.audit / 'analysis/run.json')['training_started'])
        self.assertEqual(read(out / 'analysis/baseline_reproduction.json')['hgb']['metrics']['hits'], 4)

    def test_unreviewed_cache_and_changed_manifest_are_rejected(self):
        path = self.audit / 'cache/inner/batch_00000.npz'
        path.write_bytes(path.read_bytes() + b'x')
        with self.assertRaisesRegex(ValueError, 'Hash mismatch'):
            lab.validate_review(self.root, self.audit, self.config, self.review, lambda *a, **k: None)
        runtime.artifact_manifest(self.audit)
        with self.assertRaisesRegex(ValueError, 'manifest differs'):
            lab.validate_review(self.root, self.audit, self.config, self.review, lambda *a, **k: None)

    def test_model_change_is_not_a_cache_migration(self):
        config = copy.deepcopy(self.config); config['training']['learning_rate'] *= 2
        with self.assertRaisesRegex(ValueError, 'N0 design changed'):
            lab.validate_review(self.root, self.audit, config, self.review, lambda *a, **k: None)

    def test_sampler_rejects_history_leak_and_nonfinite_features(self):
        out = self.prepared()
        path = out / 'cache/inner/batch_00000.npz'
        initial = runtime.load_arrays(path)
        for kind in ['leak', 'nonfinite']:
            z = {k: v.copy() for k, v in initial.items()}
            if kind == 'leak': z['items'][0] = 0
            else: z['features'][0, 0] = np.nan
            np.savez_compressed(path, **z)
            m = read(path.parent / 'manifest.json'); m['blocks'][0]['sha256'] = sha(path); save(path.parent / 'manifest.json', m)
            with self.assertRaisesRegex(ValueError, 'Observed item|Invalid CF'):
                lab.build_samples(out / 'cache', out / 'analysis', self.config, lambda *a, **k: None)

    def test_adopt_train_refit_verify_export_without_cf_generation(self):
        # The entire path must never call the old EASE/candidate generator or historical P0.
        with patch('multimodal_n0_data_v2.candidate_batches', side_effect=AssertionError('CF regenerated')), \
             patch.object(runtime, 'prepare', side_effect=AssertionError('Historical P0 invoked')):
            prepared = self.prepared()
            out = self.root / 'experiments/multimodal_train_test'; (out / 'analysis').mkdir(parents=True)
            save(out / 'analysis/run.json', {'status': 'RUNNING', 'command': 'train', 'split': 'seed42'})
            save(out / 'analysis/config_snapshot.json', self.config)
            with patch.object(runtime, 'ROOT', self.root):
                verified = runtime.verify_predictions(prepared)
                self.assertEqual(verified['baseline_hgb.npz']['hits'], 4)
                result = runtime.train_n0(out, prepared, self.config, lambda *a, **k: None, device=torch.device('cpu'))
                metrics = runtime.verify_predictions(out)
                self.assertEqual(result['metrics']['hits'], metrics['outer_n0.npz']['hits'])
                self.assertTrue(result['reloaded_checkpoint_sample_identical'])
                phases = read(out / 'analysis/training_log.json')
                self.assertEqual(sum(p['phase'] == 'all_inner_refit' for p in phases), result['selected_epoch'])
                users = runtime.load_arrays(prepared / 'analysis/users.npz')
                scaler = read(out / 'analysis/scaler_development.json')
                self.assertEqual(scaler['weight_sum'], sum(97 if u == 0 else 96 for u in users['train_users']))
                archive = runtime.export_run(out)
                with tarfile.open(archive) as bundle:
                    self.assertTrue(any(m.name.endswith('/outer_n0.npz') for m in bundle.getmembers()))
                    self.assertFalse(any('/cache/' in m.name or '/checkpoints/' in m.name for m in bundle.getmembers()))


if __name__ == '__main__':
    unittest.main()
