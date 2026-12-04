"""Small synthetic checks only: feature provenance, ablation and resumable training."""
import copy
from pathlib import Path
import shutil
import tarfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from scipy import sparse
import test_multimodal_n0_lab as fixtures
import run_multimodal_n0_v2 as base
from multimodal_n0_data_v2 import read, save, sha, digest, load_split
from multimodal_n0_model import seed_all
from multimodal_images_common import export_attempt
from multimodal_images_train import train_arm as train_old
from multimodal_42_data import ExtraFeatures, prepare, append_sample_features
from multimodal_42_model import Feature42Ranker
from multimodal_42_scaler import fit_scaler
from multimodal_42_train import train_arm
from multimodal_42_diagnostics import DiagnosticRanker, diagnose
from run_multimodal_42 import verify_outputs, snapshot, run_stages


class Feature42Tests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.LabAdoptionTests(); self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root; self.parent = self.fixture.prepared()
        self.config = copy.deepcopy(self.fixture.config); self.config.update(arms=['F0', 'F1', 'F2'],
            diagnostics={'attention_users': 2, 'gradient_users': 2})
        self.config['model'].update(heads=2, dropout=.1)
        rng = np.random.default_rng(12)
        tokens = rng.normal(size=(256, 4, 12)).astype(np.float16); mask = np.ones((256, 4), bool)
        mask[0] = False; tokens[0] = 0
        self.bank = torch.from_numpy(tokens), torch.from_numpy(mask)
        (self.root / 'recommendation').mkdir()
        shutil.copyfile(Path(__file__).with_name('review_features.py'), self.root / 'recommendation/review_features.py')
        settings = read(Path(__file__).resolve().parents[1] / 'configs/fixed_validation_v1.json')
        save(self.root / 'configs/fixed_validation_v1.json', settings)
        shutil.copyfile(Path(__file__).resolve().parents[1] / 'configs/rating_reranker_v1.json', self.root / 'configs/rating_reranker_v1.json')
        folder = self.root / 'experiments/metadata_v1'; folder.mkdir()
        graph = sparse.csr_matrix(np.ones((256, 256), np.float32) * .01)
        sparse.save_npz(folder / 'graph_title_features_categories.npz', graph)
        self.df, self.rows, self.matrices = load_split(self.root, 'seed42', [4, 256])
        for stage in ['inner', 'outer']:
            fitting = self.df.iloc[self.rows[stage + '_fit']]
            folder = self.root / 'experiments/review_relation_v1/seed42' / ('text_' + stage); folder.mkdir(parents=True)
            np.savez(folder / 'profiles.npz', users=rng.normal(size=(4, 8)).astype(np.float32), items=rng.normal(size=(256, 8)).astype(np.float32))
            keys = fitting.user_id.to_numpy(dtype=np.int64) * 256 + fitting.item_id.to_numpy(dtype=np.int64)
            save(folder / 'manifest.json', {'request': {'fitting_keys_sha256': digest(np.sort(keys)),
                'source_sha256': sha(self.root / 'recommendation/review_features.py')},
                'files': {'profiles.npz': sha(folder / 'profiles.npz')}})
        self.log = lambda *a, **k: None

    def out(self, name):
        out = self.root / 'experiments' / name; (out / 'analysis').mkdir(parents=True); return out

    def prepared(self, out):
        return prepare(self.root, out, self.parent, self.config, self.log)

    def test_real_feature_build_preserves_population_and_resumes(self):
        out = self.out('multimodal_features_test'); extended = self.prepared(out)
        old = base.load_arrays(self.parent / 'cache/samples.npz'); new = base.load_arrays(extended / 'cache/samples.npz')
        for key in old:
            np.testing.assert_array_equal(old[key], new[key][:, :13] if key == 'features' else new[key])
        self.assertEqual(new['features'].shape[1], 42); self.assertTrue(np.isfinite(new['features']).all())
        self.assertTrue((new['items'][new['labels']] == 20).all())
        stamp = sha(extended / 'complete.json'); self.assertEqual(self.prepared(out), extended)
        self.assertEqual(sha(extended / 'complete.json'), stamp)
        path = extended / 'cache/inner/batch_00000.npz'; path.write_bytes(path.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'Changed or missing'): self.prepared(out)

    def test_hidden_review_keys_and_missing_sample_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Review fitting keys differ'):
            ExtraFeatures(self.root, self.df.iloc[self.rows['outer_fit']], self.matrices['outer_fit'], 'inner', self.log)
        out = self.out('multimodal_bad_sample'); extended = self.prepared(out)
        samples = base.load_arrays(self.parent / 'cache/samples.npz'); samples['items'][0] = 255
        with self.assertRaisesRegex(ValueError, 'Sample candidate missing'): append_sample_features(samples, extended / 'cache/inner')

    def test_scaler_excludes_development_users(self):
        out = self.out('multimodal_scaler'); extended = self.prepared(out)
        samples = base.load_arrays(extended / 'cache/samples.npz'); users = base.load_arrays(extended / 'analysis/users.npz')
        before = fit_scaler(samples, users['train_users'])
        for u in users['dev_users']:
            a, b = samples['offsets'][u:u + 2]; samples['features'][a:b] = 9999
        self.assertEqual(before, fit_scaler(samples, users['train_users']))
        self.assertEqual(len(before['mean']), 42)

    def test_common_initialization_uniform_equivalence_and_image_off(self):
        text = np.load(self.root / 'experiments/metadata_embeddings/item_minilm.npy')
        models = []
        for arm in self.config['arms']:
            seed_all(71); models.append(Feature42Ranker(text, *self.bank, self.config['model'], arm).eval())
        for key, value in models[0].state_dict().items():
            self.assertTrue(torch.equal(value, models[1].state_dict()[key]), key)
            self.assertTrue(torch.equal(value, models[2].state_dict()[key]), key)
        inputs = [torch.tensor([[1, 2], [3, 4]]), torch.ones(2, 2), torch.tensor([20, 21, 22, 23]),
                  torch.tensor([0, 0, 1, 1]), torch.randn(4, 42)]
        with torch.no_grad():
            models[2].query.weight.zero_(); models[2].query.bias.zero_()
            torch.testing.assert_close(models[1](*inputs), models[2](*inputs))
            prior = models[0](*inputs)
            models[0].visual_mean.fill_(100); models[0].missing_image.fill_(1)
            torch.testing.assert_close(prior, models[0](*inputs), rtol=0, atol=0)
            for m in models:
                value = m(*inputs); m.prepare_eval(); torch.testing.assert_close(value, m(*inputs))

    def test_old_checkpoint_diagnostics_do_not_update_weights(self):
        old = self.out('multimodal_old_images')
        config = copy.deepcopy(self.config); config['arms'] = ['N1', 'N2']
        save(old / 'analysis/config_snapshot.json', config)
        for arm in config['arms']: train_old(self.root, old, self.parent, config, self.bank, arm, self.log, device=torch.device('cpu'))
        hashes = {arm: sha(old / 'checkpoints' / arm / 'best_development.pt') for arm in config['arms']}
        out = self.out('multimodal_diagnostic_test')
        report = diagnose(self.root, out, self.parent, old, self.config, self.bank, self.log, device=torch.device('cpu'))
        for arm in config['arms']:
            self.assertTrue(report[arm]['weights_unchanged']); self.assertTrue(report[arm]['replay']['top20_identical'])
            self.assertEqual(hashes[arm], sha(old / 'checkpoints' / arm / 'best_development.pt'))
        self.assertLessEqual(report['N2']['attention']['entropy_normalized']['max'], 1.00001)
        self.assertIn('uniform', report['N2'])
        self.assertEqual(report, diagnose(self.root, out, self.parent, old, self.config, self.bank, self.log, device=torch.device('cpu')))

    def test_all_arms_train_verify_export_and_resume_exactly(self):
        out = self.out('multimodal_full42'); extended = self.prepared(out)
        for arm in self.config['arms']:
            train_arm(self.root, out, extended, self.config, self.bank, arm, self.log, device=torch.device('cpu'))
        ref = out / 'analysis/reference'; ref.mkdir()
        for name in ['users.npz', 'candidate_inner.npz', 'candidate_outer.npz']:
            shutil.copyfile(extended / 'analysis' / name, ref / name)
        result = verify_outputs(self.root, out, self.config); self.assertIn('F2/outer.npz', result)
        for phase in ['development', 'all_inner_refit']:
            retry = self.out('multimodal_retry_' + phase)
            def stop(p, epoch):
                if p == phase and epoch == 1: raise RuntimeError('interruption')
            with self.assertRaisesRegex(RuntimeError, 'interruption'):
                train_arm(self.root, retry, extended, self.config, self.bank, 'F2', self.log, torch.device('cpu'), stop)
            train_arm(self.root, retry, extended, self.config, self.bank, 'F2', self.log, torch.device('cpu'))
            a = torch.load(out / 'checkpoints/F2/refit_final.pt', weights_only=True)
            b = torch.load(retry / 'checkpoints/F2/refit_final.pt', weights_only=True)
            for key in a: self.assertTrue(torch.equal(a[key], b[key]), (phase, key))
        archive = export_attempt(self.root, out, 1)
        with tarfile.open(archive['archive']) as f:
            self.assertTrue(any('/F2/outer.npz' in m.name for m in f.getmembers()))
            self.assertFalse(any('/cache/' in m.name or '/checkpoints/' in m.name for m in f.getmembers()))

    def test_resume_rejects_changed_config_and_source(self):
        out = self.out('multimodal_snapshot'); save(out / 'analysis/config_snapshot.json', self.config)
        source = self.root / 'recommendation/review_features.py'
        save(out / 'analysis/source_manifest.json', {'files': [{'path': 'recommendation/review_features.py',
            'bytes': source.stat().st_size, 'sha256': sha(source)}]})
        snapshot(self.root, out, self.config, source, True)
        changed = copy.deepcopy(self.config); changed['training']['seed'] += 1
        with self.assertRaisesRegex(ValueError, 'Config changed'): snapshot(self.root, out, changed, source, True)
        source.write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Changed or missing'): snapshot(self.root, out, self.config, source, True)

    def test_runner_routes_image_parent_then_all_training_arms(self):
        out = self.out('multimodal_routing'); n0 = self.out('multimodal_reference')
        names = ['results.json', 'run.json', 'parent.json', 'training_log.json', 'candidate_diagnostics.json',
                 'candidate_inner.npz', 'candidate_outer.npz', 'users.npz', 'training_signal.npz',
                 'outer_n0.npz', 'baseline_hgb.npz', 'baseline_lambdarank.npz', 'split_rows.npz',
                 'input_manifest.json', 'split_contract.json']
        for name in names: (n0 / 'analysis' / name).write_bytes(b'synthetic reference')
        save(n0 / 'artifact_manifest.json', {})
        image_parent = self.out('multimodal_image_parent')
        folder = image_parent / 'cache/visual'; folder.mkdir(parents=True)
        np.save(folder / 'tokens.npy', self.bank[0].numpy()); np.save(folder / 'mask.npy', self.bank[1].numpy())
        for arm in ['N1', 'N2']:
            for name in ['results.json', 'epoch_selection.json', 'scaler_development.json']:
                save(image_parent / 'analysis' / arm / name, {'test': arm})
        self.config['parent_lock'] = 'parent.json'; save(self.root / 'parent.json', {})
        extended = self.prepared(out); calls = []
        def diagnostic(root, output, prepared, parent, *args, **kwargs):
            self.assertEqual(parent, image_parent); self.assertEqual(prepared, self.parent); calls.append('diagnostics')
        def train(root, output, prepared, config, bank, arm, *args, **kwargs):
            self.assertEqual(prepared, extended); calls.append(arm)
        with patch('run_multimodal_42.check_parents', return_value=(n0, self.parent, image_parent)), \
             patch('run_multimodal_42.diagnose', side_effect=diagnostic), \
             patch('run_multimodal_42.train_arm', side_effect=train), \
             patch('run_multimodal_42.verify_outputs'), patch('run_multimodal_42.comparison', return_value={'ok': True}):
            result = run_stages(self.root, out, self.config, {}, self.log, device=torch.device('cpu'))
        self.assertEqual(result, {'ok': True}); self.assertEqual(calls, ['diagnostics', 'F0', 'F1', 'F2'])


if __name__ == '__main__': unittest.main()
