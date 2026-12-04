"""Synthetic unit/integration tests. No real catalog encoding, Hub weights or GPU training."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from multimodal_n0_model import seed_all
from multimodal_n0_data_v2 import read, sha
from multimodal_images_common import atomic_json, export_attempt, verify_marker
from multimodal_images_model import ImageRanker
from multimodal_images_extract import spatial_pool, probe_ids, extract_visual
from multimodal_images_train import train_arm
from run_multimodal_images import verify_outputs
import test_multimodal_n0_lab as lab_tests


class ImageModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(3)
        self.text = rng.normal(size=(40, 12)).astype(np.float32)
        self.tokens = rng.normal(size=(40, 16, 12)).astype(np.float16)
        self.mask = np.ones((40, 16), bool); self.mask[0] = False; self.tokens[0] = 0
        self.config = {'dimension': 8, 'dropout': 0., 'heads': 2}
        self.inputs = [torch.tensor([[1, 2, 0], [3, 4, 5]]), torch.tensor([[1., 1., 0.], [1., 1., 1.]]),
                       torch.tensor([0, 6, 7, 8, 9, 10]), torch.tensor([0, 0, 0, 1, 1, 1]), torch.randn(6, 13)]

    def model(self, arm):
        seed_all(91); return ImageRanker(self.text, self.tokens, self.mask, self.config, arm)

    def test_common_initialization_and_uniform_attention_equal_mean(self):
        n1 = self.model('N1'); state = torch.get_rng_state()
        n2 = self.model('N2'); self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for name, value in n1.state_dict().items(): self.assertTrue(torch.equal(value, n2.state_dict()[name]), name)
        with torch.no_grad(): n2.query.weight.zero_(); n2.query.bias.zero_()
        n1.eval(); n2.eval()
        torch.testing.assert_close(n1(*self.inputs), n2(*self.inputs), rtol=1e-5, atol=1e-6)

    def test_missing_mask_history_order_cache_invalidation_and_gradients(self):
        model = self.model('N2')
        value = model(*self.inputs); self.assertTrue(torch.isfinite(value).all())
        value.sum().backward()
        for name in ['query.weight', 'key.weight', 'value.weight', 'image_global.weight']:
            grad = dict(model.named_parameters())[name].grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0, name)
        self.assertFalse(any(b.requires_grad for b in model.buffers()))
        model.eval(); expected = model(*self.inputs)
        swapped = [t.clone() for t in self.inputs]; swapped[0] = swapped[0].flip(1); swapped[1] = swapped[1].flip(1)
        torch.testing.assert_close(model(*swapped), expected)
        torch.testing.assert_close(model.image_values(torch.tensor([0]), torch.randn(1, 8)), torch.zeros(1, 8))
        model.prepare_eval(); torch.testing.assert_close(model(*self.inputs), expected)
        model.train(); self.assertIsNone(model._eval)

    def test_spatial_pool_raster_geometry_small_grid_and_invalid_grid(self):
        grid = [1, 4, 8]  # Merged grid 2x4; no fake expansion to four rows.
        tokens = torch.arange(8 * 3, dtype=torch.float32).reshape(8, 3) + 1
        values, mask = spatial_pool(tokens, grid)
        self.assertEqual(mask.sum(), 8); self.assertTrue(np.all(values[~mask] == 0))
        np.testing.assert_allclose(values[mask], torch.nn.functional.normalize(tokens, dim=-1).numpy(), atol=.0005)
        with self.assertRaises(ValueError): spatial_pool(tokens, [2, 4, 4])

    def test_pinned_processor_and_tiny_actual_vision_readout(self):
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
        from PIL import Image
        processor = Qwen2VLImageProcessorFast(patch_size=16, temporal_patch_size=2, merge_size=2,
            size={'shortest_edge': 65536, 'longest_edge': 262144}, image_mean=[.5] * 3, image_std=[.5] * 3)
        encoded = processor(images=[Image.new('RGB', (280, 380), (90, 120, 30))], return_tensors='pt')
        self.assertEqual(encoded['pixel_values'].shape[1], 3 * 2 * 16 * 16)
        self.assertEqual(len(encoded['pixel_values']), int(encoded['image_grid_thw'].prod()))
        conf = Qwen3VLVisionConfig(depth=2, hidden_size=32, intermediate_size=64, num_heads=4,
            patch_size=2, temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=12,
            num_position_embeddings=16, deepstack_visual_indexes=[0])
        conf._attn_implementation = 'sdpa'; vision = Qwen3VLVisionModel(conf).eval().requires_grad_(False)
        with torch.no_grad(): output, deep = vision(torch.randn(96, 24), torch.tensor([[1, 8, 12]]))
        self.assertEqual(tuple(output.shape), (24, 12)); self.assertEqual(len(deep), 1)
        pooled, mask = spatial_pool(output, [1, 8, 12]); self.assertEqual(pooled.shape, (16, 12)); self.assertTrue(mask.all())


class ImagePipelineTests(unittest.TestCase):
    def setUp(self):
        self.fixture = lab_tests.LabAdoptionTests(); self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root; self.prepared = self.fixture.prepared()
        self.config = copy.deepcopy(self.fixture.config)
        self.config.update(items=256, arms=['N1', 'N2']); self.config['model'].update(heads=2, dropout=.1)
        rng = np.random.default_rng(17)
        tokens = rng.normal(size=(256, 16, 12)).astype(np.float16); mask = np.ones((256, 16), bool)
        tokens[0] = 0; mask[0] = False
        self.bank = torch.from_numpy(tokens), torch.from_numpy(mask)

    def out(self, name):
        out = self.root / 'experiments' / name; (out / 'analysis').mkdir(parents=True)
        return out

    def test_both_arms_train_verify_and_compact_export(self):
        out = self.out('multimodal_image_integration')
        for arm in ['N1', 'N2']:
            result = train_arm(self.root, out, self.prepared, self.config, self.bank, arm,
                               lambda *a, **k: None, device=torch.device('cpu'))
            self.assertTrue(result['reloaded_checkpoint_sample_identical'])
            verify_marker(out / 'analysis' / arm)
        ref = out / 'analysis/reference'; ref.mkdir()
        for name in ['users.npz', 'candidate_inner.npz', 'candidate_outer.npz']:
            shutil.copyfile(self.prepared / 'analysis' / name, ref / name)
        metrics = verify_outputs(self.root, out, self.config)
        self.assertIn('N1/outer.npz', metrics); self.assertIn('N2/outer.npz', metrics)
        first = export_attempt(self.root, out, 1); second = export_attempt(self.root, out, 2)
        self.assertNotEqual(first['archive'], second['archive'])
        import tarfile
        with tarfile.open(first['archive']) as archive:
            self.assertTrue(any('/N2/outer.npz' in m.name for m in archive.getmembers()))
            self.assertFalse(any('/checkpoints/' in m.name or '/cache/' in m.name for m in archive.getmembers()))

    def test_interrupted_development_and_refit_resume_exactly(self):
        control = self.out('multimodal_continuous')
        train_arm(self.root, control, self.prepared, self.config, self.bank, 'N2', lambda *a, **k: None, device=torch.device('cpu'))
        for phase in ['development', 'all_inner_refit']:
            out = self.out('multimodal_interrupted_' + phase)
            def stop(p, e):
                if p == phase and e == 1: raise RuntimeError('simulated power interruption')
            with self.assertRaisesRegex(RuntimeError, 'simulated'):
                train_arm(self.root, out, self.prepared, self.config, self.bank, 'N2', lambda *a, **k: None,
                          device=torch.device('cpu'), after_checkpoint=stop)
            train_arm(self.root, out, self.prepared, self.config, self.bank, 'N2', lambda *a, **k: None, device=torch.device('cpu'))
            a = torch.load(control / 'checkpoints/N2/refit_final.pt', weights_only=True)
            b = torch.load(out / 'checkpoints/N2/refit_final.pt', weights_only=True)
            for key in a: self.assertTrue(torch.equal(a[key], b[key]), (phase, key))
            with np.load(control / 'analysis/N2/outer.npz') as a, np.load(out / 'analysis/N2/outer.npz') as b:
                np.testing.assert_array_equal(a['top20'], b['top20']); np.testing.assert_array_equal(a['scores'], b['scores'])

    def test_extraction_shard_resume_without_redownloading_frozen_catalog(self):
        out = self.out('multimodal_fake_extraction'); (self.root / 'tiny.image').write_bytes(b'synthetic')
        config = copy.deepcopy(self.config); config.update(vision={'dimension': 12, 'shard_items': 128},
            probe={'count': 8, 'anchors': [0, 1], 'seed': 17, 'minimum_ready': 4}, images={'minimum_ready_fraction': .95})
        rows = [{'item_id': i, 'stratum': str(i % 3), 'image_candidates': [{}]} for i in range(256)]
        calls = {'encode': 0, 'full_download': 0, 'fail': True}
        def fetch(root, out, config, selected, log):
            if len(selected) == 256: calls['full_download'] += 1
            return [{'item_id': r['item_id'], 'status': 'ready', 'cache_path': 'tiny.image', 'sha256': sha(root / 'tiny.image')} for r in selected]
        class FakeEncoder:
            def __init__(self, config, log): self.info = {'synthetic': True}
            def encode(self, path):
                calls['encode'] += 1
                if calls['fail'] and calls['encode'] == 145: raise RuntimeError('interrupted encoding')
                v = np.arange(16 * 12, dtype=np.float32).reshape(16, 12) + 1
                v = (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float16)
                return v, np.ones(16, bool), [1, 8, 8]
        with patch('multimodal_images_extract.catalog', return_value=rows), patch('multimodal_images_extract.fetch_many', side_effect=fetch), \
             patch('multimodal_images_extract.VisionEncoder', FakeEncoder):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                extract_visual(self.root, out, config, lambda *a, **k: None, lambda *a: None)
            first = out / 'cache/visual/tokens_00000.npz'; before = sha(first)
            calls['fail'] = False
            extract_visual(self.root, out, config, lambda *a, **k: None, lambda *a: None)
            self.assertEqual(sha(first), before); self.assertEqual(calls['full_download'], 1)
            complete_count = calls['encode']
            extract_visual(self.root, out, config, lambda *a, **k: None, lambda *a: None)
            self.assertEqual(calls['encode'], complete_count); verify_marker(out / 'cache/visual')
            bank = np.load(out / 'cache/visual/tokens.npy'); self.assertEqual(bank.shape, (256, 16, 12))
            first.write_bytes(first.read_bytes() + b'corrupt')
            with self.assertRaisesRegex(ValueError, 'Changed or missing'):
                extract_visual(self.root, out, config, lambda *a, **k: None, lambda *a: None)


if __name__ == '__main__': unittest.main()
