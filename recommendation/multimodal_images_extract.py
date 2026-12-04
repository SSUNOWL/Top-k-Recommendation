"""Pinned Qwen3-VL vision-only extraction, spatial pooling and resumable image shards."""
from __future__ import annotations
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
from torch.nn import functional as F

from multimodal_n0_data_v2 import read, require, sha, checked
from multimodal_images_common import atomic_json, atomic_npz, file_record, verify_record, marker, verify_marker
from vlm_attributes_io import download_image, product_stratum


def catalog(root, config):
    path = root / config['catalog']['path']; checked(path, config['catalog']['sha256'])
    rows = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            item = json.loads(line); i = item['item_id']
            require(type(i) is int and i not in rows, 'Duplicate/invalid catalog item ID')
            rows[i] = {'item_id': i, 'stratum': product_stratum(item), 'image_candidates': item.get('images') or []}
    require(set(rows) == set(range(config['items'])), 'Catalog does not cover item IDs')
    return [rows[i] for i in range(config['items'])]


def probe_ids(rows, count, anchors, seed):
    chosen = set(anchors); require(all(0 <= i < len(rows) for i in chosen), 'Invalid probe anchor')
    groups = {}
    for row in rows:
        if row['item_id'] not in chosen: groups.setdefault(row['stratum'], []).append(row['item_id'])
    for key in groups:
        groups[key].sort(key=lambda i: hashlib.sha256(f'{seed}|{i}'.encode()).digest())
    while len(chosen) < count:
        before = len(chosen)
        for key in sorted(groups):
            if groups[key] and len(chosen) < count: chosen.add(groups[key].pop())
        require(len(chosen) > before, 'Probe size exceeds catalog')
    return sorted(chosen)


URL_LOCKS = [threading.Lock() for _ in range(256)]


def fetch_one(root, out, config, row):
    folder = out / 'cache/downloads'; folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / f'{row["item_id"]:05d}.json'
    if stamp.exists():
        old = read(stamp)
        require(old['item_id'] == row['item_id'], 'Download stamp ID differs')
        if old['status'] == 'ready':
            checked(root / old['cache_path'], old['sha256']); return old
        if old['status'] == 'no_images': return old
    # The legacy URL cache uses a fixed temporary filename. Lock every possible URL
    # to prevent two items sharing a representative/fallback URL from racing.
    images = row['image_candidates']
    selected = next((x for x in images if x.get('variant') == 'MAIN'), images[0] if images else {})
    slots = sorted({int(hashlib.sha256(str(selected.get(k)).encode()).hexdigest(), 16) % len(URL_LOCKS)
                    for k in ['hi_res', 'large'] if selected.get(k)})
    for slot in slots: URL_LOCKS[slot].acquire()
    try:
        for retry in range(config['images']['attempts']):
            result = download_image(row, config, root)
            if result['status'] != 'download_error': break
        result.update(item_id=row['item_id'], stratum=row['stratum'], attempts_rounds=retry + 1)
        atomic_json(stamp, result)
        return result
    finally:
        for slot in reversed(slots): URL_LOCKS[slot].release()


def fetch_many(root, out, config, rows, log):
    results = {}; started = last = time.perf_counter()
    with ThreadPoolExecutor(max_workers=config['images']['workers']) as pool:
        futures = {pool.submit(fetch_one, root, out, config, row): row['item_id'] for row in rows}
        for future in as_completed(futures):
            value = future.result(); results[value['item_id']] = value
            if time.perf_counter() - last > 15 or len(results) == len(rows):
                elapsed = time.perf_counter() - started
                log('image_download_progress', items=len(results), total=len(rows), seconds=round(elapsed, 2),
                    ready=sum(v['status'] == 'ready' for v in results.values()),
                    eta_seconds=round(elapsed / len(results) * (len(rows) - len(results)), 1))
                last = time.perf_counter()
    return [results[row['item_id']] for row in rows]


def spatial_pool(tokens, grid, merge_size=2, side=4):
    """Merger outputs are in merged raster order. No fabricated subdivision of a global vector."""
    t, h, w = [int(x) for x in grid]
    require(t == 1 and h % merge_size == 0 and w % merge_size == 0, 'Invalid still-image grid')
    h, w = h // merge_size, w // merge_size
    require(tokens.ndim == 2 and len(tokens) == h * w and torch.isfinite(tokens).all().item(), 'Vision output/grid mismatch')
    oh, ow = min(side, h), min(side, w)
    plane = tokens.float().reshape(h, w, -1).permute(2, 0, 1)[None]
    pooled = F.adaptive_avg_pool2d(plane, (oh, ow))[0].permute(1, 2, 0)
    # Fixed per-token L2 normalization; no learned projection or label-dependent fit.
    pooled = F.normalize(pooled, dim=-1)
    value = torch.zeros((side, side, tokens.shape[1]), device=tokens.device, dtype=torch.float32)
    mask = torch.zeros((side, side), device=tokens.device, dtype=torch.bool)
    value[:oh, :ow] = pooled; mask[:oh, :ow] = True
    return value.reshape(side * side, -1).half().cpu().numpy(), mask.flatten().cpu().numpy()


class VisionEncoder:
    def __init__(self, config, log):
        require(importlib.metadata.version('transformers') == '4.57.6', 'Use established transformers 4.57.6')
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
        self.settings = config['vision']; v = self.settings
        common = {'repo_id': v['model_id'], 'revision': v['revision']}
        log('vision_loading', model=v['model_id'], revision=v['revision'], scope='vision weights only; reuse Hub cache')
        index_path = Path(hf_hub_download(filename='model.safetensors.index.json', **common))
        config_path = Path(hf_hub_download(filename='config.json', **common))
        proc_path = Path(hf_hub_download(filename='preprocessor_config.json', **common))
        for path, key in [(index_path, 'index_sha256'), (config_path, 'config_sha256'), (proc_path, 'processor_sha256')]:
            checked(path, v[key])
        model_config = read(config_path)['vision_config']; vc = Qwen3VLVisionConfig(**model_config)
        vc._attn_implementation = 'sdpa'
        require(vc.out_hidden_size == v['dimension'] and vc.spatial_merge_size == 2, 'Unexpected pinned vision config')
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            self.model = Qwen3VLVisionModel(vc)
        finally: torch.set_default_dtype(previous_dtype)
        mapping = read(index_path)['weight_map']; prefix = 'model.visual.'
        keys = {key: value for key, value in mapping.items() if key.startswith(prefix)}
        require(set(key[len(prefix):] for key in keys) == set(self.model.state_dict()), 'Vision checkpoint key coverage differs')
        weights, files = {}, []
        for filename in sorted(set(keys.values())):
            path = Path(hf_hub_download(filename=filename, **common))
            digest = sha(path)
            # Hub LFS blobs are SHA256-addressed; also record the complete weight file hash.
            if len(path.resolve().name) == 64: require(digest == path.resolve().name, 'Weight blob hash differs')
            files.append({'file': filename, 'resolved_path': str(path.resolve()), 'sha256': digest, 'bytes': path.stat().st_size})
            with safe_open(str(path), framework='pt', device='cpu') as archive:
                for key, shard in keys.items():
                    if shard == filename: weights[key[len(prefix):]] = archive.get_tensor(key)
        self.model.load_state_dict(weights, strict=True, assign=True)
        del weights
        self.model = self.model.to('cuda:0').eval().requires_grad_(False)
        pc = read(proc_path); pc.pop('processor_class', None); pc.pop('image_processor_type', None)
        pc['size'] = {'shortest_edge': v['min_pixels'], 'longest_edge': v['max_pixels']}
        self.processor = Qwen2VLImageProcessorFast(**pc)
        require(all(p.dtype == torch.bfloat16 and p.device.type == 'cuda' for p in self.model.parameters()), 'Vision dtype/device mismatch')
        self.info = {'model_id': v['model_id'], 'revision': v['revision'], 'readout': 'final visual.merger output; no deepstack outputs or text decoder',
            'versions': {name: importlib.metadata.version(name) for name in
                         ['transformers', 'torchvision', 'huggingface-hub', 'safetensors', 'Pillow']},
            'model_class': type(self.model).__name__, 'parameters': sum(p.numel() for p in self.model.parameters()),
            'frozen': all(not p.requires_grad for p in self.model.parameters()), 'dtype': 'bfloat16', 'device': 'cuda:0',
            'weights': files, 'processor': self.processor.to_dict(), 'output_dimension': vc.out_hidden_size,
            'pooling': 'merged raster -> adaptive average up to 4x4 -> per-token L2 -> fp16; unused cells masked'}
        log('vision_loaded', parameters=self.info['parameters'], cuda_allocated_bytes=torch.cuda.memory_allocated())

    def encode(self, path):
        from PIL import Image
        with Image.open(path) as im: pixels = im.convert('RGB')
        batch = self.processor(images=[pixels], return_tensors='pt')
        grid = batch['image_grid_thw']
        require(tuple(grid.shape) == (1, 3), 'Expected one still image')
        with torch.inference_mode():
            tokens, _ = self.model(batch['pixel_values'].to(device='cuda:0', dtype=torch.bfloat16), grid.to('cuda:0'))
            pooled, mask = spatial_pool(tokens, grid[0], side=self.settings['pool_side'])
        require(pooled.shape == (16, self.settings['dimension']) and np.isfinite(pooled).all(), 'Invalid pooled vision tokens')
        return pooled, mask, grid[0].tolist()


def extract_visual(root, out, config, log, smoke):
    folder = out / 'cache/visual'; folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'complete.json').exists():
        verify_marker(folder); log('visual_cache_reused', items=config['items']); return
    rows = catalog(root, config)
    ids = probe_ids(rows, config['probe']['count'], config['probe']['anchors'], config['probe']['seed'])
    probe_downloads = fetch_many(root, out, config, [rows[i] for i in ids], log)
    ready = [r for r in probe_downloads if r['status'] == 'ready']
    require(len(ready) >= config['probe']['minimum_ready'], 'Too few probe images downloaded; resume after connectivity is restored')
    encoder = VisionEncoder(config, log)
    atomic_json(out / 'analysis/vision_environment.json', encoder.info)
    probe_values, probe_masks, probe_details = [], [], []
    for row in ready:
        value, mask, grid = encoder.encode(root / row['cache_path'])
        probe_values.append(value); probe_masks.append(mask)
        probe_details.append({**row, 'grid_thw': grid, 'valid_tokens': int(mask.sum()),
                              'spatial_variance': float(value[mask].astype(np.float32).var(axis=0).mean())})
    repeated, _, _ = encoder.encode(root / ready[0]['cache_path'])
    require(np.allclose(repeated, probe_values[0], rtol=1e-3, atol=1e-5), 'Repeat image extraction differs')
    require(any(r['spatial_variance'] > 0 for r in probe_details), 'Probe has no spatial variation')
    smoke(np.array(probe_values), np.array(probe_masks))
    atomic_json(out / 'analysis/probe.json', {'status': 'PASSED', 'requested_ids': ids, 'downloads': probe_downloads,
        'readout_details': probe_details, 'repeat_consistent': True, 'recommendation_performance_claim': False})
    log('visual_probe_passed', images=len(ready), next_step='full image cache')
    download_manifest = out / 'analysis/image_downloads.json'
    frozen = read(download_manifest) if download_manifest.exists() else {}
    if frozen.get('frozen'):
        downloads = frozen['items']
        require([r['item_id'] for r in downloads] == list(range(config['items'])), 'Frozen download mapping differs')
        log('download_manifest_reused', ready=frozen['ready'], frozen_missing_items=True)
    else:
        downloads = fetch_many(root, out, config, rows, log)
        available = sum(r['status'] == 'ready' for r in downloads)
        expected = sum(bool(r['image_candidates']) for r in rows)
        passed = available / max(expected, 1) >= config['images']['minimum_ready_fraction']
        atomic_json(download_manifest, {'items': downloads, 'ready': available, 'expected_images': expected, 'frozen': passed})
        require(passed, 'Image download coverage below preset threshold; cached successes are retained for resume')
    dim, n = config['vision']['dimension'], config['items']; block_size = config['vision']['shard_items']
    probe_cache = {r['item_id']: (v, m, d['grid_thw']) for r, v, m, d in zip(ready, probe_values, probe_masks, probe_details)}
    started = last = time.perf_counter(); blocks = []; completed = 0
    for lo in range(0, n, block_size):
        hi = min(n, lo + block_size); path = folder / f'tokens_{lo:05d}.npz'; stamp = path.with_suffix('.json')
        if stamp.exists():
            info = read(stamp); verify_record(folder, info['artifact'])
            require(info['item_ids'] == list(range(lo, hi)), 'Token shard item mapping differs')
        else:
            values = np.zeros((hi - lo, 16, dim), np.float16); masks = np.zeros((hi - lo, 16), bool); grids = []
            for i in range(lo, hi):
                row = downloads[i]; require(row['item_id'] == i, 'Download ID ordering differs')
                if row['status'] == 'ready':
                    checked(root / row['cache_path'], row['sha256'])
                    v, m, grid = probe_cache[i] if i in probe_cache else encoder.encode(root / row['cache_path'])
                    values[i - lo], masks[i - lo] = v, m; grids.append(grid)
                else: grids.append(None)
            atomic_npz(path, item_ids=np.arange(lo, hi, dtype=np.int32), tokens=values, mask=masks)
            info = {'item_ids': list(range(lo, hi)), 'artifact': file_record(path, folder), 'grids': grids,
                    'image_hashes': [r.get('sha256') for r in downloads[lo:hi]]}
            atomic_json(stamp, info)
        require(info['image_hashes'] == [r.get('sha256') for r in downloads[lo:hi]], 'Image changed since token shard extraction')
        blocks.append(info); completed = hi
        if time.perf_counter() - last > 15 or hi == n:
            elapsed = time.perf_counter() - started
            log('visual_extract_progress', items=hi, total=n, seconds=round(elapsed, 1),
                eta_seconds=round(elapsed / hi * (n - hi), 1), cuda_peak_bytes=torch.cuda.max_memory_allocated())
            last = time.perf_counter()
    del encoder; gc.collect(); torch.cuda.empty_cache()
    # Consolidated mmap arrays simplify full catalog GPU transfer; shard stamps permit crash recovery.
    tokens = np.lib.format.open_memmap(folder / 'tokens.npy', mode='w+', dtype=np.float16, shape=(n, 16, dim))
    masks = np.zeros((n, 16), bool)
    for block in blocks:
        with np.load(folder / block['artifact']['path']) as z:
            tokens[z['item_ids']] = z['tokens']; masks[z['item_ids']] = z['mask']
    tokens.flush(); del tokens
    np.save(folder / 'mask.npy', masks)
    atomic_json(out / 'analysis/visual_manifest.json', {'items': n, 'shape': [n, 16, dim], 'dtype': 'float16',
        'valid_items': int(masks.any(1).sum()), 'missing_ids': np.flatnonzero(~masks.any(1)).tolist(),
        'config': config['vision'], 'files': [file_record(folder / name, out) for name in ['tokens.npy', 'mask.npy']],
        'shards': blocks})
    marker(folder)
    log('visual_cache_complete', items=n, ready=int(masks.any(1).sum()), encoder_unloaded=True)
