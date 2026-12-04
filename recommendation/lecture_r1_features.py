"""Frozen item feature banks: reused Qwen token means and newly extracted SigLIP 2 embeddings.

No image is downloaded again. The parent run's frozen download manifest decides which file
belongs to which item, and every file hash is checked before it is encoded.
"""
from __future__ import annotations

import gc
import importlib.metadata as metadata
from pathlib import Path
import time

import numpy as np

from multimodal_n0_data_v2 import checked, read, require, sha
from multimodal_images_common import atomic_json, atomic_npz, file_record, marker, verify_marker, verify_record
from lab_schedule import pause_point


def l2_rows(values, dtype=np.float16):
    """Row-wise L2 normalization that leaves all-zero rows (missing features) at zero."""
    values = np.asarray(values, np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.)
    result = (values / safe).astype(dtype)
    result[norms[:, 0] == 0] = 0
    return result


def text_bank(root, config):
    settings = config['features']['text']
    path = root / settings['path']
    values = np.load(path, mmap_mode='r')
    require(values.shape == (config['items'], settings['dimension']), 'Text embedding shape differs')
    bank = l2_rows(np.asarray(values, np.float32))
    mask = np.linalg.norm(np.asarray(values, np.float32), axis=1) > 0
    return bank, mask, {'source': settings['path'], 'sha256': sha(path), 'dimension': int(bank.shape[1]),
                        'items_with_text': int(mask.sum())}


def qwen_mean_bank(root, out, config, parent, log, block=1024):
    """Masked token mean of the completed Qwen cache, L2 normalized. Low-cost image control."""
    folder = out / 'cache/qwen_mean'
    if (folder / 'complete.json').exists():
        verify_marker(folder)
        log('qwen_mean_reused')
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    manifest = read(parent / 'analysis/visual_manifest.json')
    require(manifest['items'] == config['items'] and manifest['shape'][0] == config['items'], 'Parent visual cache shape differs')
    for row in manifest['files']:
        verify_record(parent, row)
    tokens = np.load(parent / 'cache/visual/tokens.npy', mmap_mode='r')
    mask = np.load(parent / 'cache/visual/mask.npy')
    require(tokens.shape[0] == config['items'] and mask.shape == tokens.shape[:2], 'Parent token/mask mapping differs')
    values = np.zeros((config['items'], tokens.shape[2]), np.float32)
    for lo in range(0, config['items'], block):
        hi = min(config['items'], lo + block)
        piece = np.asarray(tokens[lo:hi], np.float32)
        flags = mask[lo:hi].astype(np.float32)
        counts = flags.sum(1, keepdims=True)
        values[lo:hi] = (piece * flags[..., None]).sum(1) / np.maximum(counts, 1)
    present = mask.any(1)
    values[~present] = 0
    bank = l2_rows(values)
    np.save(folder / 'features.npy', bank)
    np.save(folder / 'mask.npy', present)
    atomic_json(folder / 'source.json', {'parent_run': parent.name, 'parent_files': manifest['files'],
                                         'pooling': 'masked token mean of the frozen Qwen cache then row L2',
                                         'dimension': int(bank.shape[1]), 'items_with_image': int(present.sum()),
                                         'missing_ids': np.flatnonzero(~present).tolist(), 'reencoded_images': False})
    marker(folder)
    del tokens
    gc.collect()
    log('qwen_mean_ready', dimension=int(bank.shape[1]), items_with_image=int(present.sum()))
    return folder


def download_rows(root, config, parent):
    """Frozen parent manifest only: item order, selected variant and file hash per item."""
    manifest = read(parent / 'analysis/image_downloads.json')
    require(manifest.get('frozen') is True, 'Parent download manifest is not frozen')
    rows = manifest['items']
    require([row['item_id'] for row in rows] == list(range(config['items'])), 'Download manifest item order differs')
    cache_dir = config['images']['cache_dir']
    for row in rows:
        if row['status'] == 'ready':
            require(str(row['cache_path']).startswith(cache_dir), 'Image cache path outside the configured directory')
    return rows, manifest


class SiglipEncoder:
    """Frozen public vision tower, eval mode, inference mode, L2 normalized pooled output."""

    def __init__(self, config, log, device='cuda:0'):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch = torch
        self.settings = config['encoder']
        self.device = device
        self.compute_dtype = getattr(torch, self.settings.get('dtype', 'bfloat16'))
        common = {'revision': self.settings['revision']}
        log('siglip_loading', model=self.settings['model_id'], revision=self.settings['revision'],
            scope='vision tower only; the text tower is dropped after loading')
        try:
            model = AutoModel.from_pretrained(self.settings['model_id'], dtype=self.compute_dtype, **common)
        except TypeError:  # older transformers keyword
            model = AutoModel.from_pretrained(self.settings['model_id'], torch_dtype=self.compute_dtype, **common)
        self.processor = AutoImageProcessor.from_pretrained(self.settings['model_id'], **common)
        vision = getattr(model, 'vision_model', None)
        require(vision is not None, 'Loaded checkpoint has no vision_model; check the model id')
        self.model = vision.to(device).eval().requires_grad_(False)
        self.resolved = {'model_class': type(model).__name__, 'vision_class': type(self.model).__name__,
                         'config': {k: v for k, v in model.config.vision_config.to_dict().items()
                                    if isinstance(v, (int, float, str, bool))}
                         if hasattr(model.config, 'vision_config') else {}}
        del model
        gc.collect()
        torch.cuda.empty_cache()
        self.dimension = int(self.model.config.hidden_size)
        if self.settings.get('strict_dimension'):
            require(self.dimension == self.settings['expected_dimension'],
                    f'Vision hidden size {self.dimension} differs from the configured expectation')
        require(all(not p.requires_grad for p in self.model.parameters()), 'Vision tower is not frozen')
        self.readout = None
        self.info = {'model_id': self.settings['model_id'], 'revision': self.settings['revision'],
                     'dimension': self.dimension, 'compute_dtype': str(self.compute_dtype), 'cache_dtype': 'float16',
                     'device': device, 'frozen': True, 'parameters': sum(p.numel() for p in self.model.parameters()),
                     'processor': {k: v for k, v in self.processor.to_dict().items()
                                   if isinstance(v, (int, float, str, bool, list, dict))},
                     'versions': {name: _version(name) for name in
                                  ['transformers', 'torchvision', 'huggingface-hub', 'safetensors', 'Pillow', 'torch']},
                     **self.resolved}
        try:
            self.info['weights'] = weight_provenance(self.settings)
        except Exception as problem:  # provenance must not stop an otherwise valid run
            self.info['weights'] = {'error': f'{type(problem).__name__}: {problem}'}
        log('siglip_loaded', parameters=self.info['parameters'], dimension=self.dimension,
            resolved_revision=(self.info['weights'] or {}).get('resolved_revision'),
            cuda_allocated_bytes=torch.cuda.memory_allocated() if torch.cuda.is_available() else 0)

    def encode(self, paths):
        from PIL import Image
        torch = self.torch
        images = []
        for path in paths:
            with Image.open(path) as handle:
                images.append(handle.convert('RGB'))
        batch = self.processor(images=images, return_tensors='pt')
        inputs = {}
        for key, value in batch.items():
            if hasattr(value, 'to'):
                value = value.to(self.device)
                if value.dtype.is_floating_point:
                    value = value.to(self.compute_dtype)
            inputs[key] = value
        self.last_inputs = {key: list(value.shape) for key, value in inputs.items() if hasattr(value, 'shape')}
        with torch.inference_mode():
            output = self.model(**inputs)
            pooled = getattr(output, 'pooler_output', None)
            readout = 'pooler_output'
            if pooled is None:
                pooled = output.last_hidden_state.mean(1)
                readout = 'mean_last_hidden_state'
            pooled = pooled.float()
        require(pooled.shape == (len(paths), self.dimension), 'Unexpected pooled vision shape')
        require(torch.isfinite(pooled).all().item(), 'Nonfinite vision output')
        self.readout = self.readout or readout
        require(self.readout == readout, 'Vision readout changed between batches')
        return pooled.cpu().numpy()


def _version(name):
    try:
        return metadata.version(name)
    except Exception:
        return None


def weight_provenance(settings):
    """Resolve the requested revision to a commit and hash the files actually loaded.

    A tag such as 'main' can move, so the resolved commit and file hashes are recorded on the
    first run and compared on every later run of the same experiment.
    """
    from huggingface_hub import hf_hub_download
    result = {'requested_revision': settings['revision'], 'resolved_revision': None, 'files': [],
              'note': 'recorded on the first run of this experiment, then required to stay equal'}
    names = ['config.json', 'preprocessor_config.json']
    try:
        index = Path(hf_hub_download(repo_id=settings['model_id'], filename='model.safetensors.index.json',
                                     revision=settings['revision']))
        names.append('model.safetensors.index.json')
        names += sorted(set(read(index)['weight_map'].values()))
    except Exception:
        names.append('model.safetensors')
    for name in names:
        try:
            path = Path(hf_hub_download(repo_id=settings['model_id'], filename=name,
                                        revision=settings['revision']))
        except Exception as problem:
            result['files'].append({'file': name, 'error': type(problem).__name__})
            continue
        parts = path.resolve().parts
        if 'snapshots' in parts:
            result['resolved_revision'] = parts[parts.index('snapshots') + 1]
        result['files'].append({'file': name, 'bytes': path.stat().st_size, 'sha256': sha(path)})
    pinned = settings.get('pinned_file_hashes') or {}
    for row in result['files']:
        if row['file'] in pinned:
            require(row.get('sha256') == pinned[row['file']], f'Pinned hash differs: {row["file"]}')
    return result


def siglip_bank(root, out, config, parent, gate, log, encoder_factory=SiglipEncoder):
    """Shard-resumable extraction. Each completed shard survives a pause, crash or restart."""
    folder = out / 'cache/siglip'
    if (folder / 'complete.json').exists():
        verify_marker(folder)
        log('siglip_cache_reused', items=config['items'])
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    settings = config['encoder']
    require(settings.get('redownload') is False, 'This package never downloads images again')
    rows, manifest = download_rows(root, config, parent)
    pause_point(gate, 'siglip_encoder_load', config['schedule'].get('minimum_free_seconds', {}).get('encoder_load', 0))
    encoder = encoder_factory(config, log)
    previous = out / 'analysis/siglip_environment.json'
    if previous.exists():
        stored = read(previous)
        require(stored.get('dimension', encoder.dimension) == encoder.dimension, 'Encoder dimension changed')
        for key in ['model_id', 'revision', 'dimension', 'weights']:
            if key in encoder.info:
                require(stored.get(key) == encoder.info[key],
                        f'Encoder {key} changed since the first attempt of this run')
    atomic_json(previous, encoder.info)
    ready = [row for row in rows if row['status'] == 'ready']
    require(len(ready) >= config['items'] * 0.9, 'Parent manifest has too few ready images')
    probe = ready[:max(2, min(8, settings['batch_items'], len(ready)))]
    for row in probe:
        checked(root / row['cache_path'], row['sha256'])
    values = encoder.encode([root / row['cache_path'] for row in probe])
    batched_inputs = getattr(encoder, 'last_inputs', None)
    repeat = encoder.encode([root / probe[0]['cache_path']])
    single_inputs = getattr(encoder, 'last_inputs', None)
    unit = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    cosines = unit @ unit.T
    off = cosines[~np.eye(len(probe), dtype=bool)]
    # Only the direction is used downstream, and a reduced precision tower reorders its sums
    # when the batch shape changes. Compare the unit vectors, not raw elementwise values.
    again = repeat[0] / max(float(np.linalg.norm(repeat[0])), 1e-12)
    repeat_cosine = float(unit[0] @ again)
    repeat_detail = {'cosine': repeat_cosine, 'max_absolute_difference': float(np.abs(repeat[0] - values[0]).max()),
                     'batched_items': len(probe), 'batched_inputs': batched_inputs, 'single_inputs': single_inputs,
                     'compute_dtype': str(settings.get('dtype')),
                     'minimum_cosine': float(settings.get('repeat_min_cosine', .99))}
    log('siglip_repeat_check', **{key: repeat_detail[key] for key in
                                  ['cosine', 'max_absolute_difference', 'minimum_cosine', 'compute_dtype']})
    record = {'item_ids': [row['item_id'] for row in probe], 'readout': encoder.readout,
              'repeat': repeat_detail,
              'pairwise_cosine': {'mean': float(off.mean()), 'std': float(off.std()),
                                  'min': float(off.min()), 'max': float(off.max())},
              'repeat_criterion': 'cosine between the unit vectors of the batched and single-image runs',
              'recommendation_performance_claim': False}
    atomic_json(out / 'analysis/siglip_probe.json', {**record, 'status': 'CHECKING'})
    require(repeat_cosine >= repeat_detail['minimum_cosine'],
            f'Repeat extraction differs: cosine {repeat_cosine:.6f} below '
            f'{repeat_detail["minimum_cosine"]}; batched and single-image inputs disagree')
    require(float(off.std()) > 1e-4, 'Probe embeddings are degenerate; different products share one vector')
    if repeat_cosine < .9999:
        log('siglip_repeat_precision_note', cosine=repeat_cosine,
            note='expected for a reduced precision tower; direction is preserved and the cache is L2 normalized')
    atomic_json(out / 'analysis/siglip_probe.json', {**record, 'status': 'PASSED'})
    log('siglip_probe_passed', items=len(probe), readout=encoder.readout, repeat_cosine=repeat_cosine)
    n, dim = config['items'], encoder.dimension
    shard, batch = settings['shard_items'], settings['batch_items']
    started = last = time.perf_counter()
    blocks = []
    for lo in range(0, n, shard):
        hi = min(n, lo + shard)
        path = folder / f'shard_{lo:05d}.npz'
        stamp = path.with_suffix('.json')
        if stamp.exists():
            info = read(stamp)
            verify_record(folder, info['artifact'])
            require(info['item_ids'] == [lo, hi], 'Shard item range differs')
            require(info['image_hashes'] == [row.get('sha256') for row in rows[lo:hi]], 'Image changed since extraction')
            blocks.append(info)
            continue
        pause_point(gate, 'siglip_extract')
        block = np.zeros((hi - lo, dim), np.float32)
        present = np.zeros(hi - lo, bool)
        pending = []
        for index in range(lo, hi):
            row = rows[index]
            if row['status'] != 'ready':
                continue
            checked(root / row['cache_path'], row['sha256'])
            pending.append(index)
            if len(pending) == batch:
                block[[i - lo for i in pending]] = encoder.encode([root / rows[i]['cache_path'] for i in pending])
                present[[i - lo for i in pending]] = True
                pending = []
        if pending:
            block[[i - lo for i in pending]] = encoder.encode([root / rows[i]['cache_path'] for i in pending])
            present[[i - lo for i in pending]] = True
        normalized = l2_rows(block)
        normalized[~present] = 0
        atomic_npz(path, item_ids=np.arange(lo, hi, dtype=np.int32), features=normalized, mask=present)
        info = {'item_ids': [lo, hi], 'artifact': file_record(path, folder),
                'image_hashes': [row.get('sha256') for row in rows[lo:hi]], 'ready': int(present.sum())}
        atomic_json(stamp, info)
        blocks.append(info)
        if time.perf_counter() - last > 15 or hi == n:
            elapsed = time.perf_counter() - started
            log('siglip_extract_progress', items=hi, total=n, seconds=round(elapsed, 1),
                eta_seconds=round(elapsed / max(hi, 1) * (n - hi), 1))
            last = time.perf_counter()
    del encoder
    gc.collect()
    bank = np.zeros((n, dim), np.float16)
    present = np.zeros(n, bool)
    for info in blocks:
        with np.load(folder / info['artifact']['path'], allow_pickle=False) as data:
            bank[data['item_ids']] = data['features']
            present[data['item_ids']] = data['mask']
    np.save(folder / 'features.npy', bank)
    np.save(folder / 'mask.npy', present)
    expected_missing = [row['item_id'] for row in rows if row['status'] != 'ready']
    require(np.flatnonzero(~present).tolist() == expected_missing, 'Missing image set differs from the parent manifest')
    atomic_json(folder / 'source.json', {'items': n, 'dimension': dim, 'dtype': 'float16',
                                         'items_with_image': int(present.sum()), 'missing_ids': expected_missing,
                                         'parent_run': parent.name, 'parent_ready': manifest['ready'],
                                         'encoder': {k: settings[k] for k in ['model_id', 'revision', 'batch_items',
                                                                             'shard_items', 'images_per_item']},
                                         'redownloaded_images': False, 'shards': blocks})
    marker(folder)
    log('siglip_cache_complete', items=n, items_with_image=int(present.sum()), dimension=dim)
    return folder


def load_bank(folder, items):
    bank = np.load(folder / 'features.npy', mmap_mode='r')
    mask = np.load(folder / 'mask.npy')
    require(bank.shape[0] == items and mask.shape == (items,), 'Feature bank shape differs')
    return np.asarray(bank, np.float32), mask


def image_bank(root, out, config, parent, gate, log):
    """The configured image arm plus the always-available Qwen control."""
    control = qwen_mean_bank(root, out, config, parent, log)
    banks = {'qwen_mean': control}
    if config['features']['image_arm'] == 'siglip':
        banks['siglip'] = siglip_bank(root, out, config, parent, gate, log)
    selected = banks[config['features']['image_arm']]
    bank, mask = load_bank(selected, config['items'])
    summary = {name: {**read(path / 'source.json'), 'features_sha256': sha(path / 'features.npy')}
               for name, path in banks.items()}
    atomic_json(out / 'analysis/image_feature_sources.json',
                {'selected': config['features']['image_arm'], 'sources': summary})
    return bank, mask, summary
