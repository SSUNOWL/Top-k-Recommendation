"""Isolated lab P0/N0 pipeline. Existing experiment inputs are never overwritten."""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import gc
import importlib.metadata as metadata
import json
import platform
import re
import shutil
import socket
import sys
import tarfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch
from scipy import sparse
from threadpoolctl import threadpool_limits

from multimodal_n0_data_v2 import (CF_NAMES, NEW_SOURCES, checked, dev_users, digest, load_split,
    prediction_record, prepare, read, require, save, sha)
from multimodal_n0_model import (N0, batch_tensors, fit_scaler, seed_all, top20,
                                 user_record, weighted_loss)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/multimodal_n0_20261125_v2.json'


def run_path(run_id):
    require(bool(re.fullmatch(r'multimodal_[a-zA-Z0-9_\-]{1,120}', run_id)), 'Run ID must start multimodal_ and contain only letters, digits, _ or -')
    return ROOT / 'experiments' / run_id


class Monitor:
    def __init__(self):
        self.stop = threading.Event()
        self.peak = psutil.Process().memory_info().rss
        self.started = time.perf_counter()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def sample(self):
        process = psutil.Process()
        while not self.stop.wait(.25):
            self.peak = max(self.peak, process.memory_info().rss)

    def close(self):
        self.stop.set(); self.thread.join()
        self.peak = max(self.peak, psutil.Process().memory_info().rss)
        return {'seconds': time.perf_counter() - self.started, 'sampled_peak_host_rss_bytes': self.peak,
                'host_sampling_seconds': .25, 'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
                'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0}


def environment():
    names = ['numpy', 'scipy', 'pandas', 'scikit-learn', 'torch', 'numba', 'joblib', 'lightgbm', 'psutil', 'threadpoolctl']
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {'host': socket.gethostname(), 'platform': platform.platform(), 'python': sys.version,
            'executable': sys.executable, 'prefix': sys.prefix, 'versions': versions,
            'cuda_available': torch.cuda.is_available(), 'torch_cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'disk_free_bytes': shutil.disk_usage(ROOT).free, 'ram_available_bytes': psutil.virtual_memory().available,
            'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}


def input_checks(config, split, log):
    lock = read(ROOT / config['input_lock'])
    results = []
    for entry in lock['files']:
        # Lock covers both splits; each prepare verifies shared inputs and its own split.
        if entry.get('split') and entry['split'] != split:
            continue
        path = ROOT / entry['path']
        checked(path, entry['sha256'])
        require(path.stat().st_size == entry['bytes'], f'Input size changed: {path}')
        results.append(entry)
    log('input_hashes_passed', files=len(results), split=split)
    return results


def source_snapshot(out, config, config_path):
    folder = out / 'analysis/source_snapshot'
    folder.mkdir(parents=True)
    files = [ROOT / 'recommendation' / name for name in NEW_SOURCES]
    lock_path = ROOT / config['input_lock']
    files += [config_path, lock_path]
    files += [ROOT / row['path'] for row in read(lock_path)['files'] if row['path'].startswith('recommendation/')]
    entries = []
    for path in sorted(set(files)):
        relative = path.relative_to(ROOT)
        dest = folder / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        entries.append({'path': relative.as_posix(), 'sha256': sha(path), 'bytes': path.stat().st_size})
    save(out / 'analysis/source_manifest.json', {'files': entries})


def artifact_manifest(out):
    entries = []
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.name != 'artifact_manifest.json':
            entries.append({'path': p.relative_to(out).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)})
    save(out / 'artifact_manifest.json', {'files': entries})
    return entries


def verify_artifacts(out):
    manifest = read(out / 'artifact_manifest.json')
    for entry in manifest['files']:
        path = (out / entry['path']).resolve()
        require(path.is_relative_to(out.resolve()), 'Artifact path escapes run')
        checked(path, entry['sha256'])
        require(path.stat().st_size == entry['bytes'], f'Artifact size changed: {path}')
    return manifest


def export_run(out):
    """Return only analysis, provenance and hashes; cache/checkpoints remain on lab."""
    entries = artifact_manifest(out)
    export = ROOT / 'exports' / out.name / 'analysis'
    export.mkdir(parents=True, exist_ok=False)
    shutil.copytree(out / 'analysis', export, dirs_exist_ok=True)
    save(export / 'lab_artifacts.json', {'lab_run_path': str(out), 'files': entries,
        'omitted_from_return': ['cache/', 'checkpoints/'], 'regenerate_from': 'source_snapshot and config_snapshot.json'})
    artifacts = [{'path': p.relative_to(export).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)}
                 for p in sorted(export.rglob('*')) if p.is_file()]
    save(export / 'artifact_manifest.json', {'files': artifacts})
    archive = ROOT.parent / f'return_{out.name}_analysis.tar.gz'
    with tarfile.open(archive, 'x:gz') as tar:
        tar.add(export, arcname=out.name)
    Path(str(archive) + '.sha256').write_text(f'{sha(archive)}  {archive.name}\n', encoding='utf-8')
    print(json.dumps({'return_archive': str(archive), 'bytes': archive.stat().st_size, 'sha256': sha(archive)}), flush=True)
    return archive


def evaluate(model, history, truth, cache, users, scaler, config, device, diagnostics):
    users = np.asarray(users, np.int64)
    index = np.full(history.shape[0], -1, np.int64); index[users] = np.arange(len(users))
    top = np.full((len(users), 20), -1, np.int32)
    scores = np.zeros((len(users), 20), np.float32)
    model.eval()
    started = time.perf_counter()
    with torch.no_grad():
        for block in read(cache / 'manifest.json')['blocks']:
            lo, hi = block['first_user'], block['first_user'] + block['users']
            active = np.flatnonzero(index[lo:hi] >= 0) + lo
            if not len(active):
                continue
            with np.load(cache / block['file'], allow_pickle=False) as saved:
                z = {key: saved[key] for key in ['offsets', 'items', 'features']}
                for first in range(0, len(active), config['training']['eval_user_batch_size']):
                    batch = active[first:first + config['training']['eval_user_batch_size']]
                    records = []
                    for user in batch:
                        sl = slice(z['offsets'][user - lo], z['offsets'][user - lo + 1])
                        records.append({'items': z['items'][sl], 'features': z['features'][sl]})
                    tensors, offsets = batch_tensors(history, batch, records, scaler, device, config['training']['cf_standardized_clip'])
                    logits = model(*tensors).cpu().numpy()
                    for i, user in enumerate(batch):
                        sl = slice(offsets[i], offsets[i + 1])
                        top[index[user]], scores[index[user]] = top20(records[i]['items'], logits[sl])
    arrays, metrics = prediction_record(top, scores, users, history, truth,
                                        diagnostics['candidate_count'], diagnostics['candidate_hits'])
    metrics['evaluation_seconds'] = time.perf_counter() - started
    return arrays, metrics


def train_epoch(model, optimizer, samples, history, users, scaler, config, device, epoch, log, phase):
    model.train()
    settings = config['training']
    order = np.random.default_rng(settings['seed'] + epoch).permutation(users)
    numerator = positive = negative = 0.
    pos_mass = neg_mass = 0.
    score_sum, score_count = 0., 0
    score_min, score_max, max_norm = float('inf'), -float('inf'), 0.
    started = last_log = time.perf_counter()
    steps = 0
    before = model.score[-1].bias.detach().clone()
    for first in range(0, len(order), settings['user_batch_size']):
        batch = order[first:first + settings['user_batch_size']]
        records = [user_record(samples, u) for u in batch]
        tensors, _ = batch_tensors(history, batch, records, scaler, device, settings['cf_standardized_clip'])
        labels = torch.as_tensor(np.concatenate([r['labels'] for r in records]), device=device, dtype=torch.float32)
        weights = torch.as_tensor(np.concatenate([r['weights'] for r in records]), device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        logits = model(*tensors)
        loss, losses = weighted_loss(logits, labels, weights, len(users), len(batch), scaler['weight_sum'])
        require(bool(torch.isfinite(loss)), 'Nonfinite training loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            weighted = (losses.double() * weights.double())
            pos = labels.bool()
            positive += float(weighted[pos].sum()); negative += float(weighted[~pos].sum())
            pos_mass += float(weights[pos].double().sum()); neg_mass += float(weights[~pos].double().sum())
            numerator += float(weighted.sum())
            score_sum += float(logits.double().sum()); score_count += len(logits)
            score_min, score_max = min(score_min, float(logits.min())), max(score_max, float(logits.max()))
            max_norm = max(max_norm, float(norm))
        steps += 1
        if time.perf_counter() - last_log > 20:
            log('train_progress', phase=phase, epoch=epoch, users=min(first + len(batch), len(users)), total=len(users))
            last_log = time.perf_counter()
    require(np.isclose(pos_mass + neg_mass, scaler['weight_sum'], rtol=1e-7), 'Epoch weight denominator mismatch')
    delta = float((model.score[-1].bias.detach() - before).abs().max())
    return {'epoch': epoch, 'phase': phase, 'steps': steps, 'seconds': time.perf_counter() - started,
            'loss': numerator / scaler['weight_sum'], 'positive_loss': positive / pos_mass,
            'negative_loss': negative / neg_mass, 'weighted_numerator': numerator, 'weight_sum': pos_mass + neg_mass,
            'logit_min': score_min, 'logit_max': score_max, 'logit_mean': score_sum / score_count,
            'max_gradient_norm_before_clip': max_norm, 'output_bias_change': delta}


def load_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def optimizer_for(model, config):
    s = config['training']
    return torch.optim.AdamW(model.parameters(), lr=s['learning_rate'], weight_decay=s['weight_decay'])


def train_n0(out, prepared, config, log, device=None):
    verified = verify_artifacts(prepared)
    parent = read(prepared / 'analysis/run.json')
    require(parent['status'] == 'PASSED' and parent['command'] == 'prepare', 'P0 has not passed')
    require(read(prepared / 'analysis/config_snapshot.json') == config, 'Prepared config differs')
    source = read(prepared / 'analysis/source_manifest.json')
    for entry in source['files']:
        checked(ROOT / entry['path'], entry['sha256'])
    save(out / 'analysis/parent.json', {'prepared_run': prepared.name, 'artifact_manifest_sha256': sha(prepared / 'artifact_manifest.json'),
        'run_manifest_sha256': sha(prepared / 'analysis/run.json'), 'split': parent['split'], 'verified_files': len(verified['files'])})
    copy_names = ['users.npz', 'split_rows.npz', 'split_contract.json', 'training_signal.npz', 'candidate_diagnostics.json',
                  'candidate_inner.npz', 'candidate_outer.npz', 'baseline_reproduction.json', 'baseline_hgb.npz', 'baseline_lambdarank.npz']
    if (prepared / 'analysis/rank_tie_audit.json').is_file():
        copy_names.append('rank_tie_audit.json')
    for name in copy_names:
        shutil.copyfile(prepared / 'analysis' / name, out / 'analysis' / name)
    users = load_arrays(prepared / 'analysis/users.npz')
    train, dev = users['train_users'], users['dev_users']
    require(not np.intersect1d(train, dev).size and len(train) + len(dev) == config['shape'][0], 'Dev partition')
    samples = load_arrays(prepared / 'cache/samples.npz')
    history = sparse.load_npz(prepared / 'cache/inner_fit.npz')
    truth = sparse.load_npz(prepared / 'cache/inner_val.npz')
    inner_diag = load_arrays(prepared / 'analysis/candidate_inner.npz')
    text = np.load(ROOT / 'experiments/metadata_embeddings/item_minilm.npy', mmap_mode='r', allow_pickle=False)
    checked(ROOT / 'experiments/metadata_embeddings/item_minilm.npy',
            read(ROOT / 'configs/fixed_validation_v1.json')['embeddings']['minilm256'])
    scaler = fit_scaler(samples, train)
    save(out / 'analysis/scaler_development.json', scaler)
    seed_all(config['training']['seed'])
    # Explicit CPU device is used only by tiny synthetic integration tests.
    # The public CLI requires Linux .venv-gpu + CUDA and does not expose it.
    device = torch.device('cuda:0') if device is None else device
    model = N0(text, config['model'], scaler['output_bias']).to(device)
    require(not model.text.requires_grad and not model.missing_text.requires_grad, 'Frozen text buffer')
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    save(out / 'analysis/model_contract.json', {'arm': 'N0', 'trainable_parameters': parameters,
        'item_id_parameters': model.item_id.weight.numel(), 'inputs': ['item ID', 'frozen MiniLM', 'text missing mask', '13 CF'],
        'history': 'all observed inner_fit items, unordered masked mean; no rating/review/relation/user-ID embedding',
        'precision': 'float32', 'deterministic_algorithms': True, 'tf32': False, 'feature_names': CF_NAMES})
    optimizer = optimizer_for(model, config)
    checkpoints = out / 'checkpoints'; checkpoints.mkdir()
    logs, best_hits, best_epoch, stale = [], -1, 0, 0
    for epoch in range(1, config['training']['max_epochs'] + 1):
        record = train_epoch(model, optimizer, samples, history, train, scaler, config, device, epoch, log, 'development')
        arrays, metric = evaluate(model, history, truth, prepared / 'cache/inner', dev, scaler, config, device, inner_diag)
        np.savez_compressed(out / 'analysis' / f'dev_epoch_{epoch:02}.npz', **arrays)
        record['dev'] = metric
        logs.append(record); save(out / 'analysis/training_log.json', logs)
        log('dev_epoch_complete', **record)
        # Official denominator is fixed over the same dev users, so comparing hits is exact.
        if metric['hits'] > best_hits:
            best_hits, best_epoch, stale = metric['hits'], epoch, 0
            torch.save(model.state_dict(), checkpoints / 'best_development.pt')
        else:
            stale += 1
        if stale >= config['training']['patience']:
            break
    require(best_epoch > 0, 'No epoch selected')
    save(out / 'analysis/epoch_selection.json', {'selected_epoch': best_epoch, 'dev_hits': best_hits,
        'criterion': 'maximum dev official Recall@20; earlier epoch wins ties', 'gradient_users': len(train),
        'dev_users': len(dev), 'outer_used_for_epoch_selection': False})
    del model, optimizer
    gc.collect(); torch.cuda.empty_cache()
    all_users = np.arange(history.shape[0], dtype=np.int32)
    final_scaler = fit_scaler(samples, all_users)
    save(out / 'analysis/scaler_refit.json', final_scaler)
    seed_all(config['training']['seed'])
    model = N0(text, config['model'], final_scaler['output_bias']).to(device)
    optimizer = optimizer_for(model, config)
    for epoch in range(1, best_epoch + 1):
        record = train_epoch(model, optimizer, samples, history, all_users, final_scaler, config, device, epoch, log, 'all_inner_refit')
        logs.append(record); save(out / 'analysis/training_log.json', logs)
        log('refit_epoch_complete', **record)
    torch.save(model.state_dict(), checkpoints / 'refit_final.pt')
    del samples, optimizer, history, truth
    gc.collect()
    outer_history = sparse.load_npz(prepared / 'cache/outer_fit.npz')
    outer_truth = sparse.load_npz(prepared / 'cache/outer_val.npz')
    outer_diag = load_arrays(prepared / 'analysis/candidate_outer.npz')
    arrays, metric = evaluate(model, outer_history, outer_truth, prepared / 'cache/outer', all_users,
                              final_scaler, config, device, outer_diag)
    np.savez_compressed(out / 'analysis/outer_n0.npz', **arrays)
    model.load_state_dict(torch.load(checkpoints / 'refit_final.pt', map_location=device, weights_only=True))
    sample, _ = evaluate(model, outer_history, outer_truth, prepared / 'cache/outer', all_users[:32],
                         final_scaler, config, device, outer_diag)
    require(np.array_equal(sample['top20'], arrays['top20'][:32]) and
            np.array_equal(sample['scores'], arrays['scores'][:32]), 'Reloaded checkpoint predictions differ')
    baseline = read(prepared / 'analysis/baseline_reproduction.json')
    results = {'split': parent['split'], 'arm': 'N0', 'selected_epoch': best_epoch, 'metrics': metric,
        'baseline_comparisons': {name: {'baseline': v['metrics'], 'hit_difference': metric['hits'] - v['metrics']['hits'],
            'official_recall_difference': metric['official_recall20'] - v['metrics']['official_recall20']} for name, v in baseline.items()},
        'reloaded_checkpoint_sample_identical': True, 'outer_role': 'previously exposed comparison holdout; not an independent test'}
    save(out / 'analysis/results.json', results)
    save(out / 'analysis/selection_log.json', {'outer_observed': True, 'automatic_hyperparameter_change': False,
        'selected_epoch_from_dev_only': best_epoch, 'decision': 'record N0 baseline; no automatic expansion or submission'})
    log('n0_complete', **results)
    return results


def smoke(out, config, log):
    """Synthetic CUDA forward/backward, no real dataset fitting or metric claim."""
    seed_all(config['training']['seed'])
    s = config['smoke']; n, nitems = s['users'], s['items']
    rng = np.random.default_rng(47)
    text = rng.normal(size=(nitems, s['text_dimension'])).astype(np.float32)
    text /= np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-6)
    text[-1] = 0
    histories = [np.arange(u, u + 10) for u in range(n)]
    x = sparse.csr_matrix((np.ones(n * 10, np.float32), (np.repeat(np.arange(n), 10), np.concatenate(histories))), shape=(n, nitems))
    candidate = [np.setdiff1d(np.arange(nitems), h)[:24] for h in histories]
    samples = {'items': np.concatenate(candidate).astype(np.int32), 'offsets': np.arange(0, (n + 1) * 24, 24),
               'features': rng.normal(size=(n * 24, 13)).astype(np.float32), 'weights': np.ones(n * 24, np.float32),
               'labels': np.tile(np.r_[True, np.zeros(23, bool)], n)}
    train, dev = np.arange(n - 2), np.arange(n - 2, n)
    scaler = fit_scaler(samples, train)
    model = N0(text, config['model'], scaler['output_bias']).to('cuda:0')
    optimizer = optimizer_for(model, config)
    before = model.item_id.weight.detach().clone()
    records = [user_record(samples, int(u)) for u in train]
    tensors, offsets = batch_tensors(x, train, records, scaler, 'cuda:0', 10.)
    labels = torch.tensor(np.concatenate([r['labels'] for r in records]), device='cuda:0', dtype=torch.float32)
    weights = torch.ones_like(labels)
    losses = []
    for _ in range(s['steps']):
        optimizer.zero_grad(set_to_none=True)
        logits = model(*tensors)
        loss, _ = weighted_loss(logits, labels, weights, len(train), len(train), scaler['weight_sum'])
        require(bool(torch.isfinite(loss)), 'Smoke nonfinite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        require(model.text.grad is None and model.item_id.weight.grad is not None, 'Smoke gradient ownership')
        optimizer.step(); losses.append(float(loss.detach()))
    require(not torch.equal(before, model.item_id.weight), 'No embedding update')
    model.eval()
    with torch.no_grad():
        predictions = model(*tensors).cpu().numpy()
    top = np.stack([top20(r['items'], predictions[offsets[i]:offsets[i + 1]])[0] for i, r in enumerate(records)])
    import itemknn as core
    core.check_predictions(top, x, train)
    out.joinpath('checkpoints').mkdir()
    torch.save(model.state_dict(), out / 'checkpoints/synthetic_smoke.pt')
    model.load_state_dict(torch.load(out / 'checkpoints/synthetic_smoke.pt', map_location='cuda:0', weights_only=True))
    with torch.no_grad():
        require(np.array_equal(predictions, model(*tensors).cpu().numpy()), 'Smoke reload mismatch')
    summary = {'status': 'PASSED', 'scope': 'synthetic CUDA mechanics only; no recommendation performance claim',
        'steps': s['steps'], 'losses': losses, 'history_mask': True, 'dev_excluded_from_gradient_users': dev.tolist(),
        'frozen_text_no_gradient': True, 'item_embedding_updated': True, 'top20_valid': True, 'checkpoint_reload_equal': True}
    save(out / 'analysis/smoke.json', summary); log('smoke_complete', **summary)
    return summary


def verify_predictions(out):
    """Independent metric recomputation using original immutable split memberships."""
    run = read(out / 'analysis/run.json')
    if run['command'] == 'smoke':
        require(read(out / 'analysis/smoke.json')['status'] == 'PASSED', 'Smoke failed')
        return {'scope': 'synthetic smoke artifacts', 'prediction_files': 0}
    config = read(out / 'analysis/config_snapshot.json')
    _, _, matrices = load_split(ROOT, run['split'], config['shape'])
    result = {}
    users = load_arrays(out / 'analysis/users.npz')
    for p in sorted((out / 'analysis').glob('*.npz')):
        if not (p.name.startswith(('baseline_hgb', 'baseline_lambdarank', 'dev_epoch_')) or p.name == 'outer_n0.npz'):
            continue
        z = load_arrays(p)
        stage = 'inner' if p.name.startswith('dev_epoch_') else 'outer'
        expected_users = users['dev_users'] if stage == 'inner' else np.arange(config['shape'][0])
        require(np.array_equal(z['user_ids'], expected_users), 'Prediction user set differs')
        diag = load_arrays(out / 'analysis' / f'candidate_{stage}.npz')
        arrays, measured = prediction_record(z['top20'], z['scores'], z['user_ids'], matrices[f'{stage}_fit'],
            matrices[f'{stage}_val'], diag['candidate_count'], diag['candidate_hits'])
        for key in ['hits', 'truth_count', 'candidate_count', 'candidate_hits']:
            require(np.array_equal(z[key], arrays[key]), f'Prediction metric array mismatch: {p.name}/{key}')
        require(np.all(z['hits'] <= z['candidate_hits']), 'Hits exceed oracle')
        require(np.isfinite(z['scores']).all(), 'Nonfinite saved scores')
        result[p.name] = measured
    require(len(result) >= 2, 'Missing control predictions')
    if run['command'] == 'train':
        saved = read(out / 'analysis/results.json')['metrics']
        measured = result['outer_n0.npz']
        require(saved['hits'] == measured['hits'] and saved['official_recall20'] == measured['official_recall20'], 'Result metric mismatch')
        selection = read(out / 'analysis/epoch_selection.json')
        devs = sorted((name, value) for name, value in result.items() if name.startswith('dev_epoch_'))
        selected = max(devs, key=lambda row: (row[1]['hits'], -int(row[0][10:12])))
        require(int(selected[0][10:12]) == selection['selected_epoch'], 'Selected epoch mismatch')
        require(not selection['outer_used_for_epoch_selection'], 'Invalid selection contract')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['smoke', 'prepare', 'train', 'verify', 'export'])
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--split', choices=['seed42', 'fresh20261120'], default='seed42')
    parser.add_argument('--prepared-run', help='Completed P0 run ID required by train')
    args = parser.parse_args()
    require(__debug__, 'Do not run with python -O')
    require(platform.system() == 'Linux', 'Run experiments on the Ubuntu lab PC; local synthetic unit tests are separate')
    require(Path(sys.prefix).resolve() == (ROOT / '.venv-gpu').resolve(), 'Activate project .venv-gpu')
    out = run_path(args.run_id)
    if args.command == 'export':
        require((out / 'analysis/run.json').is_file(), 'No run record to export')
        require(not (ROOT / 'exports' / out.name).exists() and
                not (ROOT.parent / f'return_{out.name}_analysis.tar.gz').exists(),
                'Export already exists; use the existing archive')
        export_run(out)
        return 0
    if args.command == 'verify':
        verify_artifacts(out)
        require(read(out / 'analysis/run.json')['status'] == 'PASSED', 'Run is not passed')
        check = verify_predictions(out)
        print(json.dumps({'status': 'VERIFIED', 'run_id': out.name, 'recomputed': check}), flush=True)
        return 0
    config = read(args.config)
    require(config['arm'] == 'N0' and config['training']['precision'] == 'float32', 'Unsupported configuration')
    require(config['training']['optimizer'] == 'AdamW' and config['training']['gradient_accumulation'] == 1,
            'Unsupported optimizer or accumulation setting')
    require(config['strict_baseline_top20'] and config['strict_candidate_counts_and_hits'], 'Strict P0 gates are mandatory in v1')
    require(torch.cuda.is_available(), 'CUDA unavailable')
    require(not out.exists() and not (ROOT / 'exports' / out.name).exists() and not (ROOT / 'reports' / out.name).exists(), 'Use a new run ID; existing runs are immutable')
    require(not (ROOT.parent / f'return_{out.name}_analysis.tar.gz').exists(), 'Return archive already exists')
    (out / 'analysis').mkdir(parents=True)
    torch.set_num_threads(config['threads'])
    import numba
    numba.set_num_threads(config['threads'])
    env = environment()
    save(out / 'analysis/environment.json', env)
    save(out / 'analysis/config_snapshot.json', config)
    source_snapshot(out, config, args.config.resolve())
    run = {'run_id': out.name, 'command': args.command, 'split': args.split, 'status': 'RUNNING',
           'argv': sys.argv, 'started_utc': datetime.now(timezone.utc).isoformat(), 'host': socket.gethostname()}
    save(out / 'analysis/run.json', run)
    def log(event, **values):
        record = {'time_utc': datetime.now(timezone.utc).isoformat(), 'event': event, **values}
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        print(line, flush=True)
        with (out / 'analysis/events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')
    monitor = Monitor()
    error = None
    try:
        with threadpool_limits(limits=config['threads']):
            if args.command == 'smoke':
                smoke(out, config, log)
            elif args.command == 'prepare':
                inputs = input_checks(config, args.split, log)
                save(out / 'analysis/input_manifest.json', {'files': inputs})
                prepare(ROOT, out, config, args.split, log)
            elif args.command == 'train':
                require(args.prepared_run is not None, '--prepared-run is required')
                prepared = run_path(args.prepared_run)
                require(read(prepared / 'analysis/run.json')['split'] == args.split, 'Prepared split mismatch')
                inputs = input_checks(config, args.split, log)
                save(out / 'analysis/input_manifest.json', {'files': inputs})
                train_n0(out, prepared, config, log)
            save(out / 'analysis/prediction_verification.json', verify_predictions(out))
        run['status'], run['exit_code'] = 'PASSED', 0
    except Exception:
        error = traceback.format_exc()
        (out / 'analysis/error.txt').write_text(error, encoding='utf-8')
        run['status'], run['exit_code'] = 'FAILED', 2
        print(error, file=sys.stderr, flush=True)
    finally:
        save(out / 'analysis/resources.json', monitor.close())
        run['ended_utc'] = datetime.now(timezone.utc).isoformat()
        save(out / 'analysis/run.json', run)
        report_dir = ROOT / 'reports' / out.name
        report_dir.mkdir(exist_ok=False)
        save(report_dir / 'RUN.json', run)
        export_run(out)
        print(json.dumps({'status': run['status'], 'run_id': out.name, 'exit_code': run['exit_code']}), flush=True)
    return 2 if error else 0


if __name__ == '__main__':
    raise SystemExit(main())
