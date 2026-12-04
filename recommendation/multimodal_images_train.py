"""Resumable development/refit training with the frozen N0 candidate population."""
from __future__ import annotations
import gc
import random
import time
import shutil

import numpy as np
import torch
from scipy import sparse

import run_multimodal_n0_v2 as base
from multimodal_n0_data_v2 import read, require, prediction_record, sha
from multimodal_n0_model import batch_tensors, user_record, fit_scaler, seed_all, top20
from multimodal_images_common import atomic_json, atomic_npz, atomic_torch, marker, verify_marker
from multimodal_images_model import ImageRanker


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'].cpu())
    if state['cuda']: torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def evaluate(model, history, truth, cache, users, scaler, config, device, diag, log):
    model.eval(); started = last = time.perf_counter(); model.prepare_eval()
    users = np.asarray(users, np.int64); index = np.full(history.shape[0], -1, np.int64); index[users] = np.arange(len(users))
    top = np.full((len(users), 20), -1, np.int32); scores = np.zeros((len(users), 20), np.float32); done = 0
    with torch.no_grad():
        for block in read(cache / 'manifest.json')['blocks']:
            lo, hi = block['first_user'], block['first_user'] + block['users']
            active = np.flatnonzero(index[lo:hi] >= 0) + lo
            if not len(active): continue
            z = base.load_arrays(cache / block['file'])
            for first in range(0, len(active), config['training']['eval_user_batch_size']):
                batch = active[first:first + config['training']['eval_user_batch_size']]; records = []
                for user in batch:
                    sl = slice(z['offsets'][user - lo], z['offsets'][user - lo + 1])
                    records.append({'items': z['items'][sl], 'features': z['features'][sl]})
                tensors, offsets = batch_tensors(history, batch, records, scaler, device, config['training']['cf_standardized_clip'])
                logits = model(*tensors).cpu().numpy()
                for i, user in enumerate(batch):
                    sl = slice(offsets[i], offsets[i + 1]); top[index[user]], scores[index[user]] = top20(records[i]['items'], logits[sl])
                done += len(batch)
                if time.perf_counter() - last > 20:
                    log('evaluation_progress', users=done, total=len(users), seconds=round(time.perf_counter() - started, 1)); last = time.perf_counter()
    arrays, metric = prediction_record(top, scores, users, history, truth, diag['candidate_count'], diag['candidate_hits'])
    metric['evaluation_seconds'] = time.perf_counter() - started
    return arrays, metric


def train_arm(root, out, prepared, config, bank, arm, log, device=None, after_checkpoint=None):
    """Only full epochs commit; interrupted epochs restart from their saved RNG/optimizer state."""
    analysis = out / 'analysis' / arm; checkpoints = out / 'checkpoints' / arm
    analysis.mkdir(parents=True, exist_ok=True); checkpoints.mkdir(parents=True, exist_ok=True)
    if (analysis / 'complete.json').exists():
        verify_marker(analysis)
        checked = read(analysis / 'checkpoint.json'); require(sha(checkpoints / 'refit_final.pt') == checked['sha256'], 'Final checkpoint changed')
        log('arm_reused', arm=arm); return read(analysis / 'results.json')
    device = torch.device('cuda:0') if device is None else device
    users = base.load_arrays(prepared / 'analysis/users.npz'); train, dev = users['train_users'], users['dev_users']
    samples = base.load_arrays(prepared / 'cache/samples.npz')
    history = sparse.load_npz(prepared / 'cache/inner_fit.npz'); truth = sparse.load_npz(prepared / 'cache/inner_val.npz')
    diag = base.load_arrays(prepared / 'analysis/candidate_inner.npz')
    text = np.load(root / 'experiments/metadata_embeddings/item_minilm.npy', mmap_mode='r')
    resume_path = checkpoints / 'resume.pt'; resume = None
    if resume_path.exists():
        # Only our locally generated, source/config-locked run checkpoint is loaded.
        resume = torch.load(resume_path, map_location=device, weights_only=False)
        require(resume['arm'] == arm and resume['training'] == config['training'], 'Resume training contract differs')
    logs = resume['logs'] if resume else []; best_epoch = resume['best_epoch'] if resume else 0
    best_hits = resume['best_hits'] if resume else -1; stale = resume['stale'] if resume else 0

    def make_model(scaler):
        seed_all(config['training']['seed'])
        return ImageRanker(text, bank[0], bank[1], config['model'], arm, scaler['output_bias']).to(device)

    def commit(phase, epoch, model, optimizer, scaler):
        atomic_json(analysis / 'training_log.json', logs)
        atomic_torch(resume_path, {'arm': arm, 'training': config['training'], 'phase': phase, 'epoch': epoch,
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scaler': scaler, 'rng': rng_state(),
            'logs': logs, 'best_epoch': best_epoch, 'best_hits': best_hits, 'stale': stale})
        if after_checkpoint is not None: after_checkpoint(phase, epoch)

    if resume is None or resume['phase'] == 'development':
        scaler = fit_scaler(samples, train); atomic_json(analysis / 'scaler_development.json', scaler)
        model = make_model(scaler); optimizer = base.optimizer_for(model, config); first = 1
        if resume:
            require(scaler == resume['scaler'], 'Development scaler changed')
            model.load_state_dict(resume['model']); optimizer.load_state_dict(resume['optimizer']); restore_rng(resume['rng']); first = resume['epoch'] + 1
        atomic_json(analysis / 'model_contract.json', {'arm': arm, 'parameters': sum(p.numel() for p in model.parameters()),
            'history': 'inner_fit only; complete unordered histories', 'features': 'ID, frozen text/image, 13 CF',
            'difference_N1_N2': 'uniform versus user Q/K token weights; common V/output/score structure',
            'config': config['model'], 'frozen_buffers_have_no_grad': all(not b.requires_grad for b in model.buffers())})
        log('arm_training_start', arm=arm, first_epoch=first, device=str(device))
        for epoch in range(first, config['training']['max_epochs'] + 1):
            if stale >= config['training']['patience']: break
            record = base.train_epoch(model, optimizer, samples, history, train, scaler, config, device, epoch, log, 'development')
            arrays, metric = evaluate(model, history, truth, prepared / 'cache/inner', dev, scaler, config, device, diag, log)
            atomic_npz(analysis / f'dev_epoch_{epoch:02d}.npz', **arrays); record['dev'] = metric; logs.append(record)
            if metric['hits'] > best_hits:
                best_hits, best_epoch, stale = metric['hits'], epoch, 0
                atomic_torch(checkpoints / 'best_development.pt', model.state_dict())
            else: stale += 1
            commit('development', epoch, model, optimizer, scaler)
            log('dev_epoch_complete', arm=arm, **record)
        require(best_epoch > 0, 'No selected development epoch')
        del model, optimizer; gc.collect(); torch.cuda.empty_cache()
        resume = None
    atomic_json(analysis / 'epoch_selection.json', {'selected_epoch': best_epoch, 'dev_hits': best_hits,
        'criterion': 'maximum dev official Recall@20; earliest epoch wins ties', 'outer_used_for_epoch_selection': False})
    all_users = np.arange(history.shape[0], dtype=np.int32)
    scaler = fit_scaler(samples, all_users); atomic_json(analysis / 'scaler_refit.json', scaler)
    model = make_model(scaler); optimizer = base.optimizer_for(model, config); first = 1
    if resume:
        require(resume['phase'] == 'all_inner_refit' and scaler == resume['scaler'], 'Refit resume mismatch')
        model.load_state_dict(resume['model']); optimizer.load_state_dict(resume['optimizer']); restore_rng(resume['rng']); first = resume['epoch'] + 1
    for epoch in range(first, best_epoch + 1):
        record = base.train_epoch(model, optimizer, samples, history, all_users, scaler, config, device, epoch, log, 'all_inner_refit')
        logs.append(record); commit('all_inner_refit', epoch, model, optimizer, scaler); log('refit_epoch_complete', arm=arm, **record)
    atomic_torch(checkpoints / 'refit_final.pt', model.state_dict())
    del samples, optimizer, history, truth; gc.collect()
    history = sparse.load_npz(prepared / 'cache/outer_fit.npz'); truth = sparse.load_npz(prepared / 'cache/outer_val.npz')
    diag = base.load_arrays(prepared / 'analysis/candidate_outer.npz')
    arrays, metric = evaluate(model, history, truth, prepared / 'cache/outer', all_users, scaler, config, device, diag, log)
    atomic_npz(analysis / 'outer.npz', **arrays)
    model.load_state_dict(torch.load(checkpoints / 'refit_final.pt', map_location=device, weights_only=True))
    model._eval = None
    sample, _ = evaluate(model, history, truth, prepared / 'cache/outer', all_users[:32], scaler, config, device, diag, log)
    require(np.array_equal(sample['top20'], arrays['top20'][:32]) and np.array_equal(sample['scores'], arrays['scores'][:32]), 'Checkpoint reload differs')
    result = {'arm': arm, 'split': 'seed42', 'selected_epoch': best_epoch, 'metrics': metric,
              'reloaded_checkpoint_sample_identical': True, 'outer_role': 'previously exposed comparison holdout'}
    atomic_json(analysis / 'checkpoint.json', {'path': f'checkpoints/{arm}/refit_final.pt', 'sha256': sha(checkpoints / 'refit_final.pt')})
    atomic_json(analysis / 'results.json', result)
    marker(analysis); log('arm_complete', **result)
    del model; gc.collect(); torch.cuda.empty_cache()
    return result


def probe_training(root, prepared, config, probe_tokens, probe_mask, log):
    """One real-size training batch with repeated probe images; a mechanics/cost check only."""
    n = config['items']; device = torch.device('cuda:0')
    repeats = (n + len(probe_tokens) - 1) // len(probe_tokens)
    bank = torch.as_tensor(probe_tokens, device=device).repeat(repeats, 1, 1)[:n]
    mask = torch.as_tensor(probe_mask, device=device).repeat(repeats, 1)[:n]
    history = sparse.load_npz(prepared / 'cache/inner_fit.npz')
    samples = base.load_arrays(prepared / 'cache/samples.npz')
    users = base.load_arrays(prepared / 'analysis/users.npz')['train_users']
    batch = users[np.argsort(np.diff(history.indptr)[users])[-config['training']['user_batch_size']:]]
    text = np.load(root / 'experiments/metadata_embeddings/item_minilm.npy', mmap_mode='r')
    scaler = fit_scaler(samples, users)
    report = {}
    for arm in ['N1', 'N2']:
        seed_all(config['training']['seed']); started = time.perf_counter()
        model = ImageRanker(text, bank, mask, config['model'], arm, scaler['output_bias']).to(device)
        optimizer = base.optimizer_for(model, config)
        # Keep population normalization: do not call train_epoch with the subset as U_train.
        records = [user_record(samples, u) for u in batch]
        tensors, _ = batch_tensors(history, batch, records, scaler, device, config['training']['cf_standardized_clip'])
        labels = torch.as_tensor(np.concatenate([r['labels'] for r in records]), device=device, dtype=torch.float32)
        weights = torch.as_tensor(np.concatenate([r['weights'] for r in records]), device=device, dtype=torch.float32)
        logits = model(*tensors); loss, _ = base.weighted_loss(logits, labels, weights, len(users), len(batch), scaler['weight_sum'])
        require(torch.isfinite(loss).item(), 'Probe training nonfinite loss'); loss.backward()
        for name, param in model.named_parameters():
            require(param.grad is not None and torch.isfinite(param.grad).all().item(), 'Missing/nonfinite probe gradient: ' + name)
        require(all(b.grad is None for b in model.buffers()), 'Frozen image/text buffer received a gradient')
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['gradient_clip'], error_if_nonfinite=True); optimizer.step()
        model.eval()
        with torch.no_grad():
            uncached = model(*tensors); model.prepare_eval(); cached = model(*tensors)
            require(torch.allclose(uncached, cached, rtol=1e-4, atol=1e-5), 'Evaluation projection cache differs')
        report[arm] = {'seconds': time.perf_counter() - started, 'loss': float(loss), 'users': len(batch),
            'sample_pairs': len(labels), 'max_history': tensors[0].shape[1], 'cuda_peak_bytes': torch.cuda.max_memory_allocated(),
            'scope': 'repeated probe imagery and real history/sample shapes; not recommendation performance'}
        del model, optimizer, logits, loss, tensors, cached, uncached; gc.collect(); torch.cuda.empty_cache()
    del bank, mask; gc.collect(); torch.cuda.empty_cache()
    log('image_training_probe_passed', arms=report)
    return report
