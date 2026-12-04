"""Resumable BPR training for one arm: development selection, outer refit, full-catalogue scoring.

Only whole epochs commit. A class-hour pause, a crash or a power loss resumes from the last
committed epoch with the same optimizer, sampler and random state.
"""
from __future__ import annotations

import gc
import random
import time

import numpy as np
import torch

from multimodal_n0_data_v2 import read, require, sha
from multimodal_images_common import atomic_json, atomic_npz, atomic_torch, marker, verify_marker
from lab_schedule import pause_point
from lecture_r1_data import PairSampler, full_catalogue_metrics
from lecture_r1_model import BprArm, bpr_loss, seed_all


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def optimizer_for(model, training):
    require(training['optimizer'] == 'Adam', 'Only Adam is wired in this package')
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=training['learning_rate'])


def run_epoch(model, optimizer, sampler, training, device, epoch, log, phase, arm):
    model.train()
    started = last = time.perf_counter()
    losses, penalties, steps, pairs = 0., 0., 0, 0
    total_batches = sampler.batches()
    for users, positives, negatives in sampler.epoch(epoch):
        user_tensor = torch.as_tensor(users, device=device)
        items = torch.as_tensor(np.concatenate([positives[:, None], negatives], axis=1), device=device)
        scores = model.score(user_tensor, items)
        loss = bpr_loss(scores[:, 0], scores[:, 1:])
        penalty = training['l2'] * model.row_penalty(user_tensor, items) / len(users)
        optimizer.zero_grad(set_to_none=True)
        (loss + penalty).backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], training['gradient_clip'])
        optimizer.step()
        losses += float(loss.detach())
        penalties += float(penalty.detach())
        steps += 1
        pairs += len(users) * negatives.shape[1]
        if time.perf_counter() - last > 20:
            last = time.perf_counter()
            log('train_progress', arm=arm, phase=phase, epoch=epoch, batch=steps, total=total_batches,
                mean_loss=round(losses / steps, 6), seconds=round(time.perf_counter() - started, 1))
    require(steps > 0, 'Empty training epoch')
    return {'arm': arm, 'phase': phase, 'epoch': epoch, 'steps': steps, 'comparison_pairs': pairs,
            'mean_loss': losses / steps, 'mean_penalty': penalties / steps,
            'seconds': time.perf_counter() - started}


def train_arm(root, out, inputs, config, features, arm, gate, log, device=None, after_epoch=None):
    analysis = out / 'analysis' / arm
    checkpoints = out / 'checkpoints' / arm
    analysis.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    if (analysis / 'complete.json').exists():
        verify_marker(analysis)
        stored = read(analysis / 'checkpoint.json')
        require(sha(checkpoints / 'outer_final.pt') == stored['outer_final_sha256'], 'Final checkpoint changed')
        log('arm_reused', arm=arm)
        return read(analysis / 'results.json')
    device = torch.device('cuda:0') if device is None else device
    training = config['training']
    text, text_mask = features['text']
    image, image_mask = features['image']
    matrices = inputs['matrices']
    floor = config['schedule'].get('minimum_free_seconds', {}).get('arm_start', 0)

    def make_model():
        seed_all(training['seed'], training.get('deterministic_algorithms', 'warn_only'))
        return BprArm(inputs['users'], text, text_mask, image, image_mask, training, arm).to(device)

    resume_path = checkpoints / 'resume.pt'
    resume = None
    if resume_path.exists():
        resume = torch.load(resume_path, map_location=device, weights_only=False)
        require(resume['arm'] == arm and resume['training'] == training, 'Resume training contract differs')
        require(resume['feature_signature'] == features['signature'], 'Frozen feature banks changed since the checkpoint')
    logs = resume['logs'] if resume else []
    best = resume['best'] if resume else {'epoch': 0, 'hits': -1, 'recall': 0., 'stale': 0}

    def commit(phase, epoch, model, optimizer):
        atomic_json(analysis / 'training_log.json', logs)
        atomic_torch(resume_path, {'arm': arm, 'training': training, 'phase': phase, 'epoch': epoch,
                                   'feature_signature': features['signature'], 'model': model.state_dict(),
                                   'optimizer': optimizer.state_dict(), 'rng': rng_state(), 'logs': logs,
                                   'best': best})
        if after_epoch is not None:
            after_epoch(phase, epoch)

    if resume is None or resume['phase'] == 'development':
        model = make_model()
        optimizer = optimizer_for(model, training)
        sampler = PairSampler(matrices['inner_fit'], training, training['seed'])
        first = 1
        if resume:
            model.load_state_dict(resume['model'])
            optimizer.load_state_dict(resume['optimizer'])
            restore_rng(resume['rng'])
            first = resume['epoch'] + 1
        atomic_json(analysis / 'model_contract.json', {
            **model.contract(training), 'history': f'{config["split"]} inner_fit interactions only',
            'training_positives': int(matrices['inner_fit'].nnz), 'sampler_batches_per_epoch': sampler.batches(),
            'selection': 'development users inner_val official Recall@20 over the whole catalogue'})
        log('arm_development_start', arm=arm, first_epoch=first, device=str(device),
            positives=int(matrices['inner_fit'].nnz), batches=sampler.batches())
        epoch_seconds = max((row['seconds'] for row in logs if row['phase'] == 'development'), default=0.)
        for epoch in range(first, training['max_epochs'] + 1):
            if best['stale'] >= training['patience']:
                break
            pause_point(gate, f'{arm}_development_epoch', max(floor, 1.6 * epoch_seconds))
            record = run_epoch(model, optimizer, sampler, training, device, epoch, log, 'development', arm)
            arrays, metric = full_catalogue_metrics(model, matrices['inner_fit'], matrices['inner_val'],
                                                    inputs['dev_users'], config, device, log, f'{arm}_dev')
            atomic_npz(analysis / f'dev_epoch_{epoch:02d}.npz', **arrays)
            record['dev'] = metric
            logs.append(record)
            epoch_seconds = max(epoch_seconds, record['seconds'] + metric['evaluation_seconds'])
            if metric['hits'] > best['hits']:
                best = {'epoch': epoch, 'hits': metric['hits'], 'recall': metric['official_recall20'], 'stale': 0}
                atomic_torch(checkpoints / 'development_best.pt', model.state_dict())
            else:
                best = {**best, 'stale': best['stale'] + 1}
            commit('development', epoch, model, optimizer)
            log('dev_epoch_complete', arm=arm, epoch=epoch, mean_loss=round(record['mean_loss'], 6),
                dev_hits=metric['hits'], dev_recall20=metric['official_recall20'], best_epoch=best['epoch'],
                stale=best['stale'], seconds=round(record['seconds'], 1))
        require(best['epoch'] > 0, 'No selected development epoch')
        del model, optimizer, sampler
        gc.collect()
        torch.cuda.empty_cache()
        resume = None
    atomic_json(analysis / 'epoch_selection.json', {
        'selected_epoch': best['epoch'], 'dev_hits': best['hits'], 'dev_official_recall20': best['recall'],
        'criterion': 'maximum development official Recall@20; earliest epoch wins ties',
        'outer_used_for_epoch_selection': False, 'max_epochs': training['max_epochs'],
        'patience': training['patience'],
        'dev_history': [{'epoch': row['epoch'], 'hits': row['dev']['hits'],
                         'official_recall20': row['dev']['official_recall20'], 'mean_loss': row['mean_loss']}
                        for row in logs if row['phase'] == 'development']})

    model = make_model()
    optimizer = optimizer_for(model, training)
    sampler = PairSampler(matrices['outer_fit'], training, training['seed'])
    first = 1
    if resume:
        require(resume['phase'] == 'outer_fit_refit', 'Unexpected resume phase')
        model.load_state_dict(resume['model'])
        optimizer.load_state_dict(resume['optimizer'])
        restore_rng(resume['rng'])
        first = resume['epoch'] + 1
    epoch_seconds = max((row['seconds'] for row in logs if row['phase'] == 'outer_fit_refit'), default=0.)
    for epoch in range(first, best['epoch'] + 1):
        pause_point(gate, f'{arm}_outer_epoch', max(floor, 1.6 * epoch_seconds))
        record = run_epoch(model, optimizer, sampler, training, device, epoch, log, 'outer_fit_refit', arm)
        logs.append(record)
        epoch_seconds = max(epoch_seconds, record['seconds'])
        commit('outer_fit_refit', epoch, model, optimizer)
        log('outer_epoch_complete', arm=arm, epoch=epoch, total=best['epoch'],
            mean_loss=round(record['mean_loss'], 6), seconds=round(record['seconds'], 1))
    atomic_torch(checkpoints / 'outer_final.pt', model.state_dict())
    arrays, metric = full_catalogue_metrics(model, matrices['outer_fit'], matrices['outer_val'],
                                            np.arange(inputs['users']), config, device, log, f'{arm}_outer')
    atomic_npz(analysis / 'outer.npz', **arrays)

    sampled = min(64, inputs['users'])
    reloaded = make_model()
    reloaded.load_state_dict(torch.load(checkpoints / 'outer_final.pt', map_location=device, weights_only=True))
    sample, _ = full_catalogue_metrics(reloaded, matrices['outer_fit'], matrices['outer_val'],
                                       np.arange(sampled), config, device, None, f'{arm}_reload')
    require(np.array_equal(sample['top20'], arrays['top20'][:sampled]), 'Checkpoint reload predicts differently')
    del reloaded
    result = {'arm': arm, 'split': config['split'], 'selected_epoch': best['epoch'],
              'development': {'hits': best['hits'], 'official_recall20': best['recall'],
                              'users': len(inputs['dev_users'])},
              'metrics': metric, 'reloaded_checkpoint_sample_identical': True,
              'outer_role': 'previously exposed comparison holdout, not an independent final test',
              'retriever_training': {'development': 'inner_fit', 'final': 'outer_fit'},
              'schedule_pause_seconds': round(gate.paused_seconds, 1) if gate is not None else 0.}
    atomic_json(analysis / 'checkpoint.json', {
        'development_best': f'checkpoints/{arm}/development_best.pt',
        'development_best_sha256': sha(checkpoints / 'development_best.pt'),
        'outer_final': f'checkpoints/{arm}/outer_final.pt',
        'outer_final_sha256': sha(checkpoints / 'outer_final.pt')})
    atomic_json(analysis / 'results.json', result)
    marker(analysis)
    log('arm_complete', **{k: v for k, v in result.items() if k != 'metrics'},
        official_recall20=metric['official_recall20'], hits=metric['hits'])
    del model, optimizer, sampler
    gc.collect()
    torch.cuda.empty_cache()
    return result


def load_arm_model(out, inputs, config, features, arm, which, device):
    """Rebuild an arm and load one of its committed checkpoints for the retrieval study."""
    text, text_mask = features['text']
    image, image_mask = features['image']
    seed_all(config['training']['seed'], config['training'].get('deterministic_algorithms', 'warn_only'))
    model = BprArm(inputs['users'], text, text_mask, image, image_mask, config['training'], arm).to(device)
    stored = read(out / 'analysis' / arm / 'checkpoint.json')
    path = out / stored[which]
    require(sha(path) == stored[which + '_sha256'], 'Checkpoint changed since it was committed')
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model
