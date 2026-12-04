"""Candidate pools for the ranking stage: the frozen old pool, and policies that extend it.

The retriever is never retrained here. The committed lecture_r1 checkpoints are reloaded, the
stage specific one (inner_fit trained for inner, outer_fit trained for outer) scores the whole
catalogue, and each pool keeps the retriever score and global rank of every candidate so the
ranker can tell an old candidate from a newly reached one.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from multimodal_n0_data_v2 import read, require, sha
from multimodal_images_common import atomic_json, atomic_npz, file_record, marker, verify_marker
from lab_schedule import pause_point
from lecture_r1_data import retrieve
from lecture_r1_model import BprArm, seed_all
from lecture_r1_retrieval import Pools, merge_sources, pool_user_ids, within_user_rank

OLD_SOURCE, NEW_SOURCE = 1, 2
STAGE_CHECKPOINT = {'inner': 'development_best', 'outer': 'outer_final'}


def load_retriever(root, config, parent, features, device):
    """Rebuild the chosen lecture_r1 arm and load one committed checkpoint by hash."""
    arm = config['retriever']['arm']
    training = read(parent / 'analysis/config_snapshot.json')['training']
    require(training['latent_dimension'] == config['retriever']['latent_dimension'],
            'Parent retriever dimension differs from this config')
    text, text_mask = features['text']
    image, image_mask = features['image']
    seed_all(training['seed'], training.get('deterministic_algorithms', 'warn_only'))
    model = BprArm(config['shape'][0], text, text_mask, image, image_mask, training, arm).to(device)
    stored = read(parent / 'analysis' / arm / 'checkpoint.json')
    locked = read(root / config['parent_lock'])['retriever_checkpoints']
    models = {}
    for stage, key in STAGE_CHECKPOINT.items():
        path = parent / stored[key]
        require(sha(path) == stored[key + '_sha256'] == locked[key], f'Retriever checkpoint changed: {key}')
        models[stage] = path
    return model, models, {'arm': arm, 'parent_run': parent.name, 'checkpoints': {k: str(v) for k, v in models.items()},
                           'retrained': False, 'training': training}


def old_pool_blocks(root, config, prepared, stage, reference, log):
    """Exactly the candidates the earlier runs stored, with their fused CF ranking score."""
    folder = prepared / 'cache' / stage
    manifest = read(folder / 'manifest.json')
    lock = read(root / config['parent_lock'])
    require(manifest['features'][:13] == lock['cf_features'], 'Old CF feature order differs')
    counts = np.zeros(config['shape'][0], np.int32)
    items, fused = [], []
    for block in manifest['blocks']:
        path = folder / block['file']
        require(sha(path) == block['sha256'], f'Old candidate block changed: {path.name}')
        with np.load(path, allow_pickle=False) as data:
            first = int(data['first_user'])
            offsets = data['offsets']
            for local in range(len(offsets) - 1):
                chunk = data['items'][offsets[local]:offsets[local + 1]]
                require(np.all(np.diff(chunk) > 0), 'Old candidates are not sorted')
                counts[first + local] = len(chunk)
            items.append(data['items'].astype(np.int32))
            fused.append(data['features'][:, 10].astype(np.float32))
    require(np.array_equal(counts, reference['candidate_count']), 'Old candidate counts differ from the locked diagnostics')
    pools = Pools(np.r_[0, np.cumsum(counts)].astype(np.int64), np.concatenate(items), 'old_pool',
                  extra=np.concatenate(fused))
    log('old_pool_loaded', stage=stage, mean_candidates=round(float(pools.sizes().mean()), 2))
    return pools


def policy_pools(old, retrieved, policy, config):
    """old: the frozen pool. retrieved: catalogue ranking of the retriever, best first."""
    users, items = old.users, config['items']
    fusion_k = int(config['policies']['fusion_k'])
    if policy['kind'] == 'old':
        return old.offsets, old.items
    if policy['kind'] == 'preserve':
        width = int(policy['added'])
        sources = [{'users': pool_user_ids(old), 'items': old.items, 'weights': np.zeros(len(old.items))},
                   {'users': np.repeat(np.arange(users, dtype=np.int64), width),
                    'items': retrieved[:, :width].reshape(-1), 'weights': np.zeros(users * width)}]
        return merge_sources(users, items, sources)
    require(policy['kind'] == 'rrf', f'Unknown policy kind {policy["kind"]!r}')
    budget = int(policy['budget'])
    old_users = pool_user_ids(old)
    sources = [{'users': old_users, 'items': old.items,
                'weights': 1. / (fusion_k + within_user_rank(old_users, old.extra))},
               {'users': np.repeat(np.arange(users, dtype=np.int64), budget),
                'items': retrieved[:, :budget].reshape(-1),
                'weights': np.tile(1. / (fusion_k + np.arange(1, budget + 1)), users)}]
    return merge_sources(users, items, sources, budget)


def build_stage(root, out, config, inputs, stage, prepared, reference, retriever, log, gate, device):
    """One resumable folder per (policy, stage) holding items, retriever score, rank and source."""
    model, checkpoints, info = retriever
    folder = out / 'pools' / stage
    folder.mkdir(parents=True, exist_ok=True)
    done = {}
    for name in config['policies']['arms']:
        target = folder / name
        if (target / 'complete.json').exists():
            verify_marker(target)
            done[name] = target
    if len(done) == len(config['policies']['arms']):
        log('pools_reused', stage=stage)
        return done
    pause_point(gate, f'pools_{stage}')
    old = old_pool_blocks(root, config, prepared, stage, reference, log)
    history = inputs['matrices'][f'{stage}_fit']
    model.load_state_dict(torch.load(checkpoints[stage], map_location=device, weights_only=True))
    # eval() alone keeps any cached item table, which would still hold the other stage's weights.
    model._table = None
    model.eval()
    width = int(config['policies']['retrieved_width'])
    started = time.perf_counter()
    tops, scores, seconds = retrieve(model, history, np.arange(inputs['users']), width, config, device, log,
                                     f'pools_{stage}')
    log('retrieved_for_pools', stage=stage, width=width, seconds=round(seconds, 1),
        checkpoint=STAGE_CHECKPOINT[stage])
    rank_of = np.zeros((inputs['users'], 0), np.int32)
    del rank_of
    table = model.build_table()
    bias, latent = table['bias'], table['latent']
    results = {}
    for name in config['policies']['arms']:
        if name in done:
            results[name] = done[name]
            continue
        pause_point(gate, f'pools_{stage}_{name}')
        policy = config['policies']['definitions'][name]
        offsets, items = policy_pools(old, tops, policy, config)
        sizes = np.diff(offsets)
        require(sizes.min() >= 20, f'Policy {name} left a user below 20 candidates')
        target = folder / name
        target.mkdir(parents=True, exist_ok=True)
        block = int(config['policies']['user_block'])
        blocks = []
        for lo in range(0, inputs['users'], block):
            hi = min(inputs['users'], lo + block)
            path = target / f'pool_{lo:05d}.npz'
            stamp = path.with_suffix('.json')
            if stamp.exists():
                record = read(stamp)
                require(sha(path) == record['sha256'] and record['first_user'] == lo, 'Pool block changed')
                blocks.append(record)
                continue
            local_offsets = (offsets[lo:hi + 1] - offsets[lo]).astype(np.int64)
            local_items = items[offsets[lo]:offsets[hi]].astype(np.int32)
            owner = np.repeat(np.arange(lo, hi, dtype=np.int64), np.diff(local_offsets))
            rank = np.zeros(len(local_items), np.int32)
            source = np.zeros(len(local_items), np.uint8)
            for index, user in enumerate(range(lo, hi)):
                piece = slice(int(local_offsets[index]), int(local_offsets[index + 1]))
                chunk = local_items[piece]
                order = np.argsort(tops[user])
                sorted_top = tops[user][order]
                position = np.clip(np.searchsorted(sorted_top, chunk), 0, width - 1)
                found = sorted_top[position] == chunk
                rank[piece] = np.where(found, order[position] + 1, 0)
                source[piece] = np.where(np.isin(chunk, old.row(user)), OLD_SOURCE, 0) \
                    | np.where(found, NEW_SOURCE, 0)
            require(np.all(source > 0), 'Candidate without a source')
            score = np.empty(len(local_items), np.float32)
            rows = int(config['policies']['score_row_chunk'])
            with torch.no_grad():
                for first in range(0, len(local_items), rows):
                    piece = slice(first, min(len(local_items), first + rows))
                    ids = torch.as_tensor(local_items[piece].astype(np.int64), device=device)
                    who = torch.as_tensor(owner[piece], device=device)
                    value = bias[ids] + (latent[ids] * model.user_latent.weight[who]).sum(-1)
                    if model.use_text:
                        value = value + (table['text'][ids] * model.user_text.weight[who]).sum(-1)
                    if model.use_image:
                        value = value + (table['image'][ids] * model.user_image.weight[who]).sum(-1)
                    score[piece] = value.float().cpu().numpy()
                    del ids, who, value
            atomic_npz(path, first_user=np.int32(lo), offsets=local_offsets.astype(np.int32),
                       items=local_items, retriever_score=score, retriever_rank=rank, source=source)
            record = {'file': path.name, 'first_user': lo, 'users': hi - lo, 'rows': int(local_offsets[-1]),
                      'sha256': sha(path)}
            atomic_json(stamp, record)
            blocks.append(record)
            if lo % (block * 8) == 0:
                log('pool_progress', stage=stage, policy=name, users=hi, total=inputs['users'],
                    seconds=round(time.perf_counter() - started, 1))
        truth = inputs['matrices'][f'{stage}_val']
        pools = Pools(offsets, items, name)
        from lecture_r1_retrieval import diagnose, strip
        base = diagnose(old, truth, np.arange(inputs['users']), config['items'])
        record = diagnose(pools, truth, np.arange(inputs['users']), config['items'], base)
        atomic_json(target / 'diagnostics.json', {**strip(record), 'stage': stage, 'policy_definition': policy,
                                                  'retriever': info, 'baseline': strip(base)})
        atomic_npz(target / 'per_user.npz', user_ids=np.arange(inputs['users'], dtype=np.int32),
                   hits=record['per_user_hits'], sizes=record['per_user_sizes'],
                   old_pool_hits=base['per_user_hits'], old_pool_sizes=base['per_user_sizes'])
        atomic_json(target / 'manifest.json', {'blocks': blocks, 'policy': name, 'stage': stage,
                                               'users': inputs['users']})
        marker(target)
        results[name] = target
        log('pool_ready', stage=stage, policy=name, mean_candidates=round(float(sizes.mean()), 2),
            coverage=record['candidate_coverage'], oracle20=record['candidate_oracle20'],
            gained=record['truths_gained'], lost=record['truths_lost'])
    atomic_json(out / 'analysis' / f'pools_{stage}.json',
                {name: read(path / 'diagnostics.json') for name, path in results.items()})
    del tops, scores
    return results


def load_pool_block(folder, record):
    with np.load(folder / record['file'], allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
