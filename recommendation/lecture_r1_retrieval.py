"""Candidate retrieval study: equal-budget comparison, old-pool preservation and content diagnostics.

The official denominator always keeps every truth, including the ones no policy reaches.
Candidate oracle numbers are diagnostics computed with knowledge of the answers; they are an
upper bound for a policy, never an expected score.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from multimodal_n0_data_v2 import read, require, sha
from multimodal_images_common import atomic_json, atomic_npz
from lab_schedule import pause_point
from lecture_r1_data import retrieve


class Pools:
    """Flat per-user candidate lists: offsets into one items array, optional source scores."""

    def __init__(self, offsets, items, name, extra=None):
        self.offsets = np.asarray(offsets, np.int64)
        self.items = np.asarray(items, np.int32)
        self.name = name
        self.extra = extra
        require(self.offsets[0] == 0 and self.offsets[-1] == len(self.items), 'Pool offsets do not match items')

    @property
    def users(self):
        return len(self.offsets) - 1

    def row(self, index):
        return self.items[self.offsets[index]:self.offsets[index + 1]]

    def sizes(self):
        return np.diff(self.offsets).astype(np.int32)


def truth_keys(truth, items):
    users = np.repeat(np.arange(truth.shape[0], dtype=np.int64), np.diff(truth.indptr))
    return np.sort(users * items + truth.indices.astype(np.int64))


def membership(keys, users, candidates, items):
    probe = users.astype(np.int64) * items + candidates.astype(np.int64)
    position = np.searchsorted(keys, probe)
    np.clip(position, 0, len(keys) - 1, out=position)
    return keys[position] == probe


def pool_user_ids(pools):
    return np.repeat(np.arange(pools.users, dtype=np.int64), pools.sizes())


def diagnose(pools, truth, user_ids, items, baseline=None):
    """Coverage, oracle@20 and the gained/lost truths against a baseline policy."""
    keys = truth_keys(truth, items)
    flags = membership(keys, pool_user_ids(pools), pools.items, items)
    sizes = pools.sizes()
    hits = np.add.reduceat(flags.astype(np.int64), pools.offsets[:-1]) if len(flags) else np.zeros(pools.users, np.int64)
    hits = np.where(sizes > 0, hits, 0).astype(np.int32)
    counts = np.diff(truth.indptr).astype(np.int32)[user_ids]
    denominator = int(np.minimum(20, counts).sum())
    result = {'policy': pools.name, 'users': int(pools.users), 'mean_candidates': float(sizes.mean()),
              'min_candidates': int(sizes.min()), 'max_candidates': int(sizes.max()),
              'total_candidates': int(sizes.sum()), 'truth_count': int(counts.sum()),
              'candidate_hits': int(hits.sum()), 'official_denominator': denominator,
              'candidate_coverage': float(hits.sum() / counts.sum()),
              'candidate_oracle20': float(np.minimum(20, hits).sum() / denominator),
              'zero_hit_users': int((hits == 0).sum())}
    if baseline is not None:
        base_hits = baseline['per_user_hits']
        result.update(baseline=baseline['policy'],
                      truths_gained=int(np.maximum(hits - base_hits, 0).sum()),
                      truths_lost=int(np.maximum(base_hits - hits, 0).sum()),
                      net_truths=int(hits.sum() - base_hits.sum()),
                      candidate_cost=float(sizes.mean() - baseline['mean_candidates']))
    return {**result, 'per_user_hits': hits, 'per_user_sizes': sizes}


def strip(record):
    return {key: value for key, value in record.items() if not key.startswith('per_user_')}


def old_pools(root, config, parent, stage, reference, log):
    """Existing ItemKNN/EASE/content candidates exactly as the earlier runs stored them."""
    folder = parent / 'cache' / stage
    manifest = read(folder / 'manifest.json')
    require(manifest['features'][:13] == read(root / config['parent_lock'])['cf_features'], 'Old CF feature order differs')
    pieces, scores, counts = [], [], np.zeros(config['shape'][0], np.int32)
    for block in manifest['blocks']:
        path = folder / block['file']
        require(sha(path) == block['sha256'], f'Old candidate block changed: {path.name}')
        with np.load(path, allow_pickle=False) as data:
            first = int(data['first_user'])
            offsets = data['offsets']
            items = data['items']
            fused = data['features'][:, 10]
            for local in range(len(offsets) - 1):
                chunk = items[offsets[local]:offsets[local + 1]]
                require(np.all(np.diff(chunk) > 0), 'Old candidates are not sorted')
                counts[first + local] = len(chunk)
            pieces.append(items.astype(np.int32))
            scores.append(fused.astype(np.float32))
    require(counts.min() >= 20, 'Old pool has a user below 20 candidates')
    require(np.array_equal(counts, reference['candidate_count']), 'Old candidate counts differ from the locked diagnostics')
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    pools = Pools(offsets, np.concatenate(pieces), 'old_pool', extra=np.concatenate(scores))
    log('old_pools_loaded', stage=stage, mean_candidates=round(float(pools.sizes().mean()), 2))
    return pools


def within_user_rank(users, scores):
    """Dense 1-based rank inside each user, highest score first, lower item id breaking ties."""
    order = np.lexsort((np.arange(len(users)), -scores, users))
    ranked = np.empty(len(users), np.int64)
    sorted_users = users[order]
    starts = np.searchsorted(sorted_users, np.arange(sorted_users[-1] + 2), side='left')
    ranked[order] = np.arange(len(order)) - starts[sorted_users] + 1
    return ranked


def merge_sources(users_count, items, sources, budget=None):
    """Vectorized per-user union with reciprocal rank fusion and an optional budget cut."""
    keys = np.concatenate([row['users'] * items + row['items'].astype(np.int64) for row in sources])
    weights = np.concatenate([row['weights'] for row in sources])
    unique, inverse = np.unique(keys, return_inverse=True)
    fused = np.bincount(inverse, weights=weights, minlength=len(unique))
    owner = unique // items
    member = (unique % items).astype(np.int32)
    if budget is not None:
        order = np.lexsort((member, -fused, owner))
        sorted_owner = owner[order]
        starts = np.searchsorted(sorted_owner, np.arange(users_count + 1), side='left')
        position = np.arange(len(order)) - starts[sorted_owner]
        order = order[position < budget]
        owner, member = owner[order], member[order]
    final = np.lexsort((member, owner))
    owner, member = owner[final], member[final]
    counts = np.bincount(owner, minlength=users_count)
    return np.r_[0, np.cumsum(counts)].astype(np.int64), member


def build_policies(old, new_top, config, log):
    """Equal-budget policies and old-pool-preserving policies, reported separately."""
    budgets = list(config['retrieval_study']['budgets'])
    additions = list(config['retrieval_study']['preserve_old_additions'])
    fusion_k = int(config['retrieval_study'].get('fusion_k', 60))
    require(new_top.shape[1] >= max(budgets + additions), 'Retrieved width is smaller than the requested budgets')
    users_count = old.users
    old_users = pool_user_ids(old)
    old_source = {'users': old_users, 'items': old.items,
                  'weights': 1. / (fusion_k + within_user_rank(old_users, old.extra))}
    policies = {}
    for budget in budgets:
        items = new_top[:, :budget].astype(np.int32)
        policies[f'new_top{budget}'] = Pools(np.arange(users_count + 1, dtype=np.int64) * budget,
                                             items.reshape(-1), f'new_top{budget}')
    for budget in budgets:
        new_source = {'users': np.repeat(np.arange(users_count, dtype=np.int64), budget),
                      'items': new_top[:, :budget].reshape(-1),
                      'weights': np.tile(1. / (fusion_k + np.arange(1, budget + 1)), users_count)}
        offsets, items = merge_sources(users_count, config['items'], [old_source, new_source], budget)
        policies[f'rrf_top{budget}'] = Pools(offsets, items, f'rrf_top{budget}')
        log('policy_built', policy=f'rrf_top{budget}',
            mean_candidates=round(float(np.diff(offsets).mean()), 2))
    for addition in additions:
        new_source = {'users': np.repeat(np.arange(users_count, dtype=np.int64), addition),
                      'items': new_top[:, :addition].reshape(-1),
                      'weights': np.zeros(users_count * addition)}
        offsets, items = merge_sources(users_count, config['items'],
                                       [{**old_source, 'weights': np.zeros(len(old.items))}, new_source])
        policies[f'preserve_old_plus{addition}'] = Pools(offsets, items, f'preserve_old_plus{addition}')
        log('policy_built', policy=f'preserve_old_plus{addition}',
            mean_candidates=round(float(np.diff(offsets).mean()), 2))
    return policies


def content_profiles(bank, mask, matrix, users, budget, device, block=512):
    """Lecture L12 content profile: mean of the history item vectors, then cosine over the catalogue.

    Items without that feature family are skipped in the mean instead of pulling the profile
    towards zero, and the user's own history can never be returned as a candidate.
    """
    masked = np.asarray(bank, np.float32) * np.asarray(mask, np.float32)[:, None]
    table = torch.as_tensor(masked, device=device)
    users = np.asarray(users, np.int64)
    out = np.empty((len(users), budget), np.int32)
    for first in range(0, len(users), block):
        chunk = users[first:first + block]
        rows = matrix[chunk]
        totals = rows @ masked
        counts = np.maximum(rows @ np.asarray(mask, np.float32), 1.)[:, None]
        profile = torch.as_tensor(totals / counts, device=device)
        profile = profile / profile.norm(dim=1, keepdim=True).clamp_min(1e-12)
        scores = profile @ table.T
        coordinates = rows.tocoo()
        scores[torch.as_tensor(coordinates.row.astype(np.int64), device=device),
               torch.as_tensor(coordinates.col.astype(np.int64), device=device)] = -float('inf')
        _, indices = torch.sort(scores, dim=1, descending=True, stable=True)
        out[first:first + len(chunk)] = indices[:, :budget].to(torch.int32).cpu().numpy()
        del scores, profile
    del table
    return out


def neighbour_overlap(banks, matrix, config, device, log):
    """Do image, text and co-use neighbourhoods agree? Overlap alone is not a performance claim."""
    settings = config['retrieval_study']
    top = int(settings['neighbour_top'])
    sample = int(settings['neighbour_sample_items'])
    items = matrix.shape[1]
    rng = np.random.default_rng(config['training']['seed'])
    chosen = np.sort(rng.choice(items, size=min(sample, items), replace=False))
    neighbours = {}
    for name, (bank, mask) in banks.items():
        table = torch.as_tensor(np.asarray(bank, np.float32), device=device)
        table = table * torch.as_tensor(np.asarray(mask, np.float32), device=device)[:, None]
        table = table / table.norm(dim=1, keepdim=True).clamp_min(1e-12)
        rows = []
        for first in range(0, len(chosen), 512):
            block = chosen[first:first + 512]
            scores = table[torch.as_tensor(block.astype(np.int64), device=device)] @ table.T
            scores[torch.arange(len(block), device=device), torch.as_tensor(block.astype(np.int64), device=device)] = -float('inf')
            _, indices = torch.sort(scores, dim=1, descending=True, stable=True)
            rows.append(indices[:, :top].cpu().numpy())
            del scores
        neighbours[name] = np.concatenate(rows)
        del table
    gram = (matrix.T @ matrix).tocsr()
    gram.setdiag(0)
    gram.eliminate_zeros()
    frequency = np.asarray(matrix.sum(0)).ravel()
    behaviour = np.zeros((len(chosen), top), np.int64)
    for local, item in enumerate(chosen):
        row = gram[int(item)]
        if row.nnz == 0:
            behaviour[local] = -1
            continue
        weight = row.data / np.sqrt(np.maximum(frequency[item] * frequency[row.indices], 1e-12))
        order = np.lexsort((row.indices, -weight))[:top]
        picked = row.indices[order]
        behaviour[local, :len(picked)] = picked
        behaviour[local, len(picked):] = -1
    neighbours['co_use'] = behaviour
    names = sorted(neighbours)
    result = {'sampled_items': len(chosen), 'top': top, 'jaccard': {}, 'mean_shared': {},
              'items_without_co_use': int((behaviour[:, 0] == -1).sum())}
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            shared = []
            for row in range(len(chosen)):
                a = set(int(v) for v in neighbours[left][row] if v >= 0)
                b = set(int(v) for v in neighbours[right][row] if v >= 0)
                if not a or not b:
                    continue
                shared.append((len(a & b), len(a | b)))
            if shared:
                values = np.array(shared, float)
                result['jaccard'][f'{left}|{right}'] = float((values[:, 0] / values[:, 1]).mean())
                result['mean_shared'][f'{left}|{right}'] = float(values[:, 0].mean())
    log('neighbour_overlap_ready', **{'jaccard_' + key.replace('|', '_vs_'): round(value, 4)
                                      for key, value in result['jaccard'].items()})
    return result


def study(root, out, inputs, config, features, models, parent, reference, gate, log, device):
    """Stage B content diagnostics and the candidate policy comparison on the outer stage."""
    folder = out / 'analysis/retrieval'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'complete.json').exists():
        log('retrieval_study_reused')
        return read(folder / 'retrieval_study.json')
    pause_point(gate, 'retrieval_study', config['schedule'].get('minimum_free_seconds', {}).get('arm_start', 0))
    items = inputs['items']
    all_users = np.arange(inputs['users'], dtype=np.int64)
    history, truth = inputs['matrices']['outer_fit'], inputs['matrices']['outer_val']
    old = old_pools(root, config, parent, 'outer', reference, log)
    base = diagnose(old, truth, all_users, items)
    report = {'stage': 'outer', 'split': config['split'], 'baseline': strip(base), 'policies': {},
              'content_only': {}, 'budget_note': 'the old pool is smaller than the new budgets; actual sizes are reported',
              'scope': 'retrieval diagnostics only; no LambdaRank refit on the new pools in this package'}
    width = max(config['retrieval_study']['budgets'] + config['retrieval_study']['preserve_old_additions'])
    for arm, model in models.items():
        pause_point(gate, f'retrieval_{arm}')
        tops, _, seconds = retrieve(model, history, all_users, width, config, device, log, f'retrieval_{arm}')
        kept = int(config['retrieval_study'].get('returned_top', 100))
        atomic_npz(folder / f'retrieved_{arm}.npz', user_ids=all_users.astype(np.int32),
                   top=tops[:, :kept], returned_top=np.int32(kept), retrieved_width=np.int32(width))
        report['policies'][arm] = {'retrieval_seconds': seconds, 'width': int(width),
                                   'returned_top': kept, 'policies': {}}
        arrays = {'user_ids': all_users.astype(np.int32)}
        for name, pools in build_policies(old, tops, config, log).items():
            record = diagnose(pools, truth, all_users, items, base)
            arrays[f'{name}_hits'] = record['per_user_hits']
            arrays[f'{name}_sizes'] = record['per_user_sizes']
            report['policies'][arm]['policies'][name] = strip(record)
            log('policy_diagnosed', arm=arm, **{k: v for k, v in strip(record).items()
                                                if k in ['policy', 'mean_candidates', 'candidate_coverage',
                                                         'candidate_oracle20', 'truths_gained', 'truths_lost']})
        arrays['old_pool_hits'] = base['per_user_hits']
        arrays['old_pool_sizes'] = base['per_user_sizes']
        atomic_npz(folder / f'policy_hits_{arm}.npz', **arrays)
        del tops, arrays
    banks = {'image': features['image'], 'text': features['text']}
    for name, (bank, mask) in banks.items():
        for budget in config['retrieval_study']['content_only_budgets']:
            pause_point(gate, f'content_{name}_{budget}')
            started = time.perf_counter()
            tops = content_profiles(bank, mask, history, all_users, budget, device)
            pools = Pools(np.arange(len(all_users) + 1, dtype=np.int64) * budget, tops.reshape(-1),
                          f'{name}_profile_top{budget}')
            record = diagnose(pools, truth, all_users, items, base)
            report['content_only'][f'{name}_top{budget}'] = {**strip(record),
                                                             'seconds': time.perf_counter() - started}
            log('content_only_diagnosed', source=name, budget=budget,
                coverage=record['candidate_coverage'], gained=record['truths_gained'])
            del tops, pools
    report['neighbour_overlap'] = neighbour_overlap(banks, inputs['matrices']['inner_fit'], config, device, log)
    atomic_json(folder / 'retrieval_study.json', report)
    atomic_json(folder / 'complete.json', {'status': 'PASSED'})
    return report
