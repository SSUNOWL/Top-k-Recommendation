"""Strict CF validation with evidence for permutations within exact EASE score ties."""
import json
from pathlib import Path

import numpy as np

POLICY = 'exact_float32_ease_retrieval_ties_v1'
EASE_RANK = 7


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ease_tie_vector(x):
    # Same float32 expression as run_fixed_benchmark.batches; no new ranking rule.
    pop = np.asarray(x.sum(axis=0)).ravel()
    n = x.shape[1]
    return (pop / pop.max() * 1e-8 + (n - np.arange(n)) * 1e-16).astype(np.float32)


def ease_rank_context(items, raw_scores, tie):
    items = np.asarray(items)
    return {'items': items.copy(), 'scores': (raw_scores[items] + tie[items]).astype(np.float32)}


def reciprocal_rank(value):
    require(np.isfinite(value) and value > 0, 'EASE top100 membership changed')
    rank = int(np.rint(1.0 / float(value)))
    require(1 <= rank <= 100 and np.float32(1.0 / rank) == value, 'Invalid EASE reciprocal rank')
    return rank


def validate_cf(new, old, items, user, comparison, context=None, audit=None):
    """Allow only rank permutations supported by exactly equal current FP32 scores.

    The continuous-feature tolerances stay unchanged. Rank 0 transitions are
    rejected, as are near-ties, non-EASE rank differences and missing evidence.
    No feature, sample, label, weight or ranking is rewritten.
    """
    require(new.shape == old.shape == (len(items), 13), 'Invalid CF comparison shape')
    require(np.isfinite(new).all() and np.isfinite(old).all(), 'Nonfinite CF features')
    bad = ~np.isclose(new, old, **comparison)
    ordinary = bad.copy()
    ordinary[:, EASE_RANK] = False
    require(not ordinary.any(), 'Regenerated CF differs beyond locked tolerance outside EASE rank')
    changed = np.flatnonzero(new[:, EASE_RANK] != old[:, EASE_RANK])
    if not len(changed):
        return float(np.abs(new - old).max(initial=0))
    require(context is not None, 'EASE rank mismatch has no retrieval score evidence')
    ranked, scores = context['items'], context['scores']
    require(ranked.shape == scores.shape == (100,) and len(np.unique(ranked)) == 100,
            'Invalid EASE ranking evidence')
    require(scores.dtype == np.float32 and np.isfinite(scores).all() and np.all(scores[:-1] >= scores[1:]),
            'Invalid EASE retrieval scores')
    accepted = []
    for row in changed:
        before, after = reciprocal_rank(old[row, EASE_RANK]), reciprocal_rank(new[row, EASE_RANK])
        require(ranked[after - 1] == items[row], 'New EASE rank disagrees with retrieval list')
        first, last = min(before, after) - 1, max(before, after)
        require(np.all(scores[first:last] == scores[after - 1]),
                'EASE rank difference is not within an exact float32 retrieval tie')
        accepted.append({'user_id': int(user), 'item_id': int(items[row]), 'old_rank': before,
            'new_rank': after, 'retrieval_score': float(scores[after - 1]),
            'interval_items': ranked[first:last].astype(int).tolist(),
            'interval_ranks': [first + 1, last], 'old_ease_score': float(old[row, 1]),
            'new_ease_score': float(new[row, 1])})
    # Commit evidence only after every changed rank in this user's row set passes.
    if audit is not None:
        audit.extend(accepted)
    return float(np.abs(new - old).max(initial=0))


def save_failure(folder, c, f, pools, values, contexts, lo, comparison, error):
    """Persist the failing batch before the runner exports its FAILED report."""
    folder = Path(folder)
    selected = np.full((len(c['items']), 13), np.nan, np.float32)
    present = np.zeros(len(selected), bool)
    for local, (pool, value) in enumerate(zip(pools, values)):
        sl = slice(c['offsets'][local], c['offsets'][local + 1])
        ids = c['items'][sl]
        at = np.searchsorted(pool, ids)
        valid = at < len(pool)
        valid[valid] &= pool[at[valid]] == ids[valid]
        rows = c['offsets'][local] + np.flatnonzero(valid)
        selected[rows] = value[at[valid]]
        present[rows] = True
    users = np.repeat(np.arange(lo, lo + len(pools)), np.diff(c['offsets']))
    bad = ~np.isclose(selected, f['features'][:, :13], **comparison)
    np.savez_compressed(folder / 'failed_cf_block.npz', sample_users=users, sample_items=c['items'],
        sample_offsets=c['offsets'], labels=c['labels'], weights=c['weights'], sample_present=present,
        old_cf=f['features'][:, :13], new_cf=selected, outside_tolerance=bad,
        candidate_items=np.concatenate(pools), candidate_cf=np.concatenate(values),
        candidate_offsets=np.r_[0, np.cumsum([len(p) for p in pools])],
        ease100_items=np.stack([contexts[u]['items'] for u in range(lo, lo + len(pools))]),
        ease100_scores=np.stack([contexts[u]['scores'] for u in range(lo, lo + len(pools))]))
    record = {'policy': POLICY, 'first_user': lo, 'users': len(pools), 'error': str(error),
        'affected_users': np.unique(users[bad.any(axis=1)]).astype(int).tolist(),
        'outside_tolerance_per_column': bad.sum(axis=0).astype(int).tolist(),
        'missing_sample_items': int((~present).sum()), 'comparison': comparison}
    (folder / 'failed_cf_block.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
