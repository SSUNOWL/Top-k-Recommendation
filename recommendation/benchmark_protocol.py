"""Immutable holdout membership and explicit, full-catalog ranking metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import itemknn as core


def array_hash(values):
    return hashlib.sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()


def load_split(df, shape, archive, manifest, seed):
    """Load stored row membership, never regenerate from the seed in a run."""
    if core.sha256(archive) != manifest['archive_sha256']:
        raise ValueError('Frozen split archive was modified')
    with np.load(archive, allow_pickle=False) as data:
        val = data[f'seed{seed}'].astype(np.int64)
    if len(val) == 0 or val.min() < 0 or val.max() >= len(df):
        raise ValueError('Invalid validation row indices')
    if not np.all(np.diff(val) > 0):
        raise ValueError('Validation row indices must be sorted and unique')
    mask = np.ones(len(df), dtype=bool)
    mask[val] = False
    fitting = np.flatnonzero(mask)
    record = manifest['splits'][str(seed)]
    if array_hash(val) != record['validation_rows_sha256'] or array_hash(fitting) != record['fitting_rows_sha256']:
        raise ValueError('Split membership hash mismatch')
    x, y = core.matrix(df.loc[mask], shape), core.matrix(df.iloc[val], shape)
    assert x.multiply(y).nnz == 0 and x.nnz + y.nnz == len(df)
    assert np.all(np.diff(x.indptr) > 0) and np.all(np.diff(y.indptr) > 0)
    return x, y, val


def prepare(config_path, destination):
    settings = json.loads(Path(config_path).read_text(encoding='utf-8'))
    destination = Path(destination)
    archive = destination/'validation_rows.npz'
    manifest_path = destination/'split_manifest.json'
    df, _, shape = core.read_data(core.DEFAULT_DATA)
    assert core.sha256(core.DEFAULT_DATA/'train.csv') == settings['train_sha256']
    assert core.sha256(core.DEFAULT_DATA/'item_meta.jsonl') == settings['metadata_sha256']
    if archive.exists() or manifest_path.exists():
        if not (archive.exists() and manifest_path.exists()):
            raise ValueError('Incomplete existing split artifacts; do not silently replace')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        assert manifest['protocol_config_sha256'] == core.sha256(config_path)
        for seed in settings['seeds']:
            load_split(df, shape, archive, manifest, seed)
        print('FROZEN_SPLITS_VERIFIED', manifest['archive_sha256'])
        return
    destination.mkdir(parents=True, exist_ok=True)
    arrays, records = {}, {}
    for seed in settings['seeds']:
        x, y, val = core.split(df, shape, seed)
        mask = np.ones(len(df), dtype=bool)
        mask[val] = False
        fitting = np.flatnonzero(mask)
        arrays[f'seed{seed}'] = val.astype(np.int32)
        np.save(destination/f'fitting_rows_seed{seed}.npy', fitting.astype(np.int32))
        records[str(seed)] = {
            'fitting_rows': int(x.nnz), 'validation_rows': int(y.nnz),
            'validation_fraction_actual': float(y.nnz/len(df)),
            'users': shape[0], 'catalog_items': shape[1],
            'official_denominator': int(np.minimum(20, np.diff(y.indptr)).sum()),
            'truth_count_min': int(np.diff(y.indptr).min()), 'truth_count_max': int(np.diff(y.indptr).max()),
            'items_absent_from_fitting': int((np.asarray(x.sum(axis=0)).ravel() == 0).sum()),
            'validation_rows_sha256': array_hash(val), 'fitting_rows_sha256': array_hash(fitting),
            'role': settings['prior_exposure'][str(seed)],
        }
        old = core.ROOT/f'experiments/candidate_expansion_v1_run2/results/validation_rows_seed{seed}.npy'
        if old.exists():
            assert np.array_equal(val, np.load(old)), 'Historical split changed'
            records[str(seed)]['historical_membership_identical'] = True
    np.savez_compressed(archive, **arrays)
    manifest = {
        'protocol_id': settings['protocol_id'], 'protocol_config_sha256': core.sha256(config_path),
        'train_sha256': settings['train_sha256'], 'archive_sha256': core.sha256(archive),
        'split_kind': settings['split_kind'], 'split_rule': settings['split_rule'],
        'splits': records,
        'pairwise_validation_row_overlap': {f'{a}_{b}': int(np.intersect1d(arrays[f'seed{a}'], arrays[f'seed{b}']).size)
                                            for a in settings['seeds'] for b in settings['seeds'] if a < b},
        'unique_validation_rows_across_five': int(np.unique(np.concatenate(list(arrays.values()))).size),
        'fitting_membership': 'exact complement of stored validation row indices; local fitting_rows_seed*.npy also exported',
        'labels': 'all supplied interactions irrespective of rating; no external labels',
    }
    core.save_json(manifest_path, manifest)
    core.save_json(core.ROOT/'reports/fixed_validation_split_manifest.json', manifest)
    for seed in settings['seeds']:
        load_split(df, shape, archive, manifest, seed)
    print(json.dumps(manifest, ensure_ascii=True), flush=True)


def metrics(top, y, x):
    """Official micro-capped Recall and conventional metrics kept separate."""
    core.check_predictions(top, x)
    n, k = top.shape
    relevant = np.asarray(y[np.repeat(np.arange(n), k), top.ravel()]).reshape(n, k)
    hits = relevant.sum(axis=1).astype(np.int32)
    counts = np.diff(y.indptr)
    assert np.all(counts > 0)
    discounts = 1.0/np.log2(np.arange(2, k+2))
    ideal = np.cumsum(discounts)[np.minimum(k, counts)-1]
    item_degree = np.asarray(x.sum(axis=0)).ravel()
    truth_items = y.indices
    hit_items = top[relevant.astype(bool)]
    tail = {}
    for label, lo, hi in [('1_10', 1, 10), ('11_20', 11, 20), ('21_50', 21, 50), ('51_plus', 51, np.inf)]:
        gt = int(((item_degree[truth_items] >= lo) & (item_degree[truth_items] <= hi)).sum())
        ht = int(((item_degree[hit_items] >= lo) & (item_degree[hit_items] <= hi)).sum())
        tail[label] = {'truth': gt, 'hits': ht, 'uncapped_micro_recall': ht/gt if gt else None}
    result = {
        'official_recall20': float(hits.sum()/np.minimum(k, counts).sum()),
        'micro_recall20_uncapped': float(hits.sum()/counts.sum()),
        'macro_recall20': float(np.mean(hits/counts)),
        'ndcg20': float(np.mean((relevant*discounts).sum(axis=1)/ideal)),
        'hit_rate20': float(np.mean(hits > 0)), 'precision20': float(hits.mean()/k),
        'hits': int(hits.sum()), 'truth_items': int(counts.sum()),
        'official_denominator': int(np.minimum(k, counts).sum()),
        'catalog_coverage20': float(np.unique(top).size/x.shape[1]),
        'recommended_item_degree_mean': float(item_degree[top].mean()), 'item_degree_segments': tail,
    }
    return result, hits


def candidate_stats(rows, y):
    counts, hits = [], []
    for u, ids in enumerate(rows):
        ids = np.asarray(ids)
        ids = ids[ids >= 0]
        assert len(ids) == len(np.unique(ids))
        counts.append(len(ids))
        hits.append(int(np.isin(ids, y.indices[y.indptr[u]:y.indptr[u+1]]).sum()))
    hits, counts = np.asarray(hits, dtype=np.int32), np.asarray(counts, dtype=np.int32)
    return {'mean_candidates': float(counts.mean()), 'min_candidates': int(counts.min()),
            'max_candidates': int(counts.max()), 'candidate_hits': int(hits.sum()),
            'candidate_recall_uncapped': float(hits.sum()/y.nnz),
            'oracle_official_recall20': float(np.minimum(hits, 20).sum()/np.minimum(20, np.diff(y.indptr)).sum())}, hits, counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=core.ROOT/'configs/fixed_validation_v1.json')
    parser.add_argument('--output', type=Path, default=core.ROOT/'experiments/fixed_validation_v1/splits')
    args = parser.parse_args()
    prepare(args.config, args.output)
