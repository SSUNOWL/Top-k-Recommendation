"""CPU ItemKNN experiments and checked Kaggle prediction export.

Only train user/item IDs are used. No review ordering or external data is used.
Run from any folder; defaults resolve relative to this script's project root.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy import sparse
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'ssu-data-science-amazon-top-k-recommendation'
RESULTS = ROOT / 'experiments' / 'itemknn'


@dataclass(frozen=True)
class Config:
    name: str
    neighbors: int = 200
    shrinkage: float = 10.0
    target_exponent: float = .5
    user_exponent: float = 0.0


BASELINE = Config('baseline_k200_s10')
GRID = [BASELINE,
        Config('cosine_k200_s0', shrinkage=0),
        Config('cosine_k100_s0', neighbors=100, shrinkage=0),
        Config('cosine_k400_s0', neighbors=400, shrinkage=0),
        Config('cosine_k200_s2', shrinkage=2),
        Config('cosine_k200_s25', shrinkage=25),
        Config('asymmetric_target03', target_exponent=.3),
        Config('asymmetric_target07', target_exponent=.7),
        Config('user_downweight05', shrinkage=0, user_exponent=.5),
        Config('user_downweight10', shrinkage=0, user_exponent=1.0)]


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_data(folder):
    folder = Path(folder)
    df = pd.read_csv(folder / 'train.csv', usecols=['user_id', 'item_id'], dtype=np.int32)
    test = pd.read_csv(folder / 'test.csv', dtype=np.int32)
    assert not df.isna().any().any()
    assert not df.duplicated(['user_id', 'item_id']).any()
    assert test.columns.tolist() == ['user_id'] and test.user_id.is_unique
    users, items = int(df.user_id.max())+1, int(df.item_id.max())+1
    assert np.array_equal(np.sort(df.user_id.unique()), np.arange(users))
    assert np.array_equal(np.sort(df.item_id.unique()), np.arange(items))
    assert set(test.user_id).issubset(set(df.user_id))
    return df, test, (users, items)


def matrix(df, shape):
    return sparse.csr_matrix((np.ones(len(df), dtype=np.float32),
                              (df.user_id, df.item_id)), shape=shape)


def split(df, shape, seed):
    """Exactly reproduces analysis/check_baselines.py's user-wise split."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(df), dtype=bool)
    for positions in df.groupby('user_id', sort=True).indices.values():
        n = min(len(positions)-1, max(1, int(np.floor(len(positions)*.1+.5))))
        if n:
            mask[rng.choice(positions, size=n, replace=False)] = True
    x, y = matrix(df.loc[~mask], shape), matrix(df.loc[mask], shape)
    assert x.multiply(y).nnz == 0
    assert np.all(np.diff(x.indptr)>0) and np.all(np.diff(y.indptr)>0)
    return x, y, np.flatnonzero(mask)


def gram_matrix(x, user_exponent):
    if user_exponent:
        scale = np.maximum(np.diff(x.indptr), 1).astype(np.float32)**(-user_exponent/2)
        weighted = x.multiply(scale[:, None]).tocsr()
        gram = (weighted.T @ weighted).tocsr()
    else:
        gram = (x.T @ x).tocsr()
    frequency = gram.diagonal().copy()
    gram.setdiag(0)
    gram.eliminate_zeros()
    gram.sort_indices()
    return gram, frequency


def fit_from_gram(gram, frequency, config):
    n_items = gram.shape[0]
    capacity = min(n_items*config.neighbors, gram.nnz)
    indices = np.empty(capacity, dtype=np.int32)
    values = np.empty(capacity, dtype=np.float32)
    indptr = np.zeros(n_items+1, dtype=np.int32)
    cursor = 0
    for source in range(n_items):
        lo, hi = gram.indptr[source:source+2]
        ids, co = gram.indices[lo:hi], gram.data[lo:hi]
        if config.target_exponent == .5:
            similarity = co / np.sqrt(frequency[source]*frequency[ids])
        else:
            similarity = co / (frequency[source]**(1-config.target_exponent)
                               * frequency[ids]**config.target_exponent)
        if config.shrinkage:
            similarity *= co/(co+config.shrinkage)
        if len(ids)>config.neighbors:
            selected = np.argpartition(similarity, -config.neighbors)[-config.neighbors:]
            ids, similarity = ids[selected], similarity[selected]
        end = cursor+len(ids)
        indices[cursor:end], values[cursor:end] = ids, similarity
        cursor = end
        indptr[source+1] = cursor
    weights = sparse.csr_matrix((values[:cursor], indices[:cursor], indptr), shape=gram.shape)
    weights.sort_indices()
    assert np.isfinite(weights.data).all() and (weights.data>=0).all()
    assert not weights.diagonal().any()
    return weights


def predict(x, weights, users=None, batch_size=256):
    """Batch full-catalog ranking. Mask only the supplied fitting matrix."""
    users = np.arange(x.shape[0]) if users is None else np.asarray(users)
    pop = np.asarray(x.sum(axis=0)).ravel()
    n_items = x.shape[1]
    tie_break = (pop/pop.max()*1e-8 + (n_items-np.arange(n_items))*1e-16).astype(np.float32)
    top = np.empty((len(users), 20), dtype=np.int32)
    for start in range(0, len(users), batch_size):
        stop = min(len(users), start+batch_size)
        xb = x[users[start:stop]]
        scores = (xb @ weights).toarray()
        scores += tie_break[None, :]
        rows, cols = xb.nonzero()
        scores[rows, cols] = -np.inf
        chosen = np.argpartition(scores, -20, axis=1)[:, -20:]
        chosen_scores = np.take_along_axis(scores, chosen, axis=1)
        order = np.argsort(-chosen_scores, axis=1, kind='stable')
        top[start:stop] = np.take_along_axis(chosen, order, axis=1)
    return top


def check_predictions(top, x, users=None):
    users = np.arange(x.shape[0]) if users is None else np.asarray(users)
    assert top.shape == (len(users), 20)
    assert top.dtype.kind in 'iu'
    assert (top>=0).all() and (top<x.shape[1]).all()
    assert np.all(np.diff(np.sort(top, axis=1), axis=1)>0)
    assert np.asarray(x[np.repeat(users, 20), top.ravel()]).sum() == 0


def evaluate(top, y, full_degrees):
    rows = np.repeat(np.arange(y.shape[0]), 20)
    hits = np.asarray(y[rows, top.ravel()]).reshape(-1, 20).sum(axis=1).astype(np.int32)
    denominator = np.minimum(20, np.diff(y.indptr))
    segments = {}
    for label, mask in [('history_12_14', full_degrees<=14),
                        ('history_15_24', (full_degrees>14)&(full_degrees<=24)),
                        ('history_25_plus', full_degrees>24)]:
        if denominator[mask].sum():
            segments[label] = float(hits[mask].sum()/denominator[mask].sum())
    return {'recall_at_20':float(hits.sum()/denominator.sum()), 'hits':int(hits.sum()),
            'denominator':int(denominator.sum()), 'users_with_hit':int((hits>0).sum()),
            'segments':segments}


def experiment(df, shape, configs, seed, out):
    start = time.perf_counter()
    x, y, val_indices = split(df, shape, seed)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out/f'validation_rows_seed{seed}.npy', val_indices)
    full_degrees = np.bincount(df.user_id, minlength=shape[0])
    results = []
    cached_exponent, gram, frequency = None, None, None
    for config in configs:
        one_start = time.perf_counter()
        if cached_exponent != config.user_exponent:
            gram, frequency = gram_matrix(x, config.user_exponent)
            cached_exponent = config.user_exponent
        weights = fit_from_gram(gram, frequency, config)
        top = predict(x, weights)
        check_predictions(top, x)
        result = {'config':asdict(config), 'seed':seed, **evaluate(top, y, full_degrees),
                  'seconds':round(time.perf_counter()-one_start, 3),
                  'rss_mib':round(psutil.Process().memory_info().rss/1024**2, 1)}
        results.append(result)
        np.save(out/f'predictions_seed{seed}_{config.name}.npy', top)
        save_json(out/f'results_seed{seed}.json', {
            'seed':seed, 'fitting_rows':int(x.nnz), 'validation_rows':int(y.nnz),
            'split':'per-user random 10%, round half up, at least one training row',
            'catalog_size':shape[1], 'evaluated_users':shape[0],
            'results':results, 'elapsed_seconds':round(time.perf_counter()-start,3)})
        print(json.dumps(result), flush=True)
        del weights, top
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['tune', 'confirm', 'predict'])
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--results-dir', type=Path, default=RESULTS)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'제출'/'submission_itemknn_v1.csv')
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    df, test, shape = read_data(args.data_dir)
    if args.stage == 'tune':
        results = experiment(df, shape, GRID, 42, args.results_dir/'tuning')
        best = sorted(results, key=lambda r:r['recall_at_20'], reverse=True)[:2]
        save_json(args.results_dir/'shortlist.json', [r['config'] for r in best])
    elif args.stage == 'confirm':
        shortlist = json.loads((args.results_dir/'shortlist.json').read_text(encoding='utf-8'))
        configs = [BASELINE]+[Config(**c) for c in shortlist if c['name']!=BASELINE.name]
        all_results = []
        for seed in [2026, 3407]:
            all_results.extend(experiment(df, shape, configs, seed, args.results_dir/'confirmation'))
        summary = []
        for config in configs:
            values = [r['recall_at_20'] for r in all_results if r['config']['name']==config.name]
            summary.append({'config':asdict(config), 'mean_recall':float(np.mean(values)),
                            'min_recall':float(min(values)), 'scores':values})
        summary.sort(key=lambda r:r['mean_recall'], reverse=True)
        save_json(args.results_dir/'confirmation_summary.json', summary)
        save_json(args.results_dir/'selected_config.json', summary[0]['config'])
        print('SELECTED', json.dumps(summary[0]), flush=True)
    else:
        config_file = args.config or args.results_dir/'selected_config.json'
        config = Config(**json.loads(config_file.read_text(encoding='utf-8')))
        x = matrix(df, shape)
        gram, frequency = gram_matrix(x, config.user_exponent)
        weights = fit_from_gram(gram, frequency, config)
        del gram
        top = predict(x, weights, test.user_id.to_numpy())
        check_predictions(top, x, test.user_id.to_numpy())
        if args.output.exists():
            raise FileExistsError(f'Choose a new output path; will not overwrite {args.output}')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['user_id', 'item_id'])
            for user, items in zip(test.user_id, top):
                writer.writerow([int(user), ' '.join(map(str, items))])
        # Reopen the saved artifact, not just the in-memory predictions.
        exported = pd.read_csv(args.output)
        assert exported.columns.tolist() == ['user_id', 'item_id']
        assert np.array_equal(exported.user_id.to_numpy(), test.user_id.to_numpy())
        saved_top = np.array([list(map(int, value.split())) for value in exported.item_id], dtype=np.int32)
        assert np.array_equal(saved_top, top)
        check_predictions(saved_top, x, test.user_id.to_numpy())
        manifest = {'config':asdict(config), 'training_rows':len(df), 'rows':len(test),
                    'recommendations_per_user':20, 'seen_items':0, 'duplicates':0,
                    'features':['train.user_id', 'train.item_id'],
                    'train_sha256':sha256(args.data_dir/'train.csv'),
                    'test_sha256':sha256(args.data_dir/'test.csv'),
                    'submission_sha256':sha256(args.output),
                    'python':platform.python_version(), 'numpy':np.__version__,
                    'submitted_to_kaggle':False}
        save_json(args.output.with_suffix('.manifest.json'), manifest)
        print('SAVED', str(args.output), json.dumps(manifest), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
