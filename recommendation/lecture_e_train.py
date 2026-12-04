"""Fit LambdaRank per (candidate policy, feature set) and evaluate by streaming the outer pool.

The historical booster is also applied unchanged to every pool, so the candidate effect can be
read without any retraining, and on the old pool it must reproduce the stored Top-20 exactly.
"""
from __future__ import annotations

import gc
import time

import numpy as np

from multimodal_n0_data_v2 import prediction_record, read, require, sha
from multimodal_images_common import atomic_json, atomic_npz, marker, verify_marker
from lab_schedule import pause_point
from lgbm_ranker_training import (booster_summary, fit_booster, load_booster, rank_top20,
                                  save_booster, summarise_groups)
from lecture_e_features import BASELINE_WIDTH, Streamer, feature_names, load_training
from lecture_e_pools import OLD_SOURCE

FEATURE_SETS = {'f42': BASELINE_WIDTH, 'f54': len(feature_names())}


def columns(name):
    width = FEATURE_SETS[name]
    return slice(0, width)


def historical_booster(root, config, threads):
    path = root / config['historical']['booster']
    require(sha(path) == read(root / config['parent_lock'])['historical_booster_sha256'],
            'Historical LambdaRank booster changed')
    return load_booster(path, threads)


def train_arm(root, out, config, policy, feature_set, training_folder, log, gate):
    """One booster per cell of the policy by feature set grid; identical rows across feature sets."""
    arm = f'{policy}_{feature_set}'
    target = out / 'boosters' / arm
    if (target / 'complete.json').exists():
        verify_marker(target)
        log('booster_reused', arm=arm)
        return target
    target.mkdir(parents=True, exist_ok=True)
    pause_point(gate, f'train_{arm}')
    features, labels, weights, groups, manifest = load_training(training_folder)
    require(manifest['features'] == feature_names(), 'Training feature order differs')
    started = time.perf_counter()
    narrowed = features[:, columns(feature_set)]
    booster = fit_booster('lgbm_ranker', narrowed, labels, weights, groups, config['ranker'])
    path = target / 'booster.txt'
    save_booster(booster, path)
    summary = booster_summary(booster, 'lgbm_ranker', config['ranker'])
    atomic_json(target / 'booster.json', {
        **summary, 'arm': arm, 'policy': policy, 'feature_set': feature_set,
        'features': feature_names()[columns(feature_set)], 'feature_count': FEATURE_SETS[feature_set],
        'rows': int(len(labels)), 'positive_rows': int(labels.sum()),
        'queries': summarise_groups(groups, np.add.reduceat(labels.astype(np.int64),
                                                            np.r_[0, np.cumsum(groups)][:-1])),
        'training_manifest_sha256': sha(training_folder / 'manifest.json'),
        'sha256': sha(path), 'seconds': time.perf_counter() - started})
    marker(target)
    del features, narrowed, booster
    gc.collect()
    log('booster_ready', arm=arm, rows=int(len(labels)), positive_rows=int(labels.sum()),
        seconds=round(time.perf_counter() - started, 1))
    return target


def evaluate_policy(root, out, config, inputs, policy, pool_folder, banks, boosters, baseline, log, gate,
                    verify_frozen):
    """Stream the outer pool once and score every booster that applies to this policy."""
    target = out / 'predictions' / policy
    if (target / 'complete.json').exists():
        verify_marker(target)
        log('predictions_reused', policy=policy)
        return read(target / 'results.json')
    target.mkdir(parents=True, exist_ok=True)
    pause_point(gate, f'evaluate_{policy}')
    users, items = inputs['users'], inputs['items']
    history, truth = inputs['matrices']['outer_fit'], inputs['matrices']['outer_val']
    stream = Streamer(root, config, inputs, 'outer', policy, pool_folder, banks, log, verify_frozen,
                      cache=out / 'cache', evidence=out / 'analysis')
    tops = {arm: np.empty((users, 20), np.int32) for arm in boosters}
    scores = {arm: np.empty((users, 20), np.float32) for arm in boosters}
    new_only = {arm: np.zeros(users, np.int32) for arm in boosters}
    sizes = np.zeros(users, np.int32)
    pool_hits = np.zeros(users, np.int32)
    started = last = time.perf_counter()
    for batch in stream:
        lo = batch['first_user']
        offsets = np.r_[0, np.cumsum([len(pool) for pool in batch['pools']])].astype(np.int64)
        stacked = np.concatenate(batch['features'])
        predicted = {arm: booster.predict(stacked[:, :FEATURE_SETS[config['arms'][arm]['feature_set']]],
                                          num_threads=config['threads'])
                     for arm, booster in boosters.items()}
        for local, user in enumerate(range(lo, lo + batch['users'])):
            pool = batch['pools'][local]
            source = batch['sources'][local]
            piece = slice(int(offsets[local]), int(offsets[local + 1]))
            truth_items = truth.indices[truth.indptr[user]:truth.indptr[user + 1]]
            sizes[user] = len(pool)
            pool_hits[user] = int(np.isin(pool, truth_items).sum())
            for arm in boosters:
                values = predicted[arm][piece]
                order = np.lexsort((pool, -values))[:20]
                tops[arm][user] = pool[order]
                scores[arm][user] = values[order].astype(np.float32)
                new_only[arm][user] = int(np.isin(pool[order], truth_items).dot(
                    ((source[order] & OLD_SOURCE) == 0).astype(np.int64)))
        del stacked, predicted
        if time.perf_counter() - last > 20:
            last = time.perf_counter()
            log('evaluation_progress', policy=policy, users=lo + batch['users'], total=users,
                seconds=round(time.perf_counter() - started, 1))
    results = {}
    reference_top = baseline['top20']
    for arm in boosters:
        arrays, metric = prediction_record(tops[arm], scores[arm], np.arange(users), history, truth,
                                           sizes, pool_hits)
        gained = np.zeros(users, np.int32)
        lost = np.zeros(users, np.int32)
        for user in range(users):
            truth_items = truth.indices[truth.indptr[user]:truth.indptr[user + 1]]
            mine = np.intersect1d(tops[arm][user], truth_items)
            theirs = np.intersect1d(reference_top[user], truth_items)
            gained[user] = len(np.setdiff1d(mine, theirs))
            lost[user] = len(np.setdiff1d(theirs, mine))
        atomic_npz(target / f'{arm}.npz', **arrays, gained_vs_baseline=gained, lost_vs_baseline=lost,
                   hits_outside_old_pool=new_only[arm])
        results[arm] = {
            'arm': arm, 'policy': policy, 'feature_set': config['arms'][arm]['feature_set'],
            'booster': config['arms'][arm]['source'], 'metrics': metric,
            'decomposition': {
                'baseline': config['historical']['name'],
                'baseline_hits': int(baseline['hits'].sum()),
                'hits': metric['hits'], 'delta_hits': int(metric['hits'] - baseline['hits'].sum()),
                'truths_gained_vs_baseline': int(gained.sum()), 'truths_lost_vs_baseline': int(lost.sum()),
                'hits_on_items_outside_the_old_pool': int(new_only[arm].sum()),
                'users_better': int((gained > lost).sum()), 'users_worse': int((gained < lost).sum()),
                'identical_top20_users': int((tops[arm] == reference_top).all(axis=1).sum())},
            'candidate_pool': {'mean_candidates': float(sizes.mean()), 'candidate_hits': int(pool_hits.sum()),
                               'candidate_oracle20': float(np.minimum(20, pool_hits).sum()
                                                           / metric['official_denominator']),
                               'conversion_of_pool_truths': float(metric['hits'] / max(int(pool_hits.sum()), 1))}}
        log('arm_evaluated', **{k: v for k, v in results[arm].items() if k != 'candidate_pool'},
            official_recall20=metric['official_recall20'])
    atomic_json(target / 'results.json', {'policy': policy, 'arms': results,
                                          'verified_against_frozen_42': {
                                              'rows': stream.compared_rows,
                                              'max_absolute_difference': stream.cf_difference},
                                          'seconds': time.perf_counter() - started})
    marker(target)
    del stream, tops, scores
    gc.collect()
    return read(target / 'results.json')


def load_baseline(root, config, diagnostics_run):
    """The historical LambdaRank Top-20 on the old pool, verified against the locked copy."""
    path = root / 'experiments' / diagnostics_run / 'analysis/baseline_lambdarank.npz'
    lock = read(root / config['parent_lock'])
    require(sha(path) == lock['baseline_lambdarank_sha256'], 'Locked baseline predictions changed')
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
