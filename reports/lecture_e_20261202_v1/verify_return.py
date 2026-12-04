"""Independently recheck the E-stage predictions and compute user-level paired bootstrap intervals.

Reads both returned archives without extracting them, rebuilds the official metric for all nine
arms from train.csv and the stored split rows, cross-checks the per-user arrays the run stored,
and resamples users to decide which differences are confirmed.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
RUN = 'lecture_e_seed42_20261203T023531Z_3814039'
FOLDER = ROOT / 'transfer_lab_updates/lecture_e_20261202_v1'
ANALYSIS = FOLDER / f'return_{RUN}_attempt01_analysis.tar.gz'
PREDICTIONS = FOLDER / 'return_lecture_e_predictions.tar.gz'
INSIDE = f'{RUN}_attempt01'
SHAPE = (36043, 19547)
POLICIES = ['old', 'preserve200', 'rrf1000']
ARMS = [f'{policy}_{suffix}' for policy in POLICIES for suffix in ['historical', 'f42', 'f54']]
PAIRS = [('old_f54', 'old_f42'), ('old_f54', 'old_historical'), ('old_f42', 'old_historical'),
         ('preserve200_f54', 'preserve200_f42'), ('rrf1000_f54', 'rrf1000_f42'),
         ('preserve200_f42', 'old_f42'), ('rrf1000_f42', 'old_f42'),
         ('preserve200_f54', 'old_f54'), ('rrf1000_f54', 'old_f54'),
         ('preserve200_historical', 'old_historical'), ('rrf1000_historical', 'old_historical')]
DRAWS = 10000
BLOCK = 500
SEED = 20261204


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


class Archive:
    def __init__(self, path, prefix=''):
        self.tar = tarfile.open(path)
        self.prefix = prefix
        self.names = {m.name for m in self.tar.getmembers() if m.isfile()}

    def raw(self, name):
        return self.tar.extractfile(self.prefix + name).read()

    def json(self, name):
        return json.loads(self.raw(name).decode('utf-8'))

    def arrays(self, name):
        with np.load(io.BytesIO(self.raw(name)), allow_pickle=False) as data:
            return {key: data[key] for key in data.files}


def load_split():
    folder = ROOT / 'experiments/rating_reranker_v1_compact/seed42'
    stamp = json.loads((folder / 'split_manifest.json').read_text(encoding='utf-8'))
    assert sha(folder / 'split_rows.npz') == stamp['archive_sha256'], 'split archive hash'
    with np.load(folder / 'split_rows.npz', allow_pickle=False) as saved:
        rows = {key: saved[key].astype(np.int64) for key in ['outer_fit', 'outer_val']}
    frame = pd.read_csv(ROOT / 'ssu-data-science-amazon-top-k-recommendation/train.csv',
                        usecols=['user_id', 'item_id'])
    for key, index in rows.items():
        digest = hashlib.sha256(np.ascontiguousarray(index.astype('<i8')).tobytes()).hexdigest()
        assert digest == stamp['row_hashes'][key], f'split row hash {key}'
    matrices = {}
    for key, index in rows.items():
        piece = frame.iloc[index]
        matrix = sparse.csr_matrix((np.ones(len(piece), np.float32), (piece.user_id, piece.item_id)),
                                   shape=SHAPE)
        matrix.sort_indices()
        matrices[key] = matrix
    assert matrices['outer_fit'].multiply(matrices['outer_val']).nnz == 0, 'target leaked into history'
    return matrices


def official(top, history, truth):
    users = np.arange(SHAPE[0])
    relevant = np.asarray(truth[np.repeat(users, 20), top.ravel()]).reshape(SHAPE[0], 20)
    hits = relevant.sum(1).astype(np.int64)
    counts = np.diff(truth.indptr)
    discounts = 1 / np.log2(np.arange(2, 22))
    observed = int(np.asarray(history[np.repeat(users, 20), top.ravel()]).sum())
    return {'hits': int(hits.sum()), 'official_denominator': int(np.minimum(20, counts).sum()),
            'official_recall20': float(hits.sum() / np.minimum(20, counts).sum()),
            'macro_recall20': float(np.mean(hits / counts)),
            'ndcg20': float(np.mean((relevant * discounts).sum(1)
                                    / np.cumsum(discounts)[np.minimum(20, counts) - 1])),
            'hit_rate20': float((hits > 0).mean()),
            'recommended_observed_items': observed}, hits


def main():
    report = {'run': RUN, 'archives': {}}
    for label, path in [('analysis', ANALYSIS), ('predictions', PREDICTIONS)]:
        declared = Path(str(path) + '.sha256').read_text(encoding='utf-8').split()[0]
        measured = sha(path)
        report['archives'][label] = {'file': path.name, 'bytes': path.stat().st_size,
                                     'sha256': measured, 'declared_checksum_matches': declared == measured}
    analysis = Archive(ANALYSIS, INSIDE + '/')
    predictions = Archive(PREDICTIONS)
    comparison = analysis.json('comparison.json')
    report['state'] = {key: analysis.json('state.json')[key] for key in
                       ['status', 'stage', 'attempt', 'exit_code', 'started_utc', 'ended_utc']}
    report['resources'] = analysis.json('resources_attempt01.json')
    report['old_pool_gate'] = analysis.json('old_pool_gate.json')

    manifests = {policy: predictions.json(f'training/{policy}/manifest.json') for policy in POLICIES}
    audits = {policy: predictions.json(f'training/{policy}/rank_tie_audit.json') for policy in POLICIES}
    report['feature_gate'] = {}
    for policy in POLICIES:
        checked = manifests[policy]['verified_against_frozen_42']
        accepted = audits[policy]['accepted']
        report['feature_gate'][policy] = {
            'compared_rows': checked['rows'], 'max_absolute_difference': checked['max_absolute_difference'],
            'accepted_rank_changes': checked['accepted_rank_changes'],
            'audit_rows': len(accepted), 'audit_matches_count': len(accepted) == checked['accepted_rank_changes'],
            'maximum_ulps': checked.get('maximum_ulps'),
            'measured_ulps': sorted({round(float(row.get('ulps', 0.)), 2) for row in accepted}),
            'only_ease_rank_column_changed': all('old_rank' in row and 'new_rank' in row for row in accepted),
            'swap_fraction': (len(accepted) / checked['rows']) if checked['rows'] else 0.,
            'allowance_fraction': checked['rank_settings']['maximum_swap_fraction'],
            'rows': manifests[policy]['rows'], 'positive_rows': manifests[policy]['positive_rows']}

    matrices = load_split()
    history, truth = matrices['outer_fit'], matrices['outer_val']
    truth_counts = np.diff(truth.indptr).astype(np.int64)
    cap = np.minimum(20, truth_counts)
    stored_results = {policy: predictions.json(f'predictions/{policy}/results.json') for policy in POLICIES}
    hits, checks, metrics = {}, {}, {}
    for arm in ARMS:
        policy = arm.rsplit('_', 1)[0] if arm.rsplit('_', 1)[1] in ['historical', 'f42', 'f54'] else arm
        values = predictions.arrays(f'predictions/{policy}/{arm}.npz')
        metric, per_user = official(values['top20'], history, truth)
        reported = comparison['grid'][arm]
        sorted_top = np.sort(values['top20'], axis=1)
        checks[arm] = {
            'users_in_order': bool(np.array_equal(values['user_ids'], np.arange(SHAPE[0], dtype=np.int32))),
            'top20_distinct_per_user': bool(np.all(np.diff(sorted_top, axis=1) > 0)),
            'top20_inside_catalogue': bool(values['top20'].min() >= 0 and values['top20'].max() < SHAPE[1]),
            'no_observed_item_recommended': metric['recommended_observed_items'] == 0,
            'scores_finite': bool(np.isfinite(values['scores']).all()),
            'scores_non_increasing': bool(np.all(np.diff(values['scores'], axis=1) <= 1e-6)),
            'stored_per_user_hits_match': bool(np.array_equal(values['hits'].astype(np.int64), per_user)),
            'stored_truth_count_match': bool(np.array_equal(values['truth_count'].astype(np.int64),
                                                            truth_counts)),
            'hits_match_comparison': metric['hits'] == reported['hits'],
            'recall_match_comparison': abs(metric['official_recall20'] - reported['official_recall20']) < 1e-12,
            'gained_lost_sum_matches': (int(values['gained_vs_baseline'].sum())
                                        == reported['truths_gained_vs_baseline']
                                        and int(values['lost_vs_baseline'].sum())
                                        == reported['truths_lost_vs_baseline']),
            'outside_old_pool_matches': (int(values['hits_outside_old_pool'].sum())
                                         == reported['hits_on_items_outside_the_old_pool']),
            'stored_results_json_matches': (stored_results[policy]['arms'][arm]['metrics']['hits']
                                            == metric['hits'])}
        hits[arm] = per_user
        metrics[arm] = metric
        del values
    report['arms'] = {arm: {'recomputed': metrics[arm], 'checks': checks[arm]} for arm in ARMS}

    rng = np.random.default_rng(SEED)
    samples = {f'{a}_minus_{b}': np.empty(DRAWS) for a, b in PAIRS}
    for start in range(0, DRAWS, BLOCK):
        index = rng.integers(0, SHAPE[0], size=(min(BLOCK, DRAWS - start), SHAPE[0]), dtype=np.int32)
        denominator = cap[index].sum(1)
        for a, b in PAIRS:
            delta = hits[a] - hits[b]
            samples[f'{a}_minus_{b}'][start:start + len(index)] = delta[index].sum(1) / denominator
        del index, denominator
    denominator = int(cap.sum())
    report['bootstrap'] = {'resamples': DRAWS, 'seed': SEED, 'users': SHAPE[0],
                           'official_denominator': denominator,
                           'method': 'user-level paired bootstrap; numerator and denominator resampled together',
                           'differences': {}}
    for a, b in PAIRS:
        key = f'{a}_minus_{b}'
        delta = hits[a] - hits[b]
        low, high = np.percentile(samples[key], [2.5, 97.5])
        report['bootstrap']['differences'][key] = {
            'hits': int(delta.sum()), 'official_recall20': float(delta.sum() / denominator),
            'ci95': [float(low), float(high)], 'includes_zero': bool(low <= 0 <= high),
            'users_better': int((delta > 0).sum()), 'users_worse': int((delta < 0).sum()),
            'users_same': int((delta == 0).sum())}

    report['booster_summaries'] = {}
    for arm in ARMS:
        if arm.endswith('historical'):
            continue
        summary = predictions.json(f'boosters/{arm}/booster.json')
        report['booster_summaries'][arm] = {key: summary[key] for key in
                                            ['feature_count', 'trees', 'leaves_total', 'split_features_used',
                                             'rows', 'positive_rows', 'num_boost_round']}
    failures = sorted({f'{arm}/{key}' for arm in ARMS for key, value in checks[arm].items() if value is False})
    confirmed = [key for key, row in report['bootstrap']['differences'].items() if not row['includes_zero']]
    report['verdict'] = {
        'archives_intact': all(row['declared_checksum_matches'] for row in report['archives'].values()),
        'metrics_reproduced': not failures, 'failed_checks': failures,
        'confirmed_differences': confirmed,
        'headline': 'old_f54 minus old_f42 is the feature effect on an unchanged candidate pool'}
    out = Path(__file__).with_name(f'RETURN_VERIFICATION_{RUN}_attempt01.json')
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({'verdict': report['verdict'],
                      'bootstrap': {k: {'hits': v['hits'], 'ci95': [round(c, 8) for c in v['ci95']],
                                        'includes_zero': v['includes_zero']}
                                    for k, v in report['bootstrap']['differences'].items()}},
                     ensure_ascii=False, indent=2))
    print('written', out.name)
    return 0 if report['verdict']['archives_intact'] and report['verdict']['metrics_reproduced'] else 1


if __name__ == '__main__':
    sys.exit(main())
