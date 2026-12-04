"""Independently recheck the returned lecture_r1 analysis against the original data.

Reads members straight out of the .tar.gz so nothing has to be extracted to disk, rebuilds the
official metrics from train.csv and the saved split rows, and cross-checks the candidate study
against the per-user arrays and the previously locked old-pool diagnostics.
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
RUN = 'lecture_r1_seed42_20261201T161811Z_2483122'
ARCHIVE = ROOT / 'transfer_lab_updates/lecture_r1_20261202_v1' / f'return_{RUN}_attempt01_analysis.tar.gz'
INSIDE = f'{RUN}_attempt01'
OLD_DIAGNOSTICS = ROOT / 'lab_results/multimodal_42_seed42_20261126T121949Z_183663_attempt01/reference/candidate_outer.npz'
ARMS = ['R0', 'R1', 'R2', 'R3']
SHAPE = (36043, 19547)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


class Archive:
    def __init__(self, path):
        self.tar = tarfile.open(path)
        self.members = {m.name: m for m in self.tar.getmembers() if m.isfile()}

    def raw(self, name):
        return self.tar.extractfile(f'{INSIDE}/{name}').read()

    def json(self, name):
        return json.loads(self.raw(name).decode('utf-8'))

    def arrays(self, name):
        with np.load(io.BytesIO(self.raw(name)), allow_pickle=False) as data:
            return {key: data[key] for key in data.files}


def official(top, history, truth, users):
    """Competition metric: every truth stays in the denominator."""
    relevant = np.asarray(truth[np.repeat(users, 20), top.ravel()]).reshape(len(users), 20)
    hits = relevant.sum(1).astype(np.int64)
    counts = np.diff(truth.indptr)[users]
    discounts = 1 / np.log2(np.arange(2, 22))
    observed = int(np.asarray(history[np.repeat(users, 20), top.ravel()]).sum())
    return {'hits': int(hits.sum()), 'official_denominator': int(np.minimum(20, counts).sum()),
            'official_recall20': float(hits.sum() / np.minimum(20, counts).sum()),
            'macro_recall20': float(np.mean(hits / counts)),
            'uncapped_micro_recall': float(hits.sum() / counts.sum()),
            'ndcg20': float(np.mean((relevant * discounts).sum(1) / np.cumsum(discounts)[np.minimum(20, counts) - 1])),
            'hit_rate20': float((hits > 0).mean()), 'users': len(users),
            'recommended_observed_items': observed}, hits


def load_split():
    folder = ROOT / 'experiments/rating_reranker_v1_compact/seed42'
    stamp = json.loads((folder / 'split_manifest.json').read_text(encoding='utf-8'))
    assert sha(folder / 'split_rows.npz') == stamp['archive_sha256'], 'split archive hash'
    with np.load(folder / 'split_rows.npz', allow_pickle=False) as saved:
        rows = {key: saved[key].astype(np.int64) for key in
                ['inner_fit', 'inner_val', 'outer_fit', 'outer_val']}
    frame = pd.read_csv(ROOT / 'ssu-data-science-amazon-top-k-recommendation/train.csv',
                        usecols=['user_id', 'item_id', 'rating'])
    for key, index in rows.items():
        digest = hashlib.sha256(np.ascontiguousarray(index.astype('<i8')).tobytes()).hexdigest()
        assert digest == stamp['row_hashes'][key], f'split row hash {key}'
    assert np.array_equal(np.sort(np.r_[rows['outer_fit'], rows['outer_val']]), np.arange(len(frame)))
    assert np.array_equal(np.sort(np.r_[rows['inner_fit'], rows['inner_val']]), rows['outer_fit'])
    matrices = {}
    for key, index in rows.items():
        piece = frame.iloc[index]
        matrix = sparse.csr_matrix((np.ones(len(piece), np.float32), (piece.user_id, piece.item_id)), shape=SHAPE)
        matrix.sort_indices()
        assert np.all(matrix.data == 1) and np.all(np.diff(matrix.indptr) > 0), f'duplicate or empty user in {key}'
        matrices[key] = matrix
    assert matrices['outer_fit'].multiply(matrices['outer_val']).nnz == 0, 'outer target leaked into history'
    assert matrices['inner_fit'].multiply(matrices['inner_val']).nnz == 0, 'inner target leaked into history'
    return frame, rows, matrices


def main():
    report = {'run': RUN, 'attempt': 1, 'archive': {'path': str(ARCHIVE), 'bytes': ARCHIVE.stat().st_size,
                                                    'sha256': sha(ARCHIVE)}}
    declared = Path(str(ARCHIVE) + '.sha256').read_text(encoding='utf-8').split()[0]
    report['archive']['declared_checksum_matches'] = declared == report['archive']['sha256']
    archive = Archive(ARCHIVE)
    manifest = archive.json('artifact_manifest.json')
    bad = []
    for row in manifest['files']:
        name = f'{INSIDE}/{row["path"]}'
        member = archive.members.get(name)
        if member is None or member.size != row['bytes'] or hashlib.sha256(archive.raw(row['path'])).hexdigest() != row['sha256']:
            bad.append(row['path'])
    report['internal_manifest'] = {'files': len(manifest['files']), 'mismatched': bad}
    state = archive.json('state.json')
    report['state'] = {key: state[key] for key in ['status', 'stage', 'attempt', 'exit_code',
                                                   'started_utc', 'ended_utc']}
    report['resources'] = archive.json('resources_attempt01.json')
    sources = archive.json('source_manifest.json')
    local = []
    for row in sources['files']:
        path = ROOT / row['path']
        local.append({'path': row['path'], 'matches_local': path.is_file() and sha(path) == row['sha256']})
    report['source_snapshot'] = {'files': len(local),
                                 'differs_from_local': [row['path'] for row in local if not row['matches_local']]}

    frame, rows, matrices = load_split()
    users = archive.arrays('users.npz')
    contract = archive.json('split_contract.json')
    report['split'] = {'interactions': {key: int(value.nnz) for key, value in matrices.items()},
                       'reported': contract['interactions'],
                       'matches': {key: int(matrices[key].nnz) == contract['interactions'][key]
                                   for key in contract['interactions']},
                       'dev_users': int(len(users['dev_users'])),
                       'dev_users_sha256_matches':
                           hashlib.sha256(np.ascontiguousarray(users['dev_users']).tobytes()).hexdigest()
                           == contract['dev']['dev_users_sha256']}

    everyone = np.arange(SHAPE[0])
    recomputed, predictions = {}, {}
    for arm in ARMS:
        results = archive.json(f'{arm}/results.json')
        stored = archive.arrays(f'{arm}/outer.npz')
        metric, hits = official(stored['top20'], matrices['outer_fit'], matrices['outer_val'], everyone)
        sorted_top = np.sort(stored['top20'], axis=1)
        checks = {'users_as_expected': bool(np.array_equal(stored['user_ids'], everyone.astype(np.int32))),
                  'top20_distinct_per_user': bool(np.all(np.diff(sorted_top, axis=1) > 0)),
                  'top20_inside_catalogue': bool(stored['top20'].min() >= 0 and stored['top20'].max() < SHAPE[1]),
                  'no_observed_item_recommended': metric['recommended_observed_items'] == 0,
                  'scores_finite': bool(np.isfinite(stored['scores']).all()),
                  'scores_non_increasing': bool(np.all(np.diff(stored['scores'], axis=1) <= 1e-6)),
                  'stored_hits_match': bool(np.array_equal(stored['hits'].astype(np.int64), hits)),
                  'stored_truth_count_match': bool(np.array_equal(
                      stored['truth_count'], np.diff(matrices['outer_val'].indptr).astype(np.int32))),
                  'candidate_count_is_unobserved_catalogue': bool(np.array_equal(
                      stored['candidate_count'],
                      (SHAPE[1] - np.diff(matrices['outer_fit'].indptr)).astype(np.int32))),
                  'metrics_match_results_json': all(
                      abs(metric[key] - results['metrics'][key]) < 1e-12 if isinstance(metric[key], float)
                      else metric[key] == results['metrics'][key]
                      for key in ['hits', 'official_denominator', 'official_recall20', 'macro_recall20',
                                  'ndcg20', 'hit_rate20', 'users'])}
        development = []
        for epoch in range(1, 60):
            name = f'{arm}/dev_epoch_{epoch:02d}.npz'
            if f'{INSIDE}/{name}' not in archive.members:
                continue
            values = archive.arrays(name)
            dev_metric, dev_hits = official(values['top20'], matrices['inner_fit'], matrices['inner_val'],
                                            users['dev_users'].astype(np.int64))
            development.append({'epoch': epoch, 'hits': dev_metric['hits'],
                                'official_recall20': dev_metric['official_recall20'],
                                'users_are_dev_users': bool(np.array_equal(values['user_ids'],
                                                                           users['dev_users'])),
                                'stored_hits_match': bool(np.array_equal(values['hits'].astype(np.int64), dev_hits)),
                                'no_observed_item_recommended': dev_metric['recommended_observed_items'] == 0})
        selection = archive.json(f'{arm}/epoch_selection.json')
        best = max(development, key=lambda row: (row['hits'], -row['epoch']))
        checks['selected_epoch_is_best_dev'] = best['epoch'] == selection['selected_epoch']
        checks['selected_dev_hits_match'] = best['hits'] == selection['dev_hits']
        checks['dev_curve_matches_log'] = [row['hits'] for row in development] == \
                                          [row['hits'] for row in selection['dev_history']]
        recomputed[arm] = {'outer': metric, 'checks': checks, 'development_epochs': len(development),
                           'selected_epoch': selection['selected_epoch'],
                           'development_hits': [row['hits'] for row in development]}
        predictions[arm] = stored['top20']
        del stored
    report['arms'] = recomputed

    overlap = {}
    for left in ARMS:
        for right in ARMS:
            if left < right:
                shared = [len(np.intersect1d(predictions[left][u], predictions[right][u]))
                          for u in range(0, SHAPE[0], 7)]
                overlap[f'{left}|{right}'] = {'sampled_users': len(shared),
                                              'mean_shared_top20': float(np.mean(shared))}
    report['top20_overlap_sampled'] = overlap

    study = archive.json('retrieval/retrieval_study.json')
    old = np.load(OLD_DIAGNOSTICS, allow_pickle=False)
    base_hits = old['candidate_hits'].astype(np.int64)
    truth_counts = np.diff(matrices['outer_val'].indptr).astype(np.int64)
    denominator = int(np.minimum(20, truth_counts).sum())
    report['old_pool_cross_check'] = {
        'locked_source': str(OLD_DIAGNOSTICS.relative_to(ROOT)),
        'candidate_hits_locked': int(base_hits.sum()),
        'candidate_hits_reported': study['baseline']['candidate_hits'],
        'matches': int(base_hits.sum()) == study['baseline']['candidate_hits'],
        'oracle20_recomputed': float(np.minimum(20, base_hits).sum() / denominator),
        'oracle20_reported': study['baseline']['candidate_oracle20'],
        'coverage_recomputed': float(base_hits.sum() / truth_counts.sum()),
        'truth_count_matches': int(truth_counts.sum()) == study['baseline']['truth_count'],
        'locked_candidate_count_matches_reported_mean':
            abs(float(old['candidate_count'].mean()) - study['baseline']['mean_candidates']) < 1e-6}

    policies = {}
    for arm in ARMS:
        arrays = archive.arrays(f'retrieval/policy_hits_{arm}.npz')
        assert np.array_equal(arrays['old_pool_hits'].astype(np.int64), base_hits), 'old pool per-user hits differ'
        retrieved = archive.arrays(f'retrieval/retrieved_{arm}.npz')
        top = retrieved['top']
        prefix = np.asarray(matrices['outer_val'][np.repeat(everyone, top.shape[1]), top.ravel()]
                            ).reshape(SHAPE[0], top.shape[1]).sum(1).astype(np.int64)
        observed = int(np.asarray(matrices['outer_fit'][np.repeat(everyone, top.shape[1]), top.ravel()]).sum())
        rows_out = {}
        for name, reported in study['policies'][arm]['policies'].items():
            hits = arrays[f'{name}_hits'].astype(np.int64)
            sizes = arrays[f'{name}_sizes'].astype(np.int64)
            rows_out[name] = {
                'hits_sum_matches': int(hits.sum()) == reported['candidate_hits'],
                'coverage_recomputed': float(hits.sum() / truth_counts.sum()),
                'coverage_matches': abs(float(hits.sum() / truth_counts.sum())
                                        - reported['candidate_coverage']) < 1e-9,
                'oracle20_matches': abs(float(np.minimum(20, hits).sum() / denominator)
                                        - reported['candidate_oracle20']) < 1e-9,
                'mean_candidates_matches': abs(float(sizes.mean()) - reported['mean_candidates']) < 1e-6,
                'gained_matches': int(np.maximum(hits - base_hits, 0).sum()) == reported['truths_gained'],
                'lost_matches': int(np.maximum(base_hits - hits, 0).sum()) == reported['truths_lost'],
                'hits_never_exceed_pool_size': bool(np.all(hits <= sizes)),
                'returned_prefix_within_policy':
                    bool(np.all(prefix <= hits)) if name.startswith('new_top') else None}
        policies[arm] = {'policies': rows_out, 'returned_top_width': int(top.shape[1]),
                         'returned_prefix_hits': int(prefix.sum()),
                         'returned_prefix_has_no_observed_item': observed == 0,
                         'returned_top_distinct_per_user': bool(np.all(np.diff(np.sort(top, axis=1), axis=1) > 0))}
        del arrays, retrieved, top
    report['candidate_policies'] = policies
    report['content_only'] = {name: {'coverage': row['candidate_coverage'], 'oracle20': row['candidate_oracle20'],
                                     'gained': row['truths_gained'], 'lost': row['truths_lost']}
                              for name, row in study['content_only'].items()}
    report['neighbour_overlap'] = study['neighbour_overlap']

    lab = archive.json('prediction_verification.json')
    agree = []
    for arm in ARMS:
        reported = lab[f'{arm}/outer.npz']
        mine = recomputed[arm]['outer']
        agree.append(all(abs(reported[key] - mine[key]) < 1e-12 for key in
                         ['official_recall20', 'macro_recall20', 'ndcg20', 'hit_rate20'])
                     and reported['hits'] == mine['hits'])
    report['lab_recomputation_agrees'] = all(agree)

    probe = archive.json('siglip_probe.json')
    environment = archive.json('siglip_environment.json')
    report['encoder'] = {'model_id': environment['model_id'], 'dimension': environment['dimension'],
                         'parameters': environment['parameters'], 'readout': probe['readout'],
                         'repeat_cosine': probe['repeat']['cosine'],
                         'repeat_max_absolute_difference': probe['repeat']['max_absolute_difference'],
                         'pairwise_cosine': probe['pairwise_cosine'],
                         'weights': environment.get('weights'),
                         'versions': environment.get('versions')}
    features = archive.json('feature_contract.json')
    report['features'] = {'text': features['text'], 'signature': features['signature'],
                          'items_without_image': features['items_without_image'],
                          'items_without_text': features['items_without_text'],
                          'image_dimension': features['signature']['image_dimension']}
    report['not_verified_locally'] = [
        'SigLIP and Qwen caches, checkpoints and the full old candidate pools stay on the lab PC',
        'only the first returned_top retrieved items per user are in the archive, so policy pools '
        'above that width are checked through their per-user hit and size arrays',
        'no model was retrained and no GPU work was repeated locally']
    failures = sorted({key for arm in ARMS for key, value in recomputed[arm]['checks'].items() if value is False})
    report['verdict'] = {'archive_intact': report['archive']['declared_checksum_matches'] and not bad,
                         'metrics_reproduced': not failures and report['lab_recomputation_agrees'],
                         'failed_checks': failures,
                         'policy_failures': sorted({f'{arm}/{name}/{key}' for arm, block in policies.items()
                                                    for name, row in block['policies'].items()
                                                    for key, value in row.items() if value is False})}
    out = Path(__file__).with_name(f'RETURN_VERIFICATION_{RUN}_attempt01.json')
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({'verdict': report['verdict'], 'written': str(out)}, ensure_ascii=False, indent=2))
    return 0 if report['verdict']['archive_intact'] and report['verdict']['metrics_reproduced'] else 1


if __name__ == '__main__':
    sys.exit(main())
