"""Independently replay the sample alignment, saved models, metrics and paired intervals.

Nothing here reuses the run's in-memory state: samples are streamed again from
the frozen batches, user groups are rebuilt from the original sample offsets,
the stored boosters are reloaded from their text files and rescored on the saved
audit batch, and every reported metric, segment, diagnostic and bootstrap
interval is recomputed from the persisted predictions.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import platform
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import narwhals
import numba
import numpy as np
import pandas as pd
from scipy import sparse
import scipy
import sklearn
from threadpoolctl import threadpool_limits
import torch

import itemknn as core
import run_itemset_reranker as base
import run_review_relation as frozen
from benchmark_protocol import array_hash, metrics
from itemset_tree_inference import NumericTreeInference
from lgbm_ranker_training import (booster_params, digest, load_booster, rank_top20, read,
                                  summarise_groups, weight_semantics)
from run_lgbm_ranker import ARMS, NEW_ARMS, query_segments, swap_diagnostics


def replay_samples(parent_split, sample_split, details, x, y):
    """Stream every sampled row again and rebuild the user query boundaries."""
    manifest = read(parent_split/'training/manifest.json')
    reference = read(sample_split/'training/manifest.json')
    assert core.sha256(parent_split/'training/manifest.json') == details['training_manifest_sha256']
    assert core.sha256(sample_split/'training/manifest.json') == details['sample_manifest_sha256']
    assert manifest['features'] == frozen.FEATURE_NAMES
    assert {key:value for key, value in manifest.items() if key != 'blocks'} == details['samples']
    streams = {name:hashlib.sha256() for name in ['features', 'labels', 'weights', 'groups']}
    lengths, positives, users, rows = [], [], 0, 0
    last_log = time.perf_counter()
    for block, origin in zip(manifest['blocks'], reference['blocks']):
        assert block['file'] == origin['file'] and block['parent_sample_sha256'] == origin['sha256']
        path, source = parent_split/'training'/block['file'], sample_split/'training'/origin['file']
        assert core.sha256(path) == block['sha256'] and core.sha256(source) == origin['sha256']
        with np.load(path, allow_pickle=False) as saved, np.load(source, allow_pickle=False) as first:
            values, labels, weights = saved['features'], saved['labels'], saved['weights']
            assert values.dtype == np.float32 and values.shape == (block['rows'], len(frozen.FEATURE_NAMES))
            assert digest(values) == block['features_sha256'] and np.isfinite(values).all()
            np.testing.assert_array_equal(labels, first['labels'])
            np.testing.assert_array_equal(weights, first['weights'])
            offsets, ids = first['offsets'], first['items']
            assert int(first['first_user']) == users
            assert offsets[0] == 0 and offsets[-1] == block['rows']
            for local in range(len(offsets)-1):
                user = users+local
                lo, hi = offsets[local:local+2]
                items = ids[lo:hi]
                assert np.all(np.diff(items) > 0) and x[user][:, items].nnz == 0
                truth = y[user][:, items].toarray().ravel().astype(bool)
                np.testing.assert_array_equal(truth, labels[lo:hi].astype(bool))
                assert np.all(weights[lo:hi][truth] == 1)
                np.testing.assert_allclose(weights[lo:hi][~truth].sum(dtype=np.float64),
                                           first['negative_pool_counts'][local], rtol=1e-6)
            streams['features'].update(np.ascontiguousarray(values).tobytes())
            streams['labels'].update(np.ascontiguousarray(labels, np.int32).tobytes())
            streams['weights'].update(np.ascontiguousarray(weights, np.float64).tobytes())
            lengths.append(np.diff(offsets.astype(np.int64)))
            positives.append(np.add.reduceat(labels.astype(np.int64), offsets[:-1]))
            users += len(offsets)-1
            rows += block['rows']
        if time.perf_counter()-last_log > 30:
            base.log('lgbm_audit_sample_progress', split=parent_split.name, users=users)
            last_log = time.perf_counter()
    lengths, positives = np.concatenate(lengths), np.concatenate(positives)
    streams['groups'].update(lengths.tobytes())
    assert users == x.shape[0] and rows == manifest['sampled_rows']
    assert int(lengths.sum()) == rows and int(positives.sum()) == manifest['positive_rows']
    for name, key in [('features', 'features_sha256'), ('labels', 'labels_sha256'),
                      ('weights', 'weights_sha256'), ('groups', 'group_lengths_sha256')]:
        assert streams[name].hexdigest() == details[key], f'Streamed {name} differ from the run'
    assert details['row_weights'] == weight_semantics()
    return {'blocks':len(manifest['blocks']), 'rows':rows, 'users':users,
            'positive_rows':int(positives.sum()), 'queries':int(len(lengths)),
            'queries_without_positive':int((positives == 0).sum()),
            'all_sample_rows_labels_weights_streamed_again':True,
            'all_user_group_boundaries_rebuilt_from_sample_offsets':True,
            'all_labels_match_inner_holdout_lookup':True,
            'all_negative_weights_match_inverse_sampling_probability':True,
            'all_sampled_items_unseen_and_sorted':True}, lengths, positives


def replay_models(folder, parent_split, config, details):
    checks = {}
    for arm in NEW_ARMS:
        path = folder/f'{arm}.txt'
        record = details['training']['models'][arm]
        assert core.sha256(path) == record['file_sha256']
        booster = load_booster(path)
        assert booster.num_trees() == record['trees']
        text = booster.model_to_string()
        assert hashlib.sha256(text.encode('utf-8')).hexdigest() == record['model_string_sha256']
        assert record['parameters'] == booster_params(config, arm)
        assert record['parameters']['objective'] == ('binary' if arm == 'lgbm_binary' else 'lambdarank')
        assert record['num_boost_round'] == config['num_boost_round']
        assert booster.num_feature() == len(frozen.FEATURE_NAMES)
        checks[arm] = {'trees':booster.num_trees(), 'model_string_sha256_matches':True}
        del booster
    control_path = parent_split/'reviews_relations.joblib'
    bundle = joblib.load(control_path)
    assert bundle['arm'] == 'reviews_relations' and bundle['features'] == frozen.FEATURE_NAMES
    for key, value in config['hgb_control_parameters'].items():
        assert bundle['model'].get_params()[key] == value
    checks['hgb_control'] = {'frozen_model_sha256':core.sha256(control_path),
                             'parameters_match_recorded_control':True}
    return checks


def replay_audit_batch(folder, parent_split, details, threads):
    """Rescore the saved first evaluation batch from the stored models alone."""
    path = folder/'audit_first_batch.npz'
    assert core.sha256(path) == details['audit_sample_sha256']
    bundle = joblib.load(parent_split/'reviews_relations.joblib')
    engine = NumericTreeInference(bundle['model'])
    with np.load(path, allow_pickle=False) as saved:
        features, offsets, items = saved['features'], saved['offsets'], saved['items']
        first = int(saved['first_user'])
        stored = {arm:saved[f'scores_{arm}'] for arm in ARMS}
    assert first == 0 and features.dtype == np.float32
    assert offsets[0] == 0 and offsets[-1] == len(features) == len(items)
    scores = {'hgb_control':engine.predict(features)}
    np.testing.assert_array_equal(scores['hgb_control'], bundle['model'].predict_proba(features)[:, 1])
    for arm in NEW_ARMS:
        booster = load_booster(folder/f'{arm}.txt', threads)
        scores[arm] = booster.predict(features, num_threads=threads)
        del booster
    users = len(offsets)-1
    for arm in ARMS:
        np.testing.assert_array_equal(scores[arm], stored[arm])
        with np.load(folder/f'predictions_{arm}.npz', allow_pickle=False) as saved:
            expected = saved['top20'][:users]
        for local in range(users):
            pool = items[offsets[local]:offsets[local+1]].astype(np.int64)
            top = rank_top20(pool, scores[arm][offsets[local]:offsets[local+1]])
            np.testing.assert_array_equal(top, expected[local])
    return {'users':users, 'rows':int(len(features)),
            'all_three_arms_rescored_from_saved_models':True,
            'recomputed_top20_matches_stored_predictions':True}


def replay_predictions(folder, parent_split, details, x, y, positives, training_config):
    tops, hits = {}, {}
    for arm in ARMS:
        artifact = details['predictions'][arm]
        path = folder/artifact['file']
        assert core.sha256(path) == artifact['sha256']
        with np.load(path, allow_pickle=False) as saved:
            tops[arm] = saved['top20']
            core.check_predictions(tops[arm], x)
            measured, hits[arm] = metrics(tops[arm], y, x)
            measured['training_query_segments'] = query_segments(hits[arm], y, positives)
            assert measured == details['metrics'][arm], f'Recomputed metrics differ for {arm}'
            np.testing.assert_array_equal(hits[arm], saved['hits'])
    with np.load(parent_split/'predictions_reviews_relations.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(tops['hgb_control'], saved['top20'])
        np.testing.assert_array_equal(hits['hgb_control'], saved['hits'])
    frozen_metrics = read(parent_split/'results.json')['metrics']['reviews_relations']
    for key, value in frozen_metrics.items():
        assert details['metrics']['hgb_control'][key] == value, f'Control metric drifted: {key}'
    checkpoint = folder/'evaluation'
    assert core.sha256(checkpoint/'manifest.json') == details['evaluation_manifest_sha256']
    cursor, size_total, pool_hit_total = 0, 0, 0
    for block in read(checkpoint/'manifest.json')['blocks']:
        path = checkpoint/block['file']
        assert core.sha256(path) == block['sha256']
        assert read(path.with_suffix('.json')) == block
        assert block['first_user'] == cursor
        end = cursor+block['users']
        with np.load(path, allow_pickle=False) as saved:
            for arm in ARMS:
                np.testing.assert_array_equal(tops[arm][cursor:end], saved[arm])
            size_total += int(saved['sizes'].sum())
            pool_hit_total += int(saved['pool_hits'].sum())
        cursor = end
    assert cursor == x.shape[0]
    assert details['candidate_pool'] == {'mean_size':size_total/x.shape[0], 'hits':pool_hit_total,
                                         'uncapped_recall':pool_hit_total/y.nnz}
    denominator = np.minimum(20, np.diff(y.indptr))
    for comparison, expected in details['comparisons'].items():
        second, first = comparison.split('_minus_')
        assert base.paired_interval(hits[first], hits[second], denominator, training_config) == expected, comparison
    for arm in NEW_ARMS:
        assert swap_diagnostics(tops['hgb_control'], tops[arm], y, x) == details['diagnostics'][arm]
    assert swap_diagnostics(tops['lgbm_binary'], tops['lgbm_ranker'], y, x) == \
        details['diagnostics']['lgbm_ranker_minus_lgbm_binary']
    uniques = {arm:int(np.unique(tops[arm]).size) for arm in ARMS}
    return {'all_predictions_independently_rescored':True,
            'all_top20_valid_unique_and_unseen':True,
            'frozen_control_predictions_identical':True,
            'evaluation_checkpoints_match_predictions':True,
            'candidate_pool_recomputed':True, 'paired_intervals_recomputed':True,
            'hit_swap_diagnostics_recomputed':True, 'distinct_recommended_items':uniques}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=core.ROOT/'experiments/lgbm_ranker_v1')
    args = parser.parse_args()
    out = args.output
    started = time.perf_counter()
    result = read(out/'results.json')
    provenance = result['provenance']
    config = provenance['config']
    assert read(out/'provenance.json') == provenance
    assert read(core.ROOT/'configs/lgbm_ranker_v1.json') == config
    assert core.sha256(core.ROOT/'configs/lgbm_ranker_v1.json') == provenance['config_sha256']
    assert read(core.ROOT/'reports/lgbm-ranker-v1.json') == result
    versions = {'python':platform.python_version(), 'numpy':np.__version__, 'sklearn':sklearn.__version__,
                'torch':torch.__version__, 'numba':numba.__version__, 'scipy':scipy.__version__,
                'lightgbm':lgb.__version__, 'narwhals':narwhals.__version__}
    assert versions == provenance['versions']
    parent_root = core.ROOT/config['parent_experiment']
    sample_root = core.ROOT/config['sample_experiment']
    review = read(parent_root/'results.json')
    assert core.sha256(parent_root/'results.json') == provenance['parent_result_sha256']
    assert core.sha256(parent_root/'verification.json') == provenance['parent_verification_sha256']
    assert read(parent_root/'verification.json')['result_sha256'] == provenance['parent_result_sha256']
    assert review['provenance'] == provenance['parent_provenance']
    assert core.sha256(sample_root/'results.json') == provenance['sample_result_sha256']
    for name, expected in {**provenance['locked_parent_sources'], **provenance['sources']}.items():
        assert core.sha256(Path(__file__).parent/name) == expected, f'Source changed: {name}'
    for name, expected in provenance['frozen_inputs'].items():
        assert core.sha256(core.ROOT/name) == expected, f'Frozen input changed: {name}'
    itemset_provenance = review['provenance']['parent_provenance']['parent_provenance']
    training_config = itemset_provenance['config']
    assert core.sha256(core.DEFAULT_DATA/'train.csv') == itemset_provenance['train_sha256']
    assert core.sha256(core.DEFAULT_DATA/'train_reviews.jsonl') == review['provenance']['review_source_sha256']
    rating = read(sample_root/'results.json')
    df = pd.read_csv(core.DEFAULT_DATA/'train.csv', usecols=['user_id', 'item_id', 'rating'])
    shape = int(df.user_id.max())+1, int(df.item_id.max())+1
    checks = {}
    with threadpool_limits(limits=config['threads']):
        torch.set_num_threads(config['threads'])
        numba.set_num_threads(config['threads'])
        for split in config['splits']:
            folder = out/split
            details = result['splits'][split]
            assert read(folder/'results.json') == details
            with np.load(sample_root/split/'split_rows.npz', allow_pickle=False) as saved:
                rows = {key:saved[key].copy() for key in saved.files}
            for key, indices in rows.items():
                assert array_hash(indices) == rating['splits'][split]['split']['row_hashes'][key]
            assert not np.intersect1d(rows['outer_fit'], rows['outer_val']).size
            assert not np.intersect1d(rows['inner_fit'], rows['inner_val']).size
            np.testing.assert_array_equal(np.union1d(rows['inner_fit'], rows['inner_val']), rows['outer_fit'])
            inner_fit = df.iloc[rows['inner_fit']]
            x, y = core.matrix(inner_fit, shape), core.matrix(df.iloc[rows['inner_val']], shape)
            assert not x.multiply(y).nnz
            samples, lengths, positives = replay_samples(parent_root/split, sample_root/split,
                                                         details['training'], x, y)
            assert summarise_groups(lengths, positives) == details['training']['user_groups']
            with np.load(folder/'training_groups.npz', allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['group_lengths'], lengths)
                np.testing.assert_array_equal(saved['group_positives'], positives)
            assert core.sha256(folder/'training_groups.npz') == details['training']['group_file_sha256']
            models = replay_models(folder, parent_root/split, config, details)
            del x, y, inner_fit
            gc.collect()
            outer_fit = df.iloc[rows['outer_fit']]
            x, y = core.matrix(outer_fit, shape), core.matrix(df.iloc[rows['outer_val']], shape)
            assert not x.multiply(y).nnz
            audit = replay_audit_batch(folder, parent_root/split, details, config['threads'])
            predictions = replay_predictions(folder, parent_root/split, details, x, y, positives,
                                             training_config)
            for key, value in details['candidate_pool'].items():
                assert review['splits'][split]['candidate_pool'][key] == value
            checks[split] = {'samples':samples, 'models':models, 'audit_batch':audit, **predictions,
                             'user_group_summary_recomputed':True, 'all_artifact_hashes_match':True}
            base.log('lgbm_audit_split_ready', split=split, rows=samples['rows'])
            del x, y, outer_fit
            gc.collect()
    audit = {'experiment_id':result['experiment_id'], 'result_sha256':core.sha256(out/'results.json'),
             'verifier_sha256':core.sha256(Path(__file__)), 'versions':versions, 'checks':checks,
             'elapsed_seconds':round(time.perf_counter()-started, 2)}
    core.save_json(out/'verification.json', audit)
    core.save_json(core.ROOT/'reports/lgbm-ranker-v1-verification.json', audit)
    base.log('lgbm_audit_complete', seconds=audit['elapsed_seconds'])


if __name__ == '__main__':
    main()
