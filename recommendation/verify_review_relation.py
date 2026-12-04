"""Replay visible review profiles, every sampled added feature and saved metrics."""
from __future__ import annotations

import argparse
import gc
import platform
import time
from pathlib import Path

import joblib
import numba
import numpy as np
import pandas as pd
from scipy import sparse
import scipy
import sklearn
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import torch

import itemknn as core
import run_itemset_reranker as base
from benchmark_protocol import array_hash, metrics
from rating_features import RatingFeatures, STAT_NAMES
from review_features import ReviewFeatures, digest, documents, fitting_texts, validate_fitting
from run_review_relation import ARM_COLUMNS, CONTROLS, FEATURE_NAMES, read


def replay_text(folder, fitting, x, config, review_source_hash, expected):
    started = time.perf_counter()
    base.log('review_audit_text_start', stage=f'{folder.parent.name}/{folder.name}')
    manifest = read(folder/'manifest.json')
    assert manifest == expected
    keys = fitting.user_id.to_numpy(dtype=np.int64)*x.shape[1]+fitting.item_id.to_numpy(dtype=np.int64)
    assert manifest['request'] == {
        'config':config, 'review_source_sha256':review_source_hash,
        'fitting_keys_sha256':digest(np.sort(keys)), 'shape':list(x.shape),
        'source_sha256':core.sha256(Path(__file__).parent/'review_features.py')}
    for filename, expected_hash in manifest['files'].items():
        assert core.sha256(folder/filename) == expected_hash
    validate_fitting(fitting, x)
    encoder = joblib.load(folder/'encoder.joblib')
    assert encoder['config'] == config and encoder['summary'] == manifest['summary']
    vectorizer, svd = encoder['vectorizer'], encoder['svd']
    texts, replay_keys, summary = fitting_texts(core.DEFAULT_DATA/'train_reviews.jsonl', fitting, x.shape[1])
    np.testing.assert_array_equal(replay_keys, keys)
    for key, value in summary.items():
        assert value == manifest['summary'][key]
    with np.load(folder/'profiles.npz', allow_pickle=False) as saved:
        users, items = saved['users'], saved['items']
    assert digest(users) == manifest['summary']['user_vectors_sha256']
    assert digest(items) == manifest['summary']['item_vectors_sha256']
    assert vectorizer is not None and svd is not None, 'This audit expects the nonempty experiment vocabulary'
    assert len(vectorizer.vocabulary_) == manifest['summary']['vocabulary']
    assert svd.n_components == manifest['summary']['dimensions']
    encoded = vectorizer.transform(documents(texts, fitting.item_id.to_numpy(), keys, x.shape[1]))
    assert encoded.nnz == manifest['summary']['item_tfidf_nonzeros']
    # Recompute smooth IDF from visible item documents, without fitting an encoder.
    df = np.bincount(encoded.indices, minlength=encoded.shape[1]).astype(np.float32)
    idf = np.full(encoded.shape[1], 1+x.shape[1], dtype=np.float32)/(1+df)
    np.log(idf, out=idf); idf += 1
    np.testing.assert_allclose(vectorizer.idf_, idf, rtol=1e-7, atol=1e-7)
    np.testing.assert_array_equal(normalize(svd.transform(encoded)).astype(np.float32), items)
    del encoded, df, idf
    gc.collect()
    batch, cursor = [], 0
    for doc in documents(texts, fitting.user_id.to_numpy(), keys, x.shape[0]):
        batch.append(doc)
        if len(batch) == config['transform_batch_size']:
            actual = normalize(svd.transform(vectorizer.transform(batch))).astype(np.float32)
            np.testing.assert_array_equal(actual, users[cursor:cursor+len(batch)])
            cursor += len(batch); batch = []
    if batch:
        actual = normalize(svd.transform(vectorizer.transform(batch))).astype(np.float32)
        np.testing.assert_array_equal(actual, users[cursor:cursor+len(batch)])
        cursor += len(batch)
    assert cursor == x.shape[0]
    check = {'fitting_reviews':len(fitting), 'user_profiles':len(users), 'item_profiles':len(items),
             'all_profiles_replayed_exactly':True, 'visible_document_idf_verified':True,
             'seconds':round(time.perf_counter()-started, 2)}
    base.log('review_audit_text_ready', stage=f'{folder.parent.name}/{folder.name}', **check)
    return ReviewFeatures(x, users, items), check


def verify_training(folder, parent, details, fitting, x, y, reviews, graph, settings, rating_config):
    manifest = read(folder/'training/manifest.json')
    assert core.sha256(folder/'training/manifest.json') == details['training_manifest_sha256']
    assert {k:v for k, v in manifest.items() if k != 'blocks'} == details['training']
    assert manifest['features'] == FEATURE_NAMES
    assert manifest['request'] == {
        'parent_training_manifest_sha256':core.sha256(parent/'training/manifest.json'),
        'review_encoder_manifest_sha256':core.sha256(folder/'text_inner/manifest.json')}
    original = read(parent/'training/manifest.json')
    assert len(manifest['blocks']) == len(original['blocks'])
    gram, freq = core.gram_matrix(x, 0)
    knn = core.fit_from_gram(gram, freq, core.Config(**settings['itemknn']))
    del gram, freq
    relations = RatingFeatures(fitting, x, knn, graph, **rating_config['rating_features'])
    total = positives = checked_users = 0
    last_log = time.perf_counter()
    for block, reference in zip(manifest['blocks'], original['blocks']):
        assert block['file'] == reference['file']
        path, source = folder/'training'/block['file'], parent/'training'/reference['file']
        assert core.sha256(path) == block['sha256']
        assert core.sha256(source) == reference['sha256'] == block['parent_sample_sha256']
        with np.load(path, allow_pickle=False) as data, np.load(source, allow_pickle=False) as saved:
            values, labels, weights = data['features'], data['labels'], data['weights']
            assert values.shape == (len(labels), len(FEATURE_NAMES))
            assert len(labels) == block['rows']
            assert np.isfinite(values).all() and np.isfinite(weights).all()
            assert digest(values) == block['features_sha256']
            assert digest(values[:, :22]) == block['baseline_features_sha256'] == reference['base_features_sha256']
            assert digest(values[:, 34:]) == block['review_features_sha256']
            np.testing.assert_array_equal(labels, saved['labels'])
            np.testing.assert_array_equal(weights, saved['weights'])
            ids, offsets, first = saved['items'], saved['offsets'], int(saved['first_user'])
            assert first == checked_users and offsets[0] == 0 and offsets[-1] == len(labels)
            for local in range(len(offsets)-1):
                user = first+local
                lo, hi = offsets[local:local+2]
                items = ids[lo:hi]
                assert np.all(np.diff(items) > 0) and x[user][:, items].nnz == 0
                actual_labels = y[user][:, items].toarray().ravel().astype(bool)
                np.testing.assert_array_equal(actual_labels, labels[lo:hi])
                assert np.all(weights[lo:hi][actual_labels] == 1)
                np.testing.assert_allclose(weights[lo:hi][~actual_labels].sum(dtype=np.float64),
                                           saved['negative_pool_counts'][local], rtol=1e-6)
                np.testing.assert_array_equal(relations.transform(user, items)[:, len(STAT_NAMES):], values[lo:hi, 22:34])
                np.testing.assert_array_equal(reviews.transform(user, items), values[lo:hi, 34:])
            checked_users += len(offsets)-1
            total += len(labels); positives += int(labels.sum())
        if time.perf_counter()-last_log > 30:
            base.log('review_audit_training_progress', split=folder.name, users=checked_users)
            last_log = time.perf_counter()
    assert checked_users == x.shape[0]
    assert total == manifest['sampled_rows'] == original['sampled_rows']
    assert positives == manifest['positive_rows'] == original['positive_rows']
    return {'training_blocks':len(manifest['blocks']), 'sampled_rows':total, 'positive_rows':positives,
            'users':checked_users, 'all_added_features_recomputed_exactly':True,
            'all_baseline_feature_hashes_match_parent':True, 'all_sample_labels_and_weights_verified':True}


def verify_predictions(folder, parent, details, x, y, training_config):
    tops, hits = {}, {}
    for arm, columns in ARM_COLUMNS.items():
        model_path = folder/f'{arm}.joblib'
        assert core.sha256(model_path) == details['models'][arm]['sha256']
        assert read(folder/f'{arm}.json') == details['models'][arm]
        bundle = joblib.load(model_path)
        assert bundle['arm'] == arm and bundle['columns'] == columns
        assert bundle['features'] == [FEATURE_NAMES[i] for i in columns]
        assert bundle['model'].n_features_in_ == len(columns)
        expected_origin = ({'kind':'frozen_parent', 'parent_model_sha256':core.sha256(parent/f'{CONTROLS[arm]}.joblib')}
                           if arm in CONTROLS else {'kind':'trained_on_same_parent_samples',
                                                   'training_manifest_sha256':details['training_manifest_sha256']})
        assert bundle['origin'] == expected_origin == details['models'][arm]['origin']
        for key, value in training_config['model'].items():
            assert bundle['model'].get_params()[key] == value
        artifact = details['predictions'][arm]
        path = folder/artifact['file']
        assert core.sha256(path) == artifact['sha256']
        with np.load(path, allow_pickle=False) as saved:
            tops[arm] = saved['top20']
            measured, hits[arm] = metrics(tops[arm], y, x)
            assert measured == details['metrics'][arm]
            np.testing.assert_array_equal(hits[arm], saved['hits'])
        if arm in CONTROLS:
            with np.load(parent/f'predictions_{CONTROLS[arm]}.npz', allow_pickle=False) as saved:
                np.testing.assert_array_equal(tops[arm], saved['top20'])
                np.testing.assert_array_equal(hits[arm], saved['hits'])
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
            for arm in ARM_COLUMNS:
                np.testing.assert_array_equal(tops[arm][cursor:end], saved[arm])
            assert len(saved['sizes']) == block['users']
            size_total += int(saved['sizes'].sum())
            pool_hit_total += int(saved['pool_hits'].sum())
        cursor = end
    assert cursor == x.shape[0]
    assert details['candidate_pool'] == {'mean_size':size_total/x.shape[0], 'hits':pool_hit_total,
                                         'uncapped_recall':pool_hit_total/y.nnz}
    for comparison, expected in details['comparisons'].items():
        second, first = comparison.split('_minus_')
        assert base.paired_interval(hits[first], hits[second], np.minimum(20, np.diff(y.indptr)), training_config) == expected
    return {'all_predictions_independently_rescored':True, 'parent_control_predictions_identical':True,
            'evaluation_checkpoints_match_predictions':True, 'paired_intervals_recomputed':True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=core.ROOT/'experiments/review_relation_v1')
    args = parser.parse_args()
    out = args.output
    started = time.perf_counter()
    result = read(out/'results.json')
    provenance = result['provenance']; config = provenance['config']
    assert read(out/'provenance.json') == provenance
    assert read(core.ROOT/'configs/review_relation_v1.json') == config
    assert core.sha256(core.ROOT/'configs/review_relation_v1.json') == provenance['config_sha256']
    versions = {'python':platform.python_version(), 'numpy':np.__version__, 'sklearn':sklearn.__version__,
                'torch':torch.__version__, 'numba':numba.__version__, 'scipy':scipy.__version__}
    assert versions == provenance['versions']
    parent = core.ROOT/config['parent_experiment']
    assert core.sha256(parent/'results.json') == provenance['parent_result_sha256']
    assert read(parent/'verification.json')['result_sha256'] == provenance['parent_result_sha256']
    previous = read(parent/'results.json')
    assert previous['provenance'] == provenance['parent_provenance']
    original = previous['provenance']['parent_provenance']
    for name, expected in {**original['source_sha256'], **previous['provenance']['sources'], **provenance['sources']}.items():
        assert core.sha256(Path(__file__).parent/name) == expected
    for name, expected in provenance['parent_artifacts'].items():
        assert core.sha256(parent/name) == expected
    assert core.sha256(core.DEFAULT_DATA/'train.csv') == original['train_sha256']
    assert core.sha256(core.DEFAULT_DATA/'train_reviews.jsonl') == provenance['review_source_sha256']
    settings_path = core.ROOT/'configs/fixed_validation_v1.json'
    graph_path = core.ROOT/'experiments/metadata_v1/graph_title_features_categories.npz'
    assert core.sha256(settings_path) == original['base_config_sha256']
    assert core.sha256(graph_path) == original['graph_sha256']
    settings, graph = read(settings_path), sparse.load_npz(graph_path)
    df = pd.read_csv(core.DEFAULT_DATA/'train.csv', usecols=['user_id', 'item_id', 'rating'])
    shape = int(df.user_id.max())+1, int(df.item_id.max())+1
    checks = {}
    with threadpool_limits(limits=config['threads']):
        torch.set_num_threads(config['threads']); numba.set_num_threads(config['threads'])
        for name, details in result['splits'].items():
            folder = out/name
            assert read(folder/'results.json') == details
            with np.load(parent/name/'split_rows.npz', allow_pickle=False) as saved:
                rows = {key:saved[key].copy() for key in saved.files}
            for key, indices in rows.items():
                assert array_hash(indices) == previous['splits'][name]['split']['row_hashes'][key]
            assert not np.intersect1d(rows['outer_fit'], rows['outer_val']).size
            assert not np.intersect1d(rows['inner_fit'], rows['inner_val']).size
            np.testing.assert_array_equal(np.union1d(rows['inner_fit'], rows['inner_val']), rows['outer_fit'])
            fitting = df.iloc[rows['inner_fit']]
            x, y = core.matrix(fitting, shape), core.matrix(df.iloc[rows['inner_val']], shape)
            assert not x.multiply(y).nnz
            reviews, inner = replay_text(folder/'text_inner', fitting, x, config['text'],
                                         provenance['review_source_sha256'], details['text_encoders']['inner'])
            training = verify_training(folder, parent/name, details, fitting, x, y, reviews, graph,
                                       settings, previous['provenance']['config'])
            del reviews, fitting, x, y; gc.collect()
            fitting = df.iloc[rows['outer_fit']]
            x, y = core.matrix(fitting, shape), core.matrix(df.iloc[rows['outer_val']], shape)
            assert not x.multiply(y).nnz
            reviews, outer = replay_text(folder/'text_outer', fitting, x, config['text'],
                                         provenance['review_source_sha256'], details['text_encoders']['outer'])
            predictions = verify_predictions(folder, parent/name, details, x, y, original['config'])
            for key, value in details['candidate_pool'].items():
                assert previous['splits'][name]['candidate_pool'][key] == value
            checks[name] = {**training, **predictions, 'text_profiles':{'inner':inner, 'outer':outer},
                            'all_artifact_hashes_match':True}
            base.log('review_audit_split_ready', split=name, sampled_rows=training['sampled_rows'])
            del reviews, fitting, x, y; gc.collect()
    audit = {'experiment_id':result['experiment_id'], 'result_sha256':core.sha256(out/'results.json'),
             'verifier_sha256':core.sha256(Path(__file__)), 'versions':versions, 'checks':checks,
             'elapsed_seconds':round(time.perf_counter()-started, 2)}
    core.save_json(out/'verification.json', audit)
    core.save_json(core.ROOT/'reports/review-relation-v1-verification.json', audit)
    base.log('review_audit_complete', seconds=audit['elapsed_seconds'])


if __name__ == '__main__':
    main()
