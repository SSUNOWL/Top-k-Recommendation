"""Shared sample assembly, user grouping and LightGBM fitting for the objective comparison.

The 42 features, labels and inverse-probability row weights are reused exactly
as the frozen reviews+relations experiment stored them. User group boundaries
come from the original sample batches of the rating reranker, so a LambdaRank
query is always one real user_id, never a file batch or a single row.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

import itemknn as core


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def load_samples(parent_training, sample_training, feature_names):
    """Verified features/labels/weights plus per-user group lengths in row order."""
    parent_training, sample_training = Path(parent_training), Path(sample_training)
    manifest = read(parent_training/'manifest.json')
    reference = read(sample_training/'manifest.json')
    assert manifest['features'] == feature_names
    assert len(manifest['blocks']) == len(reference['blocks'])
    width, n = len(feature_names), manifest['sampled_rows']
    features = np.empty((n, width), np.float32)
    labels, weights = np.empty(n, np.int32), np.empty(n, np.float64)
    groups, cursor, users = [], 0, 0
    for block, origin in zip(manifest['blocks'], reference['blocks']):
        assert block['file'] == origin['file']
        assert block['parent_sample_sha256'] == origin['sha256']
        path, source = parent_training/block['file'], sample_training/origin['file']
        assert core.sha256(path) == block['sha256']
        assert core.sha256(source) == origin['sha256']
        with np.load(path, allow_pickle=False) as saved, np.load(source, allow_pickle=False) as first:
            values = saved['features']
            assert values.shape == (block['rows'], width) and values.dtype == np.float32
            assert np.isfinite(values).all()
            assert digest(values) == block['features_sha256']
            end = cursor+block['rows']
            features[cursor:end] = values
            labels[cursor:end] = saved['labels']
            weights[cursor:end] = saved['weights']
            np.testing.assert_array_equal(saved['labels'], first['labels'])
            np.testing.assert_array_equal(saved['weights'], first['weights'])
            offsets = first['offsets']
            assert int(first['first_user']) == users
            assert offsets[0] == 0 and offsets[-1] == block['rows']
            lengths = np.diff(offsets.astype(np.int64))
            assert np.all(lengths > 0)
            groups.append(lengths)
            users += len(lengths)
        cursor = end
    assert cursor == n
    groups = np.concatenate(groups)
    assert int(groups.sum()) == n
    assert int(labels.sum()) == manifest['positive_rows']
    assert set(np.unique(labels).tolist()) <= {0, 1}
    assert np.all(weights[labels == 1] == 1) and np.all(weights[labels == 0] >= 1)
    return features, labels, weights, groups, manifest, users


def group_positives(labels, groups):
    starts = np.r_[0, np.cumsum(groups)][:-1]
    return np.add.reduceat(labels.astype(np.int64), starts)


def group_summary(labels, groups):
    return summarise_groups(groups, group_positives(labels, groups))


def summarise_groups(groups, positives):
    """Report the query structure LambdaRank actually sees, without altering it."""
    informative = positives > 0
    return {'query_unit':'user_id', 'queries':int(len(groups)), 'rows':int(groups.sum()),
            'group_length_min':int(groups.min()), 'group_length_mean':float(groups.mean()),
            'group_length_max':int(groups.max()),
            'queries_with_positive':int(informative.sum()),
            'queries_without_positive':int((~informative).sum()),
            'rows_in_queries_with_positive':int(groups[informative].sum()),
            'rows_in_queries_without_positive':int(groups[~informative].sum()),
            'positive_rows':int(positives.sum()),
            'max_positives_in_one_query':int(positives.max()),
            'mean_positive_fraction_per_query':float((positives/groups).mean()),
            'rows_dropped_from_either_model':0,
            'synthetic_positives_added':0,
            'note':('Queries without a positive stay in both training sets. A LambdaRank query whose '
                    'labels are all equal yields no pairwise lambda, so those rows move no ranking '
                    'gradient, while the binary objective still fits them. That is an objective '
                    'difference, not a row filter.')}


def weight_semantics():
    return {'stored_meaning':('Inverse probability correction for the per-user negative candidate '
                              'subsample: a positive weighs 1 and each sampled negative weighs '
                              'negatives_in_pool / negatives_sampled.'),
            'binary_application':('LightGBM multiplies each row gradient and hessian of the pointwise '
                                  'log-loss by its weight, the same role the weights had in the '
                                  'HistGradientBoosting control.'),
            'lambdarank_application':('LightGBM forms the pairwise lambdas inside a query first and then '
                                      'multiplies each document total gradient and hessian by that '
                                      'document weight; the query weight used for ranking eval metrics '
                                      'is the mean of its row weights.'),
            'claim':('No unbiasedness or inverse-probability-estimator property is claimed for the '
                     'ranking objective. The weights are reused unchanged only so that both new models '
                     'consume exactly the same rows, labels and weights as the control.')}


def booster_params(config, arm):
    kind = 'binary' if arm == 'lgbm_binary' else 'ranker'
    return {**config['lightgbm']['shared'], **config['lightgbm'][kind]}


def fit_booster(arm, features, labels, weights, groups, config):
    params = booster_params(config, arm)
    kwargs = {'label':labels, 'weight':weights, 'params':params}
    if arm == 'lgbm_ranker':
        kwargs['group'] = groups
    data = lgb.Dataset(features, **kwargs)
    return lgb.train(params, data, num_boost_round=config['num_boost_round'])


def save_booster(booster, path):
    """LightGBM's C++ file IO cannot open this project's non-ASCII path; write the text from Python."""
    path = Path(path)
    text = booster.model_to_string()
    temporary = path.with_suffix('.tmp')
    temporary.write_text(text, encoding='utf-8', newline='\n')
    temporary.replace(path)
    return text


def load_booster(path, threads=None):
    booster = lgb.Booster(model_str=Path(path).read_text(encoding='utf-8'))
    if threads is not None:
        booster.params['num_threads'] = threads
    return booster


def split_nodes(node):
    if 'split_feature' not in node:
        return
    yield node
    for side in ['left_child', 'right_child']:
        yield from split_nodes(node[side])


def booster_summary(booster, arm, config):
    dump = booster.dump_model()
    leaves = [tree['num_leaves'] for tree in dump['tree_info']]
    used = {split['split_feature'] for tree in dump['tree_info']
            for split in split_nodes(tree['tree_structure'])}
    return {'arm':arm, 'library':'lightgbm', 'version':lgb.__version__,
            'parameters':booster_params(config, arm),
            'num_boost_round':config['num_boost_round'], 'trees':int(booster.num_trees()),
            'leaves_total':int(sum(leaves)), 'leaves_max':int(max(leaves)), 'leaves_min':int(min(leaves)),
            'split_features_used':len(used),
            'model_string_sha256':hashlib.sha256(booster.model_to_string().encode('utf-8')).hexdigest()}


def rank_top20(pool, scores):
    """Descending score with ascending item id as the only tie-break, as before."""
    return pool[np.lexsort((pool, -scores))[:20]]
