"""Compare LightGBM binary classification against LightGBM LambdaRank on frozen samples.

Candidates, the 42 reviews+relations features, both nested splits, the sampled
rows, labels and inverse-probability weights all stay exactly as the frozen
reviews_relations experiment produced them. Only the learner changes, so the
frozen HistGradientBoosting arm is the control and the two LightGBM arms differ
from each other by training objective alone.

Run: ./experiments/review_relation_v1/runtime/Scripts/python.exe -X utf8 -u \
         recommendation/run_lgbm_ranker.py
"""
from __future__ import annotations

import argparse
import gc
import platform
import sys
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
import run_rating_reranker as previous_code
import run_review_relation as frozen
from benchmark_protocol import array_hash, metrics
from itemset_tree_inference import NumericTreeInference
from lgbm_ranker_training import (booster_summary, digest, fit_booster, group_positives, group_summary,
                                  load_booster, load_samples, rank_top20, read, save_booster,
                                  weight_semantics)
from review_features import load_or_fit

ARMS = ['hgb_control', 'lgbm_binary', 'lgbm_ranker']
NEW_ARMS = ['lgbm_binary', 'lgbm_ranker']
SOURCES = ['lgbm_ranker_training.py', 'run_lgbm_ranker.py']
write_npz = previous_code.write_npz


def train_arms(split, parent_split, sample_split, config, out):
    """Fit both LightGBM arms on the identical frozen rows; never touch outer labels."""
    stamp = out/'training.json'
    if stamp.exists() and all((out/f'{arm}.txt').exists() for arm in NEW_ARMS):
        saved = read(stamp)
        for arm in NEW_ARMS:
            assert core.sha256(out/f'{arm}.txt') == saved['models'][arm]['file_sha256']
        with np.load(out/'training_groups.npz', allow_pickle=False) as groups:
            return saved, groups['group_positives'].copy()
    features, labels, weights, groups, manifest, users = load_samples(
        parent_split/'training', sample_split/'training', frozen.FEATURE_NAMES)
    summary = group_summary(labels, groups)
    assert summary['queries'] == users == 36043
    assert summary['rows'] == manifest['sampled_rows'] and summary['positive_rows'] == manifest['positive_rows']
    positives = group_positives(labels, groups)
    write_npz(out/'training_groups.npz', group_lengths=groups.astype(np.int64),
              group_positives=positives.astype(np.int64))
    base.log('lgbm_training_ready', split=split, rows=summary['rows'], positives=summary['positive_rows'],
             queries=summary['queries'], queries_without_positive=summary['queries_without_positive'])
    models = {}
    for arm in NEW_ARMS:
        started = time.perf_counter()
        base.log('lgbm_fit_start', split=split, arm=arm, rows=summary['rows'], features=features.shape[1])
        booster = fit_booster(arm, features, labels, weights, groups, config)
        path = out/f'{arm}.txt'
        save_booster(booster, path)
        reloaded = load_booster(path, config['threads'])
        sample = features[:4096]
        np.testing.assert_array_equal(booster.predict(sample), reloaded.predict(sample))
        models[arm] = {**booster_summary(booster, arm, config), 'file':path.name,
                       'file_sha256':core.sha256(path),
                       'saved_model_reloads_identically':True,
                       'seconds':round(time.perf_counter()-started, 2)}
        base.log('lgbm_fit_done', split=split, arm=arm, trees=models[arm]['trees'],
                 seconds=models[arm]['seconds'])
        del booster, reloaded
        gc.collect()
    record = {'samples':{key:value for key, value in manifest.items() if key != 'blocks'},
              'training_manifest_sha256':core.sha256(parent_split/'training/manifest.json'),
              'sample_manifest_sha256':core.sha256(sample_split/'training/manifest.json'),
              'user_groups':summary, 'row_weights':weight_semantics(),
              'features_sha256':digest(features), 'labels_sha256':digest(labels),
              'weights_sha256':digest(weights), 'group_lengths_sha256':digest(groups.astype(np.int64)),
              'group_file_sha256':core.sha256(out/'training_groups.npz'),
              'identical_rows_labels_weights_for_both_arms':True, 'models':models}
    core.save_json(stamp, record)
    del features, labels, weights, groups
    gc.collect()
    return record, positives


def swap_diagnostics(control, candidate, y, x):
    """Which truths the new ranking wins and loses against the fixed control."""
    degree = np.asarray(x.sum(axis=0)).ravel()
    gained, lost = [], []
    for user in range(y.shape[0]):
        truth = set(y.indices[y.indptr[user]:y.indptr[user+1]].tolist())
        before = truth.intersection(control[user].tolist())
        after = truth.intersection(candidate[user].tolist())
        gained.extend(after-before)
        lost.extend(before-after)
    gained, lost = np.asarray(gained, np.int64), np.asarray(lost, np.int64)
    segments = {}
    for label, low, high in [('1_10', 1, 10), ('11_20', 11, 20), ('21_50', 21, 50), ('51_plus', 51, np.inf)]:
        inside = lambda ids: int(((degree[ids] >= low) & (degree[ids] <= high)).sum()) if len(ids) else 0
        segments[label] = {'gained':inside(gained), 'lost':inside(lost)}
    return {'gained_truth_hits':int(len(gained)), 'lost_truth_hits':int(len(lost)),
            'net_truth_hits':int(len(gained)-len(lost)),
            'distinct_items_gained':int(np.unique(gained).size), 'distinct_items_lost':int(np.unique(lost).size),
            'mean_item_degree_gained':float(degree[gained].mean()) if len(gained) else None,
            'mean_item_degree_lost':float(degree[lost].mean()) if len(lost) else None,
            'by_item_degree':segments}


def query_segments(hits, y, positives):
    informative = positives > 0
    denominator = np.minimum(20, np.diff(y.indptr))
    result = {}
    for label, mask in [('training_query_with_positive', informative),
                        ('training_query_without_positive', ~informative)]:
        total = int(denominator[mask].sum())
        result[label] = {'users':int(mask.sum()), 'hits':int(hits[mask].sum()), 'denominator':total,
                         'official_recall20':float(hits[mask].sum()/total) if total else None}
    return result


def evaluate(split, x, y, fitting, graph, settings, rating_config, reviews, boosters, control,
             positives, training_config, parent_split, out, threads=4):
    tops = {arm:np.empty((x.shape[0], 20), np.int32) for arm in ARMS}
    sizes = np.zeros(x.shape[0], np.int32)
    pool_hits = np.zeros(x.shape[0], np.int32)
    engine = NumericTreeInference(control['model'])
    checkpoint = out/'evaluation'
    checkpoint.mkdir(exist_ok=True)
    records, identical_reload = [], None
    for lo, old_rows, pools, _, _ in previous_code.rating_batches(x, fitting, graph, settings, rating_config):
        hi = lo+len(pools)
        path = checkpoint/f'batch_{lo:05}.npz'
        stamp = path.with_suffix('.json')
        if lo and path.exists() and stamp.exists():
            record = read(stamp)
            assert core.sha256(path) == record['sha256']
            with np.load(path, allow_pickle=False) as saved:
                for arm in ARMS:
                    tops[arm][lo:hi] = saved[arm]
                sizes[lo:hi], pool_hits[lo:hi] = saved['sizes'], saved['pool_hits']
            records.append(record)
            continue
        rows = [np.column_stack([old[:, frozen.OLD_COLUMNS], reviews.transform(lo+local, pool)])
                for local, (old, pool) in enumerate(zip(old_rows, pools))]
        features = np.ascontiguousarray(np.concatenate(rows))
        assert features.dtype == np.float32 and features.shape[1] == len(frozen.FEATURE_NAMES)
        offsets = np.r_[0, np.cumsum(list(map(len, pools)))]
        scores = {'hgb_control':engine.predict(features)}
        if lo == 0:
            np.testing.assert_array_equal(scores['hgb_control'],
                                          control['model'].predict_proba(features)[:, 1])
        for arm, booster in boosters.items():
            scores[arm] = booster.predict(features, num_threads=threads)
        if lo == 0:
            identical_reload = True
            for arm in boosters:
                reloaded = load_booster(out/f'{arm}.txt', threads)
                np.testing.assert_array_equal(scores[arm], reloaded.predict(features, num_threads=threads))
                del reloaded
            write_npz(out/'audit_first_batch.npz', features=features,
                      offsets=offsets.astype(np.int64), items=np.concatenate(pools).astype(np.int32),
                      first_user=np.int32(lo), **{f'scores_{arm}':value for arm, value in scores.items()})
        for arm in ARMS:
            for local, pool in enumerate(pools):
                tops[arm][lo+local] = rank_top20(pool, scores[arm][offsets[local]:offsets[local+1]])
        for local, pool in enumerate(pools):
            sizes[lo+local] = len(pool)
            pool_hits[lo+local] = np.isin(pool, y.indices[y.indptr[lo+local]:y.indptr[lo+local+1]]).sum()
        write_npz(path, **{arm:tops[arm][lo:hi] for arm in ARMS},
                  sizes=sizes[lo:hi], pool_hits=pool_hits[lo:hi])
        record = {'file':path.name, 'sha256':core.sha256(path), 'first_user':lo, 'users':hi-lo}
        core.save_json(stamp, record)
        records.append(record)
        del rows, features, scores
    core.save_json(checkpoint/'manifest.json', {'blocks':records})
    with np.load(parent_split/'predictions_reviews_relations.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(tops['hgb_control'], saved['top20'])
        frozen_hits = saved['hits'].copy()
    measured, hits, artifacts = {}, {}, {}
    for arm in ARMS:
        core.check_predictions(tops[arm], x)
        measured[arm], hits[arm] = metrics(tops[arm], y, x)
        measured[arm]['training_query_segments'] = query_segments(hits[arm], y, positives)
        path = out/f'predictions_{arm}.npz'
        write_npz(path, top20=tops[arm], hits=hits[arm])
        artifacts[arm] = {'file':path.name, 'sha256':core.sha256(path)}
        base.log('lgbm_metric', split=split, arm=arm, hits=measured[arm]['hits'],
                 recall=measured[arm]['official_recall20'])
    np.testing.assert_array_equal(hits['hgb_control'], frozen_hits)
    denominator = np.minimum(20, np.diff(y.indptr))
    pairs = [('lgbm_binary', 'lgbm_ranker'), ('hgb_control', 'lgbm_binary'), ('hgb_control', 'lgbm_ranker')]
    comparisons = {f'{second}_minus_{first}':base.paired_interval(hits[first], hits[second], denominator,
                                                                  training_config)
                   for first, second in pairs}
    diagnostics = {arm:swap_diagnostics(tops['hgb_control'], tops[arm], y, x) for arm in NEW_ARMS}
    diagnostics['lgbm_ranker_minus_lgbm_binary'] = swap_diagnostics(tops['lgbm_binary'], tops['lgbm_ranker'], y, x)
    return {'metrics':measured, 'comparisons':comparisons, 'predictions':artifacts,
            'diagnostics':diagnostics,
            'candidate_pool':{'mean_size':float(sizes.mean()), 'hits':int(pool_hits.sum()),
                              'uncapped_recall':float(pool_hits.sum()/y.nnz)},
            'frozen_control_predictions_identical':True,
            'numeric_inference_identical_on_first_batch':True,
            'saved_boosters_rescore_first_batch_identically':identical_reload,
            'evaluation_manifest_sha256':core.sha256(checkpoint/'manifest.json'),
            'audit_sample_sha256':core.sha256(out/'audit_first_batch.npz')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=core.ROOT/'configs/lgbm_ranker_v1.json')
    parser.add_argument('--output', type=Path, default=core.ROOT/'experiments/lgbm_ranker_v1')
    args = parser.parse_args()
    config = read(args.config)
    assert config['arms'] == ARMS and config['primary_comparison'] == 'lgbm_ranker_minus_lgbm_binary'
    assert config['frozen_control_arm'] == 'reviews_relations'
    parent_root = core.ROOT/config['parent_experiment']
    sample_root = core.ROOT/config['sample_experiment']
    review = read(parent_root/'results.json')
    review_provenance = review['provenance']
    assert core.sha256(parent_root/'results.json') == read(parent_root/'verification.json')['result_sha256']
    assert read(core.ROOT/'reports/review-relation-v1.json') == review
    rating_provenance = review_provenance['parent_provenance']
    itemset_provenance = rating_provenance['parent_provenance']
    rating = read(sample_root/'results.json')
    assert rating['provenance'] == rating_provenance
    versions = {'python':platform.python_version(), 'numpy':np.__version__, 'sklearn':sklearn.__version__,
                'torch':torch.__version__, 'numba':numba.__version__}
    assert versions == rating['provenance']['versions'], 'Use the isolated runtime matching the locked versions'
    assert {**versions, 'scipy':scipy.__version__} == review_provenance['versions']
    locked = {**itemset_provenance['source_sha256'], **rating_provenance['sources'],
              **review_provenance['sources']}
    for name, expected in locked.items():
        assert core.sha256(Path(__file__).parent/name) == expected, f'Locked parent source changed: {name}'
    train_path = core.DEFAULT_DATA/'train.csv'
    reviews_path = core.DEFAULT_DATA/'train_reviews.jsonl'
    settings_path = core.ROOT/'configs/fixed_validation_v1.json'
    graph_path = core.ROOT/'experiments/metadata_v1/graph_title_features_categories.npz'
    assert core.sha256(train_path) == itemset_provenance['train_sha256']
    assert core.sha256(settings_path) == itemset_provenance['base_config_sha256']
    assert core.sha256(graph_path) == itemset_provenance['graph_sha256']
    assert core.sha256(reviews_path) == review_provenance['review_source_sha256']
    artifacts = {}
    for split in config['splits']:
        artifacts[f'{config["sample_experiment"]}/{split}/split_rows.npz'] = \
            rating['splits'][split]['split']['archive_sha256']
        artifacts[f'{config["sample_experiment"]}/{split}/training/manifest.json'] = \
            core.sha256(sample_root/split/'training/manifest.json')
        artifacts[f'{config["parent_experiment"]}/{split}/training/manifest.json'] = \
            review['splits'][split]['training_manifest_sha256']
        artifacts[f'{config["parent_experiment"]}/{split}/reviews_relations.joblib'] = \
            review['splits'][split]['models']['reviews_relations']['sha256']
        artifacts[f'{config["parent_experiment"]}/{split}/predictions_reviews_relations.npz'] = \
            review['splits'][split]['predictions']['reviews_relations']['sha256']
        for name, expected in review['splits'][split]['text_encoders']['outer']['files'].items():
            artifacts[f'{config["parent_experiment"]}/{split}/text_outer/{name}'] = expected
    for name, expected in artifacts.items():
        assert core.sha256(core.ROOT/name) == expected, f'Frozen input changed: {name}'
    provenance = {'config':config, 'config_sha256':core.sha256(args.config),
                  'parent_result_sha256':core.sha256(parent_root/'results.json'),
                  'parent_verification_sha256':core.sha256(parent_root/'verification.json'),
                  'sample_result_sha256':core.sha256(sample_root/'results.json'),
                  'frozen_inputs':artifacts, 'parent_provenance':review_provenance,
                  'sources':{name:core.sha256(Path(__file__).parent/name) for name in SOURCES},
                  'locked_parent_sources':locked,
                  'versions':{**versions, 'scipy':scipy.__version__, 'lightgbm':lgb.__version__,
                              'narwhals':narwhals.__version__},
                  'python_executable':sys.executable}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/'results.json').exists():
        raise FileExistsError('Completed experiment exists; choose a new output directory')
    if (out/'provenance.json').exists():
        assert read(out/'provenance.json') == provenance, 'Resume source, runtime or inputs changed'
    else:
        core.save_json(out/'provenance.json', provenance)
    settings = read(settings_path)
    rating_config = rating_provenance['config']
    training_config = itemset_provenance['config']
    text_config = review_provenance['config']['text']
    started = time.perf_counter()
    splits = {}
    with threadpool_limits(limits=config['threads']):
        torch.set_num_threads(config['threads'])
        numba.set_num_threads(config['threads'])
        df = pd.read_csv(train_path, usecols=['user_id', 'item_id', 'rating'])
        shape = int(df.user_id.max())+1, int(df.item_id.max())+1
        graph = sparse.load_npz(graph_path)
        for split in config['splits']:
            folder = out/split
            folder.mkdir(exist_ok=True)
            if (folder/'results.json').exists():
                splits[split] = read(folder/'results.json')
                continue
            split_started = time.perf_counter()
            with np.load(sample_root/split/'split_rows.npz', allow_pickle=False) as saved:
                rows = {key:saved[key].copy() for key in saved.files}
            for key, indices in rows.items():
                assert array_hash(indices) == rating['splits'][split]['split']['row_hashes'][key]
            training, positives = train_arms(split, parent_root/split, sample_root/split, config, folder)
            boosters = {arm:load_booster(folder/f'{arm}.txt', config['threads']) for arm in NEW_ARMS}
            control = joblib.load(parent_root/split/'reviews_relations.joblib')
            assert control['arm'] == 'reviews_relations' and control['features'] == frozen.FEATURE_NAMES
            fitting = df.iloc[rows['outer_fit']]
            x, y = core.matrix(fitting, shape), core.matrix(df.iloc[rows['outer_val']], shape)
            assert not x.multiply(y).nnz
            reviews, encoder = load_or_fit(fitting, x, reviews_path, text_config, parent_root/split/'text_outer')
            assert encoder == review['splits'][split]['text_encoders']['outer']
            evaluated = evaluate(split, x, y, fitting, graph, settings, rating_config, reviews, boosters,
                                 control, positives, training_config, parent_root/split, folder,
                                 config['threads'])
            for key, value in evaluated['candidate_pool'].items():
                assert value == review['splits'][split]['candidate_pool'][key], 'Candidate pool changed'
            assert evaluated['metrics']['hgb_control']['hits'] == \
                review['splits'][split]['metrics']['reviews_relations']['hits']
            result = {'training':training, **evaluated,
                      'text_encoder_outer_sha256':core.sha256(parent_root/split/'text_outer/manifest.json'),
                      'elapsed_seconds':round(time.perf_counter()-split_started, 2)}
            core.save_json(folder/'results.json', result)
            splits[split] = result
            base.log('lgbm_split_done', split=split, seconds=result['elapsed_seconds'])
            del x, y, fitting, reviews, boosters, control, positives
            gc.collect()
    result = {'experiment_id':config['experiment_id'], 'provenance':provenance,
              'primary_comparison':config['primary_comparison'],
              'secondary_comparisons':config['secondary_comparisons'],
              'arms':{'hgb_control':'Frozen HistGradientBoostingClassifier from the reviews_relations arm',
                      'lgbm_binary':'LightGBM objective=binary on the identical rows and weights',
                      'lgbm_ranker':'LightGBM objective=lambdarank with real user_id query groups'},
              'features':frozen.FEATURE_NAMES, 'splits':splits,
              'parameter_mapping_notes':config['parameter_mapping_notes'],
              'elapsed_seconds':round(time.perf_counter()-started, 2), 'submission_performed':False,
              'limitations':['Both splits were evaluated several times before; this is an exploratory learner comparison, not a new test.',
                             'LambdaRank optimises a truncated NDCG surrogate, never the official Recall@20 directly.',
                             'The stored row weights are an inverse-probability correction for a pointwise loss; under the ranking objective they only rescale per-document lambdas and carry no unbiasedness guarantee.',
                             'Most training queries contain no positive, so they move no ranking gradient while the binary objective still fits them.',
                             'Training query length is about 64 sampled candidates while evaluation ranks about 241 candidates per user.',
                             'LightGBM and HistGradientBoosting differ in bin selection, leaf constraints and tie handling, so the control contrast mixes library and objective effects.',
                             'One fixed parameter set per arm, fixed before scoring; no early stopping and no post hoc tuning.',
                             'Conditional paired user bootstrap excludes training, split and experiment-selection uncertainty and is not corrected for multiple comparisons.']}
    core.save_json(out/'results.json', result)
    core.save_json(core.ROOT/'reports'/f"{config['experiment_id']}.json", result)
    base.log('lgbm_experiment_complete', seconds=result['elapsed_seconds'])


if __name__ == '__main__':
    main()
