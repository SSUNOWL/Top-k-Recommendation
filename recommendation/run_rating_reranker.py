"""Train/evaluate rating-conditioned rerankers on locked nested holdouts (CPU).

Existing v1 sources/artifacts are read-only controls. Private examples, fitted
models, split memberships and predictions are persisted under experiments.
Run: python -X utf8 -u recommendation/run_rating_reranker.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import platform
import time
from pathlib import Path

import joblib
import numba
import numpy as np
import pandas as pd
from scipy import sparse
import sklearn
from threadpoolctl import threadpool_limits
import torch

import itemknn as core
import run_itemset_reranker as parent_code
from benchmark_protocol import array_hash, metrics
from itemset_features import ItemsetFeatures, frequent_triples
from itemset_low_memory_training import fit_compressed_blocks
from itemset_tree_inference import NumericTreeInference
from rating_features import RatingFeatures, FEATURE_NAMES as RATING_NAMES, STAT_NAMES


BASE_WIDTH = len(parent_code.FEATURE_NAMES)
FEATURE_NAMES = parent_code.FEATURE_NAMES + RATING_NAMES
ARM_COLUMNS = {
    'pair_triple': list(range(BASE_WIDTH)),
    'rating_stats': list(range(BASE_WIDTH + len(STAT_NAMES))),
    'rating_relations': list(range(BASE_WIDTH)) + list(range(BASE_WIDTH+len(STAT_NAMES), len(FEATURE_NAMES))),
    'ratings_all': list(range(len(FEATURE_NAMES))),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def write_npz(path, **arrays):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def rating_batches(x, fitting, graph, settings, config):
    """Reproduce the parent feature/candidate arithmetic; append rating columns."""
    started = last_log = time.perf_counter()
    gram, frequency = core.gram_matrix(x, 0)
    keys, counts = frequent_triples(x, gram)
    old = ItemsetFeatures(x, gram, frequency, keys, counts)
    knn = core.fit_from_gram(gram, frequency, core.Config(**settings['itemknn']))
    rating = RatingFeatures(fitting, x, knn, graph, **config['rating_features'])
    parent_code.log('rating_source_ready', **rating.summary)
    del keys, counts
    gc.collect()
    parent_code.log('rating_ease_fit_start', interactions=x.nnz)
    weights = parent_code.fit_ease(x, settings['ease_lambda'])
    parent_code.log('rating_ease_fit_done', seconds=round(time.perf_counter()-started, 2))
    for lo, hi, xb, ks, es, cs, lists in parent_code.batches(x, knn, weights, graph):
        fused = parent_code.raw_scores(ks, es, cs)
        rows, pools, tops = [], [], []
        for local, user in enumerate(range(lo, hi)):
            t20 = [lists[k][local] for k in ['knn20', 'ease20', 'content20']]
            t100 = [lists[k][local] for k in ['knn100', 'ease100', 'content100']]
            pool = np.unique(np.concatenate(t20+t100))
            values = np.column_stack([scores[local, pool] for scores in [ks, es, cs]])
            maxima = np.array([max(float(scores[local].max()), 1e-12) for scores in [ks, es, cs]])
            ranks = np.zeros((len(pool), 3), np.float32)
            for col, ids in enumerate(t100):
                ranks[np.searchsorted(pool, ids), col] = 1/(np.arange(len(ids))+1)
            base = np.column_stack([
                values, values/maxima, ranks, (ranks > 0).sum(axis=1), fused[local, pool],
                np.full(len(pool), np.log1p(x.indptr[user+1]-x.indptr[user])), np.log1p(frequency[pool])])
            previous = np.column_stack([base, old.transform(user, pool)]).astype(np.float32)
            rows.append(np.column_stack([previous, rating.transform(user, pool)]))
            pools.append(pool)
            tops.append(parent_code.rank_pool(fused[local], pool))
        yield lo, rows, pools, np.asarray(tops), rating.summary
        if time.perf_counter()-last_log >= 20:
            parent_code.log('rating_feature_progress', users=hi, total=x.shape[0],
                            seconds=round(time.perf_counter()-started, 1))
            last_log = time.perf_counter()


def prepare_splits(df, shape, config, parent, parent_result, out):
    """Freeze both memberships before fitting/evaluating either experiment."""
    manifests = {}
    for spec in config['splits']:
        folder = out/spec['name']
        folder.mkdir(exist_ok=True)
        path = folder/'split_rows.npz'
        manifest_path = folder/'split_manifest.json'
        if path.exists() and manifest_path.exists():
            info = read_json(manifest_path)
            assert core.sha256(path) == info['archive_sha256']
            with np.load(path, allow_pickle=False) as archive:
                rows = {key:archive[key].copy() for key in archive.files}
        else:
            if spec['replay_parent']:
                with np.load(parent/'split_rows.npz', allow_pickle=False) as archive:
                    rows = {key:archive[key].copy() for key in archive.files}
            else:
                outer_x, outer_y, outer_val = core.split(df, shape, spec['outer_seed'])
                outer_fit = np.setdiff1d(np.arange(len(df)), outer_val, assume_unique=True)
                inner_x, inner_y, inner_local = core.split(df.iloc[outer_fit].reset_index(drop=True), shape,
                                                          spec['inner_seed'])
                inner_val = outer_fit[inner_local]
                rows = {'outer_fit':outer_fit, 'outer_val':outer_val, 'inner_val':inner_val,
                        'inner_fit':np.setdiff1d(outer_fit, inner_val, assume_unique=True)}
                del outer_x, outer_y, inner_x, inner_y
            write_npz(path, **rows)
            info = {**spec, 'archive_sha256':core.sha256(path),
                    'row_hashes':{key:array_hash(ids) for key, ids in rows.items()},
                    'row_counts':{key:len(ids) for key, ids in rows.items()}}
            core.save_json(manifest_path, info)
        for key, ids in rows.items():
            assert np.all(np.diff(ids) > 0) and ids.min() >= 0 and ids.max() < len(df)
            assert array_hash(ids) == info['row_hashes'][key]
            if spec['replay_parent']:
                assert array_hash(ids) == parent_result['splits']['row_hashes'][key]
        assert not np.intersect1d(rows['inner_fit'], rows['inner_val']).size
        assert not np.intersect1d(rows['outer_fit'], rows['outer_val']).size
        np.testing.assert_array_equal(np.union1d(rows['inner_fit'], rows['inner_val']), rows['outer_fit'])
        np.testing.assert_array_equal(np.union1d(rows['outer_fit'], rows['outer_val']), np.arange(len(df)))
        manifests[spec['name']] = info
    core.save_json(out/'locked_splits.json', manifests)
    return manifests


def build_training(x, y, fitting, graph, settings, config, training_config, parent, replay, out):
    folder = out/'training'
    folder.mkdir(exist_ok=True)
    manifest_path = folder/'manifest.json'
    saved_manifest = read_json(manifest_path) if manifest_path.exists() else None
    if saved_manifest:
        for block in saved_manifest['blocks']:
            assert core.sha256(folder/block['file']) == block['sha256']
        if all((out/f'{arm}.joblib').exists() and (out/f'{arm}.json').exists() for arm in config['arms']):
            return saved_manifest, None
    reference = read_json(parent/'training/manifest.json') if replay else None
    parent_blocks = {block['file']:block for block in reference['blocks']} if replay else {}
    rng = np.random.default_rng(training_config['negative_sample_seed'])
    blocks, cache, total, positives, candidate_rows = [], [], 0, 0, 0
    for lo, features, pools, _, rating_summary in rating_batches(x, fitting, graph, settings, config):
        selected_rows, targets, weights, items, negatives = [], [], [], [], []
        for local, (values, pool) in enumerate(zip(features, pools)):
            user = lo+local
            truth = y.indices[y.indptr[user]:y.indptr[user+1]]
            labels = np.isin(pool, truth)
            chosen, weight = parent_code.sample_candidates(labels, training_config['negative_candidates_per_user'], rng)
            selected_rows.append(values[chosen]); targets.append(labels[chosen]); weights.append(weight)
            items.append(pool[chosen]); negatives.append(int((~labels).sum()))
            candidate_rows += len(pool)
        values, labels, weight = np.concatenate(selected_rows), np.concatenate(targets), np.concatenate(weights)
        assert values.dtype == np.float32 and np.isfinite(values).all()
        name = f'batch_{lo:05}.npz'
        if replay:
            source = parent/'training'/name
            assert core.sha256(source) == parent_blocks[name]['sha256']
            with np.load(source, allow_pickle=False) as saved:
                np.testing.assert_array_equal(values[:, :BASE_WIDTH], saved['features'])
                np.testing.assert_array_equal(labels, saved['labels'])
                np.testing.assert_array_equal(weight, saved['weights'])
        path = folder/name
        payload = dict(labels=labels, weights=weight, items=np.concatenate(items),
                       offsets=np.r_[0, np.cumsum([len(ids) for ids in items])].astype(np.int32),
                       first_user=np.int32(lo), negative_pool_counts=np.asarray(negatives, np.int32))
        if saved_manifest:
            with np.load(path, allow_pickle=False) as saved:
                for key, value in payload.items():
                    np.testing.assert_array_equal(saved[key], value)
        else:
            write_npz(path, **payload)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, features=values)
        cache.append(buffer.getvalue())
        total += len(labels); positives += int(labels.sum())
        record = {'file':name, 'rows':len(labels), 'sha256':core.sha256(path),
                  'features_sha256':digest(values), 'base_features_sha256':digest(values[:, :BASE_WIDTH]),
                  'rating_features_sha256':digest(values[:, BASE_WIDTH:])}
        if saved_manifest:
            saved = saved_manifest['blocks'][len(blocks)]
            for key in record:
                assert record[key] == saved[key], 'Restored training examples changed'
        blocks.append(record)
    if replay:
        assert total == reference['sampled_rows'] and positives == reference['positive_rows']
    manifest = {'blocks':blocks, 'features':FEATURE_NAMES, 'sampled_rows':total, 'positive_rows':positives,
                'candidate_rows':candidate_rows, 'rating_summary':rating_summary,
                'storage':'Compressed features in RAM; sample IDs, labels, weights and exact feature hashes on disk.',
                'parent_features_labels_weights_identical':True if replay else None}
    core.save_json(manifest_path, manifest)
    parent_code.log('rating_training_ready', split=out.name, rows=total, positives=positives)
    return manifest, cache


def fit_models(manifest, cache, config, training_config, parent, replay, out):
    bundles = {}
    n = manifest['sampled_rows']
    for arm in config['arms']:
        path = out/f'{arm}.joblib'
        stamp = out/f'{arm}.json'
        if path.exists() and stamp.exists():
            assert core.sha256(path) == read_json(stamp)['sha256']
            bundles[arm] = joblib.load(path)
            continue
        columns = ARM_COLUMNS[arm]
        started = time.perf_counter()
        if arm == 'pair_triple' and replay:
            model = joblib.load(parent/'base_pair_triple.joblib')
        else:
            labels, weights = np.empty(n, bool), np.empty(n, np.float64)
            compressed, cursor = [], 0
            assert cache is not None and len(cache) == len(manifest['blocks'])
            for blob, block in zip(cache, manifest['blocks']):
                source = out/'training'/block['file']
                assert core.sha256(source) == block['sha256']
                with np.load(io.BytesIO(blob), allow_pickle=False) as data:
                    full = data['features']
                    assert digest(full) == block['features_sha256']
                    values = np.ascontiguousarray(full[:, columns])
                with np.load(source, allow_pickle=False) as data:
                    end = cursor+len(values)
                    labels[cursor:end], weights[cursor:end] = data['labels'], data['weights']
                    cursor = end
                buffer = io.BytesIO()
                np.savez_compressed(buffer, features=values)
                compressed.append(buffer.getvalue())
            assert cursor == n and int(labels.sum()) == manifest['positive_rows']
            parent_code.log('rating_tree_fit_start', split=out.name, arm=arm, rows=n, features=len(columns))
            model = fit_compressed_blocks(compressed, (n, len(columns)), labels, weights, training_config['model'])
            del compressed, labels, weights, values, full, buffer
            gc.collect()
        bundle = {'model':model, 'columns':columns, 'features':[FEATURE_NAMES[i] for i in columns],
                  'arm':arm, 'training_manifest_sha256':core.sha256(out/'training/manifest.json')}
        temporary = path.with_suffix('.tmp')
        joblib.dump(bundle, temporary); temporary.replace(path)
        core.save_json(stamp, {'sha256':core.sha256(path), 'columns':columns,
                              'seconds':round(time.perf_counter()-started, 2)})
        bundles[arm] = bundle
        parent_code.log('rating_tree_fit_done', split=out.name, arm=arm,
                        seconds=round(time.perf_counter()-started, 2))
    if cache is not None:
        cache.clear()
    return bundles


def evaluate(x, y, fitting, graph, settings, config, training_config, bundles, parent, replay, out):
    names = ['current_v1', *config['arms']]
    tops = {name:np.empty((x.shape[0], 20), np.int32) for name in names}
    sizes, pool_hits = np.zeros(x.shape[0], np.int32), np.zeros(x.shape[0], np.int32)
    engines = {name:NumericTreeInference(bundle['model']) for name, bundle in bundles.items()}
    checkpoints = out/'evaluation'
    checkpoints.mkdir(exist_ok=True)
    for lo, features, pools, fusion, rating_summary in rating_batches(x, fitting, graph, settings, config):
        hi = lo+len(features)
        path = checkpoints/f'batch_{lo:05}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                for name in names:
                    tops[name][lo:hi] = saved[name]
                sizes[lo:hi], pool_hits[lo:hi] = saved['sizes'], saved['pool_hits']
            # The first real batch still independently checks inference on resume.
            if lo:
                continue
        values = np.concatenate(features)
        offsets = np.r_[0, np.cumsum([len(pool) for pool in pools])]
        tops['current_v1'][lo:hi] = fusion
        for name, bundle in bundles.items():
            active = np.ascontiguousarray(values[:, bundle['columns']])
            scores = engines[name].predict(active)
            if lo == 0:
                np.testing.assert_array_equal(scores, bundle['model'].predict_proba(active)[:, 1])
            for local, pool in enumerate(pools):
                score = scores[offsets[local]:offsets[local+1]]
                tops[name][lo+local] = pool[np.lexsort((pool, -score))[:20]]
        for local, pool in enumerate(pools):
            user = lo+local
            sizes[user] = len(pool)
            pool_hits[user] = np.isin(pool, y.indices[y.indptr[user]:y.indptr[user+1]]).sum()
        write_npz(path, **{name:values[lo:hi] for name, values in tops.items()},
                  sizes=sizes[lo:hi], pool_hits=pool_hits[lo:hi])
    results, hits, artifacts = {}, {}, {}
    low_users = np.zeros(x.shape[0], bool)
    low_users[fitting.loc[fitting.rating <= config['rating_features']['low_max'], 'user_id'].to_numpy()] = True
    denominator = np.minimum(20, np.diff(y.indptr))
    for name, top in tops.items():
        results[name], hits[name] = metrics(top, y, x)
        results[name]['user_rating_segments'] = {}
        for label, mask in [('has_low_rating', low_users), ('no_low_rating', ~low_users)]:
            den = int(denominator[mask].sum())
            results[name]['user_rating_segments'][label] = {
                'users':int(mask.sum()), 'hits':int(hits[name][mask].sum()), 'denominator':den,
                'official_recall20':float(hits[name][mask].sum()/den) if den else None}
        path = out/f'predictions_{name}.npz'
        write_npz(path, top20=top, hits=hits[name])
        artifacts[name] = {'file':path.name, 'sha256':core.sha256(path)}
        with np.load(path, allow_pickle=False) as saved:
            checked, checked_hits = metrics(saved['top20'], y, x)
            assert checked['hits'] == results[name]['hits']
            np.testing.assert_array_equal(checked_hits, saved['hits'])
        parent_code.log('rating_metric', split=out.name, arm=name, hits=results[name]['hits'],
                        recall=results[name]['official_recall20'])
    if replay:
        for name, old in [('current_v1', 'current_v1'), ('pair_triple', 'base_pair_triple')]:
            with np.load(parent/f'predictions_{old}.npz', allow_pickle=False) as saved:
                np.testing.assert_array_equal(tops[name], saved['top20'])
    pairs = [('pair_triple', name) for name in config['arms'] if name != 'pair_triple']
    pairs += [('rating_stats', 'ratings_all'), ('rating_relations', 'ratings_all')]
    comparisons = {f'{b}_minus_{a}':parent_code.paired_interval(hits[a], hits[b], denominator, training_config)
                   for a, b in pairs}
    return {'metrics':results, 'comparisons':comparisons, 'predictions':artifacts,
            'candidate_pool':{'rows':int(sizes.sum()), 'mean_size':float(sizes.mean()),
                              'hits':int(pool_hits.sum()), 'uncapped_recall':float(pool_hits.sum()/y.nnz)},
            'rating_summary':rating_summary, 'parent_control_predictions_identical':True if replay else None,
            'numeric_inference_identical_to_sklearn_on_first_batch':True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=core.ROOT/'configs/rating_reranker_v1.json')
    parser.add_argument('--output', type=Path, default=core.ROOT/'experiments/rating_reranker_v1_compact')
    args = parser.parse_args()
    config = read_json(args.config)
    assert set(config['arms']) == set(ARM_COLUMNS)
    parent = core.ROOT/config['parent_experiment']
    old = read_json(parent/'results.json')
    training_config = old['provenance']['config']
    settings_path = core.ROOT/'configs/fixed_validation_v1.json'
    settings = read_json(settings_path)
    graph_path = core.ROOT/'experiments/metadata_v1/graph_title_features_categories.npz'
    for name, expected in old['provenance']['source_sha256'].items():
        assert core.sha256(Path(__file__).parent/name) == expected, f'Parent source changed: {name}'
    assert core.sha256(core.DEFAULT_DATA/'train.csv') == old['provenance']['train_sha256']
    assert core.sha256(graph_path) == old['provenance']['graph_sha256']
    assert core.sha256(settings_path) == old['provenance']['base_config_sha256']
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/'results.json').exists():
        raise FileExistsError('Completed experiment exists; choose a new output directory')
    sources = ['run_rating_reranker.py', 'rating_features.py', 'itemset_low_memory_training.py', 'itemset_tree_inference.py']
    provenance = {'config':config, 'config_sha256':core.sha256(args.config),
                  'parent_results_sha256':core.sha256(parent/'results.json'),
                  'parent_splits_sha256':core.sha256(parent/'split_rows.npz'),
                  'parent_training_manifest_sha256':core.sha256(parent/'training/manifest.json'),
                  'parent_model_sha256':core.sha256(parent/'base_pair_triple.joblib'),
                  'parent_prediction_sha256':{name:core.sha256(parent/f'predictions_{name}.npz')
                                              for name in ['current_v1', 'base_pair_triple']},
                  'sources':{name:core.sha256(Path(__file__).parent/name) for name in sources},
                  'parent_provenance':old['provenance'],
                  'versions':{'python':platform.python_version(), 'numpy':np.__version__,
                              'sklearn':sklearn.__version__, 'torch':torch.__version__, 'numba':numba.__version__}}
    if (out/'provenance.json').exists():
        assert read_json(out/'provenance.json') == provenance, 'Resume inputs/source changed'
    else:
        core.save_json(out/'provenance.json', provenance)
    started = time.perf_counter()
    with threadpool_limits(limits=config['threads']):
        torch.set_num_threads(config['threads'])
        numba.set_num_threads(config['threads'])
        df, _, shape = core.read_data(core.DEFAULT_DATA)
        raw = pd.read_csv(core.DEFAULT_DATA/'train.csv', usecols=['user_id', 'item_id', 'rating'])
        np.testing.assert_array_equal(raw[['user_id', 'item_id']].to_numpy(), df[['user_id', 'item_id']].to_numpy())
        df['rating'] = raw.rating.to_numpy(dtype=np.float64)
        del raw
        split_manifests = prepare_splits(df, shape, config, parent, old, out)
        graph = sparse.load_npz(graph_path)
        completed = {}
        for spec in config['splits']:
            folder = out/spec['name']
            if (folder/'results.json').exists():
                completed[spec['name']] = read_json(folder/'results.json')
                continue
            split_started = time.perf_counter()
            with np.load(folder/'split_rows.npz', allow_pickle=False) as archive:
                rows = {key:archive[key].copy() for key in archive.files}
            fitting = df.iloc[rows['inner_fit']]
            x, y = core.matrix(fitting, shape), core.matrix(df.iloc[rows['inner_val']], shape)
            assert x.multiply(y).nnz == 0
            training, cache = build_training(x, y, fitting, graph, settings, config, training_config, parent,
                                             spec['replay_parent'], folder)
            del x, y, fitting
            gc.collect()
            bundles = fit_models(training, cache, config, training_config, parent, spec['replay_parent'], folder)
            fitting = df.iloc[rows['outer_fit']]
            x, y = core.matrix(fitting, shape), core.matrix(df.iloc[rows['outer_val']], shape)
            assert x.multiply(y).nnz == 0
            evaluated = evaluate(x, y, fitting, graph, settings, config, training_config, bundles,
                                 parent, spec['replay_parent'], folder)
            result = {'split':split_manifests[spec['name']],
                      'training':{key:value for key, value in training.items() if key != 'blocks'},
                      'models':{name:read_json(folder/f'{name}.json') for name in config['arms']},
                      **evaluated, 'elapsed_seconds':round(time.perf_counter()-split_started, 2)}
            core.save_json(folder/'results.json', result)
            completed[spec['name']] = result
            del x, y, fitting, bundles
            gc.collect()
        result = {'experiment_id':config['experiment_id'], 'provenance':provenance, 'splits':completed,
                  'primary_arm':config['primary_arm'], 'arm_features':{name:[FEATURE_NAMES[i] for i in columns]
                                                                     for name, columns in ARM_COLUMNS.items()},
                  'elapsed_seconds':round(time.perf_counter()-started, 2),
                  'limitations':['Fresh membership is another overlapping random split of the same dataset, not an external test.',
                                 'Pointwise classification; all rating levels remain positive interaction targets.',
                                 'No purchase chronology, causal replacement claims or substitute/complement labels.',
                                 'Fixed top100-per-source candidates; no new candidate retrieval experiment.',
                                 'One fixed tree configuration; conditional user bootstrap excludes model/split uncertainty.',
                                 'Catalog-wide aggregate ratings, review text and images are not used.'],
                  'submission_performed':False}
        core.save_json(out/'results.json', result)
        core.save_json(core.ROOT/'reports'/f"{config['experiment_id']}.json", result)
        parent_code.log('rating_complete', seconds=result['elapsed_seconds'])


if __name__ == '__main__':
    main()
