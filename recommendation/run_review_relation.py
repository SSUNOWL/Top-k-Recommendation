"""Add only review affinity and rating-conditioned user-item relations to baseline."""
from __future__ import annotations

import argparse
import gc
import io
import platform
import sys
import time
from pathlib import Path

import joblib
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
from benchmark_protocol import metrics
from itemset_low_memory_training import fit_compressed_blocks
from itemset_tree_inference import NumericTreeInference
from review_features import FEATURE_NAMES as REVIEW_NAMES, load_or_fit

OLD_COLUMNS = previous_code.ARM_COLUMNS['rating_relations']
RELATION_WIDTH = len(OLD_COLUMNS)
FEATURE_NAMES = [previous_code.FEATURE_NAMES[i] for i in OLD_COLUMNS]+REVIEW_NAMES
ARM_COLUMNS = {'baseline':list(range(previous_code.BASE_WIDTH)),
               'relations':list(range(RELATION_WIDTH)),
               'reviews':list(range(previous_code.BASE_WIDTH))+list(range(RELATION_WIDTH, len(FEATURE_NAMES))),
               'reviews_relations':list(range(len(FEATURE_NAMES)))}
CONTROLS = {'baseline':'pair_triple', 'relations':'rating_relations'}
read = previous_code.read_json
write_npz = previous_code.write_npz
digest = previous_code.digest


def training_features(x, y, fitting, graph, settings, rating_config, reviews, previous_folder, out):
    target = out/'training'
    target.mkdir(exist_ok=True)
    source_manifest = previous_folder/'training/manifest.json'
    reference = read(source_manifest)
    request = {'parent_training_manifest_sha256':core.sha256(source_manifest),
               'review_encoder_manifest_sha256':core.sha256(out/'text_inner/manifest.json')}
    if (target/'manifest.json').exists():
        saved = read(target/'manifest.json')
        assert saved['request'] == request
        for block in saved['blocks']:
            assert core.sha256(target/block['file']) == block['sha256']
        return saved
    records, sampled, positives = [], 0, 0
    for lo, old_rows, pools, _, _ in previous_code.rating_batches(x, fitting, graph, settings, rating_config):
        record = reference['blocks'][len(records)]
        source = previous_folder/'training'/record['file']
        assert core.sha256(source) == record['sha256']
        rows, old_selected = [], []
        with np.load(source, allow_pickle=False) as saved:
            assert int(saved['first_user']) == lo
            offsets, ids = saved['offsets'], saved['items']
            for local, (old, pool) in enumerate(zip(old_rows, pools)):
                a, b = offsets[local:local+2]
                items = ids[a:b]
                positions = np.searchsorted(pool, items)
                np.testing.assert_array_equal(pool[positions], items)
                target_labels = y[lo+local][:, items].toarray().ravel().astype(bool)
                np.testing.assert_array_equal(target_labels, saved['labels'][a:b])
                original = old[positions]
                old_selected.append(original)
                rows.append(np.column_stack([original[:, OLD_COLUMNS], reviews.transform(lo+local, items)]))
            original = np.concatenate(old_selected)
            assert digest(original) == record['features_sha256'], 'Original training features changed'
            values = np.concatenate(rows)
            labels, weights = saved['labels'].copy(), saved['weights'].copy()
        path = target/record['file']
        write_npz(path, features=values, labels=labels, weights=weights)
        records.append({'file':path.name, 'rows':len(labels), 'sha256':core.sha256(path),
                        'parent_sample_sha256':record['sha256'], 'features_sha256':digest(values),
                        'baseline_features_sha256':digest(values[:, :previous_code.BASE_WIDTH]),
                        'review_features_sha256':digest(values[:, RELATION_WIDTH:])})
        sampled += len(labels); positives += int(labels.sum())
    assert sampled == reference['sampled_rows'] and positives == reference['positive_rows']
    manifest = {'request':request, 'features':FEATURE_NAMES, 'blocks':records,
                'sampled_rows':sampled, 'positive_rows':positives,
                'all_parent_features_labels_weights_identical':True}
    core.save_json(target/'manifest.json', manifest)
    base.log('review_training_ready', split=out.name, sampled_rows=sampled, positives=positives)
    return manifest


def fit_models(manifest, training_config, previous_folder, out):
    bundles = {}
    n = manifest['sampled_rows']
    for arm, columns in ARM_COLUMNS.items():
        path, stamp = out/f'{arm}.joblib', out/f'{arm}.json'
        if path.exists() and stamp.exists():
            assert core.sha256(path) == read(stamp)['sha256']
            bundles[arm] = joblib.load(path)
            continue
        started = time.perf_counter()
        if arm in CONTROLS:
            old_path = previous_folder/f'{CONTROLS[arm]}.joblib'
            old = joblib.load(old_path)
            assert old['features'] == [FEATURE_NAMES[i] for i in columns]
            model = old['model']
            origin = {'kind':'frozen_parent', 'parent_model_sha256':core.sha256(old_path)}
        else:
            compressed, labels, weights = [], np.empty(n, bool), np.empty(n, np.float64)
            cursor = 0
            for block in manifest['blocks']:
                source = out/'training'/block['file']
                assert core.sha256(source) == block['sha256']
                with np.load(source, allow_pickle=False) as saved:
                    values = np.ascontiguousarray(saved['features'][:, columns])
                    end = cursor+len(values)
                    labels[cursor:end], weights[cursor:end] = saved['labels'], saved['weights']
                stream = io.BytesIO(); np.savez_compressed(stream, features=values)
                compressed.append(stream.getvalue()); cursor = end
            assert cursor == n and int(labels.sum()) == manifest['positive_rows']
            base.log('review_model_fit_start', split=out.name, arm=arm, features=len(columns), rows=n)
            model = fit_compressed_blocks(compressed, (n, len(columns)), labels, weights, training_config['model'])
            origin = {'kind':'trained_on_same_parent_samples',
                      'training_manifest_sha256':core.sha256(out/'training/manifest.json')}
            del compressed, labels, weights, values, stream
            gc.collect()
        bundle = {'model':model, 'columns':columns, 'features':[FEATURE_NAMES[i] for i in columns],
                  'arm':arm, 'origin':origin}
        temporary = path.with_suffix('.tmp'); joblib.dump(bundle, temporary); temporary.replace(path)
        core.save_json(stamp, {'sha256':core.sha256(path), 'origin':origin,
                              'seconds':round(time.perf_counter()-started, 2)})
        bundles[arm] = bundle
        base.log('review_model_ready', split=out.name, arm=arm, seconds=round(time.perf_counter()-started, 2))
    return bundles


def evaluate(x, y, fitting, graph, settings, rating_config, reviews, bundles, training_config, previous_folder, out):
    tops = {arm:np.empty((x.shape[0], 20), np.int32) for arm in ARM_COLUMNS}
    engines = {arm:NumericTreeInference(bundle['model']) for arm, bundle in bundles.items()}
    sizes, pool_hits = np.zeros(x.shape[0], np.int32), np.zeros(x.shape[0], np.int32)
    checkpoint = out/'evaluation'; checkpoint.mkdir(exist_ok=True)
    records = []
    for lo, old_rows, pools, _, _ in previous_code.rating_batches(x, fitting, graph, settings, rating_config):
        hi = lo+len(pools)
        path = checkpoint/f'batch_{lo:05}.npz'
        stamp = path.with_suffix('.json')
        if lo and path.exists() and stamp.exists():
            record = read(stamp)
            assert core.sha256(path) == record['sha256']
            with np.load(path, allow_pickle=False) as saved:
                for arm in ARM_COLUMNS:
                    tops[arm][lo:hi] = saved[arm]
                sizes[lo:hi], pool_hits[lo:hi] = saved['sizes'], saved['pool_hits']
            records.append(record)
            continue
        rows = [np.column_stack([old[:, OLD_COLUMNS], reviews.transform(lo+local, pool)])
                for local, (old, pool) in enumerate(zip(old_rows, pools))]
        features = np.concatenate(rows)
        offsets = np.r_[0, np.cumsum(list(map(len, pools)))]
        for arm, bundle in bundles.items():
            active = features[:, bundle['columns']]
            scores = engines[arm].predict(active)
            if lo == 0:
                np.testing.assert_array_equal(scores, bundle['model'].predict_proba(active)[:, 1])
            for local, pool in enumerate(pools):
                values = scores[offsets[local]:offsets[local+1]]
                tops[arm][lo+local] = pool[np.lexsort((pool, -values))[:20]]
        for local, pool in enumerate(pools):
            sizes[lo+local] = len(pool)
            pool_hits[lo+local] = np.isin(pool, y.indices[y.indptr[lo+local]:y.indptr[lo+local+1]]).sum()
        write_npz(path, **{arm:top[lo:hi] for arm, top in tops.items()}, sizes=sizes[lo:hi], pool_hits=pool_hits[lo:hi])
        record = {'file':path.name, 'sha256':core.sha256(path), 'first_user':lo, 'users':hi-lo}
        core.save_json(stamp, record); records.append(record)
    core.save_json(checkpoint/'manifest.json', {'blocks':records})
    measured, hits, artifacts = {}, {}, {}
    for arm, top in tops.items():
        measured[arm], hits[arm] = metrics(top, y, x)
        path = out/f'predictions_{arm}.npz'
        write_npz(path, top20=top, hits=hits[arm])
        artifacts[arm] = {'file':path.name, 'sha256':core.sha256(path)}
        base.log('review_metric', split=out.name, arm=arm, hits=measured[arm]['hits'], recall=measured[arm]['official_recall20'])
    for arm, old_arm in CONTROLS.items():
        with np.load(previous_folder/f'predictions_{old_arm}.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(tops[arm], saved['top20'])
            np.testing.assert_array_equal(hits[arm], saved['hits'])
    pairs = [('baseline', 'relations'), ('baseline', 'reviews'), ('baseline', 'reviews_relations'),
             ('relations', 'reviews_relations'), ('reviews', 'reviews_relations')]
    comparisons = {f'{b}_minus_{a}':base.paired_interval(hits[a], hits[b], np.minimum(20, np.diff(y.indptr)), training_config)
                   for a, b in pairs}
    return {'metrics':measured, 'comparisons':comparisons, 'predictions':artifacts,
            'candidate_pool':{'mean_size':float(sizes.mean()), 'hits':int(pool_hits.sum()),
                              'uncapped_recall':float(pool_hits.sum()/y.nnz)},
            'parent_control_predictions_identical':True,
            'numeric_inference_identical_on_first_batch':True,
            'evaluation_manifest_sha256':core.sha256(checkpoint/'manifest.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=core.ROOT/'configs/review_relation_v1.json')
    parser.add_argument('--output', type=Path, default=core.ROOT/'experiments/review_relation_v1')
    args = parser.parse_args()
    config = read(args.config)
    assert config['arms'] == list(ARM_COLUMNS) and config['primary_arm'] == 'reviews_relations'
    previous_folder = core.ROOT/config['parent_experiment']
    previous = read(previous_folder/'results.json')
    assert core.sha256(previous_folder/'results.json') == read(previous_folder/'verification.json')['result_sha256']
    versions = {'python':platform.python_version(), 'numpy':np.__version__, 'sklearn':sklearn.__version__,
                'torch':torch.__version__, 'numba':numba.__version__}
    assert versions == previous['provenance']['versions'], 'Use the isolated experiment runtime matching the parent versions'
    old = previous['provenance']['parent_provenance']
    for name, expected in {**old['source_sha256'], **previous['provenance']['sources']}.items():
        assert core.sha256(Path(__file__).parent/name) == expected
    train_path = core.DEFAULT_DATA/'train.csv'
    reviews_path = core.DEFAULT_DATA/'train_reviews.jsonl'
    settings_path = core.ROOT/'configs/fixed_validation_v1.json'
    graph_path = core.ROOT/'experiments/metadata_v1/graph_title_features_categories.npz'
    for path, key in [(train_path, 'train_sha256'), (settings_path, 'base_config_sha256'), (graph_path, 'graph_sha256')]:
        assert core.sha256(path) == old[key]
    artifacts = {}
    for split in config['splits']:
        details = previous['splits'][split]
        expected = {'split_rows.npz':details['split']['archive_sha256']}
        expected['training/manifest.json'] = joblib.load(previous_folder/split/'pair_triple.joblib')['training_manifest_sha256']
        expected.update({f'{arm}.joblib':details['models'][arm]['sha256'] for arm in CONTROLS.values()})
        expected.update({f'predictions_{arm}.npz':details['predictions'][arm]['sha256'] for arm in CONTROLS.values()})
        for filename, digest_value in expected.items():
            assert core.sha256(previous_folder/split/filename) == digest_value
            artifacts[f'{split}/{filename}'] = digest_value
    provenance = {'config':config, 'config_sha256':core.sha256(args.config),
                  'parent_result_sha256':core.sha256(previous_folder/'results.json'),
                  'parent_artifacts':artifacts, 'parent_provenance':previous['provenance'],
                  'review_source_sha256':core.sha256(reviews_path),
                  'sources':{name:core.sha256(Path(__file__).parent/name) for name in
                             ['review_features.py', 'run_review_relation.py']},
                  'versions':{**versions, 'scipy':scipy.__version__}, 'python_executable':sys.executable}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/'results.json').exists():
        raise FileExistsError('Completed experiment exists; choose a new output directory')
    if (out/'provenance.json').exists():
        assert read(out/'provenance.json') == provenance, 'Resume source, runtime or inputs changed'
    else:
        core.save_json(out/'provenance.json', provenance)
    preexisting_text = {f'{name}/{phase}':read(out/name/phase/'manifest.json')['summary']['elapsed_seconds']
                        for name in config['splits'] for phase in ['text_inner', 'text_outer']
                        if (out/name/phase/'manifest.json').exists()}
    started = time.perf_counter()
    settings = read(settings_path)
    rating_config = previous['provenance']['config']
    training_config = old['config']
    splits = {}
    with threadpool_limits(limits=config['threads']):
        torch.set_num_threads(config['threads']); numba.set_num_threads(config['threads'])
        df = pd.read_csv(train_path, usecols=['user_id', 'item_id', 'rating'])
        shape = int(df.user_id.max())+1, int(df.item_id.max())+1
        graph = sparse.load_npz(graph_path)
        for name in config['splits']:
            folder = out/name; folder.mkdir(exist_ok=True)
            if (folder/'results.json').exists():
                splits[name] = read(folder/'results.json'); continue
            split_started = time.perf_counter()
            with np.load(previous_folder/name/'split_rows.npz', allow_pickle=False) as saved:
                rows = {key:saved[key].copy() for key in saved.files}
            fitting = df.iloc[rows['inner_fit']]
            x, y = core.matrix(fitting, shape), core.matrix(df.iloc[rows['inner_val']], shape)
            assert not x.multiply(y).nnz
            reviews, inner_encoder = load_or_fit(fitting, x, reviews_path, config['text'], folder/'text_inner')
            manifest = training_features(x, y, fitting, graph, settings, rating_config, reviews,
                                         previous_folder/name, folder)
            del reviews, x, y, fitting; gc.collect()
            bundles = fit_models(manifest, training_config, previous_folder/name, folder)
            fitting = df.iloc[rows['outer_fit']]
            x, y = core.matrix(fitting, shape), core.matrix(df.iloc[rows['outer_val']], shape)
            assert not x.multiply(y).nnz
            reviews, outer_encoder = load_or_fit(fitting, x, reviews_path, config['text'], folder/'text_outer')
            evaluation = evaluate(x, y, fitting, graph, settings, rating_config, reviews, bundles,
                                  training_config, previous_folder/name, folder)
            for key, value in evaluation['candidate_pool'].items():
                assert value == previous['splits'][name]['candidate_pool'][key]
            result = {**evaluation,
                      'training':{key:value for key, value in manifest.items() if key != 'blocks'},
                      'training_manifest_sha256':core.sha256(folder/'training/manifest.json'),
                      'text_encoders':{'inner':inner_encoder, 'outer':outer_encoder},
                      'models':{arm:read(folder/f'{arm}.json') for arm in ARM_COLUMNS},
                      'elapsed_seconds':round(time.perf_counter()-split_started, 2)}
            core.save_json(folder/'results.json', result); splits[name] = result
            del x, y, reviews, bundles, fitting; gc.collect()
    result = {'experiment_id':config['experiment_id'], 'provenance':provenance,
              'primary_arm':config['primary_arm'], 'splits':splits,
              'arm_features':{arm:[FEATURE_NAMES[i] for i in columns] for arm, columns in ARM_COLUMNS.items()},
              'preexisting_text_stages_seconds':preexisting_text,
              'elapsed_seconds':round(time.perf_counter()-started, 2), 'submission_performed':False,
              'limitations':['Both overlapping splits were previously evaluated; exploratory follow-up.',
                             'TF-IDF/SVD lexical review profiles, not a pretrained language model or sentiment classifier.',
                             'Fixed 64 dimensions and tree settings, with no outcome-driven search.',
                             'Only fitting reviews enter vocabulary, projections, user and item profiles.',
                             'Relation features are rating-conditioned graph signals, not substitute/complement labels.',
                             'Conditional user bootstrap does not include training/split/experiment-selection uncertainty.']}
    core.save_json(out/'results.json', result)
    core.save_json(core.ROOT/'reports'/f"{config['experiment_id']}.json", result)
    base.log('review_experiment_complete', seconds=result['elapsed_seconds'])


if __name__ == '__main__':
    main()
