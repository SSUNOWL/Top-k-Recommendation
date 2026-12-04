"""Read-only legacy inputs, strict P0 contracts, and isolated N0 candidate caches."""
from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

CF_NAMES = [f'{name}_score' for name in ['knn', 'ease', 'content']]
CF_NAMES += [f'{name}_normalized' for name in ['knn', 'ease', 'content']]
CF_NAMES += [f'{name}_reciprocal_rank100' for name in ['knn', 'ease', 'content']]
CF_NAMES += ['source_count100', 'fused_score', 'log_history_count', 'log_item_count']
NEW_SOURCES = ['multimodal_n0_data.py', 'multimodal_n0_model.py', 'run_multimodal_n0.py', 'test_multimodal_n0.py',
               'multimodal_n0_data_v2.py', 'run_multimodal_n0_v2.py', 'multimodal_cf_validation.py', 'test_multimodal_n0_v2.py', 'fixtures/multimodal_cf_tie_1053.npz']
from multimodal_cf_validation import POLICY, ease_tie_vector, ease_rank_context, validate_cf, save_failure


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(path, expected):
    require(Path(path).is_file() and sha(path) == expected, f'Hash mismatch or missing file: {path}')


def dev_users(n, count, prefix):
    require(0 < count < n, 'Invalid development user count')
    order = sorted(range(n), key=lambda u: (hashlib.sha256(f'{prefix}{u}'.encode('utf-8')).digest(), u))
    dev = np.sort(np.array(order[:count], np.int32))
    train = np.setdiff1d(np.arange(n, dtype=np.int32), dev)
    return train, dev


def load_split(root, split, shape):
    import itemknn as core
    folder = root / 'experiments/rating_reranker_v1_compact' / split
    stamp = read(folder / 'split_manifest.json')
    checked(folder / 'split_rows.npz', stamp['archive_sha256'])
    with np.load(folder / 'split_rows.npz', allow_pickle=False) as saved:
        rows = {key: saved[key].astype(np.int64) for key in ['inner_fit', 'inner_val', 'outer_fit', 'outer_val']}
    df = pd.read_csv(root / 'ssu-data-science-amazon-top-k-recommendation/train.csv',
                     usecols=['user_id', 'item_id', 'rating'])
    for key, indices in rows.items():
        require(digest(indices.astype('<i8')) == stamp['row_hashes'][key], f'Split row hash: {key}')
        require(len(indices) == stamp['row_counts'][key] and np.all(np.diff(indices) > 0), f'Split rows: {key}')
        require(indices[0] >= 0 and indices[-1] < len(df), 'Split index out of bounds')
    require(np.array_equal(np.sort(np.r_[rows['outer_fit'], rows['outer_val']]), np.arange(len(df))), 'Outer partition')
    require(np.array_equal(np.sort(np.r_[rows['inner_fit'], rows['inner_val']]), rows['outer_fit']), 'Inner partition')
    matrices = {key: core.matrix(df.iloc[indices], tuple(shape)) for key, indices in rows.items()}
    for x in matrices.values():
        x.sort_indices()
        require(np.all(x.data == 1) and np.all(np.diff(x.indptr) > 0), 'Duplicate pair or empty user')
    require(matrices['inner_fit'].multiply(matrices['inner_val']).nnz == 0, 'Inner target leaked into history')
    require(matrices['outer_fit'].multiply(matrices['outer_val']).nnz == 0, 'Outer target leaked into history')
    return df, rows, matrices


def cf_rows(x, lo, hi, ks, es, cs, lists, frequency):
    """Exactly the existing 13-feature arithmetic; source masks do not use labels."""
    from fast_benchmark_ranking import raw_scores
    fused = raw_scores(ks, es, cs)
    pools, values, masks = [], [], []
    for local, user in enumerate(range(lo, hi)):
        t20 = [lists[f'{name}20'][local] for name in ['knn', 'ease', 'content']]
        t100 = [lists[f'{name}100'][local] for name in ['knn', 'ease', 'content']]
        pool = np.unique(np.concatenate(t20 + t100))
        raw = np.column_stack([a[local, pool] for a in [ks, es, cs]])
        maxima = np.array([max(float(a[local].max()), 1e-12) for a in [ks, es, cs]])
        ranks = np.zeros((len(pool), 3), np.float32)
        source = np.zeros(len(pool), np.uint8)
        for col, ids in enumerate(t100):
            ranks[np.searchsorted(pool, ids), col] = 1 / (np.arange(len(ids)) + 1)
            source[np.searchsorted(pool, np.union1d(t20[col], ids))] |= 1 << col
        cf = np.column_stack([raw, raw / maxima, ranks, (ranks > 0).sum(axis=1), fused[local, pool],
                              np.full(len(pool), np.log1p(x.indptr[user + 1] - x.indptr[user])),
                              np.log1p(frequency[pool])]).astype(np.float32)
        history = x.indices[x.indptr[user]:x.indptr[user + 1]]
        require(cf.shape == (len(pool), 13) and np.isfinite(cf).all(), 'Invalid CF features')
        require(len(pool) >= 20 and not np.intersect1d(history, pool).size, 'Invalid candidate pool')
        require(np.all(source > 0), 'Candidate without retrieval source')
        pools.append(pool.astype(np.int32)); values.append(cf); masks.append(source)
    return pools, values, masks


def validate_sample(c, f, cmeta, fmeta, pools, values, y, lo, comparison, contexts=None, audit=None):
    """Validate every original sample and preserve labels/weights, including zero-hit users."""
    require(fmeta['parent_sample_sha256'] == cmeta['sha256'], 'Parent sample linkage')
    require(fmeta['baseline_features_sha256'] == cmeta['base_features_sha256'], 'Base feature linkage')
    require(digest(f['features']) == fmeta['features_sha256'], 'Feature array hash')
    require(digest(f['features'][:, :22]) == cmeta['base_features_sha256'], 'First 22 features changed')
    require(np.array_equal(c['labels'], f['labels']) and np.array_equal(c['weights'], f['weights']), 'Sample arrays differ')
    require(int(c['first_user']) == lo and len(c['offsets']) == len(pools) + 1, 'Sample user offsets')
    require(c['offsets'][0] == 0 and c['offsets'][-1] == len(c['items']) and
            np.all(np.diff(c['offsets']) > 0), 'Sample offsets invalid')
    require(f['features'].shape == (len(c['items']), 42), 'Expected 42-feature control cache')
    cf = []
    max_abs = 0.
    for local, (pool, value) in enumerate(zip(pools, values)):
        user = lo + local
        sl = slice(c['offsets'][local], c['offsets'][local + 1])
        ids, labels, weights = c['items'][sl], c['labels'][sl], c['weights'][sl]
        require(np.all(np.diff(ids) > 0) and np.isin(ids, pool).all(), 'Saved sample is not a subset of regenerated pool')
        truth = y.indices[y.indptr[user]:y.indptr[user + 1]]
        full_labels = np.isin(pool, truth)
        require(np.array_equal(labels, np.isin(ids, truth)), 'Saved label disagrees with inner targets')
        require(int(labels.sum()) == int(full_labels.sum()), 'Missing candidate positive')
        negatives = int((~full_labels).sum())
        sampled = int((~labels).sum())
        require(negatives == int(c['negative_pool_counts'][local]) and sampled == min(64, negatives), 'Negative sampling changed')
        wanted = np.ones(len(ids), np.float32)
        if sampled:
            wanted[~labels] = negatives / sampled
        require(np.array_equal(weights, wanted), 'Inverse sampling weights changed')
        selected = value[np.searchsorted(pool, ids)]
        old = f['features'][sl, :13]
        validate_cf(selected, old, ids, user, comparison,
                    contexts.get(user) if contexts is not None else None, audit)
        max_abs = max(max_abs, float(np.abs(selected - old).max(initial=0)))
        cf.append(selected)
    return np.concatenate(cf), max_abs


def load_review_profiles(root, split, fitting, x):
    from review_features import ReviewFeatures
    folder = root / 'experiments/review_relation_v1' / split / 'text_outer'
    manifest = read(folder / 'manifest.json')
    keys = fitting.user_id.to_numpy(dtype=np.int64) * x.shape[1] + fitting.item_id.to_numpy(dtype=np.int64)
    require(digest(np.sort(keys)) == manifest['request']['fitting_keys_sha256'], 'Review profile fitting leakage')
    checked(root / 'recommendation/review_features.py', manifest['request']['source_sha256'])
    for filename, expected in manifest['files'].items():
        checked(folder / filename, expected)
    with np.load(folder / 'profiles.npz', allow_pickle=False) as data:
        return ReviewFeatures(x, data['users'], data['items'])


def candidate_batches(root, x, settings, graph, fitting=None, split=None, log=None, rank_contexts=None):
    """No itemset/rating/review construction on inner N0 path. Outer controls only."""
    import itemknn as core
    from ease_cpu_bounded import fit as fit_ease
    from run_fixed_benchmark import batches
    log = log or (lambda *args, **kwargs: None)
    gram, frequency = core.gram_matrix(x, 0)
    knn = core.fit_from_gram(gram, frequency, core.Config(**settings['itemknn']))
    relation = rating = reviews = None
    if fitting is not None:
        from itemset_features import ItemsetFeatures, frequent_triples
        from rating_features import RatingFeatures
        keys, counts = frequent_triples(x, gram)
        relation = ItemsetFeatures(x, gram, frequency, keys, counts)
        rating = RatingFeatures(fitting, x, knn, graph, **read(root / 'configs/rating_reranker_v1.json')['rating_features'])
        reviews = load_review_profiles(root, split, fitting, x)
    log('ease_fit_start', interactions=x.nnz, backend='CPU_float32_LAPACK')
    weights = fit_ease(x, settings['ease_lambda'])
    log('ease_fit_complete', bytes=weights.numel() * weights.element_size())
    tie = ease_tie_vector(x) if rank_contexts is not None else None
    for lo, hi, _, ks, es, cs, lists in batches(x, knn, weights, graph):
        if rank_contexts is not None:
            rank_contexts.clear()
            rank_contexts.update({u: ease_rank_context(lists['ease100'][u - lo], es[u - lo], tie)
                                  for u in range(lo, hi)})
        pools, values, masks = cf_rows(x, lo, hi, ks, es, cs, lists, frequency)
        controls = None
        if relation is not None:
            controls = np.concatenate([np.column_stack([cf, relation.transform(lo + i, pool),
                rating.transform(lo + i, pool)[:, 12:], reviews.transform(lo + i, pool)]).astype(np.float32)
                for i, (pool, cf) in enumerate(zip(pools, values))])
            require(controls.shape[1] == 42 and np.isfinite(controls).all(), 'Invalid baseline control features')
        yield lo, pools, values, masks, controls
    del weights, gram, knn, relation, rating, reviews
    gc.collect()


def diagnose(size, hits, truth, alone, unique, cumulative, users):
    denom = int(np.minimum(20, truth[users]).sum())
    return {'users': len(users), 'candidates': int(size[users].sum()),
            'mean_candidates': float(size[users].mean()), 'min_candidates': int(size[users].min()),
            'max_candidates': int(size[users].max()), 'candidate_hits': int(hits[users].sum()),
            'zero_hit_users': int((hits[users] == 0).sum()),
            'zero_hit_fraction': float((hits[users] == 0).mean()), 'truth_count': int(truth[users].sum()),
            'official_denominator': denom, 'oracle_recall20': float(np.minimum(20, hits[users]).sum() / denom),
            'candidate_recall_uncapped': float(hits[users].sum() / truth[users].sum()),
            'source_order': ['knn', 'ease', 'content'],
            'source_standalone_hits': alone[users].sum(0).astype(int).tolist(),
            'source_exclusive_hits': unique[users].sum(0).astype(int).tolist(),
            'cumulative_union_hits': cumulative[users].sum(0).astype(int).tolist()}


def prediction_record(top, scores, users, x, y, sizes, pool_hits):
    import itemknn as core
    core.check_predictions(top, x, users)
    relevant = np.asarray(y[np.repeat(users, 20), top.ravel()]).reshape(len(users), 20)
    hits = relevant.sum(1).astype(np.int32)
    counts = np.diff(y.indptr)[users].astype(np.int32)
    require(np.all(counts > 0), 'Evaluation user without truth')
    discounts = 1 / np.log2(np.arange(2, 22))
    metrics = {'official_recall20': float(hits.sum() / np.minimum(20, counts).sum()),
               'hits': int(hits.sum()), 'official_denominator': int(np.minimum(20, counts).sum()),
               'macro_recall20': float(np.mean(hits / counts)), 'uncapped_micro_recall': float(hits.sum() / counts.sum()),
               'ndcg20': float(np.mean((relevant * discounts).sum(1) / np.cumsum(discounts)[np.minimum(20, counts) - 1])),
               'hit_rate20': float((hits > 0).mean()), 'users': len(users)}
    arrays = dict(user_ids=np.asarray(users, np.int32), top20=top.astype(np.int32), scores=scores.astype(np.float32),
                  hits=hits, truth_count=counts, candidate_count=sizes[users], candidate_hits=pool_hits[users])
    return arrays, metrics


def prepare(root, out, config, split, log):
    """Materialize current-environment candidates and verify frozen controls before N0."""
    import joblib
    import lightgbm as lgb
    from itemset_tree_inference import NumericTreeInference
    from multimodal_n0_model import top20
    require(config.get('rank_validation_policy') == POLICY, 'Unsupported rank validation policy')
    df, rows, matrices = load_split(root, split, config['shape'])
    n, items = config['shape']
    train, dev = dev_users(n, config['dev_count'], config['dev_prefix'])
    analysis, cache = out / 'analysis', out / 'cache'
    cache.mkdir()
    np.savez_compressed(analysis / 'users.npz', train_users=train, dev_users=dev)
    for key, x in matrices.items():
        sparse.save_npz(cache / f'{key}.npz', x)
    np.savez_compressed(analysis / 'split_rows.npz', **rows)
    save(analysis / 'split_contract.json', {'split': split, 'source_manifest': read(root / 'experiments/rating_reranker_v1_compact' / split / 'split_manifest.json'),
        'train_users_sha256': digest(train), 'dev_users_sha256': digest(dev), 'dev_prefix': config['dev_prefix'],
        'cf_features': CF_NAMES, 'history_counts': {k: {'min': int(np.diff(v.indptr).min()), 'mean': float(np.diff(v.indptr).mean()), 'max': int(np.diff(v.indptr).max())} for k, v in matrices.items()}})
    settings = read(root / 'configs/fixed_validation_v1.json')
    graph = sparse.load_npz(root / 'experiments/metadata_v1/graph_title_features_categories.npz')
    compact = root / 'experiments/rating_reranker_v1_compact' / split
    feature_dir = root / 'experiments/review_relation_v1' / split
    cm, fm = read(compact / 'training/manifest.json'), read(feature_dir / 'training/manifest.json')
    require(fm['features'][:13] == CF_NAMES and len(fm['features']) == 42, 'Feature order mismatch')
    require(fm['request']['parent_training_manifest_sha256'] == sha(compact / 'training/manifest.json'), 'Training manifest linkage')
    cmapping, fmapping = ({b['file']: b for b in m['blocks']} for m in [cm, fm])
    require(set(cmapping) == set(fmapping), 'Training block sets differ')
    summary = {'split': split, 'candidate_scope': 'all users and all full candidates', 'stages': {}}
    samples = {k: [] for k in ['items', 'features', 'labels', 'weights']}
    lengths, positives, weighted_mass = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.float64)
    positive_items = {k: np.zeros(items, np.int64) for k in ['all', 'gradient', 'dev']}
    dev_mask = np.zeros(n, bool); dev_mask[dev] = True
    cf_max = 0.
    tie_audit, rank_contexts = [], {}
    save(analysis / 'rank_tie_audit.json', {'policy': POLICY, 'accepted': tie_audit})
    for stage in ['inner', 'outer']:
        started = time.perf_counter()
        x, y = matrices[f'{stage}_fit'], matrices[f'{stage}_val']
        folder = cache / stage; folder.mkdir()
        counts, hits = np.zeros(n, np.int32), np.zeros(n, np.int32)
        alone, exclusive, cumulative = (np.zeros((n, 3), np.int32) for _ in range(3))
        entries, visited = [], 0
        if stage == 'outer':
            bundle = joblib.load(feature_dir / 'reviews_relations.joblib')
            require(bundle['features'] == fm['features'], 'Baseline feature order')
            hgb = NumericTreeInference(bundle['model'])
            lgbm = lgb.Booster(model_file=str(root / 'experiments/lgbm_ranker_v1' / split / 'lgbm_ranker.txt'))
            old_eval = read(feature_dir / 'evaluation/manifest.json')
            eval_map = {b['file']: b for b in old_eval['blocks']}
            tops = {name: np.empty((n, 20), np.int32) for name in ['hgb', 'lambdarank']}
            top_scores = {name: np.empty((n, 20), np.float32) for name in tops}
            oldtops = {}
            for name, path in [('hgb', feature_dir / 'predictions_reviews_relations.npz'),
                               ('lambdarank', root / 'experiments/lgbm_ranker_v1' / split / 'predictions_lgbm_ranker.npz')]:
                with np.load(path, allow_pickle=False) as z:
                    oldtops[name] = z['top20'].copy()
        for lo, pools, features, masks, controls in candidate_batches(root, x, settings, graph,
                df.iloc[rows['outer_fit']] if stage == 'outer' else None, split, log, rank_contexts):
            require(lo == visited, 'Candidate users out of sequence')
            hi = lo + len(pools); visited = hi
            offsets = np.r_[0, np.cumsum([len(p) for p in pools])].astype(np.int32)
            filename = f'batch_{lo:05}.npz'
            for local, (pool, mask) in enumerate(zip(pools, masks)):
                user = lo + local
                truth = y.indices[y.indptr[user]:y.indptr[user + 1]]
                flags = np.isin(pool, truth)
                counts[user], hits[user] = len(pool), int(flags.sum())
                for col in range(3):
                    alone[user, col] = (flags & ((mask & (1 << col)) > 0)).sum()
                    exclusive[user, col] = (flags & (mask == (1 << col))).sum()
                    cumulative[user, col] = (flags & ((mask & ((1 << (col + 1)) - 1)) > 0)).sum()
            if stage == 'inner':
                cmeta, fmeta = cmapping[filename], fmapping[filename]
                cp, fp = compact / 'training' / filename, feature_dir / 'training' / filename
                checked(cp, cmeta['sha256']); checked(fp, fmeta['sha256'])
                with np.load(cp, allow_pickle=False) as cz, np.load(fp, allow_pickle=False) as fz:
                    c = {key: cz[key] for key in cz.files}
                    f = {key: fz[key] for key in fz.files}
                    try:
                        cf, difference = validate_sample(c, f, cmeta, fmeta, pools, features, y, lo,
                            config['feature_comparison'], rank_contexts, tie_audit)
                    except ValueError as exc:
                        save_failure(analysis, c, f, pools, features, rank_contexts, lo, config['feature_comparison'], exc)
                        save(analysis / 'rank_tie_audit.json', {'policy': POLICY, 'accepted': tie_audit})
                        raise
                    if tie_audit:
                        save(analysis / 'rank_tie_audit.json', {'policy': POLICY, 'accepted': tie_audit})
                    cf_max = max(cf_max, difference)
                    samples['features'].append(cf)
                    for key in ['items', 'labels', 'weights']:
                        samples[key].append(c[key].copy())
                    for local in range(len(pools)):
                        user = lo + local; sl = slice(c['offsets'][local], c['offsets'][local + 1])
                        labels = c['labels'][sl]
                        ids = c['items'][sl][labels]
                        lengths[user], positives[user], weighted_mass[user] = len(labels), labels.sum(), c['weights'][sl].sum(dtype=np.float64)
                        np.add.at(positive_items['all'], ids, 1)
                        np.add.at(positive_items['dev' if dev_mask[user] else 'gradient'], ids, 1)
            else:
                ep = feature_dir / 'evaluation' / filename
                checked(ep, eval_map[filename]['sha256'])
                with np.load(ep, allow_pickle=False) as old:
                    require(np.array_equal(counts[lo:hi], old['sizes']), 'Outer candidate counts differ')
                    require(np.array_equal(hits[lo:hi], old['pool_hits']), 'Outer candidate hits differ')
                scores = {'hgb': hgb.predict(controls), 'lambdarank': lgbm.predict(controls, num_threads=config['threads'])}
                if lo == 0:
                    np.testing.assert_array_equal(scores['hgb'], bundle['model'].predict_proba(controls)[:, 1])
                    np.savez_compressed(analysis / 'baseline_first_batch.npz', features=controls, items=np.concatenate(pools),
                                        offsets=offsets, hgb_scores=scores['hgb'], lambdarank_scores=scores['lambdarank'])
                for name, score in scores.items():
                    for local, pool in enumerate(pools):
                        sl = slice(offsets[local], offsets[local + 1])
                        tops[name][lo + local], top_scores[name][lo + local] = top20(pool, score[sl])
            p = folder / filename
            np.savez_compressed(p, first_user=np.int32(lo), offsets=offsets, items=np.concatenate(pools),
                                features=np.concatenate(features), source=np.concatenate(masks))
            entries.append({'file': filename, 'first_user': lo, 'users': len(pools), 'rows': int(offsets[-1]), 'sha256': sha(p)})
            if lo % 1024 == 0 or hi == n:
                log('candidate_progress', stage=stage, users=hi, total=n, seconds=round(time.perf_counter() - started, 2))
        require(visited == n and len(entries) == len(cm['blocks']), 'Incomplete candidate generation')
        groups = {'all': np.arange(n), 'gradient': train, 'dev': dev} if stage == 'inner' else {'all': np.arange(n)}
        diagnostic = {key: diagnose(counts, hits, np.diff(y.indptr), alone, exclusive, cumulative, users) for key, users in groups.items()}
        diagnostic['seconds'] = time.perf_counter() - started
        summary['stages'][stage] = diagnostic
        np.savez_compressed(analysis / f'candidate_{stage}.npz', user_ids=np.arange(n, dtype=np.int32), candidate_count=counts,
                            candidate_hits=hits, truth_count=np.diff(y.indptr), source_hits=alone,
                            exclusive_hits=exclusive, cumulative_hits=cumulative)
        save(folder / 'manifest.json', {'blocks': entries, 'features': CF_NAMES, 'stage': stage, 'split': split})
        if stage == 'outer':
            controls_result = {}
            for name in tops:
                arrays, metric = prediction_record(tops[name], top_scores[name], np.arange(n), x, y, counts, hits)
                np.savez_compressed(analysis / f'baseline_{name}.npz', **arrays)
                same = np.array_equal(tops[name], oldtops[name])
                controls_result[name] = {'metrics': metric, 'saved_top20_equal': bool(same),
                                         'changed_users': int(np.any(tops[name] != oldtops[name], axis=1).sum())}
            save(analysis / 'baseline_reproduction.json', controls_result)
            require(all(v['saved_top20_equal'] for v in controls_result.values()), 'Baseline Top20 differs; inspect comparison before training')
            del hgb, lgbm, bundle
    samples = {key: np.concatenate(value) for key, value in samples.items()}
    samples['items'] = samples['items'].astype(np.int32)
    samples['offsets'] = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    require(len(samples['items']) == cm['sampled_rows'] and int(samples['labels'].sum()) == cm['positive_rows'], 'Sample totals changed')
    require(summary['stages']['inner']['all']['candidates'] == cm['candidate_rows'], 'Inner candidate total changed')
    np.savez_compressed(cache / 'samples.npz', **samples)
    np.savez_compressed(analysis / 'training_signal.npz', user_ids=np.arange(n, dtype=np.int32), sample_count=lengths,
                        positive_count=positives, weight_sum=weighted_mass,
                        **{f'positive_items_{key}': value for key, value in positive_items.items()})
    summary['training_signal'] = {key: {'users': len(users), 'positive_pairs': int(positives[users].sum()),
        'zero_positive_users': int((positives[users] == 0).sum()), 'sample_rows': int(lengths[users].sum()),
        'weight_sum': float(weighted_mass[users].sum()), 'items_with_no_positive': int((positive_items[key] == 0).sum())}
        for key, users in [('all', np.arange(n)), ('gradient', train), ('dev', dev)]}
    require(summary['training_signal']['gradient']['positive_pairs'] > 0 and summary['training_signal']['dev']['positive_pairs'] > 0,
            'No positive supervision in train or dev')
    summary['max_sample_cf_absolute_difference'] = cf_max
    summary['exact_tie_rank_changes'] = len(tie_audit)
    summary['rank_validation_policy'] = POLICY
    summary['candidate_identity_limit'] = 'Historical full candidate IDs were not persisted: verified samples, per-user counts/hits and baseline Top20; no claim of bitwise equality of every unsampled candidate ID.'
    save(analysis / 'candidate_diagnostics.json', summary)
    log('prepare_complete', split=split, signal=summary['training_signal'])
    return summary
