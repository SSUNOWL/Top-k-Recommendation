"""Add fitting-only relation/review features to frozen lab candidates, without retrieval."""
from __future__ import annotations
import gc
import shutil
import time
import numpy as np
from scipy import sparse
import run_multimodal_n0_v2 as base
from multimodal_n0_data_v2 import read, require, checked, digest, sha, load_split, CF_NAMES
from multimodal_images_common import atomic_json, atomic_npz, marker, verify_marker


def feature_names():
    from itemset_features import PAIR_NAMES, TRIPLE_NAMES
    from rating_features import RELATION_NAMES
    from review_features import FEATURE_NAMES
    return CF_NAMES + PAIR_NAMES + TRIPLE_NAMES + RELATION_NAMES + FEATURE_NAMES


class ExtraFeatures:
    def __init__(self, root, fitting, x, stage, log):
        import itemknn as core
        from itemset_features import ItemsetFeatures, frequent_triples
        from rating_features import RatingFeatures
        from review_features import ReviewFeatures, validate_fitting
        validate_fitting(fitting, x)
        self.x = x
        settings = read(root / 'configs/fixed_validation_v1.json')
        graph = sparse.load_npz(root / 'experiments/metadata_v1/graph_title_features_categories.npz')
        log('relation_counts_start', stage=stage, interactions=x.nnz)
        gram, frequency = core.gram_matrix(x, 0)
        keys, counts = frequent_triples(x, gram)
        self.relation = ItemsetFeatures(x, gram, frequency, keys, counts)
        knn = core.fit_from_gram(gram, frequency, core.Config(**settings['itemknn']))
        self.rating = RatingFeatures(fitting, x, knn, graph,
            **read(root / 'configs/rating_reranker_v1.json')['rating_features'])
        folder = root / 'experiments/review_relation_v1/seed42' / ('text_' + stage)
        manifest = read(folder / 'manifest.json')
        pair = fitting.user_id.to_numpy(dtype=np.int64) * x.shape[1] + fitting.item_id.to_numpy(dtype=np.int64)
        require(digest(np.sort(pair)) == manifest['request']['fitting_keys_sha256'], 'Review fitting keys differ')
        checked(root / 'recommendation/review_features.py', manifest['request']['source_sha256'])
        checked(folder / 'profiles.npz', manifest['files']['profiles.npz'])
        z = base.load_arrays(folder / 'profiles.npz')
        self.reviews = ReviewFeatures(x, z['users'], z['items'])
        log('relation_counts_ready', stage=stage, fitting_pairs=len(pair), triples=len(keys))

    def transform(self, user, ids):
        history = self.x.indices[self.x.indptr[user]:self.x.indptr[user + 1]]
        require(not np.intersect1d(history, ids).size, 'Observed item entered candidates')
        return np.column_stack([self.relation.transform(user, ids), self.rating.transform(user, ids)[:, 12:],
                                self.reviews.transform(user, ids)]).astype(np.float32)


def expand_block(z, extra):
    lo = int(z['first_user']); pieces = []
    require(z['features'].shape == (len(z['items']), 13), 'Expected frozen 13 CF columns')
    for local in range(len(z['offsets']) - 1):
        sl = slice(z['offsets'][local], z['offsets'][local + 1]); ids = z['items'][sl]
        require(len(ids) >= 20 and np.all(np.diff(ids) > 0), 'Invalid frozen candidate order')
        more = extra.transform(lo + local, ids)
        require(more.shape == (len(ids), 29) and np.isfinite(more).all(), 'Invalid additional features')
        pieces.append(np.column_stack([z['features'][sl], more]))
    result = dict(z); result['features'] = np.concatenate(pieces).astype(np.float32)
    require(np.array_equal(result['features'][:, :13], z['features']), 'Frozen CF changed')
    return result


def append_sample_features(samples, cache):
    """Join by (user,item), preserving sample IDs, targets and inverse-probability weights."""
    more = np.empty((len(samples['items']), 29), np.float32); covered = np.zeros(len(samples['offsets']) - 1, bool)
    for block in read(cache / 'manifest.json')['blocks']:
        z = base.load_arrays(cache / block['file']); lo = int(z['first_user'])
        for local in range(block['users']):
            u = lo + local; a = slice(samples['offsets'][u], samples['offsets'][u + 1])
            b = slice(z['offsets'][local], z['offsets'][local + 1]); ids = z['items'][b]
            positions = np.searchsorted(ids, samples['items'][a])
            require(np.all(positions < len(ids)) and np.array_equal(ids[positions], samples['items'][a]), 'Sample candidate missing')
            selected = z['features'][b][positions]
            require(np.array_equal(selected[:, :13], samples['features'][a]), 'Sample CF differs')
            more[a] = selected[:, 13:]; require(not covered[u], 'Duplicate sample user'); covered[u] = True
    require(covered.all(), 'Uncovered sample user')
    result = dict(samples); result['features'] = np.column_stack([samples['features'], more])
    return result


def prepare(root, out, parent, config, log, factory=ExtraFeatures):
    target = out / 'prepared42'
    if (target / 'complete.json').exists():
        verify_marker(target); log('features42_reused'); return target
    (target / 'analysis').mkdir(parents=True, exist_ok=True); (target / 'cache').mkdir(exist_ok=True)
    df, rows, matrices = load_split(root, 'seed42', config['shape'])
    for name in ['users.npz', 'candidate_inner.npz', 'candidate_outer.npz', 'split_rows.npz']:
        shutil.copyfile(parent / 'analysis' / name, target / 'analysis' / name)
    for name in matrices:
        shutil.copyfile(parent / 'cache' / (name + '.npz'), target / 'cache' / (name + '.npz'))
    for stage in ['inner', 'outer']:
        source = parent / 'cache' / stage; folder = target / 'cache' / stage; folder.mkdir(exist_ok=True)
        if (folder / 'complete.json').exists():
            verify_marker(folder); continue
        extra = factory(root, df.iloc[rows[stage + '_fit']], matrices[stage + '_fit'], stage, log)
        blocks = []; start = last = time.perf_counter()
        for block in read(source / 'manifest.json')['blocks']:
            path = folder / block['file']; stamp = path.with_suffix('.json')
            if stamp.exists():
                rec = read(stamp); checked(path, rec['sha256'])
                require(rec['parent_sha256'] == sha(source / block['file']), 'Parent feature block changed')
            else:
                z = base.load_arrays(source / block['file']); expanded = expand_block(z, extra)
                atomic_npz(path, **expanded)
                rec = {**block, 'sha256': sha(path), 'parent_sha256': sha(source / block['file'])}
                atomic_json(stamp, rec)
            blocks.append(rec)
            if time.perf_counter() - last > 15:
                done = block['first_user'] + block['users']; elapsed = time.perf_counter() - start
                log('features42_progress', stage=stage, users=done, total=config['shape'][0], seconds=round(elapsed, 1))
                last = time.perf_counter()
        atomic_json(folder / 'manifest.json', {'blocks': blocks, 'features': feature_names(), 'frozen_CF': True})
        marker(folder); del extra; gc.collect()
    samples = base.load_arrays(parent / 'cache/samples.npz')
    expanded = append_sample_features(samples, target / 'cache/inner')
    atomic_npz(target / 'cache/samples.npz', **expanded)
    atomic_json(target / 'analysis/feature_contract.json', {'features': feature_names(), 'parent_run': parent.name,
        'same_candidates_samples_labels_weights': True, 'CF13_byte_identical': True,
        'additional29': '9 itemset + 12 rating relations + 8 fitting-only review features',
        'fitting_interactions': {stage: matrices[stage + '_fit'].nnz for stage in ['inner', 'outer']},
        'rows': len(samples['items']), 'positive_rows': int(samples['labels'].sum()),
        'retrieval_recomputed': False, 'review_text_reencoded': False})
    marker(target); log('features42_ready', rows=len(samples['items']), columns=42)
    return target
