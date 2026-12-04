"""CPU review-text profiles fitted exclusively on visible user-item pairs."""
from __future__ import annotations

import gc
import hashlib
import html
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

import itemknn as core

FEATURE_NAMES = ['review_own_text_cosine', 'review_history_centroid_cosine',
                 'review_history_mean_cosine', 'review_history_max_cosine',
                 'review_history_std_cosine', 'review_user_missing',
                 'review_item_missing', 'review_history_coverage']


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def clean(value):
    return re.sub(r'<[^>]+>', ' ', html.unescape(str(value or ''))).replace('\xa0', ' ').strip()


def fitting_texts(path, fitting, n_items):
    users = fitting.user_id.to_numpy(dtype=np.int64)
    items = fitting.item_id.to_numpy(dtype=np.int64)
    keys = users*n_items+items
    if len(np.unique(keys)) != len(keys) or np.any(users < 0) or np.any((items < 0) | (items >= n_items)):
        raise ValueError('Invalid or duplicate fitting review keys')
    position = {int(key):i for i, key in enumerate(keys)}
    texts = ['']*len(fitting)
    seen = np.zeros(len(fitting), bool)
    total = ignored = 0
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            u, item = int(row['user_id']), int(row['item_id'])
            if u < 0 or not 0 <= item < n_items:
                raise ValueError('Invalid review key')
            index = position.get(u*n_items+item)
            if index is None:
                ignored += 1
            else:
                if seen[index]:
                    raise ValueError('Duplicate visible review pair')
                seen[index] = True
                texts[index] = ' '.join(filter(None, [clean(row.get('title')), clean(row.get('text'))]))
            total += 1
    if not seen.all():
        raise ValueError(f'Missing reviews for {int((~seen).sum())} fitting pairs')
    return texts, keys, {'source_rows':total, 'matched_fitting_reviews':len(texts),
                         'ignored_nonfitting_reviews':ignored,
                         'nonempty_fitting_reviews':sum(bool(t) for t in texts),
                         'fitting_keys_sha256':digest(np.sort(keys)),
                         'join':'user_id,item_id; file order never enters features'}


def documents(texts, groups, keys, size):
    """Canonical pair order, so shuffling either input file cannot alter text."""
    groups = np.asarray(groups)
    order = np.lexsort((keys, groups))
    offsets = np.r_[0, np.cumsum(np.bincount(groups, minlength=size))]
    for group in range(size):
        yield '\n'.join(texts[index] for index in order[offsets[group]:offsets[group+1]] if texts[index])


def validate_fitting(fitting, x):
    if fitting.duplicated(['user_id', 'item_id']).any():
        raise ValueError('Duplicate fitting pairs')
    expected = core.matrix(fitting, x.shape)
    if (not np.array_equal(expected.indptr, x.indptr) or not np.array_equal(expected.indices, x.indices)
            or np.any(x.data != 1)):
        raise ValueError('Review fitting rows must exactly match the visible interaction matrix')


def encode_profiles(fitting, x, reviews_path, config):
    validate_fitting(fitting, x)
    started = time.perf_counter()
    texts, keys, summary = fitting_texts(reviews_path, fitting, x.shape[1])
    users, items = fitting.user_id.to_numpy(), fitting.item_id.to_numpy()
    vectorizer = TfidfVectorizer(lowercase=True, strip_accents='unicode',
                               ngram_range=tuple(config['ngram_range']), min_df=config['min_df'],
                               max_df=config['max_df'], max_features=config['max_features'],
                               sublinear_tf=True, dtype=np.float32)
    try:
        encoded = vectorizer.fit_transform(documents(texts, items, keys, x.shape[1]))
    except ValueError as error:
        if not any(phrase in str(error) for phrase in ['empty vocabulary', 'no terms remain']):
            raise
        encoded = None
    if encoded is None or min(encoded.shape) < 2:
        width = config['dimensions']
        item_vectors, user_vectors = np.zeros((x.shape[1], width), np.float32), np.zeros((x.shape[0], width), np.float32)
        vectorizer, svd = None, None
        summary.update(vocabulary=0, dimensions=width, explained_variance=0.)
    else:
        width = min(config['dimensions'], encoded.shape[0]-1, encoded.shape[1]-1)
        svd = TruncatedSVD(n_components=width, n_iter=config['n_iter'], random_state=config['random_state'])
        svd.fit(encoded)
        svd.components_ = np.ascontiguousarray(svd.components_)
        summary.update(vocabulary=encoded.shape[1], dimensions=width,
                       explained_variance=float(svd.explained_variance_ratio_.sum()),
                       item_tfidf_nonzeros=int(encoded.nnz))
        del encoded
        gc.collect()
        # Use transform for both persisted profiles and independent replay.
        # fit_transform can differ by float32 rounding from transform.
        encoded = vectorizer.transform(documents(texts, items, keys, x.shape[1]))
        item_vectors = normalize(svd.transform(encoded)).astype(np.float32)
        del encoded
        gc.collect()
        user_vectors = np.zeros((x.shape[0], width), np.float32)
        batch, cursor = [], 0
        for doc in documents(texts, users, keys, x.shape[0]):
            batch.append(doc)
            if len(batch) == config['transform_batch_size']:
                user_vectors[cursor:cursor+len(batch)] = normalize(svd.transform(vectorizer.transform(batch)))
                cursor += len(batch); batch = []
        if batch:
            user_vectors[cursor:cursor+len(batch)] = normalize(svd.transform(vectorizer.transform(batch)))
    summary.update(elapsed_seconds=round(time.perf_counter()-started, 2),
                   user_vectors_sha256=digest(user_vectors), item_vectors_sha256=digest(item_vectors),
                   empty_user_profiles=int((np.linalg.norm(user_vectors, axis=1) == 0).sum()),
                   empty_item_profiles=int((np.linalg.norm(item_vectors, axis=1) == 0).sum()))
    return ReviewFeatures(x, user_vectors, item_vectors), {'vectorizer':vectorizer, 'svd':svd,
                                                         'config':config, 'summary':summary}


def load_or_fit(fitting, x, reviews_path, config, folder):
    validate_fitting(fitting, x)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder/'manifest.json'
    keys = fitting.user_id.to_numpy(dtype=np.int64)*x.shape[1]+fitting.item_id.to_numpy(dtype=np.int64)
    request = {'config':config, 'review_source_sha256':core.sha256(reviews_path),
               'fitting_keys_sha256':digest(np.sort(keys)), 'shape':list(x.shape),
               'source_sha256':core.sha256(Path(__file__))}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        assert manifest['request'] == request, 'Review encoder inputs changed'
        for name, expected in manifest['files'].items():
            assert core.sha256(folder/name) == expected
        with np.load(folder/'profiles.npz', allow_pickle=False) as data:
            model = ReviewFeatures(x, data['users'], data['items'])
        return model, manifest
    print(json.dumps({'event':'review_encoding_start', 'stage':folder.parent.name+'/'+folder.name,
                      'fitting_reviews':len(fitting)}), flush=True)
    model, encoder = encode_profiles(fitting, x, reviews_path, config)
    temporary = folder/'profiles.tmp'
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, users=model.user_vectors, items=model.item_vectors)
    temporary.replace(folder/'profiles.npz')
    temporary = folder/'encoder.tmp'
    joblib.dump(encoder, temporary); temporary.replace(folder/'encoder.joblib')
    manifest = {'request':request, 'summary':encoder['summary'],
                'files':{name:core.sha256(folder/name) for name in ['profiles.npz', 'encoder.joblib']}}
    core.save_json(manifest_path, manifest)
    print(json.dumps({'event':'review_encoding_ready', **manifest['summary']}), flush=True)
    return model, manifest


class ReviewFeatures:
    def __init__(self, x, user_vectors, item_vectors):
        self.x = x
        self.user_vectors = np.asarray(user_vectors, np.float32)
        self.item_vectors = np.asarray(item_vectors, np.float32)
        if (self.user_vectors.ndim != 2 or self.item_vectors.ndim != 2
                or self.user_vectors.shape != (x.shape[0], self.item_vectors.shape[1])
                or len(self.item_vectors) != x.shape[1]
                or not np.isfinite(self.user_vectors).all() or not np.isfinite(self.item_vectors).all()):
            raise ValueError('Invalid review profiles')
        self.user_available = np.linalg.norm(self.user_vectors, axis=1) > 0
        self.item_available = np.linalg.norm(self.item_vectors, axis=1) > 0
        self.centroids = normalize(x @ self.item_vectors).astype(np.float32)

    def transform(self, user, candidates):
        candidates = np.asarray(candidates, np.int64)
        if candidates.ndim != 1 or np.any((candidates < 0) | (candidates >= self.x.shape[1])):
            raise ValueError('Invalid review candidates')
        history = self.x.indices[self.x.indptr[user]:self.x.indptr[user+1]]
        if np.intersect1d(history, candidates).size:
            raise ValueError('Review candidates must be unseen')
        vectors = self.item_vectors[candidates]
        own = (vectors*self.user_vectors[user]).sum(axis=1, dtype=np.float64)
        centroid = (vectors*self.centroids[user]).sum(axis=1, dtype=np.float64)
        available = history[self.item_available[history]]
        if len(available):
            similarities = np.einsum('hd,cd->hc', self.item_vectors[available], vectors,
                                      dtype=np.float64, optimize=False)
            mean, maximum, std = similarities.mean(axis=0), similarities.max(axis=0), similarities.std(axis=0)
        else:
            mean, maximum, std = np.zeros((3, len(candidates)), np.float64)
        values = np.column_stack([own, centroid, mean, maximum, std,
                                  np.full(len(candidates), not self.user_available[user]),
                                  ~self.item_available[candidates],
                                  np.full(len(candidates), len(available)/max(1, len(history)))]).astype(np.float32)
        assert values.shape == (len(candidates), len(FEATURE_NAMES)) and np.isfinite(values).all()
        return values
