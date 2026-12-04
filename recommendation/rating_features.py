"""Rating statistics and rating-conditioned relations, fitted on visible rows only.

All observed interactions remain positive recommendation targets, including low
ratings. Relations are ItemKNN/TF-IDF evidence, not substitute/complement labels.
Catalog average_rating/rating_number, timestamps and reviews are never consumed.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


STAT_NAMES = [
    'rating_user_mean', 'rating_user_std', 'rating_user_low_fraction',
    'rating_user_high_fraction', 'rating_item_mean_shrunk', 'rating_item_std',
    'rating_item_low_fraction_shrunk', 'rating_item_high_fraction_shrunk',
    'rating_item_user_centered_mean_shrunk', 'rating_item_missing',
    'rating_item_mean_minus_user_mean', 'rating_item_user_mean_absolute_gap',
]
RELATION_NAMES = [f'rating_{source}_{name}' for source in ['knn', 'content']
                  for name in ['high_sum', 'low_sum', 'centered_sum',
                               'high_max', 'low_max', 'weighted_history_mean']]
FEATURE_NAMES = STAT_NAMES + RELATION_NAMES


class RatingFeatures:
    """Receive an already-filtered fitting frame, never the full frame/labels."""

    def __init__(self, fitting, x, knn, content, *, prior_count=5.,
                 low_max=2., high_min=4.):
        if prior_count <= 0 or not (1 <= low_max < high_min <= 5):
            raise ValueError('Invalid rating thresholds or smoothing prior')
        if fitting.duplicated(['user_id', 'item_id']).any():
            raise ValueError('Duplicate user-item rating')
        users = fitting.user_id.to_numpy(dtype=np.int64)
        items = fitting.item_id.to_numpy(dtype=np.int64)
        values = fitting.rating.to_numpy(dtype=np.float64)
        if not len(values) or not np.isfinite(values).all() or np.any((values < 1) | (values > 5)):
            raise ValueError('Expected nonempty, finite ratings in [1, 5]')
        if np.any(values != np.floor(values)):
            raise ValueError('Expected integer star ratings')
        if np.any(users < 0) or np.any(users >= x.shape[0]) or np.any(items < 0) or np.any(items >= x.shape[1]):
            raise ValueError('Rating coordinates outside the interaction matrix')
        rating_matrix = sparse.csr_matrix((values, (users, items)), shape=x.shape)
        rating_matrix.sort_indices()
        if (not np.array_equal(rating_matrix.indptr, x.indptr)
                or not np.array_equal(rating_matrix.indices, x.indices)
                or np.any(x.data != 1)):
            raise ValueError('Ratings must exactly match visible binary fitting interactions')
        self.x, self.ratings = x, rating_matrix
        self.graphs = [knn, content]
        for graph in self.graphs:
            if graph.shape != (x.shape[1], x.shape[1]) or not np.isfinite(graph.data).all() or np.any(graph.data < 0):
                raise ValueError('Expected finite, nonnegative item relation graphs')
        self.low_max, self.high_min = low_max, high_min
        self.global_mean = float(values.mean())
        global_low = float(np.mean(values <= low_max))
        global_high = float(np.mean(values >= high_min))
        user_count = np.bincount(users, minlength=x.shape[0])
        item_count = np.bincount(items, minlength=x.shape[1])
        user_den = np.maximum(user_count, 1)
        item_den = np.maximum(item_count, 1)
        user_sum = np.bincount(users, weights=values, minlength=x.shape[0])
        item_sum = np.bincount(items, weights=values, minlength=x.shape[1])
        self.user_mean = np.where(user_count > 0, user_sum/user_den, self.global_mean)
        user_var = np.maximum(0, np.bincount(users, weights=values**2, minlength=x.shape[0])/user_den
                              - self.user_mean**2)
        user_low = np.bincount(users, weights=values <= low_max, minlength=x.shape[0])/user_den
        user_high = np.bincount(users, weights=values >= high_min, minlength=x.shape[0])/user_den
        self.user_stats = np.column_stack([self.user_mean, np.sqrt(user_var), user_low, user_high])
        item_mean = (item_sum + prior_count*self.global_mean)/(item_count + prior_count)
        item_var = np.maximum(0, np.bincount(items, weights=values**2, minlength=x.shape[1])/item_den
                              - (item_sum/item_den)**2)
        item_low = (np.bincount(items, weights=values <= low_max, minlength=x.shape[1])
                    + prior_count*global_low)/(item_count + prior_count)
        item_high = (np.bincount(items, weights=values >= high_min, minlength=x.shape[1])
                     + prior_count*global_high)/(item_count + prior_count)
        centered_sum = np.bincount(items, weights=values-self.user_mean[users], minlength=x.shape[1])
        self.item_stats = np.column_stack([item_mean, np.sqrt(item_var), item_low, item_high,
                                          centered_sum/(item_count+prior_count), item_count == 0])
        self.summary = {'fitting_interactions':len(values), 'global_mean':self.global_mean,
                        'low_fraction':global_low, 'high_fraction':global_high,
                        'users_with_low_rating':int((user_low > 0).sum()),
                        'items_without_rating':int((item_count == 0).sum()),
                        'prior_count':prior_count, 'low_max':low_max, 'high_min':high_min}

    def transform(self, user, candidates):
        candidates = np.asarray(candidates, dtype=np.int64)
        if candidates.ndim != 1 or np.any(candidates < 0) or np.any(candidates >= self.x.shape[1]):
            raise ValueError('Invalid candidate IDs')
        lo, hi = self.x.indptr[user:user+2]
        history = self.x.indices[lo:hi]
        if np.intersect1d(history, candidates).size:
            raise ValueError('Candidates must be unseen in fitting history')
        stars = self.ratings.data[lo:hi]
        gap = self.item_stats[candidates, 0] - self.user_mean[user]
        stats = np.column_stack([np.tile(self.user_stats[user], (len(candidates), 1)),
                                 self.item_stats[candidates], gap, np.abs(gap)])
        high, low = stars >= self.high_min, stars <= self.low_max
        relations = []
        for graph in self.graphs:
            weights = graph[history][:, candidates].toarray().astype(np.float64)
            total = weights.sum(axis=0)
            weighted_mean = np.full(len(candidates), self.user_mean[user], dtype=np.float64)
            np.divide((stars[:, None]*weights).sum(axis=0), total, out=weighted_mean, where=total > 0)
            relations.extend([weights[high].sum(axis=0), weights[low].sum(axis=0),
                              ((stars-self.user_mean[user])[:, None]*weights).sum(axis=0),
                              weights[high].max(axis=0, initial=0),
                              weights[low].max(axis=0, initial=0), weighted_mean])
        result = np.column_stack([stats, *relations]).astype(np.float32)
        if result.shape != (len(candidates), len(FEATURE_NAMES)) or not np.isfinite(result).all():
            raise ValueError('Invalid rating features')
        return result
