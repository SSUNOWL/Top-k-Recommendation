"""Candidate features from fitting-only pair and frequent-triple counts.

Triples below support two are deliberately omitted. Their feature value zero
means no frequent evidence, not that their exact count is known to be zero.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

PAIR_NAMES = ['pair_log_sum', 'pair_log_max', 'pair_history_fraction',
              'pair_max_confidence', 'pair_max_lift']
TRIPLE_NAMES = ['triple_log_rule_count', 'triple_max_confidence',
                'triple_log_max_count', 'triple_max_lift']


def frequent_triples(x, gram, minimum=2):
    """Exact Apriori counting: every retained triple has three frequent pairs."""
    n = x.shape[1]
    upper = sparse.triu(gram, k=1).tocoo()
    keep = upper.data >= minimum
    pair_keys = upper.row[keep].astype(np.int64)*n + upper.col[keep]
    pair_keys.sort()
    if not len(pair_keys):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    keys, counts, buffer = np.empty(0, np.int64), np.empty(0, np.int64), []

    def consolidate():
        nonlocal keys, counts, buffer
        if not buffer:
            return
        new_keys, new_counts = np.unique(np.concatenate(buffer), return_counts=True)
        merged_keys = np.concatenate([keys, new_keys])
        merged_counts = np.concatenate([counts, new_counts])
        order = np.argsort(merged_keys)
        keys, starts = np.unique(merged_keys[order], return_index=True)
        counts = np.add.reduceat(merged_counts[order], starts)
        buffer = []

    for u in range(x.shape[0]):
        hist = x.indices[x.indptr[u]:x.indptr[u+1]].astype(np.int64)
        a, b = np.triu_indices(len(hist), 1)
        query = hist[a]*n + hist[b]
        positions = np.minimum(np.searchsorted(pair_keys, query), len(pair_keys)-1)
        ok = pair_keys[positions] == query
        if ok.sum() >= 3:
            adjacency = np.zeros((len(hist), len(hist)), bool)
            adjacency[a[ok], b[ok]] = True
            for i in range(len(hist)-2):
                neighbors = np.flatnonzero(adjacency[i])
                if len(neighbors) < 2:
                    continue
                j, k = np.triu_indices(len(neighbors), 1)
                valid = adjacency[neighbors[j], neighbors[k]]
                if valid.any():
                    buffer.append(hist[i]*n*n + hist[neighbors[j[valid]]]*n
                                  + hist[neighbors[k[valid]]])
        if (u+1) % 2000 == 0:
            consolidate()
    consolidate()
    keep = counts >= minimum
    return keys[keep], counts[keep]


class ItemsetFeatures:
    """Fitting histories and counts only; never accepts validation labels."""

    def __init__(self, x, gram, frequency, keys, counts):
        self.x, self.gram, self.frequency = x, gram, frequency
        self.n = x.shape[1]
        a, b, c = keys//(self.n*self.n), (keys//self.n) % self.n, keys % self.n
        pairs = np.concatenate([a*self.n+b, a*self.n+c, b*self.n+c])
        targets = np.concatenate([c, b, a])
        values = np.tile(counts, 3)
        order = np.argsort(pairs, kind='stable')
        pairs, self.targets, self.values = pairs[order], targets[order], values[order]
        self.pairs, self.starts = np.unique(pairs, return_index=True)
        self.ends = np.append(self.starts[1:], len(pairs)) if len(pairs) else self.starts
        self.denominators = np.asarray(gram[self.pairs//self.n, self.pairs % self.n]).ravel()

    def transform(self, user, candidates):
        hist = self.x.indices[self.x.indptr[user]:self.x.indptr[user+1]]
        co = self.gram[hist][:, candidates].toarray()
        degree = np.maximum(self.frequency[hist], 1)[:, None]
        target_degree = np.maximum(self.frequency[candidates], 1)
        confidence = co/degree
        pair = np.column_stack([
            np.log1p(co.sum(axis=0)), np.log1p(co.max(axis=0)),
            (co > 0).mean(axis=0), confidence.max(axis=0),
            (confidence*self.x.shape[0]/target_degree).max(axis=0)])
        evidence = np.zeros(self.n, np.float32)
        max_confidence = np.zeros(self.n, np.float32)
        max_count = np.zeros(self.n, np.float32)
        if len(self.pairs):
            a, b = np.triu_indices(len(hist), 1)
            query = hist[a].astype(np.int64)*self.n+hist[b]
            positions = np.minimum(np.searchsorted(self.pairs, query), len(self.pairs)-1)
            for p in positions[self.pairs[positions] == query]:
                lo, hi = self.starts[p], self.ends[p]
                ids, count = self.targets[lo:hi], self.values[lo:hi]
                # Each target occurs once per antecedent pair.
                evidence[ids] += 1
                np.maximum.at(max_confidence, ids, count/self.denominators[p])
                np.maximum.at(max_count, ids, count)
        triple = np.column_stack([
            np.log1p(evidence[candidates]), max_confidence[candidates],
            np.log1p(max_count[candidates]),
            max_confidence[candidates]*self.x.shape[0]/target_degree])
        return np.column_stack([pair, triple]).astype(np.float32)
