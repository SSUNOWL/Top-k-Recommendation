"""Published collaborative ideas adapted to provided review interactions only.

There are no labels or external purchase/session data in this module.
"""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize


def keep_top_rows(graph, k, normalize_rows=False):
    graph = graph.tocsr(copy=True)
    graph.setdiag(0)
    graph.eliminate_zeros()
    data, indices, indptr = [], [], [0]
    for i in range(graph.shape[0]):
        lo, hi = graph.indptr[i:i+2]
        ids, values = graph.indices[lo:hi], graph.data[lo:hi]
        positive = values > 0
        ids, values = ids[positive], values[positive]
        order = np.lexsort((ids, -values))[:k]
        data.extend(values[order])
        indices.extend(ids[order])
        indptr.append(len(data))
    out = sparse.csr_matrix((np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32),
                             np.asarray(indptr, dtype=np.int32)), shape=graph.shape)
    out.sort_indices()
    if normalize_rows:
        out = normalize(out, norm='l1', axis=1, copy=False)
    assert not out.diagonal().any() and np.isfinite(out.data).all() and np.all(out.data > 0)
    return out


def rp3_graph(x, alpha=1., beta=.6, neighbors=200):
    user_degree = np.maximum(np.asarray(x.sum(axis=1)).ravel(), 1)
    item_degree = np.maximum(np.asarray(x.sum(axis=0)).ravel(), 1)
    # Elementwise powers of edge transition probabilities, not matrix powers.
    pui = x.multiply(user_degree[:, None]**(-alpha)).tocsr()
    piu = x.T.tocsr().multiply(item_degree[:, None]**(-alpha)).tocsr()
    graph = (piu @ pui).multiply(item_degree[None, :]**(-beta)).tocsr()
    return keep_top_rows(graph, neighbors, normalize_rows=True)


def amazon_expected_graphs(x, shrinkages=(10., 30.), neighbors=200):
    """2017 expected counts + our smoothed positive residual and shrinkage.

    E_ij sums each source-item user's chance of buying j in degree(u)-1
    independent opportunities. Here purchases are replaced with review events.
    This is an explicit adaptation, not a reproduction of a private service.
    """
    user_degree = np.asarray(x.sum(axis=1)).ravel().astype(np.int32)
    popularity = np.asarray(x.sum(axis=0)).ravel().astype(np.float64)/x.nnz
    q = -np.expm1(np.arange(user_degree.max(), dtype=np.float64)[:, None]
                 * np.log1p(-popularity)[None, :])
    xt = x.T.tocsr()
    co = (xt @ x).tocsr()
    co.setdiag(0)
    co.eliminate_zeros()
    base = co.copy().astype(np.float64)
    for i in range(co.shape[0]):
        lo, hi = co.indptr[i:i+2]
        ids = co.indices[lo:hi]
        users = xt.indices[xt.indptr[i]:xt.indptr[i+1]]
        degree, count = np.unique(user_degree[users]-1, return_counts=True)
        expected = count @ q[degree[:, None], ids[None, :]]
        base.data[lo:hi] = np.maximum(co.data[lo:hi]-expected, 0)/np.sqrt(expected+1)
    del q, xt
    result = {}
    for shrinkage in shrinkages:
        graph = base.copy()
        graph.data *= co.data/(co.data+shrinkage)
        result[float(shrinkage)] = keep_top_rows(graph, neighbors)
    return result


def rrf_budget(lists, budget=300):
    """Same candidate budget across different source sets, no validation labels."""
    scores = {}
    for values in lists:
        for rank, item in enumerate(values, 1):
            item = int(item)
            scores[item] = scores.get(item, 0.) + 1./(60+rank)
    return np.asarray(sorted(scores, key=lambda item: (-scores[item], item))[:budget], dtype=np.int32)
