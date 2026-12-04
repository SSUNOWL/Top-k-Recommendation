"""Candidate/fusion ablations; no labels are accepted by this module."""
import numpy as np


def numpy_top(scores, k):
    ids = np.argpartition(scores, -k, axis=1)[:, -k:]
    return np.take_along_axis(ids, np.argsort(-np.take_along_axis(scores, ids, axis=1),
                                            axis=1, kind='stable'), axis=1)


def fuse_one(knn_scores, ease_scores, content_scores, top20, top100, variants):
    """Scores are full-catalog, with fitting items already set to -inf.

    top20 supplies the exact historical selection; top100 supplies extra ranks.
    CF and content normalizers do not depend on candidate width.
    """
    ranks20 = [{int(i): r+1 for r, i in enumerate(v)} for v in top20[:2]]
    ranks100 = [{int(i): r+1 for r, i in enumerate(v)} for v in top100[:2]]
    pools = {20: np.unique(np.concatenate(top20)),
             100: np.unique(np.concatenate([*top20, *top100]))}
    largest = pools[100]
    content_max = max(float(np.max(content_scores)), 1e-12)
    cf_by_method = {}
    for mode, ranks in [('legacy', ranks20), ('rank100', ranks100)]:
        values = np.array([sum(.5/(10+r[int(i)]) for r in ranks if int(i) in r)
                           for i in largest], dtype=np.float64)
        cf_by_method[mode] = values / max(float(values.max()), 1e-12)
    valid = np.isfinite(knn_scores) & np.isfinite(ease_scores)
    knn_max = max(float(np.max(knn_scores)), 1e-12)
    ease_max = max(float(np.max(ease_scores)), 1e-12)
    # Float64 is intentional: reference rank fusion uses float64 too.
    raw_cf = .5*knn_scores[valid].astype(np.float64)/knn_max
    raw_cf += .5*ease_scores[valid].astype(np.float64)/ease_max
    cf_max = max(float(np.max(raw_cf)), 1e-12)
    cf_by_method['raw'] = (.5*knn_scores[largest].astype(np.float64)/knn_max
                           + .5*ease_scores[largest].astype(np.float64)/ease_max)/cf_max
    content = content_scores[largest].astype(np.float64)/content_max
    output = {}
    for variant in variants:
        ids = pools[variant['pool']]
        positions = np.searchsorted(largest, ids)
        score = cf_by_method[variant['fusion']][positions] + variant['content_weight']*content[positions]
        assert np.isfinite(score).all(), 'Seen/invalid item entered the candidate pool'
        output[variant['name']] = ids[np.lexsort((ids, -score))[:20]].astype(np.int32)
    return output, pools
