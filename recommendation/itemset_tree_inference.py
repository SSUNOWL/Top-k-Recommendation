"""Row-parallel, exact numeric inference for the fitted binary histogram trees.

Keep trees and summation in original order, with fastmath disabled. This
avoids launching a parallel region separately for every tree in each batch.
Only finite numerical inputs and binary, noncategorical models are supported.
"""
import numpy as np
from numba import njit, prange
from scipy.special import expit


@njit(parallel=True, cache=True, fastmath=False)
def raw_scores(x, feature, threshold, left, right, leaf, value, baseline):
    out = np.empty(len(x), np.float64)
    for row in prange(len(x)):
        total = baseline
        for tree in range(len(feature)):
            node = 0
            while not leaf[tree,node]:
                if x[row,feature[tree,node]] <= threshold[tree,node]:
                    node = left[tree,node]
                else:
                    node = right[tree,node]
            total += value[tree,node]
        out[row] = total
    return out


class NumericTreeInference:
    def __init__(self, model):
        if model.n_trees_per_iteration_ != 1 or len(model.classes_) != 2:
            raise ValueError('Only binary models are supported')
        nodes = [predictors[0].nodes for predictors in model._predictors]
        if any(np.any(tree['is_categorical']) for tree in nodes):
            raise ValueError('Categorical splits are unsupported')
        maximum = max(map(len,nodes))
        arrays = {}
        for name,dtype in [('feature_idx',np.int32),('num_threshold',np.float64),
                           ('left',np.int32),('right',np.int32),('is_leaf',np.bool_),('value',np.float64)]:
            values = np.zeros((len(nodes),maximum),dtype)
            for i,tree in enumerate(nodes):
                values[i,:len(tree)] = tree[name]
            arrays[name] = values
        self.arrays = tuple(arrays[name] for name in ['feature_idx','num_threshold','left','right','is_leaf','value'])
        self.baseline = float(model._baseline_prediction.ravel()[0])
        self.n_features = model.n_features_in_

    def predict(self, x):
        x = np.ascontiguousarray(x)
        if x.ndim!=2 or x.shape[1]!=self.n_features or not np.isfinite(x).all():
            raise ValueError('Expected finite numerical inputs of the fitted feature width')
        return expit(raw_scores(x,*self.arrays,self.baseline))
