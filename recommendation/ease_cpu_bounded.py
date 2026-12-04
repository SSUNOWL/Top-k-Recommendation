"""In-place LAPACK EASE fallback using one dense float32 item matrix."""
import gc

import numpy as np
from scipy.linalg.lapack import spotrf,spotri
import torch


def fit(x,regularization=300.):
    gram=(x.T @ x).toarray(order='F').astype(np.float32,copy=False)
    n=gram.shape[0]
    gram.flat[::n+1]+=regularization
    pointer=gram.__array_interface__['data'][0]
    factor,info=spotrf(gram,lower=1,clean=0,overwrite_a=1)
    if info:
        raise ArithmeticError(f'Cholesky failed: {info}')
    assert factor.__array_interface__['data'][0]==pointer,'LAPACK unexpectedly copied the matrix'
    inverse,info=spotri(factor,lower=1,overwrite_c=1)
    if info:
        raise ArithmeticError(f'Inverse failed: {info}')
    assert inverse.__array_interface__['data'][0]==pointer
    for i in range(n):
        inverse[i,i+1:]=inverse[i+1:,i]
    # Symmetry lets the transpose be a C-contiguous view without a second matrix.
    weights=inverse.T
    assert weights.flags.c_contiguous and np.shares_memory(weights,gram)
    denominator=-weights.diagonal().copy()
    weights/=denominator[None,:]
    np.fill_diagonal(weights,0)
    assert np.isfinite(weights).all()
    result=torch.from_numpy(weights)
    del gram,factor,inverse,weights
    gc.collect()
    return result
