"""Batch equivalents of the frozen fusion equations, with reference checks."""
import numpy as np


def raw_scores(knn,ease,content):
    km=np.maximum(knn.max(axis=1),1e-12).astype(np.float64)
    em=np.maximum(ease.max(axis=1),1e-12).astype(np.float64)
    cf=.5*knn.astype(np.float64)/km[:,None]
    cf+=.5*ease.astype(np.float64)/em[:,None]
    cf/=np.maximum(cf.max(axis=1),1e-12)[:,None]
    cf+=.4*content.astype(np.float64)/np.maximum(content.max(axis=1).astype(np.float64),1e-12)[:,None]
    return cf


def rank_pool(scores,ids,k=20):
    ids=np.unique(ids)
    return ids[np.lexsort((ids,-scores[ids]))[:k]].astype(np.int32)


def hybrid_batch(content,a,b,c,weight):
    """Same <=60 candidates and double-precision reciprocal-rank formula."""
    candidates=np.concatenate([a,b,c],axis=1)
    ranks=.5/(10+np.arange(1,21,dtype=np.float64))
    cf=np.sum((candidates[:,:,None]==a[:,None,:])*ranks,axis=2)
    cf+=np.sum((candidates[:,:,None]==b[:,None,:])*ranks,axis=2)
    cf/=cf.max(axis=1)[:,None]
    cv=np.take_along_axis(content,candidates,axis=1).astype(np.float64)
    cv/=np.maximum(cv.max(axis=1),1e-12)[:,None]
    score=cf+weight*cv
    output=np.empty_like(a)
    pools=[]
    for i in range(len(a)):
        ids,first=np.unique(candidates[i],return_index=True)
        output[i]=ids[np.lexsort((ids,-score[i,first]))[:20]]
        pools.append(ids)
    return output,pools
