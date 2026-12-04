"""Evaluate historical models first, then locked collaborative extensions.

Private Kaggle GPU execution; provided competition data and hash-verified old
metadata embeddings only. No competition submission is performed.
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.preprocessing import normalize
import torch
from threadpoolctl import threadpool_limits

import itemknn as core
import ease_gpu as ease
import metadata_hybrid as metadata
from blend_rankings import blend
from candidate_ranking import fuse_one, numpy_top
from benchmark_protocol import load_split, metrics, candidate_stats
from collaborative_relations import rp3_graph, amazon_expected_graphs, rrf_budget
from fast_benchmark_ranking import raw_scores,rank_pool,hybrid_batch


def build_graphs(data_dir, input_root, settings, out):
    records = metadata.metadata(data_dir, 19547)
    graphs, info = {}, {}
    for mode in ['title', 'title_features', 'title_features_categories']:
        features, details = metadata.lexical_features(records, mode)
        graphs[mode] = metadata.graph_from_features(features)
        info[mode] = details
        del features
    del records
    expected = {value: name for name, value in settings['embeddings'].items()}
    found = {}
    for path in Path(input_root).rglob('embedding_manifest.json'):
        record = json.loads(path.read_text(encoding='utf-8'))
        digest = record.get('embedding_sha256')
        if digest not in expected:
            continue
        name = expected[digest]
        embedding = path.parent/'item_minilm.npy'
        assert record['metadata_sha256'] == settings['metadata_sha256']
        assert record['frozen'] and record['item_order'] == 'row index equals item_id'
        assert core.sha256(embedding) == digest
        if name in found:
            continue
        features = normalize(np.load(embedding, allow_pickle=False)).astype(np.float32)
        assert features.shape == (19547,384) and np.isfinite(features).all()
        graphs[name] = metadata.graph_from_features(features)
        info[name] = record
        found[name] = True
    assert set(found) == set(settings['embeddings']), f'Missing frozen embeddings: {set(settings["embeddings"])-set(found)}'
    (out/'graphs').mkdir()
    for name, graph in graphs.items():
        path = out/'graphs'/f'{name}.npz'
        sparse.save_npz(path, graph)
        info[name]['graph_sha256'] = core.sha256(path)
    core.save_json(out/'feature_manifest.json', info)
    return graphs


def train_cf(x, settings, device, cosine=False):
    gram, frequency = core.gram_matrix(x, 0)
    knn = core.fit_from_gram(gram, frequency, core.Config(**settings['itemknn']))
    cosine_graph = core.fit_from_gram(gram, frequency, core.BASELINE) if cosine else None
    del gram
    if device.type == 'cpu':
        from ease_cpu_bounded import fit
        weights = fit(x, settings['ease_lambda'])
    else:
        dense = ease.make_gram(x)
        weights = ease.fit_ease(dense, settings['ease_lambda'], device)
        del dense
    gc.collect()
    return knn, weights, cosine_graph


def batches(x, knn, weights, graph):
    pop = np.asarray(x.sum(axis=0)).ravel()
    n_items = x.shape[1]
    tie = (pop/pop.max()*1e-8+(n_items-np.arange(n_items))*1e-16).astype(np.float32)
    tie_gpu = torch.as_tensor(tie, device=weights.device)
    # Smaller CPU batches avoid high transient allocations on a 16 GiB PC.
    batch_size = 64 if weights.device.type == 'cpu' else 256
    for lo in range(0, x.shape[0], batch_size):
        hi = min(lo+batch_size, x.shape[0])
        xb = x[lo:hi]
        ks, cs = (xb @ knn).toarray(), (xb @ graph).toarray()
        coo = xb.tocoo()
        indices = torch.as_tensor(np.stack([coo.row, coo.col]).astype(np.int64), device=weights.device)
        batch = torch.sparse_coo_tensor(indices, torch.as_tensor(coo.data, device=weights.device),
                                        coo.shape, device=weights.device, check_invariants=True).coalesce()
        with torch.no_grad():
            es_gpu = torch.sparse.mm(batch, weights)
            es = es_gpu.cpu().numpy().copy()
            es_gpu.add_(tie_gpu[None,:])
            es_gpu[indices[0],indices[1]] = -torch.inf
            # Preserve historical top20/top100 retrieval rather than slicing top200 at a tie.
            e20 = torch.topk(es_gpu,20,dim=1).indices.cpu().numpy()
            e100 = torch.topk(es_gpu,100,dim=1).indices.cpu().numpy()
            e200 = torch.topk(es_gpu,200,dim=1).indices.cpu().numpy()
        rr, cc = xb.nonzero()
        for scores in [ks, es, cs]:
            scores[rr,cc] = -np.inf
        retrieval = ks+tie[None,:]
        lists = {
            'knn20': numpy_top(retrieval,20), 'knn100': numpy_top(retrieval,100), 'knn200': numpy_top(retrieval,200),
            'ease20': e20, 'ease100': e100, 'ease200': e200,
            'content20': numpy_top(cs,20), 'content100': numpy_top(cs,100), 'content200': numpy_top(cs,200)}
        yield lo, hi, xb, ks, es, cs, lists


def pure_sparse_retrieval(x, graph, width=200):
    result = np.empty((x.shape[0],width), dtype=np.int32)
    pop = np.asarray(x.sum(axis=0)).ravel()
    tie = (pop/pop.max()*1e-8+(x.shape[1]-np.arange(x.shape[1]))*1e-16).astype(np.float32)
    for lo in range(0,x.shape[0],256):
        hi = min(lo+256,x.shape[0])
        xb = x[lo:hi]
        scores = (xb @ graph).toarray()+tie[None,:]
        rr,cc = xb.nonzero()
        scores[rr,cc] = -np.inf
        result[lo:hi] = numpy_top(scores,width)
    return result


def save_record(report, out, phase, seed, name, top, x, y, candidates=None, seconds=None, extra=None):
    score, hits = metrics(top,y,x)
    target = out/'predictions'/f'{seed}_{name}.npz'
    arrays = {'top20':top.astype(np.int32), 'hits':hits}
    if candidates is not None:
        coverage, ch, cc = candidate_stats(candidates,y)
        score['candidates'] = coverage
        arrays.update(candidate_hits=ch,candidate_counts=cc)
    np.savez_compressed(target,**arrays)
    row = {'phase':phase,'seed':seed,'model':name,**score,
           'prediction_file':str(target.relative_to(out)), 'prediction_sha256':core.sha256(target)}
    if seconds is not None:
        row['fit_and_rank_seconds'] = round(seconds,3)
    if extra:
        row.update(extra)
    report['results'].append(row)
    core.save_json(out/'results.json',report)
    print('METRIC',json.dumps({k:row[k] for k in ['phase','seed','model','official_recall20','hits','ndcg20']}),flush=True)


def history(seed,x,y,graphs,settings,report,out,device):
    start = time.perf_counter()
    knn,weights,cosine = train_cf(x,settings,device,cosine=True)
    n = x.shape[0]
    top = {name:np.empty((n,20),np.int32) for name in ['itemknn','ease','current_v1','current_pool200']}
    retrieved = {name:np.empty((n,200),np.int32) for name in ['itemknn','ease','tfidf']}
    pools,wide,budget = [],[],[]
    variant = {'name':'current','pool':100,'fusion':'raw','content_weight':.4}
    for lo,hi,xb,ks,es,cs,ls in batches(x,knn,weights,graphs['title_features_categories']):
        fused=raw_scores(ks,es,cs)
        top['itemknn'][lo:hi],top['ease'][lo:hi] = ls['knn20'],ls['ease20']
        for name,key in [('itemknn','knn200'),('ease','ease200'),('tfidf','content200')]:
            retrieved[name][lo:hi] = ls[key]
        for local,u in enumerate(range(lo,hi)):
            t20 = [ls[k][local] for k in ['knn20','ease20','content20']]
            t100 = [ls[k][local] for k in ['knn100','ease100','content100']]
            t200 = [ls[k][local] for k in ['knn200','ease200','content200']]
            pool=np.unique(np.concatenate(t20+t100))
            pool_wide=np.unique(np.concatenate(t20+t200))
            top['current_v1'][u]=rank_pool(fused[local],pool)
            top['current_pool200'][u]=rank_pool(fused[local],pool_wide)
            if lo==0:
                reference,_=fuse_one(ks[local],es[local],cs[local],t20,t100,[variant])
                assert np.array_equal(top['current_v1'][u],reference['current'])
                reference,_=fuse_one(ks[local],es[local],cs[local],t20,t200,[variant])
                assert np.array_equal(top['current_pool200'][u],reference['current'])
            pools.append(pool); wide.append(pool_wide); budget.append(rrf_budget(t200,settings['equal_candidate_budget']))
        if lo%8192==0:
            print('HISTORY_RANK',seed,hi,x.shape[0],flush=True)
    shared_seconds = time.perf_counter()-start
    for name in ['itemknn','ease']:
        save_record(report,out,'history',seed,name,top[name],x,y,retrieved[name],extra={'shared_cf_fit_rank_seconds':round(shared_seconds,3)})
    for name,candidates in [('current_v1',pools),('current_pool200',wide)]:
        save_record(report,out,'history',seed,name,top[name],x,y,candidates,extra={'shared_cf_fit_rank_seconds':round(shared_seconds,3)})
    budget_score,_,_ = candidate_stats(budget,y)
    report.setdefault('equal_budget_retrieval',[]).append({'seed':seed,'sources':'base_knn_ease_tfidf','budget':300,**budget_score})
    del weights,pools,wide,budget
    gc.collect(); torch.cuda.empty_cache()
    start=time.perf_counter()
    cp=core.predict(x,cosine)
    save_record(report,out,'history',seed,'itemknn_cosine',cp,x,y,seconds=time.perf_counter()-start)
    del cosine,cp
    pop=np.asarray(x.sum(axis=0)).ravel()
    popular=np.empty((n,20),np.int32)
    for lo in range(0,n,256):
        hi=min(n,lo+256)
        scores=np.broadcast_to(pop,(hi-lo,len(pop))).copy()
        rr,cc=x[lo:hi].nonzero(); scores[rr,cc]=-np.inf
        popular[lo:hi]=numpy_top(scores,20)
    save_record(report,out,'history',seed,'popularity',popular,x,y)
    a,b=top['itemknn'],top['ease']
    cf=blend(a,b,.5,10)
    save_record(report,out,'history',seed,'cf_rrf',cf,x,y,[np.unique(np.r_[aa,bb]) for aa,bb in zip(a,b)])
    for mode,weight in settings['historical_content_weights'].items():
        start=time.perf_counter()
        prediction=np.empty_like(a); content=np.empty_like(a); pool=[]
        for lo in range(0,n,128):
            hi=min(n,lo+128)
            xb=x[lo:hi]
            cs=(xb@graphs[mode]).toarray()
            rr,cc=xb.nonzero(); cs[rr,cc]=-np.inf
            ids=np.argpartition(cs,-20,axis=1)[:,-20:]
            ids=np.take_along_axis(ids,np.argsort(-np.take_along_axis(cs,ids,axis=1),axis=1),axis=1)
            content[lo:hi]=ids
            prediction[lo:hi],candidate_rows=hybrid_batch(cs,a[lo:hi],b[lo:hi],ids,weight)
            pool.extend(candidate_rows)
            if lo==0:
                expected,expected_content=metadata.hybrid_predictions(xb,graphs[mode],a[lo:hi],b[lo:hi],[weight])
                assert np.array_equal(prediction[lo:hi],expected[weight])
                assert np.array_equal(content[lo:hi],expected_content)
        save_record(report,out,'history',seed,f'cf_{mode}',prediction,x,y,pool,
                    extra={'content_weight':weight,'fusion_rank_seconds':round(time.perf_counter()-start,3)})
        if mode=='title_features_categories':
            save_record(report,out,'history',seed,'tfidf_only',content,x,y,retrieved['tfidf'])
    core.save_json(out/'results.json',report)


def extension_predictions(x,y,knn,weights,graph,extra_graph,settings,chosen_weights):
    names=[f'w{w:g}' for w in chosen_weights]
    preds={name:np.empty((x.shape[0],20),np.int32) for name in names}
    source=np.empty((x.shape[0],20),np.int32)
    source200=np.empty((x.shape[0],200),np.int32)
    pools,budgets=[],[]
    base_check=np.empty_like(source)
    for lo,hi,xb,ks,es,cs,ls in batches(x,knn,weights,graph):
        fused=raw_scores(ks,es,cs)
        ns=(xb @ extra_graph).toarray()
        rr,cc=xb.nonzero(); ns[rr,cc]=-np.inf
        n200=numpy_top(ns,200); n100=numpy_top(ns,100); n20=numpy_top(ns,20)
        source[lo:hi]=n20; source200[lo:hi]=n200
        for loc,u in enumerate(range(lo,hi)):
            t20=[ls[k][loc] for k in ['knn20','ease20','content20']]
            t100=[ls[k][loc] for k in ['knn100','ease100','content100']]
            base_pool=np.unique(np.concatenate(t20+t100))
            base_check[u]=rank_pool(fused[loc],base_pool)
            pool=np.unique(np.r_[base_pool,n100[loc],n20[loc]])
            pools.append(pool)
            budgets.append(rrf_budget([ls[k][loc] for k in ['knn200','ease200','content200']]+[n200[loc]],settings['equal_candidate_budget']))
            base=fused[loc,pool]
            signal=ns[loc,pool].astype(np.float64)/max(float(ns[loc].max()),1e-12)
            for weight,name in zip(chosen_weights,names):
                scores=base+weight*signal
                preds[name][u]=pool[np.lexsort((pool,-scores))[:20]]
        if lo%16384==0:
            print('EXTENSION_RANK',hi,x.shape[0],flush=True)
    budget_score,_,_=candidate_stats(budgets,y)
    return preds,source,source200,pools,base_check,budget_score


def extensions(seed,x,y,graphs,settings,report,out,device,locked):
    start=time.perf_counter()
    knn,weights,_=train_cf(x,settings,device)
    expected=np.load(out/'predictions'/f'{seed}_current_v1.npz')['top20']
    selecting=locked is None
    selected={}
    for family in ['rp3','amazon2017']:
        params=settings['rp3_grid' if family=='rp3' else 'amazon_grid'] if selecting else [locked[family]['parameters']]
        amazon_graphs=amazon_expected_graphs(x,[p['shrinkage'] for p in params],settings['extension_neighbors']) if family=='amazon2017' else None
        best=None
        for index,p in enumerate(params):
            graph=rp3_graph(x,**p,neighbors=settings['extension_neighbors']) if family=='rp3' else amazon_graphs[p['shrinkage']]
            trial_weights=settings['extension_weights'] if selecting else sorted(set([0.,locked[family]['weight']]))
            pred,source,source200,pools,base,budget=extension_predictions(x,y,knn,weights,graphs['title_features_categories'],graph,settings,trial_weights)
            assert np.array_equal(base,expected), 'Same-runtime historical model changed during extension phase'
            for w in trial_weights:
                values,_=metrics(pred[f'w{w:g}'],y,x)
                trial={'family':family,'seed':seed,'parameters':p,'weight':w,'official_recall20':values['official_recall20'],'hits':values['hits']}
                if selecting:
                    report['extension_tuning'].append(trial)
                # Iteration order is stable; lower weight explicitly wins ties.
                key=(values['official_recall20'],-w,-index)
                if best is None or key>best['key']:
                    best={'key':key,'parameters':p,'weight':w,'top':pred[f'w{w:g}'].copy(),
                          'pool_only':pred['w0'].copy(),'source':source.copy(),'source200':source200.copy(),
                          'pools':pools,'budget':budget}
            if not selecting:
                w=locked[family]['weight']
                best={'parameters':p,'weight':w,'top':pred[f'w{w:g}'],'pool_only':pred['w0'],
                      'source':source,'source200':source200,'pools':pools,'budget':budget}
        selected[family]={'parameters':best['parameters'],'weight':best['weight']}
        for name,prediction,candidates in [
            (family+'_only',best['source'],best['source200']),
            ('current_plus_'+family,best['top'],best['pools']),
            ('pool_only_'+family,best['pool_only'],best['pools'])]:
            save_record(report,out,'extensions',seed,name,prediction,x,y,candidates,extra=selected[family])
        report['equal_budget_retrieval'].append({'seed':seed,'sources':'base_plus_'+family,'budget':300,**best['budget']})
        del best,graph,amazon_graphs
        gc.collect()
    del weights,knn
    gc.collect(); torch.cuda.empty_cache()
    report.setdefault('extension_stage_seconds',{})[str(seed)]=round(time.perf_counter()-start,3)
    core.save_json(out/'results.json',report)
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['data-dir','input-root','config','splits-dir','output-dir','provenance']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--graph-cache',type=Path)
    parser.add_argument('--history-only',action='store_true')
    args=parser.parse_args()
    out=args.output_dir
    if out.exists():
        raise FileExistsError('Use a new run directory; immutable historical results')
    out.mkdir(parents=True); (out/'predictions').mkdir()
    settings=json.loads(args.config.read_text(encoding='utf-8'))
    manifest=json.loads((args.splits_dir/'split_manifest.json').read_text(encoding='utf-8'))
    assert manifest['protocol_config_sha256']==core.sha256(args.config)
    assert core.sha256(args.data_dir/'train.csv')==settings['train_sha256']
    assert core.sha256(args.data_dir/'item_meta.jsonl')==settings['metadata_sha256']
    if args.device == 'cuda':
        assert torch.cuda.is_available(), 'Use free Kaggle T4 or --device cpu for the bounded-memory fallback'
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    device=torch.device('cuda:0' if args.device=='cuda' else 'cpu')
    start=time.perf_counter()
    report={'settings':settings,'split_manifest':manifest,'results':[],'extension_tuning':[],
            'provenance':json.loads(args.provenance.read_text(encoding='utf-8')),
            'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
                        'sklearn':sklearn.__version__,'torch':torch.__version__},
            'gpu':torch.cuda.get_device_name() if device.type=='cuda' else 'CPU (in-place LAPACK)',
            'device':str(device),'completed':False,'submitted_to_competition':False,
            'metric_scope':'full catalog excluding fitting interactions, no sampled negative evaluation',
            'comparison_warning':'Fixed overlapping splits reused for model development. Split standard deviations are descriptive, not independent-sample confidence intervals.'}
    df,_,shape=core.read_data(args.data_dir)
    if args.graph_cache:
        import shutil
        info=json.loads((args.graph_cache/'feature_manifest.json').read_text(encoding='utf-8'))
        graphs={}
        (out/'graphs').mkdir()
        for name in settings['historical_content_weights']:
            path=args.graph_cache/'graphs'/f'{name}.npz'
            assert core.sha256(path)==info[name]['graph_sha256']
            graphs[name]=sparse.load_npz(path)
            assert graphs[name].shape==(shape[1],shape[1]) and not graphs[name].diagonal().any()
            shutil.copy2(path,out/'graphs'/path.name)
        shutil.copy2(args.graph_cache/'feature_manifest.json',out/'feature_manifest.json')
        report['static_graph_cache']='Identical hash-verified static graphs from the interrupted CPU preparation, no interaction labels used'
    else:
        graphs=build_graphs(args.data_dir,args.input_root,settings,out)
    for seed in settings['seeds']:
        x,y,_=load_split(df,shape,args.splits_dir/'validation_rows.npz',manifest,seed)
        history(seed,x,y,graphs,settings,report,out,device)
        del x,y; gc.collect()
    report['history_completed']=True
    core.save_json(out/'history_results.json',report)
    print('HISTORICAL_BENCHMARK_COMPLETE',flush=True)
    if args.history_only:
        import psutil
        memory=psutil.Process().memory_info()
        if platform.system()=='Windows':
            peak_gib=memory.peak_wset/2**30
        else:
            import resource
            peak_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
        core.save_json(out/'history_execution.json',{
            'history_seconds':time.perf_counter()-start,
            'peak_working_set_gib':peak_gib,
            'runtime_scope':'Complete history phase including static graph preparation',
            'history_results_preserved':True})
        return
    locked=None
    for seed in settings['seeds']:
        x,y,_=load_split(df,shape,args.splits_dir/'validation_rows.npz',manifest,seed)
        chosen=extensions(seed,x,y,graphs,settings,report,out,device,locked)
        if locked is None:
            locked=chosen
            core.save_json(out/'locked_extension_selection.json',locked)
            report['locked_extension_selection']=locked
            report['locked_selection_sha256']=core.sha256(out/'locked_extension_selection.json')
            print('EXTENSION_SELECTION_LOCKED',json.dumps(locked),flush=True)
        else:
            assert chosen==locked
        del x,y; gc.collect()
    report['completed']=True
    report['total_seconds']=round(time.perf_counter()-start,3)
    report['peak_torch_allocated_gib']=torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else 0.
    core.save_json(out/'results.json',report)
    print('BENCHMARK_COMPLETE',report['total_seconds'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
