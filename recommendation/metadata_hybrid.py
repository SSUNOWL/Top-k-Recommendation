"""Leakage-controlled metadata ablations against the frozen ItemKNN/EASE blend.

Only static item metadata creates features. User profiles always use the fitting
split. Settings are selected on seed 42, then locked for seeds 2026 and 3407.
No leaderboard result is used to choose a configuration.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

import itemknn as core
from blend_rankings import blend

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments'/'metadata_v1'
WEIGHTS = [0.0, .05, .1, .2, .4, .8]


def metadata(folder, n_items):
    records = [None]*n_items
    with (Path(folder)/'item_meta.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            item = int(row['item_id'])
            assert 0 <= item < n_items and records[item] is None
            records[item] = row
    assert all(row is not None for row in records)
    return records


def clean(value):
    if isinstance(value, list):
        value = ' '.join(map(str, value))
    return html.unescape(str(value or '')).replace('\xa0', ' ').strip()


def lexical_features(records, mode):
    fields = [('title', 1.0)] if mode == 'title' else [('title', .7), ('features', .3)]
    if mode == 'title_features_categories':
        fields = [('title', .55), ('features', .25), ('categories', .2)]
    blocks, dimensions = [], {}
    for field, weight in fields:
        vectorizer = TfidfVectorizer(lowercase=True, strip_accents='unicode',
                                    ngram_range=(1, 2), min_df=2, max_df=.8,
                                    max_features=40000, sublinear_tf=True,
                                    stop_words='english', dtype=np.float32)
        block = vectorizer.fit_transform([clean(row.get(field)) for row in records])
        dimensions[field] = block.shape[1]
        blocks.append(block*np.sqrt(weight))
    features = normalize(sparse.hstack(blocks, format='csr'), norm='l2').astype(np.float32)
    return features, {'fields':fields, 'dimensions':dimensions, 'shape':list(features.shape),
                      'feature_fit_scope':'all provided item metadata, no user labels',
                      'vectorizer':{'ngram_range':[1,2], 'min_df':2, 'max_df':.8,
                                    'max_features_per_field':40000, 'sublinear_tf':True}}


def graph_from_features(features, neighbors=200, power=2, batch_size=128):
    """Directed top-k cosine graph, excluding self, optionally sharpened."""
    n = features.shape[0]
    indices = np.empty((n, neighbors), dtype=np.int32)
    values = np.empty((n, neighbors), dtype=np.float32)
    for lo in range(0, n, batch_size):
        hi = min(n, lo+batch_size)
        scores = features[lo:hi] @ features.T
        if sparse.issparse(scores):
            scores = scores.toarray()
        scores = np.asarray(scores, dtype=np.float32)
        np.maximum(scores, 0, out=scores)
        scores[np.arange(hi-lo), np.arange(lo,hi)] = 0
        ids = np.argpartition(scores, -neighbors, axis=1)[:, -neighbors:]
        indices[lo:hi] = ids
        values[lo:hi] = np.take_along_axis(scores, ids, axis=1)**power
        if lo % (batch_size*32) == 0:
            print(f'GRAPH {hi}/{n}', flush=True)
    graph = sparse.csr_matrix((values.ravel(), indices.ravel(),
                               np.arange(n+1, dtype=np.int32)*neighbors), shape=(n,n))
    graph.eliminate_zeros()
    graph.sort_indices()
    assert not graph.diagonal().any() and np.isfinite(graph.data).all()
    return graph


def cf_lists(seed, test=None):
    if seed == 'full':
        frames = [pd.read_csv(ROOT/'제출'/'submission_itemknn_v1.csv'),
                  pd.read_csv(ROOT/'experiments/ease_v1/submission_ease_v1.csv')]
        for frame in frames:
            assert np.array_equal(frame.user_id.to_numpy(), test.user_id.to_numpy())
        return tuple(np.array([list(map(int,s.split())) for s in f.item_id],dtype=np.int32)
                     for f in frames)
    stage = 'tuning' if seed == 42 else 'confirmation'
    a = np.load(ROOT/f'experiments/itemknn/{stage}/predictions_seed{seed}_asymmetric_target03.npy')
    filename = 'ease_val_seed42_lambda300.npy' if seed == 42 else f'ease_val_seed{seed}.npy'
    b = np.load(ROOT/'experiments/ease_v1'/filename)
    return a,b


def hybrid_predictions(x, graph, a, b, weights, users=None, batch_size=128):
    """Rank CF's <=40 candidates plus content's 20, using actual content scores.

    CF score = .5/(10+rank_knn) + .5/(10+rank_ease), absent contributions 0.
    Both scores are divided by their per-user maximum before weighted addition.
    Exact ties use ascending item ID, matching the existing blend implementation.
    """
    users = np.arange(x.shape[0]) if users is None else np.asarray(users)
    assert a.shape == b.shape == (len(users),20)
    output = {weight:np.empty_like(a) for weight in weights}
    content_top = np.empty_like(a)
    rank_scores = .5/(10+np.arange(1,21,dtype=np.float64))
    for lo in range(0,len(users),batch_size):
        hi = min(len(users),lo+batch_size)
        xb = x[users[lo:hi]]
        cs = (xb @ graph).toarray()
        rr,cc = xb.nonzero()
        cs[rr,cc] = -np.inf
        ids = np.argpartition(cs,-20,axis=1)[:,-20:]
        ids = np.take_along_axis(ids,np.argsort(-np.take_along_axis(cs,ids,axis=1),axis=1),axis=1)
        content_top[lo:hi] = ids
        for local,row in enumerate(range(lo,hi)):
            base = {int(item):rank_scores[rank] for rank,item in enumerate(a[row])}
            for rank,item in enumerate(b[row]):
                base[int(item)] = base.get(int(item),0)+rank_scores[rank]
            candidates = np.array(sorted(set(base).union(map(int,ids[local]))),dtype=np.int32)
            base_values = np.array([base.get(int(item),0) for item in candidates],dtype=np.float64)
            base_values /= base_values.max()
            content_values = cs[local,candidates].astype(np.float64)
            content_values /= max(float(content_values.max()),1e-12)
            for weight in weights:
                score = base_values+weight*content_values
                order = np.lexsort((candidates,-score))[:20]
                output[weight][row] = candidates[order]
    for top in [*output.values(), content_top]:
        core.check_predictions(top,x,users)
    if 0.0 in output:
        assert np.array_equal(output[0.0],blend(a,b,.5,10)), 'Zero-weight control must match CF exactly'
    return output,content_top


def pairwise_change(a,b,y,repeats=3000):
    rows=np.repeat(np.arange(y.shape[0]),20)
    a_hits=np.asarray(y[rows,a.ravel()]).reshape(-1,20).sum(axis=1)
    b_hits=np.asarray(y[rows,b.ravel()]).reshape(-1,20).sum(axis=1)
    delta=a_hits-b_hits
    den=np.minimum(20,np.diff(y.indptr))
    rng=np.random.default_rng(1901)
    samples=[]
    # Paired user bootstrap, keeping each user's capped denominator with them.
    for _ in range(repeats):
        ix=rng.integers(0,len(delta),len(delta))
        samples.append(float(delta[ix].sum()/den[ix].sum()))
    return {'net_additional_hits':int(delta.sum()),
            'users_helped':int((delta>0).sum()), 'users_hurt':int((delta<0).sum()),
            'paired_bootstrap_95pct':list(map(float,np.quantile(samples,[.025,.975]))),
            'bootstrap_repeats':repeats}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes',nargs='+',default=['title','title_features','title_features_categories'])
    parser.add_argument('--embedding-file',type=Path)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--fixed-weight',type=float,
                        help='Keep a previously selected metadata weight for a controlled feature ablation')
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args()
    if args.fixed_weight is not None and args.fixed_weight<=0:
        parser.error('--fixed-weight must be positive')
    weights=WEIGHTS if args.fixed_weight is None else [0.0,args.fixed_weight]
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    df,test,shape=core.read_data(core.DEFAULT_DATA)
    records=metadata(core.DEFAULT_DATA,shape[1])
    degrees=np.bincount(df.user_id,minlength=shape[0])
    report={'selection_seed':42,'confirmation_seeds':[2026,3407],
            'previous_best_kaggle_score':.05266,'train_sha256':core.sha256(core.DEFAULT_DATA/'train.csv'),
            'metadata_sha256':core.sha256(core.DEFAULT_DATA/'item_meta.jsonl'),
            'method':'CF rank score plus normalized content-neighbor score; max 60 candidates',
            'graph_neighbors':200,'cosine_power':2,'weights':weights,
            'fixed_weight':args.fixed_weight,
            'tuning':[],'confirmation':[],'exported':False}
    x,y,indices=core.split(df,shape,42)
    assert np.array_equal(indices,np.load(ROOT/'experiments/itemknn/tuning/validation_rows_seed42.npy'))
    a,b=cf_lists(42)
    for top in [a,b]: core.check_predictions(top,x)
    for mode in args.modes:
        one_start=time.perf_counter()
        graph_path=out/f'graph_{mode}.npz'
        if graph_path.exists():
            graph=sparse.load_npz(graph_path)
            info=json.loads((out/f'features_{mode}.json').read_text(encoding='utf-8'))
        else:
            if mode=='minilm':
                manifest=json.loads((args.embedding_file.parent/'embedding_manifest.json').read_text(encoding='utf-8'))
                assert manifest['metadata_sha256']==report['metadata_sha256']
                assert manifest['embedding_sha256']==core.sha256(args.embedding_file)
                assert manifest['frozen'] and manifest['item_order']=='row index equals item_id'
                features=np.load(args.embedding_file)
                assert features.shape[0]==shape[1] and np.isfinite(features).all()
                features=normalize(features).astype(np.float32)
                info={'model':'sentence-transformers/all-MiniLM-L6-v2',
                      'shape':list(features.shape),'file_sha256':core.sha256(args.embedding_file),
                      'encoding_manifest':manifest}
            else:
                features,info=lexical_features(records,mode)
            graph=graph_from_features(features)
            sparse.save_npz(graph_path,graph)
            core.save_json(out/f'features_{mode}.json',info)
            del features
        preds,content=hybrid_predictions(x,graph,a,b,weights)
        content_result=core.evaluate(content,y,degrees)
        for weight,top in preds.items():
            result={'mode':mode,'weight':weight,**core.evaluate(top,y,degrees),
                    'content_only_recall':content_result['recall_at_20']}
            report['tuning'].append(result)
            np.save(out/f'validation_seed42_{mode}_w{weight:g}.npy',top)
            print(json.dumps(result),flush=True)
        info['tuning_seconds']=round(time.perf_counter()-one_start,3)
        core.save_json(out/f'features_{mode}.json',info)
        core.save_json(out/'results.json',report)
        del graph,preds
    # Break ties conservatively, preferring the smallest metadata contribution.
    eligible=[r for r in report['tuning']
              if args.fixed_weight is None or r['weight']==args.fixed_weight]
    best=max(eligible,key=lambda r:(r['recall_at_20'],-r['weight']))
    report['selected']={'mode':best['mode'],'weight':best['weight']}
    graph=sparse.load_npz(out/f'graph_{best["mode"]}.npz')
    for seed in [2026,3407]:
        x,y,indices=core.split(df,shape,seed)
        assert np.array_equal(indices,np.load(ROOT/f'experiments/itemknn/confirmation/validation_rows_seed{seed}.npy'))
        a,b=cf_lists(seed)
        for top in [a,b]: core.check_predictions(top,x)
        preds,content=hybrid_predictions(x,graph,a,b,sorted(set([0.0,best['weight']])))
        base=core.evaluate(preds[0.0],y,degrees)
        chosen=preds[best['weight']]
        result={'seed':seed,**core.evaluate(chosen,y,degrees),
                'baseline_recall':base['recall_at_20'],
                'content_only_recall':core.evaluate(content,y,degrees)['recall_at_20'],
                **pairwise_change(chosen,preds[0.0],y)}
        np.save(out/f'validation_seed{seed}_selected.npy',chosen)
        report['confirmation'].append(result)
        print('CONFIRM',json.dumps(result),flush=True)
        core.save_json(out/'results.json',report)
    report['confirmation_mean_recall']=float(np.mean([r['recall_at_20'] for r in report['confirmation']]))
    report['improves_both_confirmation_splits']=all(r['recall_at_20']>r['baseline_recall'] for r in report['confirmation'])
    report['elapsed_seconds']=round(time.perf_counter()-started,3)
    if args.export and report['improves_both_confirmation_splits']:
        x=core.matrix(df,shape)
        a,b=cf_lists('full',test)
        users=test.user_id.to_numpy()
        for top in [a,b]: core.check_predictions(top,x,users)
        preds,_=hybrid_predictions(x,graph,a,b,[best['weight']],users)
        top=preds[best['weight']]
        target=ROOT/'제출'/f'submission_metadata_{best["mode"]}_v1.csv'
        if target.exists(): raise FileExistsError(target)
        with target.open('w',encoding='utf-8',newline='') as handle:
            writer=csv.writer(handle)
            writer.writerow(['user_id','item_id'])
            writer.writerows([int(user),' '.join(map(str,items))] for user,items in zip(users,top))
        saved=pd.read_csv(target)
        assert saved.columns.tolist()==['user_id','item_id']
        assert np.array_equal(saved.user_id.to_numpy(),users)
        reloaded=np.array([list(map(int,s.split())) for s in saved.item_id],dtype=np.int32)
        assert np.array_equal(reloaded,top)
        core.check_predictions(reloaded,x,users)
        report['exported']=True
        report['submission']={'path':str(target.relative_to(ROOT)), 'sha256':core.sha256(target),
                              'users':len(users),'items_per_user':20,'seen_items':0,
                              'duplicates':0,'submitted_to_kaggle':False}
    core.save_json(out/'results.json',report)
    print('FINISHED',json.dumps({'selected':report['selected'],
          'mean_recall':report['confirmation_mean_recall'],
          'improves_both':report['improves_both_confirmation_splits'],'exported':report['exported']}),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
