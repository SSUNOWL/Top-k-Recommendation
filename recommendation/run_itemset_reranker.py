"""Nested-holdout ablation of count-derived recommendation features.

Run with python -X utf8 -u recommendation/run_itemset_reranker.py.
Private candidate data and models go to experiments; only aggregate results
are exported to reports. The packaged full-train count bank is never read.
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import torch

import itemknn as core
from benchmark_protocol import array_hash, load_split, metrics
from candidate_ranking import fuse_one
from ease_cpu_bounded import fit as fit_ease
from fast_benchmark_ranking import raw_scores, rank_pool
from itemset_features import ItemsetFeatures, frequent_triples, PAIR_NAMES, TRIPLE_NAMES
from run_fixed_benchmark import batches

BASE_NAMES = [f'{name}_score' for name in ['knn','ease','content']]
BASE_NAMES += [f'{name}_normalized' for name in ['knn','ease','content']]
BASE_NAMES += [f'{name}_reciprocal_rank100' for name in ['knn','ease','content']]
BASE_NAMES += ['source_count100', 'fused_score', 'log_history_count', 'log_item_count']
FEATURE_NAMES = BASE_NAMES + PAIR_NAMES + TRIPLE_NAMES
WIDTHS = {'base':len(BASE_NAMES), 'base_pair':len(BASE_NAMES)+len(PAIR_NAMES),
          'base_pair_triple':len(FEATURE_NAMES)}


def log(event, **values):
    print(json.dumps({'event':event, **values}), flush=True)


def feature_batches(x, graph, settings):
    started = time.perf_counter()
    gram, freq = core.gram_matrix(x, 0)
    keys, counts = frequent_triples(x, gram)
    log('counts', interactions=x.nnz, pairs=int((gram.data >= 2).sum()//2),
        triples=len(keys), seconds=round(time.perf_counter()-started, 2))
    extractor = ItemsetFeatures(x, gram, freq, keys, counts)
    knn = core.fit_from_gram(gram, freq, core.Config(**settings['itemknn']))
    del keys, counts
    gc.collect()
    log('ease_fit_start', items=x.shape[1])
    weights = fit_ease(x, settings['ease_lambda'])
    log('ease_fit_done', seconds=round(time.perf_counter()-started,2))
    last_log = time.perf_counter()
    for lo, hi, xb, ks, es, cs, lists in batches(x, knn, weights, graph):
        fused = raw_scores(ks,es,cs)
        features, pools, tops = [], [], []
        for local, user in enumerate(range(lo,hi)):
            t20 = [lists[k][local] for k in ['knn20','ease20','content20']]
            t100 = [lists[k][local] for k in ['knn100','ease100','content100']]
            pool = np.unique(np.concatenate(t20+t100))
            values = np.column_stack([scores[local,pool] for scores in [ks,es,cs]])
            maxima = np.array([max(float(scores[local].max()),1e-12) for scores in [ks,es,cs]])
            ranks = np.zeros((len(pool),3),np.float32)
            for col, ids in enumerate(t100):
                ranks[np.searchsorted(pool,ids),col] = 1/(np.arange(len(ids))+1)
            base = np.column_stack([
                values, values/maxima, ranks, (ranks>0).sum(axis=1), fused[local,pool],
                np.full(len(pool),np.log1p(x.indptr[user+1]-x.indptr[user])), np.log1p(freq[pool])])
            row = np.column_stack([base,extractor.transform(user,pool)]).astype(np.float32)
            assert row.shape[1] == len(FEATURE_NAMES) and np.isfinite(row).all()
            top = rank_pool(fused[local],pool)
            if lo == 0:
                reference, _ = fuse_one(ks[local],es[local],cs[local],t20,t100,
                    [{'name':'base','pool':100,'fusion':'raw','content_weight':.4}])
                assert np.array_equal(top,reference['base'])
            features.append(row)
            pools.append(pool)
            tops.append(top)
        yield lo, features, pools, np.asarray(tops)
        if time.perf_counter()-last_log >= 20:
            log('feature_progress', users=hi, total=x.shape[0])
            last_log = time.perf_counter()
    del weights, extractor, gram, knn
    gc.collect()


def sample_candidates(labels, limit, rng):
    positive, negative = np.flatnonzero(labels), np.flatnonzero(~labels)
    selected_negative = rng.choice(negative, min(limit,len(negative)), replace=False)
    selected = np.sort(np.concatenate([positive, selected_negative]))
    weight = np.ones(len(selected), np.float32)
    if len(selected_negative):
        weight[~labels[selected]] = len(negative)/len(selected_negative)
    return selected, weight


def training_data(x, y, graph, settings, config, out):
    destination = out/'training'
    manifest_path = destination/'manifest.json'
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding='utf-8'))
    destination.mkdir(exist_ok=True)
    rng = np.random.default_rng(config['negative_sample_seed'])
    records, positives, total, sampled = [], 0, 0, 0
    for lo, features, pools, _ in feature_batches(x,graph,settings):
        rows, labels, weights = [], [], []
        for offset,(row,pool) in enumerate(zip(features,pools)):
            u = lo+offset
            truth = y.indices[y.indptr[u]:y.indptr[u+1]]
            target = np.isin(pool,truth)
            selected, weight = sample_candidates(target,config['negative_candidates_per_user'],rng)
            rows.append(row[selected]); labels.append(target[selected]); weights.append(weight)
            positives += int(target.sum()); total += len(pool); sampled += len(selected)
        path = destination/f'batch_{lo:05}.npz'
        np.savez_compressed(path,features=np.concatenate(rows),labels=np.concatenate(labels),
                            weights=np.concatenate(weights))
        records.append({'file':path.name,'rows':sum(map(len,rows)), 'sha256':core.sha256(path)})
    manifest = {'blocks':records,'candidate_rows':total,'sampled_rows':sampled,
                'positive_rows':positives,'features':FEATURE_NAMES}
    core.save_json(manifest_path,manifest)
    return manifest


def fit_models(manifest, config, out):
    paths = {name:out/f'{name}.joblib' for name in config['arms']}
    if all(path.exists() for path in paths.values()):
        return {name:joblib.load(path) for name,path in paths.items()}
    n = manifest['sampled_rows']
    features = np.empty((n,len(FEATURE_NAMES)),np.float32)
    labels, weights = np.empty(n,bool), np.empty(n,np.float32)
    cursor = 0
    for block in manifest['blocks']:
        path = out/'training'/block['file']
        assert core.sha256(path) == block['sha256']
        with np.load(path,allow_pickle=False) as data:
            end = cursor+block['rows']
            features[cursor:end],labels[cursor:end],weights[cursor:end] = data['features'],data['labels'],data['weights']
            cursor = end
    assert cursor == n and labels.sum() == manifest['positive_rows']
    models = {}
    for name,path in paths.items():
        started = time.perf_counter()
        log('tree_fit_start',arm=name, rows=n, features=WIDTHS[name])
        model = HistGradientBoostingClassifier(**config['model'])
        model.fit(features[:,:WIDTHS[name]], labels, sample_weight=weights)
        joblib.dump(model,path)
        models[name] = model
        log('tree_fit_done',arm=name,seconds=round(time.perf_counter()-started,2))
    return models


def paired_interval(first, second, denominator, config):
    rng = np.random.default_rng(config['bootstrap_seed'])
    delta = second-first
    samples = []
    for _ in range(config['bootstrap_repetitions']//20):
        ids = rng.integers(0,len(delta),size=(20,len(delta)))
        samples.extend(delta[ids].sum(axis=1)/denominator[ids].sum(axis=1))
    return {'hit_delta':int(delta.sum()), 'recall_delta':float(delta.sum()/denominator.sum()),
            'paired_user_bootstrap_95_percent':np.quantile(samples,[.025,.975]).tolist(),
            'users_improved':int((delta>0).sum()),'users_worsened':int((delta<0).sum())}


def evaluate_models(x,y,graph,settings,config,models,out):
    tops = {name:np.empty((x.shape[0],20),np.int32) for name in ['current_v1',*models]}
    pool_hits = np.zeros(x.shape[0],np.int32)
    pool_sizes = np.zeros(x.shape[0],np.int32)
    evidence_counts, evidence_positives = [0,0], [0,0]
    for lo,features,pools,base in feature_batches(x,graph,settings):
        hi = lo+len(features)
        tops['current_v1'][lo:hi] = base
        batch_features = np.concatenate(features)
        offsets = np.concatenate([[0],np.cumsum(list(map(len,features)))])
        for name,model in models.items():
            scores = model.predict_proba(batch_features[:,:WIDTHS[name]])[:,1]
            for local,pool in enumerate(pools):
                score = scores[offsets[local]:offsets[local+1]]
                tops[name][lo+local] = pool[np.lexsort((pool,-score))[:20]]
        for local,(row,pool) in enumerate(zip(features,pools)):
            u = lo+local
            target = np.isin(pool,y.indices[y.indptr[u]:y.indptr[u+1]])
            has_evidence = row[:,WIDTHS['base_pair']] > 0
            pool_hits[u],pool_sizes[u] = target.sum(),len(pool)
            for i,mask in enumerate([~has_evidence,has_evidence]):
                evidence_counts[i] += int(mask.sum())
                evidence_positives[i] += int(target[mask].sum())
    results, hits = {}, {}
    for name,top in tops.items():
        results[name],hits[name] = metrics(top,y,x)
        np.savez_compressed(out/f'predictions_{name}.npz',top20=top,hits=hits[name])
        log('metric',arm=name,recall=results[name]['official_recall20'],hits=results[name]['hits'])
    denominator = np.minimum(20,np.diff(y.indptr))
    comparisons = {}
    for first,second in [('current_v1','base'),('base','base_pair'),
                         ('base_pair','base_pair_triple'),('base','base_pair_triple'),
                         ('current_v1','base_pair_triple')]:
        comparisons[f'{second}_minus_{first}'] = paired_interval(hits[first],hits[second],denominator,config)
    historical = core.ROOT/f"experiments/fixed_validation_v1/cloud_complete/predictions/{config['outer_seed']}_current_v1.npz"
    replay = None
    if historical.exists():
        with np.load(historical,allow_pickle=False) as data:
            replay = {'historical_hits':int(data['hits'].sum()),
                      'local_hits':int(hits['current_v1'].sum()),
                      'users_with_identical_top20':int(np.all(data['top20']==tops['current_v1'],axis=1).sum()),
                      'note':'CPU arithmetic and historical TF-IDF graph can differ from cloud. All arms use identical local candidates.'}
    return {'metrics':results,'comparisons':comparisons,
            'candidate_pool':{'mean_size':float(pool_sizes.mean()),'hits':int(pool_hits.sum()),
                              'uncapped_recall':float(pool_hits.sum()/y.nnz)},
            'triple_evidence':{'candidate_counts_without_with':evidence_counts,
                               'positive_counts_without_with':evidence_positives},
            'historical_replay':replay}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=core.ROOT/'configs/itemset_reranker_v1.json')
    parser.add_argument('--output',type=Path,default=core.ROOT/'experiments/itemset_reranker_v1')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    settings_path = core.ROOT/'configs/fixed_validation_v1.json'
    settings = json.loads(settings_path.read_text(encoding='utf-8'))
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():
        raise FileExistsError('Completed experiment exists; choose a new output directory.')
    graph_path = core.ROOT/'experiments/metadata_v1/graph_title_features_categories.npz'
    source_names = ['run_itemset_reranker.py','itemset_features.py','itemknn.py',
                    'run_fixed_benchmark.py','ease_cpu_bounded.py','fast_benchmark_ranking.py',
                    'candidate_ranking.py','benchmark_protocol.py']
    provenance = {'config':config, 'config_sha256':core.sha256(args.config),
                  'base_config_sha256':core.sha256(settings_path),
                  'source_sha256':{name:core.sha256(Path(__file__).parent/name) for name in source_names},
                  'graph_sha256':core.sha256(graph_path),
                  'train_sha256':core.sha256(core.DEFAULT_DATA/'train.csv'),
                  'versions':{'python':platform.python_version(),'numpy':np.__version__,
                              'sklearn':sklearn.__version__,'torch':torch.__version__}}
    assert provenance['train_sha256'] == settings['train_sha256']
    manifest_path = out/'provenance.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text(encoding='utf-8')) == provenance, 'Resume inputs changed'
    else:
        core.save_json(manifest_path,provenance)
    started = time.perf_counter()
    with threadpool_limits(limits=config['threads']):
        torch.set_num_threads(config['threads'])
        df,_,shape = core.read_data(core.DEFAULT_DATA)
        split_folder = core.ROOT/'experiments/fixed_validation_v1/splits'
        split_manifest = json.loads((split_folder/'split_manifest.json').read_text(encoding='utf-8'))
        outer_x,outer_y,outer_val = load_split(df,shape,split_folder/'validation_rows.npz',split_manifest,config['outer_seed'])
        outer_fit = np.setdiff1d(np.arange(len(df)),outer_val,assume_unique=True)
        inner_df = df.iloc[outer_fit].reset_index(drop=True)
        inner_x,inner_y,inner_local_val = core.split(inner_df,shape,config['inner_seed'])
        inner_val = outer_fit[inner_local_val]
        inner_fit = np.setdiff1d(outer_fit,inner_val,assume_unique=True)
        assert not np.intersect1d(inner_val,outer_val).size
        assert not np.intersect1d(inner_fit,outer_val).size
        assert inner_x.multiply(outer_y).nnz == 0 and inner_y.multiply(outer_y).nnz == 0
        assert (inner_x+inner_y != outer_x).nnz == 0
        split_info = {'outer_seed':config['outer_seed'],'inner_seed':config['inner_seed'],
                      'inner_fitting_rows':len(inner_fit),'inner_label_rows':len(inner_val),
                      'outer_fitting_rows':len(outer_fit),'outer_label_rows':len(outer_val),
                      'row_hashes':{name:array_hash(values) for name,values in
                        [('inner_fit',inner_fit),('inner_val',inner_val),('outer_fit',outer_fit),('outer_val',outer_val)]}}
        np.savez_compressed(out/'split_rows.npz',inner_fit=inner_fit,inner_val=inner_val,
                            outer_fit=outer_fit,outer_val=outer_val)
        graph = sparse.load_npz(graph_path)
        log('training_features_start', **split_info)
        training = training_data(inner_x,inner_y,graph,settings,config,out)
        del inner_x,inner_y,df,inner_df
        gc.collect()
        models = fit_models(training,config,out)
        gc.collect()
        log('outer_evaluation_start')
        results = evaluate_models(outer_x,outer_y,graph,settings,config,models,out)
    result = {'experiment_id':config['experiment_id'],'provenance':provenance,
              'splits':split_info,'training':{k:v for k,v in training.items() if k!='blocks'},
              **results,'elapsed_seconds':round(time.perf_counter()-started,2),
              'limitations':['Single previously exposed outer split; exploratory, not independent confirmation.',
                             'One inner interaction split and one fixed tree configuration.',
                             'Only size-1/2 and frequent size-3 evidence tested; size >=4 closed features not tested.',
                             'Pointwise classifier with weighted negative sampling, not LambdaRank.',
                             'Bootstrap intervals condition on trained models; they exclude training and split uncertainty.'],
              'submission_performed':False}
    core.save_json(out/'results.json',result)
    report_path = core.ROOT/'reports'/f"{config['experiment_id']}.json"
    core.save_json(report_path,result)
    log('complete',report=str(report_path),seconds=result['elapsed_seconds'])


if __name__ == '__main__':
    main()
