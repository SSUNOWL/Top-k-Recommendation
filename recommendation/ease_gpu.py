"""Stage 2: memory-bounded EASE on a GPU, with the same ItemKNN splits.

The model uses only provided train user/item IDs. Network access is not needed.
This file and itemknn.py are embedded into the generated private Kaggle notebook.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import itemknn as core


@torch.no_grad()
def fit_ease(gram, regularization, device):
    g = torch.tensor(gram, dtype=torch.float32, device=device)
    g.diagonal().add_(regularization)
    factor = torch.linalg.cholesky(g)
    del g
    weights = torch.cholesky_inverse(factor)
    del factor
    denominator = -weights.diagonal().clone()
    weights.div_(denominator.unsqueeze(0))
    weights.fill_diagonal_(0)
    if not torch.isfinite(weights).all().item():
        raise ArithmeticError('EASE generated non-finite weights')
    return weights.contiguous()


@torch.no_grad()
def predict(x, weights, users=None, batch_size=256):
    users = np.arange(x.shape[0]) if users is None else np.asarray(users)
    device = weights.device
    pop = np.asarray(x.sum(axis=0)).ravel()
    n_items = x.shape[1]
    tie = torch.as_tensor((pop/pop.max()*1e-8 + (n_items-np.arange(n_items))*1e-16).astype(np.float32), device=device)
    output = np.empty((len(users), 20), dtype=np.int32)
    for start in range(0, len(users), batch_size):
        stop = min(start+batch_size, len(users))
        xb = x[users[start:stop]].tocoo()
        indices = torch.as_tensor(np.stack([xb.row, xb.col]).astype(np.int64), device=device)
        values = torch.as_tensor(xb.data, device=device)
        batch = torch.sparse_coo_tensor(indices, values, xb.shape, device=device,
                                       check_invariants=True).coalesce()
        scores = torch.sparse.mm(batch, weights)
        scores.add_(tie.unsqueeze(0))
        scores[indices[0], indices[1]] = -torch.inf
        output[start:stop] = torch.topk(scores, 20, dim=1).indices.cpu().numpy()
    return output


def make_gram(x):
    # A single dense item-item matrix is ~1.53 GB for this competition.
    return (x.T @ x).toarray().astype(np.float32, copy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('/kaggle/working'))
    parser.add_argument('--lambdas', type=float, nargs='+', default=[10, 30, 100, 300, 1000])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('This full-catalog EASE run requires a GPU; do not run on the 2 GB MX450.')
    device = torch.device('cuda:0')
    if torch.cuda.get_device_properties(device).total_memory < 10*1024**3:
        raise RuntimeError('Use a GPU with at least 10 GiB VRAM for this EASE implementation.')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    df, test, shape = core.read_data(args.data_dir)
    full_degrees = np.bincount(df.user_id, minlength=shape[0])
    report = {'model':'EASE', 'gpu':torch.cuda.get_device_name(device),
              'torch_version':torch.__version__, 'train_sha256':core.sha256(args.data_dir/'train.csv'),
              'test_sha256':core.sha256(args.data_dir/'test.csv'),
              'features':['train.user_id','train.item_id'],
              'selection_seed':42, 'confirmation_seeds':[2026,3407],
              'tuning':[], 'confirmation':[], 'submitted_to_kaggle':False}
    x, y, _ = core.split(df, shape, 42)
    gram = make_gram(x)
    for regularization in args.lambdas:
        model_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        weights = fit_ease(gram, regularization, device)
        top = predict(x, weights)
        core.check_predictions(top, x)
        result = {'lambda':regularization, 'seed':42, **core.evaluate(top,y,full_degrees),
                  'seconds':round(time.perf_counter()-model_start,3),
                  'peak_gpu_gib':round(torch.cuda.max_memory_allocated()/1024**3,3)}
        report['tuning'].append(result)
        np.save(args.output_dir/f'ease_val_seed42_lambda{regularization:g}.npy',top)
        core.save_json(args.output_dir/'ease_results.json',report)
        print(json.dumps(result),flush=True)
        del weights, top
        gc.collect()
        torch.cuda.empty_cache()
    chosen = max(report['tuning'],key=lambda r:r['recall_at_20'])['lambda']
    report['selected_lambda'] = chosen
    del gram,x,y
    gc.collect()
    for seed in [2026,3407]:
        model_start = time.perf_counter()
        x,y,_ = core.split(df,shape,seed)
        gram = make_gram(x)
        weights = fit_ease(gram,chosen,device)
        del gram
        top = predict(x,weights)
        core.check_predictions(top,x)
        result = {'lambda':chosen, 'seed':seed, **core.evaluate(top,y,full_degrees),
                  'seconds':round(time.perf_counter()-model_start,3)}
        report['confirmation'].append(result)
        np.save(args.output_dir/f'ease_val_seed{seed}.npy',top)
        core.save_json(args.output_dir/'ease_results.json',report)
        print(json.dumps(result),flush=True)
        del weights,top,x,y
        gc.collect()
        torch.cuda.empty_cache()
    report['confirmation_mean_recall'] = float(np.mean([r['recall_at_20'] for r in report['confirmation']]))
    x = core.matrix(df,shape)
    gram = make_gram(x)
    weights = fit_ease(gram,chosen,device)
    del gram
    users = test.user_id.to_numpy()
    top = predict(x,weights,users)
    core.check_predictions(top,x,users)
    output = args.output_dir/'submission_ease_v1.csv'
    with output.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['user_id','item_id'])
        for user,items in zip(users,top):
            writer.writerow([int(user),' '.join(map(str,items))])
    saved=pd.read_csv(output)
    assert saved.columns.tolist()==['user_id','item_id']
    assert np.array_equal(saved.user_id.to_numpy(),users)
    saved_top=np.array([list(map(int,value.split())) for value in saved.item_id],dtype=np.int32)
    assert np.array_equal(saved_top,top)
    core.check_predictions(saved_top,x,users)
    report['elapsed_seconds']=round(time.perf_counter()-started,3)
    report['submission']={'path':output.name,'sha256':core.sha256(output),
                          'training_rows':len(df),'users':len(users),'items_per_user':20,
                          'invalid_ids':0,'seen_items':0,'duplicates':0}
    core.save_json(args.output_dir/'ease_results.json',report)
    print('COMPLETED',json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
