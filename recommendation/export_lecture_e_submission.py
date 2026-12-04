"""Export the E3 arm (`old_f54`) as a Kaggle top-20 submission.

Candidate sources, itemset counts, rating relations and review profiles are refitted on **every**
supplied training interaction. The reranker is **not** refitted: the committed `old_f54` booster of
the E-stage run is reloaded after its recorded SHA256 is asserted, so the exported ranking comes
from the arm that was independently verified. The retriever that supplies the four retrieval
features is likewise reloaded, not retrained; it was fitted on the outer_fit rows, a subset of the
public training data, so the submission uses less than the full history for those four columns and
no hidden information. Every item a user already interacted with is excluded.

Run on the lab PC:
    python -X utf8 -u recommendation/export_lecture_e_submission.py
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import gc
import json
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

import itemknn as core
import run_multimodal_n0_v2 as base
from multimodal_n0_data_v2 import checked, read, require, sha
from multimodal_images_common import atomic_json, atomic_npz, file_record, marker, verify_marker
from lgbm_ranker_training import load_booster
from lecture_e_features import ContentSimilarity, cf_block, feature_names, new_block
from lecture_e_pools import NEW_SOURCE, OLD_SOURCE
from lecture_r1_features import load_bank, text_bank
from lecture_r1_model import BprArm, seed_all, top_k

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/lecture_e_submission_20261204_v1.json'
DATA = ROOT / 'ssu-data-science-amazon-top-k-recommendation'
NEW_FILES = ['recommendation/export_lecture_e_submission.py']


def full_train(config):
    """Every supplied training interaction, as the matrix the features are fitted on."""
    frame = pd.read_csv(DATA / 'train.csv', usecols=['user_id', 'item_id', 'rating'])
    checked(DATA / 'train.csv', config['inputs']['train_sha256'])
    x = core.matrix(frame, tuple(config['shape']))
    x.sort_indices()
    require(x.nnz == len(frame) == config['interactions'], 'Training interaction count differs')
    require(bool(np.all(x.data == 1)) and bool(np.all(np.diff(x.indptr) > 0)),
            'Duplicate pair or user without history')
    require(not frame.duplicated(['user_id', 'item_id']).any(), 'Duplicate fitting pair')
    return frame, x


class FullTrainFeatures:
    """The 29 non-CF columns, every component refitted on the complete training data."""

    def __init__(self, root, out, frame, x, config, log):
        from itemset_features import ItemsetFeatures, frequent_triples
        from rating_features import RatingFeatures
        from review_features import load_or_fit, validate_fitting
        validate_fitting(frame[['user_id', 'item_id']], x)
        self.x = x
        settings = read(root / 'configs/fixed_validation_v1.json')
        graph = sparse.load_npz(root / 'experiments/metadata_v1/graph_title_features_categories.npz')
        log('relation_counts_start', interactions=int(x.nnz))
        gram, frequency = core.gram_matrix(x, 0)
        keys, counts = frequent_triples(x, gram)
        self.relation = ItemsetFeatures(x, gram, frequency, keys, counts)
        self.knn = core.fit_from_gram(gram, frequency, core.Config(**settings['itemknn']))
        self.rating = RatingFeatures(frame, x, self.knn, graph,
                                     **read(root / 'configs/rating_reranker_v1.json')['rating_features'])
        log('relation_counts_ready', triples=len(keys))
        self.reviews, self.review_manifest = load_or_fit(
            frame[['user_id', 'item_id']], x, DATA / 'train_reviews.jsonl',
            config['reviews']['config'], out / 'review_profiles')
        require(self.review_manifest['summary']['matched_fitting_reviews'] == int(x.nnz),
                'Review profiles do not cover every training interaction')
        self.frequency = frequency
        self.graph = graph
        self.settings = settings

    def transform(self, user, ids):
        history = self.x.indices[self.x.indptr[user]:self.x.indptr[user + 1]]
        require(not np.intersect1d(history, ids).size, 'Observed item entered candidates')
        return np.column_stack([self.relation.transform(user, ids),
                                self.rating.transform(user, ids)[:, 12:],
                                self.reviews.transform(user, ids)]).astype(np.float32)


def retriever_scores(root, config, x, banks, log, device):
    """Reload the committed R2 checkpoint and rank the whole catalogue for every user."""
    parent = root / 'experiments' / config['retriever_run']
    training = read(parent / 'analysis/config_snapshot.json')['training']
    stored = read(parent / 'analysis/R2/checkpoint.json')
    path = parent / stored['outer_final']
    require(sha(path) == stored['outer_final_sha256'] == config['retriever']['outer_final_sha256'],
            'Retriever checkpoint changed')
    text, text_mask = banks['text']
    image, image_mask = banks['image']
    seed_all(training['seed'], training.get('deterministic_algorithms', 'warn_only'))
    model = BprArm(config['shape'][0], text, text_mask, image, image_mask, training,
                   config['retriever']['arm']).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    width = int(config['retriever']['retrieved_width'])
    block = int(config['retriever']['user_block'])
    users = config['shape'][0]
    ranks = np.zeros((users, width), np.int32)
    started = time.perf_counter()
    for first in range(0, users, block):
        chunk = np.arange(first, min(users, first + block), dtype=np.int64)
        scores = model.block_scores(torch.as_tensor(chunk, device=device))
        history = [x.indices[x.indptr[u]:x.indptr[u + 1]] for u in chunk]
        top, _ = top_k(scores, history, k=width)
        ranks[first:first + len(chunk)] = top
        del scores
    log('retriever_ranked', width=width, seconds=round(time.perf_counter() - started, 1),
        checkpoint='outer_final', retrained=False)
    table = model.build_table()
    return model, table, ranks


@torch.no_grad()
def score_pool(model, table, pool, user, device):
    """Retriever score for the pool of one user. The cached table is detached, the user factors
    are live parameters, so the whole expression has to run without grad."""
    ids = torch.as_tensor(np.asarray(pool, np.int64), device=device)
    value = table['bias'][ids] + table['latent'][ids] @ model.user_latent.weight[user]
    if model.use_text:
        value = value + table['text'][ids] @ model.user_text.weight[user]
    if model.use_image:
        value = value + table['image'][ids] @ model.user_image.weight[user]
    return value.float().cpu().numpy()


def rank_users(root, out, config, frame, x, banks, log, device):
    """One pass over the user batches: old pool, 54 features, booster score, Top-20."""
    from ease_cpu_bounded import fit as fit_ease
    from run_fixed_benchmark import batches
    folder = out / 'blocks'
    folder.mkdir(parents=True, exist_ok=True)
    users, items = config['shape']
    booster_path = root / 'experiments' / config['booster']['run'] / config['booster']['path']
    require(sha(booster_path) == config['booster']['sha256'], 'Winning booster changed')
    booster = load_booster(booster_path, config['threads'])
    names = feature_names()
    require(len(names) == 54, 'Expected the 54-feature contract')
    extra = FullTrainFeatures(root, out, frame, x, config, log)
    model, table, retrieved = retriever_scores(root, config, x, banks, log, device)
    image = ContentSimilarity(*banks['image'], x)
    text = ContentSimilarity(*banks['text'], x)
    width = int(config['retriever']['retrieved_width'])
    log('ease_fit_start', interactions=int(x.nnz))
    weights = fit_ease(x, extra.settings['ease_lambda'])
    log('ease_fit_complete')
    top = np.full((users, 20), -1, np.int32)
    scores = np.zeros((users, 20), np.float32)
    sizes = np.zeros(users, np.int32)
    cursor = 0
    started = last = time.perf_counter()
    for lo, hi, _, ks, es, cs, lists in batches(x, extra.knn, weights, extra.graph):
        require(lo == cursor, 'Candidate users out of sequence')
        cursor = hi
        stamp = folder / f'block_{lo:05d}.npz'
        if stamp.exists():
            with np.load(stamp, allow_pickle=False) as saved:
                top[lo:hi] = saved['top20']
                scores[lo:hi] = saved['scores']
                sizes[lo:hi] = saved['sizes']
            continue
        pools = []
        for local in range(hi - lo):
            union = np.unique(np.concatenate([lists[f'{name}{k}'][local]
                                              for name in ['knn', 'ease', 'content'] for k in [20, 100]]))
            pools.append(union.astype(np.int32))
        cf = cf_block(x, lo, hi, ks, es, cs, lists, extra.frequency, pools)
        block_top = np.empty((hi - lo, 20), np.int32)
        block_scores = np.empty((hi - lo, 20), np.float32)
        for local, user in enumerate(range(lo, hi)):
            pool = pools[local]
            history = x.indices[x.indptr[user]:x.indptr[user + 1]]
            require(not np.intersect1d(history, pool).size, 'Observed item entered the pool')
            order = np.argsort(retrieved[user])
            sorted_top = retrieved[user][order]
            position = np.clip(np.searchsorted(sorted_top, pool), 0, width - 1)
            found = sorted_top[position] == pool
            rank = np.where(found, order[position] + 1, 0).astype(np.int32)
            source = np.full(len(pool), OLD_SOURCE, np.uint8) | np.where(found, NEW_SOURCE, 0).astype(np.uint8)
            retriever = score_pool(model, table, pool, user, device)
            values = np.column_stack([cf[local], extra.transform(user, pool),
                                      new_block(pool, retriever, rank, source, image, text, user, width)
                                      ]).astype(np.float32)
            require(values.shape == (len(pool), 54) and np.isfinite(values).all(), 'Invalid feature block')
            predicted = booster.predict(values, num_threads=config['threads'])
            chosen = np.lexsort((pool, -predicted))[:20]
            block_top[local] = pool[chosen]
            block_scores[local] = predicted[chosen].astype(np.float32)
            sizes[user] = len(pool)
        atomic_npz(stamp, first_user=np.int32(lo), top20=block_top, scores=block_scores,
                   sizes=sizes[lo:hi])
        top[lo:hi] = block_top
        scores[lo:hi] = block_scores
        if time.perf_counter() - last > 20:
            last = time.perf_counter()
            log('ranking_progress', users=hi, total=users, seconds=round(time.perf_counter() - started, 1))
    require(cursor == users and int(top.min()) >= 0, 'Incomplete ranking')
    core.check_predictions(top, x)
    del weights, extra, model, table
    gc.collect()
    torch.cuda.empty_cache()
    log('ranking_complete', users=users, mean_candidates=round(float(sizes.mean()), 2),
        seconds=round(time.perf_counter() - started, 1))
    return top, scores, sizes


def write_submission(path, users, top):
    """Official format: one row per user, item_id a space separated list of twenty ids."""
    rows = [' '.join(str(int(item)) for item in row) for row in top]
    frame = pd.DataFrame({'user_id': np.asarray(users, np.int64), 'item_id': rows})
    temporary = Path(str(path) + '.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
    return frame


def validate_submission(path, x, config, top):
    sample = pd.read_csv(DATA / 'sample_submission.csv')
    test = pd.read_csv(DATA / 'test.csv')
    reloaded = pd.read_csv(path)
    users, items = config['shape']
    parsed = [np.array(str(value).split(), dtype=np.int64) for value in reloaded.item_id]
    flat = np.concatenate(parsed)
    structure = {'file': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path),
                 'columns': list(reloaded.columns), 'csv_data_rows': len(reloaded),
                 'matches_sample_submission_user_order':
                     bool(np.array_equal(reloaded.user_id.to_numpy(), sample.user_id.to_numpy())),
                 'matches_test_user_order':
                     bool(np.array_equal(reloaded.user_id.to_numpy(), test.user_id.to_numpy())),
                 'items_per_user': sorted({len(row) for row in parsed}),
                 'duplicate_items_per_user': int(sum(len(set(row.tolist())) != len(row) for row in parsed)),
                 'items_outside_catalog': int(((flat < 0) | (flat >= items)).sum()),
                 'missing_values': int(reloaded.isna().sum().sum()),
                 'distinct_items_recommended': int(len(np.unique(flat))),
                 'catalog_coverage': float(len(np.unique(flat)) / items),
                 'scores_or_ranks_written_into_file': False}
    # Structure first: indexing the history matrix with an out-of-range id would raise an
    # IndexError from scipy instead of naming what is wrong with the file.
    require(structure['columns'] == ['user_id', 'item_id'], 'Submission columns differ')
    require(structure['csv_data_rows'] == users and structure['items_per_user'] == [20],
            f'Submission shape: {structure["csv_data_rows"]} rows, '
            f'items per user {structure["items_per_user"]}')
    require(structure['matches_sample_submission_user_order'] and structure['matches_test_user_order'],
            'Submission user order differs from the official files')
    require(structure['items_outside_catalog'] == 0,
            f'{structure["items_outside_catalog"]} recommended ids fall outside the catalogue')
    require(structure['duplicate_items_per_user'] == 0 and structure['missing_values'] == 0,
            'Submission has a duplicate item inside one user or a missing value')
    owner = np.repeat(reloaded.user_id.to_numpy(dtype=np.int64), 20)
    observed = int(np.asarray(x[owner, flat]).sum())
    record = {**structure, 'recommended_items_already_in_full_training_history': observed,
              'reloaded_matches_memory': bool(np.array_equal(np.stack(parsed), top.astype(np.int64)))}
    require(observed == 0, f'{observed} recommendations are items the user already interacted with')
    require(record['reloaded_matches_memory'], 'Reloaded submission differs from the ranked Top-20')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--allow-non-linux', action='store_true')
    args = parser.parse_args()
    require(__debug__, 'Run without -O so every contract check stays active')
    config = read(args.config)
    if not args.allow_non_linux:
        require(platform.system() == 'Linux', 'Run on the Ubuntu lab PC')
        require(Path(sys.prefix).resolve() == (ROOT / '.venv-gpu').resolve(), 'Activate project .venv-gpu')
    out = args.output or (ROOT / 'experiments' / config['experiment_id'])
    (out / 'analysis').mkdir(parents=True, exist_ok=True)
    events = out / 'analysis/events.jsonl'
    attempt = len(list((out / 'analysis').glob('report_attempt*.json'))) + 1

    def log(event, **values):
        record = {'time_utc': datetime.now(timezone.utc).isoformat(), 'event': event, **values}
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
        with events.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')

    started = time.perf_counter()
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    log('export_start', host=socket.gethostname(), device=str(device), attempt=attempt,
        scope='E3 (old_f54) full-train submission; reranker and retriever reloaded, not refitted')
    for row in read(ROOT / config['project_lock'])['files']:
        checked(ROOT / row['path'], row['sha256'])
    frame, x = full_train(config)
    log('full_train_ready', interactions=int(x.nnz), users=x.shape[0], items=x.shape[1])
    text, text_mask, text_info = text_bank(ROOT, config)
    siglip = ROOT / 'experiments' / config['retriever_run'] / 'cache/siglip'
    require(sha(siglip / 'features.npy') == config['features']['image_features_sha256'],
            'Image bank differs from the retriever run')
    image, image_mask = load_bank(siglip, config['items'])
    banks = {'text': (text, text_mask), 'image': (image, image_mask)}
    log('features_ready', text_dimension=int(text.shape[1]), image_dimension=int(image.shape[1]))
    torch.set_num_threads(config['threads'])
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=config['threads']):
        top, scores, sizes = rank_users(ROOT, out, config, frame, x, banks, log, device)
    atomic_npz(out / 'analysis/predictions_full_train.npz', user_ids=np.arange(x.shape[0], dtype=np.int32),
               top20=top, scores=scores, candidate_count=sizes)
    path = out / config['submission_name']
    write_submission(path, np.arange(x.shape[0]), top)
    record = validate_submission(path, x, config, top)
    report = {'experiment_id': config['experiment_id'], 'attempt': attempt,
              'arm': config['booster']['arm'], 'feature_count': 54,
              'host': socket.gethostname(), 'environment': base.environment(),
              'refit_on_full_training_data': ['itemknn', 'ease', 'content graph scores', 'itemset counts',
                                              'rating relations', 'review profiles'],
              'reloaded_without_refit': {'reranker': config['booster'], 'retriever': config['retriever']},
              'validation_recall20_of_this_arm': config['booster']['validation'],
              'mean_candidates': float(sizes.mean()), 'submission': record,
              'review_profiles': {'folder': 'review_profiles',
                                  'matched_fitting_reviews': int(x.nnz)},
              'kaggle_upload_performed': False, 'public_score': None,
              'seconds': time.perf_counter() - started,
              'limitations': [
                  'The four retrieval features come from a retriever fitted on the outer_fit subset '
                  '(556,847 of 615,942 rows), reloaded rather than retrained, so they use less history '
                  'than the rest of the features. No hidden information is used.',
                  'The reranker is the committed old_f54 booster of the E-stage run; it was trained on '
                  'the inner-stage rows of the designated development split, as the earlier submission '
                  'export also did.',
                  'Validation gain was measured on one split and one training seed; the public score is '
                  'not measured here.']}
    atomic_json(out / 'analysis' / f'report_attempt{attempt:02d}.json', report)
    atomic_json(out / 'analysis/source_manifest.json',
                {'files': [file_record(ROOT / name, ROOT) for name in
                           NEW_FILES + [args.config.relative_to(ROOT).as_posix(), config['project_lock']]]})
    marker(out / 'analysis', 'artifact_manifest.json')
    log('export_complete', submission=str(path), sha256=record['sha256'], bytes=record['bytes'],
        mean_candidates=report['mean_candidates'], seconds=round(report['seconds'], 1))
    print(json.dumps({'status': 'PASSED', 'submission': str(path), 'sha256': record['sha256'],
                      'bytes': record['bytes'],
                      'recommended_items_already_seen': record['recommended_items_already_in_full_training_history'],
                      'report': str(out / 'analysis' / f'report_attempt{attempt:02d}.json')},
                     ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
