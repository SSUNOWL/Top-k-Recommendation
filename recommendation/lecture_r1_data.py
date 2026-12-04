"""Split reuse, BPR pair sampling over the complete fitting interactions, full-catalogue evaluation."""
from __future__ import annotations

import time

import numpy as np
import torch

from multimodal_n0_data_v2 import dev_users, digest, load_split, prediction_record, read, require
from multimodal_images_common import atomic_json
from lecture_r1_model import top_k


def load_inputs(root, out, config, log):
    """Exact saved inner/outer row indices and the same development users as the earlier runs."""
    df, rows, matrices = load_split(root, config['split'], config['shape'])
    users, items = config['shape']
    train, dev = dev_users(users, config['dev']['count'], config['dev']['prefix'])
    require(digest(train) == config['dev']['train_users_sha256'], 'Gradient user set differs from the locked split')
    require(digest(dev) == config['dev']['dev_users_sha256'], 'Development user set differs from the locked split')
    contract = {'split': config['split'], 'shape': list(config['shape']),
                'source_manifest': read(root / 'experiments/rating_reranker_v1_compact' / config['split']
                                        / 'split_manifest.json'),
                'row_counts': {key: int(len(value)) for key, value in rows.items()},
                'interactions': {key: int(value.nnz) for key, value in matrices.items()},
                'dev': {'count': len(dev), 'prefix': config['dev']['prefix'],
                        'train_users_sha256': digest(train), 'dev_users_sha256': digest(dev)},
                'positives_used_for_training': {stage: int(matrices[f'{stage}_fit'].nnz) for stage in ['inner', 'outer']},
                'targets_never_trained_on': ['inner_val of development users', 'outer_val'],
                'split_regenerated_from_seed_string': False}
    atomic_json(out / 'analysis/split_contract.json', contract)
    np.savez_compressed(out / 'analysis/users.npz', train_users=train, dev_users=dev)
    log('split_ready', interactions=contract['interactions'], dev_users=len(dev))
    return {'df': df, 'rows': rows, 'matrices': matrices, 'train_users': train, 'dev_users': dev,
            'users': users, 'items': items, 'contract': contract}


class PairSampler:
    """Uniform (optionally mixed hard) negatives drawn outside the user's fitting history.

    No validation target is read. Known fitting positives can never become negatives.
    """

    def __init__(self, matrix, config, seed):
        self.matrix = matrix
        self.items = matrix.shape[1]
        self.negatives = int(config['negatives_per_positive'])
        self.hard = int(config.get('hard_negatives_per_positive', 0))
        require(self.negatives >= 1 and self.hard >= 0 and self.hard <= self.negatives,
                'Hard negatives must fit inside the total negative budget')
        self.uniform = self.negatives - self.hard
        self.batch = int(config['pair_batch_size'])
        self.seed = int(seed)
        counts = np.diff(matrix.indptr)
        self.users = np.repeat(np.arange(matrix.shape[0], dtype=np.int64), counts)
        self.positives = matrix.indices.astype(np.int64)
        require(len(self.users) == matrix.nnz and counts.min() > 0, 'Every user needs at least one fitting interaction')
        self.keys = np.sort(self.users * self.items + self.positives)
        require(len(np.unique(self.keys)) == len(self.keys), 'Duplicate fitting pair')
        self.pool = None

    def known(self, users, candidates):
        keys = users[:, None] * self.items + candidates
        position = np.searchsorted(self.keys, keys)
        np.clip(position, 0, len(self.keys) - 1, out=position)
        return self.keys[position] == keys

    def set_hard_pool(self, pool):
        if self.hard:
            require(pool is not None and pool.shape[0] == self.matrix.shape[0], 'Hard negative pool shape differs')
        self.pool = pool

    def draw(self, rng, users, width, hard):
        if width == 0:
            return np.empty((len(users), 0), np.int64)
        if hard:
            columns = rng.integers(0, self.pool.shape[1], size=(len(users), width))
            values = np.take_along_axis(self.pool[users], columns, axis=1).astype(np.int64)
        else:
            values = rng.integers(0, self.items, size=(len(users), width), dtype=np.int64)
        for _ in range(32):
            bad = self.known(users, values)
            if not bad.any():
                return values
            replacement = rng.integers(0, self.items, size=int(bad.sum()), dtype=np.int64)
            values[bad] = replacement
        require(not self.known(users, values).any(), 'Could not sample negatives outside the fitting history')
        return values

    def epoch(self, index):
        """Deterministic per-epoch order and negatives for an exactly reproducible resume."""
        rng = np.random.default_rng([self.seed, index])
        order = rng.permutation(len(self.users))
        for first in range(0, len(order), self.batch):
            chosen = order[first:first + self.batch]
            users = self.users[chosen]
            positives = self.positives[chosen]
            parts = [self.draw(rng, users, self.uniform, False)]
            if self.hard:
                parts.append(self.draw(rng, users, self.hard, True))
            negatives = np.concatenate(parts, axis=1)
            yield users, positives, negatives

    def batches(self):
        return (len(self.users) + self.batch - 1) // self.batch


def history_rows(matrix, users):
    return [matrix.indices[matrix.indptr[u]:matrix.indptr[u + 1]] for u in users]


@torch.no_grad()
def retrieve(model, matrix, users, width, config, device, log=None, stage=''):
    """Exact dense scores over every item, fitting history removed, stable tie-break."""
    model.eval()
    model.build_table()
    users = np.asarray(users, np.int64)
    block = int(config['evaluation']['user_block'])
    tops = np.empty((len(users), width), np.int32)
    values = np.empty((len(users), width), np.float32)
    started = last = time.perf_counter()
    for first in range(0, len(users), block):
        chunk = users[first:first + block]
        scores = model.block_scores(torch.as_tensor(chunk, device=device))
        top, score = top_k(scores, history_rows(matrix, chunk), k=width)
        tops[first:first + len(chunk)] = top
        values[first:first + len(chunk)] = score
        del scores
        if log is not None and time.perf_counter() - last > 20:
            last = time.perf_counter()
            log('retrieval_progress', stage=stage, users=first + len(chunk), total=len(users),
                seconds=round(time.perf_counter() - started, 1))
    return tops, values, time.perf_counter() - started


def full_catalogue_metrics(model, matrix, truth, users, config, device, log=None, stage=''):
    """Official Recall@20 with every truth kept in the denominator."""
    tops, values, seconds = retrieve(model, matrix, users, int(config['evaluation']['top_k']), config, device, log, stage)
    sizes = np.full(matrix.shape[0], matrix.shape[1], np.int32) - np.diff(matrix.indptr).astype(np.int32)
    reachable = np.diff(truth.indptr).astype(np.int32)
    arrays, metric = prediction_record(tops, values, np.asarray(users, np.int32), matrix, truth, sizes, reachable)
    metric['evaluation_seconds'] = seconds
    metric['candidate_scope'] = 'every item outside the fitting history'
    return arrays, metric


def truth_sets(truth, users):
    return [truth.indices[truth.indptr[u]:truth.indptr[u + 1]] for u in users]
