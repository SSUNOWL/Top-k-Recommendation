"""N0 only: unordered complete histories, item ID + frozen MiniLM + 13 CF values."""
from __future__ import annotations

import math
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


class N0(nn.Module):
    def __init__(self, text, config, output_bias=0.):
        super().__init__()
        text = torch.as_tensor(np.array(text, dtype=np.float32, copy=True))
        if text.ndim != 2 or not torch.isfinite(text).all():
            raise ValueError('Invalid frozen text embedding')
        dim = config['dimension']
        self.register_buffer('text', text, persistent=False)
        self.register_buffer('missing_text', (text.norm(dim=1) == 0).float()[:, None], persistent=False)
        self.item_id = nn.Embedding(len(text), dim)
        nn.init.normal_(self.item_id.weight, std=.02)
        self.project = nn.Sequential(nn.Linear(dim + text.shape[1] + 1, dim), nn.GELU(), nn.LayerNorm(dim))
        self.history = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.user = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.score = nn.Sequential(nn.Linear(2 * dim + 13, dim), nn.GELU(), nn.Dropout(config['dropout']),
                                   nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.constant_(self.score[-1].bias, output_bias)

    def items(self, ids):
        return self.project(torch.cat([self.item_id(ids), self.text[ids], self.missing_text[ids]], dim=-1))

    def forward(self, history_ids, history_mask, candidates, owner, cf):
        if cf.ndim != 2 or cf.shape[1] != 13:
            raise ValueError('N0 accepts exactly 13 CF features')
        if not torch.all(history_mask.sum(dim=1) > 0):
            raise ValueError('Empty observed history')
        values = self.history(self.items(history_ids))
        pooled = (values * history_mask[..., None]).sum(1) / history_mask.sum(1, keepdim=True)
        user = self.user(pooled)
        return self.score(torch.cat([user[owner], self.items(candidates), cf], dim=1)).squeeze(1)


def fit_scaler(samples, users):
    """Use only the selected gradient users. Weighted population moments, no labels."""
    total = 0.
    first = np.zeros(13, np.float64)
    second = np.zeros(13, np.float64)
    positive = 0.
    for user in users:
        sl = slice(samples['offsets'][user], samples['offsets'][user + 1])
        x, w = samples['features'][sl].astype(np.float64), samples['weights'][sl].astype(np.float64)
        total += w.sum()
        first += (x * w[:, None]).sum(0)
        second += (x * x * w[:, None]).sum(0)
        positive += np.dot(w, samples['labels'][sl])
    if total <= 0 or not 0 < positive < total:
        raise ValueError('Training set needs both positive and negative weighted mass')
    mean = first / total
    std = np.sqrt(np.maximum(second / total - mean * mean, 0))
    std = np.where(std < 1e-6, 1., std)
    prior = positive / total
    return {'mean': mean.tolist(), 'std': std.tolist(), 'weight_sum': float(total),
            'weighted_positive_sum': float(positive), 'users': len(users),
            'output_bias': float(math.log(prior / (1 - prior)))}


def batch_tensors(history, users, records, scaler, device, clip):
    """No truncation. IDs/masks only: held-out targets and ratings are not inputs."""
    users = np.asarray(users, np.int64)
    lengths = np.diff(history.indptr)[users]
    if len(users) == 0 or np.any(lengths < 1):
        raise ValueError('A batch must have nonempty observed histories')
    h = np.zeros((len(users), int(lengths.max())), np.int64)
    mask = np.zeros(h.shape, np.float32)
    for row, user in enumerate(users):
        ids = history.indices[history.indptr[user]:history.indptr[user + 1]]
        h[row, :len(ids)], mask[row, :len(ids)] = ids, 1.
    counts = [len(rec['items']) for rec in records]
    ids = np.concatenate([rec['items'] for rec in records]).astype(np.int64)
    cf = np.concatenate([rec['features'] for rec in records]).astype(np.float32)
    cf = np.clip((cf - np.asarray(scaler['mean'], np.float32)) /
                 np.asarray(scaler['std'], np.float32), -clip, clip)
    owner = np.repeat(np.arange(len(users), dtype=np.int64), counts)
    inputs = [torch.as_tensor(a, device=device) for a in (h, mask, ids, owner, cf)]
    return inputs, np.r_[0, np.cumsum(counts)]


def user_record(samples, user):
    sl = slice(samples['offsets'][user], samples['offsets'][user + 1])
    return {key: samples[key][sl] for key in ['items', 'features', 'labels', 'weights']}


def weighted_loss(logits, labels, weights, total_users, batch_users, total_weight):
    if batch_users <= 0 or total_weight <= 0:
        raise ValueError('Invalid loss normalization')
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    numerator = (losses * weights).sum()
    return numerator * (total_users / (batch_users * total_weight)), losses


def top20(ids, scores):
    ids, scores = np.asarray(ids), np.asarray(scores)
    if len(ids) < 20 or len(np.unique(ids)) != len(ids) or not np.isfinite(scores).all():
        raise ValueError('Need at least 20 distinct candidates with finite scores')
    order = np.lexsort((ids, -scores))[:20]
    return ids[order].astype(np.int32), scores[order].astype(np.float32)
