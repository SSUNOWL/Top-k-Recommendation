"""Matched 42-feature controls: F0 images off, F1 mean, F2 attention."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn


class Feature42Ranker(nn.Module):
    def __init__(self, text, tokens, token_mask, config, arm, output_bias=0.):
        super().__init__()
        if arm not in ['F0', 'F1', 'F2']: raise ValueError('Expected F0, F1 or F2')
        self.arm = arm; self.heads = config['heads']; dim = config['dimension']
        if dim % self.heads: raise ValueError('Head dimension must divide dimension')
        text = torch.as_tensor(np.array(text, np.float32, copy=True))
        tokens = torch.as_tensor(tokens); token_mask = torch.as_tensor(token_mask, dtype=torch.bool)
        if tokens.ndim != 3 or token_mask.shape != tokens.shape[:2] or len(text) != len(tokens):
            raise ValueError('Visual item/token mapping differs')
        if not torch.isfinite(tokens).all() or not torch.isfinite(text).all(): raise ValueError('Nonfinite features')
        if torch.any(tokens[~token_mask] != 0): raise ValueError('Masked tokens must be zero')
        self.register_buffer('text', text, persistent=False)
        self.register_buffer('missing_text', (text.norm(dim=1) == 0).float()[:, None], persistent=False)
        self.register_buffer('visual', tokens, persistent=False)
        self.register_buffer('token_mask', token_mask, persistent=False)
        mean = tokens.sum(dim=1, dtype=torch.float32) / token_mask.sum(1).clamp_min(1)[:, None]
        self.register_buffer('visual_mean', mean, persistent=False)
        self.register_buffer('missing_image', (~token_mask.any(1)).float()[:, None], persistent=False)
        self.item_id = nn.Embedding(len(text), dim); nn.init.normal_(self.item_id.weight, std=.02)
        self.image_global = nn.Linear(tokens.shape[2], dim)
        self.project = nn.Sequential(nn.Linear(2 * dim + text.shape[1] + 2, dim), nn.GELU(), nn.LayerNorm(dim))
        self.history = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.user = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.value = nn.Linear(tokens.shape[2], dim)
        self.image_output = nn.Linear(dim, dim)
        self.score = nn.Sequential(nn.Linear(3 * dim + 42, dim), nn.GELU(), nn.Dropout(config['dropout']),
                                   nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.constant_(self.score[-1].bias, output_bias)
        # Construct Q/K last: identical seed yields identical common initial parameters.
        if arm == 'F2':
            rng = torch.get_rng_state()
            self.query = nn.Linear(dim, dim); self.key = nn.Linear(tokens.shape[2], dim)
            # Extra parameter initialization must not shift the common dropout stream.
            torch.set_rng_state(rng)
        if arm == 'F0':
            for module in [self.image_global, self.value, self.image_output]:
                module.requires_grad_(False)
        self._eval = None

    def train(self, mode=True):
        if mode: self._eval = None
        return super().train(mode)

    def items(self, ids):
        if not self.training and self._eval is not None: return self._eval['items'][ids]
        image = self.image_global(self.visual_mean[ids]) * (1 - self.missing_image[ids])
        missing = self.missing_image[ids]
        if self.arm == 'F0':
            image = torch.zeros_like(image); missing = torch.zeros_like(missing)
        return self.project(torch.cat([self.item_id(ids), self.text[ids], self.missing_text[ids],
                                       image, missing], -1))

    def image_values(self, ids, users):
        if self.arm == 'F0':
            return torch.zeros((len(ids), self.item_id.embedding_dim), device=users.device, dtype=users.dtype)
        mask = self.token_mask[ids]; present = mask.any(1)
        if self.arm != 'F2':
            # Value is linear, so its masked token mean equals Value(masked token mean).
            values = self.value(self.visual_mean[ids]) if self._eval is None else self._eval['mean_value'][ids]
        else:
            if self._eval is None:
                unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
                raw = self.visual[unique].float()
                keys = self.key(raw)[inverse]; vals = self.value(raw)[inverse]
            else:
                keys, vals = self._eval['keys'][ids], self._eval['values'][ids]
            n, length, dim = keys.shape; h = self.heads; d = dim // h
            q = self.query(users).reshape(n, h, d)
            keys = keys.reshape(n, length, h, d).transpose(1, 2)
            vals = vals.reshape(n, length, h, d).transpose(1, 2)
            logits = (q[:, :, None, :] * keys).sum(-1) / (d ** .5)
            logits = logits.masked_fill(~mask[:, None, :], torch.finfo(logits.dtype).min)
            attention = logits.softmax(-1) * mask[:, None, :]
            attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-12)
            values = (attention[..., None] * vals).sum(2).reshape(n, dim)
        return self.image_output(values) * present[:, None]

    def forward(self, history_ids, history_mask, candidates, owner, cf):
        if cf.ndim != 2 or cf.shape[1] != 42: raise ValueError('Expected exactly 42 features')
        if not torch.all(history_mask.sum(1) > 0): raise ValueError('Empty observed history')
        values = self.history(self.items(history_ids))
        pooled = (values * history_mask[..., None]).sum(1) / history_mask.sum(1, keepdim=True)
        users = self.user(pooled)
        visual = self.image_values(candidates, users[owner])
        return self.score(torch.cat([users[owner], self.items(candidates), visual, cf], 1)).squeeze(1)

    @torch.no_grad()
    def prepare_eval(self, batch_size=128):
        if self.training: raise ValueError('Evaluation cache requires eval mode')
        if self._eval is not None: return
        # Cache only for this fixed checkpoint. train(True) invalidates it before updates.
        parts = {'items': [], 'mean_value': []} if self.arm != 'F2' else {'items': [], 'keys': [], 'values': []}
        for first in range(0, len(self.text), batch_size):
            ids = torch.arange(first, min(len(self.text), first + batch_size), device=self.text.device)
            parts['items'].append(self.items(ids))
            if self.arm != 'F2': parts['mean_value'].append(self.value(self.visual_mean[ids]))
            else:
                raw = self.visual[ids].float()
                parts['keys'].append(self.key(raw)); parts['values'].append(self.value(raw))
        self._eval = {key: torch.cat(value) for key, value in parts.items()}
