"""BPR/VBPR-style arms over the whole catalogue.

    s(u,i) = b_i + <p_u, q_i> + <a_u, W_v v_i> + <c_u, W_t t_i>

v_i and t_i are frozen item features; W_v and W_t are small recommendation projections.
A per-user bias is deliberately absent: it cannot change the ranking inside one user.
"""
from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

ARMS = {'R0': (False, False), 'R1': (True, False), 'R2': (False, True), 'R3': (True, True)}


def seed_all(seed, deterministic='warn_only'):
    """Fixed seeds, TF32 off. warn_only keeps an overnight run alive if a kernel lacks a
    deterministic implementation, and the warning is recorded instead of silently ignored."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if deterministic == 'off':
        torch.use_deterministic_algorithms(False)
    else:
        torch.use_deterministic_algorithms(True, warn_only=deterministic == 'warn_only')
    return {'seed': seed, 'deterministic_algorithms': deterministic, 'tf32': False}


class BprArm(nn.Module):
    def __init__(self, users, text, text_mask, image, image_mask, config, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f'Expected one of {sorted(ARMS)}')
        self.arm = arm
        self.use_text, self.use_image = ARMS[arm]
        latent = config['latent_dimension']
        projection = config['projection_dimension']
        text = torch.as_tensor(np.asarray(text, np.float32))
        image = torch.as_tensor(np.asarray(image, np.float32))
        if text.ndim != 2 or image.ndim != 2 or len(text) != len(image):
            raise ValueError('Frozen feature banks must share the item axis')
        if not torch.isfinite(text).all() or not torch.isfinite(image).all():
            raise ValueError('Nonfinite frozen features')
        items = len(text)
        self.items = items
        self.register_buffer('text', text, persistent=False)
        self.register_buffer('image', image, persistent=False)
        self.register_buffer('text_present', torch.as_tensor(np.asarray(text_mask, np.float32))[:, None], persistent=False)
        self.register_buffer('image_present', torch.as_tensor(np.asarray(image_mask, np.float32))[:, None], persistent=False)
        # Common parameters first and always in the same order: every arm starts from the
        # same ID initialization for the same seed.
        self.item_bias = nn.Embedding(items, 1)
        nn.init.zeros_(self.item_bias.weight)
        self.user_latent = nn.Embedding(users, latent)
        self.item_latent = nn.Embedding(items, latent)
        for module in [self.user_latent, self.item_latent]:
            nn.init.normal_(module.weight, std=config.get('init_std', .02))
        state = torch.get_rng_state()
        if self.use_text:
            self.text_project = nn.Linear(text.shape[1], projection, bias=False)
            self.user_text = nn.Embedding(users, projection)
            nn.init.normal_(self.user_text.weight, std=config.get('init_std', .02))
        if self.use_image:
            self.image_project = nn.Linear(image.shape[1], projection, bias=False)
            self.user_image = nn.Embedding(users, projection)
            nn.init.normal_(self.user_image.weight, std=config.get('init_std', .02))
        # Arm-specific initialization must not shift the shared random stream.
        torch.set_rng_state(state)
        self._table = None

    def train(self, mode=True):
        if mode:
            self._table = None
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        # New weights invalidate the cached item table; eval() alone would keep the stale one.
        self._table = None
        return super().load_state_dict(*args, **kwargs)

    def projected_text(self, ids=None):
        values = self.text if ids is None else self.text[ids]
        present = self.text_present if ids is None else self.text_present[ids]
        return self.text_project(values) * present

    def projected_image(self, ids=None):
        values = self.image if ids is None else self.image[ids]
        present = self.image_present if ids is None else self.image_present[ids]
        return self.image_project(values) * present

    def score(self, users, items):
        """users [B], items [B, K] -> scores [B, K]."""
        if users.ndim != 1 or items.ndim != 2 or len(users) != len(items):
            raise ValueError('Expected one user row per candidate row')
        value = self.item_bias(items).squeeze(-1)
        value = value + (self.user_latent(users)[:, None, :] * self.item_latent(items)).sum(-1)
        if self.use_text:
            value = value + (self.user_text(users)[:, None, :] * self.projected_text(items)).sum(-1)
        if self.use_image:
            value = value + (self.user_image(users)[:, None, :] * self.projected_image(items)).sum(-1)
        return value

    def row_penalty(self, users, items):
        """L2 on the rows this batch actually touched, plus the shared projections."""
        total = self.user_latent(users).pow(2).sum() + self.item_latent(items).pow(2).sum()
        total = total + self.item_bias(items).pow(2).sum()
        if self.use_text:
            total = total + self.user_text(users).pow(2).sum() + self.text_project.weight.pow(2).sum()
        if self.use_image:
            total = total + self.user_image(users).pow(2).sum() + self.image_project.weight.pow(2).sum()
        return total

    @torch.no_grad()
    def build_table(self):
        """Item side cached once per evaluation; train(True) drops it before any update."""
        if self.training:
            raise ValueError('Evaluation table requires eval mode')
        if self._table is not None:
            return self._table
        table = {'bias': self.item_bias.weight.squeeze(-1).clone(),
                 'latent': self.item_latent.weight.clone()}
        if self.use_text:
            table['text'] = self.projected_text().clone()
        if self.use_image:
            table['image'] = self.projected_image().clone()
        self._table = table
        return table

    @torch.no_grad()
    def block_scores(self, users):
        """Exact dense scores for a block of users against every item."""
        table = self.build_table()
        value = table['bias'][None, :] + self.user_latent(users) @ table['latent'].T
        if self.use_text:
            value = value + self.user_text(users) @ table['text'].T
        if self.use_image:
            value = value + self.user_image(users) @ table['image'].T
        return value

    def contract(self, config):
        return {'arm': self.arm, 'score': 'b_i + <p_u,q_i>' + (' + <c_u,W_t t_i>' if self.use_text else '')
                + (' + <a_u,W_v v_i>' if self.use_image else ''),
                'uses_text': self.use_text, 'uses_image': self.use_image,
                'parameters': sum(p.numel() for p in self.parameters()),
                'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad),
                'frozen_buffers_have_no_grad': all(not b.requires_grad for b in self.buffers()),
                'text_dimension': int(self.text.shape[1]), 'image_dimension': int(self.image.shape[1]),
                'missing_features_contribute_zero': True, 'per_user_bias': 'omitted; constant inside a user',
                'config': {k: config[k] for k in ['latent_dimension', 'projection_dimension', 'l2',
                                                  'learning_rate', 'negatives_per_positive']}}


def bpr_loss(positive, negative):
    """-log sigmoid(s_pos - s_neg) averaged over every (positive, negative) pair."""
    if positive.ndim != 1 or negative.ndim != 2 or len(positive) != len(negative):
        raise ValueError('Expected one positive per negative row')
    difference = positive[:, None] - negative
    return -nn.functional.logsigmoid(difference).mean()


@torch.no_grad()
def top_k(scores, history_rows, k=20, exclude=True):
    """Stable descending sort: equal scores keep ascending item order, so ties pick the lower id."""
    if exclude:
        for row, items in enumerate(history_rows):
            if len(items):
                scores[row, torch.as_tensor(np.asarray(items, np.int64), device=scores.device)] = -float('inf')
    values, indices = torch.sort(scores, dim=1, descending=True, stable=True)
    if not torch.isfinite(values[:, :k]).all():
        raise ValueError('Fewer than k scorable items for some user')
    return indices[:, :k].to(torch.int32).cpu().numpy(), values[:, :k].to(torch.float32).cpu().numpy()
