"""Small synthetic checks: pause gate, arm algebra, negative sampling, candidate policies, resume.

No lab data, no GPU and no network. Every test builds its own tiny fixture.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse

import lab_schedule
from lab_schedule import ScheduleGate, free_intervals, pause_point
from multimodal_n0_data_v2 import read, save
from multimodal_images_common import atomic_json, atomic_npz, file_record, marker
from lecture_r1_data import PairSampler, full_catalogue_metrics, retrieve
from lecture_r1_features import l2_rows, qwen_mean_bank, siglip_bank
from lecture_r1_model import ARMS, BprArm, bpr_loss, seed_all, top_k
from lecture_r1_retrieval import (Pools, build_policies, content_profiles, diagnose, neighbour_overlap,
                                  old_pools, within_user_rank)
from lecture_r1_train import train_arm
import run_lecture_r1 as runner

CLASS_WINDOWS = [{'weekday': 'tuesday', 'start': '12:00', 'end': '18:15'},
                 {'weekday': 'wednesday', 'start': '12:00', 'end': '19:45'},
                 {'weekday': 'thursday', 'start': '12:00', 'end': '18:15'},
                 {'weekday': 'friday', 'start': '10:30', 'end': '17:20'}]
SCHEDULE = {'enabled': True, 'timezone': 'Asia/Seoul', 'utc_offset_hours': 9, 'margin_minutes_before': 15,
            'margin_minutes_after': 10, 'poll_seconds': 30, 'report_seconds': 300,
            'maximum_single_pause_hours': 36, 'blocked_windows': CLASS_WINDOWS, 'blocked_ranges': [],
            'minimum_free_seconds': {'encoder_load': 0, 'arm_start': 0}}


class FakeClock:
    def __init__(self, start):
        self.now = start
        self.slept = 0.

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now = self.now + timedelta(seconds=seconds)
        self.slept += seconds


class ScheduleTests(unittest.TestCase):
    def gate(self, local_text, config=None):
        clock = FakeClock(datetime.fromisoformat(local_text).astimezone(timezone.utc))
        gate = ScheduleGate(config or SCHEDULE, now=clock, sleep=clock.sleep)
        return gate, clock

    def test_inside_a_class_window_waits_until_the_margin_clears(self):
        gate, clock = self.gate('2026-12-02T13:00:00+09:00')  # a Wednesday
        state = gate.status()
        self.assertTrue(state['blocked_now'])
        self.assertEqual(state['resume_at_local'][:19], '2026-12-02T19:55:00')
        result = gate.wait('demo')
        self.assertGreater(result['paused_seconds'], 6 * 3600)
        self.assertFalse(gate.status()['blocked_now'])
        self.assertAlmostEqual(clock.now.astimezone(gate.zone).hour, 19)

    def test_margin_blocks_the_quarter_hour_before_class(self):
        gate, _ = self.gate('2026-12-01T23:50:00+09:00')  # Monday night is free
        self.assertFalse(gate.status()['blocked_now'])
        gate, _ = self.gate('2026-12-04T10:20:00+09:00')  # Friday starts 10:30
        self.assertTrue(gate.status()['blocked_now'])

    def test_night_work_is_not_interrupted(self):
        gate, clock = self.gate('2026-12-03T02:00:00+09:00')
        self.assertEqual(gate.wait('night'), {'paused_seconds': 0., 'pauses': 0})
        self.assertEqual(clock.slept, 0.)
        free = free_intervals(gate, days=1)
        self.assertEqual(free[0]['start_local'][:19], '2026-12-03T02:00:00')
        self.assertEqual(free[0]['end_local'][:19], '2026-12-03T11:45:00')

    def test_minimum_free_time_defers_a_long_unit_of_work(self):
        gate, clock = self.gate('2026-12-03T11:00:00+09:00')  # Thursday, 45 min before the margin
        self.assertFalse(gate.status()['blocked_now'])
        gate.wait('long_epoch', minimum_free_seconds=2 * 3600)
        self.assertGreater(clock.slept, 7 * 3600)
        self.assertEqual(gate.status()['blocked_now'], False)

    def test_disabled_gate_never_sleeps_and_pause_point_is_a_no_operation(self):
        config = {**SCHEDULE, 'enabled': False}
        gate, clock = self.gate('2026-12-02T13:00:00+09:00', config)
        self.assertEqual(pause_point(gate, 'demo', 10 ** 6), {'paused_seconds': 0., 'pauses': 0})
        self.assertEqual(clock.slept, 0.)
        self.assertEqual(pause_point(None, 'demo'), {'paused_seconds': 0., 'pauses': 0})

    def test_project_config_keeps_the_gate_off_but_valid(self):
        document = read(Path(__file__).resolve().parents[1] / 'configs/lecture_r1_20261202_v1.json')
        gate = ScheduleGate(document['schedule'])
        self.assertFalse(gate.status()['enabled'])
        self.assertEqual([row['weekday_name'] for row in gate.windows],
                         ['tuesday', 'wednesday', 'thursday', 'friday'])
        self.assertEqual(lab_schedule.parse_minutes('19:45'), 19 * 60 + 45)
        with self.assertRaises(ValueError):
            lab_schedule.parse_minutes('25:00')

    def test_one_off_blocked_range_is_honoured(self):
        config = {**SCHEDULE, 'blocked_windows': [], 'blocked_ranges':
                  [{'start': '2026-12-06T09:00', 'end': '2026-12-06T12:00', 'label': 'exam'}]}
        gate, _ = self.gate('2026-12-06T10:00:00+09:00', config)
        state = gate.status()
        self.assertTrue(state['blocked_now'])
        self.assertEqual(state['label'], 'exam')


def tiny_features(items, text_dimension=6, image_dimension=5, missing=(0, 1)):
    rng = np.random.default_rng(5)
    text = l2_rows(rng.normal(size=(items, text_dimension)), np.float32).astype(np.float32)
    image = l2_rows(rng.normal(size=(items, image_dimension)), np.float32).astype(np.float32)
    image_mask = np.ones(items, bool)
    for item in missing:
        image[item] = 0
        image_mask[item] = False
    return {'text': (text, np.ones(items, bool)), 'image': (image, image_mask),
            'signature': {'text': 'test', 'image_arm': 'test'}}


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.users, self.items = 7, 30
        self.features = tiny_features(self.items)
        self.training = {'latent_dimension': 4, 'projection_dimension': 3, 'l2': 1e-4,
                         'learning_rate': 1e-3, 'negatives_per_positive': 2, 'seed': 11}

    def build(self, arm):
        seed_all(self.training['seed'])
        return BprArm(self.users, *self.features['text'], *self.features['image'], self.training, arm)

    def test_every_arm_starts_from_the_same_identifier_initialization(self):
        reference = self.build('R0')
        for arm in ['R1', 'R2', 'R3']:
            other = self.build(arm)
            for name in ['user_latent', 'item_latent', 'item_bias']:
                self.assertTrue(torch.equal(getattr(reference, name).weight, getattr(other, name).weight), name)
            self.assertEqual(ARMS[arm], (other.use_text, other.use_image))

    def test_scores_match_the_written_formula_and_missing_features_contribute_zero(self):
        model = self.build('R3').eval()
        users = torch.tensor([0, 3])
        items = torch.tensor([[0, 5], [1, 7]])  # items 0 and 1 have no image
        produced = model.score(users, items).detach()
        for row, user in enumerate(users.tolist()):
            for column, item in enumerate(items[row].tolist()):
                expected = model.item_bias.weight[item, 0] \
                    + model.user_latent.weight[user] @ model.item_latent.weight[item] \
                    + model.user_text.weight[user] @ (model.text_project(model.text[item])) \
                    + model.user_image.weight[user] @ (model.image_project(model.image[item])
                                                       * model.image_present[item])
                self.assertAlmostEqual(float(produced[row, column]), float(expected.detach()), places=5)
        self.assertEqual(float(model.image_present[0]), 0.)

    def test_arms_ignore_the_feature_family_they_exclude(self):
        for arm, (uses_text, uses_image) in ARMS.items():
            model = self.build(arm).eval()
            self.assertEqual(hasattr(model, 'user_text'), uses_text)
            self.assertEqual(hasattr(model, 'user_image'), uses_image)
            scores = model.block_scores(torch.arange(self.users))
            self.assertEqual(tuple(scores.shape), (self.users, self.items))
            manual = model.score(torch.arange(self.users), torch.arange(self.items).repeat(self.users, 1))
            self.assertTrue(torch.allclose(scores, manual, atol=1e-5))

    def test_loading_new_weights_drops_the_cached_item_table(self):
        model = self.build('R2').eval()
        first = model.block_scores(torch.arange(self.users)).clone()
        other = self.build('R2')
        with torch.no_grad():
            other.item_bias.weight.add_(5.)
        model.load_state_dict(other.state_dict())
        second = model.block_scores(torch.arange(self.users))
        self.assertFalse(torch.allclose(first, second), 'stale evaluation table was reused')
        self.assertTrue(torch.allclose(second - first, torch.full_like(first, 5.), atol=1e-5))

    def test_top_k_excludes_history_and_breaks_ties_with_the_lower_item_id(self):
        scores = torch.zeros((2, 25))
        scores[0, 7] = 1.
        top, values = top_k(scores.clone(), [np.array([0, 1]), np.array([], np.int64)], k=20)
        self.assertEqual(top[0, 0], 7)
        self.assertNotIn(0, top[0].tolist())
        self.assertNotIn(1, top[0].tolist())
        self.assertEqual(top[1].tolist(), list(range(20)))
        self.assertEqual(values[0, 0], 1.)

    def test_bpr_loss_rewards_the_positive_margin(self):
        close = bpr_loss(torch.tensor([0.]), torch.tensor([[0.]]))
        wide = bpr_loss(torch.tensor([3.]), torch.tensor([[0.]]))
        self.assertAlmostEqual(float(close), float(np.log(2)), places=5)
        self.assertLess(float(wide), float(close))


def tiny_split(users=16, items=48, seed=3):
    rng = np.random.default_rng(seed)
    rows = {key: [] for key in ['inner_fit', 'inner_val', 'outer_val']}
    for user in range(users):
        chosen = rng.choice(items, size=5, replace=False)
        rows['inner_fit'] += [(user, int(item)) for item in chosen[:3]]
        rows['inner_val'].append((user, int(chosen[3])))
        rows['outer_val'].append((user, int(chosen[4])))
    def matrix(pairs):
        pairs = sorted(pairs)
        data = np.ones(len(pairs), np.float32)
        return sparse.csr_matrix((data, ([u for u, _ in pairs], [i for _, i in pairs])), shape=(users, items))
    matrices = {key: matrix(value) for key, value in rows.items()}
    matrices['outer_fit'] = (matrices['inner_fit'] + matrices['inner_val']).tocsr()
    for value in matrices.values():
        value.sort_indices()
    return matrices


def tiny_config(**overrides):
    config = {'split': 'test', 'items': 48, 'shape': [16, 48], 'arms': ['R0', 'R1', 'R2', 'R3'], 'threads': 1,
              'training': {'seed': 7, 'optimizer': 'Adam', 'learning_rate': .05, 'latent_dimension': 8,
                           'projection_dimension': 8, 'l2': 1e-4, 'pair_batch_size': 16,
                           'negatives_per_positive': 2, 'hard_negatives_per_positive': 0,
                           'max_epochs': 3, 'patience': 2, 'gradient_clip': 5., 'init_std': .1,
                           'deterministic_algorithms': 'warn_only'},
              'evaluation': {'user_block': 8, 'top_k': 20},
              'retrieval_study': {'budgets': [10, 20], 'preserve_old_additions': [5], 'fusion_k': 60,
                                  'neighbour_top': 4, 'neighbour_sample_items': 12,
                                  'content_only_budgets': [10], 'returned_top': 20},
              'schedule': {**SCHEDULE, 'enabled': False},
              'features': {'image_arm': 'test', 'normalization': 'test'}}
    for key, value in overrides.items():
        config[key] = value
    return config


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.matrices = tiny_split()
        self.config = tiny_config()['training']

    def test_negatives_never_hit_a_known_fitting_positive(self):
        sampler = PairSampler(self.matrices['outer_fit'], self.config, 7)
        seen = 0
        for users, positives, negatives in sampler.epoch(1):
            self.assertTrue(np.all(self.matrices['outer_fit'][users, positives] == 1))
            for column in range(negatives.shape[1]):
                self.assertTrue(np.all(np.asarray(self.matrices['outer_fit'][users, negatives[:, column]]) == 0))
            seen += len(users)
        self.assertEqual(seen, self.matrices['outer_fit'].nnz)

    def test_every_positive_appears_once_per_epoch_and_the_epoch_is_reproducible(self):
        sampler = PairSampler(self.matrices['inner_fit'], self.config, 7)
        first = [row for row in sampler.epoch(2)]
        again = [row for row in sampler.epoch(2)]
        different = [row for row in sampler.epoch(3)]
        keys = np.concatenate([u * 48 + p for u, p, _ in first])
        self.assertEqual(sorted(keys.tolist()),
                         sorted((np.repeat(np.arange(16), 3) * 48 + self.matrices['inner_fit'].indices).tolist()))
        self.assertTrue(all(np.array_equal(a[2], b[2]) for a, b in zip(first, again)))
        self.assertFalse(all(np.array_equal(a[2], b[2]) for a, b in zip(first, different)))

    def test_hard_negatives_stay_inside_the_budget_and_outside_the_history(self):
        config = {**self.config, 'hard_negatives_per_positive': 1}
        sampler = PairSampler(self.matrices['inner_fit'], config, 7)
        pool = np.tile(np.arange(40, 48, dtype=np.int32), (16, 1))
        sampler.set_hard_pool(pool)
        for users, _, negatives in sampler.epoch(1):
            self.assertEqual(negatives.shape[1], 2)
            self.assertTrue(np.all(np.asarray(self.matrices['inner_fit'][users, negatives[:, 1]]) == 0))


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.matrices = tiny_split()
        self.config = tiny_config()
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def test_within_user_rank_orders_by_score_then_item(self):
        users = np.array([0, 0, 0, 1, 1])
        scores = np.array([.1, .9, .9, .5, .4])
        self.assertEqual(within_user_rank(users, scores).tolist(), [3, 1, 2, 1, 2])

    def test_diagnose_reproduces_coverage_and_oracle_by_hand(self):
        truth = sparse.csr_matrix((np.ones(3, np.float32), ([0, 0, 1], [5, 6, 7])), shape=(2, 48))
        pools = Pools(np.array([0, 2, 4]), np.array([5, 9, 7, 8], np.int32), 'demo')
        record = diagnose(pools, truth, np.arange(2), 48)
        self.assertEqual(record['candidate_hits'], 2)
        self.assertEqual(record['truth_count'], 3)
        self.assertAlmostEqual(record['candidate_coverage'], 2 / 3)
        self.assertAlmostEqual(record['candidate_oracle20'], 2 / 3)
        self.assertEqual(record['per_user_hits'].tolist(), [1, 1])

    def test_policies_respect_the_budget_and_preserve_the_old_pool(self):
        users, items = 16, 48
        rng = np.random.default_rng(1)
        sizes = np.full(users, 6, np.int32)
        old_items = np.concatenate([np.sort(rng.choice(items, size=6, replace=False)) for _ in range(users)])
        old = Pools(np.r_[0, np.cumsum(sizes)], old_items.astype(np.int32), 'old_pool',
                    extra=rng.random(users * 6).astype(np.float32))
        new_top = np.stack([rng.permutation(items)[:20] for _ in range(users)]).astype(np.int32)
        policies = build_policies(old, new_top, self.config, lambda *a, **k: None)
        self.assertEqual(sorted(policies), ['new_top10', 'new_top20', 'preserve_old_plus5', 'rrf_top10', 'rrf_top20'])
        for budget in [10, 20]:
            pools = policies[f'rrf_top{budget}']
            self.assertTrue(np.all(pools.sizes() <= budget))
            for user in range(users):
                row = pools.row(user)
                self.assertEqual(len(set(row.tolist())), len(row))
                self.assertTrue(np.all(np.diff(row) > 0))
        preserved = policies['preserve_old_plus5']
        for user in range(users):
            self.assertTrue(set(old.row(user).tolist()) <= set(preserved.row(user).tolist()))
            self.assertTrue(set(new_top[user, :5].tolist()) <= set(preserved.row(user).tolist()))

    def test_old_pools_reject_a_changed_block_and_a_count_mismatch(self):
        parent = self.root / 'experiments/p0'
        folder = parent / 'cache/outer'
        folder.mkdir(parents=True)
        users = 16
        counts = np.full(users, 20, np.int32)
        items = np.concatenate([np.sort(np.random.default_rng(u).choice(48, size=20, replace=False))
                                for u in range(users)]).astype(np.int32)
        offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
        features = np.zeros((len(items), 13), np.float32)
        features[:, 10] = np.arange(len(items), dtype=np.float32)
        atomic_npz(folder / 'batch_00000.npz', first_user=np.int32(0), offsets=offsets, items=items,
                   features=features, source=np.ones(len(items), np.uint8))
        from multimodal_n0_data_v2 import sha as digest
        block = {'file': 'batch_00000.npz', 'first_user': 0, 'users': users,
                 'sha256': digest(folder / 'batch_00000.npz')}
        lock = {'cf_features': ['knn_score', 'ease_score', 'content_score', 'knn_normalized',
                                'ease_normalized', 'content_normalized', 'knn_reciprocal_rank100',
                                'ease_reciprocal_rank100', 'content_reciprocal_rank100',
                                'source_count100', 'fused_score', 'log_history_count', 'log_item_count']}
        save(self.root / 'lock.json', lock)
        atomic_json(folder / 'manifest.json', {'blocks': [block], 'features': lock['cf_features'] + ['extra'],
                                               'stage': 'outer', 'split': 'test'})
        config = {**self.config, 'parent_lock': 'lock.json', 'shape': [users, 48]}
        pools = old_pools(self.root, config, parent, 'outer', {'candidate_count': counts}, lambda *a, **k: None)
        self.assertEqual(pools.sizes().tolist(), counts.tolist())
        with self.assertRaises(ValueError):
            old_pools(self.root, config, parent, 'outer', {'candidate_count': counts - 1}, lambda *a, **k: None)
        atomic_npz(folder / 'batch_00000.npz', first_user=np.int32(0), offsets=offsets, items=items,
                   features=features + 1, source=np.ones(len(items), np.uint8))
        with self.assertRaises(ValueError):
            old_pools(self.root, config, parent, 'outer', {'candidate_count': counts}, lambda *a, **k: None)

    def test_content_profile_prefers_items_like_the_history_and_skips_the_history(self):
        items = 30
        bank = np.zeros((items, 3), np.float32)
        bank[:, 0] = 1.
        bank[10:20, 0], bank[10:20, 1] = 0., 1.
        bank[20:, 0], bank[20:, 2] = 0., 1.
        mask = np.ones(items, bool)
        history = sparse.csr_matrix((np.ones(2, np.float32), ([0, 0], [10, 11])), shape=(1, items))
        top = content_profiles(bank, mask, history, [0], 8, torch.device('cpu'))
        self.assertTrue(set(top[0, :6].tolist()) <= set(range(12, 20)))
        self.assertNotIn(10, top[0].tolist())
        self.assertNotIn(11, top[0].tolist())

    def test_neighbour_overlap_reports_disjoint_and_identical_spaces(self):
        items = 24
        rng = np.random.default_rng(2)
        image = l2_rows(rng.normal(size=(items, 4)), np.float32).astype(np.float32)
        banks = {'image': (image, np.ones(items, bool)), 'same': (image.copy(), np.ones(items, bool))}
        config = {**self.config, 'retrieval_study': {**self.config['retrieval_study'],
                                                     'neighbour_sample_items': items, 'neighbour_top': 3},
                  'training': {**self.config['training'], 'seed': 1}}
        matrix = sparse.csr_matrix((np.ones(6, np.float32), ([0, 0, 1, 1, 2, 2], [1, 2, 1, 2, 3, 4])),
                                   shape=(3, items))
        result = neighbour_overlap(banks, matrix, config, torch.device('cpu'), lambda *a, **k: None)
        self.assertAlmostEqual(result['jaccard']['image|same'], 1.)
        self.assertIn('co_use|image', result['jaccard'])
        self.assertGreater(result['items_without_co_use'], 0)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.out = self.root / 'experiments/run'
        (self.out / 'analysis').mkdir(parents=True)
        self.parent = self.root / 'experiments/parent'
        (self.parent / 'analysis').mkdir(parents=True)
        self.items = 12
        self.config = {**tiny_config(), 'items': self.items,
                       'images': {'cache_dir': '.cache/images'},
                       'encoder': {'model_id': 'test', 'revision': 'main', 'expected_dimension': 4,
                                   'strict_dimension': True, 'dtype': 'float32', 'batch_items': 3,
                                   'shard_items': 5, 'images_per_item': 1, 'redownload': False,
                                   'repeat_min_cosine': 0.99}}

    def write_parent_tokens(self, side=2, dimension=3):
        folder = self.parent / 'cache/visual'
        folder.mkdir(parents=True)
        tokens = np.zeros((self.items, side * side, dimension), np.float16)
        mask = np.ones((self.items, side * side), bool)
        rng = np.random.default_rng(4)
        tokens[:] = rng.normal(size=tokens.shape).astype(np.float16)
        mask[0] = False
        tokens[0] = 0
        mask[1, 2:] = False
        tokens[1, 2:] = 0
        np.save(folder / 'tokens.npy', tokens)
        np.save(folder / 'mask.npy', mask)
        atomic_json(self.parent / 'analysis/visual_manifest.json', {
            'items': self.items, 'shape': list(tokens.shape), 'dtype': 'float16',
            'files': [file_record(folder / name, self.parent) for name in ['tokens.npy', 'mask.npy']]})
        return tokens, mask

    def test_qwen_mean_is_the_masked_token_mean_and_missing_items_stay_zero(self):
        tokens, mask = self.write_parent_tokens()
        folder = qwen_mean_bank(self.root, self.out, self.config, self.parent, lambda *a, **k: None)
        bank = np.load(folder / 'features.npy')
        present = np.load(folder / 'mask.npy')
        self.assertFalse(present[0])
        self.assertTrue(np.all(bank[0] == 0))
        expected = tokens[1, :2].astype(np.float32).mean(0)
        expected = expected / np.linalg.norm(expected)
        self.assertTrue(np.allclose(bank[1].astype(np.float32), expected.astype(np.float16).astype(np.float32),
                                    atol=1e-3))
        self.assertAlmostEqual(float(np.linalg.norm(bank[5].astype(np.float32))), 1., places=2)
        qwen_mean_bank(self.root, self.out, self.config, self.parent, lambda *a, **k: None)

    def build_images(self, missing=(3,)):
        cache = self.root / '.cache/images'
        cache.mkdir(parents=True)
        rows = []
        for item in range(self.items):
            if item in missing:
                rows.append({'item_id': item, 'status': 'no_images'})
                continue
            path = cache / f'{item:04d}.image'
            path.write_bytes(bytes([item % 251]) * (64 + item))
            rows.append({'item_id': item, 'status': 'ready',
                         'cache_path': f'.cache/images/{item:04d}.image',
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        atomic_json(self.parent / 'analysis/image_downloads.json',
                    {'items': rows, 'ready': self.items - len(missing), 'frozen': True})
        return rows

    def encoder_factory(self, calls=None, jitter=0., scramble=False):
        test = self

        class Fake:
            dimension = 4

            def __init__(self, config, log, device='cpu'):
                self.readout = 'pooler_output'
                self.last_inputs = None
                self.info = {'model_id': config['encoder']['model_id'], 'dimension': 4,
                             'revision': config['encoder']['revision'],
                             'weights': {'resolved_revision': 'cafe1234'}}

            def encode(self, paths):
                if calls is not None:
                    calls.append([Path(p).name for p in paths])
                test.assertLessEqual(len(paths), 3)
                self.last_inputs = {'pixel_values': [len(paths), 3, 8, 8]}
                values = []
                for path in paths:
                    seed = int(Path(path).stem) if Path(path).stem.isdigit() else 0
                    value = np.random.default_rng(seed).normal(size=4)
                    if scramble and len(paths) == 1:
                        value = np.random.default_rng(seed + 10 ** 6).normal(size=4)
                    elif jitter:
                        # batch shape changes the reduction order of a reduced precision tower
                        value = value + jitter * len(paths) * np.random.default_rng(seed + 1).normal(size=4)
                    values.append(value)
                return np.asarray(values, np.float32)
        return Fake

    def test_repeat_check_tolerates_batch_precision_but_rejects_a_different_vector(self):
        self.build_images()
        gate = ScheduleGate({'enabled': False})
        folder = siglip_bank(self.root, self.out, self.config, self.parent, gate, lambda *a, **k: None,
                             encoder_factory=self.encoder_factory(jitter=.002))
        probe = read(self.out / 'analysis/siglip_probe.json')
        self.assertEqual(probe['status'], 'PASSED')
        self.assertGreater(probe['repeat']['cosine'], self.config['encoder']['repeat_min_cosine'])
        self.assertGreater(probe['repeat']['max_absolute_difference'], 0.)
        self.assertEqual(probe['repeat']['batched_inputs'], {'pixel_values': [3, 3, 8, 8]})
        self.assertEqual(probe['repeat']['single_inputs'], {'pixel_values': [1, 3, 8, 8]})
        self.assertTrue((folder / 'features.npy').exists())
        shutil.rmtree(folder)
        with self.assertRaises(ValueError) as caught:
            siglip_bank(self.root, self.out, self.config, self.parent, gate, lambda *a, **k: None,
                        encoder_factory=self.encoder_factory(scramble=True))
        self.assertIn('Repeat extraction differs', str(caught.exception))
        self.assertEqual(read(self.out / 'analysis/siglip_probe.json')['status'], 'CHECKING')

    def test_siglip_shards_resume_and_missing_images_keep_a_zero_vector(self):
        self.build_images()
        gate = ScheduleGate({'enabled': False})
        calls = []
        folder = siglip_bank(self.root, self.out, self.config, self.parent, gate, lambda *a, **k: None,
                             encoder_factory=self.encoder_factory(calls))
        bank = np.load(folder / 'features.npy')
        mask = np.load(folder / 'mask.npy')
        self.assertEqual(bank.shape, (self.items, 4))
        self.assertFalse(mask[3])
        self.assertTrue(np.all(bank[3] == 0))
        self.assertTrue(np.allclose(np.linalg.norm(bank[mask].astype(np.float32), axis=1), 1., atol=1e-3))
        self.assertEqual(read(folder / 'source.json')['missing_ids'], [3])
        encoded = sum(len(row) for row in calls)
        again = []
        siglip_bank(self.root, self.out, self.config, self.parent, gate, lambda *a, **k: None,
                    encoder_factory=self.encoder_factory(again))
        self.assertEqual(again, [])  # completed cache is reused, nothing re-encoded
        shutil.rmtree(self.out / 'cache/siglip')
        partial = []
        with patch('lecture_r1_features.atomic_npz', side_effect=RuntimeError('stop')):
            with self.assertRaises(RuntimeError):
                siglip_bank(self.root, self.out, self.config, self.parent, gate, lambda *a, **k: None,
                            encoder_factory=self.encoder_factory(partial))
        resumed = []
        folder = siglip_bank(self.root, self.out, self.config, self.parent, gate, lambda *a, **k: None,
                             encoder_factory=self.encoder_factory(resumed))
        self.assertTrue(np.array_equal(np.load(folder / 'features.npy'), bank))
        self.assertGreater(encoded, 0)
        self.assertEqual(read(self.out / 'analysis/siglip_environment.json')['weights'],
                         {'resolved_revision': 'cafe1234'})

    def test_a_changed_encoder_revision_refuses_to_continue_the_same_run(self):
        self.build_images()
        gate = ScheduleGate({'enabled': False})
        with patch('lecture_r1_features.atomic_npz', side_effect=RuntimeError('stop')):
            with self.assertRaises(RuntimeError):
                siglip_bank(self.root, self.out, self.config, self.parent, gate, lambda *a, **k: None,
                            encoder_factory=self.encoder_factory())
        moved = copy.deepcopy(self.config)
        moved['encoder']['revision'] = 'other'
        with self.assertRaises(ValueError):
            siglip_bank(self.root, self.out, moved, self.parent, gate, lambda *a, **k: None,
                        encoder_factory=self.encoder_factory())

    def test_a_changed_image_file_stops_the_extraction(self):
        rows = self.build_images()
        gate = ScheduleGate({'enabled': False})
        siglip_bank(self.root, self.out, self.config, self.parent, gate, lambda *a, **k: None,
                    encoder_factory=self.encoder_factory())
        (self.root / rows[0]['cache_path']).write_bytes(b'different bytes')
        shutil.rmtree(self.out / 'cache/siglip')
        with self.assertRaises(ValueError):
            siglip_bank(self.root, self.out, self.config, self.parent, gate, lambda *a, **k: None,
                        encoder_factory=self.encoder_factory())


class TrainTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.config = tiny_config()
        self.matrices = tiny_split()
        self.features = tiny_features(self.config['items'])
        self.inputs = {'matrices': self.matrices, 'users': 16, 'items': self.config['items'],
                       'train_users': np.arange(12), 'dev_users': np.arange(12, 16)}
        self.gate = ScheduleGate({'enabled': False})

    def run_arm(self, name, arm='R3', after_epoch=None):
        out = self.root / 'experiments' / name
        (out / 'analysis').mkdir(parents=True, exist_ok=True)
        return out, train_arm(self.root, out, self.inputs, self.config, self.features, arm, self.gate,
                              lambda *a, **k: None, device=torch.device('cpu'), after_epoch=after_epoch)

    def test_an_arm_trains_selects_an_epoch_and_recomputes_its_own_metrics(self):
        out, result = self.run_arm('clean')
        self.assertIn(result['selected_epoch'], [1, 2, 3])
        self.assertTrue(result['reloaded_checkpoint_sample_identical'])
        self.assertEqual(result['metrics']['users'], 16)
        self.assertEqual(result['metrics']['official_denominator'],
                         int(np.minimum(20, np.diff(self.matrices['outer_val'].indptr)).sum()))
        log = read(out / 'analysis/R3/training_log.json')
        development = [row['epoch'] for row in log if row['phase'] == 'development']
        self.assertEqual(development, sorted(set(development)))
        self.assertEqual([row['epoch'] for row in log if row['phase'] == 'outer_fit_refit'],
                         list(range(1, result['selected_epoch'] + 1)))
        config = {**self.config, 'arms': ['R3']}
        checks = runner.verify_predictions(out, config, self.inputs)
        self.assertEqual(checks['R3/outer.npz']['hits'], result['metrics']['hits'])

    def test_a_kill_between_epochs_resumes_to_the_same_result(self):
        _, clean = self.run_arm('reference')
        stopped = {'count': 0}

        def interrupt(phase, epoch):
            stopped['count'] += 1
            if stopped['count'] == 2:
                raise KeyboardInterrupt('container stopped the worker')
        with self.assertRaises(KeyboardInterrupt):
            self.run_arm('resumed', after_epoch=interrupt)
        out, resumed = self.run_arm('resumed')
        self.assertEqual(resumed['selected_epoch'], clean['selected_epoch'])
        self.assertEqual(resumed['metrics']['hits'], clean['metrics']['hits'])
        self.assertAlmostEqual(resumed['metrics']['official_recall20'], clean['metrics']['official_recall20'])
        first = np.load(self.root / 'experiments/reference/analysis/R3/outer.npz')
        second = np.load(out / 'analysis/R3/outer.npz')
        self.assertTrue(np.array_equal(first['top20'], second['top20']))
        self.assertTrue(np.allclose(first['scores'], second['scores'], atol=1e-5))
        log = read(out / 'analysis/R3/training_log.json')
        development = [row['epoch'] for row in log if row['phase'] == 'development']
        self.assertEqual(development, sorted(set(development)))

    def test_a_finished_arm_is_reused_instead_of_retrained(self):
        out, result = self.run_arm('reuse')
        with patch('lecture_r1_train.run_epoch', side_effect=AssertionError('must not retrain')):
            again = train_arm(self.root, out, self.inputs, self.config, self.features, 'R3', self.gate,
                              lambda *a, **k: None, device=torch.device('cpu'))
        self.assertEqual(again['metrics']['hits'], result['metrics']['hits'])

    def test_changed_frozen_features_refuse_to_resume(self):
        stopped = {'count': 0}

        def interrupt(phase, epoch):
            stopped['count'] += 1
            if stopped['count'] == 1:
                raise KeyboardInterrupt('stop')
        with self.assertRaises(KeyboardInterrupt):
            self.run_arm('tainted', after_epoch=interrupt)
        self.features['signature'] = {'text': 'changed', 'image_arm': 'test'}
        with self.assertRaises(ValueError):
            self.run_arm('tainted')

    def test_image_arms_differ_from_the_identifier_only_arm(self):
        _, zero = self.run_arm('id_only', arm='R0')
        _, image = self.run_arm('with_image', arm='R2')
        self.assertNotEqual(zero['metrics']['official_recall20'], image['metrics']['official_recall20'])
        first = np.load(self.root / 'experiments/id_only/analysis/R0/outer.npz')
        second = np.load(self.root / 'experiments/with_image/analysis/R2/outer.npz')
        self.assertFalse(np.array_equal(first['top20'], second['top20']))

    def test_full_catalogue_evaluation_keeps_every_truth_in_the_denominator(self):
        seed_all(7)
        model = BprArm(16, *self.features['text'], *self.features['image'],
                       self.config['training'], 'R1').eval()
        arrays, metric = full_catalogue_metrics(model, self.matrices['outer_fit'], self.matrices['outer_val'],
                                                np.arange(16), self.config, torch.device('cpu'))
        self.assertEqual(metric['official_denominator'],
                         int(np.minimum(20, np.diff(self.matrices['outer_val'].indptr)).sum()))
        self.assertEqual(arrays['candidate_count'].tolist(),
                         (48 - np.diff(self.matrices['outer_fit'].indptr)).tolist())
        top, _, _ = retrieve(model, self.matrices['outer_fit'], np.arange(16), 25, self.config,
                             torch.device('cpu'))
        self.assertEqual(top.shape, (16, 25))
        for user in range(16):
            history = self.matrices['outer_fit'].indices[self.matrices['outer_fit'].indptr[user]:
                                                         self.matrices['outer_fit'].indptr[user + 1]]
            self.assertFalse(set(top[user].tolist()) & set(history.tolist()))


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.out = self.root / 'experiments/study'
        (self.out / 'analysis').mkdir(parents=True)
        self.config = tiny_config()
        self.config['parent_lock'] = 'lock.json'
        save(self.root / 'lock.json', {'cf_features': [
            'knn_score', 'ease_score', 'content_score', 'knn_normalized', 'ease_normalized',
            'content_normalized', 'knn_reciprocal_rank100', 'ease_reciprocal_rank100',
            'content_reciprocal_rank100', 'source_count100', 'fused_score', 'log_history_count',
            'log_item_count']})
        self.matrices = tiny_split()
        self.features = tiny_features(48)
        self.inputs = {'matrices': self.matrices, 'users': 16, 'items': 48,
                       'train_users': np.arange(12), 'dev_users': np.arange(12, 16)}
        self.parent = self.root / 'experiments/prepared'
        folder = self.parent / 'cache/outer'
        folder.mkdir(parents=True)
        rng = np.random.default_rng(9)
        counts = np.full(16, 20, np.int32)
        items = np.concatenate([np.sort(rng.choice(48, size=20, replace=False)) for _ in range(16)])
        features = np.zeros((len(items), 13), np.float32)
        features[:, 10] = rng.random(len(items)).astype(np.float32)
        atomic_npz(folder / 'batch_00000.npz', first_user=np.int32(0),
                   offsets=np.r_[0, np.cumsum(counts)].astype(np.int32), items=items.astype(np.int32),
                   features=features, source=np.ones(len(items), np.uint8))
        from multimodal_n0_data_v2 import sha as digest
        atomic_json(folder / 'manifest.json', {'features': read(self.root / 'lock.json')['cf_features'],
                                               'stage': 'outer', 'split': 'test',
                                               'blocks': [{'file': 'batch_00000.npz', 'first_user': 0,
                                                           'users': 16,
                                                           'sha256': digest(folder / 'batch_00000.npz')}]})
        self.reference = {'candidate_count': counts}

    def test_the_candidate_study_writes_a_serializable_report_for_every_arm(self):
        from lecture_r1_retrieval import study
        seed_all(7)
        models = {arm: BprArm(16, *self.features['text'], *self.features['image'],
                              self.config['training'], arm).eval() for arm in ['R0', 'R3']}
        config = {**self.config, 'arms': ['R0', 'R3']}
        report = study(self.root, self.out, self.inputs, config, self.features, models, self.parent,
                       self.reference, ScheduleGate({'enabled': False}), lambda *a, **k: None,
                       torch.device('cpu'))
        stored = read(self.out / 'analysis/retrieval/retrieval_study.json')
        self.assertEqual(stored['baseline']['policy'], 'old_pool')
        self.assertAlmostEqual(stored['baseline']['mean_candidates'], 20.)
        for arm in ['R0', 'R3']:
            policies = stored['policies'][arm]['policies']
            self.assertEqual(sorted(policies), ['new_top10', 'new_top20', 'preserve_old_plus5',
                                                'rrf_top10', 'rrf_top20'])
            preserved = policies['preserve_old_plus5']
            self.assertEqual(preserved['truths_lost'], 0)
            self.assertGreaterEqual(preserved['mean_candidates'], 20.)
            self.assertLessEqual(policies['new_top20']['mean_candidates'], 20.)
        self.assertIn('image_top10', stored['content_only'])
        self.assertIn('jaccard', stored['neighbour_overlap'])
        retrieved = np.load(self.out / 'analysis/retrieval/retrieved_R3.npz')
        self.assertEqual(retrieved['top'].shape[1], min(20, int(retrieved['returned_top'])))
        hits = np.load(self.out / 'analysis/retrieval/policy_hits_R3.npz')
        self.assertIn('preserve_old_plus5_hits', hits)
        self.assertTrue(np.all(hits['preserve_old_plus5_hits'] >= hits['old_pool_hits']))
        self.assertEqual(hits['old_pool_sizes'].tolist(), [20] * 16)
        again = study(self.root, self.out, self.inputs, config, self.features, models, self.parent,
                      self.reference, ScheduleGate({'enabled': False}), lambda *a, **k: None,
                      torch.device('cpu'))
        self.assertEqual(again['baseline'], report['baseline'])


class SupervisorTests(unittest.TestCase):
    def worker(self, folder):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        (root / folder).mkdir(parents=True)
        return root, root / folder

    def test_a_failing_worker_is_restarted_until_the_budget_is_spent(self):
        import launch_lecture_r1 as launcher
        root, folder = self.worker('reports/lecture_r1_launcher')
        run = 'lecture_r1_test_run'
        calls = []

        def command(run_id, resume, config, extra):
            calls.append(resume)
            return [sys.executable, '-c', 'raise SystemExit(2)']
        with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'FOLDER', folder), \
             patch.object(launcher, 'worker_command', side_effect=command):
            code = launcher.supervise(run, False, {'max_restarts': 2, 'restart_delay_seconds': 0,
                                                   'restart_delay_growth': 1.}, None, [])
        self.assertEqual(code, 2)
        state = read(folder / f'supervisor_{run}.json')
        self.assertEqual(state['status'], 'GAVE_UP')
        self.assertEqual(len(state['attempts']), 3)
        self.assertEqual(state['restarts'], 2)
        self.assertEqual(calls, [False, False, False])  # the run folder never appeared, so no --resume

    def test_a_successful_worker_stops_the_loop_and_an_existing_run_resumes(self):
        import launch_lecture_r1 as launcher
        root, folder = self.worker('reports/lecture_r1_launcher')
        run = 'lecture_r1_test_run'
        (root / 'experiments' / run).mkdir(parents=True)
        attempts = {'count': 0}
        resumes = []

        def command(run_id, resume, config, extra):
            resumes.append(resume)
            attempts['count'] += 1
            code = 0 if attempts['count'] > 1 else 3
            return [sys.executable, '-c', f'raise SystemExit({code})']
        with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'FOLDER', folder), \
             patch.object(launcher, 'worker_command', side_effect=command):
            code = launcher.supervise(run, False, {'max_restarts': 3, 'restart_delay_seconds': 0}, None, [])
        self.assertEqual(code, 0)
        self.assertEqual(resumes, [False, True])
        self.assertEqual(read(folder / f'supervisor_{run}.json')['status'], 'PASSED')

    def test_the_stop_file_ends_supervision_without_another_restart(self):
        import launch_lecture_r1 as launcher
        root, folder = self.worker('reports/lecture_r1_launcher')
        run = 'lecture_r1_test_run'
        stop = folder / f'{run}.stop'

        def command(run_id, resume, config, extra):
            stop.write_text('stop', encoding='utf-8')
            return [sys.executable, '-c', 'raise SystemExit(3)']
        with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'FOLDER', folder), \
             patch.object(launcher, 'worker_command', side_effect=command):
            code = launcher.supervise(run, False, {'max_restarts': 5, 'restart_delay_seconds': 0}, None, [])
        self.assertEqual(code, 3)
        state = read(folder / f'supervisor_{run}.json')
        self.assertEqual(state['status'], 'STOPPED_BY_FILE')
        self.assertEqual(len(state['attempts']), 1)


class RunStageTests(unittest.TestCase):
    def test_stages_run_in_order_and_every_arm_is_trained(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        out = root / 'experiments/lecture_r1_test'
        (out / 'analysis').mkdir(parents=True)
        config = tiny_config()
        config.update(image_run='image', prepared_run='prepared', diagnostics_run='diagnostics',
                      parent_lock='lock.json')
        save(root / 'lock.json', {'reference': {'baselines': {'lambdarank': {'hits': 10, 'official_recall20': .1}}}})
        inputs = {'matrices': tiny_split(), 'users': 16, 'items': 48,
                  'train_users': np.arange(12), 'dev_users': np.arange(12, 16)}
        features = tiny_features(48)
        order = []

        def train(root_, out_, inputs_, config_, features_, arm, gate, log, device=None):
            order.append(arm)
            return {'arm': arm, 'metrics': {'hits': 1, 'official_recall20': .01}}
        with patch('run_lecture_r1.check_parents', return_value=(root / 'a', root / 'b', root / 'c')), \
             patch('run_lecture_r1.load_inputs', return_value=inputs), \
             patch('run_lecture_r1.features_for', return_value=features), \
             patch('run_lecture_r1.train_arm', side_effect=train), \
             patch('run_lecture_r1.load_arm_model', return_value=None), \
             patch('run_lecture_r1.base.load_arrays', return_value={'candidate_count': np.zeros(16, np.int32)}), \
             patch('run_lecture_r1.study', return_value={'baseline': {'policy': 'old_pool'},
                                                         'content_only': {}}), \
             patch('run_lecture_r1.verify_predictions', return_value={}), \
             patch('run_lecture_r1.comparison', return_value={'ok': True}):
            result = run_stages_wrapper(root, out, config, order)
        self.assertEqual(order, ['R0', 'R1', 'R2', 'R3'])
        self.assertEqual(result['comparison'], {'ok': True})


def run_stages_wrapper(root, out, config, order):
    state = {}
    gate = ScheduleGate({'enabled': False})
    with patch.object(runner, 'ROOT', root):
        return runner.run_stages(root, out, config, state, lambda *a, **k: None, gate,
                                 device=torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
