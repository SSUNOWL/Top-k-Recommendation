"""Small synthetic checks for stage E: pool policies, feature contracts, sampling, training, resume.

No lab data and no GPU. The CF arithmetic is checked against an independent reimplementation of
the frozen formula, and the frozen-pool gate is checked by feeding the streamer stored blocks it
must agree with.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse

from multimodal_n0_data_v2 import read, save
from multimodal_images_common import atomic_json, atomic_npz, marker
from lab_schedule import ScheduleGate
from lecture_r1_model import BprArm, seed_all
from lecture_r1_retrieval import Pools
import lecture_e_features as featuremod
import lecture_e_pools as poolmod
import lecture_e_train as trainmod
import run_lecture_e as runner
from lecture_e_features import (BASELINE_WIDTH, ContentSimilarity, NEAR_TIE_POLICY, NEW_NAMES, cf_block,
                                check_cf_rows, feature_names, new_block, sample_rows)
from lecture_e_pools import NEW_SOURCE, OLD_SOURCE, policy_pools
from test_lecture_r1 import tiny_features, tiny_split

USERS, ITEMS = 16, 48


def old_pool_fixture(users=USERS, items=ITEMS, size=20, seed=9):
    rng = np.random.default_rng(seed)
    counts = np.full(users, size, np.int32)
    chunks = [np.sort(rng.choice(items, size=size, replace=False)) for _ in range(users)]
    return Pools(np.r_[0, np.cumsum(counts)].astype(np.int64),
                 np.concatenate(chunks).astype(np.int32), 'old_pool',
                 extra=rng.random(users * size).astype(np.float32))


def policy_config(**overrides):
    config = {'items': ITEMS, 'shape': [USERS, ITEMS],
              'policies': {'arms': ['old', 'preserve200', 'rrf1000'], 'frozen_policy': 'old',
                           'definitions': {'old': {'kind': 'old'},
                                           'preserve200': {'kind': 'preserve', 'added': 5},
                                           'rrf1000': {'kind': 'rrf', 'budget': 25}},
                           'retrieved_width': 25, 'fusion_k': 60, 'user_block': 8,
                           'score_row_chunk': 1000},
              'samples': {'negatives_per_user': 6, 'seed': 11},
              'feature_comparison': {'rtol': 1e-4, 'atol': 1e-5},
              'evaluation': {'user_block': 8, 'top_k': 20},
              'threads': 1,
              'split': 'test'}
    config.update(overrides)
    return config


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.config = policy_config()
        self.old = old_pool_fixture()
        rng = np.random.default_rng(4)
        self.retrieved = np.stack([rng.permutation(ITEMS)[:25] for _ in range(USERS)]).astype(np.int32)

    def test_old_policy_returns_the_frozen_pool_unchanged(self):
        offsets, items = policy_pools(self.old, self.retrieved, {'kind': 'old'}, self.config)
        self.assertTrue(np.array_equal(offsets, self.old.offsets))
        self.assertTrue(np.array_equal(items, self.old.items))

    def test_preserve_keeps_every_old_candidate_and_adds_the_top_of_the_retriever(self):
        offsets, items = policy_pools(self.old, self.retrieved, {'kind': 'preserve', 'added': 5}, self.config)
        pools = Pools(offsets, items, 'preserve')
        for user in range(USERS):
            row = pools.row(user)
            self.assertTrue(set(self.old.row(user).tolist()) <= set(row.tolist()))
            self.assertTrue(set(self.retrieved[user, :5].tolist()) <= set(row.tolist()))
            self.assertTrue(np.all(np.diff(row) > 0))
            self.assertEqual(len(set(row.tolist())), len(row))

    def test_rrf_respects_the_budget_and_prefers_candidates_both_sources_rank_high(self):
        budget = 25
        offsets, items = policy_pools(self.old, self.retrieved, {'kind': 'rrf', 'budget': budget}, self.config)
        pools = Pools(offsets, items, 'rrf')
        self.assertTrue(np.all(pools.sizes() <= budget))
        shared = set(self.old.row(0).tolist()) & set(self.retrieved[0].tolist())
        for item in shared:
            self.assertIn(item, pools.row(0).tolist())


class FeatureAlgebraTests(unittest.TestCase):
    def test_cf_block_matches_an_independent_reimplementation_of_the_frozen_formula(self):
        rng = np.random.default_rng(1)
        users, items = 4, 30
        x = sparse.csr_matrix((np.ones(8, np.float32), (np.repeat(np.arange(users), 2),
                                                        rng.choice(items, 8, replace=False))),
                              shape=(users, items))
        x.sort_indices()
        ks, es, cs = (rng.random((users, items)).astype(np.float32) for _ in range(3))
        lists = {f'{name}100': np.stack([rng.permutation(items)[:10] for _ in range(users)])
                 for name in ['knn', 'ease', 'content']}
        frequency = np.asarray(x.sum(0)).ravel()
        pools = [np.sort(rng.choice(items, 12, replace=False)).astype(np.int32) for _ in range(users)]
        produced = cf_block(x, 0, users, ks, es, cs, lists, frequency, pools)
        from fast_benchmark_ranking import raw_scores
        fused = raw_scores(ks, es, cs)
        for user, pool in enumerate(pools):
            for position, item in enumerate(pool):
                row = produced[user][position]
                for column, matrix in enumerate([ks, es, cs]):
                    self.assertAlmostEqual(row[column], matrix[user, item], places=6)
                    self.assertAlmostEqual(row[3 + column], matrix[user, item] / max(float(matrix[user].max()), 1e-12),
                                           places=5)
                for column, name in enumerate(['knn100', 'ease100', 'content100']):
                    where = np.flatnonzero(lists[name][user] == item)
                    expected = 1 / (where[0] + 1) if len(where) else 0.
                    self.assertAlmostEqual(row[6 + column], expected, places=6)
                self.assertEqual(row[9], float((row[6:9] > 0).sum()))
                self.assertAlmostEqual(row[10], fused[user, item], places=5)
                self.assertAlmostEqual(row[11], np.log1p(x.indptr[user + 1] - x.indptr[user]), places=6)
                self.assertAlmostEqual(row[12], np.log1p(frequency[item]), places=6)

    def test_content_similarity_uses_only_history_items_that_have_the_feature(self):
        bank = np.zeros((10, 2), np.float32)
        bank[:, 0] = 1.
        bank[5:, 0], bank[5:, 1] = 0., 1.
        mask = np.ones(10, bool)
        mask[0] = False
        matrix = sparse.csr_matrix((np.ones(3, np.float32), ([0, 0, 0], [0, 1, 6])), shape=(1, 10))
        similarity = ContentSimilarity(bank, mask, matrix)
        produced = similarity.transform(0, np.array([2, 7]))
        # history items with the feature are 1 (axis 0) and 6 (axis 1); item 0 is masked out
        self.assertAlmostEqual(produced[0, 0], .5, places=6)
        self.assertAlmostEqual(produced[0, 1], 1., places=6)
        self.assertAlmostEqual(produced[1, 0], .5, places=6)
        empty = ContentSimilarity(bank, np.zeros(10, bool), matrix).transform(0, np.array([2]))
        self.assertTrue(np.all(empty == 0))

    def test_new_features_describe_provenance_without_reading_a_label(self):
        pool = np.array([3, 7, 9], np.int32)
        score = np.array([2., -1., .5], np.float32)
        rank = np.array([1, 0, 4], np.int32)
        source = np.array([OLD_SOURCE | NEW_SOURCE, OLD_SOURCE, NEW_SOURCE], np.uint8)
        bank = np.eye(12, dtype=np.float32)[:, :4]
        image = ContentSimilarity(bank, np.ones(12, bool), sparse.csr_matrix(
            (np.ones(1, np.float32), ([0], [1])), shape=(1, 12)))
        rows = new_block(pool, score, rank, source, image, image, 0, 1000)
        self.assertEqual(rows.shape, (3, len(NEW_NAMES)))
        self.assertAlmostEqual(rows[0, 0], 2.)
        self.assertAlmostEqual(rows[0, 1], 1.)
        self.assertAlmostEqual(rows[0, 2], 1.)
        self.assertEqual(rows[1, 2], 0.)
        self.assertAlmostEqual(rows[2, 2], .25)
        self.assertEqual(rows[:, 4].tolist(), [1., 1., 0.])
        self.assertEqual(rows[:, 5].tolist(), [1., 0., 1.])

    def test_feature_names_extend_the_42_in_place(self):
        names = feature_names()
        self.assertEqual(len(names), 54)
        self.assertEqual(names[BASELINE_WIDTH:], NEW_NAMES)
        from multimodal_42_data import feature_names as names42
        self.assertEqual(names[:BASELINE_WIDTH], names42())

    def test_sampling_keeps_every_positive_and_weights_the_subsample(self):
        pool = np.arange(100, dtype=np.int32)
        labels = np.zeros(100, bool)
        labels[[3, 40]] = True
        index, weights, negatives, taken = sample_rows(pool, labels, np.random.default_rng(0), 6)
        self.assertEqual(negatives, 98)
        self.assertEqual(taken, 6)
        self.assertEqual(len(index), 8)
        self.assertTrue(set([3, 40]) <= set(index.tolist()))
        self.assertTrue(np.all(np.diff(index) > 0))
        self.assertEqual(sorted(set(weights[labels[index]].tolist())), [1.])
        self.assertAlmostEqual(float(weights[~labels[index]][0]), 98 / 6, places=5)
        small = np.zeros(4, bool)
        small[0] = True
        index, weights, negatives, taken = sample_rows(np.arange(4, dtype=np.int32), small,
                                                       np.random.default_rng(0), 6)
        self.assertEqual(len(index), 4)
        self.assertTrue(np.all(weights == 1))


class StreamerTests(unittest.TestCase):
    """The streamer is exercised against a stored block it must reproduce exactly."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.out = self.root / 'experiments/run'
        (self.out / 'analysis').mkdir(parents=True)
        self.config = policy_config()
        self.matrices = tiny_split(USERS, ITEMS)
        self.inputs = {'matrices': self.matrices, 'users': USERS, 'items': ITEMS,
                       'df': None, 'rows': {'inner_fit': None, 'outer_fit': None}}
        self.banks = {'image': tiny_features(ITEMS)['image'], 'text': tiny_features(ITEMS)['text']}
        save(self.root / 'configs/fixed_validation_v1.json',
             read(Path(__file__).resolve().parents[1] / 'configs/fixed_validation_v1.json'))

    def pool_folder(self, policy='old'):
        folder = self.out / 'pools/inner' / policy
        folder.mkdir(parents=True)
        pools = old_pool_fixture(USERS, ITEMS, 20)
        blocks = []
        block = self.config['policies']['user_block']
        for lo in range(0, USERS, block):
            hi = min(USERS, lo + block)
            offsets = (pools.offsets[lo:hi + 1] - pools.offsets[lo]).astype(np.int32)
            items = pools.items[pools.offsets[lo]:pools.offsets[hi]]
            path = folder / f'pool_{lo:05d}.npz'
            atomic_npz(path, first_user=np.int32(lo), offsets=offsets, items=items,
                       retriever_score=np.linspace(1, 0, len(items), dtype=np.float32),
                       retriever_rank=np.zeros(len(items), np.int32),
                       source=np.full(len(items), OLD_SOURCE, np.uint8))
            from multimodal_n0_data_v2 import sha
            blocks.append({'file': path.name, 'first_user': lo, 'users': hi - lo,
                           'rows': int(offsets[-1]), 'sha256': sha(path)})
        atomic_json(folder / 'manifest.json', {'blocks': blocks, 'policy': policy, 'stage': 'inner',
                                               'users': USERS})
        marker(folder)
        return folder, pools

    def test_a_pool_block_whose_hash_changed_is_refused(self):
        folder, pools = self.pool_folder()
        record = read(folder / 'manifest.json')['blocks'][0]
        path = folder / record['file']
        with np.load(path, allow_pickle=False) as data:
            values = {key: data[key] for key in data.files}
        values['items'] = values['items'] + 1
        atomic_npz(path, **values)
        stream = featuremod.Streamer.__new__(featuremod.Streamer)
        stream.pool_folder = folder
        stream.lookup = {record['first_user']: record}
        stream.block_users = self.config['policies']['user_block']
        stream.cache = {}
        with self.assertRaises(ValueError):
            stream.pool_of(0)


class FrozenBlockTests(unittest.TestCase):
    """Reads the project's real frozen blocks when present: the two experiments store different keys."""

    def setUp(self):
        self.root = Path(__file__).resolve().parents[1]
        needed = [self.root / 'experiments/review_relation_v1/seed42/training/batch_00000.npz',
                  self.root / 'experiments/rating_reranker_v1_compact/seed42/training/batch_00000.npz']
        if not all(path.is_file() for path in needed):
            self.skipTest('frozen training blocks are not available here')

    def test_the_frozen_block_provides_offsets_items_and_features_together(self):
        stored, order = featuremod.frozen_feature_block(self.root, 'inner', 'batch_00000.npz')
        for key in ['offsets', 'items', 'labels', 'weights', 'features', 'first_user']:
            self.assertIn(key, stored, key)
        self.assertEqual(order[:BASELINE_WIDTH], featuremod.names42())
        self.assertEqual(stored['features'].shape[1], BASELINE_WIDTH)
        self.assertEqual(len(stored['features']), int(stored['offsets'][-1]))
        self.assertEqual(len(stored['items']), int(stored['offsets'][-1]))
        self.assertEqual(int(stored['first_user']), 0)
        self.assertTrue(np.all(np.diff(stored['offsets']) > 0))
        for local in range(len(stored['offsets']) - 1):
            piece = slice(stored['offsets'][local], stored['offsets'][local + 1])
            ids = stored['items'][piece]
            self.assertTrue(np.all(np.diff(ids) > 0), 'stored items are not sorted per user')
        self.assertEqual(stored['labels'].dtype, np.bool_)
        self.assertTrue(np.all(stored['weights'][stored['labels']] == 1))

    def test_the_outer_stage_has_no_stored_feature_block(self):
        with self.assertRaises(ValueError):
            featuremod.frozen_feature_block(self.root, 'outer', 'batch_00000.npz')


class TieValidationTests(unittest.TestCase):
    """The recorded EASE tie at user 1053 must pass the gate; a near tie must not."""

    def setUp(self):
        self.fixtures = Path(__file__).parent / 'fixtures'
        if not (self.fixtures / 'multimodal_cf_tie_1053.npz').is_file():
            self.skipTest('tie fixtures are not available here')
        self.config = policy_config()

    def load(self, name):
        with np.load(self.fixtures / name, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def drive(self, case):
        """Run the real check_frozen wiring against one recorded case."""
        stream = featuremod.Streamer.__new__(featuremod.Streamer)
        stream.root = Path(__file__).resolve().parents[1]
        stream.stage = 'inner'
        stream.config = self.config
        stream.cf_difference = 0.
        stream.compared_rows = 0
        stream.tie_audit = []
        stream.policy = 'old'
        stream.evidence = None
        stream.rank_settings = {'ease_rank_ulp_allowance': 64, 'maximum_swap_fraction': 0.001,
                                'minimum_allowed_swaps': 32}
        user = int(case['user'])
        stream.rank_contexts = {user: {'items': case['ranked'], 'scores': case['scores']}}
        width = featuremod.BASELINE_WIDTH
        stored_features = np.zeros((len(case['items']), width), np.float32)
        stored_features[:, :13] = case['old']
        mine = np.zeros((len(case['items']), len(feature_names())), np.float32)
        mine[:, :13] = case['new']
        stored = {'first_user': np.int32(user), 'offsets': np.array([0, len(case['items'])], np.int32),
                  'items': case['items'].astype(np.int32), 'features': stored_features}
        with patch.object(featuremod, 'frozen_feature_block',
                          return_value=(stored, feature_names()[:width])):
            stream.check_frozen(user, user + 1, 'batch_01024.npz', [case['items'].astype(np.int32)],
                                [mine], [np.arange(len(case['items']))])
        return stream

    def test_the_recorded_exact_tie_is_accepted_and_audited(self):
        case = self.load('multimodal_cf_tie_1053.npz')
        self.assertNotEqual(float(case['old'][0, 7]), float(case['new'][0, 7]),
                            'fixture should carry an EASE rank difference')
        stream = self.drive(case)
        self.assertEqual(len(stream.tie_audit), 1)
        record = stream.tie_audit[0]
        self.assertEqual(record['user_id'], int(case['user']))
        self.assertEqual({record['old_rank'], record['new_rank']}, {16, 17})
        self.assertAlmostEqual(stream.cf_difference, 1 / 16 - 1 / 17, places=7)
        self.assertEqual(stream.compared_rows, len(case['items']))

    def test_the_recorded_near_tie_is_accepted_as_a_last_bit_artefact(self):
        """User 2022 differs by 0.7 float32 epsilons: a re-solve artefact, recorded not rejected."""
        case = self.load('multimodal_cf_neartie_2022.npz')
        stream = self.drive(case)
        self.assertEqual(len(stream.tie_audit), 1)
        record = stream.tie_audit[0]
        self.assertEqual(record['policy'], NEAR_TIE_POLICY)
        self.assertAlmostEqual(record['absolute_gap'], 9.313226e-10, places=14)
        self.assertAlmostEqual(record['ulps'], 0.71, places=2)
        self.assertEqual({record['old_rank'], record['new_rank']}, {33, 34})

    def test_a_difference_outside_the_ease_rank_column_is_refused(self):
        case = self.load('multimodal_cf_tie_1053.npz')
        case['new'] = case['new'].copy()
        case['new'][0, 1] += 1.0  # ease_score itself, not its rank
        with self.assertRaises(ValueError):
            self.drive(case)


    def test_a_near_tie_inside_the_bound_is_accepted_and_its_gap_recorded(self):
        """Re-solving EASE is not bit reproducible, so a last-bit swap must not stop the run."""
        case = self.load('multimodal_cf_tie_1053.npz')
        scores = case['scores'].copy()
        swapped = {int(case['old'][0, 7] and round(1 / float(case['old'][0, 7]))),
                   int(round(1 / float(case['new'][0, 7])))}
        low, high = min(swapped), max(swapped)
        # make the window a near tie instead of an exact one
        scores[low - 1] = np.float32(float(scores[high - 1]) * (1 + 2e-7))
        case['scores'] = scores
        stream = self.drive(case)
        self.assertEqual(len(stream.tie_audit), 1)
        record = stream.tie_audit[0]
        self.assertEqual(record['policy'], NEAR_TIE_POLICY)
        self.assertGreater(record['absolute_gap'], 0.)
        self.assertLess(record['ulps'], 64)

    def test_the_observed_nine_ulp_case_is_accepted(self):
        """Run lecture_e_...T145850Z saw 9.26 ulp at user 7760; the allowance must cover it."""
        case = self.load('multimodal_cf_tie_1053.npz')
        scores = case['scores'].copy()
        high, low = 17, 16
        base = float(scores[high - 1])
        scores[low - 1] = np.float32(base * (1 + 9.3 * float(np.finfo(np.float32).eps)))
        stream = self.drive({**case, 'scores': scores})
        self.assertEqual(len(stream.tie_audit), 1)
        self.assertGreater(stream.tie_audit[0]['ulps'], 8.)
        self.assertLess(stream.tie_audit[0]['ulps'], 64.)

    def test_a_gap_above_the_bound_is_refused_with_the_measured_number(self):
        """A real disagreement, not a last-bit one, must still stop the run."""
        case = self.load('multimodal_cf_tie_1053.npz')
        scores = np.linspace(1.0, 0.5, 100).astype(np.float32)  # clean descending, wide gaps
        case = {**case, 'scores': scores}
        with self.assertRaises(ValueError) as caught:
            self.drive(case)
        message = str(caught.exception)
        self.assertIn('allowance', message)
        self.assertIn('ulp', message)
        self.assertIn('user 1053', message)

    def test_too_many_swaps_are_refused_as_systematic(self):
        case = self.load('multimodal_cf_tie_1053.npz')
        stream = self.drive(case)
        stream.tie_audit = [dict(stream.tie_audit[0]) for _ in range(40)]
        stream.compared_rows = 100
        with self.assertRaises(ValueError) as caught:
            stream.check_frozen.__wrapped__ if False else self.refuse(stream, case)
        self.assertIn('systematic', str(caught.exception))

    def refuse(self, stream, case):
        width = featuremod.BASELINE_WIDTH
        stored_features = np.zeros((len(case['items']), width), np.float32)
        stored_features[:, :13] = case['old']
        mine = np.zeros((len(case['items']), len(feature_names())), np.float32)
        mine[:, :13] = case['new']
        user = int(case['user'])
        stored = {'first_user': np.int32(user), 'offsets': np.array([0, len(case['items'])], np.int32),
                  'items': case['items'].astype(np.int32), 'features': stored_features}
        with patch.object(featuremod, 'frozen_feature_block',
                          return_value=(stored, feature_names()[:width])):
            stream.check_frozen(user, user + 1, 'batch_01024.npz', [case['items'].astype(np.int32)],
                                [mine], [np.arange(len(case['items']))])

    def test_the_bounded_check_returns_the_strict_policy_for_an_exact_tie(self):
        case = self.load('multimodal_cf_tie_1053.npz')
        audit = []
        difference, accepted = check_cf_rows(
            case['new'], case['old'], case['items'], int(case['user']),
            self.config['feature_comparison'],
            {'items': case['ranked'], 'scores': case['scores']},
            {'ease_rank_ulp_allowance': 64, 'maximum_swap_fraction': 0.001, 'minimum_allowed_swaps': 32})
        self.assertEqual(len(accepted), 1)
        from multimodal_cf_validation import POLICY
        self.assertEqual(accepted[0]['policy'], POLICY)
        self.assertEqual(accepted[0]['ulps'], 0.)
        self.assertEqual(accepted[0]['absolute_gap'], 0.)
        self.assertAlmostEqual(difference, 1 / 16 - 1 / 17, places=7)


class BuildTrainingTests(unittest.TestCase):
    """End to end over the glue: whatever the audit rows look like, the manifest must be written."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.out = self.root / 'experiments/run'
        (self.out / 'analysis').mkdir(parents=True)
        self.config = policy_config()
        self.matrices = tiny_split(USERS, ITEMS)
        self.inputs = {'matrices': self.matrices, 'users': USERS, 'items': ITEMS, 'df': None, 'rows': {}}

    def stub(self, audit):
        matrices = self.matrices
        outer = self

        class Stub:
            def __init__(self, *args, **kwargs):
                self.compared_rows = 1280
                self.cf_difference = 1.0 / 16 - 1.0 / 17
                self.tie_audit = list(audit)
                self.rank_settings = {'ease_rank_ulp_allowance': 64, 'maximum_swap_fraction': 0.001,
                                      'minimum_allowed_swaps': 32}

            def __iter__(self):
                rng = np.random.default_rng(2)
                for lo in range(0, USERS, 8):
                    pools, values, samples = [], [], []
                    for user in range(lo, lo + 8):
                        truth = matrices['inner_val']
                        wanted = truth.indices[truth.indptr[user]:truth.indptr[user + 1]]
                        pool = np.union1d(np.sort(rng.choice(ITEMS, 10, replace=False)),
                                          wanted).astype(np.int32)
                        pools.append(pool)
                        values.append(rng.random((len(pool), len(feature_names()))).astype(np.float32))
                        index = np.arange(len(pool))
                        samples.append((index, np.ones(len(index), np.float32)))
                    yield {'first_user': lo, 'users': 8, 'pools': pools, 'features': values,
                           'sources': [np.ones(len(p), np.uint8) for p in pools], 'samples': samples}
        return Stub

    def build(self, audit):
        with patch.object(featuremod, 'Streamer', self.stub(audit)):
            return featuremod.build_training(self.root, self.out, self.config, self.inputs, 'old',
                                             self.root / 'pools', {'image': None, 'text': None},
                                             lambda *a, **k: None, ScheduleGate({'enabled': False}), True)

    def test_a_strict_audit_row_without_a_policy_key_still_writes_the_manifest(self):
        """The project validator does not label its rows; the manifest must not need the label."""
        folder = self.build([{'user_id': 1053, 'item_id': 650, 'old_rank': 17, 'new_rank': 16,
                              'retrieval_score': 0.0175, 'interval_ranks': [16, 17],
                              'interval_items': [650, 651]}])
        manifest = read(folder / 'manifest.json')
        checked = manifest['verified_against_frozen_42']
        self.assertEqual(checked['accepted_rank_changes'], 1)
        self.assertEqual(checked['accepted_exact_ties'], 0)
        self.assertEqual(checked['maximum_ulps'], 0.)
        self.assertEqual(manifest['rows'], sum(block['rows'] for block in manifest['blocks']))
        self.assertEqual(len(manifest['blocks']), USERS // 8)
        self.assertEqual(read(folder / 'rank_tie_audit.json')['accepted'][0]['user_id'], 1053)

    def test_mixed_audit_rows_are_counted_by_policy(self):
        from multimodal_cf_validation import POLICY
        folder = self.build([
            {'policy': POLICY, 'user_id': 1053, 'absolute_gap': 0., 'relative_gap': 0., 'ulps': 0.},
            {'policy': NEAR_TIE_POLICY, 'user_id': 7760, 'absolute_gap': 1.024455e-08,
             'relative_gap': 1.104e-06, 'ulps': 9.26}])
        checked = read(folder / 'manifest.json')['verified_against_frozen_42']
        self.assertEqual(checked['accepted_rank_changes'], 2)
        self.assertEqual(checked['accepted_exact_ties'], 1)
        self.assertAlmostEqual(checked['maximum_ulps'], 9.26, places=2)
        self.assertAlmostEqual(checked['maximum_relative_gap'], 1.104e-06, places=12)

    def test_a_finished_folder_is_reused_without_streaming_again(self):
        self.build([])
        with patch.object(featuremod, 'Streamer', side_effect=AssertionError('must not stream again')):
            again = featuremod.build_training(self.root, self.out, self.config, self.inputs, 'old',
                                              self.root / 'pools', {'image': None, 'text': None},
                                              lambda *a, **k: None, ScheduleGate({'enabled': False}), True)
        self.assertTrue((again / 'manifest.json').is_file())


class TrainTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.out = self.root / 'experiments/run'
        (self.out / 'analysis').mkdir(parents=True)
        self.config = policy_config()
        self.config['ranker'] = {'num_boost_round': 6, 'lightgbm': {
            'shared': {'learning_rate': .2, 'num_leaves': 7, 'min_data_in_leaf': 2, 'lambda_l2': 1.,
                       'num_threads': 1, 'deterministic': True, 'force_row_wise': True, 'seed': 7,
                       'verbosity': -1},
            'ranker': {'objective': 'lambdarank', 'label_gain': [0, 1], 'lambdarank_truncation_level': 20,
                       'lambdarank_norm': True, 'sigmoid': 1., 'boost_from_average': False}}}
        self.folder = self.out / 'training/old'
        self.folder.mkdir(parents=True)
        rng = np.random.default_rng(3)
        rows, blocks, positives = 0, [], 0
        from multimodal_n0_data_v2 import sha
        for lo in range(0, USERS, 8):
            counts = np.full(8, 10, np.int32)
            offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
            labels = np.zeros(offsets[-1], np.int32)
            labels[::10] = 1
            features = rng.random((offsets[-1], len(feature_names()))).astype(np.float32)
            features[:, 0] += labels  # one informative column
            weights = np.where(labels == 1, 1., 5.).astype(np.float32)
            path = self.folder / f'samples_{lo:05d}.npz'
            atomic_npz(path, first_user=np.int32(lo), offsets=offsets,
                       items=np.tile(np.arange(10, dtype=np.int32), 8), labels=labels, weights=weights,
                       features=features)
            blocks.append({'file': path.name, 'first_user': lo, 'users': 8, 'rows': int(offsets[-1]),
                           'sha256': sha(path)})
            rows += int(offsets[-1])
            positives += int(labels.sum())
        atomic_json(self.folder / 'manifest.json', {'stage': 'inner', 'policy': 'old',
                                                   'features': feature_names(), 'blocks': blocks,
                                                   'rows': rows, 'positive_rows': positives})
        marker(self.folder)

    def test_training_rows_load_with_their_group_structure(self):
        features, labels, weights, groups, manifest = featuremod.load_training(self.folder)
        self.assertEqual(features.shape, (manifest['rows'], 54))
        self.assertEqual(int(labels.sum()), manifest['positive_rows'])
        self.assertEqual(int(groups.sum()), manifest['rows'])
        self.assertTrue(np.all(weights[labels == 1] == 1))

    def test_a_changed_training_block_is_refused(self):
        path = self.folder / read(self.folder / 'manifest.json')['blocks'][0]['file']
        with np.load(path, allow_pickle=False) as data:
            values = {key: data[key] for key in data.files}
        values['features'] = values['features'] + 1
        atomic_npz(path, **values)
        with self.assertRaises(ValueError):
            featuremod.load_training(self.folder)

    def test_each_feature_set_trains_on_the_same_rows_with_its_own_width(self):
        gate = ScheduleGate({'enabled': False})
        narrow = trainmod.train_arm(self.root, self.out, self.config, 'old', 'f42', self.folder,
                                    lambda *a, **k: None, gate)
        wide = trainmod.train_arm(self.root, self.out, self.config, 'old', 'f54', self.folder,
                                  lambda *a, **k: None, gate)
        first, second = read(narrow / 'booster.json'), read(wide / 'booster.json')
        self.assertEqual(first['feature_count'], 42)
        self.assertEqual(second['feature_count'], 54)
        self.assertEqual(first['rows'], second['rows'])
        self.assertEqual(first['positive_rows'], second['positive_rows'])
        self.assertNotEqual(first['model_string_sha256'], second['model_string_sha256'])
        with patch('lecture_e_train.fit_booster', side_effect=AssertionError('must not refit')):
            again = trainmod.train_arm(self.root, self.out, self.config, 'old', 'f42', self.folder,
                                       lambda *a, **k: None, gate)
        self.assertEqual(read(again / 'booster.json')['sha256'], first['sha256'])

    def test_a_trained_booster_scores_the_informative_column(self):
        gate = ScheduleGate({'enabled': False})
        folder = trainmod.train_arm(self.root, self.out, self.config, 'old', 'f42', self.folder,
                                    lambda *a, **k: None, gate)
        from lgbm_ranker_training import load_booster
        booster = load_booster(folder / 'booster.txt', 1)
        rng = np.random.default_rng(5)
        values = rng.random((2, 42)).astype(np.float32)
        values[0, 0] = 0.
        values[1, 0] = 2.
        scores = booster.predict(values)
        self.assertGreater(scores[1], scores[0])


class RunStageTests(unittest.TestCase):
    def test_policies_run_in_order_and_the_frozen_pool_gates_the_rest(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        out = root / 'experiments/lecture_e_test'
        (out / 'analysis').mkdir(parents=True)
        config = policy_config()
        config.update(retriever_run='r1', prepared_run='p0', diagnostics_run='n0',
                      parent_lock='lock.json', project_lock='project.json',
                      historical={'name': 'lambdarank_seed42', 'booster': 'booster.txt',
                                  'gate_arm': 'old_historical'},
                      arms={'old_historical': {'policy': 'old', 'feature_set': 'f42', 'source': 'historical'},
                            'old_f42': {'policy': 'old', 'feature_set': 'f42', 'source': 'retrained'},
                            'preserve200_f42': {'policy': 'preserve200', 'feature_set': 'f42',
                                                'source': 'retrained'},
                            'rrf1000_f42': {'policy': 'rrf1000', 'feature_set': 'f42', 'source': 'retrained'}})
        save(root / 'lock.json', {})
        matrices = tiny_split(USERS, ITEMS)
        inputs = {'matrices': matrices, 'users': USERS, 'items': ITEMS, 'df': None,
                  'rows': {}, 'train_users': np.arange(12), 'dev_users': np.arange(12, 16)}
        baseline = {'hits': np.ones(USERS, np.int32), 'top20': np.zeros((USERS, 20), np.int32)}
        order = []

        def pools(root_, out_, config_, inputs_, stage, *args, **kwargs):
            order.append(f'pools_{stage}')
            return {name: root / name for name in config['policies']['arms']}

        def training(root_, out_, config_, inputs_, policy, *args, **kwargs):
            order.append(f'training_{policy}')
            return root / f'training_{policy}'

        def train(root_, out_, config_, policy, feature_set, *args, **kwargs):
            order.append(f'booster_{policy}_{feature_set}')
            return root / 'booster'

        def evaluate(root_, out_, config_, inputs_, policy, *args, **kwargs):
            order.append(f'evaluate_{policy}')
            return {'policy': policy, 'arms': {
                arm: {'arm': arm, 'policy': policy, 'feature_set': spec['feature_set'],
                      'booster': spec['source'],
                      'metrics': {'hits': int(baseline['hits'].sum()) if spec['source'] == 'historical' else 10,
                                  'official_recall20': .1},
                      'decomposition': {'delta_hits': 1, 'truths_gained_vs_baseline': 2,
                                        'truths_lost_vs_baseline': 1, 'identical_top20_users': USERS,
                                        'hits_on_items_outside_the_old_pool': 0, 'users_better': 1,
                                        'users_worse': 0},
                      'candidate_pool': {'mean_candidates': 20., 'candidate_oracle20': .2,
                                         'conversion_of_pool_truths': .5}}
                for arm, spec in config['arms'].items() if spec['policy'] == policy}}
        with patch.object(runner, 'ROOT', root), \
             patch('run_lecture_e.check_parents', return_value=(root / 'r1', root / 'p0', root / 'n0')), \
             patch('run_lecture_e.load_inputs', return_value=inputs), \
             patch('run_lecture_e.features_for', return_value={'image': None, 'text': None}), \
             patch('run_lecture_e.load_baseline', return_value=baseline), \
             patch('run_lecture_e.load_retriever', return_value=(None, None, {})), \
             patch('run_lecture_e.historical_booster', return_value=object()), \
             patch('run_lecture_e.base.load_arrays', return_value={'candidate_count': np.zeros(USERS, np.int32)}), \
             patch('run_lecture_e.build_stage', side_effect=pools), \
             patch('run_lecture_e.build_training', side_effect=training), \
             patch('run_lecture_e.train_arm', side_effect=train), \
             patch('run_lecture_e.evaluate_policy', side_effect=evaluate), \
             patch('lgbm_ranker_training.load_booster', return_value=object()), \
             patch('run_lecture_e.sha', return_value='x'), \
             patch('run_lecture_e.read', side_effect=lambda path: {'sha256': 'x'} if str(path).endswith('booster.json') else read(path)):
            summary = runner.run_stages(root, out, config, {}, lambda *a, **k: None,
                                        ScheduleGate({'enabled': False}), device=torch.device('cpu'))
        self.assertEqual(order[:2], ['pools_inner', 'pools_outer'])
        self.assertEqual([step for step in order if step.startswith('evaluate')],
                         ['evaluate_old', 'evaluate_preserve200', 'evaluate_rrf1000'])
        self.assertIn('booster_old_f42', order)
        self.assertLess(order.index('training_old'), order.index('evaluate_old'))
        self.assertEqual(len(summary['grid']), 4)
        gate = read(out / 'analysis/old_pool_gate.json')
        self.assertTrue(gate['top20_identical_for_every_user'])
        self.assertEqual(gate['reproduced_hits'], gate['stored_hits'])

    def test_the_old_pool_gate_refuses_a_booster_that_does_not_reproduce_the_stored_top20(self):
        out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)
        (out / 'analysis').mkdir(parents=True)
        save(out / 'analysis/baseline_reference.json', {'hits': 3687, 'official_recall20': .0624})
        config = {'shape': [USERS, ITEMS], 'historical': {'gate_arm': 'old_historical'}}
        results = {'old': {'arms': {'old_historical': {
            'metrics': {'hits': 3680, 'official_recall20': .0623},
            'decomposition': {'identical_top20_users': USERS}}}}}
        with self.assertRaises(ValueError):
            runner.gate_old_pool(out, config, results, lambda *a, **k: None)
        results['old']['arms']['old_historical']['metrics']['hits'] = 3687
        results['old']['arms']['old_historical']['decomposition']['identical_top20_users'] = USERS - 1
        with self.assertRaises(ValueError):
            runner.gate_old_pool(out, config, results, lambda *a, **k: None)


if __name__ == '__main__':
    unittest.main()
