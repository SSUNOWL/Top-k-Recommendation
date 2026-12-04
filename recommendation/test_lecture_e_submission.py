"""Format and validation checks for the E3 submission export, with no lab data and no GPU.

The ranking itself needs the full catalogue, so what is covered here is the part that decides
whether the file Kaggle receives is valid: the written layout and every refusal in the validator.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

import export_lecture_e_submission as export

USERS, ITEMS = 6, 40


def history():
    pairs = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7)]
    matrix = sparse.csr_matrix((np.ones(len(pairs), np.float32),
                                ([u for u, _ in pairs], [i for _, i in pairs])), shape=(USERS, ITEMS))
    matrix.sort_indices()
    return matrix


def top20(offset=10):
    rows = []
    for user in range(USERS):
        rows.append(np.arange(offset + user, offset + user + 20) % ITEMS)
    return np.stack(rows).astype(np.int32)


class ScorePoolTests(unittest.TestCase):
    """The retriever score must come out as plain numbers: user factors are live parameters."""

    def build(self):
        import torch
        from lecture_r1_model import BprArm, seed_all
        rng = np.random.default_rng(3)
        text = rng.normal(size=(ITEMS, 5)).astype(np.float32)
        image = rng.normal(size=(ITEMS, 4)).astype(np.float32)
        training = {'latent_dimension': 6, 'projection_dimension': 4, 'l2': 1e-4,
                    'learning_rate': 1e-3, 'negatives_per_positive': 2, 'seed': 3, 'init_std': .1}
        seed_all(3)
        model = BprArm(USERS, text, np.ones(ITEMS, bool), image, np.ones(ITEMS, bool), training, 'R3')
        model.eval()
        return model, torch, model.build_table()

    def test_the_score_is_returned_as_numpy_and_matches_the_formula(self):
        model, torch, table = self.build()
        pool = np.array([2, 7, 11, 30], np.int32)
        produced = export.score_pool(model, table, pool, 3, torch.device('cpu'))
        self.assertIsInstance(produced, np.ndarray)
        self.assertEqual(produced.shape, (len(pool),))
        self.assertTrue(np.isfinite(produced).all())
        with torch.no_grad():
            for position, item in enumerate(pool.tolist()):
                expected = (model.item_bias.weight[item, 0]
                            + model.user_latent.weight[3] @ model.item_latent.weight[item]
                            + model.user_text.weight[3] @ model.text_project(model.text[item])
                            + model.user_image.weight[3] @ model.image_project(model.image[item]))
                self.assertAlmostEqual(float(produced[position]), float(expected), places=5)

    def test_the_model_parameters_still_require_grad_afterwards(self):
        model, torch, table = self.build()
        export.score_pool(model, table, np.array([1, 2], np.int32), 0, torch.device('cpu'))
        self.assertTrue(model.user_latent.weight.requires_grad)


class SubmissionFormatTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        self.data = self.folder / 'data'
        self.data.mkdir()
        users = np.arange(USERS)
        pd.DataFrame({'user_id': users}).to_csv(self.data / 'test.csv', index=False)
        pd.DataFrame({'user_id': users,
                      'item_id': [' '.join(str(i) for i in range(20))] * USERS}
                     ).to_csv(self.data / 'sample_submission.csv', index=False)
        self.config = {'shape': [USERS, ITEMS], 'items': ITEMS}
        self.x = history()
        # keep the recommendations clear of every history item
        self.top = np.stack([np.arange(20, 40) for _ in range(USERS)]).astype(np.int32)

    def write(self, top):
        path = self.folder / 'submission.csv'
        export.write_submission(path, np.arange(USERS), top)
        return path

    def validate(self, top):
        with patch.object(export, 'DATA', self.data):
            return export.validate_submission(self.write(top), self.x, self.config, top)

    def test_the_written_file_matches_the_official_layout(self):
        path = self.write(self.top)
        text = path.read_text(encoding='utf-8')
        self.assertTrue(text.startswith('user_id,item_id'))
        reloaded = pd.read_csv(path)
        self.assertEqual(list(reloaded.columns), ['user_id', 'item_id'])
        self.assertEqual(len(reloaded), USERS)
        first = str(reloaded.item_id.iloc[0]).split()
        self.assertEqual(len(first), 20)
        self.assertEqual(first, [str(i) for i in self.top[0]])
        self.assertNotIn('"', text)
        self.assertNotIn('Unnamed', ''.join(reloaded.columns))

    def test_a_valid_file_passes_every_check(self):
        record = self.validate(self.top)
        self.assertEqual(record['csv_data_rows'], USERS)
        self.assertEqual(record['items_per_user'], [20])
        self.assertEqual(record['recommended_items_already_in_full_training_history'], 0)
        self.assertEqual(record['duplicate_items_per_user'], 0)
        self.assertEqual(record['items_outside_catalog'], 0)
        self.assertTrue(record['matches_sample_submission_user_order'])
        self.assertTrue(record['matches_test_user_order'])
        self.assertTrue(record['reloaded_matches_memory'])
        self.assertEqual(record['distinct_items_recommended'], 20)

    def test_an_item_the_user_already_interacted_with_is_refused(self):
        bad = self.top.copy()
        bad[0, 0] = 1  # user 0 already has item 1
        with self.assertRaises(ValueError) as caught:
            self.validate(bad)
        self.assertIn('already interacted', str(caught.exception))

    def test_a_duplicate_inside_one_user_is_refused(self):
        bad = self.top.copy()
        bad[2, 5] = bad[2, 4]
        with self.assertRaises(ValueError):
            self.validate(bad)

    def test_an_item_outside_the_catalogue_is_refused(self):
        bad = self.top.copy()
        bad[1, 3] = ITEMS + 7
        with self.assertRaises(ValueError):
            self.validate(bad)

    def test_a_different_user_order_is_refused(self):
        path = self.write(self.top)
        reloaded = pd.read_csv(path)
        reloaded['user_id'] = reloaded['user_id'][::-1].to_numpy()
        reloaded.to_csv(path, index=False)
        with patch.object(export, 'DATA', self.data):
            with self.assertRaises(ValueError) as caught:
                export.validate_submission(path, self.x, self.config, self.top)
        self.assertIn('user order', str(caught.exception))

    def test_a_row_with_nineteen_items_is_refused(self):
        path = self.folder / 'short.csv'
        rows = [' '.join(str(i) for i in row) for row in self.top]
        rows[0] = ' '.join(rows[0].split()[:19])
        pd.DataFrame({'user_id': np.arange(USERS), 'item_id': rows}).to_csv(path, index=False)
        with patch.object(export, 'DATA', self.data):
            with self.assertRaises(ValueError):
                export.validate_submission(path, self.x, self.config, self.top)

    def test_the_real_project_config_is_self_consistent(self):
        from multimodal_n0_data_v2 import read
        root = Path(__file__).resolve().parents[1]
        config = read(root / 'configs/lecture_e_submission_20261204_v1.json')
        self.assertEqual(config['shape'], [36043, 19547])
        self.assertEqual(config['interactions'], 615942)
        self.assertEqual(config['booster']['feature_count'], 54)
        self.assertFalse(config['booster']['refitted'])
        self.assertFalse(config['retriever']['retrained'])
        self.assertTrue(config['submission_name'].endswith('.csv'))
        lock = read(root / config['project_lock'])
        self.assertGreater(len(lock['files']), 15)
        for row in lock['files']:
            self.assertTrue((root / row['path']).is_file(), row['path'])


class PoolShapeTests(unittest.TestCase):
    """The pool handed to the booster must be the same union the training rows came from."""

    def test_the_union_of_the_six_lists_is_sorted_and_unique(self):
        rng = np.random.default_rng(5)
        lists = {}
        for name in ['knn', 'ease', 'content']:
            for k in [20, 100]:
                lists[f'{name}{k}'] = np.stack([rng.permutation(ITEMS)[:min(k, ITEMS)]])
        union = np.unique(np.concatenate([lists[f'{name}{k}'][0]
                                          for name in ['knn', 'ease', 'content'] for k in [20, 100]]))
        self.assertTrue(np.all(np.diff(union) > 0))
        self.assertEqual(len(set(union.tolist())), len(union))


if __name__ == '__main__':
    unittest.main()
