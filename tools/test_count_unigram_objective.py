import json
import sys
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
import forge
import count_unigram_objective as harness


class CountUnigramObjectiveTests(unittest.TestCase):
    def test_configuration_is_fresh_and_four_arms_are_matched(self):
        self.assertEqual(harness.SEEDS, (76801, 76802, 76803))
        self.assertEqual(harness.ARMS, ('ordinary', 'unigram', 'count', 'permuted'))
        self.assertEqual(harness.TRAIN_ROW_GROUP, 45)
        self.assertEqual(harness.HELDOUT_ROW_GROUPS, (46,))
        self.assertEqual(harness.UPDATES, 64)

    def test_total_prior_and_conditional_unigram_targets_are_normalized(self):
        row = {3: 2, 7: 1}
        q = harness.count_target({5: row}, 5, 11)
        self.assertTrue(torch.allclose(q.sum(), torch.tensor(1.0), atol=1e-6))
        self.assertAlmostEqual(float(q[0]) * (3.5), 0.5 / 11, places=6)
        uq = harness.unigram_target({3: 2, 7: 1}, 11)
        self.assertTrue(torch.allclose(uq.sum(), torch.tensor(1.0), atol=1e-6))
        self.assertAlmostEqual(float(uq[0]) * 3.5, 0.5 / 11, places=6)

    def test_permutation_keeps_same_single_total_row_multiset(self):
        counts = {2: {1: 2, 4: 3}}
        perm = torch.roll(torch.arange(7), 1)
        labels, prefixes = torch.tensor([[4, 5]]), torch.tensor([[2, 8]])
        plain = harness.count_target(counts, 2, 7)
        shuffled = torch.zeros_like(plain)
        shuffled[perm] = plain
        self.assertTrue(torch.equal(torch.sort(plain).values, torch.sort(shuffled).values))
        mixed = harness.teacher_targets(counts, {}, prefixes, labels, 7, 'permuted', perm)
        self.assertTrue(torch.allclose(mixed.sum(-1), torch.ones((1, 2))))
        self.assertNotEqual(float(plain[1]), float(shuffled[1]))

    def test_unigram_is_past_only_and_unknown_prefix_is_prior_only(self):
        counts = {2: {4: 3}}
        unigram = {4: 3}
        labels = torch.tensor([[4, 6]])
        prefixes = torch.tensor([[2, 8]])
        a = harness.teacher_targets(counts, unigram, prefixes, labels, 11, 'count', torch.arange(11))
        changed_future = labels.clone(); changed_future[0, 1] = 9
        b = harness.teacher_targets(counts, unigram, prefixes, changed_future, 11, 'count', torch.arange(11))
        self.assertTrue(torch.equal(a[:, :1], b[:, :1]))
        self.assertTrue(torch.allclose(a[0, 1], torch.nn.functional.one_hot(labels[0, 1], 11).float() * .5 + .5 / 11))

    def test_full_parser_pilot_uses_forge_and_special_byte_mask(self):
        result = harness.toy_model_run()
        self.assertTrue(result['zero_weight_update_matches_ordinary'])
        self.assertTrue(result['special_mask_passed'])
        out = StringIO()
        with patch('sys.stdout', out):
            harness.emit_adapter({'metric': 'pilot', 'value': 1.0, 'unit': 'pass'})
        self.assertEqual(forge.measurement_status(out.getvalue()), 'complete')
        self.assertEqual(set(json.loads(out.getvalue())), {'status', 'controls_valid', 'measurement'})

    def test_invalid_distribution_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'invalid teacher distribution'):
            harness.validate_teacher_distribution(torch.tensor([[1.1, -0.1]]))


if __name__ == '__main__':
    unittest.main()
