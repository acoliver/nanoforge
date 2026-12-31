import unittest
import json
import math
from io import StringIO
from unittest.mock import patch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from model_bpb import model_only_bpb, validate_token_bytes

import count_teacher_special_byte as harness


class PastOnlyHarnessTests(unittest.TestCase):
    def test_special_byte_labels_are_excluded_from_bits_and_bytes(self):
        lengths = torch.tensor([1, 2, 0])
        validate_token_bytes(lengths, 3, {2})
        losses = torch.tensor([math.log(2), 2 * math.log(2), 100 * math.log(2)])
        bpb, bits, byte_count = model_only_bpb(losses, torch.tensor([0, 1, 2]), lengths)
        self.assertAlmostEqual(bits, 3.0, places=6)
        self.assertEqual(byte_count, 3)
        self.assertAlmostEqual(bpb, 1.0, places=6)
        with self.assertRaisesRegex(RuntimeError, 'zero-byte IDs'):
            validate_token_bytes(torch.tensor([1, 0, 0]), 3, {2})

    def test_independent_holdout_rejects_reused_seeds_or_selectors(self):
        known = [{'seeds': [713041, 713042, 713043],
                  'train_selector': 'shard_00000.parquet row-group 2',
                  'heldout_selector': 'shard_06542.parquet row-groups 58:70'}]
        with self.assertRaisesRegex(RuntimeError, 'reuses known seeds'):
            harness.require_independent_design([713041, 900001],
                                               'shard_06542.parquet row-groups 0:58',
                                               'shard_06542.parquet row-group 82', known)
        with self.assertRaisesRegex(RuntimeError, 'reuses a known row-group selector'):
            harness.require_independent_design([900001],
                                               'shard_06542.parquet row-groups 0:58',
                                               'shard_06542.parquet row-groups 58:70', known)
        harness.require_independent_design([900001], 'shard_06542.parquet row-groups 0:58',
                                           'shard_06542.parquet row-group 82', known)

    def test_registered_replay_preflight_rejects_the_frozen_design(self):
        known = harness.known_count_designs()
        seed_ids = {seed for record in known for seed in record['seeds']}
        self.assertTrue({713021, 713022, 713023, 713024, 713031, 713032, 713033,
                         713041, 713042, 713043} <= seed_ids)
        with self.assertRaisesRegex(RuntimeError, 'reuses known seeds'):
            harness.require_independent_design(
                harness.SEEDS,
                f'{harness.DATA.name} row-group {harness.TRAIN_ROW_GROUP}',
                f'{harness.VALID.name} row-groups 58:70',
                known,
            )
        with self.assertRaisesRegex(RuntimeError, 'reuses known seeds'):
            harness.independent_design_preflight()

    def test_full_toy_adapter_all_arms_and_output(self):
        result = harness.toy_model_run()
        self.assertEqual(set(result['arms']), set(harness.ARMS))
        self.assertTrue(all(row['updates'] == 6 and row['counts'] > 0 for row in result['arms'].values()))
        self.assertTrue(result['causality'])
        self.assertTrue(result['bad_control_rejected'])
        self.assertTrue(result['zero_weight_teacher_adapter_exercised'])
        self.assertTrue(result['permutation_entropy_and_mass'])

    def test_adapter_stdout_matches_forge_measurement_parser(self):
        import forge
        output = StringIO()
        with patch('sys.stdout', output):
            harness.emit_adapter({'metric': 'pilot', 'value': 1.0, 'unit': 'pass'})
        self.assertEqual(forge.measurement_status(output.getvalue()), 'complete')
        self.assertEqual(set(json.loads(output.getvalue())),
                         {'status', 'controls_valid', 'measurement'})

    def test_online_count_update_is_after_current_batch(self):
        docs = [[1, 2, 3, 4, 5]]
        batches = [(torch.tensor([[1, 2]]), torch.tensor([[2, 3]]), [0], [0])]
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(6))
            def forward(self, x):
                return self.bias.expand(*x.shape, 6)
        model = Model(); opt = torch.optim.SGD(model.parameters(), lr=0.0)
        counts = harness.train_arm(model, opt, batches, docs, 6, 'count', torch.arange(6), 1, 'cpu')
        # The current batch sees an empty table, then updates its in-document pairs.
        self.assertEqual(counts[1][2], 1)
        self.assertEqual(counts[2][3], 1)

    def test_permutation_moves_vocab_columns_and_preserves_distribution(self):
        counts = {2: {1: 2, 4: 3}}
        permutation = torch.roll(torch.arange(6), 1)
        original, _, _ = harness.count_target(counts, 2, 6)
        changed, _, _ = harness.count_target(counts, 2, 6, permutation)
        expected = torch.zeros_like(original)
        expected[permutation] = original
        self.assertTrue(torch.equal(changed, expected))
        self.assertTrue(torch.equal(torch.sort(changed).values, torch.sort(original).values))

    def test_bootstrap_pairs_same_document_ids(self):
        rows = {i: {'ordinary': (10 + i, 10), 'count': (9 + i, 10), 'permuted': (11 + i, 10)} for i in range(5)}
        ci = harness.bootstrap_paired(rows, draws=200)
        self.assertEqual(set(ci), {'ordinary_minus_count', 'permuted_minus_count'})
        self.assertAlmostEqual(ci['ordinary_minus_count'][0], 0.1, places=6)
        self.assertAlmostEqual(ci['ordinary_minus_count'][1], 0.1, places=6)

    def test_zero_weight_bypasses_teacher_target_construction(self):
        docs = [[1, 2, 3, 4, 5]]
        batch = (torch.tensor([[1, 2]]), torch.tensor([[2, 3]]), [0], [0])
        class SequenceModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(6))
            def forward(self, x):
                return self.bias.expand(*x.shape, 6)
        model = SequenceModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)
        with patch.object(harness, 'teacher_targets', side_effect=AssertionError('teacher invoked')):
            harness.train_arm(model, optimizer, [batch], docs, 6, 'count',
                              torch.arange(6), 1, 'cpu', weight=0)

    def test_distribution_validator_rejects_negative_probability(self):
        with self.assertRaisesRegex(RuntimeError, 'invalid teacher distribution'):
            harness.validate_teacher_distribution(torch.tensor([[1.2, -0.2]]))


if __name__ == '__main__':
    unittest.main()
