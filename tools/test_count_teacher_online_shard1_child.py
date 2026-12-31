import json
import sys
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import forge
import count_teacher_online_shard1_child as harness


class OnlineShardOneChildTests(unittest.TestCase):
    def test_registered_seeds_and_row_groups_are_disjoint(self):
        known = [{'seeds': [713041, 713042, 713043],
                  'train_selector': 'shard_00000.parquet row-group 2',
                  'heldout_selector': 'shard_06542.parquet row-groups 58:70'},
                 {'seeds': [713031, 713032, 713033],
                  'train_selector': 'shard_00000.parquet row-group 1',
                  'heldout_selector': 'shard_06542.parquet row-groups 70:82'}]
        harness.require_independent_design(
            harness.SEEDS,
            'shard_00001.parquet row-group 20',
            'shard_06542.parquet row-group 82', known)
        with self.assertRaisesRegex(RuntimeError, 'reuses known seeds'):
            harness.require_independent_design(
                [713044, 713041, 713046], 'shard_00001.parquet row-group 20',
                'shard_06542.parquet row-group 82', known)
        with self.assertRaisesRegex(RuntimeError, 'reuses a known row-group selector'):
            harness.require_independent_design(
                [713044, 713045, 713046], 'shard_00001.parquet row-group 20',
                'shard_06542.parquet row-group 81', known)

    def test_exact_text_hash_guard_rejects_cross_split_and_prior_duplicates(self):
        harness.validate_text_hash_sets({'train-a'}, {'valid-b'}, {'prior-c'})
        with self.assertRaisesRegex(RuntimeError, 'training and validation'):
            harness.validate_text_hash_sets({'same'}, {'same'}, set())
        with self.assertRaisesRegex(RuntimeError, 'prior count-study'):
            harness.validate_text_hash_sets({'train-a'}, {'valid-b'}, {'valid-b'})

    def test_synthetic_adapter_uses_actual_forge_parser(self):
        pilot = harness.toy_model_run()
        self.assertEqual(set(pilot['arms']), set(harness.ARMS))
        self.assertEqual(harness.synthetic_adapter_preflight(pilot)['forge_parser_status'], 'complete')
        output = StringIO()
        with patch('sys.stdout', output):
            harness.emit_adapter({'metric': 'synthetic_adapter_fixture', 'value': 1.0, 'unit': 'pass'})
        self.assertEqual(forge.measurement_status(output.getvalue()), 'complete')
        self.assertEqual(set(json.loads(output.getvalue())),
                         {'status', 'controls_valid', 'measurement'})

    def test_frozen_configuration_is_single_source_for_all_arms(self):
        self.assertEqual(harness.CONFIG['seeds'], (713051, 713052, 713053))
        self.assertEqual(harness.CONFIG['arms'], ('ordinary', 'count', 'uniform'))
        self.assertEqual(harness.CONFIG['updates'], 64)
        self.assertEqual(harness.CONFIG['train_row_group'], 21)
        self.assertEqual(harness.CONFIG['validation_row_group'], 57)
        self.assertEqual(harness.CONFIG['heldout_documents'], 512)
        self.assertEqual(harness.HELDOUT_ROW_GROUPS, (57,))
        registered = {seed for design in harness.known_count_designs()
                      for seed in design['seeds']}
        self.assertTrue(set(harness.SEEDS).isdisjoint(registered))

    def test_uniform_control_has_all_vocabulary_support(self):
        import torch
        import torch.nn.functional as F

        labels = torch.tensor([[3, 5]])
        target = harness.teacher_targets({}, torch.tensor([[1, 2]]), labels,
                                         harness.VOCAB, 'uniform')
        expected = 0.5 * F.one_hot(labels, harness.VOCAB).float() + 0.5 / harness.VOCAB
        self.assertTrue(torch.equal(target, expected))
        self.assertTrue(torch.all(target > 0))
        self.assertTrue(torch.allclose(target.sum(-1), torch.ones_like(labels, dtype=torch.float32)))


if __name__ == '__main__':
    unittest.main()
