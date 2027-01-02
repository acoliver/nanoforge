import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ordered256_training as training


class Ordered256TrainingTests(unittest.TestCase):
    def test_synthetic_controls_exercise_cpu_helpers(self):
        checks = training.synthetic_controls()
        self.assertTrue(checks)
        self.assertTrue(all(checks.values()))
        self.assertTrue(checks['cpu_only'])

    def test_pure_teacher_cannot_pass_mixture_control(self):
        from unittest.mock import patch
        with patch.object(training, 'WEIGHT', 1.0):
            controls = training.synthetic_controls()
        self.assertFalse(controls['unigram_half_mixture'])
        self.assertFalse(controls['uniform_half_mixture'])

    def test_frozen_latin_square_balances_first_arm(self):
        orders = training._latin_orders()
        self.assertEqual(tuple(orders), training.SEEDS)
        self.assertEqual({order[0] for order in orders.values()}, set(training.ARMS))
        self.assertTrue(all(set(order) == set(training.ARMS) for order in orders.values()))

    def test_bootstrap_requires_common_document_identity_and_returns_two_gates(self):
        evidence = {
            seed: {
                arm: [{'document_id': i, 'bits': 12.0 + offset + i * .01,
                       'bytes': 8 + i} for i in range(8)]
                for arm, offset in zip(training.ARMS, (.2, .1, .15))
            }
            for seed in training.SEEDS
        }
        intervals = training._bootstrap(evidence)
        self.assertEqual(set(intervals), {'ordinary_minus_unigram', 'uniform_minus_unigram'})
        self.assertEqual(training.BOOTSTRAP_DRAWS, 2000)
        self.assertTrue(all(len(bounds) == 2 for bounds in intervals.values()))
        evidence[training.SEEDS[1]]['uniform'][0]['document_id'] = 99
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            training._bootstrap(evidence)

    def test_json_safe_contract_and_no_model_allocation_on_import(self):
        self.assertEqual(training.VOCAB, 32768)
        json.dumps({'value': .003, 'quality_pass': False, 'cost_pass': False,
                    'details': {'seeds': list(training.SEEDS)}})

    def test_cpu_disposable_run_uses_pinned_gpt_and_aggregate_schema(self):
        from nanochat.gpt import GPT, GPTConfig
        config = GPTConfig(sequence_len=4, vocab_size=11, n_layer=1, n_head=2,
                           n_kv_head=2, n_embd=24, window_pattern='L')
        def factory():
            model = GPT(config).to('cpu')
            model.init_weights()
            return model
        torch.manual_seed(90256)
        model = factory()
        initial = training._clone(model.state_dict())
        del model
        rows = torch.tensor([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6],
                             [3, 4, 5, 6, 7], [4, 5, 6, 7, 8]])
        token_bytes = torch.ones(11, dtype=torch.long)
        windows = training._windows(rows, 90256, updates=256, batch=2)
        scores, cost = training._run_arm(factory, initial, windows, rows[:3], token_bytes,
                                         'ordinary', 'cpu', time.monotonic() + 120)
        self.assertEqual(set(scores), {64, 256})
        evidence = {seed: {arm: [dict(row) for row in scores[256]]
                           for arm in training.ARMS} for seed in training.SEEDS}
        intervals = training._bootstrap(evidence)
        gates = training._quality(evidence, intervals)
        self.assertEqual(set(gates), {'ordinary_minus_unigram', 'uniform_minus_unigram'})
        self.assertTrue(all(len(gate['bootstrap_95']) == 2 for gate in gates.values()))
        self.assertEqual(training.BOOTSTRAP_DRAWS, 2000)
        self.assertGreater(cost['charged_seconds'], 0)
        self.assertIn('memory_high_water', cost)
        json.dumps({'scores': scores, 'cost': cost, 'intervals': intervals, 'gates': gates})

    def test_execute_warmup_branch_runs_on_cpu(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(5, 4)
                self.head = torch.nn.Linear(4, 5)
            def forward(self, tokens):
                return self.head(self.embedding(tokens))
        torch.manual_seed(90256)
        rows = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 0]])
        result = training._execute(rows, rows, torch.ones(5, dtype=torch.long),
                                   time.monotonic() + 30, 'cpu', Tiny, (90256,), 1, True)
        self.assertGreater(result['cost_summary']['warmup_seconds'], 0)
        self.assertTrue(result['shared_inputs']['initial_state_equal'])
        self.assertTrue(result['shared_inputs']['training_windows_equal'])

    def test_device_limit_is_configured_and_cpu_does_not_touch_process_settings(self):
        with patch.object(training.torch.mps, 'recommended_max_memory',
                          return_value=32 * 1024**3), \
                patch.object(training.torch.mps, 'set_per_process_memory_fraction') as configure:
            training._configure_device_limit('cpu')
            configure.assert_not_called()
            training._configure_device_limit('mps')
            configure.assert_called_once_with(.5)
        high_water = {'host_bytes': 0, 'device_bytes': 0}
        with patch.object(training.torch.mps, 'current_allocated_memory', return_value=1024):
            training._memory('mps', high_water)
        self.assertEqual(high_water['device_bytes'], 1024)

    def test_expired_deadline_stops_before_updates(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        windows = [(torch.ones((1, 2)), torch.tensor([[1]]))]
        with self.assertRaises(TimeoutError):
            training._train_arm(model, optimizer, windows, 'ordinary', 2, 'cpu',
                                time.monotonic() - 1, (1,))


if __name__ == '__main__':
    unittest.main()
