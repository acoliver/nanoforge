import copy
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import count_unigram_objective as harness
from model_bpb import validate_token_bytes




class TinyTokenModel(torch.nn.Module):
    def __init__(self, vocab, width=3):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab, width)
        self.output = torch.nn.Linear(width, vocab)

    def forward(self, tokens):
        return self.output(self.embedding(tokens))
class CountUnigramProductionControlTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41027)
        self.vocab = 7
        self.permutation = torch.tensor([0, 2, 1, 4, 3, 5, 6])
        self.docs = [[1, 2, 1, 2], [3, 4, 3, 4], [2, 5, 2, 5]]
        self.batches = [
            (torch.tensor([[0, 1]]), torch.tensor([[1, 2]]), [0], [0]),
            (torch.tensor([[1, 2]]), torch.tensor([[2, 1]]), [0], [1]),
            (torch.tensor([[0, 3]]), torch.tensor([[3, 4]]), [1], [0]),
        ]

    @staticmethod
    def _clone_tree(value):
        if isinstance(value, torch.Tensor):
            return value.detach().clone()
        if isinstance(value, dict):
            return {key: CountUnigramProductionControlTests._clone_tree(item)
                    for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(CountUnigramProductionControlTests._clone_tree(item)
                               for item in value)
        return copy.deepcopy(value)

    @staticmethod
    def _assert_tree_equal(test, left, right):
        if isinstance(left, torch.Tensor):
            test.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            test.assertEqual(left.keys(), right.keys())
            for key in left:
                CountUnigramProductionControlTests._assert_tree_equal(test, left[key], right[key])
        elif isinstance(left, (list, tuple)):
            test.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                CountUnigramProductionControlTests._assert_tree_equal(test, a, b)
        else:
            test.assertEqual(left, right)

    def test_train_arm_zero_weight_matches_ordinary_full_adamw_trajectory(self):
        base = TinyTokenModel(self.vocab)
        initial = self._clone_tree(base.state_dict())
        models = [TinyTokenModel(self.vocab), TinyTokenModel(self.vocab)]
        for model in models:
            model.load_state_dict(initial)
        optimizers = [torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=0.07)
                      for model in models]
        gradients = [[], []]
        for index, optimizer in enumerate(optimizers):
            original_step = optimizer.step

            def capture_step(*args, index=index, original_step=original_step, **kwargs):
                gradients[index].append([None if parameter.grad is None else parameter.grad.detach().clone()
                                         for parameter in models[index].parameters()])
                return original_step(*args, **kwargs)

            optimizer.step = capture_step

        for index, (arm, weight) in enumerate((('ordinary', 0.5), ('unigram', 0.0))):
            harness.train_arm(models[index], optimizers[index], self.batches, self.docs,
                              self.vocab, arm, len(self.batches), 'cpu', self.permutation, weight)

        self.assertEqual(len(gradients[0]), len(self.batches))
        self.assertEqual(len(gradients[1]), len(self.batches))
        for left, right in zip(gradients[0], gradients[1]):
            for a, b in zip(left, right):
                self.assertTrue(torch.equal(a, b))
        self._assert_tree_equal(self, models[0].state_dict(), models[1].state_dict())
        self._assert_tree_equal(self, optimizers[0].state_dict(), optimizers[1].state_dict())

    def test_nonzero_teacher_changes_production_trajectory(self):
        base = TinyTokenModel(self.vocab)
        initial = self._clone_tree(base.state_dict())
        models = [TinyTokenModel(self.vocab), TinyTokenModel(self.vocab)]
        for model in models:
            model.load_state_dict(initial)
        optimizers = [torch.optim.AdamW(model.parameters(), lr=0.02) for model in models]
        harness.train_arm(models[0], optimizers[0], self.batches, self.docs, self.vocab,
                          'ordinary', len(self.batches), 'cpu', self.permutation)
        harness.train_arm(models[1], optimizers[1], self.batches, self.docs, self.vocab,
                          'unigram', len(self.batches), 'cpu', self.permutation, 0.4)
        self.assertTrue(any(not torch.equal(a, b) for a, b in
                            zip(models[0].parameters(), models[1].parameters())))

    def _captured_targets(self, docs, batches):
        observed = []
        original = harness.teacher_targets

        def capture(counts, unigram_counts, prefixes, labels, vocab, arm, permutation, weight=0.5):
            targets = original(counts, unigram_counts, prefixes, labels, vocab, arm, permutation, weight)
            observed.append((copy.deepcopy(dict((key, dict(row)) for key, row in counts.items())),
                             targets.detach().clone()))
            return targets

        model = TinyTokenModel(self.vocab)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        with patch.object(harness, 'teacher_targets', side_effect=capture):
            final_counts = harness.train_arm(model, optimizer, batches, docs, self.vocab,
                                             'count', len(batches), 'cpu', self.permutation)
        return observed, final_counts

    def test_future_batch_cannot_change_prior_targets_and_changes_after_exposure(self):
        left_batches = list(self.batches)
        right_batches = list(self.batches)
        left_batches[1] = (torch.tensor([[1, 2]]), torch.tensor([[2, 1]]), [0], [1])
        right_batches[1] = (torch.tensor([[2, 5]]), torch.tensor([[5, 2]]), [2], [0])
        query_batch = (torch.tensor([[2, 2]]), torch.tensor([[1, 1]]), [0], [0])
        left_batches[2] = query_batch
        right_batches[2] = query_batch
        left, _ = self._captured_targets(self.docs, left_batches)
        right, _ = self._captured_targets(self.docs, right_batches)
        self.assertEqual(len(left), 3)
        self.assertEqual(left[0][0], {})
        self.assertEqual(right[0][0], {})
        self.assertEqual(left[1][0], right[1][0])
        self.assertTrue(torch.equal(left[0][1], right[0][1]))
        self.assertNotEqual(left[2][0], right[2][0])
        self.assertFalse(torch.equal(left[2][1], right[2][1]))

    def test_production_updates_count_repeated_within_document_pairs_without_crossing_boundaries(self):
        docs = [[1, 2, 1, 2], [4, 3]]
        batches = [
            (torch.tensor([[0, 0, 0]]), torch.tensor([[0, 0, 0]]), [0], [0]),
            (torch.tensor([[0]]), torch.tensor([[0]]), [1], [0]),
        ]
        model = TinyTokenModel(self.vocab)
        counts = harness.train_arm(model, torch.optim.SGD(model.parameters(), lr=0),
                                   batches, docs, self.vocab, 'ordinary', 2, 'cpu', self.permutation)
        self.assertEqual(dict(counts[1]), {2: 2})
        self.assertEqual(dict(counts[2]), {1: 1})
        self.assertEqual(dict(counts[4]), {3: 1})
        self.assertNotIn(4, counts[2])
        self.assertNotIn(1, counts[4])

    def test_mixed_production_permutation_matches_independent_single_total_reference(self):
        counts = {2: {1: 2, 4: 3}}
        prefixes = torch.tensor([[2, 6]])
        labels = torch.tensor([[4, 3]])
        special_ids = {0, 5, 6}
        for special_id in special_ids:
            self.assertEqual(int(self.permutation[special_id]), special_id)
        actual = harness.teacher_targets(counts, {}, prefixes, labels, self.vocab,
                                         'permuted', self.permutation, 0.35)
        q = harness.count_target(counts, 2, self.vocab)
        reference_q = torch.zeros_like(q)
        for source in range(self.vocab):
            reference_q[int(self.permutation[source])] = q[source]
        one_hot = F.one_hot(labels, self.vocab).float()
        reference = 0.65 * one_hot + 0.35 * torch.stack([reference_q, harness.count_target({}, 6, self.vocab)])
        self.assertTrue(torch.allclose(actual, reference, atol=0, rtol=0))

    def test_special_token_input_validation_and_invalid_teacher_rejection(self):
        lengths = validate_token_bytes(torch.tensor([0, 2, 0, 1]), 4, {0, 2})
        self.assertEqual(lengths.tolist(), [0, 2, 0, 1])
        with self.assertRaisesRegex(RuntimeError, 'zero-byte IDs'):
            validate_token_bytes(torch.tensor([0, 2, 1, 1]), 4, {0, 2})
        with self.assertRaisesRegex(RuntimeError, 'invalid teacher distribution'):
            harness.validate_teacher_distribution(torch.tensor([[0.7, 0.4]]))
        with self.assertRaisesRegex(RuntimeError, 'invalid teacher distribution'):
            harness.validate_teacher_distribution(torch.tensor([[float('nan'), 0.0]]))


if __name__ == '__main__':
    unittest.main()
