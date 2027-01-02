import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import q5_history_reuse as reuse


class Q5HistoryReuse(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261231)
        self.remote = self.rng.normal(size=(3, 32)).astype(np.float32)
        self.local = self.rng.normal(size=(64, 8)).astype(np.float32)
        self.history_ids = np.arange(64, dtype=np.int64) % 3
        self.buckets = np.arange(64, dtype=np.int64) % 9
        self.valid = np.ones(64, dtype=bool)
        self.coefficients = self.rng.normal(scale=.002, size=(305, 41)).astype(np.float64)
        self.bias = self.rng.normal(scale=.01, size=41).astype(np.float64)
        self.static_coef = self.rng.normal(scale=.002, size=(9, 32, 41)).astype(np.float64)
        self.static_bias = self.rng.normal(scale=.01, size=(9, 41)).astype(np.float64)
        self.baseline = self.rng.normal(scale=.5, size=(64, 41)).astype(np.float32)
        self.targets = self.rng.integers(41, size=64)

    def direct_nested(self, remote, local=None, buckets=None, history_ids=None):
        local = self.local if local is None else np.asarray(local, dtype=np.float64)
        buckets = self.buckets if buckets is None else buckets
        history_ids = self.history_ids if history_ids is None else history_ids
        remote = np.asarray(remote, dtype=np.float64)
        design = np.concatenate((remote[history_ids], local,
                                 np.eye(9, dtype=np.float64)[buckets],
                                 (remote[history_ids, :, None] * local[:, None, :]).reshape(len(local), 256)), axis=1)
        return (design @ self.coefficients + self.bias).astype(np.float32)

    def direct_static(self, remote):
        return np.stack([remote[h] @ self.static_coef[b] + self.static_bias[b]
                         for h, b in zip(self.history_ids, self.buckets)]).astype(np.float32)

    def test_nested_matches_float64_direct_reference_and_one_local_projection_per_history(self):
        for count in range(1, 65):
            valid = np.arange(64) < count
            direct = self.direct_nested(self.remote)
            with patch.object(reuse, "_local_projection", wraps=reuse._local_projection) as project:
                actual = reuse.nested_reuse(self.remote, self.local, self.buckets,
                                            self.history_ids, valid, self.coefficients, self.bias)
            self.assertEqual(project.call_count, len(np.unique(self.history_ids[valid])))
            np.testing.assert_allclose(actual[valid], direct[valid], atol=2e-6, rtol=2e-6)
            p_direct = reuse.normalized_probabilities(self.baseline[valid], direct[valid])
            p_actual = reuse.normalized_probabilities(self.baseline[valid], actual[valid])
            np.testing.assert_allclose(p_actual.sum(axis=1), 1.0, atol=2e-6)
            np.testing.assert_allclose(p_actual, p_direct, atol=2e-6, rtol=2e-6)
            logits = self.baseline[valid] + actual[valid]
            expected_nll = -F.log_softmax(torch.as_tensor(logits, dtype=torch.float32), dim=-1).numpy()[np.arange(count), self.targets[valid]]
            np.testing.assert_allclose(reuse.nll(logits, self.targets[valid], np.ones(count, dtype=bool)),
                                       expected_nll, atol=2e-6, rtol=2e-6)
            self.assertTrue(np.all(actual[~valid] == 0))

    def test_static_matches_direct_and_contracts_once_per_occupied_pair(self):
        self.buckets = (np.arange(64, dtype=np.int64) // 3) % 9
        expected_pairs = {(int(h), int(b)) for h, b in zip(self.history_ids, self.buckets)}
        with patch.object(reuse, "_static_bucket_term", wraps=reuse._static_bucket_term) as contract:
            actual = reuse.static_reuse(self.remote, self.buckets, self.history_ids,
                                        self.valid, self.static_coef, self.static_bias)
        direct = self.direct_static(self.remote)
        self.assertEqual(contract.call_count, len(expected_pairs))
        self.assertEqual(len(expected_pairs), 27)
        np.testing.assert_allclose(actual, direct, atol=2e-6, rtol=2e-6)

    def test_wrong_histories_and_position_order_are_detected(self):
        reference = self.direct_nested(self.remote)
        changed_ids = (self.history_ids + 1) % len(self.remote)
        changed = reuse.nested_reuse(self.remote, self.local, self.buckets, changed_ids,
                                     self.valid, self.coefficients, self.bias)
        self.assertGreater(float(np.max(np.abs(reference - changed))), 1e-4)
        permutation = self.rng.permutation(len(self.local))
        shuffled = reuse.nested_reuse(self.remote, self.local[permutation], self.buckets[permutation],
                                      self.history_ids[permutation], self.valid[permutation],
                                      self.coefficients, self.bias)
        np.testing.assert_allclose(shuffled, reference[permutation], atol=2e-6, rtol=2e-6)
        misordered = reuse.nested_reuse(self.remote, self.local[permutation], self.buckets,
                                        self.history_ids, self.valid, self.coefficients, self.bias)
        self.assertGreater(float(np.max(np.abs(misordered - reference))), 1e-4)

    def test_padding_is_ignored_and_active_inputs_must_be_finite(self):
        valid = np.arange(64) < 37
        local = self.local.copy()
        local[~valid] = np.nan
        actual = reuse.nested_reuse(self.remote, local, self.buckets, self.history_ids,
                                    valid, self.coefficients, self.bias)
        self.assertTrue(np.all(actual[~valid] == 0))
        local[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            reuse.nested_reuse(self.remote, local, self.buckets, self.history_ids,
                               valid, self.coefficients, self.bias)
        remote = self.remote.copy()
        remote[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            reuse.nested_reuse(remote, self.local, self.buckets, self.history_ids,
                               self.valid, self.coefficients, self.bias)

    def test_nll_matches_float32_log_softmax_when_probability_underflows(self):
        logits = np.array([[0.0, -1000.0, -3.0], [1000.0, -1000.0, 0.0]], dtype=np.float32)
        targets = np.array([1, 1])
        actual = reuse.nll(logits, targets, np.ones(2, dtype=bool))
        expected = -F.log_softmax(torch.as_tensor(logits), dim=-1).numpy()[np.arange(2), targets]
        np.testing.assert_array_equal(actual, expected)
        probabilities = reuse.normalized_probabilities(logits, np.zeros_like(logits))
        with np.errstate(divide="ignore"):
            self.assertTrue(np.isinf(-np.log(probabilities[np.arange(2), targets])).all())
        self.assertTrue(np.isfinite(actual).all())

    def test_standardization_precedes_reuse(self):
        raw_remote = self.rng.normal(size=(3, 32)).astype(np.float32)
        raw_local = self.rng.normal(size=(64, 8)).astype(np.float32)
        rmean, rscale = self.rng.normal(size=32), self.rng.uniform(.5, 1.5, size=32)
        lmean, lscale = self.rng.normal(size=8), self.rng.uniform(.5, 1.5, size=8)
        remote = (raw_remote.astype(np.float64) - rmean) / rscale
        local = (raw_local.astype(np.float64) - lmean) / lscale
        expected = self.direct_nested(remote, local)
        actual = reuse.nested_reuse(remote, local, self.buckets, self.history_ids, self.valid,
                                    self.coefficients, self.bias)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
