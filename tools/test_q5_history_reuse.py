import unittest
from unittest.mock import patch

import numpy as np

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

    def direct_nested(self, remote):
        design = np.concatenate((remote[self.history_ids], self.local,
                                 np.eye(9)[self.buckets],
                                 (remote[self.history_ids, :, None] * self.local[:, None, :]).reshape(64, 256)), axis=1)
        return (design @ self.coefficients + self.bias).astype(np.float32)

    def direct_static(self, remote):
        return np.stack([remote[h] @ self.static_coef[b] + self.static_bias[b]
                         for h, b in zip(self.history_ids, self.buckets)]).astype(np.float32)

    def test_nested_matches_direct_correction_probability_and_nll_for_all_batch_lengths(self):
        for count in range(1, 65):
            valid = np.arange(64) < count
            # Every length is represented, including padded tail positions ignored by scoring.
            direct = self.direct_nested(self.remote)
            actual = reuse.nested_reuse(self.remote, self.local, self.buckets,
                                        self.history_ids, valid, self.coefficients, self.bias)
            np.testing.assert_allclose(actual[valid], direct[valid], atol=2e-6, rtol=2e-6)
            p_direct = reuse.normalized_probabilities(self.baseline[valid], direct[valid])
            p_actual = reuse.normalized_probabilities(self.baseline[valid], actual[valid])
            np.testing.assert_allclose(p_actual.sum(axis=1), 1.0, atol=2e-6)
            np.testing.assert_allclose(p_actual, p_direct, atol=2e-6, rtol=2e-6)
            np.testing.assert_allclose(reuse.nll(p_actual, self.targets[valid], np.ones(count, dtype=bool)),
                                       reuse.nll(p_direct, self.targets[valid], np.ones(count, dtype=bool)),
                                       atol=2e-6, rtol=2e-6)
            self.assertTrue(np.all(actual[~valid] == 0))

    def test_static_matches_direct_and_contracts_once_per_history_and_occupied_bucket(self):
        # Use an irregular assignment so the pair count is distinguishable from row count.
        self.history_ids = np.arange(64, dtype=np.int64) % 3
        self.buckets = (np.arange(64, dtype=np.int64) // 3) % 9
        expected_pairs = {(int(h), int(b)) for h, b in zip(self.history_ids, self.buckets)}
        with patch.object(reuse, "_static_bucket_term", wraps=reuse._static_bucket_term) as contract:
            actual = reuse.static_reuse(self.remote, self.buckets, self.history_ids,
                                        self.valid, self.static_coef, self.static_bias)
        direct = self.direct_static(self.remote)
        self.assertEqual(contract.call_count, len(expected_pairs))
        self.assertEqual(len(expected_pairs), 27)
        np.testing.assert_allclose(actual, direct, atol=2e-6, rtol=2e-6)
        p_actual = reuse.normalized_probabilities(self.baseline, actual)
        p_direct = reuse.normalized_probabilities(self.baseline, direct)
        np.testing.assert_allclose(p_actual, p_direct, atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(reuse.nll(p_actual, self.targets, self.valid),
                                   reuse.nll(p_direct, self.targets, self.valid), atol=2e-6, rtol=2e-6)

    def test_nested_expensive_slope_contractions_are_once_per_distinct_history(self):
        with patch.object(reuse, "_nested_history_terms", wraps=reuse._nested_history_terms) as contract:
            reuse.nested_reuse(self.remote, self.local, self.buckets, self.history_ids,
                               self.valid, self.coefficients, self.bias)
        self.assertEqual(contract.call_count, len(np.unique(self.history_ids[self.valid])))
        self.assertEqual(contract.call_count, 3)

    def test_padding_is_ignored_and_wrong_history_mixing_is_detected(self):
        valid = np.arange(64) < 37
        nested = reuse.nested_reuse(self.remote, self.local, self.buckets, self.history_ids,
                                    valid, self.coefficients, self.bias)
        static = reuse.static_reuse(self.remote, self.buckets, self.history_ids, valid,
                                    self.static_coef, self.static_bias)
        self.assertTrue(np.all(nested[~valid] == 0))
        self.assertTrue(np.all(static[~valid] == 0))
        mixed = self.remote[self.history_ids].copy()
        mixed[valid] = self.remote[(self.history_ids[valid] + 1) % len(self.remote)]
        reference = self.direct_nested(self.remote)
        wrong = self.direct_nested(mixed)
        self.assertGreater(float(np.max(np.abs(reference[valid] - wrong[valid]))), 1e-4)
        # Scoring the changed histories must match their own direct reference, not the original history.
        wrong_remote = self.remote.copy()
        wrong_remote[:] = self.remote[(np.arange(3) + 1) % 3]
        changed = reuse.nested_reuse(wrong_remote, self.local, self.buckets, self.history_ids,
                                     valid, self.coefficients, self.bias)
        mixed_ids = (self.history_ids + 1) % len(self.remote)
        mixed = reuse.nested_reuse(self.remote, self.local, self.buckets, mixed_ids,
                                   valid, self.coefficients, self.bias)
        self.assertGreater(float(np.max(np.abs(reference[valid] - changed[valid]))), 1e-4)
        self.assertGreater(float(np.max(np.abs(reference[valid] - mixed[valid]))), 1e-4)

    def test_standardization_precedes_reuse(self):
        raw_remote = self.rng.normal(size=(3, 32)).astype(np.float32)
        raw_local = self.rng.normal(size=(64, 8)).astype(np.float32)
        rmean, rscale = self.rng.normal(size=32), self.rng.uniform(.5, 1.5, size=32)
        lmean, lscale = self.rng.normal(size=8), self.rng.uniform(.5, 1.5, size=8)
        remote = (raw_remote.astype(np.float64) - rmean) / rscale
        local = (raw_local.astype(np.float64) - lmean) / lscale
        direct_design = np.concatenate((remote[self.history_ids], local, np.eye(9)[self.buckets],
                                        (remote[self.history_ids, :, None] * local[:, None, :]).reshape(64, 256)), axis=1)
        expected = (direct_design @ self.coefficients + self.bias).astype(np.float32)
        actual = reuse.nested_reuse(remote, local, self.buckets, self.history_ids, self.valid,
                                    self.coefficients, self.bias)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
