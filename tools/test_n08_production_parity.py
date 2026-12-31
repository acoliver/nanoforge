import unittest

import numpy as np

import n08_production_parity as parity


class ProductionParity(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(74)
        self.remote = rng.normal(size=(64, 32)).astype(np.float32)
        self.local = rng.normal(size=(64, 8)).astype(np.float32)
        self.buckets = np.arange(64, dtype=np.int64) % 9
        self.coefficients = rng.normal(scale=.002, size=(305, 37)).astype(np.float64)
        self.bias = rng.normal(scale=.01, size=37).astype(np.float64)

    def test_direct_folded_correction_and_probability_parity(self):
        direct = parity.nested_direct(self.remote, self.local, self.buckets,
                                      self.coefficients, self.bias)
        folded = parity.nested_folded(self.remote, self.local, self.buckets,
                                      self.coefficients, self.bias)
        self.assertLessEqual(parity.max_error(direct, folded), parity.CORRECTION_LIMIT)
        baseline = np.zeros_like(direct)
        p_direct = parity.normalized_probabilities(baseline, direct)
        p_folded = parity.normalized_probabilities(baseline, folded)
        self.assertLessEqual(parity.max_error(p_direct, p_folded), parity.PROBABILITY_LIMIT)
        self.assertLessEqual(float(np.max(np.abs(p_direct.sum(-1) - 1))), parity.PROBABILITY_LIMIT)

    def test_static_direct_cache_and_intentionally_wrong_control(self):
        rng = np.random.default_rng(91)
        coefficients = rng.normal(scale=.002, size=(9, 32, 37))
        biases = rng.normal(scale=.01, size=(9, 37))
        direct = parity.static_direct(self.remote, self.buckets, coefficients, biases)
        cached = parity.static_cached(self.remote, self.buckets, coefficients, biases)
        self.assertLessEqual(parity.max_error(direct, cached), parity.CORRECTION_LIMIT)
        cross = (self.remote[:, :, None] * self.local[:, None, :]).transpose(0, 2, 1).reshape(64, 256)
        design = np.concatenate((self.remote, self.local, np.eye(9)[self.buckets], cross), axis=1)
        wrong = (design @ self.coefficients + self.bias).astype(np.float32)
        correct = parity.nested_direct(self.remote, self.local, self.buckets,
                                       self.coefficients, self.bias)
        self.assertGreater(parity.max_error(correct, wrong), parity.CORRECTION_LIMIT)

    def test_production_position_to_bucket_alignment(self):
        token_bytes = [b"x"] * 191
        token_bytes[127] = b"!"
        token_bytes[134] = b" "
        token_bytes[158] = b"\xff"
        actual = parity.bucket_rows(token_bytes)
        self.assertEqual(actual.shape, (64,))
        self.assertEqual(actual[0], 0)
        self.assertEqual(actual[1], 1)
        self.assertEqual(actual[7], 2)
        self.assertEqual(actual[15], 3)
        self.assertEqual(actual[31], 5)
        self.assertEqual(actual[63], 7)
        with self.assertRaises(ValueError):
            parity.bucket_rows(token_bytes[:190])


if __name__ == "__main__":
    unittest.main()
