#!/usr/bin/env python3
import unittest

import numpy as np

from neighbor_fit import build_candidate_rows, fit_coefficients, mix_probabilities


class NeighborFitTests(unittest.TestCase):
    def test_simplex_fit_and_full_support_controls(self):
        embedding = np.asarray([[1, 0], [0.9, 0.1], [0, 1], [-1, 0]], dtype=float)
        source = np.asarray([0, 0, 1, 1, 2, 2, 3, 3])
        target = np.asarray([1, 2, 0, 2, 1, 3, 0, 1])
        counts = np.asarray([4, 1, 2, 2, 3, 1, 1, 4], dtype=float)
        models, coefficients = build_candidate_rows(embedding, source, target, counts, 4, ridge=0.01, k=2)
        self.assertEqual(set(models), {"counts", "fit", "ridge", "similarity", "shuffle"})
        self.assertEqual(len(coefficients), 4)
        for model in models.values():
            for prefix in range(4):
                self.assertAlmostEqual(sum(model.probability(prefix, token) for token in range(4)), 1.0)
                self.assertGreater(model.probability(prefix, 3), 0.0)
        self.assertTrue(all(abs(row["sum"] - 1.0) < 1e-9 for row in coefficients.values()))
        self.assertTrue(all(abs(row["ridge_sum"] - 1.0) < 1e-9 for row in coefficients.values()))

    def test_mixture_rejects_missing_probability_mass(self):
        dense = np.asarray([0.7, 0.3])
        proposal = np.asarray([0.2, 0.8])
        self.assertTrue(np.allclose(mix_probabilities(dense, proposal, 0.25), [0.575, 0.425]))
        with self.assertRaises(ValueError):
            mix_probabilities(dense, np.asarray([0.2, 0.2]), 0.25)

    def test_ridge_fit_returns_simplex(self):
        design = np.asarray([[1, 0], [0, 1], [1, 1]], dtype=float)
        coeff = fit_coefficients(design, np.asarray([0.25, 0.75]), ridge=0.01)
        self.assertTrue(np.all(coeff >= 0))
        self.assertAlmostEqual(float(coeff.sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
