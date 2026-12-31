#!/usr/bin/env python3
import unittest

import numpy as np
import torch

from neighbor_fit_fresh import fit_coefficients, mix_probabilities, parser, score_documents


class SyntheticModel:
    class Config:
        sequence_len = 8

    config = Config()

    def __call__(self, tokens):
        return torch.zeros((1, tokens.shape[1], 4), device=tokens.device)


class NeighborFitFreshTests(unittest.TestCase):
    def test_parser_accepts_preflight(self):
        self.assertTrue(parser().parse_args(["--preflight"]).preflight)

    def test_full_scoring_adapter_uses_inference_mode(self):
        model = SyntheticModel()
        result = score_documents(model, [("doc", [0, 1, 2])], np.ones(4, dtype=np.int64), torch.device("cpu"))
        self.assertEqual(result["target"].tolist(), [1, 2])
        self.assertTrue(np.isfinite(result["base"]).all())

    def test_simplex_and_mass_controls(self):
        design = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        weights = fit_coefficients(design, np.asarray([0.25, 0.75]))
        self.assertTrue(np.all(weights >= 0))
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertTrue(np.allclose(mix_probabilities(np.array([0.7, 0.3]), np.array([0.2, 0.8]), 0.25),
                                    [0.575, 0.425]))
        with self.assertRaises(ValueError):
            mix_probabilities(np.array([0.7, 0.3]), np.array([0.2, 0.2]), 0.25)


if __name__ == "__main__":
    unittest.main()
