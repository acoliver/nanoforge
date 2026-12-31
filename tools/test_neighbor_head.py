import unittest

import numpy as np
import torch

from neighbor_head import calibrated_mix, fit_coefficients, frozen_head_probabilities, rank_support


class FrozenHeadTests(unittest.TestCase):
    def test_fit_reconstructs_inside_simplex_hull(self):
        design = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        weights = fit_coefficients(design, np.array([0.25, 0.75]), ridge=0.0)
        np.testing.assert_allclose(weights, [0.25, 0.75, 0.0], atol=1e-6)
        self.assertTrue(np.all(weights >= 0))
        self.assertAlmostEqual(float(weights.sum()), 1.0)

    def test_support_ranking_is_stable_and_limited(self):
        eligible, support = rank_support([2, 1, 2, 3], [2, 5, 4, 3], 5, limit=2)
        self.assertEqual(eligible.tolist(), [2, 1])
        self.assertEqual(support.tolist(), [0.0, 5.0, 6.0, 3.0, 0.0])

    def test_frozen_head_matches_rms_softcap_full_softmax(self):
        model = torch.nn.Module()
        model.lm_head = torch.nn.Linear(3, 5, bias=False)
        with torch.no_grad():
            model.lm_head.weight.copy_(torch.arange(15).reshape(5, 3) / 10)
        vectors = torch.tensor([[1.0, -2.0, 0.5], [0.25, 0.5, -1.0]])
        actual = frozen_head_probabilities(model, vectors, vocab=4, chunk_size=1)
        normalized = torch.nn.functional.rms_norm(vectors, (3,))
        logits = model.lm_head(normalized).float()[:, :4]
        expected = torch.softmax(15 * torch.tanh(logits / 15), dim=-1).detach().numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(actual.sum(-1), 1.0, atol=2e-6)

    def test_fp32_sum_error_crosses_unchanged_full_support_tolerance(self):
        vocab = 32768
        logits = torch.randn(256, vocab, generator=torch.Generator().manual_seed(2)) * 5
        logits = 15 * torch.tanh(logits / 15)
        fp32 = torch.softmax(logits, dim=-1).numpy()
        self.assertGreater(int((np.abs(fp32.sum(axis=1) - 1.0) > 2e-6).sum()), 0)
        fp64 = torch.softmax(logits.double(), dim=-1).numpy()
        self.assertTrue(np.all(fp64 > 0))
        np.testing.assert_allclose(fp64.sum(axis=1), 1.0, atol=2e-6)

    def test_full_vocabulary_adapter_preserves_mass_in_fp64(self):
        vocab = 32768
        model = torch.nn.Module()
        model.lm_head = torch.nn.Linear(4, vocab, bias=False)
        torch.manual_seed(219)
        with torch.no_grad():
            model.lm_head.weight.normal_(std=2.0)
        vectors = torch.randn(64, 4)
        probabilities = frozen_head_probabilities(model, vectors, vocab, chunk_size=32)
        self.assertEqual(probabilities.shape, (64, vocab))
        self.assertEqual(probabilities.dtype, np.float64)
        self.assertTrue(np.all(probabilities > 0))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=2e-6)

    def test_calibrated_interpolation_requires_normalized_full_support(self):
        result = calibrated_mix(np.array([0.8, 0.2]), np.array([0.1, 0.9]), 0.25)
        np.testing.assert_allclose(result, [0.625, 0.375])
        with self.assertRaises(ValueError):
            calibrated_mix(np.array([0.8, 0.1]), np.array([0.1, 0.9]), 0.25)


if __name__ == "__main__":
    unittest.main()
