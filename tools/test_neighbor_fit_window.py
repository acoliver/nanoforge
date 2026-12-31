#!/usr/bin/env python3
import unittest

import numpy as np
import torch

from neighbor_fit_window import parser, score_documents


class SyntheticModel:
    class Config:
        sequence_len = 2

    config = Config()

    def __call__(self, tokens):
        return torch.zeros((1, tokens.shape[1], 4), device=tokens.device)


class NeighborFitWindowTests(unittest.TestCase):
    def test_parser_accepts_synthetic_preflight(self):
        self.assertTrue(parser().parse_args(["--preflight"]).preflight)

    def test_final_single_target_window_is_scored_once(self):
        result = score_documents(SyntheticModel(), [("doc", [0, 1, 2, 3])],
                                 np.ones(4, dtype=np.int64), torch.device("cpu"))
        self.assertEqual(result["target"].tolist(), [1, 2, 3])
        self.assertEqual(result["prefix"].tolist(), [0, 1, 2])
        self.assertEqual(len(result["base"]), 3)
        self.assertTrue(np.isfinite(result["base"]).all())

    def test_two_token_document_uses_causal_first_logit(self):
        result = score_documents(SyntheticModel(), [("short", [0, 1])],
                                 np.ones(4, dtype=np.int64), torch.device("cpu"))
        self.assertEqual(result["target"].tolist(), [1])
        self.assertEqual(result["prefix"].tolist(), [0])


if __name__ == "__main__":
    unittest.main()
