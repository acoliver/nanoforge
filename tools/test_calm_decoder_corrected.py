import unittest

import numpy as np

from calm_decoder_corrected import (
    ae_speculative_generate,
    generate_concept,
    token_speculative_generate,
)


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def item(self):
        return self.value.item()

    def __getitem__(self, key):
        return Tensor(self.value[key])


class MX:
    @staticmethod
    def array(value):
        return Tensor(value)

    @staticmethod
    def argmax(value, axis=None):
        return Tensor(np.argmax(value.value, axis=axis))


class ConceptOracle:
    def __init__(self, targets):
        self.targets = targets
        self.inputs = []

    def forward_train(self, ids):
        values = ids.value[0].tolist()
        self.inputs.append(values)
        logits = np.zeros((1, len(values), 32))
        for row in range(len(values)):
            logits[0, row, self.targets[row]] = 1
        return Tensor(logits), None, None, None


class Oracle:
    def __init__(self, sequence):
        self.sequence = sequence
        self.calls = 0

    def next_token(self, prefix):
        self.calls += 1
        return self.sequence[len(prefix)]


class Draft:
    def __init__(self, tokens):
        self.tokens = tokens

    def propose(self, prefix, k):
        start = len(prefix)
        return self.tokens[start:start + k]


class CorrectedDecoderTests(unittest.TestCase):
    def test_concept_rows_match_training_targets_and_right_padding_offsets(self):
        model = ConceptOracle([10, 11, 12, 13, 14, 15, 16, 17])
        self.assertEqual(generate_concept(model, MX, [1, 10, 11], 2, 2, 4), [12, 13])
        self.assertEqual(model.inputs, [[1, 10, 11, 0], [1, 10, 11, 12]])
        self.assertEqual(generate_concept(model, MX, [1, 2, 7], 3, 2, 4), [])

    def test_first_rejection_emits_corrections_and_bad_drafts_remain_exact(self):
        verifier = Oracle([1, 10, 11, 12, 13, 2, 99])
        output, stats = token_speculative_generate(verifier, Draft([0] * 20), [1], 5, 2, 4)
        self.assertEqual(output, [10, 11, 12, 13, 2])
        self.assertEqual(stats["corrections"], 5)
        self.assertEqual(stats["verified_matches"], 0)
        self.assertEqual(stats["emissions"], 5)

    def test_later_rejection_stops_at_eos_and_counts_matches(self):
        verifier = Oracle([1, 10, 11, 12, 13, 14, 15, 16, 17])
        output, stats = token_speculative_generate(
            verifier, Draft([0, 10, 11, 99, 99, 99, 99, 99, 99]), [1], 5, 2, 4
        )
        self.assertEqual(output, [10, 11, 12, 13, 14])
        self.assertEqual(stats["verified_matches"], 2)
        self.assertEqual(stats["corrections"], 3)

    def test_full_acceptance_bonus_and_emission_truncation(self):
        verifier = Oracle([1, 10, 11, 12, 13, 14, 15, 16])
        output, stats = ae_speculative_generate(
            verifier, Draft([0, 10, 11, 12, 13, 14]), [1], 4, 2, 3
        )
        self.assertEqual(output, [10, 11, 12, 13])
        self.assertEqual(stats["verified_matches"], 3)
        self.assertEqual(stats["bonuses"], 1)
        self.assertEqual(stats["emissions"], 4)
        self.assertEqual(stats["truncated"], 0)

    def test_truncation_counts_verified_candidates_not_emitted_tokens(self):
        verifier = Oracle([1, 10, 11, 12, 13, 14])
        output, stats = ae_speculative_generate(
            verifier, Draft([0, 10, 11, 12, 13]), [1], 2, 2, 3
        )
        self.assertEqual(output, [10, 11])
        self.assertEqual(stats["proposals"], 3)
        self.assertEqual(stats["verified_matches"], 3)
        self.assertEqual(stats["bonuses"], 1)
        self.assertEqual(stats["emissions"], 2)
        self.assertEqual(stats["truncated"], 2)

    def test_initial_prompt_eos_and_first_target_rejection(self):
        verifier = Oracle([1, 2, 4, 5])
        output, stats = ae_speculative_generate(verifier, Draft([0, 4, 4]), [1], 4, 2, 3)
        self.assertEqual(output, [2])
        self.assertEqual(stats["corrections"], 1)
        self.assertEqual(stats["emissions"], 1)


if __name__ == "__main__":
    unittest.main()
