import unittest

from calm_decoder_cache_reference import (
    Cache,
    ScriptedDraft,
    SequenceVerifier,
    full_prefix_greedy,
    persistent_speculative_generate,
)


class PersistentCacheReferenceTests(unittest.TestCase):
    def run_case(self, path, sequence, proposals, limit, width=3, eos=2):
        prompt = [1]
        expected = full_prefix_greedy(sequence, prompt, limit, eos)
        verifier = SequenceVerifier(sequence)
        draft = ScriptedDraft(proposals)
        output, stats, caches = persistent_speculative_generate(
            verifier, draft, prompt, limit, eos, width, path
        )
        self.assertEqual(output, expected)
        self.assertEqual(stats["emissions"], len(expected))
        self.assertLessEqual(stats["matches"], stats["proposals"])
        self.assertEqual(stats["verifier_calls"], verifier.calls)
        self.assertEqual(stats["proposals"], draft.proposed)
        self.assertEqual(len(caches), 2 if path == "token" else 1)
        for cache in caches:
            self.assertEqual(cache.tokens, prompt + output)
            self.assertEqual(cache.tokens, cache.expected_mutations)
        return output, stats

    def test_token_and_ae_first_rejection_then_multiple_rounds(self):
        for path in ("token", "ae"):
            with self.subTest(path=path):
                output, stats = self.run_case(
                    path, [1, 10, 11, 12, 13, 14, 15],
                    [90, 11, 12, 13, 14, 15], 6, width=3,
                )
                self.assertEqual(output, [10, 11, 12, 13, 14, 15])
                self.assertGreater(stats["rounds"], 1)
                self.assertEqual(stats["corrections"], 1)

    def test_later_rejection_and_correction_accounting(self):
        for path in ("token", "ae"):
            with self.subTest(path=path):
                _, stats = self.run_case(
                    path, [1, 10, 11, 12, 13, 14, 15],
                    [10, 11, 99, 99, 99, 99, 99], 3, width=3,
                )
                self.assertEqual(stats["matches"], 2)
                self.assertEqual(stats["corrections"], 1)
                self.assertEqual(stats["bonuses"], 0)

    def test_bonus_truncation_and_eos(self):
        for path in ("token", "ae"):
            with self.subTest(path=path, case="bonus"):
                _, stats = self.run_case(
                    path, [1, 10, 11, 12, 13, 14],
                    [10, 11, 12, 13, 14], 4, width=3,
                )
                self.assertEqual(stats["bonuses"], 1)
                self.assertEqual(stats["matches"], 3)
            with self.subTest(path=path, case="truncation"):
                _, stats = self.run_case(
                    path, [1, 10, 11, 12, 13],
                    [10, 11, 12, 13], 2, width=3,
                )
                self.assertEqual(stats["truncated"], 1)
                self.assertEqual(stats["bonuses"], 0)
            with self.subTest(path=path, case="eos"):
                out, stats = self.run_case(
                    path, [1, 10, 2, 88], [10, 2, 99, 99], 8, width=3,
                )
                self.assertEqual(out, [10, 2])
                self.assertEqual(stats["bonuses"], 0)

    def test_broken_rollback_witness_is_detected_by_cache_invariant(self):
        cache = Cache([1], broken_rollback=True)
        cache.append([90, 91])
        cache.rollback(1)
        with self.assertRaises(AssertionError):
            cache.assert_prefix([1, 90])
        self.assertEqual(cache.tokens, [1, 90, 91])


if __name__ == "__main__":
    unittest.main()
