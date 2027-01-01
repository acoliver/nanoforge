import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from count_unigram_committed256_split import (
    _token_digest,
    filter_candidates,
    select_first,
)


class Committed256SplitTests(unittest.TestCase):
    def setUp(self):
        self.census_text = set()
        self.selected_text = set()
        self.selected_tokens = set()

    def filter(self, rows, excluded_text=(), excluded_tokens=()):
        return filter_candidates(rows, set(excluded_text), set(excluded_tokens),
                                 self.census_text, self.selected_text,
                                 self.selected_tokens)

    def test_short_text_enters_census_but_never_gets_token_identity_or_selection(self):
        short = ('short document', [1, 2, 3])
        eligible = self.filter([short, ('long document', list(range(65)))])
        self.assertIn(hashlib.sha256(b'short document').hexdigest(), self.census_text)
        self.assertEqual(len(self.census_text), 2)
        self.assertEqual([row[0] for row in eligible], [1])
        self.assertEqual(len(eligible[0][4]), 64)

    def test_duplicate_text_and_token_prefixes_are_filtered_before_selection(self):
        base = list(range(65))
        rows = [('first text', base), ('first text', base),
                ('different text, same prefix', base + [9]),
                ('second identity', list(reversed(base)))]
        eligible = self.filter(rows)
        self.assertEqual([row[0] for row in eligible], [0, 3])
        selected = select_first(eligible, 2, self.selected_text, self.selected_tokens)
        self.assertEqual([row[0] for row in selected], [0, 3])

    def test_either_exclusion_identity_rejects_candidate_and_text_is_censused(self):
        first_ids = list(range(65))
        second_ids = list(reversed(range(65)))
        rows = [('text-overlap', first_ids), ('token-overlap', second_ids)]
        excluded = self.filter(rows, {hashlib.sha256(b'text-overlap').hexdigest()},
                               {_token_digest(second_ids)})
        self.assertEqual(excluded, [])
        self.assertEqual(len(self.census_text), 2)

    def test_invalid_bounds_and_selection_bounds_fail(self):
        with self.assertRaisesRegex(ValueError, 'out of bounds'):
            self.filter([('bad token', [32768] * 65)])
        with self.assertRaisesRegex(ValueError, 'positive'):
            select_first([], 0, self.selected_text, self.selected_tokens)
        with self.assertRaisesRegex(ValueError, 'needed 2'):
            select_first([], 2, self.selected_text, self.selected_tokens)

    def test_cross_split_overlap_fails_without_mutating_selection(self):
        rows = [('train', list(range(65))), ('heldout', list(range(64, -1, -1)))]
        train = self.filter(rows[:1])
        select_first(train, 1, self.selected_text, self.selected_tokens)
        heldout = self.filter(rows[1:])
        self.assertEqual(len(heldout), 1)
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            select_first(heldout + [train[0]], 2, self.selected_text, self.selected_tokens)
        self.assertEqual(len(self.selected_text), 1)


if __name__ == '__main__':
    unittest.main()
