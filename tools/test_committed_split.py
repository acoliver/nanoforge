import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import committed_split as split


class CommittedSplitApprovalTests(unittest.TestCase):
    def test_approval_binds_exact_manifest_bytes(self):
        payload = b'{"ordered_identities":[1,2]}\n'
        approval = {
            'study_id': 'count-unigram-committed256',
            'approved': True,
            'reviewer': 'independent-reviewer',
            'manifest_sha256': hashlib.sha256(payload).hexdigest(),
        }
        split.validate_approval(approval, payload)

    def test_approval_rejects_changed_manifest_digest(self):
        approval = {
            'study_id': 'count-unigram-committed256', 'approved': True,
            'reviewer': 'independent-reviewer', 'manifest_sha256': '0' * 64,
        }
        with self.assertRaisesRegex(RuntimeError, 'exact ordered manifest SHA256'):
            split.validate_approval(approval, b'synthetic manifest')

    def test_approval_rejects_unsigned_or_incomplete_review(self):
        approval = {
            'study_id': 'count-unigram-committed256', 'approved': False,
            'reviewer': 'reviewer', 'manifest_sha256': hashlib.sha256(b'x').hexdigest(),
        }
        with self.assertRaisesRegex(RuntimeError, 'has not approved'):
            split.validate_approval(approval, b'x')
        approval['approved'] = True
        approval['reviewer'] = ' '
        with self.assertRaisesRegex(RuntimeError, 'reviewer identity'):
            split.validate_approval(approval, b'x')

    def test_synthetic_cpu_tensor_contract(self):
        train = torch.arange(512 * 65, dtype=torch.long).reshape(512, 65) % 32768
        evaluate = torch.arange(256 * 65, dtype=torch.long).reshape(256, 65) % 32768
        token_bytes = torch.ones(32768, dtype=torch.long)
        token_bytes[-9:] = 0
        actual = split.validate_split_tensors(train, evaluate, token_bytes)
        self.assertIs(actual[0], train)
        self.assertIs(actual[1], evaluate)
        self.assertIs(actual[2], token_bytes)

    def test_tensor_contract_rejects_wrong_shape_and_token_bounds(self):
        train = torch.zeros((512, 65), dtype=torch.long)
        evaluate = torch.zeros((256, 65), dtype=torch.long)
        token_bytes = torch.ones(32768, dtype=torch.long)
        with self.assertRaisesRegex(RuntimeError, 'shape'):
            split.validate_split_tensors(train[:511], evaluate, token_bytes)
        train[0, 0] = 32768
        with self.assertRaisesRegex(RuntimeError, 'outside the vocabulary'):
            split.validate_split_tensors(train, evaluate, token_bytes)

    def test_exclusive_attempt_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(split, 'HOLDOUT', root), \
                    mock.patch.object(split, 'ATTEMPT', root / 'attempt.json'), \
                    mock.patch.object(split, '_git', return_value='abc123'):
                split._claim_attempt()
                record = (root / 'attempt.json').read_text(encoding='utf-8')
                self.assertNotIn('measurement_claims', record)
                with self.assertRaises(FileExistsError):
                    split._claim_attempt()


    def test_assignment_scanner_handles_multiline_ranges_and_spellings(self):
        seeds, groups = split._scan_assignment_text(
            'seeds = [78101,\n 78102, 78103]\nselectors: [row_group: 54, row-group 55, groups 56:58]')
        self.assertEqual(seeds, {78101, 78102, 78103})
        self.assertEqual(groups, {54, 55, 56, 57, 58})

    def test_assignment_conflict_distinguishes_self_from_prior(self):
        self.assertEqual(split._assignment_conflicts({78101}, {54, 55}, set(), set()), ([], []))
        self.assertEqual(split._assignment_conflicts({78101}, {54, 55}, {78101}, {55}), ([78101], [55]))

    def test_candidate_skips_and_insufficient_prefix_fail(self):
        rows = [('short', [1, 2]), ('prior', [3, 4, 5, 6]),
                ('fresh', [7, 8, 9, 10]), ('fresh-copy', [7, 8, 9, 10])]
        prior = split.sha(split.canonical([3, 4, 5, 6]))
        eligible = split.filter_candidates(rows, set(), {prior}, set(), set(), set(), width=4)
        self.assertEqual([row[0] for row in eligible], [2])
        with self.assertRaisesRegex(ValueError, 'needed 2 eligible rows'):
            split.select_first(eligible, 2, set(), set())

    def test_memory_limit_fails_closed(self):
        usage = type('Usage', (), {'ru_maxrss': 65 * (1 << 30)})()
        with mock.patch.object(split.resource, 'getrusage', return_value=usage):
            with mock.patch.object(split.sys, 'platform', 'darwin'):
                with self.assertRaisesRegex(RuntimeError, '64-GiB'):
                    split._check_memory_limit()


if __name__ == '__main__':
    unittest.main()
