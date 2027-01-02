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
            'study_id': 'count-unigram-committed256', 'approved': True,
            'independent': True, 'reviewer': 'independent-reviewer', 'author': 'author',
            'manifest_sha256': hashlib.sha256(payload).hexdigest(),
        }
        split.validate_approval(approval, payload)

    def test_approval_rejects_changed_manifest_digest(self):
        approval = {
            'study_id': 'count-unigram-committed256', 'approved': True,
            'independent': True, 'reviewer': 'independent-reviewer', 'author': 'author',
            'manifest_sha256': '0' * 64,
        }
        with self.assertRaisesRegex(RuntimeError, 'exact ordered manifest SHA256'):
            split.validate_approval(approval, b'synthetic manifest')

    def test_approval_rejects_unsigned_or_incomplete_review(self):
        approval = {
            'study_id': 'count-unigram-committed256', 'approved': False,
            'independent': True, 'reviewer': 'reviewer', 'author': 'author',
            'manifest_sha256': hashlib.sha256(b'x').hexdigest(),
        }
        with self.assertRaisesRegex(RuntimeError, 'has not approved'):
            split.validate_approval(approval, b'x')
        approval.update(approved=True, reviewer='reviewer', author='reviewer')
        with self.assertRaisesRegex(RuntimeError, 'reviewer must differ from author'):
            split.validate_approval(approval, b'x')
        approval['author'] = 'author'
        approval['independent'] = False
        with self.assertRaisesRegex(RuntimeError, 'has not approved'):
            split.validate_approval(approval, b'x')
        approval['approved'] = True
        approval['independent'] = True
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


    def test_assignment_scanner_preserves_shard_identity_and_formats(self):
        seeds, selectors = split._scan_assignment_text(
            'shard_00001.parquet seeds = [78101,\n 78102, 78103]\n'
            'selectors: [row_group: 54, row-group 55, groups 56:58]')
        self.assertEqual(seeds, {78101, 78102, 78103})
        self.assertEqual(selectors, {('shard_00001.parquet', group) for group in range(54, 59)})
        _, unrelated = split._scan_assignment_text('shard_06542.parquet groups 54, 55')
        self.assertEqual(unrelated, {('shard_06542.parquet', 54), ('shard_06542.parquet', 55)})

    def test_assignment_conflict_distinguishes_provenance_excluded_self(self):
        own = {('shard_00001.parquet', 54), ('shard_00001.parquet', 55)}
        self.assertEqual(split._assignment_conflicts({78101}, own, set(), set()), ([], []))
        self.assertEqual(split._assignment_conflicts(
            {78101}, own, {78101}, {('shard_00001.parquet', 55)}),
            ([78101], [('shard_00001.parquet', 55)]))

    def test_actual_inventory_includes_history_without_subtracting_self(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inventory_dir = root / 'studies/count-unigram-committed256'
            inventory_dir.mkdir(parents=True)
            historical = root / 'historical.md'
            historical.write_text('shard_00001.parquet groups 55\nseeds: 78101', encoding='utf-8')
            source = {
                'path': 'historical.md', 'provenance': 'historical-source',
                'sha256': split.file_sha(historical),
            }
            data = {
                'schema': 'nanoforge-reviewed-assignment-inventory-v1',
                'reviewed_sources': [
                    {'path': 'self.py', 'excluded_from_prior': True,
                     'seeds': [78101], 'selectors': [{'shard': 'shard_00001.parquet', 'row_group': 54}]},
                    source,
                    {'path': 'failed.json', 'included_in_prior': True,
                     'seeds': [78103], 'selectors': [
                         {'shard': 'shard_06542.parquet', 'row_group': 55}]},
                ],
            }
            (inventory_dir / 'assignment-inventory.json').write_text(
                split.canonical(data).decode('utf-8'), encoding='utf-8')
            register = root / 'register.md'
            register.write_text('shard_06542.parquet row group 54', encoding='utf-8')
            with mock.patch.object(split, 'ROOT', root), mock.patch.object(split, 'REGISTER', register):
                seeds, selectors = split._inventory()
            self.assertIn(78101, seeds)
            self.assertIn(78103, seeds)
            self.assertIn(('shard_00001.parquet', 55), selectors)
            self.assertIn(('shard_06542.parquet', 55), selectors)
            self.assertIn(('shard_06542.parquet', 54), selectors)
            self.assertNotIn(('shard_00001.parquet', 54), selectors)
            conflicts = split._assignment_conflicts(
                {78101}, {('shard_00001.parquet', 54), ('shard_00001.parquet', 55)},
                seeds, selectors)
            self.assertEqual(conflicts,
                             ([78101], [('shard_00001.parquet', 55)]))

    def test_approved_manifest_cannot_skip_first_eligible_row(self):
        approved = {
            'ordered_identities': {'train': [{'row_index': 1}]},
            'candidate_prefix': {'train': [{'row_index': 0, 'accepted': True},
                                           {'row_index': 1, 'accepted': True}]},
            'census': {}, 'candidate_census_coverage': {}, 'inventory': {},
            'census_fingerprints': {},
        }
        recomputed = dict(approved)
        recomputed['ordered_identities'] = {'train': [{'row_index': 0}]}
        with self.assertRaisesRegex(RuntimeError, 'ordered_identities'):
            split._validate_deterministic_selection(approved, recomputed)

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
