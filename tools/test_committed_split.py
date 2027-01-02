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

    def test_actual_committed_inventory_reserves_known_history(self):
        seeds, selectors = split._inventory()
        for seed in (76801, 76802, 76803, 77901, 77902, 77903, 713041, 713044, 713051):
            self.assertIn(seed, seeds)
        for group in (20, 21, 29, 32, 33, 37, 42, 43, 44, 45, 46, 47, 52, 53):
            self.assertIn(('shard_00001.parquet', group), selectors)
        self.assertIn(('shard_06542.parquet', 54), selectors)
        self.assertNotIn(('shard_00001.parquet', 54), selectors)
        conflict = split._assignment_conflicts(
            {78101, 78102, 78103},
            {('shard_00001.parquet', 54), ('shard_00001.parquet', 55)}, seeds, selectors)
        self.assertEqual(conflict, ([], []))

    def test_fixture_records_genuine_reuse(self):
        seeds, selectors = split._assignment_conflicts(
            {76801, 78101}, {('shard_00001.parquet', 45), ('shard_00001.parquet', 54)},
            {76801}, {('shard_00001.parquet', 45)})
        self.assertEqual(seeds, [76801])
        self.assertEqual(selectors, [('shard_00001.parquet', 45)])

    def test_missing_prerequisite_prevents_claim_and_data_access(self):
        with (mock.patch.dict(split.os.environ, {}, clear=True),
              mock.patch.object(split, '_claim_attempt') as claim,
              mock.patch.object(split, '_make_manifest') as read_data):
            with self.assertRaisesRegex(RuntimeError, 'NANOFORGE_DATA_ROOT'):
                split.eligibility_preflight()
        claim.assert_not_called()
        read_data.assert_not_called()

    def test_closed_study_reproduces_prerequisite_reads_before_attempt_claim(self):
        events = []

        def prerequisites():
            events.extend(('ledger', 'external_register'))
            return set(), set()

        def claim():
            events.append('attempt_claim')
            return 'synthetic-attempt-digest'

        with (mock.patch.object(split, '_eligibility_prerequisites', side_effect=prerequisites),
              mock.patch.object(split, '_claim_attempt', side_effect=claim),
              mock.patch.object(split, '_check_memory_limit', return_value=0),
              mock.patch.object(split, '_make_manifest', side_effect=RuntimeError('synthetic stop'))):
            with self.assertRaisesRegex(RuntimeError, 'synthetic stop'):
                split.eligibility_preflight()

        self.assertEqual(events, ['ledger', 'external_register', 'attempt_claim'])
        self.assertGreater(events.index('attempt_claim'), events.index('ledger'))

    def test_future_order_claims_before_protected_reads(self):
        events = []

        def future_eligibility(claim):
            events.append('environmental_check')
            claim()
            events.extend(('ledger', 'external_register', 'corpus', 'tokenizer'))

        future_eligibility(lambda: events.append('attempt_claim'))
        self.assertEqual(events, ['environmental_check', 'attempt_claim', 'ledger',
                                  'external_register', 'corpus', 'tokenizer'])

    def test_duplicate_claim_stops_before_any_protected_read(self):
        events = []

        def future_eligibility(claim):
            events.append('environmental_check')
            claim()
            events.extend(('ledger', 'external_register', 'corpus', 'tokenizer'))

        def duplicate_claim():
            events.append('attempt_claim')
            raise FileExistsError('synthetic existing claim')

        with self.assertRaisesRegex(FileExistsError, 'synthetic existing claim'):
            future_eligibility(duplicate_claim)
        self.assertEqual(events, ['environmental_check', 'attempt_claim'])

    def test_missing_driver_readiness_prevents_claim_and_data_access(self):
        with (mock.patch.dict(split.os.environ, {'NANOFORGE_DATA_ROOT':'/unused',
                                                 'NANOFORGE_HOLDOUT_DIR':'/unused'}),
              mock.patch.object(split.importlib.util, 'spec_from_file_location', return_value=None),
              mock.patch.object(split, '_claim_attempt') as claim,
              mock.patch.object(split, '_make_manifest') as read_data):
            with self.assertRaisesRegex(RuntimeError, 'cannot be loaded'):
                split.eligibility_preflight()
        claim.assert_not_called()
        read_data.assert_not_called()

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
