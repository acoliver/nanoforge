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
                self.assertIn('"measurement_claims": 1', record)
                with self.assertRaises(FileExistsError):
                    split._claim_attempt()


if __name__ == '__main__':
    unittest.main()
