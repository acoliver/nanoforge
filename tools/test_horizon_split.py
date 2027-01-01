"""Synthetic tests for eligibility identity and signed artifact verification."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from horizon_split import (
    _verify_signing_key,
    TOKEN_WIDTH,
    canonical_json,
    document_identity,
    unique_by_both,
    verify_ed25519,
)


class HorizonSplitTests(unittest.TestCase):
    def test_signing_requires_a_preprovisioned_key_pair(self):
        with tempfile.TemporaryDirectory() as scratch:
            private = Path(scratch) / 'missing.key'
            public = Path(scratch) / 'missing.pub'
            with patch('horizon_split.PRIVATE_KEY', private), patch('horizon_split.PUBLIC_KEY', public):
                with self.assertRaisesRegex(RuntimeError, 'pre-provisioned external'):
                    _verify_signing_key()
            self.assertFalse(private.exists())
            self.assertFalse(public.exists())

    def test_text_and_token_id_deduplication(self):
        ids_a = list(range(TOKEN_WIDTH))
        ids_b = list(range(1, TOKEN_WIDTH + 1))
        rows = unique_by_both([
            ('first synthetic document', ids_a),
            ('first synthetic document', ids_b),
            ('different synthetic document', ids_a),
            ('third synthetic document', ids_b),
        ])
        self.assertEqual([row[0] for row in rows], [0])
        self.assertEqual(rows[0][3:], document_identity('first synthetic document', ids_a))

    def test_short_and_out_of_range_tokens_fail(self):
        with self.assertRaisesRegex(ValueError, 'exactly 65'):
            unique_by_both([('short synthetic text', [1, 2])])
        with self.assertRaisesRegex(ValueError, 'valid token IDs'):
            unique_by_both([('bad synthetic text', [32768] * TOKEN_WIDTH)])

    def test_ed25519_signature_binds_payload(self):
        public_hex = 'd75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a'
        signature_hex = (
            'e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155'
            '5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b'
        )
        verify_ed25519(b'', signature_hex, public_hex)
        with self.assertRaisesRegex(RuntimeError, 'signature verification failed'):
            verify_ed25519(b'changed', signature_hex, public_hex)


if __name__ == '__main__':
    unittest.main()
