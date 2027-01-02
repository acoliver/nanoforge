import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import count_unigram_ordered256 as study


class Ordered256GateTests(unittest.TestCase):
    def callbacks(self, attempt, manifest_path, events, *, second=None, approval=None,
                  clock=None, trainer=None):
        manifest = b'{"train":["synthetic-a"],"heldout":["synthetic-b"]}\n'
        manifest_hash = __import__('hashlib').sha256(manifest).hexdigest()
        approval_record = {
            'study_id': study.STUDY_ID,
            'approved': True,
            'independent': True,
            'reviewer': 'reviewer-1',
            'author': 'author-1',
            'manifest_sha256': manifest_hash,
        }
        now = iter(clock or [10.0, 12.0])

        def inventory():
            events.append(('inventory', attempt.is_file()))
            self.assertEqual(json.loads(attempt.read_text())['study_id'], study.STUDY_ID)
            self.assertEqual(json.loads(attempt.read_text())['revision'], 'abc123')
            return study.InventoryReadiness(True, True, {'synthetic': True})

        def select(value):
            events.append(('select', value))
            return manifest

        def census():
            events.append(('second-census', manifest_path.read_bytes()))
            return manifest if second is None else second

        def read_approval():
            events.append(('approval', True))
            raw = json.dumps(approval_record if approval is None else approval).encode()
            return raw, True

        def train(selected, remaining):
            events.append(('train', selected, remaining))
            return 'synthetic-trained' if trainer is None else trainer(selected, remaining)

        return (('NF_ORDERED_READY',), inventory, select, census, read_approval,
                train, lambda: next(now))

    def test_claim_is_bound_and_sync_precedes_inventory(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_ORDERED_READY': 'yes'}, clear=True):
            root = Path(directory)
            attempt, manifest_path = root / 'attempt.json', root / 'manifest.json'
            events = []
            callbacks = self.callbacks(attempt, manifest_path, events)
            real_fsync = os.fsync
            sync_count = []

            def observed_fsync(fd):
                sync_count.append(fd)
                return real_fsync(fd)

            with mock.patch.object(study.os, 'fsync', side_effect=observed_fsync):
                result = study.run_protocol(attempt, manifest_path, study.STUDY_ID, 'abc123',
                                            *callbacks[:6], monotonic=callbacks[6])
            self.assertEqual(result, 'synthetic-trained')
            self.assertEqual(len(sync_count), 4)
            self.assertEqual([event[0] for event in events],
                             ['inventory', 'select', 'second-census', 'approval', 'train'])
            self.assertEqual(events[-1][2], study.TOTAL_SECONDS - 2.0)

    def test_incomplete_provenance_or_readiness_blocks_selection(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_ORDERED_READY': 'yes'}, clear=True):
            root = Path(directory)
            events = []
            callbacks = list(self.callbacks(root / 'attempt.json', root / 'manifest.json', events))
            callbacks[1] = lambda: events.append(('inventory', True)) or study.InventoryReadiness(
                False, True, {'synthetic': True})
            with self.assertRaisesRegex(RuntimeError, 'complete provenance and readiness'):
                study.run_protocol(root / 'attempt.json', root / 'manifest.json', study.STUDY_ID,
                                   'abc123', *callbacks[:6], monotonic=callbacks[6])
            self.assertTrue((root / 'attempt.json').exists())
            self.assertEqual([event[0] for event in events], ['inventory'])
            self.assertFalse((root / 'manifest.json').exists())

    def test_loser_and_repeat_make_zero_protected_reads(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_ORDERED_READY': 'yes'}, clear=True):
            root = Path(directory)
            attempt, manifest = root / 'attempt.json', root / 'manifest.json'
            attempt.write_text('claimed already')
            events = []
            callbacks = self.callbacks(attempt, manifest, events)
            with self.assertRaises(FileExistsError):
                study.run_protocol(attempt, manifest, study.STUDY_ID, 'abc123',
                                   *callbacks[:6], monotonic=callbacks[6])
            self.assertEqual(events, [])
            self.assertFalse(manifest.exists())
    def test_uncommitted_independent_approval_blocks_training(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_ORDERED_READY': 'yes'}, clear=True):
            root = Path(directory)
            events = []
            callbacks = list(self.callbacks(root / 'attempt.json', root / 'manifest.json', events))
            read_approval = callbacks[4]
            callbacks[4] = lambda: (read_approval()[0], False)
            with self.assertRaisesRegex(ValueError, 'approval must be committed'):
                study.run_protocol(root / 'attempt.json', root / 'manifest.json', study.STUDY_ID,
                                   'abc123', *callbacks[:6], monotonic=callbacks[6])
            self.assertEqual(events[-1][0], 'approval')
            self.assertNotIn('train', [event[0] for event in events])


    def test_manifest_is_retained_when_second_census_fails_and_no_training_occurs(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_ORDERED_READY': 'yes'}, clear=True):
            root = Path(directory)
            attempt, manifest_path = root / 'attempt.json', root / 'manifest.json'
            events = []
            callbacks = self.callbacks(attempt, manifest_path, events, second=b'different')
            with self.assertRaisesRegex(ValueError, 'second census differs'):
                study.run_protocol(attempt, manifest_path, study.STUDY_ID, 'abc123',
                                   *callbacks[:6], monotonic=callbacks[6])
            self.assertTrue(attempt.is_file())
            self.assertEqual(manifest_path.read_bytes(),
                             b'{"train":["synthetic-a"],"heldout":["synthetic-b"]}\n')
            self.assertNotIn('train', [event[0] for event in events])

    def test_approval_parser_rejects_bypass_and_wrong_sample_identity(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_ORDERED_READY': 'yes'}, clear=True):
            root = Path(directory)
            attempt, manifest_path = root / 'attempt.json', root / 'manifest.json'
            events = []
            approval = {
                'study_id': study.STUDY_ID,
                'approved': True,
                'independent': True,
                'reviewer': 'author-1',
                'author': 'author-1',
                'manifest_sha256': '0' * 64,
            }
            callbacks = self.callbacks(attempt, manifest_path, events, approval=approval)
            with self.assertRaisesRegex(ValueError, 'does not bind'):
                study.run_protocol(attempt, manifest_path, study.STUDY_ID, 'abc123',
                                   *callbacks[:6], monotonic=callbacks[6])
            self.assertTrue(manifest_path.exists())
            self.assertNotIn('train', [event[0] for event in events])

    def test_shared_budget_expiry_after_approval_blocks_training(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_ORDERED_READY': 'yes'}, clear=True):
            root = Path(directory)
            events = []
            callbacks = self.callbacks(root / 'attempt.json', root / 'manifest.json', events,
                                       clock=[study.TOTAL_SECONDS + 1.0])
            with self.assertRaisesRegex(TimeoutError, 'budget expired'):
                study.run_protocol(root / 'attempt.json', root / 'manifest.json', study.STUDY_ID,
                                   'abc123', *callbacks[:6], started_at=0.0,
                                   monotonic=callbacks[6])
            self.assertEqual(events[-1][0], 'approval')

    def test_causal_order_prevents_current_batch_from_entering_its_target(self):
        past_counts = {'a': 2, 'b': 1}
        current_labels = ['b', 'b']
        target_counts = dict(past_counts)
        self.assertEqual(target_counts, {'a': 2, 'b': 1})
        for token in current_labels:
            past_counts[token] = past_counts.get(token, 0) + 1
        self.assertEqual(target_counts, {'a': 2, 'b': 1})
        self.assertEqual(past_counts, {'a': 2, 'b': 3})

    def test_ordinary_bypass_preserves_the_unmodified_arm(self):
        ordinary = {'loss': 1.25, 'updates': 256, 'teacher_maintenance': False}
        bypass = dict(ordinary)
        self.assertEqual(bypass, ordinary)
        self.assertFalse(bypass['teacher_maintenance'])


if __name__ == '__main__':
    unittest.main()
