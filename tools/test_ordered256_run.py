"""Disposable two-commit split and measurement fixtures. No real assignment reads."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ordered256_run as run


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        holdout = root / 'runs/holdout'
        private = holdout / run.STUDY_ID
        study = root / 'studies' / run.STUDY_ID
        study.mkdir(parents=True)
        self.marker = root / 'runs/loop' / (run.STUDY_ID + '.running')
        self.marker.parent.mkdir(parents=True)
        scope = patch.multiple(run, ROOT=root, HOLDOUT=holdout, PRIVATE=private, STUDY=study,
                               CLAIM=holdout / 'eligibility', MANIFEST=private / 'split',
                               TRAIN_CLAIM=private / 'training', APPROVAL=study / 'approval.json',
                               EVIDENCE=study / 'evidence.json', _ready=lambda: None)
        scope.start()
        self.addCleanup(scope.stop)
        for ctx in (patch.dict(os.environ, NANOFORGE_DATA_ROOT=str(root)),
                    patch('ordered256_inventory.verify_inventory', side_effect=self.inventory),
                    patch('ordered256_census.census', side_effect=self.census)):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.trainer = patch('ordered256_training.train', return_value={
            'value': .007, 'quality_pass': True, 'cost_pass': False})
        self.train = self.trainer.start()
        self.addCleanup(self.trainer.stop)
        self.events = []
        self.version = 0
        run.git('init', '-q')
        run.git('config', 'user.email', 'fixture@example.invalid')
        run.git('config', 'user.name', 'Test')
        run.git('commit', '--allow-empty', '-qm', 'Synthetic freeze')
        self.initial = run.head()

    def inventory(self, root, data, rev):
        self.assertEqual(json.loads(run.CLAIM.read_bytes())['revision'], self.initial)
        self.assertEqual(rev, self.initial)
        self.events.append('inventory')
        return {'revision': rev}

    def census(self, *args):
        self.events.append('census')
        return {'version': self.version}, 1, 2, 3

    def approve_fixture(self, digest=None):
        decision = run.execute(True)
        run.APPROVAL.write_bytes(run.encode({'study_id': run.STUDY_ID,
            'manifest_sha256': digest or decision['manifest_sha256'],
            'author': 'fixture-a', 'reviewer': 'fixture-b', 'independent': True, 'approved': True}))
        run.git('add', str(run.APPROVAL))
        run.git('commit', '-qm', 'Synthetic approval')
        self.marker.write_bytes(run.encode({'study': run.STUDY_ID, 'head': run.head(), 'status': 'running'}))

    def test_exact_roundtrip_and_no_duplicate_protected_reads(self):
        self.approve_fixture()
        with self.assertRaises(FileExistsError):
            run.execute(True)
        self.assertEqual(run.execute(False)['measurement']['value'], .007)
        self.assertFalse(json.loads(run.EVIDENCE.read_bytes())['cost_pass'])
        with self.assertRaises(FileExistsError):
            run.execute(False)
        self.train.assert_called_once()
        self.assertEqual(self.events, ['inventory', 'census'] * 2)

    def test_read_changed_after_approval(self):
        self.approve_fixture()
        original = run.MANIFEST.read_bytes()
        self.version = 1
        with self.assertRaisesRegex(RuntimeError, 'second census'):
            run.execute(False)
        self.train.assert_not_called()
        self.assertEqual(original, run.MANIFEST.read_bytes())
        self.assertTrue(run.TRAIN_CLAIM.exists())

    def test_wrong_signoff_stops_before_recensus(self):
        self.approve_fixture('0' * 64)
        with self.assertRaisesRegex(ValueError, 'does not bind'):
            run.execute(False)
        self.assertEqual(self.events, ['inventory', 'census'])
        self.train.assert_not_called()

    def test_clock_counts_approval_delay(self):
        self.approve_fixture()
        claimed = json.loads(run.CLAIM.read_bytes())['claimed_unix']
        with patch.object(run.time, 'time', return_value=claimed + 7200):
            with self.assertRaises(TimeoutError):
                run.execute(False)
        self.train.assert_not_called()
        self.assertEqual(self.events, ['inventory', 'census'])
