import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eligibility_runner


class EligibilityRunnerTests(unittest.TestCase):
    def test_claim_precedes_inventory_and_selection(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_TEST_READY': 'yes'}, clear=True):
            attempt = Path(directory) / 'attempt.json'
            events = []

            def inventory():
                events.append(('inventory', attempt.exists()))
                return ['synthetic-row']

            def select(rows):
                events.append(('selection', rows))
                return rows[0]

            result = eligibility_runner.run_once(attempt, ('NF_TEST_READY',), inventory, select)
            self.assertEqual(result, 'synthetic-row')
            self.assertEqual(events, [('inventory', True), ('selection', ['synthetic-row'])])

    def test_concurrent_duplicate_has_one_winner_and_no_duplicate_reads(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_TEST_READY': 'yes'}, clear=True):
            attempt = Path(directory) / 'attempt.json'
            barrier = threading.Barrier(3)
            protected_reads = []
            outcomes = []

            def worker():
                barrier.wait()
                try:
                    result = eligibility_runner.run_once(
                        attempt, ('NF_TEST_READY',),
                        lambda: protected_reads.append('inventory') or 'inventory',
                        lambda value: protected_reads.append('selection') or value)
                    outcomes.append(('ok', result))
                except FileExistsError:
                    outcomes.append(('duplicate', None))

            threads = [threading.Thread(target=worker) for _ in range(2)]
            for thread in threads:
                thread.start()
            barrier.wait()
            for thread in threads:
                thread.join()
            self.assertCountEqual([kind for kind, _ in outcomes], ['ok', 'duplicate'])
            self.assertEqual(protected_reads, ['inventory', 'selection'])

    def test_invalid_inventory_keeps_claim_and_prevents_retry(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_TEST_READY': 'yes'}, clear=True):
            attempt = Path(directory) / 'attempt.json'
            calls = []

            def invalid_inventory():
                calls.append('inventory')
                raise ValueError('invalid synthetic inventory')

            with self.assertRaisesRegex(ValueError, 'invalid synthetic inventory'):
                eligibility_runner.run_once(attempt, ('NF_TEST_READY',), invalid_inventory,
                                            lambda _: calls.append('selection'))
            self.assertTrue(attempt.is_file())
            with self.assertRaises(FileExistsError):
                eligibility_runner.run_once(attempt, ('NF_TEST_READY',), invalid_inventory,
                                            lambda _: calls.append('selection'))
            self.assertEqual(calls, ['inventory'])

    def test_environment_failure_precedes_claim_and_protected_reads(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {}, clear=True):
            attempt = Path(directory) / 'attempt.json'
            protected_reads = []
            with self.assertRaisesRegex(RuntimeError, 'NF_TEST_READY'):
                eligibility_runner.run_once(
                    attempt, ('NF_TEST_READY',),
                    lambda: protected_reads.append('inventory'),
                    lambda _: protected_reads.append('selection'))
            self.assertFalse(attempt.exists())
            self.assertEqual(protected_reads, [])

    def test_interrupted_protected_read_cannot_be_reinvoked(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_TEST_READY': 'yes'}, clear=True):
            attempt = Path(directory) / 'attempt.json'
            reads = []

            def interrupted_read():
                reads.append('protected-read-started')
                raise OSError('synthetic interrupted read')

            with self.assertRaisesRegex(OSError, 'synthetic interrupted read'):
                eligibility_runner.run_once(attempt, ('NF_TEST_READY',), interrupted_read,
                                            lambda _: reads.append('selection'))
            self.assertTrue(attempt.exists())
            with self.assertRaises(FileExistsError):
                eligibility_runner.run_once(attempt, ('NF_TEST_READY',), interrupted_read,
                                            lambda _: reads.append('selection'))
            self.assertEqual(reads, ['protected-read-started'])

    def test_record_and_parent_directory_are_fsynced_before_inventory(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {'NF_TEST_READY': 'yes'}, clear=True):
            attempt = Path(directory) / 'attempt.json'
            fsynced = []
            real_fsync = os.fsync

            def observe_fsync(descriptor):
                fsynced.append(descriptor)
                return real_fsync(descriptor)

            def inventory():
                self.assertEqual(len(fsynced), 2)
                return 'inventory'

            with mock.patch.object(eligibility_runner.os, 'fsync', side_effect=observe_fsync):
                self.assertEqual(eligibility_runner.run_once(
                    attempt, ('NF_TEST_READY',), inventory, lambda value: value), 'inventory')
            self.assertEqual(len(fsynced), 2)
            self.assertIn('eligibility-started', attempt.read_text(encoding='utf-8'))

    def test_source_orders_environment_claim_inventory_and_selection(self):
        source = Path(eligibility_runner.__file__).read_text(encoding='utf-8')
        env_check = source.index('for name in required_environment:')
        claim = source.index('os.open(attempt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL')
        first_fsync = source.index('os.fsync(record.fileno())')
        directory_fsync = source.index('os.fsync(directory)')
        inventory = source.index('inventory_result = inventory()')
        selection = source.index('return select(inventory_result)')
        self.assertLess(env_check, claim)
        self.assertLess(claim, first_fsync)
        self.assertLess(first_fsync, directory_fsync)
        self.assertLess(directory_fsync, inventory)
        self.assertLess(inventory, selection)


if __name__ == '__main__':
    unittest.main()
