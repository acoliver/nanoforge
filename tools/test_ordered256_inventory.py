"""Synthetic Git fixtures for ordered256 provenance; no real study inputs are opened."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ordered256_inventory as inventory


class Ordered256InventoryTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(__file__).resolve().parents[1] / '.scratch'
        self.base.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=self.base)
        self.root = Path(self.temp.name) / 'repo'
        self.data = Path(self.temp.name) / 'data'
        self.root.mkdir()
        self.data.mkdir()
        self._git('init', '-q')
        self._git('config', 'user.email', 'fixture@example.invalid')
        self._git('config', 'user.name', 'Synthetic Fixture')

    def tearDown(self):
        self.temp.cleanup()

    def _git(self, *args):
        return subprocess.run(['git', '-C', str(self.root), *args], check=True,
                              capture_output=True).stdout.decode().strip()

    @staticmethod
    def _sha(data):
        return hashlib.sha256(data).hexdigest()

    def _commit(self, message):
        self._git('add', '.')
        self._git('commit', '-qm', message)
        return self._git('rev-parse', 'HEAD')

    def _source(self, path, revision, data):
        return {'path': path, 'revision': revision, 'sha256': self._sha(data)}

    def _record(self, ident='closed-old', seed=50123, selector_group=8, role='retired'):
        return {'id': ident, 'status': 'retired', 'evidence': 'fixture-source.md:1', 'seeds': [seed], 'selectors': [
            {'shard': 'shard_00010.parquet', 'row_group': selector_group, 'role': role}]}

    def _fixture(self, *, conflict=False, bad_digest=False, omit_historical=False):
        (self.root / 'operations').mkdir()
        (self.root / 'studies/count-unigram-committed256').mkdir(parents=True)
        historical_data = b'# pre-closeout register\nseed 50123; shard_00010.parquet row group 8\n'
        live_data = historical_data + b'count-unigram-committed256 retired seeds 78101..78103; row groups 54,55\n'
        historical_path = self.data / inventory.HISTORICAL_REGISTER
        live_path = self.data / inventory.LIVE_REGISTER
        historical_path.parent.mkdir(parents=True)
        historical_path.write_bytes(historical_data)
        live_path.write_bytes(live_data)
        # Establish the ledger's Git revision before its source records are committed.
        placeholder = self.root / 'seed.txt'
        placeholder.write_text('fixture\n')
        (self.root / 'fixture-source.md').write_bytes(b'fixture source\n')
        ledger_revision = self._commit('ledger boundary')
        sources = [self._source('fixture-source.md', ledger_revision, b'fixture source\n')]
        if not omit_historical:
            sources.append(self._source('external:' + inventory.LIVE_REGISTER,
                                        ledger_revision, historical_data))
        if bad_digest:
            sources[0]['sha256'] = '0' * 64
        ledger = {'schema': inventory.INVENTORY_SCHEMA, 'sources': sources,
                  'assignments': [self._record()]}
        ledger_path = self.root / 'studies/count-unigram-committed256/assignment-inventory.json'
        ledger_path.write_text(json.dumps(ledger, sort_keys=True) + '\n')
        boundary = self._commit('assignment ledger')
        # The known historical ledger ref resolves to the synthetic boundary for this fixture.
        # Redirect only the module constant, never touching the real historical ledger.
        self.ledger_patch = unittest.mock.patch.object(inventory, 'LEDGER_REVISION', boundary[:7])
        self.ledger_patch.start()
        self.addCleanup(self.ledger_patch.stop)
        if conflict:
            (self.root / 'operations/retired.md').write_text(
                'Retired assignment: seeds 79102; shard_00001.parquet row group 60\n')
        else:
            (self.root / 'operations/retired.md').write_text(
                'Retired assignment: seeds 70222; shard_00011.parquet row group 6\n')
        target = self._commit('post-closeout assignments')
        return target

    def test_verified_inventory_is_deterministic_and_includes_retired_history(self):
        target = self._fixture()
        first = inventory.verify_inventory(self.root, self.data, target)
        second = inventory.verify_inventory(self.root, self.data, target)
        self.assertEqual(first, second)
        self.assertEqual(first['candidate_seeds'], [79101, 79102, 79103])
        self.assertEqual(first['candidate_selectors'], [
            {'shard': 'shard_00001.parquet', 'row_group': 60},
            {'shard': 'shard_00001.parquet', 'row_group': 61}])
        self.assertEqual(first['intervening_assignment_sources'], ['operations/retired.md'])
        self.assertEqual(first['reserved_seed_count'], 5)
        self.assertEqual(first['reserved_selector_count'], 4)

    def test_own_plan_and_reservations_deleted_later(self):
        self._fixture()
        (self.root / 'plans').mkdir()
        (self.root / 'plans/count-unigram-ordered256.json').write_text('seeds 79101-79103')
        inventory.verify_inventory(self.root, self.data, self._commit('own proposal'))
        other = self.root / 'plans/unrelated.json'
        other.write_text('shard_00001.parquet row groups 59 through 63')
        self._commit('retired split')
        other.unlink()
        with self.assertRaisesRegex(RuntimeError, 'assignment conflicts'):
            inventory.verify_inventory(self.root, self.data, self._commit('remove'))

    def test_live_register_conflict(self):
        rev = self._fixture()
        live = self.data / inventory.LIVE_REGISTER
        live.write_text(live.read_text() + 'Heldout row group 61\n')
        with self.assertRaisesRegex(RuntimeError, 'assignment conflicts'):
            inventory.verify_inventory(self.root, self.data, rev)

    def test_rejects_candidate_conflict_in_intervening_retired_assignment(self):
        target = self._fixture(conflict=True)
        with self.assertRaisesRegex(RuntimeError, 'assignment conflicts'):
            inventory.verify_inventory(self.root, self.data, target)

    def test_multiline_json_reservations_and_unqualified_assignments(self):
        text = '''{
          "assignments": [{
            "experiment": "retired",
            "seeds": [
              79102,
              81234
            ],
            "selectors": [{
              "row_group": 61,
              "role": "heldout"
            }]
          }]
        }'''
        seeds, selectors = inventory._reservations(text)
        self.assertIn(79102, seeds)
        self.assertIn(81234, seeds)
        self.assertIn(('shard_00001.parquet', 61), selectors)

    def test_live_register_with_unknown_or_truncated_reservation_fails_closed(self):
        target = self._fixture()
        (self.data / inventory.LIVE_REGISTER).write_text('''{
          "assignments": [{"seeds": [79101, ?]}]
        ''')
        with self.assertRaisesRegex(RuntimeError, 'live register'):
            inventory.verify_inventory(self.root, self.data, target)

    def test_live_register_unknown_seed_is_not_treated_as_complete(self):
        target = self._fixture()
        (self.data / inventory.LIVE_REGISTER).write_text('Prior assignment seeds ?\n')
        with self.assertRaisesRegex(RuntimeError, 'live register'):
            inventory.verify_inventory(self.root, self.data, target)

    def test_empty_prose_is_not_a_register(self):
        target = self._fixture()
        (self.data / inventory.LIVE_REGISTER).write_text('?')
        with self.assertRaisesRegex(RuntimeError, 'live register'):
            inventory.verify_inventory(self.root, self.data, target)

    def test_lists_qualified_keys_and_oxford_comma(self):
        seeds, groups = inventory._reservations(
            'seed 12\nreserved seeds: [79101, 79102]\nrow groups: 58, 59, and 60', strict=True)
        self.assertTrue({79101, 79102} <= seeds)
        self.assertIn(('shard_00001.parquet', 60), groups)
        self.assertIn(('shard_00001.parquet', 61),
                      inventory._reservations('{"heldout_row_group": 61}', strict=True)[1])

    def test_every_declaration_must_resolve(self):
        for item in ('row group unknown', 'selectors: undecided', 'seeds 2..',
                     'seeds 23, ?', 'row group 55, unknown', 'row group [59, 60',
                     'row group 58 to TBD', 'seed 12; selector 4 or 60'):
            with self.subTest(item=item), self.assertRaises(RuntimeError):
                inventory._reservations('seed 123; ' + item, strict=True)
        seeds, groups = inventory._reservations(
            'seed 123; shard_00001.parquet selector: 60; seeds 79100..79104', strict=True)
        self.assertTrue(set(inventory.SEEDS) <= seeds)
        self.assertIn(inventory.SELECTORS[0], groups)

    def test_live_register_must_preserve_history_and_record_closeout(self):
        rev = self._fixture()
        live = self.data / inventory.LIVE_REGISTER
        original = live.read_text()
        for text in ('seed 123', original.splitlines()[-1],
                     original.replace('count-unigram-committed256', 'unrelated'),
                     original + 'new reservation: row group unknown\n'):
            live.write_text(text)
            with self.subTest(text=text), self.assertRaisesRegex(RuntimeError, 'live register'):
                inventory.verify_inventory(self.root, self.data, rev)

    def test_intervening_test_seed_is_use_even_after_deletion(self):
        self._fixture()
        (self.root / 'tools').mkdir()
        used = self.root / 'tools/test_unrelated.py'
        used.write_text('random.Random(79101)\n')
        self._commit('synthetic use')
        used.unlink()
        with self.assertRaisesRegex(RuntimeError, 'assignment conflicts'):
            inventory.verify_inventory(self.root, self.data, self._commit('delete test'))

    def test_selector_qualification_survives_nested_json(self):
        other = {'shard': 'shard_00010.parquet', 'row_group': 61}
        _, selectors = inventory._reservations(json.dumps({'selectors': [other]}, indent=2), strict=True)
        self.assertEqual(selectors, {('shard_00010.parquet', 61)})

    def test_changed_reservation_wording_is_detected(self):
        text = 'Reserved for prior run: random seed #79103; held-out group 60'
        seeds, selectors = inventory._reservations(text)
        self.assertIn(79103, seeds)
        self.assertIn(('shard_00001.parquet', 60), selectors)

    def test_rejects_historical_source_digest_mismatch(self):
        target = self._fixture(bad_digest=True)
        with self.assertRaisesRegex(RuntimeError, 'digest mismatch'):
            inventory.verify_inventory(self.root, self.data, target)

    def test_rejects_incomplete_coverage_and_missing_historical_snapshot(self):
        target = self._fixture(omit_historical=True)
        with self.assertRaisesRegex(RuntimeError, 'omits required register snapshot'):
            inventory.verify_inventory(self.root, self.data, target)


if __name__ == '__main__':
    unittest.main()
