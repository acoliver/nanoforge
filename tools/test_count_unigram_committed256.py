import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import count_unigram_committed256 as driver


class Committed256DriverTests(unittest.TestCase):
    def test_eligibility_elapsed_uses_committed_attempt_across_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory) / 'attempt.json'
            attempt.write_text(json.dumps({'study_id': 'count-unigram-committed256',
                                           'claimed_unix': 10.0}), encoding='utf-8')
            self.assertEqual(driver.eligibility_elapsed_seconds(attempt, now=16.5), 6.5)
            attempt.write_text(json.dumps({'study_id': 'other', 'claimed_unix': 10.0}),
                               encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'invalid committed-split eligibility'):
                driver.eligibility_elapsed_seconds(attempt, now=16.5)

    def test_unigram_prior_has_total_pseudocount_half(self):
        q = driver.unigram_distribution({2: 2, 7: 1}, 8)
        expected = torch.full((8,), .5 / 8 / 3.5)
        expected[2] += 2 / 3.5
        expected[7] += 1 / 3.5
        self.assertTrue(torch.allclose(q, expected, atol=1e-7, rtol=0))
        self.assertAlmostEqual(float(q.sum()), 1.0, places=7)

    def test_production_bypass_is_none_and_uniform_target_is_exact(self):
        labels = torch.tensor([[1, 2]], dtype=torch.long)
        self.assertIsNone(driver.target_for('ordinary', {}, labels, 4))
        self.assertIsNone(driver.target_for('unigram', {3: 9}, labels, 4, weight=0))
        expected = .5 * F.one_hot(labels, 4).float() + .125
        self.assertTrue(torch.equal(driver.target_for('uniform', {}, labels, 4), expected))

    def test_invalid_controls_fail_closed(self):
        labels = torch.tensor([[1]], dtype=torch.long)
        for counts in ({4: 1}, {-1: 1}, {1: -1}):
            with self.assertRaisesRegex(RuntimeError, 'count state'):
                driver.unigram_distribution(counts, 4)
        for arm, weight in (('bad', .5), ('unigram', 1.1)):
            with self.assertRaises(RuntimeError):
                driver.target_for(arm, {}, labels, 4, weight)
        for q in (torch.tensor([[float('nan'), 0.]]), torch.tensor([[-.1, 1.1]]), torch.tensor([[.2, .2]])):
            with self.assertRaisesRegex(RuntimeError, 'invalid teacher distribution'):
                driver.validate_distribution(q)

    def test_document_bytes_exclude_zero_byte_special_labels(self):
        table = torch.tensor([0, 1, 2, 0])
        driver.validate_token_bytes(table, 4, {0, 3})
        bpb, bits, byte_count = driver.model_only_bpb(torch.tensor([100., 2., 8., 50.]),
                                                       torch.tensor([0, 1, 2, 3]), table)
        self.assertEqual(byte_count, 3)
        self.assertTrue(math.isclose(bits, 10 / math.log(2), rel_tol=0, abs_tol=1e-12))
        self.assertTrue(math.isclose(bpb, bits / 3, rel_tol=0, abs_tol=1e-12))

    def test_pairing_denominators_and_two_bootstrap_contrasts(self):
        by_seed = {}
        for seed in driver.SEEDS:
            by_seed[seed] = {
                name: [{'document_id': index, 'bits': float(i + index), 'bytes': 1 + index % 2}
                       for index in range(4)]
                for name, i in (('ordinary', 3), ('unigram', 1), ('uniform', 2))}
        interval = driver.paired_bootstrap(by_seed)
        self.assertEqual(set(interval), {'ordinary_minus_unigram', 'uniform_minus_unigram'})
        self.assertEqual(len(interval['ordinary_minus_unigram']), 2)
        by_seed[driver.SEEDS[1]]['uniform'][0]['bytes'] += 1
        with self.assertRaisesRegex(RuntimeError, 'different document IDs or byte denominators'):
            driver.paired_bootstrap(by_seed)
        by_seed[driver.SEEDS[1]]['uniform'][0]['bytes'] -= 1
        by_seed[driver.SEEDS[1]]['uniform'].pop()
        with self.assertRaisesRegex(RuntimeError, 'identical'):
            driver.paired_bootstrap(by_seed)

    def test_update_64_gate_is_descriptive_only(self):
        descriptive = driver.quality_gate(64, .02, [.02, .02, .02], [-1, 1])
        gated = driver.quality_gate(256, .02, [.02, .02, .02], [-1, 1])
        self.assertNotIn('pass', descriptive)
        self.assertFalse(gated['pass'])

    def test_selection_permutation_is_fixed_and_receipts_are_exclusive(self):
        self.assertEqual(driver._document_permutation(8, 78101),
                         driver._document_permutation(8, 78101))
        self.assertEqual(sorted(driver._document_permutation(8, 78101)), list(range(8)))
        with tempfile.TemporaryDirectory() as directory:
            original = driver.STAGE_DIR
            driver.STAGE_DIR = Path(directory) / 'stages'
            try:
                driver._stage_receipt('completed', {'stage': 'completed'})
                with self.assertRaises(FileExistsError):
                    driver._stage_receipt('completed', {'stage': 'completed', 'retry': True})
                driver._stage_receipt('failed', {'stage': 'failed'})
                with self.assertRaises(FileExistsError):
                    driver._stage_receipt('failed', {'stage': 'failed', 'retry': True})
                self.assertTrue((driver.STAGE_DIR / 'completed.json').is_file())
                self.assertTrue((driver.STAGE_DIR / 'failed.json').is_file())
            finally:
                driver.STAGE_DIR = original

    def test_pinned_revision_is_derived_from_environment_or_cache_sibling(self):
        self.assertEqual(driver.PINNED.name, 'nanochat-pinned')
        source = Path(driver.__file__).read_text(encoding='utf-8')
        self.assertNotRegex(source, r'/Volumes/ext3/[^/]+/projects/')
        self.assertNotRegex(source, r'/Users/[^/]+/')

    def test_balanced_order_and_adapter_contract(self):
        orders = driver.latin_orders()
        self.assertEqual(set(orders), set(driver.SEEDS))
        self.assertEqual({tuple(sorted(order)) for order in orders.values()}, {tuple(sorted(driver.ARMS))})
        self.assertTrue(driver.validate_adapter())
        self.assertEqual(set(driver.adapter_payload({'metric': 'x', 'value': 1, 'unit': 'BPB'})),
                         {'status', 'controls_valid', 'measurement'})

    def test_input_free_readiness_reports_receipt_forecast_versions_and_memory(self):
        from unittest.mock import patch

        metadata = {'forecast_sha256': 'forecast', 'lean_source_sha256': 'lean',
                    'forecast_value': 0.003}
        receipt = {'controls': {'synthetic': True}}
        with patch.object(driver, 'require_control_receipt', return_value=receipt), \
                patch.object(driver, '_forecast_metadata', return_value=metadata), \
                patch.object(driver.torch.backends.mps, 'is_available', return_value=False), \
                patch.object(driver, '_rss_bytes', return_value=1234):
            status = driver.readiness()
        self.assertFalse(status['ready_for_eligibility_checks'])
        self.assertEqual(status['lean_forecast'], metadata)
        self.assertEqual(status['versions']['torch'], torch.__version__)
        self.assertFalse(status['mps_available'])
        self.assertEqual(status['memory']['host_process_rss_bytes'], 1234)
        self.assertIsNone(status['memory']['mps_driver_allocated_bytes'])

    def test_manifest_approval_failure_precedes_exclusive_marker(self):
        from unittest.mock import patch

        with patch.object(driver, 'readiness'), \
                patch.object(driver, 'require_committed_manifest_approval',
                             side_effect=RuntimeError('approval missing')), \
                patch.object(driver, '_exclusive_claim') as claim:
            with self.assertRaisesRegex(RuntimeError, 'approval missing'):
                driver.run_measurement()
        claim.assert_not_called()

    def test_readiness_failure_precedes_approval_and_measurement_claim(self):
        from unittest.mock import patch

        with patch.object(driver, 'readiness', return_value={'ready_for_eligibility_checks': False}), \
                patch.object(driver, 'require_committed_manifest_approval') as approval, \
                patch.object(driver, '_exclusive_claim') as claim:
            with self.assertRaisesRegex(RuntimeError, 'MPS unavailable'):
                driver.run_measurement()
        approval.assert_not_called()
        claim.assert_not_called()

    def test_window_count_and_teacher_free_scoring_boundary(self):
        train = torch.arange(512 * 65, dtype=torch.long).reshape(512, 65) % 17
        windows = driver.windows_from_split(train, 78101)
        self.assertEqual(len(windows), 256)
        self.assertEqual(tuple(windows[0][0].shape), (2, 64))
        self.assertTrue(torch.equal(windows[0][0][:, 1:], windows[0][1][:, :-1]))
        order = list(range(512))
        random.Random(78101).shuffle(order)
        expected_docs = train[order[:2]]
        self.assertTrue(torch.equal(windows[0][0], expected_docs[:, :-1]))
        self.assertTrue(torch.equal(windows[0][1], expected_docs[:, 1:]))
        model = torch.nn.Sequential(torch.nn.Embedding(17, 6), torch.nn.Linear(6, 17))
        heldout = [torch.arange(65, dtype=torch.long) % 17 for _ in range(2)]
        bytes_table = torch.ones(17, dtype=torch.long)
        rows = driver.score_model(model, heldout, bytes_table, 17, 'cpu', expected_documents=2)
        self.assertEqual([row['document_id'] for row in rows], [0, 1])
        self.assertTrue(all(row['bytes'] == 64 for row in rows))


if __name__ == '__main__':
    unittest.main()
