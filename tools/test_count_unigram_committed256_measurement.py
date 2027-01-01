import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import count_unigram_committed256 as driver


class MeasurementAggregationTests(unittest.TestCase):
    def fixture(self):
        results = {}
        for seed in driver.SEEDS:
            results[str(seed)] = {}
            for arm, offset in zip(driver.ARMS, (0.3, 0.1, 0.2)):
                results[str(seed)][arm] = {}
                for step in (64, 256):
                    results[str(seed)][arm][step] = [
                        {'document_id': doc, 'bits': 10 + offset + doc / 10,
                         'bytes': 8 + doc} for doc in range(5)]
        return results

    def test_three_seed_two_snapshot_aggregation_retains_ids_and_bootstraps(self):
        results = self.fixture()
        for step in (64, 256):
            by_seed, pooled = driver.aggregate_step(results, step)
            self.assertEqual([r['document_id'] for r in pooled['ordinary']], list(range(5)))
            self.assertEqual([r['bytes'] for r in pooled['ordinary']],
                             [3 * (8 + doc) for doc in range(5)])
            self.assertEqual(set(by_seed), set(driver.SEEDS))
            self.assertEqual(set(driver.paired_bootstrap(by_seed)), {
                'ordinary_minus_unigram', 'uniform_minus_unigram'})

    def test_bootstrap_rejects_byte_denominator_or_document_mismatch(self):
        results = self.fixture()
        results[str(driver.SEEDS[1])]['uniform'][256][0]['bytes'] += 1
        with self.assertRaisesRegex(RuntimeError, 'IDs or byte denominators'):
            driver.aggregate_step(results, 256)

    def test_uniform_does_not_allocate_teacher_count_state(self):
        model = torch.nn.Linear(3, 11)
        windows = [(torch.randn(2, 4, 3), torch.randint(0, 11, (2, 4)))] * 2
        result = driver.train_arm(model, torch.optim.SGD(model.parameters(), lr=0),
                                  windows, 'uniform', 11, 'cpu', 2)
        self.assertIsNone(result['counts'])

    def test_window_digest_is_deterministic_and_sensitive_to_labels(self):
        inputs = torch.tensor([[1, 2]])
        labels = torch.tensor([[2, 3]])
        digest = driver.windows_digest([(inputs, labels)])
        self.assertEqual(digest, driver.windows_digest([(inputs.clone(), labels.clone())]))
        self.assertNotEqual(digest, driver.windows_digest([(inputs, labels + 1)]))


if __name__ == '__main__':
    unittest.main()
