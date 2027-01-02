import json
import tempfile
import unittest

from check_count_unigram_committed256 import (
    ARMS, BOOTSTRAP_SEED, DOCUMENTS, SEEDS, EvidenceError, check, recompute_quality,
    validate_rows, verify_cost, verify_reported_quality,
)


def fixture():
    records = {}
    for seed_index, seed in enumerate(SEEDS):
        records[str(seed)] = {}
        for arm_index, arm in enumerate(ARMS):
            records[str(seed)][arm] = {}
            for step in (64, 256):
                records[str(seed)][arm][str(step)] = [
                    {'document_id': f'doc-{doc:03}',
                     'bits': (2.0 + arm_index * .02 + seed_index * .01 + doc * .0001)
                             * (doc + 7) * (1 if step == 256 else .98),
                     'bytes': doc + 7}
                    for doc in range(DOCUMENTS)
                ]
    return records


def complete_fixture():
    evidence = {'seeds': list(SEEDS), 'updates_per_arm': 256, 'arms': fixture(),
                'bootstrap': {'draws': 2000, 'seed': BOOTSTRAP_SEED,
                              'paired_document_ids_shared_across_arms_and_seeds': True}}
    by_step = validate_rows(evidence)
    gates, intervals, aggregate = recompute_quality(by_step)
    evidence['quality_gates'] = gates
    evidence['paired_document_bootstrap_95'] = intervals
    evidence['aggregated_by_snapshot'] = aggregate
    evidence['measurement'] = {
        'metric': 'mean_paired_ordinary_minus_unigram_teacher_free_heldout_bpb_at_256',
        'value': gates['256']['ordinary_minus_unigram']['mean_bpb'], 'unit': 'BPB'}
    costs = {arm: [] for arm in ARMS}
    for arm_index, arm in enumerate(ARMS):
        for seed_index, _ in enumerate(SEEDS):
            setup, training, evaluation, teardown = (1 + arm_index + seed_index * .1,
                                                      3 + arm_index, 2 + seed_index, .5)
            costs[arm].append({'charged_seconds': setup + training + evaluation + teardown,
                               'setup_seconds': setup, 'training_seconds': training,
                               'evaluation_seconds': evaluation, 'teardown_seconds': teardown,
                               'sampled_high_water_host_bytes': 1000 + arm_index,
                               'sampled_high_water_device_bytes': 2000 + seed_index})
    means = {arm: sum(row['charged_seconds'] for row in costs[arm]) / len(SEEDS) for arm in ARMS}
    ordinary, delta = means['ordinary'], 20.0
    summary = {}
    for arm in ARMS:
        difference = abs(means[arm] - ordinary)
        summary[arm] = {'mean_charged_seconds': means[arm],
                        'overhead_vs_ordinary': means[arm] / ordinary - 1,
                        'absolute_difference_vs_ordinary_seconds': difference,
                        'difference_exceeds_repeat_noise': difference > delta,
                        'within_10_percent': means[arm] <= ordinary * 1.10}
    evidence['cost'] = {'per_arm': costs, 'summary': summary,
                        'baseline_noise': {'ordinary_repeat_seconds': [10.0, 30.0],
                                           'absolute_repeat_difference_seconds': delta},
                        'wall_seconds_through_prewrite_evidence_validation': 100.0}
    evidence['eligibility_elapsed_seconds_at_measurement_start'] = 20.0
    return evidence


class IndependentArithmeticTests(unittest.TestCase):
    def test_recomputes_all_reported_summaries(self):
        evidence = complete_fixture()
        by_step = validate_rows(evidence)
        gates, intervals, aggregate = recompute_quality(by_step)
        verify_reported_quality(evidence, gates, intervals, aggregate)
        verify_cost(evidence)
        self.assertEqual(len(aggregate['256']['unigram']), DOCUMENTS)

    def test_missing_arm_is_rejected(self):
        evidence = complete_fixture()
        del evidence['arms'][str(SEEDS[0])]['uniform']
        with self.assertRaisesRegex(EvidenceError, 'exactly all three arms'):
            validate_rows(evidence)

    def test_missing_document_is_rejected(self):
        evidence = complete_fixture()
        evidence['arms'][str(SEEDS[1])]['unigram']['256'].pop()
        with self.assertRaisesRegex(EvidenceError, 'exactly 256 documents'):
            validate_rows(evidence)

    def test_unpaired_bytes_are_rejected(self):
        evidence = complete_fixture()
        evidence['arms'][str(SEEDS[2])]['uniform']['64'][7]['bytes'] += 1
        with self.assertRaisesRegex(EvidenceError, 'denominators are unpaired'):
            validate_rows(evidence)

    def test_snapshot_byte_denominator_mismatch_is_rejected(self):
        evidence = complete_fixture()
        evidence['arms'][str(SEEDS[0])]['ordinary']['256'][0]['bytes'] += 1
        with self.assertRaisesRegex(EvidenceError, 'denominators are unpaired'):
            validate_rows(evidence)

    def test_reported_headline_tampering_is_rejected(self):
        evidence = complete_fixture()
        evidence['measurement']['value'] += .01
        by_step = validate_rows(evidence)
        gates, intervals, aggregate = recompute_quality(by_step)
        with self.assertRaisesRegex(EvidenceError, 'measurement/value mismatch'):
            verify_reported_quality(evidence, gates, intervals, aggregate)

    def test_cost_phase_mismatch_is_rejected(self):
        evidence = complete_fixture()
        evidence['cost']['per_arm']['ordinary'][0]['training_seconds'] += 1
        with self.assertRaisesRegex(EvidenceError, 'phase sum mismatch'):
            verify_cost(evidence)

    def test_cost_overhead_tampering_is_rejected(self):
        evidence = complete_fixture()
        evidence['cost']['summary']['uniform']['overhead_vs_ordinary'] = 0
        with self.assertRaisesRegex(EvidenceError, 'overhead_vs_ordinary mismatch'):
            verify_cost(evidence)

    def test_real_checker_path_is_standalone(self):
        evidence = complete_fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = f'{directory}/synthetic-evidence.json'
            with open(path, 'w', encoding='utf-8') as output:
                json.dump(evidence, output)
            report = check(path)
        self.assertEqual(report['status'], 'ok')
        self.assertIn('no seed field', report['cost_seed_attribution'])


if __name__ == '__main__':
    unittest.main()
