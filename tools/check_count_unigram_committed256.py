#!/usr/bin/env python3
"""Independently recompute committed256 arithmetic from emitted JSON rows."""
import argparse
import json
import math
import random
from pathlib import Path

SEEDS = (78101, 78102, 78103)
ARMS = ('ordinary', 'unigram', 'uniform')
STEPS = (64, 256)
DOCUMENTS = 256
DRAWS = 2000
BOOTSTRAP_SEED = 781031
CONTRASTS = {
    'ordinary_minus_unigram': ('ordinary', 'unigram'),
    'uniform_minus_unigram': ('uniform', 'unigram'),
}


class EvidenceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def close(actual, expected, label):
    require(isinstance(actual, (int, float)) and not isinstance(actual, bool)
            and math.isfinite(actual), f'{label} must be a finite number')
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
            f'{label} mismatch: emitted {actual!r}, recomputed {expected!r}')


def validate_rows(evidence):
    require(evidence.get('seeds') == list(SEEDS), 'seed list does not match frozen three-seed set')
    require(evidence.get('updates_per_arm') == 256, 'update count does not equal 256')
    results = evidence.get('arms')
    require(isinstance(results, dict) and set(results) == {str(seed) for seed in SEEDS},
            'raw arm records must contain exactly all three seeds')
    by_step = {}
    reference_ids = None
    for step in STEPS:
        by_step[step] = {}
        for seed in SEEDS:
            seed_data = results[str(seed)]
            require(isinstance(seed_data, dict) and set(seed_data) == set(ARMS),
                    f'seed {seed} must contain exactly all three arms')
            by_step[step][seed] = {}
            for arm in ARMS:
                snapshots = seed_data[arm]
                require(isinstance(snapshots, dict) and set(snapshots) == {'64', '256'},
                        f'{seed}/{arm} is missing a required snapshot or has extra snapshots')
                rows = snapshots[str(step)]
                require(isinstance(rows, list) and len(rows) == DOCUMENTS,
                        f'{seed}/{arm}/{step} must contain exactly {DOCUMENTS} documents')
                ids = []
                for index, row in enumerate(rows):
                    require(isinstance(row, dict) and set(row) == {'document_id', 'bits', 'bytes'},
                            f'{seed}/{arm}/{step} row {index} has an unsupported schema')
                    doc_id = row['document_id']
                    require(isinstance(doc_id, (str, int)) and not isinstance(doc_id, bool),
                            f'{seed}/{arm}/{step} row {index} has invalid document ID')
                    bits, byte_count = row['bits'], row['bytes']
                    require(isinstance(bits, (int, float)) and not isinstance(bits, bool)
                            and math.isfinite(bits) and bits >= 0,
                            f'{seed}/{arm}/{step} row {index} has invalid loss bits')
                    require(type(byte_count) is int and byte_count > 0,
                            f'{seed}/{arm}/{step} row {index} must have positive integer bytes')
                    ids.append(doc_id)
                require(len(set(ids)) == DOCUMENTS, f'{seed}/{arm}/{step} has duplicate document IDs')
                expected_ids = reference_ids
                if expected_ids is None:
                    expected_ids = ids
                    reference_ids = ids
                require(ids == expected_ids, f'{seed}/{arm}/{step} document IDs/order differ across records')
                by_step[step][seed][arm] = rows
    reference = [(row['document_id'], row['bytes'])
                 for row in by_step[64][SEEDS[0]]['ordinary']]
    for step in STEPS:
        for seed in SEEDS:
            for arm in ARMS:
                pairs = [(row['document_id'], row['bytes']) for row in by_step[step][seed][arm]]
                require(pairs == reference, f'{seed}/{arm}/{step} document IDs or byte denominators are unpaired')
    return by_step


def pooled_bpb(rows, indexes=None):
    chosen = rows if indexes is None else [rows[index] for index in indexes]
    denominator = sum(row['bytes'] for row in chosen)
    require(denominator > 0, 'pooled byte denominator must be positive')
    return sum(row['bits'] for row in chosen) / denominator


def percentile_interval(by_seed):
    rng = random.Random(BOOTSTRAP_SEED)
    samples = {name: [] for name in CONTRASTS}
    for _ in range(DRAWS):
        indexes = [rng.randrange(DOCUMENTS) for _ in range(DOCUMENTS)]
        per_seed = {
            seed: {arm: pooled_bpb(by_seed[seed][arm], indexes) for arm in ARMS}
            for seed in SEEDS
        }
        for name, (left, right) in CONTRASTS.items():
            samples[name].append(sum(per_seed[seed][left] - per_seed[seed][right]
                                     for seed in SEEDS) / len(SEEDS))
    result = {}
    for name, values in samples.items():
        values.sort()
        result[name] = [values[math.floor(.025 * (DRAWS - 1))],
                        values[math.floor(.975 * (DRAWS - 1))]]
    return result


def recompute_quality(by_step):
    gates, aggregate = {}, {}
    intervals = {}
    for step in STEPS:
        per_seed_arm = {seed: {arm: pooled_bpb(by_step[step][seed][arm]) for arm in ARMS}
                        for seed in SEEDS}
        gates[str(step)] = {}
        intervals[str(step)] = percentile_interval(by_step[step])
        aggregate[str(step)] = {}
        reference_rows = by_step[step][SEEDS[0]]['ordinary']
        for arm in ARMS:
            aggregate[str(step)][arm] = [
                {'document_id': row['document_id'],
                 'bits': sum(by_step[step][seed][arm][index]['bits'] for seed in SEEDS),
                 'bytes': row['bytes'] * len(SEEDS)}
                for index, row in enumerate(reference_rows)
            ]
        for name, (left, right) in CONTRASTS.items():
            contrasts = [per_seed_arm[seed][left] - per_seed_arm[seed][right] for seed in SEEDS]
            mean = sum(contrasts) / len(SEEDS)
            gate = {'mean_bpb': mean, 'per_seed_bpb': contrasts,
                    'bootstrap_95': intervals[str(step)][name]}
            if step == 256:
                gate['pass'] = mean >= .005 and gate['bootstrap_95'][0] > 0 and all(x > 0 for x in contrasts)
            gates[str(step)][name] = gate
    return gates, intervals, aggregate


def verify_reported_quality(evidence, gates, intervals, aggregate):
    reported = evidence.get('quality_gates')
    require(isinstance(reported, dict) and set(reported) == {'64', '256'},
            'reported quality gates lack a snapshot')
    for step in ('64', '256'):
        require(set(reported[step]) == set(CONTRASTS), f'{step} quality gate contrasts differ')
        for name in CONTRASTS:
            for field in ('mean_bpb',):
                close(reported[step][name].get(field), gates[step][name][field],
                      f'quality_gates/{step}/{name}/{field}')
            actual_seed = reported[step][name].get('per_seed_bpb')
            require(isinstance(actual_seed, list) and len(actual_seed) == len(SEEDS),
                    f'quality_gates/{step}/{name}/per_seed_bpb has wrong length')
            for i, value in enumerate(actual_seed):
                close(value, gates[step][name]['per_seed_bpb'][i],
                      f'quality_gates/{step}/{name}/per_seed_bpb/{i}')
            actual_interval = reported[step][name].get('bootstrap_95')
            require(isinstance(actual_interval, list) and len(actual_interval) == 2,
                    f'quality_gates/{step}/{name}/bootstrap_95 must have two endpoints')
            for i, value in enumerate(actual_interval):
                close(value, intervals[step][name][i], f'quality_gates/{step}/{name}/bootstrap_95/{i}')
            if step == '256':
                require(reported[step][name].get('pass') is gates[step][name]['pass'],
                        f'quality_gates/{step}/{name}/pass mismatch')
    for label, expected in (('paired_document_bootstrap_95', intervals),
                            ('aggregated_by_snapshot', aggregate)):
        actual = evidence.get(label)
        require(isinstance(actual, dict) and set(actual) == {'64', '256'}, f'{label} missing a snapshot')
        if label == 'paired_document_bootstrap_95':
            for step in ('64', '256'):
                require(set(actual[step]) == set(CONTRASTS), f'{label}/{step} contrasts mismatch')
                for name in CONTRASTS:
                    endpoints = actual[step][name]
                    require(isinstance(endpoints, list) and len(endpoints) == 2,
                            f'{label}/{step}/{name} must have two endpoints')
                    for i, value in enumerate(endpoints):
                        close(value, expected[step][name][i], f'{label}/{step}/{name}/{i}')
        else:
            for step in ('64', '256'):
                require(set(actual.get(step, {})) == set(ARMS), f'{label}/{step} arms mismatch')
                for arm in ARMS:
                    actual_rows = actual[step][arm]
                    expected_rows = expected[step][arm]
                    require(len(actual_rows) == DOCUMENTS, f'{label}/{step}/{arm} row count mismatch')
                    for i, row in enumerate(actual_rows):
                        require(row.get('document_id') == expected_rows[i]['document_id']
                                and row.get('bytes') == expected_rows[i]['bytes'],
                                f'{label}/{step}/{arm}/{i} identity/denominator mismatch')
                        close(row.get('bits'), expected_rows[i]['bits'], f'{label}/{step}/{arm}/{i}/bits')
    boot = evidence.get('bootstrap', {})
    require(boot.get('draws') == DRAWS and boot.get('seed') == BOOTSTRAP_SEED
            and boot.get('paired_document_ids_shared_across_arms_and_seeds') is True,
            'bootstrap metadata differs from the frozen procedure')
    measurement = evidence.get('measurement', {})
    close(measurement.get('value'), gates['256']['ordinary_minus_unigram']['mean_bpb'],
          'measurement/value')
    require(measurement.get('metric') == 'mean_paired_ordinary_minus_unigram_teacher_free_heldout_bpb_at_256'
            and measurement.get('unit') == 'BPB', 'headline measurement label/unit mismatch')


def verify_cost(evidence):
    cost = evidence.get('cost')
    require(isinstance(cost, dict), 'cost records missing')
    per_arm = cost.get('per_arm')
    require(isinstance(per_arm, dict) and set(per_arm) == set(ARMS), 'cost must include all arms')
    means = {}
    for arm in ARMS:
        records = per_arm[arm]
        require(isinstance(records, list) and len(records) == len(SEEDS),
                f'{arm} cost must contain one record per seed')
        means[arm] = 0.0
        for index, record in enumerate(records):
            fields = ('charged_seconds', 'setup_seconds', 'training_seconds',
                      'evaluation_seconds', 'teardown_seconds',
                      'sampled_high_water_host_bytes', 'sampled_high_water_device_bytes')
            require(isinstance(record, dict) and all(field in record for field in fields),
                    f'{arm} cost record {index} is missing a documented field')
            for field in fields[:5]:
                value = record[field]
                require(isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(value) and value >= 0,
                        f'{arm} cost record {index} has invalid {field}')
            close(record['charged_seconds'], sum(record[field] for field in fields[1:5]),
                  f'{arm} cost record {index} phase sum')
            require(type(record['sampled_high_water_host_bytes']) is int
                    and type(record['sampled_high_water_device_bytes']) is int,
                    f'{arm} cost record {index} memory high-water must be integer bytes')
            require(record['sampled_high_water_host_bytes'] <= 64 * (1 << 30)
                    and record['sampled_high_water_device_bytes'] <= 16 * (1 << 30),
                    f'{arm} cost record {index} exceeds frozen memory cap')
            means[arm] += record['charged_seconds'] / len(SEEDS)
    summary = cost.get('summary')
    require(isinstance(summary, dict) and set(summary) == set(ARMS), 'cost summary lacks all arms')
    ordinary = means['ordinary']
    require(ordinary > 0, 'ordinary mean charged time must be positive')
    noise = cost.get('baseline_noise')
    require(isinstance(noise, dict), 'baseline noise record missing')
    repeats = noise.get('ordinary_repeat_seconds')
    require(isinstance(repeats, list) and len(repeats) == 2,
            'baseline noise must include two ordinary repeats')
    require(all(isinstance(x, (int, float)) and not isinstance(x, bool)
                and math.isfinite(x) and x >= 0 for x in repeats), 'invalid baseline repeat times')
    repeat_delta = abs(repeats[0] - repeats[1])
    close(noise.get('absolute_repeat_difference_seconds'), repeat_delta, 'baseline repeat difference')
    for arm in ARMS:
        row = summary[arm]
        require(isinstance(row, dict), f'{arm} cost summary must be an object')
        difference = abs(means[arm] - ordinary)
        expected = {
            'mean_charged_seconds': means[arm],
            'overhead_vs_ordinary': means[arm] / ordinary - 1,
            'absolute_difference_vs_ordinary_seconds': difference,
        }
        for field, value in expected.items():
            close(row.get(field), value, f'cost/summary/{arm}/{field}')
        require(row.get('difference_exceeds_repeat_noise') is (difference > repeat_delta),
                f'cost/summary/{arm}/difference_exceeds_repeat_noise mismatch')
        require(row.get('within_10_percent') is (means[arm] <= ordinary * 1.10),
                f'cost/summary/{arm}/within_10_percent mismatch')
    wall = cost.get('wall_seconds_through_prewrite_evidence_validation')
    require(isinstance(wall, (int, float)) and not isinstance(wall, bool)
            and math.isfinite(wall) and 0 <= wall <= 7200,
            'reported total wall seconds missing, invalid, or over frozen cap')
    eligibility_elapsed = evidence.get('eligibility_elapsed_seconds_at_measurement_start')
    require(isinstance(eligibility_elapsed, (int, float)) and not isinstance(eligibility_elapsed, bool)
            and math.isfinite(eligibility_elapsed) and eligibility_elapsed >= 0,
            'eligibility elapsed seconds missing or invalid')
    require(eligibility_elapsed + wall <= 7200,
            'eligibility elapsed plus measured wall time exceeds frozen cap')


def check(path):
    with Path(path).open(encoding='utf-8') as source:
        evidence = json.load(source)
    by_step = validate_rows(evidence)
    gates, intervals, aggregate = recompute_quality(by_step)
    verify_reported_quality(evidence, gates, intervals, aggregate)
    verify_cost(evidence)
    return {'status': 'ok', 'seeds': len(SEEDS), 'arms': list(ARMS),
            'documents_per_arm_seed_snapshot': DOCUMENTS,
            'headline_ordinary_minus_unigram_bpb': gates['256']['ordinary_minus_unigram']['mean_bpb'],
            'uniform_minus_unigram_bpb': gates['256']['uniform_minus_unigram']['mean_bpb'],
            'bootstrap_95': intervals['256'], 'cost_arithmetic': 'verified',
            'cost_seed_attribution': 'unavailable: emitted cost arrays contain no seed field'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path, help='emitted evidence.json; never invokes the study driver')
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.evidence), sort_keys=True))
    except (EvidenceError, OSError, json.JSONDecodeError) as error:
        parser.exit(1, f'evidence check failed: {error}\n')


if __name__ == '__main__':
    main()
