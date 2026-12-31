"""Chronological prospective-prediction records for NanoForge."""
from pathlib import Path
import hashlib
import json
import math
import re
import subprocess as sp
import sys

slug = re.compile('[a-z][a-z0-9-]{2,63}')
prior_fields = ('id', 'empirical_prior', 'prior_value', 'metric', 'threshold',
                'expected_side', 'control')
forecast_fields = ('id', 'prior_commit', 'forecast_value', 'measurement', 'lean',
                   'lean_sha256', 'scope', 'assumptions')
result_fields = ('id', 'forecast_commit', 'research_decision', 'control_valid',
                 'observation', 'value', 'evidence', 'evidence_sha256')

def require(ok, message):
    if not ok:
        sys.exit(message)

def read(path):
    return json.loads(path.read_text())

def git(*args):
    return sp.check_output(['git', *args]).decode().strip()

def committed(path):
    name = str(path)
    require(sp.run(['git', 'cat-file', '-e', 'HEAD:' + name], stdout=sp.DEVNULL,
                   stderr=sp.DEVNULL).returncode == 0, 'Uncommitted prediction file ' + name)
    raw = sp.check_output(['git', 'show', 'HEAD:' + name])
    require(raw == path.read_bytes(), 'Changed committed prediction file ' + name)
    return git('log', '-1', '--format=%H', 'HEAD', '--', name)

def ancestor(first, later):
    return sp.run(['git', 'merge-base', '--is-ancestor', first, later]).returncode == 0


def validate_lean(forecast, forecast_commit, key):
    name, _, declaration = forecast['lean'].partition('#')
    path = Path(name)
    require(not path.is_absolute() and path.is_file() and Path.cwd() in path.resolve().parents,
            'Missing local Lean source ' + key)
    if declaration:
        require(re.search(r'\b(?:theorem|def|lemma)\s+' + re.escape(declaration) + r'\b',
                          path.read_text()), 'Unknown Lean declaration ' + key)
    source_commit = committed(path)
    require(ancestor(source_commit, forecast_commit), 'Lean source changed after forecast ' + key)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == forecast['lean_sha256'],
            'Changed Lean source ' + key)

def validate_fields(data, keys, name):
    require(set(data) == set(keys), 'Unexpected or missing fields in ' + name)
    for key in keys:
        if key not in ('prior_value', 'threshold', 'forecast_value', 'value', 'control_valid'):
            require(isinstance(data[key], str) and data[key].strip() and data[key] != 'TODO',
                    'Complete ' + name + ' / ' + key)
    for key in ('prior_value', 'threshold', 'forecast_value', 'value'):
        if key in data:
            require(type(data[key]) in (int, float) and math.isfinite(data[key]),
                    'Finite numeric ' + name + ' / ' + key)
    if 'expected_side' in data:
        require(data['expected_side'] in ('above', 'below'), 'expected_side must be above or below')
    if 'control_valid' in data:
        require(type(data['control_valid']) is bool, 'control_valid must be true or false')

def base(key):
    require(slug.fullmatch(key or ''), 'Supply a fresh lower-case slug')
    return Path('predictions', key)

def create_prior(key):
    root = base(key)
    require(not root.exists(), 'Prediction already exists: ' + key)
    root.mkdir(parents=True)
    data = {k: ('above' if k == 'expected_side' else 0 if k in ('prior_value', 'threshold') else 'TODO')
            for k in prior_fields}
    data['id'] = key
    (root / 'prior.json').write_text(json.dumps(data, indent=2) + '\n')
    print(root / 'prior.json')

def create_forecast(key):
    root = base(key)
    prior = root / 'prior.json'
    require(prior.is_file(), 'Missing prior for ' + key)
    validate_fields(read(prior), prior_fields, key + ' prior')
    prior_commit = committed(prior)
    path = root / 'forecast.json'
    require(not path.exists(), 'Forecast already exists: ' + key)
    path.write_text(json.dumps({'id': key, 'prior_commit': prior_commit,
                                'forecast_value': 0, 'measurement': 'TODO', 'lean': 'TODO',
                                'lean_sha256': 'TODO', 'scope': 'TODO', 'assumptions': 'TODO'}, indent=2) + '\n')
    print(path)

def create_result(key):
    root = base(key)
    forecast_path = root / 'forecast.json'
    require(forecast_path.is_file(), 'Missing forecast for ' + key)
    validate_fields(read(forecast_path), forecast_fields, key + ' forecast')
    forecast_commit = committed(forecast_path)
    path = root / 'result.json'
    require(not path.exists(), 'Result already exists: ' + key)
    path.write_text(json.dumps({'id': key, 'forecast_commit': forecast_commit,
                                'research_decision': 'TODO', 'control_valid': False,
                                'observation': 'TODO', 'value': 0,
                                'evidence': 'TODO', 'evidence_sha256': 'TODO'}, indent=2) + '\n')
    print(path)

def validate_archive():
    path = Path('archive/predictions/optimizer-sensitivity-attempts.json')
    if not path.exists():
        return 0
    attempts = read(path)
    require(isinstance(attempts, list), 'Invalid archived prediction attempts')
    for attempt in attempts:
        require(set(attempt) == {'id', 'status', 'reason', 'prior_commit',
                                 'forecast_commit', 'plan_commit', 'evidence'},
                'Invalid archived prediction attempt fields')
        require(slug.fullmatch(attempt['id']) and attempt['status'] == 'inconclusive'
                and isinstance(attempt['reason'], str) and attempt['reason'].strip()
                and isinstance(attempt['evidence'], str) and attempt['evidence'].strip(),
                'Invalid archived prediction attempt ' + str(attempt.get('id')))
        for key in ('prior_commit', 'forecast_commit', 'plan_commit'):
            commit = attempt[key]
            require(isinstance(commit, str) and re.fullmatch('[0-9a-f]{40}', commit)
                    and sp.run(['git', 'cat-file', '-e', commit + '^{commit}'],
                               stdout=sp.DEVNULL, stderr=sp.DEVNULL).returncode == 0,
                    'Invalid archived commit link ' + str(attempt['id']) + ' / ' + key)
    return len(attempts)


def audit_exclusions():
    path = Path('audits/predictive-exclusions.json')
    if not path.exists():
        return {}
    rows = read(path)
    require(isinstance(rows, list), 'Invalid predictive audit exclusions')
    exclusions = {}
    for row in rows:
        require(set(row) == {'id', 'reason', 'evidence', 'prior_commit'}
                and slug.fullmatch(row['id']) and row['id'] not in exclusions
                and all(isinstance(row[key], str) and row[key].strip()
                        for key in ('reason', 'evidence', 'prior_commit'))
                and re.fullmatch('[0-9a-f]{40}', row['prior_commit']),
                'Invalid predictive audit exclusion')
        exclusions[row['id']] = row
    return exclusions


def threshold_side(value, threshold):
    if value < threshold:
        return 'below'
    if value > threshold:
        return 'above'
    return 'equal'


def review_ledger(result_ids):
    path = Path('audits/forecast-review-ledger.json')
    if not path.exists():
        return set()
    committed(path)
    ledger = read(path)
    require(set(ledger) == {'reviews'} and isinstance(ledger['reviews'], list),
            'Invalid forecast review ledger')
    reviewed = set()
    review_ids = set()
    for review in ledger['reviews']:
        require(set(review) == {'id', 'result_ids'}
                and isinstance(review['id'], str) and review['id'].strip()
                and review['id'] not in review_ids and isinstance(review['result_ids'], list)
                and review['result_ids'], 'Invalid forecast review entry')
        review_ids.add(review['id'])
        for key in review['result_ids']:
            require(isinstance(key, str) and key not in reviewed,
                    'Duplicate or invalid reviewed result ID')
            require(key in result_ids, 'Review references missing committed result ' + str(key))
            result_path = Path('predictions') / key / 'result.json'
            committed(result_path)
            reviewed.add(key)
    return reviewed


def score():
    archived = validate_archive()
    if archived:
        print(f'Archived inconclusive attempts: {archived} (excluded from score)')
    exclusions = audit_exclusions()
    for key, row in sorted(exclusions.items()):
        print(f'{key}: excluded from predictive credit; {row["reason"]}')
    records = sorted(Path('predictions').glob('*/prior.json')) if Path('predictions').exists() else []
    if not records:
        print('No prospective studies')
        return
    adjudicated = 0
    corrected_misses = 0
    spoiled_hits = 0
    result_ids = {path.parent.name for path in Path('predictions').glob('*/result.json')}
    reviewed = review_ledger(result_ids)
    for prior_path in records:
        key = prior_path.parent.name
        forecast_path = prior_path.parent / 'forecast.json'
        result_path = prior_path.parent / 'result.json'
        validate_fields(read(prior_path), prior_fields, key + ' prior')
        prior_commit = committed(prior_path)
        if key in exclusions:
            continue
        prior = read(prior_path)
        require(prior['id'] == key, 'Mismatched prior id ' + key)
        if not forecast_path.exists():
            print(f'{key}: unobserved (prior recorded; forecast not frozen)')
            continue
        validate_fields(read(forecast_path), forecast_fields, key + ' forecast')
        forecast_commit = committed(forecast_path)
        forecast = read(forecast_path)
        require(forecast['id'] == key, 'Mismatched forecast id ' + key)
        require(forecast['forecast_value'] != prior['threshold'],
                'Forecast is exactly on the frozen threshold ' + key)
        require(forecast['prior_commit'] == prior_commit and ancestor(prior_commit, forecast_commit),
                'Invalid prior/forecast chronology ' + key)
        validate_lean(forecast, forecast_commit, key)
        if not result_path.exists():
            print(f'{key}: unobserved (forecast frozen; measurement pending)')
            continue
        validate_fields(read(result_path), result_fields, key + ' result')
        result = read(result_path)
        require(result['id'] == key, 'Mismatched result id ' + key)
        result_commit = committed(result_path)
        require(result['forecast_commit'] == forecast_commit and ancestor(forecast_commit, result_commit),
                'Invalid forecast/result chronology ' + key)
        require(result['research_decision'] in ('advance', 'stop', 'inconclusive', 'replicate'),
                'Invalid research decision ' + key)
        evidence_path = Path(result['evidence'])
        require(not evidence_path.is_absolute() and evidence_path.is_file()
                and Path.cwd() in evidence_path.resolve().parents,
                'Missing local evidence ' + key)
        evidence_commit = committed(evidence_path)
        require(ancestor(forecast_commit, evidence_commit) and ancestor(evidence_commit, result_commit),
                'Evidence must be committed after forecast and before result ' + key)
        actual_digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        require(actual_digest == result['evidence_sha256'], 'Changed evidence ' + key)
        require(result['observation'].strip(), 'Missing compact observation ' + key)
        if not result['control_valid']:
            print(f'{key}: inconclusive; research={result["research_decision"]}; '
                  'numerical comparison suppressed because controls are invalid')
            print(f'  {result["observation"]}; numeric status unavailable')
            adjudicated += 1
            continue
        hit = (result['value'] > prior['threshold'] if prior['expected_side'] == 'above'
               else result['value'] < prior['threshold'])
        status = 'hit' if hit else 'miss'
        before = abs(prior['prior_value'] - result['value'])
        after = abs(forecast['forecast_value'] - result['value'])
        no_change = prior['prior_value'] == forecast['forecast_value']
        prior_side = threshold_side(prior['prior_value'], prior['threshold'])
        forecast_side = threshold_side(forecast['forecast_value'], prior['threshold'])
        observed_side = threshold_side(result['value'], prior['threshold'])
        scoreable_direction = prior_side != 'equal' and observed_side != 'equal'
        prior_direction = ('unscored' if not scoreable_direction
                           else 'hit' if prior_side == observed_side else 'miss')
        forecast_direction = ('unscored' if not scoreable_direction
                              else 'hit' if forecast_side == observed_side else 'miss')
        reversal = scoreable_direction and forecast_side != prior_side
        if prior_direction != 'unscored' and forecast_direction != 'unscored':
            if prior_direction == 'miss' and forecast_direction == 'hit':
                corrected_misses += 1
            elif prior_direction == 'hit' and forecast_direction == 'miss':
                spoiled_hits += 1
        print(f'{key}: {status}; research={result["research_decision"]}; '
              f'before-error={before:g}; after-error={after:g}; no-change={str(no_change).lower()}')
        print(f'  {result["observation"]}; threshold={prior["threshold"]:g} {prior["expected_side"]}; '
              f'actual={result["value"]:g}; prior-direction={prior_direction}; '
              f'forecast-direction={forecast_direction}; reversal={str(reversal).lower()}')
        adjudicated += 1
    print(f'Directional changes: corrected misses={corrected_misses}; spoiled hits={spoiled_hits}')
    due = sorted(result_ids - reviewed)
    if len(due) >= 5:
        print(f'Review due: {len(due)} committed result IDs not yet reviewed: {", ".join(due)}')
    else:
        print(f'Review cadence: {len(due)} unreviewed committed result IDs; next review due at 5.')
