"""One N08 reproduction. See reports/q2-reproduction.md."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np
from scripts import pbf_readout_nested as n
import readout_folded_fixture as fixture


def check_ids(c, e, calibration, evaluation):
    if (c != calibration or e != evaluation or len(c) != 1024 or len(e) != 512
            or len(set(c + e)) != 1536):
        raise ValueError('ordered split mismatch or leakage')


def error(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('invalid comparison')
    return fixture.max_error(a, b)


def require_limit(errors, limit):
    if max(errors.values()) > limit:
        raise ValueError(errors)


def parity(rows, heads, stored, direct):
    tokenizer = n.get_tokenizer()
    bos = tokenizer.get_bos_token_id()
    model, _, captured, hook = n.transfer._model('mps')
    oi = n.verified.causal_prediction_positions(9, 64)
    corrections, losses = {}, {}
    for i, (_, tokens) in enumerate(rows):
        history, targets = tokens[:128], tokens[128:192]
        _, hidden = n.transfer._pass(model, captured, history + targets, 'mps')
        inputs = n.overlap.overlap_input(bos, history, targets[:-1])
        replay, local = n.transfer._pass(model, captured, inputs, 'mps')
        remote = np.repeat(n.overlap.remote_feature(hidden)[None, :], 64, axis=0)
        r = n._standardized(remote, heads['rmean'], heads['rscale']) @ heads['rbasis']
        l = n._standardized(local[8:72], heads['lmean'], heads['lscale']) @ heads['lbasis']
        b = n._bucket_rows(tokens, tokenizer)
        nested = (r, l, b, heads['nested_coef'], heads['nested_bias'])
        static = (r, b, heads['static_coef'], heads['static_bias'])
        for name, a, z in (
            ('replay_nested', fixture.direct_nested(*nested), fixture.folded_nested(*nested)),
            ('replay_static', fixture.static_direct(*static), fixture.static_cached(*static)),
        ):
            corrections[name] = max(corrections.get(name, 0), error(a, z))
            x, y = (n._loss(replay[oi] + pred, targets) for pred in (a, z))
            losses[name] = max(losses.get(name, 0), error(x, y), error(x, direct[name][i]),
                               error(x, stored[name][i]), error(y, stored[name][i]))
        require_limit(corrections, fixture.TOLERANCE)
        require_limit(losses, fixture.NLL_TOLERANCE)
    hook.remove()
    return {'correction': corrections, 'nll': losses}


def run(out):
    archive = n.OUT
    if out.parent.resolve() != Path(os.environ['TMPDIR']) or shutil.disk_usage(out.parent).free < 16 * 2**30:
        raise ValueError('need new external scratch and 16 GiB free')
    out.mkdir()
    ids = archive / 'document-hashes.json'
    original = archive / 'nll-arrays.npz'
    for path, digest in [
        (Path(n.__file__), '60bac6a4770f38133f29a9c144969b8f88c3fd4a669566b5eff075e24091e979'),
        (ids, 'a569176c2d584e610213acc7c99dcea357a4e4347cfb97e4fbb8fbaccf9c937f'),
        (original, '56d7251aec862da340cd93dcc19acd14dad8024ef0850371b68dfc9a35e8a627'),
        (n.verified.RUN / 'model_256.pt', 'bf8f1accd566a71e3e90ea2f4bbb22c53876b00cb77d63896644313b36a41de9'),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(path)
    expected = json.loads(ids.read_text())
    rows, penalties = [], []
    select, fit, ridge = n._documents, n._fit_models, n.transfer.ridge_fit

    def documents(tokenizer, token_bytes, calibration):
        selected, counts, size = select(tokenizer, token_bytes, calibration)
        check_ids(calibration, [h.hex() for h, _ in selected], expected['calibration'], expected['evaluation'])
        leak = json.loads((archive / 'leakage-checks.json').read_text())
        if counts != leak['intersection_counts'] or size != leak['eligible_source_documents']:
            raise ValueError('exclusion mismatch')
        rows.extend(selected)
        return selected, counts, size

    def record(gram, cross, penalty):
        penalties.append(penalty)
        return ridge(gram, cross, penalty)

    def freeze(*args):
        models = fit(*args)
        coef, bias = zip(*models['static'])
        arrays = {k: v for k, v in models.items() if k != 'static'}
        arrays.update(static_coef=np.stack(coef), static_bias=np.stack(bias), penalties=penalties)
        if len(penalties) != 11 or not all(np.isfinite(v).all() for v in arrays.values()):
            raise ValueError('invalid fit')
        with (out / 'heads.npz').open('xb') as f:
            np.savez(f, **arrays)
        return models

    with patch.object(n, 'OUT', out), patch.object(n, '_documents', documents), \
            patch.object(n, '_fit_models', freeze), patch.object(n.transfer, 'ridge_fit', record):
        n.run('mps')
    stored, direct = (dict(np.load(path)) for path in (original, out / original.name))
    if stored.keys() != direct.keys() or len(stored) != 7 or any(
            v.shape != (512, 64) or v.dtype != np.float32 for v in [*direct.values(), *stored.values()]):
        raise ValueError('loss schema mismatch')
    errors = {k: error(stored[k], direct[k]) for k in stored}
    print('direct', errors, flush=True)
    require_limit(errors, fixture.NLL_TOLERANCE)
    result = parity(rows, dict(np.load(out / 'heads.npz')), stored, direct)
    result['direct'] = errors
    (out / 'parity.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
