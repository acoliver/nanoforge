"""Pure validation helpers shared by Q2 replay and its focused tests."""

import numpy as np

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
