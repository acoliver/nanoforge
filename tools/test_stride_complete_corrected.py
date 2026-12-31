"""Adapter contract checks for the corrected complete-update harness."""
import json

import forge


def test_adapter_accepts_exact_shape():
    payload = {"status": "ok", "controls_valid": True,
               "measurement": {"metric": "complete_update_mean_saving_pct",
                               "value": -3.25, "unit": "percent"}}
    assert forge.measurement_status(json.dumps(payload)) == "complete"


def test_adapter_rejects_extra_diagnostics():
    payload = {"status": "ok", "controls_valid": True,
               "measurement": {"metric": "complete_update_mean_saving_pct",
                               "value": 1.0, "unit": "percent"},
               "diagnostics": {}}
    assert forge.measurement_status(json.dumps(payload)) == "invalid-measurement"


def test_adapter_rejects_failed_controls():
    payload = {"status": "ok", "controls_valid": False,
               "measurement": {"metric": "complete_update_mean_saving_pct",
                               "value": 1.0, "unit": "percent"}}
    assert forge.measurement_status(json.dumps(payload)) == "controls-failed"
