# Q2 reproduction closeout

**Attempt:** One frozen replay from source `13ab264`, limited to 14,400 seconds. The supervisor reached calibration progress 1024/1024 and last reported evaluation progress 64/512. That progress line is not an exact completed-row count. It then recorded `Q2 FAILED`; the supervisor exited 1 after timeout.

**Independent disposition:** `tools/q2_closeout.py` returned `failed`, with no credit. The ordered calibration and evaluation splits and all recorded exclusion fields match the archived reference. A SHA-256 fingerprint was recorded for reconstructed heads only; their contents were not inspected or validated. The NLL arrays and parity record are absent, so no numerical parity comparison was possible.

**Post-run CPU preflight:** Blocked with the exact decision `uncertain process command line`. There is no evidence to assert contention or a clean host. No child was launched and no timing result exists.

**Decision:** Inconclusive, with no forecast credit and no retry. Keep static as comparator; Q5 remains blocked. This closeout does not establish real readout parity or performance.

**Evidence:** [compact closeout record](../studies/q2-reproduction-closeout/evidence.json). The earlier [fixture outcome](../outcomes/readout-folded-path.json) remains unchanged and applies only to its synthetic arithmetic check.
