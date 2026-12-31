# Past-only count-teacher child

## Result

The single authorized `forge.py loop --run --seconds 86400 --max-studies 1` launch stopped during preflight. The frozen source, tokenizer, token-byte and corpus fingerprints matched, and the synthetic adapter pilot passed. The real harness then rejected nine zero-byte entries in the pinned token-byte table at token IDs 32759 through 32767. It initialized no model, performed no optimizer updates, and produced no heldout BPB values. The study is inconclusive, not a forecast miss. No retry was made.

The forecast was +0.005 BPB for ordinary-minus-count and +0.005 BPB for permuted-minus-count. Neither contrast was measured. The result record's numeric zero is only the unavailable-value placeholder used when controls are invalid.

## Interpretation

The preflight failure identifies an assumption that was not covered by the frozen fixture: the harness required every token-byte entry to be positive. The local run stopped before MPS model execution, so the result says nothing about the count teacher's quality, mechanism, or cost. The pilot and fingerprint checks passed independently and do not replace the failed real preflight.

`Counts.no_training_implication` remains a boundary on the forecast rationale. Its exact binary counterexample shows that an offline scoring gain does not entail a training benefit; it neither predicts nor explains this failed launch. No paired BPBs, contrast with permutation, statistical uncertainty interval, model-arm cost, or memory measurement are available.

A new child would need to inspect the pinned token-byte semantics, define a BPB-consistent treatment of zero-byte tokens, test that case, and freeze a new forecast. This frozen study must not be rerun.

## Evidence chain

- [Frozen plan](../plans/count-teacher-past-only-child.json)
- [Prior and forecast](../predictions/count-teacher-past-only-child/forecast.json)
- [Adjudication](../predictions/count-teacher-past-only-child/result.json)
- [Compact preflight evidence](../studies/count-teacher-past-only-child/evidence.json)
- [Input fingerprints](../studies/count-teacher-past-only-child/data-fingerprints.json)
- [Harness and tests](../tools/count_teacher_past_only.py) · [tests](../tools/test_count_teacher_past_only.py)
- [Lean boundary](../studies/scale/Counts.lean#no_training_implication)
- [Retrospective](../retrospectives/count-teacher-past-only-child.md)
