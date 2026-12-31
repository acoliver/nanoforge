# Prospective prediction loop

Use this scorecard for new studies only. Existing register entries and completed plan/outcome pairs remain unchanged and are not scored retroactively. The score measures a forecast of one numeric metric, not whether Lean is useful in general.

## One bounded cycle

1. Choose one metric, a numeric threshold and a side (`above` or `below`). Record the empirical prior from an earlier comparable observation. Say what the prior means and name the control that must pass. Do this before deriving or consulting the Lean result.
2. Run `python3 forge.py prior STUDY-ID`. Fill `predictions/STUDY-ID/prior.json` and commit it. The prior commit is the first required provenance point.
3. Do the mathematical work. Then run `python3 forge.py forecast STUDY-ID`. Fill `forecast.json` with the numeric prediction, exact measurement, Lean theorem/source, scope and assumptions. Set `lean_sha256` to the SHA-256 of that committed Lean source file (for example, `shasum -a 256 NanoForge/Vocabulary.lean`). Commit the forecast before running any measurement used for adjudication. The CLI stores the prior commit in the forecast.
4. Run only the planned comparison, control and statistic. Keep one small evidence file with the relevant result and units. Run `python3 forge.py adjudicate STUDY-ID`; fill the observed value, one compact observation, control validity and research decision. Set the evidence path and SHA-256, then commit the evidence and result. The measurement evidence must be committed after the frozen forecast and in the result commit or an earlier commit.
5. Run `python3 forge.py score` after every experiment. It reports `hit`, `miss`, `inconclusive` (invalid control), or `unobserved`. It separately prints the research decision (`advance`, `stop`, `inconclusive`, or `replicate`), so stopping research after a forecast hit does not turn that hit into a miss. It also prints absolute error from the empirical prior and from the post-math forecast, and whether the forecast made no numeric change.

Use a new ID for each changed question or forecast. Do not edit a prior or forecast after its stage commit. The checker verifies committed content, commit ancestry, the cited Lean source and its hash, and the later evidence commit and digest. Missing, future-dated or changed source or evidence is rejected. A forecast without a result stays unobserved. Do not fill results from historical runs.

Invalid frozen attempts stay intact under `archive/predictions/`, with an explicit `inconclusive` reason and links to their prior, forecast and plan commits in `archive/predictions/optimizer-sensitivity-attempts.json`. They are validated and reported as excluded from score. Do not archive an active record merely to avoid a validation failure; active records still fail the normal checks.

At five adjudicated studies, `score` announces that review is due. Inspect hit/miss rates, inconclusive controls, before/after errors, threshold choices and whether the forecast changed the decision. Keep the review in the study discussion or research register; this scorecard does not mark a review complete. The count of proofs is not a prediction score, and a hit does not establish that Lean caused the accuracy.

## Exact new-study format

For example, the following is the content to commit in the two freeze stages, followed by the result fields. The CLI supplies `prior_commit` and `forecast_commit`; copy the values it generated rather than replacing them.

`prior.json`:

```json
{
  "id": "head-tail-next",
  "empirical_prior": "In the prior full-head CPU comparison, 6/6 one-step losses were within 2e-6 of baseline; that does not establish update stability.",
  "prior_value": 0.0,
  "metric": "max absolute one-step loss difference",
  "threshold": 0.00002,
  "expected_side": "below",
  "control": "Dense baseline against itself must remain below 0.00002."
}
```

`forecast.json` (finish and commit before the new comparison):

```json
{
  "id": "head-tail-next",
  "prior_commit": "<commit printed by forge.py forecast>",
  "forecast_value": 0.00001,
  "measurement": "Maximum absolute loss difference after one complete optimizer update, across the predeclared deterministic CPU fixture.",
  "lean": "NanoForge/Vocabulary.lean#tiled_training",
  "lean_sha256": "<sha256 of the committed Lean source file>",
  "scope": "Ordered full-support objective under the abstract operations in the theorem; this forecast concerns one PyTorch CPU update only.",
  "assumptions": "The fixture uses identical parameters, labels, update and numeric precision; finite-precision optimizer behavior is not proved."
}
```

`result.json` (complete after measuring; value is illustrative only):

```json
{
  "id": "head-tail-next",
  "forecast_commit": "<commit printed by forge.py adjudicate>",
  "research_decision": "stop",
  "control_valid": true,
  "observation": "Dense self-control passed; maximum candidate difference was 0.000031.",
  "value": 0.000031,
  "evidence": "studies/head-tail-next/cpu-observation.json",
  "evidence_sha256": "<sha256 of the committed compact evidence file>"
}
```

Here the forecast is a miss, while `stop` is the research decision. For a clean pass below threshold the numeric status is a hit. Record only what the experiment measured; do not claim the theorem predicted optimizer behavior that was outside its scope.

## Commands

```sh
python3 forge.py prior head-tail-next
# Fill and commit predictions/head-tail-next/prior.json
python3 forge.py forecast head-tail-next
# Fill and commit predictions/head-tail-next/forecast.json
python3 forge.py adjudicate head-tail-next
# Run planned experiment, write compact evidence, fill result, commit both
python3 forge.py score
```

IDs use the existing lower-case slug convention. The commands create stage templates and refuse to overwrite them. The record format is intentionally a small JSON scorecard, not a command runner or general experiment DSL.
