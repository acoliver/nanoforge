# NanoForge operator loop

Run commands from `nanoforge/`. The loop is local and read-only: it validates the plan/outcome queue, checks prediction chronology and evidence, prints the current scorecard and names the next legitimate action. It does not run an experiment or execute a plan's command field.

```sh
python3 forge.py loop
python3 forge.py next
python3 forge.py show head-tail-durability
```

Run `loop` at the start of a work session and after each commit that changes plans, prediction records, outcomes or evidence. Run `lint`, `history` and `score` before committing an outcome; run `check` for the repository verification pass. Keep one active study per branch. For a planned item, inspect the plan, implement and validate controls, then commit the plan and test before measurement. If the active study fails a control, stop and record `inconclusive`. Do not let the loop retry or advance a failed study.

## Phase gates and chronology

A prior is frozen only when its exact JSON is committed. `forecast` reads that committed prior and captures the commit that last changed the prior file, not the current HEAD. Unrelated commits between stages do not change that provenance. If the prior file has uncommitted edits, the stage command fails. Commit the forecast before observing any compared measurement. `adjudicate` likewise requires a committed forecast. Commit the compact measurement evidence after the forecast and before the result. `score` checks file contents against HEAD, ancestry, Lean source digest and evidence digest, then reports numeric status separately from research decision.

Use this cadence:

```sh
# Prior stage, before mathematical work that could move the estimate
python3 forge.py prior STUDY-ID
# Fill prior.json, then commit it

# Forecast stage, after the math but before any comparison used to judge it
python3 forge.py forecast STUDY-ID
# Fill forecast.json and lean_sha256 from the committed Lean source, then commit it

# Measurement stage only after the frozen forecast commit
# Run only the plan's command; preserve compact evidence under studies/ and logs under runs/
python3 forge.py adjudicate STUDY-ID
# Fill result.json; include evidence committed after forecast and before result, then commit
python3 forge.py score
python3 forge.py loop
```

A prior without a forecast is `unobserved`. A forecast without a result is `unobserved` and is not authorization to run any command other than the already frozen plan. A failed preflight blocks scoring. A valid measurement below a frozen `below` threshold (or above an `above` threshold) is a `hit`; the independent research decision may still be `stop`. Broken controls are `inconclusive`, not misses. Never revise the threshold or forecast after observing the comparison. A changed question or forecast needs a new ID.

The prediction generator obtains stage revisions from the commit that contains each exact stage file. It checks that the file at HEAD is byte-for-byte identical before returning that commit. For result scoring, the evidence commit must descend from the forecast and be an ancestor of the result commit. Therefore a later unrelated commit does not scramble the prior revision, and an evidence file added after the result is rejected. The loop and scorecard do not run commands from plan JSON.

## Optimizer sensitivity closeout

Four optimizer attempts are archived as `inconclusive`. The initial harness errored during tensor-based optimizer membership before any compared loss, gradient or update. The retry's prior/forecast commit mismatch stopped validation before measurement. The final attempt put the gradient-bearing loss inside `torch.no_grad()` and backward failed. Cycle two had an incorrect prior commit and was rejected before measurement. These defects are not threshold misses and are not empirical observations.

The measured child has valid chronology and controls. Its threshold was 0.0002, expected side `below`, and its point forecast stayed at the empirical prior 0.000100628. The result is a score `hit` with research decision `stop`: tile 64 measured 1.341104507446289e-6 and tile 257 measured 1.9371509552001953e-6. The frozen claim refers to the first completed tile; the metric field and observed result use the maximum across completed arms. Both arm values are below threshold, and the reported maximum is 1.9371509552001953e-6. The score is therefore a hit under either wording. This note makes that distinction explicit; it does not alter the forecast, threshold, observations or score.

The evidence is one synthetic seed, one update and one tensor on the pinned CPU setup. It does not show durability, training quality or speed, and the scalar Lean witness does not explain the observed result.

## Next legitimate work

The queued `head-tail-durability` plan labels 3111–3113 were already measured by the earlier head-tail screen. That plan is recorded as unrun and inconclusive; its frozen claim was not edited. The fresh child `head-tail-fresh` froze labels 4111–4113, a Lean-backed forecast and a hard-stop harness before comparison. Its pre-comparison real-model control stopped with `KeyError: 0` on the pinned string-keyed `ModuleDict`, with zero reserved-seed rows. It is inconclusive, not a forecast miss, and must not be retried.

The new child `head-tail-fresh-module-map` fixed the identity lookup, passed its real-model controls on throwaway seed 990731, and froze labels 5111–5113 before comparison. The pilot stopped on its own update-4 parameter miss and earned no hit. The committed comparison stopped on its first valid miss at seed 5111/tile 64/update 1: `lm_head.weight` difference 0.002288034651428461 against 0.0002, normalized ratio 11.440173257142305; second-input logits also exceeded their gate. The forecast score is a hit and the research decision is stop. No later tile or seed ran.

Do not continue this frozen plan or profile. Any later durability question needs a new child with unused labels and a separately committed protocol. Preserve the current gates: CE 2e-6, gradients 2e-5, parameters 2e-4, optimizer-state tensors 2e-4, exact scalar clocks and second-input logits 2e-3.

## Local Mac bridge

For an independent proof/toolchain check on the local Mac, use the existing `/Volumes/ext3/nanoforge-cache/run-pinned-bridge` helper. It copies only NanoForge source and bridge files into `/Volumes/ext3/nanoforge-cache/worktree`, points Lean and Python at the existing pinned local toolchain and venv, and puts temporary/cache data under `/Volumes/ext3/nanoforge-cache`. It does not modify another repository. Its optional argument selects the pinned nanochat checkout; default is `/Volumes/ext3/acoliver/projects/nanochat/branch-1/nanochat-pinned`.

```sh
/Volumes/ext3/nanoforge-cache/run-pinned-bridge
# or explicitly:
/Volumes/ext3/nanoforge-cache/run-pinned-bridge /Volumes/ext3/acoliver/projects/nanochat/branch-1/nanochat-pinned
```

Run the bridge before the durability harness when proof/toolchain integration is relevant. A bridge pass checks the Lean/PyTorch fixture, not optimizer durability. Do not profile through the bridge or treat bridge time as a model measurement.
