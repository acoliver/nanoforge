# NanoForge operator loop

Work on `main` or a temporary branch, one study ID per question. Switch branches in place when possible. For parallel work, put temporary worktrees under `.scratch/worktrees/` in the primary checkout. Keep writes within the working directory and its subdirectories, including work by other agents.

Run checks through `tools/local-env`. It sets `TMPDIR` to `.scratch/tmp`, disables Python bytecode writes and keeps caches in `.scratch/`. Lean builds in `.lake/build`. Keep durable logs, run records and holdouts in the primary checkout's `runs/`. From a nested worktree, point `NANOCHAT_PINNED` at the existing read-only dependency. Run studies that need the primary holdout or attempt records from the primary checkout.

Run `loop` at session start and after changes to plans, predictions, outcomes or evidence. Without `--run` it checks the queue and scorecard without executing a study. Run `lint`, `history` and `score` before committing an outcome. Use `check` for repository verification.

```sh
tools/local-env python3 forge.py loop
tools/local-env python3 forge.py next
tools/local-env python3 forge.py show ID
tools/local-env python3 forge.py lint
tools/local-env python3 forge.py history
tools/local-env python3 forge.py score
tools/local-env python3 forge.py check
tools/local-env python3 -m unittest discover -s tools -p 'test_q2_closeout.py'
tools/local-env bridge
```

Publish authorized NanoForge milestones to `origin/main`. Push the prior and the frozen forecast before measurement. Publish outcomes and retrospectives after verification. Push without force and compare the remote revision to local `HEAD`. Do not install a push hook. The [project instructions](../AGENTS.md) apply to delegated work too.

## Finish a branch

1. Check the diff and run the relevant tests. Merge the finished work into `main` with its history intact so the forecast and evidence commits remain reachable. Include negative and inconclusive results.
2. Push `main`. Check that the published revision contains the topic tip. A topic push alone leaves the task open.
3. Check the worktree for staged, unstaged, untracked and ignored files. Preserve unique records in the primary checkout and verify the copies. Stop if anything is unaccounted for.
4. Remove the task's clean temporary worktree with `git worktree remove`. Delete its merged local branch and any corresponding remote topic after checking its tip has not advanced. Remove only the disposable files you created. Never delete the whole scratch directory.
5. Check `git status`, `git worktree list`, local branches and remote heads. Report any remaining work or cleanup blocker rather than forcing deletion.

Historical plans, including the old row-staging and stride measurement drivers, may name external scratch paths. Preserve their sources and records. Do not rerun them. A new study needs its own ID, local output paths and controls. If a control fails, record `inconclusive` and stop without retrying.

Browse [mathematical models](../models/README.md), [experiment reports](../reports/README.md) and [retrospectives](../retrospectives/README.md) for the supporting records.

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

The prediction generator obtains stage revisions from the commit that contains each exact stage file. It checks that the file at HEAD is byte-for-byte identical before returning that commit. For result scoring, the evidence commit must descend from the forecast and be an ancestor of the result commit. Therefore a later unrelated commit does not scramble the prior revision, and an evidence file added after the result is rejected. The no-argument loop and scorecard do not run commands from plan JSON.

## Explicit bounded execution

`loop` remains read-only unless `--run` is present. Use `--run` only for an authorized, eligible study, never for routine checks. The opt-in path selects committed plans with a frozen prior and post-Lean forecast, no plan outcome, no prediction result, and no prior loop evidence. It orders eligible IDs lexically. Archived, measured, or previously launched studies are not rerun. A plan's `command` must be a JSON-encoded argv array whose first element is `python3` and whose script is a committed, non-symlink `tools/*.py` file. Shell text, environment assignments, absolute script paths, and commands outside that local Python-script boundary are rejected. Review the script and commit it with the plan before execution.

Each child process receives only argv, never a shell. Its stdout must be exactly one JSON object with this adapter shape:

```json
{"status":"ok","controls_valid":true,"measurement":{"metric":"loss","value":0.25,"unit":"nats"}}
```

The metric and unit must be nonempty strings and value a finite number. The top-level object must contain exactly `status`, `controls_valid` and `measurement`; the measurement object must contain exactly `metric`, `value` and `unit`. Additional diagnostics belong in the study evidence file, not stdout. A nonzero exit, timeout, invalid output, or `controls_valid: false` stops the queue with a distinct local status. Audits in `audits/execution-prerequisites.json` may name committed prerequisite files for an individual plan. Each named file must exist and match its committed `HEAD` bytes. For `count-unigram-committed256`, `ordered-identities.json` and `approval.json` must both be committed. The approval has exactly `study_id`, `approved`, `independent`, `reviewer`, `author` and `manifest_sha256`; it names this study, sets both booleans to true, binds the exact manifest SHA256 and names nonempty reviewer and author identities that differ. Until those checks pass, `next` and `loop` show the plan as waiting, and `loop --run` skips it without launching its command. Once the approved files are committed, the already frozen plan command becomes eligible; it still requires the explicit run gate. Do not create an outcome skeleton before Forge `--run` completes. Preserve the one-attempt rule and do not retry a failed launch.

The loop writes an exclusive `runs/loop/ID.running` marker before launch and a new `runs/loop/ID.json` record afterwards. A leftover `.running` marker means inspect the interrupted process and its side effects; do not delete the marker to retry. Records include argv, stdout, stderr, exit disposition and HEAD, remain local, and are never copied to `outcomes/`. They are evidence for a human to review, not automatic adjudication, promotion, training, or authorization for external compute. The runner checks HEAD and the committed plan, prior, forecast and script before and after every child. It does not change prediction records. The scorecard reads `audits/predictive-exclusions.json` and reports each listed study as excluded from predictive credit; excluded IDs are also omitted from loop launch candidates. The exclusion manifest is an explicit audit overlay, not a change to frozen study records or thresholds. Count-teacher workflows must reject reused seeds and reused train or heldout row-group selectors before an independent holdout can proceed.

Both bounds are mandatory. `--seconds` is a positive integer wall timeout for each child, and `--max-studies` is the maximum number launched in this invocation. Example after reviewing the eligible queue and scripts (a plan with unmet audit prerequisites remains waiting):

```sh
python3 forge.py loop --run --seconds 120 --max-studies 2
```

Inspect `runs/loop/*.json` and the script's intended output paths. If controls fail or a process fails, leave the record in place, diagnose it, and make a new child study for a changed protocol. For a valid measurement, add the compact observation and evidence to the study through the normal post-forecast commit and adjudication steps; do not treat the loop record as a score or overwrite a prior result. The gate command for `--run` deliberately does not retry existing evidence.

## Score quality and pilot

Run `python3 forge.py score` after every completed forecast/result cycle and periodically review the numeric before-error and after-error alongside the separate research decision. The headline post-analysis hit/miss remains the original test against the frozen prior's `expected_side`; it does not change when the post-analysis point forecast moves to the other side. The frozen threshold and `expected_side` remain only in `prior.json`. A forecast may be strictly above or below that threshold, but an exact-boundary forecast is rejected.

The scorecard also compares each numeric point independently with that same threshold. It reports prior and forecast directional hit/miss against the observed strict side, plus whether the forecast reversed sides relative to the prior. Exact-boundary priors receive no directional scores; an observation exactly on the threshold is neither side and also receives no directional scores. Invalid controls and IDs in `audits/predictive-exclusions.json` receive no prospective directional credit. The aggregate counts valid, scoreable corrected misses (prior miss, forecast hit) and spoiled hits (prior hit, forecast miss). It does not replace headline status or absolute error. `prior_value` is historical and can disagree with `expected_side`; the output reports its point direction as measured rather than silently reconciling the two.

The first five-study review cohort is the one identified in [forecast review 01](../retrospectives/forecast-review-01.md), at its stated cutoff. Later cohort comparisons should be listed separately rather than retroactively changing that review. `audits/forecast-review-ledger.json` names the committed result IDs acknowledged by reviews 01–03, including explicitly reviewed exclusions and invalid attempts; it does not alter their records or predictive credit. `score` counts every committed `predictions/*/result.json` ID not yet named in that ledger, without filtering by predictive-exclusion status or control validity. Five unreviewed result IDs make a review due. Add IDs only after a written review covers them; missing or duplicate IDs and references to absent results fail validation. A hit only means the frozen threshold side was met; it does not establish calibration, useful effect size, or durable quality. Compare forecasts with the empirical prior, inspect whether controls and measurement definitions stayed comparable, and report small-sample limitations. The five-result cadence is an operational reminder, not a statistical calibration test.

A pilot can reject a harness or expose a mistaken implementation assumption. It is not a fresh reserved measurement and must not be replayed as one. Record its controls and stopping point, revise the protocol under a new child ID, and freeze that child's prior and post-Lean forecast before any new comparison. The current head-tail pilot and stopped durability runs below remain closed; this execution feature does not authorize rerunning them.

For the stride-four synthetic control, run `python3 tools/stride_spectrum_preflight.py` before any future measurement. It evaluates the deliberately wrong 9r cap at the requested width, defaulting to the pilot width 9 and target width 384, and reports the expected residual for the declared two-band spectrum. A zero-residual expectation is valid only when the cap reaches full width. This preflight does not supply evidence about a real checkpoint or decoder; run the regression suite with `python3 tools/test_stride_spectrum_preflight.py` or as part of `python3 forge.py check`.

## Optimizer sensitivity closeout

Four optimizer attempts are archived as `inconclusive`. The initial harness errored during tensor-based optimizer membership before any compared loss, gradient or update. The retry's prior/forecast commit mismatch stopped validation before measurement. The final attempt put the gradient-bearing loss inside `torch.no_grad()` and backward failed. Cycle two had an incorrect prior commit and was rejected before measurement. These defects are not threshold misses and are not empirical observations.

The measured child has valid chronology and controls. Its threshold was 0.0002, expected side `below`, and its point forecast stayed at the empirical prior 0.000100628. The result is a score `hit` with research decision `stop`: tile 64 measured 1.341104507446289e-6 and tile 257 measured 1.9371509552001953e-6. The frozen claim refers to the first completed tile; the metric field and observed result use the maximum across completed arms. Both arm values are below threshold, and the reported maximum is 1.9371509552001953e-6. The score is therefore a hit under either wording. This note makes that distinction explicit; it does not alter the forecast, threshold, observations or score.

The evidence is one synthetic seed, one update and one tensor on the pinned CPU setup. It does not show durability, training quality or speed, and the scalar Lean witness does not explain the observed result.

## Next legitimate work

The queued `head-tail-durability` plan labels 3111–3113 were already measured by the earlier head-tail screen. That plan is recorded as unrun and inconclusive; its frozen claim was not edited. The fresh child `head-tail-fresh` froze labels 4111–4113, a Lean-backed forecast and a hard-stop harness before comparison. Its pre-comparison real-model control stopped with `KeyError: 0` on the pinned string-keyed `ModuleDict`, with zero reserved-seed rows. It is inconclusive, not a forecast miss, and must not be retried.

The new child `head-tail-fresh-module-map` fixed the identity lookup, passed its real-model controls on throwaway seed 990731, and froze labels 5111–5113 before comparison. The pilot stopped on its own update-4 parameter miss and earned no hit. The committed comparison stopped on its first valid miss at seed 5111/tile 64/update 1: `lm_head.weight` difference 0.002288034651428461 against 0.0002, normalized ratio 11.440173257142305; second-input logits also exceeded their gate. The forecast score is a hit and the research decision is stop. No later tile or seed ran.

Do not continue this frozen plan or profile. Any later durability question needs a new child with unused labels and a separately committed protocol. Preserve the current gates: CE 2e-6, gradients 2e-5, parameters 2e-4, optimizer-state tensors 2e-4, exact scalar clocks and second-input logits 2e-3.

## Local bridge

Run the tracked bridge in place through the checkout-local launcher. It reads the pinned sibling through the argument and writes tool output only in this checkout. It does not copy source to another worktree or invoke an external bridge helper.

```sh
tools/local-env bridge
# or select another already-existing read-only pinned checkout:
tools/local-env bridge /absolute/path/to/nanochat-pinned
```

The bridge checks the Lean/PyTorch fixture, not optimizer durability. Do not treat bridge time as a model measurement.
