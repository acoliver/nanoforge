# Forecast review 02: what changed after the first ten decisions?

Through `13861ae`, Forge scored 7 of 17 new adjudications. Six hit the registered side. Both sets of point estimates got 7/7 directions right. The only smaller absolute error came from a synthetic readout fixture. None of the six other scored estimates changed after analysis. This sample gives no evidence that seeing the proofs improved predictions of model behavior.

## Three five-study reviews and two results in the next five

I kept the first ten at [review 01](forecast-review-01.md)'s `d264d11` cutoff. I ordered IDs by first addition of `predictions/ID/result.json` (Git committer time across branches, `git log --diff-filter=A --format='%ct %h' --name-only -- 'predictions/*/result.json'`). Each ID gets its disposition at `13861ae`. A merge, digest repair or revised judgment adds no case. Group 49 failed before group 48 ran, but its prediction result landed last.

| Cases | First result commits in order | Scored | Headline hits | Smaller / equal / larger absolute error |
|---|---|---:|---:|---:|
| 11–15 | [past-only](../predictions/count-teacher-past-only-child/result.json) `9610061`, [special bytes](../predictions/count-teacher-special-byte-child/result.json) `a3acde7`, [online](../predictions/count-teacher-online-shard1-child/result.json) `21e59b6`, [uniform](../predictions/count-teacher-uniform-control/result.json) `2ba6a98`, [gradient](../predictions/gradient-interference-probe/result.json) `f222f8e` | 3/5 | 3/3 | 0 / 3 / 0 |
| 16–20 | [margin](../predictions/nf-adam-margin/result.json) `98824f4`, [epsilon](../predictions/nf-adam-margin-epsilon/result.json) `052e5b9`, [mass](../predictions/count-teacher-mass-dilution/result.json) `423dfaf`, [update 160](../predictions/neighbor-fit-160-checkpoint/result.json) `f56adb1`, [pin error](../predictions/nf-adam-margin-cancel-free/result.json) `41ecb02` | 1/5 | 1/1 | 0 / 1 / 0 |
| 21–25 | [folded](../predictions/readout-folded-path/result.json) `df790c0`, [pinned](../predictions/nf-adam-margin-pinned-child/result.json) `87e1fad`, [stride](../predictions/stride-four-complete/result.json) `1139d6c`, [corrected stride](../predictions/stride-four-complete-corrected/result.json) `17802cf`, [motion](../predictions/motion-direction-signed-fresh-shard/result.json) `1de9e5b` | 2/5 | 1/2 | 1 / 1 / 0 |
| 26–27, partial | [window](../predictions/neighbor-fit-fresh-window/result.json) `c4df2f0`, [split](../predictions/neighbor-fit-fresh-split/result.json) `49349a0` | 1/2 | 1/1 | 0 / 1 / 0 |

Across both reviews, 11/27 scored, 10/11 hit, and paired errors improved twice, tied seven times and worsened twice. Both improvements were synthetic. Both point directions hit 11/11, with zero corrections and zero spoiled hits. The four archived attempts and [excluded replay](../audits/predictive-exclusions.json) are outside 27. `6ce1eb0` reused the [seeds, selectors and known answer](../reports/count-teacher-replay-erratum.md). Its near-zero error earns no credit. Neither the Q1 trace nor independent signed-motion outcome has a prediction result. [Single batch](../predictions/actual-batch-row-trace/prior.json), [past-only parent](../predictions/count-teacher-past-only/prior.json) and [neighbor parent](../predictions/neighbor-fit-prospective/prior.json) have priors only.

For all 28 result files including the replay I checked forecast ancestry before the first result, prior ancestry, committed estimate contents, Lean source hashes at freeze and current evidence hashes. All matched. Git establishes publication order, not when someone first saw a number. `forge.py score` uses the [prior's expected side](../docs/method.md), independently of the numerical point. Suppressed zero placeholders never enter the error calculation.

## What did the numbers predict?

Each study links to its prediction directory. Errors are absolute in the row's units. Six research decisions were stop. Folded parity remained inconclusive for the fitted model.

| Contrast | Threshold and expected side | Prior → forecast | Observed | Error before → after |
|---|---:|---:|---:|---:|
| [Ordinary minus online count, BPB](../predictions/count-teacher-online-shard1-child/) | < −0.005 | −0.010432261 → same | −0.011928068 | 0.001495807 → same |
| [Uniform minus count, BPB](../predictions/count-teacher-uniform-control/) | > 0 | 0.000164171 → same | 0.000199088 | 0.000034917 → same |
| [Count minus ordinary, nats/token](../predictions/gradient-interference-probe/) | > 0 | 0.00827 → same | 0.000003497 | 0.008266503 → same |
| [Permuted minus single, BPB](../predictions/count-teacher-mass-dilution/) | > 0 | 0.0002 → same | 0.022592032 | 0.022392032 → same |
| [Folded max logit error](../predictions/readout-folded-path/) | < 0.0002 | 4.441e−16 → 0 | 0 | 4.441e−16 → 0 |
| [Signed relative MSE reduction](../predictions/motion-direction-signed-fresh-shard/) | > 0.05 | 0 → same | −0.07186648 | 0.07186648 → same |
| [Best control minus fit, BPB](../predictions/neighbor-fit-fresh-window/) | < 0.005 | 0.001 → same | −0.03468374 | 0.03568374 → same |

Motion missed `expected_side` while both points correctly predicted less than 5%. Neighbors hit by forecasting failure to clear the benefit threshold. Neither predicted the observed deterioration in magnitude. Averaging errors across these units would obscure both distinctions.

The [gradient prior](../predictions/gradient-interference-probe/prior.json) multiplied BPB by ln 2. That yields nats per byte. Nats per token also needs bytes per scored token. Even a corrected conversion would transport 64 full-model AdamW updates to one output-head SGD step. The estimate overshot by about 2,365 times. [All three first-order signs agreed](../studies/gradient-interference-probe/evidence.json), but the curvature budgets exceeded every margin. Zero signs were certified. Uniform behaved similarly, so a count-specific explanation remains open.

## Did count mass lose on a rule invented after measurement?

No. The [prior](../predictions/count-teacher-mass-dilution/prior.json) at `6035002`, [plan](../plans/count-teacher-mass-dilution.json) and [forecast](../predictions/count-teacher-mass-dilution/forecast.json) by `959e82b` required the teacher to beat a unigram before authorizing a conditional study. The plan separately predicted a **negative** ordinary-minus-single gain. The [training observations](../studies/count-teacher-mass-dilution/evidence.json) landed at `bc004a2`. The [first adjudication](https://github.com/acoliver/nanoforge/blob/423dfaf/predictions/count-teacher-mass-dilution/result.json) withheld credit because bootstrap and teacher scores were missing. `443179d` added [post-hoc diagnostics](../studies/count-teacher-mass-dilution/diagnostics.json) and changed the judgment to hit/stop. The computation came later. The requirement preceded training.

On the recorded numbers, +0.022592 BPB clears +0.0002 and the joint document bootstrap lower endpoint is +0.020509. Single-total q cost 15.68987 versus 15.46989 bits/token for the unigram. That fails the second gate. The diagnostic describes fixed training counts on heldout text. The [adapter](../tools/count_teacher_mass_dilution.py) does not compute that comparison or archive the per-target teacher scores. Do not assume that this also verifies the earlier-batch training trajectory or that teacher log loss predicts trained-model loss.

There is a more direct problem. In `targets`, only `single-total-0.5` selects the new rule. `permuted` shuffles **per-class** q, across the whole vocabulary. The fixture checks that old row's sorted values. The planned matched negative control therefore changes both mass and identity. The adapter also lacks the planned zero-weight update comparison. I would treat the identity test as inconclusive under the plan's broken-control rule. Retaining the published score but withholding this case as a sensitivity check leaves 6/17 scored, 5/6 headline hits and one improvement with five ties. No gate interpretation licenses a retry.

**Replicate the training contrast separately.** Recomputing the means from the three seed contrasts gives ordinary minus single +0.01252735 BPB (individual +0.012873, +0.012767, +0.011942), opposite the plan. Old minus single was +0.02231092. The reported ordinary contrast interval [+0.011459, +0.013622] resamples documents, not seeds or shards. The stored 128 train and 256 heldout hashes are distinct and disjoint. All seeds share group 29. Recorded arm totals were 16.70 s for single versus 13.57 s ordinary. No time-to-quality comparison follows.

The [proof](../studies/count-mass/CountMass.lean) bounds old empirical share at one third. A different smoothing strength could change optimization even with a worse teacher. Close the specified conditional gate. Give a new training-only child priority for planning on disjoint text and seeds. Freeze ordinary minus single as primary, a useful minimum gain, paired uncertainty and total cost before measurement. Require causal updates, a zero-weight bypass, old smoothing and a permutation of the **same single-total rows** with special IDs fixed. Reject a mismatched row multiset before training. Failure against ordinary would end the replication case. No secondary result here counts as its forecast.

## What did the failed controls teach us?

The [AdamW bound](../models/adamw-margin-bound.md) changes by 25× between margins ε and 9ε under its hypotheses. The first two forecasts moved from 1 to 25. Zero over zero stopped the first fixture and subtraction near one broke the next rounding budget. The cancellation-free child predicted 0 from 1 but passed a revision as a path. Its ratio and the corrected error/budget ratio are different metrics.

The [pinned plan](../plans/nf-adam-margin-pinned-child.json) predicts six coverage passes. The [forecast scope](../predictions/nf-adam-margin-pinned-child/forecast.json) explicitly expects failure after pilot 76200 (9.6875% and 2.3145%). The scalar test already ran in that pilot. Its 1 → 0.002278 estimate is not blind evidence. [Direct error](../studies/nf-adam-margin-pinned-child/evidence.json) was 1.304e−11 against 5.722e−9. Reserved seeds 76201–03 covered 9.0625–9.6875% at width 64 and 1.9336–2.4219% at 257. None reached 80%. No model updates were inspected. Keep all four unscored and stop this applicability claim.

The remaining six suppressions came from [zero-byte preflight](../reports/count-teacher-past-only-child.md), [adapter and locator defects](../reports/count-teacher-special-byte-child.md), two calibration failures and two stride stops detailed in the [handoff](../reports/nf-queue-20261231.md). Before the next five, check consumed selectors across IDs, test the actual parser and negative arm on disposable examples, and reconcile plan and forecast before freeze. Compare an empirical-only estimate with a proof-informed one given identical pilot information. Count coverage failures even when a scalar check passes.
