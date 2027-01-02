# Working in NanoForge

Read [README](README.md), [the method](docs/method.md) and [proof map](docs/model.md). The local queue is `python3 forge.py next`. Use `python3 forge.py show ID` before choosing a question. Read the linked proof statements and controls. The register includes both exploratory and retrospective work.

## Checkout and study identity

Use a study ID for each question. Work on `main` or use a short-lived branch when isolation helps. Prefer switching branches in place. If work needs a separate worktree, keep it under the primary checkout's `.scratch/worktrees/`. Keep all writes within the working directory and its subdirectories. Apply the same rules to delegated work.

Finish each task by integrating the work into `main`, verifying `origin/main`, and removing the temporary worktree, local and remote topic branches and disposable files you created. Follow the [closeout checklist](docs/loop.md#finish-a-branch). If integration or cleanup is blocked, preserve the work and report what remains.

Run commands through `tools/local-env`. Keep temporary files and caches in `.scratch/`, records and holdouts in `runs/`, and Lean output in `.lake/build`. Treat existing sibling source checkouts, datasets and toolchains as read-only inputs. Never clear `.scratch/` wholesale.

## One question per study ID

1. Search the register for the same mechanism and closest stopped variant. Record the source paper or code revision, the gap, and why the prediction could be wrong. Choose one decision this work can change. Preserve the priority before and after the math.
2. Run `python3 forge.py new ID --parent PRIOR-ID`. Omit the parent for a genuinely new line. Complete the JSON. Name the device, memory and time budget, exact data split and digest, baseline, tuning limit, seeds, primary statistic, effect size, uncertainty rule, failure criterion, positive and negative controls, and untouched follow-up. For a proof-only task state which premises would need measuring. Explain fields that do not apply.
3. Do the cheapest discriminating work first. Derive an invariant or exhibit a counterexample. Prototype with synthetic controls that do not consume the holdout. Run `python3 forge.py lint`. Commit the completed plan and test code **before** observing the predicted measurements. Save the revision. Only run within the assigned hardware budget. Never rent compute or send data elsewhere on your own.
4. At that revision run `python3 forge.py record ID` to create the outcome skeleton. Run the recorded command. Keep bulk logs in `runs/`. Save compact raw results with units, all arms, seeds, environment, failures and fingerprints under `studies/ID/`. Fill the outcome even for a failure. A broken control is inconclusive. Allowed decisions are `advance`, `stop`, `inconclusive` and `replicate`. Judge mechanism, quality and cost separately.
5. Use a child ID for any amended threshold, new data, wider scope or tuned implementation. Never overwrite the original observations. A retrospective explanation can earn a prospective test. It cannot count as a successful prediction.
6. Run `python3 forge.py check` and `python3 forge.py history`. Rerun the bridge after model changes. Report the claim, files, revision, exact commands, observed range, remaining assumption and smallest next test. Leave one clean handoff in the outcome. Do not add chat transcripts.

## Proof review

- Put reusable definitions in `NanoForge/` and import each module in `NanoForge.lean`. Keep historical constants and inequalities about measurements in `studies/`. The core must build without the studies. Study Lean files have unique module names and compile independently unless a dependency is declared in the check runner.
- State the quantifiers. Separate source identities, empirical assumptions and conjectures. Show an example satisfying the hypotheses and a boundary case. Seek a witness against a stronger claim. Reject a theorem that takes its conclusion as a premise or buries the desired sign in a constant. Keep any counterexample.
- No placeholders, added axioms, native decision shortcuts or weakened checks. Do not change the baseline, audit, score or evaluator to get a candidate through a gate. Treat changes to these as separate review tasks. The kernel dependency audit allows standard Lean logical principles. It cannot detect a bad specification.
- For exact replacements include all downstream consumers, trainable gradients and evolving optimizer state. For approximations declare the allowed error, how it could accumulate, and the point where a local result ceases to imply anything. Never turn forward product counts into measured training speed.
- Reject data leakage, uncharged recovery, post-hoc seed removal and inappropriate denominators. Include a bypass, a known effect and a deliberately invalid implementation. Check dense evaluation on the same text. Untouched seeds on reused text are a new seed check only.
- Stop at the stated failure criterion. Reopen with a specific changed premise. If there is no legal informative experiment within the budget, record why and identify the first regime where the alternatives differ.

## Reports and mathematical models

Use `models/` for a readable index of mathematical claims and links to Lean definitions; keep reusable proof source in `NanoForge/`, study-specific proof source and measured constants under `studies/`. Use `reports/` for concise narratives that link, rather than duplicate, plans, forecasts, evidence, outcomes and proofs. Use `retrospectives/` to assess forecast accuracy after outcomes, separate observations from explanations, and make a concrete next decision. Start from the directory conventions and examples in each index. Keep `studies/index.json` as the curated historical register and update `studies/README.md` with `python3 forge.py render`.

## Repository conventions

New plans and outcomes are discovered automatically. Use meaningful project-relative evidence paths, optionally followed by `#theoremName`. Avoid personal data, private paths, entire checkpoints, credentials, raw corpora and agent session dumps. Keep changes small and reviewable. Any historical instructions or study records naming a topic branch or external scratch location describe past work only; they do not authorize that workflow now.

For authorized NanoForge work, commit and push milestones to `origin/main`, including the prior, forecast freeze before measurement, outcome and retrospective. Verify the remote revision. Never force-push, publish tags or install an automatic push hook. This applies only to NanoForge.
