# Signed motion follow-up: blocked before holdout measurement

## Decision

Q3 is not run. The measurement gate requires exact-document exclusion before any reserved outcome scoring. The candidate validation shard exists and has 83 row groups; row-group 51 contains 1,024 rows. Those facts do not establish that its texts are eligible or untouched.

The D05 report, `05-two-interval-trajectory.md`, says its fit and test sides read 48 and 65 documents and acknowledges that 65 test documents were reused from the one-interval probe. The retained `trajectory-two/result.json` and `trajectory-two/run-metadata.json` contain aggregate counts and code hashes, but no document hashes or row-group/row locators. The operational register records the reuse and says D05 is exploratory. No existing per-document D05 manifest was found in the searched trajectory artifact directories. The old script's selection rule and aggregate count cannot certify the exact identities needed to exclude overlap.

Because the candidate is a reserved validation group, guessing from the count of documents read or from group order would not satisfy the frozen exclusion rule. No row-group-51 text was tokenized or scored, no output-change labels were computed, and no model forecast was fit. No substitute group was selected.

## Frozen hypothesis if provenance is recovered

Compare the D05 controls plus its two step lengths, cosine and net/path ratio against the same model with one signed projection added. Fit the projection axis only on fit-token data. Keep origin-only exposure, prior JS, lengths, and previous direction in the control. Match `JS(120,160)` fit outcomes to `JS(160,256)` primary outcomes, with `JS(160,200)` descriptive. Use analysis seeds 76021, 76022 and 76023 for paired resampling and frequency-band shuffles. Advance only if primary MSE falls by at least 5%, the paired lower 95% bound is positive, and the signed model beats both frequency-matched shuffle and actual-last-JS persistence. These are forecasts about association on this one checkpoint run, not training seeds, causal effects or speedups.

The exact prospective plan is `plans/motion-direction-signed.json`. The source worktree remains isolated; no shared indexes, historical gates or external files were changed.
