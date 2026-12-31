# Forecast review 03: update-256 neighbor failures and the unigram screen

This review extends the separate 11–27 cohort in [review 02](forecast-review-02.md). Two prediction result files landed after that cutoff, ordered by their first-add commits: the update-256 frozen-head neighbor result (`b81f0dd`), then the count-unigram result (`f4d1ee1`). Integration also added a current-schema result for the already recorded FP64 timeout so the queue cannot suggest retrying it. The synthetic N08 parity preflight has no forecast and is not part of this cohort.

| Case | Frozen forecast | Observed status | Credit |
|---|---|---|---|
| [Update-256 frozen-head neighbor](../predictions/neighbor-fit-update256-frozen-head/) | At least +0.005 BPB gain; below-target point forecast | Adapter normalization failed before probabilities or heldout scoring | Unscored; excluded from predictive credit |
| [Update-256 FP64 neighbor child](../predictions/neighbor-fit-update256-fp64-child/) | +0.005 BPB improvement against controls | Timed out before measurement; no BPB value | Unscored and excluded from predictive credit |
| [Count-unigram objective](../predictions/count-unigram-objective/) | +0.006 BPB ordinary-minus-unigram | +0.02850047 mean across three seeds; all seed contrasts positive; paired-document 95% interval [+0.02658432,+0.03051264] | Hit; research decision advance |

The neighbor result is not a forecast miss or hit. Its legacy result record does not satisfy the current prediction schema, and the underlying run stopped before scoring. The separate FP64 child passed synthetic normalization and disposable adapter checks but timed out before any measurement. Its forecast is also excluded because it lacks the Lean source and digest required by the current schema. Neither record has a BPB result. Retrofitting metadata after launch would not restore prospective credit.

The count-unigram result clears the frozen numerical threshold, but the interval resamples documents rather than training seeds. One model configuration, one training row-group and one heldout row-group do not establish seed-population generalization. The conditional-count arm and continuation permutation are distinct comparisons; this result does not authorize conditional-teacher promotion. The [study report](../reports/count-unigram-objective.md) records controls, costs and the missing realized-permutation artifact.

This three-record integration cohort is too small to estimate calibration. It adds one valid scored result, one hit, and two unscored neighbor records. The FP64 timeout result is an integration record for an existing outcome, not a new measurement. Keep the earlier 11–27 analysis unchanged. The next review should begin at the next result added after this cutoff and inspect chronology, controls, credit and research decision separately.
