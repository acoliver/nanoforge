# Screening changes to local nanochat pretraining

**Working standard · 29 December 2026**
The unit of success is elapsed time from random initialization to a fixed quality on a named machine, within a memory limit. Report the smallest useful result and the eventual target separately. A negative result at one size can still save a local training run.

## 1. What a proposal must say

Record these items before looking at the result. Keep the original and date each revision.

| Item | Minimum answer |
|---|---|
| Target | Machine, time and memory limits, baseline commit and configuration, data, quality threshold, minimum useful time saving. Use held-out bits per byte (BPB) on the same text for screening. Add a task the finished model must perform for the final decision. |
| Change | Identify the affected tensors, operations, trainable parameters and optimizer state. State what is fixed. Include an unchanged implementation with the feature disabled. |
| Claim | One inequality, counterexample, invariance or quantitative prediction that could change the decision. Name the direction, magnitude, conditions and nearest simpler explanation. |
| Assumptions | Mark each premise as an identity of the implementation, an observation with uncertainty, or a conjecture. Give a measurement for any conjecture carrying the conclusion. |
| Check | Give a derivation, a case where the effect must occur and a case where it must disappear. Check the formula against an independent calculation or the model. State how rounding, normalization, the optimizer or a bypass could invalidate the inference. |
| Forecast | Specify the smallest setup that exposes the mechanism. Freeze a second size, checkpoint or training duration for a genuine prediction. State what would reverse the decision. |

Use Lean for a reusable bound, a subtle quantifier or a risky inference. A proof of a toy recurrence earns a test if it predicts something distinctive. A proof verified after seeing a run is an audit. Preserve the difference in the research log.

## 2. How to decide

**Rule out a specific claim** when a necessary condition fails under assumptions the implementation actually satisfies. For a measured rejection, specify the uncertainty and restrict it to that configuration. Record a separate **inconclusive** outcome if the positive control fails, noise hides the target effect, or the model lacks the required capacity.

**Advance to a training test** when there is enough time to save, the controls work and the predicted effect is distinguishable from an ordinary explanation. Record separate verdicts for speed, quality and mechanism. An unexplained speed gain can be worth keeping.

**Confirm a local improvement** on untouched evaluation data and fresh paired training seeds with equal tuning budgets. Compare against the best ordinary baseline that fits. Use identical data order within a pair when possible. Keep the full distribution of outcomes. An unfinished run that misses the threshold by the deadline is a failure for that deadline. Its eventual convergence time remains unknown.

### Converting a time target into a prediction

Let B be total baseline time to the agreed quality, H the candidate's fixed time, c the candidate mean seconds per update, and f the desired fractional time reduction. If updates cost c, the candidate can afford at most

    floor(((1 − f) B − H) / c) updates.

A negative numerator rules out the budget. For varying step costs, compare the cumulative sum plus H against (1 − f) B. Keep data preparation, optimizer work, phase changes and required recovery in the scope. Track reusable setup and search costs separately. An estimate from early steps is a forecast. Only a justified lower bound on cost can support a hard exclusion.

For example, B = 1,000 seconds, H = 10 seconds, c = 0.92 seconds and f = 10% allow 967 updates. A 968th update misses the target. This calculation says nothing about how many updates learning will require.

### Local timing

Remove instrumentation from the timed path, synchronize device completion, warm both arms and alternate order by block. Include full optimizer steps. Compare total elapsed time as well as typical steps. Repeat an unchanged baseline against itself. Withhold judgment if run-to-run variation overwhelms a proposed saving.

## 3. Worked example — refreshing the upper layers every four tokens

The baseline processes every position in every layer. The candidate keeps the lower layers at full rate. The upper layers operate on positions 0, 4, 8 and so on. Every position still predicts its next token.

This analysis uses the bias-free linear decoder in `../studies/scale/stride_probe.py`, class `SharedHistory`, and the product counts in `NanochatScale.lean`, definitions `full` and `proposed`, from the 29 December research archive. The archived executable implements depth 4 only. Deeper rows below extrapolate that decoder with the upper half of the layers running at anchors. The new rank argument is a derivation with numerical checks. It has no Lean certificate.

### A necessary condition on the correction

At position t, write the vector just before final RMS normalization as uₜ + Rₜ. The bypass uₜ is the normalized lower state. Let hₐ be the r-dimensional anchor projection shared by four positions, Cⱼ the nine fixed width-by-r blocks of the coefficient matrix, and φₜⱼ the eight local features. Then

    Rₜ = C₀ hₐ + Σⱼ₌₁…₈ φₜⱼ Cⱼ hₐ.

Every correction lies in the span of the columns of nine matrices, giving rank at most 9r across positions. Subtract each four-position group's mean. The intercept cancels, leaving only eight matrices. For G groups stacked at a single checkpoint, the matrix of centered corrections therefore has rank at most

    min(width, 3G, 8r).

There are only three independent centered rows per group. Lower anchor rank can tighten the bound further. The argument assumes shared fixed matrices, unchanged grouping and exact real arithmetic. Casting or rounding may produce tiny extra singular values.

The control rank r = width / 8 removes this particular width restriction. It does not guarantee that the features or anchor states can realize an arbitrary correction.

### What the architecture predicts

Full causal windows, 512 positions, vocabulary 32,768, stride 4, eight local features. The percentage is the decrease in the counted forward multiplications. These are arithmetic forecasts only. Memory traffic, kernel shape, backward, optimizer, and convergence must be measured separately.

| Depth | Width | Anchor coordinates | Maximum centered rank with enough groups | Forward products saved |
|---:|---:|---:|---:|---:|
| 4 | 256 | 32 | 256 | 11.619% |
| 6 | 384 | 32 | 256 | 18.449% |
| 6 | 384 | 48 | 384 | 18.386% |
| 12 | 768 | 32 | 256 | 29.603% |
| 12 | 768 | 96 | 768 | 29.496% |

At depth 6 the wider control costs 0.063 percentage points of baseline forward products. A wider projection can change runtime disproportionately. The extra 61,440 matrix weights also change optimizer state. Compare at the same depth. A depth-4 quality failure could have other causes. A depth-4 success leaves this particular issue unresolved.

### A lower bound that can be calculated before training a new model

Choose a frozen baseline and a fixed lower bypass. Define the desired correction T as the baseline vector entering the final RMSNorm minus that bypass, before applying the vocabulary head. Stack complete groups from separate documents without crossing a boundary. Use the same weights for all groups. Let P subtract each group mean and M = I − P. Let Eₖ(A) be the sum of squared singular values of A after the first k.

The [Eckart–Young–Mirsky theorem](https://math.ucla.edu/~njhu/notes/nla/eig/svd/) gives the least possible squared Frobenius error for a rank constraint. Centered rows and group means are orthogonal, so every correction R here satisfies

    ‖T − R‖²_F ≥ max{ E₉ᵣ(T), E₉ᵣ(MT) + E₈ᵣ(PT) }.

The checker divides by total target energy and also reports the centered fraction separately. At least 86 complete groups are needed to expose a centered rank limit of 256. Use many documents and more groups to reduce sensitivity to sampling. A zero lower bound is silent about attainability.

**Scope.** This can rule out faithful imitation of a fixed hidden correction at a specified error. RMS normalization can remove part of the discrepancy. A trained model can change the bypass or learn a different representation. A loss bound or an end-to-end speedup cannot be inferred from hidden error alone.

### Calibration and the next decision

The synthetic control has 144 groups and width 384. Each of 48 one-hot anchor states drives eight distinct output axes across three groups. Orthogonal, mean-zero local features activate those axes in sets of three, three and two. All 384 singular values equal one. The 32-coordinate decoder must miss at least 128/384 of the squared energy. A 48-coordinate decoder realizes the target by construction. This is a test of the decoder algebra, with no language data. The companion script checks both this case and targets sampled from a legal decoder.

1. **First measure the baseline.** Use a trained width-384 checkpoint if available. At each input take the baseline state after backout and before final normalization, subtract the normalized state after block three, and export the result. Distinguish this target from a post-normalization residual.
2. **Freeze a prediction.** If little centered energy lies beyond direction 256, deprioritize widening as an explanation of poor imitation. If the lower bound exceeds a predeclared reconstruction tolerance, stop expecting that level of imitation at rank 32. Check a separate batch for the same effect. A strong tail justifies spending time on the wider control.
3. **Run three paired arms if justified.** Use the ordinary depth-6 baseline, stride 4 with 32 coordinates, and stride 4 with 48 coordinates. Adapt the split and backout index to the pinned model. Verify bypass equivalence, future-token isolation, every label, and finite gradients first. A matched parameter control can distinguish extra capacity elsewhere from the specific shared subspace effect.
4. **Measure what matters.** Compare held-out BPB by offset from an anchor and total elapsed time to the baseline target. If widening improves reconstruction alone, retire that proxy for prioritizing speed. A positive run must repeat on fresh seeds. A larger-scale claim requires a new prediction and validation at that scale.

## 4. Reusing the checker

Python 3.10 or later. The budget and forward-count modes use the standard library. The synthetic and tensor checks need NumPy. Run these commands from `studies/scale`.

```sh
python3 stride_screen.py
python3 stride_screen.py --budget 1000 10 0.92 .10
python3 stride_screen.py --self-test
python3 stride_screen.py --calibration --rank 32 48
python3 stride_screen.py --target corrections.npy --rank 32 48
```

The target is a real numerical NumPy array shaped [complete groups, 4, width]. The script has no model loader and runs no training. Keep the original position alignment and discard partial groups. The SVD calculation is a floating-point estimate of the mathematical lower bound.

## 5. Score forecast direction without freezing the forecaster's answer

Keep the research threshold and `expected_side` in the committed prior. A post-analysis numeric forecast may cross that threshold if the analysis changes the predicted direction. Require it to be strictly above or below the threshold; reject an exact-boundary point. Keep the existing headline hit/miss tied to the prior's `expected_side`, and retain absolute prior and forecast errors and the research decision.

Separately classify the prior point, forecast point and observation relative to that one frozen threshold. Directional point scores compare each estimate's strict side with the observed strict side. An exact-boundary prior has no directional score. An observation equal to the threshold is neither above nor below, so neither estimate receives a directional score for that observation. For valid eligible cases with both directional scores, report corrected misses (prior miss, forecast hit) and spoiled hits (prior hit, forecast miss). Excluded studies and invalid controls receive no prospective directional credit. This directional accounting does not redefine the headline result.

Some existing `prior_value` entries do not lie on the side named by `expected_side`. Preserve both fields: `expected_side` continues to drive the historical headline threshold result, while the point comparison uses the actual side of `prior_value`. Do not infer that Lean caused a changed forecast or its accuracy without an empirical comparison that isolates the contribution. Keep the review-01 cohort at its documented cutoff separate from later cohorts.

## 6. Test the screening process

For each feasible idea retain the priority before doing the math, the priority afterward, a frozen quantitative forecast and the eventual outcome. Periodically run a random sample of feasible low-ranked ideas alongside the favorites. Include a known gain and a no-op. Keep the audit sample out of future tuning. Compare replicated time savings per machine-hour and researcher-hour. Track false rejections and forecasts that changed sign. The screening process earns its place only if it improves real decisions.
