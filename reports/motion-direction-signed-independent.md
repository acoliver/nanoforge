# Independent signed-direction study

**Claim and frozen forecast:** The [plan](../plans/motion-direction-signed-independent.json) predicted a 0.00 relative MSE reduction, below the 5% advance threshold. Advance required all three analysis seeds to clear the reduction, paired-bootstrap, frequency-shuffle, and persistence gates.

**Regime and controls:** The completed local CPU run used checkpoint updates 40–256 and the frozen fit/test row-groups 35/36. Preflight recorded full-shard text exclusion and artifact hashes. It used 16,384 contexts per side and 3,351/3,460 disjoint fit/test source-token types. The analysis seeds alter paired bootstrap and shuffled-null draws, not training seeds. The compact output is [result.json](../studies/motion-direction-signed-independent/result.json); the cohort record is [preflight.json](../studies/motion-direction-signed-independent/preflight.json).

**Result:** For JS(160,256), D05 control MSE was 0.0023302202 and signed-projection MSE was 0.0025915327 for each seed, a -11.2141% relative reduction. The signed model beat actual-last-JS persistence (0.0031853643), but lost to the frequency-matched shuffle (0.0023301–0.0023305). Paired bootstrap lower 95% endpoints were -0.13289, -0.13332, and -0.13193. Every seed failed three of four gates. Descriptive JS(160,200) MSE was 0.0008025965 for control and 0.0009614837 for signed.

**Decision:** The raw metric gates all failed except persistence superiority. Final adjudication is inconclusive because the frozen pre-score synthetic fixture is not recorded, and the later fixture implementation does not verify axis invariance under test-label perturbation. The adverse metrics remain raw observations, not a valid scored forecast. No seed or threshold was removed.

**Limits:** One existing training run and one independent shard cohort; source-token means do not capture within-token context variation. This is not a causal, training-quality, or speed claim. No training was run. The [Lean statement](../studies/motion-direction-signed-independent/SignedAxis.lean#L14) establishes that reflection preserves squared magnitude and reverses a fixed-axis projection; it does not imply predictive utility.

**Next:** Do not retune or repeat against these outcomes. Any changed mechanism or cohort needs a new prospective child and complete pre-outcome controls.

**Retrospective:** [Forecast and process review](../retrospectives/motion-direction-signed-independent.md).
