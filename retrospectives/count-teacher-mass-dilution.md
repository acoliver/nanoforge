# Retrospective: count-mass dilution screen

The frozen mass calculation was useful: 16,384 old-rule pseudocount units compete with 8,192 possible observed pairs, while the changed rule adds 0.5 total. The Lean file proves the old one-third global upper bound. It does not predict the model result.

The single-total arm had lower heldout BPB than ordinary, per-class smoothing, and the permutation on each of three seeds. The mean permuted-minus-single contrast was +0.022592 BPB, far above the +0.0002 point forecast. The direction is consistent with the frozen forecast but the estimate cannot be treated as conditional contribution. The run omitted the predeclared document bootstrap and the causal count-versus-unigram heldout score. It also reported training distinct-prefix fraction rather than heldout unseen-prefix and continuation rates. Those gaps leave uncertainty and the simpler distributional explanation untested.

Do not authorize a conditional study from this run. Do not repeat the consumed seeds or group. A new child would need fresh assigned data, a corrected adapter that emits heldout coverage, count-versus-unigram scores and paired document bootstrap, plus full special-label and future-perturbation fixtures before its forecast is frozen. The prior adapter launch was bounded and ran once; no retry was made.
