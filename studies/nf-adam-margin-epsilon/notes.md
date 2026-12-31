# Positive-epsilon AdamW margin study

The general conditional first-step inequality is proved in `AdamMarginEpsilon.lean` by cross-multiplying positive Nat denominator factors. The `eps` versus `9*eps` ratio of the squared-denominator bounds is exactly 25. This factor applies to the mathematical bound only.

The frozen scalar check used epsilon `1e-8`, a zero-to-epsilon positive-epsilon gradient pair, same-sign comparisons at epsilon and nine epsilon, and a separate invalid-epsilon guard. It reached the pinned CPU FP32 difference comparison but failed its rounding budget because both FP32 parameters started at 1.0. The small post-step difference is quantized by parameter subtraction. Therefore no backend agreement observation is accepted. The default system Python also lacks PyTorch.

The real model stage was not run. Coverage for seeds 76001-76003 remains unmeasured, and no optimizer results were inspected. This study cannot establish model applicability, a tensor-wide bound, or a training-quality effect.
