# Positive-epsilon AdamW margin retrospective

The child forecast retained the exact mathematical bound ratio of 25. The Lean cross-multiplication proof passed, including a separate domain guard. The ratio concerns the conditional bound, not actual scalar update differences.

The scalar FP32 control failed before producing accepted comparisons at epsilon and nine epsilon. The harness subtracts post-step parameters initialized at 1.0, so FP32 quantization overwhelms the small difference under its frozen rounding budget. This is a control defect, not evidence against the algebra. The system Python invocation also lacked torch; the configured venv invocation did reach the backend assertion.

The frozen stop rule barred the real-model stage after the scalar backend failure. No coverage data exists for seeds 76001-76003, and no model optimizer differences were examined. The forecast remains unscored and empirical applicability remains unknown.

A follow-up needs a preregistered backend control that compares update increments at a zero baseline or otherwise avoids cancellation, then measures and records coverage before exposing any model update differences. The old child remains unchanged.
