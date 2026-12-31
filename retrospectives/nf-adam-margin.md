# AdamW margin forecast retrospective

The prior was 1.0, a neutral no-reduction estimate because the earlier optimizer experiment had not stratified updates by gradient margin. The post-proof forecast was 25.0, derived from the denominator factors 4 epsilon squared and 100 epsilon squared. That forecast was frozen before the pilot.

The numerical comparison is unavailable. The pilot stopped on a control defect before producing a Decimal ratio or FP32 result: it divided zero by zero while trying to test the zero-epsilon boundary. This boundary should have been expressed as outside the direction's domain, not evaluated. The result is inconclusive, not a forecast miss. The failed control also means there is no scoreable before/after error.

The Lean source compiles, but it checks a concrete ratio identity rather than the general symbolic inequality claimed in the derivation. The proof gap was not noticed before forecast freeze. The exact formula remains an algebraic derivation in the plan, not a verified general theorem in the source.

No updates were inspected, and no coordinates were certified. The 76001-76003 real applicability check did not run, so there is no measured coverage fraction. The preceding optimizer experiment's 9,312 uncovered coordinates remains historical context only and cannot substitute for the frozen fresh-seed coverage check.

The process did stop after the failure, as the frozen no-retry rule required. A new child would need a general positive-epsilon proof, an equal-gradient test at positive epsilon, an explicit out-of-domain sign-crossing example, parser rehearsal, and pre-update coverage calculation. Until then this conditional bound has no demonstrated numerical applicability.
