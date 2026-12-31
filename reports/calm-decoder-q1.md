# Q1 decoder correctness trace

**Claim and frozen controls:** [plan](../plans/calm-decoder-q1.json), frozen at `dc516b1`; code corrections were committed before the corresponding reruns. This is an identified retrospective audit, not a forecast.

**Regime and controls:** The exact function ASTs from five files at `17ff9359682092ef15e8d41438b616578928c3b0` ran under deterministic NumPy stubs. The trace executed NanoConceptLM training batching and generation plus both speculative helpers. No MLX, weights, data or training ran.

**Result:** Training maps each input position to the next target. NanoConceptLM generation left-pads the prompt and emits at rows 8–11 in the fixture, which the training shift maps to targets 9–12. It continued despite EOS already in the prompt. Both speculative helpers counted a first-miss correction as zero accepted, included corrections in later accepted totals, credited five tokens from four proposals on full match, and retained that credit when emission was truncated to two. Full per-case counters are in [notes](../studies/calm-decoder/notes.md) and [raw trace](../runs/calm-decoder-q1.json).

**Decision:** Stop treating helper `accepted` fields as match or emission counts. The specific source paths require alignment and accounting fixes before a throughput comparison. This result receives no predictive credit.

**Limits:** Stubs do not establish production MLX cache behavior or trained-model consequences. NanoCALM v1's fixed-latent fixture supports conditional factorization only; shared latent randomness can still create marginal dependence. No quality or speed was measured.

**Next:** Any implementation fix needs a separate plan and supported MLX control run. Q7 remains blocked by missing weights, a fixed bit budget and unseen-sequence evaluation.

**Formal scope:** [Lean trace](../studies/calm-decoder/DecoderTrace.lean) proves small indexing/count identities only.
