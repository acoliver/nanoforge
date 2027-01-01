# Q1 decoder correctness trace

**Claim and frozen controls:** [plan](../plans/calm-decoder-q1.json), frozen at `dc516b1`; code corrections were committed before the corresponding reruns. This is an identified retrospective audit, not a forecast.

**Regime and controls:** The exact function ASTs from five files at `17ff9359682092ef15e8d41438b616578928c3b0` ran under deterministic NumPy stubs. The trace executed NanoConceptLM training batching and generation plus both speculative helpers. No MLX, weights, data or training ran.

**Result:** Training maps each input position to the next target. NanoConceptLM generation left-pads the prompt and emits at rows 8–11 in the fixture, which the training shift maps to targets 9–12. It continued despite EOS already in the prompt. Both speculative helpers counted a first-miss correction as zero accepted, included corrections in later accepted totals, credited five tokens from four proposals on full match, and retained that credit when emission was truncated to two. Full per-case counters are in [notes](../studies/calm-decoder/notes.md) and [raw trace](../runs/calm-decoder-q1.json).

**Decision:** Stop treating helper `accepted` fields as match or emission counts. The specific source paths require alignment and accounting fixes before a throughput comparison. This result receives no predictive credit.

**Limits:** Stubs do not establish production MLX cache behavior or trained-model consequences. NanoCALM v1's fixed-latent fixture supports conditional factorization only; shared latent randomness can still create marginal dependence. No quality or speed was measured.

**Next:** Any implementation fix needs a separate plan and supported MLX control run. Q7 remains blocked by missing weights, a fixed bit budget and unseen-sequence evaluation.

**Formal scope:** [Lean trace](../studies/calm-decoder/DecoderTrace.lean) proves small indexing/count identities only.

## Fixed-prefix engineering correction

This correction is a separate deterministic reference implementation in [`tools/calm_decoder_corrected.py`](../tools/calm_decoder_corrected.py); the five pinned files in [`studies/calm-decoder/source/`](../studies/calm-decoder/source/) and the historical raw trace were not edited. `generate_concept` calls the source model's `forward_train` computation so it inherits its causal concept construction and temporal injection (`source/concept_model.py`, `forward_train`, concept predictor/injection at lines 259–293). It selects the logit row for the last actual prefix token, whose training target is the next token (`source/train_concept.py`, `make_batch`, shifted targets at lines 48–64). Right padding is added only to complete the patch shape; it does not shift the selected prefix row. Generation stops when EOS is already present in the prefix.

The token-draft and AE-draft entry points call the same full-prefix greedy oracle routine with independent adapter names and stats. For each step, proposal tokens are checked against the oracle at their actual prefix; a mismatch emits the oracle correction, and a fully matched nonempty round gets one oracle bonus. Their stats distinguish `proposals`, `verified_matches`, `corrections`, `bonuses`, `verifier_calls`, `emissions`, and `truncated`. Fixed synthetic tests cover target-row offset/padding, BOS-like first positions, EOS in prompt and generated output, first and later rejection, full acceptance, emission truncation, and deliberately incorrect drafts. Tests use NumPy-backed deterministic stubs only.

The corrected reference recomputes from the full prefix and has no persistent KV cache. Its outputs are compared against deterministic next-target oracle sequences, which checks greedy equivalence without exercising cache rollback. The pinned historical token helper's rollback remains at `source/speculative_token.py`, `_trim_cache` and `speculative_generate`; the AE helper's trim remains at `source/speculative.py`, mismatch branch in `speculative_generate`. Neither pinned helper was modified or validated with an MLX cache. Production MLX cache rollback, real logits, and trained model behavior remain unresolved and require a supported MLX environment with controlled model state. This correction establishes no performance, quality, or forecast result and launches no model.

Verification: `PYTHONPATH=tools TMPDIR=/Volumes/ext3/nanoforge-cache/tmp /Volumes/ext3/acoliver/projects/nanochat-embedding-drift/venv/bin/python -m unittest -v test_calm_decoder_corrected` (from the worktree root) uses deterministic stubs. See [`tools/test_calm_decoder_corrected.py`](../tools/test_calm_decoder_corrected.py).
