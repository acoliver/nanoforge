# Local LLxprt handoff

Read [AGENTS.md](AGENTS.md) explicitly at the start of a session. Use the repository root as working directory and a separate checkout of the pinned nanochat fork. No particular model, editor, service or background agent is required. These are independent assignments. Choose one at a time.

## First assignment · frozen durability child

> Run `python3 forge.py loop` and inspect `head-tail-durability` before any experiment. The committed plan freezes seeds 3111–3113, the parent’s numerical gates and corrected controls. The previous head-tail implementation continued after its first valid miss; the new harness must enforce stop-at-first-miss. Check full logits on a second fixed input, gradients, parameters, complete optimizer state and clocks after 1, 4 and 16 updates. Preserve target classes 0, 63, 64, 255 and 256, repeated labels, ignored labels alongside valid labels and the uneven final tile. Keep dense-repeat, tile-257 and class-129 omission controls. The active plan explicitly defers profiling.

Before proposing any next question, read `docs/loop.md` for scorecard chronology and the local Mac bridge. The Lean result covers exact support and objective identity under abstract operations only. It does not predict floating-point tolerances, optimizer behavior or accumulated drift. Do not claim speed from this test.

A device profile needs a separate plan after durability passes. Compare against the best fitting dense baseline and a simpler position-chunked loss. Synchronize and measure allocated peak memory and end-to-end step time including optimizer, recomputation and copies. Identify whether logits, gradients or optimizer buffers dominate. Decide in advance how much extra time is acceptable to fit in memory.

## Proof-only assignment · idle rows

> Read row-staging, SparseNanochat.exactWrite and NanoForge.adamW. Find the smallest idle-row trace where skipping changes the dense state. Prove the m-step clock law by induction. Define a lazy replay with the same intervening schedules and prove equality on materialization, or give a failing witness. Include a nonzero initial moment, decay and a later reactivation. Separate input embeddings from output rows that receive dense softmax gradients. Explain what arithmetic or traffic is really saved. Run the Lean audit. No training.

## Approximation assignment · anchor rank

> Read stride-four and docs/method.md. Run the synthetic spectrum test. Derive the centered-rank bound from the actual decoder and test a deliberately illegal correction. Write a plan for the smallest depth where r32 and r48 have different structural ceilings. Hold width, lower bypass and group alignment fixed between arms. State what a violation would eliminate. Stop before training if no suitable checkpoint or budget is available.

## Independent review session

> Read only the proposed plan, source and proof statement before looking at outcomes. Write down the strongest counterexample, missing control, uncharged cost and one outcome that would reverse the decision. Then inspect raw results. Try to invalidate the conclusion without editing the experiment. Report which claims survive and what remains uncertain.

Keep a fresh review independent of the initial explanation. Do not ask the agent to optimize the number of theorems, passed tests or favorable experiments.
