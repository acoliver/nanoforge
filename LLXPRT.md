# Local LLxprt handoff

Read [AGENTS.md](AGENTS.md) at session start. Work on `main` in this checkout. Use study IDs instead of creating branches or worktrees. Run checks with `tools/local-env` and follow [the operator loop](docs/loop.md) for publishing. Keep temporary files in `.scratch/`, evidence in `runs/` and Lean output in `.lake/build`. Read the pinned sibling in place.

Start with the local operator queue and inspect linked material before choosing a question:

```sh
tools/local-env python3 forge.py loop
tools/local-env python3 forge.py next
tools/local-env python3 forge.py show ID
```

Historical assignments, plans, logs and external-path command examples describe prior work. They are not authorization to rerun a study or invoke an old harness. In particular, all head-tail durability and optimizer-sensitivity attempts documented in the operator history are closed. Do not run `forge.py loop --run`, any experiment, or a frozen harness unless a new study ID and explicit authorization make it eligible. Preserve study artifacts, source fingerprints, and existing local `runs/` and `.lake/` contents.

## Fresh proof-only question

For a new question, inspect row-staging, `SparseNanochat.exactWrite` and `NanoForge.adamW`. Find the smallest idle-row trace where skipping changes dense state. Prove the m-step clock law by induction. Define a lazy replay with the same intervening schedules and prove equality on materialization, or give a failing witness. Include a nonzero initial moment, decay and a later reactivation. Separate input embeddings from output rows that receive dense softmax gradients. Explain what arithmetic or traffic is actually saved. No training.

## Fresh approximation question

For a new stride-four question, read its model and proof obligations. Use synthetic fixtures only until a new plan freezes a fresh study ID, with independent controls and unused inputs. Do not treat historical preflights, reused seeds or outcomes as evidence for a fresh question.

## Independent review

Review only the proposed plan, source and proof statement before outcomes. Write down the strongest counterexample, missing control, uncharged cost and an outcome that would reverse the decision. Then inspect raw results. Do not edit the experiment while reviewing it.
