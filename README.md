# NanoForge

Can we get a useful language model to a fixed quality sooner on one local machine? Start with [the pinned nanochat fork](https://github.com/acoliver/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd). Measure time from initialization to held-out quality under a memory cap. A model that fits where the baseline cannot is a separate, useful result.

**Current decision.** No end-to-end speed improvement is established. The [first prospective check](outcomes/head-parity.json) passed six one-step CPU comparisons for a full-vocabulary tiled loss. The [head-tail follow-up](outcomes/head-tail.json) failed its frozen parameter limit by step 4, with much larger parameter drift by step 16. Do not promote this implementation to profiling. Lean proves ordered full-support objective identity under abstract operations, not floating-point or optimizer durability. The [earlier restricted-vocabulary pilot](studies/README.md#sparse-objective--stop) lost to dense training in all 12 pairs.

## Start here

| Need | Entry point |
|---|---|
| Browse mathematical models and proof scope | [Models](models/README.md) · [model map](docs/model.md) |
| Read experiment reports and source evidence | [Reports](reports/README.md) · [current head-tail report](reports/head-tail-fresh-module-map.md) |
| Understand forecast misses and improve the method | [Retrospectives](retrospectives/README.md) · [head-tail review](retrospectives/head-tail-predictiveness.md) |
| Find prior work, exclusions and conditions for reopening | [Research register](studies/README.md) · [Sparse audit](studies/sparse/README.md) |
| Define a credible prediction and a kill test | [Method and worked stride example](docs/method.md) |
| Replace a kernel or a block | [Model map and proof obligations](docs/model.md) |
| Assign a local LLxprt session | [Agent instructions](AGENTS.md) · [First assignments](LLXPRT.md) |
| See the full-support head forecasts and results | [One-step plan and outcome](plans/head-parity.json) · [head-tail plan and outcome](plans/head-tail.json) · [head-tail test](tools/head_tail.py) · [observations](studies/head-tail/cpu.json) · [Lean boundary](studies/head-tail/HeadTail.lean) |
| Freeze and score a new prediction prospectively | [Bounded prediction loop and exact JSON example](docs/loop.md) |

```mermaid
flowchart TD
    A[Paper, anomaly or cost profile] --> B[Find an existing claim or record a new one]
    B --> C{What changes?}
    C -->|Same behavior| D[Prove the local replacement]
    C -->|Different behavior| E[Derive a bound or counterexample]
    D --> F[Check against the pinned implementation]
    E --> F
    E -->|Necessary condition fails| S[Record scope and reopening rule]
    F -->|Control fails| I[Repair the test]
    I --> F
    F -->|Controls pass| G[Commit forecast, cost limit and holdout]
    G --> H[Run the smallest discriminating comparison]
    H -->|Miss| S
    H -->|Hit| J[Repeat on fresh seeds and a second regime]
    J --> K[Measure time to quality and peak memory]
    K --> S
```

The graph is a guide. Freeze the forecast **before** any comparison used to judge it. If a control itself tests the prediction, freeze before the control. Learning from a pilot is fine. Give the revised prediction a new ID.

## Run locally

Use one study ID per question. Work on `main` or a temporary branch. Keep any extra worktrees under the primary checkout's `.scratch/worktrees/` and all output inside the working directory. [Merge to main and clean up](docs/loop.md#finish-a-branch) when the task is done.

Use Python 3.10+ and Lean 4.19.0 on `PATH`. Revision checks need full Git history. `tools/local-env` puts temporary files and caches in ignored `.scratch/` and points `NANOFORGE_HOLDOUT_DIR` at `runs/holdout`. Keep local records in `runs/` and Lean output in `.lake/build`. The bridge reads the existing `../nanochat-pinned` checkout at `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`.

```sh
tools/local-env python3 forge.py next
tools/local-env python3 forge.py show stride-four
tools/local-env python3 forge.py lint
tools/local-env python3 forge.py history
tools/local-env lake build
tools/local-env python3 forge.py check
tools/local-env python3 -m unittest discover -s tools -p 'test_q2_closeout.py'
tools/local-env bridge
# A local numerical harness, when its plan is eligible and authorized:
tools/local-env python3 tools/head.py ../nanochat-pinned
```

`lint` checks the register, local references, required fields and outcome digests. `history` also verifies the committed plan at the cited ancestor. `check` runs lint, builds the executable, checks theorem dependencies, compiles the separate study files and checks selected numerical summaries. The bridge runs the Lean graph on deterministic nonzero parameters and compares it with PyTorch autograd. No command in this section clones, copies or modifies the pinned sibling checkout.

## What earns a run

1. State one claim, the cheapest competing explanation and a case that could refute it. A gap in published work is a source of questions. It provides no evidence that an unpublished technique works.
2. Name the smallest model and data distribution where both success and failure can be observed. Measure the affected share of time or memory. If eliminating the entire component cannot meet the target, change the claim or stop.
3. Separate mathematical necessity, measured effect and hypothesis. Use paired seeds, an unchanged control, a deliberately broken control, equal tuning and an untouched test. Forecast a sign and magnitude.
4. Record all runs, including failures. Compare total training time, held-out bits per byte (BPB), task quality and peak memory. Record setup, recovery and search costs. A microbenchmark earns only the next test.
5. Evaluate this process too. Periodically run a randomly chosen feasible rejection alongside a favorite. Track false rejections and replicated gains per machine-hour.

Only the general model lives in `NanoForge/`. Historical observations and retrospective proofs live under `studies/`. New work starts with a plan and ends with an outcome. Keep weights, corpora and local logs outside Git.
