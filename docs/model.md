# Where to change nanochat

The reference is the training path in [gpt.py](https://github.com/acoliver/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py), [loss_eval.py](https://github.com/acoliver/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/loss_eval.py) and [optim.py](https://github.com/acoliver/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/optim.py). This is the dense acoliver fork. The separate TeddyAndres experiments used a different fork. GPT-2 XL supplied a quality reference.

```mermaid
flowchart TD
  T[Token IDs] --> X[Embedding, RMS and causal smear]
  X --> M[Layer residual and initial-state mix]
  T --> V[Gated value embedding on selected layers]
  M --> Q[Pre-norm, QKV, RoPE, QK norm and scaling]
  V --> A[Grouped causal window attention]
  Q --> A
  A --> P[Output projection and residual]
  M --> P
  P --> F[Pre-norm, squared ReLU MLP and residual]
  F -->|Next layer| M
  F -->|Save after layer floor depth / 2| S[Stored midpoint]
  S --> B[Backout and final RMS]
  F -->|Final layer| B
  B --> H[Untied head, unpadded classes and tanh cap]
  H --> L[Full next-token cross-entropy]
  L --> E[Byte-weighted evaluation]
  L --> D[Directional derivatives]
  D --> U[State transition supplied by trainer]
```

## Contracts

| Boundary | Representation and checked result | What a replacement must discharge |
|---|---|---|
| [Primitives](../NanoForge/Kernels.lean) | Finite row and matrix shapes, linear map, RMS, split-half RoPE, squared ReLU, softcap, CE. `Kit` supplies seven interchangeable operations. | Prove equality on all relevant inputs for the scalar interpretation used. Check head layout and casts independently. |
| [Input](../NanoForge/Model.lean) | `input` uses the previous normalized embedding and a gate on 24 current channels. `input_local` is prefix-local. | Preserve boundary behavior at position zero, repeated indices and value rows. |
| [Attention](../NanoForge/Causality.lean) | `key_range` includes the current key and up to `left` earlier ones. `attend_local` only needs matching included rows and query. `block_local` lifts this across the residual and MLP. | Include grouping, every permitted key, Q/K scale 6/5 each and alternating value gate. Do not assume arbitrary cache eviction is valid. |
| [Whole stack](../NanoForge/Model.lean) | `replace_steps` lifts pointwise equality on reachable states by induction. `causal` covers the entire logit vector at any position and depth. | Preserve both rows in `State`, including the saved midpoint. Use a simulation relation for a different internal representation. |
| [Materialization](../NanoForge/Cache.lean) | `eagerHead_eq`, `eager_eq`, `tabRun_eq`, `cached_eq` and `cached_loss` prove the table-based evaluator refines the functional graph. | Preserve values at every index, including the fallback outside the table. This concerns evaluation inside Lean. A device KV cache needs its own invariant. |
| [Training](../NanoForge/Training.lean) | `ignored` drops masked labels. `meanLoss` averages valid labels. `bpb` pools positive byte counts. `dual` defines directional rules. `streaming_training` covers any finite batch list under common seeding and update. | Supply parameter directions, optimizer state, order, randomness and schedule. Reverse-mode implementations must match the needed gradients. An empty denominator yields `none` here. |
| [Full vocabulary](../NanoForge/Vocabulary.lean) | `tiledCE_spec`, `tiledKit_eq` and `tiled_training` preserve the ordered full support. `no_budget` tests a necessary timing condition in integer ticks. | Prove the layout really covers all classes in order. PyTorch log-sum-exp changes arithmetic, so it needs numerical tests. |

## Reuse the proof

**Changing a reduction.** Copy the pattern of `streaming_spec` and `candidate_eq`. State an invariant for the accumulator after any suffix. Prove the base case and one update. For a tiled loop prove equality to folding the concatenated tiles. Keep the fold order if the scalar operations have no associativity law. A record equality rewrites every downstream client in one step.

**Changing a transformer block.** Use `step o a p` as the reference function `f` and your implementation as `g`. Give `replace_steps` a proof for every layer index below depth and every position on the reference trajectory. For an unchanged layer use reflexivity. For a changed layer prove equality of the output pair. Applying `finish` to equal final states yields equal logits. If only the context window changes, first try to exhibit two prefixes that the candidate identifies but the reference separates. That kills exact equivalence without training.

**Changing learning.** Equality of values at one checkpoint says nothing about derivatives. For instance, x and 2x coincide at zero. An identity valid for arbitrary `Ops R` can be instantiated with dual numbers, so it covers tangents under the specified rules. A primal-only proof cannot use this shortcut. If the parameterization changes, map corresponding parameters and optimizer state explicitly. For an approximate method measure error, calibration, learning progress and cost. Keep the exact theorem intact.

## Trust boundary and numerical check

The model specifies equations and proves properties of those definitions. It uses abstract scalar primitives, explicit trigonometric tables, valid token IDs and supplied window sizes. It uses ordinary exp and log, with no guarantee against overflow. It omits batching layout, distributed reductions, mixed precision, sampling, data provenance and tokenizer correctness. The model uses zero-based capture after block `layers / 2`. Padded logits are unobservable. A sample represents one labeled position. Negative labels map to `none`, and zero-byte targets still count for training. In model-only BPB, the pinned evaluator excludes zero-byte special-token labels from both loss and byte sums; ordinary token IDs must retain positive byte lengths.

The optimizer interface accepts any common deterministic transition. `adamW` defines a coordinate with bias correction and proves the zero-gradient clock advances. Parameters, moments, random state and schedule must be included in the state for a whole-training claim. Muon, PyTorch backward, loss scaling and finite-precision implementation equivalence remain open. No theorem predicts convergence or elapsed time.

For staged input/value rows, [`RowReplay.lean`](../NanoForge/RowReplay.lean) proves the finite m-step clock law and equality after ordered replay of every missed schedule. Zero-gradient steps still change moments and weight decay. Keep full-softmax output rows dense. The [study screen](../reports/row-staging-adamw-replay.md) checks two pinned CPU cases and does not establish a runtime gain.

[Probe.lean](../tools/Probe.lean) runs the tiled attention evaluator with dual Float values. [bridge.py](../tools/bridge.py) independently fills every PyTorch parameter and contracts reverse-mode gradients against the same direction. The fixture uses depth 3, width 24, two query heads sharing one KV head, a one-token left window in layer zero, four positions and seven real classes padded to 64. It includes smear, value embeddings, midpoint subtraction, an ignored label and zero-byte classes. Editing a future token must preserve earlier logits. Removing backout must produce a detectable error.

On CPU FP32 the largest absolute discrepancy across 28 logits, mean loss and BPB was 6.54e−7 for values and 5.02e−7 for one direction, including Lean output rounding. The tolerance is 2e−5. A single fixture can expose a transcription error. It cannot certify all shapes, derivatives or devices. Change the fixture independently when extending the model.

The next useful proof depends on the proposed change. For row staging, model lazy moment updates and decay through gaps. For fused backward, prove a local pullback identity. For approximation, derive a bound tight enough to rule out a specific target and test the premises on held-out data.
