# Online count-teacher child on shard 00001

**Claim and frozen forecast:** The plan tested whether ordinary d4 training would beat online count-teacher training by at least 0.005 BPB on fresh seeds and selectors. The forecast was -0.01043226092 ordinary-minus-count, expected below -0.005. See the [plan](../plans/count-teacher-online-shard1-child.json) and [frozen forecast](../predictions/count-teacher-online-shard1-child/forecast.json).

**Regime and controls:** One Forge launch ran the pinned d4 width-256 model on Apple MPS, seeds 713044-713046, three arms, and 64 updates per arm. Training selected 991 eligible documents from shard_00001 row-group 20. Validation selected the first 512 eligible unique documents from shard_06542 row-group 82. The dataset digest agreed with Hugging Face's read-only LFS API and two independent local byte-stream hash implementations. The synthetic fixture and actual Forge stdout parser passed before comparison. Nine zero-byte entries matched the tokenizer special IDs and were excluded from BPB bits and bytes.

**Result:** Per-seed ordinary-minus-count BPB was -0.01186372, -0.01222246 and -0.01169802. The mean was -0.01192807 BPB, below the frozen threshold. Pooled BPB was 2.66562748 ordinary, 2.67755555 count and 2.67788389 permuted. Per-seed permuted-minus-count was +0.00032329, +0.00032412 and +0.00033762. Paired document-bootstrap 95% intervals were [-0.01277432,-0.01114148] and [+0.00030556,+0.00035065]. This interval resamples document identities pooled over seeds and does not estimate seed-population uncertainty. Full observations and fingerprints are in the [compact evidence](../studies/count-teacher-online-shard1-child/evidence.json).

**Decision:** The frozen numerical forecast is a hit. The research decision is stop. Count training had worse heldout BPB than ordinary in all three seeds; continuation permutation was slightly worse than count.

**Cost:** Accumulated train-plus-evaluation time was 19.1849 seconds ordinary, 20.7705 count, and 20.9562 permuted. The count arm was 8.3% slower than ordinary in this local harness. These are not time-to-quality measurements.

**Limits:** One small model, one train row-group, one validation row-group and three seeds. No convergence or scale claim follows. The Lean counterexample does not account for the measured effect.

**Next:** Do not spend more equal-budget d4 updates on this implementation. A changed teacher needs a new child and forecast before measurement.

**Formal scope:** [Counts.lean](../studies/scale/Counts.lean#no_training_implication) rejects an implication from offline score gain to training gain; it provides no numeric forecast. See the [retrospective](../retrospectives/count-teacher-online-shard1-child.md).
