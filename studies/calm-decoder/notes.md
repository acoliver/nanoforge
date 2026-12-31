# Q1 decoder trace

## Source and execution

The committed sources are the five requested files from `acoliver/why-calm-doesnt-work` at `17ff9359682092ef15e8d41438b616578928c3b0`; `source.sha256` records their digests. The harness parses each function from those files and compiles the original AST body. It executed `train_concept.make_batch`, `NanoConceptLM.generate`, and both `speculative_generate` implementations. The helper calls used deterministic NumPy-backed tensor and model stubs. This does not load MLX or production weights. Runtime reports from this fixture are not throughput measurements.

## NanoConceptLM alignment

With BOS 1, EOS 2, PAD 0, patch size 4 and an eight-token training input, the exact batch helper returned inputs `[1,10,11,12,13,2,0,0]` and targets `[10,11,12,13,2,0,0,0]`. EOS is a target; padding targets are masked by the trainer. The generation method was executed on prompt `[1,10,11,12,13,2]`. It left-padded to `[0,0,1,10,11,12,13,2]`, appended four placeholder tokens, and emitted from logits at rows 8 through 11. Under the training shift, those rows correspond to targets 9 through 12, not the immediate next targets at positions 8 through 11. This is the one-row-late boundary. The prompt already contained EOS, yet the method continued because it checks EOS only among newly emitted tokens. Generation pads on the left; training pads documents on the right. Training injects a soft codebook mixture at chunks 1 onward, while generation uses a hard codebook lookup for the next chunk and zeros for existing chunks. The synthetic model does not measure the trained impact of these differences.

## Speculative accounting

Values below are count units, not timed performance. Each helper executed four deterministic paths; actual emitted count is the returned list length.

| Helper | Path | Drafted | Reported accepted | Emitted | Verifier / draft calls |
|---|---|---:|---:|---:|---:|
| token | first rejection then progress | 12 | 2 | 4 | 4 / 15 |
| token | later rejection | 8 | 3 | 4 | 3 / 10 |
| token | all four match, bonus | 4 | 5 | 4 | 3 / 6 |
| token | all match, limit 2 | 4 | 5 | 2 | 3 / 6 |
| AE | first rejection then progress | 16 | 0 | 4 | 4 / 4 |
| AE | later rejection | 8 | 3 | 4 | 3 / 2 |
| AE | all four match, bonus | 4 | 5 | 4 | 3 / 1 |
| AE | all match, limit 2 | 4 | 5 | 2 | 3 / 1 |

A first rejection emits the verifier correction while crediting zero. A later rejection counts a correction alongside matched draft tokens. Full acceptance adds the bonus, so reported accepted can exceed proposals (5 versus 4, or 125%). Truncation leaves that credit unchanged (5 credited, 2 emitted). These fields are not match counts. The measured stub call counts describe only this adapter's calls; cache operations and full production model work were not benchmarked. The token helper may enter repeated rounds after a mismatch and reports rounds/calls separately from emitted tokens.

## NanoCALM v1 and Q7 boundary

At a fixed latent, the checked source applies positionwise token heads and samples each position separately. The deterministic fixture produced four position distributions from one fixed latent; changing an earlier draw did not alter later logits. Thus the v1 fixed-latent conditional distribution factorizes across those four positions. This does not imply marginal independence when the latent itself is random, and a shared latent can induce marginal dependence. No trained weights or MLX runtime were available. Q7 remains blocked on the specific encoder/decoder weights, an agreed fixed bit budget, and unseen sequences. Q7 also needs an own-emissions-only decoder comparison against independent and shuffled-code controls. This trace supplies none of those measurements.

## Formal scope and decision

`DecoderTrace.lean` checks only successor indexing, first generation-row indexing, and a simple proposal upper bound for truncated emissions. It does not certify the implementation, helper caches, MLX behavior or empirical outcomes. All source findings here are retrospective. No forecast was tested and no predictive credit is claimed. Keep Q1 as a source-level correctness stop for these specific helper paths; do not benchmark until counters and alignments are repaired and tested under supported MLX with controlled model states.
