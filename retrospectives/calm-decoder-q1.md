# Q1 decoder retrospective

The manual queue prioritized this source audit because recheck A10 had identified mismatched target alignment and accepted-token counters without runtime traces. The frozen plan deliberately limited the claim to deterministic source-helper behavior. It did not forecast trained quality, speed, or predictive performance.

The exact AST executions exposed the registered accounting defects. A correction on first rejection emitted without accepted credit. Later rejection included a verifier correction in the credited count. Full acceptance credited a bonus, producing 5 credits from 4 proposals, and max-token truncation did not reduce credit. Separate call counts and output lengths make clear that the single `accepted` field cannot serve as either match count or emission count.

The NanoConceptLM generation function itself ran with a dummy backend. Its left-padded six-token prompt had length eight; generation used rows 8–11 while the training shift maps those positions to targets 9–12. The fixture also showed that EOS already in the prompt did not stop generation. This verifies the indexing behavior of the source helper under the stub, not quality impact. Training and generation also differ in padding side and soft-versus-hard concept injection, which the controlled fixture did not quantify.

The first execution attempts revealed harness setup defects: annotation names were missing, the draft stub did not advance its scripted prefix, and the AST executor initially searched only module-level functions. Those were committed as harness corrections before their reruns. The final raw file contains successful outputs only. This process does not turn the corrections into evidence for a prediction.

NanoCALM v1 source performs four positionwise categorical draws for a fixed latent. The deterministic logits fixture did not change later logits when an earlier outcome changed, consistent with conditional factorization. A shared random latent can still induce marginal dependence, and no trained model was available. Q7 also lacks the needed fixed bit budget and unseen sequences, so the registered Q7 comparison cannot begin from this evidence.

The decision remains a source-level stop for the affected correctness assumptions. The smallest useful next test is a separately planned supported-MLX run with teacher-forced and incremental prefixes aligned, first and later reject paths, all-match bonus, and post-truncation accounting checked before any timing. No claim about speed or general model behavior follows.
