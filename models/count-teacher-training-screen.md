# Model: normalized prefix-count training target

**Claim and regime:** For one d4 MPS pair, mixing a one-hot next-token target with a normalized previous-token count distribution improved teacher-free heldout BPB after 64 matched updates.

**Definition:** For vocabulary size V and prefix token p, let `q(v|p)=(c(p,v)+0.5)/(sum_u c(p,u)+0.5V)`, with counts formed from training documents only and reset at document boundaries. The teacher target is `t(v)=0.5*1[v=y]+0.5*q(v|p)`. At evaluation, use only the model's ordinary dense next-token loss.

**Assumptions:** Count rows are normalized; model initialization, optimizer, examples, order and update count are paired; heldout document windows are excluded from count construction and training. The observed screen had one seed and one heldout sample.

**Formal source:** [Counts.lean#no_training_implication](../studies/scale/Counts.lean#no_training_implication). It proves a binary counterexample to any general implication from scoring gain to optimizer trajectory gain, including a case where unseen continuations reverse preference. It does not model this neural training run.

**Prediction:** Frozen +0.001 BPB improvement; observed +0.00710309 BPB on 2,477 heldout token-bytes after 64 updates per arm.

**Boundary or counterexample:** The exact binary model permits a normalized count scorer to win on observed continuations while training remains unchanged, and permits the mixture to lose on unseen continuations.

**Evidence chain:** [plan](../plans/count-teacher-normalized-training.json) · [forecast](../predictions/count-teacher-normalized-training/forecast.json) · [raw evidence](../studies/count-teacher-normalized-training/evidence.json) · [report](../reports/count-teacher-normalized-training.md) · [retrospective](../retrospectives/count-teacher-normalized-training.md)

**Scope:** One screen does not show reproducibility, total elapsed time, convergence, task quality or generalization beyond the sampled local data.
