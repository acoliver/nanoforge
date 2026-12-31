# Model: conditional pseudocount mass

For vocabulary size V, prefix p with n observed continuations, and target y, the old conditional rule is `q_old(v|p) = (c(p,v)+0.5)/(n+0.5V)`. At V=32,768, it adds 16,384 pseudocount units to each row. The alternate rule puts one total pseudocount of 0.5 across the row: `q_new(v|p) = (c(p,v)+0.5/V)/(n+0.5)`. Unseen prefixes are uniform under both rules. In a 64-update, batch-2, sequence-64 adapter, at most 8,192 pair observations enter the count table. Thus the old global empirical share is at most one third; the new global share is 8,192/8,192.5 when the full budget is observed.

[CountMass.lean](../studies/count-mass/CountMass.lean) proves the old one-third upper bound. It does not establish per-prefix coverage, heldout gain, optimizer behavior, or training quality.

The single recorded screen on shard_00001 row-group 29 and seeds 76031-76033 found +0.022592 BPB mean permuted-minus-single, with paired document-bootstrap 95% interval [+0.020509, +0.024609]. The primary model gate passed. However, the heldout causal teacher score for single-total smoothing was 15.690 bits/token, worse than the train-only unigram at 15.470. The conditional log-score gate failed, so do not authorize a conditional study. This one screen indicates a training-target effect, not a demonstrated conditional-count benefit.

[Plan](../plans/count-teacher-mass-dilution.json) · [forecast](../predictions/count-teacher-mass-dilution/forecast.json) · [raw evidence](../studies/count-teacher-mass-dilution/evidence.json) · [diagnostics](../studies/count-teacher-mass-dilution/diagnostics.json) · [report](../reports/count-teacher-mass-dilution.md) · [retrospective](../retrospectives/count-teacher-mass-dilution.md)
