# Model: conditional pseudocount mass

For vocabulary size V, prefix p with n observed continuations, and target y, the old conditional rule is `q_old(v|p) = (c(p,v)+0.5)/(n+0.5V)`. At V=32,768, it adds 16,384 pseudocount units to each row. The alternate rule puts one total pseudocount of 0.5 across the row: `q_new(v|p) = (c(p,v)+0.5/V)/(n+0.5)`. Unseen prefixes are uniform under both rules. In a 64-update, batch-2, sequence-64 adapter, no more than 8,192 pair observations enter the count table. Thus the old global empirical share is at most one third; the new global share is 8,192/8,192.5 if all pairs are counted.

[CountMass.lean](../studies/count-mass/CountMass.lean) proves the old one-third upper bound and fixed-mass inequalities. It does not establish per-prefix coverage, heldout gain, optimizer behavior, or training quality.

The single recorded screen used shard_00001 row-group 29, seeds 76031-76033, and disjoint document hashes. Its diagnostic arm means were 2.696789 BPB ordinary, 2.706572 add-0.5, 2.684261 single-total, and 2.706853 permuted. The mean permuted-minus-single contrast was +0.022592 BPB. This exceeds the frozen +0.0002 point gate. The adapter did not implement the planned document bootstrap or causal-versus-unigram heldout score, so the authorization gate is unverified and must remain closed. The screen is not evidence of a general conditional-count benefit.

[Plan](../plans/count-teacher-mass-dilution.json) · [forecast](../predictions/count-teacher-mass-dilution/forecast.json) · [raw evidence](../studies/count-teacher-mass-dilution/evidence.json) · [report](../reports/count-teacher-mass-dilution.md) · [retrospective](../retrospectives/count-teacher-mass-dilution.md)
