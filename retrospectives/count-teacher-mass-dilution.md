# Retrospective: count-mass dilution screen

The frozen arithmetic was correct for global mass: 16,384 old-rule pseudocount units compete with at most 8,192 observations, while the new rule adds 0.5 total. The Lean theorem establishes only the resulting one-third upper bound.

The single-total arm beat ordinary, per-class smoothing, and the continuation permutation in each of three seeds. The mean permuted-minus-single contrast was +0.022592 BPB, with a paired document-bootstrap interval [+0.020509, +0.024609]. It cleared the frozen +0.0002 point gate. The effect is much larger than forecast.

The distributional check does not support a conditional-study follow-up. On heldout targets, 32.78% of prefixes were unseen and 84.05% of continuations were unseen for their prefix. Under single-total smoothing, q used 15.690 bits/token, worse than the train-only unigram's 15.470. The -0.220 bits/token difference misses the second authorization gate. The old add-0.5 q performed worse than its unigram by 2.485 bits/token. This is a heldout teacher-score diagnostic, not an explanation of the trained-model BPB contrast.

The primary outcome indicates that smoothing mass matters in this screen. It does not show that conditional counts help. Stop this conditional mechanism for the specified bounded setup. The single Forge run was not repeated. Any further proposal needs a materially different rule or regime, fresh data and seeds, a new plan, and a forecast made before measurement.
