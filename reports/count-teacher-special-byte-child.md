# Special-byte count-teacher child

The frozen +0.005 BPB forecast was not formally scored. The one authorized Forge loop launch completed three arms for each of seeds 713041, 713042 and 713043, with 64 updates per arm and 1,024 heldout documents. The child emitted a valid numeric JSON object, but included an extra top-level bootstrap field. The frozen adapter accepts exactly `status`, `controls_valid` and `measurement`, so Forge recorded `invalid-measurement`. No retry or gate change followed.

The retained raw mean BPBs were 2.64018424040 for ordinary training, 2.65061650551 for count training and 2.65087758609 for the continuation-permuted control. Raw ordinary-minus-count was **−0.01043226511 BPB**. Per-seed contrasts were −0.01043341700, −0.01008419379 and −0.01077918455. The paired document bootstrap 95% interval was [−0.01094047725, −0.00988439284]. Raw permuted-minus-count was **+0.00026108058 BPB**, with interval [+0.00024102922, +0.00027837133]. These values are observations in the committed raw evidence, not a Forge score.

Preflight confirmed the pinned tokenizer's nine special-token IDs, 32759 through 32767, are exactly the zero-byte entries. Ordinary entries had a minimum length of one byte. The BPB implementation excludes zero-byte labels from both numerator and denominator, and its tiny mixed-label regression passed. Input fingerprints and split-token hashes are in the [preflight record](../studies/count-teacher-special-byte-child/preflight.json).

The raw evidence file contains outdated train and validation locator strings inherited from the copied harness. The separate preflight records the actual training row-group 2 and heldout row-groups 58 through 69, along with hashes for the selected split. The [execution review](../studies/count-teacher-special-byte-child/execution-review.json) preserves this nested failure and the adapter rejection. The invalid adapter result makes the registered forecast inconclusive even though the numerical output is available.

## Records

- [Frozen plan](../plans/count-teacher-special-byte-child.json)
- [Prior and forecast](../predictions/count-teacher-special-byte-child/forecast.json)
- [Adjudication](../predictions/count-teacher-special-byte-child/result.json)
- [Preflight](../studies/count-teacher-special-byte-child/preflight.json)
- [Raw evidence](../studies/count-teacher-special-byte-child/evidence.json)
- [Execution review](../studies/count-teacher-special-byte-child/execution-review.json)
- [BPB accounting model](../models/count-teacher-special-byte-child.md)
- [Retrospective](../retrospectives/count-teacher-special-byte-child.md)
