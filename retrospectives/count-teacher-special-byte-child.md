# Special-byte count-teacher child retrospective

The prior forecast was +0.005 BPB ordinary-minus-count. The raw comparison ran in the opposite direction: ordinary-minus-count was −0.01043226511 BPB, and all three seed contrasts were negative. The continuation-permuted arm was slightly worse than count, with raw permuted-minus-count +0.00026108058 BPB. The raw document intervals exclude zero, but they measure resampling of these documents and do not measure variation across seeds.

This is not a formal forecast miss. Forge rejected the single launch because the child returned an additional top-level bootstrap field outside the exact adapter schema. The run completed, but its metric was not scored. The result remains inconclusive and its numeric score is unavailable. No second execution was made, and no gate changed after the launch.

The original preflight failure was resolved. Tokenizer metadata showed that all nine zero-byte table entries are actual special tokens. The corrected BPB function masks those labels from both total bits and total bytes, while requiring ordinary-token lengths to be positive. The focused test passed, as did the non-scored three-arm synthetic model pilot. The real run completed on MPS for three new seeds and 1,024 heldout documents.

The saved raw evidence contains stale locator strings from the parent harness. The preflight record independently confirms row-group 2 for training and row-groups 58 through 69 for validation, as well as tokenized split hashes. These details do not repair the adapter failure. The numerical results are retained for later protocol design, not treated as a scored prediction.

A future child should emit only the frozen adapter's exact three-key object and should test the actual Forge parser against that output before forecast freeze. It should also assert that reported split locators match preflight metadata. This child must not be rerun.
