# Special-token BPB and count-teacher child

The pinned tokenizer identifies nine special tokens at IDs 32759 through 32767. The pinned byte table assigns each zero bytes. Every ordinary token has a positive byte length. The model-only BPB path validates that the zero-byte IDs equal the tokenizer's special-token IDs, then omits those labels from both summed cross-entropy bits and summed bytes. It fails when an ordinary token has a nonpositive byte length or a label is outside the table.

The small regression uses ordinary labels with lengths 1 and 2 plus one special label with length 0. Its special-label loss is excluded from the bit total, and its label is excluded from the byte total. The resulting BPB is 1.0.

The new three-arm child used fresh training row-group 2 and heldout row-groups 58 through 69, with 1,024 unique heldout documents. See the [preflight](../studies/count-teacher-special-byte-child/preflight.json) for tokenizer, token-byte, input and split hashes, and the [raw evidence](../studies/count-teacher-special-byte-child/evidence.json) for all arms and seeds. The raw study evidence has stale locator strings; [execution review](../studies/count-teacher-special-byte-child/execution-review.json) records the locators verified by preflight and explains why the Forge result is unscored.

This protocol does not alter the pinned tokenizer or its byte table. Special tokens remain available to training and model logits. Only model-only BPB accounting excludes zero-byte labels.
