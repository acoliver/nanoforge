# Count-unigram update-256 protocol

The original `count-unigram-horizon256` child remains inconclusive. Its committed eligibility implementation required a pre-provisioned Ed25519 signer pair, which was missing. That check preceded inventory and row access. Its prior and frozen plan remain unchanged. Groups 37 and 42 and seeds 77901–77903 are retired.

The distinct `count-unigram-committed256` child preserved its +0.003 BPB prior and numerical quality gates, with fresh candidate groups 54/55 and seeds 78101–78103 conditional on an inventory proving them unassigned. It specified independent review and a Git-committed ordered identity manifest with exact SHA256 approval. The protocol also specified the ordered inventory, census, selection, timing, and evaluation contract. These records describe the frozen plan, not an authorization to train.

Selection completed once. The closeout preserves the manifest digest only, with summary counts of 512 training and 256 heldout documents and the recorded identity uniqueness checks; the ordered identity manifest was not retained. Approval was withheld because the implementation read the assignment inventory and external register before claiming its one attempt. No training or numerical measurement occurred, and the candidate reservations were retired. Seed 78101 was used only in a synthetic document permutation, not for a model. The old closeout evidence is preserved at [eligibility-closeout.json](../studies/count-unigram-committed256/eligibility-closeout.json).

The shared prospective ordering implementation is [`tools/eligibility_runner.py`](../tools/eligibility_runner.py), documented in [eligibility-ordering](../docs/eligibility-ordering.md). It is a reusable one-shot runner for future study code. It does not reopen or repair the measured driver for this study. No new experiment or training is authorized.

See the [frozen plan](../plans/count-unigram-committed256.json), [prior](../predictions/count-unigram-committed256/prior.json), [parent outcome](../outcomes/count-unigram-horizon256.json), and [closeout evidence](../studies/count-unigram-committed256/eligibility-closeout.json).
