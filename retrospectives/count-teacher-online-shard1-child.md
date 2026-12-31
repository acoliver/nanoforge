# Retrospective: online count teacher on fresh shard data

The forecast transported the prior's -0.01043226092 BPB unchanged and set -0.005 as the threshold. The observed mean was -0.01192806764, a difference of -0.00149580672 BPB from the point forecast. It cleared the threshold by 0.00692806764 BPB. The value met the frozen numerical rule, but one three-seed screen does not establish calibration.

All three ordinary-minus-count seed contrasts were negative and fell between -0.01222246 and -0.01169802. Permuted-minus-count was positive by 0.00032329 to 0.00033762. Those are observations for these selectors and this update budget. The small permutation difference is consistent with a modest continuation-identity contribution, but does not isolate the cause of the count arm's loss.

The data identity check caught a transcription error before comparison. The draft used `...19f4df...`; the official Hugging Face LFS API reported `...19f4fd...`, and both `shasum` and Python over the local bytes matched the official value. The draft was corrected without changing or weakening any gate. Metadata preflight then verified the exact source locators, text-hash exclusion, tokenizer and byte-table fingerprints, and 512 validation identities. The synthetic three-arm adapter passed the actual Forge parser before reserved-seed scoring.

Accumulated count-arm train-plus-evaluation time was 8.3% higher than ordinary. This does not support a speed claim or time-to-quality inference. The document bootstrap interval is conditional on these 512 documents and pooled seeds; it is not an interval over seed populations.

The Lean result only blocks an inference from offline count scoring to training benefit. It did not supply the observed sign or magnitude. The numerical prior came from the preceding count-teacher study and was transported as a forecast, not treated as independent evidence.

Decision: stop this equal-budget d4 variant. Reopen only with a materially changed teacher, a fresh split and seeds, and a forecast committed before its comparison. The [plan](../plans/count-teacher-online-shard1-child.json), [evidence](../studies/count-teacher-online-shard1-child/evidence.json), [outcome](../outcomes/count-teacher-online-shard1-child.json), and [report](../reports/count-teacher-online-shard1-child.md) retain the source records.
