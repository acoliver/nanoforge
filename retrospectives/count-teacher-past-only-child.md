# Past-only count-teacher child retrospective

The +0.005 BPB forecast remains untested. The one authorized real launch stopped in preflight before model initialization because nine token-byte entries were zero, at token IDs 32759 through 32767. No heldout BPBs, paired contrasts, model-arm timings, or uncertainty intervals exist. The numeric zero in the Forge result is an unavailable-value placeholder. The research decision is inconclusive, not stop on the mechanism and not a forecast miss.

The input fingerprints matched and the complete synthetic adapter pilot passed. Those checks did not cover the real token-byte table's special-token semantics. The positivity guard was an unverified harness assumption. Since the failure happened before an optimizer step or evaluation, it provides no evidence for or against the online count mechanism. The offline +0.005 prior and `Counts.no_training_implication` theorem also do not predict the result: the theorem blocks a general scoring-to-training implication but supplies neither this model's sign nor a magnitude.

Do not rerun this frozen study. A new child should inspect the pinned token-byte table and tokenizer behavior, define and justify handling for zero-byte tokens under BPB, add a focused test for that case, then freeze a new plan and forecast before launching any comparison. Keep this attempt's evidence as a preflight failure.
