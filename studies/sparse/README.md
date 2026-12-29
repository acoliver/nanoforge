# Sparse vocabulary study

The [TeddyAndres fork](https://github.com/TeddyAndres/nanochat/tree/c50fdbae8a1e587314f776cdbc752e03416e7ed1) is the pilot baseline. The [public discussion](https://github.com/karpathy/nanochat/discussions/754) describes a single RTX 5090. The d22 log does not pin its code. Matching the public run to this fork is an inference. [GPT-2 XL is a quality reference](https://github.com/karpathy/nanochat/blob/master/dev/LEADERBOARD.md). The comparison is dense vs sparse on the same nanochat code.

| Question | Result | Scope |
|---|---|---|
| Can rows be staged? | Yes under correct inverse lookup. | Idle Adam moments, step counts and decay can still change. Check complete state. |
| Is restricted training equivalent? | An explicit likelihood reversal exists. | With normalized omitted mass m and a retained target, the conditional loss looks better by −log(1−m) and the L1 difference in final-logit gradients is 2m. Lean checks cleared mass identities. The real logarithm and derivative interpretation is external. |
| What does d22 save? | 57.62% modeled active table weights, 7.83% selected forward products. | Same 65,536 vocabulary, 27,776 padded output slots, full windows. No matched GPU speed result. |
| Is full CORE established? | The reconstructed capped result is 0.2569038988. Two fewer BoolQ successes put it below 0.256525. | 13 evaluations, 286 task rows compatible with min(500, task size) and stated rounding. Ten final d22 rows conflict with full denominators. Both full-score outcomes remain possible. |

See [math](SparseNanochat.lean), [shape](D22.lean), [score definitions](Audit.lean), [normalized rows](Records.lean) and [evaluation cap in the fork](https://github.com/TeddyAndres/nanochat/blob/c50fdbae8a1e587314f776cdbc752e03416e7ed1/scripts/base_train.py#L134-L136). The audit uses 51 millionths rounding tolerance for both raw and centered accuracy. The mean uses all 22 tasks. Exact checkpoint and tokenizer plus uncapped scoring would resolve the public comparison.

## Paired CPU pilot

| Tokens per update | Seeds | Dense BPB | Mask only | Sparse runtime |
|---:|---|---:|---:|---:|
| 512 | 1701–1706 | 3.0692 | 3.2878 | 3.3238 |
| 1,280 | 1801–1806 | 2.9262 | 3.0219 | 3.0395 |

Every pair favored dense at 160 updates. [Plan](PLAN.md) and [follow-up](FOLLOWUP.md) were local. The follow-up was chosen after inspecting four pairs and reused the validation suffix. Batch size changed both support and training tokens. Effective learning rates were matched. The runtime arm retains its event clock. CPU tests omit asynchronous staging. Read [the first rows](pilot.jsonl) and [larger batch](larger.jsonl) with `python3 summarize.py` in this directory.

For a repetition, copy the Python files into a fresh run directory. Set `PYTHONPATH` to the root of the pinned TeddyAndres checkout with PyTorch 2.8 CPU and filelock. Supply [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) at `../tiny.txt`. The script checks its digest. Run `python3 pilot.py ../tiny.txt` then `python3 followup.py ../tiny.txt`. These scripts overwrite outputs in their working directory.

For audit regeneration copy [make_audit.py](make_audit.py), [inputs.sha256](inputs.sha256) and [bundle.json](bundle.json) to a fresh directory. Place [d14](https://github.com/user-attachments/files/27979615/d14.under.34hrs.GPT2.CORE.log), [d22](https://github.com/user-attachments/files/28164950/d22.under.26.hours.GPT2.CORE.log) and [d24](https://github.com/user-attachments/files/27979617/d24.32hrs.GPT2.CORE.log) there as d14.log, d22.log and d24.log. Verify digests. Run `python3 make_audit.py`, compare the output to Records.lean and rerun the proofs. The parser remains outside the proof.
