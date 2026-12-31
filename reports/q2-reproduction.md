# Q2 reproduction plan

## Closeout

The one-shot replay and post-run CPU preflight are closed inconclusive, with no forecast credit and no retry. No numerical parity comparison was possible. See the [closeout report](q2-reproduction-closeout.md), [compact evidence](../studies/q2-reproduction-closeout/evidence.json), and [retrospective](../retrospectives/q2-reproduction-closeout.md). Static remains the comparator; Q5 remains blocked.

Reproduce Intel 08 (38fe854), nested scorer only. The [fixture](readout-folded-path.md) used 50,304 outputs. The step 256 manifest specifies 32,768. Use the archived scorer's default MPS float32 profile and its CPU ridge and scoring code. The training manifest also names MPS. Neither record proves the historical invocation or bitwise recovery of missing tensors.

Run [q2_replay.py](../tools/q2_replay.py) once with a new output directory under external TMPDIR. Allow 14,400 seconds on the local 128 GiB Mac with at least 16 GiB free disk. Require the archived ordered split and exclusions before loading weights. Fit once on 1,024 calibration documents and persist transforms, penalties and heads before evaluation. No pilot scoring, backbone updates, tuning, fresh rows or timing comparison.

First require all seven direct float32 NLL arrays to match stored losses on every one of 512 × 64 targets within 2e-6 absolute. Then repeat those inputs with frozen heads and check nested against folded and static against cached. Require maximum absolute correction error at most 2e-4 and NLL error at most 2e-6, including against stored rows. Keep the cyclic wrong-remote control. These are deterministic checks, without sampling intervals. Stop on any mismatch or invalid input. A pass supports scoring parity only. Keep static and leave Q5 closed pending separate review.

## Closeout command

After the frozen supervisor log contains the standalone `Q2 COMPLETE` line, run the verifier against that log and the replay output directory. Do not create or edit a status file to indicate success. From the NanoForge checkout, the portable invocation is:

```sh
python3 tools/q2_closeout.py \
  --reference /path/to/archived/readout-nested \
  --output /path/to/completed/q2-replay-output \
  --supervisor-log /path/to/frozen-supervisor.log
```

The log must begin with the standalone `START 13ab264` line. A progress-only log remains pending; `Q2 FAILED` with its following traceback, a wrong start revision, or contradictory standalone terminal markers fails without credit. Embedded text such as `log says Q2 COMPLETE` does not count as a terminal marker. At closeout, the verifier checks that the replay's emitted `document-hashes.json` has calibration and evaluation IDs in the same order as the archived reference, and that `leakage-checks.json` matches the reference on intersection counts, calibration/evaluation overlap, unique evaluation count, and eligible source-document count. It also requires `heads.npz` and records its SHA-256 as a fingerprint only; this does not inspect or validate the contents of the correction arrays. The verifier checks the archived reference hashes, the seven loss arrays (including `replay_nested_wrong_remote`), and the recorded direct and pair parity values.

The fixture's `folded_nested` helper is an arithmetic-equivalent form that processes every repeated row; it is not a once-per-history reuse implementation. `static_cached` computes every row per bucket, not once per bucket. These comparisons establish arithmetic parity for the paths they exercise and do not establish the reuse work required by Q5, which still needs actual once-per-history slopes and a once-per-bucket cache. No independent inspection of production correction arrays is claimed.

## Verification prerequisites

The replay's pure split, array-error, and tolerance checks live in `tools/q2_replay_validation.py`. Their unittest and pytest collection require Python 3.10+ and NumPy, but do not require the separate nanochat checkout or its `scripts` package. Run them from this NanoForge checkout with:

```sh
python -m unittest discover -s tools -p 'test_q2_replay.py'
python -m pytest --collect-only -q tools/test_q2_replay.py
```

Executing `tools/q2_replay.py` still requires the separate nanochat checkout at `/Volumes/ext3/acoliver/projects/nanochat/branch-1/nanochat` on `PYTHONPATH`, including its `scripts.pbf_readout_nested` module, the replay's Python dependencies, and the archived readout-nested inputs and weights specified above. The scorer remains an explicit runtime dependency. The validation-module extraction is a code refactor only; it does not change the replay procedure, scorer, protocol revision `13ab264`, or any frozen measurement source.
