# Q2 reproduction plan

Reproduce Intel 08 (38fe854), nested scorer only. The [fixture](readout-folded-path.md) used 50,304 outputs. The step 256 manifest specifies 32,768. Use the archived scorer's default MPS float32 profile and its CPU ridge and scoring code. The training manifest also names MPS. Neither record proves the historical invocation or bitwise recovery of missing tensors.

Run [q2_replay.py](../tools/q2_replay.py) once with a new output directory under external TMPDIR. Allow 14,400 seconds on the local 128 GiB Mac with at least 16 GiB free disk. Require the archived ordered split and exclusions before loading weights. Fit once on 1,024 calibration documents and persist transforms, penalties and heads before evaluation. No pilot scoring, backbone updates, tuning, fresh rows or timing comparison.

First require all seven direct float32 NLL arrays to match stored losses on every one of 512 × 64 targets within 2e-6 absolute. Then repeat those inputs with frozen heads and check nested against folded and static against cached. Require maximum absolute correction error at most 2e-4 and NLL error at most 2e-6, including against stored rows. Keep the cyclic wrong-remote control. These are deterministic checks, without sampling intervals. Stop on any mismatch or invalid input. A pass supports scoring parity only. Keep static and leave Q5 closed pending separate review.
