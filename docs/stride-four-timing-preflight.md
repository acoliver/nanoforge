# Stride-four CPU timing preflight

Before any **new** stride-four timing child reserves data or seeds, run this one-shot gate from the repository root:

```sh
export TMPDIR=/Volumes/ext3/nanoforge-cache/tmp
python3 tools/stride_timing_preflight.py --json
```

Launch the new child only if the command exits zero and reports `status: eligible`. This is a snapshot, not a wait loop. Run it immediately before the authorized one-shot study launch. Any blocked result, unavailable command, changed output format, or uncertainty means do not reserve inputs. If another process starts after the snapshot and before or during timing, stop that one-shot run as inconclusive under the study's existing no-retry rule. This gate does not reopen or authorize a retry of `stride-four-complete-corrected`; its seeds and outcome remain closed.

On macOS it reads `sysctl -n hw.logicalcpu`, the first load average from `uptime`, and one `ps -A -o pid= -o %cpu= -o command=` snapshot. It fails closed unless the 1-minute load average is strictly below the logical CPU count, preserving the prior study's rejection at load 16.19 on 16 CPUs. It also rejects any individual process at or above 80% CPU, matching the prior process-level contention screen. The threshold deliberately treats `%CPU` as the value emitted by macOS `ps`; values can exceed 100 for multithreaded processes. Finally, it rejects visible commands combining this repository marker with score/train/loop/stride, and visible benchmark/timing/profiler commands from any project. Malformed or unavailable readings are not interpreted as a clean window.

These thresholds are operational screening rules, not proof of an uncontended machine: load average is a smoothed runnable-work measure, and a process snapshot can miss workloads that start later. The study still requires its existing fixed hardware, thread, precision, warmup, synchronization, arm-order and no-interference conditions. The gate runs no model, build, benchmark, scoring, or reserved-input access.

Fixture-only tests:

```sh
python3 -m unittest discover -s tools -p 'test_stride_timing_preflight.py'
```
