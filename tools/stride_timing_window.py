"""Fail-closed controls for a single stride timing measurement window."""

from dataclasses import dataclass
import platform
import subprocess
import math
import re
import time

from stride_timing_preflight import PreflightError, assess_snapshot

CPU_FRACTION_LIMIT = 0.80


@dataclass(frozen=True)
class ProcessSample:
    cpu_seconds: float
    cpu_percent: float
    identity: str
    command: str


@dataclass(frozen=True)
class Snapshot:
    monotonic_seconds: float
    cpu_count: int
    load_line: str
    processes: dict[int, ProcessSample]


def _assess_boundary(cpu_count, load_line, process_lines):
    try:
        return assess_snapshot(cpu_count, load_line, process_lines)
    except PreflightError as exc:
        reason = re.sub(r"\bpid \d+\b", "process", str(exc))
        raise PreflightError(reason) from None


def parse_cpu_time(value):
    """Parse macOS ps cputime as [[days-]hours:]minutes:seconds."""
    match = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", value.strip())
    if not match:
        raise PreflightError("uncertain process CPU time")
    days, hours, minutes, seconds = match.groups()
    result = (int(days or 0) * 86400 + int(hours or 0) * 3600 +
              int(minutes) * 60 + float(seconds))
    if not math.isfinite(result):
        raise PreflightError("uncertain process CPU time")
    return result


def collect_snapshot(self_pid):
    """Take one macOS boundary snapshot; the caller keeps it outside timed steps."""
    if platform.system() != "Darwin":
        raise PreflightError("timing window requires macOS")
    cpu_count = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.logicalcpu"],
                               check=True, capture_output=True, text=True).stdout.strip()
    load_line = subprocess.run(["/usr/bin/uptime"], check=True, capture_output=True,
                               text=True).stdout.strip()
    lines = subprocess.run(
        ["/bin/ps", "-A", "-o", "pid=", "-o", "%cpu=", "-o", "time=", "-o", "comm=", "-o", "command="],
        check=True, capture_output=True, text=True).stdout.splitlines()
    return parse_window_snapshot(time.monotonic(), cpu_count, load_line, lines, self_pid)


def parse_window_snapshot(monotonic_seconds, cpu_count, load_line, process_lines, self_pid):
    if not math.isfinite(monotonic_seconds):
        raise PreflightError("uncertain snapshot time")
    processes = {}
    preflight_lines = []
    for line in process_lines:
        fields = line.strip().split(None, 4)
        if len(fields) != 5:
            raise PreflightError("uncertain process snapshot row")
        try:
            pid = int(fields[0])
            cpu_percent = float(fields[1])
        except ValueError as exc:
            raise PreflightError("uncertain process snapshot row") from exc
        cpu_seconds = parse_cpu_time(fields[2])
        if pid <= 0 or pid in processes or not math.isfinite(cpu_percent) or cpu_percent < 0:
            raise PreflightError("uncertain process snapshot row")
        identity, command = fields[3], fields[4]
        processes[pid] = ProcessSample(cpu_seconds, cpu_percent, identity, command)
        preflight_lines.append(f"{pid} {cpu_percent} {identity} {command}")
    report = _assess_boundary(
        cpu_count, load_line,
        [line for line in preflight_lines if int(line.split(None, 1)[0]) != self_pid])
    return Snapshot(monotonic_seconds, report["cpu_count"], load_line, processes)


def assess_window(before, after, self_pid):
    """Reject uncertain or competing activity between two clean snapshots."""
    if not isinstance(before, Snapshot) or not isinstance(after, Snapshot):
        raise PreflightError("missing measurement-window snapshot")
    if after.monotonic_seconds <= before.monotonic_seconds:
        raise PreflightError("uncertain measurement-window elapsed time")
    if before.cpu_count != after.cpu_count:
        raise PreflightError("CPU count changed during measurement window")
    elapsed = after.monotonic_seconds - before.monotonic_seconds
    # Reapply the existing load and per-process 80% screens at both boundaries.
    for snapshot in (before, after):
        _assess_boundary(snapshot.cpu_count, snapshot.load_line, [
            f"{pid} {proc.cpu_percent} {proc.identity} {proc.command}"
            for pid, proc in snapshot.processes.items() if pid != self_pid
        ])
    for pid, current in after.processes.items():
        previous = before.processes.get(pid)
        if pid == self_pid:
            continue
        delta = current.cpu_seconds if previous is None else current.cpu_seconds - previous.cpu_seconds
        if delta < 0:
            raise PreflightError("uncertain process CPU-time change")
        if delta / elapsed >= CPU_FRACTION_LIMIT:
            raise PreflightError("competing workload detected at or above 80% CPU during window")
    return {"status": "clean", "elapsed_seconds": elapsed,
            "processes_compared": sum(pid != self_pid and pid in before.processes
                                       for pid in after.processes)}


def run_seed_with_window(run_seed, collect, self_pid):
    """Collect outside timed steps, run once, then fail if the window was contested."""
    before = collect()
    if before is None:
        raise PreflightError("missing before-seed snapshot")
    result = run_seed()
    after = collect()
    if after is None:
        raise PreflightError("missing after-seed snapshot")
    assess_window(before, after, self_pid)
    return result
