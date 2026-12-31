"""One-shot macOS CPU timing-window preflight for stride-four studies."""

import argparse
import json
import math
import platform
import re
import subprocess

LOAD_RE = re.compile(r"load averages?:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
HEAVY_PROCESS_CPU = 80.0


class PreflightError(ValueError):
    pass


def assess_snapshot(cpu_count, load_line, process_lines, repo_marker="nf-stride-step"):
    """Return a pass/fail report from injected sysctl, uptime, and ps output."""
    try:
        cpus = int(cpu_count)
    except (TypeError, ValueError) as exc:
        raise PreflightError("uncertain CPU count") from exc
    if cpus <= 0:
        raise PreflightError("uncertain CPU count")

    match = LOAD_RE.search(load_line)
    if not match:
        raise PreflightError("uncertain macOS load-average output")
    load_1m = float(match.group(1))
    if not math.isfinite(load_1m):
        raise PreflightError("uncertain 1-minute load average")

    parsed = []
    own_scoring = []
    for line in process_lines:
        fields = line.strip().split(None, 2)
        if not fields:
            continue
        if len(fields) != 3:
            raise PreflightError("uncertain process snapshot row")
        try:
            pid = int(fields[0])
            cpu = float(fields[1])
        except ValueError as exc:
            raise PreflightError("uncertain process snapshot row") from exc
        if pid <= 0 or not math.isfinite(cpu) or cpu < 0:
            raise PreflightError("uncertain process CPU value")
        command = fields[2]
        parsed.append({"pid": pid, "cpu_percent": cpu, "command": command})
        lowered = command.lower()
        if repo_marker.lower() in lowered and any(
                marker in lowered for marker in
                ("stride_complete.py", "stride_complete_corrected.py", "forge.py loop", "forge.py score")):
            own_scoring.append(pid)

    if own_scoring:
        raise PreflightError(f"own live scoring job detected (pid {own_scoring[0]})")

    timing = [proc for proc in parsed if any(
        marker in proc["command"].lower() for marker in ("benchmark", "timing", "profiler"))]
    if timing:
        raise PreflightError(f"active timing conflict detected (pid {timing[0]['pid']})")

    heavy = [proc for proc in parsed if proc["cpu_percent"] >= HEAVY_PROCESS_CPU]
    if load_1m >= cpus:
        raise PreflightError(
            f"contended CPU: 1-minute load {load_1m:g} is not below {cpus} logical CPUs")
    if heavy:
        raise PreflightError(
            f"contended CPU: process {heavy[0]['pid']} uses "
            f"{heavy[0]['cpu_percent']:g}% CPU (threshold {HEAVY_PROCESS_CPU:g}%)")

    return {
        "status": "eligible",
        "cpu_count": cpus,
        "load_1m": load_1m,
        "load_threshold_exclusive": cpus,
        "heavy_process_threshold_exclusive_percent": HEAVY_PROCESS_CPU,
        "process_count": len(parsed),
        "scope": "single macOS snapshot only; no reservation or timing is performed",
    }


def collect_snapshot():
    if platform.system() != "Darwin":
        raise PreflightError("timing preflight requires macOS")
    cpu_count = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.logicalcpu"],
                               check=True, capture_output=True, text=True).stdout.strip()
    load_line = subprocess.run(["/usr/bin/uptime"], check=True, capture_output=True,
                               text=True).stdout.strip()
    ps = subprocess.run(["/bin/ps", "-A", "-o", "pid=", "-o", "%cpu=", "-o", "command="],
                        check=True, capture_output=True, text=True).stdout.splitlines()
    return assess_snapshot(cpu_count, load_line, ps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a compact JSON report")
    args = parser.parse_args()
    try:
        report = collect_snapshot()
    except (PreflightError, subprocess.SubprocessError, OSError) as exc:
        report = {"status": "blocked", "reason": str(exc)}
        if args.json:
            print(json.dumps(report, sort_keys=True))
        else:
            print(f"BLOCKED: {exc}")
        raise SystemExit(1)
    print(json.dumps(report, sort_keys=True) if args.json else
          f"ELIGIBLE: 1-minute load {report['load_1m']:g}/{report['cpu_count']} CPUs; "
          f"{report['process_count']} processes; no process at or above "
          f"{HEAVY_PROCESS_CPU:g}% CPU")


if __name__ == "__main__":
    main()
