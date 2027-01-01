"""One-shot macOS CPU timing-window preflight for stride-four studies."""

import argparse
import json
import math
import platform
import re
import shlex
import subprocess

LOAD_RE = re.compile(r"load averages?:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
HEAVY_PROCESS_CPU = 80.0


class PreflightError(ValueError):
    pass


def _invoked_programs(command, identity):
    """Extract invocation names from display argv, anchored by ps executable identity."""
    programs = [identity]
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise PreflightError("uncertain process command line") from exc
    if not argv:
        raise PreflightError("uncertain process command line")

    executable = identity.rsplit("/", 1)[-1].lower()
    if executable in {"python", "python2", "python3", "pypy", "pypy3"} or re.fullmatch(
            r"python3?\.\d+", executable):
        for arg in argv[1:]:
            if arg in {"-c", "-m"}:
                break
            if not arg.startswith("-"):
                programs.append(arg)
                break
    if executable in {"sh", "bash", "zsh", "fish"}:
        for index, arg in enumerate(argv[1:-1], start=1):
            if arg == "-c":
                try:
                    segments = re.split(r"(?:&&|\|\||[;|])", argv[index + 1])
                    for segment in segments:
                        words = shlex.split(segment)
                        if words:
                            programs.extend(_invoked_programs(
                                " ".join(shlex.quote(word) for word in words), words[0]))
                except (ValueError, PreflightError) as exc:
                    raise PreflightError("uncertain nested shell command") from exc
                break
    return programs


def _looks_relevant(text, repo_marker):
    return (repo_marker.lower() in text.lower() or
            re.search(r"(?:^|[/\s])(benchmark|timing|profiler)(?:\.py)?(?:$|[/\s])",
                      text, re.IGNORECASE) is not None)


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
    if not process_lines:
        raise PreflightError("uncertain empty process snapshot")
    for line in process_lines:
        fields = line.strip().split(None, 3)
        if not fields:
            continue
        if len(fields) != 4:
            raise PreflightError("uncertain process snapshot row")
        try:
            pid = int(fields[0])
            cpu = float(fields[1])
        except ValueError as exc:
            raise PreflightError("uncertain process snapshot row") from exc
        if pid <= 0 or not math.isfinite(cpu) or cpu < 0:
            raise PreflightError("uncertain process CPU value")
        identity, command = fields[2], fields[3]
        lowered = command.lower()
        try:
            programs = _invoked_programs(command, identity)
        except PreflightError:
            if _looks_relevant(identity + " " + command, repo_marker):
                raise
            programs = [identity]
        invoked = {program.rsplit("/", 1)[-1].lower() for program in programs}
        parsed.append({"pid": pid, "cpu_percent": cpu, "identity": identity,
                       "command": command, "invoked": invoked})
        if repo_marker.lower() in lowered and invoked.intersection({
                "stride_complete.py", "stride_complete_corrected.py"}):
            own_scoring.append(pid)
        if repo_marker.lower() in lowered and "forge.py" in invoked and any(
                word in lowered for word in (" loop", " score")):
            own_scoring.append(pid)

    if not parsed:
        raise PreflightError("uncertain empty process snapshot")
    if own_scoring:
        raise PreflightError(f"own live scoring job detected (pid {own_scoring[0]})")

    timing_names = {"benchmark", "benchmark.py", "timing", "timing.py", "profiler", "profiler.py"}
    timing = [proc for proc in parsed if proc["invoked"].intersection(timing_names)]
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
    ps = subprocess.run(["/bin/ps", "-A", "-o", "pid=", "-o", "%cpu=", "-o", "comm=", "-o", "command="],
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
