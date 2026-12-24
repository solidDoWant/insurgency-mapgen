#!/usr/bin/env python3
"""Brings the simulator stages back in balance: file times, shards and memory plans from the newest master runs.

    make refresh-stage-tables [RUNS=12]                    # read the logs of the last runs from VictoriaLogs (kubectl)
    python3 tests/ci/refresh_tables.py --logs LOG...       # or from files, one per run, oldest first

A quick run plays the first groups and a daily run a part of the others, so it reads every run and counts each stage
that ran in full; of a stage that a limit stopped, only the times that raise an entry. It writes four files;
review and commit them. A daily stage whose files changed is due again (tests/ci/sim_due.py):

- tests/ci/file_seconds.json: the longest time of each simulator test file over the runs, when the table has no
  entry for it or a clearly wrong one (over 20 s off, and by a factor of 1.5 or more). The longest, not the median: a
  loaded node takes twice as long as a free one, and a hang guard stops the stage of the slow run. A stage that was
  stopped cuts the time of its last file, so its times only raise an entry. Files that are gone are dropped. The
  shards (tests/ci/sim_groups.py) keep their files.
- tests/ci/sim_groups.json: the group of each file. A file moves only out of a group that now plans too much.
- tests/ci/stage_seconds.json: the longest time of `lint`, `unit` and `solve`, without their wait for memory.
- the master plans of the `sim` stages in scripts/ci/memory-gate.sh. A stage with one worker peaks at about the peak
  of its heaviest file, and a file's peak is at most the lowest peak of the stages it ran in. So a stage plans
  the highest such bound of the files it has now, rounded up to 64 MiB. For a stage with more workers that says too
  little, so it plans at least its own highest peak in the runs.

It does not touch tests/ci/file_peaks.json, the peaks that a pull request stage plans with. A master stage runs many
files, so its peak does not show the peak of one file. When a change makes a test file heavier, set its peak there by
hand, or record it from the log of a pull request run (`python3 -m tests.ci.file_peaks --record LOG`).

It prints the planned seconds of each stage before and after, and warns when the result cache of `unit` had no hit in
the last 10 master runs. This script reads only the standard library.
"""

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import urllib.parse
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.ci import quick_plan, sim_groups

NAMESPACE = "ci-insurgency-mapgen"
LOGS_API = "/api/v1/namespaces/monitoring/services/vlsingle-victoria-logs-1:9428/proxy/select/logsql/query"
PODS = "^insurgency-mapgen-(push|daily)-.*-ci-pod$"
LOOKBACK_DAYS = 3
WRONG_SECONDS = 20
WRONG_FACTOR = 1.5
ROUND_MIB = 64

_STAGE = re.compile(r"^=+ stage (\S+): (?:passed in|FAILED after) \d+s =+$")
_FILE = re.compile(r"^\s*(\d+(?:\.\d+)?)s (tests/\S+\.py)$")
_PEAK = re.compile(r"::: stage-table: (\S+) wall \d+ s, cpu \S+ s, peak (\d+) MiB")
# A stage that did not reach the end of its tests: stopped by a time limit, killed (also for memory), a worker that
# died, or a pytest that ended with anything but passed or failed tests (`make` prints that status; 1 is failed tests).
_CUT_SHORT = re.compile(
    r"stopped after its (?:hang guard|limit)|stopped by its time limit|killed or crashed"
    r"|^\[?gw\d+\]? node down|worker '\w+' crashed"
    r"|^make: \*\*\* .* Error (?!1$)\d+$"
)
_TIME = re.compile(r"::: stage-table: (\S+) wall (\d+) s, .*?(?:queued (\d+) s)?$", re.M)
_HITS = re.compile(r"result cache: (\d+) of (\d+) test files already passed")
_SIM = re.compile(r"sim(-\d+)?")


@dataclass
class Stage:
    seconds: dict[str, float] = field(default_factory=dict)
    peak: int = 0
    partial: bool = False


def stages_of(log: str) -> dict[str, Stage]:
    """The simulator stages of one run's log that ran every test: the time of each test file, and the stage's peak.

    A stage with failed tests counts. One that was cut short does not: its peak and its last file's time are too low.
    """
    return {name: stage for name, stage in _read(log).items() if stage.peak and not stage.partial}


def stopped_stages(log: str) -> dict[str, Stage]:
    """The simulator stages of one run's log that were cut short, or that ran only a selection."""
    return {name: stage for name, stage in _read(log).items() if stage.partial}


def _read(log: str) -> dict[str, Stage]:
    found: dict[str, Stage] = {}
    current = Stage()
    for line in log.splitlines():
        if m := _STAGE.match(line):
            current = found.setdefault(m[1], Stage())
        elif m := _FILE.match(line):
            current.seconds[m[2]] = float(m[1])
        elif m := _PEAK.search(line):
            found.setdefault(m[1], Stage()).peak = int(m[2])
        elif line.startswith("::: fast-lane: selective") or _CUT_SHORT.search(line):
            current.partial = True
    return {n: s for n, s in found.items() if n.startswith("sim") and s.seconds}


def is_full(run: dict[str, Stage]) -> bool:
    """Whether a numbered simulator stage of this run played all its files."""
    return any(_SIM.fullmatch(name) for name in run)


def new_seconds(
    table: dict[str, float], runs: list[dict[str, Stage]], root: Path, stopped: list[dict[str, Stage]] | None = None
) -> dict[str, float]:
    times: dict[str, list[float]] = {}
    for run in runs:
        for stage in run.values():
            for path, value in stage.seconds.items():
                times.setdefault(path, []).append(value)
    fresh = {path: value for path, value in table.items() if (root / path).is_file()}
    # A lower bound: it counts where it is above every whole measurement, or above the table when there is none.
    for run in stopped or []:
        for stage in run.values():
            for path, value in stage.seconds.items():
                if value > max(times.get(path, [fresh.get(path, 0.0)])):
                    times[path] = [value]
    for path, values in times.items():
        if not (root / path).is_file():
            continue
        measured, old = max(values), fresh.get(path)
        off = old is not None and abs(measured - old) > WRONG_SECONDS
        if old is None or (off and max(measured, old) >= WRONG_FACTOR * max(min(measured, old), 0.1)):
            fresh[path] = round(measured, 2)
    return dict(sorted(fresh.items()))


def stage_seconds(old: dict[str, int], logs: list[str]) -> dict[str, int]:
    """The longest time of each stage of `old` in the logs, without its wait at the memory gate."""
    ran: dict[str, list[int]] = {}
    for log in logs:
        for name, wall, queued in _TIME.findall(log):
            ran.setdefault(name, []).append(int(wall) - int(queued or 0))
    return {name: max(ran.get(name, [seconds])) for name, seconds in old.items()}


def workers(ci: str, stage: str) -> int:
    """The pytest workers of a stage's master command."""
    m = re.search(rf"^  {stage}:\n(?:    #.*\n)*    run: .*?PYTEST_WORKERS=(\d+)", ci, re.M)
    return int(m[1]) if m else 1


def plans(groups: list[list[str]], runs: list[dict[str, Stage]], ci: str) -> dict[str, int]:
    bound: dict[str, int] = {}
    own: dict[str, int] = {}
    for run in runs:
        for name, stage in run.items():
            if not _SIM.fullmatch(name):
                continue
            own[name] = max(own.get(name, 0), stage.peak)
            if workers(ci, name) == 1:
                for path in stage.seconds:
                    bound[path] = min(bound.get(path, stage.peak), stage.peak)
    # A file that no run measured yet counts as a usual one.
    usual = int(statistics.median(bound.values()))
    found = {}
    for number, files in enumerate(groups, 1):
        name = "sim" if number == 1 else f"sim-{number}"
        peak = max((bound.get(f, usual) for f in files), default=usual)  # a group can be empty
        if workers(ci, name) > 1:
            peak = max(peak, own.get(name, 0))
        found[name] = math.ceil(peak / ROUND_MIB) * ROUND_MIB
    return found


def with_plans(gate: str, found: dict[str, int]) -> str:
    """memory-gate.sh with the master plans (`expected_mib`) of these stages replaced."""
    body = re.search(r"^expected_mib\(\) \{.*?^\}", gate, re.M | re.S)
    if body is None:
        raise ValueError("no expected_mib function in memory-gate.sh")
    text = body[0]
    for name, mib in found.items():
        text, count = re.subn(rf"^(\t{name}\) echo )\d+( ;;)$", rf"\g<1>{mib}\g<2>", text, flags=re.M)
        if count != 1:
            raise ValueError(f"stage {name} has {count} rows in expected_mib")
    return gate[: body.start()] + text + gate[body.end() :]


def query(text: str, start: datetime, end: datetime) -> list[dict[str, str]]:
    window = {"start": f"{start:%Y-%m-%dT%H:%M:%SZ}", "end": f"{end:%Y-%m-%dT%H:%M:%SZ}"}
    url = f"{LOGS_API}?{urllib.parse.urlencode({'query': text, **window})}"
    out = subprocess.run(["kubectl", "get", "--raw", url], check=True, capture_output=True, text=True).stdout
    return [json.loads(line) for line in out.splitlines()]


def fetch(count: int) -> list[str]:
    """The logs of the last `count` quick and daily runs that played a simulator stage, oldest first."""
    now = datetime.now(UTC)
    start = now - timedelta(days=LOOKBACK_DAYS)
    pods = f'{{kubernetes.namespace.name="{NAMESPACE}"}} kubernetes.pod.name:~"{PODS}"'
    ended = query(f'{pods} "stage-table: sim" | fields _time, kubernetes.pod.name', start, now)
    last: dict[str, list[str]] = {}
    for row in ended:
        last.setdefault(row["kubernetes.pod.name"], []).append(row["_time"])
    names = sorted(last, key=lambda pod: max(last[pod]))
    logs: list[str] = []
    wanted = (
        r'_msg:~"^=+ stage |^ *[0-9.]+s tests/|stage-table: |^::: fast-lane: selective|stopped (after|by) its '
        r'|killed or crashed|node down|crashed$|^make: "'
    )
    for pod in reversed(names):
        rows = query(f'{pods} kubernetes.pod.name:="{pod}" {wanted} | sort by (_time) | fields _msg', start, now)
        log = "\n".join(row["_msg"] for row in rows)
        if is_full(stages_of(log)):
            print(f"run {pod.removesuffix('-ci-pod')}, ended {max(last[pod])[:16]}Z")
            logs.insert(0, log)
        if len(logs) == count:
            break
    return logs


def hit_rate(lines: list[str]) -> str:
    """What the result cache of `unit` skipped (tests/ci/result_cache.py), from the line each master run prints."""
    rates = [(int(m[1]), int(m[2])) for line in lines if (m := _HITS.search(line)) and int(m[2])]
    if not rates:
        return "WARNING: no master run printed a hit rate of the result cache"
    hits, lookups = sum(h for h, _ in rates), sum(n for _, n in rates)
    text = f"result cache: {hits} of {lookups} unit test files skipped in the last {len(rates)} master runs"
    return text if hits else f"WARNING: {text}; it is dead, see docs/dev/ci-fast-lane.md"


def fetch_hit_lines(count: int = 10) -> list[str]:
    now = datetime.now(UTC)
    pods = f'{{kubernetes.namespace.name="{NAMESPACE}"}} kubernetes.pod.name:~"{PODS}"'
    text = f'{pods} "result cache:" "already passed" | sort by (_time desc) | limit {count} | fields _msg'
    return [row["_msg"] for row in query(text, now - timedelta(days=LOOKBACK_DAYS), now)]


def show(label: str, groups: list[list[str]], table: dict[str, float], root: Path) -> None:
    planned = [sum(sim_groups.cost(root, f, table) for f in files) for files in groups]
    print(f"{label}: longest stage {max(planned):.0f} s, shortest {min(planned):.0f} s")


def refresh(logs: list[str], root: Path = sim_groups.ROOT) -> None:
    runs = [run for run in map(stages_of, logs) if is_full(run)]
    if not runs:
        raise SystemExit("no simulator stage ran in full in the logs: nothing changed")
    seconds_file, gate_file = root / "tests/ci/file_seconds.json", root / "scripts/ci/memory-gate.sh"
    old = {k: float(v) for k, v in json.loads(seconds_file.read_text()).items()}
    table = new_seconds(old, runs, root, [stopped_stages(log) for log in logs])
    others_file = root / quick_plan.STAGE_FILE
    others = stage_seconds(json.loads(others_file.read_text()), logs)
    others_file.write_text(json.dumps(others, indent=2) + "\n")
    before = sim_groups.shard(root)
    seconds_file.write_text(json.dumps(table, indent=2) + "\n")
    after = sim_groups.rebalanced(root)
    sim_groups.write_groups(after, root)
    found = plans(after, runs, (root / "ci.yaml").read_text())
    gate_file.write_text(with_plans(gate_file.read_text(), found))
    print(f"{len(runs)} runs, {sum(old.get(k) != v for k, v in table.items())} file times changed")
    show("before", before, table, root)
    show("after", after, table, root)
    print("memory plans:", " ".join(f"{name}={mib}" for name, mib in found.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=12, help="how many runs to read (default 12)")
    parser.add_argument("--logs", nargs="+", type=Path, help="read these files instead of VictoriaLogs")
    options = parser.parse_args()
    refresh([p.read_text(errors="replace") for p in options.logs] if options.logs else fetch(options.runs))
    if not options.logs:
        print(hit_rate(fetch_hit_lines()))
