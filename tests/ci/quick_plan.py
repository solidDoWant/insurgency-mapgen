"""How long a quick push run is planned to take.

    python3 -m tests.ci.quick_plan

It plays the stages of a quick run through the rule of scripts/ci/memory-gate.sh: a stage starts when its planned
memory fits beside the running ones, and of the waiting ones `unit` goes first, then the largest MiB x seconds. The
stages of stage_seconds.json ask SETTLE_SECONDS after the simulator groups. The simulator groups
take the recorded times of their files (tests/ci/file_seconds.json), the other stages those of
tests/ci/stage_seconds.json. `make refresh-stage-tables` takes both from the last runs.
Stages that the gate does not queue (`docs`, `scripts`, `chart`, `trace-package`) end before these.
"""

import json
import re
import sys
from pathlib import Path

from tests.ci import sim_groups as sg

LIMIT_SECONDS = 25 * 60
POD_MIB = 8192 * 80 // 100
# From the start of the pod to the start of the stages (61 s on 2026-12-23): the VM, the clone, the CI image, the Python
# environment.
START_SECONDS = 90
FIRST = "unit"
# MEMORY_GATE_SETTLE of the stages beside the simulator groups in ci.yaml.
SETTLE_SECONDS = 30
# The stages beside the simulator groups that wait at the gate: the longest time of each in the last runs, without that
# wait.
STAGE_FILE = "tests/ci/stage_seconds.json"


def _gate_row(table: str, stage: str, root: Path) -> int:
    body = re.search(rf"^{table}\(\) \{{.*?^\}}", (root / "scripts/ci/memory-gate.sh").read_text(), re.M | re.S)
    row = re.search(rf"^\t{stage}\) echo (\d+) ;;$", body[0], re.M) if body else None
    if row is None:
        raise ValueError(f"no {table} for stage {stage}")
    return int(row[1])


def planned_mib(stage: str, root: Path = sg.ROOT) -> int:
    return _gate_row("expected_mib", stage, root)


def gate_seconds(stage: str, root: Path = sg.ROOT) -> float:
    return float(_gate_row("expected_seconds", stage, root))


def play(stages: dict[str, tuple[int, float]], budget: int = POD_MIB, late: frozenset[str] = frozenset()) -> float:
    """When the last of these stages (name: MiB, seconds) ends. The stages of `late` ask SETTLE_SECONDS late."""
    waiting = sorted(stages, key=lambda s: (s != FIRST, -stages[s][0] * stages[s][1], -stages[s][0], s))
    running: list[tuple[float, int]] = []
    now = 0.0
    while waiting or running:
        for name in list(waiting):
            mib, seconds = stages[name]
            if name in late and now < SETTLE_SECONDS:
                continue
            if not running or sum(m for _, m in running) + mib <= budget:
                running.append((now + seconds, mib))
                waiting.remove(name)
        asks = [SETTLE_SECONDS] if now < SETTLE_SECONDS and late & set(waiting) else []
        now = min([end for end, _ in running] + asks)
        running = [r for r in running if r[0] > now]
    return now


def quick_stages(root: Path = sg.ROOT) -> dict[str, tuple[int, float]]:
    others = json.loads((root / STAGE_FILE).read_text())
    found = {name: (planned_mib(name, root), float(seconds)) for name, seconds in others.items()}
    for number, files in enumerate(sg.shard(root)[: sg.QUICK_GROUPS], 1):
        name = "sim" if number == 1 else f"sim-{number}"
        found[name] = (planned_mib(name, root), sg.planned_seconds(files, root))
    return found


def daily_stages(names: list[str], root: Path = sg.ROOT) -> dict[str, tuple[int, float]]:
    """The planned memory and seconds of the daily stages, by the recorded times of their files."""
    groups = sg.shard(root)
    found = {}
    for name in names:
        number = re.fullmatch(r"sim-(\d+)", name)
        seconds = sg.planned_seconds(groups[int(number[1]) - 1], root) if number else gate_seconds(name, root)
        found[name] = (planned_mib(name, root), seconds)
    return found


def planned_seconds(root: Path = sg.ROOT) -> float:
    late = frozenset(json.loads((root / STAGE_FILE).read_text()))
    return START_SECONDS + play(quick_stages(root), late=late)


if __name__ == "__main__":
    for stage, (mib, seconds) in quick_stages().items():
        print(f"{stage}: {mib} MiB, {seconds:.0f} s")
    total = planned_seconds()
    print(f"a quick run is planned to take {total / 60:.0f} minutes (limit {LIMIT_SECONDS // 60})")
    sys.exit(total > LIMIT_SECONDS)
