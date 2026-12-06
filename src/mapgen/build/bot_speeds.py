"""How fast the stock bots cover ground, measured from the engine baselines' position telemetry.

The value is a displacement rate over the sample spacing (about 5 s), not a gait speed: it mixes the gait with
stops and turns. The gait speed comes from the theater (`mapgen.sim.movement`); stops and turns belong to the
bot model the calibration fits. This report only describes the baselines; the simulator does not read it.

A speed is the straight-line distance between two consecutive samples of one insurgent uid divided by the time
between them. A pair counts when its time gap is within the sample spacing, no death of that uid falls in it,
and the speed is at most the theater's sprint speed (a faster pair is a respawn teleport).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.build.playtest import ROUND_LOGS, ROUND_TELEMETRY, round_file
from mapgen.build.telemetry import parse_round
from mapgen.sim import theater_values

SCHEMA: Final = {"name": "bot-speeds", "version": 1}
INSURGENT_TEAM: Final = 3
MIN_GAP: Final = 4.0
MAX_GAP: Final = 6.0
# At or below this displacement rate a bot counts as still (units per second).
STILL_SPEED: Final = 30.0
QUANTILES: Final = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
# Slack around a death time: the log and the sample clocks are rounded to 10 ms.
DEATH_SLACK: Final = 0.1


def sprint_speed() -> float:
    value = theater_values.stock_value(theater_values.load(), "player", "player_settings", "speed/speed_sprint")
    if not isinstance(value, int | float) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"the stock theater value of speed/speed_sprint is {value!r}, not a positive number")
    return float(value)


def round_speeds(rows: Sequence[Mapping[str, Any]], deaths: Mapping[int, Sequence[float]], limit: float) -> list[float]:
    """The displacement rates of one round's insurgent sample pairs that pass the rules in the module docstring."""
    by_uid: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("team") == INSURGENT_TEAM:
            by_uid[int(row["uid"])].append(row)
    speeds: list[float] = []
    for uid in sorted(by_uid):
        track = sorted(by_uid[uid], key=lambda r: float(r["t"]))
        for a, b in itertools.pairwise(track):
            t0, t1 = float(a["t"]), float(b["t"])
            gap = t1 - t0
            if not MIN_GAP <= gap <= MAX_GAP:
                continue
            if any(t0 - DEATH_SLACK <= t <= t1 + DEATH_SLACK for t in deaths.get(uid, ())):
                continue
            speed = (
                math.dist((float(a["x"]), float(a["y"]), float(a["z"])), (float(b["x"]), float(b["y"]), float(b["z"])))
                / gap
            )
            if speed <= limit:
                speeds.append(speed)
    return speeds


def summarise(speeds: Sequence[float]) -> dict[str, object]:
    """Pair count, share of pairs still and the quantiles of the moving pairs' rates (rounded to 0.1)."""
    moving = np.array(sorted(s for s in speeds if s > STILL_SPEED))
    still = sum(1 for s in speeds if s <= STILL_SPEED)
    return {
        "pairs": len(speeds),
        "still_share": round(still / len(speeds), 4) if speeds else None,
        "moving_pairs": int(moving.size),
        "moving_quantiles": {
            f"p{round(q * 100)}": round(float(np.quantile(moving, q)), 1) if moving.size else None for q in QUANTILES
        },
    }


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def measure(engine_dir: Path) -> dict[str, object]:
    """The report for every `ENGINE_DIR/<map>/<run>/telemetry-N.jsonl` with its `server-logs` file."""
    limit = sprint_speed()
    per_map: dict[str, list[float]] = {}
    for map_dir in sorted(p for p in engine_dir.iterdir() if p.is_dir()):
        speeds: list[float] = []
        for run in sorted(p for p in map_dir.iterdir() if p.is_dir()):
            for number, name in enumerate(ROUND_TELEMETRY, 1):
                telemetry = run / name
                if not telemetry.is_file():
                    continue
                log = run / round_file(ROUND_LOGS, number)
                deaths: dict[int, list[float]] = defaultdict(list)
                if log.is_file():
                    for event in parse_round(log.read_text(encoding="utf-8", errors="replace").splitlines()).deaths:
                        deaths[event.uid].append(event.t)
                speeds.extend(round_speeds(_read_rows(telemetry), deaths, limit))
        if speeds:
            per_map[map_dir.name] = speeds
    return {
        "schema": SCHEMA,
        "measure": "displacement rate between consecutive samples, units per second; not a gait speed",
        "sample_gap_seconds": [MIN_GAP, MAX_GAP],
        "still_at_most": STILL_SPEED,
        "sprint_limit": limit,
        "all_maps": summarise([s for m in sorted(per_map) for s in per_map[m]]),
        "maps": {m: summarise(per_map[m]) for m in sorted(per_map)},
    }


def render(report: Mapping[str, object]) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the stock bots' displacement rates from engine baselines.")
    parser.add_argument("engine_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    args.output.write_text(render(measure(args.engine_dir)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
