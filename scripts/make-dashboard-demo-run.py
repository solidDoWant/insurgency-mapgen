#!/usr/bin/env python3
"""Write a demo training run folder for the dashboard screenshots.

Copies the synthetic run fixture and adds exam trajectories (`replays/step-N.json`) for several hundred
checkpoint steps, so the pages carry a realistic number of replays. The trajectories are made-up numbers.
Usage: make-dashboard-demo-run.py OUT_DIR
"""

import json
import shutil
import sys
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "synthetic_run"
TICKS = 50
# Steps whose light episode records the fixture already holds; the player opens these.
PLAYABLE = (4000, 4500)
EXTRA_REPLAYS = 300


def _ground() -> dict[str, object]:
    """A made-up walkable ground along the demo path: a row of areas with a higher block at one end."""
    areas = [[x * 100.0, y * 60.0, 0.0 if x < 4 else 64.0] for x in range(6) for y in range(5)]
    links = [[x * 5 + y, x * 5 + y + 1] for x in range(6) for y in range(4)]
    links += [[x * 5 + y, (x + 1) * 5 + y] for x in range(5) for y in range(5)]
    return {"areas": areas, "links": links}


def _trajectory(step: int) -> dict[str, object]:
    return {
        "step": step,
        "area_maps": [_ground()],
        "episode_map": [0, 0],
        "time_step": 0.1,
        "bot": [[[t * 10.0 + k * 20.0, t * 5.0 + (step % 7) * 3.0, 0.0] for t in range(TICKS)] for k in range(2)],
        "target_track": [[[400.0, 200.0, 0.0] for _ in range(TICKS)] for _ in range(2)],
        "route_points": [[[400.0, 200.0, 0.0] for _ in range(TICKS)] for _ in range(2)],
        "hits": [[1 if t >= 40 else 0 for t in range(TICKS)], [0] * TICKS],
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[1])
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(FIXTURE, out)
    steps = sorted({*PLAYABLE, *(10_000 + 10 * i for i in range(EXTRA_REPLAYS))})
    for step in steps:
        path = out / "replays" / f"step-{step:08d}.json"
        path.write_text(json.dumps(_trajectory(step)), encoding="utf-8")
    for step in PLAYABLE:  # the same episode seed at both checkpoints, so compare mode opens
        light = out / "replays" / f"step-{step:08d}.episode-0.light.json"
        record = json.loads(light.read_text(encoding="utf-8"))
        record["seed"] = 7
        light.write_text(json.dumps(record), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
