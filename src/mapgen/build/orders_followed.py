"""How many level-2 orders of a recording the puppets followed: `python -m mapgen.build.orders_followed FILE...`.

An order of a puppet lasts from the decision that gave it until the decision that changed it, while the puppet lives.
It counts as followed when the puppet came `PROGRESS` units nearer to the target (for `leave`: farther from it), or
ended within core's arrival distance of it. The same question for the other puppets of the team, which had another
target then, says how often that happens without the order.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from mapgen.sim.core.hierarchy_l2 import (
    _ORDER_HOLD_ARRIVE_RADIUS,
    _ORDER_MOVE_ARRIVE_RADIUS,
    _ORDER_TAKE_ARRIVE_RADIUS,
)

# Units on the floor plan.
PROGRESS: Final = 64.0
# A shorter order says nothing.
MIN_SECONDS: Final = 1.0
# A puppet that reports nothing for this long was dead.
GAP_SECONDS: Final = 0.5
ARRIVE: Final = {
    "move": _ORDER_MOVE_ARRIVE_RADIUS,
    "take": _ORDER_TAKE_ARRIVE_RADIUS,
    "hold": _ORDER_HOLD_ARRIVE_RADIUS,
}

Track = list[tuple[float, float, float]]  # time, x, y


def _tracks(steps: Sequence[Mapping[str, Any]]) -> dict[int, Track]:
    """Where each living puppet was at each request."""
    tracks: dict[int, Track] = {}
    for step in steps:
        for o in json.loads(step["request"])["observations"]:
            if o["health"] > 0:
                tracks.setdefault(o["player"], []).append((o["time"], o["position"][0], o["position"][1]))
    return tracks


def _way(track: Track, start: float, end: float) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """The places at the ends of the life that runs at `start`, until `end`."""
    way = [sample for sample in track if start - 1e-6 <= sample[0] <= end + 1e-6]
    if not way or way[0][0] > start + GAP_SECONDS:
        return None
    last = way[0]
    for sample in way[1:]:
        if sample[0] - last[0] > GAP_SECONDS:
            break
        last = sample
    if last[0] - way[0][0] < MIN_SECONDS - 1e-6:
        return None
    return (way[0][1], way[0][2]), (last[1], last[2])


def _followed(kind: str, target: Sequence[float], way: tuple[tuple[float, float], tuple[float, float]]) -> bool:
    before, after = (math.dist(place, target) for place in way)
    if kind == "leave":
        return after - before >= PROGRESS
    return before - after >= PROGRESS or after <= ARRIVE[kind]


def shares(recording: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    """By kind of order: the orders, those followed, and the same two numbers for the puppets without that order."""
    counts: dict[str, dict[str, int]] = {}
    for round_ in recording["rounds"]:
        tracks = _tracks(round_["steps"])
        decisions = round_.get("orders", [])
        last = max((t[-1][0] for t in tracks.values()), default=0.0)
        given: dict[int, list[tuple[float, str, tuple[float, ...]]]] = {}
        for decision in decisions:
            for row in decision["orders"]:
                order = (row["kind"], tuple(row["target"]))
                held = given.setdefault(row["player"], [])
                if not held or held[-1][1:] != order:
                    held.append((decision["time"], *order))
        for player, held in given.items():
            for i, (start, kind, target) in enumerate(held):
                end = held[i + 1][0] if i + 1 < len(held) else last
                way = _way(tracks.get(player, []), start, end)
                if way is None:
                    continue
                count = counts.setdefault(kind, {"orders": 0, "followed": 0, "others": 0, "others_followed": 0})
                count["orders"] += 1
                count["followed"] += _followed(kind, target, way)
                for other, track in tracks.items():
                    theirs = [o for o in given.get(other, []) if o[0] <= start + 1e-6]
                    if other == player or (theirs and theirs[-1][2] == target):
                        continue
                    way = _way(track, start, end)
                    if way is not None:
                        count["others"] += 1
                        count["others_followed"] += _followed(kind, target, way)
    return counts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The share of followed level-2 orders in recordings of the brain.")
    parser.add_argument("recordings", nargs="+", type=Path)
    for path in parser.parse_args(argv).recordings:
        document = json.loads(path.read_bytes())
        print(json.dumps({"file": str(path), "models": document.get("models"), "kinds": shares(document)}))


if __name__ == "__main__":
    main()
