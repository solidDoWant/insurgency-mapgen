"""Where a walking bot with nothing to aim at looks, compared by the parity guard (see `test_parity_guard.py`)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from tests.sim import parity_world as world
from tests.sim.parity_world import Point, Trace

START: Point = (192.0, 0.0, 0.0)
GOAL: Point = (192.0, 192.0, 0.0)
STEPS = 12


def _walk(level: str) -> Trace:
    source = world.yard()
    goal = world.center_of(source, GOAL)
    if level == "level0":
        return world.run_level0(source, START, goal, STEPS)
    if level == "level1":
        return world.run_level1(source, START, goal, STEPS)
    if level == "level1_opponent":
        return world.run_level1_opponent(source, START, goal, STEPS)
    return world.run_level2(source, START, goal, STEPS, side="defend" if level == "level2_defender" else "attack")


def walkers_view(level: str) -> float:
    """The degrees between the view and the way of a bot that has walked for a second with nothing to aim at."""
    trace = _walk(level)
    assert trace.yaws is not None
    way = trace.positions[9, :2] - np.asarray(START[:2])
    assert np.linalg.norm(way) > 100.0
    return float((trace.yaws[9] - np.degrees(np.arctan2(way[1], way[0])) + 180.0) % 360.0 - 180.0)


RULES: dict[str, tuple[Callable[[str], float], float | None]] = {"walkers_view": (walkers_view, 1.0)}
NO_LEVEL_0: tuple[str, ...] = ()
NO_LEVEL_2: dict[str, str] = {}
