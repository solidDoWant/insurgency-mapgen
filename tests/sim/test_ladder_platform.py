"""A ladder that ends at a platform, as most ladders of real maps do: at every level a bot climbs it and steps off onto
the platform, and climbs down it from there."""

from __future__ import annotations

import numpy as np
import pytest

from mapgen.model.navgraph import LADDER_SPEED
from tests.sim import parity_world as world

FLOOR = (192.0, 0.0, 0.0)
TOP = (96.0, 0.0, world.PLATEAU)
RUNS = {"level0": world.run_level0, "level1": world.run_level1, "level2": world.run_level2}


@pytest.mark.parametrize("level", RUNS)
@pytest.mark.parametrize(("start", "goal"), [(FLOOR, TOP), (TOP, FLOOR)], ids=["up", "down"])
def test_a_bot_takes_the_ladder_between_the_floor_and_the_platform(
    level: str, start: world.Point, goal: world.Point
) -> None:
    trace = RUNS[level](world.yard(ladder=True, platform=True), start, goal, 60)
    x, z = trace.positions[:, 0], trace.positions[:, 2]
    climbing = (z > 1.0) & (z < world.PLATEAU - 1.0)
    # On the ladder, at its speed: a bot that falls or walks off the platform does neither.
    assert climbing.sum() >= world.PLATEAU / (LADDER_SPEED * world.TICK) - 2
    assert np.allclose(x[climbing], world.EDGE, atol=0.1)
    assert np.abs(np.diff(z)).max() <= LADDER_SPEED * world.TICK + 0.1
    # Off the ladder it stands on the floor it has reached, walks on to its goal and has lost no health.
    after = np.flatnonzero(climbing)[-1] + 1
    assert np.abs(z[after:] - goal[2]).max() <= 1.0
    assert np.linalg.norm(trace.positions[-1] - np.asarray(goal)) <= 2.0
    assert trace.lost[-1] == 0.0
