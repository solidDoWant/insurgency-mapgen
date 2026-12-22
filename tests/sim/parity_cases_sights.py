"""How fast a bot walks with its sights up. The parity guard compares the levels (see `test_parity_guard.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from mapgen.sim.jaxmotor import RUN_SPEED
from tests.sim import parity_world as world
from tests.sim.parity_world import Point

START: Point = (192.0, 0.0, 0.0)
GOAL: Point = (192.0, 288.0, 0.0)


def sights_distance(level: str) -> float:
    """The flat distance that a bot ordered to run comes in 1.5 s with its sights up."""
    source = world.yard()
    run = world.run_level0 if level == "level0" else world.run_level1_gait
    return run(source, START, world.center_of(source, GOAL), 15, gait=world.Gait(RUN_SPEED, sights=True)).walked(START)


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "sights_distance": (sights_distance, 1.0),
}
NO_LEVEL_0: tuple[str, ...] = ()
NO_LEVEL_2: dict[str, str] = {
    "sights_distance": "no order of level 2 raises the sights: its bots follow a rule. test_parity_sights2.py holds it"
}
