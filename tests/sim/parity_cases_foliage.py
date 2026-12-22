"""What plants and view brushes hide. The parity guard compares the levels (see `test_parity_guard.py`)."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import numpy as np

from tests.sim import parity_world as world

LEVELS = {"level0": world.obscured_level0, "level1": world.obscured_level1, "level2": world.obscured_level2}


def _seen_past(kind: str, level: str) -> float:
    """Sight past a plant or a view brush 300 units from the target: one bit for a pair beside it, one for a pair
    across it."""
    return LEVELS[level](world.yard(), kind)


# Level 0 judges a pair by the same function. Its own worlds have no plants (row `sight.plants` of the ledger).
RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "sight_through_a_plant": (functools.partial(_seen_past, "plant"), 0.0),
    "sight_through_a_plant_of_a_stock_bot": (functools.partial(_seen_past, "stock_plant"), 0.0),
    "sight_through_a_view_brush_of_a_stock_bot": (functools.partial(_seen_past, "stock_view_brush"), 0.0),
}
NO_LEVEL_0: tuple[str, ...] = ()
NO_LEVEL_2: dict[str, str] = {}
