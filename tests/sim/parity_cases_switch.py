"""The parity case of a weapon switch: how long the second gun waits after the order at each level."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from tests.sim.test_level0_switch_order import _level_0_guns, _level_1_guns


def _weapon_switch(level: str) -> float:
    """The seconds that the second gun waits in the tick of the order, and the ticks until it can fire (times 100)."""
    after = (_level_0_guns if level == "level0" else _level_1_guns)({30: "switch"}, 60)[30:]
    assert {int(gun["hand"]) for gun in after} == {1}
    waits = [float(gun["wait"]) for gun in after]
    assert waits[0] > 0 == waits[-1]
    return waits[0] + 100.0 * sum(wait > 0 for wait in waits)


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "weapon_switch": (_weapon_switch, 1e-3),
}
NO_LEVEL_0: tuple[str, ...] = ()
NO_LEVEL_2: dict[str, str] = {"weapon_switch": "it switches guns in level 1's engagement"}
