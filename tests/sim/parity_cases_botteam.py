"""The parity case of a weapon switch by a bot of the bot team, which draws `guns.BOT_DRAW_RATE` times as fast."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from mapgen.sim.guns import BOT_DRAW_RATE
from tests.sim.test_level0_switch_order import _level_0_guns, _level_1_guns


def _weapon_switch_of_the_bot_team(level: str) -> float:
    """The seconds that the second gun waits in the tick of the order, and the ticks until it can fire (times 100)."""
    orders = {30: "switch"}
    after = (
        _level_0_guns(orders, 60, deploy=BOT_DRAW_RATE) if level == "level0" else _level_1_guns(orders, 60, agent=1)
    )[30:]
    assert {int(np.reshape(gun["hand"], -1)[0]) for gun in after} == {1}
    waits = [float(np.reshape(gun["wait"], -1)[0]) for gun in after]
    assert waits[0] > 0 == waits[-1]
    return waits[0] + 100.0 * sum(wait > 0 for wait in waits)


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "weapon_switch_of_the_bot_team": (_weapon_switch_of_the_bot_team, 1e-3),
}
NO_LEVEL_0: tuple[str, ...] = ()
NO_LEVEL_2: dict[str, str] = {"weapon_switch_of_the_bot_team": "it switches guns in level 1's engagement"}
