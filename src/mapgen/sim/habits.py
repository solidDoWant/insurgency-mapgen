"""The habits of each agent of a batch: the skill knobs that scale how it perceives, remembers and tells.

A habit is a factor on the setting it names, a field of `mapgen.sim.settings.Level0Knobs` (`HABITS`). 1 plays the
setting as it is. The batch state holds them (`STATE`, A x `HABITS` in a round), so another value is another input and
not another program. A batch without them, and a stock bot in any batch, has 1 everywhere.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from mapgen.sim.settings import HABITS, Level0Knobs

STATE: Final = "habits"
# The range each habit is drawn from. Nobody has measured these ranges.
RANGES: Final[Mapping[str, tuple[float, float]]] = MappingProxyType(
    {
        "place_error": (0.5, 2.0),
        "poor_light": (0.4, 1.6),
        "misread": (0.4, 1.6),
        "fire_memory": (0.4, 1.6),
        "callouts": (0.4, 1.6),
        "callout_delay": (0.4, 1.6),
        "notice": (0.4, 1.6),
        "map_period": (0.4, 3.0),
        "map_look": (0.5, 2.0),
        "ammo_error": (0.3, 3.0),
    }
)
# The knobs of which the lowest value is the best: these habits and three of the motor's.
LOWER_IS_BETTER: Final = frozenset(
    {"reaction_time", "aim_spread", "tracking_lag", "place_error", "poor_light", "misread"}
    | {"callout_delay", "map_look", "ammo_error"}
)
# How often to look at the map is a trade-off, because each look costs time: it does not follow the skill.
NOT_SKILL: Final = frozenset({"map_period"})


def at(name: str, skill: float, low: float, high: float) -> float:
    """The knob `name` at `skill`, from its worst end (0) of the range `low` to `high` to its best end (1). A habit
    goes over 1 at skill 0.5 when its range holds 1; `map_period` stays 1."""
    worst, best = (high, low) if name in LOWER_IS_BETTER else (low, high)
    if name in NOT_SKILL:
        return 1.0
    if name not in HABITS or not low <= 1.0 <= high:
        return worst * (1.0 - skill) + best * skill
    if skill < 0.5:
        return 1.0 + (worst - 1.0) * (1.0 - 2.0 * skill)
    return 1.0 + (best - 1.0) * (2.0 * skill - 1.0)


def matrix(knobs: Sequence[Level0Knobs], agents: int, stock: Any = None) -> np.ndarray[Any, Any]:
    """`agents` x `HABITS`: the habits of each agent. One without knobs, and one of `stock` (bool, by agent), has 1."""
    out = np.ones((agents, len(HABITS)), np.float32)
    for i, k in enumerate(knobs[:agents]):
        out[i] = [getattr(k, name) for name in HABITS]
    if stock is not None:
        out[np.asarray(stock, bool)] = 1.0
    return out


def of(state: Mapping[str, Any], name: str) -> Any:
    """The habit `name` of every agent (the last axis) in `state`; the number 1 in a batch without habits."""
    return state[STATE][..., HABITS.index(name)] if STATE in state else 1.0


__all__ = ["HABITS", "LOWER_IS_BETTER", "NOT_SKILL", "RANGES", "STATE", "at", "matrix", "of"]
