"""The habits of each agent of a batch: the skill knobs that scale how it perceives, remembers and tells.

A habit is a factor on the setting it names, a field of `mapgen.sim.settings.Level0Knobs` (`HABITS`). 1 plays the
setting as it is. The batch state holds them (`STATE`, A x `HABITS` in a round), so another value is another input and
not another program. A batch without them, and a stock bot in any batch, has 1 everywhere.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np

from mapgen.sim.settings import HABITS, Level0Knobs

STATE: Final = "habits"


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


__all__ = ["HABITS", "STATE", "matrix", "of"]
