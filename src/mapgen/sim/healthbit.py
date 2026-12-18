"""A bot's own health is one bit: unhurt or hurt.

Every observation of a bot's own health, at every level, takes one of two values: `UNHURT` (100, a full health)
or `HURT` (below 100, always the one value `HURT`). The exact health is never an input. A finer reading is for
the model to learn from the hits it observes.
"""

from __future__ import annotations

from typing import Any, Final

# The two readings, in health points. A dead player reads 0.
UNHURT: Final = 100.0
HURT: Final = 50.0


def health_bit(xp: Any, health: Any, alive: Any = None) -> Any:
    """`UNHURT` where `health` is at least 100, else `HURT`; 0 for the players that are not `alive`. `xp` is
    `numpy` or `jax.numpy`."""
    reading = xp.where(health >= UNHURT, xp.float32(UNHURT), xp.float32(HURT))
    return reading if alive is None else xp.where(alive, reading, xp.float32(0.0))
