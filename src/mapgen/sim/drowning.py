"""Drowning: what a player loses with the eyes under water, and when.

A static read of the game's library (`CBasePlayer::WaterMove`), and one measurement in the running game with a player
held under water for 22 s:

* a player has air for `AIR_SECONDS` after the eyes go under;
* then it loses health every `HIT_SECONDS`: `FIRST_HIT` at first, one more each time, and never more than `MOST_HIT`;
* once the eyes are out of the water, the air and the first hit are back at once. The lost health is not;
* a player with the eyes under water cannot fire.

So the state of a player is one number: the seconds since its eyes went under, 0 out of the water.
"""

from __future__ import annotations

from typing import Any, Final

from mapgen.sim import water

AIR_SECONDS: Final = 12.0
# One second, and the engine tick (1/64 s) in which it is over.
HIT_SECONDS: Final = 1.0 + 1.0 / 64.0
FIRST_HIT: Final = 3.0
MOST_HIT: Final = 5.0

# Steps add up to a time with a small error: a hit due within this many seconds comes now.
_SLACK: Final = 1e-3


def submerged(xp: Any, boxes: Any, eyes: Any) -> Any:
    """Whether each of the `eyes` (... x 3) is under the water of `boxes` (W x 2 x 3)."""
    return water.depth(xp, boxes, eyes) > 0.0


def taken(xp: Any, under: Any) -> Any:
    """The health that a player has lost after `under` seconds with the eyes under water."""
    hits = xp.where(under >= AIR_SECONDS - _SLACK, xp.floor((under - AIR_SECONDS + _SLACK) / HIT_SECONDS) + 1.0, 0.0)
    rising = MOST_HIT - FIRST_HIT
    early = xp.minimum(hits, rising)
    return early * FIRST_HIT + early * (early - 1.0) / 2.0 + (hits - early) * MOST_HIT


def step(xp: Any, under: Any, below: Any, dt: Any) -> tuple[Any, Any]:
    """The seconds under water after a step of `dt` with the eyes under water or not (`below`), and the health that
    the step costs."""
    after = xp.where(below, under + dt, 0.0)
    return after, xp.where(below, taken(xp, after) - taken(xp, under), 0.0)


def air_used(xp: Any, under: Any) -> Any:
    """How much of its air a player has used, 0 (its eyes are out of the water) to 1 (it drowns)."""
    return xp.minimum(under / AIR_SECONDS, 1.0)


__all__ = ["AIR_SECONDS", "FIRST_HIT", "HIT_SECONDS", "MOST_HIT", "air_used", "step", "submerged", "taken"]
