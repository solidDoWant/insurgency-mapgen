"""The parameters of the level-1 skills: named, each with bounds, listed in `BOUNDS`.

Evolution changes these numbers and nothing else. `SkillParams.clamped` cuts every field to its bounds.
The bounds of `speed` and `reaction` are wider than the human-likeness limits (`mapgen.sim.limits`) on
purpose: the limits apply to the request at the point of use, whatever the parameters say.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Final

# name -> (lowest, highest)
BOUNDS: Final[dict[str, tuple[float, float]]] = {
    "speed": (0.0, 1000.0),
    "reaction": (0.0, 2.0),
    "room_pause": (0.0, 3.0),
    "peek_period": (0.5, 10.0),
    "fall_back_health": (0.0, 100.0),
    "angle_crouch_range": (0.0, 3000.0),
}


@dataclass(frozen=True)
class SkillParams:
    # Requested walking speed in units per second; level 0 cuts it to the game's speed.
    speed: float = 220.0
    # Requested seconds from seeing an enemy to firing; never below the engagement model's.
    reaction: float = 0.3
    # Seconds a bot stops at each area of a room it is clearing, looking around the next corner.
    room_pause: float = 0.5
    # Seconds between two peeks of a bot that holds an angle with no enemy known.
    peek_period: float = 4.0
    # A bot below this health falls back (0 never).
    fall_back_health: float = 30.0
    # A bot that holds an angle crouches when the enemy is within this distance.
    angle_crouch_range: float = 1500.0

    def clamped(self) -> SkillParams:
        values = {f.name: min(max(getattr(self, f.name), BOUNDS[f.name][0]), BOUNDS[f.name][1]) for f in fields(self)}
        return replace(self, **values)


__all__ = ["BOUNDS", "SkillParams"]
