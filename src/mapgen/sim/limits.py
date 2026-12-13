"""The human-likeness limits: constants that skill parameters cannot change.

Evolution searches the parameters of the skills (`mapgen.sim.skills`), never these. Level 0
(`mapgen.sim.kinematics`) and the skills apply them to every request, so a parameter set outside them
is cut back to them.

- Movement never goes faster than the simulator's speeds (`mapgen.sim.movement`): running, or running crouched.
- A bot reacts no sooner than the reaction time of the engagement model, and its aim is off by a random
  error whose standard deviation `aim_spread_at` gives for the distance to the target.
- A bot sees an enemy only through the simulator's visibility.
- Teammates learn of a sighting `SHARE_DELAY` seconds after the first bot saw it.
- A skill's decisions are `DECISION_NOISE` seconds late or early (standard deviation).
"""

from __future__ import annotations

import math
from typing import Final

from mapgen.sim import settings
from mapgen.sim.movement import CROUCH_RUN_SPEED, RUN_SPEED
from mapgen.sim.settings import DEFAULT_KNOBS

MAX_SPEED: Final = RUN_SPEED
MAX_CROUCH_SPEED: Final = CROUCH_RUN_SPEED
# The defaults of the per-agent level-0 knobs (`mapgen.sim.settings.Level0Knobs`).
# Seconds from an aim target appearing to the first turn toward it.
MIN_REACTION: Final = DEFAULT_KNOBS.reaction_time
# Standard deviation, in degrees, of the error added to every new aim target.
AIM_ERROR_DEG: Final = DEFAULT_KNOBS.aim_spread
# The aim error is a position error at the target, like a player who zooms or takes time on a far
# target: up to this many units away, the error is the knob's angle (`aim_spread`); farther, the same
# offset at the target, so the angle shrinks with the distance ...
AIM_NEAR_RANGE: Final = 500.0
# ... but never below this angle, in degrees.
AIM_FLOOR_DEG: Final = 0.25
# The measured aim model, used when `MAPGEN_HUMAN_LIMITS` switches the aim on (`settings.HUMAN_AIM`). The
# sideways error of a shot has the standard deviation `hypot(distance * tan(aim_spread), AIM_OFFSET_UNITS)`
# in units at the target: an angle (the knob `aim_spread`, degrees) plus a small offset that matters up close.
# `aim_spread`'s default and these two were fitted to the sideways miss of every shot of people, within 10
# degrees of the bullet line (see `docs/dev/human-trace.md`).
AIM_OFFSET_UNITS: Final = 21.75
# The vertical error is centred on the target, with the standard deviation of this share of the sideways
# angle and no offset: 2.52 degrees at the measured `aim_spread` of 3.28.
AIM_VERTICAL_RATIO: Final = 0.77
# Degrees per game second; the same as the puppet plugin's default.
TURN_RATE: Final = DEFAULT_KNOBS.turn_rate
# Seconds before the team learns of a sighting.
SHARE_DELAY: Final = 0.5
# Standard deviation of the timing noise of a skill's decisions, in seconds.
DECISION_NOISE: Final = 0.03


def limit_speed(requested: float | None, crouched: bool = False) -> float:
    """The speed a bot can go: the request, cut to the game's speed for its stance, and never below 0."""
    cap = MAX_CROUCH_SPEED if crouched else MAX_SPEED
    return cap if requested is None else min(max(requested, 0.0), cap)


def aim_spread_at(spread: float, distance: float) -> float:
    """The standard deviation, in degrees, of the aim error at a target `distance` units away.

    With the measured aim (`settings.HUMAN_AIM`): the angle of an error of `hypot(distance * tan(spread),
    AIM_OFFSET_UNITS)` units at the target. Otherwise: the angle of the offset that `spread` (the
    `aim_spread` knob) makes at `AIM_NEAR_RANGE`, at the target's distance, never below `AIM_FLOOR_DEG` and
    never above `spread`: so `spread` up to `AIM_NEAR_RANGE`, and a smaller angle farther away.
    """
    if settings.HUMAN_AIM:
        return math.degrees(
            math.atan2(math.hypot(distance * math.tan(math.radians(spread)), AIM_OFFSET_UNITS), distance)
        )
    offset = AIM_NEAR_RANGE * math.tan(math.radians(spread))
    return min(spread, max(AIM_FLOOR_DEG, math.degrees(math.atan2(offset, distance))))


def aim_pitch_at(spread: float, distance: float) -> float:
    """The standard deviation, in degrees, of the vertical aim error at a target `distance` units away.

    Without the measured aim, the same as `aim_spread_at`. With it, `AIM_VERTICAL_RATIO` of the knob's angle at
    any distance.
    """
    if settings.HUMAN_AIM:
        return AIM_VERTICAL_RATIO * spread
    return aim_spread_at(spread, distance)


def limit_reaction(requested: float) -> float:
    """The reaction time a bot can have: the request, but never less than the engagement model's."""
    return max(requested, MIN_REACTION)


__all__ = [
    "AIM_ERROR_DEG",
    "AIM_FLOOR_DEG",
    "AIM_NEAR_RANGE",
    "AIM_OFFSET_UNITS",
    "AIM_VERTICAL_RATIO",
    "DECISION_NOISE",
    "MAX_CROUCH_SPEED",
    "MAX_SPEED",
    "MIN_REACTION",
    "SHARE_DELAY",
    "TURN_RATE",
    "aim_pitch_at",
    "aim_spread_at",
    "limit_reaction",
    "limit_speed",
]
