"""The human-likeness limits: constants that skill parameters cannot change.

Evolution searches the parameters of the skills (`mapgen.sim.skills`), never these. Level 0
(`mapgen.sim.kinematics`) and the skills apply them to every request, so a parameter set outside them
is cut back to them.

- Movement never goes faster than the game speeds of `mapgen.model.navgraph`.
- A bot reacts no sooner than the reaction time of the engagement model, and its aim is off by a random
  error with the standard deviation `AIM_ERROR_DEG`.
- A bot sees an enemy only through the simulator's visibility.
- Teammates learn of a sighting `SHARE_DELAY` seconds after the first bot saw it.
- A skill's decisions are `DECISION_NOISE` seconds late or early (standard deviation).
"""

from __future__ import annotations

from typing import Final

from mapgen.model.navgraph import CROUCH_SPEED, SPRINT_SPEED
from mapgen.sim.settings import DEFAULT_KNOBS

MAX_SPEED: Final = SPRINT_SPEED
MAX_CROUCH_SPEED: Final = CROUCH_SPEED
# The defaults of the per-agent level-0 knobs (`mapgen.sim.settings.Level0Knobs`).
# Seconds from an aim target appearing to the first turn toward it.
MIN_REACTION: Final = DEFAULT_KNOBS.reaction_time
# Standard deviation, in degrees, of the error added to every new aim target.
AIM_ERROR_DEG: Final = DEFAULT_KNOBS.aim_spread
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


def limit_reaction(requested: float) -> float:
    """The reaction time a bot can have: the request, but never less than the engagement model's."""
    return max(requested, MIN_REACTION)


__all__ = [
    "AIM_ERROR_DEG",
    "DECISION_NOISE",
    "MAX_CROUCH_SPEED",
    "MAX_SPEED",
    "MIN_REACTION",
    "SHARE_DELAY",
    "TURN_RATE",
    "limit_reaction",
    "limit_speed",
]
