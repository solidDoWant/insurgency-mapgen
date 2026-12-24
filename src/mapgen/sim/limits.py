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

import numpy as np

from mapgen.sim import settings
from mapgen.sim.movement import CROUCH_RUN_SPEED, RUN_SPEED, SPRINT_SPEED
from mapgen.sim.settings import DEFAULT_KNOBS

# The sprint speed: the fastest a bot goes, and only under a sprint order (a requested speed above `RUN_SPEED`).
# A bot with no requested speed, or one that asks for the run speed or less, runs at `RUN_SPEED` at most.
MAX_SPEED: Final = SPRINT_SPEED
# A standing step is a sprint only above the run speed (the game's own test), with room for rounding.
SPRINT_ABOVE: Final = RUN_SPEED * 1.001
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
# The measured aim model, played unless `MAPGEN_HUMAN_LIMITS` switches the aim off (`settings.HUMAN_AIM`). An aim
# error is a Student-t draw (`AIM_TAIL_DF` degrees of freedom: people's misses have a heavier tail than a
# normal's, so one scale cannot match both the median and the 90th percentile) times a scale in units at the
# target: `hypot(distance * tan(angle), offset)`, an angle plus a small offset that matters up close.
# Sideways, the angle is the knob `aim_spread` (degrees). The numbers were fitted to the miss of the first round of
# each burst of people with one enemy in sight near its line (`docs/dev/human-trace.md`,
# `tests/fixtures/human_first_aim.json`): later rounds hold recoil, which the simulator plays by itself. The first
# round at a new enemy and those of later bursts have the same error. The knob scales the whole error: the offsets are
# for the measured `aim_spread` (`settings.MEASURED_AIM_SPREAD`) and grow with it, so a spread of 0 is a perfect aim.
AIM_TAIL_DF: Final = 2.25
AIM_OFFSET_UNITS: Final = 22.0
# Vertically the error is centred on the target, with the angle `AIM_VERTICAL_RATIO * aim_spread` (0.57
# degrees at the measured `aim_spread` of 1.42) and its own offset.
AIM_VERTICAL_RATIO: Final = 0.4
AIM_VERTICAL_OFFSET_UNITS: Final = 13.0
# With the measured aim, the final yaw or pitch error is clipped to this many degrees either way. The heavy
# tail times a scale that grows toward 90 degrees at point-blank would otherwise turn a bot away from its target
# (35% of the draws at 20 units are over 45 degrees). 30 degrees is a miss of 58
# units at 100 units, well past the measured near-band 90th percentile of 37 units.
AIM_MAX_ERROR_DEG: Final = 30.0
# How long, on average, a person keeps one aim error at the same enemy before the next one. The side of the first round
# and that of a later round agree less and less with the time between them (`docs/dev/human-trace.md`,
# `tests/fixtures/human_aim_hold.json`). These are the seconds at each of the distances, with a line between two of
# them and the value of the end outside.
AIM_HOLD_DISTANCES: Final = (108.0, 230.0, 400.0, 644.0, 989.0, 1565.0)
AIM_HOLD_SECONDS: Final = (0.33, 0.33, 0.44, 0.63, 0.8, 1.39)
# A bot of the game knows an enemy until it has had no news of it for longer than this many seconds
# (`CKnownEntity::IsObsolete`). An enemy that comes back into view before that is no new target.
KNOWN_SECONDS: Final = 30.0
# Degrees per game second; the same as the puppet plugin's default.
TURN_RATE: Final = DEFAULT_KNOBS.turn_rate
# Seconds before the team learns of a sighting.
SHARE_DELAY: Final = 0.5
# Standard deviation of the timing noise of a skill's decisions, in seconds.
DECISION_NOISE: Final = 0.03


def limit_speed(requested: float | None, crouched: bool = False) -> float:
    """The speed a bot can go: the request, cut to the game's speed for its stance, and never below 0. No request
    means the run speed; standing, a request above `RUN_SPEED` is a sprint order, up to `MAX_SPEED`."""
    if requested is None:
        return MAX_CROUCH_SPEED if crouched else RUN_SPEED
    return min(max(requested, 0.0), MAX_CROUCH_SPEED if crouched else MAX_SPEED)


def aim_spread_at(spread: float, distance: float) -> float:
    """The scale, in degrees, of the sideways aim error at a target `distance` units away: its standard
    deviation, or with the measured aim the scale of a Student-t draw.

    With the measured aim (`settings.HUMAN_AIM`): the angle of `hypot(distance * tan(spread), offset)` units at
    the target, where the offset is `AIM_OFFSET_UNITS` at the measured spread. Otherwise: the angle of the offset
    that `spread` (the `aim_spread` knob) makes at `AIM_NEAR_RANGE`, at the target's distance, never below
    `AIM_FLOOR_DEG` and never above `spread`: so `spread` up to `AIM_NEAR_RANGE`, and a smaller angle farther away.
    """
    if settings.HUMAN_AIM:
        offset = AIM_OFFSET_UNITS * spread / settings.MEASURED_AIM_SPREAD
        return math.degrees(math.atan2(math.hypot(distance * math.tan(math.radians(spread)), offset), distance))
    offset = AIM_NEAR_RANGE * math.tan(math.radians(spread))
    return min(spread, max(AIM_FLOOR_DEG, math.degrees(math.atan2(offset, distance))))


def aim_pitch_at(spread: float, distance: float) -> float:
    """The scale, in degrees, of the vertical aim error at a target `distance` units away.

    Without the measured aim, the same as `aim_spread_at`. With it, the angle of `hypot(distance *
    tan(AIM_VERTICAL_RATIO * spread), offset)` units at the target, where the offset is `AIM_VERTICAL_OFFSET_UNITS`
    at the measured spread.
    """
    if settings.HUMAN_AIM:
        vertical = distance * math.tan(math.radians(AIM_VERTICAL_RATIO * spread))
        offset = AIM_VERTICAL_OFFSET_UNITS * spread / settings.MEASURED_AIM_SPREAD
        return math.degrees(math.atan2(math.hypot(vertical, offset), distance))
    return aim_spread_at(spread, distance)


def aim_hold_at(distance: float) -> float:
    """The mean time in seconds for which a bot keeps one aim error at a target `distance` units away."""
    return float(np.interp(distance, AIM_HOLD_DISTANCES, AIM_HOLD_SECONDS))


def aim_corrected(rng: np.random.Generator, seconds: float, distance: float) -> bool:
    """Whether a bot that kept its aim error for `seconds` more at a target draws the next one now. The chance does not
    depend on how long it has had the error, so the agreement of two errors falls off as `exp(-time / hold)`. Without
    the measured aim (`settings.HUMAN_AIM`) a bot keeps its error."""
    return settings.HUMAN_AIM and bool(rng.random() < -math.expm1(-seconds / aim_hold_at(distance)))


def aim_draw(rng: np.random.Generator, scale: float) -> float:
    """One aim error in degrees with the scale `aim_spread_at` or `aim_pitch_at` gave: normal, or with the
    measured aim a Student-t draw clipped to `AIM_MAX_ERROR_DEG`."""
    if settings.HUMAN_AIM:
        return float(np.clip(scale * rng.standard_t(AIM_TAIL_DF), -AIM_MAX_ERROR_DEG, AIM_MAX_ERROR_DEG))
    return float(rng.normal(0.0, scale))


def limit_reaction(requested: float) -> float:
    """The reaction time a bot can have: the request, but never less than the engagement model's."""
    return max(requested, MIN_REACTION)


__all__ = [
    "AIM_ERROR_DEG",
    "AIM_FLOOR_DEG",
    "AIM_HOLD_DISTANCES",
    "AIM_HOLD_SECONDS",
    "AIM_MAX_ERROR_DEG",
    "AIM_NEAR_RANGE",
    "AIM_OFFSET_UNITS",
    "AIM_TAIL_DF",
    "AIM_VERTICAL_OFFSET_UNITS",
    "AIM_VERTICAL_RATIO",
    "DECISION_NOISE",
    "MAX_CROUCH_SPEED",
    "MAX_SPEED",
    "MIN_REACTION",
    "RUN_SPEED",
    "SHARE_DELAY",
    "SPRINT_ABOVE",
    "TURN_RATE",
    "aim_corrected",
    "aim_draw",
    "aim_hold_at",
    "aim_pitch_at",
    "aim_spread_at",
    "limit_reaction",
    "limit_speed",
]
