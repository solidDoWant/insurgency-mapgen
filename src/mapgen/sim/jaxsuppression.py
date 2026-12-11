"""Suppression of the JAX engagement model (`mapgen.sim.jaxbatch.JaxEngagement`, `suppression` switch).

Each agent has a suppression level from 0 to 100. A round fired at an agent adds to its level when the
round's path passes within `NEAR_MISS_RADIUS` of the agent's head segment (the eye down `HEAD_SEGMENT` units):
`increment * (1 - resistance) * (1 - d^2 / r^2)`, with the ammo's ``suppressionincrement`` and the player's
``suppression_resistance`` from the theater values. A round that a wall stops adds nothing. After a rise the
level holds for `HOLD_SECONDS`, then falls by `DECAY_PER_SECOND`. These two are the engine's measured values;
they win over the theater's ``suppression_recovery_rate`` (25), because the engine updates the level only
every 0.1 s and takes one frame time off per update. Suppression does not change the spread of a shot (the
spread code never reads the level); it scales the sway through the two curves below.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import jax.numpy as jnp

from mapgen.sim import theater_values
from mapgen.sim.bullet_damage import _cells

# The near-miss radius (units): the engine tests d^2 against 4096. The measured rises of the M4A1
# (39.887 at 16 units, 31.972 at 32, 18.744 at 48, 0.204 at 64, 0 at 128) fit this radius.
NEAR_MISS_RADIUS: Final = 64.0
# The vertical segment from the eye down that a round's path is measured against.
HEAD_SEGMENT: Final = 24.0
MAX_LEVEL: Final = 100.0
# Measured in the engine (`suppression_decay.hold` and `.rate` in `tests/fixtures/engine_golden.json`).
HOLD_SECONDS: Final = 1.1093
DECAY_PER_SECOND: Final = 3.6091
# `SwayRadiusBySuppression` and `SwaySpeedBySuppression`: (level, factor) points, linear between them and
# flat after the last point (`docs/design/game-mechanics.md`, suppression in the server library).
SWAY_RADIUS_CURVE: Final = ((0.0, 1.0), (100.0, 3.0))
SWAY_SPEED_CURVE: Final = ((0.0, 1.0), (100.0, 1.5))


def _curve(points: Sequence[tuple[float, float]], level: Any) -> Any:
    return jnp.interp(level, jnp.asarray([p[0] for p in points]), jnp.asarray([p[1] for p in points]))


def sway_radius_factor(level: Any) -> Any:
    """The factor on the sway radius at a suppression level."""
    return _curve(SWAY_RADIUS_CURVE, level)


def sway_speed_factor(level: Any) -> Any:
    """The factor on the sway speed at a suppression level."""
    return _curve(SWAY_SPEED_CURVE, level)


class Suppression:
    """The suppression values of one batch: each agent's ammo increment (A) and the player's resistance."""

    def __init__(self, weapons: Sequence[str], theater: str = "stock") -> None:
        values = theater_values.load()
        self.increment = jnp.asarray(
            [_cells(values, "weapon_ammo", w, theater).get("suppressionincrement", 0.0) for w in weapons],
            jnp.float32,
        )
        player = _cells(values, "player", "player_settings", theater)
        self.resistance = float(player["suppression/suppression_resistance"])

    def round_rise(self, shooter: Any, across: Any, vertical: Any, fired: Any) -> Any:
        """The level each round adds to its target. `across` is the round's offset from the target's
        centre line, `vertical` its offset from the target's head segment, both in units at the target."""
        d2 = across**2 + vertical**2
        share = jnp.maximum(1.0 - d2 / NEAR_MISS_RADIUS**2, 0.0)
        return jnp.where(fired, self.increment[shooter] * (1.0 - self.resistance) * share, 0.0)


def head_offset(up: Any, eye: Any) -> Any:
    """The vertical distance from height `up` to the segment from `eye - HEAD_SEGMENT` to `eye`."""
    return jnp.maximum(jnp.maximum(eye - HEAD_SEGMENT - up, up - eye), 0.0)


def step(level: Any, hold: Any, rise: Any, dt: float) -> tuple[Any, Any]:
    """One tick of the level (A) and the hold left (A seconds): the decay of the time past the hold, then the
    rise, which restarts the hold."""
    falling = jnp.maximum(dt - hold, 0.0)
    level = jnp.maximum(level - DECAY_PER_SECOND * falling, 0.0)
    hold = jnp.maximum(hold - dt, 0.0)
    level = jnp.minimum(level + rise, MAX_LEVEL)
    hold = jnp.where(rise > 0.0, HOLD_SECONDS, hold)
    return level, hold


__all__ = [
    "DECAY_PER_SECOND",
    "HEAD_SEGMENT",
    "HOLD_SECONDS",
    "MAX_LEVEL",
    "NEAR_MISS_RADIUS",
    "Suppression",
    "head_offset",
    "step",
    "sway_radius_factor",
    "sway_speed_factor",
]
