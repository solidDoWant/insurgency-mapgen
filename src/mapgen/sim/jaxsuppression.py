"""Suppression of the JAX engagement model (`mapgen.sim.jaxbatch.JaxEngagement`, `suppression` switch).

Each agent has a suppression level from 0 to 100. A round fired at an agent adds to its level when the
round's path passes within `NEAR_MISS_RADIUS` of the agent's head segment (the eye down `HEAD_SEGMENT` units):
`increment * (1 - resistance) * (1 - d^2 / r^2)`, with the ammo's ``suppressionincrement`` and the player's
``suppression_resistance`` from the theater values. A round that a wall stops adds nothing. After a rise the
level holds for `HOLD_SECONDS`, then falls by `DECAY_PER_SECOND`. These two are the engine's measured values;
they win over the theater's ``suppression_recovery_rate`` (25), because the engine updates the level only
every 0.1 s and takes one frame time off per update. Suppression does not change the spread of a shot (the
spread code never reads the level); it scales the sway through the two curves below.

`sway_degrees` models the engine's view sway: the radius of the circle the view sways on is the measured angle
of a standing `weapon_m4a1` at level 0 (the golden value `suppression_sway.weapon_m4a1.0.0.median`), times the
weapon's stance fraction from the theater, times the radius factor at the level. Only the standing angle is
measured; the crouched fraction is the theater's, the prone one the design's 0.2. No round reads the sway: the
engine's shots do not follow it. With sights up, the measured shot spread of a standing `weapon_m4a1` stays about
0.09 degrees at levels 0, 50 and 100 while the sway radius goes from 0.4 to 1.2 degrees (golden values
`aim_range_suppressed.*`).

That is the server's own angle. A person's rounds follow the sway of their client, which the simulator plays for its
learners (`mapgen.sim.gunaim`).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Final

import jax.numpy as jnp

from mapgen.sim import server_settings, theater_values
from mapgen.sim.bullet_damage import _cells
from mapgen.sim.flash import GOLDEN_FILE

# The near-miss radius (units): the engine tests d^2 against 4096. The measured rises of the M4A1
# (39.887 at 16 units, 31.972 at 32, 18.744 at 48, 0.204 at 64, 0 at 128) fit this radius.
NEAR_MISS_RADIUS: Final = 64.0
# The vertical segment from the eye down that a round's path is measured against.
HEAD_SEGMENT: Final = 24.0
MAX_LEVEL: Final = 100.0
# A blast adds a fixed 100 to each player it reaches, with no hold (static reads `suppression.blast.*` in
# `tests/fixtures/engine_golden.json`). The theater's resistance does not apply to it.
BLAST_RISE: Final = 100.0
BLAST_HOLD_SECONDS: Final = 0.0
# A flashbang adds at most this, less in a straight line with the distance up to `mapgen.sim.flash.FLASH_RADIUS`, times
# the share of the side the player sees it from: in front, beside, behind (static read of `RadiusFlash`).
FLASH_RISE: Final = 100.0
FLASH_SIDE_SHARES: Final = (1.0, 0.7, 0.4)
# Measured in the engine (`suppression_decay.hold` and `.rate` in `tests/fixtures/engine_golden.json`).
HOLD_SECONDS: Final = 1.1093
DECAY_PER_SECOND: Final = 3.6091
# `SwayRadiusBySuppression` and `SwaySpeedBySuppression`: (level, factor) points, linear between them and
# flat after the last point (`docs/design/game-mechanics.md`, suppression in the server library).
SWAY_RADIUS_CURVE: Final = ((0.0, 1.0), (100.0, 3.0))
SWAY_SPEED_CURVE: Final = ((0.0, 1.0), (100.0, 1.5))
# The weapon and stance whose sway angle the engine check measures, and the golden value that holds it.
SWAY_WEAPON: Final = "weapon_m4a1"
SWAY_GOLDEN: Final = f"suppression_sway.{SWAY_WEAPON}.0.0.median"
# The sway fraction of each stance in `mapgen.sim.bullet_hits.STANCES` order: the theater's keys for standing
# and crouched; prone has no key in the values file, and its radius is 0.2 (`docs/design/game-mechanics.md`,
# the sway row of the mechanics inventory).
SWAY_STANCE_KEYS: Final = ("sway/sway_radius_stand_frac", "sway/sway_radius_crouch_frac")
PRONE_SWAY_FRACTION: Final = 0.2


def _curve(points: Sequence[tuple[float, float]], level: Any) -> Any:
    return jnp.interp(level, jnp.asarray([p[0] for p in points]), jnp.asarray([p[1] for p in points]))


def sway_radius_factor(level: Any) -> Any:
    """The factor on the sway radius at a suppression level."""
    return _curve(SWAY_RADIUS_CURVE, level)


def sway_speed_factor(level: Any) -> Any:
    """The factor on the sway speed at a suppression level."""
    return _curve(SWAY_SPEED_CURVE, level)


def measured_sway_degrees() -> float:
    """The engine's sway angle in degrees of a standing `SWAY_WEAPON` at level 0, from the golden file."""
    for row in json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]:
        if row["name"] == SWAY_GOLDEN and row["status"] == "measured":
            return float(row["expected"])
    raise ValueError(f"{GOLDEN_FILE} has no measured {SWAY_GOLDEN}")


def _stance_fractions(values: Any, weapon: str, theater: str) -> list[float]:
    found: dict[str, float] = {}
    for row in values["rows"]:
        if (row["section"], row["definition"]) == ("weapons", weapon) and row["key"] in SWAY_STANCE_KEYS:
            cell = row[theater]
            if cell.get("state") == "set":
                found[str(row["key"])] = float(cell["value"])
    missing = [key for key in SWAY_STANCE_KEYS if key not in found]
    if missing:
        raise ValueError(f"the theater values have no {missing} for {weapon} in {theater}")
    return [found[key] for key in SWAY_STANCE_KEYS] + [PRONE_SWAY_FRACTION]


def sway_degrees(weapons: Sequence[str], theater: str = "tug") -> Any:
    """The sway radius in degrees at level 0 of each weapon (W) in each stance (S), W x S."""
    values = theater_values.load()
    per_fraction = measured_sway_degrees() / _stance_fractions(values, SWAY_WEAPON, theater)[0]
    return jnp.asarray(
        [[per_fraction * f for f in _stance_fractions(values, w, theater)] for w in weapons], jnp.float32
    )


class Suppression:
    """The suppression values of one batch: each agent's ammo increment (A) and the player's resistance. `increments`
    gives the increments of the rows instead of the ones `weapons` have in the theater values."""

    def __init__(
        self, weapons: Sequence[str], theater: str = "tug", increments: Sequence[float] | Any | None = None
    ) -> None:
        values = theater_values.load()
        if increments is None:
            increments = [_cells(values, "weapon_ammo", w, theater).get("suppressionincrement", 0.0) for w in weapons]
        self.increment = jnp.asarray(increments, jnp.float32)
        # The player block of the server's own theater; the stock one only for a run that asks for stock.
        player = (
            _cells(values, "player", "player_settings", theater)
            if theater == "stock"
            else server_settings.load().player
        )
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


def step(level: Any, hold: Any, rise: Any, dt: float, blast: Any = None) -> tuple[Any, Any]:
    """One tick of the level (A) and the hold left (A seconds): the decay of the time past the hold, then the
    rise, which restarts the hold. `blast` (A) is the rise from the blasts and flashes of this tick
    (`BLAST_RISE` at most each): it comes after the rise of the rounds, with a hold of `BLAST_HOLD_SECONDS`."""
    falling = jnp.maximum(dt - hold, 0.0)
    level = jnp.maximum(level - DECAY_PER_SECOND * falling, 0.0)
    hold = jnp.maximum(hold - dt, 0.0)
    level = jnp.minimum(level + rise, MAX_LEVEL)
    hold = jnp.where(rise > 0.0, HOLD_SECONDS, hold)
    if blast is not None:
        level = jnp.minimum(level + blast, MAX_LEVEL)
        hold = jnp.where(blast > 0.0, BLAST_HOLD_SECONDS, hold)
    return level, hold


__all__ = [
    "BLAST_HOLD_SECONDS",
    "BLAST_RISE",
    "DECAY_PER_SECOND",
    "FLASH_RISE",
    "FLASH_SIDE_SHARES",
    "HEAD_SEGMENT",
    "HOLD_SECONDS",
    "MAX_LEVEL",
    "NEAR_MISS_RADIUS",
    "Suppression",
    "head_offset",
    "measured_sway_degrees",
    "step",
    "sway_degrees",
    "sway_radius_factor",
    "sway_speed_factor",
]
