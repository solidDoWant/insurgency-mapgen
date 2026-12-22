"""The view punch: how a bullet hit, a blast and a landing throw a player's view off for a moment.

The rules are static reads of the game's server library. Angles are degrees, and pitch is positive up, as everywhere in
the simulator (the game's pitch is positive down, so the signs of the game's rules are flipped here).

The punch moves what the player sees and not where the eyes point: it is added to the view a level 0 learner reads and
never to its motor's view, so its bullets do not follow it (measured for a puppet) and nothing turns the motor back. A
learner sees its view thrown up, as a person does, and has to know that it comes back by itself.

* A bullet (`CINSPlayer::TraceAttack`) SETS the pitch of the punch from the damage of the bullet after the hit group's
  and the armour's factors: more for the head than for the chest or the stomach, nothing for an arm or a leg.
* A blast (`CINSPlayer::OnDamagedByExplosion`) sets it from the damage of the blast.
* A landing (`CINSGameMovement::DoFallEffects`) ADDS to the punch, up and to a random side. The keys are
  `player_settings/stamina/land_viewpunch_*` of the theater. The simulator has no jump, so the steeper rule of a landing
  after a jump is not here.
* The punch decays (`CGameMovement::DecayViewPunchAngle`) by `view_punch_decay` per second, exponentially.

A head hit also rolls the view. No model input has a roll, so it is left out.
"""

from __future__ import annotations

from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim import theater_values

# The convar `view_punch_decay`: the punch falls by exp(-DECAY * seconds).
DECAY: Final = 11.0
# Degrees up per point of damage and the most of one hit, by the hit groups of `bullet_damage.HIT_GROUPS`.
HIT_PITCH: Final = (0.5, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0)
HIT_PITCH_MOST: Final = (12.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0)
BLAST_PITCH: Final = 0.2
BLAST_PITCH_MOST: Final = 4.0
# From this landing speed on (units a second) a landing without a jump moves the view more the faster it is.
LAND_FALL_SPEED: Final = 350.0
# The random sideways part of a landing, as a share of its pitch.
LAND_YAW_SHARE: Final = 0.25
_VALUES: Final = theater_values.load()


def _landing_key(key: str) -> float:
    value = theater_values.stock_value(_VALUES, "player", "player_settings", f"stamina/land_viewpunch_{key}")
    if not isinstance(value, int | float):
        raise ValueError(f"the stock theater value of stamina/land_viewpunch_{key} is {value!r}, not a number")
    return float(value)


# A landing slower than the least speed does not move the view.
LAND_LEAST_SPEED: Final = _landing_key("minvel")
LAND_PITCH: Final = _landing_key("basepitch")
LAND_PITCH_PER_SPEED: Final = _landing_key("landpitch")
LAND_PITCH_MOST: Final = _landing_key("maxangle")


def initial(batch: tuple[int, ...]) -> jax.Array:
    """No punch: `batch` x 2 (yaw, pitch)."""
    return jnp.zeros((*batch, 2), jnp.float32)


def hit_pitch(group: Any, damage: Any) -> jax.Array:
    """The pitch a bullet sets the punch to that takes `damage` at hit group `group` (an index into `HIT_GROUPS`, any
    negative number for a miss); NaN where it does not touch the punch."""
    row = jnp.clip(jnp.asarray(group).astype(jnp.int32), 0, len(HIT_PITCH) - 1)
    slope = jnp.asarray(HIT_PITCH, jnp.float32)[row]
    pitch = jnp.minimum(slope * damage, jnp.asarray(HIT_PITCH_MOST, jnp.float32)[row])
    return jnp.where((jnp.asarray(group) >= 0) & (slope > 0.0) & (jnp.asarray(damage) > 0.0), pitch, jnp.nan)


def blast_pitch(damage: Any) -> jax.Array:
    """The pitch a blast sets the punch to that takes `damage`; NaN for no damage."""
    pitch = jnp.minimum(BLAST_PITCH * jnp.asarray(damage, jnp.float32), BLAST_PITCH_MOST)
    return jnp.where(jnp.asarray(damage) > 0.0, pitch, jnp.nan)


def landing_pitch(speed: Any) -> jax.Array:
    """The pitch a landing at downward `speed` (units a second) adds."""
    speed = jnp.asarray(speed, jnp.float32)
    pitch = LAND_PITCH + jnp.where(speed >= LAND_FALL_SPEED, LAND_PITCH_PER_SPEED * (speed - LAND_LEAST_SPEED), 0.0)
    return jnp.where(speed >= LAND_LEAST_SPEED, jnp.minimum(pitch, LAND_PITCH_MOST), 0.0)


def step(punch: Any, dt: Any, *, landed: Any, side: Any, struck: Any) -> jax.Array:
    """The punch (yaw, pitch) of one player after a step of `dt` seconds: it decays, a landing at speed `landed` (0:
    none) adds to it with `side` (-1 to 1) as the draw of its sideways part, and a hit whose pitch is `struck` (NaN:
    none) sets its pitch."""
    left = punch * jnp.exp(-DECAY * dt)
    up = landing_pitch(landed)
    pitch = left[1] + up
    return jnp.stack([left[0] + side * LAND_YAW_SHARE * up, jnp.where(jnp.isnan(struck), pitch, struck)])


def strongest(*pitches: Any) -> jax.Array:
    """The largest of several hits' pitches in one step, NaN when none of them touches the punch. The game keeps the
    last one; a step does not know the order of its hits."""
    most = jnp.stack([jnp.nan_to_num(jnp.asarray(p), nan=-1.0) for p in pitches]).max(axis=0)
    return jnp.where(most >= 0.0, most, jnp.nan)


__all__ = ["blast_pitch", "hit_pitch", "initial", "landing_pitch", "step", "strongest"]
