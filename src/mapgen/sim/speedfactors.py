"""What lowers a player's top speed for a while: a reload, sights up and a bullet hit.

The game multiplies the top speed of the player's stance and gait by each factor (`CINSGameMovement::CheckParameters`
in the server library), before the side and back fractions of the move. A slide is not slowed. The factors are the
TUG 3.9 theater's, with the engine default for a key that it does not set (`mapgen.sim.theater_values`).

A bullet sets the hit factor of the player it hits by the hit group, also when armour stops the damage. The last hit
counts, so an arm hit after a leg hit gives the full speed back. The factor grows back while the player moves on the
ground, and it lowers the top speed only of a player that stands on the ground."""

from __future__ import annotations

from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim import settings, theater_values
from mapgen.sim.bullet_damage import HIT_GROUPS

_VALUES: Final = theater_values.load()


def _factor(key: str) -> float:
    value = theater_values.tug_or_default(_VALUES, "player", "player_settings", key)
    if not isinstance(value, int | float) or isinstance(value, bool) or not 0 < value <= 1:
        raise ValueError(f"the theater value of {key} is {value!r}, not a speed factor")
    return float(value)


def _hit_factor(group: str) -> float:
    """The speed factor of a hit in `group`; a group that the theater does not list leaves the full speed."""
    try:
        return _factor(f"damage/velocityhitgroups/hitgroup_{group}")
    except KeyError:
        return 1.0


RELOAD_FACTOR: Final = _factor("speed/frac_speed_reload")
SIGHTS_FACTOR: Final = _factor("speed/frac_speed_sights")


def hit_factors(rules: settings.DamageRules) -> tuple[float, ...]:
    """The speed factor of a hit in each of `HIT_GROUPS`: the theater's, and the full speed with `sv_SlowOnHit` off."""
    return tuple(_hit_factor(group) if rules.slow_on_hit else 1.0 for group in HIT_GROUPS)


HIT_FACTORS: Final = hit_factors(settings.DAMAGE)
# How much of the full speed comes back in a second (`CINSGameMovement::PlayerMove`).
RECOVERY: Final = 1.0 / 3.0


def after_hit(slowed: Any, group: Any) -> jax.Array:
    """The hit factor of a player after its last bullet hit of the step in `group` (an index in `HIT_GROUPS`; under 0:
    no hit)."""
    hit = jnp.asarray(HIT_FACTORS, jnp.float32)[jnp.maximum(jnp.asarray(group, jnp.int32), 0)]
    return jnp.where(jnp.asarray(group) >= 0, hit, slowed).astype(jnp.float32)


def recovered(slowed: Any, grounded: Any, dt: Any) -> jax.Array:
    """The hit factor after a move of `dt` seconds that ends on the ground (`grounded`) or in the air."""
    return jnp.where(grounded, jnp.minimum(slowed + RECOVERY * dt, 1.0), slowed).astype(jnp.float32)


def top_speed_factor(*, reloading: Any, sights: Any, slowed: Any, upright: Any, grounded: Any, dt: Any) -> jax.Array:
    """The factor of the top speed over a step of `dt` seconds. `slowed` is the hit factor at its start; it grows over
    the step, so its mean counts."""
    held = jnp.where(reloading, RELOAD_FACTOR, 1.0) * jnp.where(sights, SIGHTS_FACTOR, 1.0)
    grown = jnp.clip((1.0 - slowed) / RECOVERY, 0.0, dt)
    mean = slowed + RECOVERY * grown * (1.0 - 0.5 * grown / dt)
    return (held * jnp.where(jnp.asarray(upright) & jnp.asarray(grounded), mean, 1.0)).astype(jnp.float32)


__all__ = [
    "HIT_FACTORS",
    "RECOVERY",
    "RELOAD_FACTOR",
    "SIGHTS_FACTOR",
    "after_hit",
    "recovered",
    "top_speed_factor",
]
