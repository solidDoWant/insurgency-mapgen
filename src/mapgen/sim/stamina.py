"""Sprint stamina, from the player block of the server's theater (`mapgen.sim.server_settings`).

A sprint takes `SPRINT_TAKE` a second and anything else gives `REGAIN` a second back, up to the maximum of the
carried weight. An empty bar neither ends nor slows a sprint (`CINSPlayer::CanSprint` does not read the stamina, and
the checkpoint theater sets no curve that slows a sprint by it). The damage cost is not modelled, and the
crouched and prone regain use the standing value, the only one the theater sets.
"""

from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import server_settings


def _value(key: str) -> float:
    value = server_settings.load().player.get(f"stamina/{key}")
    if not isinstance(value, int | float) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"the server theater's value of stamina/{key} is {value!r}, not a positive number")
    return float(value)


# Stamina a second.
SPRINT_TAKE: Final = _value("stamina_sprint_take")
REGAIN: Final = _value("stamina_regain")
# What a jump takes off the bar at once.
JUMP_TAKE: Final = _value("stamina_jump_take")
# Share of damage taken deducted from stamina in `CINSPlayer::OnTakeDamage`.
DAMAGE_TAKE_FRAC: Final = 0.25
# (carried weight, maximum stamina) points of the theater's curve.
MAX_BY_WEIGHT: Final = tuple((float(w), _value(f"staminamaxbyweight/{w}")) for w in (60, 640))


def stamina_max(weight: Any) -> Any:
    """The full bar of a bot that carries `weight`: linear between the curve's points, flat outside them."""
    xp = jnp if isinstance(weight, jax.Array) else np
    bar = xp.interp(weight, xp.asarray([w for w, _ in MAX_BY_WEIGHT]), xp.asarray([s for _, s in MAX_BY_WEIGHT]))
    return xp.asarray(bar, xp.float32)


def step(stamina: Any, full: Any, sprinting: Any, *, dt: float) -> Any:
    """The stamina after `dt` seconds."""
    left = jnp.where(sprinting, jnp.maximum(stamina - SPRINT_TAKE * dt, 0.0), jnp.minimum(stamina + REGAIN * dt, full))
    return left.astype(jnp.float32)


def spent(stamina: Any, full: Any) -> Any:
    """The share of the full bar that is missing, which scales the recoil (`mapgen.sim.level0recoil.recoil_scale`)."""
    return jnp.clip(1.0 - stamina / full, 0.0, 1.0)


__all__ = ["DAMAGE_TAKE_FRAC", "JUMP_TAKE", "MAX_BY_WEIGHT", "REGAIN", "SPRINT_TAKE", "spent", "stamina_max", "step"]
