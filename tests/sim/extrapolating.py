"""An ideal extrapolating level-0 aimer, used to show how much lead the motor and the lagged view allow."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from mapgen.sim.jaxmotor import IntentArrays, idle_intents, look_at
from mapgen.sim.level0env import TARGET, Observation, Policy

DT = 0.1


def extrapolating_policy(look_ahead: float = 0.0) -> Policy:
    """Aims at where the target is now, `look_ahead` seconds later: the lagged sighting plus the lagged
    velocity times (tracking lag + look-ahead). It asks to turn the whole way (the motor clips the request to
    its per-tick limit) and fires like the scripted controller. The observed velocity is
    relative to the bot's own, and is used as it is."""

    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        batch = obs.time.shape[0]
        lag = obs.knobs[:, 2:3]
        predicted = obs.target_seen + obs.target_velocity * (lag + look_ahead)
        yaw, pitch = jax.vmap(look_at)(obs.position, predicted)
        change = jnp.stack([(yaw - obs.yaw + 180.0) % 360.0 - 180.0, pitch - obs.pitch], axis=-1)
        return idle_intents(batch)._replace(
            has_move_point=jnp.ones(batch, jnp.bool_),
            move_point=obs.waypoint,
            aim_at=jnp.full(batch, TARGET, jnp.int32),
            fire=jnp.ones(batch, jnp.bool_),
            view_change=change.astype(jnp.float32),
        )

    return policy
