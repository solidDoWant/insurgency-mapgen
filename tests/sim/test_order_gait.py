"""The gait and the stance are the order's: the motor applies them in level 0's own environment as under level 1."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0order
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import Level0Config, reset, step, with_order
from mapgen.sim.movement import RUN_SPEED, WALK_SPEED

CONFIG = Level0Config(batch=4, episode_seconds=6.0, map_seeds=1, orders=True, order_stage="movement")
FAR = jnp.asarray([4000.0, 0.0, 0.0], jnp.float32)


def _ordered_speed_after(order_changes: dict[str, Any], steps: int = 25) -> np.ndarray[Any, Any]:
    """The learner's ground speed at the end of `steps` steps with a policy that always heads far away, under an
    order with `order_changes` set (the same for every episode)."""
    state, obs = reset(jax.random.key(1), CONFIG)
    batch = CONFIG.batch
    order = state.order._replace(
        **{
            name: jnp.full(batch, value, jnp.asarray(getattr(state.order, name)).dtype)
            for name, value in order_changes.items()
        }
    )
    state = with_order(state, order)
    for _ in range(steps):
        # The policy asks for nothing about the speed: it never writes the speed or the stance.
        intents = idle_intents(batch)._replace(has_move_point=jnp.ones(batch, jnp.bool_), move_point=obs.position + FAR)
        result = step(state, intents)
        state, obs = result.state, result.observation
    return np.asarray(jnp.linalg.norm(obs.velocity[..., :2], axis=-1))


def test_a_walk_order_caps_the_bot_at_the_walk_speed_and_a_run_order_does_not() -> None:
    walking = _ordered_speed_after({"speed": WALK_SPEED, "crouch": False, "prone": False})
    running = _ordered_speed_after({"speed": RUN_SPEED, "crouch": False, "prone": False})
    assert float(walking.max()) <= WALK_SPEED + 1.0
    # Some episodes may have stopped at the goal; the others walk at the cap.
    assert float(walking.max()) > WALK_SPEED - 1.0
    assert float(running.max()) > WALK_SPEED + 20.0


def test_a_crouch_order_crouches_the_bot_in_training() -> None:
    state, obs = reset(jax.random.key(1), CONFIG)
    batch = CONFIG.batch
    ordered = state.order._replace(crouch=jnp.ones(batch, jnp.bool_), prone=jnp.zeros(batch, jnp.bool_))
    state = with_order(state, ordered)
    for _ in range(40):
        result = step(state, idle_intents(batch))
        state, obs = result.state, result.observation
    assert bool(np.all(np.asarray(obs.crouched)))
    standing = with_order(state, state.order._replace(crouch=jnp.zeros(batch, jnp.bool_)))
    for _ in range(40):
        result = step(standing, idle_intents(batch))
        standing, obs = result.state, result.observation
    assert not bool(np.any(np.asarray(obs.crouched)))


def test_the_gait_fields_are_the_orders_speed_stance_and_fire_mode() -> None:
    order = level0order.Order(**dict.fromkeys(level0order.Order._fields))._replace(
        speed=jnp.float32(WALK_SPEED), crouch=jnp.bool_(True), fire_mode=jnp.int32(2)
    )
    fields = level0order.gait_fields(order)
    assert float(fields["speed"]) == WALK_SPEED
    assert bool(fields["crouch"])
    assert int(fields["fire_mode"]) == 2
