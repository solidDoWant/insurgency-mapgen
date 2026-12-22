"""A round of level 0 hits only along an open line from eye to eye, at the places after the move."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env
from mapgen.sim.hullfield import hull_sight
from mapgen.sim.jaxmotor import EYE_HEIGHT
from tests.sim import parity_world as world

# The plateau's edge hides a bot on the floor from one that stands back on the plateau.
UP = (48.0, 48.0, world.PLATEAU)
EYE = np.asarray((0.0, 0.0, EYE_HEIGHT), np.float32)
# The target stands in the open until the gun is ready and the learner knows it, then steps back below the edge.
OPEN, BACK = 12, 16
PATH = np.asarray([[460.0 - 20.0 * max(k - OPEN, 0), 48.0, 0.0] for k in range(OPEN + BACK)], np.float32)


def test_a_hit_needs_an_open_line_between_the_eyes() -> None:
    # Every area of the yard sees every other one, so only the line from eye to eye hides the target.
    source = world.yard(sees=True)
    field = world.field_of(source)
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    config = level0env.Level0Config(
        batch=2,
        episode_seconds=12.0,
        knob_ranges=world.GUN_NO_ERROR,
        guns="full",
        target_health=True,
        region_sources={"parity_coop": source},
        region_count=1,
        held_out=(),
    )
    start = level0env.reset(jax.random.key(3), config)
    full = jnp.full(2, 1e6, jnp.float32)

    def play(now: Any, place: jax.Array) -> tuple[Any, Any]:
        """One step from the learner at `UP` that aims at the target at `place` and holds its trigger."""
        state, obs = now
        motors, way = state.motors, place - jnp.asarray(UP)
        yaw = jnp.degrees(jnp.arctan2(way[1], way[0]))
        pitch = jnp.degrees(jnp.arctan2(way[2], jnp.hypot(way[0], way[1])))
        state = state._replace(
            motors=motors._replace(
                position=jnp.broadcast_to(jnp.stack([jnp.asarray(UP), place]), (2, 2, 3)),
                yaw=motors.yaw.at[:, 0].set(yaw),
                pitch=motors.pitch.at[:, 0].set(pitch),
                reaction_time=jnp.zeros_like(motors.reaction_time),
            ),
            steps=jnp.full_like(state.steps, len(PATH) + 1),
            target_health=full,
            has_target=jnp.ones_like(state.has_target),
            gun_unlimited=jnp.ones_like(state.gun_unlimited),
        )
        action = level0env.scripted_policy(obs, jax.random.key(0))._replace(
            fire=jnp.ones(2, jnp.bool_),
            aim_at=jnp.full(2, level0env.TARGET, jnp.int32),
            view_change=jnp.zeros((2, 2), jnp.float32),
            has_move_point=jnp.zeros(2, jnp.bool_),
            move_to=jnp.full(2, -1, jnp.int32),
            crouch=jnp.zeros(2, jnp.bool_),
        )
        result = level0env.step(state, action)
        return (result.state, result.observation), (
            result.state.target_health < full,
            result.state.motors.position,
        )

    _, (hit, places) = jax.jit(lambda now: jax.lax.scan(play, now, jnp.asarray(PATH)))((start[0], start[1]))
    free = jax.vmap(lambda pair: hull_sight(grid, pair[0], pair[1]))(places.reshape(-1, 2, 3) + EYE)
    hit, free = np.asarray(hit).reshape(-1), np.asarray(free)
    assert 0 < free.sum() < len(free)
    assert hit.any()
    assert not (hit & ~free).any()
