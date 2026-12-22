"""The target's eye must have a clear line to the bot's eye for the bot to count as exposed, on every map."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.hullfield import pack_fields
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import Level0Config, Level0State, reset, step
from tests.sim.test_hullfield import _field

SMALL = Level0Config(batch=4, episode_seconds=1.0, map_seeds=2)


def _walled(wall: bool) -> Level0State:
    """Episodes on a micro-map (every area sees every other) with a hull field that has a wall, 200 units high,
    between x -100 and x 100, or none. The target stands at x -100 and the bot at x 100."""
    state, _ = reset(jax.random.key(0), SMALL)
    field = _field((-10.0, -200.0, 0.0, 10.0, 200.0, 200.0)) if wall else _field()
    heights, corners = pack_fields(field.floors[None], field.free[None], np.asarray(field.origin, np.float32)[None])
    assert field.sight is not None
    batch = SMALL.batch
    position = state.motors.position
    position = position.at[:, 0].set(jnp.array([100.0, 0.0, 0.0])).at[:, 1].set(jnp.array([-100.0, 0.0, 0.0]))
    return state._replace(
        motors=state.motors._replace(position=position),
        hull_heights=jnp.asarray(heights),
        hull_origin=jnp.broadcast_to(jnp.asarray(corners[0]), (batch, *corners[0].shape)),
        sight_solid=jnp.asarray(field.sight.solid[None]),
        sight_origin=jnp.tile(jnp.asarray(field.sight.origin), (batch, 1)),
        has_hull=jnp.ones(batch, jnp.bool_),
        map_id=jnp.zeros(batch, jnp.int32),
        visible=jnp.ones_like(state.visible),
        sight=jnp.ones_like(state.sight),
    )


def _exposed(state: Level0State) -> np.ndarray:
    return np.asarray(step(state, idle_intents(SMALL.batch)).info.exposed)


def test_a_bot_behind_a_wall_in_an_area_the_target_area_sees_is_not_exposed() -> None:
    assert not _exposed(_walled(wall=True)).any()


def test_a_bot_with_a_clear_eye_line_is_exposed() -> None:
    assert _exposed(_walled(wall=False)).all()
