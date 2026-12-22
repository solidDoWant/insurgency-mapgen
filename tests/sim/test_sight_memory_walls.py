"""The target's remembered position follows only what the learner's eye line reaches through the walls."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.level0env import (
    EPISODE_AXES,
    Level0Config,
    Level0State,
    _in_sight,
    _observe,
    _remember,
    area_of,
    reset,
    seen_from,
)
from mapgen.sim.regions import RegionSource
from mapgen.sim.trainer import features
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_hull_clip import _yard as _flat_yard

SPACING = 96.0
# A short wall inside the first area, off the line between area centres, so area-level rays pass beside it.
WALL = (-30.0, -48.0, 0.0, -20.0, -10.0, 200.0)


def _yard() -> RegionSource:
    nav = _flat_yard("wall_coop").sim
    ground = (-200.0, -200.0, -20.0, 700.0, 700.0, 0.0)
    return RegionSource(nav, _box_mesh([ground, WALL]))


def _placed(learner: list[float], target: list[float]) -> Level0State:
    config = replace(
        Level0Config(batch=1, episode_seconds=3.0), region_sources={"wall_coop": _yard()}, region_count=1, held_out=()
    )
    state, _ = reset(jax.random.key(0), config)
    position = jnp.asarray([[learner, target]], jnp.float32)
    return state._replace(
        motors=state.motors._replace(position=position),
        seen_times=jnp.full_like(state.seen_times, jnp.nan),
    )


def _vm(fn: Any) -> Any:
    return jax.vmap(fn, in_axes=(EPISODE_AXES,))


def test_a_target_behind_a_wall_is_not_in_sight_though_its_area_is() -> None:
    state = _placed([-40.0, -30.0, 0.0], [90.0, -30.0, 0.0])
    areas = jax.vmap(
        lambda s: seen_from(s, area_of(s, s.motors.position[0]), s.motors.position[1]), in_axes=(EPISODE_AXES,)
    )(state)
    assert bool(areas[0])
    assert not bool(_vm(_in_sight)(state)[0])


def test_a_target_in_the_open_is_remembered_and_one_behind_a_wall_is_not() -> None:
    open_state = jax.vmap(_remember, in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)(
        _placed([-40.0, 30.0, 0.0], [90.0, 30.0, 0.0])
    )
    assert np.isfinite(np.asarray(open_state.seen_times)[0, 0])
    hidden = jax.vmap(_remember, in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)(
        _placed([-40.0, -30.0, 0.0], [90.0, -30.0, 0.0])
    )
    assert not np.isfinite(np.asarray(hidden.seen_times)[0, 0])


def _hidden_observation(live: list[float]) -> Any:
    """What the policy reads once the target, seen in the open, has gone to `live` and the learner behind the wall."""
    remember = jax.vmap(_remember, in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)
    state = remember(_placed([-40.0, 30.0, 0.0], [90.0, 30.0, 0.0]))
    position = (
        state.motors.position.at[:, 1]
        .set(jnp.asarray(live, jnp.float32))
        .at[:, 0]
        .set(jnp.asarray([-40.0, -30.0, 0.0]))
    )
    state = remember(state._replace(motors=state.motors._replace(position=position)))
    return jax.vmap(_observe, in_axes=(EPISODE_AXES,))(state)


def test_the_policy_input_does_not_change_with_a_hidden_targets_live_position() -> None:
    first = features(_hidden_observation([90.0, -30.0, 0.0]))
    second = features(_hidden_observation([60.0, -44.0, 0.0]))
    assert np.array_equal(np.asarray(first), np.asarray(second))
