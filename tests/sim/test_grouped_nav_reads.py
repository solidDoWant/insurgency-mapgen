"""The nav reads run a group of episodes at a time (so their tables stay bounded) must give what one read over all
episodes at once gives, at a batch that is not a multiple of the group."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import hullfield, level0env, positionalexam
from mapgen.sim.level0env import EPISODE_AXES, Level0State, Observation
from tests.sim.test_positionalexam import _ledge_mesh, _training

BATCH = 13  # one group of 8 and a short group of 5
assert BATCH % level0env.NAV_GROUP != 0


@functools.cache
def _drawn(mesh: bool = False) -> tuple[Level0State, Observation]:
    """The first setups of the positional exam. Every test reads the same ones."""
    config = positionalexam.positional_config(
        _training(mesh=_ledge_mesh() if mesh else None, batch=BATCH, holdout=True)
    )
    kinds = jnp.arange(BATCH) % len(positionalexam.KINDS)
    state, obs = positionalexam.reset_kinds(jax.random.key(3), config, kinds)[:2]
    return state, obs


@pytest.fixture(autouse=True, scope="module")
def _forget_drawn() -> Iterator[None]:
    yield
    _drawn.cache_clear()


def _state(mesh: bool = False) -> Level0State:
    return _drawn(mesh)[0]


def _all_at_once(fn: Callable[..., jax.Array], state: Level0State, *rows: jax.Array) -> jax.Array:
    def one(index: jax.Array) -> jax.Array:
        return fn(level0env.episode_leaves(lambda a: a[index], state), *(r[index] for r in rows))

    return jax.jit(jax.vmap(one))(jnp.arange(rows[0].shape[0]))


def _wiggled(state: Level0State, key: int) -> jax.Array:
    """24 random points per episode across the map's extent, some off the ground, so the read has both answers."""
    low, high = jnp.asarray([-50.0, -90.0, -30.0]), jnp.asarray([700.0, 90.0, 110.0])
    return jax.random.uniform(jax.random.key(key), (BATCH, 24, 3), minval=low, maxval=high)


def _any_areas(state: Level0State, key: int) -> jax.Array:
    """A random area of the episode's map for each of 24 points, so some pairs see each other and some do not."""
    return jax.random.randint(jax.random.key(key), (BATCH, 24), 0, state.area_count[:, None])


def test_grouped_sight_reads_match_one_read_over_all_episodes() -> None:
    state = _state()
    points = _wiggled(state, 1)
    areas = _any_areas(state, 11)

    def sees(ep: Level0State, a: jax.Array, p: jax.Array) -> jax.Array:
        return jax.vmap(lambda a_, p_: level0env.seen_from(ep, a_, p_))(a, p)

    grouped = jax.jit(functools.partial(positionalexam.per_episode_group, sees))(state, areas, points)
    assert np.array_equal(np.asarray(grouped), np.asarray(_all_at_once(sees, state, areas, points)))
    assert 0 < int(np.asarray(grouped).sum()) < grouped.size


def test_grouped_peekable_matches_the_all_at_once_reading() -> None:
    state = _state()
    opening = state.route[:, 0]
    target = state.motors.position[:, level0env.TARGET]
    areas = jax.jit(jax.vmap(level0env.area_of, in_axes=(EPISODE_AXES, 0)))(state, target)
    expected = _all_at_once(level0env.seen_from, state, areas, opening)
    far = jnp.linalg.norm((opening - target)[:, :2], axis=-1) >= positionalexam.MIN_RANGE
    wanted = expected & far & jax.jit(positionalexam.standing)(state, state.motors.position[:, 0])
    assert np.array_equal(np.asarray(jax.jit(positionalexam.peekable)(state)), np.asarray(wanted))


def test_grouped_route_sight_matches_the_all_at_once_reading() -> None:
    state = _state()
    starts = _wiggled(state, 2)
    goals = _wiggled(state, 3)
    areas = _any_areas(state, 12)
    shares = jnp.asarray(positionalexam.ROUTE_SAMPLES, jnp.float32)

    def line(ep: Level0State, ar: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
        def one(ar_: jax.Array, a_: jax.Array, b_: jax.Array) -> jax.Array:
            pts = a_ + shares[:, None] * (b_ - a_)
            return jax.vmap(lambda p: level0env.seen_from(ep, ar_, p))(pts)

        return jax.vmap(one)(ar, a, b)

    expected = _all_at_once(line, state, areas, starts, goals)
    grouped = jax.jit(positionalexam._line_seen)(state, areas, starts, goals)
    assert np.array_equal(np.asarray(grouped), np.asarray(expected))
    assert 0 < int(np.asarray(grouped).sum()) < grouped.size


@pytest.mark.parametrize("mesh", [False, True])
def test_grouped_standing_matches_the_all_at_once_reading(mesh: bool) -> None:
    state = _state(mesh)
    points = _wiggled(state, 4)

    def on_nav(ep: Level0State, pts: jax.Array) -> jax.Array:
        return jax.vmap(lambda p: jnp.abs(level0env.on_ground(ep, p)[2] - p[2]) <= level0env.STEP_HEIGHT)(pts)

    def on_mesh(ep: Level0State, pts: jax.Array) -> jax.Array:
        grid = (ep.hull_heights, None, ep.hull_origin, ep.map_id)
        return jax.vmap(lambda p: hullfield.stands_at(grid, p, hullfield.STANCE_HEIGHTS[0]))(pts)

    expected = _all_at_once(on_mesh if mesh else on_nav, state, points)
    assert bool(np.asarray(state.has_hull).all()) == mesh
    grouped = jax.jit(positionalexam.standing)(state, points)
    assert np.array_equal(np.asarray(grouped), np.asarray(expected))
    assert 0 < int(np.asarray(grouped).sum()) < grouped.size
