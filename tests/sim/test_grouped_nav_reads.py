"""The nav reads run a group of episodes at a time (so their tables stay bounded) must give what one read over all
episodes at once gives, at a batch that is not a multiple of the group."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from typing import Any, cast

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


@pytest.mark.parametrize("budget", [1, 2**62], ids=["grouped", "all_at_once"])
def test_each_nav_path_matches_the_all_at_once_reading(
    budget: int, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(level0env, "NAV_BUDGET_BYTES", budget)
    state = _state()
    action = jax.tree.map(lambda x: jnp.zeros((x.shape[0], *x.shape[2:]), x.dtype), state.history)
    action = jax.tree.map(lambda x: x + 1, action)
    motion = jax.jit(jax.vmap(level0env._motor_phase, in_axes=(EPISODE_AXES, 0)))(state, action)
    spread = _wiggled(state, 5)
    shifted = motion._replace(
        learner=motion.learner._replace(position=spread[:, 0]), target=motion.target._replace(position=spread[:, 1])
    )
    assert state.bot_collision is None
    assert not np.asarray(state.has_hull).any()
    with caplog.at_level("INFO", logger=level0env.logger.name):
        # A function of its own per budget: the budget is read when the program is traced.
        grouped = jax.jit(lambda s, m: level0env._ground_batch(s, m)[0])(state, shifted)
    assert ("in groups" in caplog.text) == (budget == 1)
    assert ("all at once" in caplog.text) == (budget != 1)
    ends = jnp.stack([shifted.learner.position, shifted.target.position], axis=1)
    whole = _all_at_once(lambda ep, pts: jax.vmap(lambda p: level0env.on_ground(ep, p))(pts), state, ends)
    np.testing.assert_allclose(np.asarray(grouped), np.asarray(whole), rtol=1e-6, atol=1e-4)
    assert not np.array_equal(np.asarray(grouped), np.asarray(ends))


def test_a_step_gives_the_same_places_and_falls_on_either_nav_path(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    state, first_obs = _drawn()
    policy = jax.jit(level0env.scripted_policy)
    played = {}
    for budget in (1, 2**62):
        monkeypatch.setattr(level0env, "NAV_BUDGET_BYTES", budget)
        cast("Any", level0env._step_batch).clear_cache()  # the budget is read when the step is traced
        caplog.clear()
        current, obs = state, first_obs
        trail = []
        for k in range(4):
            action = policy(obs, jax.random.key(k))
            with caplog.at_level("INFO", logger=level0env.logger.name):
                result = level0env.step(current, action)
            current, obs = result.state, result.observation
            trail.append((np.asarray(current.motors.position), np.asarray(result.info.fell)))
        played[budget] = trail
        assert ("in groups" in caplog.text) == (budget == 1)
        assert ("all at once" in caplog.text) == (budget != 1)
    cast("Any", level0env._step_batch).clear_cache()  # no later test plays the patched budget
    for (grouped_at, grouped_fell), (whole_at, whole_fell) in zip(played[1], played[2**62], strict=True):
        np.testing.assert_allclose(grouped_at, whole_at, rtol=1e-6, atol=1e-4)
        assert np.array_equal(grouped_fell, whole_fell)
    assert not np.array_equal(played[1][0][0], np.asarray(state.motors.position))
