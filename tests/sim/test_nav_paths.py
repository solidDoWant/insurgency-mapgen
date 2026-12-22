"""The two paths of the nav reads, in groups of episodes and all at once, give the same ground and the same step. The
memory budget picks the path."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.level0env import EPISODE_AXES
from tests.sim.test_grouped_nav_reads import _all_at_once, _drawn, _state, _wiggled


@pytest.fixture(autouse=True, scope="module")
def _forget_drawn() -> Iterator[None]:
    yield
    _drawn.cache_clear()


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
