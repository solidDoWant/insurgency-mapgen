"""A level-0 step works out the nav ground only for a batch that has an episode without a hull field.

The nav ground reads every link of the map for each bot. It was the largest part of a step's memory traffic,
and on regions with a collision mesh every episode moves as a hull, so the step threw all of it away. A callback
in the nav ground counts the times it runs, so this check needs no GPU or timer.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import pytest

from mapgen.sim import level0env
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step
from tests.sim.test_level0_device_loops import CONFIG as REGION_CONFIG

STEPS = 3


def _nav_ground_runs(config: Level0Config, monkeypatch: pytest.MonkeyPatch) -> int:
    runs: list[int] = []
    original = level0env.on_ground

    def counted(state: Any, point: Any) -> Any:
        jax.debug.callback(lambda: runs.append(1))
        return original(state, point)

    monkeypatch.setattr(level0env, "on_ground", counted)
    state, obs = reset(jax.random.key(0), config)
    stepper = jax.jit(step)
    for k in range(STEPS):
        result = stepper(state, scripted_policy(obs, jax.random.key(k)))
        state, obs = result.state, result.observation
    jax.block_until_ready(state)  # type: ignore[no-untyped-call]
    jax.effects_barrier()  # type: ignore[no-untyped-call]
    return len(runs)


def test_a_step_where_every_episode_has_a_hull_skips_the_nav_ground(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _nav_ground_runs(REGION_CONFIG, monkeypatch) == 0


def test_a_step_on_micro_maps_moves_on_the_nav_ground(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _nav_ground_runs(replace(REGION_CONFIG, region_sources=None, region_count=0), monkeypatch) > 0
