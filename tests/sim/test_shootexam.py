"""The move-and-shoot sub-stage: its exam against a stronger and a weaker controller, and a seeded smoke run."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import shootexam, shootstage
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, Policy, scripted_policy
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_regions import HELD, NAMES, _sources

STEP = 0.1


def _training() -> Level0Config:
    config = Level0Config(batch=8, episode_seconds=3.0, region_sources=_sources(*NAMES), region_count=6)
    return replace(config, held_out=tuple(HELD))


def _never_fires(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_policy(obs, key)._replace(fire=jnp.zeros(obs.time.shape[0], jnp.bool_))


def _stands_still(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_policy(obs, key)._replace(has_move_point=jnp.zeros(obs.time.shape[0], jnp.bool_))


def _stands_still_firing_half_the_time(obs: Observation, key: jax.Array) -> IntentArrays:
    # Fires on every other step only: weaker than a bot that walks its route and fires every step, even though a
    # walking bot turns no faster than the sprint limit.
    fire = jnp.round(obs.time / STEP).astype(jnp.int32) % 2 == 0
    return _stands_still(obs, key)._replace(fire=fire)


def _exam(policy: Policy, benchmark: Policy, warm_start: Policy) -> dict[str, Any]:
    return shootexam.run(policy, benchmark=benchmark, warm_start=warm_start, training=_training(), batch=16)


def test_the_exam_passes_a_stronger_controller() -> None:
    assert _exam(scripted_policy, _stands_still_firing_half_the_time, _never_fires)["passed"]


def test_the_exam_fails_the_scripted_controller_against_itself() -> None:
    report = _exam(scripted_policy, scripted_policy, scripted_policy)
    assert not report["passed"]
    assert not report["beats_warm_start"]


def test_the_exam_fails_a_controller_that_strays_from_the_route() -> None:
    report = _exam(_stands_still, scripted_policy, _never_fires)
    assert not report["passed"]
    assert not all(report["near_benchmark"].values())


def test_the_exam_is_the_same_bytes_twice() -> None:
    first = _exam(scripted_policy, _stands_still, _never_fires)
    second = _exam(scripted_policy, _stands_still, _never_fires)
    assert first == second


def _environment() -> shootstage.MoveAndShootEnvironment:
    config = TrainConfig(
        hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, bc_steps=1, ppo_iterations=2, ppo_epochs=1
    )
    return shootstage.MoveAndShootEnvironment(config)


def test_the_smoke_run_gives_the_same_checkpoint_and_exam_for_a_seed() -> None:
    def run() -> tuple[bytes, dict[str, Any]]:
        env = _environment()
        state = env.start(None)
        for step in range(2):
            state = env.step(state, step)
        return env.save(state), env.exam(state)

    first, second = run(), run()
    assert first == second
    assert {"path_error", "hit_rate", "return"} <= set(first[1]["holdout"]["policy"])
    assert "spread" in first[1]["training"]


def test_a_saved_checkpoint_starts_the_next_run() -> None:
    env = _environment()
    state = env.step(env.start(None), 0)
    again = env.start(env.save(state))
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(np.array_equal(a, b)), again.params, state.params))
