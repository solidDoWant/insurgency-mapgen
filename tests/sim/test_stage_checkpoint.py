"""A saved checkpoint of each stage starts the next run from the same weights, and a training step runs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import aimstage, positionalstage, shootstage
from mapgen.sim.rehearsal import mix_episodes
from mapgen.sim.trainer import TrainConfig
from tests.sim import test_aimexam, test_grenadeexam, test_shootexam

STEP_CONFIG = TrainConfig(
    hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, bc_steps=1, ppo_iterations=2, ppo_epochs=1
)


@pytest.mark.parametrize(
    "environment",
    [test_aimexam._environment, test_shootexam._environment, test_grenadeexam._environment],
    ids=["aim", "shoot", "grenade"],
)
def test_a_saved_checkpoint_starts_the_next_run(environment: Callable[[], Any]) -> None:
    env = environment()
    state = env.step(env.start(None), 0)
    assert state.step == 1
    again = env.start(env.save(state))
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(np.array_equal(a, b)), again.params, state.params))


@pytest.mark.parametrize(
    "environment", [aimstage.AimEnvironment, shootstage.MoveAndShootEnvironment, positionalstage.PositionalEnvironment]
)
def test_a_stage_makes_its_episodes_in_one_compiled_call(environment: Callable[[TrainConfig], Any]) -> None:
    env = environment(STEP_CONFIG)
    env.start(None)
    traced = jax.make_jaxpr(lambda k: mix_episodes(env, env.rehearsed, env.rehearsal_share, k))(jax.random.key(0))
    # Run op by op on the host, the reset is hundreds of equations; compiled, it is one.
    assert [e.primitive.name for e in traced.jaxpr.eqns] == ["jit"]
