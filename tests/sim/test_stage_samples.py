"""Every stage environment reports the samples of its last call only, so the curriculum trainer can log a rate."""

from __future__ import annotations

from typing import Any

import pytest

from mapgen.sim import aimstage, positionalstage, shootstage
from mapgen.sim.trainer import TrainConfig

CONFIG = TrainConfig(
    hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, bc_steps=1, ppo_iterations=2, ppo_epochs=1
)


@pytest.mark.parametrize(
    "environment", [aimstage.AimEnvironment, shootstage.MoveAndShootEnvironment, positionalstage.PositionalEnvironment]
)
def test_a_ppo_stage_reports_each_calls_samples_not_a_running_total(environment: Any) -> None:
    env = environment(CONFIG)
    state = env.start(None)
    ceiling = env.train_config.batch * env.train_config.steps  # at most one sample per episode and tick
    counted = []
    for step in range(3):
        state = env.step(state, step)
        counted.append(int(env.samples))
    assert all(0 < n <= ceiling for n in counted)
