"""A level-0 step runs no loop on the device.

On a GPU each pass of a device loop sends its condition to the host, and the step runs in every tick of every
rollout, so one loop in it costs several host round trips a tick. The step lowered for the GPU shows a loop as a
`while`, and lowering needs no GPU, so this check needs neither a GPU nor a timer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import pytest

from mapgen.sim import aimstage, level0env, movementstage
from mapgen.sim.trainer import TrainConfig

CONFIG = TrainConfig(
    hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, bc_steps=1, ppo_iterations=2, ppo_epochs=1
)


@pytest.mark.parametrize(
    "environment",
    [lambda _: aimstage.AimEnvironment(CONFIG), lambda folder: movementstage.MovementEnvironment(CONFIG, folder)],
    ids=["aim", "movement"],
)
def test_a_level0_step_runs_no_loop_on_the_device(environment: Any, tmp_path: Path) -> None:
    config = environment(tmp_path).trainer.env
    state, obs = level0env.reset(jax.random.key(0), config)
    action = level0env.scripted_policy(obs, jax.random.key(1))
    program = jax.jit(level0env.step).trace(state, action).lower(lowering_platforms=("cuda",)).as_text()
    assert "stablehlo.while" not in program
