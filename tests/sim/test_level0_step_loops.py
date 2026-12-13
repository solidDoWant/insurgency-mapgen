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


def _config(environment: Any, episodes: int, folder: Path) -> Any:
    train = TrainConfig(
        hidden=8,
        rollout_episodes=episodes,
        exam_episodes=episodes,
        episode_seconds=1.0,
        bc_steps=1,
        ppo_iterations=2,
        ppo_epochs=1,
    )
    return environment(train, folder).trainer.env


def _whiles(config: Any) -> int:
    state, obs = level0env.reset(jax.random.key(0), config)
    action = level0env.scripted_policy(obs, jax.random.key(1))
    jax.clear_caches()  # type: ignore[no-untyped-call]  # the nav budget is read when the step is traced
    program = jax.jit(level0env.step).trace(state, action).lower(lowering_platforms=("cuda",)).as_text()
    return int(program.count("stablehlo.while"))


TRAINING_BATCH = 1024

ENVIRONMENTS = pytest.mark.parametrize(
    "environment",
    [lambda c, _: aimstage.AimEnvironment(c), movementstage.MovementEnvironment],
    ids=["aim", "movement"],
)


@ENVIRONMENTS
def test_a_level0_step_of_one_nav_group_runs_no_loop_on_the_device(environment: Any, tmp_path: Path) -> None:
    assert _whiles(_config(environment, level0env.NAV_GROUP, tmp_path)) == 0


@ENVIRONMENTS
def test_a_training_sized_level0_step_runs_no_loop_on_the_device(environment: Any, tmp_path: Path) -> None:
    assert _whiles(_config(environment, TRAINING_BATCH, tmp_path)) == 0


@ENVIRONMENTS
def test_a_step_over_the_nav_budget_loops_only_over_groups_of_nav_reads(
    environment: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The exception: the nav ground read builds an area x link array for every bot, and on the biggest maps all
    # episodes at once do not fit in memory, so episodes go a group at a time. The loop is that `map`, once for each
    # of the two bot counts (learner only, learner and target). Any other loop in the step adds to this count.
    monkeypatch.setattr(level0env, "NAV_BUDGET_BYTES", 1)
    assert _whiles(_config(environment, TRAINING_BATCH, tmp_path)) == 2


def test_the_nav_read_is_grouped_only_above_the_memory_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    batch, bots, areas, links = 1024, 2, 256, 21
    table = batch * bots * areas * links * level0env.NAV_BYTES_PER_LINK
    monkeypatch.setattr(level0env, "NAV_BUDGET_BYTES", table)
    assert not level0env.nav_read_is_grouped(batch, bots, areas, links)
    monkeypatch.setattr(level0env, "NAV_BUDGET_BYTES", table - 1)
    assert level0env.nav_read_is_grouped(batch, bots, areas, links)
    # One group never loops, whatever the budget.
    assert not level0env.nav_read_is_grouped(level0env.NAV_GROUP, bots, areas, links)
