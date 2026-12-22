"""The first training step of every stage of the run configurations in `trainer/` builds: JAX traces its programs.

No landing runs these configurations, so a type error in one of their combinations would show only in a training run.
The large programs are traced and not compiled (`tests.sim.trace_only`), so nothing here checks a value.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax
import pytest

from mapgen.sim import level1trainer
from mapgen.sim.curriculum import LEVEL0_GRENADES, LEVEL0_MOVE_AND_SHOOT, LEVEL0_MOVEMENT, LEVEL0_POSITIONAL
from mapgen.sim.level2stage import LEVEL2
from mapgen.sim.rehearsal import mix_episodes, rehearsal_counts
from tests.sim import test_grenadeexam
from tests.sim.run_configs import LEVEL0, STAGES0, STAGES1, level0_stages, level1_stage, level2_stage
from tests.sim.trace_only import trace_only


def test_every_stage_that_a_level0_run_can_train_is_traced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(STAGES0) == set(level0_stages(tmp_path, monkeypatch))


@pytest.mark.parametrize("name", STAGES0)
def test_a_level0_stage_traces(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = level0_stages(tmp_path, monkeypatch)[name]
    if name == LEVEL0_GRENADES.name:  # the fixture map has nothing to throw over
        walled = test_grenadeexam._config(test_grenadeexam.FLOOR, test_grenadeexam.WALL)
        env.train_config = dataclasses.replace(
            env.train_config, fixed_maps=walled.fixed_maps, region_sources=walled.region_sources
        )
    with trace_only():
        env.step(env.start(None), 0)


def test_the_bots_can_slide_in_the_stages_where_they_move_on_an_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    envs = level0_stages(tmp_path, monkeypatch)
    played = {name: env.episode_config() for name, env in envs.items() if hasattr(env, "episode_config")}
    assert {name for name, config in played.items() if config.stage.features.slide} == {
        LEVEL0_MOVEMENT.name,
        LEVEL0_MOVE_AND_SHOOT.name,
        LEVEL0_POSITIONAL.name,
    }


def test_a_level0_stage_traces_with_the_earlier_stages_in_its_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    envs = level0_stages(tmp_path, monkeypatch, rollout_episodes=64)
    env = envs[LEVEL0_POSITIONAL.name]
    earlier = [envs[n] for n in STAGES0[: STAGES0.index(LEVEL0_POSITIONAL.name)] if hasattr(envs[n], "draw_episodes")]
    env.rehearse_with(LEVEL0.rehearsal_share, earlier)
    assert env.episode_counts(env.episode_config().batch) == [64 // 4 // len(earlier)] * len(earlier)
    with trace_only():
        env.step(env.start(None), 0)


@pytest.mark.parametrize("name", STAGES0[1:])
def test_a_level0_stage_shares_a_batch_with_every_earlier_stage(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`mix_episodes` refuses parts whose shared tables or fields differ in shape. No episode is played."""
    envs = level0_stages(tmp_path, monkeypatch, rollout_episodes=64)
    env = envs[name]
    if not hasattr(env, "rehearse_with"):
        pytest.skip("this stage rehearses no other")
    earlier = [envs[n] for n in STAGES0[: STAGES0.index(name)] if hasattr(envs[n], "draw_episodes")]
    counts = rehearsal_counts(env.episode_config().batch, LEVEL0.rehearsal_share, len(earlier))
    assert min(counts) > 0
    with trace_only():
        state, _, _ = mix_episodes(env, earlier, LEVEL0.rehearsal_share, jax.random.key(0))
    assert state.step.shape == (env.episode_config().batch,)


@pytest.mark.parametrize("name", STAGES1)
def test_a_level1_stage_traces(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sim, small, one, tables_for = level1_stage(name, monkeypatch)
    with trace_only():
        level1trainer.train([sim], small, one, tables_for=tables_for)


@pytest.mark.parametrize("name", [s.name for s in LEVEL2])
def test_a_level2_stage_traces(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = level2_stage(name, tmp_path, monkeypatch)
    with trace_only():
        env.step(env.start(None), 0)
