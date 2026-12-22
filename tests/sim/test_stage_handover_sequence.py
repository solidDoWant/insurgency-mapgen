"""The hand-over over the stages the level-0 curriculum builds, with the switches of the gate run's config
(`trainer/config.yaml`) and tiny sizes: each stage loads the checkpoint of the one before it, warms its critic, takes
one PPO step, runs its exam and saves."""

from __future__ import annotations

import gc
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import trainer as trainer_module
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.rehearsal import ppo_on_mix, stopped_rising, warm_pending_critic
from mapgen.sim.shootstage import MoveAndShootEnvironment
from mapgen.sim.skillsources import LEVEL0_SOURCES, starts_group
from mapgen.sim.trainer import TrainConfig, features, level0_checkpoint, read_config
from tests.conftest import trim_heap

GATE_CONFIG = Path(__file__).parents[2] / "trainer" / "config.yaml"
TINY = {
    "hidden": 8,
    # The least that still gives each of the three earlier stages an episode at the gate's rehearsal share.
    "rollout_episodes": 12,
    "exam_episodes": 4,
    "episode_seconds": 1.0,
    "ppo_iterations": 2,
    "aim_iterations": 2,
    "shoot_iterations": 2,
    "positional_iterations": 2,
}


def gate_config() -> TrainConfig:
    """The gate run's config with sizes small enough for CPU JAX; every switch is the gate's."""
    return read_config(GATE_CONFIG).model_copy(update=TINY)


def _free_programs() -> None:
    """Drop the programs a stage compiled. Kept over the whole sequence they fill a CI pod's memory."""
    jax.clear_caches()  # type: ignore[no-untyped-call]
    gc.collect()
    trim_heap()


def _leave_out_the_scripted_bots(env: Any) -> None:
    """Give the exam of `env` an empty score for the scripted bots it compares with. They read nothing a hand-over
    passes on, and compiling their games takes most of an exam's time here."""
    for split in ("training", "holdout"):
        env._scripted.get(split, dict)


def _actor_outputs(env: Any, params: Any, obs: Any) -> tuple[np.ndarray, np.ndarray]:
    x = features(obs, env.config.senses)
    mean, logits, _, _ = env.trainer._apply(params, x)
    return np.asarray(mean), np.asarray(logits)


def _explained_variance(env: Any, params: Any, key: Any) -> float:
    """The explained variance of the critic in `params` on a batch of `env`'s own episodes alone."""
    alone = SimpleNamespace(
        rehearsed=(), rehearsal_share=0.0, episode_config=env.episode_config, draw_episodes=env.draw_episodes
    )
    opt = env.trainer.ppo_optimizer.init(params)
    _, _, logged = ppo_on_mix(alone, env.trainer, params, opt, key, iteration=0, critic_only=True)
    return float(logged["explained_variance"])


def _log_std(params: Any) -> np.ndarray:
    return np.asarray(params["params"]["log_std"])


@pytest.fixture(scope="module")
def sequence(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    config = gate_config()
    movement = MovementEnvironment(config, tmp_path_factory.mktemp("movement"))
    stages: list[Any] = [
        movement,
        AimEnvironment(config),
        MoveAndShootEnvironment(config),
        PositionalEnvironment(config),
    ]
    saved = movement.save(movement.start(None))
    done: list[Any] = [movement]
    records: list[dict[str, Any]] = [{"env": movement, "saved": saved, "previous": None}]
    for env in stages[1:]:
        env.rehearse_with(config.rehearsal_share, done)
        # Every earlier stage is a source of the mix, or the critic is not tested on it.
        counts = env.episode_counts(config.rollout_episodes)
        assert len(counts) == len(done)
        assert min(counts) >= 1
        state = env.start(saved)
        assert state.step == 0
        key = jax.random.key(7)
        obs = env.draw_episodes(key, env.episode_config())[1]
        # What the stage before computes with its own network, so a load that changes the actor shows.
        carried = done[-1].trainer.params_from_bytes(level0_checkpoint(saved))
        before = _actor_outputs(done[-1], carried, obs)
        at_load = _actor_outputs(env, state.params, obs)
        warmed = warm_pending_critic(env, state, key)
        after_warm_up = _actor_outputs(env, warmed.params, obs)
        stepped = env.step(warmed, 0)
        _leave_out_the_scripted_bots(env)
        exam = env.exam(stepped)
        previous = saved
        saved = env.save(stepped)
        records.append(
            {
                "env": env,
                "saved": saved,
                "previous": previous,
                "before": before,
                "at_load": at_load,
                "after_warm_up": after_warm_up,
                "after_step": _actor_outputs(env, stepped.params, obs),
                "warm_history": env.warm_history,
                "carried_log_std": _log_std(carried),
                "start_log_std": _log_std(state.params),
                "exam": exam,
            }
        )
        done.append(env)
        _free_programs()
    return records


def test_each_stage_keeps_the_actor_it_loads_while_the_critic_warms(sequence: list[dict[str, Any]]) -> None:
    for record in sequence[1:]:
        for name in ("at_load", "after_warm_up"):
            for want, got in zip(record["before"], record[name], strict=True):
                np.testing.assert_array_equal(got, want)


def test_each_stage_trains_the_actor_after_the_warm_up(sequence: list[dict[str, Any]]) -> None:
    for record in sequence[1:]:
        assert not np.array_equal(record["after_step"][0], record["after_warm_up"][0])


def test_the_first_stage_of_a_group_starts_with_the_initial_noise(sequence: list[dict[str, Any]]) -> None:
    initial = gate_config().initial_log_std
    for record in sequence[2:]:  # the movement stage here saves its untrained noise, which is the initial one
        assert not np.allclose(record["carried_log_std"], initial, atol=1e-6)
        np.testing.assert_allclose(record["start_log_std"], initial)


def test_a_later_stage_of_a_group_keeps_the_noise_it_loads(
    sequence: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    one_group = tuple(replace(s, group="aim") if s.name == "move-and-shoot" else s for s in LEVEL0_SOURCES)
    monkeypatch.setattr(trainer_module, "starts_group", partial(starts_group, sources=one_group))
    record = sequence[2]
    start = trainer_module.stage_start(record["env"].trainer, "shoot", record["previous"])
    np.testing.assert_array_equal(_log_std(start.params), record["carried_log_std"])


def test_each_stage_warms_its_critic_until_the_explained_variance_stops_rising(sequence: list[dict[str, Any]]) -> None:
    for record in sequence[1:]:
        history = record["warm_history"]
        assert len(history) > gate_config().critic_warmup_patience
        assert max(history) > history[0]


@pytest.mark.parametrize(
    ("history", "stopped"),
    [
        ([0.0, 0.2, 0.2], False),  # no more values than the patience
        ([0.0, 0.2, 0.1, 0.2, 0.4], False),  # a dip, then a rise
        ([0.0, 0.5, 0.4, 0.5, 0.505], True),
        ([0.0, 0.5, 0.4, 0.5, 0.52], False),
    ],
)
def test_the_warm_up_stops_only_after_several_iterations_without_a_rise(history: list[float], stopped: bool) -> None:
    assert stopped_rising(history, min_gain=0.01, patience=3) is stopped


def test_each_stage_runs_its_exam_and_saves_a_checkpoint_the_next_stage_loads(sequence: list[dict[str, Any]]) -> None:
    for record in sequence[1:]:
        assert set(record["exam"]) >= {"training", "holdout"}
        assert record["saved"] != record["previous"]


def test_the_warmed_critic_explains_variance_on_every_source(sequence: list[dict[str, Any]]) -> None:
    final = sequence[-1]["saved"]
    for record in sequence:
        env = record["env"]
        params = env.trainer.params_from_bytes(level0_checkpoint(final))
        assert _explained_variance(env, params, jax.random.key(11)) > 0.0
        _free_programs()
