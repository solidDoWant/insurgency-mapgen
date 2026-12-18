"""The hand-over over the stages the level-0 curriculum builds, with the switches of the gate run's config
(`trainer/config.yaml`) and tiny sizes: each stage loads the checkpoint of the one before it, warms its critic, takes
one PPO step, runs its exam and saves."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.rehearsal import ppo_on_mix, warm_pending_critic
from mapgen.sim.shootstage import MoveAndShootEnvironment
from mapgen.sim.trainer import TrainConfig, level0_checkpoint, read_config

GATE_CONFIG = Path(__file__).parents[2] / "trainer" / "config.yaml"
TINY = {
    "hidden": 8,
    "rollout_episodes": 8,
    "exam_episodes": 4,
    "episode_seconds": 2.0,
    "ppo_epochs": 1,
    "ppo_iterations": 2,
    "aim_iterations": 2,
    "shoot_iterations": 2,
    "positional_iterations": 2,
    "critic_warmup_iterations": 6,
}


def gate_config() -> TrainConfig:
    """The gate run's config with sizes small enough for CPU JAX; every switch is the gate's."""
    return read_config(GATE_CONFIG).model_copy(update=TINY)


def _actor_outputs(env: Any, params: Any, obs: Any) -> tuple[np.ndarray, np.ndarray]:
    from mapgen.sim.trainer import features  # noqa: PLC0415

    x = features(obs, env.config.senses)
    mean, logits, _, _ = env.trainer._apply(params, x)
    return np.asarray(mean), np.asarray(logits)


def _explained_variance(env: Any, params: Any, key: Any) -> float:
    """The explained variance of the critic in `params` on a batch of `env`'s own episodes alone."""
    env.rehearse_with(0.0, ())
    opt = env.trainer.ppo_optimizer.init(params)
    _, _, logged = ppo_on_mix(env, env.trainer, params, opt, key, iteration=0, critic_only=True)
    return float(logged["explained_variance"])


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
        state = env.start(saved)
        assert state.step == 0
        key = jax.random.key(7)
        obs = env.draw_episodes(key, env.episode_config())[1]
        before = _actor_outputs(env, env.trainer.params_from_bytes(level0_checkpoint(saved)), obs)
        warmed = warm_pending_critic(env, state, key)
        at_load = _actor_outputs(env, warmed.params, obs)
        state = env.step(warmed, 0)
        exam = env.exam(state)
        previous = saved
        saved = env.save(state)
        records.append(
            {
                "env": env,
                "saved": saved,
                "previous": previous,
                "before": before,
                "at_load": at_load,
                "warm_history": env.warm_history,
                "exam": exam,
            }
        )
        done.append(env)
        gc.collect()
    return records


def test_each_stage_keeps_the_actor_it_loads_while_the_critic_warms(sequence: list[dict[str, Any]]) -> None:
    for record in sequence[1:]:
        for want, got in zip(record["before"], record["at_load"], strict=True):
            np.testing.assert_array_equal(got, want)


def test_each_stage_warms_its_critic_until_the_explained_variance_stops_rising(sequence: list[dict[str, Any]]) -> None:
    for record in sequence[1:]:
        history = record["warm_history"]
        assert 2 <= len(history) <= TINY["critic_warmup_iterations"]
        assert history[-1] > history[0]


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
