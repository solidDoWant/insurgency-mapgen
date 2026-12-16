"""The level-0 target fires back at the learner: its rounds cost health and the `taken` term charges it."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import Level0Config, Level0EnvError
from mapgen.sim.settings import DEFAULT_KNOBS
from mapgen.sim.trainer import TrainConfig, Trainer, stage_reward_weights

BATCH = 8
SECONDS = 6.0
WEIGHT = 2.0
CONFIG = Level0Config(
    batch=BATCH,
    episode_seconds=SECONDS,
    map_seeds=2,
    guns="full",
    falling=True,
    target_fires=True,
    reward_weights={"path_error": 0.0, "hit": 0.0, "taken": WEIGHT},
)


def _idle_play(config: Level0Config) -> dict[str, Any]:
    """The learner stands still for the episode: per step the health taken, the reward, whether it is done and the
    times the target's eye saw it."""
    state, _ = level0env.reset(jax.random.key(3), config)
    taken, reward, done, exposed = [], [], [], []
    for _ in range(round(config.episode_seconds / config.dt)):
        result = level0env.step(state, idle_intents(config.batch))
        state = result.state
        taken.append(np.zeros(config.batch) if result.info.taken is None else np.asarray(result.info.taken))
        reward.append(np.asarray(result.reward))
        done.append(np.asarray(result.done))
        exposed.append(np.asarray(result.info.exposed))
    return {
        "taken": np.array(taken),
        "reward": np.array(reward),
        "done": np.array(done),
        "exposed": np.array(exposed),
        "health": np.asarray(result.observation.health),
    }


@pytest.fixture(scope="module")
def played() -> dict[str, Any]:
    return _idle_play(CONFIG)


def test_a_learner_standing_in_the_targets_sight_takes_damage(played: dict[str, Any]) -> None:
    assert played["exposed"].all()
    total = played["taken"].sum(axis=0)
    assert (total > 0).any()
    # The health the learner reads is a full health less what it took.
    assert played["health"] == pytest.approx(np.clip(1.0 - total / 100.0, 0.0, 1.0), abs=1e-5)


def test_the_target_does_not_fire_when_the_switch_is_off() -> None:
    off = _idle_play(replace(CONFIG, target_fires=False))
    assert off["taken"].sum() == 0.0
    assert off["health"] == pytest.approx(np.ones(BATCH))


def test_the_taken_term_charges_the_health_lost_per_full_health(played: dict[str, Any]) -> None:
    assert played["reward"] == pytest.approx(-WEIGHT * played["taken"] / 100.0, abs=1e-5)


def test_a_round_does_not_land_before_the_reaction_time(played: dict[str, Any]) -> None:
    dt = CONFIG.dt
    early = int(DEFAULT_KNOBS.reaction_time / dt)
    assert played["taken"][:early].sum() == 0.0
    assert played["taken"].sum() > 0.0


def test_losing_all_health_ends_the_episode(played: dict[str, Any]) -> None:
    dead = played["health"] <= 1e-4
    assert dead.any()
    cumulative = played["taken"].cumsum(axis=0)
    for episode in np.flatnonzero(dead):
        died = int(np.argmax(cumulative[:, episode] >= 100.0 - 1e-3))
        assert died < len(cumulative) - 1
        assert played["done"][died, episode]
        assert not played["done"][:died, episode].any()
    # The death takes the health that was left and no more.
    assert played["taken"].sum(axis=0)[dead] == pytest.approx(100.0, abs=1e-3)


def test_the_target_needs_the_health_pool_and_a_gun() -> None:
    with pytest.raises(Level0EnvError, match="target_fires"):
        replace(CONFIG, falling=False)
    with pytest.raises(Level0EnvError, match="target_fires"):
        replace(CONFIG, guns="off")


def test_the_trainer_charges_taken_in_the_shooting_stages_only_with_the_switch() -> None:
    with_switch = stage_reward_weights(
        TrainConfig(target_fires=True, reward_taken=3.0), "level0-4-positional-primitives"
    )
    assert with_switch["taken"] == 3.0
    assert "taken" not in stage_reward_weights(TrainConfig(), "level0-4-positional-primitives")
    assert "taken" not in stage_reward_weights(TrainConfig(target_fires=True), "level0-1-movement")


def test_a_trainer_environment_has_a_firing_target_only_where_there_is_a_gun(tmp_path: Any) -> None:
    on = Trainer(tmp_path, TrainConfig(stage="aim", guns="aim", falling=True, target_fires=True, bc_episodes=4))
    assert on._env(4).target_fires
    assert on._bc_env().target_fires
    assert on._reward_weights()["taken"] > 0.0
    movement = Trainer(tmp_path / "m", TrainConfig(stage="movement", falling=True, target_fires=True, bc_episodes=4))
    assert not movement._env(4).target_fires


def test_the_positional_stage_keeps_the_taken_weight() -> None:
    from mapgen.sim import positionalexam  # noqa: PLC0415

    kept = positionalexam.positional_config(
        replace(CONFIG, reward_weights={"path_error": 0.1, "hit": 1.0, "taken": 2.0})
    )
    assert kept.reward_weights["taken"] == 2.0
    plain = positionalexam.positional_config(replace(CONFIG, reward_weights={"path_error": 0.1, "hit": 1.0}))
    assert "taken" not in plain.reward_weights
