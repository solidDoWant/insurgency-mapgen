"""The level-0 rewards pay outcomes: every exam rule on an outcome has a reward term, no stage pays for how the bot
played, and the terms and the goal behave as the reward documents."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, positionalexam
from mapgen.sim.curriculum import (
    LEVEL0_AIM,
    LEVEL0_MOVE_AND_SHOOT,
    LEVEL0_MOVEMENT,
    LEVEL0_POSITIONAL,
    OUTCOME_TERMS,
)
from mapgen.sim.level0env import MIN_SIGHT_SHARE, Level0Config, Observation, rollout, scripted_policy
from mapgen.sim.trainer import TrainConfig, Trainer, next_skill, stage_reward_weights

STAGES = (LEVEL0_MOVEMENT, LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT, LEVEL0_POSITIONAL)
# The reward terms that pay for what each exam metric measures, by the metric's name (its kind or range suffix
# dropped). Any one of them with a weight above 0 trains the rule.
RULE_TERMS = {
    "hit_rate_in_sight": ("hit",),
    "time_to_first_hit": ("hit",),
    "reach_rate": ("goal", "time"),
    "time": ("time",),
    "fall_health": ("fall",),
    "path_error": ("path_error",),
    "fire_on_target": ("shot",),
    "bad_reload_seconds": ("bad_reload",),
    "exposed_seconds": ("exposed",),
    "carried_out_rate": ("carried_out",),
    "health_removed": ("hit",),
    "health_lost": ("taken",),
    "fired_against_order_rate": ("against_order",),
}
# The training-return rule compares the reward itself with the warm start's: no single term trains it.
EXEMPT = {"return"}
SUFFIXES = (
    *("_static", "_moving", "_above", "_below", "_close", "_mid", "_long", "_peek", "_corner"),
    *("_flat", "_slope", "_stairs", "_ladder", "_drop"),
    *("_crouch_walk", "_crouch_run", "_walk", "_run"),
)


def _metric_name(key: str) -> str:
    for suffix in SUFFIXES:
        if key.endswith(suffix):
            return key.removesuffix(suffix)
    return key


@pytest.mark.parametrize("decl", STAGES, ids=lambda d: d.name)
def test_every_outcome_rule_of_a_level0_stage_has_a_reward_term(decl: object) -> None:
    # The positional rules judge orders and the target's fire, which only a run with these switches has.
    fights = decl is LEVEL0_POSITIONAL
    config = TrainConfig(exam_rewards=True, orders=fights, falling=fights, target_fires=fights)
    weights = stage_reward_weights(config, decl.name)  # ty: ignore[missing-attribute]
    for rule in decl.rules:  # ty: ignore[missing-attribute]
        terms = RULE_TERMS[_metric_name(rule.metric)] if rule.metric not in EXEMPT else ()
        # A rule on how the bot played (the route, firing, reloads, exposure) has no reward term by design.
        if not rule.gate or not set(terms) <= set(OUTCOME_TERMS) or not terms:
            continue
        assert any(weights.get(term, 0.0) > 0.0 for term in terms), (rule.metric, weights)


def _trainer(folder: Path, **update: object) -> Trainer:
    folder.mkdir()
    return Trainer(folder, TrainConfig(hidden=8, rollout_episodes=4, exam_rewards=True, **update))  # ty: ignore[invalid-argument-type]


def test_the_aim_stage_trains_with_hits_goal_and_time_and_charges_no_round(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path / "a", reward_goal=7.0, reward_time=0.7)
    weights = aimexam.aim_config(trainer.env).reward_weights
    assert {t: w for t, w in weights.items() if w != 0.0} == {"hit": 1.0, "goal": 7.0, "time": 0.7}
    assert not trainer.env.end_at_goal


def test_the_positional_stage_pays_hits_and_charges_no_exposure_or_round(tmp_path: Path) -> None:
    config = TrainConfig(hidden=8, rollout_episodes=4, reward_hit=1.5, exam_rewards=True)
    trainer = _trainer(tmp_path / "a", reward_hit=1.5)
    given = replace(trainer.env, reward_weights=stage_reward_weights(config, LEVEL0_POSITIONAL.name))
    assert positionalexam.positional_config(given).reward_weights == {"path_error": 0.0, "hit": 1.5}


def test_the_move_and_shoot_stage_trains_with_hits_goal_and_time() -> None:
    weights = stage_reward_weights(TrainConfig(exam_rewards=True), LEVEL0_MOVE_AND_SHOOT.name)
    assert weights == {"path_error": 0.0, "hit": 1.0, "goal": 5.0, "time": 0.5}


@pytest.mark.parametrize("decl", STAGES, ids=lambda d: d.name)
def test_with_exam_rewards_off_the_shooting_stages_train_on_hits_alone(decl: object) -> None:
    earlier = {
        LEVEL0_MOVEMENT.name: {"path_error": 0.0, "hit": 0.0, "goal": 5.0, "time": 0.5, "fall": 20.0},
        LEVEL0_AIM.name: {"path_error": 0.0, "hit": 1.0},
        LEVEL0_MOVE_AND_SHOOT.name: {"path_error": 0.0, "hit": 1.0},
        LEVEL0_POSITIONAL.name: {"path_error": 0.0, "hit": 1.0},
    }
    assert stage_reward_weights(TrainConfig(), decl.name) == earlier[decl.name]  # ty: ignore[missing-attribute]


SMALL = Level0Config(batch=8, episode_seconds=1.0, map_seeds=2)


def _never_fire(obs: Observation, key: jax.Array) -> object:
    return scripted_policy(obs, key)._replace(fire=jnp.zeros(obs.time.shape[0], jnp.bool_))


def _always_fire(obs: Observation, key: jax.Array) -> object:
    return scripted_policy(obs, key)._replace(fire=jnp.ones(obs.time.shape[0], jnp.bool_))


def _shot_cost(played: Any, weight: float) -> tuple[float, float, float]:
    """The summed reward, the cost the weight puts on the rounds that did not hit, and the rounds that hit."""
    fired = np.asarray(played.info.fired, np.float32)
    hit = np.asarray(played.info.hit, bool)
    total = float(np.asarray(played.rewards).sum())
    return total, -weight * float(fired[~hit].sum()), float(fired[hit].sum())


def _missed_in_sight(played: Any) -> float:
    fired = np.asarray(played.info.fired, np.float32)
    sight = np.asarray(played.info.hit_sight, bool)
    hit = np.asarray(played.info.hit, bool)
    return float(fired[sight & ~hit].sum())


def test_each_shot_with_no_target_in_sight_costs_the_shot_weight() -> None:
    config = replace(SMALL, with_target=False, reward_weights={"path_error": 0.0, "hit": 0.0, "shot": 0.5})
    played = rollout(jax.random.key(3), config, _always_fire)  # ty: ignore[invalid-argument-type]
    total, expected, in_sight = _shot_cost(played, 0.5)
    assert expected < 0
    assert in_sight == 0.0
    assert np.isclose(total, expected, rtol=1e-5)
    quiet = rollout(jax.random.key(3), config, _never_fire)  # ty: ignore[invalid-argument-type]
    assert float(np.asarray(quiet.rewards).sum()) == 0.0


def test_a_shot_that_hits_costs_nothing_and_a_miss_in_sight_costs_the_shot_weight() -> None:
    # A killed target is out of sight, so the rounds after the kill are the blind ones.
    config = replace(
        SMALL, episode_seconds=3.0, target_health=True, reward_weights={"path_error": 0.0, "hit": 0.0, "shot": 0.5}
    )
    played = rollout(jax.random.key(3), config, _always_fire)  # ty: ignore[invalid-argument-type]
    total, expected, in_sight = _shot_cost(played, 0.5)
    assert in_sight > 0
    assert _missed_in_sight(played) > 0  # a miss in sight is charged
    assert expected < 0  # at least one blind step fired, so a version that never charges fails
    assert np.isclose(total, expected, rtol=1e-5)


def test_each_round_of_the_gun_with_no_target_in_sight_costs_the_shot_weight() -> None:
    config = replace(SMALL, guns="full", with_target=False, reward_weights={"path_error": 0.0, "hit": 0.0, "shot": 0.5})
    played = rollout(jax.random.key(3), config, _always_fire)  # ty: ignore[invalid-argument-type]
    total, expected, in_sight = _shot_cost(played, 0.5)
    assert expected < 0
    assert in_sight == 0.0
    assert np.isclose(total, expected, rtol=1e-5)


def test_a_round_of_the_gun_that_hits_costs_nothing_and_a_miss_in_sight_costs_the_shot_weight() -> None:
    config = replace(
        SMALL,
        batch=4,
        episode_seconds=15.0,
        guns="aim",
        target_health=True,
        reward_weights={"path_error": 0.0, "hit": 0.0, "shot": 0.5},
    )
    played = rollout(jax.random.key(5), config, _always_fire)  # ty: ignore[invalid-argument-type]
    total, expected, in_sight = _shot_cost(played, 0.5)
    assert in_sight > 0
    assert _missed_in_sight(played) > 0  # a miss in sight is charged
    assert expected < 0
    assert np.isclose(total, expected, rtol=1e-5)


def _always_reload(obs: Observation, key: jax.Array) -> object:
    # Asks for a reload every step, so reloads begin with rounds in the clip. (A gun that runs dry reloads on its
    # own and is not charged, so emptying the clip would give no bad step.)
    return scripted_policy(obs, key)._replace(reload=jnp.ones(obs.time.shape[0], jnp.bool_))


def test_each_badly_timed_gun_step_costs_the_bad_reload_weight() -> None:
    config = replace(
        SMALL,
        episode_seconds=6.0,
        guns="full",
        min_sight_share=MIN_SIGHT_SHARE,
        reward_weights={"path_error": 0.0, "hit": 0.0, "bad_reload": 0.5},
    )
    played = rollout(jax.random.key(4), config, _always_reload)  # ty: ignore[invalid-argument-type]
    bad = float(np.asarray(played.info.bad_reload, np.float32).sum())
    assert bad > 0
    # Every reload here begins with a clip that is more than a quarter full, so each step of it in sight is needless
    # and its seconds are charged three times over on top of the bad gun seconds.
    needless = float((np.asarray(played.info.reloading) & np.asarray(played.info.in_sight)).sum())
    assert needless > 0
    expected = -0.5 * (bad + 3.0 * config.dt * needless)
    assert np.isclose(float(np.asarray(played.rewards).sum()), expected, rtol=1e-5)


GOAL = replace(SMALL, episode_seconds=4.0, reward_weights={"path_error": 0.0, "hit": 0.0, "goal": 1.0, "time": 0.5})


def test_an_episode_plays_on_after_its_goal_unless_it_ends_there() -> None:
    ending = rollout(jax.random.key(5), GOAL, scripted_policy)
    assert np.asarray(ending.info.goal_done).any()
    playing = rollout(jax.random.key(5), replace(GOAL, end_at_goal=False), scripted_policy)
    assert np.asarray(playing.info.reached).any()
    assert not np.asarray(playing.info.goal_done).any()
    # The goal still pays once and the time cost still stops at it.
    assert np.array_equal(np.asarray(playing.rewards[0]), np.asarray(ending.rewards[0]))


def test_the_stop_and_aim_benchmark_reaches_its_goal_about_as_often_as_the_walker() -> None:
    config = replace(
        SMALL,
        batch=32,
        episode_seconds=5.0,
        min_sight_share=MIN_SIGHT_SHARE,
        reward_weights={"path_error": 0.01, "hit": 1.0},
    )
    walker = np.asarray(rollout(jax.random.key(6), config, scripted_policy).info.reached[-1]).mean()
    aimer = np.asarray(rollout(jax.random.key(6), config, aimexam.stop_and_aim_policy).info.reached[-1]).mean()
    assert walker > 0.5
    assert aimer >= walker - 0.15


def test_the_trainer_scores_the_time_measures_with_the_step_length_of_its_env(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path / "dt")
    played = rollout(jax.random.key(5), SMALL, scripted_policy)
    base = trainer._score(played)
    assert base["hits_per_visible_second"] > 0.0
    trainer.env = replace(trainer.env, dt=trainer.env.dt * 2.0)
    slower = trainer._score(played)
    assert slower["hits_per_visible_second"] == pytest.approx(base["hits_per_visible_second"] / 2.0, rel=1e-3)


def test_exposure_costs_the_weight_for_each_second_in_sight() -> None:
    config = replace(SMALL, reward_weights={"path_error": 0.0, "hit": 0.0, "exposed": 0.5})
    played = rollout(jax.random.key(3), config, _never_fire)  # ty: ignore[invalid-argument-type]
    steps = float(np.asarray(played.info.exposed, np.float32).sum())
    assert steps > 0
    assert float(np.asarray(played.rewards).sum()) == pytest.approx(-0.5 * steps * config.dt, rel=1e-5)


def test_a_missed_round_costs_the_same_blind_as_in_sight() -> None:
    config = replace(
        SMALL, guns="aim", with_target=False, reward_weights={"path_error": 0.0, "hit": 0.0, "miss_extra": 0.25}
    )
    played = rollout(jax.random.key(3), config, _always_fire)  # ty: ignore[invalid-argument-type]
    fired = float(np.asarray(played.info.fired).sum())
    assert fired > 0
    assert np.isclose(float(np.asarray(played.rewards).sum()), -0.25 * fired, rtol=1e-5)


def test_the_skill_estimate_moves_toward_the_batch_and_holds_with_no_miss() -> None:
    assert float(next_skill(0.02, 3.0, 10.0, 0.1)) == pytest.approx(0.9 * 0.02 + 0.1 * 0.3)
    assert float(next_skill(0.02, 3.0, 0.0, 0.1)) == pytest.approx(0.02)
    assert float(next_skill(-1.0, 3.0, 10.0, 0.1)) == pytest.approx(0.3)  # the first measurement is taken whole
    assert float(next_skill(-1.0, 3.0, 0.0, 0.1)) == -1.0
