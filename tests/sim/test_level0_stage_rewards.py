"""The level-0 rewards train what the exams check: every exam rule has a reward term, and the costs and the goal
behave as the reward documents."""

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
    AIM_MISS_COST_CAP,
    AIM_MISS_COST_SHARE,
    AIM_SHOT_COST,
    LEVEL0_AIM,
    LEVEL0_MOVE_AND_SHOOT,
    LEVEL0_MOVEMENT,
    LEVEL0_POSITIONAL,
)
from mapgen.sim.level0env import MIN_SIGHT_SHARE, Level0Config, Observation, rollout, scripted_policy
from mapgen.sim.trainer import TrainConfig, Trainer, next_skill, skill_scaled_miss_cost, stage_reward_weights

STAGES = (LEVEL0_MOVEMENT, LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT, LEVEL0_POSITIONAL)
# The reward terms that pay for what each exam metric measures, by the metric's name (its kind or range suffix
# dropped). Any one of them with a weight above 0 trains the rule.
RULE_TERMS = {
    "hit_rate_in_sight": ("hit",),
    "time_to_first_hit": ("hit",),
    "reach_rate": ("goal", "time"),
    "time": ("time",),
    "fall_rate": ("fall",),
    "path_error": ("path_error", "off_route"),
    "fire_on_target": ("shot",),
    "bad_reload_seconds": ("bad_reload",),
    "exposed_seconds": ("exposed",),
    "sight_after_hold_over_limit": ("exposed",),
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
def test_every_exam_rule_of_a_level0_stage_has_a_reward_term(decl: object) -> None:
    weights = stage_reward_weights(TrainConfig(exam_rewards=True), decl.name)  # type: ignore[attr-defined]
    for rule in decl.rules:  # type: ignore[attr-defined]
        if rule.metric in EXEMPT or not rule.gate:
            continue
        terms = RULE_TERMS[_metric_name(rule.metric)]
        assert any(weights.get(term, 0.0) > 0.0 for term in terms), (rule.metric, weights)


def _trainer(folder: Path, **update: object) -> Trainer:
    folder.mkdir()
    return Trainer(folder, TrainConfig(hidden=8, rollout_episodes=4, exam_rewards=True, **update))  # type: ignore[arg-type]


def test_the_aim_stage_trains_with_goal_time_and_a_shot_cost(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path / "a", reward_goal=7.0, reward_time=0.7, reward_aim_shot=0.3)
    weights = aimexam.aim_config(trainer.env).reward_weights
    assert (weights["goal"], weights["time"], weights["shot"]) == (7.0, 0.7, 0.3)
    assert weights["hit"] > 0.0
    assert weights.get("exposed", 0.0) == 0.0
    assert not trainer.env.end_at_goal


def test_the_positional_stage_charges_exposure_and_shots_from_the_config(tmp_path: Path) -> None:
    config = TrainConfig(
        hidden=8, rollout_episodes=4, reward_exposed=0.4, reward_positional_shot=0.3, exam_rewards=True
    )
    trainer = _trainer(tmp_path / "a", reward_exposed=0.4, reward_positional_shot=0.3)
    given = replace(trainer.env, reward_weights=stage_reward_weights(config, LEVEL0_POSITIONAL.name))
    weights = positionalexam.positional_config(given).reward_weights
    assert (weights["exposed"], weights["shot"], weights["path_error"]) == (0.4, 0.3, 0.0)
    assert weights.get("goal", 0.0) == 0.0


def test_the_move_and_shoot_stage_trains_reload_timing() -> None:
    weights = stage_reward_weights(TrainConfig(reward_bad_reload=0.6, exam_rewards=True), LEVEL0_MOVE_AND_SHOOT.name)
    assert weights["bad_reload"] == 0.6
    assert weights["goal"] > 0.0
    assert weights["time"] > 0.0


@pytest.mark.parametrize("decl", STAGES, ids=lambda d: d.name)
def test_with_exam_rewards_off_every_stage_keeps_the_earlier_reward(decl: object) -> None:
    earlier = {
        LEVEL0_MOVEMENT.name: {"path_error": 0.1, "hit": 0.0, "goal": 5.0, "time": 0.5, "fall": 20.0},
        LEVEL0_AIM.name: {"path_error": 0.1, "hit": 1.0},
        LEVEL0_MOVE_AND_SHOOT.name: {"path_error": 0.1, "hit": 1.0},
        LEVEL0_POSITIONAL.name: {"path_error": 0.0, "hit": 1.0, "exposed": 0.2},
    }
    assert stage_reward_weights(TrainConfig(), decl.name) == earlier[decl.name]  # type: ignore[attr-defined]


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
    played = rollout(jax.random.key(3), config, _always_fire)  # type: ignore[arg-type]
    total, expected, in_sight = _shot_cost(played, 0.5)
    assert expected < 0
    assert in_sight == 0.0
    assert np.isclose(total, expected, rtol=1e-5)
    quiet = rollout(jax.random.key(3), config, _never_fire)  # type: ignore[arg-type]
    assert float(np.asarray(quiet.rewards).sum()) == 0.0


def test_a_shot_that_hits_costs_nothing_and_a_miss_in_sight_costs_the_shot_weight() -> None:
    # A killed target is out of sight, so the rounds after the kill are the blind ones.
    config = replace(
        SMALL, episode_seconds=3.0, target_health=True, reward_weights={"path_error": 0.0, "hit": 0.0, "shot": 0.5}
    )
    played = rollout(jax.random.key(3), config, _always_fire)  # type: ignore[arg-type]
    total, expected, in_sight = _shot_cost(played, 0.5)
    assert in_sight > 0
    assert _missed_in_sight(played) > 0  # a miss in sight is charged
    assert expected < 0  # at least one blind step fired, so a version that never charges fails
    assert np.isclose(total, expected, rtol=1e-5)


def test_each_round_of_the_gun_with_no_target_in_sight_costs_the_shot_weight() -> None:
    config = replace(SMALL, guns="full", with_target=False, reward_weights={"path_error": 0.0, "hit": 0.0, "shot": 0.5})
    played = rollout(jax.random.key(3), config, _always_fire)  # type: ignore[arg-type]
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
    played = rollout(jax.random.key(3), config, _always_fire)  # type: ignore[arg-type]
    total, expected, in_sight = _shot_cost(played, 0.5)
    assert in_sight > 0
    assert _missed_in_sight(played) > 0  # a miss in sight is charged
    assert expected < 0
    assert np.isclose(total, expected, rtol=1e-5)


def test_the_aim_stage_weights_charge_every_round_that_does_not_hit(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path / "a", reward_aim_shot=0.5)
    config = replace(
        aimexam.aim_config(trainer.env), batch=4, episode_seconds=15.0, map_seeds=2, guns="aim", target_health=True
    )
    zeroed = {name: (0.0 if name != "shot" else weight) for name, weight in config.reward_weights.items()}
    config = replace(config, reward_weights=zeroed)
    assert config.reward_weights["shot"] == 0.5
    played = rollout(jax.random.key(3), config, _always_fire)  # type: ignore[arg-type]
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
    played = rollout(jax.random.key(4), config, _always_reload)  # type: ignore[arg-type]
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


def test_aim_charges_a_smaller_round_cost_than_move_and_shoot() -> None:
    config = TrainConfig(exam_rewards=True)
    aim = stage_reward_weights(config, LEVEL0_AIM.name)["shot"]
    later = stage_reward_weights(config, LEVEL0_MOVE_AND_SHOOT.name)["shot"]
    assert aim == 0.003
    assert later == 0.02
    assert stage_reward_weights(TrainConfig(exam_rewards=True, reward_aim_shot=0.03), LEVEL0_AIM.name)["shot"] == 0.03


def test_exposure_costs_the_weight_for_each_second_in_sight() -> None:
    config = replace(SMALL, reward_weights={"path_error": 0.0, "hit": 0.0, "exposed": 0.5})
    played = rollout(jax.random.key(3), config, _never_fire)  # type: ignore[arg-type]
    steps = float(np.asarray(played.info.exposed, np.float32).sum())
    assert steps > 0
    assert float(np.asarray(played.rewards).sum()) == pytest.approx(-0.5 * steps * config.dt, rel=1e-5)


def _peek_reward(weights: dict[str, float], seconds: float, hit_share: float, rounds_per_second: float = 12.3) -> float:
    # The reward of a peek, step by step as the environment charges it: the weights are per second for exposure and
    # per round for shots.
    dt = SMALL.dt
    steps = round(seconds / dt)
    hits_per_step = rounds_per_second * dt * hit_share
    missed_per_step = rounds_per_second * dt - hits_per_step
    return steps * (hits_per_step * weights["hit"] - weights["exposed"] * dt - missed_per_step * weights["shot"])


def test_a_positional_peek_with_fire_at_the_starting_hit_share_beats_hiding_and_a_pointless_peek_costs() -> None:
    weights = stage_reward_weights(TrainConfig(exam_rewards=True), LEVEL0_POSITIONAL.name)
    assert weights["shot"] == 0.003
    for seconds in (1.0, 1.7):
        assert _peek_reward(weights, seconds, 0.03) > 0.0  # hiding earns 0
        assert _peek_reward(weights, seconds, 0.0) < 0.0


def _play_with_gun(cost: float, policy: Any, health: bool = False, **update: Any) -> Any:
    weights = {"path_error": 0.0, "hit": 1.0, "shot": AIM_SHOT_COST, "miss_extra": cost}
    config = replace(SMALL, batch=16, episode_seconds=4.0, guns="aim", target_health=health, reward_weights=weights)
    return rollout(jax.random.key(3), replace(config, **update), policy)


def _measured_skill(played: Any) -> float:
    """The reward paid per round missed in sight, as the trainer measures it."""
    hit, sight = np.asarray(played.info.hit), np.asarray(played.info.hit_sight)
    missed = float(np.asarray(played.info.fired)[sight & ~hit].sum())
    paid = float(np.asarray(played.info.damage).sum()) / 100.0 if played.info.damage is not None else float(hit.sum())
    return paid / missed


def _miss_cost(skill: float) -> float:
    return float(skill_scaled_miss_cost(skill, AIM_MISS_COST_SHARE, AIM_MISS_COST_CAP, AIM_SHOT_COST))


# The scripted aim of this micro-map batch hits about 1-2% of the rounds it fires in sight, the warm-start skill.
@pytest.mark.parametrize(
    ("health", "lag"),
    [(False, 0.5), (False, 1.0), (False, 2.0), (False, 3.0), (True, 0.5), (True, 1.0), (True, 2.0), (True, 3.0)],
    ids=str,
)
def test_firing_at_the_target_beats_never_firing_and_firing_blind(health: bool, lag: float) -> None:
    # The miss cost is the trainer's, from an estimate that is `lag` times the policy's own measured skill.
    skill = _measured_skill(_play_with_gun(0.0, _always_fire, health))
    assert 0.0 < skill < 0.02  # the warm-start range, a hit share of a few percent at most
    cost = _miss_cost(skill * lag)
    on_target = _play_with_gun(cost, _always_fire, health)
    blind = _play_with_gun(cost, _always_fire, health, with_target=False)
    never = _play_with_gun(cost, _never_fire, health)
    assert float(np.asarray(never.rewards).sum()) == 0.0
    assert float(np.asarray(blind.rewards).sum()) < 0.0
    assert float(np.asarray(on_target.rewards).sum()) > 0.0


def test_a_missed_round_costs_the_same_blind_as_in_sight() -> None:
    config = replace(
        SMALL, guns="aim", with_target=False, reward_weights={"path_error": 0.0, "hit": 0.0, "miss_extra": 0.25}
    )
    played = rollout(jax.random.key(3), config, _always_fire)  # type: ignore[arg-type]
    fired = float(np.asarray(played.info.fired).sum())
    assert fired > 0
    assert np.isclose(float(np.asarray(played.rewards).sum()), -0.25 * fired, rtol=1e-5)


@pytest.mark.parametrize(
    ("skill", "expected"),
    [(-1.0, 0.0), (0.002, 0.0), (0.009, 0.0), (0.012, 0.00025), (0.109, 0.00833), (0.4, 0.03258), (5.0, 0.1)],
)
def test_the_miss_cost_is_a_share_of_the_pay_above_the_base_up_to_the_cap(skill: float, expected: float) -> None:
    # The cost reads a third of the skill; an unmeasured skill (below 0) counts as 0.005.
    assert float(skill_scaled_miss_cost(skill, 0.25, 0.1, 0.003)) == pytest.approx(expected, rel=1e-3)


def test_the_skill_estimate_moves_toward_the_batch_and_holds_with_no_miss() -> None:
    assert float(next_skill(0.02, 3.0, 10.0, 0.1)) == pytest.approx(0.9 * 0.02 + 0.1 * 0.3)
    assert float(next_skill(0.02, 3.0, 0.0, 0.1)) == pytest.approx(0.02)
    assert float(next_skill(-1.0, 3.0, 10.0, 0.1)) == pytest.approx(0.3)  # the first measurement is taken whole
    assert float(next_skill(-1.0, 3.0, 0.0, 0.1)) == -1.0


@pytest.mark.parametrize("share", [0.0, 0.25, 0.5])
def test_no_exam_charges_the_skill_scaled_miss_cost(tmp_path: Path, share: float) -> None:
    trainer = _trainer(tmp_path / "a", stage="aim", reward_aim_miss_share=share)
    for holdout in (False, True):
        assert trainer._split_env(holdout=holdout).reward_weights.get("miss_extra", 0.0) == 0.0
    assert stage_reward_weights(trainer.config, LEVEL0_AIM.name)["miss_extra"] == 0.0


OFF_ROUTE = replace(SMALL, episode_seconds=4.0, reward_weights={"path_error": 0.0, "hit": 0.0, "off_route": 0.5})


def _walk_away(obs: Observation, key: jax.Array) -> Any:
    return scripted_policy(obs, key)._replace(move_point=2.0 * obs.position - obs.waypoint)


def test_the_off_route_term_charges_only_the_seconds_spent_outside_the_routes_areas() -> None:
    on = np.asarray(rollout(jax.random.key(5), OFF_ROUTE, scripted_policy).rewards)
    off = np.asarray(rollout(jax.random.key(5), OFF_ROUTE, _walk_away).rewards)
    assert on.sum() == 0.0  # following the route, however closely, is never charged
    # Each charge is a whole number of steps at the weight per second.
    steps = -off.sum(axis=0) / (0.5 * OFF_ROUTE.dt)
    assert np.allclose(steps, np.round(steps), atol=1e-3)
    assert steps.max() > 0


def test_the_move_and_shoot_stage_grades_the_route_by_arrival_and_time_off_it() -> None:
    weights = stage_reward_weights(TrainConfig(orders=True, exam_rewards=True), LEVEL0_MOVE_AND_SHOOT.name)
    assert weights["path_error"] == 0.0
    assert weights["off_route"] > 0.0
    assert weights["goal"] > 0.0
    for stage in (LEVEL0_MOVEMENT, LEVEL0_AIM):
        assert (
            stage_reward_weights(TrainConfig(orders=True, exam_rewards=True), stage.name).get("off_route", 0.0) == 0.0
        )
