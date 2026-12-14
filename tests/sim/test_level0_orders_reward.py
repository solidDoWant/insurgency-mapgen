"""With the order input on, no level-0 reward term grades a tactic; with it off, the reward and the configs are as
before."""

from __future__ import annotations

from dataclasses import replace

import jax
import numpy as np
import pytest

from mapgen.sim import grenadeenv, positionalexam
from mapgen.sim.curriculum import (
    LEVEL0_AIM,
    LEVEL0_MOVE_AND_SHOOT,
    LEVEL0_MOVEMENT,
    LEVEL0_POSITIONAL,
    TACTIC_TERMS,
)
from mapgen.sim.grenadeenv import OPEN, scripted_policy
from mapgen.sim.level0env import Level0Config, Level0EnvError, rollout
from mapgen.sim.trainer import TrainConfig, stage_reward_weights
from tests.sim.test_grenadeexam import FLOOR, _config, _episode
from tests.sim.test_level0_stage_rewards import SMALL, STAGES, _never_fire

TACTIC_KEYS = ("reward_exposed", "reward_bad_reload", "reward_aim_miss_share", "reward_aim_miss_cap")


@pytest.mark.parametrize("term", TACTIC_TERMS)
def test_the_environment_refuses_a_tactic_weight_only_with_orders(term: str) -> None:
    weights = {"path_error": 0.1, "hit": 1.0, term: 0.5}
    assert Level0Config(reward_weights=weights).reward_weights[term] == 0.5
    with pytest.raises(Level0EnvError, match=term):
        Level0Config(reward_weights=weights, orders=True)


@pytest.mark.parametrize("key", TACTIC_KEYS)
def test_the_train_config_refuses_a_tactic_key_only_with_orders(key: str) -> None:
    assert getattr(TrainConfig(**{key: 0.07}), key) == 0.07  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=key):
        TrainConfig(orders=True, **{key: 0.07})  # type: ignore[arg-type]
    assert TrainConfig(orders=True).orders


@pytest.mark.parametrize("exam_rewards", [False, True])
@pytest.mark.parametrize("decl", STAGES, ids=lambda d: d.name)
def test_no_stage_reward_names_a_tactic_with_orders(decl: object, exam_rewards: bool) -> None:
    name = decl.name  # type: ignore[attr-defined]
    weights = stage_reward_weights(TrainConfig(orders=True, exam_rewards=exam_rewards), name)
    assert not set(weights) & set(TACTIC_TERMS)


def test_without_orders_the_stages_keep_their_tactic_terms() -> None:
    assert stage_reward_weights(TrainConfig(), LEVEL0_POSITIONAL.name)["exposed"] == 0.2
    assert stage_reward_weights(TrainConfig(exam_rewards=True), LEVEL0_POSITIONAL.name)["exposed"] == 0.2
    assert stage_reward_weights(TrainConfig(exam_rewards=True), LEVEL0_MOVE_AND_SHOOT.name)["bad_reload"] == 0.2
    assert "miss_extra" in stage_reward_weights(TrainConfig(exam_rewards=True), LEVEL0_AIM.name)
    assert set(stage_reward_weights(TrainConfig(exam_rewards=True), LEVEL0_MOVEMENT.name)) >= {"goal", "time", "fall"}


def test_the_positional_stage_trains_on_hits_and_shots_with_orders() -> None:
    train = TrainConfig(orders=True, exam_rewards=True, reward_positional_shot=0.3)
    given = replace(SMALL, orders=True, reward_weights=stage_reward_weights(train, LEVEL0_POSITIONAL.name))
    weights = positionalexam.positional_config(given).reward_weights
    assert set(weights) == {"path_error", "hit", "shot"}
    assert weights["shot"] == 0.3


def test_the_positional_stage_charges_exposure_without_orders() -> None:
    given = replace(SMALL, reward_weights=stage_reward_weights(TrainConfig(exam_rewards=True), LEVEL0_POSITIONAL.name))
    assert positionalexam.positional_config(given).reward_weights["exposed"] == 0.2


def test_time_in_the_targets_sight_costs_nothing_with_orders_and_is_still_reported() -> None:
    quiet = {"path_error": 0.0, "hit": 0.0}
    charged = replace(SMALL, reward_weights={**quiet, "exposed": 0.5})
    played = rollout(jax.random.key(3), charged, _never_fire)  # type: ignore[arg-type]
    steps = float(np.asarray(played.info.exposed, np.float32).sum())
    assert steps > 0
    assert float(np.asarray(played.rewards).sum()) == pytest.approx(-0.5 * steps * charged.dt, rel=1e-5)
    free = replace(SMALL, orders=True, reward_weights=quiet)
    played = rollout(jax.random.key(3), free, _never_fire)  # type: ignore[arg-type]
    assert float(np.asarray(played.info.exposed, np.float32).sum()) > 0
    assert float(np.asarray(played.rewards).sum()) == 0.0


def test_seconds_on_the_ground_cost_nothing_with_orders_and_are_still_reported() -> None:
    config = _config(FLOOR)
    ep = _episode(config, OPEN, 0, 1)
    before = grenadeenv.throw(ep, scripted_policy(ep, 0), config)
    after = grenadeenv.throw(ep, scripted_policy(ep, 0), replace(config, orders=True))
    assert float(before.dwell[0]) > 0.0
    assert float(after.dwell[0]) == float(before.dwell[0])
    damage = max(1.0 - float(after.error[0]) / grenadeenv.SCORE_RADIUS, 0.0)
    assert float(after.reward[0]) == pytest.approx(damage)
    assert float(before.reward[0]) == pytest.approx(damage - grenadeenv.DWELL_COST * float(before.dwell[0]))
