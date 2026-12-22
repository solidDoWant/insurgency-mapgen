"""With the order input on, the environment refuses a tactic term in its weights; no stage's reward has one either
way."""

from __future__ import annotations

import math
from dataclasses import replace

import jax
import numpy as np
import pytest

from mapgen.sim import grenadeenv, positionalexam
from mapgen.sim.curriculum import (
    LEVEL0_POSITIONAL,
    TACTIC_TERMS,
)
from mapgen.sim.grenadeenv import OPEN, aimed
from mapgen.sim.level0env import Level0Config, Level0EnvError, rollout
from mapgen.sim.trainer import TrainConfig, stage_reward_weights
from tests.sim.test_grenadeexam import FLOOR, _config, _episode
from tests.sim.test_level0_stage_rewards import SMALL, STAGES, _never_fire


@pytest.mark.parametrize("term", TACTIC_TERMS)
def test_the_environment_refuses_a_tactic_weight_only_with_orders(term: str) -> None:
    weights = {"path_error": 0.1, "hit": 1.0, term: 0.5}
    assert Level0Config(reward_weights=weights).reward_weights[term] == 0.5
    with pytest.raises(Level0EnvError, match=term):
        Level0Config(reward_weights=weights, orders=True)


@pytest.mark.parametrize("exam_rewards", [False, True])
@pytest.mark.parametrize("decl", STAGES, ids=lambda d: d.name)
def test_no_stage_reward_names_a_tactic_with_orders(decl: object, exam_rewards: bool) -> None:
    name = decl.name  # ty: ignore[missing-attribute]
    weights = stage_reward_weights(TrainConfig(orders=True, exam_rewards=exam_rewards), name)
    assert not set(weights) & set(TACTIC_TERMS)


@pytest.mark.parametrize("orders", [False, True])
def test_the_positional_stage_trains_on_hits_and_with_orders_on_the_order_carried_out(orders: bool) -> None:
    train = TrainConfig(orders=orders, exam_rewards=True)
    given = replace(SMALL, orders=orders, reward_weights=stage_reward_weights(train, LEVEL0_POSITIONAL.name))
    assert positionalexam.positional_config(given).reward_weights == {"path_error": 0.0, "hit": 1.0} | (
        {"carried_out": 0.5, "against_order": 0.5} if orders else {}
    )


def test_time_in_the_targets_sight_costs_nothing_with_orders_and_is_still_reported() -> None:
    quiet = {"path_error": 0.0, "hit": 0.0}
    charged = replace(SMALL, reward_weights={**quiet, "exposed": 0.5})
    played = rollout(jax.random.key(3), charged, _never_fire)  # ty: ignore[invalid-argument-type]
    steps = float(np.asarray(played.info.exposed, np.float32).sum())
    assert steps > 0
    assert float(np.asarray(played.rewards).sum()) == pytest.approx(-0.5 * steps * charged.dt, rel=1e-5)
    free = replace(SMALL, orders=True, reward_weights=quiet)
    played = rollout(jax.random.key(3), free, _never_fire)  # ty: ignore[invalid-argument-type]
    assert float(np.asarray(played.info.exposed, np.float32).sum()) > 0
    assert float(np.asarray(played.rewards).sum()) == 0.0


def test_seconds_on_the_ground_cost_nothing_and_are_still_reported() -> None:
    config = _config(FLOOR)
    ep = _episode(config, OPEN, 0, 1)
    before = grenadeenv.throw(ep, aimed(ep, 0), config)
    after = grenadeenv.throw(ep, aimed(ep, 0), replace(config, orders=True))
    assert float(before.dwell[0]) > 0.0
    assert float(after.dwell[0]) == float(before.dwell[0])
    # The blast is on the ground, so the eye of the standing target is 68 units above its start.
    ran = grenadeenv.RUN_SPEED * max(float(after.dwell[0]) - grenadeenv.REACTION_SECONDS, 0.0)
    blast = grenadeenv.fly(ep, aimed(ep, 0), grenadeenv._meshes(config)).blast[0]
    across = math.hypot(*(ep.target[0] - blast)[:2]) + ran
    damage = max(1.0 - math.hypot(across, 68.0) / grenadeenv.SCORE_RADIUS, 0.0)
    assert float(after.reward[0]) == pytest.approx(damage, abs=1e-4)
    assert float(before.reward[0]) == pytest.approx(damage, abs=1e-4)
