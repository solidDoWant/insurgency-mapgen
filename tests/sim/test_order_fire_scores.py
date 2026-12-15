"""The exams grade the rounds against the order: fire = no, a lowered weapon and shots at run speed."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import RUN_FLOOR, Level0Config, Observation, StepInfo, rollout, scores, scripted_policy
from mapgen.sim.movement import RUN_SPEED, WALK_SPEED


def _info(**fields: Any) -> StepInfo:
    """Two episodes of four steps, all counted and in sight, with the fields of the order checks given."""
    shape = (4, 2)
    base = {
        "path_error": np.zeros(shape),
        "hit": np.zeros(shape, bool),
        "counted": np.ones(shape, bool),
        "reached": None,
        "fell": None,
        "exposed": None,
        "map_id": None,
        "style": None,
        "in_sight": np.ones(shape, bool),
        "fired": np.zeros(shape),
        "order_fire": np.ones(shape, bool),
        "lowered": np.zeros(shape, bool),
        "speed": np.full(shape, RUN_SPEED),
    }
    return StepInfo(**{**base, **fields})


def test_rounds_against_order_counts_the_rounds_fired_while_the_order_says_fire_no() -> None:
    fired = np.array([[1.0, 0.0], [2.0, 1.0], [1.0, 1.0], [0.0, 1.0]])
    ordered = np.array([[True, True], [False, True], [True, False], [True, True]])
    # Rounds against the order: 2 (episode 0, step 1) + 1 (episode 1, step 2) = 3 over 2 episodes.
    out = level0env.order_fire_scores(_info(fired=fired, order_fire=ordered), 0.5)
    assert out["rounds_against_order"] == pytest.approx(3 / 2)
    assert (
        level0env.order_fire_scores(_info(fired=fired, order_fire=np.ones((4, 2), bool)), 0.5)["rounds_against_order"]
        == 0.0
    )


def test_the_ordered_fire_rate_leaves_out_the_steps_with_the_weapon_lowered() -> None:
    fired = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    lowered = np.array([[False, False], [False, True], [True, True], [False, False]])
    # A lowered weapon fires nothing: 5 rounds in the 5 steps kept (2.5 s), against 8 steps (4 s) with them.
    kept = ~lowered
    out = level0env.order_fire_scores(_info(fired=fired, lowered=lowered), 0.5)
    assert out["ordered_fire_rate"] == pytest.approx((fired * kept).sum() / (kept.sum() * 0.5))
    assert out["ordered_fire_rate"] == pytest.approx(2.0)
    # Counting the lowered steps would dilute the rate.
    assert level0env.order_fire_scores(_info(fired=fired), 0.5)["ordered_fire_rate"] == pytest.approx(1.25)


def test_the_ordered_fire_rate_ignores_steps_where_the_order_says_fire_no() -> None:
    fired = np.ones((4, 2))
    ordered = np.zeros((4, 2), bool)
    ordered[:2] = True
    out = level0env.order_fire_scores(_info(fired=fired, order_fire=ordered), 0.5)
    assert out["ordered_fire_rate"] == pytest.approx(4 / (4 * 0.5))


def test_shots_on_target_at_run_speed_leave_out_the_slower_steps() -> None:
    fired = np.ones((4, 2))
    speed = np.full((4, 2), WALK_SPEED)
    speed[:2] = RUN_SPEED
    hit = np.zeros((4, 2), bool)
    hit[0] = True  # 2 of the 4 rounds at run speed hit; the walking steps all miss
    out = level0env.order_fire_scores(_info(fired=fired, speed=speed, hit=hit), 0.5)
    assert out["fire_on_target_run"] == pytest.approx(0.5)
    walking = level0env.order_fire_scores(_info(fired=fired, speed=np.full((4, 2), RUN_FLOOR - 1.0), hit=hit), 0.5)
    assert "fire_on_target_run" not in walking


def test_nothing_is_reported_without_orders() -> None:
    assert level0env.order_fire_scores(_info(order_fire=None), 0.5) == {}


def _always_fire(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_policy(obs, key)._replace(fire=jnp.ones(obs.time.shape[0], jnp.bool_))


def _never_fire(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_policy(obs, key)._replace(fire=jnp.zeros(obs.time.shape[0], jnp.bool_))


def _config(stage: str) -> Level0Config:
    return Level0Config(
        batch=8, episode_seconds=4.0, map_seeds=2, orders=True, order_stage=stage, guns="full", weapon_lowering=True
    )


def test_a_policy_that_fires_when_the_order_says_fire_no_is_reported() -> None:
    config = _config("movement")
    rounds = {}
    for name, policy in (("never", _never_fire), ("always", _always_fire)):
        played = rollout(jax.random.key(5), config, policy)
        rounds[name] = scores(played, config.dt)["rounds_against_order"]
    assert rounds["never"] == 0.0
    assert rounds["always"] > 0.0


@pytest.mark.parametrize("stage", ["aim", "move-and-shoot"])
def test_a_policy_that_never_fires_has_no_ordered_fire_rate_under_a_fire_order(stage: str) -> None:
    config = _config(stage)
    quiet = scores(rollout(jax.random.key(5), config, _never_fire), config.dt)
    loud = scores(rollout(jax.random.key(5), config, _always_fire), config.dt)
    assert quiet["rounds_against_order"] == 0.0
    assert loud["rounds_against_order"] == 0.0
    assert quiet.get("ordered_fire_rate", 0.0) == 0.0
    assert loud["ordered_fire_rate"] > 0.0


def test_the_aim_and_move_and_shoot_exams_report_the_fire_checks_with_orders() -> None:
    from mapgen.sim.aimstage import AimEnvironment  # noqa: PLC0415
    from mapgen.sim.shootstage import MoveAndShootEnvironment  # noqa: PLC0415
    from mapgen.sim.trainer import TrainConfig  # noqa: PLC0415

    config = TrainConfig(
        hidden=8,
        bc_steps=1,
        bc_episodes=4,
        bc_batch=8,
        rollout_episodes=4,
        exam_episodes=4,
        episode_seconds=4.0,
        orders=True,
        guns="full",
    )
    for env_class in (AimEnvironment, MoveAndShootEnvironment):
        env = env_class(config)
        exam = env.exam(env.start(None))
        policy = exam["training"]["policy"]
        assert "rounds_against_order" in policy
        assert policy["rounds_against_order"] >= 0.0
