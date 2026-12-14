"""Once a level-0 stage's training state is on the device, its training steps copy nothing to the device from the
host.

On a GPU each upload is a host-to-device copy in every call, and a training stage makes thousands of calls. The
transfer guard raises on any implicit upload, so this check needs no GPU or timer.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim import aimstage
from mapgen.sim.curriculum import UNMEASURED_SKILL
from mapgen.sim.trainer import TrainConfig, next_skill, skill_scaled_miss_cost

CONFIG = TrainConfig(
    hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, bc_steps=1, ppo_iterations=2, ppo_epochs=1
)


def test_training_steps_upload_nothing_from_the_host() -> None:
    env = aimstage.AimEnvironment(CONFIG)
    trainer = env.trainer
    key = jax.random.key(1)
    state, _, _ = trainer.train_steps(env.start(None), key, 2)
    jax.block_until_ready(trainer.train_steps(state, key, 2)[0].params)  # type: ignore[no-untyped-call]
    with jax.transfer_guard("disallow"):
        jax.block_until_ready(trainer.train_steps(state, key, 2)[0].params)  # type: ignore[no-untyped-call]


def test_the_curriculum_aim_step_charges_a_miss_cost_and_moves_the_skill_estimate() -> None:
    # The path the curriculum runs (`AimEnvironment.step`), not `train_steps`.
    config = CONFIG.model_copy(update={"exam_rewards": True, "bc_steps": 0, "episode_seconds": 3.0})
    env = aimstage.AimEnvironment(config)
    state = env.start(None)
    assert state.aim_skill is None
    first = env.step(state, 0)
    paid, missed = float(env.logged["aim_paid"]), float(env.logged["aim_missed"])
    assert missed > 0.0
    # The first batch's measurement is taken whole; the cost of that iteration used the unmeasured skill.
    assert float(env.logged["aim_miss_cost"]) == pytest.approx(
        0.25 * max(UNMEASURED_SKILL / 3.0 - config.reward_aim_shot, 0.0)
    )
    measured = float(first.aim_skill)
    assert measured == pytest.approx(paid / missed, rel=1e-5)
    second = env.step(first, 1)
    cap, base = config.reward_aim_miss_cap, config.reward_aim_shot
    assert float(env.logged["aim_miss_cost"]) == pytest.approx(
        float(skill_scaled_miss_cost(measured, 0.25, cap, base)), rel=1e-5
    )
    expected = float(next_skill(measured, env.logged["aim_paid"], env.logged["aim_missed"], 0.1))
    assert float(second.aim_skill) == pytest.approx(expected, rel=1e-5)


def test_the_curriculum_aim_step_charges_no_miss_cost_with_orders_but_still_tracks_the_skill() -> None:
    config = CONFIG.model_copy(update={"exam_rewards": True, "bc_steps": 0, "episode_seconds": 3.0, "orders": True})
    env = aimstage.AimEnvironment(config)
    first = env.step(env.start(None), 0)
    assert float(env.logged["aim_missed"]) > 0.0
    assert float(env.logged["aim_miss_cost"]) == 0.0
    assert float(first.aim_skill) == pytest.approx(
        float(env.logged["aim_paid"]) / float(env.logged["aim_missed"]), rel=1e-5
    )


@pytest.mark.parametrize("orders", [False, True])
def test_a_measured_skill_sets_the_miss_cost_without_orders_and_leaves_it_at_zero_with_them(orders: bool) -> None:
    config = CONFIG.model_copy(update={"exam_rewards": True, "bc_steps": 0, "episode_seconds": 3.0, "orders": orders})
    env = aimstage.AimEnvironment(config)
    state = replace(env.start(None), aim_skill=jnp.float32(0.3))
    env.step(state, 0)
    cost = float(env.logged["aim_miss_cost"])
    if orders:
        assert cost == 0.0
    else:
        expected = float(
            skill_scaled_miss_cost(
                0.3, config.reward_aim_miss_share, config.reward_aim_miss_cap, config.reward_aim_shot
            )
        )
        assert expected > 0.0
        assert cost == pytest.approx(expected, rel=1e-5)


def test_the_aim_skill_estimate_survives_a_checkpoint() -> None:
    config = CONFIG.model_copy(update={"exam_rewards": True, "bc_steps": 0, "episode_seconds": 3.0})
    env = aimstage.AimEnvironment(config)
    state = env.step(env.start(None), 0)
    resumed = env.start(env.save(state))
    assert float(resumed.aim_skill) == pytest.approx(float(state.aim_skill))


def test_the_trainer_loop_carries_the_skill_estimate_in_its_state() -> None:
    config = CONFIG.model_copy(update={"exam_rewards": True, "bc_steps": 0, "episode_seconds": 3.0})
    trainer = aimstage.AimEnvironment(config).trainer
    state, logged, _ = trainer.train_steps(trainer._initial(), jax.random.key(1), 3)
    assert float(logged["aim_missed"]) > 0.0
    assert float(state.aim_skill) == float(logged["aim_skill"])
    off = CONFIG.model_copy(update={"exam_rewards": True, "bc_steps": 0, "reward_aim_miss_share": 0.0})
    _, quiet, _ = aimstage.AimEnvironment(off).trainer.train_steps(trainer._initial(), jax.random.key(1), 1)
    assert float(quiet["aim_miss_cost"]) == 0.0
