"""The behaviour-cloning warm start copies the scripted teacher's aim through the policy-controlled view."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, aimstage, level0env
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.level0env import scripted_policy
from mapgen.sim.trainer import Cloning, TrainConfig, features, to_intent

BC_STEPS = 3000
# The share of the teacher's static hit rate the warm start must reach. Without the view-error features the
# same run reaches 0.35 of it; with them 0.49.
# The teacher's static hit rate must be well above zero for the share to mean anything: it is 0.09 with the gun.
MIN_TEACHER_HIT_RATE = 0.05
MIN_SHARE = 0.42
# With rounds on the policy's own states the same run reaches 0.69 of it; without them 0.48. The teacher waits
# for its aim punch to settle before it fires, which lowered the share from the 0.83 it reached before.
MIN_SHARE_WITH_POLICY_STATES = 0.6


def _observation(yaw: float, pitch: float, target: tuple[float, float, float]) -> level0env.Observation:
    zeros3 = jnp.zeros((1, 3), jnp.float32)
    return level0env.Observation(
        time=jnp.zeros(1, jnp.float32),
        position=zeros3,
        yaw=jnp.full(1, yaw, jnp.float32),
        pitch=jnp.full(1, pitch, jnp.float32),
        knobs=jnp.zeros((1, len(level0env.KNOBS)), jnp.float32),
        waypoint=zeros3,
        route_point=zeros3,
        target_position=jnp.asarray([target], jnp.float32),
        target_visible=jnp.ones(1, jnp.bool_),
        target_seen=jnp.asarray([target], jnp.float32),
        target_velocity=zeros3,
        target_age=jnp.zeros(1, jnp.float32),
        target_never_seen=jnp.zeros(1, jnp.bool_),
        view_rate=jnp.zeros((1, 2), jnp.float32),
        ray_dist=jnp.zeros((1, 0), jnp.float32),
        ray_floor=jnp.zeros((1, 0), jnp.float32),
        ray_low=jnp.zeros((1, 0), jnp.float32),
        speed=jnp.zeros(1, jnp.float32),
        on_ground=jnp.ones(1, jnp.bool_),
        exposure=jnp.zeros(1, jnp.float32),
        last_choices=jnp.zeros((1, 4), jnp.float32),
    )


def _error(yaw: float, pitch: float, target: tuple[float, float, float]) -> np.ndarray:
    x = np.asarray(features(_observation(yaw, pitch, target)))[0]
    # After the three relative points, the five view angles and the knobs.
    start = 3 * 3 + 5 + len(level0env.KNOBS)
    return np.asarray(x[start : start + 3])


def test_the_features_hold_the_view_error_to_the_seen_target() -> None:
    # The target is straight ahead and level: no error.
    assert np.allclose(_error(0.0, 0.0, (100.0, 0.0, 0.0)), [0.0, 1.0, 0.0], atol=1e-6)
    # The target is 90 degrees to the left of the view.
    assert np.allclose(_error(0.0, 0.0, (0.0, 100.0, 0.0)), [1.0, 0.0, 0.0], atol=1e-6)
    # The view is already turned to the target.
    assert np.allclose(_error(90.0, 0.0, (0.0, 100.0, 0.0)), [0.0, 1.0, 0.0], atol=1e-6)
    # The target is 45 degrees above the level view.
    assert np.allclose(_error(0.0, 0.0, (100.0, 0.0, 100.0))[2], 0.5, atol=1e-6)


def _share_of_teacher(policy_rounds: int, monkeypatch: pytest.MonkeyPatch) -> float:
    monkeypatch.setattr(
        aimstage, "STAGE_CLONING", Cloning(steps=BC_STEPS, episodes=256, batch=1024, policy_rounds=policy_rounds)
    )
    config = TrainConfig(
        seed=1,
        hidden=64,
        aim_bc_steps=BC_STEPS,  # the stage clones 4x the base steps unless told otherwise
        exam_episodes=128,
        rollout_episodes=64,
    )
    env = AimEnvironment(config)
    trainer = env.trainer
    state, _, _ = trainer.train_steps(trainer._initial(), jax.random.key(2), BC_STEPS)

    def learned(obs: level0env.Observation, _key: object) -> object:
        return to_intent(obs, trainer._act(state.params, obs))

    exam = replace(env.train_config, batch=config.exam_episodes, holdout=False)
    policy = aimexam.kind_scores(learned, exam, config.exam_seed, "static")["hit_rate"]  # type: ignore[arg-type]
    teacher = aimexam.kind_scores(scripted_policy, exam, config.exam_seed, "static")["hit_rate"]
    # With the gun model the teacher hits only on the steps its gun can fire (rate of fire, spread, recoil).
    assert teacher > MIN_TEACHER_HIT_RATE
    return float(policy / teacher)


def test_a_short_warm_start_copies_the_teacher_with_the_policy_controlled_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _share_of_teacher(0, monkeypatch) >= MIN_SHARE


def test_cloning_on_the_policys_own_states_gets_closer_to_the_teacher(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _share_of_teacher(2, monkeypatch) >= MIN_SHARE_WITH_POLICY_STATES
