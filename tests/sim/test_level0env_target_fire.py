"""The level-0 target fires back at the learner: its rounds cost health and the `taken` term charges it."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.jaxmotor import AIM_AGENT, idle_intents
from mapgen.sim.level0env import LEARNER, TARGET, Level0Config, Level0EnvError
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
    # The steps after the learner has died count nothing.
    over = np.zeros_like(played["done"])
    over[1:] = np.logical_or.accumulate(played["done"], axis=0)[:-1]
    assert played["exposed"][~over].all()
    assert not played["exposed"][over].any()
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
    on = Trainer(tmp_path, TrainConfig(stage="aim", guns="aim", falling=True, target_fires=True))
    assert on._env(4).target_fires
    assert on._reward_weights()["taken"] > 0.0
    movement = Trainer(tmp_path / "m", TrainConfig(stage="movement", falling=True, target_fires=True))
    assert not movement._env(4).target_fires


def test_the_positional_stage_keeps_the_taken_weight() -> None:
    from mapgen.sim import positionalexam  # noqa: PLC0415

    kept = positionalexam.positional_config(
        replace(CONFIG, reward_weights={"path_error": 0.1, "hit": 1.0, "taken": 2.0})
    )
    assert kept.reward_weights["taken"] == 2.0
    plain = positionalexam.positional_config(replace(CONFIG, reward_weights={"path_error": 0.1, "hit": 1.0}))
    assert "taken" not in plain.reward_weights


def test_each_bots_rounds_land_on_the_side_the_other_shows() -> None:
    state, _ = level0env.reset(jax.random.key(3), replace(CONFIG, target_health=True))
    seen: dict[str, Any] = {}

    def spy(shooter: Any, away: Any, foe: Any, hits: Any, *args: Any, **kwargs: Any) -> Any:
        seen.setdefault("facing", []).append(hits.facing)
        return land_rounds(shooter, away, foe, hits, *args, **kwargs)

    def facings(one: Any, action: Any) -> Any:
        seen.clear()
        motion = level0env._motor_phase(one, action)
        level0env._met(one, motion, motion.learner, motion.target)
        return *seen["facing"], motion.learner.yaw

    land_rounds = level0env.land_rounds
    yaws, body = np.linspace(-170.0, 170.0, BATCH, dtype=np.float32), np.linspace(10.0, 170.0, BATCH, dtype=np.float32)
    # Half of the targets have made no step yet.
    body[::2] = np.nan
    motors = state.motors._replace(yaw=state.motors.yaw.at[:, LEARNER].set(yaws).at[:, TARGET].set(5.0))
    # The targets stand and aim at nothing.
    here = motors.position[:, TARGET][:, None]
    state = state._replace(
        motors=motors,
        target_body=jnp.asarray(body),
        target_route=jnp.broadcast_to(here, state.target_route.shape),
        target_sees=jnp.zeros(BATCH, bool),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level0env, "land_rounds", spy)
        play = jax.vmap(facings, in_axes=(level0env.EPISODE_AXES, 0))
        target, learner, looks = play(state, idle_intents(BATCH))
    # The learner's body is where the motor leaves its view. The target's stays as it was, at first where it looks.
    np.testing.assert_array_equal(np.asarray(learner), np.asarray(looks))
    np.testing.assert_allclose(np.cos(np.radians(np.asarray(looks) - yaws)), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(target), np.where(np.isnan(body), 5.0, body))


def test_a_target_that_loses_the_learner_keeps_its_body_where_it_looks() -> None:
    state, _ = level0env.reset(jax.random.key(3), replace(CONFIG, target_health=True))
    # No target sees the learner any more. Half of them aimed at it until now, and half of them stand.
    aimed, stands = np.arange(BATCH) % 2 == 1, np.arange(BATCH) % 4 < 2
    here = np.asarray(state.motors.position)[:, TARGET]
    route = np.repeat(here[:, None], state.target_route.shape[1], axis=1)
    route[~stands, 1:, 0] += 300.0
    motors = state.motors._replace(
        yaw=state.motors.yaw.at[:, TARGET].set(90.0),
        aim_kind=state.motors.aim_kind.at[:, TARGET].set(aimed * AIM_AGENT),
    )
    state = state._replace(
        motors=motors,
        target_route=jnp.asarray(route),
        target_next=jnp.ones_like(state.target_next),
        target_styles=jnp.zeros_like(state.target_styles),
        target_body=jnp.full(BATCH, 45.0),
        target_sees=jnp.zeros(BATCH, bool),
    )
    after = level0env.step(state, idle_intents(BATCH)).state
    stood = (np.asarray(after.motors.position)[:, TARGET, :2] == here[:, :2]).all(axis=1)
    assert (stood & ~aimed).any()
    assert (~stood & ~aimed).any()
    assert (stood & aimed).any()
    assert (~stood & aimed).any()
    way = np.asarray(after.motors.heading)[:, TARGET]
    path = np.degrees(np.arctan2(way[:, 1], way[:, 0]))
    np.testing.assert_allclose(
        np.asarray(after.target_body), np.where(aimed, 90.0, np.where(stood, 45.0, path)), atol=1e-3
    )
