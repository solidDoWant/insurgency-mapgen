"""Level-0 reward and exam rules on the damage a target takes and the time it takes to die."""

from __future__ import annotations

from typing import Any, TypedDict, Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, bullet_damage, shootexam
from mapgen.sim.guns import Gun
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import (
    Level0Config,
    Level0EnvError,
    Observation,
    kill_scores,
    reset,
    rollout,
    scripted_policy,
    step,
)
from mapgen.sim.level0exam import SETTINGS
from tests.sim.test_level0_target_health import GUN, NO_ERROR, STEPS

HEAVY = "ins_heavy_armor"


class _Extra(TypedDict, total=False):
    batch: int
    episode_seconds: float
    reward_weights: dict[str, float]
    aim_group: str
    guns: str
    target_armour: str


class _Options(_Extra):
    knob_ranges: dict[str, tuple[float, float]]
    gun: Gun
    map_seeds: int
    target_health: bool


def _config(health: bool = True, **extra: Unpack[_Extra]) -> Level0Config:
    options: _Options = {
        "batch": 8,
        "episode_seconds": STEPS / 10,
        "knob_ranges": NO_ERROR,
        "guns": "full",
        "gun": GUN,
        "map_seeds": 1,
        "target_health": health,
        "reward_weights": {"path_error": 0.0, "hit": 1.0},
        **extra,
    }
    return Level0Config(**options)


def test_the_hit_reward_pays_the_health_removed_as_a_share_of_full_health() -> None:
    config = _config()
    state, obs = reset(jax.random.key(3), config)
    paid = np.zeros(config.batch)
    removed = np.zeros(config.batch)
    for k in range(STEPS):
        result = step(state, scripted_policy(obs, jax.random.key(k)))
        paid += np.asarray(result.reward)
        removed += np.asarray(result.info.damage)
        state, obs = result.state, result.observation
    assert removed.max() > 0.0
    np.testing.assert_allclose(paid, removed / bullet_damage.FULL_HEALTH, atol=1e-5)


def test_health_removed_never_exceeds_the_health_the_target_had() -> None:
    played = rollout(jax.random.key(3), _config(), scripted_policy)
    assert np.asarray(played.info.damage).sum(axis=0).max() <= bullet_damage.FULL_HEALTH + 1e-4


def _fires_only_when_aligned(obs: Observation, key: jax.Array) -> IntentArrays:
    """The scripted bot that fires only when its view is within a tenth of a degree of the target, so that the
    group a round lands in follows the aim group and not a loose view."""
    base = scripted_policy(obs, key)
    delta = obs.target_seen - obs.position
    wanted_yaw = jnp.degrees(jnp.arctan2(delta[:, 1], delta[:, 0]))
    wanted_pitch = jnp.degrees(jnp.arctan2(delta[:, 2], jnp.hypot(delta[:, 0], delta[:, 1])))
    yaw_error = (wanted_yaw - obs.yaw + 180.0) % 360.0 - 180.0
    error = jnp.hypot(yaw_error * jnp.cos(jnp.radians(wanted_pitch)), wanted_pitch - obs.pitch)
    return base._replace(fire=jnp.asarray(obs.target_visible, jnp.bool_) & (error <= 0.1))


def test_a_head_aim_kills_faster_than_a_chest_aim_against_heavy_chest_armour() -> None:
    def time_to_kill(group: str) -> float:
        # The times of single episodes differ by seconds: a walking target's head is easy to miss.
        config = _config(target_armour=HEAVY, aim_group=group, batch=128)
        played = rollout(jax.random.key(3), config, _fires_only_when_aligned)
        return kill_scores(played, 0.1)["time_to_kill"]

    assert time_to_kill("head") < time_to_kill("chest")


def test_with_the_switch_off_there_are_no_damage_fields_or_kill_measures() -> None:
    played = rollout(jax.random.key(3), _config(False), scripted_policy)
    assert played.info.damage is None
    assert kill_scores(played, 0.1) == {}


def _results(time: float, damage: float) -> dict[str, Any]:
    score = {"time_to_kill": time, "damage_per_round": damage}
    return {s: dict(score) for s in SETTINGS}


def test_the_shoot_exam_kill_rules_pass_a_faster_more_efficient_policy_and_fail_a_slower_one() -> None:
    def rules(policy: dict[str, Any]) -> dict[str, Any]:
        base = {s: {"hit_rate_in_sight": 0.5, "path_error": 1.0, "return": 1.0} for s in SETTINGS}

        def merge(extra: dict[str, Any]) -> dict[str, Any]:
            return {s: {**base[s], **extra[s]} for s in SETTINGS}

        results = {
            "policy": merge(policy),
            "benchmark": merge(_results(2.0, 30.0)),
            "warm_start": merge(_results(5.0, 0.0)),
        }
        results["policy"]["mixed"]["return"] = 2.0
        return shootexam._rules(results)

    better = rules(_results(1.0, 40.0))
    assert all(better["kills_fast"].values())
    assert all(better["damage_per_round"].values())
    slower = rules(_results(2.0 + shootexam.KILL_TIME_MARGIN + 0.1, 40.0))
    assert not all(slower["kills_fast"].values())
    wasteful = rules(_results(1.0, 30.0 - shootexam.DAMAGE_MARGIN - 0.1))
    assert not all(wasteful["damage_per_round"].values())
    exactly = rules(_results(2.0 + shootexam.KILL_TIME_MARGIN, 30.0 - shootexam.DAMAGE_MARGIN))
    assert all(exactly["kills_fast"].values())
    assert all(exactly["damage_per_round"].values())


def test_the_aim_exam_kill_rules_pass_a_faster_more_efficient_policy_and_fail_a_slower_one() -> None:
    def per_kind(time: float, damage: float) -> dict[str, Any]:
        return {k: _results(time, damage) for k in aimexam.KINDS}

    bench = per_kind(2.0, 30.0)
    better = aimexam.kill_rules(per_kind(1.0, 40.0), bench, aimexam.KINDS)
    assert all(better["kills_fast"].values())
    assert all(better["damage_per_round"].values())
    slower = aimexam.kill_rules(per_kind(2.0 + aimexam.KILL_TIME_MARGIN + 0.1, 40.0), bench, aimexam.KINDS)
    assert not any(slower["kills_fast"].values())
    wasteful = aimexam.kill_rules(per_kind(1.0, 30.0 - aimexam.DAMAGE_MARGIN - 0.1), bench, aimexam.KINDS)
    assert not any(wasteful["damage_per_round"].values())
    exactly = aimexam.kill_rules(
        per_kind(2.0 + aimexam.KILL_TIME_MARGIN, 30.0 - aimexam.DAMAGE_MARGIN), bench, aimexam.KINDS
    )
    assert all(exactly["kills_fast"].values())
    assert all(exactly["damage_per_round"].values())
    assert aimexam.kill_rules(bench_without_kill(), bench_without_kill(), aimexam.KINDS) == {}


def bench_without_kill() -> dict[str, Any]:
    return {k: {s: {"time_to_first_hit": 1.0} for s in SETTINGS} for k in aimexam.KINDS}


def test_an_unknown_aim_group_is_a_config_error() -> None:
    with pytest.raises(Level0EnvError, match="aim_group"):
        _config(aim_group="elbow")


def _always_fires(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_policy(obs, key)._replace(fire=jnp.ones(obs.time.shape[0], jnp.bool_))


def test_a_goal_frozen_episode_records_no_more_damage_rounds_or_kills() -> None:
    config = _config(
        episode_seconds=4.0, reward_weights={"path_error": 0.0, "hit": 1.0, "goal": 1.0}, aim_group="head", guns="aim"
    )
    info = rollout(jax.random.key(3), config, _always_fires).info
    done = np.asarray(info.goal_done)
    after = np.cumsum(done, axis=0) > 0
    after[np.argmax(done, axis=0), np.arange(done.shape[1])] = False
    after &= done.any(axis=0)
    assert after.any()
    assert np.asarray(info.rounds)[after].sum() == 0.0
    assert np.asarray(info.damage)[after].sum() == 0.0
    killed = np.asarray(info.killed)
    for episode in np.nonzero(done.any(axis=0))[0]:
        end = int(np.argmax(done[:, episode]))
        assert (killed[end:, episode] == killed[end, episode]).all()
