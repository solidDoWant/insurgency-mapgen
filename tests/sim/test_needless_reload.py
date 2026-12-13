"""A reload begun with a nearly full clip in sight costs more than firing, the exams log how much of the time in
sight the bot spends reloading, and a policy trained from "don't reload" does not drift back to reloading."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, positionalexam
from mapgen.sim.curriculum import RELOAD_SHARE_ALERT_FACTOR, reloads_too_much
from mapgen.sim.level0env import (
    MIN_SIGHT_SHARE,
    Level0Config,
    Observation,
    StepInfo,
    rollout,
    scripted_policy,
    sight_scores,
)
from mapgen.sim.shootstage import MoveAndShootEnvironment
from mapgen.sim.trainer import TrainConfig

SMALL = Level0Config(
    batch=16,
    episode_seconds=6.0,
    guns="full",
    min_sight_share=MIN_SIGHT_SHARE,
    reward_weights={"path_error": 0.0, "hit": 0.0, "bad_reload": 1.0},
)


def _always_reload(obs: Observation, key: jax.Array) -> Any:
    batch = obs.time.shape[0]
    return scripted_policy(obs, key)._replace(reload=jnp.ones(batch, jnp.bool_))


def _never_reload(obs: Observation, key: jax.Array) -> Any:
    batch = obs.time.shape[0]
    return scripted_policy(obs, key)._replace(fire=jnp.ones(batch, jnp.bool_), reload=jnp.zeros(batch, jnp.bool_))


def test_every_second_of_a_reload_begun_with_a_full_clip_in_sight_is_charged() -> None:
    config = replace(SMALL, guns="full")
    played = rollout(jax.random.key(4), config, _always_reload)
    info = played.info
    reloading = np.asarray(info.reloading) & np.asarray(info.in_sight)
    bad = np.asarray(info.bad_reload)
    assert reloading.sum() > 4
    # Each step of the reload in sight is a bad second at least the step's length, whatever the throw-away term adds.
    assert (bad[reloading] >= config.dt - 1e-6).all()


def test_a_bot_with_an_empty_magazine_reloads_without_asking() -> None:
    config = replace(SMALL, episode_seconds=8.0)
    played = rollout(jax.random.key(4), config, _never_reload)
    assert not np.asarray(played.actions.reload).any()
    assert np.asarray(played.info.reloading).any()


def test_reload_share_is_the_counted_steps_in_sight_with_a_reload_under_way() -> None:
    yes, no = True, False
    in_sight = np.array([[yes, yes], [yes, yes], [no, yes], [yes, no]])
    counted = np.array([[no, yes], [yes, yes], [yes, yes], [yes, yes]])
    reloading = np.array([[yes, no], [yes, yes], [yes, no], [no, yes]])
    info = StepInfo(
        path_error=np.zeros((4, 2)),
        hit=np.zeros((4, 2), bool),
        counted=counted,
        reached=None,
        fell=None,
        exposed=None,
        map_id=None,
        style=None,
        in_sight=in_sight,
        reloading=reloading,
    )
    # Counted steps in sight: (0,1) (1,0) (1,1) (2,1) (3,0); of them reloading: (1,0) (1,1) -> 2 of 5.
    assert sight_scores(info, 0.5)["reload_share"] == pytest.approx(2 / 5)


def _exam(policy: float, scripted: float) -> dict[str, Any]:
    return {
        s: {"policy": {"reload_share": policy}, "scripted": {"reload_share": scripted}} for s in ("training", "holdout")
    }


def test_the_reload_alert_is_a_multiple_of_the_scripted_share_and_exactly_the_multiple_is_fine() -> None:
    assert RELOAD_SHARE_ALERT_FACTOR == 1.5
    assert reloads_too_much(_exam(0.51, 0.34)) is False
    assert reloads_too_much(_exam(0.52, 0.34)) is True
    assert reloads_too_much(_exam(0.1, 0.0)) is None
    assert reloads_too_much({}) is None


def test_the_scripted_positional_bot_reloads_when_its_count_says_empty() -> None:
    config = positionalexam.positional_config(replace(SMALL, batch=4))
    _, obs = level0env.reset(jax.random.key(1), config, level0env.map_tables(config))
    empty = obs._replace(ammo_estimate=jnp.array([0.0, 0.4, 0.5, 9.0]))
    reload = np.asarray(positionalexam.scripted_positional(empty, jax.random.key(0)).reload)
    assert reload.tolist() == [True, True, False, False]


def test_a_few_ppo_steps_from_dont_reload_do_not_raise_the_reload_request_rate() -> None:
    config = TrainConfig(
        hidden=8,
        rollout_episodes=8,
        exam_episodes=8,
        episode_seconds=3.0,
        bc_steps=1,
        ppo_iterations=3,
        ppo_epochs=1,
        exam_rewards=True,
    )
    env = MoveAndShootEnvironment(config)
    state = env.start(None)
    played = rollout(jax.random.key(2), replace(env.train_config, batch=8), env._policy(state))
    before = float(np.asarray(played.actions.reload).mean())
    for step in range(3):
        state = env.step(state, step)
    played = rollout(jax.random.key(2), replace(env.train_config, batch=8), env._policy(state))
    after = float(np.asarray(played.actions.reload).mean())
    assert before < 0.05
    assert after <= before + 0.05
