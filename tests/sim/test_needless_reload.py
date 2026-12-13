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
from mapgen.sim.trainer import RELOAD_CHOICE, TrainConfig, features

PPO_STEPS = 6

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


def _hold_reload(obs: Observation, key: jax.Array) -> Any:
    """Fires a round or two at the start, then only asks for reloads: every reload begins with a nearly full clip.
    (A bot that believes its gun is full does not reload.)"""
    return _always_reload(obs, key)._replace(fire=obs.time < 0.15)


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


def _reload_probability(env: MoveAndShootEnvironment, state: Any) -> float:
    """The mean probability the sampled policy asks for a reload, over the states of a rollout of the greedy one."""
    trainer = env.trainer
    played = rollout(jax.random.key(2), replace(env.train_config, batch=16), env._policy(state))
    logits = trainer._apply(state.params, features(played.observations, trainer.config.senses))[1]
    return float(jax.nn.sigmoid(logits[..., RELOAD_CHOICE]).mean())


def test_a_few_ppo_steps_from_dont_reload_do_not_raise_the_reload_probability() -> None:
    config = TrainConfig(
        hidden=8,
        rollout_episodes=16,
        exam_episodes=8,
        episode_seconds=6.0,
        bc_steps=1,
        ppo_iterations=PPO_STEPS,
        ppo_epochs=2,
        exam_rewards=True,
    )
    env = MoveAndShootEnvironment(config)
    state = env.start(None)
    before = _reload_probability(env, state)
    for step in range(PPO_STEPS):
        state = env.step(state, step)
    after = _reload_probability(env, state)
    assert before < 0.05
    assert after <= before + 0.01


def test_a_step_of_needless_reload_in_sight_costs_the_weight_times_the_charge_and_an_empty_reload_costs_nothing() -> (
    None
):
    weights = {"path_error": 0.0, "hit": 1.0, "shot": 0.1, "bad_reload": 0.2}
    config = replace(SMALL, episode_seconds=8.0, reward_weights=weights)
    held = rollout(jax.random.key(4), config, _hold_reload)
    reloading = np.asarray(held.info.reloading) & np.asarray(held.info.in_sight)
    assert reloading.sum() > 4
    # A reload gives no hit and no round, so a step of it pays only the bad gun charge: at least four times the
    # step's length at the weight, the throw-away of the rounds aside.
    cost = -np.asarray(held.rewards)[reloading]
    assert (cost >= 4.0 * 0.2 * config.dt - 1e-6).all()
    emptied = rollout(jax.random.key(4), config, _never_reload)
    after_first = np.asarray(emptied.info.reloading)[1:] & np.asarray(emptied.info.reloading)[:-1]
    assert after_first.sum() > 0
    assert (np.asarray(emptied.info.bad_reload)[1:][after_first] == 0.0).all()
