"""The gun model in the aim and move-and-shoot stages: modes, the learned reload bit, part-clip starts."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from mapgen.sim import level0env, level0guns
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.guns import GUNS
from mapgen.sim.level0env import Level0Config, reset, step
from mapgen.sim.shootstage import START_ROUNDS, MoveAndShootEnvironment, shooting_gun
from mapgen.sim.trainer import ACTION, GAUSSIAN, TrainConfig, to_intent

SMALL = TrainConfig(hidden=8, bc_steps=2, bc_episodes=4, bc_batch=16, rollout_episodes=4, episode_seconds=1.0)


def test_the_aim_stage_plays_the_full_gun() -> None:
    env = AimEnvironment(SMALL)
    assert env.train_config.guns == "full"
    assert env.train_config.start_rounds == START_ROUNDS
    state, obs = env.draw_episodes(jax.random.key(0), env.train_config)
    assert obs.ammo_estimate is not None
    assert not bool(state.gun_unlimited.any())


def test_the_move_and_shoot_stage_plays_the_full_gun() -> None:
    env = MoveAndShootEnvironment(SMALL)
    assert env.train_config.guns == "full"
    assert env.train_config.start_rounds == START_ROUNDS
    assert not bool(env.draw_episodes(jax.random.key(0), env.train_config)[0].gun_unlimited.any())


def test_the_move_and_shoot_episode_can_empty_a_magazine_at_the_cycle() -> None:
    gun = GUNS[level0guns.DEFAULT_WEAPON]
    assert gun.cycle is not None
    assert gun.magazine is not None
    seconds = shooting_gun(SMALL)["episode_seconds"]
    assert seconds > gun.cycle * gun.magazine


def test_a_longer_set_episode_is_kept() -> None:
    assert shooting_gun(SMALL.model_copy(update={"episode_seconds": 60.0}))["episode_seconds"] == 60.0


def test_the_reload_bit_is_the_last_choice() -> None:
    obs = reset(jax.random.key(0), Level0Config(batch=2, episode_seconds=1.0))[1]
    action = jnp.zeros((2, ACTION)).at[0, GAUSSIAN + 4].set(1.0)
    assert np.asarray(to_intent(obs, action).reload).tolist() == [True, False]


def test_part_clip_starts_are_drawn_from_one_to_the_magazine() -> None:
    config = Level0Config(batch=64, episode_seconds=1.0, guns="full", start_rounds=1.0)
    state, obs = reset(jax.random.key(1), config)
    clips = np.asarray(state.gun["clip"])[:, 0]
    magazine = GUNS[level0guns.DEFAULT_WEAPON].magazine
    assert magazine is not None
    assert clips.min() >= 1
    assert clips.max() <= magazine
    assert len(set(clips.tolist())) > 3
    assert np.asarray(obs.ammo_estimate).tolist() == clips.astype(float).tolist()


def test_no_part_clip_start_keeps_every_gun_full() -> None:
    state, _ = reset(jax.random.key(1), Level0Config(batch=16, episode_seconds=1.0, guns="full"))
    assert set(np.asarray(state.gun["clip"])[:, 0].tolist()) == {GUNS[level0guns.DEFAULT_WEAPON].magazine}


def test_a_dry_learner_that_asks_reloads() -> None:
    config = Level0Config(batch=4, episode_seconds=2.0, guns="full", start_rounds=1.0)
    state, obs = reset(jax.random.key(2), config)
    state = state._replace(
        gun={**state.gun, "clip": jnp.zeros_like(state.gun["clip"]), "estimate": jnp.zeros_like(state.gun["estimate"])}
    )
    action = jnp.zeros((4, ACTION)).at[:, GAUSSIAN + 4].set(1.0)
    result = step(state, to_intent(obs, action))
    assert bool(result.observation.reloading.all())


def test_stage_resets_are_byte_identical_across_runs() -> None:
    config = Level0Config(batch=8, episode_seconds=1.0, guns="full", start_rounds=0.5)
    first = np.asarray(reset(jax.random.key(5), config)[0].gun["clip"])
    second = np.asarray(reset(jax.random.key(5), config)[0].gun["clip"])
    assert first.tobytes() == second.tobytes()


def test_each_gun_stage_trains_a_few_iterations() -> None:
    for environment in (AimEnvironment, MoveAndShootEnvironment):
        env = environment(SMALL)
        state = env.start(None)
        for step_number in range(2):
            state = env.step(state, step_number)
        assert state.step == 2


def test_a_policy_that_asked_for_reloads_in_the_unlimited_gun_stops_asking_in_the_full_gun_stage() -> None:
    env = MoveAndShootEnvironment(SMALL)
    params = env.trainer._initial().params
    logits_layer = f"Dense_{SMALL.depth + 1}"
    inner = dict(params["params"])
    # The aim stage never trained the reload output: it holds a leftover that asks for a reload on every step.
    inner[logits_layer] = {**inner[logits_layer], "bias": inner[logits_layer]["bias"].at[4].set(5.0)}
    checkpoint = bytes(serialization.to_bytes({"params": {**params, "params": inner}}))
    asked = level0env.rollout(
        jax.random.key(3), replace(env.train_config, batch=8, holdout=False), env._policy(env.start(checkpoint))
    ).actions.reload
    assert float(np.asarray(asked).mean()) < 0.1
