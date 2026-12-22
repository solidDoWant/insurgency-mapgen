"""The gun model in the aim and move-and-shoot stages: modes, no reload column in the action, part-clip starts."""

from __future__ import annotations

import functools
from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0guns
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.guns import GUNS
from mapgen.sim.level0env import Level0Config, reset, step
from mapgen.sim.shootstage import START_ROUNDS, MoveAndShootEnvironment, shooting_gun
from mapgen.sim.trainer import ACTION, GAUSSIAN, TrainConfig, to_intent
from tests.sim.level0_shared import quick_compiles

SMALL = TrainConfig(hidden=8, rollout_episodes=4, episode_seconds=1.0)
# Each configuration compiles its own reset (about 6 s), so the tests share two: every gun with a part clip and an
# aim order, and every gun full.
PART_CLIPS = Level0Config(batch=64, episode_seconds=1.0, guns="full", start_rounds=1.0, orders=True, order_stage="aim")
FULL_CLIPS = Level0Config(batch=64, episode_seconds=1.0, guns="full")


@functools.cache
def _stage(environment: Any) -> Any:
    """The stage's environment, which compiles its own reset. It keeps no state between calls but its last log."""
    return environment(SMALL)


@pytest.fixture(autouse=True, scope="module")
def _forget_stages() -> Iterator[None]:
    yield
    _stage.cache_clear()


def test_the_aim_stage_plays_the_full_gun() -> None:
    env = _stage(AimEnvironment)
    assert env.train_config.guns == "full"
    assert env.train_config.start_rounds == START_ROUNDS
    state, obs = env.draw_episodes(jax.random.key(0), env.train_config)
    assert obs.ammo_estimate is not None
    assert not bool(state.gun_unlimited.any())


def test_the_move_and_shoot_stage_plays_the_full_gun() -> None:
    env = _stage(MoveAndShootEnvironment)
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


def test_the_action_has_no_reload_column() -> None:
    assert ACTION == GAUSSIAN + 6
    obs = reset(jax.random.key(1), FULL_CLIPS)[1]
    assert not bool(to_intent(obs, jnp.ones((64, ACTION))).reload.any())


def test_part_clip_starts_are_drawn_from_one_to_the_magazine() -> None:
    state, obs = reset(jax.random.key(1), PART_CLIPS)
    clips = np.asarray(state.gun["clip"])[:, 0]
    magazine = GUNS[level0guns.DEFAULT_WEAPON].magazine
    assert magazine is not None
    assert clips.min() >= 1
    assert clips.max() <= magazine
    assert len(set(clips.tolist())) > 3
    assert np.asarray(obs.ammo_estimate).tolist() == clips.astype(float).tolist()


def test_no_part_clip_start_keeps_every_gun_full() -> None:
    state, _ = reset(jax.random.key(1), FULL_CLIPS)
    assert set(np.asarray(state.gun["clip"])[:, 0].tolist()) == {GUNS[level0guns.DEFAULT_WEAPON].magazine}


def test_a_dry_learner_reloads_on_its_order_alone() -> None:
    state, obs = reset(jax.random.key(2), PART_CLIPS)
    state = state._replace(
        gun={**state.gun, "clip": jnp.zeros_like(state.gun["clip"]), "estimate": jnp.zeros_like(state.gun["estimate"])}
    )
    result = step(state, to_intent(obs, jnp.ones((64, ACTION))))
    assert bool(result.observation.reloading.all())


def test_stage_resets_are_byte_identical_across_runs() -> None:
    first = np.asarray(reset(jax.random.key(5), PART_CLIPS)[0].gun["clip"])
    second = np.asarray(reset(jax.random.key(5), PART_CLIPS)[0].gun["clip"])
    assert first.tobytes() == second.tobytes()


def test_each_gun_stage_trains_a_few_iterations() -> None:
    for environment in (AimEnvironment, MoveAndShootEnvironment):
        env = _stage(environment)
        with quick_compiles():
            state = env.start(None)
            for step_number in range(2):
                state = env.step(state, step_number)
        assert state.step == 2
