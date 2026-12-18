"""Crouch as a level-0 action: the eye follows the stance, low cover hides a crouched bot, and the switch."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.model.exposure import CROUCH_EYE_HEIGHT as MODEL_CROUCH_EYE
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import hullfield, trainer
from mapgen.sim.jaxmotor import (
    CROUCH_EYE_HEIGHT,
    STAND_EYE_HEIGHT,
    MotorState,
    idle_intents,
    motor_state,
    motor_step,
)
from mapgen.sim.level0env import Level0Config, eye_height, reset, rollout, scripted_policy, sight_clear, step
from tests.sim.test_hullfield import _field

DT = 1 / 64
# The engine's ticks (64 a second) from the crouch press, and from its release, until the eye stops moving, from the
# engine log (`stance_ticks`): the same for every weapon and try.
CROUCH_TICKS = 14
STAND_UP_TICKS = 13
SMALL = Level0Config(batch=8, episode_seconds=1.0, map_seeds=2)


def _step(state: MotorState, now: float, crouch: bool) -> MotorState:
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(crouch=jnp.bool_(crouch))
    nowhere = jnp.zeros((1, 3), jnp.float32)
    return motor_step(
        state, intent, jnp.float32(now), DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False),
        jax.random.key(0),
    )  # fmt: skip


def _ticks(seconds: float) -> int:
    return round(seconds / DT)


def _eye_after(ticks: int, crouch: bool, start: float = STAND_EYE_HEIGHT) -> float:
    state = motor_state([0.0, 0.0, 0.0])._replace(eye=jnp.float32(start))
    for i in range(ticks):
        state = _step(state, i * DT, crouch)
    return float(state.eye)


def test_the_eye_heights_are_the_ones_the_map_and_the_exposure_model_use() -> None:
    assert STAND_EYE_HEIGHT == EYE_HEIGHT
    assert CROUCH_EYE_HEIGHT == MODEL_CROUCH_EYE


def test_a_crouch_lowers_the_eye_over_the_measured_ticks_and_standing_raises_it_again() -> None:
    assert _eye_after(CROUCH_TICKS - 1, True) > CROUCH_EYE_HEIGHT + 0.1
    assert _eye_after(CROUCH_TICKS, True) == pytest.approx(CROUCH_EYE_HEIGHT)
    assert _eye_after(STAND_UP_TICKS - 1, False, CROUCH_EYE_HEIGHT) < STAND_EYE_HEIGHT - 0.1
    assert _eye_after(STAND_UP_TICKS, False, CROUCH_EYE_HEIGHT) == pytest.approx(STAND_EYE_HEIGHT)


def test_a_bot_without_an_eye_state_keeps_none_when_it_crouches() -> None:
    assert _step(motor_state([0.0, 0.0, 0.0]), 0.0, True).eye is None
    assert float(eye_height(motor_state([0.0, 0.0, 0.0]))) == EYE_HEIGHT


# A wall 58 units high between two standing bots on a hull field: a standing eye (64) sees over it, a crouched one (44)
# does not.
def _wall_grid() -> tuple[Any, ...]:
    field = _field((-10.0, -200.0, 0.0, 10.0, 200.0, 58.0))
    return (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))


@pytest.mark.parametrize(("height", "seen"), [(STAND_EYE_HEIGHT, True), (CROUCH_EYE_HEIGHT, False)])
def test_low_cover_hides_a_crouched_eye_and_not_a_standing_one(height: float, seen: bool) -> None:
    grid = _wall_grid()
    standing = jnp.array([100.0, 0.0, STAND_EYE_HEIGHT])
    other = jnp.array([-100.0, 0.0, height])
    assert bool(sight_clear(grid, standing, other)) is seen
    assert bool(sight_clear(grid, other, standing)) is seen
    assert hullfield.STANCE_HEIGHTS[1] > 0


def test_the_crouch_switch_is_off_by_default_and_gives_no_eye_state() -> None:
    assert Level0Config().crouch is False
    assert trainer.TrainConfig().crouch is False
    state, _ = reset(jax.random.key(0), SMALL)
    assert state.motors.eye is None
    on, _ = reset(jax.random.key(0), replace(SMALL, crouch=True))
    assert np.all(np.asarray(on.motors.eye) == STAND_EYE_HEIGHT)


def test_a_learner_that_asks_to_crouch_lowers_its_eye_in_the_environment() -> None:
    config = replace(SMALL, crouch=True)
    state, _ = reset(jax.random.key(7), config)
    ask = idle_intents(config.batch)._replace(crouch=jnp.ones(config.batch, jnp.bool_))
    for _ in range(_ticks(0.5)):
        state = step(state, ask).state
    eye = np.asarray(state.motors.eye)
    assert np.allclose(eye[:, 0], CROUCH_EYE_HEIGHT)
    assert np.allclose(eye[:, 1], STAND_EYE_HEIGHT)


def _bytes(tree: object) -> bytes:
    return b"".join(np.asarray(leaf).tobytes() for leaf in jax.tree.leaves(tree))


def test_with_the_switch_off_a_crouch_intent_does_not_change_the_sight_or_exposure() -> None:
    def crouch_always(obs: Any, key: jax.Array) -> Any:
        return scripted_policy(obs, key)._replace(crouch=jnp.zeros(obs.time.shape[0], jnp.bool_))

    plain = rollout(jax.random.key(7), SMALL, scripted_policy)
    asked = rollout(jax.random.key(7), SMALL, crouch_always)
    assert _bytes(plain.observations) == _bytes(asked.observations)
    assert _bytes(plain.info) == _bytes(asked.info)


def test_the_network_chooses_crouch_and_to_intent_reads_it() -> None:
    assert trainer.extra_choices(trainer.TrainConfig()) == 0
    assert trainer.extra_choices(trainer.TrainConfig(lean=True)) == trainer.LEAN_CHOICES
    on = trainer.TrainConfig(crouch=True)
    assert trainer.extra_choices(on) == trainer.LEAN_CHOICES + trainer.CROUCH_CHOICES
    _, obs = reset(jax.random.key(0), replace(SMALL, batch=4))
    action = jnp.zeros((4, trainer.ACTION + 4), jnp.float32).at[:, trainer.ACTION + 3].set(jnp.array([0, 1, 0, 1.0]))
    assert np.asarray(trainer.to_intent(obs, action).crouch).tolist() == [False, True, False, True]
    off = trainer.to_intent(obs, jnp.ones((4, trainer.ACTION + 3), jnp.float32))
    assert not np.any(np.asarray(off.crouch))
