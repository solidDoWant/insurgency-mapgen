"""Lean (the Q and E keys) as a level-0 action: the measured offsets, the lean speed and the switch."""

from __future__ import annotations

import functools
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import positionalexam, trainer
from mapgen.sim.jaxmotor import (
    CROUCH_EYE_HEIGHT,
    LEAN_LEFT,
    LEAN_NONE,
    LEAN_RIGHT,
    STAND_EYE_HEIGHT,
    MotorState,
    idle_intents,
    motor_state,
    motor_step,
)
from mapgen.sim.level0env import Level0Config, Level0State, reset, scripted_policy, step
from mapgen.sim.regions import SIGHT_GRID, Region
from tests.sim.level0_shared import SMALL, play, tree_bytes

DT = 1 / 64
# Measured in the engine with a puppet leaning fully: the shot start (y to the left, z up) and the head (y to the
# left), in units against the same player upright.
MEASURED = {
    (False, LEAN_LEFT): (14.0, -11.0, 16.73),
    (False, LEAN_RIGHT): (-27.0, -11.0, -29.66),
    (True, LEAN_LEFT): (11.0, -2.0, 9.85),
    (True, LEAN_RIGHT): (-25.0, -2.0, -30.0),
}
# The engine's count of ticks (64 a second) a full lean takes, from the engine log (`lean_ticks`).
FULL_LEAN_TICKS = 17


@jax.jit
def _step(state: MotorState, now: Any, lean: Any, crouch: Any) -> MotorState:
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(crouch=crouch, lean=lean)
    nowhere = jnp.zeros((1, 3), jnp.float32)
    return motor_step(
        state, intent, now, DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False),
        jax.random.key(0),
    )  # fmt: skip


def _stepped(state: MotorState, ticks: int, lean: int | None, crouch: bool = False) -> MotorState:
    asked = None if lean is None else jnp.int32(lean)
    for i in range(ticks):
        state = _step(state, jnp.float32(i * DT), asked, jnp.bool_(crouch))
    return state


def _leaning(ticks: int, lean: int | None, crouch: bool = False) -> MotorState:
    upright = motor_state([0.0, 0.0, 0.0])._replace(lean=jnp.float32(0.0), lean_offsets=jnp.zeros(3, jnp.float32))
    return _stepped(upright, ticks, lean, crouch)


@pytest.mark.parametrize(("crouch", "side"), sorted(MEASURED))
def test_a_full_lean_moves_the_shot_start_and_head_by_the_measured_offsets(crouch: bool, side: int) -> None:
    state = _leaning(64, side, crouch)
    assert float(state.lean) == side
    np.testing.assert_allclose(np.asarray(state.lean_offsets), MEASURED[crouch, side], atol=1e-4)


def test_a_lean_takes_the_measured_ticks_to_reach_full_and_comes_back_upright() -> None:
    ticks = FULL_LEAN_TICKS
    assert float(_leaning(ticks - 1, LEAN_RIGHT).lean) < 1.0
    full = _leaning(ticks, LEAN_RIGHT)
    assert float(full.lean) == 1.0
    back = _stepped(full, ticks, None)
    assert float(back.lean) == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(np.asarray(back.lean_offsets), 0.0, atol=1e-4)


def _walking_lean(state: MotorState, ticks: int, lean: int, crouch: bool, speed: float) -> MotorState:
    """The bot walks at `speed` toward a point far ahead and holds the lean."""
    nowhere = jnp.zeros((1, 3), jnp.float32)
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(
        crouch=jnp.bool_(crouch),
        lean=jnp.int32(lean),
        has_move_point=jnp.bool_(speed > 0),
        move_point=jnp.array([1e6, 0.0, 0.0], jnp.float32),
        speed=jnp.float32(speed),
    )
    for i in range(ticks):
        state = motor_step(
            state, intent, jnp.float32(i * DT), DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False),
            jax.random.key(0),
        )  # fmt: skip
    return state


@pytest.mark.parametrize(
    ("crouch", "side", "sideways"),
    [(False, LEAN_LEFT, 8.0), (False, LEAN_RIGHT, -12.0), (True, LEAN_LEFT, 5.0), (True, LEAN_RIGHT, -8.0)],
)
def test_a_walking_bot_leans_to_the_moving_offset_of_the_theater_and_all_the_way_once_it_stops(
    crouch: bool, side: int, sideways: float
) -> None:
    full, down, _ = MEASURED[crouch, side]
    upright = motor_state([0.0, 0.0, 0.0])._replace(lean=jnp.float32(0.0), lean_offsets=jnp.zeros(3, jnp.float32))
    walking = _walking_lean(upright, 40, side, crouch, 40.0)
    assert float(walking.position[0]) > 1.0
    shot = np.asarray(walking.lean_offsets)[:2]
    np.testing.assert_allclose(shot, [sideways, down * sideways / full], atol=1e-3)
    # Stopped, and still holding the key: the full lean.
    stopped = _walking_lean(walking, 60, side, crouch, 0.0)
    np.testing.assert_allclose(np.asarray(stopped.lean_offsets)[:2], [full, down], atol=1e-3)


GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
MEASURED_OFFSETS = {r["name"]: r for r in GOLDEN["values"] if r["name"].startswith("lean_offset.")}


@pytest.mark.parametrize("side", [LEAN_LEFT, LEAN_RIGHT], ids=["left", "right"])
@pytest.mark.parametrize("stance", ["stand", "walk", "crouch", "crouch_walk"])
def test_a_held_lean_puts_the_eye_where_the_game_does(stance: str, side: int) -> None:
    crouch = stance.startswith("crouch")
    upright = motor_state([0.0, 0.0, 0.0])._replace(lean=jnp.float32(0.0), lean_offsets=jnp.zeros(3, jnp.float32))
    leaned = _walking_lean(upright, 40, side, crouch, 40.0 if stance.endswith("walk") else 0.0)
    across, down = (float(x) for x in np.asarray(leaned.lean_offsets)[:2])
    eye = (CROUCH_EYE_HEIGHT if crouch else STAND_EYE_HEIGHT) + down
    for name, played in (("side", abs(across)), ("eye", eye)):
        row = MEASURED_OFFSETS[f"lean_offset.{stance}.{'left' if side < 0 else 'right'}.{name}"]
        assert played == pytest.approx(row["expected"], abs=row["tolerance"])


def test_a_bot_without_a_lean_state_ignores_a_lean_intent() -> None:
    plain = motor_state([0.0, 0.0, 0.0])
    asked = _stepped(plain, 1, LEAN_RIGHT)
    assert asked.lean is None
    assert asked.lean_offsets is None


def _lean_always(obs: Any, key: jax.Array) -> Any:
    return scripted_policy(obs, key)._replace(lean=jnp.full(obs.time.shape[0], LEAN_RIGHT, jnp.int32))


def test_the_lean_switch_is_off_by_default() -> None:
    assert Level0Config().lean is False
    assert trainer.TrainConfig().lean is False
    state, _ = reset(jax.random.key(0), SMALL)
    assert state.motors.lean is None
    assert state.history.lean is None


def test_with_the_switch_off_a_lean_intent_changes_nothing() -> None:
    plain = play(7, SMALL, scripted_policy)
    asked = play(7, SMALL, _lean_always)
    assert tree_bytes(plain.observations) == tree_bytes(asked.observations)
    assert tree_bytes(plain.rewards) == tree_bytes(asked.rewards)
    assert tree_bytes(plain.info) == tree_bytes(asked.info)


def test_with_the_switch_off_the_network_and_its_actions_are_as_without_lean() -> None:
    net = trainer.Level0Net(hidden=8)
    params = net.init(jax.random.key(0), jnp.zeros((1, 4), jnp.float32))
    _, logits, _, _ = net.apply(params, jnp.zeros((1, 4), jnp.float32))  # ty: ignore[invalid-assignment]
    assert logits.shape[-1] == trainer.CHOICES
    _, obs = reset(jax.random.key(0), SMALL)
    assert trainer.to_intent(obs, jnp.ones((8, trainer.ACTION + 1), jnp.float32)).lean is None


def test_with_the_switch_on_the_network_chooses_a_lean_left_or_right() -> None:
    net = trainer.Level0Net(hidden=8, extra_choices=trainer.LEAN_CHOICES)
    params = net.init(jax.random.key(0), jnp.zeros((1, 4), jnp.float32))
    _, logits, _, _ = net.apply(params, jnp.zeros((1, 4), jnp.float32))  # ty: ignore[invalid-assignment]
    assert logits.shape[-1] == trainer.CHOICES + 3
    _, obs = reset(jax.random.key(0), SMALL)
    choices = jnp.asarray([[0, 0], [1, 0], [0, 1], [1, 1]] * 2, jnp.float32)
    action = jnp.zeros((8, trainer.ACTION + 3), jnp.float32).at[:, trainer.ACTION + 1 :].set(choices)
    lean = trainer.to_intent(obs, action).lean
    assert np.asarray(lean).tolist() == [LEAN_NONE, LEAN_LEFT, LEAN_RIGHT, LEAN_NONE] * 2


def _lean_batch(batch: int, lean: int = LEAN_RIGHT) -> Any:
    return idle_intents(batch)._replace(lean=jnp.full(batch, lean, jnp.int32))


# A region whose target (area 0) sees area 1 only along its half y >= 0: a bot standing at y = -40 in area 1 is
# behind cover; leaning right while it faces along -x moves its head about 30 units toward +y, into sight.
CENTERS = np.array([[0, 0, 0], [300, 0, 0], [0, 300, 0]], np.float32)
BOUNDS = np.array([[-20, -20, 20, 20], [200, -100, 400, 100], [-100, 200, 100, 400]], np.float32)
BEHIND_COVER = np.array([300.0, -40.0, 0.0], np.float32)


def _cover_region() -> Region:
    g = SIGHT_GRID
    sight = np.zeros((3, 3, g, g), np.bool_)
    sight[0, 1, :, g // 2 :] = True
    sight[0, 0] = True
    return Region("fixture@0", 0, (0, 1, 2), CENTERS, ((1, 2), (0,), (0,)), np.ones((3, 3), np.bool_),
                  bounds=BOUNDS, sight=sight)  # fmt: skip


def _held(state: Level0State) -> Level0State:
    batch = state.motors.position.shape[0]
    position = state.motors.position.at[:, 0].set(jnp.asarray(BEHIND_COVER)).at[:, 1].set(CENTERS[0])
    return state._replace(
        motors=state.motors._replace(position=position, yaw=state.motors.yaw.at[:, 0].set(180.0)),
        target_route=jnp.broadcast_to(jnp.asarray(CENTERS[0]), state.target_route.shape),
        route=jnp.broadcast_to(jnp.asarray(BEHIND_COVER), state.route.shape),
        route_arc=jnp.zeros_like(state.route_arc),
        progress=jnp.zeros(batch, jnp.int32),
    )


@functools.cache
def _drawn_with_lean() -> tuple[Level0Config, Level0State]:
    """Episodes of the cover region with the lean switch on. Their reset and step compile for 12 s, so the tests that
    need the switch share them."""
    config = positionalexam.positional_config(
        Level0Config(batch=4, episode_seconds=1.0, fixed_maps=(_cover_region(),), lean=True)
    )
    return config, reset(jax.random.key(0), config)[0]


@pytest.fixture(autouse=True, scope="module")
def _forget_drawn() -> Iterator[None]:
    yield
    _drawn_with_lean.cache_clear()


def test_with_the_switch_on_a_learner_that_asks_to_lean_leans() -> None:
    config, state = _drawn_with_lean()
    for _ in range(32):
        state = step(state, _lean_batch(config.batch)).state
    lean = np.asarray(state.motors.lean)
    assert np.all(lean[:, 0] == 1.0)
    assert np.all(lean[:, 1] == 0.0)


@pytest.mark.parametrize(("lean", "seen"), [(LEAN_NONE, False), (LEAN_LEFT, False), (LEAN_RIGHT, True)])
def test_leaning_out_of_cover_shows_the_head_to_the_target(lean: int, seen: bool) -> None:
    config, state = _drawn_with_lean()
    state = _held(state)
    exposed = []
    for _ in range(config.steps):
        result = step(state, _lean_batch(config.batch, lean))
        state = result.state
        exposed.append(np.asarray(result.info.exposed))
    assert bool(np.any(exposed)) is seen
