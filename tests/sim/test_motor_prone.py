"""Prone as an ordered stance the motor applies: speed, eye, turn limit, hidden behind low cover, and the change."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim import jaxmotor, level0order, theater_values, turning
from mapgen.sim.jaxmotor import (
    CROUCH_EYE_HEIGHT,
    NEVER,
    PRONE_EYE_HEIGHT,
    STAND_EYE_HEIGHT,
    MotorState,
    idle_intents,
    motor_state,
    motor_step,
)
from mapgen.sim.level0env import Level0Config, reset, sight_clear
from tests.sim.test_hullfield import _field

DT = 1 / 64
FAR = [100000.0, 0.0, 0.0]


def _theater(key: str) -> float:
    return float(theater_values.stock_value(theater_values.load(), "player", "player_settings", key))  # type: ignore[arg-type]


def _intent(**fields: Any) -> Any:
    return jax.tree.map(lambda a: a[0], idle_intents(1))._replace(**fields)


def _step(state: MotorState, now: float, intent: Any) -> MotorState:
    nowhere = jnp.zeros((1, 3), jnp.float32)
    return motor_step(
        state, intent, jnp.float32(now), DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False),
        jax.random.key(0),
    )  # fmt: skip


def _walk(seconds: float, state: MotorState, start: float = 0.0, **fields: Any) -> MotorState:
    intent = _intent(has_move_point=jnp.bool_(True), move_point=jnp.asarray(FAR, jnp.float32), **fields)
    for i in range(round(seconds / DT)):
        state = _step(state, start + i * DT, intent)
    return state


def _prone_state() -> MotorState:
    return motor_state([0.0, 0.0, 0.0])._replace(
        eye=jnp.float32(STAND_EYE_HEIGHT),
        stance=jnp.int32(0),
        stance_until=jnp.float32(NEVER),
        stance_from=jnp.int32(0),
        prone_ready_at=jnp.float32(NEVER),
    )


def test_a_prone_bot_goes_at_the_theater_prone_speed_whatever_speed_it_asks_for() -> None:
    prone_speed = _theater("speed/speed_prone")
    assert prone_speed == 54.0
    for asked in (jnp.nan, 500.0):
        state = _walk(1.0, motor_state([0.0, 0.0, 0.0]), prone=jnp.bool_(True), speed=jnp.float32(asked))
        assert float(state.position[0]) == pytest.approx(prone_speed, abs=0.5)
    assert float(_walk(1.0, motor_state([0.0, 0.0, 0.0])).position[0]) > prone_speed * 2


def test_a_prone_order_reaches_the_motor_through_the_order_fields() -> None:
    order = level0order.Order(*[None] * len(level0order.Order._fields))._replace(
        speed=jnp.float32(jnp.nan), crouch=jnp.bool_(True), fire_mode=None, prone=jnp.bool_(True)
    )
    fields = level0order.gait_fields(order)
    state = _walk(1.0, motor_state([0.0, 0.0, 0.0]), **fields)
    assert float(state.position[0]) == pytest.approx(_theater("speed/speed_prone"), abs=0.5)


def test_the_prone_eye_is_the_engine_view_height_and_the_eye_goes_down_to_it() -> None:
    assert PRONE_EYE_HEIGHT == 16.0
    state = motor_state([0.0, 0.0, 0.0])._replace(eye=jnp.float32(STAND_EYE_HEIGHT))
    intent = _intent(prone=jnp.bool_(True))
    for i in range(200):
        state = _step(state, i * DT, intent)
    assert float(state.eye) == pytest.approx(PRONE_EYE_HEIGHT)
    for i in range(200):
        state = _step(state, i * DT, _intent())
    assert float(state.eye) == pytest.approx(STAND_EYE_HEIGHT)


def test_a_prone_bot_that_moves_turns_within_the_crawl_limit() -> None:
    crawl_yaw = turning.turn_limit("crawl").yaw
    stand_yaw = turning.turn_limit("stand").yaw
    assert crawl_yaw < stand_yaw
    state = motor_state([0.0, 0.0, 0.0])._replace(turn_rate=jnp.float32(1e6))
    ask = {"has_move_point": jnp.bool_(True), "move_point": jnp.asarray(FAR, jnp.float32)}
    view = jnp.asarray([170.0, 0.0], jnp.float32)
    prone = _step(state, 0.0, _intent(prone=jnp.bool_(True), view_change=view, **ask))
    standing = _step(state, 0.0, _intent(view_change=view, **ask))
    assert float(prone.yaw) == pytest.approx(crawl_yaw * DT, rel=1e-4)
    assert float(standing.yaw) == pytest.approx(stand_yaw * DT, rel=1e-4)


# A wall 50 units high midway between a standing watcher (eye 69) and a target: the sight line over it is at 56.5 for a
# crouched eye (44), so a crouch is seen, and at 42.5 for a prone eye (16), so prone is hidden.
def _low_wall() -> tuple[Any, ...]:
    field = _field((-10.0, -200.0, 0.0, 10.0, 200.0, 50.0))
    return (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))


@pytest.mark.parametrize(("height", "seen"), [(CROUCH_EYE_HEIGHT, True), (PRONE_EYE_HEIGHT, False)])
def test_cover_too_low_for_a_crouch_hides_a_prone_bot(height: float, seen: bool) -> None:
    grid = _low_wall()
    watcher = jnp.array([100.0, 0.0, STAND_EYE_HEIGHT])
    other = jnp.array([-100.0, 0.0, height])
    assert bool(sight_clear(grid, watcher, other)) is seen


def test_a_change_into_prone_moves_the_speed_from_the_old_stance_to_the_new(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jaxmotor, "PRONE_DOWN_SECONDS", 0.5)
    monkeypatch.setattr(jaxmotor, "PRONE_UP_SECONDS", 0.5)
    run, prone = _theater("speed/speed_run"), _theater("speed/speed_prone")
    down = _walk(0.5, _prone_state(), prone=jnp.bool_(True))
    # The speed falls in a straight line over the 0.5 s, so the bot covers the mean speed's distance.
    assert float(down.position[0]) == pytest.approx((run + prone) / 2 * 0.5, abs=1.5)
    crawled = _walk(0.5, down, start=0.5, prone=jnp.bool_(True))
    assert float(crawled.position[0] - down.position[0]) == pytest.approx(prone * 0.5, abs=0.5)
    # Getting up goes the other way.
    up = _walk(0.5, crawled._replace(position=jnp.zeros(3, jnp.float32)), start=2.0, prone=jnp.bool_(False))
    assert float(up.position[0]) == pytest.approx((run + prone) / 2 * 0.5, abs=1.5)


def test_a_crouch_does_not_hold_the_move(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jaxmotor, "PRONE_DOWN_SECONDS", 0.5)
    crouched = _walk(0.4, _prone_state(), crouch=jnp.bool_(True))
    assert float(crouched.position[0]) > 0.0


def test_a_bot_without_a_stance_state_keeps_none_when_it_goes_prone() -> None:
    after = _step(motor_state([0.0, 0.0, 0.0]), 0.0, _intent(prone=jnp.bool_(True)))
    assert after.stance is None
    assert after.stance_until is None


def _settle(state: MotorState, ticks: int, start: int = 0, **fields: Any) -> MotorState:
    intent = _intent(**fields)
    for i in range(start, start + ticks):
        state = _step(state, i * DT, intent)
    return state


# The engine's measured ticks of a change into prone, at 64 a second, and the eye it starts from.
@pytest.mark.parametrize(("stance", "eye", "ticks"), [(0, STAND_EYE_HEIGHT, 30), (1, CROUCH_EYE_HEIGHT, 17)])
def test_going_prone_lowers_the_eye_over_the_measured_ticks(stance: int, eye: float, ticks: int) -> None:
    start = _prone_state()._replace(stance=jnp.int32(stance), eye=jnp.float32(eye))
    move: dict[str, Any] = {
        "has_move_point": jnp.bool_(True),
        "move_point": jnp.asarray(FAR, jnp.float32),
        "prone": jnp.bool_(True),
    }
    before = _settle(start, ticks - 1, **move)
    assert float(before.eye) > PRONE_EYE_HEIGHT + 0.5
    after = _settle(before, 1, ticks - 1, **move)
    assert float(after.eye) == pytest.approx(PRONE_EYE_HEIGHT, abs=1e-3)
    # From the end of the change on, the bot goes at the crawl speed.
    crawl = _settle(after, 1, ticks, **move)
    assert float(crawl.position[0] - after.position[0]) == pytest.approx(_theater("speed/speed_prone") * DT, rel=1e-3)
    last = float(after.position[0] - before.position[0])
    assert last > _theater("speed/speed_prone") * DT * 1.01


@pytest.mark.parametrize(("stance", "wait"), [(0, 1.35), (1, 0.85)])
def test_a_prone_bot_cannot_get_up_before_the_game_lets_it(stance: int, wait: float) -> None:
    prone = _settle(_prone_state()._replace(stance=jnp.int32(stance)), 1, prone=jnp.bool_(True))
    # The last tick that starts before the wait is over, and the first that starts after it.
    last = int(wait / DT)
    for crouch in (False, True):
        ask = _intent(
            crouch=jnp.bool_(crouch), has_move_point=jnp.bool_(True), move_point=jnp.asarray(FAR, jnp.float32)
        )
        refused = _step(prone, last * DT, ask)
        assert int(refused.stance) == 2
        # Still at the prone speed, not the run or crouch speed.
        assert float(refused.position[0]) == pytest.approx(_theater("speed/speed_prone") * DT, rel=1e-3)
        up = _step(prone, (last + 1) * DT, ask)
        assert int(up.stance) == int(crouch)


def test_a_prone_bot_does_not_lean() -> None:
    state = _prone_state()._replace(lean=jnp.float32(1.0), lean_offsets=jnp.zeros(3, jnp.float32))
    ask = jnp.int32(jaxmotor.LEAN_RIGHT)
    prone = _step(state, 0.0, _intent(prone=jnp.bool_(True), lean=ask))
    assert float(prone.lean) == 0.0
    assert float(_step(state, 0.0, _intent(lean=ask)).lean) > 0.0


_ROWS = {
    "stand.prone": "PRONE_DOWN_SECONDS",
    "crouch.prone": "PRONE_FROM_CROUCH_SECONDS",
    "prone.stand": "PRONE_UP_SECONDS",
}


@pytest.mark.parametrize("change", sorted(_ROWS))
def test_the_prone_change_times_are_the_engine_rows(change: str) -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
    ticks = {
        int(v["expected"])
        for v in golden["values"]
        if str(v["name"]).startswith("stance_ticks.") and str(v["name"]).endswith(f".{change}.ticks")
    }
    if not ticks:
        pytest.skip(f"the engine has not measured stance_ticks.<weapon>.{change}.ticks yet")
    assert len(ticks) == 1, "the weapons disagree"
    assert getattr(jaxmotor, _ROWS[change]) == pytest.approx(ticks.pop() / 64)


def test_a_level0_environment_with_the_crouch_switch_gives_the_motor_a_stance_state() -> None:
    config = replace(Level0Config(batch=2, episode_seconds=1.0, map_seeds=2), crouch=True)
    state, _ = reset(jax.random.key(0), config)
    assert state.motors.stance is not None
    assert bool(jnp.all(state.motors.stance == 0))
    # Without these two the motor skips the change hold and the stand-up wait.
    for held_until in (state.motors.stance_until, state.motors.prone_ready_at):
        assert held_until is not None
        assert bool(jnp.all(held_until == NEVER))
