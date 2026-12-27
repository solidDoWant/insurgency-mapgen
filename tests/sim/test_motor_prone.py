"""Prone as an ordered stance the motor applies: speed, eye, turn limit, hidden behind low cover, and the change."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jaxmotor, level0order, settings, theater_values, turning, weightmotion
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
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.sightfield import grid_of
from tests.sim.test_hullfield import _field

DT = 1 / 64
FAR = [100000.0, 0.0, 0.0]


def _golden() -> dict[str, float]:
    """The measured numbers of the engine, by name."""
    path = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["values"]
    return {row["name"]: row["expected"] for row in rows if isinstance(row.get("expected"), int | float)}


def _theater(key: str) -> float:
    value = theater_values.stock_value(theater_values.load(), "player", "player_settings", key)
    assert isinstance(value, int | float | str)
    return float(value)


def _intent(**fields: Any) -> Any:
    return jax.tree.map(lambda a: a[0], idle_intents(1))._replace(**fields)


def _step(state: MotorState, now: float, intent: Any, values: settings.PlayValues = settings.GAME_VALUES) -> MotorState:
    nowhere = jnp.zeros((1, 3), jnp.float32)
    return motor_step(
        state, intent, jnp.float32(now), DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False),
        jax.random.key(0), values=values,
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
        crawl_time=jnp.float32(0.0),
        prone_yaw=jnp.float32(0.0),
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
    return grid_of(field)


@pytest.mark.parametrize(("height", "seen"), [(CROUCH_EYE_HEIGHT, True), (PRONE_EYE_HEIGHT, False)])
def test_cover_too_low_for_a_crouch_hides_a_prone_bot(height: float, seen: bool) -> None:
    grid = _low_wall()
    watcher = jnp.array([100.0, 0.0, STAND_EYE_HEIGHT])
    other = jnp.array([-100.0, 0.0, height])
    assert bool(sight_clear(grid, watcher, other)) is seen


def _running() -> MotorState:
    """A bot at a full run that speeds up and slows down by the weight of its kit."""
    curves = jnp.asarray(weightmotion.curves_at(0.0), jnp.float32)
    walk = weightmotion.at_rest(RUN_SPEED)._replace(velocity=jnp.asarray([RUN_SPEED, 0.0], jnp.float32))
    return _prone_state()._replace(walk=walk, motion=curves)


def test_a_change_into_prone_at_a_full_run_covers_the_measured_way() -> None:
    # The game's player ran at 170, pressed prone and held forward.
    golden = _golden()
    down = _walk(31 * DT, _running(), prone=jnp.bool_(True))
    assert float(down.position[0]) == pytest.approx(golden["movement.weapon_m4a1.prone.prone.distance"], abs=1.5)
    crawled = _walk(0.5, down, start=31 * DT, prone=jnp.bool_(True))
    assert float(crawled.position[0] - down.position[0]) == pytest.approx(
        golden["movement.weapon_m4a1.prone.prone.end_speed"] * 0.5, abs=0.5
    )


def test_the_top_speed_in_a_prone_change_follows_the_measured_ticks() -> None:
    # Some of the measured speeds, by the tick of each part of the change. The first part goes to a crouch.
    def limit(ticks: float) -> float:
        now = jnp.float32((ticks - 0.5) * DT)
        seconds = jnp.float32(jaxmotor.PRONE_DOWN_SECONDS)
        return float(jaxmotor.prone_change_limit(jnp.float32(RUN_SPEED), (0, 2), now, seconds, DT))

    assert limit(1.0) == pytest.approx(108.0, abs=0.1)
    assert limit(7.0) == pytest.approx(111.0, abs=2.5)
    split = jaxmotor.CROUCH_SECONDS / DT
    for tick, speed in ((1, 54.0), (5, 54.5), (9, 59.4), (12, 71.1), (15, 95.7)):
        assert limit(split + tick) == pytest.approx(speed, abs=3.0)


def test_the_way_of_a_prone_change_does_not_depend_on_the_step_length() -> None:
    def way(steps: int) -> float:
        dt = 0.5 / steps
        limits = [
            jaxmotor.prone_change_limit(jnp.float32(RUN_SPEED), (0, 2), i * dt, jaxmotor.PRONE_DOWN_SECONDS, dt)
            for i in range(steps)
        ]
        return float(sum(limits)) * dt

    assert way(5) == pytest.approx(way(100), abs=0.05)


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


# The engine took the first press to get up 69 ticks after the one that took a standing player down, and at most 56
# ticks after it for a crouched one (it was asked every 2 ticks).
@pytest.mark.parametrize(("stance", "ticks"), [(0, 69), (1, 55)])
def test_a_prone_bot_cannot_get_up_before_the_game_lets_it(stance: int, ticks: int) -> None:
    prone = _settle(_prone_state()._replace(stance=jnp.int32(stance)), 1, prone=jnp.bool_(True))
    # The last tick that is refused; the next one gets up.
    last = ticks - 1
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


def test_a_bot_that_left_prone_for_a_crouch_waits_again_before_it_stands_up() -> None:
    down = _prone_state()._replace(stance=jnp.int32(2), eye=jnp.float32(PRONE_EYE_HEIGHT))
    crouched = _step(down, 0.0, _intent(crouch=jnp.bool_(True)))
    assert int(crouched.stance) == 1
    assert int(_step(crouched, 54 * DT, _intent()).stance) == 1
    assert int(_step(crouched, 55 * DT, _intent()).stance) == 0
    # Standing up in one go has no second wait, and takes the 46 measured ticks.
    before = _settle(down, 45)
    assert int(before.stance) == 0
    assert float(before.eye) < STAND_EYE_HEIGHT - 0.5
    assert float(_settle(before, 1, 45).eye) == pytest.approx(STAND_EYE_HEIGHT, abs=1e-3)


def _shooter(state: MotorState) -> MotorState:
    return state._replace(reaction_time=jnp.float32(0.0), aim_spread=jnp.float32(0.0))


SHOOTS = {
    "fire": jnp.bool_(True),
    "has_aim_point": jnp.bool_(True),
    "aim_point": jnp.asarray([5000.0, 0.0, 0.0], jnp.float32),
    "prone": jnp.bool_(True),
}
MOVES = {"has_move_point": jnp.bool_(True), "move_point": jnp.asarray(FAR, jnp.float32)}


def test_no_bot_fires_while_it_goes_down_from_the_crouch_to_prone_or_gets_up() -> None:
    # In the game a standing player that goes prone with the trigger held fires on in the crouch part of the change.
    state, fired = _shooter(_prone_state()), []
    for i in range(31):
        state = _step(state, i * DT, _intent(**SHOOTS))
        fired.append(bool(state.fired))
    assert fired == [True] * 13 + [False] * 17 + [True]
    up = _step(state, 2.0, _intent(**{**SHOOTS, "prone": jnp.bool_(False)}))
    assert not bool(up.fired)
    assert bool(_step(up, 2.0 + 46 * DT, _intent(**{**SHOOTS, "prone": jnp.bool_(False)})).fired)


def test_a_crawl_lowers_the_weapon_and_the_trigger_stops_the_crawl() -> None:
    down = _shooter(_prone_state())._replace(
        stance=jnp.int32(2),
        weapon_ready_at=jnp.float32(NEVER),
        wall_blocked=jnp.bool_(False),
        wall_check_at=jnp.float32(NEVER),
    )
    crawl = _settle(down, 16, 0, **{**SHOOTS, **MOVES, "fire": jnp.bool_(False)})
    # A quarter of a second of crawling keeps the weapon up; one tick more lowers it.
    assert float(crawl.weapon_ready_at) < 0.0
    crawl = _settle(crawl, 1, 16, **{**SHOOTS, **MOVES, "fire": jnp.bool_(False)})
    assert float(crawl.weapon_ready_at) == pytest.approx(17 * DT + jaxmotor.RAISE_SECONDS)
    # The trigger holds the bot where it is, and the first round leaves when the weapon is up again.
    state, fired = crawl, []
    for i in range(17, 32):
        state = _step(state, i * DT, _intent(**SHOOTS, **MOVES))
        fired.append(bool(state.fired))
    assert float(crawl.position[0]) > 0.0
    crawled = float(state.position[0] - crawl.position[0]) / (15 * DT)
    assert crawled == pytest.approx(_golden()["held_attack.weapon_m4a1.crawl_speed"], abs=0.5)
    assert fired.index(True) == 12
    assert all(fired[12:])


def test_an_order_to_fire_reaches_a_prone_bot_whose_weapon_is_lowered() -> None:
    order = level0order.order_from_intents(
        _intent(fire=jnp.bool_(True), prone=jnp.bool_(True)),
        primitive_hold=0.0, has_pickup=False, pickup_point=jnp.zeros(3), pickup_status=0,
    )  # fmt: skip
    context = level0order.order_context(
        now=0.0, position=jnp.zeros(3), round_by_round=False, weapon_ready=jnp.bool_(False), sprint_time=0.0,
        reloading=jnp.bool_(False), throw_point=jnp.zeros(3), draw_ready_at=0.0, throwing=jnp.bool_(False),
        throw_kind=-1, throw_area=-1, carried_throw_point=jnp.zeros(3), allow_reload_sprint=False,
        sprint_released=jnp.bool_(False),
    )  # fmt: skip
    played = level0order.to_intents(level0order.resolve(order, context)[0])
    assert played.prone is not None
    assert bool(played.prone)
    assert bool(played.fire)
    standing = level0order.resolve(order._replace(prone=jnp.bool_(False)), context)[0]
    assert not bool(standing.fire)


def test_a_prone_bot_that_lies_still_turns_its_view_only_near_its_body() -> None:
    amount, approach = _theater("turning/prone_yaw_limit_amount"), _theater("turning/prone_yaw_limit_approach")
    assert (amount, approach) == (80.0, 20.0)

    def turn(state: MotorState, by: float, ticks: int, start: int, **fields: Any) -> MotorState:
        view = jnp.asarray([by, 0.0], jnp.float32)
        for i in range(start, start + ticks):
            state = _step(state, i * DT, _intent(prone=jnp.bool_(True), view_change=view, **fields))
        return state

    # It lies the way it looked when it went down.
    lying = turn(_prone_state()._replace(yaw=jnp.float32(30.0)), 0.0, 200, 0)
    assert float(lying.prone_yaw) == pytest.approx(30.0)
    # The turn is free up to the last part of the range, then slows down, and never passes the end.
    assert float(turn(lying, 4.0, 15, 200).yaw) == pytest.approx(30.0 + amount - approach, abs=1e-3)
    slowed = float(turn(lying, 4.0, 20, 200).yaw)
    assert slowed == pytest.approx(30.0 + amount - approach * math.exp(-1.0), abs=1e-2)
    for side in (-1.0, 1.0):
        end = turn(lying, side * 4.0, 200, 200)
        assert float(end.yaw) == pytest.approx(30.0 + side * amount, abs=0.1)
        # The way back is not slowed.
        assert float(turn(end, side * -4.0, 1, 400).yaw) == pytest.approx(float(end.yaw) - side * 4.0, abs=1e-3)
        # The body stays where it lies, so a shooter sees another side of it.
        assert float(jaxmotor.body_yaw(end)) == pytest.approx(30.0)
    # A crawl turns the body with the view, so nothing holds the view.
    ask = {"has_move_point": jnp.bool_(True), "move_point": jnp.asarray(FAR, jnp.float32)}
    crawling = turn(lying, 2.0, 60, 200, **ask)
    assert float(crawling.yaw) == pytest.approx(150.0, abs=1e-2)
    assert float(crawling.prone_yaw) == pytest.approx(150.0, abs=1e-2)


def test_the_view_range_holds_from_the_start_of_a_change_into_prone() -> None:
    # The game takes the stance and the way of the body at the press, so the view never jumps back when the bot lies.
    ask = {"has_move_point": jnp.bool_(True), "move_point": jnp.asarray(FAR, jnp.float32)}
    for fields in ({}, ask):
        state, yaws = _prone_state()._replace(yaw=jnp.float32(30.0)), [30.0]
        for i in range(60):
            intent = _intent(prone=jnp.bool_(True), view_change=jnp.asarray([5.0, 0.0], jnp.float32), **fields)
            state = _step(state, i * DT, intent)
            if float(state.stance_until) > (i + 1) * DT:
                assert float(state.prone_yaw) == pytest.approx(30.0)
                yaws.append(float(state.yaw))
        turns = np.diff(yaws)
        assert len(yaws) > 20
        assert float(yaws[-1]) == pytest.approx(30.0 + 80.0, abs=2.0)
        assert ((turns >= 0.0) & (turns <= 5.0 + 1e-3)).all()


def test_getting_up_and_going_prone_from_a_crouch_cover_the_measured_ways() -> None:
    # The game's player held forward for 80 ticks from the press on.
    golden, ticks = _golden(), 80
    lying = _walk(2.0, _running(), prone=jnp.bool_(True))
    still = lying.walk._replace(velocity=jnp.zeros(2, jnp.float32))
    lying = lying._replace(walk=still)
    risen = _walk(ticks * DT, lying, start=2.0)
    way = float(risen.position[0] - lying.position[0])
    assert way == pytest.approx(golden["movement.weapon_m4a1.rise.distance"], abs=5.0)
    crouched = _walk(1.0, _running(), crouch=jnp.bool_(True))
    down = _walk(ticks * DT, crouched, start=1.0, prone=jnp.bool_(True))
    way = float(down.position[0] - crouched.position[0])
    assert way == pytest.approx(golden["movement.weapon_m4a1.prone_from_crouch.distance"], abs=3.0)
    assert (
        pytest.approx(golden["movement.weapon_m4a1.rise.crouch_ticks"], abs=2.0)
        == jaxmotor.PRONE_TO_CROUCH_SECONDS / DT
    )
