"""The per-tick view change of the JAX motor: the turn limit, the reaction hold and the scripted teacher."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import theater_values
from mapgen.sim.jaxmotor import (
    IntentArrays,
    MotorState,
    idle_intents,
    motor_state,
    motor_step,
    teacher_view_change,
    view_limit,
)
from mapgen.sim.settings import Level0Knobs
from mapgen.sim.turning import turn_limit

DT = 1 / 16
TARGET = 3
_motor_step = jax.jit(motor_step, static_argnames="dt")
_teacher = jax.jit(teacher_view_change, static_argnames="dt")


def _intent(*, aim: bool = False, change: tuple[float, float] | None = None, crouch: bool = False) -> IntentArrays:
    one: IntentArrays = jax.tree.map(lambda x: x[0], idle_intents(1))
    one = one._replace(aim_at=jnp.int32(TARGET if aim else -1), crouch=jnp.bool_(crouch), fire=jnp.bool_(aim))
    if change is not None:
        one = one._replace(view_change=jnp.asarray(change, jnp.float32))
    return one


def _world(now: float, speed: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    table = np.zeros((5, 3), np.float32)
    table[TARGET] = (500.0, 300.0 + speed * now, 40.0)
    present = np.zeros(5, bool)
    present[TARGET] = True
    return table, present


def _step(state: MotorState, intent: IntentArrays, k: int, speed: float = 0.0) -> MotorState:
    table, present = _world(k * DT, speed)
    key = jax.random.fold_in(jax.random.key(5), k)
    stepped: MotorState = _motor_step(state, intent, k * DT, DT, table, present, jnp.zeros(3, jnp.float32), False, key)
    return stepped


@pytest.mark.parametrize("crouch", [False, True])
def test_view_change_is_clipped_to_the_theater_turn_limit_of_the_stance(crouch: bool) -> None:
    state = motor_state((0.0, 0.0, 0.0), knobs=Level0Knobs(turn_rate=10_000.0))
    limit = turn_limit("crouch" if crouch else "stand")
    at = _step(state, _intent(change=(limit.yaw * DT, -limit.pitch * DT), crouch=crouch), 0)
    assert float(at.yaw) == pytest.approx(limit.yaw * DT, rel=1e-6)
    assert float(at.pitch) == pytest.approx(-limit.pitch * DT, rel=1e-6)
    over = _step(state, _intent(change=(limit.yaw * DT + 1.0, -limit.pitch * DT - 1.0), crouch=crouch), 0)
    assert float(over.yaw) == pytest.approx(limit.yaw * DT, rel=1e-6)
    assert float(over.pitch) == pytest.approx(-limit.pitch * DT, rel=1e-6)


def test_view_change_is_clipped_to_the_turn_rate_knob_when_it_is_lower() -> None:
    state = motor_state((0.0, 0.0, 0.0), knobs=Level0Knobs(turn_rate=40.0))
    at = _step(state, _intent(change=(40.0 * DT, 0.0)), 0)
    over = _step(state, _intent(change=(40.0 * DT + 1.0, 0.0)), 0)
    assert float(at.yaw) == pytest.approx(40.0 * DT, rel=1e-6)
    assert float(over.yaw) == pytest.approx(40.0 * DT, rel=1e-6)


@pytest.mark.parametrize(
    ("stance", "moving", "sprinting", "state"),
    [
        (0, False, False, "stand"),
        (0, True, True, "sprint"),
        (1, True, False, "crouch"),
        (2, False, False, "prone"),
        (2, True, False, "crawl"),
    ],
)
def test_view_limit_is_the_theater_limit_of_the_state(stance: int, moving: bool, sprinting: bool, state: str) -> None:
    limit = view_limit(jnp.int32(stance), jnp.bool_(moving), jnp.bool_(sprinting), jnp.float32(10_000.0), 1.0)
    expected = turn_limit(state)
    assert np.allclose(np.asarray(limit), [expected.yaw, expected.pitch])


@pytest.mark.parametrize(
    ("key", "stance", "moving", "sprinting", "lean", "fraction"),
    [
        ("turning/frac_turn_sprint", 0, True, True, 0.0, 0.85),
        ("turning/frac_turn_crawl", 2, True, False, 0.0, 0.5),
        ("turning/frac_turn_lean", 0, False, False, 1.0, 0.95),
        ("turning/frac_turn_lean", 1, False, False, -0.5, 0.95),
        (None, 0, False, False, 0.0, 1.0),
    ],
)
def test_the_view_turns_at_the_theaters_fraction_of_the_cap(
    key: str | None, stance: int, moving: bool, *, sprinting: bool, lean: float, fraction: float
) -> None:
    if key is not None:
        assert theater_values.stock_value(theater_values.load(), "player", "player_settings", key) == fraction
    limit = view_limit(jnp.int32(stance), jnp.bool_(moving), jnp.bool_(sprinting), 1e4, 1.0, lean=jnp.float32(lean))
    assert np.allclose(np.asarray(limit), turn_limit("stand").yaw * fraction)


def test_a_leaning_bot_turns_slower_in_the_motor() -> None:
    upright = motor_state((0.0, 0.0, 0.0), knobs=Level0Knobs(turn_rate=1e4))._replace(lean=jnp.float32(0.0))
    asked = _intent(change=(1e3 * DT, 0.0))
    turned = [float(_step(state, asked, 0).yaw) for state in (upright, upright._replace(lean=jnp.float32(1.0)))]
    assert turned[1] == pytest.approx(turned[0] * 0.95, rel=1e-5)


def test_a_crawling_bot_turns_slower_than_a_still_prone_bot() -> None:
    still = view_limit(jnp.int32(2), jnp.bool_(False), jnp.bool_(False), jnp.float32(10_000.0), DT)
    crawling = view_limit(jnp.int32(2), jnp.bool_(True), jnp.bool_(False), jnp.float32(10_000.0), DT)
    assert float(crawling[0]) < float(still[0])


def test_view_change_is_held_at_zero_for_the_reaction_time_after_a_new_target() -> None:
    reaction = 0.25
    state = motor_state((0.0, 0.0, 0.0), knobs=Level0Knobs(reaction_time=reaction))
    yaws = []
    for k in range(8):
        state = _step(state, _intent(aim=True, change=(1.0, 0.0)), k)
        yaws.append(float(state.yaw))
    held = round(reaction / DT)
    assert yaws[:held] == [0.0] * held
    assert yaws[held] == pytest.approx(1.0)


def test_view_change_turns_freely_with_no_aim_target() -> None:
    state = motor_state((0.0, 0.0, 0.0), knobs=Level0Knobs(reaction_time=1.0))
    assert float(_step(state, _intent(change=(1.0, 0.0)), 0).yaw) == pytest.approx(1.0)


@pytest.mark.parametrize("turn_rate", [90.0, 360.0])
def test_teacher_view_changes_reproduce_the_scripted_aim(turn_rate: float) -> None:
    # The scripted bot turns at most the smaller of its knob and the theater limit, as the view change does.
    capped = Level0Knobs(turn_rate=min(turn_rate, turn_limit("stand").yaw), reaction_time=0.1, aim_spread=0.3)
    scripted = motor_state((0.0, 0.0, 0.0), knobs=capped)
    taught = motor_state((0.0, 0.0, 0.0), knobs=Level0Knobs(turn_rate=turn_rate, reaction_time=0.1, aim_spread=0.3))
    walk_to = jnp.zeros(3, jnp.float32)
    fired = []
    for k in range(60):
        table, present = _world(k * DT, speed=150.0)
        key = jax.random.fold_in(jax.random.key(5), k)
        change = _teacher(taught, _intent(aim=True, change=(0.0, 0.0)), k * DT, DT, table, present, walk_to, False, key)
        scripted = _step(scripted, _intent(aim=True), k, speed=150.0)
        taught = _step(taught, _intent(aim=True, change=tuple(np.asarray(change).tolist())), k, speed=150.0)
        assert bool(taught.fired) == bool(scripted.fired)
        fired.append(bool(taught.fired))
    # Once on target, the bullets go where the scripted aim sends them: the view plus the target's error.
    assert float(taught.yaw + taught.error[0]) == pytest.approx(float(scripted.yaw), abs=1e-3)
    assert float(taught.pitch + taught.error[1]) == pytest.approx(float(scripted.pitch), abs=1e-3)
    assert float(np.abs(np.asarray(taught.error)).max()) > 0.0
    assert any(fired)


def test_teacher_view_change_stays_within_the_turn_limit() -> None:
    state = motor_state((0.0, 0.0, 0.0), knobs=Level0Knobs(turn_rate=10_000.0, reaction_time=0.0))
    table, present = _world(0.0)
    table[TARGET] = (0.0, 500.0, 40.0)  # 90 degrees off: more than one step
    walk_to = jnp.zeros(3, jnp.float32)
    change = _teacher(state, _intent(aim=True), 0.0, DT, table, present, walk_to, False, jax.random.key(5))
    limit = turn_limit("stand")
    assert abs(float(change[0])) == pytest.approx(limit.yaw * DT, rel=1e-6)


def test_bullets_go_where_the_view_plus_the_target_error_points() -> None:
    table = np.zeros((5, 3), np.float32)
    table[TARGET] = (500.0, 0.0, 0.0)
    present = np.zeros(5, bool)
    present[TARGET] = True
    walk_to = jnp.zeros(3, jnp.float32)
    state = motor_state((0.0, 0.0, 0.0), knobs=Level0Knobs(aim_spread=30.0, reaction_time=0.0))
    outcomes = []
    hit_box_angle = float(np.degrees(np.arctan2(16.0, 500.0)))
    for seed in range(20):
        key = jax.random.key(seed)
        at = _motor_step(state, _intent(aim=True, change=(0.0, 0.0)), 0.0, DT, table, present, walk_to, False, key)
        within = float(np.hypot(*np.asarray(at.error))) <= hit_box_angle
        assert bool(at.fired) == within
        outcomes.append(within)
    assert not all(outcomes)


@pytest.mark.parametrize(
    ("aside", "distance", "hits"), [(8.0, 472.0, True), (24.0, 472.0, False), (32.0, 1888.0, False)]
)
def test_a_shot_hits_only_the_body_at_the_targets_distance(aside: float, distance: float, hits: bool) -> None:
    # The last case is off by the angle of the first, 0.97 degrees: at four times the distance that passes the body.
    # All three lie well inside a fixed 5 degree cone.
    off = float(np.degrees(np.arctan2(aside, distance)))
    table = np.zeros((5, 3), np.float32)
    table[TARGET] = (distance, 0.0, 0.0)
    present = np.zeros(5, bool)
    present[TARGET] = True
    exact = Level0Knobs(aim_spread=0.0, reaction_time=0.0)
    state = motor_state((0.0, 0.0, 0.0), knobs=exact)._replace(yaw=jnp.float32(off))
    at = _motor_step(
        state,
        _intent(aim=True, change=(0.0, 0.0)),
        0.0,
        DT,
        table,
        present,
        jnp.zeros(3, jnp.float32),
        False,
        jax.random.key(1),
    )
    assert bool(at.fired) == hits
