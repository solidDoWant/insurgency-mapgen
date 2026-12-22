"""Each bot's level-0 knobs (reaction time, aim spread, tracking lag, turn rate) on the Python and the JAX
motors."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.intent import Intent
from mapgen.sim.jaxmotor import IntentArrays, MotorState, idle_intents, motor_state, motor_step
from mapgen.sim.kinematics import Motor, Pose
from mapgen.sim.limits import MAX_SPEED, RUN_SPEED
from mapgen.sim.settings import Level0Knobs, SettingsError
from mapgen.sim.turning import turn_limit

DT = 1 / 16
TARGET = 7
# A point far ahead of the bot: a sprint needs the forward key, so a bot sprints only to a point in front of it.
SPRINT_GOAL = (1e6, 0.0, 0.0)
_motor_step = jax.jit(motor_step, static_argnames="dt")


def _moving(t: float, speed: float) -> tuple[float, float, float]:
    """A target 500 units ahead and 300 to the side that walks sideways at `speed` units per second."""
    return (500.0, 300.0 + speed * t, 0.0)


def _python_yaws(
    knobs: Level0Knobs, steps: int, speed: float, aim_from: int = 0, *, sprint: bool = False, run: bool = False
) -> list[float]:
    motor = Motor(Pose((0.0, 0.0, 0.0), 0.0, 0.0), np.random.default_rng(3), knobs)
    yaws = []
    for k in range(steps):
        now = k * DT
        move = SPRINT_GOAL if sprint or run else None
        pace = MAX_SPEED if sprint else RUN_SPEED
        intent = (
            Intent(aim_at=TARGET, move_point=move, speed=pace) if k >= aim_from else Intent(move_point=move, speed=pace)
        )
        yaws.append(motor.step(intent, now, DT, {TARGET: _moving(now, speed)}, {}).yaw)
    return yaws


def _jax_intent(aim: bool, *, sprint: bool = False, run: bool = False) -> IntentArrays:
    one = jax.tree_util.tree_map(lambda x: x[0], idle_intents(1))
    result: IntentArrays = one._replace(aim_at=jnp.int32(TARGET if aim else -1))
    if sprint or run:
        result = result._replace(
            has_move_point=jnp.bool_(True),
            move_point=jnp.asarray(SPRINT_GOAL, jnp.float32),
            speed=jnp.float32(MAX_SPEED if sprint else RUN_SPEED),
        )
    return result


def _jax_yaws(
    knobs: Level0Knobs, steps: int, speed: float, aim_from: int = 0, *, sprint: bool = False, run: bool = False
) -> list[float]:
    state: MotorState = motor_state((0.0, 0.0, 0.0), knobs=knobs)
    present = np.zeros(10, bool)
    present[TARGET] = True
    walk_to = jnp.zeros(3, jnp.float32)
    yaws = []
    for k in range(steps):
        now = k * DT
        table = np.zeros((10, 3), np.float32)
        table[TARGET] = _moving(now, speed)
        key = jax.random.fold_in(jax.random.key(3), k)
        state = _motor_step(
            state, _jax_intent(k >= aim_from, sprint=sprint, run=run), now, DT, table, present, walk_to, False, key
        )
        yaws.append(float(state.yaw))
    return yaws


MOTORS = pytest.mark.parametrize("yaws", [_python_yaws, _jax_yaws], ids=["python", "jax"])


@MOTORS
@pytest.mark.parametrize("reaction", [0.15, 0.5])
def test_a_bot_does_not_turn_to_a_target_before_its_reaction_time(yaws: Any, reaction: float) -> None:
    knobs = Level0Knobs(reaction_time=reaction, aim_spread=0.0, tracking_lag=0.0)
    appears = 16
    seen = yaws(knobs, appears + 32, 0.0, aim_from=appears)
    first_turn = next(k for k, yaw in enumerate(seen) if yaw != 0.0)
    assert first_turn == appears + math.ceil(reaction / DT - 1e-6)


@MOTORS
@pytest.mark.parametrize("lag", [0.1, 0.4])
def test_the_aim_point_trails_a_moving_target_by_the_tracking_lag(yaws: Any, lag: float) -> None:
    speed = 200.0
    steps = 48
    knobs = Level0Knobs(reaction_time=0.0, aim_spread=0.0, tracking_lag=lag, turn_rate=1e5)
    last = yaws(knobs, steps, speed)[-1]
    now = (steps - 1) * DT
    lagged = math.degrees(math.atan2(300.0 + speed * (now - lag), 500.0))
    assert last == pytest.approx(lagged, abs=1e-3)


@MOTORS
@pytest.mark.parametrize("rate", [90.0, 360.0])
def test_the_view_turns_no_faster_than_the_bots_turn_rate_or_the_theater_limit(yaws: Any, rate: float) -> None:
    knobs = Level0Knobs(reaction_time=0.0, aim_spread=0.0, tracking_lag=0.0, turn_rate=rate)
    seen = yaws(knobs, 16, 1e6)
    steps = [b - a for a, b in zip([0.0, *seen], seen, strict=False)]
    assert max(steps) == pytest.approx(min(rate, turn_limit("stand").yaw) * DT, abs=1e-3)


@MOTORS
def test_a_sprinting_bot_turns_no_faster_than_the_theater_sprint_limit(yaws: Any) -> None:
    knobs = Level0Knobs(reaction_time=0.0, aim_spread=0.0, tracking_lag=0.0, turn_rate=1e5)
    seen = yaws(knobs, 16, 1e6, sprint=True)
    steps = [b - a for a, b in zip([0.0, *seen], seen, strict=False)]
    assert max(steps) == pytest.approx(turn_limit("sprint").yaw * DT, abs=1e-3)
    assert turn_limit("sprint").yaw < turn_limit("stand").yaw


@MOTORS
def test_a_bot_running_at_the_run_speed_turns_at_the_stand_limit(yaws: Any) -> None:
    knobs = Level0Knobs(reaction_time=0.0, aim_spread=0.0, tracking_lag=0.0, turn_rate=1e5)
    seen = yaws(knobs, 16, 1e6, run=True)
    steps = [b - a for a, b in zip([0.0, *seen], seen, strict=False)]
    assert max(steps) == pytest.approx(turn_limit("stand").yaw * DT, abs=1e-3)


@MOTORS
def test_the_aim_error_follows_the_bots_aim_spread(yaws: Any) -> None:
    still = Level0Knobs(reaction_time=0.0, aim_spread=0.0, tracking_lag=0.0, turn_rate=1e5)
    spread = Level0Knobs(reaction_time=0.0, aim_spread=3.0, tracking_lag=0.0, turn_rate=1e5)
    true = math.degrees(math.atan2(300.0, 500.0))
    assert yaws(still, 4, 0.0)[-1] == pytest.approx(true, abs=1e-4)
    assert yaws(spread, 4, 0.0)[-1] != pytest.approx(true, abs=1e-3)


def test_the_python_and_jax_motors_aim_alike_with_the_same_knobs() -> None:
    knobs = Level0Knobs(reaction_time=0.25, aim_spread=0.0, tracking_lag=0.3, turn_rate=120.0)
    python = _python_yaws(knobs, 64, 300.0, aim_from=8)
    jaxed = _jax_yaws(knobs, 64, 300.0, aim_from=8)
    assert max(abs(a - b) for a, b in zip(python, jaxed, strict=True)) < 1e-3
    assert python[-1] > 10.0  # the fixture does turn


@pytest.mark.parametrize(
    "fields",
    [
        {"reaction_time": -0.1},
        {"aim_spread": math.nan},
        {"tracking_lag": -1.0},
        {"turn_rate": 0.0},
        {"turn_rate": math.inf},
    ],
)
def test_knobs_out_of_range_are_refused(fields: dict[str, float]) -> None:
    with pytest.raises(SettingsError):
        Level0Knobs(**fields)
