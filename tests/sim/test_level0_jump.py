"""The learner's jump in level 0: the key, the flight, the ledge it reaches, its stamina, its shots and its landing."""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jumping, level0env, theater_values
from mapgen.sim.jaxmotor import (
    LEAN_RIGHT,
    MAX_SPEED,
    RUN_SPEED,
    IntentArrays,
    idle_intents,
    motor_state,
    motor_step,
    with_jump,
)
from mapgen.sim.weightmotion import Walk, curves_at
from tests.sim.test_hull_clip import SIDE, SPACING
from tests.sim.test_hullfall import EDGE, _ledge_yard

FAR = (SIDE - 1) * SPACING
STEPS = 14


class _Course(NamedTuple):
    heights: np.ndarray  # steps x episodes
    jumped: np.ndarray
    airborne: np.ndarray
    punch: np.ndarray
    stamina: np.ndarray
    speed: np.ndarray


@functools.cache
def _config(top: float) -> level0env.Level0Config:
    return level0env.Level0Config(
        batch=6,
        episode_seconds=12.0,
        falling=True,
        jumping=True,
        crouch=True,
        region_sources={"ledge_coop": _ledge_yard(top=top)},
        region_count=1,
        held_out=(),
    )


def _run(top: float, x: Any, y: float = SPACING, running: Any = (0.0, 0.0), **order: Any) -> _Course:
    """Six episodes on the ground beside the ledge from (`x`, `y`), already at the velocity `running`, with `order`
    (each entry steps x episodes) every step."""
    config = _config(top)
    state, _ = level0env.reset(jax.random.key(3), config)
    place = jnp.stack([jnp.broadcast_to(jnp.asarray(x, jnp.float32), (6,)), jnp.full(6, y), jnp.zeros(6)], axis=-1)
    full = jnp.full(state.motors.yaw.shape, 100.0, jnp.float32)
    motors = state.motors._replace(stamina=full, stamina_max=full)
    state = state._replace(
        motors=motors._replace(position=motors.position.at[:, 0].set(place)),
        decision_noise=jnp.zeros(6, jnp.float32),
        walk=state.walk._replace(velocity=jnp.tile(jnp.asarray(running, jnp.float32), (6, 1))),
    )
    rows = []
    for k in range(STEPS):
        intent: IntentArrays = idle_intents(6)._replace(**{name: jnp.asarray(v)[k] for name, v in order.items()})
        state, _, _, _, info = level0env.step(state, intent)
        motor = jax.tree.map(lambda a: a[:, 0], state.motors)
        speed = jnp.linalg.norm(state.walk.velocity, axis=-1)
        rows.append((motor.position[:, 2], info.jumped, info.airborne, state.view_punch, motor.stamina, speed))
    return _Course(*(np.stack([np.asarray(v) for v in column]) for column in zip(*rows, strict=True)))


def _always(value: Any) -> np.ndarray:
    return np.broadcast_to(np.asarray(value), (STEPS, *np.shape(value)))


def _at(*steps: int) -> np.ndarray:
    return np.isin(np.arange(STEPS), steps)


def _walk_to_ledge() -> dict[str, Any]:
    goal = np.tile(np.array([0.0, SPACING, 0.0], np.float32), (6, 1))
    return {"has_move_point": _always(np.ones(6, bool)), "move_point": _always(goal)}


def test_a_jump_goes_up_and_lands_when_the_game_allows_it() -> None:
    keys = np.stack(
        [
            _at(1),  # one press
            np.arange(STEPS) >= 1,  # the key held down: one jump
            _at(1, 9),  # again before the wait of a second is over
            _at(1, 11),  # and after it
            _at(3),  # crouched
            _at(),
        ],
        axis=1,
    )
    crouch = np.zeros((STEPS, 6), bool)
    crouch[:, 4] = True
    run = _run(48.0, FAR, jump=keys, crouch=crouch)
    assert run.jumped.sum(axis=0).tolist() == [1, 1, 1, 2, 0, 0]
    assert np.flatnonzero(run.jumped[:, 3]).tolist() == [1, 11]
    # Heights at the end of each step of a second-order arc from the step's start.
    t = np.arange(1, 8) * 0.1
    arc = jumping.TAKE_OFF_SPEED * t - 400.0 * t**2
    np.testing.assert_allclose(run.heights[1:8, 0], arc, atol=0.02)
    assert run.airborne[1:8, 0].all()
    assert not run.airborne[8:, 0].any()
    assert run.heights[8:, 0] == pytest.approx(0.0, abs=1e-3)
    assert run.heights[:, 4:] == pytest.approx(0.0, abs=1e-3)
    # The jump takes its stamina at once, and the bar fills again in the air.
    taken = run.stamina[0, 0] - run.stamina[1, 0]
    key = "stamina/stamina_jump_take"
    price = theater_values.stock_value(theater_values.load(), "player", "player_settings", key)
    assert taken == pytest.approx(price, abs=0.3)
    assert run.stamina[4, 0] > run.stamina[1, 0]
    # The take-off turns the view up a little, and the landing down.
    assert run.punch[1, 0].tolist() == pytest.approx([-1.0, 1.0], abs=0.01)
    assert run.punch[8, 0, 1] == pytest.approx(-0.75, abs=0.01)


@pytest.mark.parametrize(("top", "reached"), [(48.0, True), (52.0, False)])
def test_a_running_jump_reaches_a_ledge_of_48_units_and_not_one_of_52(top: float, *, reached: bool) -> None:
    # Six distances from the ledge, so one take-off is at the right place; the last bot does not jump.
    away = np.array([75.0, 80.0, 85.0, 90.0, 95.0, 90.0])
    keys = np.stack([_at(2)] * 5 + [_at()], axis=1)
    run = _run(top, EDGE + away, jump=keys, **_walk_to_ledge())
    assert run.jumped.sum(axis=0).tolist() == [1, 1, 1, 1, 1, 0]
    assert bool(np.isclose(run.heights[-1, :5], top, atol=0.1).any()) == reached
    assert run.heights[-1, 5] == pytest.approx(0.0, abs=1e-3)


def test_a_jump_keeps_its_speed_in_the_air_and_ends_a_sprint() -> None:
    # The first bot jumps from a sprint, the second sprints on, the third jumps at a run and orders a run.
    speeds = np.tile(np.array([MAX_SPEED, MAX_SPEED, RUN_SPEED] * 2, np.float32), (STEPS, 1))
    keys = np.stack([_at(0), _at(), _at(0)] * 2, axis=1)
    goal = np.tile(np.array([FAR, FAR + 50.0, 0.0], np.float32), (6, 1))
    order = {"has_move_point": _always(np.ones(6, bool)), "move_point": _always(goal), "speed": speeds, "jump": keys}
    sprint = _run(48.0, FAR, 0.0, (0.0, MAX_SPEED), **order)
    run = _run(48.0, FAR, 0.0, (0.0, RUN_SPEED), **order)
    down = int(np.argmin(sprint.airborne[:, 0]))
    assert down == 7
    # Measured in the game: a jump keeps 287.5 of a sprint in the air. The landing cuts it to 170, and the player, who
    # holds the sprint key all the time, is at 215 after 0.1 s and at 258 after 0.3 s. A run keeps its 170 throughout.
    assert sprint.speed[: down - 1, 0] == pytest.approx(MAX_SPEED, abs=1.0)
    assert 205.0 < sprint.speed[down + 1, 0] < 225.0
    assert 245.0 < sprint.speed[down + 3, 0] < 270.0
    assert sprint.speed[: down + 1, 1] == pytest.approx(MAX_SPEED, abs=1.0)
    assert run.speed[: down + 1, 2] == pytest.approx(RUN_SPEED, abs=1.0)
    # The sprint takes stamina on the ground only.
    assert sprint.stamina[4, 0] > sprint.stamina[1, 0]
    assert sprint.stamina[4, 1] < sprint.stamina[1, 1]


def test_a_bot_fires_in_the_air_also_out_of_a_sprint_and_keeps_its_speed() -> None:
    one = jax.tree.map(lambda a: a[0], idle_intents(1))
    intent = one._replace(
        has_move_point=jnp.bool_(True),
        move_point=jnp.array([1000.0, 0.0, 0.0], jnp.float32),
        speed=jnp.float32(MAX_SPEED),
        fire=jnp.bool_(True),
        has_aim_point=jnp.bool_(True),
        aim_point=jnp.array([500.0, 0.0, 20.0], jnp.float32),
    )
    bot = with_jump(
        motor_state([0.0, 0.0, 20.0])._replace(
            reaction_time=jnp.float32(0.0),
            aim_spread=jnp.float32(0.0),
            sprint_time=jnp.float32(1.0),
            walk=Walk(jnp.array([MAX_SPEED, 0.0], jnp.float32), jnp.float32(MAX_SPEED)),
            motion=jnp.asarray(curves_at(100.0), jnp.float32),
        )
    )
    bot = bot._replace(airborne_jump=jnp.bool_(True))
    nothing = (jnp.zeros((1, 3)), jnp.zeros(1, jnp.bool_), jnp.zeros(3), jnp.bool_(False), jax.random.key(0))
    for k in range(2):  # The first step turns the view to the point.
        bot = motor_step(bot, intent, jnp.float32(k * 0.1), 0.1, *nothing, grounded=False)
    assert bool(bot.fired)
    assert float(jnp.linalg.norm(bot.walk.velocity)) == pytest.approx(MAX_SPEED, abs=0.1)
    assert bool(bot.airborne_jump)


@pytest.mark.parametrize("stance", [0, 1, 2])
def test_a_bot_jumps_only_from_standing_and_does_not_lie_down_in_the_air(stance: int) -> None:
    ask = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(jump=jnp.bool_(True), prone=jnp.bool_(stance == 2))
    ask = ask._replace(crouch=jnp.bool_(stance == 1))
    bot = with_jump(motor_state([0.0, 0.0, 0.0]))._replace(
        stance=jnp.int32(stance), stance_from=jnp.int32(stance), stance_until=jnp.float32(-10.0)
    )
    nothing = (jnp.zeros((1, 3)), jnp.zeros(1, jnp.bool_), jnp.zeros(3), jnp.bool_(False), jax.random.key(0))
    new = motor_step(bot, ask, jnp.float32(5.0), 0.1, *nothing)
    assert bool(new.airborne_jump) == (stance == 0)
    if stance == 0:
        lies = motor_step(new, ask._replace(prone=jnp.bool_(True)), jnp.float32(5.1), 0.1, *nothing, grounded=False)
        assert int(lies.stance) == 0


def test_a_lean_goes_back_in_the_air_and_comes_again_on_the_ground() -> None:
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(lean=jnp.int32(LEAN_RIGHT))
    bot = motor_state([0.0, 0.0, 20.0])._replace(lean=jnp.float32(1.0))
    nothing = (jnp.zeros((1, 3)), jnp.zeros(1, jnp.bool_), jnp.zeros(3), jnp.bool_(False), jax.random.key(0))
    leans = []
    for k, grounded in enumerate((False, False, False, True, True, True)):
        bot = motor_step(bot, intent, jnp.float32(k * 0.1), 0.1, *nothing, grounded=grounded)
        leans.append(float(bot.lean))
    assert leans[0] < 1.0
    assert leans[2] == 0.0
    assert leans[5] == 1.0


def test_the_switch_off_keeps_the_bot_on_the_ground_and_a_jump_needs_the_fall() -> None:
    with pytest.raises(level0env.Level0EnvError, match="falling"):
        level0env.Level0Config(jumping=True)
