"""When a bot takes no lean: a wall beside it, and the states in which the game refuses one."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import leaning
from mapgen.sim.hullfield import pack_fields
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
from mapgen.sim.level0env import Level0Config, reset, step
from tests.sim.test_hullfield import _field

DT = 1 / 64
# The game sweeps a box of 12 units each way to the eye of the full lean, 14 units left or 27 right when standing.
REACH = {LEAN_LEFT: 14.0 + 12.0, LEAN_RIGHT: 27.0 + 12.0}


def _wall(distance: float, left: bool) -> tuple[Any, ...]:
    """The grid of a tall wall beside a bot at the origin that looks along x (its left is +y)."""
    near, far = (distance, distance + 40.0) if left else (-distance - 40.0, -distance)
    field = _field((-100.0, near, 0.0, 100.0, far, 200.0))
    return (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))


def _upright() -> MotorState:
    return motor_state([0.0, 0.0, 0.0])._replace(lean=jnp.float32(0.0), lean_offsets=jnp.zeros(3, jnp.float32))


def _blocked(grid: tuple[Any, ...], side: int) -> bool:
    return bool(leaning.blocked(grid, _upright(), STAND_EYE_HEIGHT, jnp.int32(side), jnp.bool_(False)))


def _measured_tries() -> list[tuple[int, float, bool]]:
    none = {LEAN_LEFT: (18.0, 20.0, 22.0), LEAN_RIGHT: (18.0, 25.0, 32.0)}
    full = {LEAN_LEFT: (28.0,), LEAN_RIGHT: (42.0, 60.0)}
    return [(s, d, stops) for tries, stops in ((none, True), (full, False)) for s in tries for d in tries[s]]


# Measured in the game with a standing player, units from its middle to the wall: no lean starts, or a full one.
@pytest.mark.parametrize(("side", "distance", "stops"), _measured_tries())
def test_a_wall_stops_a_lean_at_the_measured_distances(side: int, distance: float, stops: bool) -> None:
    assert _blocked(_wall(distance, side == LEAN_LEFT), side) == stops


@pytest.mark.parametrize("side", [LEAN_LEFT, LEAN_RIGHT])
def test_a_wall_stops_the_lean_toward_it_from_the_distance_the_game_does(side: int) -> None:
    left = side == LEAN_LEFT
    # The field has cells of 8 units, so the edge is known to a cell.
    assert _blocked(_wall(REACH[side] - 8.0, left), side)
    assert not _blocked(_wall(REACH[side] + 8.0, left), side)
    # The wall stops only the lean toward it.
    assert not _blocked(_wall(16.0, not left), side)
    assert not _blocked(_wall(16.0, left), LEAN_NONE)


def _held(state: MotorState, ticks: int, now: Any = 0.0, **given: Any) -> MotorState:
    """The bot asks for a full right lean."""
    fields = {k: v for k, v in given.items() if k in IntentFields}
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(lean=jnp.int32(LEAN_RIGHT), **fields)
    nowhere = jnp.zeros((1, 3), jnp.float32)
    rest = {k: v for k, v in given.items() if k not in IntentFields}
    for i in range(ticks):
        at = jnp.float32(now + i * DT)
        state = motor_step(
            state, intent, at, DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False),
            jax.random.key(0), **rest,
        )  # fmt: skip
    return state


IntentFields = frozenset(idle_intents(1)._fields)


@pytest.mark.parametrize(
    "refusal",
    [
        {"lean_blocked": True},
        {"climbing": True},
        {"grounded": False},
        {
            "has_move_point": jnp.bool_(True),
            "move_point": jnp.array([1e6, 0.0, 0.0], jnp.float32),
            "speed": jnp.float32(250.0),
        },
    ],
    ids=["wall", "ladder", "air", "sprint"],
)
def test_a_leaning_bot_goes_back_upright_when_the_game_refuses_the_lean(refusal: dict[str, Any]) -> None:
    leaned = _held(_upright(), 20)
    assert float(leaned.lean) == 1.0
    first = _held(leaned, 1, **refusal)
    assert 0.0 < float(first.lean) < 1.0
    assert float(_held(leaned, 20, **refusal).lean) == pytest.approx(0.0, abs=1e-6)


def test_no_lean_starts_in_the_air() -> None:
    assert float(_held(_upright(), 20, grounded=False).lean) == 0.0
    assert float(_held(_upright(), 20, grounded=True).lean) == 1.0


def test_a_deployed_bipod_refuses_the_lean() -> None:
    deployed = _upright()._replace(
        bipod_stance=jnp.int32(0), bipod_yaw=jnp.float32(0.0), bipod_eye=jnp.float32(STAND_EYE_HEIGHT)
    )
    order = {"bipod": jnp.bool_(True), "bipod_surface": True}
    assert float(_held(deployed, 20, **order).lean) == 0.0
    assert float(_held(deployed, 20, bipod=jnp.bool_(False)).lean) == 1.0


def test_a_change_into_prone_refuses_the_lean() -> None:
    changing = _upright()._replace(
        stance=jnp.int32(0),
        stance_from=jnp.int32(0),
        stance_until=jnp.float32(10.0),
        prone_ready_at=jnp.float32(-jnp.inf),
    )
    assert float(_held(changing, 20).lean) == 0.0


def _refused_seconds(eye: float, **given: Any) -> float:
    """How long a bot whose eye starts at the height `eye` asks for a lean before it begins one."""
    state = _upright()._replace(eye=jnp.float32(eye))
    for tick in range(64):
        state = _held(state, 1, now=tick * DT, **given)
        if float(state.lean) > 0.0:
            return tick * DT
    raise AssertionError("the bot never leaned")


# The seconds of the change in the server library. The eye's measured times are up to two ticks longer.
@pytest.mark.parametrize(
    ("eye", "crouch", "seconds"),
    [
        (STAND_EYE_HEIGHT, True, 0.2),
        (CROUCH_EYE_HEIGHT, False, 0.175),
        (STAND_EYE_HEIGHT, False, 0.0),
        (CROUCH_EYE_HEIGHT, True, 0.0),
    ],
    ids=["down", "up", "standing", "crouched"],
)
def test_a_change_between_standing_and_crouched_refuses_the_lean(eye: float, crouch: bool, seconds: float) -> None:
    refused = _refused_seconds(eye, crouch=jnp.bool_(crouch))
    assert seconds <= refused <= seconds + (2 * DT if seconds else 0.0)


def test_a_slide_refuses_the_lean_until_it_ends() -> None:
    # Measured in the game: with the lean key held no lean in the whole slide, and it starts right after the slide.
    state = _upright()._replace(eye=jnp.float32(STAND_EYE_HEIGHT))
    forward = {
        "has_move_point": jnp.bool_(True),
        "move_point": jnp.array([1e6, 0.0, 0.0], jnp.float32),
        "speed": jnp.float32(250.0),
    }
    sprint = round(1.6 / DT)
    for tick in range(sprint):
        state = _held(state, 1, now=tick * DT, **forward)
    leans, places = [], [float(state.position[0])]
    for tick in range(sprint, sprint + 60):
        state = _held(state, 1, now=tick * DT, slide=jnp.bool_(tick == sprint), crouch=jnp.bool_(True))
        leans.append(float(state.lean))
        places.append(float(state.position[0]))
    slides = np.diff(places) > 0.0
    assert places[-1] - places[0] > 100.0
    assert max(np.asarray(leans)[slides]) == 0.0
    assert leans[int(slides.sum()) + 1] > 0.0


def test_a_held_lean_dips_while_the_stance_changes_as_measured_in_the_game() -> None:
    # Measured: from the full lean down to 0.29 on the way into the crouch, and full again 0.375 s after its start.
    leaned = _held(_upright()._replace(eye=jnp.float32(STAND_EYE_HEIGHT)), 30)
    assert float(leaned.lean) == 1.0
    state, leans = leaned, []
    for tick in range(30):
        state = _held(state, 1, now=tick * DT, crouch=jnp.bool_(True))
        leans.append(float(state.lean))
    assert min(leans) == pytest.approx(0.29, abs=0.13)  # the eye takes one or two ticks longer here
    assert 1.0 in leans
    assert (leans.index(1.0) + 1) * DT == pytest.approx(0.375, abs=0.07)


def test_the_environment_stops_the_lean_of_a_learner_beside_a_wall() -> None:
    config = Level0Config(batch=2, episode_seconds=1.0, map_seeds=2, lean=True)
    state, _ = reset(jax.random.key(0), config)

    def lean_of(wall: float) -> float:
        field = _field((-100.0, -wall - 40.0, 0.0, 100.0, -wall, 200.0))
        origins = np.asarray(field.origin, np.float32)[None]
        heights, corners = pack_fields(field.floors[None], field.free[None], origins)
        there = state._replace(
            motors=state.motors._replace(
                position=jnp.zeros_like(state.motors.position), yaw=jnp.zeros_like(state.motors.yaw)
            ),
            has_hull=jnp.ones_like(state.has_hull),
            hull_heights=jnp.asarray(heights),
            hull_origin=jnp.broadcast_to(jnp.asarray(corners[0]), (2, *corners[0].shape)),
            map_id=jnp.zeros_like(state.map_id),
        )
        asked = idle_intents(2)._replace(lean=jnp.full(2, LEAN_RIGHT, jnp.int32))
        # An action takes effect after the input delay.
        for _ in range(8):
            there = step(there, asked).state
        return float(there.motors.lean[0, 0])

    assert lean_of(16.0) == 0.0
    assert lean_of(80.0) > 0.0
