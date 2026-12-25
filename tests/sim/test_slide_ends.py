"""A slide ends where the game ends it: at a wall, on a rise and off the ground. It breaks what breaks and goes on."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import breakage, settings, weightmotion
from mapgen.sim.jaxmotor import MAX_CROUCH_SPEED, MotorState, slide_met, still_slides
from mapgen.sim.weightmotion import Walk
from tests.sim.test_breakage import ROW, STAND, WALL, WINDOW, _table
from tests.sim.test_slide import HEAVY, _sprint, _step

STEP = 0.1
# A step of a slide at 270 units a second.
ALONG = 27.0
_GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
READ = next(r["expected"] for r in _GOLDEN["static_reads"] if r["name"] == "move.slide_ends")


def _sliding() -> tuple[MotorState, float]:
    state, now = _sprint(1.3)
    state = _step(state, now, crouch=True)
    assert bool(still_slides(state, now))
    return state, now


def _goes_on(reached: Any, *, falls: bool = False, struck: bool = False, values: Any = settings.GAME_VALUES) -> bool:
    """Whether the slide goes on after a step along x that the world let get to `reached`."""
    state, now = _sliding()
    wanted = jnp.asarray([ALONG, 0.0, 0.0])
    after = slide_met(
        state, jnp.zeros(3), wanted, jnp.asarray(reached, jnp.float32), now, STEP, jnp.bool_(falls),
        jnp.bool_(struck), values,
    )  # fmt: skip
    return bool(still_slides(after, now + STEP))


def test_a_slide_goes_on_over_flat_ground_and_down_and_ends_on_a_rise() -> None:
    assert _goes_on((ALONG, 0.0, 0.0))
    assert _goes_on((ALONG, 0.0, -7.2))
    # 10 degrees up, and the 15 degrees of the ramp on which none began in the game.
    assert _goes_on((ALONG, 0.0, ALONG * np.tan(np.radians(10.0))))
    assert not _goes_on((ALONG, 0.0, ALONG * np.tan(np.radians(15.0))))


def test_a_slide_off_the_ground_ends_at_the_speed_of_a_crouched_player() -> None:
    assert not _goes_on((ALONG, 0.0, 0.0), falls=True)
    state, now = _sliding()
    state = state._replace(
        walk=Walk(jnp.asarray([360.0, 0.0]), jnp.float32(200.0)),
        motion=jnp.asarray(weightmotion.curves_at(HEAVY), jnp.float32),
    )
    way = jnp.asarray([ALONG, 0.0, 0.0])
    after = slide_met(state, jnp.zeros(3), way, way, now, STEP, jnp.bool_(True), jnp.bool_(False))
    assert after.walk.velocity.tolist() == pytest.approx([MAX_CROUCH_SPEED, 0.0])
    # The game's player goes from 360 to 108 units a second as it leaves the ground.
    assert pytest.approx(108.0, abs=0.5) == MAX_CROUCH_SPEED


@pytest.mark.parametrize(("degrees", "goes_on"), [(3.0, True), (8.0, False), (45.0, False), (90.0, False)])
def test_a_slide_that_meets_a_wall_ends_but_for_a_graze(degrees: float, goes_on: bool) -> None:
    # The wall takes the part of the move out that leads into it.
    into = float(np.sin(np.radians(degrees)))
    out = np.array([-into, np.cos(np.radians(degrees))])
    reached = np.array([ALONG, 0.0]) + ALONG * into * out
    assert _goes_on((*reached, 0.0)) is goes_on
    assert (into < READ["least_share_into_it"]) is goes_on
    # A server's value.
    assert _goes_on((*reached, 0.0), values=settings.GAME_VALUES._replace(slide_probe_dot=0.99)) is (degrees < 80.0)


def test_a_slide_through_a_breakable_goes_on() -> None:
    assert not _goes_on((0.0, 0.0, 0.0))
    assert _goes_on((0.0, 0.0, 0.0), struck=True)


def _damage(speed: float, *, table: Any = None, reached: float | None = None, y: float = ROW) -> float:
    table = _table(WINDOW) if table is None else table
    at = WINDOW.mins[0] - 17.0 - 3.0 if reached is None else reached
    start, count = jnp.asarray([at, y, 0.0]), table.health.shape[1]
    wanted = start + jnp.asarray([speed * STEP, 0.0, 0.0])
    lost = jax.jit(breakage.slid_into)(table, 0, jnp.zeros(count), start, wanted, start, STAND, STEP)
    return float(lost[0])


def test_a_slide_breaks_what_holds_it_up_above_the_games_speed() -> None:
    speed = READ["breaks_above_speed"]
    assert _damage(speed - 1.0) == 0.0
    assert _damage(speed + 1.0) == pytest.approx(READ["damage_for_each_unit_a_second"] * (speed + 1.0), rel=1e-3)
    # Held up somewhere else.
    assert _damage(270.0, reached=WALL - 90.0) == 0.0
