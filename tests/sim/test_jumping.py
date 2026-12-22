"""A jump: how high and how far it goes, what stops it in the air, and when it may start."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jumping, theater_values, viewpunch
from mapgen.sim.constants import TICK
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH, STANCE_HEIGHTS, build_field, fall_step
from tests.sim.test_hullfield import BOX, GROUND, _boxes

GOLDEN = {
    v["name"]: v["expected"]
    for v in json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text("utf-8"))["values"]
    if "expected" in v
}
STAND = float(STANCE_HEIGHTS[0])
RUN = 170.0
Block = tuple[float, float, float, float, float, float]


@functools.cache
def _grid(*blocks: Block) -> tuple[Any, ...]:
    field = build_field(_boxes(*blocks), BOX, (-200.0, 300.0))
    return jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin)


@jax.jit
def _flight(grid: tuple[Any, ...], start: Any, speed: Any, height: Any) -> tuple[Any, Any]:
    """The places and the landing speeds of a bot that jumps at `start` and keeps going along x at `speed`."""

    def step(carry: tuple[Any, Any], k: Any) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
        here, fall = carry
        end = here + jnp.stack([speed * TICK, 0.0, 0.0])
        flown = jumping.fly(grid, here, end, fall, k == 0, height, TICK)
        return (flown.position, flown.speed), (flown.position, flown.landed)

    _, out = jax.lax.scan(step, (start, jnp.float32(0.0)), jnp.arange(12))
    return out


def _jump(
    *blocks: Block, x: float = -60.0, z: float = 0.0, speed: float = RUN, height: float = STAND
) -> tuple[np.ndarray, np.ndarray]:
    places, landed = _flight(_grid(*blocks), jnp.array([x, 0.0, z], jnp.float32), jnp.float32(speed), height)
    return np.asarray(places), np.asarray(landed)


def _ledge(height: float) -> Block:
    return (0.0, -300.0, -10.0, 300.0, 300.0, height)


def _best_height(ledge: float) -> float:
    """The highest place a jumper gets to rest on over all the take-off points of a run at a ledge."""
    ends = [_jump(GROUND, _ledge(ledge), x=-HULL_HALF_WIDTH - away)[0][-1, 2] for away in np.arange(4.0, 80.0, 8.0)]
    return float(max(ends))


def test_the_feet_rise_as_high_as_measured_and_come_down_after_the_time_of_the_arc() -> None:
    assert pytest.approx(GOLDEN["jump_apex"], abs=0.05) == jumping.APEX
    z, speed, heights = 0.0, 0.0, []
    for k in range(200):
        z, speed, landed = (float(v) for v in jumping.air_step(z, speed, 0.0, jnp.inf, k == 0, 1 / 256))
        heights.append(z)
        if landed:
            break
    assert max(heights) == pytest.approx(jumping.APEX, abs=0.02)
    assert (k + 1) / 256 == pytest.approx(float(jumping.air_seconds(0.0)), abs=1 / 256)
    assert landed == pytest.approx(jumping.TAKE_OFF_SPEED, abs=0.01)


def test_a_jump_reaches_a_ledge_of_48_units_and_not_one_of_52() -> None:
    assert GOLDEN["mantle.hold.highest_cleared"] == 48.0
    assert _best_height(48.0) == pytest.approx(48.0, abs=0.1)
    assert _best_height(52.0) == pytest.approx(0.0, abs=0.1)


def test_the_scripted_rule_takes_off_where_the_jump_reaches_the_ledge() -> None:
    for start in np.arange(100.0, 117.0, 2.0):
        gap = start
        while not bool(jumping.should_jump(gap, 48.0, RUN)):
            gap -= RUN * TICK
        assert _jump(GROUND, _ledge(48.0), x=-HULL_HALF_WIDTH - gap)[0][-1, 2] == pytest.approx(48.0, abs=0.1)
    assert not bool(jumping.should_jump(0.0, 52.0, RUN))


@pytest.mark.parametrize(("width", "passes"), [(110.0, True), (190.0, False)])
def test_a_jump_at_a_run_crosses_a_gap_of_its_reach_and_the_hull(width: float, *, passes: bool) -> None:
    near: Block = (-300.0, -300.0, -150.0, 0.0, 300.0, 0.0)
    far: Block = (width, -300.0, -150.0, 300.0, 300.0, 0.0)
    floor: Block = (-300.0, -300.0, -160.0, 300.0, 300.0, -150.0)
    assert (width < float(jumping.reach(0.0, RUN)) + 2 * HULL_HALF_WIDTH) == passes
    places, _ = _jump(floor, near, far, x=HULL_HALF_WIDTH - 4.0)
    assert (places[-1, 2] == pytest.approx(0.0, abs=0.1)) == passes


def test_a_low_ceiling_stops_the_rise() -> None:
    roof: Block = (-300.0, -300.0, 92.0, 300.0, 300.0, 100.0)
    places, landed = _jump(GROUND, roof, speed=0.0)
    assert 10.0 < places[:, 2].max() <= 92.0 - STAND
    assert 0.0 < landed.max() < jumping.TAKE_OFF_SPEED
    crouched, _ = _jump(GROUND, roof, speed=0.0, height=float(STANCE_HEIGHTS[1]))
    assert crouched[:, 2].max() > places[:, 2].max()


def test_a_wall_stops_a_bot_in_the_air_and_it_comes_down_in_front_of_it() -> None:
    places, _ = _jump(GROUND, _ledge(200.0))
    # The field has the wall up to a cell farther than it is, for a walk as for a jump.
    assert places[-1, 0] <= -HULL_HALF_WIDTH + CELL
    assert places[-1, 2] == pytest.approx(0.0, abs=1e-3)


def test_without_a_jump_the_height_is_that_of_a_fall() -> None:
    rng = np.random.default_rng(0)
    z, floor = rng.uniform(0, 300, 200), rng.uniform(-100, 0, 200)
    speed = np.where(rng.random(200) < 0.3, 0.0, rng.uniform(0, 700, 200))
    ours = jumping.air_step(z, speed, floor, jnp.inf, False, TICK)
    for mine, theirs in zip(ours, fall_step(z, speed, floor, TICK), strict=True):
        np.testing.assert_allclose(np.asarray(mine), np.asarray(theirs), atol=1e-3)


def test_a_jump_starts_only_when_the_game_lets_it() -> None:
    allowed = {
        "asked": True, "held": False, "now": 5.0, "ready_at": 5.0,
        "standing": True, "stance_held": False, "grounded": True, "blocked": False,
    }  # fmt: skip
    assert bool(jumping.take_off(**{k: jnp.asarray(v) for k, v in allowed.items()}))
    for name, value in {
        "asked": False, "held": True, "ready_at": 5.1,
        "standing": False, "stance_held": True, "grounded": False, "blocked": True,
    }.items():  # fmt: skip
        assert not bool(jumping.take_off(**{k: jnp.asarray(v) for k, v in {**allowed, name: value}.items()})), name


def test_a_landing_after_a_jump_turns_the_view_to_a_side_by_the_theaters_steeper_value() -> None:
    key = "stamina/land_viewpunch_jumppitch"
    slope = theater_values.stock_value(theater_values.load(), "player", "player_settings", key)
    assert isinstance(slope, float)
    most = 0.25 * (0.75 + slope * (jumping.TAKE_OFF_SPEED - 150))
    assert float(0.25 * viewpunch.landing_kick(jumping.TAKE_OFF_SPEED, jumped=True)) == pytest.approx(most, abs=0.01)
    assert float(viewpunch.landing_kick(jumping.TAKE_OFF_SPEED)) == pytest.approx(0.75)
    # Twelve landings measured in the game turned it by at most 1.612 degrees, and always 0.75 down.
    assert 1.612 < most < 1.612 / 0.8
    assert float(viewpunch.landing_pitch(jumping.TAKE_OFF_SPEED)) == pytest.approx(-0.75)
