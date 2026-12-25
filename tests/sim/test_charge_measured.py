"""A charge (C4, IED) against the numbers measured in the game: 14 throws, each with one press of the trigger."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import grenadeenv
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import C4, ticks
from mapgen.sim.jaxexplosives import HIT, LYING, NO_CHARGE, OWNERLESS
from tests.sim.test_charge import DRAW_TICKS, FOE, FUSE_TICKS, MATE, OWNER, WALL, World, _strip
from tests.sim.test_grenadeexam import FLOOR, _mesh

# Seconds: the press until the charge leaves the hand, then until the trigger takes a press, and that press to the bang.
RELEASE, READY, BANG = 0.94, 1.24, 0.52
# From the blast that reaches a lying charge to the charge's own, after a blast of an enemy and of the owner.
SET_OFF_AFTER = (0.70, 0.75)
# The health a standing player lost in the open, 300 units away on the floor.
OPEN_LOSS = ((300.0, 282.8),)
# The same behind a wall, by the distance from the charge to the eye.
WALL_LOSS = ((229.0, 230.4), (234.0, 229.1), (420.0, 0.0))
# How far the eye of a standing player is above the point of a lying charge that the blast starts from.
EYE_ABOVE = 66.0


def _loss(at: float, boxes: tuple[tuple[float, ...], ...] = ()) -> float:
    world = World({FOE: at}, boxes)
    world.lay()
    world.blow()
    return world.lost(FOE)


def test_a_charge_takes_the_measured_health_in_the_open_and_behind_a_wall() -> None:
    for at, lost in OPEN_LOSS:
        assert _loss(at) == pytest.approx(lost, abs=0.5)
    for to_the_eye, lost in WALL_LOSS:
        # The distances are in whole units, and a unit is a quarter of a point of health.
        assert _loss(float(np.sqrt(to_the_eye**2 - EYE_ABOVE**2)), (WALL,)) == pytest.approx(lost, abs=0.5)


def test_the_throw_and_the_trigger_take_the_measured_times() -> None:
    world = World({OWNER: float(_strip().areas[0].center[0])})
    world.batch.state["throw_request_kind"] = jnp.asarray([[C4, -1, -1]])
    world.batch.state["throw_request_area"] = jnp.asarray([[_strip().areas[0].id, -1, -1]])
    pressed = world.batch.tick
    while world.charge() != LYING:
        world.step()
        assert world.batch.tick < pressed + ticks(5.0)
    world.trigger()
    world.step(ticks(5.0))
    seconds = (world.last_blast() - pressed) * TICK
    # Each of the three times is rounded to a step.
    assert seconds == pytest.approx(RELEASE + READY + BANG, abs=1.5 * TICK)


def test_a_charge_thrown_level_comes_to_lie_where_it_does_in_the_game() -> None:
    eye = np.array([[-300.0, 0.0, 69.0]])
    one = np.zeros(1)
    ep = grenadeenv.Episode(
        grenade=np.array([grenadeenv.CHARGE]),
        geometry=np.array([grenadeenv.OPEN]),
        map_id=np.array([0]),
        origin=eye,
        target=eye + 200.0,
        bearing=one,
        distance=one + 200.0,
        rise=one,
    )
    action = grenadeenv.Action(yaw=one, pitch=one, underhand=np.zeros(1, bool), cook=one)
    flown = grenadeenv.fly(ep, action, {0: _mesh(FLOOR)})
    # Eleven C4 came to lie 238 to 259 units ahead. A charge is a point here and not a body, so it touches the ground a
    # little later than in the game (198 units ahead, measured 186 to 193) and lies at 262.
    assert float(flown.blast[0, 0] - eye[0, 0]) == pytest.approx((238.0 + 259.0) / 2.0, abs=15.0)
    assert float(flown.air[0]) == pytest.approx(0.43, abs=0.03)


def test_the_charge_of_a_dead_owner_never_goes_off() -> None:
    world = World({FOE: 300.0})
    world.lay()
    world.step()
    world.kill(OWNER)
    world.step(ticks(0.5) - 1)
    assert world.charge() == OWNERLESS
    world.step()
    assert world.charge() == NO_CHARGE
    world.step(DRAW_TICKS + FUSE_TICKS)
    assert world.lost(FOE) == 0.0


def test_a_blast_finds_no_charge_of_a_dead_owner_to_set_off() -> None:
    world = World()
    world.lay()
    world.lay(100.0, FOE)
    world.step()
    world.kill(OWNER)
    world.step()
    world.blow(FOE)
    before = world.last_blast()
    world.step(ticks(2.0))
    assert (world.charge(), world.last_blast()) == (NO_CHARGE, before)


def test_a_dead_owner_who_is_back_within_a_step_has_no_charge_out() -> None:
    world = World({FOE: 300.0})
    world.lay()
    world.step()
    # It died and respawned between two steps: the game removed the charge with the weapon of the old life.
    world.set("respawns", int(np.asarray(world.batch.state["respawns"])[0, OWNER]) + 1)
    world.step(ticks(0.5))
    assert world.charge() == NO_CHARGE
    world.blow()
    assert world.lost(FOE) == 0.0


def test_a_charge_lies_for_six_seconds_without_a_press_and_then_takes_one() -> None:
    world = World({FOE: 300.0})
    world.lay()
    before = world.last_blast()
    world.step(ticks(6.0))
    assert (world.charge(), world.last_blast(), world.lost(FOE)) == (LYING, before, 0.0)
    world.blow()
    assert world.lost(FOE) > 0.0


@pytest.mark.parametrize("who", [FOE, MATE])
def test_a_blast_sets_a_charge_off_after_the_measured_time_and_a_teammates_does_not(who: int) -> None:
    world = World()
    world.lay()
    world.lay(500.0, who)
    world.blow(who)
    before = world.last_blast()
    if who == MATE:
        world.step(ticks(2.0))
        assert (world.charge(), world.last_blast()) == (LYING, before)
        return
    assert world.charge() == HIT
    world.step(ticks(2.0))
    low, high = SET_OFF_AFTER
    # Half a step more at both ends: a time is played in whole steps.
    assert low - TICK / 2 <= (world.last_blast() - before) * TICK <= high + TICK / 2
