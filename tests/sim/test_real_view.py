"""Levels 1 and 2 perceive through the view that level 0 turns: a grenade, the side of a hit and a flash go by where
the bot looks, not by where the nearest enemy stands."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.explosive_use import FLASH, FRAG, driven_yaw
from mapgen.sim.level0order import to_intents
from mapgen.sim.level1env import Level0Plug, Level1Env
from mapgen.sim.level1exam import LiveLevel0, live_arguments
from tests.sim.test_level1env import _config, _goto
from tests.sim.test_live_grenades import _own, _throw
from tests.sim.test_world_sight import SIDE, _region, _source, _tables

LEARNER, ENEMY = 0, 2
AREA = 1


def _turn_to(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """A level 0 whose output turns its view to the yaw `params` and never fires."""
    turn = (params - own.view[0] + 180.0) % 360.0 - 180.0
    change = jnp.stack([turn, -own.view[1]])
    return to_intents(order)._replace(view_change=change, fire=jnp.bool_(False)), carry


def _env(yaw: float) -> Level1Env:
    """The learner in area 1 with an enemy in sight in front of it (along x), after its level 0 turned it to `yaw`."""
    source = _source()
    sim = _region(source)
    level0 = LiveLevel0(Level0Plug(_turn_to, jnp.float32(yaw)), lambda s: s.hull_field)
    env = Level1Env(
        sim, _config(1, live_grenades=True), 3, explosive_tables=_tables(source), **live_arguments(level0, sim)
    )
    shape = np.asarray(env.batch.state["alive"]).shape
    places = np.zeros((*shape, 3), np.float32)
    places[..., 0] = 3 * SIDE
    places[:, LEARNER, 0] = AREA * SIDE
    areas = np.asarray(env.batch.area_at(jnp.asarray(places))).astype(np.int32)
    stay = _goto(env, int(env.batch.sim_map.areas[AREA].id))
    # The motor turns a view 18 degrees in one step at most.
    for _ in range(12):
        env.batch.state["positions"], env.batch.state["area_index"] = places.copy(), areas.copy()
        env.batch.state["health"] = np.full(shape, 1e6, np.float32)
        env.step(stay)
    env.batch.state["positions"], env.batch.state["area_index"] = places.copy(), areas.copy()
    assert abs((float(env.batch.state["view"][0, LEARNER, 0]) - yaw + 180.0) % 360.0 - 180.0) < 1.0
    return env


@pytest.mark.parametrize(("yaw", "seen"), [(180.0, False), (0.0, True)])
def test_a_grenade_behind_the_bots_real_back_is_seen_only_after_it_turns(yaw: float, seen: bool) -> None:
    env = _env(yaw)
    _throw(env, thrower=ENEMY, target=2, kind=FRAG, landed_ago=5)
    assert bool(np.asarray(env.observation().grenade_known)[0, LEARNER].any()) is seen


@pytest.mark.parametrize(("yaw", "side"), [(30.0, 0.0), (-150.0, 180.0), (-60.0, 90.0), (120.0, -90.0)])
def test_the_side_of_a_hit_goes_by_the_bots_real_view(yaw: float, side: float) -> None:
    """The hit comes from straight along x. The mark is on the side of the view nearest that: front, behind, left or
    right of where the bot looks."""
    env = _env(yaw)
    state = env.batch.state
    source = np.array(state["positions"])
    source[:, LEARNER, 0] += 100.0
    state["blast_from"] = source
    state["blast_hit_tick"] = np.full_like(np.asarray(state["blast_hit_tick"]), int(env.batch.tick))
    reading = env._hit_reading(np.array([LEARNER]), np.ones((1, 1), bool))
    x, y = np.asarray(reading["hit_direction"])[0, 0]
    assert np.degrees(np.arctan2(y, x)) == pytest.approx((yaw + side + 180.0) % 360.0 - 180.0, abs=1.5)


def test_a_flash_behind_the_bots_real_back_is_weaker_than_one_in_front() -> None:
    peaks = {}
    for yaw in (0.0, 180.0):
        env = _env(yaw)
        spot = _throw(env, thrower=ENEMY, target=2, kind=FLASH, fuse_left=1)
        points = _own(env)["land_point"]
        points[:] = np.broadcast_to(spot, points.shape)
        env.step(_goto(env, int(env.batch.sim_map.areas[AREA].id)))
        peaks[yaw] = float(np.asarray(env.batch.state["blind_peak"])[0, LEARNER])
    assert peaks[0.0] > peaks[180.0]


def test_an_agent_that_no_motor_drives_keeps_the_stand_in_view() -> None:
    view = np.array([[90.0, 0.0], [np.nan, np.nan]])
    stand_in = np.array([0.5, 0.5])
    np.testing.assert_allclose(driven_yaw(np, view, stand_in), [np.pi / 2, 0.5])
    assert driven_yaw(np, None, stand_in) is stand_in
