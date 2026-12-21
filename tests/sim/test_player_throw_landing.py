"""A player's throw in the batch lands where level 0's throw lands: same flight, cook and fuse."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import explosives, grenadeenv
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.explosives import LAND_HEIGHT
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies
from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_batch_reload_throw import _alive_after, _batch, _team

FRAG, SMOKE, FLASH, THROWER, TARGET = 0, 1, 3, 0, 5
OPEN_FIELD = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def _level0_throw(kind: int = FRAG) -> tuple[Any, float, float]:
    """The point and the seconds from the press to the blast of level 0's scripted throw between the two areas."""
    centers = np.array([a.center for a in corridor_map().areas], np.float64)
    origin = centers[THROWER] + np.array([0.0, 0.0, EYE_HEIGHT])
    goal = centers[TARGET] + np.array([0.0, 0.0, LAND_HEIGHT])
    flat = goal[:2] - origin[:2]
    ep = grenadeenv.Episode(
        grenade=np.array([kind]),
        geometry=np.array([grenadeenv.OPEN]),
        map_id=np.array([0]),
        origin=origin[None],
        target=goal[None],
        bearing=np.array([np.arctan2(flat[1], flat[0])]),
        distance=np.array([np.linalg.norm(flat)]),
        rise=np.array([goal[2] - origin[2]]),
    )
    action = grenadeenv.scripted_policy(ep, 0)
    flown = grenadeenv.fly(ep, action, {0: OPEN_FIELD})
    seconds = float(
        np.maximum(grenadeenv.RELEASE[0], action.cook[0])
        + grenadeenv.flight_seconds(ep.grenade, action.underhand, action.cook)[0]
    )
    press = float(np.maximum(grenadeenv.RELEASE[0], action.cook[0]))
    return flown.blast[0], seconds, press


def test_a_players_throw_goes_off_at_level_zeros_landing_point_and_time() -> None:
    point, seconds, _ = _level0_throw()
    batch = _batch(_team(kind=FRAG, area=TARGET + 1), counts=[{"frag": 1}, {}])
    alive = _alive_after(batch, 80)
    died = next(i for i, row in enumerate(alive) if not row[1])
    assert died == round(seconds / TICK)
    np.testing.assert_allclose(np.asarray(batch.state["blast_from"])[0, 1], point, rtol=1e-6, atol=1e-3)


def test_a_throw_the_scripted_thrower_cannot_make_uses_nothing() -> None:
    # The next area is closer than the shortest throw level 0 makes.
    batch = _batch(_team(kind=FRAG, area=2), counts=[{"frag": 1}, {}])
    alive = _alive_after(batch, 80)
    assert all(row == [True, True] for row in alive)
    assert int(np.asarray(batch.hook_state[1]["count"])[0, 0, FRAG]) == 1


def _ticks(kind: int, features: ExplosiveFeatures, count: dict[str, int]) -> tuple[int, int]:
    """The tick the policy slot of the first agent goes off, for a throw of `kind` asked for at the first tick."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    tables = explosives.build_tables(sim, OPEN_FIELD)
    hooks = (
        JaxPolicies(sim, {ATTACK: _team(kind=kind, area=TARGET + 1)}, [1]),
        JaxExplosives(tables, [count, {}], features=features, policy_throws=True),
    )
    batch = JaxBatch(sim, agents, seed=3, rounds=1, time_limit=12.0, hooks=hooks, ends_on_arrival=False)
    batch.step()
    batch.step()
    own = batch.hook_state[1]
    release = int(np.asarray(own["release"])[0, 1]) if "release" in own else -1
    return int(np.asarray(own["blast_tick"])[0, 1]), release


def test_a_smoke_goes_off_at_level_zeros_time_for_a_smoke() -> None:
    _, seconds, _ = _level0_throw(SMOKE)
    _, frag_seconds, _ = _level0_throw(FRAG)
    on = ExplosiveFeatures(frag=True, smoke=True)
    assert _ticks(SMOKE, on, {"smoke": 1})[0] == 1 + round(seconds / TICK)
    # The two kinds' times differ, so the table row is the kind's own.
    assert round(seconds / TICK) != round(frag_seconds / TICK)


def test_a_cooked_grenade_goes_off_at_level_zeros_time_with_fuse_timing_on() -> None:
    _, seconds, press = _level0_throw(FRAG)
    on = ExplosiveFeatures(frag=True, smoke=True, fuse_timing=True)
    assert _ticks(FRAG, on, {"frag": 1}) == (1 + round(seconds / TICK), 1 + round(press / TICK))


def test_a_flash_is_thrown_on_the_frags_flight() -> None:
    _, seconds, _ = _level0_throw(FRAG)
    on = ExplosiveFeatures(frag=True, smoke=True, flash=True)
    assert _ticks(FLASH, on, {"flash": 1})[0] == 1 + round(seconds / TICK)
