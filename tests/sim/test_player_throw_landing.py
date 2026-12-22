"""A player's throw in the batch lands where level 0's throw lands: same flight, cook and fuse."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import explosives, grenadeenv
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1_FIRE
from mapgen.sim.explosive_use import GONE_OFF, ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.explosives import LAND_HEIGHT
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.launcher_flight import INTERIM_LAUNCHER_SPREAD
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_batch_reload_throw import _alive_after, _batch, _team
from tests.sim.test_grenadeexam import FLOOR, _box, _mesh

FRAG, SMOKE, FLASH, THROWER, TARGET = 0, 1, 3, 0, 5
KINDS_THROWN = ("frag", "smoke", "flash", "fire", "incendiary")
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
    press = float(grenadeenv.press_seconds(ep.grenade, action.underhand, action.cook)[0])
    seconds = press + float(grenadeenv.flight_seconds(ep.grenade, action.underhand, action.cook)[0])
    return flown.blast[0], seconds, press


def test_a_players_throw_goes_off_at_level_zeros_landing_point_and_time() -> None:
    point, seconds, _ = _level0_throw()
    # The enemy stands 100 units behind the target: one on the target would be hit by the grenade itself.
    batch = _batch(_team(kind=FRAG, area=TARGET + 1), counts=[{"frag": 1}, {}], defender=TARGET + 2)
    alive = _alive_after(batch, 80)
    died = next(i for i, row in enumerate(alive) if not row[1])
    assert died == round(seconds / TICK)
    np.testing.assert_allclose(np.asarray(batch.state["blast_from"])[0, 1], point, rtol=1e-6, atol=1e-3)


def _world(
    kind: str,
    area: int | None,
    *,
    boxes: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (),
    commands: tuple[ExplosiveCommand, ...] = (),
    victim: int = 6,
) -> JaxBatch:
    """One of each kind in the hand of the agent in area 1, on a floor with `boxes`. It asks for a throw of `kind` at
    `area` (None: it asks for none, and `commands` are the scripted throws). The features and
    the launcher's spread are level 1's."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((victim,),))]
    mesh = _mesh(FLOOR, *(_box(*b) for b in boxes))
    features = replace(LEVEL1_FIRE.stage.features.explosives, smoke=True, flash=True)
    names = features.kinds()
    asked = _team() if area is None else _team(kind=names.index(kind), area=area)
    hooks = (
        JaxPolicies(sim, {ATTACK: asked}, [1]),
        JaxExplosives(
            explosives.build_tables(sim, mesh),
            [dict.fromkeys(KINDS_THROWN, 1), {}],
            commands,
            features=features,
            policy_throws=True,
            launcher_spread=INTERIM_LAUNCHER_SPREAD,
        ),
    )
    return JaxBatch(sim, agents, seed=3, rounds=1, time_limit=12.0, hooks=hooks, ends_on_arrival=False)


def _explosives(batch: JaxBatch) -> JaxExplosives:
    hook = batch.hooks[1]
    assert isinstance(hook, JaxExplosives)
    return hook


def _left(batch: JaxBatch, kind: str) -> int:
    hook = _explosives(batch)
    return int(np.asarray(batch.hook_state[1]["count"])[0, 0, hook.kinds.index(kind)])


@pytest.mark.parametrize("kind", KINDS_THROWN)
def test_every_throw_the_reach_table_allows_leaves_the_hand(kind: str) -> None:
    # A wall 200 units high at x = 350, in area 4, and one 3000 units high at x = 750.
    boxes = (((345.0, -900.0, 0.0), (355.0, 900.0, 200.0)), ((745.0, -900.0, 0.0), (755.0, 900.0, 3000.0)))
    for area in (1, 2, 6, 9):
        batch = _world(kind, area, boxes=boxes)
        tables = _explosives(batch).tables
        for _ in range(3):
            batch.step()
        assert tables.throw_reaches(0, area - 1) == (area < 8), area
        assert _left(batch, kind) == (0 if area < 8 else 1), area


def test_a_smoke_at_an_area_100_units_away_goes_off_there() -> None:
    batch = _world("smoke", 2)
    for _ in range(60):
        batch.step()
    own = batch.hook_state[1]
    assert int(np.asarray(own["command_state"])[0].max()) == GONE_OFF
    until = np.asarray(batch.state["smoke_until"])[0]
    cloud = np.asarray(batch.state["smoke_center"])[0][until > batch.tick]
    assert len(cloud) == 1
    assert abs(float(cloud[0, 0]) - 150.0) < 30.0


def test_a_scripted_molotov_burns_only_after_its_release_and_its_flight() -> None:
    batch = _world("fire", None, commands=(ExplosiveCommand(0, 1, 0, "fire", 6),))
    lit = None
    for tick in range(1, 60):
        batch.step()
        if lit is None and (np.asarray(batch.state["fire_start"]) >= 0).any():
            lit = tick
    assert lit is not None
    # 500 units at 1000 units a second, after the 2.14 s of the throw.
    assert 1 + 21 + 5 <= lit <= 1 + 21 + 8
    where = np.asarray(batch.state["fire_center"])[np.asarray(batch.state["fire_start"]) >= 0]
    assert abs(float(where[0, 0]) - 550.0) < 60.0


@pytest.mark.parametrize(("kind", "seconds"), [("frag", 4.0), ("fire", 0.4687)])
def test_a_thrower_who_dies_before_the_release_drops_the_grenade_at_their_feet(kind: str, seconds: float) -> None:
    batch = _world(kind, 6)
    for _ in range(10):
        batch.step()
    assert _left(batch, kind) == 0
    batch.state["alive"] = np.array([[False, True]])
    batch.state["health"] = np.array([[0.0, 100.0]], np.float32)
    batch.step()
    slot = int(np.flatnonzero(np.asarray(batch.hook_state[1]["local"])[0])[0])
    drop = int(np.asarray(batch.hook_state[1]["drop_tick"])[0, slot])
    assert int(np.asarray(batch.hook_state[1]["blast_tick"])[0, slot]) == drop + round(seconds / TICK)
    for _ in range(round(seconds / TICK) + 2):
        batch.step()
    # The other player stands 500 units away: too far for the fire, and 550 units from the frag's target.
    assert int(np.asarray(batch.hook_state[1]["command_state"])[0, slot]) == GONE_OFF
    if kind == "fire":
        lit = np.asarray(batch.state["fire_center"])[np.asarray(batch.state["fire_start"]) >= 0]
        assert abs(float(lit[0, 0]) - 50.0) < 1.0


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


def test_a_flash_goes_off_at_its_own_time() -> None:
    _, seconds, _ = _level0_throw(list(grenadeenv.ENTITIES).index("flash"))
    assert round(seconds / TICK) != round(_level0_throw(FRAG)[1] / TICK)
    on = ExplosiveFeatures(frag=True, smoke=True, flash=True)
    assert _ticks(FLASH, on, {"flash": 1})[0] == 1 + round(seconds / TICK)


def test_a_holder_who_dies_and_respawns_in_one_tick_leaves_the_armed_grenade_where_they_died() -> None:
    batch = _world("frag", 6)
    for _ in range(10):
        batch.step()
    fell = np.asarray(batch.state["positions"])[0, 0].copy()
    batch.state["alive"] = np.array([[False, True]])
    batch.place(np.array([[True, False]]), np.array([[9, 6]]))
    batch.step()
    own = batch.hook_state[1]
    slot = int(np.argmax(np.asarray(own["drop_tick"])[0]))
    assert int(np.asarray(own["drop_tick"])[0, slot]) == batch.tick
    np.testing.assert_allclose(np.asarray(own["drop_at"])[0, slot], fell, atol=1.0)
    while int(np.asarray(batch.hook_state[1]["command_state"])[0, slot]) != GONE_OFF:
        batch.step()
    # The new life stands 850 units from the grenade, out of its reach.
    assert float(np.asarray(batch.state["health"])[0, 0]) == 100.0
    assert float(np.asarray(batch.state["health"])[0, 1]) < 100.0
