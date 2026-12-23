"""Drops and pickups played by the engagement hook of the JAX core, on a three-area micro map."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import EYE_HEIGHT
from mapgen.sim.guns import Gun
from mapgen.sim.hullfield import HullField, build_field, mesh_triangles
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxdrops import FIREARM, FREE, ITEM_SECONDS, hand_reaches, no_items
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.level1items import POSITION_SCALE
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from tests.sim.items_by_hand import Compiled
from tests.sim.jax_support import ATTACK, DEFEND
from tests.sim.support import with_rays_like_nav
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_level1env import _region_map, _tables

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, rack=0.0)
PISTOL = Gun(cycle=0.2, magazine=8, spares=2, chamber=True, tactical=1.5, empty=2.0, rack=0.0)
# Areas 40 units long, so the agents at the centres of areas 1 and 2 stand 40 units apart.
WIDTH = 40.0


def _micro_map(*, wall: bool) -> SimMap:
    """Three areas in a row; with `wall`, no area sees another (a wall between every two)."""

    def centre(i: int) -> tuple[float, float, float]:
        return ((i - 0.5) * WIDTH, 50.0, 0.0)

    def area(i: int) -> SimArea:
        x0 = (i - 1) * WIDTH
        corners = ((x0, 0.0, 0.0), (x0 + WIDTH, 0.0, 0.0), (x0 + WIDTH, 100.0, 0.0), (x0, 100.0, 0.0))
        return SimArea(i, centre(i), 0, corners, None)

    ids = [1, 2, 3]
    edges = tuple(SimEdge(s, t, WIDTH, WIDTH / 220, "walk") for s in ids for t in (s - 1, s + 1) if t in ids)
    sees = {i: [] if wall else [j for j in ids if j != i] for i in ids}
    stage = SimStage(
        0,
        SimObjective("capture_zone", centre(2), (2,)),
        SimZone("a", ATTACK, (centre(1),), (1,)),
        SimZone("d", DEFEND, (centre(3),), (3,)),
    )
    return with_rays_like_nav(
        SimMap("drop_micro_map", ATTACK, tuple(area(i) for i in ids), edges, visibility_matrix(ids, sees), (stage,))
    )


def _batch(
    *, wall: bool = False, time_limit: float = 40.0, spawn_drops: bool = False, field: HullField | None = None
) -> JaxBatch:
    """Agent 0 (a rifle) at the centre of area 1 and agent 1 (a pistol) at the centre of area 2; nobody shoots."""
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((2,),))]
    engagement = JaxEngagement(
        ["rifle", "rifle"],
        reactions=[0.1, 0.1],
        rate_scales=[0.0, 0.0],
        guns=[RIFLE, PISTOL],
        drops=True,
        spawn_drops=spawn_drops,
    )
    batch = JaxBatch(
        _micro_map(wall=wall),
        agents,
        seed=3,
        rounds=1,
        time_limit=time_limit,
        hooks=(engagement,),
        ends_on_arrival=False,
        hull_field=field,
    )
    # The view of each agent after the turn limits, as level 0 publishes it; NaN: no view yet.
    batch.state["view"] = np.full((1, 2, 2), np.nan, np.float32)
    batch.step()
    return batch


def _kill_agent_1(batch: JaxBatch) -> Any:
    """Kill agent 1 and play one tick; gives where it died."""
    where = np.asarray(batch.state["positions"])[0, 1].copy()
    batch.state["alive"][0, 1] = False
    batch.step()
    return where


def _aim_and_use(batch: JaxBatch, at: Any, *, press: bool = True) -> None:
    """Agent 0 turns its view onto the item at `at` from its eye and, with `press`, presses use; one tick."""
    eye = np.asarray(batch.state["positions"])[0, 0] + np.array([0.0, 0.0, EYE_HEIGHT])
    line = at - eye
    yaw = math.degrees(math.atan2(line[1], line[0]))
    pitch = math.degrees(math.atan2(line[2], math.hypot(line[0], line[1])))
    batch.state["view"][0, 0] = (yaw, pitch)
    batch.state["use_press"][0, 0] = press
    batch.step()


def _items(batch: JaxBatch) -> dict[str, np.ndarray]:
    own = batch.hook_state[0]
    return {k.removeprefix("item_"): np.asarray(v)[0] for k, v in own.items() if k.startswith("item_")}


def _held_gun(batch: JaxBatch) -> int:
    return int(np.asarray(batch.hook_state[0]["gun_kit"])[0, 0])


def test_a_dead_bots_gun_lies_at_its_death_position() -> None:
    batch = _batch()
    assert not (_items(batch)["kind"] != FREE).any()
    loaded = int(np.asarray(batch.hook_state[0]["gun_clip"])[0, 1])
    where = _kill_agent_1(batch)
    items = _items(batch)
    guns = np.flatnonzero(items["kind"] == FIREARM)
    assert guns.size == 1
    np.testing.assert_allclose(items["pos"][guns[0]], where)
    # The pistol is entry 1 of the gun catalogue, with the rounds that were loaded in it.
    assert int(items["gun"][guns[0]]) == 1
    assert loaded > 0
    assert int(items["rounds"][guns[0]]) == loaded


@pytest.mark.parametrize("spawn_drops", [False, True])
def test_an_attacker_that_dies_in_its_own_spawn_zone_leaves_its_gun_only_when_the_zones_do_not_count(
    spawn_drops: bool,
) -> None:
    batch = _batch(spawn_drops=spawn_drops)
    # Area 1 is the attackers' spawn zone.
    batch.state["alive"][0, 0] = False
    batch.step()
    assert (_items(batch)["kind"] == FIREARM).any() == spawn_drops


def test_a_bot_that_aims_at_the_gun_and_presses_use_ends_up_holding_it() -> None:
    batch = _batch()
    where = _kill_agent_1(batch)
    assert _held_gun(batch) == 0
    _aim_and_use(batch, where)
    assert _held_gun(batch) == 1
    items = _items(batch)
    # Its rifle lies where it stood, in the place of the pistol.
    rifle = np.flatnonzero(items["kind"] == FIREARM)
    assert [int(items["gun"][n]) for n in rifle] == [0]
    np.testing.assert_allclose(items["pos"][rifle[0]], np.asarray(batch.state["positions"])[0, 0])


@pytest.mark.parametrize("press", [False, True])
def test_the_gun_is_taken_only_with_the_use_press(press: bool) -> None:
    batch = _batch()
    where = _kill_agent_1(batch)
    _aim_and_use(batch, where, press=press)
    assert _held_gun(batch) == (1 if press else 0)


@pytest.mark.parametrize("wall", [False, True])
def test_a_gun_goes_45_seconds_after_the_drop_unless_a_living_player_could_see_it(wall: bool) -> None:
    batch = _batch(wall=wall, time_limit=60.0)
    _kill_agent_1(batch)
    for _ in range(round(ITEM_SECONDS / TICK)):
        batch.step()
    assert (_items(batch)["kind"] == FIREARM).sum() == 1
    batch.step()
    assert (_items(batch)["kind"] == FIREARM).sum() == (0 if wall else 1)


def test_a_wall_between_the_eye_and_the_gun_blocks_the_pickup() -> None:
    batch = _batch(wall=True)
    where = _kill_agent_1(batch)
    _aim_and_use(batch, where)
    assert _held_gun(batch) == 0
    assert int(_items(batch)["gun"][np.flatnonzero(_items(batch)["kind"] == FIREARM)[0]]) == 1


@pytest.mark.parametrize(("barrier", "taken"), [("open", 1), ("wall", 0), ("pane", 0), ("grate", 0)])
def test_what_stands_between_two_areas_that_see_each_other_blocks_the_pickup(barrier: str, taken: int) -> None:
    floor, across = (-200.0, -200.0, -20.0, 300.0, 300.0, 0.0), (36.0, -200.0, 0.0, 44.0, 300.0, 200.0)
    mesh = _box_mesh([floor] if barrier == "open" else [floor, across])
    marked = np.arange(len(mesh.faces)) >= len(_box_mesh([floor]).faces)
    marks: Any = {"pane": {"glass_faces": marked, "pane_faces": marked}, "grate": {"grate_faces": marked}}
    mesh = CollisionMesh(mesh.vertices, mesh.faces, **marks.get(barrier, {}))
    field = build_field(mesh_triangles(mesh), np.array([-150.0, -150.0, 250.0, 250.0]), (-40.0, 300.0))
    batch = _batch(field=field)
    where = _kill_agent_1(batch)
    _aim_and_use(batch, where)
    assert _held_gun(batch) == taken


def test_a_gun_against_a_wall_or_up_a_slope_is_in_reach() -> None:
    floor = (-200.0, -200.0, -20.0, 300.0, 300.0, 0.0)
    wall = (68.0, -200.0, 0.0, 80.0, 300.0, 200.0)
    steps = [(20.0 + 8.0 * k, -200.0, -20.0, 300.0, 300.0, 4.0 * k) for k in range(6)]
    for boxes, at in (([floor, wall], (64.0, 50.0, 0.0)), ([floor, *steps], (64.0, 50.0, 20.0))):
        extent, heights = np.array([-150.0, -150.0, 250.0, 250.0]), (-40.0, 300.0)
        field = build_field(mesh_triangles(_box_mesh(list(boxes))), extent, heights)
        items = no_items()
        items = items._replace(kind=items.kind.at[0].set(FIREARM), pos=items.pos.at[0].set(jnp.asarray(at)))
        grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
        eye = jnp.array([[4.0, 50.0, EYE_HEIGHT]])
        assert bool(hand_reaches(grid, eye, items)[0, 0])
        # Also when it is the last of a full world, and only that one: the others lie out of reach.
        full = items._replace(kind=jnp.full_like(items.kind, FIREARM), pos=jnp.full_like(items.pos, 5000.0))
        full = full._replace(pos=full.pos.at[-1].set(jnp.asarray(at)))
        assert np.flatnonzero(np.asarray(hand_reaches(grid, eye, full))[0]).tolist() == [len(full.kind) - 1]


def _level1_env(*, drops: bool) -> Level1Env:
    stage = LEVEL1[1].stage
    config = Level1Config(
        stage=replace(stage, features=replace(stage.features, drops=drops)),
        learners=2,
        opponents_count=2,
        rounds=2,
        episode_seconds=3.0,
        contract=True,
        area_rows=6,
        # The test map is dark, and in the dark a bot notices each item only with a chance.
        low_light=None,
    )
    return Level1Env(_region_map(), config, 3, explosive_tables=_tables())


def _kill_learner_1_and_step(env: Level1Env) -> np.ndarray:
    """Learner 1 dies where it stands; one decision step is played. Gives where it died (R x 3)."""
    p = int(env._players[1])
    where = np.asarray(env.batch.state["positions"])[:, p].copy()
    env.batch.state["alive"][:, p] = False
    env.batch.state["health"][:, p] = 0.0
    env.step()
    return where


@pytest.mark.parametrize("drops", [True, False])
def test_a_level1_bot_that_saw_a_death_gets_a_known_item_slot_at_the_death_position(drops: bool) -> None:
    env = _level1_env(drops=drops)
    env.step()
    seer = 0
    assert not np.asarray(env.observation().item_known).any()
    where = _kill_learner_1_and_step(env)
    obs = env.observation()
    known = np.asarray(obs.item_known)[:, seer]
    if not drops:
        assert not known.any()
        return
    # Both learners spawn in the same area, so learner 0 saw learner 1 fall in every round.
    assert known[:, 0].all()
    kinds = np.asarray(obs.item_kind)[:, seer, 0]
    assert kinds.tolist() == [[1.0, 0.0]] * env.config.rounds
    here = np.asarray(env.batch.state["positions"])[:, int(env._players[seer])]
    for r in range(env.config.rounds):
        firearm = [s for s in Compiled(env=env).slots[r][seer] if s.kind == FIREARM]
        assert len(firearm) == 1
        np.testing.assert_allclose(firearm[0].position, where[r], atol=1e-4)
        np.testing.assert_allclose(
            np.asarray(obs.item_position)[r, seer, 0], (where[r] - here[r]) / POSITION_SCALE, atol=1e-4
        )
