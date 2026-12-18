"""Ladders and jump-reachable surfaces the nav leaves out, on simulator maps built in code."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from mapgen.analyze.climbs import describe_ladder, reachable_surfaces
from mapgen.analyze.output import dumps
from mapgen.model.navgraph import GRAVITY, JUMP_PENALTY
from mapgen.sim.agentspec import AgentSpec, SimCoreError
from mapgen.sim.climbs import ClimbFeatures, apply_climbs
from mapgen.sim.map import (
    SimArea,
    SimEdge,
    SimMap,
    read_sim_map,
    sim_map_document,
    visibility_matrix,
    with_climbs,
    write_sim_map,
)
from mapgen.sim.movement import RUN_SPEED
from tests.analyze.test_climbs import NAV, box, collision
from tests.analyze.test_doors import area, mesh
from tests.sim.support import BACKENDS, batch_bytes, new_batch, with_rays_like_nav

SPRINT = 220.0

# A corridor of three rooms along x at height 0, each 100 units square. Room 4 is a roof
# 200 units up, north of room 1, that no nav connection reaches. Room 1 matches the area of
# the analyzer tests' nav, so their collision boxes stand beside it.
ROOMS = {1: (0.0, 0.0, 0.0), 2: (100.0, 0.0, 0.0), 3: (200.0, 0.0, 0.0), 4: (0.0, 120.0, 200.0)}
LINKS = [(1, 2), (2, 1), (2, 3), (3, 2)]
# A box 40 high beside room 1: its top is a surface a jump from room 1 reaches.
LEDGE = collision(box((110, 20, 0), (150, 60, 40)))


def _area(area_id: int) -> SimArea:
    x0, y0, z = ROOMS[area_id]
    corners = ((x0, y0, z), (x0 + 100, y0, z), (x0 + 100, y0 + 100, z), (x0, y0 + 100, z))
    return SimArea(area_id, (x0 + 50, y0 + 50, z), 0, corners, None)


def _plain() -> SimMap:
    areas = tuple(_area(i) for i in sorted(ROOMS))
    centers = {a.id: a.center for a in areas}
    edges = tuple(
        SimEdge(s, t, math.dist(centers[s], centers[t]), math.dist(centers[s], centers[t]) / SPRINT, "walk")
        for s, t in sorted(LINKS)
    )
    seen = {1: [2, 3], 2: [1, 3], 3: [1, 2], 4: [1]}
    return with_rays_like_nav(SimMap("climb_map", 2, areas, edges, visibility_matrix(sorted(ROOMS), seen), ()))


def _ladder(joined: bool = False) -> dict[str, Any]:
    # Between room 1 (its bottom at y 110 is within reach of room 1's north side) and the roof.
    ladder = describe_ladder(3, "func_ladder", [46, 106, 0], [54, 114, 200])
    ladder["nav_ladders"], ladder["joined_by_nav"] = [], joined
    return ladder


def _climbs() -> SimMap:
    return with_climbs(_plain(), [_ladder()], reachable_surfaces(LEDGE, NAV))


def test_flags_off_play_the_map_as_before() -> None:
    plain, climbs = _plain(), _climbs()
    assert climbs.climb_edges
    assert climbs.climb_areas
    played = apply_climbs(climbs, ClimbFeatures())
    assert played.areas == plain.areas
    assert played.edges == plain.edges
    assert played.visibility.tobytes() == plain.visibility.tobytes()
    agents = [AgentSpec(team=2, routes=((1, 3),)), AgentSpec(team=3, routes=((3, 1),))]
    for backend in BACKENDS:
        before = batch_bytes(backend, plain, agents, rounds=4, seed=11, time_limit=20.0)
        assert batch_bytes(backend, played, agents, rounds=4, seed=11, time_limit=20.0) == before


def test_surface_is_routed_over_by_human_like_players_only() -> None:
    sim, on = _climbs(), ClimbFeatures(surfaces=True)
    (surface,) = sim.climb_areas
    human, stock = apply_climbs(sim, on), apply_climbs(sim, on, "stock_bot")
    assert nx.shortest_path(human.graph(), 2, surface.id, weight="time") == [2, 1, surface.id]
    assert nx.shortest_path(human.graph(), surface.id, 3, weight="time") == [surface.id, 1, 2, 3]
    assert [a.id for a in stock.areas] == [a.id for a in human.areas]
    assert not nx.has_path(stock.graph(), 1, surface.id)
    assert not nx.has_path(stock.graph(), surface.id, 1)
    climber = [AgentSpec(team=2, routes=((3, surface.id),))]
    new_batch("numpy", human, climber, seed=1, rounds=1, time_limit=10.0)
    with pytest.raises(SimCoreError, match="no walkable path"):
        new_batch("numpy", stock, climber, seed=1, rounds=1, time_limit=10.0)
    # Someone on the ledge sees what someone in the room it is reached from sees.
    assert human.visible_from(surface.id) == human.visible_from(1) == (2, 3)
    assert human.sees(4, surface.id)


def test_unjoined_ladder_gives_an_edge_for_human_like_players_only() -> None:
    sim, on = _climbs(), ClimbFeatures(ladders=True)
    human, stock = apply_climbs(sim, on), apply_climbs(sim, on, "stock_bot")
    assert human.graph().edges[1, 4]["kind"] == "ladder"
    assert human.graph().edges[4, 1]["kind"] == "ladder"
    assert human.areas == sim.areas
    assert not nx.has_path(stock.graph(), 1, 4)
    assert not nx.has_path(stock.graph(), 4, 1)


def test_ladder_the_nav_joins_adds_no_edge() -> None:
    sim = with_climbs(_plain(), [_ladder(joined=True)], [])
    assert not apply_climbs(sim, ClimbFeatures(ladders=True)).graph().has_edge(1, 4)


@pytest.mark.parametrize(
    ("ladders", "surfaces"),
    [
        ([{**_ladder(), "top": [50.0, 110.0, math.nan]}], []),
        ([{**_ladder(), "bottom": "x"}], []),
        ([], [{"position": [130.0, 40.0, 40.0], "size": [40.0, 40.0], "height": 40.0, "nav_area": 99}]),
        ([], [{"position": [130.0, 40.0, 40.0], "size": [40.0, 40.0], "height": 40.0, "nav_area": [1]}]),
        ([], [{"position": [130.0, 40.0, 40.0], "size": [-1.0, 40.0], "height": 40.0, "nav_area": 1}]),
        ([], [{"position": [130.0, 40.0, 40.0], "size": [40.0, 40.0], "height": 400.0, "nav_area": 1}]),
        ([], [{"position": [130.0, math.inf, 40.0], "size": [40.0, 40.0], "height": 40.0, "nav_area": 1}]),
    ],
    ids=["nan top", "bad bottom", "unknown area", "area not an id", "negative size", "too high", "infinite position"],
)
def test_malformed_ladders_and_surfaces_are_left_out(ladders: list[Any], surfaces: list[Any]) -> None:
    sim = with_climbs(_plain(), ladders, surfaces)
    assert sim.climb_areas == ()
    assert sim.climb_edges == ()


def test_map_with_climbs_writes_identical_bytes_and_reads_back(tmp_path: Path) -> None:
    first = write_sim_map(_climbs(), tmp_path / "a")
    second = write_sim_map(_climbs(), tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
    back = read_sim_map(first)
    assert len(back.climb_areas) == 1
    assert len(back.climb_edges) == 4
    assert dumps(sim_map_document(back)) == first.read_bytes()


def test_surface_link_is_measured_between_the_nearest_edge_points() -> None:
    # A surface 480 units long, 40 high, 10 east of room 1: its centre is far away but the hop is short.
    big = collision(box((110, 20, 0), (590, 60, 40)))
    surfaces = reachable_surfaces(big, NAV)
    assert len(surfaces) == 1
    sim = with_climbs(_plain(), [], surfaces)
    hop = math.hypot(10.0, 40.0)
    jump = next(e for e in sim.climb_edges if e.kind == "jump")
    drop = next(e for e in sim.climb_edges if e.kind == "drop")
    assert jump.distance == pytest.approx(hop, abs=1e-6)
    assert drop.distance == pytest.approx(hop, abs=1e-6)
    # 480 units long: the link also walks half of that at run speed.
    across = 480 / 2 / RUN_SPEED
    assert jump.seconds == pytest.approx(hop / RUN_SPEED + across + JUMP_PENALTY)
    assert drop.seconds == pytest.approx(hop / RUN_SPEED + across + math.sqrt(2 * 40.0 / GRAVITY))


def _crossing_seconds(surface_box: Any) -> float:
    """Seconds to go from room 1 over the surface to room 2 by the climb edges."""
    nav = mesh(area(1, 0.0), area(2, 100.0))
    surfaces = reachable_surfaces(collision(surface_box), nav)
    assert [e["nav_area"] for e in surfaces[0]["entries"]] == [1, 2]
    sim = with_climbs(_plain(), [], surfaces)
    up = next(e for e in sim.climb_edges if e.kind == "jump" and e.source == 1)
    down = next(e for e in sim.climb_edges if e.kind == "drop" and e.target == 2)
    assert up.target == down.source
    return up.seconds + down.seconds


def test_crossing_a_large_climb_surface_takes_longer_than_a_small_one() -> None:
    small = _crossing_seconds(box((110, 20, 0), (150, 60, 40)))
    large = _crossing_seconds(box((110, 20, 0), (590, 60, 40)))
    assert large > small + 0.5


def test_surface_with_several_entries_sees_what_its_first_entry_sees() -> None:
    surface = {
        "position": [130.0, 40.0, 40.0],
        "size": [40.0, 40.0],
        "height": 40.0,
        "nav_area": 1,
        "entries": [{"nav_area": 1, "height": 40.0}, {"nav_area": 2, "height": 40.0}],
    }
    sim = apply_climbs(with_climbs(_plain(), [], [surface]), ClimbFeatures(surfaces=True))
    (new,) = sim.areas[len(ROOMS) :]
    assert sim.visible_from(new.id) == sim.visible_from(1) == (2, 3)
    assert sim.visible_from(new.id) != sim.visible_from(2)
