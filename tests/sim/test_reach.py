"""A cache no attacker can walk to: the reachable area nearest to it stands in, or the stage is flagged."""

from __future__ import annotations

import math

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.reach import with_reachable_objectives
from mapgen.sim.routes import stage_routes

# A street of 100-unit areas along x at z 0, from the spawn (area 1) east; the cache stands on a rooftop
# island (area 50) with no edge onto it.
ROOF = 50


def _area(area_id: int, x: float, z: float = 0.0) -> SimArea:
    corners = ((x - 50, -50, z), (x + 50, -50, z), (x + 50, 50, z), (x - 50, 50, z))
    return SimArea(area_id, (x, 0.0, z), 0, corners, None)


def _map(cache_x: float, kind: str = "cache", street: int = 6) -> SimMap:
    """The street areas 1..`street` at x 0, 100, ...; the roof island at `cache_x`, 300 units up."""
    areas = [_area(i, 100.0 * (i - 1)) for i in range(1, street + 1)] + [_area(ROOF, cache_x, 300.0)]
    centers = {a.id: a.center for a in areas}
    pairs = [(i, i + 1) for i in range(1, street)]
    edges = tuple(
        SimEdge(s, t, math.dist(centers[s], centers[t]), math.dist(centers[s], centers[t]) / 200.0, "walk")
        for a, b in pairs
        for s, t in ((a, b), (b, a))
    )
    ids = sorted(a.id for a in areas)
    stage = SimStage(
        0,
        SimObjective(kind, (cache_x, 0.0, 300.0), (ROOF,)),
        SimZone("attackers", 2, ((0.0, 0.0, 0.0),), (1,)),
        None,
    )
    return SimMap("code_map", 2, tuple(sorted(areas, key=lambda a: a.id)), edges, visibility_matrix(ids, {}), (stage,))


def _no_walls() -> CollisionMesh:
    return CollisionMesh(
        [(-1e5, -1e5, -1000.0), (1e5, -1e5, -1000.0), (1e5, 1e5, -1000.0), (-1e5, 1e5, -1000.0)],
        [(0, 1, 2), (0, 2, 3)],
    )


def _wall_at(x: float, top: float = 1000.0) -> CollisionMesh:
    """A wall across the street at `x`, up to z `top`."""
    return CollisionMesh([(x, -1e4, -1000.0), (x, 1e4, -1000.0), (x, 1e4, top), (x, -1e4, top)], [(0, 1, 2), (0, 2, 3)])


def test_the_route_ends_at_the_nearest_reachable_area_in_sight_within_the_charge_radius() -> None:
    sim = with_reachable_objectives(_map(cache_x=650.0), _no_walls())
    stage = sim.stages[0]
    # Area 6 (x 500) is the street area nearest to the cache, 150 units away along x and 300 under it.
    assert stage.stand_in_area == 6
    assert stage.objective_areas == (ROOF, 6)
    assert not stage.unreachable
    assert stage_routes(sim, 0)[0][-1] == 6


def test_a_reachable_area_with_no_sight_line_to_the_cache_does_not_stand_in() -> None:
    # A wall at x 560 up to z 195 is above every line from area 6's eyes (z 64) to the cache (z 300), which
    # crosses x 560 at z 130 to 179, and under every line from area 5's, which crosses it at z 206 to 223.
    near_hidden = with_reachable_objectives(_map(cache_x=650.0), _wall_at(560.0, top=195.0)).stages[0]
    assert near_hidden.stand_in_area == 5
    assert near_hidden.objective_areas == (ROOF, 5)
    # With a high wall east of every street area, no area sees the cache.
    hidden = with_reachable_objectives(_map(cache_x=650.0), _wall_at(560.0)).stages[0]
    assert hidden.stand_in_area is None
    assert hidden.unreachable


def test_a_charge_reaches_a_cache_through_a_fence_and_not_through_glass() -> None:
    wall = _wall_at(550.0)
    fence = CollisionMesh(wall.vertices, wall.faces, grate_faces=[True, True])
    glass = CollisionMesh(wall.vertices, wall.faces, glass_faces=[True, True])
    assert with_reachable_objectives(_map(cache_x=650.0), fence).stages[0].stand_in_area == 6
    assert with_reachable_objectives(_map(cache_x=650.0), glass).stages[0].unreachable


def test_an_area_beyond_the_charge_radius_does_not_stand_in() -> None:
    # Area 6 is 300 units under the cache: at x 500 + 519 it is sqrt(519^2 + 300^2) = 599.5 units away, in reach.
    inside = with_reachable_objectives(_map(cache_x=1019.0), _no_walls()).stages[0]
    assert inside.stand_in_area == 6
    assert inside.objective_areas == (ROOF, 6)
    # At x 500 + 521 it is 601.2 units away: too far.
    outside = with_reachable_objectives(_map(cache_x=1021.0), _no_walls()).stages[0]
    assert outside.stand_in_area is None
    assert outside.unreachable
    assert stage_routes(with_reachable_objectives(_map(cache_x=1021.0), _no_walls()), 0) == ()


def test_a_capture_zone_no_attacker_can_walk_to_is_flagged_not_stood_in() -> None:
    stage = with_reachable_objectives(_map(cache_x=650.0, kind="capture_zone"), _no_walls()).stages[0]
    assert stage.stand_in_area is None
    assert stage.unreachable


def test_a_cache_the_attackers_can_walk_to_keeps_its_areas() -> None:
    sim = _map(cache_x=650.0)
    linked = SimEdge(6, ROOF, 335.0, 2.0, "walk")
    walkable = SimMap(sim.map_name, 2, sim.areas, (*sim.edges, linked), sim.visibility, sim.stages)
    stage = with_reachable_objectives(walkable, _no_walls()).stages[0]
    assert stage.stand_in_area is None
    assert not stage.unreachable


def test_broken_areas_cut_the_walk_to_the_cache() -> None:
    sim = _map(cache_x=650.0)
    linked = SimEdge(6, ROOF, 335.0, 2.0, "walk")
    broken = SimStage(0, sim.stages[0].objective, sim.stages[0].attacker_spawn, None, broken_areas=(4,))
    walkable = SimMap(sim.map_name, 2, sim.areas, (*sim.edges, linked), sim.visibility, (broken,))
    stage = with_reachable_objectives(walkable, _no_walls()).stages[0]
    # Areas 5 and 6 are cut off by the broken area 4; area 3 at x 200 is 450 units along x and 300 down: 541.
    assert stage.stand_in_area == 3
    assert stage.objective_areas == (ROOF, 3)
