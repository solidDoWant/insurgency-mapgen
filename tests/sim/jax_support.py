"""A small simulator map and scenario for the JAX port's tests."""

from __future__ import annotations

from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.settings import ROUND_SERVER
from mapgen.sim.workload import Scenario, objective_scenario
from tests.sim.support import with_rays_like_nav

ATTACK, DEFEND = 2, 3


def _area(i: int, shift: tuple[float, float] = (0.0, 0.0)) -> SimArea:
    x0, y0 = (i - 1) * 100.0 + shift[0], shift[1]
    corners = ((x0, y0, 0.0), (x0 + 100, y0, 0.0), (x0 + 100, y0 + 100, 0.0), (x0, y0 + 100, 0.0))
    return SimArea(i, (x0 + 50, y0 + 50, 0.0), 0, corners, None)


def _stage(
    index: int, zone_area: int, attack_spawn: int, defend_spawn: int, shift: tuple[float, float] = (0.0, 0.0)
) -> SimStage:
    def centre(area: int) -> tuple[float, float, float]:
        return (area * 100.0 - 50 + shift[0], 50.0 + shift[1], 0.0)

    return SimStage(
        index,
        SimObjective("capture_zone", centre(zone_area), (zone_area,)),
        SimZone("a", ATTACK, (centre(attack_spawn),), (attack_spawn,)),
        SimZone("d", DEFEND, (centre(defend_spawn),), (defend_spawn,)),
    )


def corridor_map(shift: tuple[float, float] = (0.0, 0.0), sight: int = 10) -> SimMap:
    """Ten areas in a row where everyone sees everyone, three stages, attackers from the west; `shift` moves
    the whole map by (x, y), and with `sight` below 9 an area sees only the areas up to `sight` away."""
    areas = tuple(_area(i, shift) for i in range(1, 11))
    edges = tuple(
        SimEdge(s, t, 100.0, 100.0 / 220, "walk") for s in range(1, 11) for t in (s - 1, s + 1) if 1 <= t <= 10
    )
    ids = [a.id for a in areas]
    sees = {i: [j for j in ids if j != i and abs(j - i) <= sight] for i in ids}
    spots = [(3, 1, 10), (6, 1, 10), (9, 1, 10)]
    stages = tuple(_stage(i, *spots[i], shift=shift) for i in range(3))
    return with_rays_like_nav(SimMap("code_map", ATTACK, areas, edges, visibility_matrix(ids, sees), stages))


def corridor_scenario(time_limit: float = 240.0) -> Scenario:
    return objective_scenario(corridor_map(), 4, 3, settings=ROUND_SERVER, time_limit=time_limit)


def wide_corridor_map() -> SimMap:
    """`corridor_map` with the same ids, edges and table shapes but other geometry: areas 160 units long,
    and the objectives one area further east."""
    width = 160.0

    def centre(i: int) -> tuple[float, float, float]:
        return ((i - 0.5) * width, 50.0, 0.0)

    def area(i: int) -> SimArea:
        x0 = (i - 1) * width
        corners = ((x0, 0.0, 0.0), (x0 + width, 0.0, 0.0), (x0 + width, 100.0, 0.0), (x0, 100.0, 0.0))
        return SimArea(i, centre(i), 0, corners, None)

    def stage(index: int, zone_area: int) -> SimStage:
        return SimStage(
            index,
            SimObjective("capture_zone", centre(zone_area), (zone_area,)),
            SimZone("a", ATTACK, (centre(1),), (1,)),
            SimZone("d", DEFEND, (centre(10),), (10,)),
        )

    areas = tuple(area(i) for i in range(1, 11))
    edges = tuple(
        SimEdge(s, t, width, width / 220, "walk") for s in range(1, 11) for t in (s - 1, s + 1) if 1 <= t <= 10
    )
    ids = [a.id for a in areas]
    sees = {i: [j for j in ids if j != i] for i in ids}
    stages = tuple(stage(i, zone) for i, zone in enumerate((4, 7, 9)))
    return with_rays_like_nav(SimMap("wide_code_map", ATTACK, areas, edges, visibility_matrix(ids, sees), stages))
