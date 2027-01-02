"""The nav mesh as a networkx graph with travel distances and times.

One node per nav area and one directed edge per area connection or ladder
direction. Source nav connections are already one-way (an area lists the
areas it can step to), and this module keeps that direction. On top of it, an
edge that climbs more than `JUMP_HEIGHT` is removed, so a drop that is too high
to jump back up exists in the downward direction only.

The speeds and penalties below are estimates from Insurgency's movement
values (sprint, walk and crouch speed). They get checked against bot round
timings later; `docs/dev/metrics.md` lists them. The ladder speed and the jump
height are the engine values of `docs/design/game-mechanics.md`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Final

import networkx as nx

from mapgen.model.nav import AreaAttribute, Direction, NavArea, NavLadder, NavMesh, Vec3

# Movement speeds in Hammer units per second.
SPRINT_SPEED: Final = 220.0
WALK_SPEED: Final = 120.0
CROUCH_SPEED: Final = 70.0
# The engine's `ladder_climb_speed`.
LADDER_SPEED: Final = 120.0
# Speed factor on stairs: bots slow down on steps.
STAIRS_FACTOR: Final = 0.85
# A rise above this needs a jump; above JUMP_HEIGHT it can't be climbed at all.
STEP_HEIGHT: Final = 18.0
# The highest ledge a player clears, measured in the engine: standing, double and
# crouch jumps all clear 48 units and none clears 52.
JUMP_HEIGHT: Final = 48.0
# Seconds a jump costs on top of the walking time.
JUMP_PENALTY: Final = 0.5
GRAVITY: Final = 800.0


def area_center(area: NavArea) -> Vec3:
    """The middle of the area, at the mean height of its four corners."""
    nw, se = area.north_west, area.south_east
    z = (nw[2] + se[2] + area.north_east_z + area.south_west_z) / 4
    return ((nw[0] + se[0]) / 2, (nw[1] + se[1]) / 2, z)


def area_height_at(area: NavArea, x: float, y: float) -> float:
    """The area's surface height at (x, y), bilinear between its corners; outside the area it clamps to the border."""
    nw, se = area.north_west, area.south_east
    width, depth = se[0] - nw[0], se[1] - nw[1]
    u = min(1.0, max(0.0, (x - nw[0]) / width)) if width > 0 else 0.0
    v = min(1.0, max(0.0, (y - nw[1]) / depth)) if depth > 0 else 0.0
    return nw[2] * (1 - u) * (1 - v) + area.north_east_z * u * (1 - v) + se[2] * u * v + area.south_west_z * (1 - u) * v


def shared_edge_midpoint(area: NavArea, other: NavArea, direction: Direction) -> Vec3:
    """The middle of the stretch where `area`'s side in `direction` meets `other`, on `area`'s surface."""
    nw, se = area.north_west, area.south_east
    onx, ony = other.north_west, other.south_east
    if direction in (Direction.NORTH, Direction.SOUTH):
        y = nw[1] if direction == Direction.NORTH else se[1]
        x = (max(nw[0], onx[0]) + min(se[0], ony[0])) / 2
    else:
        x = nw[0] if direction == Direction.WEST else se[0]
        y = (max(nw[1], onx[1]) + min(se[1], ony[1])) / 2
    return (x, y, area_height_at(area, x, y))


def area_speed(area: NavArea) -> float:
    """Units per second across the area, from its attributes (the slowest applicable one)."""
    speed = SPRINT_SPEED
    if area.attributes & AreaAttribute.CROUCH:
        speed = min(speed, CROUCH_SPEED)
    if area.attributes & (AreaAttribute.WALK | AreaAttribute.PRECISE):
        speed = min(speed, WALK_SPEED)
    if area.attributes & AreaAttribute.STAIRS:
        speed *= STAIRS_FACTOR
    return speed


def _dist(a: Vec3, b: Vec3) -> float:
    return math.dist(a, b)


def _connection_edge(
    src: NavArea, dst: NavArea, direction: Direction, speed: Callable[[NavArea], float]
) -> tuple[float, float, str] | None:
    """(distance, seconds, kind) for walking from src into dst, or None when dst is too high to climb."""
    edge = shared_edge_midpoint(src, dst, direction)
    rise = area_height_at(dst, edge[0], edge[1]) - edge[2]
    if rise > JUMP_HEIGHT:
        return None
    exit_point = (edge[0], edge[1], edge[2] + rise)
    distance = _dist(area_center(src), edge) + _dist(exit_point, area_center(dst))
    half_in = _dist(area_center(src), edge) / speed(src)
    half_out = _dist(exit_point, area_center(dst)) / speed(dst)
    seconds = half_in + half_out
    kind = "walk"
    if rise < -STEP_HEIGHT:
        # Falling adds the time spent in the air beyond the step down.
        kind = "drop"
        seconds += math.sqrt(2 * -rise / GRAVITY)
    elif dst.attributes & AreaAttribute.JUMP or (rise > STEP_HEIGHT and not dst.attributes & AreaAttribute.NO_JUMP):
        kind = "jump"
        seconds += JUMP_PENALTY
    return distance, seconds, kind


def _add_edge(graph: nx.DiGraph[int], src: int, dst: int, edge: tuple[float, float, str]) -> None:
    """Add an edge; when two exist for the same pair (a connection and a ladder), keep the quicker."""
    distance, seconds, kind = edge
    if graph.has_edge(src, dst) and graph[src][dst]["time"] <= seconds:
        return
    graph.add_edge(src, dst, distance=distance, time=seconds, kind=kind)


def build_nav_graph(mesh: NavMesh, speed: Callable[[NavArea], float] = area_speed) -> nx.DiGraph[int]:
    """The walkable graph: node = area id, edge attributes `distance` (units), `time` (seconds) and `kind`.

    `speed` gives the units per second across an area; the default is `area_speed`, the layout analyzers' speeds.

    Raises ValueError when a connection or ladder names an area that isn't in the mesh.
    """
    areas = {area.id: area for area in mesh.areas}
    graph: nx.DiGraph[int] = nx.DiGraph()
    for area_id in sorted(areas):
        graph.add_node(area_id, position=area_center(areas[area_id]), attributes=areas[area_id].attributes)

    for area_id in sorted(areas):
        area = areas[area_id]
        for direction in Direction:
            for other_id in sorted(set(area.connections[direction])):
                other = areas.get(other_id)
                if other is None:
                    raise ValueError(f"area {area_id} connects to missing area {other_id}")
                edge = _connection_edge(area, other, direction, speed)
                if edge is not None:
                    _add_edge(graph, area_id, other_id, edge)

    for ladder, bottom, top in _ladder_ends(mesh):
        _add_ladder_edges(graph, ladder, bottom, top, speed)
    return graph


def _ladder_ends(mesh: NavMesh) -> list[tuple[NavLadder, NavArea, NavArea]]:
    """Each ladder with its bottom area and one of its top areas, in ladder id order. A ladder whose bottom area is
    not in the mesh has none. Raises ValueError when a ladder names a top area that is not in the mesh."""
    areas = {area.id: area for area in mesh.areas}
    found = []
    for ladder in sorted(mesh.ladders, key=lambda ladder: ladder.id):
        bottom = areas.get(ladder.bottom_area_id)
        tops = (
            ladder.top_forward_area_id,
            ladder.top_left_area_id,
            ladder.top_right_area_id,
            ladder.top_behind_area_id,
        )
        for top_id in sorted({t for t in tops if t}):
            top = areas.get(top_id)
            if top is None:
                raise ValueError(f"ladder {ladder.id} leads to missing area {top_id}")
            if bottom is not None:
                found.append((ladder, bottom, top))
    return found


def nav_ladder_edges(
    mesh: NavMesh, speed: Callable[[NavArea], float] = area_speed
) -> dict[tuple[int, int], tuple[float, float, str]]:
    """The edge (distance, seconds, `ladder`) that each nav ladder gives, down and up, by (source, target) area ids.
    `build_nav_graph` keeps only the quicker of a ladder and a connection between the same two areas."""
    out: dict[tuple[int, int], tuple[float, float, str]] = {}
    for ladder, bottom, top in _ladder_ends(mesh):
        scratch: nx.DiGraph[int] = nx.DiGraph()
        _add_ladder_edges(scratch, ladder, bottom, top, speed)
        for src, dst, data in scratch.edges(data=True):
            edge = (data["distance"], data["time"], "ladder")
            if (src, dst) not in out or edge[1] < out[(src, dst)][1]:
                out[(src, dst)] = edge
    return out


def _add_ladder_edges(
    graph: nx.DiGraph[int], ladder: NavLadder, bottom: NavArea, top: NavArea, speed: Callable[[NavArea], float]
) -> None:
    approach_bottom = _dist(area_center(bottom), ladder.bottom)
    approach_top = _dist(ladder.top, area_center(top))
    distance = approach_bottom + ladder.length + approach_top
    climb = ladder.length / LADDER_SPEED
    walk = approach_bottom / speed(bottom) + approach_top / speed(top)
    _add_edge(graph, bottom.id, top.id, (distance, walk + climb, "ladder"))
    _add_edge(graph, top.id, bottom.id, (distance, walk + climb, "ladder"))


def unreachable_targets(graph: nx.DiGraph[int], sources: Iterable[int], targets: Iterable[int]) -> list[int]:
    """The target areas that no source area can reach, sorted; a source that is itself a target counts as reached."""
    target_set = set(targets)
    if not target_set:
        return []
    adj = graph.succ
    visited: set[int] = set()
    queue: list[int] = []
    for source in sources:
        if source in adj and source not in visited:
            visited.add(source)
            queue.append(source)
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                queue.append(v)
    return sorted(target_set - visited)
