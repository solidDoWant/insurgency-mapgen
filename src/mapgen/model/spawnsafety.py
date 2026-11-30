"""How exposed a spawn zone is to the enemy: the shortest walk and the shortest
sightline from space the enemy can reach.

For a team's spawn zone in a stage, enemy-reachable space is the set of nav
areas the other team can reach from its own spawn zone in that stage without
entering a block zone the first team's zone names. Block zones stop the
enemy, so the areas inside them are not enemy-reachable.

The walk is the shortest path along the nav graph from the enemy's spawn
areas into any area of the zone (0 when an enemy-reachable area is itself in
the zone). The sightline is the shortest unobstructed line from the eye
position of a standing player at the centre of any enemy-reachable area to
any spawn point of the zone, ray-cast against the world's collision mesh.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Final

import networkx as nx
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import NavMesh

Vec3 = tuple[float, float, float]

# Height of a standing player's eyes above the floor.
EYE_HEIGHT: Final = 64.0
# Height of a standing player's body.
BODY_TOP: Final = 72.0
# Rays per ray-cast batch, to bound memory.
_BATCH: Final = 50_000


@dataclass(frozen=True)
class Walk:
    distance: float  # map units along the nav graph
    from_area: int | None  # the area the walk enters the zone from; None when the enemy can stand in the zone
    to_area: int  # the zone area it enters


@dataclass(frozen=True)
class Sightline:
    distance: float
    from_area: int  # the enemy-reachable area the eye position is over
    spawn_point: Vec3


@dataclass(frozen=True)
class ZoneSafety:
    enemy_reachable: tuple[int, ...]
    walk: Walk | None  # None: the enemy cannot walk into the zone
    sightline: Sightline | None  # None: no spawn point is seen from enemy-reachable space


def enemy_reachable(graph: nx.DiGraph[int], enemy_areas: Iterable[int], blocked: Collection[int]) -> set[int]:
    """Areas reachable from the enemy's spawn areas without entering a blocked area."""
    open_graph = graph.subgraph(set(graph.nodes) - set(blocked))
    reached: set[int] = set()
    for start in sorted(enemy_areas):
        if start in open_graph and start not in reached:
            reached |= nx.descendants(open_graph, start) | {start}
    return reached


def shortest_walk(
    graph: nx.DiGraph[int], enemy_areas: Iterable[int], blocked: Collection[int], zone_areas: Iterable[int]
) -> Walk | None:
    """The shortest walk into the zone from the enemy's spawn areas.

    The path stays out of blocked areas except for its last step, which may enter a
    blocked zone area: a block zone usually covers the spawn zone it protects."""
    zone = set(zone_areas)
    reachable = enemy_reachable(graph, enemy_areas, blocked)
    if reachable & zone:
        return Walk(0.0, None, min(reachable & zone))
    open_graph = graph.subgraph(reachable)
    starts = sorted(a for a in set(enemy_areas) if a in open_graph)
    if not starts:
        return None
    lengths: dict[int, float] = {}
    for start in starts:
        for node, length in nx.single_source_dijkstra_path_length(open_graph, start, weight="distance").items():
            if length < lengths.get(node, math.inf):
                lengths[node] = length
    best: tuple[float, int, int] | None = None
    for node in sorted(lengths):
        for target in sorted(graph.successors(node)):
            if target in zone:
                candidate = (lengths[node] + float(graph[node][target]["distance"]), node, target)
                if best is None or candidate < best:
                    best = candidate
    return None if best is None else Walk(best[0], best[1], best[2])


def shortest_sightline(
    mesh: CollisionMesh,
    graph: nx.DiGraph[int],
    reachable: Iterable[int],
    spawn_points: Iterable[Vec3],
) -> Sightline | None:
    """The shortest unobstructed line from an enemy-reachable area's centre to a spawn point."""
    areas = sorted(reachable)
    points = sorted(spawn_points)
    if not areas or not points:
        return None
    eyes = np.array([graph.nodes[a]["position"] for a in areas], dtype=np.float64)
    eyes[:, 2] += EYE_HEIGHT
    targets = np.array(points, dtype=np.float64)
    targets[:, 2] += EYE_HEIGHT
    best: Sightline | None = None
    step = max(1, _BATCH // len(points))
    for lo in range(0, len(areas), step):
        chunk = eyes[lo : lo + step]
        segments = np.stack(
            [
                np.repeat(chunk[:, None, :], len(points), axis=1),
                np.broadcast_to(targets[None, :, :], (len(chunk), len(points), 3)),
            ],
            axis=2,
        ).reshape(-1, 2, 3)
        seen = mesh.visible_many(segments).reshape(len(chunk), len(points))
        lengths = np.linalg.norm(chunk[:, None, :] - targets[None, :, :], axis=2)
        for i, j in zip(*np.nonzero(seen), strict=True):
            length = float(lengths[i, j])
            if best is None or (length, areas[lo + i], points[j]) < (best.distance, best.from_area, best.spawn_point):
                best = Sightline(length, areas[lo + i], points[j])
    return best


def measure_zone(
    mesh: CollisionMesh,
    graph: nx.DiGraph[int],
    *,
    enemy_areas: Iterable[int],
    zone_areas: Iterable[int],
    spawn_points: Iterable[Vec3],
    blocked: Collection[int],
) -> ZoneSafety:
    """Both exposure figures for one spawn zone against the enemy's spawn areas."""
    enemy = sorted(enemy_areas)
    reachable = enemy_reachable(graph, enemy, blocked)
    return ZoneSafety(
        tuple(sorted(reachable)),
        shortest_walk(graph, enemy, blocked, zone_areas),
        shortest_sightline(mesh, graph, reachable, spawn_points),
    )


def areas_touching(mesh: NavMesh, boxes: Iterable[tuple[Vec3, Vec3]]) -> tuple[int, ...]:
    """Ids of the nav areas that a box overlaps, sorted.

    An area counts when its rectangle overlaps the box in x and y and the box
    meets the volume a standing player fills above the area (`BODY_TOP` units).
    A block zone can be a thin slab across a doorway that holds no area centre,
    so containment of the centre would miss it. Boxes are the zones' bounds."""
    hits: set[int] = set()
    for lo, hi in boxes:
        for area in mesh.areas:
            nw, se = area.north_west, area.south_east
            if nw[0] >= hi[0] or se[0] <= lo[0] or nw[1] >= hi[1] or se[1] <= lo[1]:
                continue
            floor = min(nw[2], se[2], area.north_east_z, area.south_west_z)
            top = max(nw[2], se[2], area.north_east_z, area.south_west_z) + BODY_TOP
            if hi[2] >= floor and lo[2] <= top:
                hits.add(area.id)
    return tuple(sorted(hits))
