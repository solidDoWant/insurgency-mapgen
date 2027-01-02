"""The checkpoint objective graph: the map's stages in order.

Stage n is the script's n-th `controlpoint` with the spawn zone name the
script's `spawnzones` block gives for n. One spawn zone name refers to every
`ins_spawnzone` with that targetname: the attacker zone is the union of those
on the attacking team, the defender zone the union of the rest. Names are
matched without regard to case, as the engine's entity lookup does.

Each objective and zone is resolved to nav areas. A zone or capture zone
covers the areas whose centre, lifted to the middle of a standing player,
lies inside its brushes. A point (a cache, a spawn point) lies on the area
under it within a vertical tolerance. A part that can't be resolved is
recorded as a problem on its stage, so one bad stage doesn't hide the rest.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from mapgen.model.bsp_entities import CheckpointEntities, CheckpointEntity, Volume
from mapgen.model.mapscript import MapScript
from mapgen.model.nav import NavArea, NavMesh
from mapgen.model.navgraph import area_height_at

Vec3 = tuple[float, float, float]

# Team numbers in the BSP and the script: server logs show Security bots as
# team 2 and Insurgent bots as team 3.
TEAMS: Final = {"security": 2, "insurgents": 3}
# Height above the nav surface at which an area's centre is tested against a
# zone's brushes: the middle of a 72-unit standing player.
BODY_HEIGHT: Final = 36.0
# A point lies on a nav area when it is at most this far above or below the
# area's surface at that spot.
VERTICAL_TOLERANCE: Final = 64.0
# A cache is a solid prop, so the nav generator leaves a hole under it. When
# no area lies under a cache, the nearest area whose edge is at most this far
# away horizontally (and within the vertical tolerance) is used instead.
CACHE_REACH: Final = 48.0

# Classes an objective or a spawn zone is made of; the rest are not graph objects.
_UNUSED_CLASSES = ("ins_blockzone", "ins_spawnzone", "obj_weapon_cache", "point_controlpoint", "trigger_capture_zone")


@dataclass(frozen=True)
class Objective:
    """What the attackers take in a stage: a cache or a capture zone."""

    control_point: str
    kind: str  # "cache" or "capture_zone"
    position: Vec3
    source: str  # "bsp" or "script": what placed the entity the position comes from
    footprint: tuple[Vec3, Vec3] | None
    entities: tuple[CheckpointEntity, ...]
    nav_areas: tuple[int, ...]


@dataclass(frozen=True)
class SpawnZone:
    """One team's spawn zone in a stage: every `ins_spawnzone` of the name on that team."""

    name: str
    team: int
    entities: tuple[CheckpointEntity, ...]
    spawn_points: tuple[Vec3, ...]
    block_zones: tuple[str, ...]
    nav_areas: tuple[int, ...]


@dataclass(frozen=True)
class Stage:
    index: int
    objective: Objective | None
    attacker_spawn: SpawnZone | None
    defender_spawn: SpawnZone | None
    problems: tuple[str, ...]


@dataclass(frozen=True)
class ObjectiveGraph:
    map_name: str
    attacking_team: int | None
    stages: tuple[Stage, ...]
    # Objective and spawn entities no stage uses.
    unused: tuple[CheckpointEntity, ...]


def build_objective_graph(entities: CheckpointEntities, script: MapScript, mesh: NavMesh) -> ObjectiveGraph:
    """Join the checkpoint entities (BSP and script merged), the map script and the nav mesh."""
    locator = AreaLocator(mesh)
    attacking = TEAMS.get(script.attacking_team.strip().lower())
    by_name: dict[str, list[CheckpointEntity]] = {}
    for ent in entities.entities:
        if ent.targetname is not None:
            by_name.setdefault(ent.targetname.lower(), []).append(ent)
    used: set[int] = set()
    stages = []
    for index, point_name in enumerate(script.control_points):
        problems: list[str] = []
        if attacking is None:
            problems.append(f"attacking team {script.attacking_team!r} is not security or insurgents")
        objective = _objective(point_name, entities, by_name=by_name, locator=locator, used=used, problems=problems)
        attacker = defender = None
        zone_name = script.spawn_zones.get(index)
        if zone_name is None:
            problems.append(f"the script names no spawn zone for stage {index}")
        else:
            zones = [e for e in by_name.get(zone_name.lower(), []) if e.classname == "ins_spawnzone"]
            used.update(id(z) for z in zones)
            if not zones:
                problems.append(f"no ins_spawnzone is named {zone_name!r}")
            elif attacking is not None:
                attacker = _spawn_zone(
                    zone_name, attacking, [z for z in zones if z.team == attacking], entities, locator
                )
                defender_team = 5 - attacking
                defender = _spawn_zone(
                    zone_name, defender_team, [z for z in zones if z.team != attacking], entities, locator
                )
                for side, zone in (("attacker", attacker), ("defender", defender)):
                    if not zone.entities:
                        problems.append(f"spawn zone {zone_name!r} has no {side} entity")
                    elif not zone.nav_areas:
                        problems.append(f"{side} spawn zone {zone_name!r} covers no nav area")
        stages.append(Stage(index, objective, attacker, defender, tuple(problems)))
    # A block zone is used when a spawn zone a stage uses names it.
    blocks = {b.lower() for s in stages for z in (s.attacker_spawn, s.defender_spawn) if z for b in z.block_zones}
    used.update(
        id(e) for e in entities.entities if e.classname == "ins_blockzone" and (e.targetname or "").lower() in blocks
    )
    unused = tuple(e for e in entities.entities if e.classname in _UNUSED_CLASSES and id(e) not in used)
    return ObjectiveGraph(entities.map_name, attacking, tuple(stages), unused)


def _objective(
    point_name: str,
    entities: CheckpointEntities,
    *,
    by_name: dict[str, list[CheckpointEntity]],
    locator: AreaLocator,
    used: set[int],
    problems: list[str],
) -> Objective | None:
    points = [e for e in by_name.get(point_name.lower(), []) if e.classname == "point_controlpoint"]
    if not points:
        problems.append(f"no point_controlpoint is named {point_name!r}")
        return None
    used.update(id(p) for p in points)
    linked = [e for e in entities.entities if _link(e, "controlpoint") == point_name.lower()]
    caches = [e for e in linked if e.classname == "obj_weapon_cache"]
    zones = [e for e in linked if e.classname == "trigger_capture_zone"]
    used.update(id(e) for e in caches + zones)
    if caches:
        first = caches[0]
        cache_areas = tuple(
            sorted({a for c in caches if (a := locator.under(c.origin, reach=CACHE_REACH)) is not None})
        )
        if not cache_areas:
            problems.append(f"cache for {point_name!r} lies on no nav area")
        return Objective(point_name, "cache", first.origin, first.source, None, tuple(caches), cache_areas)
    if zones:
        footprint = _union_bounds(z.bounds for z in zones)
        volumes = [z.volume for z in zones if z.volume is not None]
        areas = locator.inside(volumes)
        if not volumes:
            problems.append(f"capture zone for {point_name!r} has no brushes")
        elif not areas:
            problems.append(f"capture zone for {point_name!r} covers no nav area")
        point = points[0]
        return Objective(point_name, "capture_zone", point.origin, point.source, footprint, tuple(zones), areas)
    problems.append(f"control point {point_name!r} has no cache or capture zone")
    return None


def _spawn_zone(
    name: str, team: int, zones: list[CheckpointEntity], entities: CheckpointEntities, locator: AreaLocator
) -> SpawnZone:
    lowered = name.lower()
    points = tuple(
        e.origin
        for e in entities.entities
        if e.classname == "ins_spawnpoint" and e.team == team and lowered in map(str.lower, e.spawn_zones)
    )
    blocks = tuple(sorted({value for z in zones for key, value in z.links if key == "blockzone"}))
    areas = set(locator.inside([z.volume for z in zones if z.volume is not None]))
    if zones:
        areas.update(a for p in points if (a := locator.under(p)) is not None)
    return SpawnZone(name, team, tuple(zones), points if zones else (), blocks, tuple(sorted(areas)))


def _link(ent: CheckpointEntity, key: str) -> str | None:
    for name, value in ent.links:
        if name.lower() == key:
            return value.lower()
    return None


def _union_bounds(bounds: Iterable[tuple[Vec3, Vec3] | None]) -> tuple[Vec3, Vec3] | None:
    boxes = [b for b in bounds if b is not None]
    if not boxes:
        return None
    lo = tuple(min(b[0][i] for b in boxes) for i in range(3))
    hi = tuple(max(b[1][i] for b in boxes) for i in range(3))
    return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


class AreaLocator:
    """Finds nav areas under points and inside brush volumes."""

    def __init__(self, mesh: NavMesh) -> None:
        self._areas = sorted(mesh.areas, key=lambda a: a.id)
        self._ids = np.array([a.id for a in self._areas], dtype=np.int64)
        self._nw_x = np.array([a.north_west[0] for a in self._areas], dtype=np.float64)
        self._nw_y = np.array([a.north_west[1] for a in self._areas], dtype=np.float64)
        self._se_x = np.array([a.south_east[0] for a in self._areas], dtype=np.float64)
        self._se_y = np.array([a.south_east[1] for a in self._areas], dtype=np.float64)
        centres = []
        for a in self._areas:
            x = (a.north_west[0] + a.south_east[0]) / 2
            y = (a.north_west[1] + a.south_east[1]) / 2
            centres.append((x, y, area_height_at(a, x, y) + BODY_HEIGHT))
        self._centres: NDArray[np.float64] = np.array(centres, dtype=np.float64).reshape(-1, 3)

    def under(self, point: Vec3, reach: float = 0.0, tolerance: float = VERTICAL_TOLERANCE) -> int | None:
        """The area under the point within the vertical tolerance.

        Areas the point is over come first, then those within `reach` horizontally;
        among them the nearest horizontally, then in height, then the lowest id wins.
        """
        if not self._areas:
            return None
        x, y, z = point
        dx = np.maximum(np.maximum(self._nw_x - x, 0.0), x - self._se_x)
        dy = np.maximum(np.maximum(self._nw_y - y, 0.0), y - self._se_y)
        candidates = np.flatnonzero((dx <= reach) & (dy <= reach))
        if not len(candidates):
            return None
        best: tuple[float, float, int] | None = None
        for idx in candidates.tolist():
            a = self._areas[idx]
            nw, se = a.north_west, a.south_east
            gap = float(np.hypot(max(nw[0] - x, 0.0, x - se[0]), max(nw[1] - y, 0.0, y - se[1])))
            if gap > reach:
                continue
            dz = abs(z - area_height_at(a, x, y))
            if dz <= tolerance and (best is None or (gap, dz, a.id) < best):
                best = (gap, dz, a.id)
        return None if best is None else best[2]

    def inside(self, volumes: Sequence[Volume]) -> tuple[int, ...]:
        """Ids of the areas whose lifted centre lies inside any of the volumes, sorted.

        A zone inside a large area, or between two centres, holds no centre. Then the areas
        whose footprint, lifted the same way, reaches into the volumes count instead.
        """
        hit = np.zeros(len(self._areas), dtype=bool)
        for volume in volumes:
            for brush in volume.brushes:
                inside = np.all(self._centres @ brush[:, :3].T <= brush[:, 3] + 0.01, axis=1)
                hit |= inside
        if not hit.any():
            for volume in volumes:
                for brush in volume.brushes:
                    for index, a in enumerate(self._areas):
                        if _footprint_meets(a, float(self._centres[index][2]), brush):
                            hit[index] = True
        return tuple(int(i) for i in np.sort(self._ids[hit]))


def _footprint_meets(a: NavArea, height: float, brush: NDArray[np.float64]) -> bool:
    """Whether the rectangle of the area, at `height`, overlaps the convex brush."""
    (x0, y0), (x1, y1) = a.north_west[:2], a.south_east[:2]
    polygon = [
        (min(x0, x1), min(y0, y1)),
        (max(x0, x1), min(y0, y1)),
        (max(x0, x1), max(y0, y1)),
        (min(x0, x1), max(y0, y1)),
    ]
    for nx, ny, nz, d in brush:
        limit = d - nz * height + 0.01
        clipped: list[tuple[float, float]] = []
        for (px, py), (qx, qy) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
            p_in = nx * px + ny * py <= limit
            q_in = nx * qx + ny * qy <= limit
            if p_in:
                clipped.append((px, py))
            if p_in != q_in:
                dp, dq = nx * px + ny * py - limit, nx * qx + ny * qy - limit
                t = dp / (dp - dq)
                clipped.append((px + t * (qx - px), py + t * (qy - py)))
        polygon = clipped
        if not polygon:
            return False
    return True
