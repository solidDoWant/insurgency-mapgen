"""Where a player stands when it spawns.

The game keeps the spawn points of a team's active zone and gives each player one of them at random: of the points that
are switched on and in which the player's box fits now, so never one where another player stands
(`CSpawnSystem_Default::GetNextSpawnPoint` and `CINSRules::IsSpawnPointValid` in the server library, static read). Only
when every point is taken does it take any of them.

A player looks the way its point faces (`mapgen.sim.spawnpoints`), where the map's points are known with their yaw.

A zone of a training region or of a map cut for a test has no points, or fewer than there are players. Without points
the players stand at the middle of an area each. Whoever finds no place gets one inside an area (`zone_places`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final, NamedTuple

import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.map import SimArea, SimMap, SimZone, Vec3
from mapgen.sim.spawnpoints import yaws_of

# A player's box is this wide. Two players whose places are this far apart don't overlap.
PLAYER_WIDTH: Final = 32.0
PLAYER_HEIGHT: Final = 72.0
# Places that are spread inside an area lie this far apart, and half of it from the area's edge.
SPREAD: Final = PLAYER_WIDTH + 1.0


class Place(NamedTuple):
    area: int
    point: Vec3
    # The way it faces (degrees); NaN: not known.
    yaw: float = math.nan


def areas_of(areas: Sequence[SimArea], points: Sequence[Vec3]) -> list[int]:
    """The id of the area under each spawn point, or of the nearest one."""
    at = np.asarray(points, np.float64).reshape(-1, 3)
    ids = np.array([a.id for a in areas])
    centers = np.array([a.center for a in areas], np.float64)
    corners = np.array([a.corners for a in areas], np.float64)[:, :, :2]
    low, high = corners.min(axis=1), corners.max(axis=1)
    found = []
    for p in at:
        beside = ~((low <= p[:2]) & (p[:2] <= high)).all(axis=1)
        distance = np.linalg.norm(centers - p, axis=1)
        found.append(int(ids[np.lexsort((ids, distance, np.abs(centers[:, 2] - p[2]), beside))[0]]))
    return found


def _spread(area: SimArea) -> list[Place]:
    """The places inside an area besides its middle, the nearest to the middle first."""
    xs, ys = [c[0] for c in area.corners], [c[1] for c in area.corners]
    x, y, z = area.center
    across, along = (int((max(v) - min(v) - PLAYER_WIDTH) / 2 // SPREAD) for v in (xs, ys))
    steps = [(i, j) for i in range(-across, across + 1) for j in range(-along, along + 1) if (i, j) != (0, 0)]
    steps.sort(key=lambda s: (s[0] ** 2 + s[1] ** 2, s))
    return [Place(area.id, (x + i * SPREAD, y + j * SPREAD, z)) for i, j in steps]


def at_points(sim: SimMap, points: Sequence[Vec3], yaws: Sequence[float] | None = None) -> list[Place]:
    faced = [math.nan] * len(points) if yaws is None else yaws
    return [Place(*place) for place in zip(areas_of(sim.areas, points), points, faced, strict=True)]


def zone_places(sim: SimMap, zone: SimZone | None, players: int) -> tuple[Place, ...]:
    """The places at which a team of `players` spawns in `zone`: its spawn points, or the middle of each area when it
    has none. With fewer of them than players, more places inside the areas follow. None without a zone."""
    if zone is None:
        return ()
    by_id = {a.id: a for a in sim.areas}
    areas = [by_id[i] for i in zone.nav_areas]
    points = zone.spawn_points
    places = at_points(sim, points, yaws_of(zone)) if points else [Place(a.id, a.center) for a in areas]
    if len(places) >= players:
        return tuple(places)
    more = [_spread(a) for a in areas]
    # One more in each area in turn, so that the players spread over the zone first.
    for k in range(max(map(len, more), default=0)):
        for place in (m[k] for m in more if k < len(m)):
            if len(places) < players and all(math.dist(place.point[:2], p.point[:2]) >= PLAYER_WIDTH for p in places):
                places.append(place)
    return tuple(places)


def spawning(sim: SimMap, zone: SimZone, team: int, players: int) -> list[AgentSpec]:
    """The `players` of a team that start at the places of `zone`. The batch gives no two of them the same one."""
    places = zone_places(sim, zone, players)
    spots, yaws = tuple(p.point for p in places), tuple(p.yaw for p in places)
    return [AgentSpec(team, tuple((p.area,) for p in places), spots=spots, yaws=yaws)] * players


__all__ = ["PLAYER_HEIGHT", "PLAYER_WIDTH", "Place", "areas_of", "at_points", "spawning", "zone_places"]
