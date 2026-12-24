"""Where a player stands when it spawns.

The game keeps the spawn points of a team's active zone and gives each player of the bot team one of them at random: of
the points that are switched on and in which the player's box fits now, so never one where another player stands
(`CSpawnSystem_Default::GetNextSpawnPoint` and `CINSRules::IsSpawnPointValid` in the server library, static read). The
other team takes its points in turn (`CTeam::SpawnPlayer`, `TurnList`). Only when every point is taken does a player of
either team take any of them.

In a counterattack the defenders come from other spawns than before (`counterattack_spawn`).

A player looks the way its point faces (`mapgen.sim.spawnpoints`), where the map's points are known with their yaw.

A zone of a training region or of a map cut for a test has no points, or fewer than there are players. Without points
the players stand at the middle of an area each. Whoever finds no place gets one inside an area (`zone_places`).
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple

import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.map import SimArea, SimMap, SimStage, SimZone, Vec3
from mapgen.sim.spawnpoints import FacingZone, yaws_of

# A player's box is this wide. Two players whose places are this far apart don't overlap.
PLAYER_WIDTH: Final = 32.0
PLAYER_HEIGHT: Final = 72.0
# Places that are spread inside an area lie this far apart, and half of it from the area's edge.
SPREAD: Final = PLAYER_WIDTH + 1.0
# The next point of the attackers is at most this many places after the last one in their team's list.
TURN_STEPS: Final = 3
# From this number (0 is the first) the last objective's counterattack brings the defenders from two stages before it.
LAST_REGRESSES: Final = 3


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


# The area under each point that was asked for, for as long as the map is in use: the same few hundred spawn points are
# asked for by every environment on it, and each answer looks at all of its areas.
_UNDER: weakref.WeakKeyDictionary[SimMap, dict[Vec3, int]] = weakref.WeakKeyDictionary()


def at_points(sim: SimMap, points: Sequence[Vec3], yaws: Sequence[float] | None = None) -> list[Place]:
    faced = [math.nan] * len(points) if yaws is None else yaws
    under = _UNDER.setdefault(sim, {})
    if new := [p for p in dict.fromkeys(points) if p not in under]:
        under |= zip(new, areas_of(sim.areas, new), strict=True)
    return [Place(under[p], p, yaw) for p, yaw in zip(points, faced, strict=True)]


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


def counterattack_spawn(stages: Sequence[SimStage], index: int) -> SimZone | None:
    """The zone where the defenders come back in the counterattack for the objective of stage `index`.

    Their spawns move on to the next stage when the counterattack starts, while the attackers' do so at its end
    (`CINSRules_Checkpoint::CounterWaveStarted` and `CounterWaveFinished` call `CINSRules::AdvanceSpawns`, static
    read). At the last objective they go back to the spawns two stages before it, to the first stage's when fewer than
    three stages came before (`CINSRules::RegressSpawns`). A stage without a zone for them leaves the one before it on.
    """
    if index < len(stages) - 1:
        order = [index + 1, index]
    else:
        order = [*range(index - 2 if index >= LAST_REGRESSES else 0, -1, -1), index]
    return next((zone for k in order if (zone := stages[k].defender_spawn) is not None), None)


@dataclass(frozen=True)
class TurnList:
    """The spawn points of the attacking team in the order in which its players take them (`CTeam::SpawnPlayer`): from
    the last point taken, 1 to `TURN_STEPS` places further in the list of all points of the team, then on by one to the
    first that is switched on and free. After the end of the list comes its start.

    `turns`: for each stage, the place in that list of each of its `zone_places`. `listed`: how long the list is. Where
    the map's file does not have the places, the points follow each other in the order of the stages."""

    turns: tuple[tuple[int, ...], ...]
    listed: int

    @classmethod
    def of(cls, sim: SimMap, players: int) -> TurnList:
        zones = [stage.attacker_spawn for stage in sim.stages]
        known = [z for z in zones if isinstance(z, FacingZone) and z.turns]
        read = bool(known) and all(z is None or not z.spawn_points or z in known for z in zones)
        listed = max((z.listed for z in known), default=0) if read else 0
        seen: dict[Vec3, int] = {}
        rows = []
        for zone in zones:
            own = zone.turns if read and isinstance(zone, FacingZone) else ()
            row = list(own)
            for place in zone_places(sim, zone, players)[len(own) :]:
                row.append(seen.setdefault(place.point, listed + len(seen)))
            rows.append(tuple(row))
        return cls(tuple(rows), listed + len(seen))

    def starts(self, players: int, rng: np.random.Generator) -> tuple[list[int], int]:
        """The place of `zone_places` at which each player of the team starts a round, and the last point taken. The
        point that the round before left off at is not known: it is one of a random stage."""
        before = [row for row in self.turns if row]
        last = int(rng.choice(before[rng.integers(len(before))]))
        row = self.turns[0]
        free, taken = set(range(len(row))), []
        for _ in range(players):
            if not free:
                taken.append(int(rng.integers(len(row))))
                continue
            wanted = last + int(rng.integers(1, TURN_STEPS + 1))
            chosen = min(free, key=lambda j: (row[j] - wanted) % self.listed)
            last = row[chosen]
            free.discard(chosen)
            taken.append(chosen)
        return taken, last


def spawning(sim: SimMap, zone: SimZone, team: int, players: int) -> list[AgentSpec]:
    """The `players` of a team that start at the places of `zone`. The batch gives no two of them the same one."""
    places = zone_places(sim, zone, players)
    spots, yaws = tuple(p.point for p in places), tuple(p.yaw for p in places)
    in_turn = bool(sim.stages) and team == sim.attacking_team and zone == sim.stages[0].attacker_spawn
    return [AgentSpec(team, tuple((p.area,) for p in places), spots=spots, yaws=yaws, in_turn=in_turn)] * players


__all__ = [
    "PLAYER_HEIGHT",
    "PLAYER_WIDTH",
    "TURN_STEPS",
    "Place",
    "TurnList",
    "areas_of",
    "at_points",
    "counterattack_spawn",
    "spawning",
    "zone_places",
]
