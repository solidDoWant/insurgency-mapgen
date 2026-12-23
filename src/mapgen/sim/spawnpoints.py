"""The spawn points that a zone gives its team, and the way each one faces.

In the game a spawn zone that goes on switches on every spawn point of its team that lies in it, and one that goes off
switches them off again (`CINSSpawnZone::Enable` and `Disable` in the server library, static read). After a capture the
old zone goes off before the new one goes on (`CINSRules::AdvanceSpawns`). So a point where the zones of two stages
overlap serves in both. A player that spawns, bot or human, looks along the point's yaw (`CINSPlayer::SetEntityPosition`
gives the angles of the point to the body and to the eyes).

A map file gives each point to one zone only and holds no angles. So the points are read from the map's entities into a
file of their own beside the export (`SUFFIX`, written by scripts/sim/export-spawns.py), bound to the map by the digest
of its BSP. It needs no mesh and no nav, and stays right when the export is built again.
"""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mapgen.sim.map import SimMap, SimZone, Vec3, source_stamp_path

if TYPE_CHECKING:
    from mapgen.model.bsp_entities import CheckpointEntity

logger = logging.getLogger(__name__)

SUFFIX: Final = ".simspawns.json"
_VERSION: Final = 1

# The points of each zone, by its name in lower case and its team: x, y, z and the yaw in degrees.
ZonePoints = Mapping[tuple[str, int], tuple[tuple[float, float, float, float], ...]]


class SpawnPointError(ValueError):
    """The file of a map's spawn points is of another map."""


@dataclass(frozen=True)
class FacingZone(SimZone):
    """A spawn zone whose points are known with the yaw (degrees) that each one faces."""

    spawn_yaws: tuple[float, ...] = ()


def yaws_of(zone: SimZone) -> tuple[float, ...]:
    """The yaw of each spawn point of `zone`; NaN where it is not known."""
    return zone.spawn_yaws if isinstance(zone, FacingZone) else (float("nan"),) * len(zone.spawn_points)


def zone_points(entities: tuple[CheckpointEntity, ...], yaws: Mapping[Vec3, float]) -> ZonePoints:
    """The points of each zone of `entities`: all of its team that lie in a volume of that name. `yaws` has the yaw of
    each point by its origin."""
    points = [e for e in entities if e.classname == "ins_spawnpoint" and e.team is not None]
    found: dict[tuple[str, int], set[Vec3]] = {}
    for zone in entities:
        if zone.classname != "ins_spawnzone" or zone.team is None or zone.volume is None or not zone.targetname:
            continue
        inside = {p.origin for p in points if p.team == zone.team and zone.volume.contains(p.origin)}
        found.setdefault((zone.targetname.lower(), zone.team), set()).update(inside)
    return {key: tuple((*at, yaws[at]) for at in sorted(places)) for key, places in sorted(found.items())}


def points_of_bsp(path: Path) -> ZonePoints:
    """The points of each zone of the compiled map at `path`."""
    from mapgen.model.bsp_entities import read_bsp_entities  # noqa: PLC0415 - only the export reads the BSP
    from mapgen.model.bsp_file import open_bsp  # noqa: PLC0415

    yaws = {}
    for entity in open_bsp(path).ents.entities:
        if entity["classname"] == "ins_spawnpoint":
            x, y, z = map(float, entity["origin"].split())
            yaws[x, y, z] = float(entity.get("angles", "0 0 0").split()[1]) % 360.0
    return zone_points(read_bsp_entities(path).entities, yaws)


def write_points(points: ZonePoints, bsp_sha256: str, out: Path) -> None:
    rows = [{"zone": name, "team": team, "points": [list(p) for p in at]} for (name, team), at in points.items()]
    out.write_text(json.dumps({"version": _VERSION, "bsp_sha256": bsp_sha256, "zones": rows}) + "\n")


def read_points(path: Path, bsp_sha256: str) -> ZonePoints:
    """What the file `path` holds, refused when it is of another map than the one with this digest."""
    doc = json.loads(path.read_text())
    if doc.get("version") != _VERSION or doc.get("bsp_sha256") != bsp_sha256:
        raise SpawnPointError(f"{path}: made for another map; build it with scripts/sim/export-spawns.py")
    return {(z["zone"], z["team"]): tuple((x, y, up, yaw) for x, y, up, yaw in z["points"]) for z in doc["zones"]}


def with_points(sim: SimMap, points: ZonePoints) -> SimMap:
    """`sim` with these points in the zones of its stages. A zone that is not in `points` keeps its own."""

    def full(zone: SimZone | None) -> SimZone | None:
        at = None if zone is None else points.get((zone.name.lower(), zone.team))
        if zone is None or at is None:
            return zone
        places = tuple((x, y, z) for x, y, z, _ in at)
        return FacingZone(zone.name, zone.team, places, zone.nav_areas, spawn_yaws=tuple(p[3] for p in at))

    stages = (
        replace(s, attacker_spawn=full(s.attacker_spawn), defender_spawn=full(s.defender_spawn)) for s in sim.stages
    )
    return replace(sim, stages=tuple(stages))


def with_exported_points(sim: SimMap, folder: Path, name: str) -> SimMap:
    """`with_points` of the map `name` of an export, from the file beside it. A map without that file keeps the points
    of its map file, and a line in the log says so."""
    path = folder / f"{name}{SUFFIX}"
    if not path.is_file():
        _warn_missing(path)
        return sim
    stamp = json.loads(source_stamp_path(folder / f"{name}.simmap.json").read_text(encoding="utf-8"))
    return with_points(sim, read_points(path, stamp["bsp_sha256"]))


@functools.cache
def _warn_missing(path: Path) -> None:
    logger.warning(
        "%s: missing, so stages can lack spawn points and no point has a direction; scripts/sim/export-spawns.py "
        "writes it",
        path,
    )


__all__ = [
    "SUFFIX",
    "FacingZone",
    "SpawnPointError",
    "ZonePoints",
    "points_of_bsp",
    "read_points",
    "with_exported_points",
    "with_points",
    "write_points",
    "yaws_of",
    "zone_points",
]
