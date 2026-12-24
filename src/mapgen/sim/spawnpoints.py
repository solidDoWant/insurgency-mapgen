"""The spawn points that a zone gives its team, and the way each one faces.

In the game a spawn zone that goes on switches on every spawn point of its team that lies in it, and one that goes off
switches them off again (`CINSSpawnZone::Enable` and `Disable` in the server library, static read). After a capture the
old zone goes off before the new one goes on (`CINSRules::AdvanceSpawns`). So a point where the zones of two stages
overlap serves in both. A player that spawns, bot or human, looks along the point's yaw (`CINSPlayer::SetEntityPosition`
gives the angles of the point to the body and to the eyes).

The attackers take their points in the order of their team's list (`mapgen.sim.spawnplaces.TurnList`). A point joins
that list as the map's entities come to life (`CTeamSpawnPoint::Activate`, `CTeam::AddSpawnpoint`), so the list has the
order of the entities in the map.

A map file gives each point to one zone only and holds no angles. So the points are read from the map's entities into a
file of their own beside the export (`SUFFIX`, written by scripts/sim/export-spawns.py), bound to the map by the digest
of its BSP. It needs no mesh and no nav, and stays right when the export is built again. The same file has the block
zones that each spawn zone switches on (`mapgen.sim.jaxrestricted`). A file that lacks a part, written before the export
knew it, is refused: played without the part, a rule would do nothing on that map and nobody would see it.
"""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import numpy as np

from mapgen.sim.map import SimArea, SimMap, SimZone, Vec3, source_stamp_path

if TYPE_CHECKING:
    from mapgen.model.bsp_entities import CheckpointEntity

logger = logging.getLogger(__name__)

SUFFIX: Final = ".simspawns.json"
_VERSION: Final = 1

# The points of each zone, by its name in lower case and its team: x, y, z, the yaw in degrees and the point's place in
# the list of all of its team's points.
ZonePoints = Mapping[tuple[str, int], tuple[tuple[float, ...], ...]]
# Units from the ground to the middle of a standing player's body.
_BODY_MIDDLE: Final = 36.0


class BlockVolume(NamedTuple):
    """A block zone of the map: its name in lower case, its team, and its convex brushes, each with a row
    (nx, ny, nz, d) for every side; a point is inside where n . p <= d for all of them."""

    name: str
    team: int
    brushes: tuple[tuple[tuple[float, ...], ...], ...]


# The block zones of each spawn zone, by the zone's name in lower case and its team.
ZoneBlocks = Mapping[tuple[str, int], tuple[BlockVolume, ...]]


class ZoneBlock(NamedTuple):
    """A block zone with the nav areas in it."""

    name: str
    team: int
    areas: tuple[int, ...]


class HurtVolume(NamedTuple):
    """A trigger that hurts: its damage a second and its brushes, rows (nx, ny, nz, d) with n . p <= d inside."""

    damage: float
    brushes: tuple[tuple[tuple[float, ...], ...], ...]


class SpawnPointError(ValueError):
    """The file of a map's spawn points is missing, of another map, or lacks a part."""


@dataclass(frozen=True)
class FacingZone(SimZone):
    """A spawn zone whose points are known with the yaw (degrees) that each one faces. `turns` is the place of each
    point in the list of its team's `listed` points; empty and 0 where the file does not have it. `blocks`: the block
    zones that go on with it."""

    spawn_yaws: tuple[float, ...] = ()
    turns: tuple[int, ...] = ()
    listed: int = 0
    blocks: tuple[ZoneBlock, ...] = ()


def yaws_of(zone: SimZone) -> tuple[float, ...]:
    """The yaw of each spawn point of `zone`; NaN where it is not known."""
    return zone.spawn_yaws if isinstance(zone, FacingZone) else (float("nan"),) * len(zone.spawn_points)


def zone_points(entities: tuple[CheckpointEntity, ...], yaws: Mapping[Vec3, float]) -> ZonePoints:
    """The points of each zone of `entities`: all of its team that lie in a volume of that name. `yaws` has the yaw of
    each point by its origin."""
    points = [e for e in entities if e.classname == "ins_spawnpoint" and e.team is not None]
    lists = {team: [p.origin for p in points if p.team == team] for team in {p.team for p in points}}
    found: dict[tuple[str, int], set[Vec3]] = {}
    for zone in entities:
        if zone.classname != "ins_spawnzone" or zone.team is None or zone.volume is None or not zone.targetname:
            continue
        inside = {p.origin for p in points if p.team == zone.team and zone.volume.contains(p.origin)}
        found.setdefault((zone.targetname.lower(), zone.team), set()).update(inside)
    return {
        key: tuple((*at, yaws[at], lists[key[1]].index(at)) for at in sorted(places))
        for key, places in sorted(found.items())
    }


def zone_blocks(entities: tuple[CheckpointEntity, ...]) -> ZoneBlocks:
    """The block zones that each spawn zone of `entities` names."""
    blocks = [
        BlockVolume(e.targetname.lower(), e.team or 0, tuple(tuple(map(tuple, b.tolist())) for b in e.volume.brushes))
        for e in entities
        if e.classname == "ins_blockzone" and e.targetname and e.volume is not None
    ]
    found: dict[tuple[str, int], tuple[BlockVolume, ...]] = {}
    for zone in entities:
        if zone.classname != "ins_spawnzone" or zone.team is None or not zone.targetname:
            continue
        named = {value.lower() for key, value in zone.links if key == "blockzone"}
        key = (zone.targetname.lower(), zone.team)
        own = [b for b in blocks if b.name in named and b not in found.get(key, ())]
        if own:
            found[key] = (*found.get(key, ()), *own)
    return dict(sorted(found.items()))


def blocks_of_bsp(path: Path) -> ZoneBlocks:
    """The block zones of the compiled map at `path`."""
    from mapgen.model.bsp_entities import read_bsp_entities  # noqa: PLC0415 - only the export reads the BSP

    return zone_blocks(read_bsp_entities(path).entities)


# The spawn flag of a trigger that acts on players, the game's own bots among them.
_TRIGGER_CLIENTS: Final = 1


def hurts_of_bsp(path: Path) -> tuple[HurtVolume, ...]:
    """The triggers of the compiled map at `path` that hurt players from the start of a round (`trigger_hurt`), sorted
    by place."""
    # Only the export reads the BSP. The reader is here because `bsp_entities` is part of the maps' stamp.
    from mapgen.model import bsp_entities as entities  # noqa: PLC0415
    from mapgen.model.bsp_file import open_bsp  # noqa: PLC0415

    try:
        bsp = open_bsp(path)
        bsp.read()
    except Exception as err:  # srctools raises many types on corrupt files
        raise entities.BspEntityError(f"bsp {path.stem!r}: cannot read {path.name}: {err}") from err
    wanted = [e for e in bsp.ents.entities if e["classname"] == "trigger_hurt"]
    found = []
    # Parsing the brush models rewrites the entities' `model` keys.
    bmodels = bsp.bmodels
    for ent in wanted:
        if not int(ent.get("spawnflags") or 0) & _TRIGGER_CLIENTS or int(ent.get("StartDisabled") or 0):
            continue
        if any(float(a) for a in ent.get("angles", "0 0 0").split()):
            raise entities.BspEntityError(f"bsp {path.stem!r}: a trigger_hurt is turned, which is not read")
        bmodel = bmodels.get(ent)
        origin = entities._vector(ent.get("origin", "0 0 0"), path.stem, "trigger_hurt")
        volume = None if bmodel is None else entities._world_volume(bmodel, origin)
        if volume is None:
            raise entities.BspEntityError(f"bsp {path.stem!r}: a trigger_hurt has no volume")
        brushes = tuple(tuple(map(tuple, b.tolist())) for b in volume.brushes)
        found.append((origin, float(ent.get("damage", "0")), brushes))
    return tuple(HurtVolume(damage, brushes) for _, damage, brushes in sorted(found, key=lambda f: f[:2]))


@dataclass(frozen=True, eq=False)
class HurtSimMap(SimMap):
    """A `SimMap` with the triggers that hurt (`mapgen.sim.hurt`), from the file beside an export. They stand here and
    not in `SimMap`, whose file is part of the maps' stamp."""

    hurts: tuple[HurtVolume, ...] = ()


def with_hurts(sim: SimMap, hurts: tuple[HurtVolume, ...]) -> SimMap:
    """`sim` with the triggers `hurts`."""
    held = {f.name: getattr(sim, f.name) for f in fields(SimMap) if f.init}
    return HurtSimMap(**held, hurts=hurts)


def hurts_of(sim: SimMap) -> tuple[HurtVolume, ...]:
    """The triggers of `sim` that hurt."""
    return sim.hurts if isinstance(sim, HurtSimMap) else ()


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


def write_points(
    points: ZonePoints,
    bsp_sha256: str,
    out: Path,
    blocks: ZoneBlocks | None = None,
    hurts: Sequence[HurtVolume] = (),
) -> None:
    # The parts stand apart, so a reader that does not know one still reads the others.
    rows = [
        {
            "zone": name,
            "team": team,
            "points": [list(p[:4]) for p in at],
            "turns": [int(p[4]) for p in at if len(p) > 4],
        }
        for (name, team), at in points.items()
    ]
    held = [
        {"zone": name, "team": team, "blocks": [b._asdict() for b in found]}
        for (name, team), found in (blocks or {}).items()
    ]
    doc = {
        "version": _VERSION,
        "bsp_sha256": bsp_sha256,
        "zones": rows,
        "blocks": held,
        "hurts": [h._asdict() for h in hurts],
    }
    out.write_text(json.dumps(doc) + "\n")


def _read(path: Path) -> dict[str, Any]:
    """The document in the file `path`, refused when it lacks a part that the export writes."""
    doc: dict[str, Any] = json.loads(path.read_text())
    if "blocks" not in doc or "hurts" not in doc or any("turns" not in z for z in doc["zones"]):
        raise SpawnPointError(
            f"{path}: written before the export knew the block zones, the order of the points and "
            "the triggers that hurt, so the map would "
            "play without them; write it again with scripts/sim/export-spawns.py (it needs the BSP only)"
        )
    return doc


def read_points(path: Path, bsp_sha256: str) -> ZonePoints:
    """What the file `path` holds, refused when it is of another map than the one with this digest."""
    doc = _read(path)
    if doc.get("version") != _VERSION or doc.get("bsp_sha256") != bsp_sha256:
        raise SpawnPointError(f"{path}: made for another map; build it with scripts/sim/export-spawns.py")
    return {
        (z["zone"], z["team"]): tuple((*p, turn) for p, turn in zip(z["points"], z["turns"], strict=True))
        for z in doc["zones"]
    }


def read_blocks(path: Path) -> ZoneBlocks:
    """The block zones that the file `path` holds."""
    return {
        (z["zone"], z["team"]): tuple(
            BlockVolume(b["name"], b["team"], tuple(tuple(map(tuple, brush)) for brush in b["brushes"]))
            for b in z["blocks"]
        )
        for z in _read(path)["blocks"]
    }


def read_hurts(path: Path) -> tuple[HurtVolume, ...]:
    """The triggers that hurt that the file `path` holds."""
    return tuple(
        HurtVolume(h["damage"], tuple(tuple(map(tuple, brush)) for brush in h["brushes"])) for h in _read(path)["hurts"]
    )


def _areas_in(volume: BlockVolume, areas: tuple[SimArea, ...]) -> tuple[int, ...]:
    """The areas over whose centre the middle of a standing body is in the volume."""
    at = np.array([a.center for a in areas]).reshape(-1, 3) + np.array([0.0, 0.0, _BODY_MIDDLE])
    inside = np.zeros(len(areas), bool)
    for sides in volume.brushes:
        rows = np.array(sides)
        inside |= (at @ rows[:, :3].T <= rows[:, 3]).all(axis=1)
    return tuple(a.id for a, there in zip(areas, inside, strict=True) if there)


def with_points(
    sim: SimMap, points: ZonePoints, blocks: ZoneBlocks | None = None, hurts: tuple[HurtVolume, ...] = ()
) -> SimMap:
    """`sim` with these points in the zones of its stages, the block zones of `blocks` and the triggers of `hurts`. A
    zone that is not in `points` keeps its own."""
    found = {
        key: tuple(ZoneBlock(b.name, b.team, _areas_in(b, sim.areas)) for b in volumes)
        for key, volumes in (blocks or {}).items()
    }
    listed: dict[int, int] = {}
    for (_, team), at in points.items():
        for p in at:
            if len(p) > 4:
                listed[team] = max(listed.get(team, 0), int(p[4]) + 1)

    def full(zone: SimZone | None) -> SimZone | None:
        at = None if zone is None else points.get((zone.name.lower(), zone.team))
        if zone is None or at is None:
            return zone
        places = tuple((p[0], p[1], p[2]) for p in at)
        turns = tuple(int(p[4]) for p in at if len(p) > 4)
        return FacingZone(
            zone.name,
            zone.team,
            places,
            zone.nav_areas,
            spawn_yaws=tuple(p[3] for p in at),
            turns=turns,
            listed=listed.get(zone.team, 0) if turns else 0,
            blocks=found.get((zone.name.lower(), zone.team), ()),
        )

    stages = (
        replace(s, attacker_spawn=full(s.attacker_spawn), defender_spawn=full(s.defender_spawn)) for s in sim.stages
    )
    return with_hurts(replace(sim, stages=tuple(stages)), hurts)


def with_exported_points(sim: SimMap, folder: Path, name: str, *, allow_missing: bool = False) -> SimMap:
    """`with_points` of the map `name` of an export, from the file beside it. An export without that file is refused;
    with `allow_missing` the map keeps the points of its map file, and a line in the log says so."""
    path = folder / f"{name}{SUFFIX}"
    if not path.is_file():
        lost = "stages can lack spawn points, no point has a direction and no spawn area is closed"
        if not allow_missing:
            raise SpawnPointError(f"{path}: missing, so {lost}; write it with scripts/sim/export-spawns.py")
        _warn_missing(path, lost)
        return sim
    stamp = json.loads(source_stamp_path(folder / f"{name}.simmap.json").read_text(encoding="utf-8"))
    return with_points(sim, read_points(path, stamp["bsp_sha256"]), read_blocks(path), read_hurts(path))


@functools.cache
def _warn_missing(path: Path, lost: str) -> None:
    logger.warning("%s: missing, so %s; scripts/sim/export-spawns.py writes it", path, lost)


__all__ = [
    "SUFFIX",
    "BlockVolume",
    "FacingZone",
    "HurtSimMap",
    "HurtVolume",
    "SpawnPointError",
    "ZoneBlock",
    "ZoneBlocks",
    "ZonePoints",
    "blocks_of_bsp",
    "hurts_of",
    "hurts_of_bsp",
    "points_of_bsp",
    "read_blocks",
    "read_hurts",
    "read_points",
    "with_exported_points",
    "with_hurts",
    "with_points",
    "write_points",
    "yaws_of",
    "zone_blocks",
    "zone_points",
]
