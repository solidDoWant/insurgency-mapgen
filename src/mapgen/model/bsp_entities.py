"""Checkpoint entities of a compiled map: from the BSP, and from the map script.

BSP parsing is srctools'. This module picks the entities a checkpoint map is
made of, puts brush entities into world coordinates and matches spawn points
to spawn zones the way the game does: by team and by containment.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from srctools.bsp import BSP, BModel

from mapgen.model.bsp_file import open_bsp
from mapgen.model.mapscript import MapScript, ScriptEntity

Vec3 = tuple[float, float, float]

CHECKPOINT_CLASSES = (
    "ins_spawnzone",
    "ins_spawnpoint",
    "point_controlpoint",
    "trigger_capture_zone",
    "obj_weapon_cache",
    "ins_blockzone",
    "ins_viewpoint",
)

# A point on a brush face counts as inside.
_TOLERANCE = 0.01


class BspEntityError(ValueError):
    """The BSP cannot be read or has an entity that cannot be understood."""


@dataclass(frozen=True)
class Volume:
    """A union of convex brushes in world coordinates.

    Each brush is an array of rows `(nx, ny, nz, d)`; a point is inside the
    brush when `n . p <= d` holds for every row.
    """

    brushes: tuple[NDArray[np.float64], ...]

    def contains(self, point: Vec3) -> bool:
        p = np.asarray(point, dtype=np.float64)
        return any(bool(np.all(b[:, :3] @ p <= b[:, 3] + _TOLERANCE)) for b in self.brushes)


@dataclass(frozen=True)
class CheckpointEntity:
    """One checkpoint entity. Bounds are world-space `(mins, maxes)` for brush entities."""

    classname: str
    targetname: str | None
    team: int | None
    enabled: bool
    origin: Vec3
    bounds: tuple[Vec3, Vec3] | None
    source: Literal["bsp", "script"] = "bsp"
    # Targetnames of the spawn zones of its team that hold a spawn point, sorted; none for orphans and other classes.
    spawn_zones: tuple[str, ...] = ()
    # A spawn point that no zone of its team contains.
    orphaned: bool = False
    # Remaining keys that link entities (control point, block zone), sorted.
    links: tuple[tuple[str, str], ...] = ()
    volume: Volume | None = None


@dataclass(frozen=True)
class CheckpointEntities:
    map_name: str
    entities: tuple[CheckpointEntity, ...]

    def of_class(self, classname: str) -> tuple[CheckpointEntity, ...]:
        return tuple(e for e in self.entities if e.classname == classname)


_LINK_KEYS = ("controlpoint", "blockzone")


_BSP_ENTITIES_LOCK = threading.Lock()
_BSP_ENTITIES_MAX = 4
_BSP_ENTITIES_CACHE: OrderedDict[tuple[str, int, int, str], CheckpointEntities] = OrderedDict()


def read_bsp_entities(path: Path, map_name: str | None = None, *, bsp: BSP | None = None) -> CheckpointEntities:
    """Read the checkpoint entities of the BSP at `path`; raises BspEntityError."""
    name = map_name or path.stem
    cache_key: tuple[str, int, int, str] | None = None
    try:
        st = path.stat()
        cache_key = (str(path.resolve()), st.st_mtime_ns, st.st_size, name)
    except OSError:
        cache_key = None
    if cache_key is not None:
        with _BSP_ENTITIES_LOCK:
            cached = _BSP_ENTITIES_CACHE.get(cache_key)
            if cached is not None:
                _BSP_ENTITIES_CACHE.move_to_end(cache_key)
                return cached
    try:
        if bsp is None:
            bsp = open_bsp(path)
    except Exception as err:  # srctools raises many types on corrupt files
        raise BspEntityError(f"bsp {name!r}: cannot read {path.name}: {err}") from err
    found: list[CheckpointEntity] = []
    wanted = [e for e in bsp.ents.entities if e["classname"] in CHECKPOINT_CLASSES]
    # Parsing `bsp.bmodels` pops `model` from brush entities in srctools; read `model` first so an entity whose
    # `*<n>` model is missing from `bmodels` still raises, and fall back to `bmodels.get(ent)` when `bmodels` was
    # already parsed on a cached BSP.
    models = [e.get("model", "") for e in wanted]
    bmodels = bsp.bmodels
    for ent, model in zip(wanted, models, strict=True):
        classname = ent["classname"]
        origin = _vector(ent["origin"], name, classname) if "origin" in ent else (0.0, 0.0, 0.0)
        bounds = None
        volume = None
        bmodel = bmodels.get(ent)
        if bmodel is not None or model.startswith("*"):
            if bmodel is None:
                raise BspEntityError(f"bsp {name!r}: {classname} model {model!r} is not in the BSP")
            bounds = _world_bounds(bmodel, origin)
            volume = _world_volume(bmodel, origin)
        found.append(
            CheckpointEntity(
                classname=classname,
                targetname=ent.get("targetname"),
                team=_int(ent.get("TeamNum")),
                enabled=_int(ent.get("StartDisabled")) in (None, 0),
                origin=origin,
                bounds=bounds,
                links=tuple(sorted((k, ent[k]) for k in _LINK_KEYS if k in ent)),
                volume=volume,
            )
        )
    result = CheckpointEntities(name, tuple(assign_spawn_points(_sorted(found))))
    if cache_key is not None:
        with _BSP_ENTITIES_LOCK:
            _BSP_ENTITIES_CACHE[cache_key] = result
            _BSP_ENTITIES_CACHE.move_to_end(cache_key)
            while len(_BSP_ENTITIES_CACHE) > _BSP_ENTITIES_MAX:
                _BSP_ENTITIES_CACHE.popitem(last=False)
    return result


def merge_script_entities(model: CheckpointEntities, script: MapScript) -> CheckpointEntities:
    """Add the entities the map script places, marked `source="script"`."""
    added: list[CheckpointEntity] = []
    for ent in script.entities:
        if ent.classname not in CHECKPOINT_CLASSES:
            continue
        added.append(_from_script(ent))
    return CheckpointEntities(model.map_name, tuple(_sorted([*model.entities, *added])))


def assign_spawn_points(entities: list[CheckpointEntity]) -> list[CheckpointEntity]:
    """Give each spawn point the zones of its team that contain it, else mark it orphaned.

    Zones may share a targetname, so the name alone does not identify one. Where the zones of two stages overlap, a
    point serves in both: a zone that goes on switches on every point of its team inside it (`CINSSpawnZone::Enable` in
    the server library, static read).
    """
    zones = [e for e in entities if e.classname == "ins_spawnzone" and e.volume is not None]
    out: list[CheckpointEntity] = []
    for ent in entities:
        if ent.classname != "ins_spawnpoint":
            out.append(ent)
            continue
        inside = [z for z in zones if z.team == ent.team and z.volume is not None and z.volume.contains(ent.origin)]
        names = tuple(sorted({z.targetname for z in inside if z.targetname is not None}))
        out.append(replace(ent, spawn_zones=names, orphaned=not inside))
    return out


def _from_script(ent: ScriptEntity) -> CheckpointEntity:
    disabled = _int(ent.get("StartDisabled"))
    return CheckpointEntity(
        classname=ent.classname,
        targetname=ent.get("targetname"),
        team=ent.team,
        enabled=disabled in (None, 0),
        origin=ent.origin if ent.origin is not None else (0.0, 0.0, 0.0),
        bounds=None,
        source="script",
        links=tuple(sorted((k, v) for k in _LINK_KEYS if (v := ent.get(k)) is not None)),
    )


def _sorted(entities: list[CheckpointEntity]) -> list[CheckpointEntity]:
    return sorted(entities, key=lambda e: (e.classname, e.targetname or "", e.origin, e.source))


def _world_bounds(bmodel: BModel, origin: Vec3) -> tuple[Vec3, Vec3]:
    lo = (bmodel.mins.x + origin[0], bmodel.mins.y + origin[1], bmodel.mins.z + origin[2])
    hi = (bmodel.maxes.x + origin[0], bmodel.maxes.y + origin[1], bmodel.maxes.z + origin[2])
    return lo, hi


def _world_volume(bmodel: BModel, origin: Vec3) -> Volume | None:
    shift = np.asarray(origin, dtype=np.float64)
    seen: set[int] = set()
    brushes: list[NDArray[np.float64]] = []
    for leaf in bmodel.node.iter_leafs():
        for brush in leaf.brushes:
            if id(brush) in seen:
                continue
            seen.add(id(brush))
            rows = np.array(
                [[s.plane.normal.x, s.plane.normal.y, s.plane.normal.z, s.plane.dist] for s in brush.sides],
                dtype=np.float64,
            )
            if rows.size:
                rows[:, 3] += rows[:, :3] @ shift
                brushes.append(rows)
    return Volume(tuple(brushes)) if brushes else None


def _int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _vector(value: str, map_name: str, classname: str) -> Vec3:
    try:
        numbers = tuple(float(part) for part in value.split())
    except ValueError:
        numbers = ()
    if len(numbers) != 3 or not all(math.isfinite(n) for n in numbers):
        raise BspEntityError(f"bsp {map_name!r}: {classname} has a bad origin {value!r}")
    return (numbers[0], numbers[1], numbers[2])
