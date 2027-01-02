"""The world's collision geometry as a triangle mesh, and line-of-sight ray casts on it.

Brushes come from srctools' BSP reader. Each brush is the intersection of the
half-spaces behind its planes; its faces are found with numpy (every vertex is
where three planes meet and lies behind all the others). Ray casts run on
trimesh with its Embree back end.

What goes into the mesh:

- Brushes of the world model (world brushes and ``func_detail``, which the
  compiler merges into the world), and of the brush entities in
  ``SOLID_BRUSH_ENTITIES`` (class names match in any case, as in the game). Breakables and glass
  (``func_breakable``, ``func_breakable_surf``) are in as they stand at the start of the round; breaking them later
  is not modelled. A brush entity that is not solid when the round starts is left out (``starts_solid``: a
  ``func_brush`` that is "never solid" or a toggle with ``StartDisabled``, and a ``func_wall_toggle`` that starts
  invisible);
  ``toggle_brushes`` lists the toggleable ones with their start state. A ``func_lod`` whose
  ``Solid`` is "not solid" are left out. Doors (``DOOR_BRUSH_ENTITIES``, and the ``prop_door_rotating`` model) go in
  closed, where they stand; a ``func_door`` with "Starts Open" is moved along its ``movedir`` (read as angles) by
  its size in that direction minus ``lip`` (not confirmed in game). Every other brush entity is left out:
  triggers and spawn and capture zones; ``LEFT_OUT_BRUSH_ENTITIES`` names the classes
  known to be left out.
- Only brushes whose contents include one of ``BLOCKING_CONTENTS``: solid,
  window, grate and opaque. Player and NPC clip, area portals and empty brushes
  do not block sight and are left out.
- A brush whose contents are only window or grate (glass that does not break, fences) stops a player and lets sight
  through, by the engine's contents flags. So does a pane that breaks (``is_glass``), whatever its contents. Their
  faces are marked in ``glass_faces`` (a window, or a pane that breaks) and ``grate_faces``. The panes that a round
  breaks are also marked in ``pane_faces``.
- Brush sides flagged as 2D or 3D sky are left out (the sky is not a wall), and
  so are bevel planes, which the compiler adds for collision and which have no
  area. Nodraw sides of a solid brush stay: the brush is still solid.
- Nothing inside the 3D skybox: the area that holds a ``sky_camera`` is not playable space, so its brushes,
  displacements and props are dropped (``SkyAreas``).
- Displacements (terrain), every one outside the skybox, as the triangles of their displaced
  grid (``mapgen.geometry.displacement``). A displacement flagged "no hull collision" is a surface the
  player falls through but a bullet still stops at: it stays in the mesh and is marked in ``no_floor_faces``,
  which the floor queries skip. One flagged "no ray collision" is ground a player stands on but sight passes
  through, so it is a clip face. One with both flags is left out. "No physics collision" changes neither.

- Static props whose solidity is not 0 (not solid) and whose model has a
  ``.phy`` physics file next to its ``.mdl``, when the caller gives the
  directory that holds the game's ``models/`` tree. Each convex piece of the
  physics model (``mapgen.geometry.phy``) goes in as its triangles, scaled,
  rotated and placed like the prop. A prop with no ``.phy`` does not collide
  in the game and is left out. A bounding-box prop (solidity ``SOLID_BBOX``)
  collides, with or without a ``.phy``, as the box of its model's hull
  (``hull_min``, ``hull_max`` of the ``.mdl``, read by srctools), placed like
  the prop. A model file is read from the models directory when it has one, else from the map's own
  pakfile (custom models a community map packs). Without either, rays pass through the prop.
- ``prop_dynamic`` and ``prop_dynamic_override`` entities with a non-zero ``solid`` key, placed like static
  props where they stand at the start of the round, but not those that start with their collision off (spawnflag 256).
- The windows of a vehicle are props of their own (surface property ``vehicleglass``). Every model of them has solid
  contents, so they stop a body, a round, a blast and a grenade; people see through them, so their faces are marked in
  ``glass_faces``. The fifth hit or one explosion takes them away in the game, which is not modelled.
- ``prop_physics*`` stay out: the game removes some of them at
  load by a rule not known here.
- With `player_clip`, the brushes of `FLOOR_BRUSH_ENTITIES` (buttons, lifts, moving and turning platforms, physics
  boxes) where they rest at the start of the round, as clip faces: a player stands on them, sight passes through.
- Each face holds a material code (``face_materials``, see ``mapgen.geometry.materials``): of the default surface for
  a brush side or a displacement, or of the static prop's model. Clip faces, and every face of a mesh loaded without
  ``game_dir``, are unknown.
- Water and slime brushes are not in the mesh: a player wades through them. ``water_volumes`` lists them as boxes.
- On request (``player_clip``), the player clip brushes that block no sight,
  marked as clip faces: a player stands on them (clip ramps over stairs and
  rubble), so the floor queries use them, and ``walkable`` treats them as walls a player can't cross, but sight
  passes through them.
"""

from __future__ import annotations

import copy
import functools
import itertools
import math
import os
import struct
import threading
import weakref
import zipfile
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple

import numpy as np
import trimesh
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import ConvexHull, QhullError
from srctools import Entity
from srctools.bsp import BSP, BSP_LUMPS, Brush, StaticProp
from srctools.const import BSPContents, SurfFlags
from srctools.filesys import FileSystem, RawFileSystem, ZipFileSystem
from srctools.math import Angle, Matrix, Vec
from srctools.mdl import Model

from mapgen.geometry._openings_fast import SolidIndex, opening_rows_indexed
from mapgen.geometry.displacement import NO_HULL_COLLISION, NO_RAY_COLLISION, Displacement, read_displacements
from mapgen.geometry.materials import NAMES, UNKNOWN, MaterialReader
from mapgen.geometry.phy import ConvexPiece, PhyError, read_phy
from mapgen.model.bsp_file import open_bsp

BLOCKING_CONTENTS = BSPContents.SOLID | BSPContents.WINDOW | BSPContents.GRATE | BSPContents.OPAQUE
# A brush with none of these is see-through. The engine's flags: window is translucent glass, and bullets and sight
# pass through a grate.
_SIGHT_CONTENTS = BSPContents.SOLID | BSPContents.OPAQUE
SKIPPED_SIDE_FLAGS = SurfFlags.SKYBOX_2D | SurfFlags.SKYBOX_3D
# func_breakable and func_breakable_surf (glass) are solid until shots break them; breaking them later is not modelled.
SOLID_BRUSH_ENTITIES = frozenset(
    {"func_breakable", "func_breakable_surf", "func_brush", "func_lod", "func_wall", "func_wall_toggle"}
)
# The game sets the angles of these to zero when they spawn, so they stand as compiled whatever their ``angles`` say.
# Measured for ``func_wall_toggle``; ``func_wall`` has the same spawn code in the Source SDK 2013 (``CFuncWall``).
UNTURNED_BRUSH_ENTITIES = frozenset({"func_wall", "func_wall_toggle"})
# Doors are solid where they stand when the round starts (closed). Only a ``func_door`` can start open.
DOOR_BRUSH_ENTITIES = frozenset({"func_door", "func_door_rotating"})
_DOOR_STARTS_OPEN = 1
# Brush entity classes the mesh leaves out on purpose: a player passes through them (zones, effects, ladders), or
# they move or break, which the mesh does not model. Any class starting with "trigger_" is a zone too. A brush entity
# of a class in neither set is a solid class the exporter does not know (`unknown_brush_classes`).
LEFT_OUT_BRUSH_ENTITIES = frozenset(
    {
        "func_areaportal",
        "func_areaportalwindow",
        "func_button",
        "func_clip_vphysics",
        "func_detail_blocker",
        "func_dustcloud",
        "func_dustmotes",
        "func_precipitation_blocker",
        "func_illusionary",
        "func_ladder",
        "func_movelinear",
        # A moving platform, left out like the other moving brushes.
        "func_elevator",
        # A hint for the nav mesh generator; players walk through it.
        "func_nav_avoid",
        "func_occluder",
        "func_physbox",
        "func_precipitation",
        # Marks nav areas blocked for the game's own bots; it is never solid.
        "func_nav_blocker",
        "func_rotating",
        "func_simpleladder",
        "func_smokevolume",
        # Blocks the movement of one team only (its team key) and no bullets or sight; walks may cross it.
        "func_teamblocker",
        "func_tracktrain",
        "fog_volume",
        "ins_blockzone",
        "ins_spawnzone",
    }
)
# Brush entities that move, press or turn, which the mesh does not model as walls. A player stands on them where they
# rest at the start of the round (a lift, a bridge span, a crate), so with `player_clip` they are added as floor
# only: the floor queries see them and sight passes through, like player clip.
FLOOR_BRUSH_ENTITIES = frozenset(
    {"func_button", "func_elevator", "func_movelinear", "func_physbox", "func_rotating", "func_tracktrain"}
)
# func_breakable's material key: glass and unbreakable glass.
_GLASS_MATERIALS = frozenset({"0", "7"})
# func_brush's Solidity key: 0 toggles with the entity, 1 is never solid, 2 is always solid.
_NEVER_SOLID = "1"
_ALWAYS_SOLID = "2"
# func_wall_toggle's "starts invisible" spawn flag; such a wall is not solid either until it is turned on.
_STARTS_INVISIBLE = 1
# func_lod's Solid key: 0 is solid, 1 is not.
_LOD_NOT_SOLID = "1"
# A static prop's solidity that collides as its model's bounding box (Source's SOLID_BBOX).
SOLID_BBOX = 2

# Distance (map units) within which a point counts as lying on a plane.
_PLANE_EPSILON = 0.01
# Rays start this far along the segment and stop this far short of its end, so
# an end point that lies on a surface (a foot on the floor) does not block itself.
_RAY_EPSILON = 0.01
_INSIDE_DIRECTIONS = tuple(
    np.array(d, dtype=np.float64) / np.linalg.norm(d) for d in ((0.3, 0.5, 0.81), (-0.7, 0.2, -0.4))
)

# Two faces of a ray this close (units) are one place: solids that touch.
_TOUCHING: Final = 0.01
# The most touching solids that one ray goes through before it gives up on the point.
_MOST_TOUCHING: Final = 16
# Serializes lazy BVH/intersector construction on CollisionMesh without attaching unpicklable locks to instances.
_GPU_LOCK: Final = threading.RLock()
_INSIDE_LOCK: Final = threading.Lock()
_EMBREE_LOCK: Final = threading.RLock()
_PYEMBREE_INTERSECTOR: Final = trimesh.ray.ray_pyembree.RayMeshIntersector
# The faces a ray may leave a solid by, or enter one by: their caster (None for no faces), their places in the mesh,
# their normals and the part of each normal along the ray.
_Side = tuple[Any, NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True)
class BrushPlanes:
    """A convex brush: the points x with ``normals @ x <= dists`` for every plane.

    ``drawn`` marks the planes whose faces go into the mesh; the others (sky)
    still bound the brush. ``glass`` and ``grate`` say that sight passes the
    brush, and which of the two it is."""

    normals: NDArray[np.float64]
    dists: NDArray[np.float64]
    drawn: NDArray[np.bool_]
    glass: bool = False
    grate: bool = False
    pane: bool = False


def brush_planes(
    brush: Brush,
    transform: Matrix | None = None,
    offset: Vec | None = None,
    contents: BSPContents = BLOCKING_CONTENTS,
    exclude: BSPContents = BSPContents.EMPTY,
) -> BrushPlanes | None:
    """The planes of a brush whose contents include one of `contents` (by default: it blocks sight) and none of
    `exclude`, or None.

    The planes that the compiler adds for the traces of boxes (bevels) are left out. They repeat the brush's own
    planes with rounding of their own, so the corners of a thin or slanted brush lie up to a few hundredths of a unit
    outside of some of them, and a side would lose its corners there, or its whole face.

    ``transform`` and ``offset`` place a brush entity's brushes in the world
    (rotation first, then translation)."""
    if not brush.contents & contents or brush.contents & exclude or not brush.sides:
        return None
    sides = [side for side in brush.sides if not side.is_bevel_plane]
    normals = np.array([tuple(side.plane.normal) for side in sides], dtype=np.float64)
    dists = np.array([side.plane.dist for side in sides], dtype=np.float64)
    drawn = np.array([not side.texinfo.flags & SKIPPED_SIDE_FLAGS for side in sides], dtype=np.bool_)
    if transform is not None or offset is not None:
        basis = [Vec(1, 0, 0), Vec(0, 1, 0), Vec(0, 0, 1)]
        rotation = np.array(
            [tuple(axis @ transform) if transform is not None else tuple(axis) for axis in basis], dtype=np.float64
        ).T
        shift = np.array(tuple(offset) if offset is not None else (0.0, 0.0, 0.0), dtype=np.float64)
        normals = normals @ rotation.T
        dists = dists + normals @ shift
    clear = not brush.contents & _SIGHT_CONTENTS
    glass = clear and bool(brush.contents & BSPContents.WINDOW)
    grate = clear and not glass and bool(brush.contents & BSPContents.GRATE)
    return BrushPlanes(normals, dists, drawn, glass, grate)


def _flag(entity: Entity, key: str) -> bool:
    return entity[key, "0"].strip() == "1"


def is_glass(entity: Entity) -> bool:
    """Whether a brush entity is a pane that people see through: a ``func_breakable_surf``, or a ``func_breakable``
    whose material is (unbreakable) glass, which is also the class's default."""
    classname = entity["classname"].lower()
    return classname == "func_breakable_surf" or (
        classname == "func_breakable" and (entity["material", "0"].strip() or "0") in _GLASS_MATERIALS
    )


def is_pane(entity: Entity) -> bool:
    """Whether a brush entity is glass that a round breaks: not one of unbreakable glass, nor one that only a trigger
    breaks (spawn flag 1)."""
    return is_glass(entity) and (
        entity["classname"].lower() == "func_breakable_surf"
        or (entity["material", "0"].strip() != "7" and not int(entity["spawnflags", "0"].strip() or "0") & 1)
    )


def is_toggleable(entity: Entity) -> bool:
    """Whether a trigger can turn the brush entity solid or not solid at run time: a ``func_wall_toggle``, or a
    ``func_brush`` whose Solidity is "toggle" (0)."""
    classname = entity["classname"].lower()
    if classname == "func_wall_toggle":
        return True
    return classname == "func_brush" and entity["solidity", "0"].strip() not in {_NEVER_SOLID, _ALWAYS_SOLID}


def starts_solid(entity: Entity) -> bool:
    """Whether a solid-class brush entity is solid when the round starts: ``func_brush`` Solidity "never" is not,
    "always" is, and "toggle" follows ``StartDisabled``; a ``func_wall_toggle`` is not solid when its "starts
    invisible" flag is set."""
    classname = entity["classname"].lower()
    if classname == "func_brush":
        solidity = entity["solidity", "0"].strip()
        if solidity == _ALWAYS_SOLID:
            return True
        return solidity != _NEVER_SOLID and not _flag(entity, "startdisabled")
    if classname == "func_wall_toggle":
        return not int(entity["spawnflags", "0"] or 0) & _STARTS_INVISIBLE
    return not (classname == "func_lod" and entity["solid", "0"].strip() == _LOD_NOT_SOLID)


@dataclass(frozen=True)
class ToggleBrush:
    """A brush of an entity that can change between solid and not solid: the entity's class and name, the brush's
    index in the BSP's brush list, and whether it is solid at the start of the round."""

    classname: str
    targetname: str
    brush: int
    starts_solid: bool


def _move_direction(entity: Entity) -> NDArray[np.float64]:
    """A door's ``movedir`` as a unit vector. The key holds angles (pitch yaw roll); Hammer's "up" and "down"
    are written as yaw -1 and -2."""
    try:
        angle = Angle.from_str(entity["movedir", "0 0 0"])
    except ValueError:
        return np.zeros(3, dtype=np.float64)
    if (angle.pitch, angle.roll) == (0, 0) and round(angle.yaw) % 360 in (359, 358):
        return np.array([0.0, 0.0, 1.0 if round(angle.yaw) % 360 == 359 else -1.0])
    return np.array(tuple(Vec(1, 0, 0) @ Matrix.from_angle(angle)), dtype=np.float64)


def _open_door_shift(entity: Entity, extent: NDArray[np.float64]) -> Vec:
    """How far a ``func_door`` that starts open stands from where it was compiled: along ``movedir`` by its own size
    in that direction minus ``lip`` (Source's door rule). Not confirmed in game."""
    direction = _move_direction(entity)
    try:
        lip = float(entity["lip", "0"] or 0)
    except ValueError:
        lip = 0.0
    distance = float(np.abs(direction) @ extent) - lip
    return Vec(*(direction * distance))


def _door_offset(entity: Entity, model: Any) -> Vec | None:
    """Where a door's brushes are moved to: nothing for a closed door, and the open shift for a ``func_door`` with
    the "Starts Open" spawn flag."""
    if entity["classname"].lower() != "func_door" or not int(entity["spawnflags", "0"] or 0) & _DOOR_STARTS_OPEN:
        return None
    boxes = [
        box
        for leaf in model.node.iter_leafs()
        for brush in leaf.brushes
        if (planes := brush_planes(brush)) is not None and (box := _brush_box(planes)) is not None
    ]
    if not boxes:
        return None
    extent: NDArray[np.float64] = np.max([box[1] for box in boxes], axis=0) - np.min([box[0] for box in boxes], axis=0)
    return _open_door_shift(entity, extent)


def toggle_brushes(bsp: BSP) -> list[ToggleBrush]:
    """Every brush of a toggleable entity (see ``is_toggleable``), solid or not at the start, in the BSP's brush
    order, so a later door or trigger model can flip them."""
    index = {id(brush): i for i, brush in enumerate(bsp.brushes)}
    found: dict[int, ToggleBrush] = {}
    for entity, model in bsp.bmodels.items():
        if not is_toggleable(entity):
            continue
        for leaf in model.node.iter_leafs():
            for brush in leaf.brushes:
                number = index[id(brush)]
                found.setdefault(
                    number,
                    ToggleBrush(entity["classname"].lower(), entity["targetname", ""], number, starts_solid(entity)),
                )
    return [found[number] for number in sorted(found)]


# How far (map units) a brush may stand from the sky area's leaves and still be one of its walls.
_SKY_MARGIN = 8
_LEAF = struct.Struct("<ihH6h4Hhh")  # dleaf_t, version 1: 32 bytes
_NODE = struct.Struct("<i2i6hHHhh")  # dnode_t: 32 bytes
_PLANE = struct.Struct("<4fi")  # dplane_t: 20 bytes
# The lumps `SkyAreas` reads raw.
_SKY_LUMPS = (BSP_LUMPS.LEAFS, BSP_LUMPS.NODES, BSP_LUMPS.PLANES, BSP_LUMPS.MODELS, BSP_LUMPS.LEAFBRUSHES)


class SkyAreas:
    """The areas of a map that hold a ``sky_camera`` (the 3D skybox miniature, not playable space), read from the
    raw leaf and node lumps. Area 0 is solid space outside every area and never counts. Lumps that do not have the
    expected layout give no sky areas.

    srctools empties a lump's raw data once it parses it (``bsp.bmodels`` alone parses all of `_SKY_LUMPS`), so a
    ``bsp`` that has been used is read again from its file."""

    def __init__(self, bsp: BSP) -> None:
        self.areas: frozenset[int] = frozenset()
        self._leaf_area: list[int] = []
        self._brush_areas: dict[int, set[int]] = {}
        self._brush_bounds: dict[int, tuple[NDArray[np.int64], NDArray[np.int64]]] = {}
        self._interior: tuple[NDArray[np.int64], NDArray[np.int64]] | None = None
        self._held: dict[int, bool] = {}  # the answers of `holds_brush` that needed the brush's own box
        self._nodes = b""
        self._planes = b""
        self._head = 0
        cameras = list(bsp.ents.by_class.get("sky_camera", ()))
        if not cameras:
            return
        if any(not bsp.lumps[lump].data for lump in _SKY_LUMPS):
            bsp = open_bsp(Path(bsp.filename))
        leaves = bsp.lumps[BSP_LUMPS.LEAFS]
        if leaves.version != 1 or len(leaves.data) % _LEAF.size:
            return
        self._nodes = bsp.lumps[BSP_LUMPS.NODES].data
        self._planes = bsp.lumps[BSP_LUMPS.PLANES].data
        models = bsp.lumps[BSP_LUMPS.MODELS].data
        if len(models) < 48 or len(self._nodes) % _NODE.size or len(self._planes) % _PLANE.size:
            return
        self._head = struct.unpack_from("<i", models, 36)[0]
        count = len(leaves.data) // _LEAF.size
        leaf_brushes = np.frombuffer(bsp.lumps[BSP_LUMPS.LEAFBRUSHES].data, dtype="<u2")
        for index in range(count):
            fields = _LEAF.unpack_from(leaves.data, index * _LEAF.size)
            area = fields[2] & 0x1FF
            self._leaf_area.append(area)
            low, high = np.array(fields[3:6], dtype=np.int64), np.array(fields[6:9], dtype=np.int64)
            first, number = fields[11], fields[12]
            for brush in leaf_brushes[first : first + number]:
                key = int(brush)
                self._brush_areas.setdefault(key, set()).add(area)
                old = self._brush_bounds.get(key)
                self._brush_bounds[key] = (
                    (low, high) if old is None else (np.minimum(old[0], low), np.maximum(old[1], high))
                )
        found = {self.area_at(Vec.from_str(camera["origin", "0 0 0"])) for camera in cameras}
        self.areas = frozenset(found - {0})
        inside = [
            (np.array(f[3:6], dtype=np.int64), np.array(f[6:9], dtype=np.int64))
            for f in (_LEAF.unpack_from(leaves.data, i * _LEAF.size) for i in range(count))
            if f[2] & 0x1FF in self.areas
        ]
        if inside:
            self._interior = (
                np.asarray(np.min([lo for lo, _ in inside], axis=0), dtype=np.int64),
                np.asarray(np.max([hi for _, hi in inside], axis=0), dtype=np.int64),
            )

    def area_at(self, point: Vec) -> int:
        """The area of the leaf that holds a point (0 when the lumps do not say)."""
        node = self._head
        for _ in range(len(self._nodes) // _NODE.size + 1):
            if node < 0:
                leaf = -1 - node
                return self._leaf_area[leaf] if leaf < len(self._leaf_area) else 0
            if node * _NODE.size >= len(self._nodes):
                return 0
            fields = _NODE.unpack_from(self._nodes, node * _NODE.size)
            plane = fields[0]
            if not 0 <= plane < len(self._planes) // _PLANE.size:
                return 0
            nx, ny, nz, dist, _kind = _PLANE.unpack_from(self._planes, plane * _PLANE.size)
            front = nx * point.x + ny * point.y + nz * point.z - dist >= 0
            node = fields[1] if front else fields[2]
        return 0

    def holds_point(self, point: Vec) -> bool:
        return bool(self.areas) and self.area_at(point) in self.areas

    def holds_box(self, low: NDArray[np.float64], high: NDArray[np.float64]) -> bool:
        """Whether a box (a displacement's bounds) lies inside the sky area's own leaves, within the margin."""
        if self._interior is None:
            return False
        inner_low, inner_high = self._interior
        return bool((low >= inner_low - _SKY_MARGIN).all() and (high <= inner_high + _SKY_MARGIN).all())

    def _meets_interior(self, low: NDArray[Any], high: NDArray[Any]) -> bool:
        """Whether a box meets the box of the sky area's own leaves, within the margin."""
        if self._interior is None:
            return False
        inner_low, inner_high = self._interior
        return bool((low <= inner_high + _SKY_MARGIN).all() and (high >= inner_low - _SKY_MARGIN).all())

    def holds_brush(self, index: int, brush: Brush) -> bool:
        """Whether a world brush (and its index in the BSP) is part of a sky area: it touches no other area, and its
        own box meets the box of the sky area's own leaves, so the walls of the miniature room go with its interior.

        The box of the leaves that list the brush is not enough: a solid leaf can reach from a floor of the map
        down to the miniature room."""
        if index not in self._brush_bounds or self._brush_areas[index] - {0} - self.areas:
            return False
        if not self._meets_interior(*self._brush_bounds[index]):
            return False
        if index not in self._held:
            planes = brush_planes(brush, contents=brush.contents)
            box = None if planes is None else _brush_box(planes)
            self._held[index] = box is None or self._meets_interior(*box)
        return self._held[index]


_SKY_CACHE: weakref.WeakKeyDictionary[BSP, SkyAreas] = weakref.WeakKeyDictionary()


def sky_areas(bsp: BSP) -> SkyAreas:
    """The sky areas of a map, read once for each `bsp`; the same whatever has been parsed from it before."""
    try:
        found = _SKY_CACHE.get(bsp)
        if found is None:
            found = _SKY_CACHE[bsp] = SkyAreas(bsp)
    except TypeError:  # a stand-in object that cannot be weakly referenced
        return SkyAreas(bsp)
    return found


def collision_brushes(
    bsp: BSP, contents: BSPContents = BLOCKING_CONTENTS, exclude: BSPContents = BSPContents.EMPTY
) -> Iterator[BrushPlanes]:
    """The brushes of a map that block sight, in the BSP's order (see the module docstring for the rules); with
    `contents` and `exclude`, those whose contents include one of `contents` and none of `exclude` instead."""
    for _, planes in labelled_collision_brushes(bsp, contents, exclude):
        yield planes


def _placement(entity: Entity, model: Any, is_world: bool, floor_only: bool) -> tuple[Matrix | None, Vec | None] | None:
    """Where a brush entity's brushes stand, as (rotation, origin); None when the entity gives no brushes to the
    mesh in question (`floor_only` picks the floor classes, else the solid ones)."""
    classname = entity["classname"].lower()
    if is_world and not floor_only:
        return None, None
    if floor_only:
        wanted = classname in FLOOR_BRUSH_ENTITIES
    else:
        wanted = classname in SOLID_BRUSH_ENTITIES and starts_solid(entity)
    if wanted and classname in UNTURNED_BRUSH_ENTITIES:
        return None, Vec.from_str(entity["origin", "0 0 0"])
    if wanted:
        return Matrix.from_angstr(entity["angles", "0 0 0"]), Vec.from_str(entity["origin", "0 0 0"])
    if classname in DOOR_BRUSH_ENTITIES and not floor_only:
        origin, shift = Vec.from_str(entity["origin", "0 0 0"]), _door_offset(entity, model)
        return None, origin if shift is None else origin + shift
    return None


def labelled_collision_brushes(
    bsp: BSP,
    contents: BSPContents = BLOCKING_CONTENTS,
    exclude: BSPContents = BSPContents.EMPTY,
    *,
    floor_only: bool = False,
) -> Iterator[tuple[str, BrushPlanes]]:
    """`collision_brushes`, each with its source: `world` for the world's brushes, else the lower-case class of
    the brush entity that holds it. With `floor_only`, the brushes of `FLOOR_BRUSH_ENTITIES` instead of the
    solid ones."""
    worldspawn = bsp.ents.by_class["worldspawn"]
    world = next(iter(worldspawn), None)
    placements: dict[int, tuple[Matrix | None, Vec | None]] = {}
    sources: dict[int, str] = {}
    glass: dict[int, bool] = {}
    label = "world"
    sky = sky_areas(bsp)
    brush_index = {id(brush): i for i, brush in enumerate(bsp.brushes)}
    for entity, model in bsp.bmodels.items():
        classname = entity["classname"].lower()
        label = "world" if entity is world else classname
        placement = _placement(entity, model, entity is world, floor_only)
        if placement is None:
            continue
        for leaf in model.node.iter_leafs():
            for brush in leaf.brushes:
                if entity is world and not floor_only and sky.holds_brush(brush_index[id(brush)], brush):
                    continue
                placements.setdefault(id(brush), placement)
                sources.setdefault(id(brush), label)
                if entity is not world and is_glass(entity):
                    glass[id(brush)] = is_pane(entity)
    for brush in bsp.brushes:
        found = placements.get(id(brush))
        if found is None:
            continue
        planes = brush_planes(brush, *found, contents=contents, exclude=exclude)
        if planes is not None:
            if id(brush) in glass:
                planes = replace(planes, glass=True, grate=False, pane=glass[id(brush)])
            yield sources[id(brush)], planes


_TRIPLES_CACHE: dict[int, NDArray[np.intp]] = {}


def _triples(count: int) -> NDArray[np.intp]:
    """Cached `(C(count, 3), 3)` plane-index triples for brush half-space intersection."""
    cached = _TRIPLES_CACHE.get(count)
    if cached is None:
        cached = np.array(list(itertools.combinations(range(count), 3)), dtype=np.intp)
        _TRIPLES_CACHE[count] = cached
    return cached


def _aabb_quad(
    ax: int, pos: bool, low: tuple[float, float, float], high: tuple[float, float, float]
) -> NDArray[np.float64] | None:
    """One CCW outward-facing quad of an axis-aligned box, or None when degenerate."""
    x0, y0, z0 = low
    x1, y1, z1 = high
    if ax == 0:
        if y0 == y1 or z0 == z1:
            return None
        x = x1 if pos else x0
        quad = (
            ((x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1))
            if pos
            else ((x, y0, z0), (x, y0, z1), (x, y1, z1), (x, y1, z0))
        )
    elif ax == 1:
        if x0 == x1 or z0 == z1:
            return None
        y = y1 if pos else y0
        quad = (
            ((x0, y, z0), (x0, y, z1), (x1, y, z1), (x1, y, z0))
            if pos
            else ((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1))
        )
    else:
        if x0 == x1 or y0 == y1:
            return None
        z = z1 if pos else z0
        quad = (
            ((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))
            if pos
            else ((x0, y0, z), (x0, y1, z), (x1, y1, z), (x1, y0, z))
        )
    return np.array(quad, dtype=np.float64)


def _aabb_brush_polygons(brush: BrushPlanes) -> list[tuple[int, NDArray[np.float64]]] | None:
    """Fast path for 6-plane axis-aligned boxes; returns None when `brush` must use the general plane solver."""
    normals = brush.normals
    dists = brush.dists
    abs_n = np.abs(normals)
    if int(np.count_nonzero(abs_n > 1e-9)) != 6:
        return None
    axes = np.argmax(abs_n, axis=1)
    vals = normals[np.arange(6), axes]
    pos_mask = vals > 0
    neg_mask = vals < 0
    if int(pos_mask.sum()) != 3 or int(neg_mask.sum()) != 3:
        return None
    pos_axes = axes[pos_mask]
    neg_axes = axes[neg_mask]
    if len(set(pos_axes.tolist())) != 3 or len(set(neg_axes.tolist())) != 3:
        return None
    low = np.empty(3, dtype=np.float64)
    high = np.empty(3, dtype=np.float64)
    high[pos_axes] = dists[pos_mask] / vals[pos_mask]
    low[neg_axes] = dists[neg_mask] / vals[neg_mask]
    if not bool(np.all(low <= high + _PLANE_EPSILON)):
        return []
    if not bool(np.all(high - low > 2.0 * _PLANE_EPSILON)):
        return None
    lo3 = (round(float(low[0]), 3), round(float(low[1]), 3), round(float(low[2]), 3))
    hi3 = (round(float(high[0]), 3), round(float(high[1]), 3), round(float(high[2]), 3))
    polygons: list[tuple[int, NDArray[np.float64]]] = []
    for index in np.flatnonzero(brush.drawn):
        quad = _aabb_quad(int(axes[index]), float(vals[index]) > 0.0, lo3, hi3)
        if quad is not None:
            polygons.append((int(index), quad))
    return polygons


def _brush_polygons(brush: BrushPlanes) -> list[tuple[int, NDArray[np.float64]]]:
    """The convex polygons bounding a brush, one per drawn plane with area, each with its plane's index and
    wound counter-clockwise seen from outside."""
    count = len(brush.dists)
    if count < 4:
        return []
    if count == 6:
        fast = _aabb_brush_polygons(brush)
        if fast is not None:
            return fast
    normals = brush.normals
    dists = brush.dists
    triples = _triples(count)
    matrices = normals[triples]
    solvable = np.abs(np.linalg.det(matrices)) > 1e-9
    triples, matrices = triples[solvable], matrices[solvable]
    if len(triples) == 0:
        return []
    points = np.linalg.solve(matrices, dists[triples][..., None])[..., 0]
    dots = points @ normals.T
    inside = np.all(dots <= dists + _PLANE_EPSILON, axis=1)
    points = points[inside]
    dots = dots[inside]
    polygons = []
    for index in np.flatnonzero(brush.drawn):
        on_plane = points[np.abs(dots[:, index] - dists[index]) <= _PLANE_EPSILON]
        if len(on_plane) < 3:
            continue
        on_plane = np.unique(np.round(on_plane, 3), axis=0)
        if len(on_plane) < 3:
            continue
        centre = on_plane.mean(axis=0)
        offsets = on_plane - centre
        sq_norms = offsets[:, 0] * offsets[:, 0] + offsets[:, 1] * offsets[:, 1] + offsets[:, 2] * offsets[:, 2]
        farthest = int(np.argmax(sq_norms))
        u_len = math.sqrt(float(sq_norms[farthest]))
        ux = float(offsets[farthest, 0]) / u_len
        uy = float(offsets[farthest, 1]) / u_len
        uz = float(offsets[farthest, 2]) / u_len
        nx = float(normals[index, 0])
        ny = float(normals[index, 1])
        nz = float(normals[index, 2])
        vx = ny * uz - nz * uy
        vy = nz * ux - nx * uz
        vz = nx * uy - ny * ux
        proj_u = offsets[:, 0] * ux + offsets[:, 1] * uy + offsets[:, 2] * uz
        proj_v = offsets[:, 0] * vx + offsets[:, 1] * vy + offsets[:, 2] * vz
        order = np.lexsort((sq_norms, np.arctan2(proj_v, proj_u)))
        polygons.append((int(index), on_plane[order]))
    return polygons


@dataclass(frozen=True)
class WaterVolume:
    """The bounding box of one water or slime brush. Players wade through it, so it is open for collision (the mesh
    leaves it out and a floor query reaches the bottom); a model that slows movement reads the boxes."""

    kind: str
    low: tuple[float, float, float]
    high: tuple[float, float, float]


def _brush_box(brush: BrushPlanes) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """The bounding box of a convex brush, or None when its planes do not close a volume."""
    count = len(brush.dists)
    if count < 4:
        return None
    if count == 6:
        abs_n = np.abs(brush.normals)
        if int(np.count_nonzero(abs_n > 1e-9)) == 6:
            axes = np.argmax(abs_n, axis=1)
            vals = brush.normals[np.arange(6), axes]
            low = np.full(3, -np.inf, dtype=np.float64)
            high = np.full(3, np.inf, dtype=np.float64)
            pos_mask = vals > 0
            neg_mask = vals < 0
            if int(pos_mask.sum()) == 3 and int(neg_mask.sum()) == 3:
                pos_axes = axes[pos_mask]
                neg_axes = axes[neg_mask]
                if len(set(pos_axes.tolist())) == 3 and len(set(neg_axes.tolist())) == 3:
                    high[pos_axes] = brush.dists[pos_mask] / vals[pos_mask]
                    low[neg_axes] = brush.dists[neg_mask] / vals[neg_mask]
                    if bool(np.all(low <= high + _PLANE_EPSILON)):
                        return np.minimum(low, high), np.maximum(low, high)
                    return None
    triples = np.array(list(itertools.combinations(range(count), 3)), dtype=np.intp)
    matrices = brush.normals[triples]
    solvable = np.abs(np.linalg.det(matrices)) > 1e-9
    if not solvable.any():
        return None
    points = np.linalg.solve(matrices[solvable], brush.dists[triples[solvable]][..., None])[..., 0]
    points = points[np.all(points @ brush.normals.T <= brush.dists + _PLANE_EPSILON, axis=1)]
    if len(points) == 0:
        return None
    return points.min(axis=0), points.max(axis=0)


def _round3(point: NDArray[np.float64]) -> tuple[float, float, float]:
    return (round(float(point[0]), 3), round(float(point[1]), 3), round(float(point[2]), 3))


def water_volumes(bsp: BSP) -> list[WaterVolume]:
    """The water and slime brushes of the world (outside the 3D skybox) as boxes, sorted."""
    found = []
    for kind, contents in (("water", BSPContents.WATER), ("slime", BSPContents.SLIME)):
        for brush in collision_brushes(bsp, contents, BLOCKING_CONTENTS):
            box = _brush_box(brush)
            if box is not None:
                low, high = box
                found.append(WaterVolume(kind, _round3(low), _round3(high)))
    return sorted(set(found), key=lambda v: (v.kind, v.low, v.high))


def ladder_brush_boxes(bsp: BSP) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """The boxes of the brushes with ladder contents in the world (outside the 3D skybox) and in the solid brush
    entities, sorted and without repeats. The brushes of ``func_ladder`` and ``func_simpleladder`` entities are not
    among them: those entities are read as ladders on their own."""
    found = set()
    for brush in collision_brushes(bsp, BSPContents.LADDER):
        box = _brush_box(brush)
        if box is not None:
            found.add((_round3(box[0]), _round3(box[1])))
    return sorted(found)


# Trigger classes that kill a player or move one out of play.
HURT_TRIGGER_CLASSES = frozenset({"trigger_hurt", "trigger_teleport"})
# A ``trigger_hurt`` deals its damage per second, in a tick every half second. At least this much kills a
# full-health player within a second of contact, which is too fast to cross; weaker ones (fire, gas) can be crossed.
LETHAL_DAMAGE = 100.0


def hurt_volumes(bsp: BSP) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """The world-space bounding boxes of the kill and teleport triggers (``HURT_TRIGGER_CLASSES``) that are on at
    the start of the round, sorted. A ``trigger_hurt`` counts only when its damage is at least ``LETHAL_DAMAGE``.
    A trigger's model bounds are relative to its entity: its angles and origin place them, as for solid brush
    entities."""
    found = set()
    for entity, model in bsp.bmodels.items():
        classname = entity["classname"].lower()
        if classname not in HURT_TRIGGER_CLASSES or _flag(entity, "startdisabled"):
            continue
        if classname == "trigger_hurt":
            try:
                damage = float(entity["damage", "0"])
            except ValueError:
                continue
            if damage < LETHAL_DAMAGE:
                continue
        low, high = np.array(tuple(model.mins)), np.array(tuple(model.maxes))
        corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        rotation = np.array(
            [
                tuple(axis @ Matrix.from_angstr(entity["angles", "0 0 0"]))
                for axis in (Vec(1, 0, 0), Vec(0, 1, 0), Vec(0, 0, 1))
            ]
        )
        placed = corners @ rotation + np.array(tuple(Vec.from_str(entity["origin", "0 0 0"])))
        found.add((_round3(placed.min(axis=0)), _round3(placed.max(axis=0))))
    return sorted(found)


class OutsideWorld:
    """Whether a point lies outside the playable world: in no leaf of the BSP tree, in a solid leaf or in a leaf
    with no visibility cluster (cluster -1), which is where the space outside the sealed world is. Built from
    the tree srctools decodes (``BSP.vis_tree()``)."""

    def __init__(self, tree: Any) -> None:
        self._tree = tree

    def __call__(self, points: ArrayLike) -> NDArray[np.bool_]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.zeros(len(pts), dtype=np.bool_)
        for i, point in enumerate(pts):
            leaf = self._tree.test_point(Vec(*point))
            out[i] = leaf is None or leaf.cluster_id == -1 or bool(leaf.contents & BSPContents.SOLID)
        return out


def unknown_brush_classes(bsp: BSP) -> dict[str, int]:
    """The brush entity classes of a map (lower case) that are neither kept as solid nor known to be left out,
    with how many entities each has: solid geometry the exporter would drop without knowing it."""
    found: dict[str, int] = {}
    for entity in bsp.bmodels:
        classname = entity["classname"].lower()
        if classname == "worldspawn" or classname.startswith("trigger_"):
            continue
        if classname not in SOLID_BRUSH_ENTITIES | DOOR_BRUSH_ENTITIES and classname not in LEFT_OUT_BRUSH_ENTITIES:
            found[classname] = found.get(classname, 0) + 1
    return dict(sorted(found.items()))


def _brush_arrays(
    brushes: Iterable[BrushPlanes],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    list[tuple[int, int]],
    list[bool],
    list[bool],
    list[bool],
]:
    """Raw ``(vertices, faces, sides, glass, grate, pane)`` for brushes without building an Embree BVH."""
    vertex_blocks: list[NDArray[np.float64]] = []
    face_rows: list[tuple[int, int, int]] = []
    sides: list[tuple[int, int]] = []
    glass: list[bool] = []
    grate: list[bool] = []
    pane: list[bool] = []
    used = 0
    for index, brush in enumerate(brushes):
        for side, polygon in _brush_polygons(brush):
            size = len(polygon)
            if size == 4:
                face_rows.append((used, used + 1, used + 2))
                face_rows.append((used, used + 2, used + 3))
                n_tris = 2
            elif size == 3:
                face_rows.append((used, used + 1, used + 2))
                n_tris = 1
            else:
                for k in range(1, size - 1):
                    face_rows.append((used, used + k, used + k + 1))
                n_tris = size - 2
            vertex_blocks.append(polygon)
            sides += [(index, side)] * n_tris
            glass += [brush.glass] * n_tris
            grate += [brush.grate] * n_tris
            pane += [brush.pane] * n_tris
            used += size
    vertices = np.concatenate(vertex_blocks) if vertex_blocks else np.zeros((0, 3), dtype=np.float64)
    faces = np.array(face_rows, dtype=np.int64) if face_rows else np.zeros((0, 3), dtype=np.int64)
    return vertices, faces, sides, glass, grate, pane


def _brush_mesh(brushes: Iterable[BrushPlanes]) -> tuple[CollisionMesh, list[tuple[int, int]]]:
    """A mesh of the brushes' faces, in their order, and for each triangle the index of its brush and of that
    brush's side."""
    vertices, faces, sides, glass, grate, pane = _brush_arrays(brushes)
    return CollisionMesh(vertices, faces, glass_faces=glass, grate_faces=grate, pane_faces=pane), sides


def mesh_from_brushes(brushes: Iterable[BrushPlanes]) -> CollisionMesh:
    """A collision mesh made of the faces of the given brushes, in their order."""
    return _brush_mesh(brushes)[0]


def _merge_arrays(
    meshes: Iterable[tuple[NDArray[np.float64], NDArray[np.int64]]],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Combine ``(vertices, faces)`` parts in order without building an Embree BVH."""
    vertex_blocks: list[NDArray[np.float64]] = []
    face_blocks: list[NDArray[np.int64]] = []
    used = 0
    for vertices, faces in meshes:
        vertex_blocks.append(vertices)
        face_blocks.append(faces + used)
        used += len(vertices)
    vertices = np.concatenate(vertex_blocks) if vertex_blocks else np.zeros((0, 3), dtype=np.float64)
    faces = np.concatenate(face_blocks) if face_blocks else np.zeros((0, 3), dtype=np.int64)
    return vertices, faces


def _merge(meshes: Iterable[tuple[NDArray[np.float64], NDArray[np.int64]]]) -> CollisionMesh:
    """One mesh from (vertices, faces) parts, in order."""
    vertices, faces = _merge_arrays(meshes)
    return CollisionMesh(vertices, faces)


def _rotation(transform: Matrix) -> NDArray[np.float64]:
    """The 3x3 matrix R with ``point @ R`` equal to srctools' ``Vec @ transform``."""
    return np.array([tuple(axis @ transform) for axis in (Vec(1, 0, 0), Vec(0, 1, 0), Vec(0, 0, 1))], dtype=np.float64)


def place_prop(prop: StaticProp, points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Model-space points of a static prop in the world: scaled, rotated, then moved to its origin."""
    # Older static prop lumps store one uniform scale, newer ones one per axis.
    scale = prop.scaling
    factors = (
        np.array(tuple(scale), dtype=np.float64) if isinstance(scale, Vec) else np.full(3, scale, dtype=np.float64)
    )
    placed: NDArray[np.float64] = (points * factors) @ _rotation(Matrix.from_angle(prop.angles)) + np.array(
        tuple(prop.origin), dtype=np.float64
    )
    return placed


def _physics_model(models_root: Path, model: str) -> Path | None:
    """The ``.phy`` file next to a prop's model under ``models_root``, or None
    when there is none or the name would leave ``models_root``."""
    return _model_file(models_root, model, ".phy")


def _model_file(models_root: Path, model: str, suffix: str) -> Path | None:
    """The file of a prop's model with ``suffix`` under ``models_root``, or None
    when there is none or the name would leave ``models_root``."""
    name = Path(model.replace("\\", "/").lower()).with_suffix(suffix)
    if name.is_absolute() or ".." in name.parts:
        return None
    path = models_root / name
    return path if path.is_file() else None


# A model file packed into a map is untrusted: refuse one that claims to be larger than this.
_MAX_PACKED_MODEL_BYTES = 64 * 1024 * 1024


def _packs_models(bsp: BSP) -> bool:
    """Whether the map's pakfile holds any file under ``models/``."""
    try:
        return any(name.replace("\\", "/").lower().startswith("models/") for name in bsp.pakfile.namelist())
    except (OSError, ValueError, NotImplementedError, zipfile.BadZipFile):
        return False


def _packed_model(bsp: BSP, model: str, suffix: str) -> bytes | None:
    """The bytes of a model file packed in the map's pakfile, or None when it holds none, the name would not stay
    inside ``models/`` or the file is too large."""
    name = Path(model.replace("\\", "/").lower()).with_suffix(suffix)
    if name.is_absolute() or ".." in name.parts:
        return None
    wanted = name.as_posix()
    try:
        archive = bsp.pakfile
        for info in archive.infolist():
            if info.filename.replace("\\", "/").lower() == wanted:
                if info.file_size > _MAX_PACKED_MODEL_BYTES:
                    return None
                return archive.read(info)
    except (OSError, ValueError, KeyError, NotImplementedError, zipfile.BadZipFile):
        return None
    return None


_PROP_PIECES_CACHE_LOCK: Final = threading.Lock()
_PROP_PIECES_CACHE_MAX: Final = 4096
_PROP_PIECES_CACHE: OrderedDict[tuple[str, str, int, int], list[ConvexPiece]] = OrderedDict()


def _loose_file_cache_key(kind: str, path: Path) -> tuple[str, str, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (kind, str(path.resolve()), st.st_mtime_ns, st.st_size)


def _physics_pieces(bsp: BSP, models_root: Path | None, model: str) -> list[ConvexPiece]:
    """The convex pieces of a model's ``.phy``: the loose file under ``models_root`` when there is one, else the
    one packed in the map; none when neither exists."""
    path = None if models_root is None else _physics_model(models_root, model)
    cache_key = None if path is None else _loose_file_cache_key("phy", path)
    if cache_key is not None:
        with _PROP_PIECES_CACHE_LOCK:
            cached = _PROP_PIECES_CACHE.get(cache_key)
            if cached is not None:
                _PROP_PIECES_CACHE.move_to_end(cache_key)
                return cached
    data = path.read_bytes() if path is not None else _packed_model(bsp, model, ".phy")
    if data is None:
        return []
    try:
        pieces = read_phy(data)
    except PhyError as error:
        raise PhyError(f"{path or model}: {error}") from error
    if cache_key is not None:
        with _PROP_PIECES_CACHE_LOCK:
            _PROP_PIECES_CACHE[cache_key] = pieces
            _PROP_PIECES_CACHE.move_to_end(cache_key)
            while len(_PROP_PIECES_CACHE) > _PROP_PIECES_CACHE_MAX:
                _PROP_PIECES_CACHE.popitem(last=False)
    return pieces


def _read_model(bsp: BSP, models_root: Path | None, model: str) -> Model | None:
    """A model's ``.mdl``: the loose file under ``models_root`` when there is one, else the one packed in the map;
    None when neither exists or srctools cannot read it."""
    path = None if models_root is None else _model_file(models_root, model, ".mdl")
    try:
        if path is not None:
            system: FileSystem = RawFileSystem(str(path.parent))
            name = path.name
        else:
            packed = _packed_model(bsp, model, ".mdl")
            if packed is None:
                return None
            system = ZipFileSystem("", bsp.pakfile)
            name = Path(model.replace("\\", "/").lower()).with_suffix(".mdl").as_posix()
        with system:
            return Model(system, system[name])
    except (OSError, ValueError, KeyError, struct.error):
        return None


def _hull_box(bsp: BSP, models_root: Path | None, model: str) -> list[ConvexPiece]:
    """The box of a model's hull (``hull_min`` to ``hull_max`` of its ``.mdl``) as one convex piece; none when its
    ``.mdl`` cannot be read (`_read_model`) or the box is empty."""
    path = None if models_root is None else _model_file(models_root, model, ".mdl")
    cache_key = None if path is None else _loose_file_cache_key("hull", path)
    if cache_key is not None:
        with _PROP_PIECES_CACHE_LOCK:
            cached = _PROP_PIECES_CACHE.get(cache_key)
            if cached is not None:
                _PROP_PIECES_CACHE.move_to_end(cache_key)
                return cached
    mdl = _read_model(bsp, models_root, model)
    if mdl is None:
        pieces: list[ConvexPiece] = []
    else:
        low = np.array(tuple(mdl.hull_min), dtype=np.float64)
        high = np.array(tuple(mdl.hull_max), dtype=np.float64)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and (high > low).all()):
            pieces = []
        else:
            corners = np.array(list(itertools.product(*zip(low, high, strict=True))), dtype=np.float64)
            hull = trimesh.convex.convex_hull(corners)
            pieces = [ConvexPiece(np.asarray(hull.vertices, np.float64), np.asarray(hull.faces, np.int64))]
    if cache_key is not None:
        with _PROP_PIECES_CACHE_LOCK:
            _PROP_PIECES_CACHE[cache_key] = pieces
            _PROP_PIECES_CACHE.move_to_end(cache_key)
            while len(_PROP_PIECES_CACHE) > _PROP_PIECES_CACHE_MAX:
                _PROP_PIECES_CACHE.popitem(last=False)
    return pieces


# Entities that place a model with a ``solid`` key: solid at the start of the round when the key is not 0.
_DYNAMIC_PROP_CLASSES = frozenset({"prop_dynamic", "prop_dynamic_override"})
# A closed rotating prop door blocks players where it stands: it collides as its model's physics shape.
_PROP_DOOR_CLASS = "prop_door_rotating"
_VPHYSICS_SOLIDITY = 6
# A ``prop_dynamic`` with this spawnflag starts with its collision off, whatever its ``solid`` key says (Source SDK
# 2013, ``SF_DYNAMICPROP_DISABLE_COLLISION``).
_STARTS_WITHOUT_COLLISION = 256
# The surface property of the models that are only the windows of a vehicle. Their materials are translucent.
_SEE_THROUGH_SURFACE = "vehicleglass"


def dynamic_props(bsp: BSP) -> list[StaticProp]:
    """The ``prop_dynamic`` and ``prop_dynamic_override`` entities as props placed where they stand at the start
    of the round, with their ``solid`` key as the solidity. A missing or malformed key means not solid, and so does the
    spawnflag that starts a prop without collision."""
    props = []
    for entity in bsp.ents.entities:
        classname = entity["classname", ""].lower()
        if (classname not in _DYNAMIC_PROP_CLASSES and classname != _PROP_DOOR_CLASS) or not entity["model", ""]:
            continue
        try:
            if classname == _PROP_DOOR_CLASS:
                solidity = _VPHYSICS_SOLIDITY
            elif int(entity["spawnflags", "0"].strip() or 0) & _STARTS_WITHOUT_COLLISION:
                solidity = 0
            else:
                solidity = int(entity["solid", "0"].strip() or 0)
        except ValueError:
            continue
        if solidity:
            scale = entity["modelscale", "1"].strip()
            try:
                factor = float(scale)
            except ValueError:
                factor = 1.0
            props.append(
                StaticProp(
                    entity["model"],
                    Vec.from_str(entity["origin", "0 0 0"]),
                    Angle.from_str(entity["angles", "0 0 0"]),
                    solidity=solidity,
                    scaling=factor if np.isfinite(factor) and factor > 0 else 1.0,
                )
            )
    return props


def static_prop_models(bsp: BSP, models_root: Path) -> list[Path]:
    """The ``.phy`` files that the map's solid static props read under
    ``models_root``, each once, sorted."""
    found: set[Path] = set()
    for prop in [*bsp.props, *dynamic_props(bsp)]:
        if prop.solidity:
            suffix = ".mdl" if prop.solidity == SOLID_BBOX else ".phy"
            path = _model_file(models_root, prop.model, suffix)
            if path is not None:
                found.add(path)
    return sorted(found)


def _solid_props(bsp: BSP, sky: SkyAreas) -> Iterator[StaticProp]:
    """The props of a map that stop players and rays, without those of its 3D skybox."""
    return (p for p in [*bsp.props, *dynamic_props(bsp)] if p.solidity and not sky.holds_point(p.origin))


def solid_prop_count(bsp: BSP) -> int:
    """How many solid props a map has, whether or not their models can be found."""
    return sum(1 for _ in _solid_props(bsp, sky_areas(bsp)))


_PROP_SHAPES_CACHE_LOCK: Final = threading.Lock()
_PROP_SHAPES_CACHE: weakref.WeakKeyDictionary[BSP, dict[str | None, dict[str, Any]]] = weakref.WeakKeyDictionary()


def prop_shapes(bsp: BSP, models_root: Path | None) -> dict[str, Any]:
    """The solid props of a map by what their models give: for the static props and for those of entities, how many have
    a ``shape``, how many a model without one (``no_shape``: the game lets everything through them too), and how many no
    model at all (``no_model``). ``missing`` names the models of the last kind with their numbers of props."""
    root_key = None if models_root is None else str(models_root.resolve())
    with _PROP_SHAPES_CACHE_LOCK:
        per_bsp = _PROP_SHAPES_CACHE.get(bsp)
        if per_bsp is not None and root_key in per_bsp:
            cached = per_bsp[root_key]
            return {
                "static": dict(cached["static"]),
                "entity": dict(cached["entity"]),
                "missing": dict(cached["missing"]),
            }
    shapes: dict[tuple[str, bool], str] = {}
    missing: dict[str, int] = {}
    sky = sky_areas(bsp)
    report: dict[str, Any] = {}
    for kind, props in (("static", bsp.props), ("entity", dynamic_props(bsp))):
        counts = dict.fromkeys(("shape", "no_shape", "no_model"), 0)
        for prop in props:
            if not prop.solidity or sky.holds_point(prop.origin):
                continue
            model = prop.model
            key = (model, prop.solidity == SOLID_BBOX)
            if key not in shapes:
                pieces = (_hull_box if key[1] else _physics_pieces)(bsp, models_root, model)
                if pieces:
                    shapes[key] = "shape"
                else:
                    known = (models_root is not None and _model_file(models_root, model, ".mdl") is not None) or (
                        _packed_model(bsp, model, ".mdl") is not None
                    )
                    shapes[key] = "no_shape" if known else "no_model"
            counts[shapes[key]] += 1
            if shapes[key] == "no_model":
                missing[model] = missing.get(model, 0) + 1
        report[kind] = counts
    result = {**report, "missing": dict(sorted(missing.items()))}
    with _PROP_SHAPES_CACHE_LOCK:
        per_bsp = _PROP_SHAPES_CACHE.get(bsp)
        if per_bsp is None:
            per_bsp = {}
            _PROP_SHAPES_CACHE[bsp] = per_bsp
        per_bsp[root_key] = {
            "static": dict(result["static"]),
            "entity": dict(result["entity"]),
            "missing": dict(result["missing"]),
        }
    return result


def _see_through_faces(
    bsp: BSP, models_root: Path | None, props: list[tuple[str, tuple[NDArray[np.float64], NDArray[np.int64]]]]
) -> NDArray[np.bool_]:
    """Which faces of the props (each with its model's name) are those of a vehicle's windows."""
    clear: dict[str, bool] = {}
    marks = []
    for model, (_, triangles) in props:
        if model not in clear:
            mdl = _read_model(bsp, models_root, model)
            clear[model] = mdl is not None and mdl.surfaceprop.casefold() == _SEE_THROUGH_SURFACE
        marks += [clear[model]] * len(triangles)
    return np.array(marks, dtype=np.bool_)


def static_prop_pieces(
    bsp: BSP, models_root: Path | None, models: list[str] | None = None
) -> Iterator[tuple[NDArray[np.float64], NDArray[np.int64]]]:
    """The convex pieces of a map's solid static props, placed in the world, in
    the lump's order; models are read under ``models_root`` (the directory
    holding ``models/``). Bounding-box props collide as the box of their
    model's hull; other props without a ``.phy`` are left out. ``models``, when
    given, gets the model name of each piece as it is yielded."""
    shapes: dict[tuple[str, bool], list[ConvexPiece]] = {}
    sky = sky_areas(bsp)
    for prop in _solid_props(bsp, sky):
        key = (prop.model, prop.solidity == SOLID_BBOX)
        if key not in shapes:
            shapes[key] = (
                _hull_box(bsp, models_root, prop.model) if key[1] else _physics_pieces(bsp, models_root, prop.model)
            )
        for piece in shapes[key]:
            if models is not None:
                models.append(prop.model)
            yield place_prop(prop, piece.points), piece.triangles


def _split_displacements(bsp: BSP, sky: SkyAreas) -> tuple[list[Displacement], list[Displacement]]:
    """The displacements outside the sky area that stop sight, and those a player only stands on."""
    sight, ground = [], []
    for disp in read_displacements(bsp):
        if sky.holds_box(disp.vertices.min(axis=0), disp.vertices.max(axis=0)):
            continue
        if not disp.flags & NO_RAY_COLLISION:
            sight.append(disp)
        elif not disp.flags & NO_HULL_COLLISION:
            ground.append(disp)
    return sight, ground


def _sight_materials(
    reader: MaterialReader,
    *,
    models_root: Path | None,
    world_faces: int,
    prop_counts: Sequence[tuple[str, int]],
    count: int,
) -> NDArray[np.uint8]:
    """The material code of each of `count` faces of a mesh: the `world_faces` of brushes and displacements, then
    the props (each with its model's name and face count), then unknown. The game gives every brush face and
    displacement the default surface property, whatever its material file says."""
    codes = [reader.default_code] * world_faces
    for model, face_count in prop_counts:
        codes += [reader.model_code(model, models_root)] * face_count
    materials = np.full(count, UNKNOWN, dtype=np.uint8)
    materials[: len(codes)] = codes
    return materials


_COLLISION_MESH_CACHE_LOCK: Final = threading.Lock()
_COLLISION_MESH_CACHE_MAX: Final = 2
_COLLISION_MESH_CACHE: OrderedDict[tuple[str, int, int, str | None, bool], CollisionMesh] = OrderedDict()
_FACE_MATERIALS_CACHE_MAX: Final = 4
_FACE_MATERIALS_CACHE: OrderedDict[tuple[tuple[str, int, int, str | None, bool], str], NDArray[np.uint8]] = (
    OrderedDict()
)


def _collision_mesh_cache_key(
    bsp_path: Path,
    models_root: Path | None,
    player_clip: bool,
) -> tuple[str, int, int, str | None, bool] | None:
    """Stable file-identity key for bounded in-process reuse of loaded collision mesh geometry."""
    try:
        st = bsp_path.stat()
    except OSError:
        return None
    return (
        str(bsp_path.resolve()),
        st.st_mtime_ns,
        st.st_size,
        None if models_root is None else str(models_root.resolve()),
        bool(player_clip),
    )


def _attach_materials(
    mesh: CollisionMesh,
    bsp_path: Path,
    models_root: Path | None,
    game_dir: Path,
    *,
    bsp: BSP | None = None,
    geom_key: tuple[str, int, int, str | None, bool] | None = None,
) -> CollisionMesh:
    """Return a shallow copy of `mesh` with `face_materials` resolved from `game_dir`, preserving geometry caches."""
    mat_key = None if geom_key is None else (geom_key, str(game_dir.resolve()))
    mats: NDArray[np.uint8] | None = None
    if mat_key is not None:
        with _COLLISION_MESH_CACHE_LOCK:
            mats = _FACE_MATERIALS_CACHE.get(mat_key)
            if mats is not None:
                _FACE_MATERIALS_CACHE.move_to_end(mat_key)
    if mats is None:
        layout = mesh._material_layout
        assert layout is not None
        world_faces, prop_counts = layout
        reader = MaterialReader(open_bsp(bsp_path) if bsp is None else bsp, game_dir)
        mats = _sight_materials(
            reader,
            models_root=models_root,
            world_faces=world_faces,
            prop_counts=prop_counts,
            count=len(mesh.faces),
        )
        if mat_key is not None:
            with _COLLISION_MESH_CACHE_LOCK:
                _FACE_MATERIALS_CACHE[mat_key] = mats
                _FACE_MATERIALS_CACHE.move_to_end(mat_key)
                while len(_FACE_MATERIALS_CACHE) > _FACE_MATERIALS_CACHE_MAX:
                    _FACE_MATERIALS_CACHE.popitem(last=False)
    out = copy.copy(mesh)
    out.face_materials = mats
    return out


def _build_collision_mesh(
    bsp_path: Path,
    models_root: Path | None = None,
    *,
    player_clip: bool = False,
    game_dir: Path | None = None,
    bsp: BSP | None = None,
) -> CollisionMesh:
    bsp = open_bsp(bsp_path) if bsp is None else bsp
    labelled = list(labelled_collision_brushes(bsp))
    b_verts, b_faces, brush_sides, b_glass, b_grate, b_pane = _brush_arrays(planes for _, planes in labelled)
    sources = [labelled[brush][0] for brush, _ in brush_sides]
    parts = [(b_verts, b_faces)]
    sky = sky_areas(bsp)
    sight_disps, ground = _split_displacements(bsp, sky)
    ground_disps = [(disp.vertices, disp.triangles()) for disp in ground]
    sight_disp_parts = [(disp.vertices, disp.triangles()) for disp in sight_disps]
    parts += sight_disp_parts
    sources += ["displacement"] * sum(len(tris) for _, tris in sight_disp_parts)
    world_face_count = sum(len(f) for _, f in parts)
    sheets = len(b_faces), world_face_count
    prop_models: list[str] = []
    props = []
    if models_root is not None or _packs_models(bsp):
        props = list(static_prop_pieces(bsp, models_root, prop_models))
    prop_face_count = sum(len(tris) for _, tris in props)
    solid_face_count = world_face_count + prop_face_count
    sources += ["static_prop"] * prop_face_count
    clips = list(ground_disps)
    sources += ["displacement_no_ray"] * sum(len(tris) for _, tris in ground_disps)
    if player_clip:
        clip_v, clip_f, _, _, _, _ = _brush_arrays(collision_brushes(bsp, BSPContents.PLAYER_CLIP, BLOCKING_CONTENTS))
        clips.append((clip_v, clip_f))
        sources += ["player_clip"] * len(clip_f)
        for label, planes in labelled_collision_brushes(bsp, floor_only=True):
            mov_v, mov_f, _, _, _, _ = _brush_arrays([planes])
            clips.append((mov_v, mov_f))
            sources += [label] * len(mov_f)
    merged_verts, merged_faces = _merge_arrays(parts + props + clips)
    count = len(merged_faces)
    prop_faces = np.zeros(count, dtype=np.bool_)
    prop_faces[world_face_count:solid_face_count] = True
    clip_faces = np.zeros(count, dtype=np.bool_)
    clip_faces[solid_face_count:] = True
    sheet_faces = np.zeros(count, dtype=np.bool_)
    sheet_faces[sheets[0] : sheets[1]] = True
    ground_faces = sum(len(tris) for _, tris in ground_disps)
    sheet_faces[solid_face_count : solid_face_count + ground_faces] = True
    no_floor_faces = np.zeros(count, dtype=np.bool_)
    start = sheets[0]
    for disp in sight_disps:
        end = start + len(disp.triangles())
        no_floor_faces[start:end] = bool(disp.flags & NO_HULL_COLLISION)
        start = end
    named_props = list(zip(prop_models, props, strict=True))
    glass_faces = np.pad(np.asarray(b_glass, dtype=np.bool_), (0, count - len(brush_sides)))
    glass_faces[world_face_count:solid_face_count] = _see_through_faces(bsp, models_root, named_props)
    mesh = CollisionMesh(
        merged_verts,
        merged_faces,
        prop_faces,
        clip_faces,
        sheet_faces,
        no_floor_faces=no_floor_faces,
        glass_faces=glass_faces,
        grate_faces=np.pad(np.asarray(b_grate, dtype=np.bool_), (0, count - len(brush_sides))),
        pane_faces=np.pad(np.asarray(b_pane, dtype=np.bool_), (0, count - len(brush_sides))),
        face_materials=None
        if game_dir is None
        else _sight_materials(
            MaterialReader(bsp, game_dir),
            models_root=models_root,
            world_faces=world_face_count,
            prop_counts=[(model, len(tris)) for model, (_, tris) in named_props],
            count=count,
        ),
    )
    mesh.face_sources = np.array(sources, dtype=np.str_)
    mesh._material_layout = (world_face_count, tuple((model, len(tris)) for model, (_, tris) in named_props))
    return mesh


def load_collision_mesh(
    bsp_path: Path,
    models_root: Path | None = None,
    *,
    player_clip: bool = False,
    game_dir: Path | None = None,
    bsp: BSP | None = None,
) -> CollisionMesh:
    """The collision mesh of a compiled map (see the module docstring for what it holds).

    ``models_root`` is the folder that holds the ``models/`` tree that static
    props name (their names start with ``models/``); without it props are left
    out. With ``player_clip``, the player clip brushes that do not block sight
    are added after everything else and marked in ``clip_faces``: players stand
    on them (a clip ramp over stairs), but sight passes through them. ``game_dir`` is the game install, whose
    files give the material codes; without it every face is unknown, and a folder with no surface properties
    raises ``MaterialError``."""
    geom_key = _collision_mesh_cache_key(bsp_path, models_root, player_clip)
    base_mesh: CollisionMesh | None = None
    if geom_key is not None:
        with _COLLISION_MESH_CACHE_LOCK:
            base_mesh = _COLLISION_MESH_CACHE.get(geom_key)
            if base_mesh is not None:
                _COLLISION_MESH_CACHE.move_to_end(geom_key)
    if base_mesh is None:
        base_mesh = _build_collision_mesh(bsp_path, models_root, player_clip=player_clip, game_dir=None, bsp=bsp)
        if geom_key is not None:
            with _COLLISION_MESH_CACHE_LOCK:
                _COLLISION_MESH_CACHE[geom_key] = base_mesh
                _COLLISION_MESH_CACHE.move_to_end(geom_key)
                while len(_COLLISION_MESH_CACHE) > _COLLISION_MESH_CACHE_MAX:
                    _COLLISION_MESH_CACHE.popitem(last=False)
    if game_dir is not None:
        return _attach_materials(base_mesh, bsp_path, models_root, game_dir, bsp=bsp, geom_key=geom_key)
    return copy.copy(base_mesh) if geom_key is not None else base_mesh


def _materials(codes: ArrayLike | None, count: int) -> NDArray[np.uint8]:
    """One material code per face, all unknown when `codes` is None."""
    if codes is None:
        return np.full(count, UNKNOWN, dtype=np.uint8)
    values = np.asarray(codes).reshape(-1)
    if len(values) != count:
        raise ValueError("face_materials needs one entry per face")
    if not np.isin(values, [UNKNOWN, *NAMES]).all():
        raise ValueError("face_materials holds a code that names no material")
    return values.astype(np.uint8)


def _marks(marks: ArrayLike | None, count: int, name: str) -> NDArray[np.bool_]:
    """One flag per face, all false when `marks` is None."""
    if marks is None:
        return np.zeros(count, dtype=np.bool_)
    flags = np.asarray(marks, dtype=np.bool_).reshape(-1)
    if len(flags) != count:
        raise ValueError(f"{name} needs one entry per face")
    return flags


# What a ray stands for. World brushes, props and displacements stop each of these, and player clip stops none. A view
# passes glass and grates, a blast passes grates, and a thrown grenade passes neither.
Stops = Literal["view", "blast", "grenade"]


class Hits(NamedTuple):
    """Where each of N segments first meets the mesh. Without a hit the point is the end of the segment, the normal is 0
    and the material is unknown."""

    hit: NDArray[np.bool_]
    points: NDArray[np.float64]
    normals: NDArray[np.float64]  # unit normals of the faces, turned against the segments
    materials: NDArray[np.uint8]
    pane: NDArray[np.bool_]  # whether the face is one of a pane that breaks
    inside: NDArray[np.bool_]  # whether the segment meets the face from inside the solid


# Openings are kept by square world cells of this side (units), each of 8 x 8 columns at half units, where every
# grid of a height field has its points.
OPENING_CELL: Final = 8
# A gap between two solids lower than this (units) is not kept.
_OPENING_GAP: Final = 1.0
# Kept interval ends are multiples of this (units), rounded into the gap.
OPENING_STEP: Final = 1.0 / 32.0


def _cell_keys(cells: NDArray[np.int64]) -> NDArray[np.int64]:
    keys: NDArray[np.int64] = cells[:, 0] * (1 << 32) + cells[:, 1]
    return keys


@dataclass(frozen=True)
class Openings:
    """The vertical intervals that are empty of every solid, in the columns where a height field of a mesh holds a
    solid that is not there (a brush with a side that the export left out, a prop that a line grazes). A row says that
    the columns of its cell that `mask` marks are empty from `low` to `high`: bit 8a + b is the column at
    (8i + a + 0.5, 8j + b + 0.5) of cell (i, j). `clip` rows are for a mover, to whom player clip is solid, the others
    for a view. The rows are sorted by `keys`, `clip` rows apart."""

    keys: NDArray[np.int64]
    low: NDArray[np.float32]
    high: NDArray[np.float32]
    mask: NDArray[np.uint64]
    clip: NDArray[np.bool_]

    @functools.cached_property
    def _cells(self) -> NDArray[np.int64]:
        """The key of each cell with intervals, once."""
        cells: NDArray[np.int64] = np.unique(self.keys)
        return cells

    @functools.cached_property
    def _rows(self) -> dict[bool, tuple[NDArray[np.int64], NDArray[np.int64]]]:
        """The rows for a mover (True) and for a view, and their keys."""
        return {clip: (rows := np.flatnonzero(self.clip == clip), self.keys[rows]) for clip in (False, True)}

    def over(self, xy: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Which of N places lie in a cell with intervals."""
        keys, wanted = self._cells, _cell_keys(np.floor(xy / OPENING_CELL).astype(np.int64))
        if not len(keys):
            return np.zeros(len(xy), np.bool_)
        found: NDArray[np.bool_] = keys[np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)] == wanted
        return found

    def of(
        self, xy: NDArray[np.float64], *, clip: bool
    ) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
        """The intervals at each of N places: the place, the bottom and the top of each. A place off the half units has
        none."""
        rows, keys = self._rows[clip]
        cell = np.floor(xy / OPENING_CELL).astype(np.int64)
        inner = xy - cell * OPENING_CELL - 0.5
        wanted = _cell_keys(cell)
        first = np.searchsorted(keys, wanted, side="left")
        count = np.searchsorted(keys, wanted, side="right") - first
        count[(inner != np.round(inner)).any(axis=1)] = 0
        place = np.repeat(np.arange(len(xy)), count)
        row = rows[first[place] + np.arange(len(place)) - np.repeat(np.cumsum(count) - count, count)]
        bit = (inner[place, 0] * OPENING_CELL + inner[place, 1]).astype(np.uint64)
        here = (self.mask[row] >> bit) & np.uint64(1) != 0
        place, row = place[here], row[here]
        return place, self.low[row].astype(np.float64), self.high[row].astype(np.float64)


class Solid(NamedTuple):
    """A convex solid: the normals and the distances of its planes, and its bounds."""

    normals: NDArray[np.float64]
    dists: NDArray[np.float64]
    low: NDArray[np.float64]
    high: NDArray[np.float64]


def brush_solid(brush: BrushPlanes) -> Solid | None:
    """The solid of a brush, or None when its planes do not close a volume."""
    box = _brush_box(brush)
    return None if box is None else Solid(brush.normals, brush.dists, *box)


type Spans = tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]


def _cell_grid(cells: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Compact 2D lookup table mapping cell coordinates `(x, y)` to their index in `cells` (-1 where absent)."""
    base = cells.min(axis=0)
    at = np.full(cells.max(axis=0) - base + 1, -1, np.int64)
    at[tuple((cells - base).T)] = np.arange(len(cells))
    return base, at


def _col_z_sort_key(col: NDArray[np.int64], z_val: NDArray[np.float64]) -> NDArray[np.uint64]:
    """Order-preserving 64-bit sort key packing 24-bit column index and top 40 IEEE-754 bits of `z_val`."""
    bits = np.ascontiguousarray(z_val, dtype=np.float64).view(np.uint64)
    z_ord = np.where((bits >> np.uint64(63)).astype(np.bool_), ~bits, bits ^ np.uint64(1 << 63))
    return (col.astype(np.uint64) << np.uint64(40)) | (z_ord >> np.uint64(24))


def _merge_spans(spans: Spans) -> Spans:
    """Merge overlapping or touching spans in each column into disjoint sorted intervals."""
    col, lo, hi = spans
    n = len(col)
    if n <= 1:
        return spans
    if int(col.max()) < (1 << 24):
        key = _col_z_sort_key(col, lo)
        order = np.argsort(key, kind="quicksort")
        sk = key[order]
        lo_s = lo[order]
        if np.any((sk[1:] == sk[:-1]) & (lo_s[1:] < lo_s[:-1])):
            order = np.lexsort((lo, col))
            lo_s = lo[order]
        col, lo, hi = col[order], lo_s, hi[order]
    else:
        order = np.lexsort((lo, col))
        col, lo, hi = col[order], lo[order], hi[order]
    same = col[1:] == col[:-1]
    if not np.any(same & (lo[1:] <= hi[:-1])):
        return col, lo, hi
    # Only columns with >=2 spans can overlap; compute segmented running max top via prefix doubling.
    multi = np.zeros(n, np.bool_)
    multi[:-1] |= same
    multi[1:] |= same
    m_idx = np.flatnonzero(multi)
    m_col = col[m_idx]
    m_top = hi[m_idx].copy()
    step = 1
    m = len(m_idx)
    while step < m:
        same_step = m_col[step:] == m_col[:-step]
        if not np.any(same_step):
            break
        np.maximum(m_top[step:], np.where(same_step, m_top[:-step], -np.inf), out=m_top[step:])
        step <<= 1
    top = hi.copy()
    top[m_idx] = m_top
    fresh = np.ones(n, np.bool_)
    fresh[1:] = (~same) | (lo[1:] > top[:-1])
    at = np.flatnonzero(fresh)
    return col[at], lo[at], np.maximum.reduceat(hi, at)


def _is_axis_box(
    normals: NDArray[np.float64], dists: NDArray[np.float64], low: NDArray[np.float64], high: NDArray[np.float64]
) -> bool:
    """Whether `normals`/`dists` are purely axis-aligned planes already bounded by `[low, high]`."""
    if normals.shape != (6, 3):
        return False
    abs_n = np.abs(normals)
    if int(np.count_nonzero(abs_n > 1e-9)) != 6:
        return False
    axes = np.argmax(abs_n, axis=1)
    vals = normals[np.arange(6), axes]
    expected = np.where(vals > 0, high[axes] * vals, low[axes] * vals)
    return bool(np.all(np.abs(dists - expected) <= 1e-6 * np.abs(vals)))


def _solid_near_cells(
    at: NDArray[np.int64],
    base: NDArray[np.int64],
    at_max: NDArray[np.int64],
    low: NDArray[np.float64],
    high: NDArray[np.float64],
    *,
    is_box: bool,
    shift: NDArray[np.float64] | None,
    exclude_self: bool,
) -> NDArray[np.int64]:
    """Indices into `cells` overlapping one solid's shifted XY footprint (excluding interior core for shifted boxes)."""
    lo_xy = low[:2] if shift is None else low[:2] + shift
    hi_xy = high[:2] if shift is None else high[:2] + shift
    first = np.maximum(np.floor(lo_xy / OPENING_CELL).astype(np.int64) - base, 0)
    last = np.minimum(np.floor(hi_xy / OPENING_CELL).astype(np.int64) - base, at_max)
    if (last < first).any():
        return np.zeros(0, np.int64)
    sub = at[first[0] : last[0] + 1, first[1] : last[1] + 1]
    if is_box and exclude_self and shift is not None:
        core_lo = np.maximum(np.floor(low[:2] / OPENING_CELL).astype(np.int64) - base + 1, first)
        core_hi = np.minimum(np.floor(high[:2] / OPENING_CELL).astype(np.int64) - base - 1, last)
        if (core_lo <= core_hi).all():
            sub = sub.copy()
            sub[
                core_lo[0] - first[0] : core_hi[0] - first[0] + 1,
                core_lo[1] - first[1] : core_hi[1] - first[1] + 1,
            ] = -1
    near = sub.ravel()
    return near[near >= 0]


def _solid_z_bounds(
    solid: Solid,
    column: NDArray[np.int64],
    xy: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]] | None:
    """Clip candidate `(column, xy)` points against a non-axis-box solid's planes."""
    normals, dists, low, high = solid
    nz = normals[:, 2]
    vert = np.abs(nz) <= 1e-9
    if vert.any():
        ok = (xy @ normals[vert, :2].T <= dists[vert] + _PLANE_EPSILON).all(axis=1)
        if not ok.any():
            return None
        column, xy = column[ok], xy[ok]
    bottom = np.full(len(xy), low[2], dtype=np.float64)
    top = np.full(len(xy), high[2], dtype=np.float64)
    up = nz > 1e-9
    if up.any():
        cand_top = (dists[up] + _PLANE_EPSILON - xy @ normals[up, :2].T) / nz[up]
        np.minimum(top, cand_top.min(axis=1), out=top)
    dn = nz < -1e-9
    if dn.any():
        cand_bot = (dists[dn] + _PLANE_EPSILON - xy @ normals[dn, :2].T) / nz[dn]
        np.maximum(bottom, cand_bot.max(axis=1), out=bottom)
    full = top > bottom
    return (column[full], bottom[full], top[full]) if full.any() else None


def solid_spans(
    solids: Sequence[Solid],
    cells: NDArray[np.int64],
    offsets: NDArray[np.float64],
    *,
    _grid: tuple[NDArray[np.int64], NDArray[np.int64]] | None = None,
    _shift: NDArray[np.float64] | None = None,
    _exclude_self: bool = False,
) -> Spans:
    """Where columns of `cells` (N x 2, world cells of `OPENING_CELL`) meet the convex `solids`: the column, the bottom
    and the top of each meeting. Each cell has a column at each of `offsets` (K x 2) from its low corner."""
    if not len(cells) or not solids:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    base, at = _cell_grid(cells) if _grid is None else _grid
    at_max = np.array(at.shape, dtype=np.int64) - 1
    k_off = len(offsets)
    off_idx = np.arange(k_off, dtype=np.int64)
    eval_offsets = offsets if _shift is None else offsets - _shift
    columns: list[NDArray[np.int64]] = []
    lows: list[NDArray[np.float64]] = []
    highs: list[NDArray[np.float64]] = []
    for solid in solids:
        normals, dists, low, high = solid
        is_box = _is_axis_box(normals, dists, low, high)
        near = _solid_near_cells(at, base, at_max, low, high, is_box=is_box, shift=_shift, exclude_self=_exclude_self)
        if not len(near):
            continue
        column = (near[:, None] * k_off + off_idx).ravel()
        xy = (cells[near][:, None] * OPENING_CELL + eval_offsets[None]).reshape(-1, 2)
        keep = ((xy >= low[:2]) & (xy <= high[:2])).all(axis=1)
        if not keep.any():
            continue
        if is_box:
            if _exclude_self and _shift is not None:
                orig_xy = xy[keep] + _shift
                outside_self = ~((orig_xy >= low[:2]) & (orig_xy <= high[:2])).all(axis=1)
                if not outside_self.any():
                    continue
                column = column[keep][outside_self]
            else:
                column = column[keep]
            if high[2] > low[2]:
                columns.append(column)
                lows.append(np.full(len(column), low[2], dtype=np.float64))
                highs.append(np.full(len(column), high[2], dtype=np.float64))
            continue
        clipped = _solid_z_bounds(solid, column[keep], xy[keep])
        if clipped is not None:
            columns.append(clipped[0])
            lows.append(clipped[1])
            highs.append(clipped[2])
    if not columns:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    return np.concatenate(columns), np.concatenate(lows), np.concatenate(highs)


def _f32_order_bits(values: NDArray[np.float32]) -> NDArray[np.uint32]:
    """Order-preserving unsigned 32-bit key for IEEE-754 float32 values."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return np.where((bits >> np.uint32(31)).astype(np.bool_), ~bits, bits ^ np.uint32(1 << 31))


def _empty_rows(
    spans: Spans, count: int, *, merged: bool = False
) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint64]]:
    """The empty intervals that `spans` leave in the 64 columns of each of `count` cells: rows of cell, low, high and
    mask."""
    column, low, high = spans if merged else _merge_spans(spans)
    start = np.ones(len(column), np.bool_)
    start[1:] = column[1:] != column[:-1]
    end = np.ones(len(column), np.bool_)
    end[:-1] = start[1:]
    total = count * OPENING_CELL**2
    bare = np.ones(total, np.bool_)
    bare[column] = False
    between = np.flatnonzero(~start)
    gap_column = np.concatenate([column[start], column[between], column[end], np.flatnonzero(bare)])
    gap_low = np.concatenate(
        [np.full(start.sum(), -np.inf), high[between - 1], high[end], np.full(bare.sum(), -np.inf)]
    )
    gap_high = np.concatenate([low[start], low[between], np.full(end.sum() + bare.sum(), np.inf)])
    gap_low = np.ceil(gap_low / OPENING_STEP) * OPENING_STEP
    gap_high = np.floor(gap_high / OPENING_STEP) * OPENING_STEP
    keep = gap_high - gap_low >= _OPENING_GAP
    cell, inner = np.divmod(gap_column[keep], OPENING_CELL**2)
    gap_low, gap_high = gap_low[keep].astype(np.float32), gap_high[keep].astype(np.float32)
    if not len(cell):
        return cell, gap_low, gap_high, np.zeros(0, np.uint64)
    if count < (1 << 16):
        lo_ord = _f32_order_bits(gap_low).astype(np.uint64)
        hi_ord = _f32_order_bits(gap_high).astype(np.uint64)
        key = (
            (cell.astype(np.uint64) << np.uint64(48))
            | ((lo_ord >> np.uint64(8)) << np.uint64(24))
            | (hi_ord >> np.uint64(8))
        )
        order = np.argsort(key, kind="quicksort")
        cell_s = cell[order]
        gl = gap_low[order]
        gh = gap_high[order]
        same_cell = cell_s[1:] == cell_s[:-1]
        if np.any(same_cell & ((gl[1:] < gl[:-1]) | ((gl[1:] == gl[:-1]) & (gh[1:] < gh[:-1])))):
            order = np.lexsort((gap_high, gap_low, cell))
            cell_s, gl, gh = cell[order], gap_low[order], gap_high[order]
        cell, inner, gap_low, gap_high = cell_s, inner[order], gl, gh
    else:
        order = np.lexsort((gap_high, gap_low, cell))
        cell, inner, gap_low, gap_high = cell[order], inner[order], gap_low[order], gap_high[order]
    new = np.ones(len(cell), np.bool_)
    new[1:] = (cell[1:] != cell[:-1]) | (gap_low[1:] != gap_low[:-1]) | (gap_high[1:] != gap_high[:-1])
    first = np.flatnonzero(new)
    mask = np.bitwise_or.reduceat(np.left_shift(np.uint64(1), inner.astype(np.uint64)), first)
    return cell[first], gap_low[first], gap_high[first], mask


def both_spans(one: Spans, other: Spans) -> Spans:
    """The spans of two sets of solids in the same columns."""
    return np.concatenate([one[0], other[0]]), np.concatenate([one[1], other[1]]), np.concatenate([one[2], other[2]])


# A gap between two solids is no opening when both lie within this of a column, on opposite sides of it (units).
_CRACK: Final = 1.0
# The ways in which a crack is looked for: across both axes and both diagonals.
_ACROSS: Final = np.array([[1.0, 0.0], [0.0, 1.0], [np.sqrt(0.5), np.sqrt(0.5)], [np.sqrt(0.5), -np.sqrt(0.5)]])


def _moved(solid: Solid, by: NDArray[np.float64]) -> Solid:
    """`solid` moved sideways (`by`: x, y)."""
    way = np.array([by[0], by[1], 0.0])
    return Solid(solid.normals, solid.dists + solid.normals @ way, solid.low + way, solid.high + way)


def _shared_spans_lookup(one: Spans, column: NDArray[np.int64]) -> tuple[Spans, NDArray[np.int64], NDArray[np.int64]]:
    """Find per-element `(first, count)` in sorted `column` for `one`, using O(N) bincount when compact."""
    max_c = int(column[-1])
    if max_c >= (1 << 20):
        first = np.searchsorted(column, one[0])
        return one, first, np.searchsorted(column, one[0], side="right") - first
    counts = np.bincount(column, minlength=max_c + 1)
    starts = np.empty(max_c + 1, np.int64)
    starts[0] = 0
    if max_c > 0:
        np.cumsum(counts[:-1], out=starts[1:])
    one_c = one[0]
    in_b = (one_c >= 0) & (one_c <= max_c)
    filtered = one if np.all(in_b) else (one_c[in_b], one[1][in_b], one[2][in_b])
    return filtered, starts[filtered[0]], counts[filtered[0]]


def _shared_spans_multi(
    one: Spans,
    low: NDArray[np.float64],
    high: NDArray[np.float64],
    first: NDArray[np.int64],
    count: NDArray[np.int64],
) -> Spans:
    """Intersect `one` against sorted `(low, high)` when some columns have >1 span in `other`."""
    one_c, one_lo, one_hi = one
    parts_c: list[NDArray[np.int64]] = []
    parts_lo: list[NDArray[np.float64]] = []
    parts_hi: list[NDArray[np.float64]] = []
    one_m = count == 1
    if np.any(one_m):
        o_i = np.flatnonzero(one_m)
        t_i = first[o_i]
        b1, t1 = np.maximum(one_lo[o_i], low[t_i]), np.minimum(one_hi[o_i], high[t_i])
        f1 = t1 > b1
        if np.any(f1):
            parts_c.append(one_c[o_i[f1]])
            parts_lo.append(b1[f1])
            parts_hi.append(t1[f1])
    m_i = np.flatnonzero(count > 1)
    if len(m_i):
        m_cnt, m_first = count[m_i], first[m_i]
        mine_local = np.repeat(np.arange(len(m_i), dtype=np.intp), m_cnt)
        starts_m = np.empty(len(m_cnt), np.int64)
        starts_m[0] = 0
        if len(m_cnt) > 1:
            np.cumsum(m_cnt[:-1], out=starts_m[1:])
        theirs = np.arange(len(mine_local), dtype=np.int64) - np.repeat(starts_m, m_cnt) + m_first[mine_local]
        orig_m = m_i[mine_local]
        b2, t2 = np.maximum(one_lo[orig_m], low[theirs]), np.minimum(one_hi[orig_m], high[theirs])
        f2 = t2 > b2
        if np.any(f2):
            parts_c.append(one_c[orig_m[f2]])
            parts_lo.append(b2[f2])
            parts_hi.append(t2[f2])
    if not parts_c:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    if len(parts_c) == 1:
        return parts_c[0], parts_lo[0], parts_hi[0]
    return np.concatenate(parts_c), np.concatenate(parts_lo), np.concatenate(parts_hi)


def _shared_spans(one: Spans, other: Spans, *, other_sorted: bool = False) -> Spans:
    """The heights that both `one` and `other` fill in the same column."""
    empty = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
    if not len(one[0]) or not len(other[0]):
        return empty
    if not other_sorted and len(other[0]) > len(one[0]):
        one, other = other, one
    if other_sorted:
        column, low, high = other
    else:
        order = np.argsort(other[0], kind="quicksort")
        column, low, high = other[0][order], other[1][order], other[2][order]
    one_f, first, count = _shared_spans_lookup(one, column)
    max_cnt = int(count.max()) if len(count) else 0
    if max_cnt == 0:
        return empty
    if max_cnt > 1:
        return _shared_spans_multi(one_f, low, high, first, count)
    one_c, one_lo, one_hi = one_f
    o_i = np.flatnonzero(count == 1)
    t_i = first[o_i]
    bottom, top = np.maximum(one_lo[o_i], low[t_i]), np.minimum(one_hi[o_i], high[t_i])
    full = top > bottom
    return one_c[o_i[full]], bottom[full], top[full]


def crack_spans(
    view: Sequence[Solid],
    clips: Sequence[Solid],
    cells: NDArray[np.int64],
    offsets: NDArray[np.float64],
    *,
    _grid: tuple[NDArray[np.int64], NDArray[np.int64]] | None = None,
    _exclude_self: bool = False,
) -> tuple[Spans, Spans]:
    """Where columns (as in `solid_spans`) stand in a crack: solids lie within `_CRACK` on two opposite sides. Two
    pieces of one wall rarely touch exactly, and a column down between them meets neither. First the cracks among the
    solids of `view`, then those among all solids."""
    nothing: Spans = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
    if not len(cells):
        return nothing, nothing
    reach = np.concatenate([cells - 1, cells + 1])
    view, clips = solids_over(view, reach), solids_over(clips, reach)
    if not view and not clips:
        return nothing, nothing
    grid = _cell_grid(cells) if _grid is None else _grid
    seen_parts: list[Spans] = []
    every_parts: list[Spans] = []
    has_clips = bool(clips)
    for way in _ACROSS * _CRACK:
        ahead = _merge_spans(solid_spans(view, cells, offsets, _grid=grid, _shift=way, _exclude_self=_exclude_self))
        behind = _merge_spans(solid_spans(view, cells, offsets, _grid=grid, _shift=-way, _exclude_self=_exclude_self))
        shared_view = _shared_spans(ahead, behind, other_sorted=True)
        if len(shared_view[0]):
            seen_parts.append(shared_view)
        if has_clips:
            clip_ahead = solid_spans(clips, cells, offsets, _grid=grid, _shift=way, _exclude_self=_exclude_self)
            clip_behind = solid_spans(clips, cells, offsets, _grid=grid, _shift=-way, _exclude_self=_exclude_self)
            if len(clip_ahead[0]) or len(clip_behind[0]):
                all_ahead = _merge_spans(both_spans(ahead, clip_ahead)) if len(clip_ahead[0]) else ahead
                all_behind = _merge_spans(both_spans(behind, clip_behind)) if len(clip_behind[0]) else behind
                shared_all = _shared_spans(all_ahead, all_behind, other_sorted=True)
                if len(shared_all[0]):
                    every_parts.append(shared_all)
            elif len(shared_view[0]):
                every_parts.append(shared_view)
    seen = (
        _merge_spans(
            (
                np.concatenate([p[0] for p in seen_parts]),
                np.concatenate([p[1] for p in seen_parts]),
                np.concatenate([p[2] for p in seen_parts]),
            )
        )
        if seen_parts
        else nothing
    )
    if not has_clips:
        return seen, seen
    every = (
        _merge_spans(
            (
                np.concatenate([p[0] for p in every_parts]),
                np.concatenate([p[1] for p in every_parts]),
                np.concatenate([p[2] for p in every_parts]),
            )
        )
        if every_parts
        else nothing
    )
    return seen, every


# The cells whose openings are found at a time: each has 64 columns, and every solid over a column takes a row there.
_OPENING_PART: Final = 2048
# Coarse 2D tile side (in world cells) used to group cells spatially before chunking into `_OPENING_PART`.
_OPENING_TILE: Final = 128


def solids_over(solids: Sequence[Solid], cells: NDArray[np.int64]) -> list[Solid]:
    """Those of `solids` whose bounds reach the ground that `cells` lie in."""
    if not solids or not len(cells):
        return []
    lo_x, lo_y = (cells.min(axis=0) * OPENING_CELL).tolist()
    hi_x, hi_y = ((cells.max(axis=0) + 1) * OPENING_CELL).tolist()
    return [
        solid
        for solid in solids
        if solid.high[0] >= lo_x and solid.high[1] >= lo_y and solid.low[0] <= hi_x and solid.low[1] <= hi_y
    ]


type _OpeningRows = dict[bool, tuple[NDArray[Any], ...]]
type _TwoSolids = tuple[Sequence[Solid] | SolidIndex, Sequence[Solid] | SolidIndex]


def _each(
    work: Callable[[_TwoSolids, NDArray[np.int64]], _OpeningRows], parts: Sequence[NDArray[np.int64]], given: _TwoSolids
) -> Iterable[_OpeningRows]:
    return (work(given, part) for part in parts)


def _spatial_cell_parts(cells: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    """Group `cells` into spatially compact 2D tile chunks of at most `_OPENING_PART` cells each."""
    tile = np.floor_divide(cells, _OPENING_TILE)
    # Sort by (tile_x, tile_y, cell_key) so cells inside each tile stay in canonical `_cell_keys` order.
    order = np.lexsort((_cell_keys(cells), tile[:, 1], tile[:, 0]))
    sorted_cells = cells[order]
    sorted_tile = tile[order]
    fresh = np.ones(len(sorted_cells), np.bool_)
    fresh[1:] = (sorted_tile[1:, 0] != sorted_tile[:-1, 0]) | (sorted_tile[1:, 1] != sorted_tile[:-1, 1])
    starts = np.flatnonzero(fresh)
    ends = np.concatenate([starts[1:], [len(sorted_cells)]])
    parts: list[NDArray[np.int64]] = []
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        for first in range(s, e, _OPENING_PART):
            parts.append(sorted_cells[first : min(first + _OPENING_PART, e)])
    return parts


def openings_among(
    view: Sequence[Solid],
    clips: Sequence[Solid],
    cells: NDArray[np.int64],
    each: Callable[..., Iterable[_OpeningRows]] = _each,
    *,
    indexed: tuple[SolidIndex, SolidIndex] | None = None,
) -> Openings:
    """The `Openings` of `cells` (N x 2, world cells of `OPENING_CELL`) among the convex solids that stop a view
    (`view`) and, for a mover, also those of player clip (`clips`). A column is a vertical line: a hull is stopped by a
    solid beside an open column through the columns of that solid, which its footprint also covers. A crack between two
    solids is no opening (`crack_spans`). `each(work, parts, solids)` gives `work(solids, part)` of every part in
    order: this process, one after another, unless the caller shares them out."""
    cells = np.asarray(cells, np.int64).reshape(-1, 2)
    if not len(cells):
        empty = np.zeros(0, np.float32)
        return Openings(np.zeros(0, np.int64), empty, empty, np.zeros(0, np.uint64), np.zeros(0, np.bool_))
    solids_indexed = (SolidIndex(view), SolidIndex(clips)) if indexed is None else indexed
    from mapgen.sim._cuda_openings import openings_among_cuda  # noqa: PLC0415

    cuda_result = openings_among_cuda(solids_indexed[0], solids_indexed[1], cells)
    if cuda_result is not None:
        return cuda_result
    parts = _spatial_cell_parts(cells)
    rows = list(each(_opening_rows, parts, solids_indexed))
    # Those of a view first, then those of a mover, each sorted by cell key (preserving per-cell interval order).
    cols_by_clip: list[tuple[NDArray[Any], ...]] = []
    for clip in (False, True):
        merged_cols = tuple(np.concatenate([part[clip][i] for part in rows]) for i in range(5))
        keys = merged_cols[0]
        if len(keys) > 1 and np.any(keys[1:] < keys[:-1]):
            order = np.argsort(keys, kind="stable")
            merged_cols = tuple(col[order] for col in merged_cols)
        cols_by_clip.append(merged_cols)
    return Openings(*(np.concatenate(column) for column in zip(*cols_by_clip, strict=True)))


def _opening_rows(solids: _TwoSolids, part: NDArray[np.int64]) -> _OpeningRows:
    """The rows of `Openings` of the cells `part`, those of a view (False) and those of a mover (True)."""
    v_idx = solids[0] if isinstance(solids[0], SolidIndex) else SolidIndex(solids[0])
    c_idx = solids[1] if isinstance(solids[1], SolidIndex) else SolidIndex(solids[1])
    return opening_rows_indexed(
        v_idx,
        c_idx,
        part,
        cell_grid_fn=_cell_grid,
        merge_spans_fn=_merge_spans,
        shared_spans_fn=_shared_spans,
        both_spans_fn=both_spans,
        empty_rows_fn=_empty_rows,
        cell_keys_fn=_cell_keys,
    )


def _prop_piece_hull(piece: ConvexPiece) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None:
    """Model-space ``(hull_verts, normals, dists)`` for one convex prop piece, or None if degenerate."""
    points = piece.points[np.unique(piece.triangles)]
    try:
        hull = ConvexHull(points)
    except QhullError:
        return None
    faces = np.unique(hull.equations.round(9), axis=0)
    return points[hull.vertices], faces[:, :3], -faces[:, 3]


def _place_prop_solid(
    prop: StaticProp,
    hull_data: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    piece: ConvexPiece,
) -> Solid | None:
    """Transform a cached model-space convex hull to a world-space ``Solid`` without recomputing ``ConvexHull``."""
    hull_verts, n_local, d_local = hull_data
    scale = prop.scaling
    factors = (
        np.array(tuple(scale), dtype=np.float64) if isinstance(scale, Vec) else np.full(3, scale, dtype=np.float64)
    )
    if not bool(np.all(factors > 0.0)):
        placed = place_prop(prop, piece.points[np.unique(piece.triangles)])
        try:
            faces = np.unique(ConvexHull(placed).equations.round(9), axis=0)
        except QhullError:
            return None
        return Solid(faces[:, :3], -faces[:, 3], placed.min(axis=0), placed.max(axis=0))
    rot = _rotation(Matrix.from_angle(prop.angles))
    origin = np.array(tuple(prop.origin), dtype=np.float64)
    placed_verts = (hull_verts * factors) @ rot + origin
    n_raw = (n_local / factors) @ rot
    norms = np.linalg.norm(n_raw, axis=1)
    valid = norms > 1e-12
    n_world = n_raw[valid] / norms[valid, None]
    d_world = (d_local[valid] / norms[valid]) + n_world @ origin
    return Solid(n_world, d_world, placed_verts.min(axis=0), placed_verts.max(axis=0))


def map_solids(bsp: BSP, models_root: Path | None) -> tuple[list[Solid], list[Solid]]:
    """The convex solids of a map, as `load_collision_mesh` takes them: the brushes and prop pieces that stop a view,
    and what stops only a mover."""
    view: list[Solid | None] = [brush_solid(planes) for planes in collision_brushes(bsp)]
    if models_root is not None or _packs_models(bsp):
        shapes: dict[
            tuple[str, bool],
            list[tuple[ConvexPiece, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None]],
        ] = {}
        sky = sky_areas(bsp)
        for prop in _solid_props(bsp, sky):
            key = (prop.model, prop.solidity == SOLID_BBOX)
            if key not in shapes:
                pieces = (
                    _hull_box(bsp, models_root, prop.model) if key[1] else _physics_pieces(bsp, models_root, prop.model)
                )
                shapes[key] = [(piece, _prop_piece_hull(piece)) for piece in pieces]
            for piece, hull_data in shapes[key]:
                if hull_data is None:
                    continue
                solid = _place_prop_solid(prop, hull_data, piece)
                if solid is not None:
                    view.append(solid)
    clips = [brush_solid(p) for p in collision_brushes(bsp, BSPContents.PLAYER_CLIP, BLOCKING_CONTENTS)]
    clips += [brush_solid(p) for _, p in labelled_collision_brushes(bsp, floor_only=True)]
    return [s for s in view if s is not None], [s for s in clips if s is not None]


class CollisionMesh:
    """A triangle mesh of the world's sight-blocking geometry, with segment visibility tests.

    `face_sources`, set by `load_collision_mesh` only, names the source of each face (`world`, the class of a brush
    entity, `displacement`, `displacement_no_ray`, `static_prop` or `player_clip`)."""

    face_sources: NDArray[np.str_] | None = None
    _material_layout: tuple[int, tuple[tuple[str, int], ...]] | None = None
    # What a height field may open of a solid that it holds (`mapgen.sim.hullfield`); None: nothing.
    openings: Openings | None = None
    # The corners (area x 4 x 3, in the order of the nav file) of the areas that a player walks: where a height field
    # has more floors than places, those under an area stay. None: not known.
    walked: NDArray[np.float64] | None = None

    def __init__(
        self,
        vertices: ArrayLike,
        faces: ArrayLike,
        prop_faces: ArrayLike | None = None,
        clip_faces: ArrayLike | None = None,
        sheet_faces: ArrayLike | None = None,
        *,
        no_floor_faces: ArrayLike | None = None,
        glass_faces: ArrayLike | None = None,
        grate_faces: ArrayLike | None = None,
        pane_faces: ArrayLike | None = None,
        face_materials: ArrayLike | None = None,
    ) -> None:
        """`prop_faces` marks, per face, the faces that come from static props (none when left out);
        `clip_faces` the faces of player clip, which a player stands on but which do not block sight (none when
        left out). `inside_solid` uses every face but those; `floor_below` uses every face.
        `sheet_faces` marks the faces of displacements: open surfaces, wound either way, where every other face
        bounds a closed solid and faces out of it. `inside_solid` leaves them out.
        `no_floor_faces` marks faces that stop sight but that a player falls through: `floor_below` skips them.
        `glass_faces` marks glass and `grate_faces` marks fences and grates: sight passes both (`see_through_faces`),
        a blast passes a grate and no glass (`open_many`), and everything else finds them solid.
        `pane_faces` marks the glass that a round breaks.
        `face_materials` holds a material code per face (``mapgen.geometry.materials``), unknown when left out."""
        self.vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        self.prop_faces = _marks(prop_faces, len(self.faces), "prop_faces")
        self.clip_faces = _marks(clip_faces, len(self.faces), "clip_faces")
        self.sheet_faces = _marks(sheet_faces, len(self.faces), "sheet_faces")
        self.no_floor_faces = _marks(no_floor_faces, len(self.faces), "no_floor_faces")
        self.glass_faces = _marks(glass_faces, len(self.faces), "glass_faces")
        self.grate_faces = _marks(grate_faces, len(self.faces), "grate_faces")
        self.pane_faces = _marks(pane_faces, len(self.faces), "pane_faces")
        self.see_through_faces = self.glass_faces | self.grate_faces
        self.face_materials = _materials(face_materials, len(self.faces))
        self._sight_faces = self.faces[~self.clip_faces & ~self.see_through_faces]
        self._embree_cache: dict[str, Any] = {}
        self._gpu_intersector: Any = None
        self._ground_gpu_intersector: Any = None
        self._inside_gpu_intersector: dict[bool, Any] = {}
        self._inside_casters: dict[tuple[int, bool], tuple[_Side, _Side]] = {}
        self._inside_bounds_cache: dict[bool, tuple[NDArray[np.float64], NDArray[np.float64]] | None] = {}
        self._mesh_triangles: Any = None
        self._geom_arrays = (
            self.vertices,
            self.faces,
            self.no_floor_faces,
            self.clip_faces,
            self.sheet_faces,
            self.see_through_faces,
        )
        self._shared_triangles: list[Any] = []
        ground_faces = self.faces[~self.no_floor_faces]
        self._ground_faces = ground_faces
        self._ground_same_as_sight: bool = not (
            self.clip_faces.any() or self.no_floor_faces.any() or self.see_through_faces.any()
        )

    @property
    def _mesh(self) -> trimesh.Trimesh:
        """Lazily build and cache the sight `trimesh.Trimesh` (creating it also initializes its pyembree raycaster)."""
        if "mesh" not in self._embree_cache:
            with _EMBREE_LOCK:
                if "mesh" not in self._embree_cache:
                    self._embree_cache["mesh"] = trimesh.Trimesh(
                        self.vertices, self._sight_faces, process=False, validate=False
                    )
        return self._embree_cache["mesh"]

    @property
    def _intersector(self) -> Any:
        """Lazily build and cache the CPU pyembree intersector for sight faces."""
        if "sight" not in self._embree_cache:
            with _EMBREE_LOCK:
                if "sight" not in self._embree_cache:
                    if len(self._sight_faces):
                        mesh = self._mesh
                        ray = getattr(mesh, "ray", None)
                        self._embree_cache["sight"] = (
                            ray
                            if isinstance(ray, _PYEMBREE_INTERSECTOR)
                            else trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
                        )
                    else:
                        self._embree_cache["sight"] = None
        return self._embree_cache["sight"]

    @_intersector.setter
    def _intersector(self, value: Any) -> None:
        self._embree_cache["sight"] = value

    @property
    def _ground_intersector(self) -> Any:
        """Lazily build and cache the CPU pyembree intersector for ground/walkable faces."""
        if "ground" not in self._embree_cache:
            with _EMBREE_LOCK:
                if "ground" not in self._embree_cache:
                    if self._ground_same_as_sight:
                        self._embree_cache["ground"] = self._intersector
                    elif len(self._ground_faces):
                        ground = trimesh.Trimesh(self.vertices, self._ground_faces, process=False, validate=False)
                        ray = getattr(ground, "ray", None)
                        self._embree_cache["ground"] = (
                            ray
                            if isinstance(ray, _PYEMBREE_INTERSECTOR)
                            else trimesh.ray.ray_pyembree.RayMeshIntersector(ground)
                        )
                    else:
                        self._embree_cache["ground"] = None
        return self._embree_cache["ground"]

    @_ground_intersector.setter
    def _ground_intersector(self, value: Any) -> None:
        self._embree_cache["ground"] = value

    def visible(self, a: ArrayLike, b: ArrayLike) -> bool:
        """Whether the segment from a to b crosses no part of the mesh that stops a view."""
        return bool(self.visible_many(np.stack([np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)]))[0])

    def inside_solid(self, points: ArrayLike) -> NDArray[np.bool_]:
        """For an array of N points, whether each lies inside a closed part of the mesh.

        A point is inside when the first face a ray from it meets is seen from
        behind (the faces wind counter-clockwise seen from outside). Where two
        solids touch, the ray goes on into the second. Two rays in unrelated
        directions must agree, so a ray that grazes an edge does not decide
        alone. A point in two solids that overlap can still read as outside."""
        return self._inside_hits(points)[0]

    def inside_solid_faces(self, points: ArrayLike) -> NDArray[np.int64]:
        """For an array of N points, the index in `faces` of the face that the first ray of `inside_solid` meets
        from behind, -1 for a point that is not inside."""
        return self._inside_hits(points)[1]

    def solid_faces(self, points: ArrayLike) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """What stops a player at each of N points: `inside_solid_faces`, and the same for the closed solids of
        player clip alone (`clip_faces`)."""
        return self._inside_hits(points)[1], self._inside_hits(points, clip=True)[1]

    def _inside_bounds(self, *, clip: bool) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Axis-aligned bounding box of all closed solid faces (or clip closed solids when `clip` is True), or None."""
        if clip not in self._inside_bounds_cache:
            with _INSIDE_LOCK:
                if clip not in self._inside_bounds_cache:
                    faces = np.flatnonzero((self.clip_faces if clip else ~self.clip_faces) & ~self.sheet_faces)
                    if len(faces) == 0:
                        self._inside_bounds_cache[clip] = None
                    else:
                        v = self.vertices[self.faces[faces]]
                        self._inside_bounds_cache[clip] = (v.min(axis=(0, 1)), v.max(axis=(0, 1)))
        return self._inside_bounds_cache[clip]

    def _inside_hits_cpu(
        self, pts: NDArray[np.float64], *, clip: bool = False
    ) -> tuple[NDArray[np.bool_], NDArray[np.int64]]:
        first = np.full(len(pts), -1, dtype=np.int64)
        if len(pts) == 0:
            return first >= 0, first
        bounds = self._inside_bounds(clip=clip)
        if bounds is None:
            return first >= 0, first
        lo, hi = bounds
        left = np.flatnonzero(((pts >= lo - _TOUCHING) & (pts <= hi + _TOUCHING)).all(axis=1))
        for n in range(len(_INSIDE_DIRECTIONS)):
            if len(left) == 0:
                break
            leaves = self._leaves_solid(pts[left], n, clip=clip)
            if n == 0:
                first[left] = leaves
            else:
                first[left[leaves < 0]] = -1
            left = left[leaves >= 0]
        return first >= 0, first

    def _inside_hits(self, points: ArrayLike, *, clip: bool = False) -> tuple[NDArray[np.bool_], NDArray[np.int64]]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        first = np.full(len(pts), -1, dtype=np.int64)
        if len(pts) == 0:
            return first >= 0, first
        bounds = self._inside_bounds(clip=clip)
        if bounds is None:
            return first >= 0, first
        if self._use_gpu_inside(len(pts), clip=clip):
            intersector = self._get_inside_gpu_intersector(clip=clip)
            if intersector is not None:
                faces, borderline = intersector.inside_solid_faces(
                    pts,
                    _INSIDE_DIRECTIONS,
                    touching=_TOUCHING,
                    most_touching=_MOST_TOUCHING,
                    return_borderline=True,
                )
                if borderline.any():
                    need = np.flatnonzero(borderline)
                    faces[need] = self._inside_hits_cpu(pts[need], clip=clip)[1]
                return faces >= 0, faces
            return first >= 0, first
        return self._inside_hits_cpu(pts, clip=clip)

    def _leaves_solid(self, points: NDArray[np.float64], n: int, *, clip: bool) -> NDArray[np.int64]:
        """For each point, the face through which the ray in direction `n` of `_INSIDE_DIRECTIONS` leaves the solid
        around the point; -1 when it starts in no solid. Where two solids touch, the ray leaves one and enters the next
        at one place. It then goes on behind that place, so the order of the two faces does not matter."""
        direction = _INSIDE_DIRECTIONS[n]
        sides = self._inside_sides(n, clip=clip)
        face = np.full(len(points), -1, dtype=np.int64)
        start, at = points.copy(), np.arange(len(points))
        for _ in range(_MOST_TOUCHING):
            if len(at) == 0:
                break
            (out, out_face), (into, _) = (self._first_along(side, start[at], direction) for side in sides)
            touches = (out <= into + _TOUCHING) & (into <= out + _TOUCHING) & np.isfinite(out)
            inside = out < into - _TOUCHING
            fresh = (inside | touches) & (face[at] < 0)
            face[at[fresh]] = out_face[fresh]
            face[at[~inside & ~touches]] = -1
            start[at[touches]] += (out[touches] + 2 * _TOUCHING)[:, None] * direction
            at = at[touches]
        face[at] = -1
        return face

    def _inside_sides(self, n: int, *, clip: bool) -> tuple[_Side, _Side]:
        """The faces of the closed solids (of player clip alone with `clip`) that a ray in direction `n` leaves a solid
        by, and those it enters one by."""
        if (n, clip) not in self._inside_casters:
            with _INSIDE_LOCK:
                if (n, clip) not in self._inside_casters:
                    # Displacements are open sheets wound either way, so they say nothing of which side is inside.
                    faces = np.flatnonzero((self.clip_faces if clip else ~self.clip_faces) & ~self.sheet_faces)
                    v = self.vertices[self.faces[faces]]
                    normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
                    along = normals @ _INSIDE_DIRECTIONS[n]

                    def side(keep: NDArray[np.bool_]) -> _Side:
                        if not keep.any():
                            return None, faces[keep], normals[keep], along[keep]
                        part = trimesh.Trimesh(self.vertices, self.faces[faces[keep]], process=False, validate=False)
                        ray = getattr(part, "ray", None)
                        caster = (
                            ray
                            if isinstance(ray, _PYEMBREE_INTERSECTOR)
                            else trimesh.ray.ray_pyembree.RayMeshIntersector(part)
                        )
                        return (
                            caster,
                            faces[keep],
                            normals[keep],
                            along[keep],
                        )

                    self._inside_casters[n, clip] = side(along > 0), side(along < 0)
        return self._inside_casters[n, clip]

    def _use_gpu_inside(self, point_count: int, *, clip: bool | None = None) -> bool:
        """Whether GPU BVH traversal (native CUDA NVRTC or JAX) should handle an inside-solid query."""
        raw = os.environ.get("MAPGEN_GPU_RAYTRACE", "").strip().lower()
        if point_count == 0 or raw in ("0", "false", "off", "no"):
            return False
        cached = (
            (clip in self._inside_gpu_intersector and self._inside_gpu_intersector[clip] is not None)
            if clip is not None
            else any(v is not None for v in self._inside_gpu_intersector.values())
        )
        try:
            from mapgen.sim._cuda_raytrace import cuda_raytrace_available  # noqa: PLC0415

            if cuda_raytrace_available():
                return cached or point_count >= 1024 or raw in ("1", "true", "on", "yes")
        except ImportError:
            pass
        try:
            from mapgen.sim.gpu_raytrace import gpu_raytrace_enabled, gpu_raytrace_mode  # noqa: PLC0415
        except ImportError:
            return False
        if gpu_raytrace_mode() == "on":
            return True
        return (cached or point_count >= 1024) and gpu_raytrace_enabled(ray_count=None)

    def _get_inside_gpu_intersector(self, *, clip: bool) -> Any:
        """Lazily build and cache at most 2 static GPU BVH intersectors (``clip=False`` and ``clip=True``)."""
        if clip not in self._inside_gpu_intersector:
            with _GPU_LOCK:
                if clip not in self._inside_gpu_intersector:
                    faces = np.flatnonzero((self.clip_faces if clip else ~self.clip_faces) & ~self.sheet_faces)
                    if len(faces) == 0:
                        self._inside_gpu_intersector[clip] = None
                    else:
                        from mapgen.sim._cuda_raytrace import CudaRayIntersector, cuda_raytrace_available  # noqa: PLC0415

                        if cuda_raytrace_available():
                            self._inside_gpu_intersector[clip] = CudaRayIntersector(
                                self.vertices, self.faces[faces], face_ids=faces.astype(np.int32)
                            )
                        else:
                            from mapgen.sim.gpu_raytrace import JaxRayIntersector  # noqa: PLC0415

                            self._inside_gpu_intersector[clip] = JaxRayIntersector(
                                self.vertices, self.faces[faces], face_ids=faces.astype(np.int32)
                            )
        return self._inside_gpu_intersector[clip]

    def warm_inside_casters(self, *, clip: bool = True) -> None:
        """Build inside-solid accelerators once on the calling thread before parallel worker queries."""
        use_gpu = self._use_gpu_inside(65_536)
        for is_clip in (False, True) if clip else (False,):
            self._inside_bounds(clip=is_clip)
            if use_gpu:
                self._get_inside_gpu_intersector(clip=is_clip)
            else:
                for n in range(len(_INSIDE_DIRECTIONS)):
                    self._inside_sides(n, clip=is_clip)

    def _first_along(
        self, side: _Side, points: NDArray[np.float64], direction: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """How far from each point the first face of `side` lies in `direction` (inf: none), and which face it is."""
        caster, faces, normals, along = side
        away, face = np.full(len(points), np.inf), np.full(len(points), -1, dtype=np.int64)
        if caster is None:
            return away, face
        met = caster.intersects_first(points, np.broadcast_to(direction, points.shape))
        hit = met >= 0
        met = met[hit]
        face[hit] = faces[met]
        corner = self.vertices[self.faces[face[hit], 0]]
        away[hit] = ((corner - points[hit]) * normals[met]).sum(axis=1) / along[met]
        return away, face

    def floor_below(self, points: ArrayLike) -> NDArray[np.float64]:
        """For an array of N points, the height of the first surface straight below each (the point's own height
        when it is on one), NaN where there is none."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        result = np.full(len(pts), np.nan)
        if len(self._ground_faces) == 0 or len(pts) == 0:
            return result
        down = np.broadcast_to(np.array([0.0, 0.0, -1.0]), pts.shape)
        if self._use_gpu_ground(len(pts)):
            face_idx, borderline = self._get_ground_gpu_intersector().intersects_first(
                pts, down, return_borderline=True
            )
            hit = (face_idx >= 0) & ~borderline
            if hit.any():
                tris = self.vertices[self._ground_faces[face_idx[hit]]]
                v0 = tris[:, 0]
                normals = np.cross(tris[:, 1] - v0, tris[:, 2] - v0)
                nz = normals[:, 2]
                valid = np.abs(nz) > 1e-12
                hit_rows = np.flatnonzero(hit)[valid]
                if len(hit_rows):
                    v0_v = v0[valid]
                    n_v = normals[valid]
                    p_v = pts[hit_rows]
                    result[hit_rows] = (
                        v0_v[:, 2]
                        - (n_v[:, 0] * (p_v[:, 0] - v0_v[:, 0]) + n_v[:, 1] * (p_v[:, 1] - v0_v[:, 1])) / nz[valid]
                    )
            if borderline.any():
                need = np.flatnonzero(borderline)
                intersector = self._ground_intersector
                if intersector is not None:
                    _, sub_rays, locations = intersector.intersects_id(
                        pts[need], down[need], multiple_hits=False, return_locations=True
                    )
                    result[need[sub_rays]] = locations[:, 2]
            return result
        intersector = self._ground_intersector
        if intersector is None:
            return result
        _, rays, locations = intersector.intersects_id(pts, down, multiple_hits=False, return_locations=True)
        result[rays] = locations[:, 2]
        return result

    def _use_gpu_rays(self, ray_count: int, *, cached: bool = False) -> bool:
        """Whether batched GPU BVH raytracing (native CUDA NVRTC or JAX) should handle ``ray_count`` rays."""
        raw = os.environ.get("MAPGEN_GPU_RAYTRACE", "").strip().lower()
        if ray_count == 0 or raw in ("0", "false", "off", "no"):
            return False
        try:
            from mapgen.sim._cuda_raytrace import cuda_raytrace_available  # noqa: PLC0415

            if cuda_raytrace_available():
                return raw in ("1", "true", "on", "yes") or ray_count >= (256 if cached else 1024)
        except ImportError:
            pass
        try:
            from mapgen.sim.gpu_raytrace import gpu_raytrace_enabled, gpu_raytrace_mode  # noqa: PLC0415
        except ImportError:
            return False
        if cached and gpu_raytrace_mode() == "auto" and ray_count >= 1024:
            return gpu_raytrace_enabled(ray_count=None)
        return gpu_raytrace_enabled(ray_count=ray_count)

    def _use_gpu_sight(self, ray_count: int) -> bool:
        """Whether batched GPU BVH raytracing should handle a sight query of ``ray_count`` rays."""
        if len(self._sight_faces) == 0:
            return False
        return self._use_gpu_rays(ray_count, cached=self._gpu_intersector is not None)

    def _use_gpu_ground(self, ray_count: int) -> bool:
        """Whether batched GPU BVH raytracing should handle a ground/walkable query of ``ray_count`` rays."""
        if len(self._ground_faces) == 0:
            return False
        return self._use_gpu_rays(ray_count, cached=self._ground_gpu_intersector is not None)

    def _get_gpu_intersector(self) -> Any:
        """Lazily build and cache the device-resident BVH intersector for sight faces."""
        with _GPU_LOCK:
            if self._gpu_intersector is None:
                from mapgen.sim._cuda_raytrace import CudaRayIntersector, cuda_raytrace_available  # noqa: PLC0415

                if cuda_raytrace_available():
                    self._gpu_intersector = CudaRayIntersector(self.vertices, self._sight_faces)
                else:
                    from mapgen.sim.gpu_raytrace import JaxRayIntersector  # noqa: PLC0415

                    self._gpu_intersector = JaxRayIntersector(self.vertices, self._sight_faces)
            return self._gpu_intersector

    def _get_ground_gpu_intersector(self) -> Any:
        """Lazily build and cache the device-resident BVH intersector for ground/walkable faces."""
        if self._ground_same_as_sight:
            return self._get_gpu_intersector()
        with _GPU_LOCK:
            if self._ground_gpu_intersector is None:
                from mapgen.sim._cuda_raytrace import CudaRayIntersector, cuda_raytrace_available  # noqa: PLC0415

                if cuda_raytrace_available():
                    self._ground_gpu_intersector = CudaRayIntersector(self.vertices, self._ground_faces)
                else:
                    from mapgen.sim.gpu_raytrace import JaxRayIntersector  # noqa: PLC0415

                    self._ground_gpu_intersector = JaxRayIntersector(self.vertices, self._ground_faces)
            return self._ground_gpu_intersector

    def visible_many(self, segments: ArrayLike) -> NDArray[np.bool_]:
        """For an array of N segments (shape (N, 2, 3): start and end), whether each is `visible`."""
        pairs = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
        if self._use_gpu_sight(len(pairs)):
            result, borderline = self._get_gpu_intersector().visible_many(pairs, return_borderline=True)
            if borderline.any():
                need = np.flatnonzero(borderline)
                result[need] = self._clear_many(pairs[need], self._intersector)
            return result
        return self._clear_many(pairs, self._intersector)

    def pair_visible_many(self, points: ArrayLike, src_idx: ArrayLike, dst_idx: ArrayLike) -> NDArray[np.bool_]:
        """For area sample points ``(A, S, 3)`` and index pairs ``(src_idx, dst_idx)`` of length P, return
        whether each pair has at least one clear sight segment between any sample of src and any sample of dst."""
        pts = np.asarray(points, dtype=np.float64)
        src = np.asarray(src_idx, dtype=np.intp).reshape(-1)
        dst = np.asarray(dst_idx, dtype=np.intp).reshape(-1)
        if len(src) == 0:
            return np.zeros(0, dtype=np.bool_)
        if len(self._sight_faces) == 0:
            return np.ones(len(src), dtype=np.bool_)
        samples = pts.shape[1]
        if self._use_gpu_sight(len(src) * samples * samples):
            clear, borderline = self._get_gpu_intersector().pair_visible_many(pts, src, dst)
            if borderline.any():
                need = np.flatnonzero(borderline)
                segments = np.empty((len(need), samples, samples, 2, 3), dtype=np.float64)
                segments[:, :, :, 0] = pts[src[need]][:, :, None, :]
                segments[:, :, :, 1] = pts[dst[need]][:, None, :, :]
                clear[need] = (
                    self._clear_many(segments.reshape(-1, 2, 3), self._intersector).reshape(len(need), -1).any(axis=1)
                )
            return clear
        segments = np.empty((len(src), samples, samples, 2, 3), dtype=np.float64)
        segments[:, :, :, 0] = pts[src][:, :, None, :]
        segments[:, :, :, 1] = pts[dst][:, None, :, :]
        return np.asarray(
            self._clear_many(segments.reshape(-1, 2, 3), self._intersector).reshape(len(src), -1).any(axis=1),
            dtype=np.bool_,
        )

    def open_many(self, segments: ArrayLike, what: Stops) -> NDArray[np.bool_]:
        """For an array of N segments (shape (N, 2, 3)), whether each crosses no part of the mesh that stops `what`."""
        return self._clear_many(segments, self._caster(what)[0])

    @functools.cached_property
    def _casters(self) -> dict[str, tuple[Any, NDArray[np.int64]]]:
        """What `_caster` built so far."""
        return {}

    def _caster(self, what: Stops) -> tuple[Any, NDArray[np.int64]]:
        """The ray caster of the faces that stop `what`, and the index in `faces` of each of its faces."""
        if what not in self._casters:
            passes = {
                "view": self.see_through_faces,
                "blast": self.grate_faces,
                "grenade": np.zeros(len(self.faces), dtype=np.bool_),
            }[what]
            own = np.flatnonzero(~self.clip_faces & ~passes)
            if len(own) == len(self._sight_faces):
                caster = self._intersector
            elif len(own):
                part = trimesh.Trimesh(self.vertices, self.faces[own], process=False, validate=False)
                ray = getattr(part, "ray", None)
                caster = (
                    ray if isinstance(ray, _PYEMBREE_INTERSECTOR) else trimesh.ray.ray_pyembree.RayMeshIntersector(part)
                )
            else:
                caster = None
            self._casters[what] = (caster, own)
        return self._casters[what]

    def first_hits(self, segments: ArrayLike, what: Stops = "grenade") -> Hits:
        """Where each of N segments (shape (N, 2, 3)) first meets a face that stops `what`."""
        pairs = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
        count = len(pairs)
        found = Hits(
            np.zeros(count, dtype=np.bool_),
            pairs[:, 1].copy(),
            np.zeros((count, 3)),
            np.full(count, UNKNOWN, dtype=np.uint8),
            np.zeros(count, dtype=np.bool_),
            np.zeros(count, dtype=np.bool_),
        )
        deltas = pairs[:, 1] - pairs[:, 0]
        lengths = np.linalg.norm(deltas, axis=1)
        rays = np.flatnonzero(lengths > 0)
        caster, own = self._caster(what)
        if caster is None or not len(rays):
            return found
        ways = deltas[rays] / lengths[rays, None]
        faces, of, places = caster.intersects_id(pairs[rays, 0], ways, multiple_hits=False, return_locations=True)
        near = np.einsum("ij,ij->i", places - pairs[rays[of], 0], ways[of]) <= lengths[rays[of]]
        faces, of, places = own[faces[near]], of[near], places[near]
        rows = rays[of]
        corners = self.vertices[self.faces[faces]]
        across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)
        along = np.einsum("ij,ij->i", across, ways[of])
        found.hit[rows], found.points[rows] = True, places
        found.normals[rows] = across * -np.sign(along)[:, None]
        found.materials[rows] = self.face_materials[faces]
        found.pane[rows], found.inside[rows] = self.pane_faces[faces], along > 0
        return found

    def walkable(self, a: ArrayLike, b: ArrayLike) -> bool:
        """Whether a player can move along the segment from a to b without meeting a wall: like `visible`, but
        player clip and glass block it too, and a surface a player falls through (a no-hull displacement) does not."""
        return bool(self.walkable_many(np.stack([np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)]))[0])

    def walkable_many(self, segments: ArrayLike) -> NDArray[np.bool_]:
        """For an array of N segments (shape (N, 2, 3)), whether each is `walkable`."""
        pairs = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
        if self._use_gpu_ground(len(pairs)):
            result, borderline = self._get_ground_gpu_intersector().visible_many(pairs, return_borderline=True)
            if borderline.any():
                need = np.flatnonzero(borderline)
                result[need] = self._clear_many(pairs[need], self._ground_intersector)
            return result
        return self._clear_many(pairs, self._ground_intersector)

    def _clear_many(self, segments: ArrayLike, intersector: Any) -> NDArray[np.bool_]:
        pairs = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
        starts, ends = pairs[:, 0], pairs[:, 1]
        deltas = ends - starts
        lengths = np.linalg.norm(deltas, axis=1)
        result = np.ones(len(pairs), dtype=np.bool_)
        cast = lengths > 2 * _RAY_EPSILON
        if intersector is None or not cast.any():
            return result
        rays = np.flatnonzero(cast)
        directions = deltas[rays] / lengths[rays, None]
        origins = starts[rays] + directions * _RAY_EPSILON
        _, hit_rays, locations = intersector.intersects_id(
            origins, directions, multiple_hits=False, return_locations=True
        )
        if len(hit_rays):
            distances = np.einsum("ij,ij->i", locations - origins[hit_rays], directions[hit_rays])
            blocked = distances < lengths[rays[hit_rays]] - 2 * _RAY_EPSILON
            result[rays[hit_rays[blocked]]] = False
        return result
