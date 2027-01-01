"""Mesh triangle, vertical hit, and layer-scan builders for `mapgen.sim.hullfield`."""

from __future__ import annotations

import gc
import itertools
import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, Final, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from mapgen.geometry._openings_fast import SolidIndex, solid_spans_indexed
from mapgen.geometry.collision import (
    OPENING_CELL,
    OPENING_STEP,
    CollisionMesh,
    Openings,
    Solid,
    Spans,
    _cell_keys,
    both_spans,
    crack_spans,
    solid_spans,
    solids_over,
)
from mapgen.sim.mapparts import in_parts
from mapgen.workerpool import trim_heap

HULL_HALF_WIDTH: Final = 17.0
# Hull heights by stance, in the order of `mapgen.sim.jaxmotor.STANCES` (stand, crouch, prone).
STANCE_HEIGHTS: Final = (75.0, 49.0, 24.0)
# The engine's step size (sv_stepsize): the highest rise a walk takes without a jump.
STEP_HEIGHT: Final = 18.0
# The engine stops a hull this far (units) from a surface (`DIST_EPSILON`), so a gap as high as the body is too low.
CLEARANCE: Final = 1.0 / 32.0
# Floors per cell: the walkable surfaces one over another (a floor, a landing over it, a roof).
LAYERS: Final = 4
# Grid spacing of the field, units: under half the hull, so the footprint spans whole cells.
CELL: Final = 8.0
# A surface is walkable when its normal is this near vertical (the engine's 0.7 floor limit).
WALKABLE_NZ: Final = 0.7
# The field reaches this far past the region's areas, units.
PAD: Final = 64.0
# The material code of a solid whose material is not known. A round stops at it.
UNKNOWN_MATERIAL: Final = 0
# Free height above the highest floor of a cell (nothing over it).
OPEN: Final = 1e4
# Two hits closer than this (units) are one surface: the two faces of a thin brush.
_SAME: Final = 1.0
# A face whose normal is this near horizontal is a wall: a vertical line only grazes it.
_WALL_NZ: Final = 1e-2
# A face whose shadow on the ground is narrower than this (units), in its narrowest direction, is a wall too:
# the export's rounding leaves the faces of a vertical riser a few thousandths of a unit off the plumb, with a
# normal that points up or down.
_SLIVER_SPAN: Final = 0.01
# A face this near horizontal is flat: a thin one is widened to a cell (`_vertical_hits`).
_FLAT_NZ: Final = 0.999


@dataclass(frozen=True)
class MeshTriangles:
    """A mesh's triangles (faces x 3 x 3), their bounds, which are displacement sheets and, when they are
    known, their material codes: gathered once, so the many fields over one mesh do not each gather and bound
    every face of it. `mesh` answers whether a point is inside one of its solids; without it no line starts inside
    one. `clip` is whether player clip counts as solid there. `sight` holds the faces that stop a view: without
    player clip, and with every displacement that stops a ray, also those the mover walks through."""

    tri: npt.NDArray[np.float64]
    lo: npt.NDArray[np.float64]
    hi: npt.NDArray[np.float64]
    sheet: npt.NDArray[np.bool_]
    material: npt.NDArray[np.uint8] | None = None
    mesh: CollisionMesh | None = None
    clip: bool = True
    sight: MeshTriangles | None = None
    # How narrow the flat side that each triangle is part of is, seen from above (`_side_widths`); None: not known.
    width: npt.NDArray[np.float64] | None = None
    # Which faces of `mesh` these triangles are; None: all that bound a solid.
    own: npt.NDArray[np.bool_] | None = None
    # Precomputed unit z-normals, non-wall triangle indices/bounds, and sheet indices (None: computed on demand).
    nz: npt.NDArray[np.float64] | None = None
    non_wall_ids: npt.NDArray[np.int64] | None = None
    non_wall_lo: npt.NDArray[np.float64] | None = None
    non_wall_hi: npt.NDArray[np.float64] | None = None
    sheet_ids: npt.NDArray[np.int64] | None = None

    @cached_property
    def upright(self) -> _UprightFaces:
        """The faces that `_thin_walls` cuts, worked out on the first call. Not a field, so `replace` does not carry
        it to other triangles."""
        return _upright_faces(self)

    @cached_property
    def _upright_sheet_cache(
        self,
    ) -> dict[float, tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
        """Per-cell cache of upright displacement sheet `(ids, lo_xy, hi_xy)`. Not a field, so `replace` resets it."""
        return {}

    @cached_property
    def _gpu_cache(self) -> dict[Any, Any]:
        """Once-per-mesh GPU VRAM cache for static non-wall triangles, upright faces, and upright sheets.
        Not a dataclass field, so `replace` resets it and GC of `MeshTriangles` frees all device buffers."""
        return {}

    @cached_property
    def _field_cache(self) -> dict[Any, Any]:
        """Bounded per-mesh cache for whole-map fields and CPU tile fields across export passes.
        Not a dataclass field, so `replace` resets it when `openings`/`walked` change and GC frees it."""
        return {}


class _UprightFaces(NamedTuple):
    """The faces too steep to stand on that are no displacement: their rows in the mesh's triangles (ascending), their
    normals and their bounds seen from above."""

    ids: npt.NDArray[np.int64]
    normal: npt.NDArray[np.float64]
    lo: npt.NDArray[np.float64]
    hi: npt.NDArray[np.float64]


# Faces whose normals are worked out in one block (`_upright_faces`).
_NORMAL_BLOCK: Final = 1 << 16


def _upright_faces(triangles: MeshTriangles) -> _UprightFaces:
    ids, normals = [np.zeros(0, np.int64)], [np.zeros((0, 3), np.float64)]
    for start in range(0, len(triangles.tri), _NORMAL_BLOCK):
        tri = triangles.tri[start : start + _NORMAL_BLOCK]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        keep = np.abs(normal[:, 2]) < WALKABLE_NZ * np.linalg.norm(normal, axis=1)
        keep &= ~triangles.sheet[start : start + _NORMAL_BLOCK]
        ids.append(start + np.flatnonzero(keep))
        normals.append(normal[keep])
    own = np.concatenate(ids)
    return _UprightFaces(own, np.concatenate(normals), triangles.lo[own, :2], triangles.hi[own, :2])


def _non_wall_index(
    triangles: MeshTriangles,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Precomputed (ids, nz, lo, hi) of non-wall triangles of `triangles`."""
    if (
        triangles.non_wall_ids is not None
        and triangles.nz is not None
        and triangles.non_wall_lo is not None
        and triangles.non_wall_hi is not None
    ):
        return (
            triangles.non_wall_ids,
            triangles.nz[triangles.non_wall_ids],
            triangles.non_wall_lo,
            triangles.non_wall_hi,
        )
    tri = triangles.tri
    if len(tri) == 0:
        empty_i = np.zeros(0, np.int64)
        empty_f = np.zeros(0, np.float64)
        empty_b = np.zeros((0, 3), np.float64)
        return empty_i, empty_f, empty_b, empty_b
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nz = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
    ids = np.flatnonzero(~_is_wall(tri, nz))
    return ids, nz[ids], triangles.lo[ids], triangles.hi[ids]


def sight_triangles(triangles: MeshTriangles) -> MeshTriangles:
    """The faces that stop a view: `triangles.sight`, or `triangles` when its mesh is not known."""
    return triangles if triangles.sight is None else triangles.sight


def _side_widths(faces: npt.NDArray[np.int64], tri: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The smaller extent along x and y of the side of a solid that each triangle is part of: the level triangles that
    share an edge. Each solid has its own corners, so the side of a solid beside it is another side."""
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    level = np.flatnonzero(lo[:, 2] == hi[:, 2])
    ends = np.sort(faces[level][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(level)), 3)
    order = np.lexsort((ends[:, 1], ends[:, 0]))
    ends, owner = ends[order], owner[order]
    meet = np.flatnonzero((ends[1:] == ends[:-1]).all(axis=1))
    links = coo_array((np.ones(len(meet)), (owner[meet], owner[meet + 1])), shape=(len(level), len(level)))
    count, side = connected_components(links, directed=False)
    low, high = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(low, side, lo[level, :2])
    np.maximum.at(high, side, hi[level, :2])
    widths = (hi - lo)[:, :2].min(axis=1)
    widths[level] = (high - low).min(axis=1)[side]
    return widths


_MESH_TRIANGLES_LOCK: Final = threading.Lock()


def _same_mesh_geometry(a: CollisionMesh, b: CollisionMesh) -> bool:
    """Whether `a` and `b` share identical underlying geometry arrays (e.g. `copy.copy(mesh)` in `with_openings`)."""
    return (
        a.vertices is b.vertices
        and a.faces is b.faces
        and a.no_floor_faces is b.no_floor_faces
        and a.clip_faces is b.clip_faces
        and a.sheet_faces is b.sheet_faces
        and a.see_through_faces is b.see_through_faces
    )


def _rebind_mesh_triangles(cached: MeshTriangles, mesh: CollisionMesh) -> MeshTriangles:
    """Rebind `cached` to a shallow-copied `mesh` while preserving static geometry & VRAM caches."""
    rebound_sight = None if cached.sight is None else replace(cached.sight, mesh=mesh)
    rebound = replace(cached, mesh=mesh, sight=rebound_sight)
    for attr in ("_gpu_cache", "upright", "_upright_sheet_cache"):
        if attr in cached.__dict__:
            rebound.__dict__[attr] = cached.__dict__[attr]
    if rebound_sight is not None and cached.sight is not None:
        for attr in ("_gpu_cache", "upright", "_upright_sheet_cache"):
            if attr in cached.sight.__dict__:
                rebound_sight.__dict__[attr] = cached.sight.__dict__[attr]
    return rebound


def mesh_triangles(mesh: CollisionMesh, *, materials: npt.ArrayLike | None = None) -> MeshTriangles:
    """The triangles of `mesh` and their bounds, for `build_field`. The faces a player falls
    through (`CollisionMesh.no_floor_faces`, the displacements flagged "no hull collision") are left out: a
    hull walks through them. `materials` holds one material code
    per face of the mesh."""
    if materials is None:
        with _MESH_TRIANGLES_LOCK:
            cached: MeshTriangles | None = getattr(mesh, "_mesh_triangles", None)
            if cached is not None:
                if cached.mesh is mesh:
                    return cached
                if cached.mesh is not None and _same_mesh_geometry(cached.mesh, mesh):
                    rebound = _rebind_mesh_triangles(cached, mesh)
                    mesh._mesh_triangles = rebound
                    return rebound
    codes = None if materials is None else np.asarray(materials, np.uint8)
    if codes is not None and codes.shape != (len(mesh.faces),):
        raise ValueError("materials needs one code per face")

    def taken(keep: npt.NDArray[np.bool_], **more: Any) -> MeshTriangles:
        faces = np.asarray(mesh.faces, np.int64)[keep]
        tri = np.asarray(mesh.vertices, np.float64)[faces]
        lo, hi = tri.min(axis=1), tri.max(axis=1)
        sheets = np.asarray(mesh.sheet_faces, np.bool_)[keep]
        known = None if codes is None else codes[keep]
        width = _side_widths(faces, tri)
        if len(tri):
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            nz = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
            non_wall_ids = np.flatnonzero(~_is_wall(tri, nz))
        else:
            nz = np.zeros(0, np.float64)
            non_wall_ids = np.zeros(0, np.int64)
        sheet_ids = np.flatnonzero(sheets)
        return MeshTriangles(
            tri,
            lo,
            hi,
            sheets,
            known,
            mesh,
            width=width,
            own=keep,
            nz=nz,
            non_wall_ids=non_wall_ids,
            non_wall_lo=lo[non_wall_ids],
            non_wall_hi=hi[non_wall_ids],
            sheet_ids=sheet_ids,
            **more,
        )

    sight = taken(~np.asarray(mesh.clip_faces | mesh.see_through_faces, np.bool_), clip=False)
    keep = ~np.asarray(mesh.no_floor_faces, np.bool_)
    built = taken(keep, sight=sight)
    if materials is None:
        with _MESH_TRIANGLES_LOCK:
            existing: MeshTriangles | None = getattr(mesh, "_mesh_triangles", None)
            if existing is not None and existing.mesh is mesh:
                return existing
            mesh._mesh_triangles = built
    return built


class SheetWalls(NamedTuple):
    """The upright displacement faces over a grid (`_upright_walls`): each wall's grid point (flat index), the
    heights it spans there and one of its triangles (a row of the mesh's triangles)."""

    rays: npt.NDArray[np.int64]
    low: npt.NDArray[np.float64]
    high: npt.NDArray[np.float64]
    triangle: npt.NDArray[np.int64]


@dataclass(frozen=True)
class TileHits:
    """What `build_field` finds over a box whatever the height span: the vertical hits of every triangle that
    overlaps the box and is not a wall. `field_over` cuts the field of a height span from them, equal to
    `build_field` over that span, so the fields of one box at several spans rasterise the mesh once."""

    box: tuple[float, float, float, float]
    cell: float
    origin: npt.NDArray[np.float32]
    nx: int
    ny: int
    ids: npt.NDArray[np.int64]  # the triangles (rows of the mesh's triangles) that are not walls
    nz: npt.NDArray[np.float64]
    rays: npt.NDArray[np.int64]
    faces: npt.NDArray[np.int64]  # indices into `ids`
    heights: npt.NDArray[np.float64]
    inner: npt.NDArray[np.bool_]  # the hits well inside their face, not on its edge
    walls: SheetWalls
    # The box's `_thin_walls`, for a caller that cuts several height spans from these hits (None: found by each cut).
    thin: ThinWalls | None = None


def _shadow_width(tri: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The narrowest width of each triangle seen from above: its smallest altitude in the x-y plane, twice the
    shadow's area over its longest edge. Unlike the extent along the axes, it does not grow when the face is
    turned about the vertical axis."""
    flat = tri[:, :, :2]
    edges = flat[:, [1, 2, 0]] - flat
    twice_area = np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0])
    longest = np.linalg.norm(edges, axis=2).max(axis=1)
    return twice_area / np.maximum(longest, 1e-12)


def _is_wall(tri: npt.NDArray[np.float64], nz: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    """Which triangles a vertical line only grazes: a normal near horizontal, or a shadow thinner than
    `_SLIVER_SPAN`. A lone crossing of such a face would count as entering or leaving a solid and hide every
    floor below it."""
    walls: npt.NDArray[np.bool_] = (np.abs(nz) < _WALL_NZ) | (_shadow_width(tri) < _SLIVER_SPAN)
    return walls


# Triangle x cell pairs clipped in one block (`_upright_walls`).
_CLIP_BLOCK: Final = 1 << 18
# A wall's ends lie this far (units) outside its faces, so they never tie with a face of a solid at the same height.
_WALL_EDGE: Final = 0.002
# Hits whose heights round to the same value with this many decimals are at one height.
_TIE: Final = 3


def _upright_sheet_index(
    triangles: MeshTriangles, cell: float
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Cached `(ids, lo_xy, hi_xy)` of displacement faces that qualify for `sheet_columns(..., upright=True)`."""
    cache = triangles._upright_sheet_cache
    cached = cache.get(cell)
    if cached is not None:
        return cached
    ids = triangles.sheet_ids if triangles.sheet_ids is not None else np.flatnonzero(triangles.sheet)
    if len(ids) == 0:
        empty_i = np.zeros(0, np.int64)
        empty_xy = np.zeros((0, 2), np.float64)
        res = (empty_i, empty_xy, empty_xy)
        cache[cell] = res
        return res
    tri = triangles.tri[ids]
    if triangles.nz is not None:
        nz = np.abs(triangles.nz[ids])
    else:
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nz = np.abs(normals[:, 2]) / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
    keep = _is_wall(tri, nz) | ((nz < WALKABLE_NZ) & (_shadow_width(tri) < cell))
    ids = ids[keep]
    res = (ids, triangles.lo[ids, :2], triangles.hi[ids, :2])
    cache[cell] = res
    return res


def sheet_columns(
    triangles: MeshTriangles, box: npt.NDArray[np.float64], cell: float, *, upright: bool = False
) -> SheetWalls:
    """The displacement faces over the grid of `box`, each in every cell that its shadow crosses, over the heights it
    has in that cell. With `upright`, only those that the grid's vertical lines can miss: too steep to stand on, and
    either upright or with a shadow narrower than a cell."""
    if upright:
        u_ids, u_lo, u_hi = _upright_sheet_index(triangles, cell)
        if len(u_ids) == 0:
            empty_i = np.zeros(0, np.int64)
            empty_f = np.zeros(0, np.float64)
            return SheetWalls(empty_i, empty_f, empty_f, empty_i)
        corner, nx, ny = _grid(box, cell)
        half = cell / 2
        near = (
            (u_hi[:, 0] >= box[0] - half)
            & (u_lo[:, 0] <= box[2] + half)
            & (u_hi[:, 1] >= box[1] - half)
            & (u_lo[:, 1] <= box[3] + half)
        )
        ids = u_ids[near]
    elif triangles.sheet_ids is not None:
        if len(triangles.sheet_ids) == 0:
            empty_i = np.zeros(0, np.int64)
            empty_f = np.zeros(0, np.float64)
            return SheetWalls(empty_i, empty_f, empty_f, empty_i)
        sheet_lo = triangles.lo[triangles.sheet_ids]
        sheet_hi = triangles.hi[triangles.sheet_ids]
        corner, nx, ny = _grid(box, cell)
        half = cell / 2
        near = (
            (sheet_hi[:, 0] >= box[0] - half)
            & (sheet_lo[:, 0] <= box[2] + half)
            & (sheet_hi[:, 1] >= box[1] - half)
            & (sheet_lo[:, 1] <= box[3] + half)
        )
        ids = triangles.sheet_ids[near]
    else:
        lo, hi = triangles.lo, triangles.hi
        corner, nx, ny = _grid(box, cell)
        half = cell / 2
        near = triangles.sheet & (hi[:, 0] >= box[0] - half) & (lo[:, 0] <= box[2] + half)
        ids = np.flatnonzero(near & (hi[:, 1] >= box[1] - half) & (lo[:, 1] <= box[3] + half))
    if len(ids) == 0:
        empty_i = np.zeros(0, np.int64)
        empty_f = np.zeros(0, np.float64)
        return SheetWalls(empty_i, empty_f, empty_f, empty_i)
    lo, hi = triangles.lo, triangles.hi
    tri = triangles.tri[ids]
    first = np.maximum(np.ceil((lo[ids, :2] - half - corner) / cell).astype(np.int64), 0)
    last = np.minimum(np.floor((hi[ids, :2] + half - corner) / cell).astype(np.int64), [nx - 1, ny - 1])
    size = np.maximum(last - first + 1, 0)
    count = size[:, 0] * size[:, 1]
    owner = np.repeat(np.arange(len(ids)), count)
    offset = np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
    i = first[owner, 0] + offset // np.maximum(size[owner, 1], 1)
    j = first[owner, 1] + offset % np.maximum(size[owner, 1], 1)
    low, high = np.full(len(owner), np.inf), np.full(len(owner), -np.inf)
    for start in range(0, len(owner), _CLIP_BLOCK):
        part = slice(start, start + _CLIP_BLOCK)
        middle = corner + np.stack([i[part], j[part]], axis=1) * cell
        low[part], high[part] = _heights_in_cells(tri[owner[part]], middle, half)
    cut = high >= low
    return SheetWalls((i * ny + j)[cut], low[cut], high[cut], ids[owner[cut]])


def _upright_walls(triangles: MeshTriangles, box: npt.NDArray[np.float64], cell: float) -> SheetWalls:
    """The upright displacement faces over the grid of `box` (`sheet_columns`). A displacement is an open sheet, so no
    other face marks such a wall. The ones that meet or overlap in a cell are one wall."""
    return _joined_walls(sheet_columns(triangles, box, cell, upright=True))


def _heights_in_cells(
    tri: npt.NDArray[np.float64], middle: npt.NDArray[np.float64], half: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The lowest and highest point of each triangle inside the square column of half width `half` about its
    `middle` (inf and -inf when it does not cross the column). They lie at a corner of the triangle, where one of its
    edges crosses a side of the column, or where an upright edge of the column crosses the triangle."""
    low, high = np.full(len(tri), np.inf), np.full(len(tri), -np.inf)
    reach = half + 1e-6

    def take(xy: npt.NDArray[np.float64], z: npt.NDArray[np.float64], real: npt.NDArray[np.bool_]) -> None:
        ok = real & (np.abs(xy - middle) <= reach).all(axis=1)
        np.minimum(low, np.where(ok, z, np.inf), out=low)
        np.maximum(high, np.where(ok, z, -np.inf), out=high)

    for k in range(3):
        a, b = tri[:, k], tri[:, (k + 1) % 3]
        take(a[:, :2], a[:, 2], np.ones(len(tri), np.bool_))
        for axis, side in ((0, -half), (0, half), (1, -half), (1, half)):
            run = b[:, axis] - a[:, axis]
            real = np.abs(run) > 1e-9
            share = (middle[:, axis] + side - a[:, axis]) / np.where(real, run, 1.0)
            at = a + (b - a) * share[:, None]
            take(at[:, :2], at[:, 2], real & (share >= 0.0) & (share <= 1.0))
    u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    real = np.abs(area) > 1e-9
    for dx, dy in ((-half, -half), (-half, half), (half, -half), (half, half)):
        xy = middle + np.array([dx, dy])
        w = xy - tri[:, 0, :2]
        s = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / np.where(real, area, 1.0)
        t = (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / np.where(real, area, 1.0)
        take(xy, tri[:, 0, 2] + s * u[:, 2] + t * v[:, 2], real & (s >= 0.0) & (t >= 0.0) & (s + t <= 1.0))
    return low, high


def _joined_walls(walls: SheetWalls) -> SheetWalls:
    """`walls` with the ones that meet or overlap in a cell joined into one, sorted by cell and then by height."""
    if len(walls.rays) == 0:
        return walls
    order = np.lexsort((walls.triangle, walls.low, walls.rays))
    rays, triangle = walls.rays[order], walls.triangle[order]
    low, high = walls.low[order], walls.high[order]
    # The highest top so far in the same cell: each cell's heights are lifted clear of the cell before it.
    lift = rays * (float(high.max() - low.min()) + 2.0 * _SAME)
    top = np.maximum.accumulate(high + lift) - lift
    fresh = np.ones(len(rays), np.bool_)
    fresh[1:] = (rays[1:] != rays[:-1]) | (low[1:] > top[:-1] + _SAME)
    at = np.flatnonzero(fresh)
    return SheetWalls(rays[at], low[at], np.maximum.reduceat(high, at), triangle[at])


def _may_widen(
    triangles: MeshTriangles, ids: npt.NDArray[np.int64], nz: npt.NDArray[np.float64], cell: float
) -> npt.NDArray[np.bool_]:
    """Which of the triangles `ids` count as a cell wide when they are thinner: flat ones, unless the rest of their side
    is wider. Widened, such a triangle would reach over the other half of its own side, which then counts twice."""
    flat = np.abs(nz) > _FLAT_NZ
    return flat if triangles.width is None else flat & (triangles.width[ids] < cell)


def _grid(box: npt.NDArray[np.float64], cell: float) -> tuple[npt.NDArray[np.float64], int, int]:
    corner = np.floor(np.asarray(box[:2], np.float64)) - 0.5
    return corner, int(np.ceil((box[2] - corner[0]) / cell)) + 1, int(np.ceil((box[3] - corner[1]) / cell)) + 1


def tile_hits(mesh: CollisionMesh | MeshTriangles, box: npt.NDArray[np.float64], cell: float = CELL) -> TileHits:
    """The hits over `box` at every height, for `field_over`."""
    return tile_hits_many(mesh, [box], cell)[0]


def tile_hits_many(
    mesh: CollisionMesh | MeshTriangles,
    boxes: Sequence[npt.NDArray[np.float64]],
    cell: float = CELL,
    *,
    workers: int | None = None,
) -> list[TileHits]:
    """`tile_hits` of each of `boxes`, the hits of all of them found in the same device calls."""
    triangles = mesh if isinstance(mesh, MeshTriangles) else mesh_triangles(mesh)
    if boxes:
        from mapgen.sim._hullfield_gpu import gpu_hullfield_available  # noqa: PLC0415

        if gpu_hullfield_available():
            from mapgen.sim._hullfield_gpu_raster import tile_hits_many_gpu  # noqa: PLC0415

            gpu_tiles = tile_hits_many_gpu(triangles, boxes, cell)
            if gpu_tiles is not None:
                return gpu_tiles
    nw_ids, nw_nz, lo, hi = _non_wall_index(triangles)
    if len(boxes) > 1 and len(nw_ids) > 0:
        bx = np.asarray(boxes, np.float64)
        u_lo_x, u_lo_y = float(bx[:, 0].min()), float(bx[:, 1].min())
        u_hi_x, u_hi_y = float(bx[:, 2].max()), float(bx[:, 3].max())
        u_sel = np.flatnonzero(
            (hi[:, 0] >= u_lo_x) & (lo[:, 0] <= u_hi_x) & (hi[:, 1] >= u_lo_y) & (lo[:, 1] <= u_hi_y)
        )
        nw_ids, nw_nz, lo, hi = nw_ids[u_sel], nw_nz[u_sel], lo[u_sel], hi[u_sel]
    prepared = []
    items = []
    for box in boxes:
        keep = (hi[:, 0] >= box[0]) & (lo[:, 0] <= box[2]) & (hi[:, 1] >= box[1]) & (lo[:, 1] <= box[3])
        sel = np.flatnonzero(keep)
        ids = nw_ids[sel]
        nz = nw_nz[sel]
        tri = triangles.tri[ids]
        corner, nx, ny = _grid(box, cell)
        grid_box = np.array([corner[0], corner[1], box[2], box[3]], np.float64)
        prepared.append((box, corner, nx, ny, ids, nz))
        items.append((tri, grid_box, nx, ny, _may_widen(triangles, ids, nz, cell)))
    hits_list = _vertical_hits_many(items, cell, workers=workers)
    has_upright_sheets = len(_upright_sheet_index(triangles, cell)[0]) > 0
    if not has_upright_sheets:
        empty_i = np.zeros(0, np.int64)
        empty_f = np.zeros(0, np.float64)
        empty_walls = SheetWalls(empty_i, empty_f, empty_f, empty_i)
        walls_list = [empty_walls] * len(boxes)
    else:
        from mapgen.sim._hullfield_gpu import gpu_hullfield_available  # noqa: PLC0415

        if gpu_hullfield_available():
            from mapgen.sim._hullfield_gpu_raster import upright_walls_batch_gpu  # noqa: PLC0415

            walls_list = upright_walls_batch_gpu(triangles, boxes, cell)
        else:
            wall_workers = min(_tile_field_workers(workers), len(boxes))
            if wall_workers > 1:
                with ThreadPoolExecutor(max_workers=wall_workers) as pool:
                    walls_list = list(pool.map(lambda b: _upright_walls(triangles, b, cell), boxes))
            else:
                walls_list = [_upright_walls(triangles, box, cell) for box in boxes]
    out = []
    for (box, corner, nx, ny, ids, nz), (rays, faces, heights, inner), walls in zip(
        prepared, hits_list, walls_list, strict=True
    ):
        key = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        out.append(TileHits(key, cell, corner.astype(np.float32), nx, ny, ids, nz, rays, faces, heights, inner, walls))
    return out


@dataclass(frozen=True)
class FieldHits:
    """The hits of one field before its layers are filled (`fields_from_hits` fills many fields in few device
    calls): each hit's grid point (flat index), face and height, and each face's crossing step and whether it
    is walkable. `full` marks the grid points whose line starts inside a solid that stops a view, with the material
    code of that solid (`full_material`). `inner` marks the hits well inside their face; without it every hit counts
    as one on an edge."""

    origin: npt.NDArray[np.float32]
    nx: int
    ny: int
    rays: npt.NDArray[np.int64]
    faces: npt.NDArray[np.int64]
    heights: npt.NDArray[np.float64]
    crossing: npt.NDArray[np.int64]
    walkable: npt.NDArray[np.bool_]
    material: npt.NDArray[np.uint8] | None = None
    full: npt.NDArray[np.int64] | None = None
    full_material: npt.NDArray[np.uint8] | None = None
    inner: npt.NDArray[np.bool_] | None = None
    # Units between two grid points, and the corners of the areas that a player walks (`CollisionMesh.walked`).
    cell: float = CELL
    walked: npt.NDArray[np.float64] | None = None
    # The walls that stand between two grid points (`_thin_walls`).
    thin: ThinWalls | None = None
    # Optional VRAM-resident batch shared across a `field_hits_many` call for zero-copy `device_grids_from_hits`.
    _gpu_batch: Any = None
    _gpu_index: int = -1


def _ordered(
    hits: FieldHits, some: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """The hits `some` sorted by grid point, highest first: each one's grid point, height and step, 0 for a hit that
    only repeats another."""
    steps = hits.crossing[hits.faces]
    some = some[_hit_order(hits.rays[some], hits.faces[some], steps[some], hits.heights[some])]
    rays, z, step = hits.rays[some], hits.heights[some], steps[some].copy()
    if len(rays):
        step[_repeats(rays, z, step, None if hits.inner is None else hits.inner[some])] = 0
    return rays, z, step


def _depths(
    hits: FieldHits, some: npt.NDArray[np.int64], start: npt.NDArray[np.int64] | None = None
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The hits `some` sorted by grid point, highest first: each one's grid point, its height, how many solids the
    line is in below it (never under zero, as `_scan_layers_np` counts), when it starts in `start` of them (none), and
    how many solids it leaves there that it was not in."""
    if len(some) >= 4096:
        from mapgen.sim._hullfield_gpu import (  # noqa: PLC0415
            _GPU_DEPTHS_MIN_HITS,
            depths_gpu,
            gpu_hullfield_available,
        )

        if len(some) >= _GPU_DEPTHS_MIN_HITS and gpu_hullfield_available():
            gpu_res = depths_gpu(hits, some, start)
            if gpu_res is not None:
                return gpu_res
    rays, z, step = _ordered(hits, some)
    if len(rays) == 0:
        return rays, z, step, step
    first = np.flatnonzero(np.concatenate([[True], rays[1:] != rays[:-1]]))
    size = np.diff(np.concatenate([first, [len(rays)]]))
    total = np.cumsum(step)
    total = total - np.repeat(total[first] - step[first], size) + (0 if start is None else start[rays])
    # The lowest sum so far in the same column: each column's sums are lifted under those of the column before it.
    lift = np.repeat(np.arange(len(first)), size) * (2 * int(np.abs(total).max()) + 2)
    lowest = np.minimum.accumulate(np.minimum(total, 0) - lift) + lift
    depth = total - lowest
    before = np.concatenate([[0], depth[:-1]])
    before[first] = 0 if start is None else start[rays[first]]
    return rays, z, depth, depth - before - step


def solid_stretches(
    hits: FieldHits, bottom: float, *, only_rays: npt.NDArray[np.bool_] | None = None
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The stretches of each vertical line that lie in a closed solid: the grid point, the top and the bottom of each. A
    line that is still in a solid after its last hit stays in it down to `bottom`."""
    some = np.arange(len(hits.rays)) if only_rays is None else np.flatnonzero(only_rays[hits.rays])
    rays, z, depth, _ = _depths(hits, some)
    if len(rays) == 0:
        return rays, z, z
    below = np.full(len(z), bottom)
    same = rays[1:] == rays[:-1]
    below[:-1][same] = z[1:][same]
    in_solid = depth > 0
    # Merge adjacent solid intervals along the same ray (e.g. overlapping solids where depth stays > 0).
    starts = in_solid & np.concatenate([[True], (~same) | (~in_solid[:-1])])
    ends = in_solid & np.concatenate([(~same) | (~in_solid[1:]), [True]])
    s_idx = np.flatnonzero(starts)
    e_idx = np.flatnonzero(ends)
    top = z[s_idx]
    low = below[e_idx]
    keep = top > low
    return rays[s_idx[keep]], top[keep], low[keep]


def _begun(
    hits: FieldHits,
    rays: Sequence[npt.NDArray[np.int64]],
    heights: Sequence[npt.NDArray[np.float64]],
    steps: Sequence[npt.NDArray[np.int64]],
) -> FieldHits:
    """`hits` with the entries at the top of the window of the solids that the lines start in, for `_depths` alone."""
    count = sum(len(part) for part in rays)
    return replace(
        hits,
        rays=np.concatenate([hits.rays, *rays]),
        faces=np.concatenate([hits.faces, len(hits.crossing) + np.arange(count)]),
        heights=np.concatenate([hits.heights, *heights]),
        crossing=np.concatenate([hits.crossing, *steps]),
        inner=None if hits.inner is None else np.concatenate([hits.inner, np.ones(count, np.bool_)]),
    )


def _open_undersides_from_depths(
    hits: FieldHits,
    triangles: MeshTriangles,
    cell: float,
    *,
    rays: npt.NDArray[np.int64],
    z: npt.NDArray[np.float64],
    depth: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Compute `_open_undersides` cuts from precomputed `(rays, z, depth)` of `_depths`."""
    none = np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.int64)
    openings = None if triangles.mesh is None else triangles.mesh.openings
    if openings is None or len(rays) == 0:
        return none
    corner = hits.origin.astype(np.float64)
    # The stretch under each hit; the one under a line's last hit has no end.
    below = np.full(len(z), -np.inf)
    same = rays[1:] == rays[:-1]
    below[:-1][same] = z[1:][same]
    at = np.flatnonzero((depth > 0) & (z - below > _SAME))
    ground = corner + np.stack(np.divmod(rays[at], hits.ny), axis=1) * cell
    place, low, high = openings.of(ground, clip=triangles.clip)
    stretch = at[place]
    top = np.minimum(high, z[stretch] - _WALL_EDGE)
    open_ = top - np.maximum(low, below[stretch]) > _SAME
    stretch, low, top = stretch[open_], low[open_], top[open_]
    again = low > below[stretch] + _SAME
    to_end, from_top = np.zeros((2, len(z)), np.bool_)
    to_end[stretch[~again]] = True
    from_top[stretch[top >= z[stretch] - _SAME]] = True
    # How many stretches of the line above each one are open to their end.
    ended = np.concatenate([[0], np.cumsum(to_end)[:-1]])
    first = np.flatnonzero(np.concatenate([[True], ~same]))
    ended -= np.repeat(ended[first], np.diff(np.concatenate([first, [len(z)]])))
    after = np.flatnonzero((ended > 0) & (depth > 0) & (z - below > _SAME) & ~from_top)
    return (
        np.concatenate([rays[stretch], rays[stretch][again], rays[after], rays[after]]),
        np.concatenate([top, low[again], z[after] - _WALL_EDGE, z[after] - 2 * _WALL_EDGE]),
        np.concatenate([-depth[stretch], depth[stretch][again], -depth[after], depth[after]]),
    )


def _open_undersides(
    hits: FieldHits, triangles: MeshTriangles, cell: float
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """The exits and entries that open what the export knows to be empty: for each, its grid point, its height and its
    step. The export drops some sides of brushes (sky), and a solid without its underside would fill the whole line
    below it; a prop whose narrow side the line grazes can count twice.
    Each stretch counted as solid is cut by the column's empty intervals (`CollisionMesh.openings`, none
    without them): an exit at the top of each, and an entry again at its bottom when the stretch goes on below. Where it
    does not, the hits below count from nothing, though the solid that lost its underside may have stood in for one
    whose top is left out too: so each closed stretch further down the line begins with its own count again."""
    none = np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.int64)
    openings = None if triangles.mesh is None else triangles.mesh.openings
    if openings is None:
        return none
    corner = hits.origin.astype(np.float64)
    known = openings.over(corner + np.stack(np.divmod(np.arange(hits.nx * hits.ny), hits.ny), axis=1) * cell)
    rays, z, depth, _ = _depths(hits, np.flatnonzero(known[hits.rays]))
    return _open_undersides_from_depths(hits, triangles, cell, rays=rays, z=z, depth=depth)


def _left_inside_prepare(
    hits: FieldHits,
    cuts: tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64]],
    walls: SheetWalls,
) -> tuple[FieldHits, int]:
    """Build the merged `near` `FieldHits` and hit count for `_left_inside`."""
    at = np.flatnonzero(np.isin(hits.rays, walls.rays))
    # Numbered in the order of their faces: that decides between hits at one height (`_hit_order`).
    at = at[np.argsort(hits.faces[at], kind="stable")]
    cut = np.flatnonzero(np.isin(cuts[0], walls.rays))
    count = len(at) + len(cut)
    near = replace(
        hits,
        rays=np.concatenate([hits.rays[at], cuts[0][cut]]),
        faces=np.arange(count),
        heights=np.concatenate([hits.heights[at], cuts[1][cut]]),
        crossing=np.concatenate([hits.crossing[hits.faces[at]], cuts[2][cut]]),
        inner=None if hits.inner is None else np.concatenate([hits.inner[at], np.ones(len(cut), np.bool_)]),
    )
    return near, count


def _left_inside_from_depths(
    walls: SheetWalls,
    rays: npt.NDArray[np.int64],
    z: npt.NDArray[np.float64],
    extra: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Compute `_left_inside` wall-repair entries from precomputed `(rays, z, extra)` of `_depths`."""
    some = np.flatnonzero(extra > 0)
    rays, z, extra = rays[some], z[some], extra[some]
    # The walls of a grid point are apart, lowest first: the only one that can hold a height is the last that starts
    # under it.
    ends = np.concatenate([walls.low, walls.high, z])
    lift = float(ends.max() - ends.min()) + 1.0
    wall = np.searchsorted(walls.rays * lift + walls.low - _WALL_EDGE, rays * lift + z, side="right") - 1
    # An exit that ties with the wall's own entry (`_hit_order`) comes before it, and so ends nothing.
    inside = np.round(z, _TIE) < np.round(walls.high[wall] + _WALL_EDGE, _TIE)
    held = (wall >= 0) & (walls.rays[wall] == rays) & inside
    rays, z, extra, wall = rays[held], z[held], extra[held], wall[held]
    return rays, np.minimum(z, walls.high[wall]) + _WALL_EDGE, extra, wall


def _left_inside(
    hits: FieldHits,
    started: npt.NDArray[np.int64],
    cuts: tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64]],
    walls: SheetWalls,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Entries that keep each of `walls` whole where a line leaves a solid inside it that it was not in (`cuts` closed
    that solid higher up, or its top is left out): the grid point, the height, the step and the wall. Without them that
    exit would end the wall, and the wall's own underside would then end the solid that the line is in by there."""
    near, count = _left_inside_prepare(hits, cuts, walls)
    rays, z, _, extra = _depths(near, np.arange(count), started)
    return _left_inside_from_depths(walls, rays, z, extra)


@dataclass(frozen=True)
class _HalfCellGrids:
    """The world cells (`collision.OPENING_CELL`) over a box, and the convex solids of a map in the columns of the four
    grids half a cell apart: `seen` those that stop a view, `clipped` those of player clip."""

    shifts: npt.NDArray[np.float64]
    first: npt.NDArray[np.int64]
    size: npt.NDArray[np.int64]
    cells: npt.NDArray[np.int64]
    corners: npt.NDArray[np.float64]
    seen: Spans
    clipped: Spans
    seen_merged: bool = False
    all_merged: Spans | None = None

    def rasters(self) -> list[tuple[float, npt.NDArray[np.float64], int | None]]:
        """The grids over the box: each one's cell, how far it is moved, and its number among the four of `CELL`; the
        last is the one grid of half that cell, which a view has, with the columns of all four."""
        number: list[int | None] = [*range(len(self.shifts)), None]
        return list(zip([CELL] * len(self.shifts) + [CELL / 2], [*self.shifts, np.zeros(2)], number, strict=True))

    def columns_of(self, k: int | None, hits: FieldHits) -> npt.NDArray[np.int64]:
        """The number of the column (four to a world cell) of each grid point of `hits`, the hits of grid `k`."""
        at = np.stack(np.divmod(np.arange(hits.nx * hits.ny), hits.ny), axis=1)
        if k is None:
            at, half = np.divmod(at, 2)
        else:
            half = np.array([divmod(k, 2)])
        # Half a cell may cross into the next world cell.
        at = at + np.floor((self.corners[0] + half * CELL / 2) / OPENING_CELL).astype(np.int64) - self.first
        out: npt.NDArray[np.int64] = (at[:, 0] * self.size[1] + at[:, 1]) * 4 + half[:, 0] * 2 + half[:, 1]
        return out

    def spans_of(self, k: int | None, spans: Spans) -> Spans:
        """Those of `spans` in the columns of grid `k`."""
        if k is None:
            return spans
        n_s = len(self.shifts)
        own = ((spans[0] & 3) == k) if n_s == 4 else (spans[0] % n_s == k)
        return spans[0][own], spans[1][own], spans[2][own]


def _half_cell_grids(
    box: npt.NDArray[np.float64],
    view: Sequence[Solid],
    clips: Sequence[Solid],
    *,
    indexed: tuple[SolidIndex, SolidIndex] | None = None,
) -> _HalfCellGrids:
    shifts = np.array(list(itertools.product((0.0, CELL / 2), repeat=2)))
    first = np.floor(box[:2] / OPENING_CELL).astype(np.int64) - 2
    size = np.ceil(box[2:] / OPENING_CELL).astype(np.int64) + 3 - first
    cells = first + np.stack(np.divmod(np.arange(size.prod()), size[1]), axis=1)
    corners = np.array([_grid(box + np.tile(shift, 2), CELL)[0] for shift in shifts], np.float64)
    offsets = corners % OPENING_CELL
    if indexed is not None:
        seen = solid_spans_indexed(indexed[0], cells, offsets)
        clipped = solid_spans_indexed(indexed[1], cells, offsets)
    else:
        seen, clipped = solid_spans(view, cells, offsets), solid_spans(clips, cells, offsets)
    return _HalfCellGrids(shifts, first, size, cells, corners, seen, clipped)


# The grid steps along each side of the parts of a map that `opening_cells` and `unended_columns` look at one by one.
PART_SIDE: Final = 128


class _Part(NamedTuple):
    """A part of a box: the grid points of `CELL` that are its own, from `first` up to `last` (not itself one), counted
    from the corner of the grid of `box`. That reaches a step past them, for a face beside a grid point can count at it
    (`_may_widen`, `sheet_columns`), but never past the whole box, which leaves out the faces beside it."""

    box: npt.NDArray[np.float64]
    first: npt.NDArray[np.int64]
    last: npt.NDArray[np.int64]

    def owns(self, hits: FieldHits, cell: float) -> npt.NDArray[np.bool_]:
        """Which grid points of `hits`, on a grid of `cell` over `box`, are the part's own."""
        at = np.stack(np.divmod(np.arange(hits.nx * hits.ny), hits.ny), axis=1) // round(CELL / cell)
        out: npt.NDArray[np.bool_] = ((at >= self.first) & (at < self.last)).all(axis=1)
        return out


def _parts(box: npt.NDArray[np.float64], side: int) -> list[_Part]:
    """`box` cut into parts of `side` x `side` grid points. The grids of a part (`_HalfCellGrids.rasters`) lie on those
    of the whole box, and each grid point of the whole box is the own one of one part."""
    box = np.asarray(box, np.float64)
    corner, nx, ny = _grid(box, CELL)
    out = []
    for own in itertools.product(range(0, nx, side), range(0, ny, side)):
        first = np.array(own, np.int64)
        last = np.minimum(first + side, [nx, ny])
        start = np.maximum(first - 1, 0)
        low = np.where(start == 0, box[:2], corner + 0.5 + start * CELL)
        # The end of the box is that of its last parts, so that their grids end where those of the whole box do.
        high = np.where(last == [nx, ny], box[2:], np.minimum(corner + last * CELL, box[2:]))
        out.append(_Part(np.concatenate([low, high]), first - start, last - start))
    return out


class _Searched(NamedTuple):
    """What the parts of one search share."""

    triangles: MeshTriangles
    over_all: tuple[float, float]
    windows: Sequence[tuple[float, float]]
    solids: tuple[Sequence[Solid], Sequence[Solid]]
    indexed_solids: tuple[SolidIndex, SolidIndex] | None = None

    def grids_of(self, part: _Part) -> _HalfCellGrids:
        if self.indexed_solids is not None:
            return _half_cell_grids(part.box, self.solids[0], self.solids[1], indexed=self.indexed_solids)
        ground = np.stack([np.floor(part.box[:2] / OPENING_CELL) - 2, np.ceil(part.box[2:] / OPENING_CELL) + 3])
        view, clips = (solids_over(solids, ground.astype(np.int64)) for solids in self.solids)
        return _half_cell_grids(part.box, view, clips)


def _searched(
    mesh: CollisionMesh,
    windows: Sequence[tuple[float, float]],
    solids: tuple[Sequence[Solid], Sequence[Solid]],
    *,
    triangles: MeshTriangles | None = None,
    indexed_solids: tuple[SolidIndex, SolidIndex] | None = None,
) -> _Searched:
    heights = mesh.vertices[:, 2]
    tris = mesh_triangles(mesh) if triangles is None else triangles
    idx = (SolidIndex(solids[0]), SolidIndex(solids[1])) if indexed_solids is None else indexed_solids
    return _Searched(tris, (float(heights.min()) - 1.0, float(heights.max()) + 1.0), windows, solids, idx)


def _derive_sight_tiles(
    whole: MeshTriangles,
    sight: MeshTriangles,
    whole_tiles: Sequence[TileHits],
    boxes: Sequence[npt.NDArray[np.float64]],
    cell: float,
    *,
    workers: int | None = None,
) -> list[TileHits]:
    """Build `tile_hits_many(sight, boxes, cell)` by reusing vertical hits of triangles shared with `whole`."""
    if whole.own is None or sight.own is None or whole.own.shape != sight.own.shape:
        return tile_hits_many(sight, boxes, cell, workers=workers)
    n_mesh = len(whole.own)
    sight_pos = np.full(n_mesh, -1, np.int64)
    sight_pos[sight.own] = np.arange(len(sight.tri), dtype=np.int64)
    whole_to_sight = sight_pos[whole.own]
    shared_w = np.flatnonzero(whole_to_sight >= 0)
    shared_s = whole_to_sight[shared_w]
    if whole.width is not None and sight.width is not None and len(shared_w):
        same_widen = (whole.width[shared_w] < cell) == (sight.width[shared_s] < cell)
        if not same_widen.all():
            whole_to_sight[shared_w[~same_widen]] = -1
            shared_w = shared_w[same_widen]
            shared_s = shared_s[same_widen]
    covered_s = np.zeros(len(sight.tri), np.bool_)
    covered_s[shared_s] = True
    nw_ids, _, _, _ = _non_wall_index(sight)
    if len(nw_ids) and not covered_s[nw_ids].all():
        return tile_hits_many(sight, boxes, cell, workers=workers)
    has_sheets = len(_upright_sheet_index(sight, cell)[0]) > 0
    if not has_sheets:
        empty_i = np.zeros(0, np.int64)
        empty_f = np.zeros(0, np.float64)
        walls_list = [SheetWalls(empty_i, empty_f, empty_f, empty_i)] * len(boxes)
    else:
        from mapgen.sim._hullfield_gpu import gpu_hullfield_available  # noqa: PLC0415

        if gpu_hullfield_available():
            from mapgen.sim._hullfield_gpu_raster import upright_walls_batch_gpu  # noqa: PLC0415

            walls_list = upright_walls_batch_gpu(sight, boxes, cell)
        else:
            wall_workers = min(_tile_field_workers(workers), len(boxes))
            if wall_workers > 1:
                with ThreadPoolExecutor(max_workers=wall_workers) as pool:
                    walls_list = list(pool.map(lambda b: _upright_walls(sight, b, cell), boxes))
            else:
                walls_list = [_upright_walls(sight, box, cell) for box in boxes]
    out: list[TileHits] = []
    for wt, walls in zip(whole_tiles, walls_list, strict=True):
        mapped = whole_to_sight[wt.ids]
        keep = mapped >= 0
        if keep.all():
            out.append(
                TileHits(
                    wt.box,
                    wt.cell,
                    wt.origin,
                    wt.nx,
                    wt.ny,
                    mapped,
                    wt.nz,
                    wt.rays,
                    wt.faces,
                    wt.heights,
                    wt.inner,
                    walls,
                )
            )
            continue
        renumber = np.cumsum(keep) - 1
        hit_keep = keep[wt.faces]
        out.append(
            TileHits(
                wt.box,
                wt.cell,
                wt.origin,
                wt.nx,
                wt.ny,
                mapped[keep],
                wt.nz[keep],
                wt.rays[hit_keep],
                renumber[wt.faces[hit_keep]],
                wt.heights[hit_keep],
                wt.inner[hit_keep],
                walls,
            )
        )
    return out


def _merge_spans(spans: Spans) -> Spans:
    """Merge overlapping spans in each column into disjoint sorted intervals."""
    col, lo, hi = spans
    n = len(col)
    if n <= 1:
        return spans
    if int(col.max()) < (1 << 24):
        key = _col_z_key(col, lo)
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


def _maximal_windows(windows: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Drop any window wholly contained inside another window (for `over_all`, a wider window catches every cell)."""
    kept: list[tuple[float, float]] = []
    for i, (lo_i, hi_i) in enumerate(windows):
        covered = False
        for j, (lo_j, hi_j) in enumerate(windows):
            if i != j and lo_j <= lo_i and hi_j >= hi_i and (lo_j < lo_i or hi_j > hi_i or j < i):
                covered = True
                break
        if not covered:
            kept.append((lo_i, hi_i))
    return kept


# Maximum parts processed concurrently by `_run_parts_batched` (bounded to keep peak host RAM low and avoid GIL
# contention).
_PART_BATCH: Final = 2
# Triangle-count threshold above which concurrent parts are capped for peak RAM headroom.
_LARGE_MESH_TRIS: Final = 200_000
_LARGE_PART_BATCH: Final = 2

_InsideCache = dict[tuple[int | None, tuple[float, float]], tuple[npt.NDArray[np.int64], ...]]


def _part_batch_size(triangles: MeshTriangles) -> int:
    """Memory-safe number of 128x128 opening parts held in flight simultaneously by `_run_parts_batched`."""
    if len(triangles.tri) >= _LARGE_MESH_TRIS:
        return _LARGE_PART_BATCH
    return _PART_BATCH


def _run_parts_batched(
    work: Callable[[_Searched, _Part, _InsideCache | None], npt.NDArray[Any]],
    parts: Sequence[_Part],
    searched: _Searched,
) -> list[npt.NDArray[Any]]:
    """Run parts in memory-bounded batches across CPU threads (GIL-releasing NumPy + Embree, zero JAX in workers)."""
    if not parts:
        return []
    batch_size = _part_batch_size(searched.triangles)
    n_workers = min(_tile_field_workers(), batch_size, len(parts))
    if searched.triangles.mesh is not None:
        searched.triangles.mesh.warm_inside_casters(clip=searched.triangles.clip)
    out: list[npt.NDArray[Any]] = []
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for start in range(0, len(parts), batch_size):
                batch = parts[start : start + batch_size]
                if len(batch) > 1:
                    out.extend(pool.map(lambda part: work(searched, part, None), batch))
                else:
                    out.append(work(searched, batch[0], None))
                del batch
    else:
        for start in range(0, len(parts), batch_size):
            batch = parts[start : start + batch_size]
            out.extend(work(searched, part, None) for part in batch)
            del batch
    if len(parts) > batch_size:
        gc.collect()
        trim_heap()
    return out


# Number of 128x128 opening parts batched per GPU pass (8 parts x 4 shifts = 32 boxes, 2 full `_GPU_BOX_CHUNK` waves).
_GPU_PART_BATCH: Final = 8


class _WithSolidsState(NamedTuple):
    """Per-item intermediate state for `_hits_over_batch_gpu` across batched `_open_undersides`/`_left_inside`."""

    triangles: MeshTriangles
    raw: FieldHits
    walls: SheetWalls
    code: npt.NDArray[np.uint8]
    cell: float
    rays: list[npt.NDArray[np.int64]]
    heights: list[npt.NDArray[np.float64]]
    steps: list[npt.NDArray[np.int64]]
    codes: list[npt.NDArray[np.uint8]]
    full: npt.NDArray[np.int64]
    full_code: npt.NDArray[np.uint8]
    started: npt.NDArray[np.int64] | None
    begun: FieldHits | None


def _prepare_with_solids_state(
    triangles: MeshTriangles,
    tile: TileHits,
    z_span: tuple[float, float],
    inside: tuple[npt.NDArray[np.int64], ...] | None,
    *,
    only_rays: npt.NDArray[np.bool_] | None = None,
) -> tuple[_WithSolidsState, npt.NDArray[np.int64] | None]:
    """Prepare one item's `_with_solids` state and optional `openings` hit indices for batched GPU `_depths`."""
    raw = _hits_over_raw(triangles, tile, z_span, only_rays=only_rays)
    count = raw.nx * raw.ny
    top = float(z_span[1])
    over = raw.heights > top - _WALL_EDGE
    rays: list[npt.NDArray[np.int64]] = []
    heights: list[npt.NDArray[np.float64]] = []
    steps: list[npt.NDArray[np.int64]] = []
    codes: list[npt.NDArray[np.uint8]] = []
    known_mat = triangles.material is not None
    walls = tile.walls
    keep = (walls.high >= z_span[0]) & (walls.low <= z_span[1])
    if only_rays is not None and len(walls.rays):
        keep &= only_rays[walls.rays]
    walls = SheetWalls(walls.rays[keep], walls.low[keep], walls.high[keep], walls.triangle[keep])
    code = np.zeros(len(walls.rays), np.uint8) if triangles.material is None else triangles.material[walls.triangle]
    full, full_code = np.zeros(0, np.int64), np.zeros(0, np.uint8)
    started: npt.NDArray[np.int64] | None = None
    begun: FieldHits | None = None
    open_some: npt.NDArray[np.int64] | None = None
    if triangles.mesh is not None:
        resolved = _resolve_inside(triangles.mesh, raw, top, tile.cell, clip=triangles.clip, inside=inside)
        entered = np.zeros(count, np.int64)
        np.add.at(entered, raw.rays[over], raw.crossing[raw.faces[over]])
        for k, face in enumerate(resolved):
            of_field = (
                np.ones(count, np.bool_)
                if triangles.own is None
                else np.zeros(count, np.bool_)
                if triangles.own.size == 0
                else np.where(face >= 0, triangles.own[np.maximum(face, 0)], False)
            )
            at_mask = (face >= 0) & (entered <= k) & of_field
            if only_rays is not None:
                at_mask &= only_rays
            at = np.flatnonzero(at_mask)
            rays.append(at)
            heights.append(np.full(len(at), top + (2 - k) * 2 * _WALL_EDGE))
            steps.append(np.ones(len(at), np.int64))
            codes.append(triangles.mesh.face_materials[face[at]] if known_mat else np.zeros(len(at), np.uint8))
        full, full_code = rays[0], codes[0]
        started = np.bincount(np.concatenate(rays), minlength=count)
        openings = triangles.mesh.openings
        if openings is not None:
            begun = _begun(raw, rays, heights, steps)
            corner = begun.origin.astype(np.float64)
            if only_rays is not None:
                cand_rays = np.flatnonzero(only_rays)
                known = np.zeros(count, np.bool_)
                if len(cand_rays):
                    known[cand_rays] = openings.over(
                        corner + np.stack(np.divmod(cand_rays, begun.ny), axis=1) * tile.cell
                    )
            else:
                known = openings.over(corner + np.stack(np.divmod(np.arange(count), begun.ny), axis=1) * tile.cell)
            some = np.flatnonzero(known[begun.rays])
            if len(some) > 0:
                open_some = some
    state = _WithSolidsState(
        triangles, raw, walls, code, tile.cell, rays, heights, steps, codes, full, full_code, started, begun
    )
    return state, open_some


def _finalize_with_solids_state(state: _WithSolidsState) -> FieldHits:
    """Assemble the final `FieldHits` (with `thin=None`) from a completed `_WithSolidsState`."""
    walked = None if state.triangles.mesh is None else state.triangles.mesh.walked
    starts = sum(len(part) for part in state.rays)
    for z_val, step_val in ((state.walls.high + _WALL_EDGE, 1), (state.walls.low - _WALL_EDGE, -1)):
        state.rays.append(state.walls.rays)
        state.heights.append(z_val)
        state.steps.append(np.full(len(z_val), step_val, np.int64))
        state.codes.append(state.code)
    more = np.concatenate(state.rays) if state.rays else np.zeros(0, np.int64)
    if len(more) == 0:
        return replace(state.raw, cell=state.cell, walked=walked, thin=None)
    step = np.concatenate(state.steps)
    walkable = np.concatenate([np.zeros(starts, np.bool_), step[starts:] > 0])
    hits = state.raw
    return FieldHits(
        hits.origin,
        hits.nx,
        hits.ny,
        np.concatenate([hits.rays, more]),
        np.concatenate([hits.faces, len(hits.crossing) + np.arange(len(more))]),
        np.concatenate([hits.heights, np.concatenate(state.heights)]),
        np.concatenate([hits.crossing, step]),
        np.concatenate([hits.walkable, walkable]),
        None if hits.material is None else np.concatenate([hits.material, np.concatenate(state.codes)]),
        state.full,
        state.full_code,
        None if hits.inner is None else np.concatenate([hits.inner, np.ones(len(more), np.bool_)]),
        cell=state.cell,
        walked=walked,
        thin=None,
    )


def _hits_over_batch_gpu(
    items: Sequence[
        tuple[
            MeshTriangles,
            TileHits,
            tuple[float, float],
            tuple[npt.NDArray[np.int64], ...] | None,
            npt.NDArray[np.bool_] | None,
        ]
    ],
) -> list[FieldHits]:
    """Batched `_hits_over_with_inside(..., compute_thin=False)` running `_open_undersides`/`_left_inside` on GPU."""
    if not items:
        return []
    from mapgen.sim._hullfield_gpu import depths_batch_gpu  # noqa: PLC0415

    states: list[_WithSolidsState] = []
    open_req_idx: list[int] = []
    open_depth_items: list[tuple[FieldHits, npt.NDArray[np.int64], npt.NDArray[np.int64] | None]] = []
    for idx, (triangles, tile, z_span, inside, only_rays) in enumerate(items):
        state, open_some = _prepare_with_solids_state(triangles, tile, z_span, inside, only_rays=only_rays)
        states.append(state)
        if open_some is not None and state.begun is not None:
            open_req_idx.append(idx)
            open_depth_items.append((state.begun, open_some, None))

    empty_cuts = (np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.int64))
    cuts_by_idx: dict[int, tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64]]] = {}
    if open_depth_items:
        open_depths = depths_batch_gpu(open_depth_items, need_extra=False)
        for idx, (rays_d, z_d, depth_d, _) in zip(open_req_idx, open_depths, strict=True):
            st = states[idx]
            assert st.begun is not None
            cuts = _open_undersides_from_depths(st.begun, st.triangles, st.cell, rays=rays_d, z=z_d, depth=depth_d)
            cuts_by_idx[idx] = cuts
            if len(cuts[0]):
                st.rays.append(cuts[0])
                st.heights.append(cuts[1])
                st.steps.append(cuts[2])
                st.codes.append(np.zeros(len(cuts[0]), np.uint8))

    left_req_idx: list[int] = []
    left_depth_items: list[tuple[FieldHits, npt.NDArray[np.int64], npt.NDArray[np.int64] | None]] = []
    for idx, st in enumerate(states):
        if st.begun is not None and st.started is not None and len(st.walls.rays):
            near, count = _left_inside_prepare(st.raw, cuts_by_idx.get(idx, empty_cuts), st.walls)
            if count > 0:
                left_req_idx.append(idx)
                left_depth_items.append((near, np.arange(count, dtype=np.int64), st.started))

    if left_depth_items:
        left_depths = depths_batch_gpu(left_depth_items, need_extra=True)
        for idx, (rays_d, z_d, _, extra_d) in zip(left_req_idx, left_depths, strict=True):
            st = states[idx]
            ray, height, step, wall = _left_inside_from_depths(st.walls, rays_d, z_d, extra_d)
            if len(ray):
                st.rays.append(ray)
                st.heights.append(height)
                st.steps.append(step)
                st.codes.append(st.code[wall])

    return [_finalize_with_solids_state(st) for st in states]


def _batch_parts_inside_caches_specs(
    whole: MeshTriangles,
    part_shift_specs: Sequence[Sequence[tuple[npt.NDArray[np.float32], int, int, float]]],
    windows: Sequence[tuple[float, float]],
) -> list[_InsideCache]:
    """Batch `solid_faces` once across all shifted grids and height windows of multiple parts from grid specs."""
    if whole.mesh is None:
        return [{} for _ in part_shift_specs]
    specs: list[tuple[npt.NDArray[np.float32], int, int, float, float]] = []
    owners: list[tuple[int, int, tuple[float, float]]] = []
    for p_idx, shift_specs in enumerate(part_shift_specs):
        for k, (origin, nx, ny, cell) in enumerate(shift_specs):
            for z_span in windows:
                specs.append((origin, nx, ny, cell, float(z_span[1])))
                owners.append((p_idx, k, z_span))
    results = _batch_solid_faces(whole.mesh, specs, clip=whole.clip)
    caches: list[_InsideCache] = [{} for _ in part_shift_specs]
    for (p_idx, k, z_span), res in zip(owners, results, strict=True):
        caches[p_idx][k, z_span] = res
    return caches


# Host RAM budget for caching per-part grids and `solid_faces` from `opening_cells_with_parts` to `unended_columns`.
_MAX_PART_CACHE_BYTES: Final = 2 * 1024 * 1024 * 1024


class _PreparedPart(NamedTuple):
    """Per-part merged grids and `solid_faces` state shared across `opening_cells_with_parts` and `unended_columns`."""

    grids: _HalfCellGrids
    inside_cache: _InsideCache


def _prepared_part_nbytes(prep: _PreparedPart) -> int:
    total = 0
    for entry in prep.inside_cache.values():
        total += sum(arr.nbytes for arr in entry)
    for spans in (prep.grids.seen, prep.grids.clipped):
        total += spans[0].nbytes + spans[1].nbytes + spans[2].nbytes
    return total


def _cells_in_keys(cells: npt.NDArray[np.int64], sorted_keys: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
    """Return a boolean mask of which rows of `cells` appear in sorted 1D `sorted_keys`."""
    if not len(sorted_keys) or not len(cells):
        return np.zeros(len(cells), np.bool_)
    wanted = _cell_keys(cells)
    pos = np.searchsorted(sorted_keys, wanted)
    out: npt.NDArray[np.bool_] = sorted_keys[np.minimum(pos, len(sorted_keys) - 1)] == wanted
    return out


def _premerge_grids_gpu(grids_list: list[_HalfCellGrids]) -> list[_HalfCellGrids]:
    """Batch-merge `seen` and `both_spans(seen, clipped)` once per part on GPU for reuse across shifts and passes."""
    from mapgen.sim._hullfield_gpu import merge_spans_batch_gpu  # noqa: PLC0415

    to_merge: list[Spans] = []
    seen_pos: list[int] = []
    all_pos: list[int | None] = []
    for g in grids_list:
        seen_pos.append(len(to_merge))
        to_merge.append(g.seen)
        if len(g.clipped[0]):
            all_pos.append(len(to_merge))
            to_merge.append(both_spans(g.seen, g.clipped))
        else:
            all_pos.append(None)
    merged = merge_spans_batch_gpu(to_merge)
    out: list[_HalfCellGrids] = []
    for g, sp, ap in zip(grids_list, seen_pos, all_pos, strict=True):
        s_m = merged[sp]
        a_m = merged[ap] if ap is not None else s_m
        out.append(replace(g, seen=s_m, seen_merged=True, all_merged=a_m))
    return out


def _prepare_gpu_part_batch(
    batch: Sequence[_Part],
    searched: _Searched,
) -> tuple[list[_HalfCellGrids], list[_InsideCache]]:
    """Build merged half-cell grids and batch `solid_faces` once for a chunk of opening parts (zero tile D2H)."""
    whole, windows = searched.triangles, searched.windows
    n_workers = min(_raster_workers(), len(batch))
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            raw_grids = list(pool.map(searched.grids_of, batch))
    else:
        raw_grids = [searched.grids_of(part) for part in batch]
    grids_list = _premerge_grids_gpu(raw_grids)
    part_shift_specs: list[list[tuple[npt.NDArray[np.float32], int, int, float]]] = []
    for part, grids in zip(batch, grids_list, strict=True):
        shift_specs = []
        for shift in grids.shifts:
            corner, nx, ny = _grid(part.box + np.tile(shift, 2), CELL)
            shift_specs.append((corner.astype(np.float32), nx, ny, CELL))
        part_shift_specs.append(shift_specs)
    inside_caches = _batch_parts_inside_caches_specs(whole, part_shift_specs, windows)
    return grids_list, inside_caches


def _half_grid_inside_specs(
    half_spec: tuple[npt.NDArray[np.float32], int, int, float],
    shift_specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float]],
    shift_solids: Sequence[npt.NDArray[np.int64]],
) -> tuple[npt.NDArray[np.int64], ...] | None:
    """Gather `solid_faces` for the half-cell grid (`CELL / 2`) from its four `CELL` sub-grid specs when aligned."""
    half_origin_f32, half_nx, half_ny, half_step = half_spec
    count = half_nx * half_ny
    if count == 0:
        return (np.zeros(0, np.int64),)
    half_origin = half_origin_f32.astype(np.float64)
    hi_idx, hj_idx = np.divmod(np.arange(count, dtype=np.int64), half_ny)
    a, b = hi_idx & 1, hj_idx & 1
    i, j = hi_idx >> 1, hj_idx >> 1
    out = np.full(count, -1, np.int64)
    covered = np.zeros(count, np.bool_)
    for k, ((origin_f32, nx, ny, cell), solid) in enumerate(zip(shift_specs, shift_solids, strict=True)):
        ak, bk = divmod(k, 2)
        expected = half_origin + np.array([ak * half_step, bk * half_step], np.float64)
        if not np.array_equal(origin_f32.astype(np.float64), expected) or cell != 2.0 * half_step:
            return None
        sel = (a == ak) & (b == bk) & (i < nx) & (j < ny)
        out[sel] = solid[i[sel] * ny + j[sel]]
        covered[sel] = True
    return (out,) if covered.all() else None


def _resolve_half_inside_specs(
    inside_cache: _InsideCache,
    windows: Sequence[tuple[float, float]],
    half_spec: tuple[npt.NDArray[np.float32], int, int, float],
    shift_specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float]],
) -> tuple[npt.NDArray[np.int64], ...] | None:
    """Resolve `solid_faces` for the half-cell grid from `inside_cache` using grid specs alone."""
    if not inside_cache or not windows:
        return None
    if (None, windows[-1]) in inside_cache:
        return (inside_cache[None, windows[-1]][0],)
    return _half_grid_inside_specs(
        half_spec, shift_specs, [inside_cache[k, windows[-1]][0] for k in range(len(shift_specs))]
    )


def _same_whole_and_sight_inside(
    whole: MeshTriangles,
    k: int,
    *,
    grids: _HalfCellGrids,
    windows: Sequence[tuple[float, float]],
    inside_cache: _InsideCache,
) -> bool:
    """Whether `grids` and `inside_cache` on shift `k` allow `sight` to reuse `whole` when geometry hits match."""
    if len(grids.clipped[0]) > 0:
        return False
    mesh = whole.mesh
    if mesh is None:
        return True
    has_see_through = bool(mesh.see_through_faces.any())
    has_no_floor = bool(mesh.no_floor_faces.any())
    for z_span in windows:
        entry = inside_cache.get((k, z_span))
        if entry is None or (len(entry) > 1 and (entry[1] >= 0).any()):
            return False
        if has_see_through or has_no_floor:
            view_in = entry[0]
            pos = view_in >= 0
            if pos.any():
                faces_in = view_in[pos]
                if (has_see_through and mesh.see_through_faces[faces_in].any()) or (
                    has_no_floor and mesh.no_floor_faces[faces_in].any()
                ):
                    return False
    return True


def _prepare_stream_vram_meta(
    total_cells: int,
    nx_list: Sequence[int],
    ny_list: Sequence[int],
    ray_offsets: Sequence[int],
    *,
    active_flags: Sequence[bool],
    owned_masks: Sequence[npt.NDArray[np.bool_]],
    col_grids: Sequence[npt.NDArray[np.int64]],
    counts: Sequence[int],
    reals: Sequence[Spans],
    interpret: bool,
) -> tuple[npt.NDArray[np.bool_], Any, Any, Any, Any, Any] | None:
    """Upload per-stream `ray_keep_mask`, `global_col_of_ray`, and conservative `real` spans to VRAM once."""
    import jax  # noqa: PLC0415

    from mapgen.sim._hullfield_gpu import (  # noqa: PLC0415
        _MIN_FLAT_CELLS_PAD,
        _SENTINEL_RAY,
        _next_pow4,
        _pad_1d,
        pack_real_spans_conservative_f32,
    )
    from mapgen.sim.gpu_raytrace import JAX_DEVICE_LOCK  # noqa: PLC0415

    max_cols = _SENTINEL_RAY // 4
    cells_pad = 1024 if (interpret and total_cells <= 1024) else _next_pow4(max(total_cells, 1), _MIN_FLAT_CELLS_PAD)
    ray_keep = np.zeros(total_cells, dtype=np.bool_)
    gcol_of_ray = np.zeros(total_cells, dtype=np.int32)
    real_c_parts: list[npt.NDArray[np.int32]] = []
    real_l_parts: list[npt.NDArray[np.float64]] = []
    real_h_parts: list[npt.NDArray[np.float64]] = []
    col_cursor = 0
    for act, nx, ny, off, omask, cgrid, cnt, real in zip(
        active_flags, nx_list, ny_list, ray_offsets, owned_masks, col_grids, counts, reals, strict=True
    ):
        if not act:
            continue
        if col_cursor + cnt >= max_cols:
            return None
        n_c = nx * ny
        if n_c > 0:
            ray_keep[off : off + n_c] = omask
            gcol_of_ray[off : off + n_c] = (cgrid + col_cursor).astype(np.int32)
        if len(real[0]) > 0:
            real_c_parts.append((real[0] + col_cursor).astype(np.int32))
            real_l_parts.append(real[1])
            real_h_parts.append(real[2])
        col_cursor += cnt

    real_gcol = np.concatenate(real_c_parts) if real_c_parts else np.zeros(0, dtype=np.int32)
    real_lo = np.concatenate(real_l_parts) if real_l_parts else np.zeros(0, dtype=np.float64)
    real_hi = np.concatenate(real_h_parts) if real_h_parts else np.zeros(0, dtype=np.float64)
    real_gcol_d, real_lo_up_d, real_hi_dn_d = pack_real_spans_conservative_f32(
        real_gcol, real_lo, real_hi, interpret=interpret
    )
    with JAX_DEVICE_LOCK:
        ray_keep_u8_d, gcol_of_ray_d = jax.device_put(
            (
                _pad_1d(ray_keep.astype(np.uint8), cells_pad, 0),
                _pad_1d(gcol_of_ray, cells_pad, 0),
            )
        )
    return ray_keep, ray_keep_u8_d, gcol_of_ray_d, real_gcol_d, real_lo_up_d, real_hi_dn_d


def _resolve_cached_inside(
    *,
    triangles: MeshTriangles,
    tile: TileHits,
    k: int | None,
    z_span: tuple[float, float],
    over_all: tuple[float, float] | None,
    inside_cache: _InsideCache,
    half_inside: tuple[npt.NDArray[np.int64], ...] | None,
) -> tuple[npt.NDArray[np.int64], ...] | None:
    """Look up precomputed `solid_faces` for one `(triangles, k, z_span)` query."""
    if k is None:
        return half_inside
    if (k, z_span) in inside_cache:
        return inside_cache[k, z_span] if triangles.clip else (inside_cache[k, z_span][0],)
    if over_all is not None and z_span == over_all:
        empty_inside = np.full(tile.nx * tile.ny, -1, np.int64)
        return (empty_inside, empty_inside) if triangles.clip else (empty_inside,)
    return None


def _opening_stream_real(grids: _HalfCellGrids, k: int | None, is_whole: bool) -> Spans:
    """Return the already-merged `real` spans for one `(grids, k, is_whole)` stream box."""
    if grids.seen_merged:
        src = grids.all_merged if (is_whole and grids.all_merged is not None) else grids.seen
        return grids.spans_of(k, src)
    kinds = (grids.seen, grids.clipped) if is_whole else (grids.seen,)
    own = [grids.spans_of(k, spans) for spans in kinds]
    return _merge_spans(own[0] if len(own) == 1 else both_spans(*own))


def _resolve_batch_half_insides(
    batch: Sequence[_Part],
    whole_batch: Any,
    inside_caches: Sequence[_InsideCache],
    windows: Sequence[tuple[float, float]],
    n_shifts: int,
) -> list[tuple[npt.NDArray[np.int64], ...] | None]:
    """Gather half-cell `solid_faces` for every part in `batch` from shifted `CELL` grid specs."""
    half_insides: list[tuple[npt.NDArray[np.int64], ...] | None] = []
    for p_idx, part in enumerate(batch):
        shift_specs = [
            (
                whole_batch.origins[p_idx * n_shifts + k],
                whole_batch.nx_list[p_idx * n_shifts + k],
                whole_batch.ny_list[p_idx * n_shifts + k],
                CELL,
            )
            for k in range(n_shifts)
        ]
        hc, hnx, hny = _grid(part.box, CELL / 2)
        half_insides.append(
            _resolve_half_inside_specs(
                inside_caches[p_idx], windows, (hc.astype(np.float32), hnx, hny, CELL / 2), shift_specs
            )
        )
    return half_insides


def _resolve_stream_inside_per_box(
    active_flags: Sequence[bool],
    p_indices: Sequence[int],
    k_list: Sequence[int | None],
    *,
    z_span: tuple[float, float],
    over_all: tuple[float, float] | None,
    triangles: MeshTriangles,
    inside_caches: Sequence[_InsideCache],
    half_insides: Sequence[tuple[npt.NDArray[np.int64], ...] | None],
) -> list[tuple[npt.NDArray[np.int64], ...] | None] | None:
    """Resolve per-box `solid_faces` tuples for one `(stream, z_span)` VRAM pass."""
    if over_all is not None and z_span == over_all:
        return None
    out: list[tuple[npt.NDArray[np.int64], ...] | None] = []
    for act, p_idx, k_val in zip(active_flags, p_indices, k_list, strict=True):
        if not act:
            out.append(None)
        elif k_val is None:
            out.append(half_insides[p_idx])
        else:
            ic = inside_caches[p_idx]
            if (k_val, z_span) in ic:
                out.append(ic[k_val, z_span] if triangles.clip else (ic[k_val, z_span][0],))
            else:
                out.append(None)
    return out


def _build_opening_stream_boxes(
    tile_batch: Any,
    *,
    is_whole: bool,
    is_half: bool,
    batch: Sequence[_Part],
    grids_list: Sequence[_HalfCellGrids],
    active_flags: Sequence[bool],
) -> tuple[
    list[int],
    list[int | None],
    list[npt.NDArray[np.bool_]],
    list[npt.NDArray[np.int64]],
    list[int],
    list[Spans],
    list[npt.NDArray[np.uint64] | None],
]:
    """Build per-box owned masks, column grids, and merged `real` spans for one `opening_cells` stream."""
    n_shifts = len(grids_list[0].shifts)
    cell = tile_batch.cell
    triangles = tile_batch.triangles
    p_indices: list[int] = []
    k_list: list[int | None] = []
    owned_masks: list[npt.NDArray[np.bool_]] = []
    col_grids: list[npt.NDArray[np.int64]] = []
    counts: list[int] = []
    reals: list[Spans] = []
    real_keys_list: list[npt.NDArray[np.uint64] | None] = []
    empty_span: Spans = (np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.float64))
    for b_idx, (origin, nx, ny, act) in enumerate(
        zip(tile_batch.origins, tile_batch.nx_list, tile_batch.ny_list, active_flags, strict=True)
    ):
        p_idx = b_idx if is_half else (b_idx // n_shifts)
        k_val: int | None = None if is_half else (b_idx % n_shifts)
        p_indices.append(p_idx)
        k_list.append(k_val)
        grids = grids_list[p_idx]
        count = int(grids.size.prod()) * n_shifts
        counts.append(count)
        if not act:
            owned_masks.append(np.zeros(nx * ny, np.bool_))
            col_grids.append(np.zeros(nx * ny, np.int64))
            reals.append(empty_span)
            real_keys_list.append(None)
            continue
        empty_grid = _no_hits(triangles, origin, nx, ny)
        owned_masks.append(batch[p_idx].owns(empty_grid, cell))
        col_grids.append(grids.columns_of(k_val, empty_grid))
        real = _opening_stream_real(grids, k_val, is_whole)
        reals.append(real)
        real_keys_list.append(_col_z_key(real[0], real[1]) if len(real[0]) and count < (1 << 24) else None)
    return p_indices, k_list, owned_masks, col_grids, counts, reals, real_keys_list


def _run_opening_stream_vram(
    tile_batch: Any,
    *,
    is_whole: bool,
    is_half: bool,
    batch: Sequence[_Part],
    grids_list: Sequence[_HalfCellGrids],
    inside_caches: Sequence[_InsideCache],
    half_insides: Sequence[tuple[npt.NDArray[np.int64], ...] | None],
    active_flags: Sequence[bool],
    z_spans: Sequence[tuple[float, float]],
    over_all: tuple[float, float],
    over_windows: Sequence[tuple[float, float]],
    found_per_part: list[list[npt.NDArray[np.int64]]],
    interpret: bool,
) -> bool:
    """Evaluate one VRAM `GpuTileBatch` stream across `z_spans` for `opening_cells`. Returns False on int32 overflow."""
    from mapgen.sim._hullfield_gpu_raster import tile_batch_uncovered_stretches_gpu  # noqa: PLC0415

    if not any(active_flags):
        return True
    n_shifts = len(grids_list[0].shifts)
    p_indices, k_list, owned_masks, col_grids, counts, reals, real_keys_list = _build_opening_stream_boxes(
        tile_batch,
        is_whole=is_whole,
        is_half=is_half,
        batch=batch,
        grids_list=grids_list,
        active_flags=active_flags,
    )
    vram_meta = _prepare_stream_vram_meta(
        tile_batch.total_cells,
        tile_batch.nx_list,
        tile_batch.ny_list,
        tile_batch.ray_offsets,
        active_flags=active_flags,
        owned_masks=owned_masks,
        col_grids=col_grids,
        counts=counts,
        reals=reals,
        interpret=interpret,
    )
    if vram_meta is None:
        return False
    ray_keep_np, ray_keep_u8_d, gcol_of_ray_d, real_gcol_d, real_lo_up_d, real_hi_dn_d = vram_meta

    for z_span in z_spans:
        inside_per_box = _resolve_stream_inside_per_box(
            active_flags,
            p_indices,
            k_list,
            z_span=z_span,
            over_all=over_all,
            triangles=tile_batch.triangles,
            inside_caches=inside_caches,
            half_insides=half_insides,
        )
        check_windows = over_windows if z_span == over_all else (z_span,)
        stretches = tile_batch_uncovered_stretches_gpu(
            tile_batch,
            z_span=z_span,
            ray_keep_mask_np=ray_keep_np,
            ray_keep_u8_d=ray_keep_u8_d,
            global_col_of_ray_d=gcol_of_ray_d,
            real_gcol_d=real_gcol_d,
            real_lo_up_d=real_lo_up_d,
            real_hi_dn_d=real_hi_dn_d,
            inside_per_box=inside_per_box,
            check_windows=check_windows,
            to_the_bottom=False,
            interpret=interpret,
        )
        if stretches is None:
            return False
        for b_idx, stretch in enumerate(stretches):
            if len(stretch[0]) == 0:
                continue
            p_idx = p_indices[b_idx]
            _, found_list = _eval_opening_more_than_item(
                (p_idx, col_grids[b_idx], counts[b_idx], reals[b_idx], real_keys_list[b_idx], check_windows),
                stretch,
                n_shifts,
            )
            found_per_part[p_idx].extend(found_list)
    return True


def _eval_opening_more_than_item(
    meta: tuple[
        int,
        npt.NDArray[np.int64],
        int,
        Spans,
        npt.NDArray[np.uint64] | None,
        Sequence[tuple[float, float]],
    ],
    stretch: tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
    n_shifts: int,
) -> tuple[int, list[npt.NDArray[np.int64]]]:
    p_idx, col_grid, count, real, real_keys, check_windows = meta
    rays, top, low = stretch
    column = col_grid[rays]
    return p_idx, [
        _more_than(
            count,
            (column, np.clip(low, lowest, highest), np.clip(top, lowest, highest)),
            real,
            other_merged=True,
            other_keys=real_keys,
        )
        // n_shifts
        for lowest, highest in check_windows
    ]


def _run_opening_batch_vram(
    batch: Sequence[_Part],
    searched: _Searched,
    *,
    sight: MeshTriangles,
    over_windows: Sequence[tuple[float, float]],
    grids_list: Sequence[_HalfCellGrids],
    inside_caches: Sequence[_InsideCache],
    found_per_part: list[list[npt.NDArray[np.int64]]],
    interpret: bool,
) -> bool:
    """Run whole, sight, and half-cell VRAM streams for one chunk of `opening_cells` parts."""
    from mapgen.sim._hullfield_gpu_raster import (  # noqa: PLC0415
        build_gpu_tile_batch,
        derive_sight_gpu_tile_batch,
    )

    whole, over_all, windows = searched.triangles, searched.over_all, searched.windows
    n_shifts = len(grids_list[0].shifts)
    all_boxes = [
        part.box + np.tile(shift, 2) for part, grids in zip(batch, grids_list, strict=True) for shift in grids.shifts
    ]
    whole_batch = build_gpu_tile_batch(whole, all_boxes, CELL, interpret=interpret)
    if whole_batch is None:
        return False
    sight_batch, same_ws_box = derive_sight_gpu_tile_batch(
        whole, sight, whole_batch, all_boxes, CELL, interpret=interpret
    )
    half_insides = _resolve_batch_half_insides(batch, whole_batch, inside_caches, windows, n_shifts)

    ok = _run_opening_stream_vram(
        whole_batch,
        is_whole=True,
        is_half=False,
        batch=batch,
        grids_list=grids_list,
        inside_caches=inside_caches,
        half_insides=half_insides,
        active_flags=[True] * len(all_boxes),
        z_spans=(over_all, *windows),
        over_all=over_all,
        over_windows=over_windows,
        found_per_part=found_per_part,
        interpret=interpret,
    )
    del whole_batch
    if not ok or sight_batch is None:
        return False

    sight_active = [
        not (
            bool(same_ws_box[p_idx * n_shifts + k])
            and _same_whole_and_sight_inside(
                whole, k, grids=grids_list[p_idx], windows=windows, inside_cache=inside_caches[p_idx]
            )
        )
        for p_idx in range(len(batch))
        for k in range(n_shifts)
    ]
    ok = _run_opening_stream_vram(
        sight_batch,
        is_whole=False,
        is_half=False,
        batch=batch,
        grids_list=grids_list,
        inside_caches=inside_caches,
        half_insides=half_insides,
        active_flags=sight_active,
        z_spans=(over_all, *windows),
        over_all=over_all,
        over_windows=over_windows,
        found_per_part=found_per_part,
        interpret=interpret,
    )
    del sight_batch
    if not ok:
        return False

    half_batch = build_gpu_tile_batch(sight, [part.box for part in batch], CELL / 2, interpret=interpret)
    if half_batch is None:
        return False
    return _run_opening_stream_vram(
        half_batch,
        is_whole=False,
        is_half=True,
        batch=batch,
        grids_list=grids_list,
        inside_caches=inside_caches,
        half_insides=half_insides,
        active_flags=[True] * len(batch),
        z_spans=windows[-1:],
        over_all=over_all,
        over_windows=over_windows,
        found_per_part=found_per_part,
        interpret=interpret,
    )


def _opening_cells_parts_gpu(
    parts: Sequence[_Part],
    searched: _Searched,
    *,
    part_cache: dict[int, _PreparedPart] | None = None,
) -> list[npt.NDArray[np.int64]]:
    """Run `opening_cells` across `parts` in VRAM-resident GPU batches (zero bulk tile/stretch D2H)."""
    if not parts:
        return []
    from mapgen.sim._hullfield_gpu_raster import _default_interpret  # noqa: PLC0415

    sight = sight_triangles(searched.triangles)
    over_windows = _maximal_windows(searched.windows)
    interp = _default_interpret()
    out: list[npt.NDArray[np.int64]] = []
    cached_bytes = 0
    for start in range(0, len(parts), _GPU_PART_BATCH):
        batch = parts[start : start + _GPU_PART_BATCH]
        grids_list, inside_caches = _prepare_gpu_part_batch(batch, searched)
        found_per_part: list[list[npt.NDArray[np.int64]]] = [[] for _ in batch]
        ok = _run_opening_batch_vram(
            batch,
            searched,
            sight=sight,
            over_windows=over_windows,
            grids_list=grids_list,
            inside_caches=inside_caches,
            found_per_part=found_per_part,
            interpret=interp,
        )
        if not ok:
            for local_i, part in enumerate(batch):
                out.append(_cells_of_part_single(searched, part, inside_caches[local_i]))
        else:
            for grids, found in zip(grids_list, found_per_part, strict=True):
                out.append(grids.cells[np.unique(np.concatenate(found))] if found else np.zeros((0, 2), np.int64))
        if part_cache is not None and cached_bytes < _MAX_PART_CACHE_BYTES:
            for local_i, (grids, ic) in enumerate(zip(grids_list, inside_caches, strict=True)):
                prep = _PreparedPart(grids, ic)
                sz = _prepared_part_nbytes(prep)
                if cached_bytes + sz <= _MAX_PART_CACHE_BYTES:
                    part_cache[start + local_i] = prep
                    cached_bytes += sz
        del batch, grids_list, inside_caches

    if len(parts) > _GPU_PART_BATCH:
        gc.collect()
        trim_heap()
    return out


def _same_openings_clip(openings: Openings | None, cells: npt.NDArray[np.int64]) -> bool:
    """Whether `openings` has identical `clip=True` and `clip=False` intervals on every cell in `cells`."""
    if openings is None or len(cells) == 0:
        return True
    wanted = np.sort(_cell_keys(cells))
    rows_t, keys_t = openings._rows[True]
    rows_f, keys_f = openings._rows[False]
    st_t = np.searchsorted(keys_t, wanted, side="left")
    en_t = np.searchsorted(keys_t, wanted, side="right")
    st_f = np.searchsorted(keys_f, wanted, side="left")
    en_f = np.searchsorted(keys_f, wanted, side="right")
    cnt_t = en_t - st_t
    cnt_f = en_f - st_f
    if not np.array_equal(cnt_t, cnt_f):
        return False
    tot = int(cnt_t.sum())
    if tot == 0:
        return True
    has = cnt_t > 0
    st_t, cnt_t, st_f = st_t[has], cnt_t[has], st_f[has]
    off = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(cnt_t) - cnt_t, cnt_t)
    idx_t = rows_t[np.repeat(st_t, cnt_t) + off]
    idx_f = rows_f[np.repeat(st_f, cnt_t) + off]
    return bool(
        np.array_equal(openings.low[idx_t], openings.low[idx_f])
        and np.array_equal(openings.high[idx_t], openings.high[idx_f])
        and np.array_equal(openings.mask[idx_t], openings.mask[idx_f])
    )


def _same_sheet_faces_in_box(
    whole: MeshTriangles,
    sight: MeshTriangles,
    box: npt.NDArray[np.float64],
    cell: float,
) -> bool:
    """Whether `whole` and `sight` have identical displacement sheet faces overlapping `box` expanded by `cell / 2`."""
    w_ids = whole.sheet_ids if whole.sheet_ids is not None else np.flatnonzero(whole.sheet)
    s_ids = sight.sheet_ids if sight.sheet_ids is not None else np.flatnonzero(sight.sheet)
    if len(w_ids) == 0 and len(s_ids) == 0:
        return True
    mesh = whole.mesh
    if (
        mesh is not None
        and whole.own is not None
        and sight.own is not None
        and whole.own.shape == sight.own.shape
        and not (mesh.sheet_faces & (whole.own != sight.own)).any()
    ):
        return True
    half = cell / 2.0
    lo_x, lo_y, hi_x, hi_y = float(box[0]) - half, float(box[1]) - half, float(box[2]) + half, float(box[3]) + half

    def _near_tri(tris: MeshTriangles, ids: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        if len(ids) == 0:
            return np.zeros((0, 3, 3), np.float64)
        lo, hi = tris.lo[ids], tris.hi[ids]
        near = (hi[:, 0] >= lo_x) & (lo[:, 0] <= hi_x) & (hi[:, 1] >= lo_y) & (lo[:, 1] <= hi_y)
        return tris.tri[ids[near]]

    w_tri = _near_tri(whole, w_ids)
    s_tri = _near_tri(sight, s_ids)
    return len(w_tri) == len(s_tri) and (len(w_tri) == 0 or bool(np.array_equal(w_tri, s_tri)))


def _has_nearby_clip_solids(searched: _Searched, part: _Part) -> bool:
    """Whether any clip solid overlaps `part`'s world cells expanded by 1 unit (crack shift reach)."""
    if searched.indexed_solids is not None:
        clips_idx = searched.indexed_solids[1]
        if clips_idx.count == 0:
            return False
        lo_x = float(np.floor(part.box[0] / OPENING_CELL) - 2) * OPENING_CELL - 1.0
        lo_y = float(np.floor(part.box[1] / OPENING_CELL) - 2) * OPENING_CELL - 1.0
        hi_x = float(np.ceil(part.box[2] / OPENING_CELL) + 3) * OPENING_CELL + 1.0
        hi_y = float(np.ceil(part.box[3] / OPENING_CELL) + 3) * OPENING_CELL + 1.0
        return len(clips_idx.over_bbox(lo_x, lo_y, hi_x, hi_y)) > 0
    return len(searched.solids[1]) > 0


def _merge_sorted_disjoint_widened(spans: Spans) -> Spans:
    """Merge `_as_stored(sp)` in O(N) when `sp` is already merged (sorted by `(col, lo)` with disjoint intervals)."""
    col, lo, hi = spans
    n = len(col)
    if n <= 1:
        return spans
    same = col[1:] == col[:-1]
    if not np.any(same & (lo[1:] <= hi[:-1])):
        return col, lo, hi
    fresh = np.ones(n, np.bool_)
    fresh[1:] = (~same) | (lo[1:] > hi[:-1])
    at = np.flatnonzero(fresh)
    end = np.empty_like(at)
    end[:-1] = at[1:] - 1
    end[-1] = n - 1
    return col[at], lo[at], hi[end]


def _filter_spans_by_cells(spans: Spans, cell_mask: npt.NDArray[np.bool_], n_shifts: int) -> Spans:
    """Keep only spans whose world cell `col // n_shifts` is marked True in `cell_mask`."""
    if not len(spans[0]):
        return spans
    keep = cell_mask[spans[0] >> 2] if n_shifts == 4 else cell_mask[spans[0] // n_shifts]
    if keep.all():
        return spans
    if not keep.any():
        return np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.float64)
    return spans[0][keep], spans[1][keep], spans[2][keep]


def _prepare_unended_real_entry(
    grids: _HalfCellGrids,
    kinds: tuple[Spans, ...],
    k: int | None,
    *,
    col_grid: npt.NDArray[np.int64],
    owned_mask: npt.NDArray[np.bool_],
    cell_in_openings: npt.NDArray[np.bool_] | None,
    sheets: SheetWalls,
) -> tuple[bool, Spans]:
    """Build one filtered `unended_columns` real-span set; returns `(already_merged, spans)`."""
    n_shifts = len(grids.shifts)
    if len(sheets.rays):
        s_keep = owned_mask[sheets.rays]
        if not s_keep.all():
            sheets = SheetWalls(sheets.rays[s_keep], sheets.low[s_keep], sheets.high[s_keep], sheets.triangle[s_keep])
    if grids.seen_merged:
        src = grids.all_merged if (len(kinds) > 1 and grids.all_merged is not None) else grids.seen
        sp = grids.spans_of(k, src)
        if cell_in_openings is not None:
            sp = _filter_spans_by_cells(sp, cell_in_openings, n_shifts)
        widened = _as_stored(sp)
        if len(sheets.rays) == 0:
            return True, _merge_sorted_disjoint_widened(widened)
        real: Spans = (col_grid[sheets.rays], sheets.low - _SAME, sheets.high + _SAME)
        return False, both_spans(real, widened)
    real = (col_grid[sheets.rays], sheets.low - _SAME, sheets.high + _SAME)
    for spans in kinds:
        sp = grids.spans_of(k, spans)
        if cell_in_openings is not None:
            sp = _filter_spans_by_cells(sp, cell_in_openings, n_shifts)
        real = both_spans(real, _as_stored(sp))
    return False, real


def _batch_unended_reals_vram(
    entries: Sequence[
        tuple[
            _HalfCellGrids,
            MeshTriangles,
            tuple[Spans, ...],
            float,
            npt.NDArray[np.float64],
            int | None,
            npt.NDArray[np.int64],
            npt.NDArray[np.bool_],
            npt.NDArray[np.bool_] | None,
        ]
    ],
    whole: MeshTriangles,
) -> list[Spans]:
    """Batch GPU `sheet_columns` and `merge_spans` for all active `unended_columns` stream boxes."""
    from mapgen.sim._hullfield_gpu import merge_spans_batch_gpu  # noqa: PLC0415
    from mapgen.sim._hullfield_gpu_raster import sheet_columns_batch_gpu  # noqa: PLC0415

    sheet_groups: dict[tuple[bool, float], tuple[MeshTriangles, list[int], list[npt.NDArray[np.float64]]]] = {}
    for entry_idx, entry in enumerate(entries):
        triangles, cell, box_shifted = entry[1], entry[3], entry[4]
        g_key = (triangles is whole, float(cell))
        if g_key not in sheet_groups:
            sheet_groups[g_key] = (triangles, [], [])
        sheet_groups[g_key][1].append(entry_idx)
        sheet_groups[g_key][2].append(box_shifted)

    empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
    sheets_by_entry: list[SheetWalls] = [SheetWalls(empty_i, empty_f, empty_f, empty_i)] * len(entries)
    for (_, cell_f), (tri_g, e_indices, boxes_g) in sheet_groups.items():
        for e_idx, sh in zip(e_indices, sheet_columns_batch_gpu(tri_g, boxes_g, cell_f), strict=True):
            sheets_by_entry[e_idx] = sh

    results: list[Spans] = [(empty_i, empty_f, empty_f)] * len(entries)
    to_merge_idx: list[int] = []
    to_merge_raw: list[Spans] = []
    for entry_idx, entry in enumerate(entries):
        done, real = _prepare_unended_real_entry(
            entry[0],
            entry[2],
            entry[5],
            col_grid=entry[6],
            owned_mask=entry[7],
            cell_in_openings=entry[8],
            sheets=sheets_by_entry[entry_idx],
        )
        if done:
            results[entry_idx] = real
        else:
            to_merge_idx.append(entry_idx)
            to_merge_raw.append(real)
    if to_merge_raw:
        for e_idx, merged in zip(to_merge_idx, merge_spans_batch_gpu(to_merge_raw), strict=True):
            results[e_idx] = merged
    return results


def _resolve_unended_suspects(
    grids: _HalfCellGrids,
    suspects: Sequence[_Suspects],
    solids: tuple[Sequence[Solid], Sequence[Solid]],
) -> npt.NDArray[np.float64]:
    """Filter suspect unended columns of one part against `crack_spans`."""
    if not suspects:
        return np.zeros((0, 2))
    n_shifts = len(grids.shifts)
    count = int(grids.size.prod()) * n_shifts
    cells = np.unique(np.concatenate([one.column for one in suspects]) // n_shifts)
    cracks = [
        (cells[at // n_shifts] * n_shifts + at % n_shifts, bottom, top)
        for at, bottom, top in crack_spans(*solids, grids.cells[cells], grids.corners % OPENING_CELL)
    ]
    found = [np.zeros((0, 2))]
    for one in suspects:
        real = both_spans(one.real, _as_stored(grids.spans_of(one.grid, cracks[one.clip])))
        found.append(one.places[np.isin(one.column, _more_than(count, one.held, real))])
    return np.unique(np.concatenate(found), axis=0)


def _prepare_gpu_part_batch_cached(
    batch: Sequence[_Part],
    batch_indices: Sequence[int],
    searched: _Searched,
    part_cache: dict[int, _PreparedPart] | None,
) -> tuple[list[_HalfCellGrids], list[_InsideCache]]:
    """Reuse cached `_PreparedPart` entries when available, preparing only missing parts on GPU."""
    if not part_cache:
        return _prepare_gpu_part_batch(batch, searched)
    cached_items: list[_PreparedPart | None] = [part_cache.pop(idx, None) for idx in batch_indices]
    miss_pos = [i for i, item in enumerate(cached_items) if item is None]
    if miss_pos:
        miss_parts = [batch[i] for i in miss_pos]
        m_grids, m_inside = _prepare_gpu_part_batch(miss_parts, searched)
        for k, pos in enumerate(miss_pos):
            cached_items[pos] = _PreparedPart(m_grids[k], m_inside[k])
    resolved = [item for item in cached_items if item is not None]
    return [p.grids for p in resolved], [p.inside_cache for p in resolved]


def _eval_unended_more_than_item(
    meta: tuple[
        int,
        bool,
        int | None,
        float,
        npt.NDArray[np.float32],
        int,
        npt.NDArray[np.bool_],
        npt.NDArray[np.int64],
        int,
        Spans,
        npt.NDArray[np.uint64] | None,
        float,
    ],
    raw_stretch: tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
) -> tuple[int, _Suspects | None]:
    p_idx, is_whole, k, cell, origin, ny, owned_mask, col_grid, count, real, real_keys, bottom = meta
    rays, high, low = _to_the_bottom(*raw_stretch, bottom)
    if len(rays) == 0:
        return p_idx, None
    held = col_grid[rays], low, high
    bad_cols = _more_than(count, held, real, other_merged=True, other_keys=real_keys)
    bad = np.flatnonzero(np.isin(col_grid, bad_cols) & owned_mask) if len(bad_cols) else np.zeros(0, np.int64)
    if len(bad) == 0:
        return p_idx, None
    places = origin.astype(np.float64)[:2] + np.stack(np.divmod(bad, ny), axis=1) * cell
    some = col_grid[bad]
    return p_idx, _Suspects(is_whole, k, places, some, _in_columns(held, some), _in_columns(real, some))


def _build_unended_stream_boxes(
    tile_batch: Any,
    *,
    is_whole: bool,
    is_half: bool,
    whole: MeshTriangles,
    batch: Sequence[_Part],
    grids_list: Sequence[_HalfCellGrids],
    cell_in_openings_list: Sequence[npt.NDArray[np.bool_] | None],
    active_flags: Sequence[bool],
) -> tuple[
    list[bool],
    list[int],
    list[int | None],
    list[npt.NDArray[np.bool_]],
    list[npt.NDArray[np.int64]],
    list[int],
    list[Spans],
    list[npt.NDArray[np.uint64] | None],
]:
    """Build per-box owned masks, column grids, and GPU-merged `real` spans for one `unended_columns` stream."""
    n_shifts = len(grids_list[0].shifts)
    cell = tile_batch.cell
    triangles = tile_batch.triangles
    n_boxes = len(tile_batch.boxes)
    p_indices: list[int] = []
    k_list: list[int | None] = []
    owned_masks: list[npt.NDArray[np.bool_]] = []
    col_grids: list[npt.NDArray[np.int64]] = []
    counts: list[int] = []
    eff_active = list(active_flags)
    real_entries: list[
        tuple[
            _HalfCellGrids,
            MeshTriangles,
            tuple[Spans, ...],
            float,
            npt.NDArray[np.float64],
            int | None,
            npt.NDArray[np.int64],
            npt.NDArray[np.bool_],
            npt.NDArray[np.bool_] | None,
        ]
    ] = []
    real_entry_boxes: list[int] = []
    for b_idx, (box, origin, nx, ny) in enumerate(
        zip(tile_batch.boxes, tile_batch.origins, tile_batch.nx_list, tile_batch.ny_list, strict=True)
    ):
        p_idx = b_idx if is_half else (b_idx // n_shifts)
        k_val: int | None = None if is_half else (b_idx % n_shifts)
        p_indices.append(p_idx)
        k_list.append(k_val)
        grids = grids_list[p_idx]
        counts.append(int(grids.size.prod()) * n_shifts)
        if not eff_active[b_idx]:
            owned_masks.append(np.zeros(nx * ny, np.bool_))
            col_grids.append(np.zeros(nx * ny, np.int64))
            continue
        empty_grid = _no_hits(triangles, origin, nx, ny)
        col_grid = grids.columns_of(k_val, empty_grid)
        owned_mask = batch[p_idx].owns(empty_grid, cell)
        cio = cell_in_openings_list[p_idx]
        if cio is not None:
            owned_mask = owned_mask & cio[col_grid // n_shifts]
            if not owned_mask.any():
                eff_active[b_idx] = False
                owned_masks.append(owned_mask)
                col_grids.append(col_grid)
                continue
        owned_masks.append(owned_mask)
        col_grids.append(col_grid)
        kinds: tuple[Spans, ...] = (grids.seen, grids.clipped) if is_whole else (grids.seen,)
        real_entries.append((grids, triangles, kinds, cell, box, k_val, col_grid, owned_mask, cio))
        real_entry_boxes.append(b_idx)

    empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
    reals: list[Spans] = [(empty_i, empty_f, empty_f)] * n_boxes
    real_keys_list: list[npt.NDArray[np.uint64] | None] = [None] * n_boxes
    if real_entry_boxes:
        for b_idx, real in zip(real_entry_boxes, _batch_unended_reals_vram(real_entries, whole), strict=True):
            reals[b_idx] = real
            real_keys_list[b_idx] = _col_z_key(real[0], real[1]) if len(real[0]) and counts[b_idx] < (1 << 24) else None
    return eff_active, p_indices, k_list, owned_masks, col_grids, counts, reals, real_keys_list


def _run_unended_stream_vram(
    tile_batch: Any,
    *,
    is_whole: bool,
    is_half: bool,
    whole: MeshTriangles,
    batch: Sequence[_Part],
    grids_list: Sequence[_HalfCellGrids],
    inside_caches: Sequence[_InsideCache],
    half_insides: Sequence[tuple[npt.NDArray[np.int64], ...] | None],
    cell_in_openings_list: Sequence[npt.NDArray[np.bool_] | None],
    active_flags: Sequence[bool],
    z_spans: Sequence[tuple[float, float]],
    suspects_per_part: list[list[_Suspects]],
    interpret: bool,
) -> bool:
    """Evaluate one VRAM `GpuTileBatch` stream across `z_spans` for `unended_columns`."""
    from mapgen.sim._hullfield_gpu_raster import tile_batch_uncovered_stretches_gpu  # noqa: PLC0415

    if not any(active_flags):
        return True
    eff_active, p_indices, k_list, owned_masks, col_grids, counts, reals, real_keys_list = _build_unended_stream_boxes(
        tile_batch,
        is_whole=is_whole,
        is_half=is_half,
        whole=whole,
        batch=batch,
        grids_list=grids_list,
        cell_in_openings_list=cell_in_openings_list,
        active_flags=active_flags,
    )
    if not any(eff_active):
        return True

    vram_meta = _prepare_stream_vram_meta(
        tile_batch.total_cells,
        tile_batch.nx_list,
        tile_batch.ny_list,
        tile_batch.ray_offsets,
        active_flags=eff_active,
        owned_masks=owned_masks,
        col_grids=col_grids,
        counts=counts,
        reals=reals,
        interpret=interpret,
    )
    if vram_meta is None:
        return False
    ray_keep_np, ray_keep_u8_d, gcol_of_ray_d, real_gcol_d, real_lo_up_d, real_hi_dn_d = vram_meta

    cell = tile_batch.cell
    for heights in z_spans:
        inside_per_box = _resolve_stream_inside_per_box(
            eff_active,
            p_indices,
            k_list,
            z_span=heights,
            over_all=None,
            triangles=tile_batch.triangles,
            inside_caches=inside_caches,
            half_insides=half_insides,
        )
        stretches = tile_batch_uncovered_stretches_gpu(
            tile_batch,
            z_span=heights,
            ray_keep_mask_np=ray_keep_np,
            ray_keep_u8_d=ray_keep_u8_d,
            global_col_of_ray_d=gcol_of_ray_d,
            real_gcol_d=real_gcol_d,
            real_lo_up_d=real_lo_up_d,
            real_hi_dn_d=real_hi_dn_d,
            inside_per_box=inside_per_box,
            check_windows=None,
            to_the_bottom=True,
            interpret=interpret,
        )
        if stretches is None:
            return False
        for b_idx, stretch in enumerate(stretches):
            if len(stretch[0]) == 0:
                continue
            p_idx = p_indices[b_idx]
            _, suspect = _eval_unended_more_than_item(
                (
                    p_idx,
                    is_whole,
                    k_list[b_idx],
                    cell,
                    tile_batch.origins[b_idx],
                    tile_batch.ny_list[b_idx],
                    owned_masks[b_idx],
                    col_grids[b_idx],
                    counts[b_idx],
                    reals[b_idx],
                    real_keys_list[b_idx],
                    heights[0],
                ),
                stretch,
            )
            if suspect is not None:
                suspects_per_part[p_idx].append(suspect)
    return True


def _unended_sight_active_flags(
    batch: Sequence[_Part],
    searched: _Searched,
    *,
    sight: MeshTriangles,
    grids_list: Sequence[_HalfCellGrids],
    inside_caches: Sequence[_InsideCache],
    cell_in_openings_list: Sequence[npt.NDArray[np.bool_] | None],
    part_active: Sequence[bool],
    all_boxes: Sequence[npt.NDArray[np.float64]],
    same_ws_box: npt.NDArray[np.bool_],
) -> list[bool]:
    """Determine which shifted `sight` boxes cannot reuse `whole` results in `unended_columns`."""
    whole, windows = searched.triangles, searched.windows
    openings = None if whole.mesh is None else whole.mesh.openings
    n_shifts = len(grids_list[0].shifts)
    sight_active: list[bool] = []
    for p_idx, (part, grids, cio) in enumerate(zip(batch, grids_list, cell_in_openings_list, strict=True)):
        if not part_active[p_idx]:
            sight_active.extend([False] * n_shifts)
            continue
        active_cells = grids.cells[cio] if cio is not None else grids.cells
        same_openings = _same_openings_clip(openings, active_cells)
        no_nearby_clips = not _has_nearby_clip_solids(searched, part)
        for k in range(n_shifts):
            b_idx = p_idx * n_shifts + k
            skip = (
                same_openings
                and no_nearby_clips
                and bool(same_ws_box[b_idx])
                and _same_whole_and_sight_inside(
                    whole, k, grids=grids, windows=windows, inside_cache=inside_caches[p_idx]
                )
                and _same_sheet_faces_in_box(whole, sight, all_boxes[b_idx], CELL)
            )
            sight_active.append(not skip)
    return sight_active


def _run_unended_batch_vram(
    batch: Sequence[_Part],
    searched: _Searched,
    *,
    sight: MeshTriangles,
    grids_list: Sequence[_HalfCellGrids],
    inside_caches: Sequence[_InsideCache],
    cell_in_openings_list: Sequence[npt.NDArray[np.bool_] | None],
    part_active: Sequence[bool],
    suspects_per_part: list[list[_Suspects]],
    interpret: bool,
) -> bool:
    """Run whole, sight, and half-cell VRAM streams for one chunk of `unended_columns` parts."""
    from mapgen.sim._hullfield_gpu_raster import (  # noqa: PLC0415
        build_gpu_tile_batch,
        derive_sight_gpu_tile_batch,
    )

    whole, windows = searched.triangles, searched.windows
    n_shifts = len(grids_list[0].shifts)
    all_boxes = [
        part.box + np.tile(shift, 2) for part, grids in zip(batch, grids_list, strict=True) for shift in grids.shifts
    ]
    whole_batch = build_gpu_tile_batch(whole, all_boxes, CELL, interpret=interpret)
    if whole_batch is None:
        return False
    sight_batch, same_ws_box = derive_sight_gpu_tile_batch(
        whole, sight, whole_batch, all_boxes, CELL, interpret=interpret
    )
    half_insides = _resolve_batch_half_insides(batch, whole_batch, inside_caches, windows, n_shifts)

    whole_active = [part_active[p_idx] for p_idx in range(len(batch)) for _ in range(n_shifts)]
    ok = _run_unended_stream_vram(
        whole_batch,
        is_whole=True,
        is_half=False,
        whole=whole,
        batch=batch,
        grids_list=grids_list,
        inside_caches=inside_caches,
        half_insides=half_insides,
        cell_in_openings_list=cell_in_openings_list,
        active_flags=whole_active,
        z_spans=windows,
        suspects_per_part=suspects_per_part,
        interpret=interpret,
    )
    del whole_batch
    if not ok or sight_batch is None:
        return False

    sight_active = _unended_sight_active_flags(
        batch,
        searched,
        sight=sight,
        grids_list=grids_list,
        inside_caches=inside_caches,
        cell_in_openings_list=cell_in_openings_list,
        part_active=part_active,
        all_boxes=all_boxes,
        same_ws_box=same_ws_box,
    )
    ok = _run_unended_stream_vram(
        sight_batch,
        is_whole=False,
        is_half=False,
        whole=whole,
        batch=batch,
        grids_list=grids_list,
        inside_caches=inside_caches,
        half_insides=half_insides,
        cell_in_openings_list=cell_in_openings_list,
        active_flags=sight_active,
        z_spans=windows,
        suspects_per_part=suspects_per_part,
        interpret=interpret,
    )
    del sight_batch
    if not ok:
        return False

    half_batch = build_gpu_tile_batch(sight, [part.box for part in batch], CELL / 2, interpret=interpret)
    if half_batch is None:
        return False
    return _run_unended_stream_vram(
        half_batch,
        is_whole=False,
        is_half=True,
        whole=whole,
        batch=batch,
        grids_list=grids_list,
        inside_caches=inside_caches,
        half_insides=half_insides,
        cell_in_openings_list=cell_in_openings_list,
        active_flags=part_active,
        z_spans=windows[-1:],
        suspects_per_part=suspects_per_part,
        interpret=interpret,
    )


def _unended_parts_gpu(
    parts: Sequence[_Part],
    searched: _Searched,
    *,
    part_indices: Sequence[int] | None = None,
    part_cache: dict[int, _PreparedPart] | None = None,
    opening_cell_keys: npt.NDArray[np.int64] | None = None,
) -> list[npt.NDArray[np.float64]]:
    """Run `unended_columns` across `parts` in VRAM-resident GPU batches (zero bulk tile/stretch D2H)."""
    if not parts:
        return []
    from mapgen.sim._hullfield_gpu_raster import _default_interpret  # noqa: PLC0415

    sight = sight_triangles(searched.triangles)
    interp = _default_interpret()
    indices = list(range(len(parts))) if part_indices is None else list(part_indices)
    out: list[npt.NDArray[np.float64]] = []
    for start in range(0, len(parts), _GPU_PART_BATCH):
        batch = parts[start : start + _GPU_PART_BATCH]
        batch_indices = indices[start : start + _GPU_PART_BATCH]
        grids_list, inside_caches = _prepare_gpu_part_batch_cached(batch, batch_indices, searched, part_cache)
        cell_in_openings_list = [
            _cells_in_keys(grids.cells, opening_cell_keys) if opening_cell_keys is not None else None
            for grids in grids_list
        ]
        part_active = [cio is None or bool(cio.any()) for cio in cell_in_openings_list]
        if not any(part_active):
            out.extend(np.zeros((0, 2)) for _ in batch)
            del batch, grids_list, inside_caches
            continue

        suspects_per_part: list[list[_Suspects]] = [[] for _ in batch]
        ok = _run_unended_batch_vram(
            batch,
            searched,
            sight=sight,
            grids_list=grids_list,
            inside_caches=inside_caches,
            cell_in_openings_list=cell_in_openings_list,
            part_active=part_active,
            suspects_per_part=suspects_per_part,
            interpret=interp,
        )
        if not ok:
            for local_i, part in enumerate(batch):
                out.append(
                    _unended_of_part(
                        searched,
                        part,
                        raster_workers=1,
                        inside_cache=inside_caches[local_i],
                        opening_cell_keys=opening_cell_keys,
                    )
                )
        else:
            for grids, suspects in zip(grids_list, suspects_per_part, strict=True):
                out.append(_resolve_unended_suspects(grids, suspects, searched.solids))
        del batch, grids_list, inside_caches

    if len(parts) > _GPU_PART_BATCH:
        gc.collect()
        trim_heap()
    return out


def opening_cells_with_parts(
    mesh: CollisionMesh,
    box: npt.NDArray[np.float64],
    windows: Sequence[tuple[float, float]],
    solids: tuple[Sequence[Solid], Sequence[Solid]],
    *,
    side: int = PART_SIDE,
    triangles: MeshTriangles | None = None,
    indexed_solids: tuple[SolidIndex, SolidIndex] | None = None,
    part_cache: dict[int, _PreparedPart] | None = None,
) -> tuple[npt.NDArray[np.int64], list[bool]]:
    """`opening_cells` together with a per-part mask indicating which `_parts(box, side)` yielded any cell."""
    from mapgen.sim._hullfield_gpu import gpu_hullfield_available  # noqa: PLC0415
    from mapgen.sim.mapparts import map_workers  # noqa: PLC0415

    parts = _parts(box, side)
    if map_workers() <= 1:
        searched = _searched(mesh, windows, solids, triangles=triangles, indexed_solids=indexed_solids)
        if gpu_hullfield_available():
            found = _opening_cells_parts_gpu(parts, searched, part_cache=part_cache)
        else:
            found = _run_parts_batched(_cells_of_part_single, parts, searched)
    else:
        found = in_parts(_cells_of_part, parts, _searched, (mesh, windows, solids))
    active = [len(part_cells) > 0 for part_cells in found]
    near = np.array(list(itertools.product((-1, 0, 1), repeat=2)), np.int64)
    cells = np.unique((np.unique(np.concatenate(found), axis=0)[:, None] + near).reshape(-1, 2), axis=0)
    return cells, active


def opening_cells(
    mesh: CollisionMesh,
    box: npt.NDArray[np.float64],
    windows: Sequence[tuple[float, float]],
    solids: tuple[Sequence[Solid], Sequence[Solid]],
    *,
    side: int = PART_SIDE,
) -> npt.NDArray[np.int64]:
    """The world cells (`collision.OPENING_CELL`) over `box` where a field of `mesh`, which has no openings yet, holds a
    solid that is not there, among the convex `solids` that the mesh was made of (those that stop a view, and those that
    stop a mover alone): those of the columns of grids half a cell apart, and the cells beside them, for the grids in
    between. Asked of the lines from over the map and of those that start at the top of each of `windows`, the heights
    that fields are built over, the last those of a view: a line may start inside a solid that none enters from above,
    and it may enter one above the window through a face that reaches into it, while the face it leaves by does not. A
    view's own grid is asked too: which narrow faces a line meets depends on the cell (`_may_widen`). The box is looked
    at in parts of `side` grid points a side, which changes the memory it takes and not the cells."""
    return opening_cells_with_parts(mesh, box, windows, solids, side=side)[0]


def _cells_of_part_single(
    searched: _Searched,
    part: _Part,
    inside_cache: _InsideCache | None = None,
) -> npt.NDArray[np.int64]:
    return _cells_of_part(searched, part, raster_workers=1, inside_cache=inside_cache)


def _part_inside_cache(
    whole: MeshTriangles,
    whole_tiles: Sequence[TileHits],
    windows: Sequence[tuple[float, float]],
    *,
    workers: int | None = None,
) -> _InsideCache:
    """Batch `solid_faces` once across all shifted grids and height windows of one part."""
    if whole.mesh is None:
        return {}
    specs: list[tuple[npt.NDArray[np.float32], int, int, float, float]] = []
    keys: list[tuple[int | None, tuple[float, float]]] = []
    for k, tile in enumerate(whole_tiles):
        for z_span in windows:
            specs.append((tile.origin, tile.nx, tile.ny, tile.cell, float(z_span[1])))
            keys.append((k, z_span))
    results = _batch_solid_faces(whole.mesh, specs, clip=whole.clip, workers=workers)
    return dict(zip(keys, results, strict=True))


def _half_grid_inside(
    half_tile: TileHits,
    shift_tiles: Sequence[TileHits],
    shift_solids: Sequence[npt.NDArray[np.int64]],
) -> tuple[npt.NDArray[np.int64], ...] | None:
    """Gather `solid_faces` for the half-cell grid (`CELL / 2`) from its four `CELL` sub-grids when aligned."""
    count = half_tile.nx * half_tile.ny
    if count == 0:
        return (np.zeros(0, np.int64),)
    half_origin = half_tile.origin.astype(np.float64)
    half_step = half_tile.cell
    hi_idx, hj_idx = np.divmod(np.arange(count, dtype=np.int64), half_tile.ny)
    a, b = hi_idx & 1, hj_idx & 1
    i, j = hi_idx >> 1, hj_idx >> 1
    out = np.full(count, -1, np.int64)
    covered = np.zeros(count, np.bool_)
    for k, (tile, solid) in enumerate(zip(shift_tiles, shift_solids, strict=True)):
        ak, bk = divmod(k, 2)
        expected = half_origin + np.array([ak * half_step, bk * half_step], np.float64)
        if not np.array_equal(tile.origin.astype(np.float64), expected) or tile.cell != 2.0 * half_step:
            return None
        sel = (a == ak) & (b == bk) & (i < tile.nx) & (j < tile.ny)
        out[sel] = solid[i[sel] * tile.ny + j[sel]]
        covered[sel] = True
    return (out,) if covered.all() else None


def _resolve_half_inside(
    inside_cache: _InsideCache,
    windows: Sequence[tuple[float, float]],
    half_tile: TileHits,
    whole_tiles: Sequence[TileHits],
) -> tuple[npt.NDArray[np.int64], ...] | None:
    """Resolve `solid_faces` for the half-cell grid from `inside_cache` (direct entry or gathered from 4 sub-grids)."""
    if not inside_cache or not windows:
        return None
    if (None, windows[-1]) in inside_cache:
        return (inside_cache[None, windows[-1]][0],)
    return _half_grid_inside(half_tile, whole_tiles, [inside_cache[k, windows[-1]][0] for k in range(len(whole_tiles))])


def _same_whole_and_sight(
    whole: MeshTriangles,
    k: int,
    *,
    whole_tile: TileHits,
    sight_tile: TileHits,
    grids: _HalfCellGrids,
    windows: Sequence[tuple[float, float]],
    inside_cache: _InsideCache,
) -> bool:
    """Whether `sight` on shift `k` produces identical hits, inside-solids, and real spans as `whole`."""
    # `_derive_sight_tiles` reuses `whole_tile.rays` by reference only when every hit triangle of `whole` is kept
    # unchanged in `sight` and `sight` has no extra non-wall triangles; otherwise hits may differ despite equal length.
    same_rays = len(whole_tile.rays) == len(sight_tile.rays) and (
        len(whole_tile.rays) == 0 or whole_tile.rays is sight_tile.rays
    )
    same_walls = len(whole_tile.walls.rays) == len(sight_tile.walls.rays) and (
        len(whole_tile.walls.rays) == 0
        or (
            np.array_equal(whole_tile.walls.rays, sight_tile.walls.rays)
            and np.array_equal(whole_tile.walls.low, sight_tile.walls.low)
            and np.array_equal(whole_tile.walls.high, sight_tile.walls.high)
        )
    )
    if len(grids.clipped[0]) > 0 or not same_rays or not same_walls:
        return False
    mesh = whole.mesh
    if mesh is None:
        return True
    has_see_through = bool(mesh.see_through_faces.any())
    has_no_floor = bool(mesh.no_floor_faces.any())
    for z_span in windows:
        entry = inside_cache.get((k, z_span))
        if entry is None or (len(entry) > 1 and (entry[1] >= 0).any()):
            return False
        if has_see_through or has_no_floor:
            view_in = entry[0]
            pos = view_in >= 0
            if pos.any():
                faces_in = view_in[pos]
                if (has_see_through and mesh.see_through_faces[faces_in].any()) or (
                    has_no_floor and mesh.no_floor_faces[faces_in].any()
                ):
                    return False
    return True


def _cells_of_part(
    searched: _Searched,
    part: _Part,
    *,
    raster_workers: int | None = None,
    inside_cache: _InsideCache | None = None,
) -> npt.NDArray[np.int64]:
    """The world cells of `opening_cells` with a column of `part`, without the cells beside them."""
    whole, over_all, windows, _ = searched.triangles, searched.over_all, searched.windows, searched.solids
    sight = sight_triangles(whole)
    grids = searched.grids_of(part)
    count = int(grids.size.prod()) * len(grids.shifts)
    boxes = [part.box + np.tile(shift, 2) for shift in grids.shifts]
    whole_tiles = tile_hits_many(whole, boxes, CELL, workers=raster_workers)
    sight_tiles = _derive_sight_tiles(whole, sight, whole_tiles, boxes, CELL, workers=raster_workers)
    half_tile = tile_hits_many(sight, [part.box], CELL / 2, workers=raster_workers)[0]
    if inside_cache is None:
        inside_cache = _part_inside_cache(whole, whole_tiles, windows, workers=raster_workers)
    half_inside = _resolve_half_inside(inside_cache, windows, half_tile, whole_tiles)
    over_windows = _maximal_windows(windows)
    found: list[npt.NDArray[np.int64]] = []
    for triangles, kinds, tiles in (
        (whole, (grids.seen, grids.clipped), whole_tiles),
        (sight, (grids.seen,), sight_tiles),
    ):
        for cell, _, k in grids.rasters():
            if k is None and triangles is whole:
                continue
            if (
                triangles is sight
                and k is not None
                and _same_whole_and_sight(
                    whole,
                    k,
                    whole_tile=whole_tiles[k],
                    sight_tile=sight_tiles[k],
                    grids=grids,
                    windows=windows,
                    inside_cache=inside_cache,
                )
            ):
                continue
            own = [grids.spans_of(k, spans) for spans in kinds]
            real = _merge_spans(own[0] if len(own) == 1 else both_spans(*own))
            real_keys = _col_z_key(real[0], real[1]) if len(real[0]) and count < (1 << 24) else None
            tile = half_tile if k is None else tiles[k]
            for z_span in (over_all, *windows) if k is not None else windows[-1:]:
                if k is None:
                    cached = half_inside
                elif (k, z_span) in inside_cache:
                    cached = inside_cache[k, z_span] if triangles.clip else (inside_cache[k, z_span][0],)
                elif z_span == over_all:
                    # `over_all[1]` lies above every vertex of the mesh, so no point starts inside any solid.
                    empty_inside = np.full(tile.nx * tile.ny, -1, np.int64)
                    cached = (empty_inside, empty_inside) if triangles.clip else (empty_inside,)
                else:
                    cached = None
                hits = _hits_over_with_inside(triangles, tile, z_span, inside=cached, compute_thin=False)
                owned_mask = part.owns(hits, cell)
                rays, top, low = solid_stretches(hits, z_span[0], only_rays=owned_mask)
                column = grids.columns_of(k, hits)[rays]
                for lowest, highest in over_windows if z_span is over_all else (z_span,):
                    held = column, np.clip(low, lowest, highest), np.clip(top, lowest, highest)
                    found.append(
                        _more_than(count, held, real, other_merged=True, other_keys=real_keys) // len(grids.shifts)
                    )
    if not found:
        return np.zeros((0, 2), np.int64)
    return grids.cells[np.unique(np.concatenate(found))]


def _filter_active_parts(
    parts: Sequence[_Part],
    active_parts: Sequence[bool],
    opening_cell_coords: npt.NDArray[np.int64] | None,
) -> tuple[list[_Part], list[int]]:
    """Keep parts that produced opening cells or whose grid box overlaps `opening_cell_coords`."""
    filtered: list[_Part] = []
    filtered_indices: list[int] = []
    for idx_p, (part, is_active) in enumerate(zip(parts, active_parts, strict=True)):
        if is_active:
            filtered.append(part)
            filtered_indices.append(idx_p)
        elif opening_cell_coords is not None and len(opening_cell_coords):
            lo_c = np.floor((part.box[:2] - OPENING_CELL) / OPENING_CELL).astype(np.int64)
            hi_c = np.ceil((part.box[2:] + OPENING_CELL) / OPENING_CELL).astype(np.int64)
            if ((opening_cell_coords >= lo_c) & (opening_cell_coords <= hi_c)).all(axis=1).any():
                filtered.append(part)
                filtered_indices.append(idx_p)
    return filtered, filtered_indices


def unended_columns(
    mesh: CollisionMesh,
    box: npt.NDArray[np.float64],
    windows: Sequence[tuple[float, float]],
    solids: tuple[Sequence[Solid], Sequence[Solid]],
    *,
    side: int = PART_SIDE,
    triangles: MeshTriangles | None = None,
    active_parts: Sequence[bool] | None = None,
    opening_cell_coords: npt.NDArray[np.int64] | None = None,
    indexed_solids: tuple[SolidIndex, SolidIndex] | None = None,
    part_cache: dict[int, _PreparedPart] | None = None,
) -> npt.NDArray[np.float64]:
    """The columns (N x 2, their x and y) over `box` where a field of `mesh` holds a solid down to its bottom that is
    none of the convex `solids` of the map (those that stop a view, and those that stop a mover alone), no crack between
    them and no upright displacement: nothing ended it. Both the field of the hull and that of a view, over each of
    `windows`. None in a mesh with the right openings. Looked at in parts, as in `opening_cells`."""
    from mapgen.sim.mapparts import map_workers  # noqa: PLC0415

    parts = _parts(box, side)
    part_indices = list(range(len(parts)))
    opening_cell_keys: npt.NDArray[np.int64] | None = None
    if active_parts is not None and len(active_parts) == len(parts):
        # A part that produced zero opening cells AND has zero opening cells in its grid box cannot have any
        # unended columns: `_open_undersides` is empty there so `hits` is unchanged from `opening_cells`.
        parts, part_indices = _filter_active_parts(parts, active_parts, opening_cell_coords)
        if not parts:
            if part_cache is not None:
                part_cache.clear()
            return np.zeros((0, 2), np.float64)
        if opening_cell_coords is not None and len(opening_cell_coords):
            opening_cell_keys = np.sort(_cell_keys(opening_cell_coords))
    if map_workers() <= 1:
        from mapgen.sim._hullfield_gpu import gpu_hullfield_available  # noqa: PLC0415

        searched = _searched(mesh, windows, solids, triangles=triangles, indexed_solids=indexed_solids)
        if gpu_hullfield_available():
            found = _unended_parts_gpu(
                parts,
                searched,
                part_indices=part_indices,
                part_cache=part_cache,
                opening_cell_keys=opening_cell_keys,
            )
        else:
            found = _run_parts_batched(
                lambda s, p, ic: _unended_of_part(
                    s, p, raster_workers=1, inside_cache=ic, opening_cell_keys=opening_cell_keys
                ),
                parts,
                searched,
            )
    else:
        found = in_parts(_unended_of_part, parts, _searched, (mesh, windows, solids))
    if part_cache is not None:
        part_cache.clear()
    return np.unique(np.concatenate(found), axis=0)


def _unended_of_part_single(
    searched: _Searched,
    part: _Part,
    inside_cache: _InsideCache | None = None,
) -> npt.NDArray[np.float64]:
    return _unended_of_part(searched, part, raster_workers=1, inside_cache=inside_cache)


class _Suspects(NamedTuple):
    """The columns of one grid that hold a solid down to the bottom which is none of the map's and no displacement, so
    only a crack can explain it: where each of the grid's own points lies and its column, those columns, and the solid
    stretches and what is known to be real in them."""

    clip: bool
    grid: int | None
    places: npt.NDArray[np.float64]
    column: npt.NDArray[np.int64]
    held: Spans
    real: Spans


def _unended_of_part(
    searched: _Searched,
    part: _Part,
    *,
    raster_workers: int | None = None,
    inside_cache: _InsideCache | None = None,
    opening_cell_keys: npt.NDArray[np.int64] | None = None,
) -> npt.NDArray[np.float64]:
    """The columns of `unended_columns` that are `part`'s own."""
    whole, _, windows, solids = searched.triangles, searched.over_all, searched.windows, searched.solids
    sight = sight_triangles(whole)
    grids = searched.grids_of(part)
    cell_in_openings = _cells_in_keys(grids.cells, opening_cell_keys) if opening_cell_keys is not None else None
    if cell_in_openings is not None and not cell_in_openings.any():
        return np.zeros((0, 2))
    n_shifts = len(grids.shifts)
    count = int(grids.size.prod()) * n_shifts
    boxes = [part.box + np.tile(shift, 2) for shift in grids.shifts]
    whole_tiles = tile_hits_many(whole, boxes, CELL, workers=raster_workers)
    sight_tiles = _derive_sight_tiles(whole, sight, whole_tiles, boxes, CELL, workers=raster_workers)
    half_tile = tile_hits_many(sight, [part.box], CELL / 2, workers=raster_workers)[0]
    if inside_cache is None:
        inside_cache = _part_inside_cache(whole, whole_tiles, windows, workers=raster_workers)
    half_inside = _resolve_half_inside(inside_cache, windows, half_tile, whole_tiles)
    suspects: list[_Suspects] = []
    for triangles, kinds, tiles in (
        (whole, (grids.seen, grids.clipped), whole_tiles),
        (sight, (grids.seen,), sight_tiles),
    ):
        for cell, shift, k in grids.rasters():
            if k is None and triangles is whole:
                continue
            tile = half_tile if k is None else tiles[k]
            empty_grid = _no_hits(triangles, tile.origin, tile.nx, tile.ny)
            col_grid = grids.columns_of(k, empty_grid)
            owned_mask = part.owns(empty_grid, cell)
            if cell_in_openings is not None:
                owned_mask &= cell_in_openings[col_grid // n_shifts]
                if not owned_mask.any():
                    continue
            sheets = sheet_columns(triangles, part.box + np.tile(shift, 2), cell)
            real = col_grid[sheets.rays], sheets.low - _SAME, sheets.high + _SAME
            for spans in kinds:
                real = both_spans(real, _as_stored(grids.spans_of(k, spans)))
            real = _merge_spans(real)
            real_keys = _col_z_key(real[0], real[1]) if len(real[0]) and count < (1 << 24) else None
            for heights in windows if k is not None else windows[-1:]:
                cached = _resolve_cached_inside(
                    triangles=triangles,
                    tile=tile,
                    k=k,
                    z_span=heights,
                    over_all=None,
                    inside_cache=inside_cache,
                    half_inside=half_inside,
                )
                hits = _hits_over_with_inside(triangles, tile, heights, inside=cached, compute_thin=False)
                rays, high, low = _to_the_bottom(*solid_stretches(hits, heights[0], only_rays=owned_mask), heights[0])
                held = col_grid[rays], low, high
                bad_cols = _more_than(count, held, real, other_merged=True, other_keys=real_keys)
                bad = (
                    np.flatnonzero(np.isin(col_grid, bad_cols) & owned_mask) if len(bad_cols) else np.zeros(0, np.int64)
                )
                if len(bad):
                    places = hits.origin.astype(np.float64)[:2] + np.stack(np.divmod(bad, hits.ny), axis=1) * cell
                    some = col_grid[bad]
                    suspects.append(
                        _Suspects(triangles is whole, k, places, some, _in_columns(held, some), _in_columns(real, some))
                    )
    return _resolve_unended_suspects(grids, suspects, solids)


def _as_stored(spans: Spans) -> Spans:
    """`spans` a little larger: an opening is stored a little smaller than it is, so a gap of about `_SAME` stays."""
    return spans[0], spans[1] - OPENING_STEP, spans[2] + OPENING_STEP


def _in_columns(spans: Spans, columns: npt.NDArray[np.int64]) -> Spans:
    some = np.isin(spans[0], columns)
    return spans[0][some], spans[1][some], spans[2][some]


def _to_the_bottom(
    rays: npt.NDArray[np.int64], high: npt.NDArray[np.float64], low: npt.NDArray[np.float64], bottom: float
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Those of the solid stretches that hang together with one that reaches `bottom`."""
    order = np.lexsort((low, rays))
    rays, high, low = rays[order], high[order], low[order]
    if len(rays) == 0:
        return rays, high, low
    fresh = np.concatenate([[True], (rays[1:] != rays[:-1]) | (low[1:] > high[:-1] + _SAME)])
    grounded = (low[fresh] <= bottom + _SAME)[np.cumsum(fresh) - 1]
    return rays[grounded], high[grounded], low[grounded]


def _col_z_key(col: npt.NDArray[np.int64], z_val: npt.NDArray[np.float64]) -> npt.NDArray[np.uint64]:
    """Order-preserving 64-bit sort key packing 24-bit column index and top 40 IEEE-754 bits of `z_val`."""
    bits = z_val.view(np.uint64)
    z_ord = np.where((bits >> np.uint64(63)).astype(np.bool_), ~bits, bits ^ np.uint64(1 << 63))
    return (col.astype(np.uint64) << np.uint64(40)) | (z_ord >> np.uint64(24))


def _drop_covered_spans(one: Spans, other: Spans, *, other_keys: npt.NDArray[np.uint64] | None = None) -> Spans:
    """Drop spans of `one` wholly covered by a single span of disjoint, sorted `other`."""
    keys = _col_z_key(other[0], other[1]) if other_keys is None else other_keys
    idx = np.searchsorted(keys, _col_z_key(one[0], one[1]), side="right") - 1
    safe_idx = np.maximum(idx, 0)
    covered = (
        (idx >= 0) & (other[0][safe_idx] == one[0]) & (other[1][safe_idx] <= one[1]) & (other[2][safe_idx] >= one[2])
    )
    if not covered.any():
        return one
    keep_one = ~covered
    return one[0][keep_one], one[1][keep_one], one[2][keep_one]


def _more_than(
    count: int,
    one: Spans,
    other: Spans,
    *,
    other_merged: bool = False,
    other_keys: npt.NDArray[np.uint64] | None = None,
) -> npt.NDArray[np.int64]:
    """Which of `count` columns hold over `_SAME` units in a row that a span of `one` covers and none of `other`."""
    pos = one[2] > one[1]
    if not pos.all():
        one = one[0][pos], one[1][pos], one[2][pos]
    if len(one[0]) == 0:
        return np.zeros(0, np.int64)
    if other_merged and len(other[0]) and count < (1 << 24):
        one = _drop_covered_spans(one, other, other_keys=other_keys)
        if len(one[0]) == 0:
            return np.zeros(0, np.int64)
    n, m = len(one[0]), len(other[0])
    if m == 0:
        out: npt.NDArray[np.int64] = np.flatnonzero(np.bincount(one[0][one[2] - one[1] > _SAME], minlength=count))
        return out
    if n < m:
        active = np.zeros(count, np.bool_)
        active[one[0]] = True
        keep = active[other[0]]
        other = other[0][keep], other[1][keep], other[2][keep]
        m = len(other[0])
        if m == 0:
            out = np.flatnonzero(np.bincount(one[0][one[2] - one[1] > _SAME], minlength=count))
            return out
    column = np.concatenate([one[0], one[0], other[0], other[0]])
    z = np.concatenate([one[1], one[2], other[1], other[2]])
    if count < (1 << 24):
        key = _col_z_key(column, z)
        order = np.argsort(key, kind="quicksort")
        sk = key[order]
        if np.any((sk[1:] == sk[:-1]) & (z[order[1:]] < z[order[:-1]])):
            order = np.lexsort((z, column))
    else:
        order = np.lexsort((z, column))
    col_s, z_s = column[order], z[order]
    shift = np.int64(1 << 30)
    delta = np.repeat(np.array([1, -1, shift, -shift], np.int64), (n, n, m, m))
    acc = np.cumsum(delta[order])
    in1 = acc >> np.int64(30)
    in0 = acc - (in1 << np.int64(30))
    alone = (in0[:-1] > 0) & (in1[:-1] == 0) & (col_s[1:] == col_s[:-1]) & (np.diff(z_s) > _SAME)
    out = np.flatnonzero(np.bincount(col_s[:-1][alone], minlength=count))
    return out


# Maximum grid points batched into a single `solid_faces` call to keep peak memory bounded.
_SOLID_BATCH_POINTS: Final = 262_144


def _batch_solid_faces_gpu(
    mesh: CollisionMesh,
    specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float, float]],
    *,
    clip: bool,
) -> list[tuple[npt.NDArray[np.int64], ...]]:
    """Run batched GPU BVH `solid_faces` directly from 2D grid specs with exact CPU borderline re-check."""
    from mapgen.geometry.collision import _INSIDE_DIRECTIONS, _MOST_TOUCHING, _TOUCHING  # noqa: PLC0415

    per_kind: list[list[npt.NDArray[np.int64]]] = []
    for is_clip in (False, True) if clip else (False,):
        intersector = mesh._get_inside_gpu_intersector(clip=is_clip)
        if intersector is None:
            per_kind.append([np.full(nx * ny, -1, dtype=np.int64) for _, nx, ny, _, _ in specs])
            continue
        faces_list, border_list = intersector.inside_solid_faces_grids(
            specs,
            _INSIDE_DIRECTIONS,
            touching=_TOUCHING,
            most_touching=_MOST_TOUCHING,
        )
        border_pts_parts: list[npt.NDArray[np.float64]] = []
        border_owners: list[tuple[int, npt.NDArray[np.int64]]] = []
        for idx, b_idx in enumerate(border_list):
            if len(b_idx) == 0:
                continue
            origin, _, ny, cell, top = specs[idx]
            ix, iy = np.divmod(b_idx, ny)
            pts = np.column_stack(
                [
                    float(origin[0]) + ix.astype(np.float64) * cell,
                    float(origin[1]) + iy.astype(np.float64) * cell,
                    np.full(len(b_idx), top, dtype=np.float64),
                ]
            )
            border_pts_parts.append(pts)
            border_owners.append((idx, b_idx))
        if border_pts_parts:
            all_b_pts = np.concatenate(border_pts_parts, axis=0)
            exact_faces = mesh._inside_hits_cpu(all_b_pts, clip=is_clip)[1]
            cursor = 0
            for idx, b_idx in border_owners:
                n_b = len(b_idx)
                faces_list[idx][b_idx] = exact_faces[cursor : cursor + n_b]
                cursor += n_b
        per_kind.append(faces_list)
    if clip:
        return [(s, c) for s, c in zip(per_kind[0], per_kind[1], strict=True)]
    return [(s,) for s in per_kind[0]]


def _batch_solid_faces(
    mesh: CollisionMesh,
    specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float, float]],
    *,
    clip: bool,
    workers: int | None = None,
) -> list[tuple[npt.NDArray[np.int64], ...]]:
    """Run `mesh.solid_faces` (or `inside_solid_faces` when `clip` is False) across many grids in parallel."""
    if not specs:
        return []
    total_points = sum(nx * ny for _, nx, ny, _, _ in specs)
    if mesh._use_gpu_inside(total_points):
        return _batch_solid_faces_gpu(mesh, specs, clip=clip)
    n_workers = min(_tile_field_workers(workers), len(specs))

    def eval_one(spec: tuple[npt.NDArray[np.float32], int, int, float, float]) -> tuple[npt.NDArray[np.int64], ...]:
        origin, nx, ny, cell, top = spec
        count = nx * ny
        if count == 0:
            return (np.zeros(0, np.int64), np.zeros(0, np.int64)) if clip else (np.zeros(0, np.int64),)
        xy = origin.astype(np.float64) + np.stack(np.divmod(np.arange(count), ny), axis=1) * cell
        pts = np.column_stack([xy, np.full(count, top)])
        return mesh.solid_faces(pts) if clip else (mesh.inside_solid_faces(pts),)

    if n_workers > 1:
        mesh.warm_inside_casters(clip=clip)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            return list(pool.map(eval_one, specs))

    out: list[tuple[npt.NDArray[np.int64], ...]] = [
        (np.zeros(0, np.int64), np.zeros(0, np.int64)) if clip else (np.zeros(0, np.int64),) for _ in specs
    ]
    batch_idx: list[int] = []
    batch_counts: list[int] = []
    batch_pts: list[npt.NDArray[np.float64]] = []
    batch_total = 0

    def flush() -> None:
        nonlocal batch_total
        if not batch_idx:
            return
        pts = np.concatenate(batch_pts, axis=0)
        raw: tuple[npt.NDArray[np.int64], ...] = mesh.solid_faces(pts) if clip else (mesh.inside_solid_faces(pts),)
        cuts = np.cumsum(batch_counts)[:-1]
        split_raw = [np.split(arr, cuts) for arr in raw]
        for pos, idx in enumerate(batch_idx):
            out[idx] = tuple(parts[pos] for parts in split_raw)
        batch_idx.clear()
        batch_counts.clear()
        batch_pts.clear()
        batch_total = 0

    for idx, (origin, nx, ny, cell, top) in enumerate(specs):
        count = nx * ny
        if count == 0:
            continue
        if batch_total > 0 and batch_total + count > _SOLID_BATCH_POINTS:
            flush()
        xy = origin.astype(np.float64) + np.stack(np.divmod(np.arange(count), ny), axis=1) * cell
        batch_idx.append(idx)
        batch_counts.append(count)
        batch_pts.append(np.column_stack([xy, np.full(count, top)]))
        batch_total += count
    flush()
    return out


def _resolve_inside(
    mesh: CollisionMesh,
    hits: FieldHits,
    top: float,
    cell: float,
    *,
    clip: bool,
    inside: tuple[npt.NDArray[np.int64], ...] | None,
) -> tuple[npt.NDArray[np.int64], ...]:
    """Return precomputed `inside` faces or evaluate them at the top of the field grid."""
    if inside is not None:
        return inside
    count = hits.nx * hits.ny
    # The field's own corner is rounded to 32 bits, exactly at these half units.
    xy = hits.origin.astype(np.float64) + np.stack(np.divmod(np.arange(count), hits.ny), axis=1) * cell
    pts = np.column_stack([xy, np.full(count, top)])
    return mesh.solid_faces(pts) if clip else (mesh.inside_solid_faces(pts),)


class ThinWalls(NamedTuple):
    """Each solid stretch shorter than a cell along a row of grid points, which the points can miss: the flat index
    of the point nearest its middle, that of the other neighbour (-1 past the grid and for a point inside the stretch),
    and the heights of the stretch."""

    rays: npt.NDArray[np.int64]
    other: npt.NDArray[np.int64]
    low: npt.NDArray[np.float64]
    high: npt.NDArray[np.float64]


def _wall_cuts(
    tri: npt.NDArray[np.float64], normal: npt.NDArray[np.float64], *, axis: int, start: float, cell: float, rows: int
) -> tuple[npt.NDArray[Any], ...]:
    """Where the upright faces `tri` cross the grid rows that run along `axis`, the first of them at `start` on the
    other axis: each crossing's row and face, its place along the row and its lowest and highest height."""
    across = 1 - axis
    low, high = tri[:, :, across].min(axis=1), tri[:, :, across].max(axis=1)
    first = np.clip(np.ceil((low - start) / cell), 0, rows).astype(np.int64)
    count = np.maximum(np.clip(np.floor((high - start) / cell), -1, rows - 1).astype(np.int64) - first + 1, 0)
    count[np.abs(normal[:, axis]) <= _EDGE] = 0
    face = np.repeat(np.arange(len(tri)), count)
    row = first[face] + np.arange(len(face)) - np.repeat(np.cumsum(count) - count, count)
    corner = tri[face]
    off = corner[:, :, across] - (start + row * cell)[:, None]
    after = [1, 2, 0]
    crosses = (off > 0) != (off[:, after] > 0)
    part = off / np.where(crosses, off - off[:, after], 1.0)
    along = corner[:, :, axis] + part * (corner[:, after, axis] - corner[:, :, axis])
    z = corner[:, :, 2] + part * (corner[:, after, 2] - corner[:, :, 2])
    hit = crosses.any(axis=1)
    crosses, along, z = crosses[hit], along[hit], z[hit]
    middle = (np.where(crosses, along, np.inf).min(axis=1) + np.where(crosses, along, -np.inf).max(axis=1)) / 2
    bottom = np.where(crosses, z, np.inf).min(axis=1)
    return row[hit], face[hit], middle, bottom, np.where(crosses, z, -np.inf).max(axis=1)


def with_thin_walls(triangles: MeshTriangles, tile: TileHits) -> TileHits:
    """`tile` with its thin walls, which are the same at every height span."""
    from mapgen.sim._hullfield_gpu import gpu_hullfield_available  # noqa: PLC0415

    if gpu_hullfield_available():
        from mapgen.sim._hullfield_gpu_raster import thin_walls_batch_gpu  # noqa: PLC0415

        return replace(tile, thin=thin_walls_batch_gpu(triangles, [(tile.origin, tile.nx, tile.ny)], tile.cell)[0])
    return replace(tile, thin=_thin_walls(triangles, tile.origin, tile.nx, tile.ny, tile.cell))


def _thin_walls(triangles: MeshTriangles, origin: npt.NDArray[np.float32], nx: int, ny: int, cell: float) -> ThinWalls:
    """The `ThinWalls` of the grid: along each row of grid points, both ways, a face that a line enters a solid by
    and, less than a cell on, one that it leaves a solid by. Displacements bound no solid."""
    corner = np.asarray(origin, np.float64)
    reach = corner + (np.array([nx, ny]) - 1) * cell
    faces = triangles.upright
    near = np.all((faces.hi >= corner - cell) & (faces.lo <= reach + cell), axis=1)
    if not np.any(near):
        empty_i = np.zeros(0, np.int64)
        empty_f = np.zeros(0, np.float64)
        return ThinWalls(empty_i, empty_i, empty_f, empty_f)
    tri, normal = triangles.tri[faces.ids[near]], faces.normal[near]
    found: list[tuple[npt.NDArray[Any], ...]] = []
    for axis, points, rows in ((0, nx, ny), (1, ny, nx)):
        row, face, at, bottom, top = _wall_cuts(tri, normal, axis=axis, start=corner[1 - axis], cell=cell, rows=rows)
        enters = normal[face, axis] < 0
        into, out = np.flatnonzero(enters), np.flatnonzero(~enters)
        # One key for row and place: the rows lie further apart than a row is long.
        key = row * ((points + 2) * cell) + np.clip(at - corner[axis], -cell, points * cell)
        out = out[np.argsort(key[out], kind="stable")]
        begin = np.searchsorted(key[out], key[into] + _EDGE, side="right")
        count = np.maximum(np.searchsorted(key[out], key[into] + cell, side="left") - begin, 0)
        one = np.repeat(into, count)
        two = out[np.repeat(begin, count) + np.arange(len(one)) - np.repeat(np.cumsum(count) - count, count)]
        low, high = np.maximum(bottom[one], bottom[two]), np.minimum(top[one], top[two])
        solid = high - low > _EDGE
        one, two, low, high = one[solid], two[solid], low[solid], high[solid]
        enter, leave = (at[one] - corner[axis]) / cell, (at[two] - corner[axis]) / cell
        middle = (enter + leave) / 2
        gap = np.floor(middle).astype(np.int64)
        nearer = np.floor(middle + 0.5).astype(np.int64)
        other = gap + (gap + 1 - nearer)
        # A point inside the stretch is in the solid, whatever lies next to it.
        other = np.where((enter <= nearer) & (nearer <= leave), -1, other)
        # Past the grid there is only the point on the inner side.
        beyond = (nearer < 0) | (nearer >= points)
        nearer, other = (
            np.where(beyond, gap + (gap + 1 - nearer), nearer),
            np.where(beyond | (other < 0) | (other >= points), -1, other),
        )
        kept = (nearer >= 0) & (nearer < points)
        nearer, other, one, low, high = (a[kept] for a in (nearer, other, one, low, high))
        flat = (lambda i, j: i * ny + j) if axis == 0 else (lambda i, j: j * ny + i)
        found.append((flat(nearer, row[one]), np.where(other < 0, -1, flat(other, row[one])), low, high))
    return ThinWalls(*(np.concatenate([part[k] for part in found]) for k in range(4)))


# Stretches of one wall this near (units) above one another are one.
_EDGE_GAP: Final = 0.01


def _stand_thin_walls(
    floors: npt.NDArray[np.float32],
    free: npt.NDArray[np.float32],
    walls: ThinWalls,
    materials: npt.NDArray[np.uint8] | None = None,
) -> None:
    """Take the room of `walls` from their nearer point, so that no hull passes between the two points: a wall that
    a walk cannot step over raises the floor to its top. One that hangs higher lowers the roof, and its top is one
    more floor where a slot is left. Where the other point takes no player, the field already stops one."""
    if not len(walls.rays):
        return
    ny = floors.shape[1]
    i, j = np.divmod(walls.rays, ny)
    there = np.divmod(np.maximum(walls.other, 0), ny)
    floor = floors[i, j]
    other_floor, other_room = floors[there], free[there]
    with np.errstate(invalid="ignore"):
        takes = (other_floor[:, None, :] <= floor[:, :, None] + STEP_HEIGHT) & (
            other_floor[:, None, :] + other_room[:, None, :] >= floor[:, :, None] + STANCE_HEIGHTS[-1]
        )
    open_side = (walls.other < 0)[:, None] | takes.any(axis=2)
    row, layer = np.nonzero(np.isfinite(floor) & open_side & (walls.high[:, None] > floor))
    if not len(row):
        return
    # The stretches of one floor as one: a wall of several faces or brushes, one on another.
    slot = (i[row] * ny + j[row]) * floors.shape[2] + layer
    # Two faces of a side meet on one line, at heights that rounding leaves a hair apart.
    slot, low, high = _merge_spans((slot, walls.low[row], walls.high[row] + _EDGE_GAP))
    high = high - _EDGE_GAP
    i, rest = np.divmod(slot, ny * floors.shape[2])
    j, layer = np.divmod(rest, floors.shape[2])
    # Highest first: a hanging stretch lowers the roof before a standing one below it raises the floor.
    tops: list[tuple[int, int, float, float]] = []
    for k in np.argsort(-low, kind="stable"):
        at = (i[k], j[k], layer[k])
        base, roof = float(floors[at]), float(floors[at]) + float(free[at])
        # One that a walk steps over, or that leaves a standing player under it, changes nothing.
        if high[k] <= base + STEP_HEIGHT or low[k] >= min(roof, base + STANCE_HEIGHTS[0]):
            continue
        if low[k] > base + STEP_HEIGHT:
            free[at] = low[k] - base
            if roof - high[k] >= STANCE_HEIGHTS[-1]:
                tops.append((i[k], j[k], float(high[k]), roof - float(high[k])))
        elif high[k] < roof:
            floors[at] = high[k]
            free[at] = roof - float(floors[at])
        else:
            free[at] = 0.0
    _add_floors(floors, free, tops, materials)


def _add_floors(
    floors: npt.NDArray[np.float32],
    free: npt.NDArray[np.float32],
    tops: Sequence[tuple[int, int, float, float]],
    materials: npt.NDArray[np.uint8] | None,
) -> None:
    """Put each floor of `tops` (cell, height, free height) into an empty slot of its cell, lowest floor first."""
    for i, j, height, room in tops:
        empty = np.flatnonzero(np.isneginf(floors[i, j]))
        if not len(empty):
            continue
        floors[i, j, empty[0]], free[i, j, empty[0]] = height, room
        order = np.argsort(np.where(np.isneginf(floors[i, j]), np.inf, floors[i, j]), kind="stable")
        floors[i, j], free[i, j] = floors[i, j, order], free[i, j, order]
        if materials is not None:
            materials[i, j] = materials[i, j, order]


def _with_solids(
    hits: FieldHits,
    triangles: MeshTriangles,
    walls: SheetWalls,
    z_span: tuple[float, float],
    cell: float,
    *,
    inside: tuple[npt.NDArray[np.int64], ...] | None = None,
) -> FieldHits:
    """`hits` with what its faces do not tell. A solid that rises past the top of `z_span` has no face there that a line
    enters it by: a line that starts inside one gets that entry at the top. And each of `walls` gets a top, which a
    bot can stand on, and an underside."""
    count = hits.nx * hits.ny
    top = float(z_span[1])
    # A face at the very top counts as passed, and a line that starts inside a solid does so above every hit: where one
    # solid ends at the top and the next begins there, the exit of one would else be lost before the entry of the other.
    over = hits.heights > top - _WALL_EDGE
    rays: list[npt.NDArray[np.int64]] = []
    heights: list[npt.NDArray[np.float64]] = []
    steps: list[npt.NDArray[np.int64]] = []
    codes: list[npt.NDArray[np.uint8]] = []
    known = triangles.material is not None
    keep = (walls.high >= z_span[0]) & (walls.low <= z_span[1])
    walls = SheetWalls(walls.rays[keep], walls.low[keep], walls.high[keep], walls.triangle[keep])
    code = np.zeros(len(walls.rays), np.uint8) if triangles.material is None else triangles.material[walls.triangle]
    full, full_code = np.zeros(0, np.int64), np.zeros(0, np.uint8)
    if triangles.mesh is not None:
        resolved = _resolve_inside(triangles.mesh, hits, top, cell, clip=triangles.clip, inside=inside)
        # A solid entered through a face above the window is counted already.
        entered = np.zeros(count, np.int64)
        np.add.at(entered, hits.rays[over], hits.crossing[hits.faces[over]])
        for k, face in enumerate(resolved):
            # A solid whose faces are not in this field (glass, for a view) is none that a line starts in: nothing would
            # end it but the underside of the next solid down.
            of_field = (
                np.ones(count, np.bool_)
                if triangles.own is None
                else np.zeros(count, np.bool_)
                if triangles.own.size == 0
                else np.where(face >= 0, triangles.own[np.maximum(face, 0)], False)
            )
            at = np.flatnonzero((face >= 0) & (entered <= k) & of_field)
            rays.append(at)
            heights.append(np.full(len(at), top + (2 - k) * 2 * _WALL_EDGE))
            steps.append(np.ones(len(at), np.int64))
            codes.append(triangles.mesh.face_materials[face[at]] if known else np.zeros(len(at), np.uint8))
        # Player clip stops a player and no view: a cell it fills has no floor, which stops the mover and not sight.
        full, full_code = rays[0], codes[0]
        started = np.bincount(np.concatenate(rays), minlength=count)
        cuts = _open_undersides(_begun(hits, rays, heights, steps), triangles, cell)
        rays.append(cuts[0])
        heights.append(cuts[1])
        steps.append(cuts[2])
        codes.append(np.zeros(len(cuts[0]), np.uint8))
        if triangles.mesh.openings is not None and len(walls.rays):
            ray, height, step, wall = _left_inside(hits, started, cuts, walls)
            rays.append(ray)
            heights.append(height)
            steps.append(step)
            codes.append(code[wall])
    starts = sum(len(part) for part in rays)
    for z, step in ((walls.high + _WALL_EDGE, 1), (walls.low - _WALL_EDGE, -1)):
        rays.append(walls.rays)
        heights.append(z)
        steps.append(np.full(len(z), step, np.int64))
        codes.append(code)
    more = np.concatenate(rays)
    if len(more) == 0:
        return hits
    step = np.concatenate(steps)
    # Only the top of an upright displacement is a floor.
    walkable = np.concatenate([np.zeros(starts, np.bool_), step[starts:] > 0])
    return FieldHits(
        hits.origin,
        hits.nx,
        hits.ny,
        np.concatenate([hits.rays, more]),
        np.concatenate([hits.faces, len(hits.crossing) + np.arange(len(more))]),
        np.concatenate([hits.heights, np.concatenate(heights)]),
        np.concatenate([hits.crossing, step]),
        np.concatenate([hits.walkable, walkable]),
        None if hits.material is None else np.concatenate([hits.material, np.concatenate(codes)]),
        full,
        full_code,
        None if hits.inner is None else np.concatenate([hits.inner, np.ones(len(more), np.bool_)]),
    )


def _hits_over_raw(
    triangles: MeshTriangles,
    tile: TileHits,
    z_span: tuple[float, float],
    *,
    only_rays: npt.NDArray[np.bool_] | None = None,
) -> FieldHits:
    """Slice `tile` to the height window `z_span` before `_with_solids`."""
    take = (triangles.hi[tile.ids, 2] >= z_span[0]) & (triangles.lo[tile.ids, 2] <= z_span[1])
    if not take.any():
        return _no_hits(triangles, tile.origin, tile.nx, tile.ny)
    if take.all():
        crossing, walkable = _faces(triangles.sheet[tile.ids], tile.nz)
        material = None if triangles.material is None else triangles.material[tile.ids]
        if only_rays is None:
            return FieldHits(
                tile.origin,
                tile.nx,
                tile.ny,
                tile.rays,
                tile.faces,
                tile.heights,
                crossing,
                walkable,
                material,
                inner=tile.inner,
            )
        chosen = only_rays[tile.rays]
        if not chosen.any():
            return _no_hits(triangles, tile.origin, tile.nx, tile.ny)
        return FieldHits(
            tile.origin,
            tile.nx,
            tile.ny,
            tile.rays[chosen],
            tile.faces[chosen],
            tile.heights[chosen],
            crossing,
            walkable,
            material,
            inner=tile.inner[chosen],
        )
    crossing, walkable = _faces(triangles.sheet[tile.ids][take], tile.nz[take])
    renumber = np.cumsum(take) - 1
    chosen = take[tile.faces]
    if only_rays is not None:
        chosen &= only_rays[tile.rays]
    if not chosen.any():
        return _no_hits(triangles, tile.origin, tile.nx, tile.ny)
    faces = renumber[tile.faces[chosen]]
    material = None if triangles.material is None else triangles.material[tile.ids][take]
    heights = tile.heights[chosen]
    return FieldHits(
        tile.origin,
        tile.nx,
        tile.ny,
        tile.rays[chosen],
        faces,
        heights,
        crossing,
        walkable,
        material,
        inner=tile.inner[chosen],
    )


def _hits_over_with_inside(
    triangles: MeshTriangles,
    tile: TileHits,
    z_span: tuple[float, float],
    *,
    inside: tuple[npt.NDArray[np.int64], ...] | None = None,
    compute_thin: bool = True,
) -> FieldHits:
    """`hits_over(triangles, tile, z_span)` using optional precomputed `solid_faces` results."""
    walked = None if triangles.mesh is None else triangles.mesh.walked
    raw = _hits_over_raw(triangles, tile, z_span)
    thin = (
        None
        if not compute_thin
        else (_thin_walls(triangles, tile.origin, tile.nx, tile.ny, tile.cell) if tile.thin is None else tile.thin)
    )
    return replace(
        _with_solids(raw, triangles, tile.walls, z_span, tile.cell, inside=inside),
        cell=tile.cell,
        walked=walked,
        thin=thin,
    )


def batch_tile_inside(
    triangles: MeshTriangles,
    items: Sequence[tuple[TileHits, tuple[float, float]]],
) -> list[tuple[npt.NDArray[np.int64], ...] | None]:
    """Batch `solid_faces` queries across `(tile, z_span)` items without materializing their `FieldHits`."""
    if not items:
        return []
    if triangles.mesh is None:
        return [None] * len(items)
    specs = [(tile.origin, tile.nx, tile.ny, tile.cell, float(z_span[1])) for tile, z_span in items]
    return list(_batch_solid_faces(triangles.mesh, specs, clip=triangles.clip))


def hits_over_many(
    triangles: MeshTriangles,
    items: Sequence[tuple[TileHits, tuple[float, float]]],
) -> list[FieldHits]:
    """`hits_over` for each ``(tile, z_span)``, batching `solid_faces` queries across all items."""
    if not items:
        return []
    inside_list = batch_tile_inside(triangles, items)
    return [
        _hits_over_with_inside(triangles, tile, z_span, inside=inside)
        for (tile, z_span), inside in zip(items, inside_list, strict=True)
    ]


def _no_hits(triangles: MeshTriangles, origin: npt.NDArray[np.float32], nx: int, ny: int) -> FieldHits:
    empty = np.zeros(0, np.int64)
    material = None if triangles.material is None else np.zeros(0, np.uint8)
    return FieldHits(origin, nx, ny, empty, empty, np.zeros(0, np.float64), empty, np.zeros(0, np.bool_), material)


def _faces(
    sheet: npt.NDArray[np.bool_], nz: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Each face's step going down a ray (+1 into a solid, a face that looks up; -1 out of one; 0 across a
    displacement) and whether a bot stands on it."""
    walkable = (np.abs(nz) >= WALKABLE_NZ) & (sheet | (nz > 0))
    crossing = np.where(sheet, 0, np.where(nz > 0, 1, np.where(nz < 0, -1, 0))).astype(np.int64)
    return crossing, walkable


def field_hits(
    mesh: CollisionMesh | MeshTriangles, box: npt.NDArray[np.float64], z_span: tuple[float, float], cell: float = CELL
) -> FieldHits:
    """The hits of `build_field(mesh, box, z_span, cell)`."""
    return field_hits_many(mesh, [(box, z_span)], cell)[0]


def _try_field_hits_many_gpu(
    triangles: MeshTriangles,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    cell: float,
    *,
    device_resident: bool,
) -> list[FieldHits] | None:
    """Attempt the full-VRAM GPU rasterizer path for `field_hits_many`, returning `None` for CPU fallback."""
    if triangles.material is not None or not requests:
        return None
    from mapgen.sim._hullfield_gpu import gpu_hullfield_available  # noqa: PLC0415

    if not gpu_hullfield_available():
        return None
    from mapgen.sim._hullfield_gpu_raster import (  # noqa: PLC0415
        build_gpu_field_batch,
        materialize_gpu_field_batch,
        shell_field_hits_from_gpu_batch,
    )

    gpu_batch = build_gpu_field_batch(triangles, requests, cell)
    if gpu_batch is None:
        return None
    return shell_field_hits_from_gpu_batch(gpu_batch) if device_resident else materialize_gpu_field_batch(gpu_batch)


def field_hits_many(
    mesh: CollisionMesh | MeshTriangles,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    cell: float = CELL,
    *,
    device_resident: bool = False,
) -> list[FieldHits]:
    """`field_hits` of each request (box, z_span), the hits of all of them found in the same device calls.

    When running on GPU (and no per-face material codes are requested), uses the static once-per-map VRAM
    mesh cache for vertical rasterization, batched upright displacement walls, and batched thin walls.
    With `device_resident=True`, keeps compacted hits, full-solid cells, and thin walls strictly in VRAM
    for zero-copy handoff into `device_grids_from_hits`.
    """
    triangles = mesh if isinstance(mesh, MeshTriangles) else mesh_triangles(mesh)
    if (gpu_out := _try_field_hits_many_gpu(triangles, requests, cell, device_resident=device_resident)) is not None:
        return gpu_out
    nw_ids, nw_nz, lo, hi = _non_wall_index(triangles)
    if len(requests) > 1 and len(nw_ids) > 0:
        bx = np.asarray([req[0] for req in requests], np.float64)
        z_lo = min(float(req[1][0]) for req in requests)
        z_hi = max(float(req[1][1]) for req in requests)
        u_sel = np.flatnonzero(
            (hi[:, 0] >= float(bx[:, 0].min()))
            & (lo[:, 0] <= float(bx[:, 2].max()))
            & (hi[:, 1] >= float(bx[:, 1].min()))
            & (lo[:, 1] <= float(bx[:, 3].max()))
            & (hi[:, 2] >= z_lo)
            & (lo[:, 2] <= z_hi)
        )
        nw_ids, nw_nz, lo, hi = nw_ids[u_sel], nw_nz[u_sel], lo[u_sel], hi[u_sel]
    out: list[FieldHits | None] = [None] * len(requests)
    pending: list[tuple[Any, ...]] = []
    items = []
    for k, (box, z_span) in enumerate(requests):
        keep = (
            (hi[:, 0] >= box[0])
            & (lo[:, 0] <= box[2])
            & (hi[:, 1] >= box[1])
            & (lo[:, 1] <= box[3])
            & (hi[:, 2] >= z_span[0])
            & (lo[:, 2] <= z_span[1])
        )
        sel = np.flatnonzero(keep)
        # Grid points at half units: brush edges lie on whole units, and a vertical line down the edge two
        # brushes share would cross both their faces at one height, which the inside count reads as one
        # crossing.
        corner, nx, ny = _grid(box, cell)
        origin = corner.astype(np.float32)
        grid_box = np.array([corner[0], corner[1], box[2], box[3]], np.float64)
        if len(sel) == 0:
            out[k] = _no_hits(triangles, origin, nx, ny)
            continue
        ids = nw_ids[sel]
        nz = nw_nz[sel]
        tri = triangles.tri[ids]
        sheet = triangles.sheet[ids]
        material = None if triangles.material is None else triangles.material[ids]
        crossing, walkable = _faces(sheet, nz)
        items.append((tri, grid_box, nx, ny, _may_widen(triangles, ids, nz, cell)))
        pending.append((k, origin, nx, ny, crossing, walkable, material))
    for (k, origin, nx, ny, crossing, walkable, material), (rays, faces, heights, inner) in zip(
        pending, _vertical_hits_many(items, cell), strict=True
    ):
        out[k] = FieldHits(origin, nx, ny, rays, faces, heights, crossing, walkable, material, inner=inner)
    walked = None if triangles.mesh is None else triangles.mesh.walked
    has_upright_sheets = len(_upright_sheet_index(triangles, cell)[0]) > 0
    if not has_upright_sheets:
        empty_i = np.zeros(0, np.int64)
        empty_f = np.zeros(0, np.float64)
        empty_walls = SheetWalls(empty_i, empty_f, empty_f, empty_i)
        walls_list = [empty_walls] * len(requests)
    else:
        wall_workers = min(_tile_field_workers(), len(requests))
        if wall_workers > 1:
            with ThreadPoolExecutor(max_workers=wall_workers) as pool:
                walls_list = list(pool.map(lambda req: _upright_walls(triangles, req[0], cell), requests))
        else:
            walls_list = [_upright_walls(triangles, box, cell) for box, _ in requests]
    ready = [hits for hits in out if hits is not None]
    if triangles.mesh is not None and ready:
        specs = [
            (hits.origin, hits.nx, hits.ny, cell, float(z_span[1]))
            for hits, (_, z_span) in zip(ready, requests, strict=True)
        ]
        inside_list: Sequence[tuple[npt.NDArray[np.int64], ...] | None] = _batch_solid_faces(
            triangles.mesh, specs, clip=triangles.clip
        )
    else:
        inside_list = [None] * len(ready)
    return [
        replace(
            _with_solids(hits, triangles, walls, z_span, cell, inside=inside),
            cell=cell,
            walked=walked,
            thin=_thin_walls(triangles, hits.origin, hits.nx, hits.ny, cell),
        )
        for hits, walls, (_, z_span), inside in zip(ready, walls_list, requests, inside_list, strict=True)
    ]


def _area_distance(
    hits: FieldHits, rays: npt.NDArray[np.int64], floors: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """How far (units, seen from above) each of `floors` (ray x floor) lies from an area of `hits.walked` within a
    step of its height: zero under a hull whose centre is on the area, infinite from `PAD` past that on."""
    out = np.full(floors.shape, np.inf)
    if hits.walked is None or len(hits.walked) == 0:
        return out
    corners = hits.walked
    low, high = corners[:, :, :2].min(axis=1), corners[:, :, :2].max(axis=1)
    points = hits.origin[:2].astype(np.float64) + np.stack(np.divmod(rays, hits.ny), axis=1) * hits.cell
    far = HULL_HALF_WIDTH + PAD
    reach = (high >= points.min(axis=0) - far).all(axis=1) & (low <= points.max(axis=0) + far).all(axis=1)
    corners, low, high = corners[reach], low[reach], high[reach]
    for first in range(0, len(rays), _AREA_BLOCK):
        at = points[first : first + _AREA_BLOCK, None]
        off = np.maximum(np.maximum(low - at, at - high) - HULL_HALF_WIDTH, 0.0).max(axis=2)
        ray, area = np.nonzero(off < PAD)
        x, y = np.clip((at[ray, 0] - low[area]) / np.maximum(high[area] - low[area], 1e-9), 0.0, 1.0).T
        z = corners[area, :, 2]
        north = z[:, 0] + (z[:, 1] - z[:, 0]) * x
        south = z[:, 3] + (z[:, 2] - z[:, 3]) * x
        height = north + (south - north) * y
        near = np.abs(floors[first + ray] - height[:, None]) <= STEP_HEIGHT
        np.minimum.at(out, first + ray, np.where(near, off[ray, area][:, None], np.inf))
    return out


def _floor_materials(hits: FieldHits, floors: npt.NDArray[np.float32]) -> npt.NDArray[np.uint8] | None:
    """`HullField.materials` of the field with `floors` built from `hits`: each floor takes the code of the face
    it was found on (the top of the solid under it), the first face of the mesh when two share the height."""
    if hits.material is None:
        return None
    out = np.full((hits.nx * hits.ny, LAYERS), UNKNOWN_MATERIAL, np.uint8)
    top = hits.walkable[hits.faces] & (hits.crossing[hits.faces] >= 0)
    rays, faces = hits.rays[top], hits.faces[top]
    heights = hits.heights[top].astype(np.float32)
    hit, slot = np.nonzero(floors.reshape(-1, LAYERS)[rays] == heights[:, None])
    # Written last face first, so the first face is what stays.
    order = np.argsort(-faces[hit], kind="stable")
    out[rays[hit[order]], slot[order]] = hits.material[faces[hit[order]]]
    return out.reshape(hits.nx, hits.ny, LAYERS)


_Hits = tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]


def _vertical_hits(
    tri: npt.NDArray[np.float64],
    box: npt.NDArray[np.float64],
    cell: float,
    nx: int,
    ny: int,
    *,
    flat: npt.NDArray[np.bool_],
) -> _Hits:
    """Every crossing of the vertical line through each grid point with a triangle: the point's flat index,
    the triangle, the height, and whether it is well inside the triangle. Unlike a ray cast that steps past each hit,
    it keeps two faces at one height (a brush's top under another brush's bottom), which the inside count needs."""
    return _vertical_hits_many([(tri, box, nx, ny, flat)], cell)[0]


def _split_hits(
    cells: npt.NDArray[np.int64],
    owners: npt.NDArray[np.int64],
    heights: npt.NDArray[np.float64],
    inner: npt.NDArray[np.bool_],
    tris: Sequence[npt.NDArray[np.float64]],
) -> list[_Hits]:
    """The hits of each item, whose triangles are `tris` in the order the hits number them, with the
    triangles numbered within their item."""
    ends = np.cumsum([len(t) for t in tris])
    which = np.searchsorted(ends, owners, side="right")
    out: list[_Hits] = []
    for k in range(len(tris)):
        take = np.flatnonzero(which == k)
        out.append((cells[take], owners[take] - (ends[k] - len(tris[k])), heights[take], inner[take]))
    return out


def _row_grids(
    items: Sequence[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int, int, npt.NDArray[np.bool_]]],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """For each triangle of `items`, its item's grid corner, its row count and its last grid index."""
    count = [len(item[0]) for item in items]
    box = np.concatenate(
        [np.repeat(np.asarray(item[1][:2], np.float64)[None], n, axis=0) for item, n in zip(items, count, strict=True)]
    )
    rows = np.concatenate([np.full(n, item[3], np.float64) for item, n in zip(items, count, strict=True)])
    last = np.concatenate(
        [
            np.repeat(np.array([[item[2] - 1, item[3] - 1]], np.int64), n, axis=0)
            for item, n in zip(items, count, strict=True)
        ]
    )
    return box, rows, last


# Environment variable that caps hull-link worker processes and raster threads.
_WORKERS_CAP_ENV: Final = "MAPGEN_HULL_LINK_WORKERS"
# Environment variable set by the export pool to partition CPU cores across worker processes.
_RAY_THREADS_ENV: Final = "MAPGEN_RAY_THREADS"
# Environment variable overriding the conservative concurrency cap for tile-field and part workers.
_TILE_WORKERS_ENV: Final = "MAPGEN_TILE_FIELD_WORKERS"
# Default upper bound on threads used by a lone process during chunked rasterization.
_DEFAULT_MAX_RASTER_WORKERS: Final = 8
# Conservative default upper bound on concurrent tile/part/field worker threads to keep host RAM bounded.
_DEFAULT_MAX_TILE_WORKERS: Final = 2


def _raster_workers(workers: int | None = None) -> int:
    """Thread count for chunked tile rasterization.

    Honors explicit `workers`, then `MAPGEN_HULL_LINK_WORKERS` (so setting it to `1` keeps rasterization
    single-threaded with no thread pool overhead). When neither is set, uses `MAPGEN_RAY_THREADS` when
    running inside an export pool, otherwise a bounded share of available CPUs.
    """
    if workers is not None:
        return max(1, workers)
    cap = os.environ.get(_WORKERS_CAP_ENV, "")
    budget = os.environ.get(_RAY_THREADS_ENV, "")
    if cap.isdigit():
        cap_n = max(1, int(cap))
        if budget.isdigit():
            return max(1, min(cap_n, int(budget)))
        return max(1, min(cap_n, os.cpu_count() or 1))
    if budget.isdigit():
        return max(1, int(budget))
    return max(1, min(_DEFAULT_MAX_RASTER_WORKERS, os.cpu_count() or 1))


def _tile_field_workers(workers: int | None = None) -> int:
    """Thread count for memory-heavy tile, part, and field builders.

    Defaults to at most `_DEFAULT_MAX_TILE_WORKERS` so concurrent tile buffers stay RAM-bounded on large maps.
    Honors explicit `workers`, then `MAPGEN_TILE_FIELD_WORKERS` (bounded by `MAPGEN_HULL_LINK_WORKERS`,
    `MAPGEN_RAY_THREADS`, and CPU count when set).
    """
    if workers is not None:
        return max(1, workers)
    override = os.environ.get(_TILE_WORKERS_ENV, "").strip()
    if override.isdigit():
        limit = max(1, min(int(override), os.cpu_count() or 1))
        cap = os.environ.get(_WORKERS_CAP_ENV, "")
        if cap.isdigit():
            limit = min(limit, max(1, int(cap)))
        budget = os.environ.get(_RAY_THREADS_ENV, "")
        if budget.isdigit():
            limit = min(limit, max(1, int(budget)))
        return max(1, limit)
    return max(1, min(_DEFAULT_MAX_TILE_WORKERS, _raster_workers()))


def _hits_chunk_np(
    part: npt.NDArray[np.int64],
    *,
    tri: npt.NDArray[np.float64],
    low: npt.NDArray[np.float64],
    high: npt.NDArray[np.float64],
    thin_margin: npt.NDArray[np.float64],
    thin_face: npt.NDArray[np.bool_],
    lo: npt.NDArray[np.int64],
    width: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    box: npt.NDArray[np.float64],
    rows_i64: npt.NDArray[np.int64],
    cell_f: float,
) -> _Hits | None:
    """Intersect one chunk of triangles with the vertical grid lines under their boxes in NumPy float64."""
    part_counts = counts[part]
    part_tri = tri[part]
    a, b, c = part_tri[:, 0, :], part_tri[:, 1, :], part_tri[:, 2, :]
    v0x, v0y = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    v1x, v1y = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    den_tri = v0x * v1y - v1x * v0y
    ok_tri = np.abs(den_tri) > 1e-9
    if not np.any(ok_tri):
        return None
    # Degenerate triangles never produce a hit (even when flagged thin), so drop them before expanding pairs.
    if not np.all(ok_tri):
        part = part[ok_tri]
        part_counts = part_counts[ok_tri]
        a, b, c = a[ok_tri], b[ok_tri], c[ok_tri]
        v0x, v0y = v0x[ok_tri], v0y[ok_tri]
        v1x, v1y = v1x[ok_tri], v1y[ok_tri]
        den_tri = den_tri[ok_tri]
    a0, a1 = np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1])
    part_lo0, part_lo1 = np.ascontiguousarray(lo[part, 0]), np.ascontiguousarray(lo[part, 1])
    part_box0, part_box1 = np.ascontiguousarray(box[part, 0]), np.ascontiguousarray(box[part, 1])
    part_w, part_thin, part_rows = width[part], thin_face[part], rows_i64[part]
    local = np.repeat(np.arange(len(part), dtype=np.int64), part_counts)
    starts = np.cumsum(part_counts) - part_counts
    offset = np.arange(len(local), dtype=np.int64) - np.repeat(starts, part_counts)
    q, r = np.divmod(offset, part_w[local])
    i, j = part_lo0[local] + q, part_lo1[local] + r
    px, py = part_box0[local] + i * cell_f, part_box1[local] + j * cell_f
    v2x, v2y = px - a0[local], py - a1[local]
    den = den_tri[local]
    u = (v2x * v1y[local] - v1x[local] * v2y) / den
    v = (v0x[local] * v2y - v2x * v0y[local]) / den
    hit = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
    if np.any(part_thin):
        tf = np.flatnonzero(part_thin[local] & ~hit)
        if len(tf):
            tf_owner = part[local[tf]]
            tf_px, tf_py = px[tf], py[tf]
            inside = (tf_px >= low[tf_owner, 0] - thin_margin[tf_owner, 0]) & (
                tf_px <= high[tf_owner, 0] + thin_margin[tf_owner, 0]
            )
            inside &= (tf_py >= low[tf_owner, 1] - thin_margin[tf_owner, 1]) & (
                tf_py <= high[tf_owner, 1] + thin_margin[tf_owner, 1]
            )
            hit[tf[inside]] = True
    hit_idx = np.flatnonzero(hit)
    if len(hit_idx) == 0:
        return None
    hit_local = local[hit_idx]
    hit_owner = part[hit_local]
    u_hit, v_hit = u[hit_idx], v[hit_idx]
    within = (~part_thin[hit_local]) & (u_hit > _EDGE) & (v_hit > _EDGE) & (u_hit + v_hit < 1.0 - _EDGE)
    z = a[hit_local, 2] + u_hit * (c[hit_local, 2] - a[hit_local, 2]) + v_hit * (b[hit_local, 2] - a[hit_local, 2])
    # Rounded to a millionth of a unit: devices round the last bit of a product or a quotient
    # differently, and the field must not depend on the device it was built on.
    return i[hit_idx] * part_rows[hit_local] + j[hit_idx], hit_owner, np.round(z, _HEIGHT_DIGITS), within


def _vertical_hits_many(
    items: Sequence[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int, int, npt.NDArray[np.bool_]]],
    cell: float,
    *,
    workers: int | None = None,
) -> list[_Hits]:
    """`_vertical_hits` of each item (triangles, box, nx, ny, flat), evaluated in pure NumPy float64 chunks so
    runtime JAX never enables x64. A hit's triangle is numbered within its own item."""
    if not items:
        return []
    tris = [item[0] for item in items]
    flat = np.concatenate([item[4] for item in items])
    tri = np.concatenate(tris).astype(np.float64, copy=False)
    box, rows, grid_max = _row_grids(items)
    rows_i64 = rows.astype(np.int64)
    cell_f = float(cell)
    # A flat face thinner than a cell (the top of a fence) can fall between the grid points: it counts as a
    # cell wide, about its middle. The faces of one thin solid then still agree on their heights.
    low, high = tri[:, :, :2].min(axis=1), tri[:, :, :2].max(axis=1)
    spans = high - low
    thin_margin = np.maximum(cell_f - spans, 0.0) / 2
    margin = np.where(flat[:, None], thin_margin, 0.0)
    thin_face = flat & (spans.min(axis=1) < cell_f)
    lo = np.floor((low - margin - box) / cell_f).astype(np.int64) + 1
    hi = np.floor((high + margin - box) / cell_f).astype(np.int64)
    lo, hi = np.maximum(lo - 1, 0), np.minimum(hi, grid_max)
    counts = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0) * np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    width = np.maximum(hi[:, 1] - lo[:, 1] + 1, 1)
    active = np.flatnonzero(counts > 0)
    if len(active) == 0:
        return [
            (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.bool_))
            for _ in items
        ]
    cum_counts = np.cumsum(counts[active])
    ranges: list[tuple[int, int]] = []
    pos = 0
    while pos < len(active):
        base = int(cum_counts[pos - 1]) if pos > 0 else 0
        end = max(pos + 1, int(np.searchsorted(cum_counts, base + _HITS_BLOCK, side="right")))
        ranges.append((pos, end))
        pos = end

    total_pairs = int(cum_counts[-1])
    use_gpu = False
    if total_pairs >= 4096:
        from mapgen.sim._hullfield_gpu import (  # noqa: PLC0415
            _GPU_RASTER_MIN_PAIRS,
            gpu_hullfield_available,
            vertical_hits_chunk_gpu,
        )

        use_gpu = total_pairs >= _GPU_RASTER_MIN_PAIRS and gpu_hullfield_available()

    def run_range(bounds: tuple[int, int]) -> _Hits | None:
        part = active[bounds[0] : bounds[1]]
        if use_gpu:
            handled, gpu_hits = vertical_hits_chunk_gpu(
                part,
                tri=tri,
                low=low,
                high=high,
                thin_margin=thin_margin,
                thin_face=thin_face,
                lo=lo,
                width=width,
                counts=counts,
                box=box,
                rows_i64=rows_i64,
                cell_f=cell_f,
            )
            if handled:
                return gpu_hits
        return _hits_chunk_np(
            part,
            tri=tri,
            low=low,
            high=high,
            thin_margin=thin_margin,
            thin_face=thin_face,
            lo=lo,
            width=width,
            counts=counts,
            box=box,
            rows_i64=rows_i64,
            cell_f=cell_f,
        )

    n_workers = 1 if use_gpu else min(_tile_field_workers(workers), len(ranges))
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(run_range, ranges))
    else:
        results = [run_range(bounds) for bounds in ranges]
    chunks = [chunk for chunk in results if chunk is not None]
    if not chunks:
        return [
            (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.bool_))
            for _ in items
        ]
    return _split_hits(
        np.concatenate([c[0] for c in chunks]),
        np.concatenate([c[1] for c in chunks]),
        np.concatenate([c[2] for c in chunks]),
        np.concatenate([c[3] for c in chunks]),
        tris,
    )


# Triangle x grid point pairs per NumPy chunk in `_vertical_hits_many` and `_fill_layers`.
_HITS_BLOCK: Final = 1 << 20
# Rays that are held against every area at once (`_area_distance`).
_AREA_BLOCK: Final = 1024
_HEIGHT_DIGITS: Final = 6
# A hit this near an edge of its triangle (as a share of the triangle) is on the edge.
_EDGE: Final = 1e-6


def _hit_order(
    rays: npt.NDArray[np.int64],
    faces: npt.NDArray[np.int64],
    steps: npt.NDArray[np.int64],
    heights: npt.NDArray[np.float64],
) -> npt.NDArray[np.int64]:
    """The order of the hits by ray, highest first; at one height (to a thousandth of a unit), the faces that
    leave a solid before those that enter one, then by face. A ray crosses a face once, so the order is total
    and the same on every device. Sorted on the host: the hits are already there, and a device sort costs a
    transfer each way."""
    if len(rays) == 0:
        return np.zeros(0, np.int64)
    # Added zero turns a rounded -0.0 into 0.0, so heights that round to the same thousandth always tie.
    depth = -np.round(heights, _TIE) + 0.0
    if np.isfinite(depth).all():
        q = np.rint(depth * (10**_TIE)).astype(np.int64)
        q_min = int(q.min())
        q_span = int(q.max()) - q_min + 1
        max_ray = int(rays.max())
        if q_span < (1 << 28) and max_ray < (1 << 34) and (max_ray + 1) * q_span < (1 << 62):
            key = rays * q_span + (q - q_min)
            order = np.argsort(key, kind="quicksort").astype(np.int64)
            sk = key[order]
            ties = np.flatnonzero(sk[1:] == sk[:-1])
            if len(ties):
                if len(ties) > 2048:
                    return np.lexsort((faces, steps, depth, rays)).astype(np.int64)
                starts = np.concatenate([[ties[0]], ties[1:][ties[1:] != ties[:-1] + 1]])
                ends = np.concatenate([ties[:-1][ties[1:] != ties[:-1] + 1], [ties[-1]]]) + 2
                for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
                    sub = order[s:e]
                    order[s:e] = sub[np.lexsort((faces[sub], steps[sub]))]
            return order
    return np.lexsort((faces, steps, depth, rays)).astype(np.int64)


def _repeats(
    rays: npt.NDArray[np.int64],
    heights: npt.NDArray[np.float64],
    steps: npt.NDArray[np.int64],
    inner: npt.NDArray[np.bool_] | None,
) -> npt.NDArray[np.bool_]:
    """Which hits (sorted by ray, then highest first) are the second half of a side that the hit before them met: a ray
    down the edge the two halves share meets both. A hit inside its face has no other half, so a second one at its
    height belongs to another solid."""
    rounded = np.round(heights, 3)
    repeat = np.zeros(len(rays), np.bool_)
    repeat[1:] = (rays[1:] == rays[:-1]) & (rounded[1:] == rounded[:-1]) & (steps[1:] == steps[:-1]) & (steps[1:] != 0)
    if inner is not None:
        repeat[1:] &= ~(inner[1:] | inner[:-1])
    return repeat


def _ranked(
    values: Sequence[npt.NDArray[Any]],
    first: npt.NDArray[np.int64],
    run: npt.NDArray[np.int64],
    shape: tuple[int, int],
) -> list[npt.NDArray[Any]]:
    """Each of `values` (one entry per hit) as a block of `shape` (hit rank x ray) of rays whose hits begin at `first`
    and are `run` long, zero past a ray's hits; last, which places hold a hit."""
    starts = np.cumsum(run) - run
    row = np.repeat(np.arange(len(run)), run)
    # Hit k of a ray is at `first + k`; with the position in the concatenated runs as `arange`, its rank is
    # `arange - start` and its index `arange + (first - start)`: no second repeat.
    position = np.arange(len(row))
    at = position + (first - starts)[row]
    # One flat index shared by the blocks: a scatter by a single integer index is much cheaper than the same scatter by
    # a (rank, row) pair.
    cell = (position - starts[row]) * shape[1] + row
    out = [np.zeros(shape, v.dtype) for v in values]
    for block, v in zip(out, values, strict=True):
        block.ravel()[cell] = v[at]
    valid = np.zeros(shape, np.bool_)
    valid.ravel()[cell] = True
    return [*out, valid]


def _fill_layers(
    *,
    floors: npt.NDArray[np.float32],
    free: npt.NDArray[np.float32],
    rays: npt.NDArray[np.int64],
    heights: npt.NDArray[np.float64],
    faces: npt.NDArray[np.int64],
    crossing: npt.NDArray[np.int64],
    walkable: npt.NDArray[np.bool_],
    ny: int,
    inner: npt.NDArray[np.bool_] | None = None,
    from_area: Callable[[npt.NDArray[np.int64], npt.NDArray[np.float64]], npt.NDArray[np.float64]] | None = None,
) -> int:
    """Fill `floors` and `free` from the hits of every ray (sorted by ray, then highest first). Along one ray
    a walkable face reached from open space is a floor, with the free height up to the surface that closes
    that space above it. `LAYERS` floors are kept, lowest first: the highest ones, or with `from_area` (how far the
    floors of some rays lie from an area that a player walks) those of `_chosen`. All rays advance together, one
    hit per step, so the work is a few array operations per hit rank instead of a loop per ray. The two hits of a
    ray down the edge of two halves of one side count once (`inner`, `_repeats`). Returns the
    number of steps, the most hits on one ray."""
    if len(rays) == 0:
        return 0
    # The hits come sorted by ray, so each ray's hits are one run: its start and length, with no second sort.
    first = np.flatnonzero(np.concatenate([[True], rays[1:] != rays[:-1]]))
    ray_ids = rays[first]
    sizes = np.diff(np.concatenate([first, [len(rays)]]))
    count, deepest = len(ray_ids), int(sizes.max())
    found = np.zeros(count, np.int64)
    kept_z = np.zeros((count, LAYERS))
    kept_room = np.zeros((count, LAYERS))
    steps = crossing[faces]
    repeat = _repeats(rays, heights, steps, inner)
    hit_values = steps, heights.astype(np.float64, copy=False), repeat, walkable[faces]
    # Group rays by their number of hits (a power of two) so deep rays do not pad shallow ones.
    bucket = np.ceil(np.log2(sizes)).astype(np.int64)
    all_rays = np.arange(count)
    for level in np.unique(bucket):
        members = all_rays[bucket == level]
        width = int(sizes[members].max())
        rows = max(1, _HITS_BLOCK // width)
        for start in range(0, len(members), rows):
            part = members[start : start + rows]
            step_b, z_b, repeat_b, walk_b, valid_b = _ranked(hit_values, first[part], sizes[part], (width, len(part)))
            found[part], kept_z[part], kept_room[part] = _scan_layers_np(step_b, z_b, repeat_b, walk_b, valid_b)
    over = np.flatnonzero(found > LAYERS)
    if from_area is not None and len(over):
        # These few rays are scanned again with a place for every floor.
        most = 1 << (int(found.max()) - 1).bit_length()
        for level in np.unique(bucket[over]):
            members = over[bucket[over] == level]
            width = int(sizes[members].max())
            rows = max(1, _HITS_BLOCK // width)
            for start in range(0, len(members), rows):
                part = members[start : start + rows]
                step_b, z_b, repeat_b, walk_b, valid_b = _ranked(
                    hit_values, first[part], sizes[part], (width, len(part))
                )
                _, z, room = _scan_layers_np(step_b, z_b, repeat_b, walk_b, valid_b, layers=most)
                has = np.arange(most) < found[part, None]
                keep = _chosen(has, room, from_area(ray_ids[part], np.where(has, z, np.inf)))
                kept_z[part], kept_room[part] = np.take_along_axis(z, keep, 1), np.take_along_axis(room, keep, 1)
    _store_kept(floors=floors, free=free, ray_ids=ray_ids, ny=ny, found=found, kept_z=kept_z, kept_room=kept_room)
    return deepest


def _chosen(
    has: npt.NDArray[np.bool_], room: npt.NDArray[np.float64], from_area: npt.NDArray[np.float64]
) -> npt.NDArray[np.int64]:
    """Which `LAYERS` floors of each ray stay, highest first, of more than that many (ray x floor, highest first; `has`
    marks the places that hold one). A floor with room for a crouched hull goes before one without, whatever its
    height, then the one nearer to an area (`_area_distance`), then the higher one."""
    crouch = room >= STANCE_HEIGHTS[1] + CLEARANCE
    rank = np.where(has, 4 * PAD * ~crouch + np.minimum(from_area, 2 * PAD), np.inf)
    first: npt.NDArray[np.int64] = np.argsort(rank, axis=1, kind="stable")[:, :LAYERS]
    return np.sort(first, axis=1)


def _store_kept(
    *,
    floors: npt.NDArray[np.float32],
    free: npt.NDArray[np.float32],
    ray_ids: npt.NDArray[np.int64],
    ny: int,
    found: npt.NDArray[np.int64],
    kept_z: npt.NDArray[np.float64],
    kept_room: npt.NDArray[np.float64],
) -> None:
    """Write each ray's kept floors into `floors` and `free`, lowest first."""
    kept = np.minimum(found, LAYERS)
    # Slot k holds the k-th lowest of the kept floors: the kept ones were found highest first.
    for slot in range(LAYERS):
        has = np.flatnonzero(kept > slot)
        source = kept[has] - 1 - slot
        i, j = np.divmod(ray_ids[has], ny)
        floors[i, j, slot] = kept_z[has, source]
        free[i, j, slot] = kept_room[has, source]


def _scan_layers_np(
    step: npt.NDArray[np.int64],
    z: npt.NDArray[np.float64],
    repeat: npt.NDArray[np.bool_],
    walk: npt.NDArray[np.bool_],
    valid: npt.NDArray[np.bool_],
    *,
    layers: int = LAYERS,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """`_fill_layers` along every ray at once in pure NumPy float64: the hits (rank x ray, highest first) are
    taken one rank per step. Returns each ray's floor count and its `layers` highest floors and their free
    heights, highest first."""
    ranks, rays = step.shape
    depth = np.zeros(rays, np.int64)
    ceiling = np.full(rays, np.inf, np.float64)
    found = np.zeros(rays, np.int64)
    last = np.zeros(rays, np.float64)
    kept_z = np.zeros((rays, layers), np.float64)
    kept_room = np.zeros((rays, layers), np.float64)
    min_height = STANCE_HEIGHTS[-1]
    for k in range(ranks):
        s = step[k]
        h = z[k]
        # A ray down a shared edge hits both triangles of one side: count that side once.
        live = valid[k] & ~repeat[k]
        room = np.minimum(ceiling - h, OPEN)
        # A floor with less room than the lowest stance holds no bot: keeping it could push a real floor
        # below it out of the cell's places (a stack of thin beams over a walkway). A cell with no floor
        # left is solid.
        floor = live & (s >= 0) & (depth == 0) & walk[k] & (room >= min_height) & ((found == 0) | (last - h >= _SAME))
        if np.any(floor):
            idx = np.flatnonzero(floor)
            slot = found[idx]
            fit = slot < layers
            if np.any(fit):
                fi = idx[fit]
                fs = slot[fit]
                kept_z[fi, fs] = h[fi]
                kept_room[fi, fs] = room[fi]
            found[idx] += 1
            last[idx] = h[idx]
        zero_depth = depth == 0
        np.copyto(ceiling, h, where=live & (s == 0) & zero_depth)
        np.copyto(depth, np.maximum(depth + s, 0), where=live)
        np.copyto(ceiling, h, where=live & (s < 0) & (depth == 0))
    return found, kept_z, kept_room
