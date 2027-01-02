"""What stops a view: a grid of solid and open space built from the collision mesh, and the test of a line in it.

The hull field (`mapgen.sim.hullfield`) is made for feet. It keeps the floors that a bot can stand on, so it knows
nothing about the air over a steep roof, and it holds player clip, which stops a player and no view. This field is
made for eyes and bullets. Each cell of a square grid is a column of small boxes, `RISE` units high, and one bit
says whether a box is solid. World brushes, displacements and solid props fill boxes; player clip does not. A
displacement with no hull collision stops a view, whatever the mover does with it.

- A closed solid fills the boxes whose middle it holds, along the vertical line through the middle of the cell. A
  solid thinner than a box fills the one box it lies in. The line is cut with the planes of the solid's sides too, not
  only with its faces: some props have a face wound inwards, and some brushes lack a side, so entries and exits do not
  match there.
- That line misses a thin plate that stands at an angle to the grid. So a solid thinner than a cell also fills each
  box in which its middle meets the level line through the middle of the box, along x or along y, whichever goes
  through the solid the shorter way. A line of sight that passes near the corner of two boxes can still get through.
- A solid whose sides do not close, as when the export cut them into pieces, has no known shape. Each upright face of
  it is filled alone, as far back as a line from its middle leaves the solid, when that is under `_THIN`. Glass and
  fences that are one face with nothing behind it are filled where they lie.
- A displacement is an open sheet. It fills every box that it touches, so no line gets from above it to below it.

Glass, fences and grates fill no box: people see through them. Both are kept apart (`SightField.glass` and
`SightField.grate`), because glass stops a blast and both stop a thrown grenade and a rocket.

A line is clear when none of the boxes at its sample points is solid. A sample reads one 32-bit word. Outside the
grid every place is open.

An edge of a solid is up to half a cell out of its place, and that shuts most of the clear long lines that the field
shuts. So the worlds of levels 1 and 2 also hold what stops a view in cells of `VIEW_CELL` (`with_view`), and their
batch looks through that grid (`view_grid_of`). The width of a cell is part of each grid (`origin`)."""

from __future__ import annotations

import math
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import trimesh
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import hullfield
from mapgen.sim.hullfield import HullField, MeshTriangles
from mapgen.sim.joined import line_numbers

# The side of a cell on the ground and the height of a box, units.
CELL: Final = 8.0
RISE: Final = 4.0
# The side of a cell of the grid that the bots of levels 1 and 2 look through (`with_view`).
VIEW_CELL: Final = 4.0
# The longest line of a field gets a sample every so many units of ground, whatever the side of its cells. Twice the
# samples in cells of 4 units open no more of the clear lines (7.3% shut instead of 7.1% on siege_coop).
SAMPLE_STEP: Final = CELL
_WORD: Final = 32
# The columns along x whose hits are held at once, and how many more are looked at on each side of them.
_STRIP: Final = 256
_BESIDE: Final = 4


# A solid up to this many cells wide also fills the boxes that its middle passes, between two sides that face away from
# each other (the cosine between their normals at most `_AWAY`). Its width is that of the thickest place, and a plank
# that tapers can be thinner than a cell elsewhere. A line across a corner says nothing of how thin a solid is.
_SLIM: Final = 2.0
_AWAY: Final = -0.9
# How far a corner of a solid may stand out of the plane of one of its sides, units: the corners are rounded.
_FLUSH: Final = 0.02
# The same for a piece of a prop, whose corners are rounded and turned.
_ROUNDED: Final = 0.1
# A side whose normal has no more than this along a line does not end that line.
_FLAT: Final = 1e-9
# A side that leans more than this (the level part of its normal) does not make a solid thin seen from the side.
_UPRIGHT: Final = 0.3
# The cosine between the normals of two faces of one side.
_SAME_SIDE: Final = 0.999
# A face of a solid that is no plate is filled as far back as the solid goes, when that is less than this (units).
_THIN: Final = 8.0
# The depth (units) of a face that nothing lies behind, and how much wider than itself each face is filled, so that
# two that meet leave no slit.
_SKIN: Final = 0.5
_SEAM: Final = 0.01


class SightFieldError(ValueError):
    """A world without a sight field."""


@dataclass(frozen=True)
class SightField:
    """`solid` (nx x ny x words, 32-bit): bit b of word w is the box number 32 w + b from the bottom.
    `origin` (4): the x and y of the middle of cell (0, 0), the height of the bottom, and the side of a cell. `glass`
    and `grate` hold the boxes of the glass and of the fences and grates in the same form, which `solid` leaves out:
    None when there is none. `fixed_glass` holds the part of the glass that never breaks (`mapgen.sim.breakage`).
    `veils` holds the plants and view brushes (`mapgen.sim.foliage.Veils`), or None. `view` is the `solid` and the
    `origin` of the same solids in smaller cells (`with_view`), None in a field that no batch looks through."""

    solid: npt.NDArray[np.uint32]
    origin: npt.NDArray[np.float32]
    glass: npt.NDArray[np.uint32] | None = None
    grate: npt.NDArray[np.uint32] | None = None
    fixed_glass: npt.NDArray[np.uint32] | None = None
    veils: Any = None
    view: tuple[npt.NDArray[np.uint32], npt.NDArray[np.float32]] | None = None


def build_sight_field(
    triangles: MeshTriangles, box: npt.NDArray[np.float64], z_span: tuple[float, float], cell: float = CELL
) -> SightField:
    """The field over `box` (min x, min y, max x, max y) and the heights of `z_span`."""
    solid, origin = _solid_boxes(hullfield.sight_triangles(triangles), _plates(triangles.mesh, None), box, z_span, cell)

    def apart(mark: str) -> npt.NDArray[np.uint32] | None:
        part = _marked_triangles(triangles, _marked(triangles.mesh, mark), box, z_span)
        return None if part is None else _solid_boxes(part, _plates(triangles.mesh, mark), box, z_span, cell)[0]

    if triangles.mesh is None:
        return SightField(solid, origin)
    glass = apart("glass_faces")
    fixed = apart(FIXED_GLASS) if triangles.mesh.pane_faces.any() else glass
    return SightField(solid, origin, glass, apart("grate_faces"), fixed)


def with_view(
    field: HullField,
    triangles: MeshTriangles,
    box: npt.NDArray[np.float64],
    z_span: tuple[float, float],
    cell: float = VIEW_CELL,
) -> HullField:
    """`field`, the hull field of `triangles` over `box` and `z_span`, with what stops a view in cells of `cell` too."""
    if field.sight is None:
        raise SightFieldError("this hull field has no sight field: build it with hullfield.build_field")
    view = _solid_boxes(hullfield.sight_triangles(triangles), _plates(triangles.mesh, None), box, z_span, cell)
    return replace(field, sight=replace(field.sight, view=view))


# The glass that no round breaks, among the masks of a mesh.
FIXED_GLASS: Final = "fixed_glass"


def _marked(mesh: CollisionMesh | None, mark: str) -> npt.NDArray[np.bool_]:
    """The faces of `mesh` with `mark`: the name of one of its masks, or `FIXED_GLASS`."""
    if mesh is None:
        return np.zeros(0, np.bool_)
    faces = mesh.glass_faces & ~mesh.pane_faces if mark == FIXED_GLASS else getattr(mesh, mark)
    return np.asarray(faces, np.bool_)


def _marked_triangles(
    triangles: MeshTriangles,
    marked: npt.NDArray[np.bool_],
    box: npt.NDArray[np.float64],
    z_span: tuple[float, float],
) -> MeshTriangles | None:
    """The faces `marked` of the mesh of `triangles` when any of them reaches into the field."""
    mesh = triangles.mesh
    if mesh is None or not marked.any():
        return None
    tri = np.asarray(mesh.vertices, np.float64)[np.asarray(mesh.faces)[marked]]
    low, high = tri.min(axis=1), tri.max(axis=1)
    if not ((high >= [*box[:2], z_span[0]]) & (low <= [*box[2:], z_span[1]])).all(axis=1).any():
        return None
    # With its mesh, a line that starts inside one of these solids at the top of the window counts as in it.
    return MeshTriangles(tri, low, high, np.zeros(len(tri), np.bool_), mesh=mesh, clip=False, own=marked)


def top_of(z_span: tuple[float, float]) -> float:
    """The height that a field over `z_span` reaches: its boxes fill whole words."""
    return float(z_span[0]) + math.ceil(math.ceil((z_span[1] - z_span[0]) / RISE) / _WORD) * _WORD * RISE


def _runs_in(
    view: MeshTriangles,
    box: npt.NDArray[np.float64],
    ends: tuple[float, float],
    cell: float,
    strip: tuple[int, int],
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]]:
    """The boxes that the faces `view` fill in the columns `strip` (first x, end x) of the grid over `box`: the flat
    index of each column in the strip, its first and its last box. A face reaches into columns beside it, so the hits
    are looked for in some more columns than these."""
    corner, nx, ny = hullfield._grid(box, cell)
    begin, end = max(strip[0] - _BESIDE, 0), min(strip[1] + _BESIDE, nx)
    part = box.copy()
    # The middle of the first column is half a unit below a whole one (`hullfield._grid`).
    if begin > 0:
        part[0] = corner[0] + 0.5 + begin * cell
    if end < nx:
        part[2] = corner[0] + (end - 1) * cell
    bottom = ends[0]
    hits = hullfield.field_hits(view, part, ends, cell)
    assert (hits.nx, hits.ny) == (end - begin, ny)
    rays, high, low = hullfield.solid_stretches(hits, bottom)
    first = np.ceil((low - bottom) / RISE - 0.5).astype(np.int64)
    last = np.ceil((high - bottom) / RISE - 0.5).astype(np.int64) - 1
    thin = last < first
    middle = np.floor(((low + high) / 2 - bottom) / RISE).astype(np.int64)
    first, last = np.where(thin, middle, first), np.where(thin, middle, last)
    sheets = hullfield.sheet_columns(view, part, cell)
    found = (
        (rays, first, last),
        (
            sheets.rays,
            np.floor((sheets.low - bottom) / RISE).astype(np.int64),
            np.floor((sheets.high - bottom) / RISE).astype(np.int64),
        ),
    )
    skip = (strip[0] - begin) * ny
    inside = [(ray >= skip) & (ray < skip + (strip[1] - strip[0]) * ny) for ray, _, _ in found]
    return [(ray[at] - skip, a[at], b[at]) for (ray, a, b), at in zip(found, inside, strict=True)]


def _solid_boxes(
    view: MeshTriangles,
    plates: list[_Plate],
    box: npt.NDArray[np.float64],
    z_span: tuple[float, float],
    cell: float,
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float32]]:
    """The `solid` and `origin` of the field of the faces `view`, which bound the solids `plates`."""
    bottom, top = ends = (float(z_span[0]), top_of(z_span))
    words = round((top - bottom) / (_WORD * RISE))
    corner, nx, ny = hullfield._grid(box, cell)
    origin = np.array([*corner, bottom, cell], np.float32)
    shape = (nx, ny, words)
    plated = [run for plate in plates if (run := _columns(shape, origin, plate)) is not None]
    solid = np.zeros(shape, np.uint32)
    # In strips along x, as the hits of a whole map at once take gigabytes.
    for start in range(0, nx, _STRIP):
        stop = min(start + _STRIP, nx)
        runs = _runs_in(view, box, ends, cell, (start, stop))
        for ray, low, high in plated:
            own = (ray >= start * ny) & (ray < stop * ny)
            runs.append((ray[own] - start * ny, low[own], high[own]))
        rays, first, last = (np.concatenate(part) for part in zip(*runs, strict=True))
        solid[start:stop] = _filled(rays, first, last, (stop - start) * ny, words).reshape(stop - start, ny, words)
    for plate in plates:
        if plate.width < _SLIM * cell:
            _fill_plate(solid, origin, plate)
    return solid, origin


@dataclass(frozen=True)
class _Plate:
    """A convex solid: its sides (outward normals and distances), its bounds, and how thin it is, measured level
    through one of its upright sides (inf when it has none)."""

    normals: npt.NDArray[np.float64]
    dists: npt.NDArray[np.float64]
    low: npt.NDArray[np.float64]
    high: npt.NDArray[np.float64]
    width: float
    along: int  # the axis (0 for x, 1 for y) that goes through that side the shorter way


_PLATES: weakref.WeakKeyDictionary[CollisionMesh, dict[str | None, list[_Plate]]] = weakref.WeakKeyDictionary()
_PLATES_LOCK: Final = threading.Lock()


def _plates(mesh: CollisionMesh | None, mark: str | None) -> list[_Plate]:
    """The convex solids of the faces of `mesh` that carry `mark` (the name of one of its masks, or `FIXED_GLASS`), or
    with None of those that stop a view. Found once for each mesh, because many fields are built over one."""
    if mesh is None:
        return []
    with _PLATES_LOCK:
        cached = _PLATES.setdefault(mesh, {}).get(mark)
    if cached is not None:
        return cached
    faces = ~(mesh.clip_faces | mesh.see_through_faces | mesh.sheet_faces) if mark is None else _marked(mesh, mark)
    found: list[_Plate] = []
    rest: list[npt.NDArray[np.float64]] = []
    for solid in _convex_solids(mesh, faces):
        plate = _plate(solid)
        if plate is None:
            rest.append(solid)
        else:
            found.append(plate)
    if rest:
        found += _face_plates(mesh, faces, np.concatenate(rest), alone=mark is not None)
    with _PLATES_LOCK:
        return _PLATES.setdefault(mesh, {}).setdefault(mark, found)


def _face_plates(
    mesh: CollisionMesh, chosen: npt.NDArray[np.bool_], tri: npt.NDArray[np.float64], *, alone: bool
) -> list[_Plate]:
    """A thin plate for each of the triangles `tri`, faces of solids of which nobody knows the whole shape:
    from the face back to where a line from its middle leaves the solid by one of the faces `chosen` of `mesh`. A line
    through the face is stopped there, so the plate stops nothing that the mesh lets pass. With `alone` a face with no
    side behind it gets a plate too: glass and fences are often one face. Without it the flat faces are left to the
    vertical lines of the field, which meet them."""
    normals, dists = _sides(tri)
    tri = tri[_normals(tri)[1]]
    if not alone:
        upright = np.hypot(normals[:, 0], normals[:, 1]) > _UPRIGHT
        tri, normals, dists = tri[upright], normals[upright], dists[upright]
    if len(tri) == 0:
        return []
    faces = np.asarray(mesh.faces)[chosen]
    start = tri.mean(axis=1) - _FLUSH * normals
    from mapgen.sim.gpu_raytrace import JaxRayIntersector, gpu_raytrace_enabled  # noqa: PLC0415

    if gpu_raytrace_enabled(ray_count=len(start)):
        met = JaxRayIntersector(mesh.vertices, faces).intersects_first(start, -normals)
    else:
        part = trimesh.Trimesh(mesh.vertices, faces, process=False, validate=False)
        ray = getattr(part, "ray", None)
        caster = (
            ray
            if isinstance(ray, trimesh.ray.ray_pyembree.RayMeshIntersector)
            else trimesh.ray.ray_pyembree.RayMeshIntersector(part)
        )
        met = caster.intersects_first(start, -normals)
    behind, _ = _normals(np.asarray(mesh.vertices, np.float64)[faces[met]])
    behind /= np.maximum(np.linalg.norm(behind, axis=1, keepdims=True), 1e-12)
    leaves = -np.einsum("ij,ij->i", behind, normals)
    corner = np.asarray(mesh.vertices, np.float64)[faces[met, 0]]
    away = np.einsum("ij,ij->i", start - corner, behind) / np.where(leaves > 0.5, -leaves, -1.0) + _FLUSH
    thin = (met >= 0) & (leaves > 0.5) & (away < _THIN)
    depth = np.where(thin, away, _SKIN if alone else np.inf)
    plates: list[_Plate] = []
    level = np.hypot(normals[:, 0], normals[:, 1])
    along = (np.abs(normals[:, 1]) > np.abs(normals[:, 0])).astype(int)
    for k in np.flatnonzero(np.isfinite(depth)):
        face, normal, dist, deep = tri[k], normals[k], dists[k], depth[k]
        rim = np.cross(np.roll(face, -1, axis=0) - face, normal)
        rim /= np.linalg.norm(rim, axis=1, keepdims=True)
        ends = np.einsum("ij,ij->i", rim, face) + _SEAM
        corners = np.concatenate([face, face - deep * normal])
        plates.append(
            _Plate(
                np.concatenate([[normal, -normal], rim]),
                np.concatenate([[dist, deep - dist], ends]),
                corners.min(axis=0) - _SEAM,
                corners.max(axis=0) + _SEAM,
                float(deep / level[k]) if level[k] > _UPRIGHT else math.inf,
                int(along[k]),
            )
        )
    return plates


def _convex_solids(mesh: CollisionMesh, chosen: npt.NDArray[np.bool_]) -> list[npt.NDArray[np.float64]]:
    """The triangles (n x 3 x 3) of each convex solid that the faces `chosen` of `mesh` bound. The faces of a prop's
    piece share their corners. The sides of a brush do not, but they follow each other: a side belongs to the solid
    before it when the two are convex together."""
    faces = np.asarray(mesh.faces)[chosen]
    if len(faces) == 0:
        return []
    count, points = len(faces), int(faces.max()) + 1
    links = coo_array(
        (np.ones(3 * count, np.int8), (np.repeat(np.arange(count), 3), faces.ravel() + count)),
        shape=(count + points, count + points),
    )
    _, label = connected_components(links, directed=False)
    order = np.argsort(label[:count], kind="stable")
    cuts = np.flatnonzero(np.diff(label[:count][order])) + 1
    parts = sorted(np.split(order, cuts), key=lambda part: int(part[0]))
    corners = np.asarray(mesh.vertices, np.float64)[faces]
    solids: list[npt.NDArray[np.float64]] = []
    brush: list[npt.NDArray[np.float64]] = []
    normals: list[npt.NDArray[np.float64]] = []
    dists: list[float] = []

    def close() -> None:
        if brush:
            solids.append(np.concatenate(brush))
        brush.clear()
        normals.clear()
        dists.clear()

    for part in parts:
        tri = corners[part]
        normal, dist = _sides(tri)
        if len(normal) == 0:
            continue
        if np.abs(tri.reshape(-1, 3) @ normal[0] - dist[0]).max() > _FLUSH:
            close()
            solids.append(tri)
            continue
        if brush:
            before = np.concatenate(brush).reshape(-1, 3)
            behind = (before @ normal[0] <= dist[0] + _FLUSH).all()
            inside = (tri.reshape(-1, 3) @ np.array(normals).T <= np.array(dists) + _FLUSH).all()
            if not (behind and inside):
                close()
        brush.append(tri)
        normals.append(normal[0])
        dists.append(float(dist[0]))
    close()
    return solids


def _normals(tri: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """The outward normal of each triangle, as long as twice its area, and whether it has one."""
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return normal, np.linalg.norm(normal, axis=1) > 1e-6


def _sides(tri: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The outward unit normal and the distance of the plane of each triangle that has an area."""
    normal, some = _normals(tri)
    size = np.linalg.norm(normal, axis=1)
    normal = normal[some] / size[some, None]
    return normal, np.einsum("ij,ij->i", normal, tri[some, 0])


def _plate(tri: npt.NDArray[np.float64]) -> _Plate | None:
    """The solid of the triangles `tri`, or None when they bound no volume or are not convex."""
    normals, dists = _sides(tri)
    if len(normals) < 2:
        return None
    corners = np.unique(tri.reshape(-1, 3), axis=0)
    inwards = normals @ corners.mean(axis=0) > dists
    normals, dists = np.where(inwards[:, None], -normals, normals), np.where(inwards, -dists, dists)
    _, at = np.unique(np.round(np.column_stack([normals, dists]), 3), axis=0, return_index=True)
    normals, dists = normals[at], dists[at]
    along = corners @ normals.T
    deep = dists - along.min(axis=0)
    if (along.max(axis=0) - dists).max() > _ROUNDED or deep.min() <= _FLUSH:
        return None
    if _is_open(tri):
        # The solid lacks a side or has one that faces inwards. One missing side is closed; with more of them nobody
        # knows how far the solid reaches.
        hull = np.unique(np.round(ConvexHull(corners).equations, 3), axis=0)
        turn = np.arange(len(hull))[:, None] > np.arange(len(hull))
        hull = hull[~(turn & (hull[:, :3] @ hull[:, :3].T > _SAME_SIDE)).any(axis=1)]
        known = (hull[:, :3] @ normals.T > _SAME_SIDE).any(axis=1)
        if (~known).sum() > 1:
            return None
        normals = np.concatenate([normals, hull[~known, :3]])
        dists = np.concatenate([dists, -hull[~known, 3]])
        deep = dists - (corners @ normals.T).min(axis=0)
    level = np.hypot(normals[:, 0], normals[:, 1])
    upright = level > _UPRIGHT
    width = float((deep[upright] / level[upright]).min()) if upright.any() else math.inf
    thin = int(np.argmin(np.where(upright, deep / np.maximum(level, 1e-9), np.inf)))
    along = int(np.abs(normals[thin, 1]) > np.abs(normals[thin, 0]))
    return _Plate(normals, dists, corners.min(axis=0), corners.max(axis=0), width, along)


def _is_open(tri: npt.NDArray[np.float64]) -> bool:
    """Whether an edge of the triangles `tri` lacks the triangle on its other side, wound the same way. A triangle too
    thin to have three corners here closes nothing: slivers alone would pass for a solid as large as their bounds."""
    _, corner = np.unique(np.round(tri.reshape(-1, 3) * 20.0), axis=0, return_inverse=True)
    ring = corner.reshape(-1, 3)
    if (ring == np.roll(ring, 1, axis=1)).any():
        return True
    edges = ring[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    return sorted(map(tuple, edges.tolist())) != sorted(map(tuple, edges[:, ::-1].tolist()))


def _cells(
    shape: tuple[int, ...], origin: npt.NDArray[np.float32], plate: _Plate, reach: float
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The first and the last cell (x, y) whose middle is within `reach` cells of the bounds of `plate`."""
    corner, cell = origin[:2].astype(np.float64), float(origin[3])
    first = np.maximum(np.ceil((plate.low[:2] - corner) / cell - reach).astype(np.int64), 0)
    last = np.minimum(np.floor((plate.high[:2] - corner) / cell + reach).astype(np.int64), np.array(shape[:2]) - 1)
    return first, last


def _columns(
    shape: tuple[int, int, int], origin: npt.NDArray[np.float32], plate: _Plate
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]] | None:
    """The boxes that `plate` holds the middle of: for each column its flat index, the first and the last box."""
    first, last = _cells(shape, origin, plate, 0.0)
    if (last < first).any():
        return None
    corner, bottom, cell = origin[:2].astype(np.float64), float(origin[2]), float(origin[3])
    i, j = np.arange(first[0], last[0] + 1), np.arange(first[1], last[1] + 1)
    middle_x, middle_y = corner[0] + i * cell, corner[1] + j * cell
    room = plate.dists - middle_x[:, None, None] * plate.normals[:, 0] - middle_y[:, None] * plate.normals[:, 1]
    low, high, meets = _stretch(room, plate.normals[:, 2], plate.low[2], plate.high[2])
    middle = np.floor(((low + high) / 2 - bottom) / RISE)
    low, high = np.ceil((low - bottom) / RISE - 0.5), np.ceil((high - bottom) / RISE - 0.5) - 1.0
    if not np.isfinite(plate.width):
        # A flat face, thinner than a box: it fills the one it lies in.
        low, high = np.where(high < low, middle, low), np.where(high < low, middle, high)
    low, high = np.maximum(low, 0.0), np.minimum(high, shape[2] * _WORD - 1.0)
    row, step = np.nonzero(meets & (high >= low))
    return i[row] * shape[1] + j[step], low[row, step].astype(np.int64), high[row, step].astype(np.int64)


def _stretch(
    room: npt.NDArray[np.float64], slope: npt.NDArray[np.float64], low: float, high: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Where each of many parallel lines enters and leaves a convex solid, and whether it meets it. `room` (... x
    sides) is how far the start of each line is inside each side, `slope` how fast it nears that side."""
    flat = np.abs(slope) <= _FLAT
    at = room / np.where(flat, 1.0, slope)
    start = np.maximum(np.where(slope < -_FLAT, at, -np.inf).max(axis=-1), low)
    end = np.minimum(np.where(slope > _FLAT, at, np.inf).min(axis=-1), high)
    return start, end, (end >= start) & (np.where(flat, room, 0.0) >= 0.0).all(axis=-1)


def _fill_plate(solid: npt.NDArray[np.uint32], origin: npt.NDArray[np.float32], plate: _Plate) -> None:
    """Fill the boxes of `solid` in which the middle of the thin `plate` meets the level line through the middle of the
    box, along x or along y: the one that goes through the plate the shorter way."""
    corner, bottom, cell = origin[:2].astype(np.float64), float(origin[2]), float(origin[3])
    first, last = _cells(solid.shape, origin, plate, 0.5)
    low = max(math.ceil((plate.low[2] - bottom) / RISE - 0.5), 0)
    high = min(math.floor((plate.high[2] - bottom) / RISE - 0.5), solid.shape[2] * _WORD - 1)
    if (last < first).any() or high < low:
        return
    levels = np.arange(low, high + 1)
    heights = bottom + (levels + 0.5) * RISE
    along, across = plate.along, 1 - plate.along
    rows = np.arange(first[across], last[across] + 1)
    middle = corner[across] + rows * cell
    room = plate.dists - middle[:, None, None] * plate.normals[:, across] - heights[:, None] * plate.normals[:, 2]
    slope = plate.normals[:, along]
    start, end, meets = _stretch(room, slope, plate.low[along], plate.high[along])
    if plate.width >= cell:
        at = room / np.where(np.abs(slope) <= _FLAT, 1.0, slope)
        enter = plate.normals[np.where(slope < -_FLAT, at, -np.inf).argmax(axis=-1)]
        leave = plate.normals[np.where(slope > _FLAT, at, np.inf).argmin(axis=-1)]
        meets &= np.einsum("...i,...i->...", enter, leave) <= _AWAY
    row, level = np.nonzero(meets)
    # One box for each line, where the middle of the plate is: its two sides would fill up to two, and close gaps.
    middle_at = (start[row, level] + end[row, level]) / 2
    found = np.rint((middle_at - corner[along]) / cell).astype(np.int64)
    on = (found >= first[along]) & (found <= last[along])
    row, level, found = row[on], level[on], found[on]
    place = (rows[row], found) if along else (found, rows[row])
    bit = np.uint32(1) << (levels[level] % _WORD).astype(np.uint32)
    np.bitwise_or.at(solid, (*place, levels[level] // _WORD), bit)


def _filled(
    rays: npt.NDArray[np.int64], first: npt.NDArray[np.int64], last: npt.NDArray[np.int64], cells: int, words: int
) -> npt.NDArray[np.uint32]:
    """The words of `cells` columns with the boxes `first` to `last` of each run filled in its column `rays`."""
    out = np.zeros((cells, words), np.uint32)
    order = np.argsort(rays, kind="stable")
    rays, first, last = rays[order], first[order], last[order]
    for word in range(words):
        low, high = np.maximum(first - word * _WORD, 0), np.minimum(last - word * _WORD, _WORD - 1)
        some = np.flatnonzero(high >= low)
        if len(some) == 0:
            continue
        mask = (np.uint64(1) << (high[some] - low[some] + 1).astype(np.uint64)) - np.uint64(1)
        mask = (mask << low[some].astype(np.uint64)).astype(np.uint32)
        column = rays[some]
        start = np.flatnonzero(np.concatenate([[True], column[1:] != column[:-1]]))
        out[column[start], word] = np.bitwise_or.reduceat(mask, start)
    return out


class ViewGrid(tuple[Any, ...]):
    """A `grid` of `lines_clear` for one map, its `solid` and `origin`, that says how many samples a line gets
    (`samples`): the shape alone does not tell how wide the cells are. The number is part of the compiled program."""

    samples: int

    def __new__(cls, solid: Any, origin: Any, samples: int) -> ViewGrid:
        grid = super().__new__(cls, (solid, origin))
        grid.samples = samples
        return grid


jax.tree_util.register_pytree_node(
    ViewGrid, lambda grid: (tuple(grid), grid.samples), lambda samples, parts: ViewGrid(*parts, samples)
)


def samples_of(grid: tuple[Any, ...]) -> int | None:
    """The samples that `grid` asks for on a line, or None: then its cells are `CELL` wide and its shape says it."""
    return grid.samples if isinstance(grid, ViewGrid) else None


def lines_clear(grid: tuple[Any, ...], eye: Any, ends: Any, passed: Callable[[Any], Any] | None = None) -> jax.Array:
    """Whether the straight line from `eye` to each of `ends` (points, k x 3) that share one ground position stays in
    open space of the field `grid`: its `solid` and `origin`, or those of several maps (map first) and the map's
    index. `passed` says which points (..., 3) are open whatever the field holds there."""
    solid, origin = grid[:2]
    if len(grid) == 3:
        origin = origin[grid[2]] if origin.ndim == 2 else origin
    nx, ny, words = solid.shape[-3:]
    numbers, over = line_numbers(solid, lambda: samples_of(grid) or _samples((nx, ny, words), CELL))
    t = over(numbers, 1.0)
    ground = eye[:2] + (ends[0, :2] - eye[:2]) * t[:, None]
    at = jnp.round((ground - origin[:2]) / origin[3]).astype(jnp.int32)
    inside = (at[:, 0] >= 0) & (at[:, 0] < nx) & (at[:, 1] >= 0) & (at[:, 1] < ny)
    i, j = jnp.clip(at[:, 0], 0, nx - 1), jnp.clip(at[:, 1], 0, ny - 1)
    z = eye[2] + (ends[:, 2:3] - eye[2]) * t[None, :]
    level = jnp.floor((z - origin[2]) / RISE).astype(jnp.int32)
    inside = inside & (level >= 0) & (level < words * _WORD)
    level = jnp.clip(level, 0, words * _WORD - 1)
    cell = (i, j, level // _WORD) if len(grid) == 2 else (grid[2], i, j, level // _WORD)
    hit = (solid[cell] >> (level % _WORD).astype(jnp.uint32)) & 1
    stops = (hit == 1) & inside
    if passed is not None:
        stops &= ~passed(jnp.concatenate([jnp.broadcast_to(ground, (*z.shape, 2)), z[..., None]], axis=-1))
    clear: jax.Array = ~jnp.any(stops, axis=-1)
    return clear


def _samples(shape: tuple[int, ...], cell: float) -> int:
    """The samples of a line in a grid of `shape` (cells along x and y, words) with cells `cell` wide: the longest line
    in the field gets one every `SAMPLE_STEP`. A line that rises through at most half of the field's height gets one in
    every box; a taller one can pass a sheet or a floor thinner than two boxes."""
    longest = math.hypot(shape[0], shape[1]) * cell / SAMPLE_STEP
    return max(math.ceil(longest), shape[2] * _WORD // 2) + 1


def grid_of(field: HullField) -> tuple[jax.Array, jax.Array]:
    """The `grid` of `lines_clear` for the sight field that comes with the hull field `field`."""
    if field.sight is None:
        raise SightFieldError("this hull field has no sight field: build it with hullfield.build_field")
    return jnp.asarray(field.sight.solid), jnp.asarray(field.sight.origin)


def view_grid_of(field: HullField) -> tuple[jax.Array, ...]:
    """The grid that the bots of a batch look through: the smaller cells of `with_view`, or `grid_of` for a field built
    without them. A reader that takes a sample only every `CELL` units (`hullfield.blast_lines`) needs `grid_of`: it
    would step over a thin wall here."""
    if field.sight is None or field.sight.view is None:
        return grid_of(field)
    solid, origin = field.sight.view
    return ViewGrid(jnp.asarray(solid), jnp.asarray(origin), _samples(solid.shape, float(origin[3])))


def blast_grid_of(field: HullField, *, panes: bool = True) -> tuple[jax.Array, jax.Array]:
    """`grid_of` with the glass as solid: what stops a blast. Without `panes` the glass that breaks is left out, for a
    reader that knows which of it is whole (`mapgen.sim.breakage`)."""
    solid, origin = grid_of(field)
    assert field.sight is not None
    glass = field.sight.glass if panes else field.sight.fixed_glass
    return solid if glass is None else solid | jnp.asarray(glass), origin


def solid_grid_of(field: HullField) -> tuple[jax.Array, jax.Array]:
    """`grid_of` with the glass, the fences and the grates as solid: what stops a thing that flies."""
    solid, origin = blast_grid_of(field)
    assert field.sight is not None
    grate = field.sight.grate
    return solid if grate is None else solid | jnp.asarray(grate), origin


def solid_at(grid: tuple[Any, ...], points: Any) -> jax.Array:
    """Whether the box of the field `grid` at each of `points` (..., 3) is solid, False outside the field: its `solid`
    and `origin`, or those of several maps (map first) and the map's index, as `lines_clear` takes them."""
    if len(grid) == 2:
        return hullfield._boxes_solid(grid, points)
    solid, origin, m = grid
    origin = origin[m] if origin.ndim == 2 else origin
    size = jnp.asarray([*solid.shape[1:3], solid.shape[3] * _WORD])
    at = jnp.round((points[..., :2] - origin[:2]) / origin[3])
    level = jnp.floor((points[..., 2:] - origin[2]) / RISE)
    place = jnp.concatenate([at, level], axis=-1).astype(jnp.int32)
    inside = ((place >= 0) & (place < size)).all(axis=-1)
    i, j, k = jnp.moveaxis(jnp.clip(place, 0, size - 1), -1, 0)
    hit = (solid[m, i, j, k // _WORD] >> (k % _WORD).astype(jnp.uint32)) & 1
    result: jax.Array = (hit == 1) & inside
    return result


def walled_ahead(grid: tuple[Any, ...], eyes: Any, views: Any, reach: float) -> jax.Array:
    """Whether a solid box of `grid` (as `solid_at` takes it) lies within `reach` units of each of `eyes` (P x 3) along
    its view, a yaw and a pitch in degrees (P x 2). A sample every `VIEW_CELL` units."""
    yaw, pitch = jnp.radians(views[:, 0]), jnp.radians(views[:, 1])
    along = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)], axis=1)
    away = VIEW_CELL * jnp.arange(1, int(reach // VIEW_CELL) + 1, dtype=jnp.float32)
    points = eyes[:, None, :] + along[:, None, :] * away[None, :, None]
    return jnp.any(solid_at(grid, points), axis=1)


def line_clear(grid: tuple[Any, ...], eye: Any, other: Any) -> jax.Array:
    """`lines_clear` for one line, between two points (3)."""
    result: jax.Array = lines_clear(grid, eye, other[None])[0]
    return result


__all__ = [
    "CELL",
    "RISE",
    "SAMPLE_STEP",
    "VIEW_CELL",
    "SightField",
    "SightFieldError",
    "ViewGrid",
    "blast_grid_of",
    "build_sight_field",
    "grid_of",
    "line_clear",
    "lines_clear",
    "samples_of",
    "solid_at",
    "solid_grid_of",
    "view_grid_of",
    "walled_ahead",
    "with_view",
]
