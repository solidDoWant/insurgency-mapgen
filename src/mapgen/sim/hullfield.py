"""The player's hull against the collision mesh: a layered height field per region, and the move rule on it.

A bot moves as a box (the player hull) that may not end a tick inside solid space. The field is built once per
region from the collision mesh (world brushes, displacements, solid static props and player clip) with vertical
lines on a square grid (numpy): each cell keeps up to `LAYERS` walkable floors, lowest first, and the free height above
each up to the next surface. Of more floors, those that a crouched hull fits on and those near an area stay (`_chosen`).
A solid that rises past the field's height window (a tall wall) is found by a point test at the top of each line, and a
displacement face too upright for the lines stands as a wall in every cell it
crosses. A cell that is solid from top to bottom holds one floor at infinity. A move reads only the cells under the
hull's footprint, so it costs the same for every bot and fuses into the jitted step.

The move rule follows the engine's ground movement: the hull may step up at most `STEP_HEIGHT` and falls down
any drop, it stands on the highest floor under its footprint that it can reach, and it fits only where every
cell of that footprint has a floor in reach and the free height over it holds its stance's height.
When the whole move does not fit, it slides along x, then along y, then takes a part of the move, else it
stays. A bot whose own place does not fit (a spawn inside a prop) is let out, so it is never stuck.
`hull_move_substeps` moves a blocked tick again as short moves, as the engine does, so a hull gets round a
corner or up steep stairs that one long move does not.
`link_passable` walks a hull along a nav link with this rule: a route uses only the links a hull can pass.

A field can also keep the material code of each solid (`HullField.materials`), for `walls_on_line`, which
gives the walls a line crosses.

Hull sizes come from the Insurgency server's view vectors (`g_InsViewVectors`, set by a static initializer of
`server_srv.so`, sha256 `HULL_SOURCE_SHA256`): a 34 x 34 box, 75 high standing, 49 crouched, 24 prone.
"""

from __future__ import annotations

import collections
import functools
import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from mapgen.geometry.collision import (
    OPENING_CELL,
    OPENING_STEP,
    CollisionMesh,
    Solid,
    Spans,
    both_spans,
    crack_spans,
    solid_spans,
)

if TYPE_CHECKING:
    from mapgen.sim.sightfield import SightField

HULL_SOURCE_SHA256: Final = "5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483"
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
# The most walls `walls_on_line` gives for one line. A round stops at the wall after them.
MAX_WALLS: Final = 4
# A stretch of solid shorter than this (units) is a touch, not a wall.
_GRAZE: Final = 0.01
# Two stretches of solid with less open space than this (units) between them are one wall.
_JOIN: Final = 0.1
# Free height above the highest floor of a cell (nothing over it).
OPEN: Final = 1e4
# A packed field (`pack_fields`) keeps each height as a 16-bit integer count of this many units above its map's
# base height: a move reads half the bytes, and a height is at most half a step off.
HEIGHT_STEP: Final = 0.125
# The packed code of a slot with no floor, and the highest code (a roof above it is read at that height).
_NO_FLOOR: Final = int(np.iinfo(np.int16).min)
_TOP: Final = int(np.iinfo(np.int16).max)
# A packed field keeps this much room (units) over its highest floor below its highest code: a standing hull
# and every eye line between two bots on the field stay under a roof read at the top.
_HEADROOM: Final = 2 * STANCE_HEIGHTS[0]
# The parts of a blocked move a hull tries, largest first, when no whole move or slide fits.
_PARTS: Final = (0.5, 0.25, 0.125)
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
class HullField:
    """`floors` (nx x ny x LAYERS, -inf where no floor) and `free` (the same shape) over the grid whose cell
    (0, 0) is at `origin` (x, y). `materials` (the same shape) holds, for each floor, the material code of the
    solid under it (`UNKNOWN_MATERIAL` where there is no floor), and is None for a field built without codes. A
    cell that is solid over the whole height window has one floor, at inf, with no free height: a cell with
    no floor at all is one where nothing is known. `sight` is what stops a view over the same box
    (`mapgen.sim.sightfield`), None for a field that only a mover reads.

    With doors that a player opens, `gates` holds them (`mapgen.sim.doors.DoorGates`) and `passage` is the field without
    them, which a hull moves against. The field itself keeps them closed, and so does `sight`. Without such doors both
    are None."""

    origin: npt.NDArray[np.float32]
    floors: npt.NDArray[np.float32]
    free: npt.NDArray[np.float32]
    materials: npt.NDArray[np.uint8] | None = None
    passage: HullField | None = None
    gates: Any = None
    sight: SightField | None = None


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


def mesh_triangles(mesh: CollisionMesh, *, materials: npt.ArrayLike | None = None) -> MeshTriangles:
    """The triangles of `mesh` and their bounds, for `build_field`. The faces a player falls
    through (`CollisionMesh.no_floor_faces`, the displacements flagged "no hull collision") are left out: a
    hull walks through them. `materials` holds one material code
    per face of the mesh."""
    codes = None if materials is None else np.asarray(materials, np.uint8)
    if codes is not None and codes.shape != (len(mesh.faces),):
        raise ValueError("materials needs one code per face")

    def taken(keep: npt.NDArray[np.bool_], **more: Any) -> MeshTriangles:
        faces = np.asarray(mesh.faces, np.int64)[keep]
        tri = np.asarray(mesh.vertices, np.float64)[faces]
        sheets = np.asarray(mesh.sheet_faces, np.bool_)[keep]
        known = None if codes is None else codes[keep]
        width = _side_widths(faces, tri)
        return MeshTriangles(tri, tri.min(axis=1), tri.max(axis=1), sheets, known, mesh, width=width, own=keep, **more)

    sight = taken(~np.asarray(mesh.clip_faces | mesh.see_through_faces, np.bool_), clip=False)
    keep = ~np.asarray(mesh.no_floor_faces, np.bool_)
    return taken(keep, sight=sight)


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


def sheet_columns(
    triangles: MeshTriangles, box: npt.NDArray[np.float64], cell: float, *, upright: bool = False
) -> SheetWalls:
    """The displacement faces over the grid of `box`, each in every cell that its shadow crosses, over the heights it
    has in that cell. With `upright`, only those that the grid's vertical lines can miss: too steep to stand on, and
    either upright or with a shadow narrower than a cell."""
    lo, hi = triangles.lo, triangles.hi
    corner, nx, ny = _grid(box, cell)
    half = cell / 2
    near = triangles.sheet & (hi[:, 0] >= box[0] - half) & (lo[:, 0] <= box[2] + half)
    ids = np.flatnonzero(near & (hi[:, 1] >= box[1] - half) & (lo[:, 1] <= box[3] + half))
    tri = triangles.tri[ids]
    if upright:
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nz = np.abs(normals[:, 2]) / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
        keep = _is_wall(tri, nz) | ((nz < WALKABLE_NZ) & (_shadow_width(tri) < cell))
        ids, tri = ids[keep], tri[keep]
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
    mesh: CollisionMesh | MeshTriangles, boxes: Sequence[npt.NDArray[np.float64]], cell: float = CELL
) -> list[TileHits]:
    """`tile_hits` of each of `boxes`, the hits of all of them found in the same device calls."""
    triangles = mesh if isinstance(mesh, MeshTriangles) else mesh_triangles(mesh)
    lo, hi = triangles.lo, triangles.hi
    prepared = []
    items = []
    for box in boxes:
        keep = (hi[:, 0] >= box[0]) & (lo[:, 0] <= box[2]) & (hi[:, 1] >= box[1]) & (lo[:, 1] <= box[3])
        ids = np.flatnonzero(keep)
        tri = triangles.tri[ids]
        corner, nx, ny = _grid(box, cell)
        grid_box = np.array([corner[0], corner[1], box[2], box[3]], np.float64)
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nz = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
        upright = _is_wall(tri, nz)
        ids, tri, nz = ids[~upright], tri[~upright], nz[~upright]
        prepared.append((box, corner, nx, ny, ids, nz))
        items.append((tri, grid_box, nx, ny, _may_widen(triangles, ids, nz, cell)))
    out = []
    for (box, corner, nx, ny, ids, nz), (rays, faces, heights, inner) in zip(
        prepared, _vertical_hits_many(items, cell), strict=True
    ):
        key = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        walls = _upright_walls(triangles, box, cell)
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
    line is in below it (never under zero, as `_scan_layers` counts), when it starts in `start` of them (none), and how
    many solids it leaves there that it was not in."""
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
    hits: FieldHits, bottom: float
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The stretches of each vertical line that lie in a closed solid: the grid point, the top and the bottom of each. A
    line that is still in a solid after its last hit stays in it down to `bottom`."""
    rays, z, depth, _ = _depths(hits, np.arange(len(hits.rays)))
    below = np.full(len(z), bottom)
    same = rays[1:] == rays[:-1]
    below[:-1][same] = z[1:][same]
    at = np.flatnonzero((depth > 0) & (z > below))
    return rays[at], z[at], below[at]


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
    if len(rays) == 0:
        return none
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


def _left_inside(
    hits: FieldHits,
    started: npt.NDArray[np.int64],
    cuts: tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64]],
    walls: SheetWalls,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Entries that keep each of `walls` whole where a line leaves a solid inside it that it was not in (`cuts` closed
    that solid higher up, or its top is left out): the grid point, the height, the step and the wall. Without them that
    exit would end the wall, and the wall's own underside would then end the solid that the line is in by there."""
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
    rays, z, _, extra = _depths(near, np.arange(count), started)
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
        own = np.ones(len(spans[0]), np.bool_) if k is None else spans[0] % len(self.shifts) == k
        return spans[0][own], spans[1][own], spans[2][own]


def _half_cell_grids(box: npt.NDArray[np.float64], view: Sequence[Solid], clips: Sequence[Solid]) -> _HalfCellGrids:
    shifts = np.array(list(itertools.product((0.0, CELL / 2), repeat=2)))
    first = np.floor(box[:2] / OPENING_CELL).astype(np.int64) - 2
    size = np.ceil(box[2:] / OPENING_CELL).astype(np.int64) + 3 - first
    cells = first + np.stack(np.divmod(np.arange(size.prod()), size[1]), axis=1)
    corners = np.array([_grid(box + np.tile(shift, 2), CELL)[0] for shift in shifts], np.float64)
    offsets = corners % OPENING_CELL
    seen, clipped = solid_spans(view, cells, offsets), solid_spans(clips, cells, offsets)
    return _HalfCellGrids(shifts, first, size, cells, corners, seen, clipped)


def opening_cells(
    mesh: CollisionMesh,
    box: npt.NDArray[np.float64],
    windows: Sequence[tuple[float, float]],
    solids: tuple[Sequence[Solid], Sequence[Solid]],
) -> npt.NDArray[np.int64]:
    """The world cells (`collision.OPENING_CELL`) over `box` where a field of `mesh`, which has no openings yet, holds a
    solid that is not there, among the convex `solids` that the mesh was made of (those that stop a view, and those that
    stop a mover alone): those of the columns of grids half a cell apart, and the cells beside them, for the grids in
    between. Asked of the lines from over the map and of those that start at the top of each of `windows`, the heights
    that fields are built over, the last those of a view: a line may start inside a solid that none enters from above,
    and it may enter one above the window through a face that reaches into it, while the face it leaves by does not. A
    view's own grid is asked too: which narrow faces a line meets depends on the cell (`_may_widen`)."""
    whole = mesh_triangles(mesh)
    over_all = float(mesh.vertices[:, 2].min()) - 1.0, float(mesh.vertices[:, 2].max()) + 1.0
    grids = _half_cell_grids(box, *solids)
    count = int(grids.size.prod()) * len(grids.shifts)
    found: list[npt.NDArray[np.int64]] = []
    for triangles, kinds in ((whole, (grids.seen, grids.clipped)), (sight_triangles(whole), (grids.seen,))):
        for cell, shift, k in grids.rasters():
            if k is None and triangles is whole:
                continue
            own = [grids.spans_of(k, spans) for spans in kinds]
            real = own[0] if len(own) == 1 else both_spans(*own)
            for z_span in (over_all, *windows) if k is not None else windows[-1:]:
                hits = field_hits(triangles, box + np.tile(shift, 2), z_span, cell)
                rays, top, low = solid_stretches(hits, z_span[0])
                column = grids.columns_of(k, hits)[rays]
                for lowest, highest in windows if z_span is over_all else (z_span,):
                    held = column, np.clip(low, lowest, highest), np.clip(top, lowest, highest)
                    found.append(_more_than(count, held, real) // len(grids.shifts))
    near = np.array(list(itertools.product((-1, 0, 1), repeat=2)), np.int64)
    return np.unique((grids.cells[np.unique(np.concatenate(found))][:, None] + near).reshape(-1, 2), axis=0)


def unended_columns(
    mesh: CollisionMesh,
    box: npt.NDArray[np.float64],
    windows: Sequence[tuple[float, float]],
    solids: tuple[Sequence[Solid], Sequence[Solid]],
) -> npt.NDArray[np.float64]:
    """The columns (N x 2, their x and y) over `box` where a field of `mesh` holds a solid down to its bottom that is
    none of the convex `solids` of the map (those that stop a view, and those that stop a mover alone), no crack between
    them and no upright displacement: nothing ended it. Both the field of the hull and that of a view, over each of
    `windows`. None in a mesh with the right openings."""
    whole = mesh_triangles(mesh)
    grids = _half_cell_grids(box, *solids)
    count = int(grids.size.prod()) * len(grids.shifts)
    cracks, all_cracks = crack_spans(*solids, grids.cells, grids.corners % OPENING_CELL)
    found: list[npt.NDArray[np.float64]] = []
    for triangles, kinds in (
        (whole, (grids.seen, grids.clipped, all_cracks)),
        (sight_triangles(whole), (grids.seen, cracks)),
    ):
        for cell, shift, k in grids.rasters():
            if k is None and triangles is whole:
                continue
            own = box + np.tile(shift, 2)
            sheets = sheet_columns(triangles, own, cell)
            for heights in windows if k is not None else windows[-1:]:
                hits = field_hits(triangles, own, heights, cell)
                column = grids.columns_of(k, hits)
                rays, high, low = _to_the_bottom(*solid_stretches(hits, heights[0]), heights[0])
                real = column[sheets.rays], sheets.low - _SAME, sheets.high + _SAME
                for spans in kinds:
                    # An opening is stored a little smaller than it is, so a gap of about `_SAME` stays.
                    at, bottom, top = grids.spans_of(k, spans)
                    real = both_spans(real, (at, bottom - OPENING_STEP, top + OPENING_STEP))
                bad = np.isin(column, _more_than(count, (column[rays], low, high), real))
                where = np.stack(np.divmod(np.flatnonzero(bad), hits.ny), axis=1)
                found.append(hits.origin.astype(np.float64)[:2] + where * cell)
    return np.unique(np.concatenate(found), axis=0)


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


def _more_than(count: int, one: Spans, other: Spans) -> npt.NDArray[np.int64]:
    """Which of `count` columns hold over `_SAME` units in a row that a span of `one` covers and none of `other`."""
    column = np.concatenate([one[0], one[0], other[0], other[0]])
    z = np.concatenate([one[1], one[2], other[1], other[2]])
    n, m = len(one[0]), len(other[0])
    order = np.lexsort((z, column))
    column, z = column[order], z[order]
    inside = [
        np.cumsum(np.repeat(np.array(step, np.int8), (n, n, m, m))[order], dtype=np.int64)
        for step in ((1, -1, 0, 0), (0, 0, 1, -1))
    ]
    alone = (inside[0][:-1] > 0) & (inside[1][:-1] == 0) & (column[1:] == column[:-1]) & (np.diff(z) > _SAME)
    out: npt.NDArray[np.int64] = np.flatnonzero(np.bincount(column[:-1][alone], minlength=count))
    return out


def _with_solids(
    hits: FieldHits,
    triangles: MeshTriangles,
    walls: SheetWalls,
    z_span: tuple[float, float],
    cell: float,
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
    code = np.zeros(len(walls.rays), np.uint8)
    if triangles.material is not None:
        code = triangles.material[walls.triangle]
    full = np.zeros(0, np.int64)
    full_code = np.zeros(0, np.uint8)
    if triangles.mesh is not None:
        point = np.arange(count)
        # The field's own corner is rounded to 32 bits, exactly at these half units.
        xy = hits.origin.astype(np.float64) + np.stack(np.divmod(point, hits.ny), axis=1) * cell
        inside = triangles.mesh.solid_faces(np.column_stack([xy, np.full(count, top)]))[: 2 if triangles.clip else 1]
        # A solid entered through a face above the window is counted already.
        entered = np.zeros(count, np.int64)
        np.add.at(entered, hits.rays[over], hits.crossing[hits.faces[over]])
        for k, face in enumerate(inside):
            # A solid whose faces are not in this field (glass, for a view) is none that a line starts in: nothing would
            # end it but the underside of the next solid down.
            of_field = np.ones(count, np.bool_) if triangles.own is None else triangles.own[face]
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


def hits_over(triangles: MeshTriangles, tile: TileHits, z_span: tuple[float, float]) -> FieldHits:
    """The hits of `field_over(triangles, tile, z_span)`."""
    take = (triangles.hi[tile.ids, 2] >= z_span[0]) & (triangles.lo[tile.ids, 2] <= z_span[1])
    walked = None if triangles.mesh is None else triangles.mesh.walked
    if not take.any():
        none = _no_hits(triangles, tile.origin, tile.nx, tile.ny)
        return replace(_with_solids(none, triangles, tile.walls, z_span, tile.cell), cell=tile.cell, walked=walked)
    crossing, walkable = _faces(triangles.sheet[tile.ids][take], tile.nz[take])
    renumber = np.cumsum(take) - 1
    chosen = take[tile.faces]
    faces = renumber[tile.faces[chosen]]
    material = None if triangles.material is None else triangles.material[tile.ids][take]
    heights = tile.heights[chosen]
    found = FieldHits(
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
    return replace(_with_solids(found, triangles, tile.walls, z_span, tile.cell), cell=tile.cell, walked=walked)


def field_over(triangles: MeshTriangles, tile: TileHits, z_span: tuple[float, float]) -> HullField:
    """`build_field(triangles, tile.box, z_span, tile.cell)`, from the hits of `tile`."""
    return fields_from_hits([hits_over(triangles, tile, z_span)])[0]


def build_field(
    mesh: CollisionMesh | MeshTriangles, box: npt.NDArray[np.float64], z_span: tuple[float, float], cell: float = CELL
) -> HullField:
    """The field over `box` (min x, min y, max x, max y) from the mesh's triangles between the heights of
    `z_span`. Every face counts (player clip blocks a player as a wall does). Faces other than displacements
    bound closed solids and face out of them, so a floor under a crate (the crate's underside on it) has no
    room. Deterministic: the hits are sorted. Many fields over one mesh take its `mesh_triangles`."""
    from mapgen.sim.sightfield import build_sight_field  # noqa: PLC0415

    triangles = mesh if isinstance(mesh, MeshTriangles) else mesh_triangles(mesh)
    field = fields_from_hits([field_hits(triangles, box, z_span, cell)])[0]
    return replace(field, sight=build_sight_field(triangles, box, z_span, cell))


def field_hits(
    mesh: CollisionMesh | MeshTriangles, box: npt.NDArray[np.float64], z_span: tuple[float, float], cell: float = CELL
) -> FieldHits:
    """The hits of `build_field(mesh, box, z_span, cell)`."""
    return field_hits_many(mesh, [(box, z_span)], cell)[0]


def field_hits_many(
    mesh: CollisionMesh | MeshTriangles,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    cell: float = CELL,
) -> list[FieldHits]:
    """`field_hits` of each request (box, z_span), the hits of all of them found in the same device calls."""
    triangles = mesh if isinstance(mesh, MeshTriangles) else mesh_triangles(mesh)
    out: list[FieldHits | None] = [None] * len(requests)
    pending: list[tuple[Any, ...]] = []
    items = []
    for k, (box, z_span) in enumerate(requests):
        tri, lo, hi = triangles.tri, triangles.lo, triangles.hi
        keep = (
            (hi[:, 0] >= box[0])
            & (lo[:, 0] <= box[2])
            & (hi[:, 1] >= box[1])
            & (lo[:, 1] <= box[3])
            & (hi[:, 2] >= z_span[0])
            & (lo[:, 2] <= z_span[1])
        )
        ids = np.flatnonzero(keep)
        tri = tri[keep]
        sheet = triangles.sheet[keep]
        material = None if triangles.material is None else triangles.material[keep]
        # Grid points at half units: brush edges lie on whole units, and a vertical line down the edge two
        # brushes share would cross both their faces at one height, which the inside count reads as one
        # crossing.
        corner, nx, ny = _grid(box, cell)
        origin = corner.astype(np.float32)
        grid_box = np.array([corner[0], corner[1], box[2], box[3]], np.float64)
        if len(tri) == 0:
            out[k] = _no_hits(triangles, origin, nx, ny)
            continue
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nz = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
        # A wall a fraction of a degree off vertical is still crossed by a line through its edge or its thin
        # shadow, and that lone crossing would count as entering a solid and hide every floor below it.
        upright = _is_wall(tri, nz)
        ids, tri, sheet, nz = ids[~upright], tri[~upright], sheet[~upright], nz[~upright]
        material = None if material is None else material[~upright]
        if len(tri) == 0:
            out[k] = _no_hits(triangles, origin, nx, ny)
            continue
        crossing, walkable = _faces(sheet, nz)
        items.append((tri, grid_box, nx, ny, _may_widen(triangles, ids, nz, cell)))
        pending.append((k, origin, nx, ny, crossing, walkable, material))
    for (k, origin, nx, ny, crossing, walkable, material), (rays, faces, heights, inner) in zip(
        pending, _vertical_hits_many(items, cell), strict=True
    ):
        out[k] = FieldHits(origin, nx, ny, rays, faces, heights, crossing, walkable, material, inner=inner)
    walked = None if triangles.mesh is None else triangles.mesh.walked
    return [
        replace(
            _with_solids(hits, triangles, _upright_walls(triangles, box, cell), z_span, cell), cell=cell, walked=walked
        )
        for hits, (box, z_span) in zip(out, requests, strict=True)
        if hits is not None
    ]


def fields_from_hits(parts: Sequence[FieldHits]) -> list[HullField]:
    """The field of each of `parts`. The hits of all of them are sorted and scanned together: each part's grid
    points and faces are numbered after the previous part's, so no two parts share a ray and each field is the
    one it would be alone."""
    cells = np.array([p.nx * p.ny for p in parts], np.int64)
    ray_base = np.concatenate([[0], np.cumsum(cells)[:-1]]).astype(np.int64)
    face_base = np.concatenate([[0], np.cumsum([len(p.crossing) for p in parts])[:-1]]).astype(np.int64)
    floors = np.full((int(cells.sum()), 1, LAYERS), -np.inf, np.float32)
    free = np.zeros((int(cells.sum()), 1, LAYERS), np.float32)
    if any(len(p.rays) for p in parts):
        rays = np.concatenate([p.rays + b for p, b in zip(parts, ray_base, strict=True)])
        faces = np.concatenate([p.faces + b for p, b in zip(parts, face_base, strict=True)])
        heights = np.concatenate([p.heights for p in parts])
        crossing = np.concatenate([p.crossing for p in parts])
        walkable = np.concatenate([p.walkable for p in parts])
        inner = np.concatenate([np.zeros(len(p.rays), np.bool_) if p.inner is None else p.inner for p in parts])
        # Highest hit first; at one height, the faces that leave a solid before those that enter one.
        order = _hit_order(rays, faces, crossing[faces], heights)

        def from_area(ray: npt.NDArray[np.int64], floor: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            part = np.searchsorted(ray_base, ray, side="right") - 1
            out = np.zeros(floor.shape)
            for k in np.unique(part):
                own = part == k
                out[own] = _area_distance(parts[k], ray[own] - ray_base[k], floor[own])
            return out

        _fill_layers(
            floors=floors,
            free=free,
            rays=rays[order],
            heights=heights[order],
            faces=faces[order],
            crossing=crossing,
            walkable=walkable,
            ny=1,
            inner=inner[order],
            from_area=from_area,
        )
    out = []
    for p, b in zip(parts, ray_base, strict=True):
        own = floors[b : b + p.nx * p.ny, 0].reshape(p.nx, p.ny, LAYERS)
        room = free[b : b + p.nx * p.ny, 0].reshape(p.nx, p.ny, LAYERS)
        materials = _floor_materials(p, own)
        if p.full is not None and len(p.full):
            # A line that starts inside a solid and meets no floor below it is solid all the way.
            i, j = np.divmod(p.full, p.ny)
            closed = ~np.isfinite(own[i, j]).any(axis=1)
            own[i[closed], j[closed], 0] = np.inf
            if materials is not None and p.full_material is not None:
                materials[i[closed], j[closed], 0] = p.full_material[closed]
        out.append(HullField(p.origin, own, room, materials))
    return out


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


def _vertical_hits_many(
    items: Sequence[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int, int, npt.NDArray[np.bool_]]],
    cell: float,
) -> list[_Hits]:
    """`_vertical_hits` of each item (triangles, box, nx, ny, flat), the triangles of all of them in the same
    device blocks, so the transfers follow the blocks and not the items. A hit's triangle is numbered within
    its own item."""
    if not items:
        return []
    tris = [item[0] for item in items]
    flat = np.concatenate([item[4] for item in items])
    tri = np.concatenate(tris)
    box, rows, grid_max = _row_grids(items)
    # A flat face thinner than a cell (the top of a fence) can fall between the grid points: it counts as a
    # cell wide, about its middle. The faces of one thin solid then still agree on their heights.
    low, high = tri[:, :, :2].min(axis=1), tri[:, :, :2].max(axis=1)
    spans = high - low
    thin_margin = np.maximum(cell - spans, 0.0) / 2
    margin = np.where(flat[:, None], thin_margin, 0.0)
    thin_face = flat & (spans.min(axis=1) < cell)
    lo = np.floor((low - margin - box) / cell).astype(np.int64) + 1
    hi = np.floor((high + margin - box) / cell).astype(np.int64)
    lo, hi = np.maximum(lo - 1, 0), np.minimum(hi, grid_max)
    counts = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0) * np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    width = np.maximum(hi[:, 1] - lo[:, 1] + 1, 1)
    cells: list[npt.NDArray[np.int64]] = []
    owners: list[npt.NDArray[np.int64]] = []
    heights: list[npt.NDArray[np.float64]] = []
    inner: list[npt.NDArray[np.bool_]] = []
    # Triangles go to the device in buckets by how many grid points they cover (a power of four), so each
    # bucket is a dense block of triangles x points and the kernel compiles for few shapes.
    bucket = np.where(counts > 0, np.ceil(np.log2(np.maximum(counts, 1)) / 2), -1).astype(np.int64)
    waiting: list[tuple[npt.NDArray[np.int64], *tuple[jax.Array, ...]]] = []
    waiting_bytes = 0

    def collect(blocks: list[tuple[npt.NDArray[np.int64], *tuple[jax.Array, ...]]]) -> None:
        fetched = jax.device_get([block[1:] for block in blocks])
        for block, (hit_host, index_host, z_host, inner_host) in zip(blocks, fetched, strict=True):
            part = block[0]
            row, column = np.nonzero(hit_host)
            cells.append(index_host[row, column].astype(np.int64))
            owners.append(part[row].astype(np.int64))
            inner.append(inner_host[row, column])
            # Rounded to a millionth of a unit: devices round the last bit of a product or a quotient
            # differently, and the field must not depend on the device it was built on.
            heights.append(np.round(z_host[row, column].astype(np.float64), _HEIGHT_DIGITS))

    with jax.enable_x64(True):
        geometry = np.concatenate(
            [
                tri.reshape(-1, 9),
                low,
                high,
                thin_margin,
                lo.astype(np.float64),
                width[:, None].astype(np.float64),
                box,
                rows[:, None],
            ],
            axis=1,
        )
        for level in np.unique(bucket[bucket >= 0]):
            points = 4 ** int(level)
            members = np.flatnonzero(bucket == level)
            block_rows = max(1, _HITS_BLOCK // points)
            for first in range(0, len(members), block_rows):
                part = members[first : first + block_rows]
                size = min(block_rows, _padded_rows(len(part)))
                pad = size - len(part)
                # One transfer for the three inputs of a block.
                put = jax.device_put(
                    (
                        np.pad(geometry[part], ((0, pad), (0, 0))),
                        np.pad(counts[part], (0, pad)),
                        np.pad(thin_face[part], (0, pad)),
                    )
                )
                hit, cell_index, z, within = _hits_block(*put, cell=float(cell), points=points)
                # The device runs on while the next block is sent; the results come to the host together, so
                # a block does not wait for its own transfer.
                waiting.append((part, hit, cell_index, z, within))
                waiting_bytes += hit.size * (2 * hit.dtype.itemsize + cell_index.dtype.itemsize + z.dtype.itemsize)
                if waiting_bytes >= _WAITING_BYTES:
                    collect(waiting)
                    waiting, waiting_bytes = [], 0
        collect(waiting)
    if not cells:
        return [
            (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.bool_))
            for _ in items
        ]
    return _split_hits(
        np.concatenate(cells), np.concatenate(owners), np.concatenate(heights), np.concatenate(inner), tris
    )


# Triangle x grid point pairs per device call, and the fewest triangle rows a call is padded to.
_HITS_BLOCK: Final = 1 << 20
_MIN_ROWS: Final = 64
# Scans queued on the device before the host waits for the oldest result (`_fill_layers`).
_SCANS_IN_FLIGHT: Final = 8
# Rays that are held against every area at once (`_area_distance`).
_AREA_BLOCK: Final = 1024
# Bytes of results that wait on the device before they are brought to the host together (the stacked-batch size
# of the hull-link build on a device).
_WAITING_BYTES: Final = 128 * 1024**2


def _padded_rows(count: int) -> int:
    """The rows a device call of `count` rows is padded to. On the CPU, the next power of two. On an accelerator,
    the next power of four, so a map compiles about half the programs; padded rows are no hit, so the field is the
    same."""
    bits = max(count - 1, 0).bit_length()
    if jax.default_backend() != "cpu":
        bits += bits % 2
    return max(_MIN_ROWS, 1 << bits)


_HEIGHT_DIGITS: Final = 6
# A hit this near an edge of its triangle (as a share of the triangle) is on the edge.
_EDGE: Final = 1e-6


@functools.partial(jax.jit, static_argnames=("cell", "points"))
def _hits_block(
    geometry: jax.Array,
    counts: jax.Array,
    thin_face: jax.Array,
    *,
    cell: float,
    points: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """For each triangle (a row of `geometry`: corners, xy bounds, thin margin, first grid point, row width,
    grid corner and rows) and each of its first `points` grid points: whether the vertical line there crosses
    it, the point's flat index, the height, and whether it is well inside the triangle (never for a widened face, whose
    two halves both reach past their edge). Rows past a triangle's `counts` are no hit. Runs with 64-bit floats."""
    a, b, c = geometry[:, 0:3], geometry[:, 3:6], geometry[:, 6:9]
    low, high, around = geometry[:, 9:11], geometry[:, 11:13], geometry[:, 13:15]
    lo = geometry[:, 15:17].astype(jnp.int64)
    width = geometry[:, 17].astype(jnp.int64)
    corner, ny = geometry[:, 18:20], geometry[:, 20].astype(jnp.int64)
    offset = jnp.arange(points, dtype=jnp.int64)[None, :]
    valid = offset < counts[:, None]
    i = lo[:, 0:1] + offset // width[:, None]
    j = lo[:, 1:2] + offset % width[:, None]
    px, py = corner[:, 0:1] + i * cell, corner[:, 1:2] + j * cell

    def col(m: jax.Array, k: int) -> jax.Array:
        return m[:, k : k + 1]

    v0x, v0y = col(c, 0) - col(a, 0), col(c, 1) - col(a, 1)
    v1x, v1y = col(b, 0) - col(a, 0), col(b, 1) - col(a, 1)
    v2x, v2y = px - col(a, 0), py - col(a, 1)
    den = v0x * v1y - v1x * v0y
    ok = jnp.abs(den) > 1e-9
    den = jnp.where(ok, den, 1.0)
    u = (v2x * v1y - v1x * v2y) / den
    v = (v0x * v2y - v2x * v0y) / den
    hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    within = ok & ~thin_face[:, None] & (u > _EDGE) & (v > _EDGE) & (u + v < 1 - _EDGE)
    inside = (px >= col(low, 0) - col(around, 0)) & (px <= col(high, 0) + col(around, 0))
    inside &= (py >= col(low, 1) - col(around, 1)) & (py <= col(high, 1) + col(around, 1))
    hit |= ok & thin_face[:, None] & inside
    z = col(a, 2) + u * (col(c, 2) - col(a, 2)) + v * (col(b, 2) - col(a, 2))
    return hit & valid, i * ny[:, None] + j, z, within & valid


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
    hit_values = steps, heights, repeat, walkable[faces]
    # Rays go to the device in buckets by their number of hits (a power of two), each as a block of hit rank x
    # ray padded to powers of two, so the scan compiles for few shapes and a deep ray does not pad every other.
    bucket = np.ceil(np.log2(sizes)).astype(np.int64)
    queued: collections.deque[tuple[npt.NDArray[np.intp], Any]] = collections.deque()

    def collect(part: npt.NDArray[np.intp], out: Any) -> None:
        found[part], kept_z[part], kept_room[part] = (np.asarray(o)[: len(part)] for o in out)

    def blocks(some: npt.NDArray[np.intp]) -> Iterator[tuple[npt.NDArray[np.intp], Any]]:
        """The rays `some` in parts, each with its block on the device."""
        for level in np.unique(bucket[some]):
            width = 1 << int(level)
            members = some[bucket[some] == level]
            rows = max(1, _HITS_BLOCK // width)
            for start in range(0, len(members), rows):
                part = members[start : start + rows]
                height = min(rows, max(_MIN_ROWS, 1 << max(len(part) - 1, 0).bit_length()))
                yield part, jax.device_put(_ranked(hit_values, first[part], sizes[part], (width, height)))

    with jax.enable_x64(True):
        for part, hits in blocks(np.arange(count)):
            # The scan runs on the device while the host builds the next block: a result is read back only
            # once `_SCANS_IN_FLIGHT` newer scans are queued behind it, which also bounds the device memory.
            queued.append((part, _scan_layers(*hits)))
            if len(queued) > _SCANS_IN_FLIGHT:
                collect(*queued.popleft())
        while queued:
            collect(*queued.popleft())
        over = np.flatnonzero(found > LAYERS)
        if from_area is not None and len(over):
            # These few rays are scanned again with a place for every floor.
            most = 1 << (int(found.max()) - 1).bit_length()
            for part, hits in blocks(over):
                _, z, room = (np.asarray(o)[: len(part)] for o in _scan_layers(*hits, layers=most))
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


@functools.partial(jax.jit, static_argnames=("layers",))
def _scan_layers(
    step: jax.Array, z: jax.Array, repeat: jax.Array, walk: jax.Array, valid: jax.Array, *, layers: int = LAYERS
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`_fill_layers` along every ray at once: the hits (rank x ray, highest first) are taken one rank per
    step. Returns each ray's floor count and its `layers` highest floors and their free heights, highest first."""
    rays = step.shape[1]
    slots = jnp.arange(layers)

    def advance(state: Any, hit: Any) -> tuple[Any, None]:
        depth, ceiling, found, last, kept_z, kept_room = state
        s, h, again, w, live = hit
        # A ray down a shared edge hits both triangles of one side: count that side once.
        live = live & ~again
        room = jnp.minimum(ceiling - h, OPEN)
        # A floor with less room than the lowest stance holds no bot: keeping it could push a real floor
        # below it out of the cell's places (a stack of thin beams over a walkway). A cell with no floor
        # left is solid.
        floor = live & (s >= 0) & (depth == 0) & w & (room >= STANCE_HEIGHTS[-1]) & ((found == 0) | (last - h >= _SAME))
        into = floor[:, None] & (slots[None, :] == found[:, None])
        kept_z = jnp.where(into, h[:, None], kept_z)
        kept_room = jnp.where(into, room[:, None], kept_room)
        found = found + floor
        last = jnp.where(floor, h, last)
        ceiling = jnp.where(live & (s == 0) & (depth == 0), h, ceiling)
        depth = jnp.where(live, jnp.maximum(depth + s, 0), depth)
        ceiling = jnp.where(live & (s < 0) & (depth == 0), h, ceiling)
        return (depth, ceiling, found, last, kept_z, kept_room), None

    start = (
        jnp.zeros(rays, step.dtype),
        jnp.full(rays, jnp.inf),
        jnp.zeros(rays, step.dtype),
        jnp.zeros(rays),
        jnp.zeros((rays, layers)),
        jnp.zeros((rays, layers)),
    )
    (_, _, found, _, kept_z, kept_room), _ = jax.lax.scan(advance, start, (step, z, repeat, walk, valid))
    return found, kept_z, kept_room


def pack_fields(
    floors: npt.NDArray[np.float32], free: npt.NDArray[np.float32], origins: npt.NDArray[np.float32]
) -> tuple[npt.NDArray[np.int16], npt.NDArray[np.float32]]:
    """The fields of several maps (map first: floors, free heights and corners) packed for the device: one table
    (map, x, y, layer, 2) holding each floor and the roof over it (floor plus free height) side by side, as counts
    of `HEIGHT_STEP` above each map's base height, `_NO_FLOOR` where there is no floor; and each corner with the
    base height as a third entry. A cell's floors and roofs are next to each other, so a read of a cell touches
    one stretch of memory, not one in each of two tables. The base is a whole unit near the middle of the map's
    floors, so a floor on the step's grid is kept exactly; any other height is at most half a step off. Raises
    `ValueError` when a map's floors span more than the codes hold."""
    has = np.isfinite(floors)
    solid = np.isposinf(floors)
    bases = np.zeros(len(floors), np.float64)
    for m in range(len(floors)):
        if has[m].any():
            lo, hi = float(floors[m][has[m]].min()), float(floors[m][has[m]].max())
            bases[m] = round((lo + hi) / 2)
            if max(bases[m] - lo, hi + _HEADROOM - bases[m]) / HEIGHT_STEP > _TOP:
                raise ValueError(f"the floors of map {m} span {hi - lo:.0f} units, more than a packed field holds")
    base = bases[:, None, None, None]
    floor_codes = np.where(has, np.round((np.where(has, floors, 0.0) - base) / HEIGHT_STEP), _NO_FLOOR)
    roofs = np.where(has, floors.astype(np.float64) + free, 0.0)
    roof_codes = np.where(has, np.clip(np.round((roofs - base) / HEIGHT_STEP), _NO_FLOOR + 1, _TOP), _NO_FLOOR)
    # A solid cell's floor at infinity is packed as the highest code, above every bot.
    floor_codes, roof_codes = np.where(solid, _TOP, floor_codes), np.where(solid, _TOP, roof_codes)
    corners = np.concatenate([origins.astype(np.float32), bases.astype(np.float32)[:, None]], axis=1)
    return np.stack([floor_codes, roof_codes], axis=-1).astype(np.int16), corners


def _extent(floors: Any) -> tuple[int, int]:
    """The number of cells along x and y of a field's floors, or of a packed field's table (`pack_fields`)."""
    shape = floors.shape[:-1] if floors.dtype == jnp.int16 else floors.shape
    return shape[-3], shape[-2]


def _heights(floors: Any, free: Any, at: Any, origin: Any) -> tuple[Any, Any]:
    """The floors and free heights of the cells `at` of a field: read as they are, or, when `free` is `None`,
    unpacked from the floor and roof codes of a packed field's table `floors` (`pack_fields`) with the base
    height `origin[2]`."""
    if free is not None:
        return floors[at], free[at]
    codes = floors[at]
    floor_codes, top = codes[..., 0], codes[..., 1]
    floor = jnp.where(floor_codes == _NO_FLOOR, -jnp.inf, origin[2] + floor_codes.astype(jnp.float32) * HEIGHT_STEP)
    room = (top.astype(jnp.int32) - floor_codes.astype(jnp.int32)).astype(jnp.float32) * HEIGHT_STEP
    return floor, room


def _fits(grid: tuple[Any, ...], z: Any, xy: Any, height: Any, rise: Any) -> tuple[Any, Any]:
    """Whether a hull of `height` with its feet near `z` fits with its centre at `xy`, and the floor it then
    stands on: the highest floor under the footprint at most `rise` above `z`. `grid` is a field's floors, free
    heights and origin, or the floors and free heights of several maps (map first), the origin and the map; the
    fields may be packed (`pack_fields`: the table in place of the floors, and `None` in place of the free
    heights)."""
    floors, free, origin = grid[:3]
    nx, ny = _extent(floors)
    span = round(2 * HULL_HALF_WIDTH / CELL) + 1
    base = jnp.floor((xy - HULL_HALF_WIDTH - origin[:2]) / CELL).astype(jnp.int32) + 1
    ii = base[0] + jnp.arange(span)
    jj = base[1] + jnp.arange(span)
    inside = ((ii >= 0) & (ii < nx))[:, None] & ((jj >= 0) & (jj < ny))[None, :]
    # The grid points under the footprint: the window of `span` points may reach past its far side.
    near = (origin[0] + ii * CELL <= xy[0] + HULL_HALF_WIDTH)[:, None] & (
        origin[1] + jj * CELL <= xy[1] + HULL_HALF_WIDTH
    )[None, :]
    cells = (jnp.clip(ii, 0, nx - 1)[:, None], jnp.clip(jj, 0, ny - 1)[None, :])
    # A grid of several maps (a fourth entry, the map's index) is read in place: slicing out the map's field
    # first lets XLA copy the whole field for every bot.
    at = cells if len(grid) == 3 else (grid[3], *cells)
    f, room = _heights(floors, free, at, origin)
    f = jnp.where(inside[..., None], f, -jnp.inf)
    reach = (f <= z + rise) & near[..., None]
    support = jnp.max(jnp.where(reach, f, -jnp.inf))
    # A floor that rises into the hull (above what the hull can reach, below its top) is a wall.
    wall = jnp.any((f > z + rise) & (f < support + height) & near[..., None])
    # In each cell, the floor the hull's feet are over and the roof above it.
    under = jnp.where(reach, f, -jnp.inf)
    layer = jnp.argmax(under, axis=-1)
    floor = jnp.max(under, axis=-1)
    roof = floor + jnp.take_along_axis(room, layer[..., None], axis=-1)[..., 0]
    low = jnp.any(jnp.isfinite(floor) & (roof < support + height + CLEARANCE))
    # A cell with no floor in reach is solid up to its lowest floor, or open to nothing.
    solid = jnp.any(~jnp.isfinite(floor) & near)
    return ~solid & ~wall & ~low & jnp.all(inside | ~near), support


def stands_at(grid: tuple[Any, ...], point: Any, height: Any) -> jax.Array:
    """Whether a hull of `height` with its feet at `point` (3) stands there: it fits, and the floor under it is
    at most a step below its feet, so it does not fall on its first move."""
    ok, support = _fits(grid, point[2], point[:2], height, STEP_HEIGHT)
    result: jax.Array = ok & jnp.isfinite(support) & (point[2] - support <= STEP_HEIGHT)
    return result


def body_fits(grid: tuple[Any, ...], point: Any) -> jax.Array:
    """Whether a player with its feet at `point` (3) fits there in each stance (one bool for each of
    `STANCE_HEIGHTS`)."""
    result: jax.Array = jnp.stack([_fits(grid, point[2], point[:2], h, STEP_HEIGHT)[0] for h in STANCE_HEIGHTS])
    return result


def hull_move(grid: tuple[Any, ...], start: Any, end: Any, height: Any, rise: Any = STEP_HEIGHT) -> jax.Array:
    """Where a hull of `height` that stands at `start` (feet, 3) and moves toward `end` (x and y used) ends
    the tick, on the field `grid` (its floors, free heights and origin): the whole move, else the move along x
    only, else along y only, else a part of the move (`_PARTS`, so a hull comes up close to a wall), else
    `start`, with its feet on the floor there. A `start` that does not fit itself lets the whole move through."""
    return _move_by(grid, start, end[:2] - start[:2], height, rise)


def _tries(start: Any, delta: Any) -> jax.Array:
    """The points (x and y) a hull at `start` moving by `delta` tries, best first: the whole move, along x, along
    y, the parts of the move (`_PARTS`), and `start`."""
    return jnp.stack(
        [
            start[:2] + delta,
            start[:2] + delta * jnp.array([1.0, 0.0]),
            start[:2] + delta * jnp.array([0.0, 1.0]),
            *(start[:2] + delta * part for part in _PARTS),
            start[:2],
        ]
    )


def _move_by(grid: tuple[Any, ...], start: Any, delta: Any, height: Any, rise: Any = STEP_HEIGHT) -> jax.Array:
    """`hull_move` from `start` by `delta` (x and y)."""
    tries = _tries(start, delta)
    ok, floor = jax.vmap(lambda xy: _fits(grid, start[2], xy, height, rise))(tries)
    return _picked(start, tries, ok, floor)


def _picked(start: Any, tries: Any, ok: Any, floor: Any) -> jax.Array:
    """Where a hull at `start` ends among its `tries`, given whether each fits (`ok`) and its floor."""
    # A slide with nothing along its axis goes nowhere: it must not win over a part of the move.
    moves = jnp.any(tries != start[:2], axis=-1).at[-1].set(True)
    stuck = ~ok[-1]
    ok = ok & moves
    ok = ok.at[0].set(ok[0] | stuck)
    pick = jnp.argmax(ok)
    xy = jnp.where(ok[pick], tries[pick], start[:2])
    z = jnp.where(ok[pick] & jnp.isfinite(floor[pick]), floor[pick], start[2])
    result: jax.Array = jnp.concatenate([xy, z[None]])
    return result


# A tick whose whole move is blocked or slides is moved again as this many equal parts, each from where the last
# ended: a corner that one long move cannot get round, the engine's short moves can.
SUBSTEPS: Final = 2
# A whole move that ends this near (units) its target was not blocked.
_FREE_SLACK: Final = 1e-2


def _split_move(grid: tuple[Any, ...], start: Any, end: Any, height: Any, substeps: int) -> jax.Array:
    """The `substeps` moves of an equal part of the move from `start` toward `end`, each from where the last
    ended. Unrolled, not a loop: a loop on the device would read the field again on every pass."""
    part = (end[:2] - start[:2]) / substeps
    here = start
    for _ in range(substeps):
        here = _move_by(grid, here, part, height)
    result: jax.Array = here
    return result


# The tries of the split move's first part that are tries of the whole move too: a half (`SUBSTEPS` 2) of the
# move scaled by a part is the whole move scaled by half that part, exactly, since both are powers of two.
# Index pairs (first part's try, whole move's try) in `_tries` order.
_SHARED: Final = ((0, 3), (3, 4), (4, 5), (6, 6))
_OWN: Final = (1, 2, 5)


def _whole_move(grid: tuple[Any, ...], start: Any, end: Any, height: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`hull_move` from `start` toward `end`, with whether each of its tries fits and its floor, which the
    split move's first part reuses (`_split_rest`)."""
    tries = _tries(start, end[:2] - start[:2])
    ok, floor = jax.vmap(lambda xy: _fits(grid, start[2], xy, height, STEP_HEIGHT))(tries)
    return _picked(start, tries, ok, floor), ok, floor


def _split_rest(grid: tuple[Any, ...], start: Any, end: Any, height: Any, tested: tuple[Any, Any]) -> jax.Array:
    """`_split_move` (`SUBSTEPS` parts) from `start` toward `end`, given whether each of the whole move's tries
    fits and its floor (`tested`, from `_whole_move`): the first part tests only the footprints the whole move
    did not, 10 footprints, not 14."""
    ok, floor = tested
    part = (end[:2] - start[:2]) / SUBSTEPS
    first_tries = _tries(start, part)
    own_ok, own_floor = jax.vmap(lambda xy: _fits(grid, start[2], xy, height, STEP_HEIGHT))(
        first_tries[jnp.array(_OWN)]
    )
    order = [0] * len(first_tries)
    for mine, theirs in _SHARED:
        order[mine] = theirs
    for k, mine in enumerate(_OWN):
        order[mine] = ok.shape[0] + k
    pick = jnp.array(order)
    here = _picked(start, first_tries, jnp.concatenate([ok, own_ok])[pick], jnp.concatenate([floor, own_floor])[pick])
    for _ in range(SUBSTEPS - 1):
        here = _move_by(grid, here, part, height)
    return here


# The share of a batch's bots whose split move runs in the usual case: in a GPU profile of level-0 training about
# a fifth of the bots were blocked in each step. A step with more blocked bots runs the split move for every bot.
_SPLIT_SHARE: Final = 0.25


def hull_move_substeps(grid: tuple[Any, ...], start: Any, end: Any, height: Any, substeps: int = SUBSTEPS) -> jax.Array:
    """`hull_move` from `start` toward `end`, and when that move does not reach `end` (a wall blocked it or it
    slid), the `substeps` moves of an equal part of it instead, each from where the last ended. A free move ends
    where `hull_move` puts it."""
    whole = hull_move(grid, start, end, height)
    stepped = _split_move(grid, start, end, height, substeps)
    free = jnp.linalg.norm(whole[:2] - end[:2]) <= _FREE_SLACK
    result: jax.Array = jnp.where(free, whole, stepped)
    return result


def hull_moves(  # noqa: PLR0917
    floors: Any,
    free: Any,
    map_ids: Any,
    origins: Any,
    starts: Any,
    ends: Any,
    heights: Any,
    active: Any,
) -> jax.Array:
    """`hull_move_substeps` for a batch of bots (leading axis): bot i moves from `starts[i]` toward `ends[i]` on
    map `map_ids[i]`'s field (`floors`, `free`, origin `origins[i]`; a packed table and `None`, as `_fits`
    takes them). The `active` bots whose whole move did not reach its end take the `SUBSTEPS` split move; the
    others keep the whole move.

    Every bot makes the whole move. The split move runs for a fixed number of rows (`_SPLIT_SHARE` of the
    bots), filled with the blocked bots, so its footprints are not tested for the bots that throw it away; a step
    with more blocked bots runs it for every bot. Both are one pass of fused kernels with no device loop: a loop's
    condition goes to the host on every pass on a GPU. Each bot ends where `hull_move_substeps` alone puts it,
    whatever the other bots do."""
    bots = starts.shape[0]

    def whole(m: Any, origin: Any, start: Any, end: Any, height: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        return _whole_move((floors, free, origin, m), start, end, height)

    moved, ok, floor = jax.vmap(whole)(map_ids, origins, starts, ends, heights)
    blocked = active & (jnp.linalg.norm(moved[:, :2] - ends[:, :2], axis=-1) > _FREE_SLACK)

    def split(m: Any, origin: Any, move: tuple[Any, Any, Any], tested: tuple[Any, Any]) -> jax.Array:
        return _split_rest((floors, free, origin, m), *move, tested)

    rows = max(1, math.ceil(bots * _SPLIT_SHARE))

    def few() -> jax.Array:
        # Rows past the blocked bots repeat bot 0: each computes the same place, and only a blocked bot keeps it.
        picked = jnp.nonzero(blocked, size=rows, fill_value=0)[0]
        args = (map_ids, origins, (starts, ends, heights), (ok, floor))
        some: jax.Array = moved.at[picked].set(jax.vmap(split)(*jax.tree.map(lambda a: a[picked], args)))
        return some

    def every() -> jax.Array:
        stepped: jax.Array = jax.vmap(split)(map_ids, origins, (starts, ends, heights), (ok, floor))
        return stepped

    stepped = jax.lax.cond(jnp.sum(blocked) <= rows, few, every)
    result: jax.Array = jnp.where(blocked[:, None], stepped, moved)
    return result


# The engine's fall limits (`server_srv.so`, sha256 `HULL_SOURCE_SHA256`): the ConVar defaults
# `mp_fall_speed_fatal` "720" and `sv_gravity` "800". A fall lands at sqrt(2 * gravity * height), so a drop
# higher than this kills a player.
FATAL_FALL_SPEED: Final = 720.0
GRAVITY: Final = 800.0
FATAL_DROP: Final = FATAL_FALL_SPEED**2 / (2 * GRAVITY)
# The engine's fall damage (`CINSRules::FlPlayerFallDamage` at 0x239130 and `FallingDamageForSpeed` at 0x239090 of
# the same library): the health lost on landing at speed v is `FULL_HEALTH * (v - SAFE) / (FATAL - SAFE)`, none at or
# below the safe speed. The ConVar defaults are `mp_fall_speed_safe` "560" and `mp_fall_speed_fatal` "720"
# (`mp_fall_damage_threshold` "0" drops no damage). A landing at the fatal speed costs a full health.
SAFE_FALL_SPEED: Final = 560.0
FALL_FULL_HEALTH: Final = 100.0
# The highest drop that costs no health: landing at the safe speed.
SAFE_DROP: Final = SAFE_FALL_SPEED**2 / (2 * GRAVITY)


def fall_damage(speed: Any) -> jax.Array:
    """The health a player loses landing at downward `speed` (units a second), by the engine's rule."""
    return jnp.maximum(speed - SAFE_FALL_SPEED, 0.0) * (FALL_FULL_HEALTH / (FATAL_FALL_SPEED - SAFE_FALL_SPEED))


def drop_damage(drop: Any) -> jax.Array:
    """The health a player loses falling `drop` units from rest and landing at once (the rule of `fall_step`
    without the time in the air): none for a drop of a stair step or less, else `fall_damage` at the speed of
    contact, `sqrt(2 * GRAVITY * drop)`."""
    height = jnp.maximum(drop, 0.0)
    return jnp.where(height > STEP_HEIGHT, fall_damage(jnp.sqrt(2.0 * GRAVITY * height)), 0.0)


def fall_step(z: Any, speed: Any, floor: Any, dt: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One tick of a hull's fall: its feet at height `z`, falling at `speed` (downward, units a second, 0 on the
    ground), with the ground `floor` under the place the move ended (the mover's height). Returns the feet height,
    the downward speed after the tick and the speed it landed at this tick (0 if it did not land).

    A hull whose floor is at most a step below stands on it. A lower floor is a fall: gravity (`GRAVITY`) adds to
    the speed each tick, the hull drops by the distance that covers (exact for constant gravity), and it lands on
    the tick that distance reaches the floor. The landing speed is the speed at contact, `sqrt(speed**2 + 2 *
    GRAVITY * gap)`, so it does not depend on the length of the tick."""
    gap = z - floor
    falling = (speed > 0.0) | (gap > STEP_HEIGHT)
    after = speed + GRAVITY * dt
    drop = (speed + after) / 2.0 * dt
    lands = falling & (drop >= gap)
    height = jnp.where(falling & ~lands, z - drop, floor)
    new_speed = jnp.where(falling & ~lands, after, 0.0)
    contact = jnp.sqrt(speed * speed + 2.0 * GRAVITY * jnp.maximum(gap, 0.0))
    return height, new_speed, jnp.where(lands, contact, 0.0)


# Length of one stride (units) when a hull is walked along a nav link to test it: half a cell, so no wall
# thinner than a cell is stepped over.
STRIDE: Final = CELL / 2


def link_passable(
    grid: tuple[Any, ...],
    start: Any,
    end: Any,
    height: Any,
    strides: int,
    *,
    reach: float = CELL,
    moves: Any = None,
) -> jax.Array:
    """Whether a standing hull walked from `start` toward `end` (feet, 3) on the field `grid` gets there in
    `strides` moves of `STRIDE`: it fits at `start` and after every move (it is never let out of solid
    space), climbs at most a stair step, survives every drop (`FATAL_DROP`), and ends within `reach` of `end` along the
    ground and at most a stair step from the floor a hull placed at `end` stands on. With `moves` (a traced count
    of at most `strides`), only that many of the moves are made and the rest leave the hull where it is, so a walk
    compiled for a longer length gives the result of a walk of `moves`."""

    def one(here: jax.Array, index: Any) -> tuple[jax.Array, jax.Array]:
        offset = end[:2] - here[:2]
        distance = jnp.linalg.norm(offset)
        move = offset * jnp.minimum(1.0, STRIDE / jnp.maximum(distance, 1e-6))
        target = here.at[:2].add(move)
        moved = hull_move(grid, here, target, height)
        # The mover lets a hull out of solid space; a link must not lead through it that way.
        fits, _ = _fits(grid, moved[2], moved[:2], height, 0.0)
        good = fits & (here[2] - moved[2] < FATAL_DROP)
        if moves is None:
            return moved, good
        made = index < moves
        return jnp.where(made, moved, here), good | ~made

    there, fitted = jax.lax.scan(one, start, None if moves is None else jnp.arange(strides), length=strides)
    starts, _ = _fits(grid, start[2], start[:2], height, STEP_HEIGHT)
    # On stairs the hull stands on the highest step under its footprint, above the area's own height: the
    # walk ends at the height a hull placed at `end` stands on.
    _, settled = _fits(grid, end[2], end[:2], height, STEP_HEIGHT)
    level = jnp.where(jnp.isfinite(settled), settled, end[2])
    close = jnp.linalg.norm((there - end)[:2]) <= reach
    result: jax.Array = close & (jnp.abs(there[2] - level) <= STEP_HEIGHT) & jnp.all(fitted) & starts
    return result


def hull_sight(grid: tuple[Any, ...], eye: Any, other: Any) -> jax.Array:
    """Whether the straight line from `eye` to `other` (points, 3) stays in open space of the field `grid`
    (floors, free heights and origin, as `hull_move` takes them): at each sample point, in the nearest cell,
    the height is between a floor and the roof over it. A cell with no floor at all is not read as a wall:
    nothing is known there. Without a wall in the field every line is clear."""
    result: jax.Array = hull_sights(grid, eye, other[None])[0]
    return result


def hull_sights(grid: tuple[Any, ...], eye: Any, ends: Any) -> jax.Array:
    """`hull_sight` from `eye` to each of `ends` (points, (k, 3)) that share one ground position and differ in
    height only. The lines then cross the same cells, so the cells are read once for all of them."""
    floors, free, origin = grid[:3]
    nx, ny = _extent(floors)
    # No line inside the field is longer than its diagonal, so that many samples put one in every cell it
    # crosses, as the field has no finer detail: a thin wall of the field is never stepped over.
    samples = math.ceil(math.hypot(nx, ny)) + 1
    t = (jnp.arange(samples, dtype=jnp.float32) + 1.0) / (samples + 1.0)
    points = eye[:2] + (ends[0, :2] - eye[:2]) * t[:, None]
    cell = jnp.round((points - origin[:2]) / CELL).astype(jnp.int32)
    inside = (cell[:, 0] >= 0) & (cell[:, 0] < nx) & (cell[:, 1] >= 0) & (cell[:, 1] < ny)
    i, j = jnp.clip(cell[:, 0], 0, nx - 1), jnp.clip(cell[:, 1], 0, ny - 1)
    at = (i, j) if len(grid) == 3 else (grid[3], i, j)
    f, room = _heights(floors, free, at, origin)
    z = (eye[2] + (ends[:, 2:3] - eye[2]) * t[None, :])[..., None]
    open_here = jnp.any((f <= z) & (z <= f + room), axis=-1)
    known = jnp.any(f > -jnp.inf, axis=-1)
    clear: jax.Array = jnp.all(open_here | ~known | ~inside, axis=-1)
    return clear


def _boxes_solid(grid: tuple[Any, ...], points: Any) -> jax.Array:
    """Whether the box of the sight field `grid` (as `sightfield.lines_clear` takes it, for one map) at each of `points`
    (..., 3) is solid."""
    from mapgen.sim.sightfield import _WORD, RISE  # noqa: PLC0415

    solid, origin = grid
    nx, ny, words = solid.shape
    at = jnp.round((points[..., :2] - origin[:2]) / origin[3]).astype(jnp.int32)
    level = jnp.floor((points[..., 2] - origin[2]) / RISE).astype(jnp.int32)
    place = jnp.concatenate([at, level[..., None]], axis=-1)
    top = jnp.asarray([nx, ny, words * _WORD]) - 1
    inside = jnp.all((place >= 0) & (place <= top), axis=-1)
    i, j, level = jnp.moveaxis(jnp.clip(place, 0, top), -1, 0)
    hit = (solid[i, j, level // _WORD] >> (level % _WORD).astype(jnp.uint32)) & 1
    result: jax.Array = (hit == 1) & inside
    return result


def blast_lines(grid: tuple[Any, ...], view: Any, start: Any, ends: Any, reach: float) -> jax.Array:
    """Whether the line from a blast at `start` to each of `ends` (points, (k, 3)) meets no wall. A line longer than
    `reach` counts as closed.

    A wall is a place that both `hull_sight` and the sight field `view` (`sightfield.lines_clear`) read as solid. The
    hull field alone holds the player clip, which stops no blast, and has no air over a steep roof. The sight field
    alone takes the ground under a flat line for a wall. A blast lies on the floor, and a cell of the field holds one
    height for `CELL` units of ground. So the line starts above the floor of its own cell, and a floor blocks it only
    when it rises more than half a cell above it: a slope is no cover, and all real cover is higher."""
    from mapgen.sim.sightfield import RISE  # noqa: PLC0415

    floors, free, origin = grid[:3]
    nx, ny = _extent(floors)
    samples = math.ceil(reach / CELL) + 1

    def cells(points: jax.Array) -> tuple[Any, Any, Any]:
        cell = jnp.round((points - origin[:2]) / CELL).astype(jnp.int32)
        inside = (cell[..., 0] >= 0) & (cell[..., 0] < nx) & (cell[..., 1] >= 0) & (cell[..., 1] < ny)
        i, j = jnp.clip(cell[..., 0], 0, nx - 1), jnp.clip(cell[..., 1], 0, ny - 1)
        return (*_heights(floors, free, (i, j) if len(grid) == 3 else (grid[3], i, j), origin), inside)

    own, _, inside = cells(start[None, :2])
    ground = jnp.max(jnp.where(inside[:, None] & (own <= start[2] + STEP_HEIGHT), own, -jnp.inf))
    start = start.at[2].set(jnp.maximum(start[2], ground + 1.0))
    line = ends - start
    length = jnp.linalg.norm(line, axis=-1)
    share = (jnp.arange(samples, dtype=jnp.float32) + 1.0) / (samples + 1.0)
    points = start + line[:, None] * share[None, :, None]
    f, room, inside = cells(points[..., :2])
    z = points[..., 2:]
    open_here = jnp.any((f - CELL / 2 <= z) & (z <= f + room), axis=-1)
    solid = ~open_here & jnp.any(jnp.isfinite(f), axis=-1) & inside
    # A box of the sight field can stand up to half its height out of a flat floor: read it from one box up.
    solid &= _boxes_solid(view, points.at[..., 2].max(start[2] + RISE))
    return (length <= reach) & ~jnp.any(solid, axis=1)


def players_on_line(start: Any, ends: Any, feet: Any, heights: Any, solid: Any) -> jax.Array:
    """Whether the line from `start` to each of `ends` (points, (k, 3)) meets the hull of another player than the
    k-th: players at `feet` ((k, 3)) of `heights` (k), those that count marked in `solid` (k)."""
    half = jnp.asarray([HULL_HALF_WIDTH, HULL_HALF_WIDTH, 0.0])
    low, high = feet - half, feet + half + heights[:, None] * jnp.asarray([0.0, 0.0, 1.0])
    line = ends - start
    line = jnp.where(jnp.abs(line) < 1e-6, 1e-6, line)[:, None]  # k x 1 x 3
    one, two = (low - start) / line, (high - start) / line  # k x k x 3
    enter = jnp.max(jnp.minimum(one, two), axis=-1)
    leave = jnp.min(jnp.maximum(one, two), axis=-1)
    meets = (jnp.maximum(enter, 0.0) <= jnp.minimum(leave, 1.0)) & solid[None] & ~jnp.eye(len(feet), dtype=jnp.bool_)
    result: jax.Array = jnp.any(meets, axis=1)
    return result


class Walls(NamedTuple):
    """The walls on a line, nearest first, in `max_walls` slots. `material` is each wall's code, `entry` the
    distance from the shooter to where the line goes in (inf in an empty slot) and `thickness` the distance from
    there to where it comes out (0 in an empty slot). `held` is the number of filled slots. A round stops at
    the distance `stop_at`: the first wall of unknown material, or the wall after the last slot (inf: neither)."""

    material: jax.Array
    entry: jax.Array
    thickness: jax.Array
    held: jax.Array
    stop_at: jax.Array


@functools.partial(jax.jit, static_argnames=("max_walls",))
def walls_on_line(
    grid: tuple[Any, ...], materials: Any, shooter: Any, target: Any, max_walls: int = MAX_WALLS
) -> Walls:
    """The `Walls` that the straight line from `shooter` to `target` (points, 3) crosses in the field `grid` (as
    `hull_sight` takes it). `materials` is `HullField.materials` (map first for a grid of several maps), or None:
    every wall is then unknown.

    Solid is what `hull_sight` reads as solid, but every cell the line crosses is read over the exact length of
    the line in it, not at sample points. So the field's cells set the accuracy: a wall is at least one cell
    (`CELL`) thick. A wall that two materials make has the code at its entry, and is unknown when any part of it
    is. A line that ends inside a solid has that wall end at the target."""
    floors, free, origin = grid[:3]
    nx, ny = _extent(floors)
    delta = target - shooter
    length = jnp.linalg.norm(delta)

    def crossings(axis: int, cells: int) -> jax.Array:
        lines = origin[axis] + (jnp.arange(cells + 1, dtype=jnp.float32) - 0.5) * CELL
        step = jnp.where(jnp.abs(delta[axis]) < 1e-6, 1e-6, delta[axis])
        return jnp.clip((lines - shooter[axis]) / step, 0.0, 1.0)

    # The line cut at every cell border: parts of it (as shares of its length), each in one cell.
    cuts = jnp.sort(jnp.concatenate([jnp.zeros(1), crossings(0, nx), crossings(1, ny), jnp.ones(1)]))
    first, last = cuts[:-1], cuts[1:]
    middle = shooter[:2] + delta[:2] * ((first + last) / 2)[:, None]
    cell = jnp.round((middle - origin[:2]) / CELL).astype(jnp.int32)
    inside = (cell[:, 0] >= 0) & (cell[:, 0] < nx) & (cell[:, 1] >= 0) & (cell[:, 1] < ny)
    i, j = jnp.clip(cell[:, 0], 0, nx - 1), jnp.clip(cell[:, 1], 0, ny - 1)
    at = (i, j) if len(grid) == 3 else (grid[3], i, j)
    f, room = _heights(floors, free, at, origin)
    codes = jnp.zeros(f.shape, jnp.uint8) if materials is None else materials[at]
    has = f > -jnp.inf
    # The solid spans of a cell, lowest first: under each floor, and above the last one (of unknown material).
    edge = jnp.full((len(first), 1), jnp.inf)
    low = jnp.concatenate([-edge, jnp.where(has, f + room, jnp.inf)], axis=1)
    high = jnp.concatenate([jnp.where(has, f, jnp.inf), edge], axis=1)
    codes = jnp.concatenate([jnp.where(has, codes, UNKNOWN_MATERIAL), jnp.zeros((len(first), 1), jnp.uint8)], axis=1)
    za, zb = shooter[2] + delta[2] * first[:, None], shooter[2] + delta[2] * last[:, None]
    rise = jnp.where(jnp.abs(delta[2]) < 1e-3, 1e-3, delta[2])
    one, two = (low - shooter[2]) / rise, (high - shooter[2]) / rise
    enter = jnp.clip(jnp.minimum(one, two), first[:, None], last[:, None])
    leave = jnp.clip(jnp.maximum(one, two), first[:, None], last[:, None])
    # A cell with no floor at all is not read as a wall, as in `hull_sight`.
    solid = (low < jnp.maximum(za, zb)) & (high > jnp.minimum(za, zb)) & (jnp.any(has, axis=1) & inside)[:, None]
    solid &= (leave - enter) * length > _GRAZE

    def along(values: jax.Array) -> jax.Array:
        """`values` of the spans in the order the line meets them: a falling line meets the highest first."""
        return jnp.where(delta[2] < 0, values[:, ::-1], values).ravel()

    enter, leave, solid, codes = along(enter), along(leave), along(solid), along(codes)
    reached = jax.lax.cummax(jnp.where(solid, leave, -1.0))
    before = jnp.concatenate([-jnp.ones(1), reached[:-1]])
    start = solid & ((enter - before) * length > _JOIN)
    number = jnp.cumsum(start) - 1
    # Slot `max_walls` takes every wall past the slots, and the one after it every part that is not solid.
    slot = jnp.where(solid, jnp.minimum(number, max_walls), max_walls + 1)
    slots = max_walls + 2
    entry = jnp.full(slots, jnp.inf).at[slot].min(enter * length)
    exit_ = jnp.zeros(slots).at[slot].max(leave * length)
    code = jnp.zeros(slots, jnp.uint8).at[slot].max(jnp.where(start, codes, UNKNOWN_MATERIAL))
    unknown = jnp.zeros(slots, jnp.bool_).at[slot].max(solid & (codes == UNKNOWN_MATERIAL))
    used = jnp.arange(max_walls)
    count = jnp.minimum(jnp.sum(start), max_walls)
    filled = used < count
    stop_at = jnp.minimum(jnp.min(jnp.where(unknown[:max_walls], entry[:max_walls], jnp.inf)), entry[max_walls])
    return Walls(
        jnp.where(unknown[:max_walls], UNKNOWN_MATERIAL, code[:max_walls]),
        jnp.where(filled, entry[:max_walls], jnp.inf),
        jnp.where(filled, exit_[:max_walls] - entry[:max_walls], 0.0),
        count,
        stop_at,
    )


# Bot against bot. The engine (`server_srv.so`, sha256 `HULL_SOURCE_SHA256`) makes a player solid to another's
# movement by contents: `CINSPlayer::PlayerSolidMask` (0x2829d0) puts the player contents (0x2000000) and the
# mover's own team bit (0x800 for team 2, 0x1000 for team 3) in the mask of a move. The trace asks the player it
# hits through `CINSPlayer::ShouldCollide` (0x282890): for the player collision groups (5 and 8) a hit player
# blocks only when the mask holds the other team's bit, so enemies block each other and teammates pass through
# each other, and a hit player whose `m_iPlayerFlags` has bit 0x80 set (in his spawn zone,
# `CINSPlayer::InSpawnZone` at 0x283960) blocks no one. `CINSRules::ShouldCollide` (0x22ea80) passes player
# against player on to the base rules, which collide. A hit player's box stops the move as a wall does.
# Not modelled: the spawn-zone exemption (a caller with spawn zones clears `solid` for those bots), and a rare
# special link between two players (a handle at +0x1d30 of a player held by a global object) that also
# turns the collision off.


def hull_penetration(a: Any, b: Any, height_a: Any, height_b: Any) -> jax.Array:
    """How deep the hull at `a` (feet, (..., 3)) reaches into the hull at `b`: the smaller of the two ground
    overlaps of the boxes, or 0 when they do not overlap (boxes that only touch, or one above the other)."""
    depth = 2 * HULL_HALF_WIDTH - jnp.abs(a[..., :2] - b[..., :2])
    vertical = (a[..., 2] < b[..., 2] + height_b) & (b[..., 2] < a[..., 2] + height_a)
    result: jax.Array = jnp.where(vertical & jnp.all(depth > 0.0, axis=-1), jnp.min(depth, axis=-1), 0.0)
    return result


def head_floor(at: Any, start_z: Any, others: Any, other_heights: Any, enemy: Any) -> jax.Array:
    """The height a falling hull at `at` (feet, (..., 3)) lands on when it ends the step over an `enemy` hull at
    `others` (same shape; `other_heights` and `enemy` drop the last axis): the top of his box, when the boxes
    overlap on the ground and the top is no higher than the height `start_z` the faller started the step at.
    `-inf` when there is no such enemy. A hull that started above an enemy's head lands on it, never in it."""
    near = jnp.all(jnp.abs(at[..., :2] - others[..., :2]) < 2 * HULL_HALF_WIDTH, axis=-1)
    top = others[..., 2] + other_heights
    result: jax.Array = jnp.where(enemy & near & (top <= start_z + 1e-3), top, -jnp.inf)
    return result


def _clear_of(
    tries: Any, start: Any, height: Any, others: Any, other_heights: Any, *, enemy: Any, swept: Any = None
) -> jax.Array:
    """Whether each of `tries` (batch x tries x 3) for bots that stand at `start` (batch x 3) keeps clear of the
    `enemy` bots among `others` (batch x bots x 3): it reaches no deeper into any of them than the start does, so
    a bot that overlaps an enemy (a spawn on top of him) may walk out but never further in. Nor may it pass
    through him: its offset from his centre along the line between the two (in x and y) keeps its sign. With
    `swept` (batch x tries), the box of a try is that tall from its feet, so it covers the height range a fall
    sweeps through."""
    reach = height[:, None, None] if swept is None else swept[:, :, None]
    deep = hull_penetration(tries[:, :, None], others[:, None], reach, other_heights[:, None])
    now = hull_penetration(start[:, None], others, height[:, None], other_heights)
    line = start[:, None, :2] - others[..., :2]
    along = jnp.sum((tries[:, :, None, :2] - others[:, None, ..., :2]) * line[:, None], axis=-1)
    same_side = (now[:, None] <= 0.0) | (along > 0.0) | jnp.all(line == 0.0, axis=-1)[:, None]
    ok = ((deep <= now[:, None]) & same_side) | ~enemy[:, None]
    result: jax.Array = jnp.all(ok, axis=-1)
    return result


def players_move(
    starts: Any,
    ends: Any,
    heights: Any,
    teams: Any,
    solid: Any,
    *,
    world: Callable[[jax.Array, jax.Array], jax.Array],
) -> jax.Array:
    """Where the bots of a batch of episodes (batch x bots x 3) end a step when they block their enemies, as the
    engine's players do. Bot i moves from `starts` toward `ends` with a hull of `heights` (batch x bots);
    `teams` (batch x bots) are their teams, and a bot that is not `solid` (dead, not spawned) neither blocks nor
    is blocked. `world(starts, ends)` moves every bot against the map and returns where it ends (the hull mover).

    The engine moves one player after another, each against the others where they stand then; so does this:
    bot i is tested against the bots before it at their new places and the bots after it at their starts. A move
    into an enemy is cut first, as a wall cuts it: the whole move, else the slide along x, then along y, then a
    part of the move, else none. The world then moves the cut move, and a bot whose world move would still end in
    an enemy (a wall turned its slide into him) stays where it was. So bots that start apart never overlap.
    The cost is two box tests per pair of bots and try: O(bots squared) per episode, vectorised over the batch."""
    places, _floors = _players_pass(starts, ends, heights, teams, solid, world=world, fall=None)
    return places


def players_fall(
    starts: Any,
    ends: Any,
    heights: Any,
    teams: Any,
    solid: Any,
    *,
    world: Callable[[jax.Array, jax.Array], jax.Array],
    air_height: Callable[[int, jax.Array, jax.Array], jax.Array],
    falls: Any,
) -> tuple[jax.Array, jax.Array]:
    """`players_move` for bots that can fall: the places (batch x bots x 3, the world's) and the floor each bot
    falls against this step (batch x bots). The caller applies the fall to that floor with the function behind
    `air_height`, so the height it gives a bot is the height this pass tested it at.

    `air_height(i, z, floor)` is the feet height bot i ends the step at when it starts at `z` (batch x 1) over
    `floor` (batch x tries); `falls` (batch x bots) marks the bots that can be in the air (the others end at
    the world's height, their floor). A falling bot's floor is the floor under its place: under the world's
    move, or under its start when an enemy holds it there. If it ends over an enemy whose head it started
    above, it lands on his head (`head_floor`): the floor is the higher of the two. It is tested over the whole
    height it sweeps, from its end height up to its start height plus its own height. So an enemy far below
    does not hold it, one at its height does, and one it falls onto is landed on, never entered. The bots after
    it are tested against it at its end height, whether it moved or was held."""
    return _players_pass(starts, ends, heights, teams, solid, world=world, fall=(air_height, falls))


def _players_pass(
    starts: Any,
    ends: Any,
    heights: Any,
    teams: Any,
    solid: Any,
    *,
    world: Callable[[jax.Array, jax.Array], jax.Array],
    fall: tuple[Callable[[int, jax.Array, jax.Array], jax.Array], Any] | None,
) -> tuple[jax.Array, jax.Array]:
    """The two passes of `players_move` (cut, then kept), with the fall of `players_fall` in the second."""
    bots = starts.shape[1]
    enemy = (teams[:, :, None] != teams[:, None, :]) & solid[:, :, None] & solid[:, None, :]

    def sequential(
        targets: Any, tries_of: Callable[[int, Any], Any], start_floor: Any = None
    ) -> tuple[jax.Array, jax.Array]:
        placed: jax.Array = starts
        floors: jax.Array = starts[..., 2]
        shown: jax.Array = starts  # where the others are tested: a falling bot at its end height
        for i in range(bots):
            tries = tries_of(i, targets)
            seen, reach, floor = tries, None, tries[..., 2]
            if fall is not None and start_floor is not None:
                air_height, falls = fall
                z0 = starts[:, i, None, 2]
                # The last try is the start: a held bot falls to the floor under it, not to its start height.
                under = tries[..., 2].at[:, -1].set(start_floor[:, i])
                head = jnp.max(
                    head_floor(tries[:, :, None], z0[..., None], shown[:, None], heights[:, None], enemy[:, i, None]),
                    axis=-1,
                )
                floor = jnp.where(falls[:, i, None], jnp.maximum(under, head), tries[..., 2])
                end = jnp.where(falls[:, i, None], air_height(i, z0, floor), tries[..., 2])
                seen = tries.at[..., 2].set(end)
                # The box spans the height swept from the end up to the start, less a thousandth so that a box
                # that only touches the top of the sweep (a bot standing on the head it left) is not hit.
                reach = heights[:, i, None] + jnp.maximum(z0 - end - 1e-3, 0.0)
            ok = _clear_of(seen, starts[:, i], heights[:, i], shown, heights, enemy=enemy[:, i], swept=reach)
            pick = jnp.argmax(ok.at[:, -1].set(True), axis=-1)  # the last try, the start, is always allowed
            placed = placed.at[:, i].set(jnp.take_along_axis(tries, pick[:, None, None], axis=1)[:, 0])
            shown = shown.at[:, i].set(jnp.take_along_axis(seen, pick[:, None, None], axis=1)[:, 0])
            floors = floors.at[:, i].set(jnp.take_along_axis(floor, pick[:, None], axis=1)[:, 0])
        return placed, floors

    def cut(i: int, targets: Any) -> jax.Array:
        start, end = starts[:, i], targets[:, i]
        delta = end - start
        slide_x = jnp.concatenate([end[:, :1], start[:, 1:2], end[:, 2:]], axis=-1)
        slide_y = jnp.concatenate([start[:, :1], end[:, 1:2], end[:, 2:]], axis=-1)
        parts = [start + part * delta for part in _PARTS]
        return jnp.stack([end, slide_x, slide_y, *parts, start], axis=1)

    def kept(i: int, targets: Any) -> jax.Array:
        return jnp.stack([targets[:, i], starts[:, i]], axis=1)

    moved = world(starts, sequential(ends, cut)[0])
    if fall is None:
        return sequential(moved, kept)
    # The floor under each bot's start, for a bot an enemy holds there in the air.
    return sequential(moved, kept, world(starts, starts)[..., 2])
