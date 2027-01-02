"""Ladders, and standable surfaces a player can jump onto that the nav does not cover.

Ladders come from the BSP: the ladder entities (brush ladder classes) and the
brushes with ladder contents. They are matched to the nav file's ladders by
position. Surfaces come from the collision mesh
(``mapgen.geometry.collision``): the flat, upward-facing faces of brushes (and
of static props that have a physics model), grouped into coplanar patches with
trimesh. A patch that fills less than ``MIN_BOX_FILL`` of its bounding box (an L shape, a ring, a long slanted
strip) is cut into axis-aligned rectangles that lie wholly on its faces, and each rectangle at least the hull width in
both directions is a top of its own; any other patch is one top, its box. A top is listed when all of these hold:

- it is at most ``MAX_JUMP_HEIGHT`` above a nav area whose box lies within
  ``ADJACENT_MARGIN`` units of it in x and y (the area it is reached from);
- it is at least the player hull wide in both directions and the patch's area is at
  least the hull's footprint;
- the hull's height is free above most of those points, tested with vertical rays;
- no nav area already covers its centre at about its height;
- its centre lies inside the nav's footprint (plus ``PLAY_MARGIN``) and not more than ``OUTSIDE_DEPTH`` below the
  lowest nav area;
- most of the standing points on its faces (at most `SAMPLE_SPACING` apart) are not covered by the hull touching a
  lethal kill or teleport volume
  (``hurt_boxes``), and most of the points one hull height above it are not outside the BSP's playable world
  (``outside``: a leaf with no cluster or a solid leaf);
- no player clip stands over it, or between it and the nav area (the mesh must hold the player clip faces, as
  `load_collision_mesh(..., player_clip=True)` gives). Out-of-bounds volumes are not in the BSP's brushes as such;
  the footprint and hurt-volume rules above drop them.

Heights use the mean corner height of a nav area. The output holds numbers and
ids only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import NavLadder, NavMesh

Vec3 = tuple[float, float, float]

LADDER_CLASSES = ("func_ladder", "func_simpleladder")
# The class of a ladder read from a brush with ladder contents rather than from a ladder entity.
BRUSH_LADDER_CLASS = "ladder_brush"

# Highest ledge a standing or crouch jump clears, measured in the engine
# (docs/design/game-mechanics.md).
MAX_JUMP_HEIGHT = 48.0
# The player hull is 32 x 32 units and 72 high standing: the Source SDK's
# VEC_HULL_MIN/MAX, which the nav's own eye height of 64 agrees with.
HULL_WIDTH = 32.0
HULL_HEIGHT = 72.0
# Nav areas stay about a hull half-width off walls, so a ledge beside a wall
# can be this far from the area that reaches it.
ADJACENT_MARGIN = 24.0
# A surface closer than this to the floor of an adjacent area is not a ledge.
MIN_HEIGHT = 1.0
# The engine's step height: a nav area this close to a surface in height
# already covers it.
STEP_HEIGHT = 18.0
# A ladder's brush matches a nav ladder whose end lies this close to its bounds.
LADDER_MARGIN = 32.0
# Standing points on a top are at most this far apart, and a top has at most MAX_SAMPLES of them.
SAMPLE_SPACING = 256.0
MAX_SAMPLES = 400
# A surface keeps at most this many nav areas as entries (the lowest rises first).
MAX_ENTRIES = 4
# Height above a surface at which the hop to it is tested for player-clip walls: above any ledge a jump clears.
HOP_HEIGHT = 54.0
# A surface whose centre is further than this outside the xy box of the nav areas, or lower than OUTSIDE_DEPTH
# under the lowest nav area, is out of bounds.
PLAY_MARGIN = 256.0
OUTSIDE_DEPTH = 48.0
# A patch whose faces fill less than this share of its bounding box is cut into rectangles; else its top is the box.
# A turned top must keep its box: a square fills at least half of it at any angle, a 2:1 rectangle at 45 degrees 44%.
# A higher limit drops more tops whose cut leaves no rectangle of the hull's width; a lower one keeps more boxes that
# have no floor under their centre.
MIN_BOX_FILL = 0.35
# Such a patch is cut on a grid of this spacing, and of the lines through its own vertices.
CUT_STEP = 4.0
# A part of a grid cell that no face covers, but that is thinner than this, is rounding noise and not a gap.
_GAP = 0.05
# A face counts as flat and upward when its normal's z is at least this.
_FLAT_NORMAL_Z = 0.999


def describe_ladder(index: int, ent_class: str, mins: Sequence[float], maxs: Sequence[float]) -> dict[str, Any]:
    """One brush ladder: its box, top, bottom and length."""
    cx, cy = (mins[0] + maxs[0]) / 2, (mins[1] + maxs[1]) / 2
    return {
        "id": index,
        "classname": ent_class,
        "bounds": {"mins": [round(c, 3) for c in mins], "maxs": [round(c, 3) for c in maxs]},
        "top": [round(cx, 3), round(cy, 3), round(maxs[2], 3)],
        "bottom": [round(cx, 3), round(cy, 3), round(mins[2], 3)],
        "length": round(maxs[2] - mins[2], 3),
    }


def _near(point: Vec3, mins: Sequence[float], maxs: Sequence[float]) -> bool:
    return all(mins[i] - LADDER_MARGIN <= point[i] <= maxs[i] + LADDER_MARGIN for i in range(3))


def match_nav_ladders(ladders: list[dict[str, Any]], nav: NavMesh) -> None:
    """Add `nav_ladders` (ids of nav ladders whose top or bottom is at the brush) and `joined_by_nav`."""
    navs: Sequence[NavLadder] = nav.ladders
    for ladder in ladders:
        b = ladder["bounds"]
        found = sorted(
            n.id for n in navs if _near(n.top, b["mins"], b["maxs"]) or _near(n.bottom, b["mins"], b["maxs"])
        )
        ladder["nav_ladders"] = found
        ladder["joined_by_nav"] = bool(found)


# Coplanarity constants matching `trimesh.tol` and `trimesh.graph.facets` (`tol.merge=1e-8`, `facet_threshold=5000`).
_MERGE_SCALE = 1e8
_FACET_MIN_ANGLE_RAD = math.radians(0.01)
_FACET_SIN2_LIMIT = 1.0 / (4.0 * 5000.0)


def _merge_upward_faces(
    vertices: NDArray[np.float64], up_faces: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Merge vertices referenced by `up_faces` at 1e-8 precision (preserving first-occurrence order), drop degenerate
    and duplicate faces, and return `(verts, faces, areas, unit_normals)`."""
    ref_idx = np.unique(up_faces)
    ref_verts = vertices[ref_idx]
    quant = np.ascontiguousarray(np.round(ref_verts * _MERGE_SCALE).astype(np.int64))
    row_view = quant.view(np.dtype((np.void, quant.dtype.itemsize * 3))).ravel()
    _, first_occ, inv_sorted = np.unique(row_view, return_index=True, return_inverse=True)
    order_u = np.argsort(first_occ)
    rank = np.empty_like(order_u)
    rank[order_u] = np.arange(len(order_u))
    verts = np.asarray(ref_verts[first_occ[order_u]], dtype=np.float64)
    vmap = np.empty(len(vertices), dtype=np.int64)
    vmap[ref_idx] = rank[inv_sorted]
    faces = vmap[up_faces]

    distinct_v = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[distinct_v]
    if len(faces) == 0:
        empty = np.zeros((0, 3), dtype=np.float64)
        return verts, faces, np.zeros(0, dtype=np.float64), empty
    sorted_f = np.ascontiguousarray(np.sort(faces, axis=1))
    f_view = sorted_f.view(np.dtype((np.void, sorted_f.dtype.itemsize * 3))).ravel()
    _, f_first = np.unique(f_view, return_index=True)
    if len(f_first) < len(faces):
        faces = faces[np.sort(f_first)]

    ftri = verts[faces]
    fnorm = np.cross(ftri[:, 1] - ftri[:, 0], ftri[:, 2] - ftri[:, 0])
    flen = np.linalg.norm(fnorm, axis=1)
    valid = flen > 0
    if not valid.all():
        faces, fnorm, flen = faces[valid], fnorm[valid], flen[valid]
    if len(faces) == 0:
        return verts, faces, np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    return verts, faces, 0.5 * flen, fnorm / flen[:, None]


def _coplanar_groups(
    faces: NDArray[np.int64], n_verts: int, unit_normals: NDArray[np.float64]
) -> tuple[list[NDArray[np.int64]], NDArray[np.int64]]:
    """Group edge-adjacent coplanar faces into connected components (matching `trimesh.graph.facets`)."""
    n_faces = len(faces)
    edges = np.concatenate([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]], axis=0)
    edge_faces = np.tile(np.arange(n_faces, dtype=np.int64), 3)
    keys = np.minimum(edges[:, 0], edges[:, 1]) * n_verts + np.maximum(edges[:, 0], edges[:, 1])
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    if len(sk) < 2:
        return [], np.arange(n_faces, dtype=np.int64)
    diff = np.empty(len(sk) + 1, dtype=np.bool_)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = sk[1:] != sk[:-1]
    boundaries = np.flatnonzero(diff)
    pair_starts = boundaries[:-1][np.diff(boundaries) == 2]
    if not len(pair_starts):
        return [], np.arange(n_faces, dtype=np.int64)
    a_idx = edge_faces[order[pair_starts]]
    b_idx = edge_faces[order[pair_starts + 1]]
    non_self = a_idx != b_idx
    a_idx, b_idx = a_idx[non_self], b_idx[non_self]
    if not len(a_idx):
        return [], np.arange(n_faces, dtype=np.int64)
    dots = np.clip(np.einsum("ij,ij->i", unit_normals[a_idx], unit_normals[b_idx]), -1.0, 1.0)
    angles = np.arccos(dots)
    sin_a = np.sin(angles)
    parallel = (angles <= _FACET_MIN_ANGLE_RAD) | (sin_a * sin_a < _FACET_SIN2_LIMIT)
    f0, f1 = a_idx[parallel], b_idx[parallel]
    if not len(f0):
        return [], np.arange(n_faces, dtype=np.int64)
    graph = coo_array(
        (np.ones(2 * len(f0), dtype=np.int8), (np.concatenate([f0, f1]), np.concatenate([f1, f0]))),
        shape=(n_faces, n_faces),
    )
    n_comp, labels = connected_components(graph, directed=False)
    comp_counts = np.bincount(labels, minlength=n_comp)
    if not (comp_counts >= 2).any():
        return [], np.arange(n_faces, dtype=np.int64)
    lbl_order = np.argsort(labels, kind="mergesort")
    cuts = np.flatnonzero(np.diff(labels[lbl_order])) + 1
    grouped = [g for g in np.split(lbl_order, cuts) if len(g) >= 2]
    singletons = np.flatnonzero(comp_counts[labels] == 1)
    return grouped, singletons


def _patches(mesh: CollisionMesh) -> list[tuple[NDArray[np.float64], float, NDArray[np.float64]]]:
    """Each flat upward patch of the mesh as its vertices, its area and its triangles (an array of shape (n, 3, 3))."""
    if len(mesh.faces) == 0:
        return []
    tri = mesh.vertices[mesh.faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    up = (lengths > 0) & (normals[:, 2] >= _FLAT_NORMAL_Z * np.where(lengths > 0, lengths, 1.0))
    if not up.any():
        return []
    verts, faces, areas, unit_normals = _merge_upward_faces(mesh.vertices, mesh.faces[up])
    if len(faces) == 0:
        return []
    grouped, singletons = _coplanar_groups(faces, len(verts), unit_normals)
    out = [(verts[np.unique(faces[g])], float(areas[g].sum()), verts[faces[g]]) for g in grouped]
    if len(singletons):
        sf = faces[singletons]
        sa = areas[singletons]
        sf_sorted = np.sort(sf, axis=1)
        distinct = (sf_sorted[:, 0] != sf_sorted[:, 1]) & (sf_sorted[:, 1] != sf_sorted[:, 2])
        out.extend(
            (verts[sf_sorted[i]], float(sa[i]), verts[sf[i : i + 1]])
            if distinct[i]
            else (verts[np.unique(sf[i])], float(sa[i]), verts[sf[i : i + 1]])
            for i in range(len(singletons))
        )
    return out


Candidate = tuple[float, float, float, float, float, tuple[tuple[int, float], ...]]


def _on_triangles(xy: NDArray[np.float64], triangles: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Which of the points (n, 2) lie inside or on one of the triangles (m, 3, 3), seen from above."""
    a, b, c = (triangles[None, :, i, :2] for i in range(3))
    p = xy[:, None, :]

    def side(u: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
        return (v[..., 0] - u[..., 0]) * (p[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (p[..., 0] - u[..., 0])

    d1, d2, d3 = side(a, b), side(b, c), side(c, a)
    eps = 1e-9
    inside = ((d1 >= -eps) & (d2 >= -eps) & (d3 >= -eps)) | ((d1 <= eps) & (d2 <= eps) & (d3 <= eps))
    return np.asarray(inside.any(axis=1))


def _clip(polygon: list[tuple[float, float]], a: float, b: float, c: float) -> list[tuple[float, float]]:
    """The part of a convex polygon where a*x + b*y + c >= 0."""
    values = [a * x + b * y + c for x, y in polygon]
    out: list[tuple[float, float]] = []
    for i, (p, v) in enumerate(zip(polygon, values, strict=True)):
        q, w = polygon[(i + 1) % len(polygon)], values[(i + 1) % len(polygon)]
        if v >= 0:
            out.append(p)
        if (v < 0 < w) or (w < 0 < v):
            t = v / (v - w)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def _is_gap(polygon: list[tuple[float, float]]) -> bool:
    """Whether a convex polygon is wider than rounding noise."""
    if len(polygon) < 3:
        return False
    pairs = list(zip(polygon, polygon[1:] + polygon[:1], strict=True))
    twice_area = abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in pairs))
    return twice_area > _GAP * sum(math.dist(p, q) for p, q in pairs)


def _covered(cell: list[tuple[float, float]], edges: NDArray[np.float64]) -> bool:
    """Whether triangles cover the convex polygon `cell`. `edges` (m, 3, 3) holds for each triangle its three edges
    as the (a, b, c) of the half plane a*x + b*y + c >= 0 that it lies in."""
    left = [cell]
    for triangle in edges.tolist():
        remaining: list[list[tuple[float, float]]] = []
        for piece in left:
            rest = piece
            for a, b, c in triangle:
                beyond = _clip(rest, -a, -b, -c)
                if _is_gap(beyond):
                    remaining.append(beyond)
                rest = _clip(rest, a, b, c)
                if not rest:
                    break
        left = remaining
        if not left:
            return True
    return False


def _rim(flat: NDArray[np.float64]) -> NDArray[np.float64]:
    """The sides (k, 2, 2) of counter-clockwise triangles (m, 3, 2) that no triangle shares from the other side. The
    outline of their union lies on these sides."""
    sides = np.stack([flat, np.roll(flat, -1, axis=1)], axis=2).reshape(-1, 4)
    shared = {tuple(s) for s in sides.tolist()}
    alone = [s for s in sides.tolist() if (s[2], s[3], s[0], s[1]) not in shared]
    return np.asarray(alone, np.float64).reshape(-1, 2, 2)


def _crossed(flat: NDArray[np.float64], xs: NDArray[np.float64], ys: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Which cells of the grid have a side of the `_rim` of the triangles through their inside."""
    crossed = np.zeros((len(ys) - 1, len(xs) - 1), dtype=np.bool_)
    for p, q in _rim(flat):
        low, high = np.minimum(p, q) + _GAP / 2, np.maximum(p, q) - _GAP / 2
        i0, i1 = max(int(np.searchsorted(xs, low[0], side="right")) - 1, 0), int(np.searchsorted(xs, high[0]))
        j0, j1 = max(int(np.searchsorted(ys, low[1], side="right")) - 1, 0), int(np.searchsorted(ys, high[1]))
        dx, dy = q - p
        if dx == 0 or dy == 0:
            # A side along an axis runs through a cell only when it is off the grid's lines.
            if dx == 0:
                i0, i1 = int(np.searchsorted(xs, p[0] - _GAP)) - 1, int(np.searchsorted(xs, p[0] + _GAP, side="right"))
                if i1 - i0 == 1 and i0 >= 0:
                    crossed[j0:j1, i0:i1] = True
            else:
                j0, j1 = int(np.searchsorted(ys, p[1] - _GAP)) - 1, int(np.searchsorted(ys, p[1] + _GAP, side="right"))
                if j1 - j0 == 1 and j0 >= 0:
                    crossed[j0:j1, i0:i1] = True
            continue
        # The line runs through a cell when the cell has corners on both of its sides.
        off = (dx * (ys[j0 : j1 + 1, None] - p[1]) - dy * (xs[None, i0 : i1 + 1] - p[0])) / math.hypot(dx, dy)
        corners = np.stack([off[:-1, :-1], off[1:, :-1], off[:-1, 1:], off[1:, 1:]])
        crossed[j0:j1, i0:i1] |= (corners.min(axis=0) < -_GAP / 2) & (corners.max(axis=0) > _GAP / 2)
    return crossed


def _full_cells(flat: NDArray[np.float64], xs: NDArray[np.float64], ys: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Which cells of the grid with the lines `xs` and `ys` lie wholly on the counter-clockwise triangles `flat`
    (m, 3, 2), as an array indexed by row (y) and column (x)."""
    along = np.roll(flat, -1, axis=1) - flat
    length = np.linalg.norm(along, axis=2)
    a, b = -along[..., 1] / length, along[..., 0] / length
    edges = np.stack([a, b, -(a * flat[..., 0] + b * flat[..., 1])], axis=2)
    low, high = flat.min(axis=1), flat.max(axis=1)
    mx, my = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    middle = np.zeros((len(my), len(mx)), dtype=np.bool_)
    first_x, end_x = np.searchsorted(mx, low[:, 0] - _GAP), np.searchsorted(mx, high[:, 0] + _GAP, side="right")
    first_y, end_y = np.searchsorted(my, low[:, 1] - _GAP), np.searchsorted(my, high[:, 1] + _GAP, side="right")
    for k in np.flatnonzero((end_x > first_x) & (end_y > first_y)):
        x, y = mx[first_x[k] : end_x[k]], my[first_y[k] : end_y[k]]
        e = edges[k]
        middle[first_y[k] : end_y[k], first_x[k] : end_x[k]] |= (
            e[:, 0, None, None] * x[None, None, :] + e[:, 1, None, None] * y[None, :, None] + e[:, 2, None, None]
            >= -_GAP / 2
        ).all(axis=0)
    # A cell whose middle is on a face is full unless the outline of the faces runs through it. Where a side of the
    # rim does, the cell is checked face by face: faces that lie on each other or meet along part of a side have rim
    # sides inside their union.
    crossed = _crossed(flat, xs, ys)
    full = middle & ~crossed
    for j, i in zip(*np.nonzero(middle & crossed), strict=True):
        x0, x1, y0, y1 = float(xs[i]), float(xs[i + 1]), float(ys[j]), float(ys[j + 1])
        near = (low[:, 0] < x1) & (high[:, 0] > x0) & (low[:, 1] < y1) & (high[:, 1] > y0)
        full[j, i] = _covered([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], edges[near])
    return full


def _largest(
    full: NDArray[np.bool_], xs: NDArray[np.float64], ys: NDArray[np.float64]
) -> tuple[int, int, int, int] | None:
    """The largest rectangle of full cells at least the hull width in both directions, as (first row, end row, first
    column, end column); the first in row then column order breaks ties. None when there is none."""
    n = full.shape[1]
    columns = np.arange(n)
    height = np.zeros(n, dtype=np.intp)
    left, right = np.zeros(n, dtype=np.intp), np.full(n, n, dtype=np.intp)
    best, found = 0.0, None
    for j, row in enumerate(full):
        height = np.where(row, height + 1, 0)
        left = np.where(row, np.maximum(left, np.maximum.accumulate(np.where(row, 0, columns + 1))), 0)
        ends = np.minimum.accumulate(np.where(row, n, columns)[::-1])[::-1]
        right = np.where(row, np.minimum(right, ends), n)
        wide, deep = xs[right] - xs[left], ys[j + 1] - ys[j + 1 - height]
        area = np.where(row & (wide >= HULL_WIDTH - _GAP) & (deep >= HULL_WIDTH - _GAP), wide * deep, 0.0)
        k = int(area.argmax())
        if area[k] > best:
            best, found = float(area[k]), (j + 1 - int(height[k]), j + 1, int(left[k]), int(right[k]))
    return found


def _lines(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """The values in order, without one that is within `_GAP` of the one before it."""
    ordered = np.unique(values)
    return ordered[np.concatenate([[True], np.diff(ordered) > _GAP])]


def _cut(triangles: NDArray[np.float64]) -> list[tuple[float, float, float, float]]:
    """The rectangles (x0, y0, x1, y1), each at least the hull width in both directions, that a patch of the triangles
    (m, 3, 3) is cut into: the largest one that lies wholly on the faces, then the largest in the rest, and so on."""
    # Hundredths of a unit, so that the same map gives the same cut on every machine.
    flat = np.round(triangles[:, :, :2], 2)
    u, v = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    turn = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    flat = np.where((turn < 0)[:, None, None], flat[:, ::-1], flat)[np.abs(turn) > _GAP]
    if len(flat) == 0:
        return []
    xs, ys = (
        _lines(np.concatenate([own, np.arange(math.ceil(own[0] / CUT_STEP), own[-1] / CUT_STEP) * CUT_STEP]))
        for own in (_lines(flat[..., 0].ravel()), _lines(flat[..., 1].ravel()))
    )
    found: list[tuple[float, float, float, float]] = []
    parts = [(0, 0, _full_cells(flat, xs, ys))]
    while parts:
        row, column, cells = parts.pop()
        labels, _ = ndimage.label(cells)
        boxes = cast("list[tuple[slice, slice]]", ndimage.find_objects(labels))
        for k, (rows, cols) in enumerate(boxes, start=1):
            j0, i0 = row + rows.start, column + cols.start
            part = labels[rows, cols] == k
            px, py = xs[i0 : i0 + part.shape[1] + 1], ys[j0 : j0 + part.shape[0] + 1]
            if px[-1] - px[0] < HULL_WIDTH - _GAP or py[-1] - py[0] < HULL_WIDTH - _GAP:
                continue
            best = _largest(part, px, py)
            if best is None:
                continue
            a, b, c, d = best
            found.append((float(px[c]), float(py[a]), float(px[d]), float(py[b])))
            part[a:b, c:d] = False
            parts.append((j0, i0, part))
    return sorted(found)


def _rectangle(x0: float, y0: float, x1: float, y1: float, z: float) -> NDArray[np.float64]:
    """A rectangle at height z as two triangles."""
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return np.array([(a, b, c), (a, c, d)])


def _tops(
    triangles: NDArray[np.float64], patch_area: float, box: tuple[float, float, float, float], z: float
) -> list[tuple[float, float, float, float, NDArray[np.float64]]]:
    """The tops (x0, y0, x1, y1, faces) of a patch whose bounding box is `box`: the patch itself when it fills
    enough of the box, else the rectangles it is cut into."""
    x0, y0, x1, y1 = box
    if patch_area >= MIN_BOX_FILL * (x1 - x0) * (y1 - y0):
        return [(*box, triangles)]
    return [(*part, _rectangle(*part, z)) for part in _cut(triangles)]


def _reached(
    areas: tuple[NDArray[np.float64], ...], rise: NDArray[np.float64], box: tuple[float, float, float, float]
) -> NDArray[np.bool_]:
    """Which nav areas, with the boxes `areas` (the x0, x1, y0, y1 of each) and `rise` under a top, a jump reaches
    the top with the box `box` from."""
    ax0, ax1, ay0, ay1 = areas
    x0, y0, x1, y1 = box
    gap_x = np.maximum(0.0, np.maximum(ax0 - x1, x0 - ax1))
    gap_y = np.maximum(0.0, np.maximum(ay0 - y1, y0 - ay1))
    near = (gap_x <= ADJACENT_MARGIN) & (gap_y <= ADJACENT_MARGIN)
    return np.asarray(near & (rise >= MIN_HEIGHT) & (rise <= MAX_JUMP_HEIGHT))


def _standing_points(
    x0: float, y0: float, x1: float, y1: float, z: float, *, triangles: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Standing points on a top's faces, for every rule that samples the top.

    A grid over the top's box, a hull half-width in from its edges and at most SAMPLE_SPACING apart, keeps the
    points that lie on a face: a patch that is not a rectangle (an L shape) has no floor over its notch. A grid
    that would pass MAX_SAMPLES points gets wider cells. When no grid point lands on a face (a thin or diagonal
    patch), the centroids of the faces stand in, at most MAX_SAMPLES of them."""
    inset = HULL_WIDTH / 2
    x_lo, x_hi, y_lo, y_hi = x0 + inset, x1 - inset, y0 + inset, y1 - inset
    nx = max(2, math.ceil((x_hi - x_lo) / SAMPLE_SPACING) + 1)
    ny = max(2, math.ceil((y_hi - y_lo) / SAMPLE_SPACING) + 1)
    if nx * ny > MAX_SAMPLES:
        scale = math.sqrt(MAX_SAMPLES / (nx * ny))
        nx, ny = max(2, int(nx * scale)), max(2, int(ny * scale))
    gx, gy = np.meshgrid(np.linspace(x_lo, x_hi, nx), np.linspace(y_lo, y_hi, ny))
    points = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)
    on_faces = _on_triangles(points[:, :2], triangles)
    if on_faces.any():
        return points[on_faces]
    centroids = triangles.mean(axis=1)
    if len(centroids) > MAX_SAMPLES:
        centroids = centroids[np.linspace(0, len(centroids) - 1, MAX_SAMPLES).astype(int)]
    return np.column_stack([centroids[:, :2], np.full(len(centroids), z)])


def _hurt_share(points: NDArray[np.float64], boxes: Sequence[tuple[Vec3, Vec3]]) -> float:
    """The share of standing points whose hull (footprint and height) touches one of the boxes."""
    hit = np.zeros(len(points), dtype=np.bool_)
    half = HULL_WIDTH / 2
    for lo, hi in boxes:
        hit |= (
            (points[:, 0] + half >= lo[0])
            & (points[:, 0] - half <= hi[0])
            & (points[:, 1] + half >= lo[1])
            & (points[:, 1] - half <= hi[1])
            & (points[:, 2] + HULL_HEIGHT >= lo[2])
            & (points[:, 2] <= hi[2])
        )
    return float(hit.mean())


def _hop_segments(
    candidates: Sequence[Candidate],
    ids: NDArray[np.int_],
    boxes: tuple[NDArray[np.float64], ...],
) -> list[tuple[Vec3, Vec3]]:
    """For each entry of each candidate, the head-height segment from the nearest point of its nav area to the
    nearest point of its top."""
    ax0, ax1, ay0, ay1 = boxes
    by_id = {int(i): k for k, i in enumerate(ids)}
    hops: list[tuple[Vec3, Vec3]] = []
    for x0, y0, x1, y1, z, entries in candidates:
        for area_id, _ in entries:
            k = by_id[area_id]
            px = min(max((ax0[k] + ax1[k]) / 2, x0), x1)
            py = min(max((ay0[k] + ay1[k]) / 2, y0), y1)
            qx, qy = min(max(px, ax0[k]), ax1[k]), min(max(py, ay0[k]), ay1[k])
            hops.append(((qx, qy, z + HOP_HEIGHT), (px, py, z + HOP_HEIGHT)))
    return hops


def _listed(
    candidates: Sequence[Candidate], headroom: NDArray[np.bool_], hop_clear: NDArray[np.bool_]
) -> list[dict[str, Any]]:
    """The surfaces with headroom and at least one entry whose hop is clear (`hop_clear` holds one flag per entry
    of every candidate, in order)."""
    flags = iter(hop_clear)
    found = []
    for (x0, y0, x1, y1, z, entries), free in zip(candidates, headroom, strict=True):
        usable = [(area, rise) for area, rise in entries if next(flags)]
        if not free or not usable:
            continue
        found.append(
            {
                "position": [round((x0 + x1) / 2, 3), round((y0 + y1) / 2, 3), round(z, 3)],
                "size": [round(x1 - x0, 3), round(y1 - y0, 3)],
                "height": round(usable[0][1], 3),
                "nav_area": usable[0][0],
                "entries": [{"nav_area": area, "height": round(rise, 3)} for area, rise in usable],
            }
        )
    return found


def reachable_surfaces(
    mesh: CollisionMesh,
    nav: NavMesh,
    hurt_boxes: Sequence[tuple[Vec3, Vec3]] = (),
    outside: Callable[[NDArray[np.float64]], NDArray[np.bool_]] | None = None,
) -> list[dict[str, Any]]:
    """Standable tops the nav leaves out that a jump from an adjacent nav area reaches. Each has `entries`: the
    nav areas it is reached from (at most ``MAX_ENTRIES``); `nav_area` and `height` are those of the first.

    `hurt_boxes` are the (low, high) corners of the kill and teleport volumes; a top where most standing points
    have a hull touching one is left out. `outside` says for an array of points which lie outside the playable
    world (``mapgen.geometry.collision.OutsideWorld``); a top whose standing points, one hull height up, are mostly
    outside is left out."""
    areas = nav.areas
    if not areas:
        return []
    ax0 = np.array([min(a.north_west[0], a.south_east[0]) for a in areas])
    ax1 = np.array([max(a.north_west[0], a.south_east[0]) for a in areas])
    ay0 = np.array([min(a.north_west[1], a.south_east[1]) for a in areas])
    ay1 = np.array([max(a.north_west[1], a.south_east[1]) for a in areas])
    az = np.array([sum(c[2] for c in a.corners) / 4 for a in areas])
    ids = np.array([a.id for a in areas])
    # The playable space: the nav's footprint with a margin, and no deeper than OUTSIDE_DEPTH under its lowest area.
    play_x0, play_x1 = float(ax0.min()) - PLAY_MARGIN, float(ax1.max()) + PLAY_MARGIN
    play_y0, play_y1 = float(ay0.min()) - PLAY_MARGIN, float(ay1.max()) + PLAY_MARGIN
    play_floor = float(az.min()) - OUTSIDE_DEPTH

    candidates: list[Candidate] = []
    top_samples: list[NDArray[np.float64]] = []
    for pts, patch_area, triangles in _patches(mesh):
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        if x1 - x0 < HULL_WIDTH or y1 - y0 < HULL_WIDTH:
            continue
        z = float(pts[:, 2].mean())
        if patch_area < HULL_WIDTH * HULL_WIDTH:
            continue
        # No rectangle of a patch is reached when its whole box is not, so such a patch needs no cut.
        whole = (x0, y0, x1, y1)
        if z < play_floor or not _reached((ax0, ax1, ay0, ay1), z - az, whole).any():
            continue
        for x0, y0, x1, y1, faces in _tops(triangles, patch_area, whole, z):
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if not (play_x0 <= cx <= play_x1 and play_y0 <= cy <= play_y1):
                continue
            rise = z - az
            reach = _reached((ax0, ax1, ay0, ay1), rise, (x0, y0, x1, y1))
            if not reach.any():
                continue
            covered = (ax0 <= cx) & (cx <= ax1) & (ay0 <= cy) & (cy <= ay1) & (np.abs(az - z) <= STEP_HEIGHT)
            if covered.any():
                continue
            samples = _standing_points(x0, y0, x1, y1, z, triangles=faces)
            if hurt_boxes and _hurt_share(samples, hurt_boxes) > 0.5:
                continue
            if outside is not None and outside(samples + np.array([0.0, 0.0, HULL_HEIGHT])).mean() > 0.5:
                continue
            # The lowest rise is the easiest jump; the lowest id breaks ties. Only the first MAX_ENTRIES areas count.
            order = np.lexsort((ids[reach], rise[reach]))[:MAX_ENTRIES]
            entries = tuple((int(ids[reach][i]), float(rise[reach][i])) for i in order)
            candidates.append((x0, y0, x1, y1, z, entries))
            top_samples.append(samples)
    if not candidates:
        return []

    # Player clip blocks the walk, so a top where most standing points are under a clip roof is not one a player
    # stands on.
    all_pts = np.concatenate(top_samples, axis=0)
    segments = np.stack([all_pts, all_pts + np.array([0.0, 0.0, HULL_HEIGHT])], axis=1)
    walkable = mesh.walkable_many(segments)
    clear = np.array(
        [chunk.mean() > 0.5 for chunk in np.split(walkable, np.cumsum([len(p) for p in top_samples])[:-1])]
    )
    # A clip wall between an area and the top stops that hop: test a segment at head height from the nearest
    # point of the area to the nearest point of the top.
    hop_clear = mesh.walkable_many(np.array(_hop_segments(candidates, ids, (ax0, ax1, ay0, ay1))))
    found = _listed(candidates, clear, hop_clear)
    return sorted(found, key=lambda s: (s["position"][2], s["position"][0], s["position"][1], s["nav_area"]))
