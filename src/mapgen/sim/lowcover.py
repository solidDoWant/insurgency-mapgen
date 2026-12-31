"""Low cover for the level-0 exam maps: a short wall in a corner of an area of a stock-map region.

The wall is `COVER_HEIGHT` units high: above a crouched eye (44 units) and below a standing one (69), so a bot
crouched behind it is out of a standing eye's sight and a standing bot is not. It is added to the triangles the
hull field is built from, so the hull moves, the routes and the sight lines all see it, and to the mesh the
region's sight tables are cast through (`covered_sight`).

Each wall lies inside the rectangle of its own area, on the ground under it, and clear of every link of the
region: the hull, widened by its half width, does not touch the wall along any link. An area with no corner
that can hold the shortest wall without touching a link gets no wall (its row of `cover_boxes` is NaN).

The cover is a feature of the simulator's exam maps only; nothing here reads or writes a game file.
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import TYPE_CHECKING, Final

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.geometry.materials import UNKNOWN
from mapgen.sim.hullfield import HULL_HALF_WIDTH, UNKNOWN_MATERIAL, MeshTriangles
from mapgen.sim.regions import SIGHT_GRID, Region, RegionSource

if TYPE_CHECKING:
    import numpy.typing as npt


COVER_HEIGHT: Final = 58.0
# The wall's half length, longest first: a corner too tight for one length is tried with the next.
COVER_HALF_LENGTHS: Final = (20.0, 14.0, 8.0)
COVER_HALF_THICKNESS: Final = 4.0
# How far the wall's middle lies from the area's centre on each axis, when the area has room for it.
COVER_OFFSET: Final = 40.0
# The wall keeps this far from the edge of its area and this far beyond the hull's half width from a link.
EDGE_MARGIN: Final = 1.0
LINK_CLEARANCE: Final = HULL_HALF_WIDTH + 1.0
_SIDES: Final = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))


def _touches(
    lo: npt.NDArray[np.float64], hi: npt.NDArray[np.float64], a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> bool:
    """Whether the segment a-b meets the rectangle lo-hi (slab clipping)."""
    t0, t1 = 0.0, 1.0
    delta = b - a
    for k in range(2):
        if abs(delta[k]) < 1e-9:
            if a[k] < lo[k] or a[k] > hi[k]:
                return False
            continue
        u, v = (lo[k] - a[k]) / delta[k], (hi[k] - a[k]) / delta[k]
        t0, t1 = max(t0, min(u, v)), min(t1, max(u, v))
        if t0 > t1:
            return False
    return True


def _ground(region: Region, area: int, xy: npt.NDArray[np.float64]) -> float:
    """The height of the ground of `area` at `xy`: bilinear over its floor grid, else its centre height."""
    centre = float(region.centers[area][2])
    if region.floors is None or region.bounds is None:
        return centre
    x0, y0, x1, y1 = (float(v) for v in region.bounds[area])
    last = SIGHT_GRID - 1
    u = float(np.clip((xy[0] - x0) / max(x1 - x0, 1e-6), 0.0, 1.0)) * last
    v = float(np.clip((xy[1] - y0) / max(y1 - y0, 1e-6), 0.0, 1.0)) * last
    i, j = min(int(u), last - 1), min(int(v), last - 1)
    fu, fv = u - i, v - j
    g = np.asarray(region.floors[area], np.float64)
    return float(
        g[i, j] * (1 - fu) * (1 - fv)
        + g[i + 1, j] * fu * (1 - fv)
        + g[i, j + 1] * (1 - fu) * fv
        + g[i + 1, j + 1] * fu * fv
    )


def _wall(
    region: Region, area: int, segments: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]
) -> list[float] | None:
    """The wall of `area`: in the corner away from most of its links when it fits, else in another; None if none."""
    assert region.bounds is not None
    centre = np.asarray(region.centers[area], np.float64)
    lo, hi = np.asarray(region.bounds[area], np.float64)[:2], np.asarray(region.bounds[area], np.float64)[2:]
    away = np.zeros(2)
    for other in region.neighbors[area]:
        toward = np.asarray(region.centers[other], np.float64)[:2] - centre[:2]
        away -= toward / max(float(np.linalg.norm(toward)), 1e-9)
    preferred = np.where(away >= 0.0, 1.0, -1.0)
    corners = sorted(
        itertools.product((1.0, -1.0), repeat=2),
        key=lambda c: (float(np.sum(np.asarray(c) != preferred)), c),
    )
    first_x = abs(away[0]) >= abs(away[1])
    for length in COVER_HALF_LENGTHS:
        for corner in corners:
            for along_x in (first_x, not first_x):
                half = np.array([length, COVER_HALF_THICKNESS] if along_x else [COVER_HALF_THICKNESS, length])
                room_lo, room_hi = lo + half + EDGE_MARGIN, hi - half - EDGE_MARGIN
                if np.any(room_lo > room_hi):
                    continue
                middle = np.clip(centre[:2] + np.asarray(corner) * COVER_OFFSET, room_lo, room_hi)
                box_lo, box_hi = middle - half, middle + half
                if any(_touches(box_lo - LINK_CLEARANCE, box_hi + LINK_CLEARANCE, a, b) for a, b in segments):
                    continue
                points = [np.array(p) for p in itertools.product((box_lo[0], box_hi[0]), (box_lo[1], box_hi[1]))]
                heights = [_ground(region, area, p) for p in [*points, middle]]
                return [*box_lo, min(heights), *box_hi, max(heights) + COVER_HEIGHT]
    return None


def cover_boxes(region: Region) -> npt.NDArray[np.float64]:
    """One wall (min x, min y, min z, max x, max y, max z) per area of `region`, axis-aligned, inside the area's
    rectangle, standing on the ground (its foot at the lowest ground under it, its top `COVER_HEIGHT` above the
    highest) and clear of every link. An area with no room for a wall has a NaN row. A region without area
    rectangles (no collision mesh) has no walls."""
    count = len(region.centers)
    if region.bounds is None:
        return np.full((count, 6), np.nan)
    segments = [
        (np.asarray(region.centers[a], np.float64)[:2], np.asarray(region.centers[b], np.float64)[:2])
        for a, near in enumerate(region.neighbors)
        for b in near
    ]
    boxes = [_wall(region, area, segments) for area in range(count)]
    return np.asarray([box if box is not None else [np.nan] * 6 for box in boxes], np.float64).reshape(-1, 6)


def _box_corners_and_faces(boxes: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """The corners (8 per wall) and triangles (12 per wall) of the walls of `boxes`; NaN rows are skipped."""
    corners: list[npt.NDArray[np.float64]] = []
    faces: list[list[int]] = []
    for x0, y0, z0, x1, y1, z1 in boxes[np.isfinite(boxes).all(axis=1)]:
        base = 8 * len(corners)
        corners.append(np.array(list(itertools.product((x0, x1), (y0, y1), (z0, z1))), np.float64))
        for a, b, c, d in _SIDES:
            faces += [[base + a, base + b, base + c], [base + a, base + c, base + d]]
    if not corners:
        return np.empty((0, 3), np.float64), np.empty((0, 3), np.int64)
    return (
        np.concatenate(corners).reshape(-1, 3),
        np.asarray(faces, np.int64).reshape(-1, 3),
    )


def with_cover(triangles: MeshTriangles, boxes: npt.NDArray[np.float64]) -> MeshTriangles:
    """`triangles` with the closed boxes added, each as twelve triangles."""
    corners, faces = _box_corners_and_faces(boxes)

    def covered(part: MeshTriangles) -> MeshTriangles:
        tri = np.concatenate([part.tri, corners[faces]])
        sheet = np.concatenate([part.sheet, np.zeros(len(faces), np.bool_)])
        material = part.material
        if material is not None:
            material = np.concatenate([material, np.full(len(faces), UNKNOWN_MATERIAL, np.uint8)])
        width = part.width
        if width is not None:
            # A flat side of a box is as narrow as the box.
            solid = corners[faces].reshape(-1, 12 * 3, 3)[:, :, :2]
            width = np.concatenate([width, np.repeat((solid.max(axis=1) - solid.min(axis=1)).min(axis=1), 12)])
        lo, hi = tri.min(axis=1), tri.max(axis=1)
        # The indices do not know the added faces: without them they are found again.
        return replace(
            part,
            tri=tri,
            lo=lo,
            hi=hi,
            sheet=sheet,
            material=material,
            width=width,
            nz=None,
            non_wall_ids=None,
            non_wall_lo=None,
            non_wall_hi=None,
            sheet_ids=None,
        )

    both = covered(triangles)
    return both if triangles.sight is None else replace(both, sight=covered(triangles.sight))


def mesh_with_cover(mesh: CollisionMesh, boxes: npt.NDArray[np.float64]) -> CollisionMesh:
    """`mesh` with the walls of `boxes` added as solid, sight-blocking geometry."""
    corners, faces = _box_corners_and_faces(boxes)
    more = np.zeros(len(faces), np.bool_)
    return CollisionMesh(
        np.concatenate([mesh.vertices, corners]),
        np.concatenate([mesh.faces, faces + len(mesh.vertices)]),
        np.concatenate([mesh.prop_faces, more]),
        np.concatenate([mesh.clip_faces, more]),
        np.concatenate([mesh.sheet_faces, more]),
        no_floor_faces=np.concatenate([mesh.no_floor_faces, more]),
        glass_faces=np.concatenate([mesh.glass_faces, more]),
        grate_faces=np.concatenate([mesh.grate_faces, more]),
        pane_faces=np.concatenate([mesh.pane_faces, more]),
        face_materials=np.concatenate([mesh.face_materials, np.full(len(faces), UNKNOWN, np.uint8)]),
    )


def covered_sight(region: Region, source: RegionSource) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """The `visible` and `sight` tables of `region` cast through `source`'s mesh with the walls of `cover_boxes`
    added: the same rays as the tables the region carries, so only the walls differ."""
    assert source.mesh is not None
    covered = RegionSource(source.sim, mesh_with_cover(source.mesh, cover_boxes(region)))
    ids = region.area_ids
    visible = region.visible.copy()
    pairs = list(itertools.combinations(range(len(ids)), 2))
    for (i, j), seen in zip(pairs, covered.sees([(ids[i], ids[j]) for i, j in pairs]), strict=True):
        visible[i, j] = visible[j, i] = seen
    covered.grid_sees_many([(t, a) for t in ids for a in ids])
    sight = np.array([[covered.grid_sees(t, a) for a in ids] for t in ids], np.bool_)
    return visible, sight
