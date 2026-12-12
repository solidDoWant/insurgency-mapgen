"""Low cover for the level-0 exam maps: a short wall in a corner of every area of a stock-map region.

The wall is `COVER_HEIGHT` units high: above a crouched eye (44 units) and below a standing one (64), so a bot
crouched behind it is out of a standing eye's sight and a standing bot is not. It is added to the triangles the
hull field is built from, so the hull moves, the routes and the sight lines all see it. It lies in the corner
away from the area's links, not across them, so the links of the nav mesh stay open.

The cover is a feature of the simulator's exam maps only; nothing here reads or writes a game file.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Final

import numpy as np

from mapgen.sim.hullfield import MeshTriangles

if TYPE_CHECKING:
    import numpy.typing as npt

    from mapgen.sim.regions import Region

COVER_HEIGHT: Final = 58.0
COVER_HALF_LENGTH: Final = 20.0
COVER_HALF_THICKNESS: Final = 4.0
# How far the wall's middle lies from the area's centre on each axis, in the corner away from the links: more than
# the hull's half width plus the wall's half thickness, so a link along an axis through the centre stays clear.
COVER_OFFSET: Final = 40.0
_SIDES: Final = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))


def cover_boxes(region: Region) -> npt.NDArray[np.float64]:
    """One wall (min x, min y, min z, max x, max y, max z) per area of `region`, axis-aligned, in the corner of the
    area that points away from most of its links (the first corner when it has none)."""
    boxes = []
    for area, links in enumerate(region.neighbors):
        centre = np.asarray(region.centers[area], np.float64)
        away = np.zeros(2)
        for other in links:
            toward = np.asarray(region.centers[other], np.float64)[:2] - centre[:2]
            away -= toward / max(float(np.linalg.norm(toward)), 1e-9)
        corner = np.where(away >= 0.0, 1.0, -1.0)
        along_x = abs(away[0]) >= abs(away[1])
        half = np.array(
            [COVER_HALF_LENGTH, COVER_HALF_THICKNESS] if along_x else [COVER_HALF_THICKNESS, COVER_HALF_LENGTH]
        )
        middle = centre[:2] + corner * COVER_OFFSET
        boxes.append([*(middle - half), centre[2], *(middle + half), centre[2] + COVER_HEIGHT])
    return np.asarray(boxes, np.float64).reshape(-1, 6)


def with_cover(triangles: MeshTriangles, boxes: npt.NDArray[np.float64]) -> MeshTriangles:
    """`triangles` with the closed boxes added, each as twelve triangles."""
    added = []
    for x0, y0, z0, x1, y1, z1 in boxes:
        corners = np.array(list(itertools.product((x0, x1), (y0, y1), (z0, z1))), np.float64)
        for a, b, c, d in _SIDES:
            added += [corners[[a, b, c]], corners[[a, c, d]]]
    tri = np.concatenate([triangles.tri, np.asarray(added, np.float64).reshape(-1, 3, 3)])
    sheet = np.concatenate([triangles.sheet, np.zeros(len(tri) - len(triangles.sheet), np.bool_)])
    return MeshTriangles(tri, tri.min(axis=1), tri.max(axis=1), sheet)
