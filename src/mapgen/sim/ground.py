"""Heights from the collision mesh instead of the nav.

The nav mesh keeps the walking links, but its heights can be stale: a nav built on another compile of the
map puts areas tens of units above the floor the game's players stand on. Players stand on the BSP's collision,
so each area's centre and corners are moved to the first mesh surface below them.

- A ray finds a floor when the first surface below its point is at most `SNAP_LIMIT` down. An area where fewer
  than `FLOOR_SHARE` of a grid of points find one is *floating*: it keeps its place in the map, but every edge
  into or out of it is dropped, so nobody walks there. One ray is not enough to say so: a player walks up a
  stair with open steps, and a ray between two steps finds nothing.
- Under a centre whose own ray finds nothing, only a floor within `HEADROOM` of the area's plane counts: a floor
  far below is another storey.
- A centre whose own ray finds nothing, or a surface more than a stair step under the floor of the grid, is over
  such a gap: it takes its height from the points that found the floor.
- A point within `SNAP_TOLERANCE` of its surface keeps its height, so maps whose nav already sits on the
  mesh come out unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

import numpy as np

from mapgen.model.navgraph import STEP_HEIGHT

if TYPE_CHECKING:
    from mapgen.geometry.collision import CollisionMesh
    from mapgen.sim.map import SimArea, SimMap

# Rays start this far above the nav height, so a surface a little above it still counts as the ground. A surface at
# most this far from the nav height, up or down, is near it.
HEADROOM: Final = 40.0
# The farthest an area is moved down to reach its surface (map units).
SNAP_LIMIT: Final = 128.0
# A point this close to its surface (map units) is left where the nav put it.
SNAP_TOLERANCE: Final = 4.0
# The points of an area's grid along each side, at the middles of equal cells, so none is on the border.
GRID_SIDE: Final = 5
# An area with a floor under less than this share of its grid is floating.
FLOOR_SHARE: Final = 1 / 3


@dataclass(frozen=True)
class GroundReport:
    """What `snap_to_ground` did: areas moved by more than the tolerance, and areas dropped as floating."""

    moved: tuple[int, ...]
    floating: tuple[int, ...]


def _ground_heights(mesh: CollisionMesh, points: np.ndarray) -> np.ndarray:
    """The first surface at or below `HEADROOM` above each point, in z, with NaN where there is none within
    `SNAP_LIMIT` below the point."""
    found = mesh.floor_below(np.asarray(points, np.float64).reshape(-1, 3) + np.array([0.0, 0.0, HEADROOM]))
    close = np.isfinite(found) & ((points[:, 2] - found) <= SNAP_LIMIT)
    return np.where(close, found, np.nan)


def _snapped(heights: np.ndarray, z: np.ndarray) -> np.ndarray:
    """`z` moved to `heights` wherever they differ by more than the tolerance (NaN heights keep `z`)."""
    far = np.abs(heights - z) > SNAP_TOLERANCE
    return np.where(far, heights, z)


def _grid_points(corners: np.ndarray) -> np.ndarray:
    """The grid of each area on the surface its corners span: (areas, points, 3) from (areas, 4, 3)."""
    steps = (np.arange(GRID_SIDE) + 0.5) / GRID_SIDE
    u, v = (axis.ravel() for axis in np.meshgrid(steps, steps))
    # Corner order: north-west, north-east, south-east, south-west.
    weights = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v])
    points: np.ndarray = np.einsum("cp,acd->apd", weights, corners)
    return points


def _floor_levels(offsets: np.ndarray, centre_found: np.ndarray) -> np.ndarray:
    """How far each area's floor is above its nav plane, from its grid's `offsets` (areas x points, NaN where a
    point found no floor); NaN for a floating area. `centre_found` tells which centres have a surface of their own.

    The points near the plane decide when they are enough to hold the area alone: the others then fell through a
    gap or past a ledge. Without them the nav's heights are stale, or the area hangs over a floor far below: only
    a centre with a surface under it is then moved down to the floor all points find."""
    levels = np.full(len(offsets), np.nan)
    needed = FLOOR_SHARE * GRID_SIDE**2
    found, near = np.isfinite(offsets), np.abs(offsets) <= HEADROOM
    for use, allowed in ((found, centre_found), (near, True)):
        enough = (use.sum(axis=1) >= needed) & allowed
        if enough.any():
            levels[enough] = np.nanmedian(np.where(use, offsets, np.nan)[enough], axis=1)
    return levels


def snap_to_ground(sim: SimMap, mesh: CollisionMesh) -> tuple[SimMap, GroundReport]:
    """The map with every area's centre, corners and hiding spots on `mesh`'s ground, and the report of what moved."""
    areas = sim.areas
    count = len(areas)
    points = np.array([[a.center, *a.corners] for a in areas], dtype=np.float64).reshape(count, 5, 3)
    grid = _grid_points(points[:, 1:])
    spots = np.array([p for a in areas for p in a.hiding_spots], dtype=np.float64).reshape(-1, 3)
    n_pts = count * 5
    n_grid = count * GRID_SIDE**2
    all_pts = np.concatenate([points.reshape(-1, 3), grid.reshape(-1, 3), spots], axis=0)
    all_ground = _ground_heights(mesh, all_pts)
    ground = all_ground[:n_pts].reshape(count, 5)
    offsets = all_ground[n_pts : n_pts + n_grid].reshape(count, GRID_SIDE**2) - grid[:, :, 2]
    spot_ground = all_ground[n_pts + n_grid :]
    levels = _floor_levels(offsets, np.isfinite(ground[:, 0]))
    floating = np.isnan(levels)
    floor = points[:, 0, 2] + levels
    # NaN (no surface under the centre) compares false, so it takes the grid's floor too.
    centre_ground = np.where(ground[:, 0] >= floor - STEP_HEIGHT, ground[:, 0], floor)
    moved: list[int] = []
    first_spot = 0
    new_areas: list[SimArea] = []
    for i, area in enumerate(areas):
        mine = slice(first_spot, first_spot := first_spot + len(area.hiding_spots))
        if floating[i]:
            new_areas.append(area)
            continue
        centre_z = float(_snapped(centre_ground[i : i + 1], np.array([area.center[2]]))[0])
        shift = centre_z - area.center[2]
        # A corner with no surface of its own moves with the centre.
        corner_z = np.array([c[2] for c in area.corners]) + shift
        own = ground[i, 1:]
        corner_z = np.where(np.isnan(own), corner_z, _snapped(own, np.array([c[2] for c in area.corners])))
        if shift != 0.0 or any(corner_z[k] != area.corners[k][2] for k in range(4)):
            moved.append(area.id)
        corners = tuple((c[0], c[1], float(z)) for c, z in zip(area.corners, corner_z, strict=True))
        # A hiding spot with no surface of its own moves with the centre too.
        spot_z = np.where(
            np.isnan(spot_ground[mine]), spots[mine, 2] + shift, _snapped(spot_ground[mine], spots[mine, 2])
        )
        hiding = tuple((x, y, float(z)) for (x, y, _), z in zip(area.hiding_spots, spot_z, strict=True))
        new_areas.append(
            replace(area, center=(area.center[0], area.center[1], centre_z), corners=corners, hiding_spots=hiding)
        )
    dropped = {a.id for a, gone in zip(areas, floating, strict=True) if gone}
    edges = tuple(e for e in sim.edges if e.source not in dropped and e.target not in dropped)
    report = GroundReport(tuple(sorted(moved)), tuple(sorted(dropped)))
    return replace(sim, areas=tuple(new_areas), edges=edges), report
