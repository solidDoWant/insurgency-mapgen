"""A simulator map cut to one region of a stock map, for the level-1 environment.

`region_sim_map` keeps the areas of a region (`mapgen.sim.regions.Region`) and what lies wholly inside
them: the edges with both ends in the region and those of them the hull cannot pass, the sight between
its areas, the climb areas and edges, and the doors with a crossing inside it. Sight is the source's ray
matrix when it has one, else its nav matrix, restricted to the region.

The cut map leaves out everything else of the source: every stage, so no objective, spawn zone or
attacking team (the spawns and goals of a game on it are nav areas of the region), the edges and doors
that cross the region's border, the BSP path (the cut map has no collision mesh of its own: sight is
the matrix) and the nav hash. Areas keep their ids and their order in the source. All else stays as the source
has it, in its class: the fog, the triggers that hurt and the keys of the map's text file.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Final

import numpy as np
import numpy.typing as npt

from mapgen.sim.map import SimDoor, SimEdge, SimMap, SimMapError
from mapgen.sim.regions import Region
from mapgen.sim.water import touching

# Units past the edge of its areas that a region keeps the water of.
WATER_MARGIN: Final = 64.0


def _sub_matrix(matrix: npt.NDArray[np.uint8], rows: npt.NDArray[np.intp]) -> npt.NDArray[np.uint8]:
    bits = np.unpackbits(matrix, axis=1)[:, : matrix.shape[0]]
    return np.packbits(bits[np.ix_(rows, rows)], axis=1)


def region_sim_map(source: SimMap, region: Region) -> SimMap:
    """The map of `source` cut to the areas of `region`. Raises `SimMapError` for an area the source lacks."""
    wanted = set(region.area_ids)
    known = {a.id for a in source.areas} | {a.id for a in source.climb_areas}
    missing = sorted(wanted - known)
    if missing:
        raise SimMapError(f"areas {missing} of region {region.name!r} are not in map {source.map_name!r}")
    rows = np.array([i for i, a in enumerate(source.areas) if a.id in wanted], dtype=np.intp)

    def inside(edge: SimEdge) -> bool:
        return edge.source in wanted and edge.target in wanted

    def cut_door(door: SimDoor) -> SimDoor | None:
        crossings = tuple(c for c in door.crossings if c[0] in wanted and c[1] in wanted)
        return replace(door, crossings=crossings) if crossings else None

    # A player steps a little past the edge of an area.
    corners = np.array([c[:2] for i in rows for c in source.areas[i].corners]).reshape(-1, 2)
    corners = np.concatenate([corners - WATER_MARGIN, corners + WATER_MARGIN])
    doors = tuple(d for d in map(cut_door, source.doors) if d is not None)
    # A copy of the source, so that what a map class holds beside these stays.
    return replace(
        source,
        map_name=region.name,
        attacking_team=None,
        areas=tuple(source.areas[i] for i in rows),
        edges=tuple(e for e in source.edges if inside(e)),
        visibility=_sub_matrix(source.visibility, rows),
        stages=(),
        bsp_path=None,
        nav_sha256=None,
        hull_field=None,
        region=None,
        ray_visibility=None if source.ray_visibility is None else _sub_matrix(source.ray_visibility, rows),
        doors=doors,
        climb_areas=tuple(a for a in source.climb_areas if a.id in wanted),
        climb_edges=tuple(e for e in source.climb_edges if inside(e)),
        blocked_links=frozenset(link for link in source.blocked_links if link[0] in wanted and link[1] in wanted),
        water=touching(source.water, corners.min(axis=0), corners.max(axis=0)),
    )
