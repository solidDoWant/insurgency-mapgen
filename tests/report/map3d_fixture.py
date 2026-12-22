"""A made-up exported map for the 3D viewer tests: four areas in a row with a wall between the second and third."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix, write_sim_map
from mapgen.sim.regions import MESH_SUFFIX, write_mesh
from tests.sim.support import stamp_export

NAME = "synthetic_map"
PROP_FACES = [False, False, False, True]  # the second half of the wall is a prop
PLATFORM_HEIGHT = 100.0
SEES = {0: [0, 1], 1: [0, 1], 2: [2, 3], 3: [2, 3]}


def _area(i: int) -> SimArea:
    x, h = i * 100.0, 45.0
    # The third area is a platform above the floor mesh, so the ladder up to it has a climb.
    z = PLATFORM_HEIGHT if i == 2 else 0.0
    return SimArea(i + 10, (x, 0.0, z), 0, ((x - h, -h, z), (x + h, -h, z), (x + h, h, z), (x - h, h, z)), None)


def synthetic_map() -> SimMap:
    areas = tuple(_area(i) for i in range(4))
    edges = tuple(
        SimEdge(areas[i].id, areas[j].id, 100.0, 1.0, kind)
        for i, j, kind in ((0, 1, "walk"), (1, 0, "walk"), (2, 3, "drop"), (3, 2, "jump"), (1, 2, "ladder"))
    )
    sees = {areas[i].id: [areas[j].id for j in SEES[i]] for i in SEES}
    visibility = visibility_matrix([a.id for a in areas], sees)
    return replace(SimMap(NAME, None, areas, edges, visibility, ()), ray_visibility=visibility)


def write_export(folder: Path, roof: bool = False) -> None:
    """The files `export_sources` writes for the synthetic map: a floor and a wall at x = 150.

    `roof` adds a ceiling at height 100 over the first two areas."""
    sim = synthetic_map()
    write_sim_map(sim, folder)
    vertices = np.array(
        [
            [-100, -100, 0],
            [400, -100, 0],
            [400, 100, 0],
            [-100, 100, 0],
            [150, -100, 0],
            [150, 100, 0],
            [150, 100, 200],
            [150, -100, 200],
        ],
        np.float64,
    )
    faces = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]
    flags = list(PROP_FACES)
    if roof:
        vertices = np.vstack([vertices, [[-100, -100, 100], [100, -100, 100], [100, 100, 100], [-100, 100, 100]]])
        faces += [[8, 9, 10], [8, 10, 11]]
        flags += [False, False]
    write_mesh(folder / f"{NAME}{MESH_SUFFIX}", CollisionMesh(vertices, np.array(faces, np.int64), flags))
    stamp_export(folder, NAME)
