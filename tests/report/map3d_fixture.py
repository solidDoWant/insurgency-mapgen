"""A made-up exported map for the 3D viewer tests: four areas in a row with a wall between the second and third."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix, write_sim_map
from mapgen.sim.record import write_npz
from mapgen.sim.regions import MESH_SCHEMA, MESH_SUFFIX, MESH_VERSION

NAME = "synthetic_map"
SEES = {0: [0, 1], 1: [0, 1], 2: [2, 3], 3: [2, 3]}


def _area(i: int) -> SimArea:
    x, h = i * 100.0, 45.0
    return SimArea(
        i + 10, (x, 0.0, 0.0), 0, ((x - h, -h, 0.0), (x + h, -h, 0.0), (x + h, h, 0.0), (x - h, h, 0.0)), None
    )


def synthetic_map() -> SimMap:
    areas = tuple(_area(i) for i in range(4))
    edges = tuple(
        SimEdge(areas[i].id, areas[j].id, 100.0, 1.0, kind)
        for i, j, kind in ((0, 1, "walk"), (1, 0, "walk"), (2, 3, "drop"), (3, 2, "jump"), (1, 2, "ladder"))
    )
    sees = {areas[i].id: [areas[j].id for j in SEES[i]] for i in SEES}
    visibility = visibility_matrix([a.id for a in areas], sees)
    return replace(SimMap(NAME, None, areas, edges, visibility, ()), ray_visibility=visibility)


def write_export(folder: Path) -> None:
    """The files `export_sources` writes for the synthetic map: a floor and a wall at x = 150."""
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
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], np.int64)
    write_npz(
        folder / f"{NAME}{MESH_SUFFIX}",
        {"schema": np.array(MESH_SCHEMA), "version": np.array(MESH_VERSION), "vertices": vertices, "faces": faces},
    )
