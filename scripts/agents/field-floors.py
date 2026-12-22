#!/usr/bin/env python3
"""field-floors.py [--places N] MESH.simmesh.npz...: checks the floors of the hull field against the mesh itself.

It takes N grid points near nav areas of each exported map (the .simmap.json beside the mesh). On the vertical line
through each it counts the solids at every height exactly, from the faces of the mesh. It prints
- lost: walkable faces with open room for a crouched hull above them that are no floor of the field,
- false: floors of the field that lie inside a solid.
Run it on master and on a change of the field, and compare. A few remain on both: solids that overlap, and faces that
the export leaves out."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import hullfield

WALKABLE_NZ = 0.7
ROOM = 36.0
STEP = 2.0


def crossings(corners: np.ndarray, normals: np.ndarray, place: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The heights at which the vertical line through `place` crosses the triangles, and which triangles."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]

    def side(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        return (q[:, 0] - p[:, 0]) * (place[1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (place[0] - p[:, 0])

    sides = np.stack([side(a, b), side(b, c), side(c, a)], axis=1)
    at = np.flatnonzero(((sides > 0).all(axis=1) | (sides < 0).all(axis=1)) & (normals[:, 2] != 0))
    away = (place[0] - a[at, 0]) * normals[at, 0] + (place[1] - a[at, 1]) * normals[at, 1]
    return a[at, 2] - away / normals[at, 2], at


def check(path: Path, places: int) -> str:
    z = np.load(path)
    mesh = CollisionMesh(
        z["vertices"],
        z["faces"],
        z["prop_faces"],
        z["clip_faces"],
        z["sheet_faces"],
        no_floor_faces=z["no_floor_faces"],
    )
    areas = json.loads(path.with_name(path.name.replace(".simmesh.npz", ".simmap.json")).read_text())["areas"]
    corners = np.array([a["corners"] for a in areas], np.float64)
    low, high = corners.reshape(-1, 3).min(axis=0), corners.reshape(-1, 3).max(axis=0)
    span = (float(low[2]) - 256.0, float(high[2]) + 256.0)
    box = np.concatenate([low[:2] - hullfield.PAD, high[:2] + hullfield.PAD])
    hits = hullfield.field_hits(hullfield.mesh_triangles(mesh), box, span)
    field = hullfield.fields_from_hits([hits])[0]
    tri = np.asarray(mesh.vertices, np.float64)[np.asarray(mesh.faces)]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    slope = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
    least, most = tri[:, :, :2].min(axis=1), tri[:, :, :2].max(axis=1)
    rng = np.random.default_rng(4242)
    chosen = corners[rng.integers(len(corners), size=places)].mean(axis=1)[:, :2]
    cells = np.round((chosen + rng.uniform(-64.0, 64.0, (places, 2)) - field.origin[:2]) / hullfield.CELL).astype(int)
    cells = np.unique(np.clip(cells, 0, np.array(field.floors.shape[:2]) - 1), axis=0)
    real = kept = found = 0
    lost: list[list[float]] = []
    false: list[list[float]] = []
    for i, j in cells:
        # A hair off the grid point, so that the line runs down no edge.
        place = field.origin[:2].astype(np.float64) + hullfield.CELL * np.array([i, j]) + [0.0031, 0.0047]
        near = np.flatnonzero((least <= place).all(axis=1) & (most >= place).all(axis=1))
        heights, at = crossings(tri[near], normals[near], place)
        at = near[at]
        solid = ~mesh.sheet_faces[at]
        turn = np.sign(slope[at])

        def inside(height: float, heights=heights, solid=solid, turn=turn) -> bool:  # type: ignore[no-untyped-def]
            return bool(turn[solid & (heights > height)].sum() > 0)

        floors = field.floors[i, j][np.isfinite(field.floors[i, j])]
        up = np.where(mesh.sheet_faces[at], np.abs(slope[at]), slope[at]) >= WALKABLE_NZ
        up &= ~mesh.no_floor_faces[at] & (heights > span[0]) & (heights < span[1])
        for height in heights[up]:
            if inside(height + STEP) or ((heights > height + STEP) & (heights < height + ROOM)).any():
                continue
            real += 1
            if len(floors) == hullfield.LAYERS and height < floors.min():
                kept += 1  # the field keeps only the highest floors
            elif not (np.abs(floors - height) <= STEP).any():
                lost.append([*place.round(), round(float(height))])
        for height in floors:
            found += 1
            if inside(float(height) + STEP):
                false.append([*place.round(), round(float(height))])
    return (
        f"{path.name.split('_coop')[0]}: {len(cells)} places, {real} floors in the open, {len(lost)} lost, "
        f"{kept} under the highest {hullfield.LAYERS}; {found} floors in the field, {len(false)} inside a solid; "
        f"lost e.g. {lost[:3]}, false e.g. {false[:3]}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("meshes", nargs="+", type=Path)
    parser.add_argument("--places", type=int, default=6000)
    args = parser.parse_args()
    for path in args.meshes:
        print(check(path, args.places).replace("np.float64", ""), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
