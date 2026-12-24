"""The floor comparison with recorded games (`mapgen.sim.floorcheck`) on a made-up displacement and brushes."""

from __future__ import annotations

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.geometry.displacement import Displacement
from mapgen.sim import floorcheck


def _box(low: tuple[float, float, float], high: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """The closed box from `low` to `high`, its faces wound outward."""
    corners = np.array([[(low, high)[(i >> axis) & 1][axis] for axis in range(3)] for i in range(8)], dtype=float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return corners, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def _mesh() -> CollisionMesh:
    # A floor at 0 with a kerb of 8 units and a wall on it, and a displacement that rises 1 in 4 along x.
    brushes = [
        _box((-200, -200, -16), (200, 200, 0)),
        _box((64, -200, 0), (200, 200, 8)),
        _box((-200, -200, 0), (-100, 200, 128)),
    ]
    grid = np.array([(x, y, (x - 1000) / 4) for y in (-64.0, 0.0, 64.0) for x in (1000.0, 1064.0, 1128.0)])
    slope = Displacement(0, grid[[0, 6, 8, 2]], grid, 3, 0.0)
    parts = [*brushes, (slope.vertices, slope.triangles())]
    offsets = np.cumsum([0, *(len(v) for v, _ in parts)])
    faces = np.concatenate([f + at for (_, f), at in zip(parts, offsets, strict=False)])
    sheets = np.arange(len(faces)) >= len(faces) - len(slope.triangles())
    return CollisionMesh(np.concatenate([v for v, _ in parts]), faces, sheet_faces=sheets)


def test_the_box_rests_on_the_highest_floor_under_it() -> None:
    feet = np.array(
        [
            (0.0, 0.0, 0.0),  # flat floor
            (56.0, 0.0, 8.0),  # beside the kerb: the box stands on it, the middle point does not
            (1040.0, 10.0, (40 + floorcheck.HALF) / 4),  # on the slope: the box stands on its uphill edge
            (1040.0, 10.0, 10.0),  # the game had them lower: ours is too high
            (-95.0, 0.0, 0.0),  # our wall reaches into the box
            (600.0, 0.0, 0.0),  # nothing under them
        ]
    )
    rest = floorcheck.Floors(_mesh()).rest(feet)
    diff = floorcheck.differences(feet, rest)

    assert np.allclose(diff[:4], [0.0, 0.0, 0.0, (40 + floorcheck.HALF) / 4 - 10.0], atol=1e-6)
    assert diff[4] == np.inf
    assert diff[5] == -np.inf
    names = [floorcheck.KINDS[k] for k in rest.kind[:5]]
    assert names == ["brush", "stairs/clip", "displacement", "displacement", "brush"]
    assert rest.flat.tolist() == [True, False, False, False, False, False]


def test_only_samples_that_stay_without_vertical_speed_count() -> None:
    rate, count = 4.0, 16
    vz = np.zeros(count)
    stance = np.zeros(count, dtype=np.int64)
    vz[9] = -200.0  # a fall
    stance[13] = 4  # a ladder

    mask = floorcheck.grounded(vz, stance, rate)

    assert np.flatnonzero(mask).tolist() == [4, 5, 6, 7, 11]
