import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.map import EYE_HEIGHT
from mapgen.sim.regions import Region
from mapgen.sim.walls import eye_levels, wall_slices


def _box(x0: float, y0: float, z0: float, x1: float, y1: float, *, z1: float) -> CollisionMesh:
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], np.float64)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [f for a, b, c, d in quads for f in ((a, b, c), (a, c, d))]
    return CollisionMesh(v, faces)


def _region(centers: list[list[float]]) -> Region:
    n = len(centers)
    bounds = np.array([[c[0] - 32, c[1] - 32, c[0] + 32, c[1] + 32] for c in centers], np.float32)
    return Region(
        "t", 0, tuple(range(n)), np.array(centers, np.float32), ((),) * n, np.eye(n, dtype=np.bool_), {}, bounds
    )


def test_a_wall_taller_than_the_eye_shows_in_the_slice() -> None:
    region = _region([[0, 0, 0], [100, 0, 0]])
    (slice_,) = wall_slices(_box(150, -50, -10, 170, 50, z1=EYE_HEIGHT + 50), region)
    assert slice_["z"] == EYE_HEIGHT
    xs = {x for seg in slice_["segments"] for x in (seg[0], seg[2])}
    assert (min(xs), max(xs)) == (150.0, 170.0)


def test_a_ledge_lower_than_the_eye_does_not_show_in_the_slice() -> None:
    region = _region([[0, 0, 0], [100, 0, 0]])
    (slice_,) = wall_slices(_box(150, -50, -10, 170, 50, z1=EYE_HEIGHT - 10), region)
    assert slice_["segments"] == []


def test_walls_far_from_the_areas_are_left_out() -> None:
    region = _region([[0, 0, 0]])
    (slice_,) = wall_slices(_box(5000, 0, -10, 5100, 50, z1=200), region)
    assert slice_["segments"] == []


def test_floors_far_apart_get_one_slice_each_and_close_ones_share() -> None:
    assert eye_levels(np.array([[0, 0, 0], [0, 0, 30], [0, 0, 200]])) == [EYE_HEIGHT, EYE_HEIGHT + 200]


def test_the_slice_is_the_same_bytes_twice() -> None:
    region = _region([[0, 0, 0], [100, 0, 0]])
    mesh = _box(150, -50, -10, 170, 50, z1=100)
    assert wall_slices(mesh, region) == wall_slices(mesh, region)
