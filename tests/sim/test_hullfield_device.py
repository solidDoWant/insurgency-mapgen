"""The vertical hits of the field build on the device equal those of a plain numpy reference of the same rule."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from hypothesis import example, given, settings
from hypothesis import strategies as st

from mapgen.sim import hullfield
from mapgen.sim.hullfield import _SAME, LAYERS, OPEN, STANCE_HEIGHTS


# The rule written once more with numpy, over every triangle x grid point pair, as the reference.
def _reference_hits(
    tri: npt.NDArray[np.float64],
    box: npt.NDArray[np.float64],
    cell: float,
    nx: int,
    ny: int,
    *,
    flat: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Every crossing of the vertical line through each grid point with a triangle: the point's flat index,
    the triangle and the height. Unlike a ray cast that steps past each hit, it keeps two faces at one height
    (a brush's top under another brush's bottom), which the inside count needs."""
    # A flat face thinner than a cell (the top of a fence) can fall between the grid points: it counts as a
    # cell wide, about its middle. The faces of one thin solid then still agree on their heights.
    low, high = tri[:, :, :2].min(axis=1), tri[:, :, :2].max(axis=1)
    spans = high - low
    thin_margin = np.maximum(cell - spans, 0.0) / 2
    margin = np.where(flat[:, None], thin_margin, 0.0)
    thin_face = flat & (spans.min(axis=1) < cell)
    lo = np.floor((low - margin - box[:2]) / cell).astype(np.int64) + 1
    hi = np.floor((high + margin - box[:2]) / cell).astype(np.int64)
    lo, hi = np.maximum(lo - 1, 0), np.minimum(hi, [nx - 1, ny - 1])
    counts = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0) * np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    cells: list[npt.NDArray[np.int64]] = []
    owners: list[npt.NDArray[np.int64]] = []
    heights: list[npt.NDArray[np.float64]] = []
    chunk = 200_000
    starts = np.concatenate([[0], np.cumsum(counts)])
    first = 0
    while first < len(tri):
        last = int(np.searchsorted(starts, starts[first] + chunk, side="right")) - 1
        last = max(last, first + 1)
        span = np.arange(first, last)
        owner = np.repeat(span, counts[span])
        offset = np.arange(len(owner)) - np.repeat(starts[span] - starts[first], counts[span])
        width = np.maximum(hi[owner, 1] - lo[owner, 1] + 1, 1)
        i, j = lo[owner, 0] + offset // width, lo[owner, 1] + offset % width
        px, py = box[0] + i * cell, box[1] + j * cell
        a, b, c = tri[owner, 0], tri[owner, 1], tri[owner, 2]
        v0x, v0y, v1x, v1y = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1], b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
        v2x, v2y = px - a[:, 0], py - a[:, 1]
        den = v0x * v1y - v1x * v0y
        ok = np.abs(den) > 1e-9
        den = np.where(ok, den, 1.0)
        u = (v2x * v1y - v1x * v2y) / den
        v = (v0x * v2y - v2x * v0y) / den
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        # A flat face thinner than a cell (the top of a fence) can fall between the grid points: it counts as
        # a cell wide, about its middle. The faces of one thin solid then still agree on their heights.
        lows, highs, around = low[owner], high[owner], thin_margin[owner]
        inside = (px >= lows[:, 0] - around[:, 0]) & (px <= highs[:, 0] + around[:, 0])
        inside &= (py >= lows[:, 1] - around[:, 1]) & (py <= highs[:, 1] + around[:, 1])
        hit |= ok & thin_face[owner] & inside
        z = a[:, 2] + u * (c[:, 2] - a[:, 2]) + v * (b[:, 2] - a[:, 2])
        cells.append((i * ny + j)[hit])
        owners.append(owner[hit])
        heights.append(z[hit])
        first = last
    if not cells:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64)
    return np.concatenate(cells), np.concatenate(owners), np.concatenate(heights)


def _assert_same_hits(
    device: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]],
    reference: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]],
) -> None:
    """The same rays meet the same faces, and each height is the reference's to a millionth of a unit, the precision
    the field keeps whatever the device. A height half way between two millionths may go either way."""
    orders = [np.lexsort((hits[1], hits[0])) for hits in (device, reference)]
    for ours, theirs in zip(device[:2], reference[:2], strict=True):
        np.testing.assert_array_equal(np.asarray(ours)[orders[0]], theirs[orders[1]])
    heights = np.asarray(device[2])[orders[0]]
    np.testing.assert_allclose(heights, reference[2][orders[1]], rtol=0.0, atol=0.5e-6 + 1e-10)


coordinate = st.floats(-300, 300, allow_nan=False).map(lambda v: round(v, 1))


@settings(max_examples=60, deadline=None)
@given(
    corners=st.lists(st.tuples(coordinate, coordinate, coordinate), min_size=3, max_size=60).map(
        lambda points: points[: len(points) // 3 * 3]
    ),
    cell=st.sampled_from([8.0, 4.0, 16.0]),
)
@example(corners=[(0.0, 0.0, 7.2), (0.0, 256.0, 0.0), (1.0, 256.0, 0.0)], cell=8.0)
def test_the_device_hits_equal_the_reference_hits(corners: list[tuple[float, float, float]], cell: float) -> None:
    tri = np.asarray(corners, np.float64).reshape(-1, 3, 3)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nz = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
    flat = np.abs(nz) > 0.999
    box = np.array([-200.5, -150.5, 210.0, 190.0])
    nx, ny = int(np.ceil(410.5 / cell)) + 1, int(np.ceil(340.5 / cell)) + 1
    device = hullfield._vertical_hits(tri, box, cell, nx, ny, flat=flat)
    reference = _reference_hits(tri, box, cell, nx, ny, flat=flat)
    _assert_same_hits(device[:3], reference)


def test_flat_and_thin_faces_give_the_same_hits_on_the_device() -> None:
    # A wide floor, a thin fence top narrower than a cell and a slope, so every bucket size and the thin rule run.
    tri = np.array(
        [
            [[-190, -140, 0], [200, -140, 0], [200, 180, 0]],
            [[10.2, 10, 40], [12.9, 10, 40], [12.9, 90, 40]],
            [[0, 0, 0], [50, 0, 30], [0, 60, 10]],
        ],
        np.float64,
    )
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flat = np.abs(normals[:, 2] / np.linalg.norm(normals, axis=1)) > 0.999
    box = np.array([-200.5, -150.5, 210.0, 190.0])
    device = hullfield._vertical_hits(tri, box, 8.0, 53, 44, flat=flat)
    reference = _reference_hits(tri, box, 8.0, 53, 44, flat=flat)
    assert len(device[0]) > 1000
    _assert_same_hits(device[:3], reference)


def _reference_fill(
    *,
    floors: npt.NDArray[np.float32],
    free: npt.NDArray[np.float32],
    rays: npt.NDArray[np.int64],
    heights: npt.NDArray[np.float64],
    faces: npt.NDArray[np.int64],
    crossing: npt.NDArray[np.int64],
    walkable: npt.NDArray[np.bool_],
    ny: int,
) -> int:
    """Fill `floors` and `free` from the hits of every ray (sorted by ray, then highest first). Along one ray
    a walkable face reached from open space is a floor, with the free height up to the surface that closes
    that space above it; the highest `LAYERS` floors are kept, lowest first. All rays advance together, one
    hit per step, so the work is a few array operations per hit rank instead of a loop per ray. Returns the
    number of steps, the most hits on one ray."""
    if len(rays) == 0:
        return 0
    ray_ids, first, sizes = np.unique(rays, return_index=True, return_counts=True)
    count = len(ray_ids)
    depth = np.zeros(count, np.int64)
    ceiling = np.full(count, np.inf)
    found = np.zeros(count, np.int64)
    last = np.zeros(count)
    kept_z = np.zeros((count, LAYERS))
    kept_room = np.zeros((count, LAYERS))
    steps = crossing[faces]
    # Hits of one surface are adjacent (the sort puts equal rounded heights and equal steps together).
    rounded = np.round(heights, 3)
    for rank in range(int(sizes.max())):
        live = np.flatnonzero(sizes > rank)
        at = first[live] + rank
        step, z, face = steps[at], heights[at], faces[at]
        if rank > 0:
            # A ray down a shared edge hits both triangles of one side: count that side once.
            before = np.maximum(at - 1, 0)
            same = (rounded[at] == rounded[before]) & (step == steps[before]) & (step != 0)
            keep = ~same
            live, step, z, face = live[keep], step[keep], z[keep], face[keep]
        d, c = depth[live], ceiling[live]
        room = np.minimum(c - z, OPEN)
        # A floor with less room than the lowest stance holds no bot: keeping it could push a real floor
        # below it out of the cell's `LAYERS` (a stack of thin beams over a walkway). A cell with no floor
        # left is solid.
        floor = (
            (step >= 0)
            & (d == 0)
            & walkable[face]
            & (room >= STANCE_HEIGHTS[-1])
            & ((found[live] == 0) | (last[live] - z >= _SAME))
        )
        add = live[floor]
        slot = found[add]
        stored = slot < LAYERS
        kept_z[add[stored], slot[stored]] = z[floor][stored]
        kept_room[add[stored], slot[stored]] = room[floor][stored]
        found[add] += 1
        last[add] = z[floor]
        ceiling[live] = np.where((step == 0) & (d == 0), z, c)
        d = np.maximum(d + step, 0)
        depth[live] = d
        ceiling[live] = np.where((step < 0) & (d == 0), z, ceiling[live])
    kept = np.minimum(found, LAYERS)
    for slot in range(LAYERS):
        # Slot k holds the k-th lowest of the kept floors: the kept ones were found highest first.
        has = kept > slot
        source = np.where(has, kept - 1 - slot, 0)
        i, j = np.divmod(ray_ids[has], ny)
        floors[i, j, slot] = kept_z[np.flatnonzero(has), source[has]]
        free[i, j, slot] = kept_room[np.flatnonzero(has), source[has]]
    return int(sizes.max())


@settings(max_examples=80, deadline=None)
@given(
    hits=st.lists(
        st.tuples(
            st.integers(0, 11), st.integers(0, 5), st.sampled_from([0.0, 10.0, 24.0, 30.5, 60.0, 61.0, 90.0, 120.0])
        ),
        max_size=80,
        unique_by=lambda hit: (hit[0], hit[1]),
    ),
    crossing=st.lists(st.sampled_from([-1, 0, 1]), min_size=6, max_size=6),
    walkable=st.lists(st.booleans(), min_size=6, max_size=6),
)
# A ray down the edge two triangles of one brush top share crosses both at one height: one surface, not two.
@example(
    hits=[(0, 0, 60.0), (0, 1, 60.0), (0, 2, 30.5), (0, 3, 0.0)],
    crossing=[1, 1, -1, 1, 0, 0],
    walkable=[True, True, False, True, False, False],
)
def test_the_device_layers_equal_the_reference_layers(
    hits: list[tuple[int, int, float]], crossing: list[int], walkable: list[bool]
) -> None:
    steps = np.asarray(crossing, np.int64)
    walk = np.asarray(walkable, np.bool_)
    rays = np.array([h[0] for h in hits], np.int64)
    faces = np.array([h[1] for h in hits], np.int64)
    heights = np.array([h[2] for h in hits], np.float64)
    # Sorted as the field build sorts them: by ray, highest first, leaving faces before entering ones.
    order = np.lexsort((faces, steps[faces], -np.round(heights, 3), rays))
    rays, faces, heights = rays[order], faces[order], heights[order]
    fields = []
    for fill in (hullfield._fill_layers, _reference_fill):
        floors = np.full((3, 4, LAYERS), -np.inf, np.float32)
        free = np.zeros((3, 4, LAYERS), np.float32)
        deepest = fill(
            floors=floors, free=free, rays=rays, heights=heights, faces=faces, crossing=steps, walkable=walk, ny=4
        )
        fields.append((deepest, floors.tobytes(), free.tobytes()))
    assert fields[0] == fields[1]


@settings(max_examples=60, deadline=None)
@given(
    hits=st.lists(
        # Few heights, some a rounding apart, so hits of one ray often share a height.
        st.tuples(st.integers(0, 6), st.integers(0, 9), st.sampled_from([-3.0, 0.0, 0.0004, 0.0006, 10.0, 25.0])),
        max_size=200,
        unique_by=lambda hit: (hit[0], hit[1]),
    ),
    crossing=st.lists(st.sampled_from([-1, 0, 1]), min_size=10, max_size=10),
)
def test_the_device_sorts_the_hits_as_the_reference_sort(
    hits: list[tuple[int, int, float]], crossing: list[int]
) -> None:
    rays = np.array([h[0] for h in hits], np.int64)
    faces = np.array([h[1] for h in hits], np.int64)
    heights = np.array([h[2] for h in hits], np.float64)
    steps = np.asarray(crossing, np.int64)[faces]
    expected = np.lexsort((faces, steps, -np.round(heights, 3), rays))
    assert hullfield._hit_order(rays, faces, steps, heights).tolist() == expected.tolist()
