"""Displacements read from a compiled map, and the grid they make."""

import struct
from pathlib import Path

import numpy as np
import pytest
from srctools.bsp import BSP, BSP_LUMPS

from mapgen.geometry import CollisionMesh, DisplacementError, displaced_grid, read_displacements
from mapgen.geometry.displacement import Displacement

SLOPE = Path(__file__).parent.parent / "fixtures" / "fixture_slope" / "fixture_slope.bsp"
SQUARE = np.array([[0, 0, 0], [0, 100, 0], [200, 100, 0], [200, 0, 0]], dtype=np.float64)


def test_a_grid_without_offsets_spans_the_face_from_the_start_corner() -> None:
    grid = displaced_grid(SQUARE, np.zeros((9, 5)), 3).reshape(3, 3, 3)
    assert grid[0, 0].tolist() == [0, 0, 0]
    assert grid[2, 0].tolist() == [0, 100, 0]
    assert grid[0, 2].tolist() == [200, 0, 0]
    assert grid[2, 2].tolist() == [200, 100, 0]
    assert grid[1, 1].tolist() == [100, 50, 0]


def test_each_grid_point_moves_along_its_direction_by_its_distance() -> None:
    offsets = np.zeros((9, 5))
    offsets[4] = [0, 0, 1, 40, 0]
    offsets[0] = [1, 0, 0, -5, 0]
    grid = displaced_grid(SQUARE, offsets, 3)
    assert grid[4].tolist() == [100, 50, 40]
    assert grid[0].tolist() == [-5, 0, 0]


def test_the_fixture_ramp_rises_across_its_face() -> None:
    (disp,) = read_displacements(BSP(SLOPE))
    assert disp.size == 5
    heights = disp.vertices.reshape(5, 5, 3)
    assert heights[:, :, 2].min() == 32
    assert heights[:, :, 2].max() == 96
    assert disp.max_offset == 64
    assert len(disp.triangles()) == 2 * 4 * 4
    assert disp.triangles().max() == 24


def bumpy(size: int, raised: int | None = None) -> Displacement:
    """A level grid with cells of 100 by 100 units, point `raised` lifted by 40."""
    offsets = np.zeros((size * size, 5))
    if raised is not None:
        offsets[raised] = [0, 0, 1, 40, 0]
    side = 100.0 * (size - 1)
    corners = np.array([[0, 0, 0], [0, side, 0], [side, side, 0], [side, 0, 0]], dtype=np.float64)
    return Displacement(0, corners, displaced_grid(corners, offsets, size), size, 40.0)


def cells_of(disp: Displacement) -> dict[int, list[list[int]]]:
    """The two triangles of each cell, by the number of its first point."""
    tris = disp.triangles()
    count = (disp.size - 1) ** 2
    starts = [row * disp.size + col for row in range(disp.size - 1) for col in range(disp.size - 1)]
    return {a: [tris[k].tolist(), tris[count + k].tolist()] for k, a in enumerate(starts)}


def test_even_and_odd_cells_are_cut_along_opposite_diagonals() -> None:
    assert cells_of(bumpy(3)) == {
        0: [[0, 3, 4], [0, 4, 1]],
        1: [[1, 4, 2], [2, 4, 5]],
        3: [[3, 6, 4], [4, 6, 7]],
        4: [[4, 7, 8], [4, 8, 5]],
    }


@pytest.mark.parametrize(
    ("raised", "row", "col", "middle"),
    [
        # A cell's middle lies on its cut: half as high as a raised end of the cut, level where the cut passes by.
        (0, 0, 0, 20.0),  # even cell 0, cut from point 0 to 4
        (3, 0, 0, 0.0),
        (2, 0, 1, 20.0),  # odd cell 1, cut from point 2 to 4
        (1, 0, 1, 0.0),
        (6, 1, 0, 20.0),  # odd cell 3, cut from point 4 to 6
        (3, 1, 0, 0.0),
        (8, 1, 1, 20.0),  # even cell 4, cut from point 4 to 8
        (5, 1, 1, 0.0),
    ],
)
def test_the_height_in_the_middle_of_a_cell_follows_its_cut(raised: int, row: int, col: int, middle: float) -> None:
    disp = bumpy(3, raised)
    mesh = CollisionMesh(disp.vertices, disp.triangles(), sheet_faces=np.ones(8, dtype=np.bool_))
    height = mesh.floor_below(np.array([[100.0 * col + 50.0, 100.0 * row + 50.0, 100.0]]))
    assert height[0] == pytest.approx(middle)


@pytest.mark.parametrize("size", [3, 5, 9, 17])
def test_the_cells_leave_no_hole_and_face_one_way(size: int) -> None:
    disp = bumpy(size)
    corners = disp.vertices[disp.triangles()]
    side, other = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    twice = side[:, 0] * other[:, 1] - side[:, 1] * other[:, 0]
    assert np.allclose(twice, twice[0])  # two halves of a cell each, wound the same way
    assert np.abs(twice).sum() / 2 == pytest.approx((100.0 * (size - 1)) ** 2)
    # Every edge inside the grid joins two triangles, each edge of the border belongs to one.
    tris = disp.triangles()
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, uses = np.unique(edges, axis=0, return_counts=True)
    assert uses.max() == 2
    assert (uses == 1).sum() == 4 * (size - 1)


def corrupt(field: int, value: int) -> BSP:
    """The fixture slope with one integer field of its displacement header replaced."""
    bsp = BSP(SLOPE)
    info = bytearray(bsp.lumps[BSP_LUMPS.DISPINFO].data)
    struct.pack_into("<i", info, field, value)
    bsp.lumps[BSP_LUMPS.DISPINFO].data = bytes(info)
    return bsp


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (12, 1),  # first vertex: 1 + 25 runs one past the 25 vertices
        (12, -1),
        (20, 0),  # power below 1
        (20, 5),  # power above 4
        (36, 0x7FFF),  # face index past the faces
    ],
)
def test_out_of_range_displacement_headers_are_rejected(field: int, value: int) -> None:
    with pytest.raises(DisplacementError):
        read_displacements(corrupt(field, value))


def test_a_header_using_exactly_the_last_vertex_is_read() -> None:
    assert len(read_displacements(corrupt(12, 0))) == 1


@pytest.mark.parametrize("lump", [BSP_LUMPS.DISPINFO, BSP_LUMPS.DISP_VERTS])
def test_a_truncated_lump_is_rejected(lump: BSP_LUMPS) -> None:
    bsp = BSP(SLOPE)
    bsp.lumps[lump].data = bsp.lumps[lump].data[:-1]
    with pytest.raises(DisplacementError):
        read_displacements(bsp)
