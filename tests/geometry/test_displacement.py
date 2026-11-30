"""Displacements read from a compiled map, and the grid they make."""

import struct
from pathlib import Path

import numpy as np
import pytest
from srctools.bsp import BSP, BSP_LUMPS

from mapgen.geometry import DisplacementError, displaced_grid, read_displacements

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
