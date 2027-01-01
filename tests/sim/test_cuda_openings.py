"""CPU unit tests for shared helpers and graceful fallback in `mapgen.sim._cuda_openings`."""

from __future__ import annotations

import numpy as np
import pytest

from mapgen.geometry._openings_fast import SolidIndex
from mapgen.geometry.collision import Solid, _cell_keys
from mapgen.sim import _cuda_openings as cuda_openings


def _box_solid(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Solid:
    normals = np.array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        dtype=np.float64,
    )
    dists = np.array([hi[0], -lo[0], hi[1], -lo[1], hi[2], -lo[2]], dtype=np.float64)
    return Solid(normals, dists, np.array(lo, np.float64), np.array(hi, np.float64))


def _sloped_prism() -> Solid:
    # Triangular prism with a sloped top plane (nz > 0) and vertical side planes.
    normals = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.7071067811865475, 0.7071067811865475, 0.0],
            [0.0, 0.0, -1.0],
            [0.5, 0.0, 0.8660254037844386],
        ],
        dtype=np.float64,
    )
    dists = np.array([0.0, 0.0, 10.0, 0.0, 20.0], dtype=np.float64)
    return Solid(normals, dists, np.array([0.0, 0.0, 0.0]), np.array([15.0, 15.0, 25.0]))


def test_build_bin_grid_2d_empty_and_nonempty() -> None:
    """`_build_bin_grid_2d` handles empty arrays and bins overlapping AABBs accurately."""
    empty = np.zeros(0, np.float64)
    off, ids, _, _, _, nbx, nby = cuda_openings._build_bin_grid_2d(empty, empty, empty, empty)
    assert len(off) == 1
    assert len(ids) == 0
    assert nbx == 0
    assert nby == 0

    lo_x = np.array([0.0, 40.0], dtype=np.float64)
    hi_x = np.array([10.0, 50.0], dtype=np.float64)
    lo_y = np.array([0.0, 40.0], dtype=np.float64)
    hi_y = np.array([10.0, 50.0], dtype=np.float64)
    off, ids, gx0, gy0, inv_b, nbx, nby = cuda_openings._build_bin_grid_2d(lo_x, hi_x, lo_y, hi_y, bin_size=32.0)
    assert nbx >= 2
    assert nby >= 2
    assert len(off) == nbx * nby + 1
    # Solid 0 must appear in bin containing (5, 5); solid 1 in bin containing (45, 45).
    b0 = int(np.floor((5.0 - gx0) * inv_b)) * nby + int(np.floor((5.0 - gy0) * inv_b))
    b1 = int(np.floor((45.0 - gx0) * inv_b)) * nby + int(np.floor((45.0 - gy0) * inv_b))
    assert 0 in ids[off[b0] : off[b0 + 1]]
    assert 1 in ids[off[b1] : off[b1 + 1]]


def test_pack_solid_index_host_flattens_boxes_and_sloped_planes() -> None:
    """`_pack_solid_index_host` packs box and convex sloped solids into valid CSR plane arrays."""
    idx = SolidIndex([_box_solid((0.0, 0.0, 0.0), (16.0, 16.0, 32.0)), _sloped_prism()])
    packed = cuda_openings._pack_solid_index_host(idx)
    assert packed["v_cnt"][0] == 0
    assert packed["u_cnt"][0] == 0
    assert packed["d_cnt"][0] == 0
    assert packed["v_cnt"][1] == 3
    assert packed["u_cnt"][1] == 1
    assert len(packed["v_nx"]) == 3
    assert len(packed["u_nz"]) == 1


def test_cuda_entry_points_return_none_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """All CUDA entry points gracefully return `None` when `MAPGEN_SIM_DEVICE=cpu`."""
    monkeypatch.setenv("MAPGEN_SIM_DEVICE", "cpu")
    idx = SolidIndex([_box_solid((0.0, 0.0, 0.0), (16.0, 16.0, 32.0))])
    cells = np.stack([np.arange(300, dtype=np.int64), np.zeros(300, dtype=np.int64)], axis=1)
    assert cuda_openings.openings_among_cuda(idx, idx, cells) is None
    assert cuda_openings.inside_solid_faces_grids_cuda(None, [], np.zeros((2, 3))) is None


def test_select_active_unended_pts_filters_by_parts_and_cells() -> None:
    """`_select_active_unended_pts` keeps only points inside active parts and opening cells."""
    corner = np.array([-0.5, -0.5], dtype=np.float64)
    cells = np.array([[0, 0]], dtype=np.int64)
    keys = np.sort(_cell_keys(cells))
    pts = cuda_openings._select_active_unended_pts(
        corner=corner,
        nx=4,
        ny=4,
        side=2,
        n_parts_y=2,
        n_parts=4,
        active_part_set={0},
        opening_cell_keys=keys,
    )
    # Only points whose floor(px/8)==0 and floor(py/8)==0 survive.
    assert len(pts) > 0
    for pt in pts.tolist():
        k = pt & 3
        gi, gj = divmod(pt >> 2, 4)
        px = corner[0] + gi * 8.0 + (k >> 1) * 4.0
        py = corner[1] + gj * 8.0 + (k & 1) * 4.0
        assert int(np.floor(px / 8.0)) == 0
        assert int(np.floor(py / 8.0)) == 0
