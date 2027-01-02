"""CPU unit tests for shared helpers and graceful fallback in `mapgen.sim._cuda_openings`."""

from __future__ import annotations

import numpy as np
import pytest

from mapgen.geometry._openings_fast import SolidIndex
from mapgen.geometry.collision import CollisionMesh, Solid, _cell_keys, openings_among
from mapgen.sim import _cuda_openings as cuda_openings
from mapgen.sim._cuda_openings_kernels import OPENING_FIELDS_CUDA, OPENINGS_AMONG_CUDA
from mapgen.sim._hullfield_build import CELL, _grid, opening_cells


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


def test_box_edge_outside_triangle_excluded_by_cpu_and_clip_predicate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Triangles strictly outside `box` (hit by outer grid points) must be clipped like CPU `tile_hits_many`."""
    monkeypatch.setenv("MAPGEN_SIM_DEVICE", "cpu")
    box = np.array([0.0, 0.0, 16.0, 16.0], dtype=np.float64)
    corner, nx, _ny = _grid(box, CELL)
    # Outer grid point on the rightmost column lies strictly past `box[2] = 16.0`.
    outer_x = float(corner[0] + (nx - 1) * CELL)
    assert outer_x > box[2]
    # Place a horizontal top-only triangle strictly past `box[2] + 4.0` (outside even the +4 shifted box)
    # that covers (outer_x + 4.0, corner[1] + 8.0), where no convex solid exists.
    tx0, tx1 = outer_x + 2.0, outer_x + 6.0
    assert tx0 > box[2] + CELL / 2.0
    ty0, ty1 = float(corner[1] + 4.0), float(corner[1] + 12.0)
    verts = np.array([[tx0, ty0, 64.0], [tx1, ty0, 64.0], [tx1, ty1, 64.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    mesh = CollisionMesh(verts, faces)

    # CPU `opening_cells` excludes the triangle because `tile_hits_many` clips triangles to `box + shift`.
    cells = opening_cells(mesh, box, [(0.0, 128.0)], ([], []))
    assert len(cells) == 0

    # Verify both CUDA kernels declare and apply the shifted box clip parameters.
    assert "double box_x0, double box_y0, double box_x1, double box_y1," in OPENING_FIELDS_CUDA
    assert "tg.hi_x[t] < clip_x0 || tg.lo_x[t] > clip_x1" in OPENING_FIELDS_CUDA
    assert "sg.hi_x[s] < clip_x0 - half || sg.lo_x[s] > clip_x1 + half" in OPENING_FIELDS_CUDA


def test_diagonal_shift_plane_eval_matches_openings_fast_ulp(monkeypatch: pytest.MonkeyPatch) -> None:
    """`eval_solid_at_diag` matches `_openings_fast._eval_cvx_one_shift` bit-for-bit on diagonal crack shifts."""
    monkeypatch.setenv("MAPGEN_SIM_DEVICE", "cpu")
    diag = float(np.sqrt(0.5))
    # Construct a sloped top plane (0.6, 0.0, 0.8) at map-scale X where naive `(x - diag) * nx` differs by 1 ULP
    # from `_openings_fast`'s pre-shifted `u_d + (u_nx * sx + u_ny * sy)` across a 1/32 quantization boundary.
    nx_p, ny_p, nz_p = 0.6, 0.0, 0.8
    # Search for a half-integer coordinate x in [1000.5, 4000.5] where the two IEEE-754 orders cross a 1/32 step.
    found_x: float | None = None
    found_d: float = 0.0
    for gx in range(1000, 4000):
        x = gx + 0.5
        d_val = (x - diag) * nx_p + 100.0 * nz_p - 0.01
        u_d = d_val + 0.01
        ct_fast = ((u_d + (nx_p * diag + ny_p * diag)) - (x * nx_p)) / nz_p
        ct_naive = (u_d - ((x - diag) * nx_p)) / nz_p
        if np.ceil(ct_fast * 32.0) != np.ceil(ct_naive * 32.0):
            found_x = x
            found_d = d_val
            break
    assert found_x is not None

    # Build a pair of sloped solids flanking `found_x` across the (+diag, +diag) / (-diag, -diag) diagonal crack,
    # leaving a narrow gap at `found_x` itself so only the diagonal crack fills it.
    cx, cy = int(np.floor(found_x / 8.0)), 125
    y = cy * 8.0 + 4.5
    # Solid A covers (found_x - diag, y - diag) with the exact sloped top; Solid B covers (found_x + diag, y + diag).
    normals_a = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [nx_p, ny_p, nz_p],
        ],
        dtype=np.float64,
    )
    dists_a = np.array(
        [-(found_x - 2.0), found_x - 0.1, -(y - 2.0), y - 0.1, 0.0, found_d],
        dtype=np.float64,
    )
    solid_a = Solid(
        normals_a,
        dists_a,
        np.array([found_x - 2.0, y - 2.0, 0.0], dtype=np.float64),
        np.array([found_x - 0.1, y - 0.1, 200.0], dtype=np.float64),
    )
    solid_b = _box_solid((found_x + 0.1, y + 0.1, 0.0), (found_x + 2.0, y + 2.0, 200.0))

    op = openings_among([solid_a, solid_b], [], np.array([[cx, cy]], dtype=np.int64))
    idx = SolidIndex([solid_a, solid_b])
    packed = cuda_openings._pack_solid_index_host(idx)
    # Replicate `eval_solid_at_diag` exactly for solid_a at (found_x, y) with shift (+diag, +diag):
    u_o = int(packed["u_off"][0])
    u_d_s = float(packed["u_d"][u_o] + (packed["u_nx"][u_o] * diag + packed["u_ny"][u_o] * diag))
    ct_cuda_diag = float((u_d_s - (found_x * packed["u_nx"][u_o] + y * packed["u_ny"][u_o])) / packed["u_nz"][u_o])
    q_cuda_diag = np.float32(np.ceil(ct_cuda_diag * 32.0) / 32.0)

    # The quantized upper opening for column (found_x, y) must match CPU `openings_among` bit-for-bit.
    place, low, _high = op.of(np.array([[found_x, y]], dtype=np.float64), clip=False)
    assert len(place) >= 1
    assert q_cuda_diag in low

    # Verify the CUDA kernel uses `eval_solid_at_diag` for diagonal shifts and avoids aliasing `vf` as `cover`.
    assert "eval_cell_solids_at_diag(" in OPENINGS_AMONG_CUDA
    assert "eval_cell_solids_at(css, c_list, c_n, x, y, 0, 0, 0, vf_lo, vf_hi, vf_cnt, ov);" in OPENINGS_AMONG_CUDA
