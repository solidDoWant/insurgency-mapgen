"""Bit-exact parity tests for batched tiled HullField building and fast link-passability filtering."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core.map_bridge_hull as map_bridge_hull_mod
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim._hullfield_build import MeshTriangles, _grid, _side_widths
from mapgen.sim.core.map_bridge_hull import (
    _HULL_TILE_BATCH,
    _LINK_PASS_SLACK,
    _STAND_CLEARANCE,
    _box_mesh_triangles,
    _build_tiled_hull_field,
    _filter_hull_passable_links,
    _filter_links_cpu_np,
    _filter_links_jax,
    _hullfield_footprint_fits_np,
    _hullfield_footprints_fit_batch_np,
    _snap_area_centers_to_standable,
    _snap_point_to_standable_np,
)
from mapgen.sim.hullfield import (
    CELL,
    CLEARANCE,
    FATAL_DROP,
    LAYERS,
    STEP_HEIGHT,
    STRIDE,
    HullField,
    field_hits,
    fields_from_hits,
    link_passable,
)
from tests.sim.test_hull_clip import _box_mesh


def _concat_meshes(parts: list[CollisionMesh], *, sheet_flags: list[bool] | None = None) -> CollisionMesh:
    """Concatenate several ``CollisionMesh`` pieces into a single mesh."""
    verts = np.vstack([p.vertices for p in parts])
    faces_list = []
    sheet_list = []
    offset = 0
    for idx, p in enumerate(parts):
        faces_list.append(p.faces + offset)
        offset += len(p.vertices)
        is_sheet = False if sheet_flags is None else sheet_flags[idx]
        sheet_list.append(np.full(len(p.faces), is_sheet, dtype=np.bool_))
    faces = np.vstack(faces_list)
    n = len(faces)
    return CollisionMesh(
        vertices=verts,
        faces=faces,
        prop_faces=np.zeros(n, np.bool_),
        clip_faces=np.zeros(n, np.bool_),
        sheet_faces=np.concatenate(sheet_list),
        no_floor_faces=np.zeros(n, np.bool_),
        glass_faces=np.zeros(n, np.bool_),
        grate_faces=np.zeros(n, np.bool_),
        pane_faces=np.zeros(n, np.bool_),
        face_materials=np.zeros(n, np.uint8),
    )


def _build_tiled_hull_field_single_tile_ref(
    mesh: CollisionMesh,
    box: np.ndarray,
    z_span: tuple[float, float],
    *,
    cell: float = CELL,
    tile_cells: int = 8,
) -> HullField:
    """Single-tile reference implementation matching the pre-batched ``_build_tiled_hull_field``."""
    keep = ~np.asarray(mesh.no_floor_faces, np.bool_)
    faces_all = np.asarray(mesh.faces, np.int64)
    keep_idx = np.flatnonzero(keep)
    tri_k = np.asarray(mesh.vertices, np.float64)[faces_all[keep_idx]]
    lo_k = tri_k.min(axis=1)
    hi_k = tri_k.max(axis=1)
    in_box = (
        (hi_k[:, 0] >= box[0] - cell)
        & (lo_k[:, 0] <= box[2] + cell)
        & (hi_k[:, 1] >= box[1] - cell)
        & (lo_k[:, 1] <= box[3] + cell)
        & (hi_k[:, 2] >= z_span[0])
        & (lo_k[:, 2] <= z_span[1])
    )
    own_mask = np.zeros(len(faces_all), dtype=np.bool_)
    own_mask[keep_idx[in_box]] = True
    faces = faces_all[own_mask]
    tri = tri_k[in_box]
    lo = lo_k[in_box]
    hi = hi_k[in_box]
    sheets = np.asarray(mesh.sheet_faces, np.bool_)[own_mask]
    width = _side_widths(faces, tri)
    tris = MeshTriangles(tri, lo, hi, sheets, None, mesh, width=width, own=keep)

    corner, nx, ny = _grid(box, cell)
    floors = np.full((nx, ny, LAYERS), -np.inf, dtype=np.float32)
    free = np.zeros((nx, ny, LAYERS), dtype=np.float32)
    for ix0 in range(0, nx, tile_cells):
        ix1 = min(nx, ix0 + tile_cells)
        sx0 = max(0, ix0 - 1)
        t_min_x = float(box[0]) if sx0 == 0 else float(corner[0] + 0.5 + sx0 * cell)
        t_max_x = float(box[2]) if ix1 == nx else min(float(corner[0] + ix1 * cell), float(box[2]))
        for iy0 in range(0, ny, tile_cells):
            iy1 = min(ny, iy0 + tile_cells)
            sy0 = max(0, iy0 - 1)
            t_min_y = float(box[1]) if sy0 == 0 else float(corner[1] + 0.5 + sy0 * cell)
            t_max_y = float(box[3]) if iy1 == ny else min(float(corner[1] + iy1 * cell), float(box[3]))
            tile_box = np.asarray([t_min_x, t_min_y, t_max_x, t_max_y], dtype=np.float64)
            hits = field_hits(tris, tile_box, z_span, cell)
            hf_tile = fields_from_hits([hits])[0]
            ox0 = ix0 - sx0
            oy0 = iy0 - sy0
            tx = min(ix1 - ix0, hf_tile.floors.shape[0] - ox0)
            ty = min(iy1 - iy0, hf_tile.floors.shape[1] - oy0)
            floors[ix0 : ix0 + tx, iy0 : iy0 + ty] = hf_tile.floors[ox0 : ox0 + tx, oy0 : oy0 + ty]
            free[ix0 : ix0 + tx, iy0 : iy0 + ty] = hf_tile.free[ox0 : ox0 + tx, oy0 : oy0 + ty]
    return HullField(origin=corner.astype(np.float32), floors=floors, free=free, sight=None)


def test_build_tiled_hull_field_batched_matches_single_tile_reference() -> None:
    """16-tile batched ``_build_tiled_hull_field`` with precomputed ``non_wall_ids`` has 0-diff parity."""
    mesh = _concat_meshes(
        [
            _box_mesh([(-160.0, -160.0, -16.0, 160.0, 160.0, 0.0)]),  # ground slab
            _box_mesh([(-120.0, -80.0, 96.0, 40.0, 80.0, 112.0)]),  # upper storey
            _box_mesh([(20.0, -40.0, 0.0, 24.0, 40.0, 96.0)]),  # thin wall
            _box_mesh([(80.0, 40.0, 0.0, 120.0, 80.0, 320.0)]),  # tall solid rising past z_span[1]
            _box_mesh([(-60.0, 60.0, 0.0, -20.0, 100.0, 16.0)]),  # low step
            _box_mesh([(-100.0, -120.0, 0.0, -98.0, -60.0, 64.0)]),  # upright displacement sheet
        ],
        sheet_flags=[False, False, False, False, False, True],
    )
    box = np.asarray([-160.0, -160.0, 160.0, 160.0], dtype=np.float64)
    z_span = (-32.0, 200.0)
    tile_cells = 8

    # Verify tile count exceeds _HULL_TILE_BATCH so both full and partial chunks are exercised.
    _, nx, ny = _grid(box, CELL)
    n_tiles = ((nx + tile_cells - 1) // tile_cells) * ((ny + tile_cells - 1) // tile_cells)
    assert n_tiles > _HULL_TILE_BATCH

    # Verify precomputed non-wall and sheet indices are populated once on MeshTriangles.
    tris = _box_mesh_triangles(mesh, box, z_span, CELL)
    assert tris.nz is not None
    assert tris.non_wall_ids is not None
    assert tris.non_wall_lo is not None
    assert tris.non_wall_hi is not None
    assert tris.sheet_ids is not None
    assert tris.sheet_ids.size > 0

    got = _build_tiled_hull_field(mesh, box, z_span, cell=CELL, tile_cells=tile_cells)
    ref = _build_tiled_hull_field_single_tile_ref(mesh, box, z_span, cell=CELL, tile_cells=tile_cells)

    assert np.array_equal(got.origin, ref.origin)
    assert np.array_equal(got.floors, ref.floors, equal_nan=True)
    assert np.array_equal(got.free, ref.free, equal_nan=True)


def test_filter_hull_passable_links_cpu_and_jax_match_reference() -> None:
    """Both vectorized-NumPy CPU and flat-grid JAX ``while_loop`` paths match ``hullfield.link_passable`` bit-exact."""
    nx, ny = 48, 36
    floor_grid = np.full((LAYERS, nx, ny), np.nan, dtype=np.float32)
    free_grid = np.full((LAYERS, nx, ny), np.nan, dtype=np.float32)

    # Layer 0: open ground floor at z=0 with plenty of headroom.
    floor_grid[0, :, :] = np.float32(0.0)
    free_grid[0, :, :] = np.float32(256.0)

    # Stair step up within STEP_HEIGHT on x in [12, 18).
    floor_grid[0, 12:18, 4:14] = np.float32(STEP_HEIGHT - 2.0)

    # Tall blocking wall across y in [4, 18) at x in [20, 22) (solid void).
    floor_grid[0, 20:22, 4:18] = np.nan
    free_grid[0, 20:22, 4:18] = np.nan

    # Low ceiling strip (headroom < _STAND_CLEARANCE + CLEARANCE) at x in [26, 30), y in [4, 18).
    free_grid[0, 26:30, 4:18] = np.float32(_STAND_CLEARANCE - 1.0 + CLEARANCE)

    # Fatal drop pit (drop > FATAL_DROP) at x in [34, 42), y in [4, 18).
    floor_grid[0, 34:42, 4:18] = np.float32(-(FATAL_DROP + 32.0))
    free_grid[0, 34:42, 4:18] = np.float32(600.0)

    # Upper storey (layer 1) over x in [4, 30), y in [22, 32).
    floor_grid[1, 4:30, 22:32] = np.float32(128.0)
    free_grid[1, 4:30, 22:32] = np.float32(128.0)
    # Limit ground headroom under upper storey.
    free_grid[0, 4:30, 22:32] = np.float32(120.0)

    origin_xy = np.asarray([-64.0, -32.0], dtype=np.float32)
    origin_shift = np.asarray([16.0, -8.0], dtype=np.float32)
    hf_origin = (origin_xy - origin_shift + np.float32(0.5 * CELL)).astype(np.float32)

    def _pt(ix: float, iy: float, z: float) -> list[float]:
        return [float(hf_origin[0] + ix * CELL), float(hf_origin[1] + iy * CELL), z]

    centers = np.asarray(
        [
            _pt(6.0, 8.0, 0.0),  # 0: open ground
            _pt(10.0, 8.0, 0.0),  # 1: short open walk
            _pt(15.0, 8.0, STEP_HEIGHT - 2.0),  # 2: up stair step
            _pt(24.0, 8.0, 0.0),  # 3: across blocking wall
            _pt(32.0, 8.0, 0.0),  # 4: across low ceiling
            _pt(38.0, 8.0, -(FATAL_DROP + 32.0)),  # 5: into fatal drop pit
            _pt(21.0, 8.0, 0.0),  # 6: inside solid wall
            _pt(60.0, 8.0, 0.0),  # 7: out of bounds
            _pt(8.0, 27.0, 128.0),  # 8: upper storey start
            _pt(24.0, 27.0, 128.0),  # 9: upper storey end
            _pt(8.0, 27.0, 0.0),  # 10: ground under upper storey
            _pt(24.0, 27.0, 0.0),  # 11: ground under upper storey end
            _pt(18.0, 18.0, 0.0),  # 12: corner slide near wall end
            _pt(24.0, 18.0, 0.0),  # 13: past wall corner
        ],
        dtype=np.float32,
    )

    pairs: list[tuple[int, int, int]] = [
        (0, 1, 0),  # open short walk -> pass
        (0, 2, 0),  # step up within STEP_HEIGHT -> pass
        (2, 0, 0),  # step down -> pass
        (0, 3, 0),  # blocked by wall -> fail
        (3, 4, 0),  # blocked by low ceiling -> fail
        (4, 5, 0),  # fatal drop -> fail
        (6, 0, 0),  # starts in solid -> fail
        (0, 7, 0),  # ends out of bounds -> fail
        (8, 9, 0),  # upper storey walk -> pass
        (10, 11, 0),  # ground under upper storey -> pass
        (8, 11, 0),  # wrong storey height -> fail
        (12, 13, 0),  # corner slide -> exact parity check
        (0, 3, 1),  # ladder edge across wall -> always kept by _filter_hull_passable_links
        (0, 0, 0),  # zero-distance self link -> pass
    ]
    edge_src = np.asarray([p[0] for p in pairs], dtype=np.int32)
    edge_dst = np.asarray([p[1] for p in pairs], dtype=np.int32)
    edge_flags = np.asarray([p[2] for p in pairs], dtype=np.int16)

    hf_floors = np.where(np.isfinite(floor_grid), floor_grid, np.float32(-np.inf)).transpose(1, 2, 0)
    hf_free = np.where(np.isfinite(free_grid), free_grid, np.float32(0.0)).transpose(1, 2, 0)
    starts = centers[edge_src]
    ends = centers[edge_dst]
    dist_xy = np.linalg.norm(ends[:, :2] - starts[:, :2], axis=1)
    moves_all = np.maximum(
        (_LINK_PASS_SLACK * np.ceil(dist_xy / float(STRIDE)) + 2).astype(np.int32),
        np.int32(2),
    )

    max_strides = int(moves_all.max())
    ref_grid = (jnp.asarray(hf_floors), jnp.asarray(hf_free), jnp.asarray(hf_origin))
    expected = np.asarray(
        [
            bool(
                link_passable(
                    ref_grid,
                    jnp.asarray(starts[k]),
                    jnp.asarray(ends[k]),
                    jnp.float32(_STAND_CLEARANCE),
                    max_strides,
                    moves=jnp.int32(moves_all[k]),
                )
            )
            for k in range(len(pairs))
        ],
        dtype=np.bool_,
    )

    got_cpu = _filter_links_cpu_np(hf_floors, hf_free, hf_origin, starts, ends, moves_all)
    got_jax = _filter_links_jax(hf_floors, hf_free, hf_origin, starts, ends, moves_all)

    assert np.array_equal(got_cpu, expected)
    assert np.array_equal(got_jax, expected)
    # Sanity check that our fixture exercises both passing and failing links.
    assert bool(expected.any())
    assert bool((~expected).any())

    # Also verify moves=0 edge case on both paths.
    zero_moves = np.zeros_like(moves_all)
    expected_zero = np.asarray(
        [
            bool(
                link_passable(
                    ref_grid,
                    jnp.asarray(starts[k]),
                    jnp.asarray(ends[k]),
                    jnp.float32(_STAND_CLEARANCE),
                    1,
                    moves=jnp.int32(0),
                )
            )
            for k in range(len(pairs))
        ],
        dtype=np.bool_,
    )
    assert np.array_equal(_filter_links_cpu_np(hf_floors, hf_free, hf_origin, starts, ends, zero_moves), expected_zero)
    assert np.array_equal(_filter_links_jax(hf_floors, hf_free, hf_origin, starts, ends, zero_moves), expected_zero)

    # Verify full _filter_hull_passable_links preserves ladder edges and matches reference on non-ladder edges.
    got_full = _filter_hull_passable_links(
        centers,
        edge_src,
        edge_dst,
        edge_flags,
        ladder_flag=1,
        floor_grid=floor_grid,
        free_grid=free_grid,
        origin_xy=origin_xy,
        origin_shift=origin_shift,
        cell_size=CELL,
    )
    expected_full = np.where(edge_flags == 1, True, expected)
    assert np.array_equal(got_full, expected_full)


def _scalar_snap_area_centers_ref(
    centers: np.ndarray,
    *,
    floor_grid: np.ndarray,
    free_grid: np.ndarray,
    origin_xy: np.ndarray,
    origin_shift: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Scalar reference implementation for ``_snap_area_centers_to_standable``."""
    ref_out = centers.copy()
    non_standable = 0
    for i in range(ref_out.shape[0]):
        px, py, pz = float(ref_out[i, 0]), float(ref_out[i, 1]), float(ref_out[i, 2])
        ok0, _ = _hullfield_footprint_fits_np(
            px,
            py,
            pz,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=CELL,
        )
        if ok0:
            continue
        non_standable += 1
        found, sx, sy, sz = _snap_point_to_standable_np(
            px,
            py,
            pz,
            floor_grid=floor_grid,
            free_grid=free_grid,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=CELL,
        )
        if found:
            ref_out[i] = (np.float32(sx), np.float32(sy), np.float32(sz))
    return ref_out, non_standable


def test_snap_area_centers_to_standable_vectorized_matches_scalar_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vectorized initial standability check and snapping match scalar loop bit-exact and skip fitting areas."""
    nx, ny = 40, 32
    floor_grid = np.full((LAYERS, nx, ny), np.nan, dtype=np.float32)
    free_grid = np.full((LAYERS, nx, ny), np.nan, dtype=np.float32)

    # Layer 0: open ground at z=0 with headroom 256, plus a wall void and a low-ceiling strip.
    floor_grid[0, :, :] = np.float32(0.0)
    free_grid[0, :, :] = np.float32(256.0)
    floor_grid[0, 14:17, 6:20] = np.nan
    free_grid[0, 14:17, 6:20] = np.nan
    free_grid[0, 22:26, 6:20] = np.float32(_STAND_CLEARANCE - 8.0)

    # Step up within STEP_HEIGHT and a steeper ledge above STEP_HEIGHT.
    floor_grid[0, 6:11, 22:28] = np.float32(STEP_HEIGHT - 1.0)
    floor_grid[0, 28:34, 22:28] = np.float32(STEP_HEIGHT + 12.0)

    # Upper storey on layer 1 over x in [4, 24), y in [4, 14).
    floor_grid[1, 4:24, 4:14] = np.float32(128.0)
    free_grid[1, 4:24, 4:14] = np.float32(128.0)
    free_grid[0, 4:24, 4:14] = np.float32(120.0)

    origin_xy = np.asarray([-80.0, 48.0], dtype=np.float32)
    origin_shift = np.asarray([16.0, -32.0], dtype=np.float32)
    ox = float(origin_xy[0]) - float(origin_shift[0])
    oy = float(origin_xy[1]) - float(origin_shift[1])

    rng = np.random.default_rng(2026)
    rand_x = rng.uniform(ox - 24.0, ox + (nx + 1) * CELL, size=180)
    rand_y = rng.uniform(oy - 24.0, oy + (ny + 1) * CELL, size=180)
    rand_z = rng.choice(np.asarray([0.0, 128.0, -64.0, STEP_HEIGHT + 5.0], dtype=np.float64), size=180)
    explicit = np.asarray(
        [
            [ox + 8.5 * CELL, oy + 8.5 * CELL, 0.0],  # standable ground under upper storey
            [ox + 8.5 * CELL, oy + 8.5 * CELL, 128.0],  # standable upper storey
            [ox + 15.5 * CELL, oy + 12.5 * CELL, 0.0],  # inside wall void -> snaps out
            [ox + 24.0 * CELL, oy + 12.5 * CELL, 0.0],  # under low ceiling -> snaps out
            [ox - 40.0, oy - 40.0, 0.0],  # out of bounds
            [ox + 8.5 * CELL, oy + 8.5 * CELL, float("nan")],  # NaN z
        ],
        dtype=np.float32,
    )
    centers = np.vstack([explicit, np.stack([rand_x, rand_y, rand_z], axis=-1).astype(np.float32)])

    # Verify batch initial fit matches scalar _hullfield_footprint_fits_np bit-exact (with & without free_grid).
    for fg in (free_grid, None):
        got_fits = _hullfield_footprints_fit_batch_np(
            centers,
            floor_grid=floor_grid,
            free_grid=fg,
            origin_xy=origin_xy,
            origin_shift=origin_shift,
            cell_size=CELL,
        )
        expected_fits = np.asarray(
            [
                _hullfield_footprint_fits_np(
                    float(centers[i, 0]),
                    float(centers[i, 1]),
                    float(centers[i, 2]),
                    floor_grid=floor_grid,
                    free_grid=fg,
                    origin_xy=origin_xy,
                    origin_shift=origin_shift,
                    cell_size=CELL,
                )[0]
                for i in range(centers.shape[0])
            ],
            dtype=np.bool_,
        )
        assert np.array_equal(got_fits, expected_fits)
        assert bool(expected_fits.any())
        assert bool((~expected_fits).any())

    ref_out, expected_non_standable = _scalar_snap_area_centers_ref(
        centers,
        floor_grid=floor_grid,
        free_grid=free_grid,
        origin_xy=origin_xy,
        origin_shift=origin_shift,
    )

    snap_calls = 0
    orig_snap = map_bridge_hull_mod._snap_point_to_standable_np

    def _counting_snap(*args: object, **kwargs: object) -> tuple[bool, float, float, float]:
        nonlocal snap_calls
        snap_calls += 1
        return orig_snap(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(map_bridge_hull_mod, "_snap_point_to_standable_np", _counting_snap)
    got_out = _snap_area_centers_to_standable(
        centers,
        floor_grid=floor_grid,
        free_grid=free_grid,
        origin_xy=origin_xy,
        origin_shift=origin_shift,
        cell_size=CELL,
    )

    assert np.array_equal(got_out, ref_out, equal_nan=True)
    assert snap_calls == expected_non_standable
    assert snap_calls < centers.shape[0]
