"""Combat duel spawn repositioning, engagement area selection, and initial state randomization.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.ballistics import BallisticsTables, default_ballistics_tables
from mapgen.sim.core.exams_metrics import _COMBAT_MIN_DIST_XY
from mapgen.sim.core.movement import (
    CRAWL_LOWER_SECONDS,
    CROUCH_EYE_HEIGHT,
    MAX_PRONE_ENTER_PITCH,
    MAX_VIEW_PITCH,
    PRONE_EYE_HEIGHT,
    STAND_EYE_HEIGHT,
    WEAPON_RAISE_SECONDS,
    _sample_hullfield_floor,
    wrap_yaw,
)
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    MAX_SPARE_MAGS,
    STANCE_CROUCH,
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_NONE,
    TEAM_SECURITY,
    AgentState,
    SimConfig,
    SimState,
    SimStaticTables,
    init_spare_mags,
    is_packed_sight_table,
    lookup_sight_table,
    valid_mask,
)
from mapgen.sim.core.step import SimAction, _build_obs, idle_sim_action
from mapgen.sim.env_contract import PRNGKey
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH, STANCE_HEIGHTS, STEP_HEIGHT
from mapgen.sim.jaxsuppression import HOLD_SECONDS, MAX_LEVEL
from mapgen.sim.limits import MAX_CROUCH_SPEED, MAX_SPEED
from mapgen.sim.movement import PRONE_SPEED

_COMBAT_RECT_MARGIN: Final[float] = 16.0
_OFF_AXIS_MAX_PITCH_DEG: Final[float] = 85.0
_PITCH_STOP_DEG: Final[float] = 85.0
_LONG_RANGE_MIN_DIST: Final[float] = 900.0
_LONG_RANGE_MAX_DIST: Final[float] = 1600.0
_ELEVATED_MIN_DZ: Final[float] = 32.0
_LOW_AMMO_MAX_ROUNDS: Final[int] = 4
_DEFAULT_ENGAGEMENT_RANGE: Final[tuple[float, float]] = (200.0, 1600.0)
_DEFAULT_LONG_RANGE_PROB: Final[float] = 0.30
_DEFAULT_ELEVATED_PROB: Final[float] = 0.0
_DEFAULT_LOW_AMMO_PROB: Final[float] = 0.25
_SPARSE_ALL_PAIRS_LIMIT: Final[int] = 256
_Z_DISTANCE_WEIGHT: Final[float] = 2.0


def _sample_from_tier(key: PRNGKey, candidate_mask: jax.Array) -> jax.Array:
    """Sample one True index uniformly from the last axis of ``candidate_mask[..., N]``."""
    mask_b = candidate_mask.astype(jnp.bool_)
    n = int(mask_b.shape[-1])
    leading = mask_b.shape[:-1]
    flat_mask = mask_b.reshape((-1, n))
    cdf_dtype = jnp.int16 if n < 32767 else jnp.int32
    cdf = jnp.cumsum(flat_mask.astype(cdf_dtype), axis=-1)
    total = cdf[:, -1].astype(jnp.int32)
    safe_total = jnp.maximum(total, jnp.int32(1))
    u = jax.random.uniform(key, (int(flat_mask.shape[0]),), dtype=jnp.float32, minval=0.0, maxval=1.0)
    target = (
        jnp.minimum(
            jnp.floor(u * safe_total.astype(jnp.float32)).astype(jnp.int32),
            safe_total - jnp.int32(1),
        )
        + jnp.int32(1)
    ).astype(cdf_dtype)
    idx = jax.vmap(lambda row, t: jnp.searchsorted(row, t, side="left"))(cdf, target).astype(jnp.int32)
    idx = jnp.where(total > jnp.int32(0), jnp.clip(idx, 0, n - 1), jnp.int32(0))
    return idx.reshape(leading)


def _clamp_xy_to_rect(xy: jax.Array, rect: jax.Array) -> jax.Array:
    """Clamp ``xy[..., 2]`` inside ``rect[..., 4]`` (``[x0, y0, x1, y1]``) with margin when wide enough."""
    x0, y0, x1, y1 = rect[..., 0], rect[..., 1], rect[..., 2], rect[..., 3]
    margin = jnp.float32(_COMBAT_RECT_MARGIN)
    cx = jnp.float32(0.5) * (x0 + x1)
    cy = jnp.float32(0.5) * (y0 + y1)
    lo_x = jnp.where((x1 - x0) > jnp.float32(2.0) * margin, x0 + margin, cx)
    hi_x = jnp.where((x1 - x0) > jnp.float32(2.0) * margin, x1 - margin, cx)
    lo_y = jnp.where((y1 - y0) > jnp.float32(2.0) * margin, y0 + margin, cy)
    hi_y = jnp.where((y1 - y0) > jnp.float32(2.0) * margin, y1 - margin, cy)
    return jnp.stack(
        [jnp.clip(xy[..., 0], lo_x, hi_x), jnp.clip(xy[..., 1], lo_y, hi_y)],
        axis=-1,
    ).astype(jnp.float32)


def _mask_extra_routed_walk_dist(
    tables: SimStaticTables,
    walk_dist: jax.Array,
    area_valid: jax.Array,
) -> jax.Array:
    """Restrict sparse ``walk_dist`` (> 256 areas) to direct edges plus objective/spawn columns.

    Preserves combat start-position distances identically to maps built without extra
    routed order targets while leaving small all-pairs maps (``<= 256`` areas) untouched.
    """
    pair_batch = int(walk_dist.shape[0])
    col_cap = int(walk_dist.shape[-1])
    if col_cap == 0:
        return walk_dist

    num_areas_raw = tables.num_areas.astype(jnp.int32)
    num_areas_p = jnp.broadcast_to(num_areas_raw[None] if num_areas_raw.ndim == 0 else num_areas_raw, (pair_batch,))
    is_sparse = (num_areas_p > jnp.int32(_SPARSE_ALL_PAIRS_LIMIT))[:, None, None]

    walk_next_raw = tables.walk_next.astype(jnp.int32)
    walk_next_p = walk_next_raw[None, ...] if walk_next_raw.ndim == 2 else walk_next_raw
    if tables.walk_target_col is not None and tables.walk_target_areas is not None:
        wta = tables.walk_target_areas.astype(jnp.int32)
        col_ids_p = jnp.broadcast_to(wta[None, :] if wta.ndim == 1 else wta, (pair_batch, col_cap))
        direct_or_self = (col_ids_p[:, None, :] >= 0) & (walk_next_p == col_ids_p[:, None, :])
    else:
        col_ids_p = jnp.broadcast_to(jnp.arange(col_cap, dtype=jnp.int32)[None, :], (pair_batch, col_cap))
        direct_or_self = walk_next_p == col_ids_p[:, None, :]

    orig_target_col = jnp.zeros((pair_batch, col_cap), dtype=jnp.bool_)
    if tables.objective_area_idx is not None:
        obj_idx = tables.objective_area_idx.astype(jnp.int32)
        obj_p = obj_idx[None, :] if obj_idx.ndim == 1 else obj_idx
        orig_target_col = orig_target_col | jnp.any(obj_p[:, :, None] == col_ids_p[:, None, :], axis=1)

    if tables.spawn_zones is not None:
        sz = tables.spawn_zones.astype(jnp.float32)
        sz_p = sz[None, ...] if sz.ndim == 3 else sz
        pts = sz_p.reshape(pair_batch, -1, 3)
        centers_raw = tables.area_centers.astype(jnp.float32)
        centers_p = centers_raw[None, ...] if centers_raw.ndim == 2 else centers_raw
        diff = centers_p[:, None, :, :] - pts[:, :, None, :]
        d2 = (
            diff[..., 0] * diff[..., 0]
            + diff[..., 1] * diff[..., 1]
            + (jnp.float32(_Z_DISTANCE_WEIGHT) * diff[..., 2]) ** 2
        )
        valid_col = area_valid[:, None, :]
        nearest_spawn = jnp.argmin(jnp.where(valid_col, d2, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)
        orig_target_col = orig_target_col | jnp.any(nearest_spawn[:, :, None] == col_ids_p[:, None, :], axis=1)

    keep_entry = (~is_sparse) | direct_or_self | orig_target_col[:, None, :]
    return jnp.where(keep_entry, walk_dist, jnp.float32(jnp.inf)).astype(jnp.float32)


def _broadcast_area_tables(
    tables: SimStaticTables,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Return ``(centers[B,N,3], rects[B,N,4], walk_dist[1|B,N,N], valid[1|B,N], sight[1|B,N,N]_or_None)``.

    Single-map tables keep a leading axis of size 1 for the ``N x N`` matrices so
    engagement-area selection never materialises ``[B, N, N]`` copies on device.
    """
    centers_raw = tables.area_centers.astype(jnp.float32)
    rects_raw = tables.area_rects.astype(jnp.float32)
    walk_raw = tables.walk_dist.astype(jnp.float32)
    area_cap = int(centers_raw.shape[-2])
    valid_raw = valid_mask(tables.num_areas.astype(jnp.int32), area_cap)

    centers = (
        jnp.broadcast_to(centers_raw[None, ...], (batch_size, area_cap, 3)) if centers_raw.ndim == 2 else centers_raw
    )
    rects = jnp.broadcast_to(rects_raw[None, ...], (batch_size, area_cap, 4)) if rects_raw.ndim == 2 else rects_raw
    walk_dist = walk_raw[None, ...] if walk_raw.ndim == 2 else walk_raw
    area_valid = valid_raw[None, ...] if valid_raw.ndim == 1 else valid_raw
    walk_dist = _mask_extra_routed_walk_dist(tables, walk_dist, area_valid)
    if (
        tables.hull_grid is not None
        and tables.hull_free is not None
        and tables.hull_grid.ndim in (3, 4)
        and bool(jnp.issubdtype(tables.hull_grid.dtype, jnp.floating))
    ):
        c_check = centers_raw[None, ...] if centers_raw.ndim == 2 else centers_raw
        check_b = int(c_check.shape[0])
        standable, _ = _sample_hullfield_floor(
            tables.hull_grid,
            tables.hull_free,
            c_check[..., :2],
            c_check[..., 2],
            origin_xy=jnp.zeros((check_b, 2), dtype=jnp.float32),
            cell_size=float(CELL),
            body_radius=float(HULL_HALF_WIDTH),
            max_step_up=float(STEP_HEIGHT),
            body_height=jnp.full((check_b, area_cap), float(STANCE_HEIGHTS[0]), dtype=jnp.float32),
        )
        filtered = area_valid & standable
        area_valid = jnp.where(jnp.any(filtered, axis=-1, keepdims=True), filtered, area_valid)

    sight = tables.sight_table
    if sight is not None and sight.ndim == 2:
        sight_b: jax.Array | None = (
            sight[None, ...] if is_packed_sight_table(sight) else sight.astype(jnp.bool_)[None, ...]
        )
    elif sight is not None and sight.ndim == 3:
        sight_b = sight if is_packed_sight_table(sight) else sight.astype(jnp.bool_)
    else:
        sight_b = None
    return centers, rects, walk_dist, area_valid, sight_b


def _build_engagement_pair_masks(
    walk_dist: jax.Array,
    area_valid: jax.Array,
    sight_b: jax.Array | None,
    *,
    lo: float | jax.Array,
    hi: float | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build ``(pair_diff, pair_in_range, pair_vis_in_range, pair_occ_in_range, pair_vis_long)`` masks."""
    area_cap = int(area_valid.shape[-1])
    lo_f = jnp.asarray(lo, dtype=jnp.float32)
    hi_f = jnp.asarray(hi, dtype=jnp.float32)
    pair_valid = area_valid[:, :, None] & area_valid[:, None, :]
    eye = jnp.eye(area_cap, dtype=jnp.bool_)[None, :, :]
    pair_diff = pair_valid & (~eye) & jnp.isfinite(walk_dist)
    pair_in_range = pair_diff & (walk_dist >= lo_f) & (walk_dist <= hi_f)
    pair_vis_in_range = pair_in_range & sight_b if sight_b is not None else jnp.zeros_like(pair_in_range)
    pair_occ_in_range = pair_in_range & (~sight_b) if sight_b is not None else jnp.zeros_like(pair_in_range)
    long_lo = jnp.maximum(lo_f, jnp.float32(_LONG_RANGE_MIN_DIST))
    long_hi = jnp.minimum(hi_f, jnp.float32(_LONG_RANGE_MAX_DIST))
    pair_vis_long = (
        pair_vis_in_range & (long_lo <= long_hi) & (walk_dist >= long_lo) & (walk_dist <= long_hi)
        if sight_b is not None
        else jnp.zeros_like(pair_in_range)
    )
    return pair_diff, pair_in_range, pair_vis_in_range, pair_occ_in_range, pair_vis_long


def _extract_walk_target_areas(tables: SimStaticTables) -> jax.Array | None:
    """Return ``walk_target_areas[1|B, K]`` for compact walk tables, or ``None`` for dense tables."""
    if tables.walk_target_col is None or tables.walk_target_areas is None:
        return None
    wta = tables.walk_target_areas.astype(jnp.int32)
    return wta[None, ...] if wta.ndim == 1 else wta


def _resolve_pair_elev_mask(
    area_z: jax.Array | None,
    walk_target_areas: jax.Array | None,
    area_cap: int,
) -> jax.Array | None:
    """Return ``bool[1|B, N, N|K]`` mask where ``|z[row] - z[col]| >= _ELEVATED_MIN_DZ``, or ``None``."""
    if area_z is None:
        return None
    if walk_target_areas is None:
        col_z = area_z[:, None, :]
        row_z = area_z[:, :, None]
    else:
        safe_col_areas = jnp.clip(walk_target_areas, 0, area_cap - 1)
        b_eff = max(int(area_z.shape[0]), int(safe_col_areas.shape[0]))
        z_bc = jnp.broadcast_to(area_z, (b_eff, area_cap))
        col_bc = jnp.broadcast_to(safe_col_areas, (b_eff, int(safe_col_areas.shape[-1])))
        col_z = jnp.take_along_axis(z_bc, col_bc, axis=-1)[:, None, :]
        row_z = z_bc[:, :, None]
    return jnp.abs(row_z - col_z) >= jnp.float32(_ELEVATED_MIN_DZ)


def _resolve_row_elev_mask(
    ctrl_area: jax.Array,
    area_z: jax.Array | None,
    walk_target_areas: jax.Array | None,
    area_cap: int,
) -> jax.Array | None:
    """Return ``bool[B, N|K]`` mask where ``|z[ctrl] - z[col]| >= _ELEVATED_MIN_DZ``, or ``None``."""
    if area_z is None:
        return None
    batch_size = int(ctrl_area.shape[0])
    b_z = (
        jnp.zeros((batch_size,), dtype=jnp.int32)
        if int(area_z.shape[0]) == 1
        else jnp.arange(batch_size, dtype=jnp.int32)
    )
    ctrl_z = area_z[b_z, ctrl_area][:, None]
    if walk_target_areas is None:
        col_z_row = area_z[b_z, :]
    else:
        wta_b = (
            jnp.zeros((batch_size,), dtype=jnp.int32)
            if int(walk_target_areas.shape[0]) == 1
            else jnp.arange(batch_size, dtype=jnp.int32)
        )
        safe_col_areas = jnp.clip(walk_target_areas[wta_b, :], 0, area_cap - 1)
        col_z_row = area_z[b_z[:, None], safe_col_areas]
    return jnp.abs(ctrl_z - col_z_row) >= jnp.float32(_ELEVATED_MIN_DZ)


def _compute_ctrl_tier_masks(
    walk_dist: jax.Array,
    area_valid: jax.Array,
    sight_b: jax.Array | None,
    *,
    lo: float | jax.Array,
    hi: float | jax.Array,
    walk_target_areas: jax.Array | None = None,
    area_z: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute per-area ``(vis, long, elev, occ, t2, t3)`` ctrl tier masks in one fused pass."""
    area_cap = int(area_valid.shape[-1])
    lo_f, hi_f = jnp.asarray(lo, dtype=jnp.float32), jnp.asarray(hi, dtype=jnp.float32)
    idx = jnp.arange(area_cap, dtype=jnp.int32)
    if walk_target_areas is None:
        not_diag = (idx[:, None] != idx[None, :])[None, :, :]
        col_valid = area_valid[:, None, :]
        sight_eff: jax.Array | None = (
            lookup_sight_table(sight_b, idx[None, :, None], idx[None, None, :], area_cap=area_cap)
            if (sight_b is not None and is_packed_sight_table(sight_b))
            else sight_b
        )
    else:
        col_areas = walk_target_areas
        safe_col_areas = jnp.clip(col_areas, 0, area_cap - 1)
        col_valid = (
            (col_areas >= 0) & (col_areas < area_cap) & jnp.take_along_axis(area_valid, safe_col_areas, axis=-1)
        )[:, None, :]
        not_diag = idx[None, :, None] != col_areas[:, None, :]
        if sight_b is not None:
            b_eff = max(int(sight_b.shape[0]), int(safe_col_areas.shape[0]))
            col_bc = jnp.broadcast_to(safe_col_areas[:, None, :], (b_eff, area_cap, int(safe_col_areas.shape[-1])))
            if is_packed_sight_table(sight_b):
                sight_eff = lookup_sight_table(
                    jnp.broadcast_to(sight_b, (b_eff, area_cap, int(sight_b.shape[-1]))),
                    idx[None, :, None],
                    col_bc,
                    area_cap=area_cap,
                )
            else:
                sight_eff = jnp.take_along_axis(jnp.broadcast_to(sight_b, (b_eff, area_cap, area_cap)), col_bc, axis=2)
        else:
            sight_eff = None
    pair_diff = col_valid & not_diag & jnp.isfinite(walk_dist)
    pair_in_range = pair_diff & (walk_dist >= lo_f) & (walk_dist <= hi_f)
    bits = pair_diff.astype(jnp.uint8) | (pair_in_range.astype(jnp.uint8) << jnp.uint8(1))
    if sight_eff is not None:
        long_lo, long_hi = (
            jnp.maximum(lo_f, jnp.float32(_LONG_RANGE_MIN_DIST)),
            jnp.minimum(hi_f, jnp.float32(_LONG_RANGE_MAX_DIST)),
        )
        pair_vis = pair_in_range & sight_eff
        pair_long = pair_vis & (long_lo <= long_hi) & (walk_dist >= long_lo) & (walk_dist <= long_hi)
        bits = (
            bits
            | (pair_vis.astype(jnp.uint8) << jnp.uint8(2))
            | ((pair_in_range & (~sight_eff)).astype(jnp.uint8) << jnp.uint8(3))
            | (pair_long.astype(jnp.uint8) << jnp.uint8(4))
        )
        elev_mask = _resolve_pair_elev_mask(area_z, walk_target_areas, area_cap)
        if elev_mask is not None:
            bits = bits | ((pair_vis & elev_mask).astype(jnp.uint8) << jnp.uint8(5))
    row_bits = jnp.bitwise_or.reduce(bits, axis=2)
    ctrl_t3 = area_valid & ((row_bits & jnp.uint8(1)) != jnp.uint8(0))
    ctrl_t2 = area_valid & ((row_bits & jnp.uint8(2)) != jnp.uint8(0))
    zeros = jnp.zeros_like(area_valid)
    if sight_eff is None:
        return zeros, zeros, zeros, zeros, ctrl_t2, ctrl_t3
    return (
        area_valid & ((row_bits & jnp.uint8(4)) != jnp.uint8(0)),
        area_valid & ((row_bits & jnp.uint8(16)) != jnp.uint8(0)),
        area_valid & ((row_bits & jnp.uint8(32)) != jnp.uint8(0)) if area_z is not None else zeros,
        area_valid & ((row_bits & jnp.uint8(8)) != jnp.uint8(0)),
        ctrl_t2,
        ctrl_t3,
    )


def _build_enemy_row_masks(
    ctrl_area: jax.Array,
    walk_dist: jax.Array,
    area_valid: jax.Array,
    sight_b: jax.Array | None,
    *,
    lo: float | jax.Array,
    hi: float | jax.Array,
    walk_target_areas: jax.Array | None = None,
    area_z: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Slice ``[B, N|K]`` row masks for ``ctrl_area`` without materializing ``[1|B, N, N]`` intermediates."""
    batch_size = int(ctrl_area.shape[0])
    area_cap = int(area_valid.shape[-1])
    pair_batch = int(walk_dist.shape[0])
    b_pair = jnp.zeros((batch_size,), dtype=jnp.int32) if pair_batch == 1 else jnp.arange(batch_size, dtype=jnp.int32)
    walk_row = walk_dist[b_pair, ctrl_area, :]
    col_cap = int(walk_row.shape[-1])
    ctrl_valid = area_valid[b_pair, ctrl_area][:, None]
    lo_f, hi_f = jnp.asarray(lo, dtype=jnp.float32), jnp.asarray(hi, dtype=jnp.float32)

    if walk_target_areas is None:
        col_valid_b = jnp.broadcast_to(area_valid, (batch_size, area_cap))
        col_idx = jnp.arange(area_cap, dtype=jnp.int32)[None, :]
        not_self = col_idx != ctrl_area[:, None]
        if sight_b is not None:
            b_s = (
                jnp.zeros((batch_size,), dtype=jnp.int32)
                if int(sight_b.shape[0]) == 1
                else jnp.arange(batch_size, dtype=jnp.int32)
            )
            sight_row: jax.Array | None = (
                lookup_sight_table(sight_b, ctrl_area[:, None], col_idx, area_cap=area_cap, b_idx=b_s[:, None])
                if is_packed_sight_table(sight_b)
                else sight_b[b_s, ctrl_area, :]
            )
        else:
            sight_row = None
    else:
        b_wta = (
            jnp.zeros((batch_size,), dtype=jnp.int32)
            if int(walk_target_areas.shape[0]) == 1
            else jnp.arange(batch_size, dtype=jnp.int32)
        )
        col_areas = walk_target_areas[b_wta, :]
        safe_col_areas = jnp.clip(col_areas, 0, area_cap - 1)
        col_valid_b = (col_areas >= 0) & (col_areas < area_cap) & area_valid[b_pair[:, None], safe_col_areas]
        not_self = col_areas != ctrl_area[:, None]
        if sight_b is not None:
            b_s = (
                jnp.zeros((batch_size,), dtype=jnp.int32)
                if int(sight_b.shape[0]) == 1
                else jnp.arange(batch_size, dtype=jnp.int32)
            )
            sight_row = (
                lookup_sight_table(sight_b, ctrl_area[:, None], safe_col_areas, area_cap=area_cap, b_idx=b_s[:, None])
                if is_packed_sight_table(sight_b)
                else sight_b[b_s[:, None], ctrl_area[:, None], safe_col_areas]
            )
        else:
            sight_row = None

    e_t3 = ctrl_valid & col_valid_b & not_self & jnp.isfinite(walk_row)
    e_t2 = e_t3 & (walk_row >= lo_f) & (walk_row <= hi_f)
    zeros = jnp.zeros((batch_size, col_cap), dtype=jnp.bool_)
    if sight_row is not None:
        long_lo, long_hi = (
            jnp.maximum(lo_f, jnp.float32(_LONG_RANGE_MIN_DIST)),
            jnp.minimum(hi_f, jnp.float32(_LONG_RANGE_MAX_DIST)),
        )
        e_t1_vis = e_t2 & sight_row
        e_t1_occ = e_t2 & (~sight_row)
        e_t1_long = e_t1_vis & (long_lo <= long_hi) & (walk_row >= long_lo) & (walk_row <= long_hi)
        row_elev = _resolve_row_elev_mask(ctrl_area, area_z, walk_target_areas, area_cap)
        e_t1_elev = (e_t1_vis & row_elev) if row_elev is not None else zeros
    else:
        e_t1_vis, e_t1_long, e_t1_elev, e_t1_occ = zeros, zeros, zeros, zeros
    e_fallback = jnp.where(
        jnp.any(e_t2, axis=1, keepdims=True),
        e_t2,
        jnp.where(jnp.any(e_t3, axis=1, keepdims=True), e_t3, col_valid_b),
    )
    return e_t1_vis, e_t1_long, e_t1_elev, e_t1_occ, e_fallback


def _select_engagement_areas(
    key: PRNGKey,
    walk_dist: jax.Array,
    area_valid: jax.Array,
    sight_b: jax.Array | None,
    *,
    batch_size: int,
    lo: float | jax.Array,
    hi: float | jax.Array,
    occluded_prob: float | jax.Array = 0.25,
    long_range_prob: float | jax.Array = _DEFAULT_LONG_RANGE_PROB,
    elevated_prob: float | jax.Array = _DEFAULT_ELEVATED_PROB,
    force_occluded_mask: jax.Array | None = None,
    walk_target_areas: jax.Array | None = None,
    area_z: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Select ``(ctrl_area[B], enemy_area[B])`` in ``[lo, hi]`` mixing LOS, elevated, long-range, and occluded."""
    k_ctrl, k_enemy, k_occ, k_long = jax.random.split(key, 4)
    k_elev = jax.random.fold_in(key, 7)
    area_cap = int(area_valid.shape[-1])
    ctrl_t1_vis, ctrl_t1_long, ctrl_t1_elev, ctrl_t1_occ, ctrl_t2, ctrl_t3 = _compute_ctrl_tier_masks(
        walk_dist,
        area_valid,
        sight_b,
        lo=lo,
        hi=hi,
        walk_target_areas=walk_target_areas,
        area_z=area_z,
    )

    want_occ = jax.random.uniform(k_occ, (batch_size,), dtype=jnp.float32) < jnp.float32(occluded_prob)
    if force_occluded_mask is not None:
        want_occ = want_occ | force_occluded_mask
    want_elev = (~want_occ) & (
        jax.random.uniform(k_elev, (batch_size,), dtype=jnp.float32) < jnp.float32(elevated_prob)
    )
    want_long = (
        (~want_occ)
        & (~want_elev)
        & (jax.random.uniform(k_long, (batch_size,), dtype=jnp.float32) < jnp.float32(long_range_prob))
    )

    # Tier 1: anchor area with a visible (elevated, long-range, or occluded) partner in [lo, hi].
    # Tier 2: anchor area with any walkable partner in [lo, hi].
    # Tier 3: anchor area with any reachable other area.
    # Tier 4: any valid area.
    ctrl_fallback = jnp.where(
        jnp.any(ctrl_t2, axis=1, keepdims=True),
        ctrl_t2,
        jnp.where(jnp.any(ctrl_t3, axis=1, keepdims=True), ctrl_t3, area_valid),
    )
    ctrl_cand_vis = jnp.where(jnp.any(ctrl_t1_vis, axis=1, keepdims=True), ctrl_t1_vis, ctrl_fallback)
    ctrl_cand_long = jnp.where(jnp.any(ctrl_t1_long, axis=1, keepdims=True), ctrl_t1_long, ctrl_cand_vis)
    ctrl_cand_elev = jnp.where(jnp.any(ctrl_t1_elev, axis=1, keepdims=True), ctrl_t1_elev, ctrl_cand_vis)
    ctrl_cand_occ = jnp.where(jnp.any(ctrl_t1_occ, axis=1, keepdims=True), ctrl_t1_occ, ctrl_fallback)

    if int(area_valid.shape[0]) == 1:
        # Single-map fast path: build 4 CDF rows [4, N] instead of [B, N].
        cdf_dtype = jnp.int16 if area_cap < 32767 else jnp.int32
        cands_4n = jnp.stack([ctrl_cand_vis[0], ctrl_cand_long[0], ctrl_cand_elev[0], ctrl_cand_occ[0]], axis=0)
        cdf_4n = jnp.cumsum(cands_4n.astype(cdf_dtype), axis=-1)
        totals_4 = cdf_4n[:, -1].astype(jnp.int32)
        tier_id = jnp.where(
            want_occ,
            jnp.int32(3),
            jnp.where(want_elev, jnp.int32(2), jnp.where(want_long, jnp.int32(1), jnp.int32(0))),
        )
        lane_total = totals_4[tier_id]
        safe_total = jnp.maximum(lane_total, jnp.int32(1))
        u_ctrl = jax.random.uniform(k_ctrl, (batch_size,), dtype=jnp.float32, minval=0.0, maxval=1.0)
        target = (
            jnp.minimum(
                jnp.floor(u_ctrl * safe_total.astype(jnp.float32)).astype(jnp.int32),
                safe_total - jnp.int32(1),
            )
            + jnp.int32(1)
        ).astype(cdf_dtype)
        ctrl_idx = jax.vmap(lambda tid, t: jnp.searchsorted(cdf_4n[tid], t, side="left"))(tier_id, target).astype(
            jnp.int32
        )
        ctrl_area = jnp.where(lane_total > jnp.int32(0), jnp.clip(ctrl_idx, 0, area_cap - 1), jnp.int32(0))
    else:
        ctrl_cand_b = jnp.where(
            want_occ[:, None],
            ctrl_cand_occ,
            jnp.where(
                want_elev[:, None],
                ctrl_cand_elev,
                jnp.where(want_long[:, None], ctrl_cand_long, ctrl_cand_vis),
            ),
        )
        ctrl_area = _sample_from_tier(k_ctrl, ctrl_cand_b)

    e_t1_vis, e_t1_long, e_t1_elev, e_t1_occ, e_fallback = _build_enemy_row_masks(
        ctrl_area,
        walk_dist,
        area_valid,
        sight_b,
        lo=lo,
        hi=hi,
        walk_target_areas=walk_target_areas,
        area_z=area_z,
    )
    e_t1_vis_or_long = jnp.where(
        want_long[:, None] & jnp.any(e_t1_long, axis=1, keepdims=True),
        e_t1_long,
        e_t1_vis,
    )
    e_t1_vis_tier = jnp.where(
        want_elev[:, None] & jnp.any(e_t1_elev, axis=1, keepdims=True),
        e_t1_elev,
        e_t1_vis_or_long,
    )
    e_t1 = jnp.where(want_occ[:, None], e_t1_occ, e_t1_vis_tier)
    enemy_cand = jnp.where(jnp.any(e_t1, axis=1, keepdims=True), e_t1, e_fallback)
    enemy_pick = _sample_from_tier(k_enemy, enemy_cand)
    if walk_target_areas is not None:
        wta_batch = int(walk_target_areas.shape[0])
        b_wta = jnp.zeros((batch_size,), dtype=jnp.int32) if wta_batch == 1 else jnp.arange(batch_size, dtype=jnp.int32)
        mapped = walk_target_areas[b_wta, enemy_pick]
        enemy_area = jnp.where((mapped >= 0) & (mapped < area_cap), mapped, ctrl_area).astype(jnp.int32)
    else:
        enemy_area = enemy_pick
    return ctrl_area, enemy_area


def _select_scattered_enemy_areas(
    key: PRNGKey,
    ctrl_area: jax.Array,
    walk_dist: jax.Array,
    area_valid: jax.Array,
    sight_b: jax.Array | None,
    *,
    batch_size: int,
    num_agents: int,
    lo: float | jax.Array,
    hi: float | jax.Array,
    occluded_prob: float | jax.Array,
    long_range_prob: float | jax.Array,
    elevated_prob: float | jax.Array = _DEFAULT_ELEVATED_PROB,
    force_occluded_mask: jax.Array | None = None,
    walk_target_areas: jax.Array | None = None,
    area_z: jax.Array | None = None,
) -> jax.Array:
    """Sample an independent valid engagement area ``int32[B, A]`` for each agent slot relative to ``ctrl_area``."""
    k_occ, k_long, k_pick = jax.random.split(key, 3)
    k_elev = jax.random.fold_in(key, 7)
    area_cap = int(area_valid.shape[-1])
    e_t1_vis, e_t1_long, e_t1_elev, e_t1_occ, e_fallback = _build_enemy_row_masks(
        ctrl_area,
        walk_dist,
        area_valid,
        sight_b,
        lo=lo,
        hi=hi,
        walk_target_areas=walk_target_areas,
        area_z=area_z,
    )

    want_occ = jax.random.uniform(k_occ, (batch_size, num_agents), dtype=jnp.float32) < jnp.float32(occluded_prob)
    if force_occluded_mask is not None:
        want_occ = want_occ | force_occluded_mask[:, None]
    want_elev = (~want_occ) & (
        jax.random.uniform(k_elev, (batch_size, num_agents), dtype=jnp.float32) < jnp.float32(elevated_prob)
    )
    want_long = (
        (~want_occ)
        & (~want_elev)
        & (jax.random.uniform(k_long, (batch_size, num_agents), dtype=jnp.float32) < jnp.float32(long_range_prob))
    )
    cand_vis = jnp.where(jnp.any(e_t1_vis, axis=1, keepdims=True), e_t1_vis, e_fallback)
    cand_long = jnp.where(jnp.any(e_t1_long, axis=1, keepdims=True), e_t1_long, cand_vis)
    cand_elev = jnp.where(jnp.any(e_t1_elev, axis=1, keepdims=True), e_t1_elev, cand_vis)
    cand_occ = jnp.where(jnp.any(e_t1_occ, axis=1, keepdims=True), e_t1_occ, e_fallback)

    cdf_dtype = jnp.int16 if area_cap < 32767 else jnp.int32
    cands_b4n = jnp.stack([cand_vis, cand_long, cand_elev, cand_occ], axis=1)
    cdf_b4n = jnp.cumsum(cands_b4n.astype(cdf_dtype), axis=-1)
    totals_b4 = cdf_b4n[:, :, -1].astype(jnp.int32)

    tier_id = jnp.where(
        want_occ,
        jnp.int32(3),
        jnp.where(want_elev, jnp.int32(2), jnp.where(want_long, jnp.int32(1), jnp.int32(0))),
    )
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    slot_total = totals_b4[b_idx, tier_id]
    safe_total = jnp.maximum(slot_total, jnp.int32(1))
    u_pick = jax.random.uniform(k_pick, (batch_size, num_agents), dtype=jnp.float32, minval=0.0, maxval=1.0)
    target = (
        jnp.minimum(
            jnp.floor(u_pick * safe_total.astype(jnp.float32)).astype(jnp.int32),
            safe_total - jnp.int32(1),
        )
        + jnp.int32(1)
    ).astype(cdf_dtype)

    def _search_lane(cdf_4n: jax.Array, tids_a: jax.Array, targets_a: jax.Array) -> jax.Array:
        return jax.vmap(lambda tid, t: jnp.searchsorted(cdf_4n[tid], t, side="left"))(tids_a, targets_a)

    picked = jax.vmap(_search_lane)(cdf_b4n, tier_id, target).astype(jnp.int32)
    col_cap = int(walk_dist.shape[-1])
    picked_col = jnp.where(slot_total > jnp.int32(0), jnp.clip(picked, 0, col_cap - 1), jnp.int32(0)).astype(jnp.int32)
    if walk_target_areas is not None:
        wta_batch = int(walk_target_areas.shape[0])
        b_wta = jnp.zeros((batch_size,), dtype=jnp.int32) if wta_batch == 1 else jnp.arange(batch_size, dtype=jnp.int32)
        mapped = walk_target_areas[b_wta[:, None], picked_col]
        return jnp.where((mapped >= 0) & (mapped < area_cap), mapped, ctrl_area[:, None]).astype(jnp.int32)
    return picked_col


def _look_angles_toward(src_pos: jax.Array, dst_pos: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Compute ``(yaw_deg, pitch_deg)`` pointing from ``src_pos[..., 3]`` toward ``dst_pos[..., 3]``."""
    diff = dst_pos.astype(jnp.float32) - src_pos.astype(jnp.float32)
    dist_xy = jnp.maximum(jnp.hypot(diff[..., 0], diff[..., 1]), jnp.float32(_COMBAT_MIN_DIST_XY))
    yaw = wrap_yaw(jnp.rad2deg(jnp.arctan2(diff[..., 1], diff[..., 0])))
    pitch = jnp.clip(jnp.rad2deg(jnp.arctan2(diff[..., 2], dist_xy)), jnp.float32(-89.0), jnp.float32(89.0))
    return yaw.astype(jnp.float32), pitch.astype(jnp.float32)


def _sample_combat_view_angles(
    key: PRNGKey,
    state: SimState,
    new_pos: jax.Array,
    look_target: jax.Array,
    *,
    is_ctrl: jax.Array,
    active_duelists: jax.Array,
    aim_jitter_deg: float | jax.Array,
    off_axis_prob: float | jax.Array,
    pitch_stop_prob: float | jax.Array = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Compute initial ``(yaw, pitch)`` for duelists, applying off-axis and pitch-stop start diversity."""
    batch_size, num_agents = state.agents.alive.shape
    k_aim, k_off_m, k_off_y, k_off_p = jax.random.split(key, 4)
    base_yaw, base_pitch = _look_angles_toward(new_pos, look_target)
    jitter_f = jnp.asarray(aim_jitter_deg, dtype=jnp.float32)
    yaw_jit = (
        jax.random.uniform(
            k_aim,
            (batch_size, num_agents),
            dtype=jnp.float32,
            minval=-1.0,
            maxval=1.0,
        )
        * jitter_f
    )
    aligned_yaw = wrap_yaw(base_yaw + yaw_jit)
    is_off_axis = jax.random.uniform(k_off_m, (batch_size,), dtype=jnp.float32) < jnp.asarray(
        off_axis_prob, dtype=jnp.float32
    )
    rand_yaw = jax.random.uniform(k_off_y, (batch_size,), dtype=jnp.float32, minval=-180.0, maxval=180.0)
    rand_pitch = jax.random.uniform(
        k_off_p,
        (batch_size,),
        dtype=jnp.float32,
        minval=-_OFF_AXIS_MAX_PITCH_DEG,
        maxval=_OFF_AXIS_MAX_PITCH_DEG,
    )
    apply_off_axis = is_ctrl & is_off_axis[:, None]
    target_yaw = jnp.where(apply_off_axis, rand_yaw[:, None], aligned_yaw)
    target_pitch = jnp.where(apply_off_axis, rand_pitch[:, None], base_pitch)
    if isinstance(pitch_stop_prob, jax.Array) or pitch_stop_prob > 0.0:
        k_ps_m, k_ps_s = jax.random.split(jax.random.fold_in(key, 1), 2)
        is_pitch_stop = jax.random.uniform(k_ps_m, (batch_size,), dtype=jnp.float32) < jnp.asarray(
            pitch_stop_prob, dtype=jnp.float32
        )
        ps_sign = jnp.where(
            jax.random.uniform(k_ps_s, (batch_size,), dtype=jnp.float32) < jnp.float32(0.5),
            jnp.float32(-1.0),
            jnp.float32(1.0),
        )
        pitch_stop_val = ps_sign * jnp.float32(_PITCH_STOP_DEG)
        apply_pitch_stop = is_ctrl & is_pitch_stop[:, None]
        target_yaw = jnp.where(apply_pitch_stop, aligned_yaw, target_yaw)
        target_pitch = jnp.where(apply_pitch_stop, pitch_stop_val[:, None], target_pitch)
    new_yaw = jnp.where(active_duelists, target_yaw, state.agents.yaw).astype(jnp.float32)
    new_pitch = jnp.where(active_duelists, target_pitch, state.agents.pitch).astype(jnp.float32)
    return new_yaw, new_pitch


def _apply_low_ammo_reset(
    key: PRNGKey,
    state: SimState,
    is_ctrl: jax.Array,
    *,
    low_ammo_prob: float | jax.Array,
    tables: SimStaticTables | None = None,
) -> Any:
    """Randomly set controlled agent clip to low/empty ammo for ``low_ammo_prob`` of duels.

    Within low-ammo duels, 50% start with an empty active clip (``0`` rounds) and 50% start
    with ``[1, _LOW_AMMO_MAX_ROUNDS]`` rounds. Guarantees at least one filled spare magazine
    for low-ammo duels (even after uniform initial-state randomization may have drawn zero
    reserve ammo). Among empty-clip duels, 50% keep ``other_slot_clip`` loaded (rewarding a
    quick weapon swap) and 50% also clear ``other_slot_clip`` to ``0`` while preserving spare
    magazines and reserve ammo so reloading is required to shoot.
    """
    batch_size = int(state.agents.alive.shape[0])
    k_mask, k_empty, k_val, k_other = jax.random.split(key, 4)
    w = state.agents.weapon
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    num_weapons = int(wt.clip_size.shape[0])
    wid_safe = jnp.clip(w.weapon_id, 0, num_weapons - 1)
    clip_size = wt.clip_size[wid_safe].astype(jnp.int16)
    is_single = (
        jnp.zeros_like(w.weapon_id, dtype=jnp.bool_)
        if wt.single_round is None
        else wt.single_round[wid_safe].astype(jnp.bool_)
    )

    is_low_ammo = jax.random.uniform(k_mask, (batch_size,), dtype=jnp.float32) < jnp.float32(low_ammo_prob)
    is_empty_clip = jax.random.uniform(k_empty, (batch_size,), dtype=jnp.float32) < jnp.float32(0.5)
    nonzero_rounds = jax.random.randint(
        k_val,
        (batch_size,),
        1,
        _LOW_AMMO_MAX_ROUNDS + 1,
        dtype=jnp.int32,
    ).astype(jnp.int16)
    low_ammo_rounds = jnp.where(is_empty_clip, jnp.int16(0), nonzero_rounds)
    apply_low_ammo = is_ctrl & is_low_ammo[:, None]
    new_ammo_in_clip = jnp.where(
        apply_low_ammo,
        jnp.minimum(low_ammo_rounds[:, None], clip_size),
        w.ammo_in_clip,
    ).astype(jnp.int16)
    new_ammo_estimate = jnp.where(
        apply_low_ammo,
        new_ammo_in_clip.astype(jnp.float32),
        w.ammo_estimate,
    ).astype(jnp.float32)

    min_mag = jnp.maximum(clip_size, jnp.int16(1))
    needs_spare_mag = apply_low_ammo & (~is_single) & (jnp.max(w.spare_mags, axis=-1) <= jnp.int16(0))
    new_spare_mags = jnp.where(
        needs_spare_mag[..., None],
        w.spare_mags.at[..., 0].set(min_mag),
        w.spare_mags,
    ).astype(jnp.int16)
    reserve_after_mag = jnp.where(
        needs_spare_mag,
        jnp.sum(new_spare_mags.astype(jnp.int32), axis=-1).astype(jnp.int16),
        w.ammo_reserve,
    ).astype(jnp.int16)
    needs_single_res = apply_low_ammo & is_single & (w.ammo_reserve <= jnp.int16(0))
    new_ammo_reserve = jnp.where(needs_single_res, min_mag, reserve_after_mag).astype(jnp.int16)

    empty_other_slot = jax.random.uniform(k_other, (batch_size,), dtype=jnp.float32) < jnp.float32(0.5)
    clear_other_slot = apply_low_ammo & (new_ammo_in_clip == jnp.int16(0)) & empty_other_slot[:, None]
    new_other_slot_clip = jnp.where(
        clear_other_slot,
        jnp.int16(0),
        w.other_slot_clip,
    ).astype(jnp.int16)
    return w._replace(
        ammo_in_clip=new_ammo_in_clip,
        ammo_reserve=new_ammo_reserve,
        spare_mags=new_spare_mags,
        ammo_estimate=new_ammo_estimate,
        other_slot_clip=new_other_slot_clip,
    )


_MIN_RANDOM_HEALTH: Final[float] = 15.0
_CRAWL_WEAPON_LOWER_SPEED: Final[float] = 1.0


def _randomize_ctrl_weapon_state(
    key: PRNGKey,
    agents: AgentState,
    tables: SimStaticTables,
    *,
    is_ctrl: jax.Array,
    controlled_agent: int,
) -> Any:
    """Uniformly randomize controlled agent active slot (when secondary carried), clip, and reserve ammo."""
    b = int(agents.alive.shape[0])
    k_slot, k_clip, k_res = jax.random.split(key, 3)
    wt = tables.weapon_tables if isinstance(tables.weapon_tables, BallisticsTables) else default_ballistics_tables()
    num_weapons = int(wt.clip_size.shape[0])
    cur_slot = agents.weapon.slot[:, controlled_agent]
    cur_wid = agents.weapon.weapon_id[:, controlled_agent]
    if wt.slot_weapon_id is not None and int(wt.slot_weapon_id.shape[0]) >= 2:
        sec_wid = wt.slot_weapon_id[1].astype(jnp.int32)
        has_secondary = sec_wid >= jnp.int32(0)
        pick_sec = (jax.random.uniform(k_slot, (b,), dtype=jnp.float32) < jnp.float32(0.5)) & has_secondary
        ctrl_slot = jnp.where(pick_sec, jnp.int8(1), jnp.int8(0))
        ctrl_wid = jnp.where(pick_sec, jnp.broadcast_to(sec_wid, (b,)), cur_wid).astype(jnp.int32)
    else:
        ctrl_slot = cur_slot
        ctrl_wid = cur_wid

    wid_safe = jnp.clip(ctrl_wid, 0, num_weapons - 1)
    clip_size = wt.clip_size[wid_safe].astype(jnp.int32)
    u_clip = jax.random.uniform(k_clip, (b,), dtype=jnp.float32)
    rand_clip = jnp.clip(
        jnp.floor(u_clip * (clip_size + jnp.int32(1)).astype(jnp.float32)).astype(jnp.int32),
        jnp.int32(0),
        clip_size,
    ).astype(jnp.int16)

    cur_res = agents.weapon.ammo_reserve[:, controlled_agent].astype(jnp.int32)
    max_res = jnp.minimum(
        jnp.maximum(cur_res, jnp.int32(0)),
        jnp.int32(MAX_SPARE_MAGS) * jnp.maximum(clip_size, jnp.int32(1)),
    )
    u_res = jax.random.uniform(k_res, (b,), dtype=jnp.float32)
    rand_res_raw = jnp.clip(
        jnp.floor(u_res * (max_res + jnp.int32(1)).astype(jnp.float32)).astype(jnp.int32),
        jnp.int32(0),
        max_res,
    ).astype(jnp.int16)
    is_single = (
        jnp.zeros((b,), dtype=jnp.bool_) if wt.single_round is None else wt.single_round[wid_safe].astype(jnp.bool_)
    )
    rand_spares = jnp.where(
        is_single[:, None],
        jnp.zeros((b, MAX_SPARE_MAGS), dtype=jnp.int16),
        init_spare_mags(rand_res_raw, clip_size, max_mags=MAX_SPARE_MAGS),
    )
    rand_res = jnp.where(
        is_single,
        rand_res_raw,
        jnp.sum(rand_spares.astype(jnp.int32), axis=-1).astype(jnp.int16),
    ).astype(jnp.int16)
    ctrl_spread = wt.spread_hip[wid_safe].astype(jnp.float32)
    return agents.weapon._replace(
        slot=jnp.where(is_ctrl, ctrl_slot[:, None], agents.weapon.slot).astype(jnp.int8),
        weapon_id=jnp.where(is_ctrl, ctrl_wid[:, None], agents.weapon.weapon_id).astype(jnp.int32),
        ammo_in_clip=jnp.where(is_ctrl, rand_clip[:, None], agents.weapon.ammo_in_clip).astype(jnp.int16),
        ammo_reserve=jnp.where(is_ctrl, rand_res[:, None], agents.weapon.ammo_reserve).astype(jnp.int16),
        spare_mags=jnp.where(is_ctrl[..., None], rand_spares[:, None, :], agents.weapon.spare_mags).astype(jnp.int16),
        ammo_estimate=jnp.where(
            is_ctrl,
            rand_clip[:, None].astype(jnp.float32),
            agents.weapon.ammo_estimate,
        ).astype(jnp.float32),
        spread=jnp.where(is_ctrl, ctrl_spread[:, None], agents.weapon.spread).astype(jnp.float32),
    )


def _apply_uniform_initial_state_randomization(
    key: PRNGKey,
    agents: AgentState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    is_ctrl: jax.Array,
    controlled_agent: int,
) -> tuple[AgentState, jax.Array, jax.Array]:
    """Uniformly randomize the controlled agent's initial state within rule-valid bounds.

    Returns ``(updated_agents, ctrl_suppression[B], ctrl_suppression_hold[B])``.
    Pure JAX and branchless across lanes; preserves every game-rule invariant
    (prone pitch cap, stance speed caps, eye height, crouch fraction, crawling
    weapon-lowering timer, vitals bounds, and weapon/ammo consistency).
    """
    b = int(agents.alive.shape[0])
    k_stance, k_yaw, k_pitch, k_vdir, k_vspd, k_hp, k_stam, k_supp, k_weap = jax.random.split(key, 9)

    rand_stance = jax.random.randint(k_stance, (b,), 0, 3, dtype=jnp.int32).astype(jnp.int8)
    is_prone = rand_stance == jnp.int8(STANCE_PRONE)
    is_crouch = rand_stance == jnp.int8(STANCE_CROUCH)
    rand_eye_h = jnp.where(
        is_prone,
        jnp.float32(PRONE_EYE_HEIGHT),
        jnp.where(is_crouch, jnp.float32(CROUCH_EYE_HEIGHT), jnp.float32(STAND_EYE_HEIGHT)),
    ).astype(jnp.float32)
    rand_crouch_frac = jnp.where(is_crouch, jnp.float32(1.0), jnp.float32(0.0)).astype(jnp.float32)

    rand_yaw = wrap_yaw(jax.random.uniform(k_yaw, (b,), dtype=jnp.float32, minval=-180.0, maxval=180.0))
    raw_pitch = jax.random.uniform(k_pitch, (b,), dtype=jnp.float32, minval=-MAX_VIEW_PITCH, maxval=MAX_VIEW_PITCH)
    rand_pitch = jnp.where(is_prone, jnp.minimum(raw_pitch, jnp.float32(MAX_PRONE_ENTER_PITCH)), raw_pitch).astype(
        jnp.float32
    )

    speed_cap = jnp.where(
        is_prone,
        jnp.float32(PRONE_SPEED),
        jnp.where(is_crouch, jnp.float32(MAX_CROUCH_SPEED), jnp.float32(MAX_SPEED)),
    ).astype(jnp.float32)
    rand_speed = (jax.random.uniform(k_vspd, (b,), dtype=jnp.float32, minval=0.0, maxval=1.0) * speed_cap).astype(
        jnp.float32
    )
    vel_angle = jax.random.uniform(k_vdir, (b,), dtype=jnp.float32, minval=-jnp.pi, maxval=jnp.pi)
    dir_x, dir_y = jnp.cos(vel_angle).astype(jnp.float32), jnp.sin(vel_angle).astype(jnp.float32)
    ctrl_vel = jnp.stack([rand_speed * dir_x, rand_speed * dir_y, jnp.zeros((b,), dtype=jnp.float32)], axis=-1)
    ctrl_heading = jnp.where(
        (rand_speed > jnp.float32(1e-3))[:, None],
        jnp.stack([dir_x, dir_y], axis=-1),
        jnp.zeros((b, 2), dtype=jnp.float32),
    ).astype(jnp.float32)
    is_crawling = is_prone & (rand_speed > jnp.float32(_CRAWL_WEAPON_LOWER_SPEED))
    ctrl_weapon_ready = (
        jnp.where(is_crawling, jnp.float32(WEAPON_RAISE_SECONDS), jnp.float32(0.0)).astype(jnp.float32)
        if config.enable_weapon_lowering
        else jnp.zeros((b,), dtype=jnp.float32)
    )
    ctrl_crawl_time = jnp.where(is_crawling, jnp.float32(CRAWL_LOWER_SECONDS), jnp.float32(0.0)).astype(jnp.float32)

    rand_health = jax.random.uniform(
        k_hp, (b,), dtype=jnp.float32, minval=_MIN_RANDOM_HEALTH, maxval=float(FULL_HEALTH)
    )
    ctrl_stam_max = agents.motor.stamina_max[:, controlled_agent].astype(jnp.float32)
    rand_stamina = (jax.random.uniform(k_stam, (b,), dtype=jnp.float32, minval=0.0, maxval=1.0) * ctrl_stam_max).astype(
        jnp.float32
    )
    rand_supp = jax.random.uniform(k_supp, (b,), dtype=jnp.float32, minval=0.0, maxval=float(MAX_LEVEL))
    rand_supp_hold = jnp.where(rand_supp > jnp.float32(0.0), jnp.float32(HOLD_SECONDS), jnp.float32(0.0)).astype(
        jnp.float32
    )

    new_motor = agents.motor._replace(
        eye_height=jnp.where(is_ctrl, rand_eye_h[:, None], agents.motor.eye_height).astype(jnp.float32),
        crouch_frac=jnp.where(is_ctrl, rand_crouch_frac[:, None], agents.motor.crouch_frac).astype(jnp.float32),
        stance_from=jnp.where(is_ctrl, rand_stance[:, None], agents.motor.stance_from).astype(jnp.int8),
        prone_yaw=jnp.where(is_ctrl & is_prone[:, None], rand_yaw[:, None], agents.motor.prone_yaw).astype(jnp.float32),
        crawl_time=jnp.where(is_ctrl, ctrl_crawl_time[:, None], agents.motor.crawl_time).astype(jnp.float32),
        heading=jnp.where(is_ctrl[..., None], ctrl_heading[:, None, :], agents.motor.heading).astype(jnp.float32),
        weapon_ready_timer=jnp.where(is_ctrl, ctrl_weapon_ready[:, None], agents.motor.weapon_ready_timer).astype(
            jnp.float32
        ),
    )
    new_weapon = _randomize_ctrl_weapon_state(
        k_weap, agents, tables, is_ctrl=is_ctrl, controlled_agent=controlled_agent
    )
    updated_agents = agents._replace(
        vel=jnp.where(is_ctrl[..., None], ctrl_vel[:, None, :], agents.vel).astype(jnp.float32),
        yaw=jnp.where(is_ctrl, rand_yaw[:, None], agents.yaw).astype(jnp.float32),
        pitch=jnp.where(is_ctrl, rand_pitch[:, None], agents.pitch).astype(jnp.float32),
        stance=jnp.where(is_ctrl, rand_stance[:, None], agents.stance).astype(jnp.int8),
        health=jnp.where(is_ctrl, rand_health[:, None], agents.health).astype(jnp.float32),
        stamina=jnp.where(is_ctrl, rand_stamina[:, None], agents.stamina).astype(jnp.float32),
        motor=new_motor,
        weapon=new_weapon,
    )
    return updated_agents, rand_supp, rand_supp_hold


def _refresh_combat_perception(
    k_perc: PRNGKey,
    state: SimState,
    agents: AgentState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    is_ctrl: jax.Array,
    rand_supp: jax.Array | None,
    rand_supp_hold: jax.Array | None,
    scripted_viewer_mask: jax.Array | None = None,
) -> Any:
    """Recompute tick-0 perception for repositioned duelists and apply optional suppression."""
    clean_perc = state.perception._replace(
        sight_matrix=jnp.zeros_like(state.perception.sight_matrix),
        held_look_ttl=jnp.zeros_like(state.perception.held_look_ttl),
        last_seen_pos=jnp.zeros_like(state.perception.last_seen_pos),
        last_seen_tick=jnp.full_like(state.perception.last_seen_tick, jnp.int32(-1)),
    )
    perc = step_perception(
        k_perc,
        agents,
        clean_perc,
        state.world,
        tables,
        config,
        tick=state.tick,
        ray_refresh_stride=1,
        gear=state.gear,
        scripted_viewer_mask=scripted_viewer_mask,
    )
    if rand_supp is not None and rand_supp_hold is not None:
        perc = perc._replace(
            suppression=jnp.where(is_ctrl, rand_supp[:, None], perc.suppression).astype(jnp.float32),
            suppression_hold_timer=jnp.where(is_ctrl, rand_supp_hold[:, None], perc.suppression_hold_timer).astype(
                jnp.float32
            ),
        )
    return perc


def _select_combat_team_masks(
    key: PRNGKey,
    raw_ally: jax.Array,
    raw_enemy: jax.Array,
    *,
    num_allies: int | jax.Array | None,
    num_enemies: int | jax.Array | None,
    randomize_team_sizes: bool | jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Select active ``(keep_ally[B, A], keep_enemy[B, A])`` masks, optionally sampling team sizes per lane."""
    ally_rank = jnp.cumsum(raw_ally.astype(jnp.int32), axis=1)
    enemy_rank = jnp.cumsum(raw_enemy.astype(jnp.int32), axis=1)
    if num_allies is None:
        fixed_ally = raw_ally
    else:
        na_i = jnp.asarray(num_allies, dtype=jnp.int32)
        fixed_ally = raw_ally & jnp.where(na_i >= jnp.int32(0), ally_rank <= na_i, jnp.bool_(True))
    if num_enemies is None:
        fixed_enemy = raw_enemy
    else:
        ne_i = jnp.asarray(num_enemies, dtype=jnp.int32)
        fixed_enemy = raw_enemy & jnp.where(ne_i >= jnp.int32(0), enemy_rank <= ne_i, jnp.bool_(True))
    if not isinstance(randomize_team_sizes, jax.Array) and not randomize_team_sizes:
        return fixed_ally, fixed_enemy

    batch_size = int(raw_ally.shape[0])
    k_ally, k_enemy = jax.random.split(jax.random.fold_in(key, 3), 2)
    avail_allies = jnp.sum(raw_ally.astype(jnp.int32), axis=1)
    avail_enemies = jnp.sum(raw_enemy.astype(jnp.int32), axis=1)
    if num_allies is None:
        max_allies = avail_allies
    else:
        na_i = jnp.asarray(num_allies, dtype=jnp.int32)
        max_allies = jnp.where(na_i >= jnp.int32(0), jnp.minimum(avail_allies, na_i), avail_allies)
    if num_enemies is None:
        max_enemies = avail_enemies
    else:
        ne_i = jnp.asarray(num_enemies, dtype=jnp.int32)
        max_enemies = jnp.where(ne_i >= jnp.int32(0), jnp.minimum(avail_enemies, ne_i), avail_enemies)

    u_ally = jax.random.uniform(k_ally, (batch_size,), dtype=jnp.float32, minval=0.0, maxval=1.0)
    lane_allies = jnp.clip(
        jnp.floor(u_ally * (max_allies + jnp.int32(1)).astype(jnp.float32)).astype(jnp.int32),
        jnp.int32(0),
        max_allies,
    )
    min_enemies = jnp.minimum(jnp.int32(1), max_enemies)
    span_enemies = jnp.maximum(max_enemies - min_enemies + jnp.int32(1), jnp.int32(1))
    u_enemy = jax.random.uniform(k_enemy, (batch_size,), dtype=jnp.float32, minval=0.0, maxval=1.0)
    lane_enemies = jnp.clip(
        min_enemies + jnp.floor(u_enemy * span_enemies.astype(jnp.float32)).astype(jnp.int32),
        min_enemies,
        max_enemies,
    )
    rand_ally = raw_ally & (ally_rank <= lane_allies[:, None])
    rand_enemy = raw_enemy & (enemy_rank <= lane_enemies[:, None])
    if isinstance(randomize_team_sizes, jax.Array):
        use_rand = randomize_team_sizes.astype(jnp.bool_)
        return jnp.where(use_rand, rand_ally, fixed_ally), jnp.where(use_rand, rand_enemy, fixed_enemy)
    return rand_ally, rand_enemy


def _compute_lane_delay_ticks_np(batch_size: int, max_contact_delay_ticks: int) -> np.ndarray:
    """Return stratified uniform per-lane contact delay ticks in ``[0, max_contact_delay_ticks]``."""
    if max_contact_delay_ticks <= 0:
        return np.zeros((batch_size,), dtype=np.int32)
    if batch_size <= 1:
        return np.full((batch_size,), max_contact_delay_ticks, dtype=np.int32)
    return (
        (np.arange(batch_size, dtype=np.int32) * np.int32(max_contact_delay_ticks)) // np.int32(batch_size - 1)
    ).astype(np.int32)


def _compute_lane_delay_ticks_jax(batch_size: int, max_contact_delay_ticks: int | jax.Array) -> jax.Array:
    """Pure-JAX stratified uniform per-lane contact delay ticks in ``[0, max_contact_delay_ticks]``."""
    delay = jnp.maximum(jnp.asarray(max_contact_delay_ticks, dtype=jnp.int32), jnp.int32(0))
    if batch_size <= 1:
        return jnp.full((batch_size,), delay, dtype=jnp.int32)
    return ((jnp.arange(batch_size, dtype=jnp.int32) * delay) // jnp.int32(batch_size - 1)).astype(jnp.int32)


def _mask_sim_action_idle(action: SimAction, idle_mask: jax.Array) -> SimAction:
    """Replace per-agent leaves of ``action`` with idle actions where ``idle_mask[B, A]`` is True."""
    batch_size, num_agents = idle_mask.shape
    idle = idle_sim_action(batch_size, num_agents)

    def _pick(idle_leaf: jax.Array, act_leaf: jax.Array) -> jax.Array:
        expanded = idle_mask.reshape((batch_size, num_agents) + (1,) * (act_leaf.ndim - 2))
        return jnp.where(expanded, idle_leaf, act_leaf)

    def _mask_opt(opt: jax.Array | None) -> jax.Array | None:
        return None if opt is None else jnp.where(idle_mask, jnp.zeros_like(opt), opt)

    idle_ord = idle.ordnance._replace(hold_cook=None, throw_underhand=None, immediate_throw=None)
    act_ord = action.ordnance._replace(hold_cook=None, throw_underhand=None, immediate_throw=None)
    core = jax.tree.map(
        _pick,
        idle._replace(ordnance=idle_ord, pickup=None, gear_toggles=None),
        action._replace(ordnance=act_ord, pickup=None, gear_toggles=None),
    )
    ordnance = core.ordnance._replace(
        hold_cook=_mask_opt(action.ordnance.hold_cook),
        throw_underhand=_mask_opt(action.ordnance.throw_underhand),
        immediate_throw=_mask_opt(action.ordnance.immediate_throw),
    )
    pickup = _mask_opt(action.pickup)
    gear_toggles = (
        None
        if action.gear_toggles is None
        else jnp.where(idle_mask[..., None], jnp.zeros_like(action.gear_toggles), action.gear_toggles)
    )
    return core._replace(ordnance=ordnance, pickup=pickup, gear_toggles=gear_toggles)


def _apply_contact_delay_hold(
    state: SimState,
    sim_action: SimAction,
    *,
    controlled_agent: int,
    lane_delay_ticks: jax.Array,
) -> SimAction:
    """Mask enemy NPC actions to idle while ``tick < lane_delay_ticks`` and no enemy sees the controlled team."""
    agents = state.agents
    ctrl_team = agents.team[:, controlled_agent : controlled_agent + 1]
    is_enemy = (agents.team != ctrl_team) & (agents.team != jnp.int8(TEAM_NONE))
    live_ctrl_team = (
        agents.active_mask & agents.alive & (agents.team == ctrl_team) & (agents.team != jnp.int8(TEAM_NONE))
    )
    live_enemy = agents.active_mask & agents.alive & is_enemy
    enemy_sees_ctrl = jnp.any(
        state.perception.sight_matrix & live_enemy[:, :, None] & live_ctrl_team[:, None, :],
        axis=(1, 2),
    )
    hold_lane = (state.tick < lane_delay_ticks) & (~enemy_sees_ctrl)
    return _mask_sim_action_idle(sim_action, hold_lane[:, None] & is_enemy)


def _place_combat_enemies(
    key: PRNGKey,
    *,
    ctrl_area: jax.Array,
    enemy_area: jax.Array,
    is_enemy: jax.Array,
    centers: jax.Array,
    rects: jax.Array,
    walk_dist: jax.Array,
    area_valid: jax.Array,
    sight_b: jax.Array | None,
    jitter_xy: jax.Array,
    lo: float | jax.Array,
    hi: float | jax.Array,
    occluded_prob: float | jax.Array,
    long_range_prob: float | jax.Array,
    elevated_prob: float | jax.Array = _DEFAULT_ELEVATED_PROB,
    scatter_enemies: bool | jax.Array,
    force_occluded_mask: jax.Array | None,
    walk_target_areas: jax.Array | None = None,
    area_z: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(enemy_pos[B, A, 3], enemy_area_ba[B, A], ctrl_look_target[B, 3])``."""
    batch_size, num_agents = is_enemy.shape
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)

    def _scatter_branch() -> tuple[jax.Array, jax.Array, jax.Array]:
        enemy_areas_sc = _select_scattered_enemy_areas(
            jax.random.fold_in(key, 4),
            ctrl_area,
            walk_dist,
            area_valid,
            sight_b,
            batch_size=batch_size,
            num_agents=num_agents,
            lo=lo,
            hi=hi,
            occluded_prob=occluded_prob,
            long_range_prob=long_range_prob,
            elevated_prob=elevated_prob,
            force_occluded_mask=force_occluded_mask,
            walk_target_areas=walk_target_areas,
            area_z=area_z,
        )
        enemy_centers_ba = centers[b_idx[:, None], enemy_areas_sc, :]
        enemy_rects_ba = rects[b_idx[:, None], enemy_areas_sc, :]
        enemy_xy_sc = _clamp_xy_to_rect(enemy_centers_ba[..., :2] + jitter_xy, enemy_rects_ba)
        enemy_pos_sc = jnp.concatenate([enemy_xy_sc, enemy_centers_ba[..., 2:3]], axis=-1).astype(jnp.float32)
        first_enemy_idx = jnp.argmax(is_enemy, axis=1)
        ctrl_look_sc = enemy_centers_ba[b_idx, first_enemy_idx, :].astype(jnp.float32)
        return enemy_pos_sc, enemy_areas_sc.astype(jnp.int32), ctrl_look_sc

    def _shared_branch() -> tuple[jax.Array, jax.Array, jax.Array]:
        enemy_center = centers[b_idx, enemy_area, :].astype(jnp.float32)
        enemy_rect = rects[b_idx, enemy_area, :]
        enemy_xy = _clamp_xy_to_rect(enemy_center[:, None, :2] + jitter_xy, enemy_rect[:, None, :])
        enemy_pos = jnp.concatenate(
            [enemy_xy, jnp.broadcast_to(enemy_center[:, None, 2:3], (batch_size, num_agents, 1))], axis=-1
        ).astype(jnp.float32)
        enemy_area_ba = jnp.broadcast_to(enemy_area[:, None], (batch_size, num_agents)).astype(jnp.int32)
        return enemy_pos, enemy_area_ba, enemy_center

    if isinstance(scatter_enemies, jax.Array):
        return jax.lax.cond(scatter_enemies.astype(jnp.bool_), _scatter_branch, _shared_branch)
    if scatter_enemies:
        return _scatter_branch()
    return _shared_branch()


def _promote_spare_allies_to_enemies(
    team: jax.Array,
    ctrl_team: jax.Array,
    raw_ally: jax.Array,
    raw_enemy: jax.Array,
    *,
    num_allies: int | jax.Array | None,
    num_enemies: int | jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Promote excess unused ally slots to enemy team when compact ``caps.agents`` needs more enemies."""
    num_agents = int(team.shape[1])
    enemy_team = jnp.where(
        ctrl_team == jnp.int8(TEAM_SECURITY),
        jnp.int8(TEAM_INSURGENT),
        jnp.int8(TEAM_SECURITY),
    )
    req_enemies_cap = jnp.int32(0) if num_enemies is None else jnp.maximum(jnp.asarray(num_enemies, dtype=jnp.int32), 0)
    req_allies_cap = (
        jnp.int32(num_agents)
        if num_allies is None
        else jnp.where(
            jnp.asarray(num_allies, dtype=jnp.int32) >= jnp.int32(0),
            jnp.asarray(num_allies, dtype=jnp.int32),
            jnp.int32(num_agents),
        )
    )
    avail_enemies = jnp.sum(raw_enemy.astype(jnp.int32), axis=1, keepdims=True)
    need_extra = jnp.maximum(req_enemies_cap - avail_enemies, jnp.int32(0))
    spare_ally = raw_ally & (jnp.cumsum(raw_ally.astype(jnp.int32), axis=1) > req_allies_cap)
    promote = spare_ally & (jnp.cumsum(spare_ally.astype(jnp.int32), axis=1) <= need_extra)
    return jnp.where(promote, enemy_team, team).astype(jnp.int8), raw_ally & (~promote), raw_enemy | promote


def _maybe_randomize_initial_state(
    key: PRNGKey,
    agents: AgentState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    is_ctrl: jax.Array,
    controlled_agent: int,
    randomize_initial_state: bool | jax.Array,
) -> tuple[AgentState, jax.Array | None, jax.Array | None]:
    """Optionally apply uniform initial-state randomization (supporting traced ``jax.Array`` flags)."""
    if not isinstance(randomize_initial_state, jax.Array) and not randomize_initial_state:
        return agents, None, None
    rand_agents, r_supp, r_supp_hold = _apply_uniform_initial_state_randomization(
        jax.random.fold_in(key, 2),
        agents,
        tables,
        config,
        is_ctrl=is_ctrl,
        controlled_agent=controlled_agent,
    )
    if isinstance(randomize_initial_state, jax.Array):
        use_rand = randomize_initial_state.astype(jnp.bool_)
        return (
            jax.tree.map(lambda r, b: jnp.where(use_rand, r, b), rand_agents, agents),
            jnp.where(use_rand, r_supp, jnp.zeros_like(r_supp)),
            jnp.where(use_rand, r_supp_hold, jnp.zeros_like(r_supp_hold)),
        )
    return rand_agents, r_supp, r_supp_hold


def _reposition_for_combat(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    controlled_agent: int,
    lo: float | jax.Array,
    hi: float | jax.Array,
    aim_jitter_deg: float | jax.Array,
    enemy_spawn_jitter: float | jax.Array,
    max_ticks: int | jax.Array,
    num_allies: int | jax.Array | None = 0,
    num_enemies: int | jax.Array | None = 1,
    off_axis_prob: float | jax.Array = 0.5,
    occluded_prob: float | jax.Array = 0.25,
    low_ammo_prob: float | jax.Array = _DEFAULT_LOW_AMMO_PROB,
    long_range_prob: float | jax.Array = _DEFAULT_LONG_RANGE_PROB,
    elevated_prob: float | jax.Array = _DEFAULT_ELEVATED_PROB,
    pitch_stop_prob: float | jax.Array = 0.0,
    randomize_initial_state: bool | jax.Array = False,
    randomize_team_sizes: bool | jax.Array = False,
    scatter_enemies: bool | jax.Array = False,
    force_occluded_mask: jax.Array | None = None,
    compute_obs: bool = True,
    scripted_viewer_mask: jax.Array | None = None,
    control_full_team: bool = False,
) -> tuple[SimState, jax.Array]:
    """Reposition active duelists to walkable engagement-range areas and refresh tick-0 perception."""
    batch_size, num_agents = state.agents.alive.shape
    k_areas, k_jit, k_view, k_ammo, k_perc = jax.random.split(key, 5)

    centers, rects, walk_dist, area_valid, sight_b = _broadcast_area_tables(tables, batch_size)
    area_z = centers[: int(area_valid.shape[0]), :, 2]
    walk_target_areas = _extract_walk_target_areas(tables)
    ctrl_area, enemy_area = _select_engagement_areas(
        k_areas,
        walk_dist,
        area_valid,
        sight_b,
        batch_size=batch_size,
        lo=lo,
        hi=hi,
        occluded_prob=occluded_prob,
        long_range_prob=long_range_prob,
        elevated_prob=elevated_prob,
        force_occluded_mask=force_occluded_mask,
        walk_target_areas=walk_target_areas,
        area_z=area_z,
    )
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    ctrl_center = centers[b_idx, ctrl_area, :]
    ctrl_rect = rects[b_idx, ctrl_area, :]

    ctrl_team = state.agents.team[:, controlled_agent : controlled_agent + 1]
    raw_ctrl_team = state.agents.active_mask & (state.agents.team == ctrl_team) & (state.agents.team != TEAM_NONE)
    raw_enemy = state.agents.active_mask & (state.agents.team != ctrl_team) & (state.agents.team != TEAM_NONE)

    agent_idx = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    is_ctrl = raw_ctrl_team & (agent_idx == jnp.int32(controlled_agent))
    new_team, raw_ally, raw_enemy = _promote_spare_allies_to_enemies(
        state.agents.team,
        ctrl_team,
        raw_ctrl_team & (~is_ctrl),
        raw_enemy,
        num_allies=num_allies,
        num_enemies=num_enemies,
    )
    keep_ally, keep_enemy = _select_combat_team_masks(
        key,
        raw_ally,
        raw_enemy,
        num_allies=num_allies,
        num_enemies=num_enemies,
        randomize_team_sizes=randomize_team_sizes,
    )

    is_ctrl_team = is_ctrl | keep_ally
    is_enemy = keep_enemy
    keep_mask = is_ctrl_team | is_enemy

    new_active_mask = state.agents.active_mask & keep_mask
    new_alive = state.agents.alive & keep_mask
    new_health = jnp.where(keep_mask, state.agents.health, jnp.float32(0.0)).astype(jnp.float32)

    jitter_xy = jax.random.uniform(
        k_jit,
        (batch_size, num_agents, 2),
        dtype=jnp.float32,
        minval=-enemy_spawn_jitter,
        maxval=enemy_spawn_jitter,
    )
    ctrl_xy = _clamp_xy_to_rect(ctrl_center[:, None, :2] + jitter_xy, ctrl_rect[:, None, :])
    ctrl_pos = jnp.concatenate(
        [ctrl_xy, jnp.broadcast_to(ctrl_center[:, None, 2:3], (batch_size, num_agents, 1))], axis=-1
    )
    enemy_pos, enemy_area_ba, ctrl_look_target = _place_combat_enemies(
        key,
        ctrl_area=ctrl_area,
        enemy_area=enemy_area,
        is_enemy=is_enemy,
        centers=centers,
        rects=rects,
        walk_dist=walk_dist,
        area_valid=area_valid,
        sight_b=sight_b,
        jitter_xy=jitter_xy,
        lo=lo,
        hi=hi,
        occluded_prob=occluded_prob,
        long_range_prob=long_range_prob,
        elevated_prob=elevated_prob,
        scatter_enemies=scatter_enemies,
        force_occluded_mask=force_occluded_mask,
        walk_target_areas=walk_target_areas,
        area_z=area_z,
    )

    new_pos = jnp.where(
        is_ctrl_team[..., None],
        ctrl_pos,
        jnp.where(is_enemy[..., None], enemy_pos, state.agents.pos),
    ).astype(jnp.float32)
    new_area = jnp.where(
        is_ctrl_team,
        ctrl_area[:, None],
        jnp.where(is_enemy, enemy_area_ba, state.agents.area_idx),
    ).astype(jnp.int32)
    if (
        tables.hull_grid is not None
        and tables.hull_free is not None
        and tables.hull_grid.ndim in (3, 4)
        and bool(jnp.issubdtype(tables.hull_grid.dtype, jnp.floating))
    ):
        safe_area = jnp.clip(new_area, 0, int(centers.shape[-2]) - 1)
        fallback_pos = centers[b_idx[:, None], safe_area, :]
        body_h_stand = jnp.full((batch_size, num_agents), float(STANCE_HEIGHTS[0]), dtype=jnp.float32)
        origin_zero = jnp.zeros((batch_size, 2), dtype=jnp.float32)
        fits_pos, sup_z = _sample_hullfield_floor(
            tables.hull_grid,
            tables.hull_free,
            new_pos[..., :2],
            new_pos[..., 2],
            origin_xy=origin_zero,
            cell_size=float(CELL),
            body_radius=float(HULL_HALF_WIDTH),
            max_step_up=float(STEP_HEIGHT),
            body_height=body_h_stand,
        )
        fits_settled, _ = _sample_hullfield_floor(
            tables.hull_grid,
            tables.hull_free,
            new_pos[..., :2],
            sup_z,
            origin_xy=origin_zero,
            cell_size=float(CELL),
            body_radius=float(HULL_HALF_WIDTH),
            max_step_up=float(STEP_HEIGHT),
            body_height=body_h_stand,
        )
        snapped_pos = jnp.concatenate([new_pos[..., :2], sup_z[..., None]], axis=-1)
        new_pos = jnp.where(
            (keep_mask & (~(fits_pos & fits_settled)))[..., None],
            fallback_pos,
            jnp.where(keep_mask[..., None], snapped_pos, new_pos),
        ).astype(jnp.float32)

    eff_ctrl = is_ctrl_team if control_full_team else is_ctrl
    eff_scripted_mask = (~is_ctrl_team) if control_full_team else scripted_viewer_mask
    look_target = jnp.where(is_ctrl_team[..., None], ctrl_look_target[:, None, :], ctrl_center[:, None, :])
    new_yaw, new_pitch = _sample_combat_view_angles(
        k_view,
        state,
        new_pos,
        look_target,
        is_ctrl=eff_ctrl,
        active_duelists=keep_mask,
        aim_jitter_deg=aim_jitter_deg,
        off_axis_prob=off_axis_prob,
        pitch_stop_prob=pitch_stop_prob,
    )
    agents = state.agents._replace(
        pos=new_pos,
        vel=jnp.zeros_like(state.agents.vel),
        yaw=new_yaw,
        pitch=new_pitch,
        health=new_health,
        alive=new_alive,
        area_idx=new_area,
        team=new_team,
        active_mask=new_active_mask,
    )
    agents, rand_supp, rand_supp_hold = _maybe_randomize_initial_state(
        key,
        agents,
        tables,
        config,
        is_ctrl=eff_ctrl,
        controlled_agent=controlled_agent,
        randomize_initial_state=randomize_initial_state,
    )
    new_weapon = _apply_low_ammo_reset(
        k_ammo,
        state._replace(agents=agents),
        eff_ctrl,
        low_ammo_prob=low_ammo_prob,
        tables=tables,
    )
    agents = agents._replace(weapon=new_weapon)
    perc = _refresh_combat_perception(
        k_perc,
        state,
        agents,
        tables,
        config,
        is_ctrl=eff_ctrl,
        rand_supp=rand_supp,
        rand_supp_hold=rand_supp_hold,
        scripted_viewer_mask=eff_scripted_mask,
    )
    eff_scripted = state.scripted_viewer_mask if eff_scripted_mask is None else eff_scripted_mask
    new_state = state._replace(agents=agents, perception=perc, scripted_viewer_mask=eff_scripted)
    obs = (
        _build_obs(new_state, config, max_ticks=max_ticks, tables=tables)
        if compute_obs
        else jnp.zeros((batch_size, num_agents, 0), dtype=jnp.float32)
    )
    return new_state, obs
