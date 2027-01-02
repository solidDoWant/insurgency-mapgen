"""Fused Pallas-Triton GPU kernel for ``mapgen.sim.core.step_waypoints`` with CPU interpret support.

Accelerates ``advance_waypoint_state`` (and therefore ``_update_step_waypoints`` inside
``sim_step``) by fusing stage objective lookup, objective-area goal resolution (skipping
the full ``area_cap`` nearest-area scan whenever ``objective_area_idx`` is valid),
objective-zone membership, ``walk_next`` hop lookup, ``area_centers`` distance & segment
reach hysteresis, and one-shot stuck-waypoint recovery into a single Pallas-Triton kernel
over flattened ``N = B * A`` agents in blocks of ``WAYPOINT_PALLAS_BLOCK_SIZE = 128``.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from mapgen.sim.core.movement_pallas import _any_lane_triton, _compiler_params
from mapgen.sim.core.objectives import DEFAULT_ZONE_RADIUS
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import NO_INDEX, AgentState, SimStaticTables

WAYPOINT_PALLAS_BLOCK_SIZE: Final[int] = 128
_Z_DISTANCE_WEIGHT: Final[float] = 2.0
_WAYPOINT_REACH_RADIUS: Final[float] = 24.0
_WAYPOINT_MAX_Z_DIFF: Final[float] = 96.0
_WAYPOINT_MAX_XY_DIST: Final[float] = 600.0
_WAYPOINT_SEGMENT_MAX_XY_STEP: Final[float] = 128.0
_WAYPOINT_STUCK_MIN_PROGRESS: Final[float] = 48.0
_WAYPOINT_STUCK_MIN_Z_PROGRESS: Final[float] = 72.0
_WAYPOINT_STUCK_TICKS: Final[int] = 40
_WAYPOINT_STUCK_RECOVERED: Final[int] = -1


@dataclass(frozen=True, slots=True)
class _WaypointKernelCfg:
    total_agents: int
    num_agents: int
    num_stages: int
    zone_cols: int
    area_cap: int
    walk_rows: int
    walk_cols: int
    obj_area_idx_stages: int
    obj_mask_stages: int
    obj_mask_cap: int
    batched_zones: bool
    batched_centers: bool
    batched_walk_next: bool
    has_walk_target_col: bool
    batched_walk_target_col: bool
    batched_num_areas: bool
    has_obj_area_idx: bool
    batched_obj_area_idx: bool
    has_obj_mask: bool
    batched_obj_mask: bool
    has_prev_pos: bool


def supports_pallas_waypoints(tables: SimStaticTables | None) -> bool:
    """Return ``True`` when ``tables`` has non-empty nav and objective-zone tables."""
    if (
        tables is None
        or tables.objective_zones is None
        or tables.objective_zones.ndim not in (2, 3)
        or int(tables.objective_zones.shape[-2]) == 0
        or tables.area_centers.ndim not in (2, 3)
        or int(tables.area_centers.shape[-2]) == 0
        or tables.walk_next.ndim not in (2, 3)
    ):
        return False
    walk_rows = int(tables.walk_next.shape[-2])
    walk_cols = int(tables.walk_next.shape[-1])
    if walk_rows <= 0 or walk_cols <= 0:
        return False
    if tables.walk_target_col is None:
        return walk_rows == walk_cols
    area_cap = int(tables.area_centers.shape[-2])
    return tables.walk_target_col.ndim in (1, 2) and int(tables.walk_target_col.shape[-1]) == area_cap


def resolve_waypoints_use_pallas(
    tables: SimStaticTables | None,
    *,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> bool:
    """Resolve Pallas dispatch for ``advance_waypoint_state`` with strict erroring on explicit ``use_pallas=True``."""
    supported = supports_pallas_waypoints(tables)
    if use_pallas is False:
        return False
    if use_pallas is True or pallas_interpret:
        if not supported:
            raise ValueError(
                "use_pallas=True requires SimStaticTables with non-empty objective_zones, area_centers, and walk_next."
            )
        if not pallas_interpret and not pallas_triton_available():
            raise ValueError(
                "use_pallas=True requested on a backend without Pallas-Triton GPU support "
                "(pass pallas_interpret=True to run in CPU interpret mode)."
            )
        return True
    return supported and (not bool(jax.config.jax_disable_jit)) and pallas_triton_available()


def _triton_fallback_goal_area(
    centers_ref: Any,
    *,
    ox: jax.Array,
    oy: jax.Array,
    oz: jax.Array,
    n_areas: jax.Array,
    b_idx: jax.Array,
    need_fb: jax.Array,
    cfg: _WaypointKernelCfg,
    load_fn: Any,
) -> jax.Array:
    """Scan ``0..area_cap-1`` for Z-weighted nearest valid nav area when ``objective_area_idx`` is absent/invalid."""
    zero = jnp.float32(0.0)
    zw = jnp.float32(_Z_DISTANCE_WEIGHT)
    init = (
        jnp.full((WAYPOINT_PALLAS_BLOCK_SIZE,), jnp.float32(jnp.inf), dtype=jnp.float32),
        jnp.full((WAYPOINT_PALLAS_BLOCK_SIZE,), jnp.int32(NO_INDEX), dtype=jnp.int32),
        jnp.zeros((WAYPOINT_PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
    )

    def body(a: jax.Array, carry: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        best_d2, best_a, has_any = carry
        a_valid = need_fb & (a < n_areas)
        row = (
            b_idx * jnp.int32(cfg.area_cap) + a
            if cfg.batched_centers
            else jnp.broadcast_to(a, (WAYPOINT_PALLAS_BLOCK_SIZE,))
        )
        cx = load_fn(centers_ref.at[row, 0], mask=a_valid, other=zero)
        cy = load_fn(centers_ref.at[row, 1], mask=a_valid, other=zero)
        cz = load_fn(centers_ref.at[row, 2], mask=a_valid, other=zero)
        dx = ox - cx
        dy = oy - cy
        dz = zw * (oz - cz)
        d2 = dx * dx + dy * dy + dz * dz
        better = a_valid & ((~has_any) | (d2 < best_d2))
        return (
            jnp.where(better, d2, best_d2),
            jnp.where(better, a, best_a),
            has_any | a_valid,
        )

    _, best_area, _ = jax.lax.fori_loop(jnp.int32(0), jnp.int32(cfg.area_cap), body, init)
    return best_area


def _triton_resolve_goal_area(
    centers_ref: Any,
    obj_area_idx_ref: Any,
    *,
    safe_stage: jax.Array,
    safe_ox: jax.Array,
    safe_oy: jax.Array,
    safe_oz: jax.Array,
    n_areas: jax.Array,
    b_idx: jax.Array,
    in_bounds: jax.Array,
    live: jax.Array,
    cfg: _WaypointKernelCfg,
    load_fn: Any,
) -> jax.Array:
    """Resolve stage objective nav area index with fast precomputed lookup and conditional fallback scan."""
    i32_zero = jnp.int32(0)
    no_idx = jnp.full((WAYPOINT_PALLAS_BLOCK_SIZE,), jnp.int32(NO_INDEX), dtype=jnp.int32)
    if cfg.has_obj_area_idx:
        o_stage = jnp.clip(safe_stage, i32_zero, jnp.int32(cfg.obj_area_idx_stages - 1))
        o_row = b_idx * jnp.int32(cfg.obj_area_idx_stages) + o_stage if cfg.batched_obj_area_idx else o_stage
        pre_goal = load_fn(obj_area_idx_ref.at[o_row], mask=in_bounds, other=jnp.int32(NO_INDEX))
        pre_ok = (pre_goal >= i32_zero) & (pre_goal < jnp.int32(cfg.area_cap))
        need_fb = live & (~pre_ok)
        fb_goal = jax.lax.cond(
            _any_lane_triton(need_fb),
            lambda: _triton_fallback_goal_area(
                centers_ref,
                ox=safe_ox,
                oy=safe_oy,
                oz=safe_oz,
                n_areas=n_areas,
                b_idx=b_idx,
                need_fb=need_fb,
                cfg=cfg,
                load_fn=load_fn,
            ),
            lambda: no_idx,
        )
        return jnp.where(pre_ok, pre_goal, fb_goal)
    return jax.lax.cond(
        _any_lane_triton(live),
        lambda: _triton_fallback_goal_area(
            centers_ref,
            ox=safe_ox,
            oy=safe_oy,
            oz=safe_oz,
            n_areas=n_areas,
            b_idx=b_idx,
            need_fb=live,
            cfg=cfg,
            load_fn=load_fn,
        ),
        lambda: no_idx,
    )


def _triton_in_obj_zone(
    obj_mask_ref: Any,
    stage_has_mask_ref: Any,
    *,
    px: jax.Array,
    py: jax.Array,
    pz: jax.Array,
    safe_ox: jax.Array,
    safe_oy: jax.Array,
    safe_oz: jax.Array,
    zone_r: jax.Array,
    has_obj: jax.Array,
    stage_i: jax.Array,
    cur_area: jax.Array,
    b_idx: jax.Array,
    in_bounds: jax.Array,
    cfg: _WaypointKernelCfg,
    load_fn: Any,
) -> jax.Array:
    """Compute per-agent ``in_obj_zone`` matching ``agents_in_objective_zone``."""
    dx = px - safe_ox
    dy = py - safe_oy
    dz = pz - safe_oz
    dist_to_obj = jnp.sqrt(jnp.maximum(dx * dx + dy * dy + dz * dz, jnp.float32(0.0)))
    sphere_in_zone = has_obj & (dist_to_obj <= zone_r)
    if not cfg.has_obj_mask:
        return sphere_in_zone

    m_stage = jnp.clip(stage_i, jnp.int32(0), jnp.int32(cfg.obj_mask_stages - 1))
    m_row = b_idx * jnp.int32(cfg.obj_mask_stages) + m_stage if cfg.batched_obj_mask else m_stage
    has_stage_mask = load_fn(stage_has_mask_ref.at[m_row], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
    area_valid = (cur_area >= jnp.int32(0)) & (cur_area < jnp.int32(cfg.obj_mask_cap))
    safe_area = jnp.clip(cur_area, jnp.int32(0), jnp.int32(cfg.obj_mask_cap - 1))
    mask_load = in_bounds & has_obj & has_stage_mask & area_valid
    area_hit = load_fn(obj_mask_ref.at[m_row, safe_area], mask=mask_load, other=jnp.uint8(0)) != jnp.uint8(0)
    area_in_zone = has_obj & area_valid & area_hit
    return jnp.where(has_stage_mask, area_in_zone, sphere_in_zone)


def _triton_segment_reach_xy(
    pos_xyz: tuple[jax.Array, jax.Array, jax.Array],
    prev_xyz: tuple[jax.Array, jax.Array, jax.Array],
    prev_cxy: tuple[jax.Array, jax.Array],
    d_xy: jax.Array,
) -> jax.Array:
    """Compute 2D XY distance from ``prev_cxy`` to segment ``prev_xyz -> pos_xyz`` (point-only on teleports)."""
    px, py, pz = pos_xyz
    ppx, ppy, ppz = prev_xyz
    pcx, pcy = prev_cxy
    zero = jnp.float32(0.0)
    seg_x = px - ppx
    seg_y = py - ppy
    seg_len2 = seg_x * seg_x + seg_y * seg_y
    seg_dz = jnp.abs(pz - ppz)
    prev_finite = jnp.isfinite(ppx) & jnp.isfinite(ppy) & jnp.isfinite(ppz)
    seg_valid = (
        prev_finite
        & (seg_len2 > jnp.float32(1e-6))
        & (seg_len2 <= jnp.float32(_WAYPOINT_SEGMENT_MAX_XY_STEP * _WAYPOINT_SEGMENT_MAX_XY_STEP))
        & (seg_dz <= jnp.float32(_WAYPOINT_MAX_Z_DIFF))
    )
    ap_x = pcx - ppx
    ap_y = pcy - ppy
    t = jnp.clip(
        (ap_x * seg_x + ap_y * seg_y) / jnp.maximum(seg_len2, jnp.float32(1e-6)),
        zero,
        jnp.float32(1.0),
    )
    cdx = pcx - (ppx + t * seg_x)
    cdy = pcy - (ppy + t * seg_y)
    seg_d_xy = jnp.sqrt(jnp.maximum(cdx * cdx + cdy * cdy, zero))
    return jnp.where(seg_valid, seg_d_xy, d_xy)


def _triton_apply_stuck_recovery(
    *,
    pos_xyz: tuple[jax.Array, jax.Array, jax.Array],
    anchor_prev: tuple[jax.Array, jax.Array, jax.Array],
    prev_stuck: jax.Array,
    cur_area: jax.Array,
    area_cap: int,
    prev_wp: jax.Array,
    fresh_wp: jax.Array,
    need_new: jax.Array,
    live: jax.Array,
    reset: jax.Array,
    in_obj_zone: jax.Array,
    moving: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Apply XY/Z progress tracking and one-shot stuck-waypoint recovery in registers."""
    px, py, pz = pos_xyz
    ax_prev, ay_prev, az_prev = anchor_prev
    zero = jnp.float32(0.0)
    i32_zero = jnp.int32(0)

    anchor_valid = jnp.isfinite(ax_prev) & jnp.isfinite(ay_prev) & jnp.isfinite(az_prev)
    adx = px - ax_prev
    ady = py - ay_prev
    anchor_d_xy = jnp.sqrt(jnp.maximum(adx * adx + ady * ady, zero))
    made_progress = anchor_valid & (
        (anchor_d_xy >= jnp.float32(_WAYPOINT_STUCK_MIN_PROGRESS))
        | (jnp.abs(pz - az_prev) >= jnp.float32(_WAYPOINT_STUCK_MIN_Z_PROGRESS))
    )

    already_recovered = prev_stuck < i32_zero
    clear_recovered = (~live) | reset | (~anchor_valid) | made_progress
    still_recovered = already_recovered & (~clear_recovered)

    paused = in_obj_zone | (~moving)
    can_count = (
        live & (~need_new) & (~still_recovered) & (~paused) & (~made_progress) & anchor_valid & (prev_wp != cur_area)
    )
    cand_stuck = jnp.where(can_count, jnp.maximum(prev_stuck, i32_zero) + jnp.int32(1), i32_zero)
    stuck_trigger = can_count & (cand_stuck >= jnp.int32(_WAYPOINT_STUCK_TICKS))

    cur_area_valid = (cur_area >= i32_zero) & (cur_area < jnp.int32(area_cap))
    recover_wp = jnp.where(cur_area_valid, cur_area, fresh_wp)
    next_wp = jnp.where(stuck_trigger, recover_wp, jnp.where(need_new, fresh_wp, prev_wp))
    next_wp = jnp.where(live, next_wp, jnp.int32(NO_INDEX))

    next_stuck = jnp.where(stuck_trigger | still_recovered, jnp.int32(_WAYPOINT_STUCK_RECOVERED), cand_stuck)
    keep_anchor = (can_count & (~stuck_trigger)) | still_recovered
    return (
        next_wp,
        jnp.where(keep_anchor, ax_prev, px),
        jnp.where(keep_anchor, ay_prev, py),
        jnp.where(keep_anchor, az_prev, pz),
        next_stuck,
    )


def _triton_load_fresh_wp(
    walk_next_ref: Any,
    walk_target_col_ref: Any,
    *,
    cur_area: jax.Array,
    goal_area: jax.Array,
    n_areas: jax.Array,
    b_idx: jax.Array,
    live: jax.Array,
    cfg: _WaypointKernelCfg,
    load_fn: Any,
) -> jax.Array:
    """Load fresh next-hop waypoint index from dense or compact ``walk_next_ref``."""
    i32_zero = jnp.int32(0)
    goal_limit = cfg.area_cap if cfg.has_walk_target_col else cfg.walk_cols
    safe_cur = jnp.clip(cur_area, i32_zero, jnp.int32(cfg.walk_rows - 1))
    safe_goal = jnp.clip(goal_area, i32_zero, jnp.int32(goal_limit - 1))
    wn_row = b_idx * jnp.int32(cfg.walk_rows) + safe_cur if cfg.batched_walk_next else safe_cur
    fresh_load = (
        live
        & (cur_area >= i32_zero)
        & (cur_area < jnp.int32(cfg.walk_rows))
        & (goal_area >= i32_zero)
        & (goal_area < jnp.int32(goal_limit))
    )
    if cfg.has_walk_target_col:
        wtc_idx = b_idx * jnp.int32(cfg.area_cap) + safe_goal if cfg.batched_walk_target_col else safe_goal
        col = load_fn(walk_target_col_ref.at[wtc_idx], mask=fresh_load, other=jnp.int32(NO_INDEX))
        col_ok = fresh_load & (col >= i32_zero) & (col < jnp.int32(cfg.walk_cols))
        safe_col = jnp.clip(col, i32_zero, jnp.int32(cfg.walk_cols - 1))
        same_area = fresh_load & (cur_area == goal_area) & (cur_area < n_areas)
        raw_fresh = load_fn(walk_next_ref.at[wn_row, safe_col], mask=col_ok, other=jnp.int32(NO_INDEX))
        fresh_raw = jnp.where(same_area, cur_area, jnp.where(col_ok, raw_fresh, jnp.int32(NO_INDEX)))
    else:
        fresh_raw = load_fn(walk_next_ref.at[wn_row, safe_goal], mask=fresh_load, other=jnp.int32(NO_INDEX))
    return jnp.where(
        fresh_load & (fresh_raw >= i32_zero) & (fresh_raw < jnp.int32(cfg.area_cap)),
        fresh_raw,
        jnp.int32(NO_INDEX),
    )


def _make_advance_waypoint_kernel(cfg: _WaypointKernelCfg, *, load_fn: Any, store_fn: Any) -> Any:
    """Create the fused Pallas-Triton kernel for ``advance_waypoint_state``."""

    def kernel(  # noqa: PLR0917
        pos_ref: Any,
        prev_pos_ref: Any,
        area_idx_ref: Any,
        wp_idx_ref: Any,
        anchor_ref: Any,
        stuck_ref: Any,
        live_base_ref: Any,
        reset_ref: Any,
        moving_ref: Any,
        stage_ref: Any,
        zones_ref: Any,
        centers_ref: Any,
        walk_next_ref: Any,
        walk_target_col_ref: Any,
        num_areas_ref: Any,
        obj_area_idx_ref: Any,
        obj_mask_ref: Any,
        stage_has_mask_ref: Any,
        out_wp_ref: Any,
        out_ax_ref: Any,
        out_ay_ref: Any,
        out_az_ref: Any,
        out_stuck_ref: Any,
    ) -> None:
        bid = pl.program_id(0)
        idx = bid * jnp.int32(WAYPOINT_PALLAS_BLOCK_SIZE) + jnp.arange(WAYPOINT_PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(cfg.total_agents)
        safe_idx = jnp.where(in_bounds, idx, jnp.int32(0))
        b_idx = safe_idx // jnp.int32(cfg.num_agents)
        zero = jnp.float32(0.0)
        i32_zero = jnp.int32(0)

        px, py, pz = (load_fn(pos_ref.at[safe_idx, c], mask=in_bounds, other=zero) for c in range(3))
        cur_area = load_fn(area_idx_ref.at[safe_idx], mask=in_bounds, other=jnp.int32(NO_INDEX))
        raw_prev_wp = load_fn(wp_idx_ref.at[safe_idx], mask=in_bounds, other=jnp.int32(NO_INDEX))
        ax_prev, ay_prev, az_prev = (load_fn(anchor_ref.at[safe_idx, c], mask=in_bounds, other=zero) for c in range(3))
        prev_stuck = load_fn(stuck_ref.at[safe_idx], mask=in_bounds, other=i32_zero)
        live_base = in_bounds & (
            load_fn(live_base_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
        )
        reset = in_bounds & (load_fn(reset_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        moving = in_bounds & (load_fn(moving_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(1)) != jnp.uint8(0))

        stage_i = load_fn(stage_ref.at[b_idx], mask=in_bounds, other=i32_zero)
        safe_stage = jnp.clip(stage_i, i32_zero, jnp.int32(cfg.num_stages - 1))
        z_row = b_idx * jnp.int32(cfg.num_stages) + safe_stage if cfg.batched_zones else safe_stage
        ox, oy, oz = (load_fn(zones_ref.at[z_row, c], mask=in_bounds, other=zero) for c in range(3))
        zone_r = (
            load_fn(zones_ref.at[z_row, 3], mask=in_bounds, other=jnp.float32(DEFAULT_ZONE_RADIUS))
            if cfg.zone_cols >= 4
            else jnp.full((WAYPOINT_PALLAS_BLOCK_SIZE,), jnp.float32(DEFAULT_ZONE_RADIUS), dtype=jnp.float32)
        )
        has_obj = in_bounds & jnp.isfinite(ox) & jnp.isfinite(oy) & jnp.isfinite(oz)
        safe_ox, safe_oy, safe_oz = (jnp.where(has_obj, v, zero) for v in (ox, oy, oz))
        live = live_base & has_obj

        n_areas_idx = b_idx if cfg.batched_num_areas else jnp.zeros((WAYPOINT_PALLAS_BLOCK_SIZE,), dtype=jnp.int32)
        n_areas = load_fn(num_areas_ref.at[n_areas_idx], mask=in_bounds, other=i32_zero)
        goal_area = _triton_resolve_goal_area(
            centers_ref,
            obj_area_idx_ref,
            safe_stage=safe_stage,
            safe_ox=safe_ox,
            safe_oy=safe_oy,
            safe_oz=safe_oz,
            n_areas=n_areas,
            b_idx=b_idx,
            in_bounds=in_bounds,
            live=live,
            cfg=cfg,
            load_fn=load_fn,
        )
        in_obj_zone = _triton_in_obj_zone(
            obj_mask_ref,
            stage_has_mask_ref,
            px=px,
            py=py,
            pz=pz,
            safe_ox=safe_ox,
            safe_oy=safe_oy,
            safe_oz=safe_oz,
            zone_r=zone_r,
            has_obj=has_obj,
            stage_i=stage_i,
            cur_area=cur_area,
            b_idx=b_idx,
            in_bounds=in_bounds,
            cfg=cfg,
            load_fn=load_fn,
        )

        fresh_wp = _triton_load_fresh_wp(
            walk_next_ref,
            walk_target_col_ref,
            cur_area=cur_area,
            goal_area=goal_area,
            n_areas=n_areas,
            b_idx=b_idx,
            live=live,
            cfg=cfg,
            load_fn=load_fn,
        )

        prev_wp = jnp.where(reset, jnp.int32(NO_INDEX), raw_prev_wp)
        prev_valid = (prev_wp >= i32_zero) & (prev_wp < jnp.int32(cfg.area_cap))
        safe_prev = jnp.clip(prev_wp, i32_zero, jnp.int32(cfg.area_cap - 1))
        pc_row = b_idx * jnp.int32(cfg.area_cap) + safe_prev if cfg.batched_centers else safe_prev
        pcx, pcy, pcz = (load_fn(centers_ref.at[pc_row, c], mask=in_bounds & prev_valid, other=zero) for c in range(3))

        d_xy = jnp.sqrt(jnp.maximum((pcx - px) * (pcx - px) + (pcy - py) * (pcy - py), zero))
        reach_d_xy = (
            _triton_segment_reach_xy(
                (px, py, pz),
                tuple(load_fn(prev_pos_ref.at[safe_idx, c], mask=in_bounds, other=zero) for c in range(3)),
                (pcx, pcy),
                d_xy,
            )
            if cfg.has_prev_pos
            else d_xy
        )
        need_new = (
            (~prev_valid)
            | (reach_d_xy < jnp.float32(_WAYPOINT_REACH_RADIUS))
            | (jnp.abs(pcz - pz) > jnp.float32(_WAYPOINT_MAX_Z_DIFF))
            | (d_xy > jnp.float32(_WAYPOINT_MAX_XY_DIST))
        )
        outs = _triton_apply_stuck_recovery(
            pos_xyz=(px, py, pz),
            anchor_prev=(ax_prev, ay_prev, az_prev),
            prev_stuck=prev_stuck,
            cur_area=cur_area,
            area_cap=cfg.area_cap,
            prev_wp=prev_wp,
            fresh_wp=fresh_wp,
            need_new=need_new,
            live=live,
            reset=reset,
            in_obj_zone=in_obj_zone,
            moving=moving,
        )
        for ref, val in zip((out_wp_ref, out_ax_ref, out_ay_ref, out_az_ref, out_stuck_ref), outs, strict=True):
            store_fn(ref.at[idx], val)

    return kernel


def _prepare_waypoint_tables(
    tables: SimStaticTables,
    *,
    batch_size: int,
    num_agents: int,
    has_prev_pos: bool,
) -> tuple[_WaypointKernelCfg, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Normalize static nav/objective tables and construct ``_WaypointKernelCfg``."""
    assert tables.objective_zones is not None
    zones = tables.objective_zones.astype(jnp.float32)
    batched_zones = zones.ndim == 3
    num_stages = int(zones.shape[1] if batched_zones else zones.shape[0])
    zone_cols = int(zones.shape[-1])
    zones_2d = zones.reshape(batch_size * num_stages, zone_cols) if batched_zones else zones

    centers = tables.area_centers.astype(jnp.float32)
    batched_centers = centers.ndim == 3
    area_cap = int(centers.shape[-2])
    centers_2d = centers.reshape(batch_size * area_cap, 3) if batched_centers else centers

    walk_next = tables.walk_next.astype(jnp.int32)
    batched_walk_next = walk_next.ndim == 3
    walk_rows = int(walk_next.shape[-2])
    walk_cols = int(walk_next.shape[-1])
    walk_next_2d = walk_next.reshape(batch_size * walk_rows, walk_cols) if batched_walk_next else walk_next
    has_walk_target_col = tables.walk_target_col is not None
    batched_walk_target_col = False
    if tables.walk_target_col is not None:
        wtc = tables.walk_target_col.astype(jnp.int32)
        batched_walk_target_col = wtc.ndim == 2
        walk_target_col_1d = wtc.reshape(batch_size * area_cap) if batched_walk_target_col else wtc.reshape(area_cap)
    else:
        walk_target_col_1d = jnp.full((1,), NO_INDEX, dtype=jnp.int32)

    num_areas_arr = jnp.asarray(tables.num_areas, dtype=jnp.int32)
    batched_num_areas = num_areas_arr.ndim == 1
    num_areas_1d = num_areas_arr.reshape(batch_size) if batched_num_areas else num_areas_arr.reshape(1)

    if tables.objective_area_idx is not None and int(tables.objective_area_idx.shape[-1]) > 0:
        has_obj_area_idx = True
        o_arr = tables.objective_area_idx.astype(jnp.int32)
        batched_obj_area_idx = o_arr.ndim == 2
        obj_area_idx_stages = int(o_arr.shape[-1])
        obj_area_idx_1d = o_arr.reshape(batch_size * obj_area_idx_stages) if batched_obj_area_idx else o_arr
    else:
        has_obj_area_idx, batched_obj_area_idx, obj_area_idx_stages = False, False, 1
        obj_area_idx_1d = jnp.full((1,), NO_INDEX, dtype=jnp.int32)

    if (
        tables.objective_area_mask is not None
        and int(tables.objective_area_mask.shape[-2]) > 0
        and int(tables.objective_area_mask.shape[-1]) > 0
    ):
        has_obj_mask = True
        m_arr = tables.objective_area_mask.astype(jnp.bool_)
        batched_obj_mask = m_arr.ndim == 3
        obj_mask_stages, obj_mask_cap = int(m_arr.shape[-2]), int(m_arr.shape[-1])
        stage_has_mask_1d = jnp.any(m_arr, axis=-1).astype(jnp.uint8).reshape(-1)
        obj_mask_2d = m_arr.astype(jnp.uint8).reshape(-1, obj_mask_cap)
    else:
        has_obj_mask, batched_obj_mask, obj_mask_stages, obj_mask_cap = False, False, 1, 1
        stage_has_mask_1d = jnp.zeros((1,), dtype=jnp.uint8)
        obj_mask_2d = jnp.zeros((1, 1), dtype=jnp.uint8)

    cfg = _WaypointKernelCfg(
        total_agents=batch_size * num_agents,
        num_agents=num_agents,
        num_stages=num_stages,
        zone_cols=zone_cols,
        area_cap=area_cap,
        walk_rows=walk_rows,
        walk_cols=walk_cols,
        obj_area_idx_stages=obj_area_idx_stages,
        obj_mask_stages=obj_mask_stages,
        obj_mask_cap=obj_mask_cap,
        batched_zones=batched_zones,
        batched_centers=batched_centers,
        batched_walk_next=batched_walk_next,
        has_walk_target_col=has_walk_target_col,
        batched_walk_target_col=batched_walk_target_col,
        batched_num_areas=batched_num_areas,
        has_obj_area_idx=has_obj_area_idx,
        batched_obj_area_idx=batched_obj_area_idx,
        has_obj_mask=has_obj_mask,
        batched_obj_mask=batched_obj_mask,
        has_prev_pos=has_prev_pos,
    )
    return (
        cfg,
        zones_2d,
        centers_2d,
        walk_next_2d,
        walk_target_col_1d,
        num_areas_1d,
        obj_area_idx_1d,
        obj_mask_2d,
        stage_has_mask_1d,
    )


def advance_waypoint_state_pallas(
    agents: AgentState,
    tables: SimStaticTables,
    stage: jax.Array,
    *,
    reset_mask: jax.Array | None = None,
    prev_pos: jax.Array | None = None,
    moving_mask: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run fused Pallas-Triton waypoint hysteresis and stuck-recovery update.

    Returns ``(waypoint_area_idx[B, A], waypoint_anchor_pos[B, A, 3], waypoint_stuck_ticks[B, A])``.
    """
    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    total_agents = batch_size * num_agents
    pos = agents.pos.astype(jnp.float32)
    if total_agents == 0:
        return (
            jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int32),
            jnp.copy(pos),
            jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        )

    (
        cfg,
        zones_2d,
        centers_2d,
        walk_next_2d,
        walk_target_col_1d,
        num_areas_1d,
        obj_area_idx_1d,
        obj_mask_2d,
        stage_has_mask_1d,
    ) = _prepare_waypoint_tables(
        tables, batch_size=batch_size, num_agents=num_agents, has_prev_pos=prev_pos is not None
    )
    prev_pos_2d = (
        prev_pos.astype(jnp.float32).reshape(total_agents, 3)
        if prev_pos is not None
        else jnp.zeros((1, 3), dtype=jnp.float32)
    )
    reset_u8 = (
        jnp.zeros((total_agents,), dtype=jnp.uint8)
        if reset_mask is None
        else reset_mask.astype(jnp.uint8).reshape(total_agents)
    )
    moving_u8 = (
        jnp.ones((total_agents,), dtype=jnp.uint8)
        if moving_mask is None
        else moving_mask.astype(jnp.uint8).reshape(total_agents)
    )
    live_base_u8 = (agents.active_mask & agents.alive).astype(jnp.uint8).reshape(total_agents)

    num_blocks = (total_agents + WAYPOINT_PALLAS_BLOCK_SIZE - 1) // WAYPOINT_PALLAS_BLOCK_SIZE
    padded_total = num_blocks * WAYPOINT_PALLAS_BLOCK_SIZE
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    kernel = _make_advance_waypoint_kernel(cfg, load_fn=triton_mod.load, store_fn=triton_mod.store)

    i32_spec = jax.ShapeDtypeStruct((padded_total,), jnp.int32)
    f32_spec = jax.ShapeDtypeStruct((padded_total,), jnp.float32)
    wp_p, ax_p, ay_p, az_p, stuck_p = pl.pallas_call(
        kernel,
        out_shape=(i32_spec, f32_spec, f32_spec, f32_spec, i32_spec),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret, num_warps=4),
        name="advance_waypoint_state_pallas",
    )(
        pos.reshape(total_agents, 3),
        prev_pos_2d,
        agents.area_idx.astype(jnp.int32).reshape(total_agents),
        agents.waypoint_area_idx.astype(jnp.int32).reshape(total_agents),
        agents.waypoint_anchor_pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.waypoint_stuck_ticks.astype(jnp.int32).reshape(total_agents),
        live_base_u8,
        reset_u8,
        moving_u8,
        stage.astype(jnp.int32).reshape(batch_size),
        zones_2d,
        centers_2d,
        walk_next_2d,
        walk_target_col_1d,
        num_areas_1d,
        obj_area_idx_1d,
        obj_mask_2d,
        stage_has_mask_1d,
    )
    anchor_pos = jnp.stack([ax_p[:total_agents], ay_p[:total_agents], az_p[:total_agents]], axis=-1).reshape(
        batch_size, num_agents, 3
    )
    return (
        wp_p[:total_agents].reshape(batch_size, num_agents),
        anchor_pos,
        stuck_p[:total_agents].reshape(batch_size, num_agents),
    )


__all__ = [
    "WAYPOINT_PALLAS_BLOCK_SIZE",
    "advance_waypoint_state_pallas",
    "resolve_waypoints_use_pallas",
    "supports_pallas_waypoints",
]
