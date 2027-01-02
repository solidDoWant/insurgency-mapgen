"""Fused Pallas-Triton GPU kernels for ``mapgen.sim.core.scripted_policy`` with CPU interpret support.

Accelerates the dominant memory-bound pairwise perception/LOF loops and nav-area/steering
lookups inside ``scripted_sim_action``:

- ``scripted_perception_lof_pallas``: fuses nearest visible enemy selection, defender
  investigation cue selection (audible gunshots, recent sightings, nearby attacker ordnance),
  and teammate line-of-fire clearance into a single kernel launch over ``N = B * A`` agents
  without materializing ``[B, A, A, 3]`` or ``[B, A, O, 3]`` tensors in HBM.
- ``scripted_nav_steer_pallas``: fuses mutually-exclusive ``area_grid`` K-slot candidate
  scoring (only for agents that need engage or anchor-spread resolution), ``walk_next``
  hop + objective fallback + ``area_rects`` portal midpoint + held-waypoint fallback,
  goal arrival/jump logic, ``ray_ring`` wall repulsion, and stall recovery in registers
  without materializing ``[B, A, K, 3]`` or ``[B, A, R, 2]`` tensors in HBM.

All kernels process ``PALLAS_BLOCK_SIZE = 64`` agents per Triton program with per-block
early-out for inactive/dead blocks and masked boundary loads/padded coalesced stores.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from mapgen.sim.core.movement_pallas import (
    PALLAS_BLOCK_SIZE,
    _any_lane_triton,
    _compiler_params,
    supports_pallas_area_grid,
)
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import NO_INDEX, TEAM_NONE, SimStaticTables

_Z_DISTANCE_WEIGHT: Final[float] = 2.0
_PORTAL_TOUCH_TOL: Final[float] = 8.0
_PORTAL_ARRIVE_RADIUS: Final[float] = 24.0
_LEDGE_JUMP_DELTA_Z: Final[float] = 14.0
_WALL_REPULSE_DIST: Final[float] = 0.15
_WALL_AVOID_WEIGHT: Final[float] = 0.45
_STALL_SPEED_THRESHOLD: Final[float] = 5.0
_STALL_NUDGE_PERIOD: Final[int] = 15
_HELD_WAYPOINT_PHASE_TICKS: Final[int] = 30
_GOAL_FLOOR_MAX_Z_DIFF: Final[float] = 64.0
_CACHE_HOLD_RADIUS: Final[float] = 305.0
_CACHE_RETREAT_RADIUS: Final[float] = 285.0
_PATROL_HOLD_RADIUS: Final[float] = 64.0
_PATROL_ORDNANCE_HEAR_DIST: Final[float] = 2400.0

# Bit positions for flags_u8 in scripted_nav_steer_pallas.
_F1_LIVE: Final[int] = 1
_F1_IS_ATT: Final[int] = 2
_F1_HAS_OBJ: Final[int] = 4
_F1_IS_CACHE: Final[int] = 8
_F1_ON_GROUND: Final[int] = 16
_F1_SEES_ENEMY: Final[int] = 32
_F1_USE_ENGAGE: Final[int] = 64
_F1_USE_PATROL_ROUTE: Final[int] = 128

# Bit positions for flags2_u8 in scripted_nav_steer_pallas.
_F2_USE_ANCHOR_SPREAD: Final[int] = 1
_F2_USE_RALLY_OBJ: Final[int] = 2


@dataclass(frozen=True, slots=True)
class _NavTableCfg:
    total_agents: int
    num_agents: int
    grid_size: int
    k_slots: int
    area_cap: int
    walk_cols: int
    num_rays: int
    batched_grid: bool
    batched_centers: bool
    batched_rects: bool
    batched_walk_next: bool
    batched_walk_dist: bool
    has_walk_target_col: bool
    batched_walk_target_col: bool


def supports_pallas_scripted_policy(tables: SimStaticTables) -> bool:
    """Return ``True`` when ``tables`` has valid ``area_grid`` and non-empty nav tables."""
    if not supports_pallas_area_grid(tables) or tables.area_centers.ndim not in (2, 3):
        return False
    area_cap = int(tables.area_centers.shape[-2])
    if area_cap < 1 or tables.area_rects.ndim not in (2, 3) or int(tables.area_rects.shape[-2]) != area_cap:
        return False
    walk_cols = int(tables.walk_next.shape[-1]) if tables.walk_next.ndim in (2, 3) else 0
    if (
        walk_cols < 1
        or int(tables.walk_next.shape[-2]) != area_cap
        or tables.walk_dist.ndim not in (2, 3)
        or int(tables.walk_dist.shape[-2]) != area_cap
        or int(tables.walk_dist.shape[-1]) != walk_cols
    ):
        return False
    if tables.walk_target_col is None:
        return walk_cols == area_cap
    return tables.walk_target_col.ndim in (1, 2) and int(tables.walk_target_col.shape[-1]) == area_cap


def resolve_scripted_use_pallas(
    tables: SimStaticTables,
    *,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> bool:
    """Resolve Pallas dispatch for ``scripted_sim_action`` with strict erroring on explicit ``use_pallas=True``."""
    supported = supports_pallas_scripted_policy(tables)
    if use_pallas is False:
        return False
    if use_pallas is True or pallas_interpret:
        if not supported:
            raise ValueError(
                "use_pallas=True requires SimStaticTables with valid area_grid, area_grid_meta, "
                "and non-empty nav tables (area_centers, area_rects, walk_next, walk_dist)."
            )
        if not pallas_interpret and not pallas_triton_available():
            raise ValueError(
                "use_pallas=True requested on a backend without Pallas-Triton GPU support "
                "(pass pallas_interpret=True to run in CPU interpret mode)."
            )
        return True
    return supported and (not bool(jax.config.jax_disable_jit)) and pallas_triton_available()


def _triton_normalize_xy(vx: jax.Array, vy: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(unit_x, unit_y, norm)`` safely without NaNs on zero-length inputs."""
    zero = jnp.float32(0.0)
    norm = jnp.sqrt(vx * vx + vy * vy)
    safe = jnp.maximum(norm, jnp.float32(1e-5))
    ok = norm > jnp.float32(1e-4)
    return jnp.where(ok, vx / safe, zero), jnp.where(ok, vy / safe, zero), norm


def _triton_perception_agent_loop(
    refs: tuple[Any, Any, Any, Any, Any, Any, Any],
    *,
    px: jax.Array,
    py: jax.Array,
    pz: jax.Array,
    my_team: jax.Array,
    is_live: jax.Array,
    w_cue: jax.Array,
    can_hear: jax.Array,
    h_scale: jax.Array,
    cur_tick: jax.Array,
    mem_t: jax.Array,
    safe_idx: jax.Array,
    base_b: jax.Array,
    num_agents: int,
    enable_sound: bool,
    load_fn: Any,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Scan all agents ``j`` in each lane for nearest visible enemy, gunshot, and sighting memory."""
    pos_ref, team_ref, live_ref, src_shoot_ref, shot_max_ref, sight_ref, last_seen_tick_ref = refs
    zero = jnp.float32(0.0)
    pos_inf = jnp.float32(jnp.inf)
    z_vec = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    b_zero = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    i32_zero = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32)

    init_loop = (
        b_zero,
        jnp.full((PALLAS_BLOCK_SIZE,), pos_inf, dtype=jnp.float32),
        z_vec,
        z_vec,
        z_vec,
        i32_zero,
        b_zero,
        jnp.full((PALLAS_BLOCK_SIZE,), pos_inf, dtype=jnp.float32),
        z_vec,
        z_vec,
        z_vec,
        b_zero,
        jnp.full((PALLAS_BLOCK_SIZE,), jnp.int32(2147483647), dtype=jnp.int32),
        i32_zero,
    )

    def agent_body(j: jax.Array, carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        (
            has_vis,
            best_vis_d2,
            vis_x,
            vis_y,
            vis_z,
            best_vis_j,
            has_shot,
            best_shot_dist,
            shot_x,
            shot_y,
            shot_z,
            has_seen,
            best_seen_age,
            best_seen_j,
        ) = carry
        j_flat = base_b + j
        j_live = is_live & (load_fn(live_ref.at[j_flat], mask=is_live, other=jnp.uint8(0)) != jnp.uint8(0))
        j_team = load_fn(team_ref.at[j_flat], mask=j_live, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
        is_enemy = j_live & (my_team != j_team) & (my_team != jnp.int32(TEAM_NONE)) & (j_team != jnp.int32(TEAM_NONE))
        jx = load_fn(pos_ref.at[j_flat, 0], mask=is_enemy, other=zero)
        jy = load_fn(pos_ref.at[j_flat, 1], mask=is_enemy, other=zero)
        jz = load_fn(pos_ref.at[j_flat, 2], mask=is_enemy, other=zero)
        dx, dy, dz = jx - px, jy - py, jz - pz
        d2 = dx * dx + dy * dy + dz * dz

        can_see = is_enemy & (load_fn(sight_ref.at[safe_idx, j], mask=is_enemy, other=jnp.uint8(0)) != jnp.uint8(0))
        better_vis = can_see & ((~has_vis) | (d2 < best_vis_d2))
        has_vis = has_vis | can_see
        best_vis_d2 = jnp.where(better_vis, d2, best_vis_d2)
        vis_x = jnp.where(better_vis, jx, vis_x)
        vis_y = jnp.where(better_vis, jy, vis_y)
        vis_z = jnp.where(better_vis, jz, vis_z)
        best_vis_j = jnp.where(better_vis, j, best_vis_j)

        need_cue_j = is_enemy & w_cue
        if enable_sound:
            chk_shot = need_cue_j & can_hear
            j_shoot = chk_shot & (load_fn(src_shoot_ref.at[j_flat], mask=chk_shot, other=jnp.uint8(0)) != jnp.uint8(0))
            dist = jnp.sqrt(jnp.maximum(d2, zero))
            s_max = load_fn(shot_max_ref.at[j_flat], mask=j_shoot, other=zero)
            shot_ok = j_shoot & (dist <= s_max * h_scale)
            better_shot = shot_ok & ((~has_shot) | (dist < best_shot_dist))
            has_shot = has_shot | shot_ok
            best_shot_dist = jnp.where(better_shot, dist, best_shot_dist)
            shot_x = jnp.where(better_shot, jx, shot_x)
            shot_y = jnp.where(better_shot, jy, shot_y)
            shot_z = jnp.where(better_shot, jz, shot_z)

        ls_tick = load_fn(last_seen_tick_ref.at[safe_idx, j], mask=need_cue_j, other=jnp.int32(-1))
        age = cur_tick - ls_tick
        seen_ok = need_cue_j & (ls_tick >= jnp.int32(0)) & (age >= jnp.int32(0)) & (age <= mem_t)
        better_seen = seen_ok & ((~has_seen) | (age < best_seen_age))
        has_seen = has_seen | seen_ok
        best_seen_age = jnp.where(better_seen, age, best_seen_age)
        best_seen_j = jnp.where(better_seen, j, best_seen_j)

        return (
            has_vis,
            best_vis_d2,
            vis_x,
            vis_y,
            vis_z,
            best_vis_j,
            has_shot,
            best_shot_dist,
            shot_x,
            shot_y,
            shot_z,
            has_seen,
            best_seen_age,
            best_seen_j,
        )

    res = jax.lax.fori_loop(jnp.int32(0), jnp.int32(num_agents), agent_body, init_loop)
    return (
        res[0],
        res[2],
        res[3],
        res[4],
        res[5],
        res[6],
        res[8],
        res[9],
        res[10],
        res[11],
        res[13],
    )


def _triton_ordnance_cue_loop(
    ord_pos_ref: Any,
    ord_valid_ref: Any,
    *,
    px: jax.Array,
    py: jax.Array,
    pz: jax.Array,
    h_scale: jax.Array,
    need_ord: jax.Array,
    b_idx: jax.Array,
    num_ord: int,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Scan active attacker ordnance in registers for nearest audible explosion/throw cue."""
    zero = jnp.float32(0.0)
    z_vec = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    ord_base = b_idx * jnp.int32(num_ord)
    init_ord = (
        jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        jnp.full((PALLAS_BLOCK_SIZE,), jnp.float32(jnp.inf), dtype=jnp.float32),
        z_vec,
        z_vec,
        z_vec,
    )

    def ord_body(o: jax.Array, carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        ho, b_dist, ox, oy, oz = carry
        o_ok = need_ord & (load_fn(ord_valid_ref.at[b_idx, o], mask=need_ord, other=jnp.uint8(0)) != jnp.uint8(0))
        o_row = ord_base + o
        opx = load_fn(ord_pos_ref.at[o_row, 0], mask=o_ok, other=zero)
        opy = load_fn(ord_pos_ref.at[o_row, 1], mask=o_ok, other=zero)
        opz = load_fn(ord_pos_ref.at[o_row, 2], mask=o_ok, other=zero)
        odx, ody, odz = opx - px, opy - py, opz - pz
        odist = jnp.sqrt(jnp.maximum(odx * odx + ody * ody + odz * odz, zero))
        in_range = o_ok & (odist <= jnp.float32(_PATROL_ORDNANCE_HEAR_DIST) * h_scale)
        better = in_range & ((~ho) | (odist < b_dist))
        return (
            ho | in_range,
            jnp.where(better, odist, b_dist),
            jnp.where(better, opx, ox),
            jnp.where(better, opy, oy),
            jnp.where(better, opz, oz),
        )

    ho, _, ox, oy, oz = jax.lax.fori_loop(jnp.int32(0), jnp.int32(num_ord), ord_body, init_ord)
    return ho, ox, oy, oz


def _triton_lof_check_loop(
    pos_ref: Any,
    team_ref: Any,
    live_ref: Any,
    lof_clear_ref: Any,
    *,
    px: jax.Array,
    py: jax.Array,
    pz: jax.Array,
    vis_x: jax.Array,
    vis_y: jax.Array,
    vis_z: jax.Array,
    my_team: jax.Array,
    has_vis: jax.Array,
    safe_idx: jax.Array,
    a_idx: jax.Array,
    base_b: jax.Array,
    num_agents: int,
    load_fn: Any,
) -> jax.Array:
    """Check whether any alive teammate lies inside LOF clearance between shooter and target."""
    zero = jnp.float32(0.0)
    dx, dy, dz = vis_x - px, vis_y - py, vis_z - pz
    seg_len = jnp.sqrt(dx * dx + dy * dy + dz * dz)
    inv_seg = jnp.float32(1.0) / jnp.maximum(seg_len, jnp.float32(1e-6))
    ux, uy, uz = dx * inv_seg, dy * inv_seg, dz * inv_seg
    clearance = load_fn(lof_clear_ref.at[safe_idx], mask=has_vis, other=zero)

    def lof_body(k: jax.Array, blocked: jax.Array) -> jax.Array:
        need_k = has_vis & (~blocked) & (a_idx != k)
        k_flat = base_b + k
        k_live = need_k & (load_fn(live_ref.at[k_flat], mask=need_k, other=jnp.uint8(0)) != jnp.uint8(0))
        k_team = load_fn(team_ref.at[k_flat], mask=k_live, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
        same_team = k_live & (my_team == k_team) & (my_team != jnp.int32(TEAM_NONE))
        kx = load_fn(pos_ref.at[k_flat, 0], mask=same_team, other=zero)
        ky = load_fn(pos_ref.at[k_flat, 1], mask=same_team, other=zero)
        kz = load_fn(pos_ref.at[k_flat, 2], mask=same_team, other=zero)
        wx, wy, wz = kx - px, ky - py, kz - pz
        t = wx * ux + wy * uy + wz * uz
        in_seg = same_team & (t > zero) & (t < seg_len)
        ppx, ppy, ppz = wx - t * ux, wy - t * uy, wz - t * uz
        perp = jnp.sqrt(ppx * ppx + ppy * ppy + ppz * ppz)
        return blocked | (in_seg & (perp <= clearance))

    return jax.lax.fori_loop(
        jnp.int32(0), jnp.int32(num_agents), lof_body, jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    )


def _make_perception_lof_kernel(
    *,
    total_agents: int,
    num_agents: int,
    num_ord: int,
    enable_sound: bool,
    load_fn: Any,
    store_fn: Any,
) -> Any:
    """Build fused pairwise enemy visibility, defender investigation cue, and LOF Triton kernel."""

    def kernel(  # noqa: PLR0917
        pos_ref: Any,
        chest_z_ref: Any,
        team_ref: Any,
        live_ref: Any,
        want_cue_ref: Any,
        src_shoot_ref: Any,
        shot_max_ref: Any,
        hearing_scale_ref: Any,
        lof_clear_ref: Any,
        sight_ref: Any,
        last_seen_tick_ref: Any,
        last_seen_pos_ref: Any,
        tick_ref: Any,
        mem_ticks_ref: Any,
        ord_pos_ref: Any,
        ord_valid_ref: Any,
        out_sees_ref: Any,
        out_ex_ref: Any,
        out_ey_ref: Any,
        out_ez_ref: Any,
        out_chest_z_ref: Any,
        out_has_cue_ref: Any,
        out_cx_ref: Any,
        out_cy_ref: Any,
        out_cz_ref: Any,
        out_lof_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(total_agents)
        safe_idx = jnp.minimum(idx, jnp.int32(total_agents - 1))
        b_idx = safe_idx // jnp.int32(num_agents)
        a_idx = safe_idx - b_idx * jnp.int32(num_agents)
        base_b = b_idx * jnp.int32(num_agents)

        zero = jnp.float32(0.0)
        z_vec = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
        u8_zero = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8)
        b_zero = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
        is_live = in_bounds & (load_fn(live_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))

        def _compute_active() -> tuple[jax.Array, ...]:
            px = load_fn(pos_ref.at[safe_idx, 0], mask=is_live, other=zero)
            py = load_fn(pos_ref.at[safe_idx, 1], mask=is_live, other=zero)
            pz = load_fn(pos_ref.at[safe_idx, 2], mask=is_live, other=zero)
            my_team = load_fn(team_ref.at[safe_idx], mask=is_live, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
            w_cue = is_live & (load_fn(want_cue_ref.at[safe_idx], mask=is_live, other=jnp.uint8(0)) != jnp.uint8(0))
            h_scale = load_fn(hearing_scale_ref.at[safe_idx], mask=w_cue, other=zero)
            can_hear = w_cue & (h_scale > zero)
            cur_tick = load_fn(tick_ref.at[b_idx], mask=w_cue, other=jnp.int32(0))
            mem_t = load_fn(mem_ticks_ref.at[b_idx], mask=w_cue, other=jnp.int32(0))

            (
                has_vis,
                vis_x,
                vis_y,
                vis_z,
                best_vis_j,
                has_shot,
                shot_x,
                shot_y,
                shot_z,
                has_seen,
                best_seen_j,
            ) = _triton_perception_agent_loop(
                (pos_ref, team_ref, live_ref, src_shoot_ref, shot_max_ref, sight_ref, last_seen_tick_ref),
                px=px,
                py=py,
                pz=pz,
                my_team=my_team,
                is_live=is_live,
                w_cue=w_cue,
                can_hear=can_hear,
                h_scale=h_scale,
                cur_tick=cur_tick,
                mem_t=mem_t,
                safe_idx=safe_idx,
                base_b=base_b,
                num_agents=num_agents,
                enable_sound=enable_sound,
                load_fn=load_fn,
            )

            tgt_chest_z = load_fn(chest_z_ref.at[base_b + best_vis_j], mask=has_vis, other=zero)
            need_seen_pos = has_seen & (~has_shot) & (~has_vis)
            ls_row = safe_idx * jnp.int32(num_agents) + best_seen_j
            seen_x = load_fn(last_seen_pos_ref.at[ls_row, 0], mask=need_seen_pos, other=zero)
            seen_y = load_fn(last_seen_pos_ref.at[ls_row, 1], mask=need_seen_pos, other=zero)
            seen_z = load_fn(last_seen_pos_ref.at[ls_row, 2], mask=need_seen_pos, other=zero)

            need_ord = w_cue & (~has_vis) & (~has_shot) & (~has_seen) & can_hear
            if enable_sound and num_ord > 0:
                has_ord, ord_x, ord_y, ord_z = jax.lax.cond(
                    _any_lane_triton(need_ord),
                    lambda: _triton_ordnance_cue_loop(
                        ord_pos_ref,
                        ord_valid_ref,
                        px=px,
                        py=py,
                        pz=pz,
                        h_scale=h_scale,
                        need_ord=need_ord,
                        b_idx=b_idx,
                        num_ord=num_ord,
                        load_fn=load_fn,
                    ),
                    lambda: (b_zero, z_vec, z_vec, z_vec),
                )
            else:
                has_ord, ord_x, ord_y, ord_z = b_zero, z_vec, z_vec, z_vec

            has_cue = has_shot | has_seen | has_ord
            cue_x = jnp.where(has_shot, shot_x, jnp.where(has_seen, seen_x, ord_x))
            cue_y = jnp.where(has_shot, shot_y, jnp.where(has_seen, seen_y, ord_y))
            cue_z = jnp.where(has_shot, shot_z, jnp.where(has_seen, seen_z, ord_z))
            lof_blocked = jax.lax.cond(
                _any_lane_triton(has_vis),
                lambda: _triton_lof_check_loop(
                    pos_ref,
                    team_ref,
                    live_ref,
                    lof_clear_ref,
                    px=px,
                    py=py,
                    pz=pz,
                    vis_x=vis_x,
                    vis_y=vis_y,
                    vis_z=vis_z,
                    my_team=my_team,
                    has_vis=has_vis,
                    safe_idx=safe_idx,
                    a_idx=a_idx,
                    base_b=base_b,
                    num_agents=num_agents,
                    load_fn=load_fn,
                ),
                lambda: b_zero,
            )
            return (
                has_vis.astype(jnp.uint8),
                vis_x,
                vis_y,
                vis_z,
                tgt_chest_z,
                has_cue.astype(jnp.uint8),
                cue_x,
                cue_y,
                cue_z,
                lof_blocked.astype(jnp.uint8),
            )

        outs = jax.lax.cond(
            _any_lane_triton(is_live),
            _compute_active,
            lambda: (u8_zero, z_vec, z_vec, z_vec, z_vec, u8_zero, z_vec, z_vec, z_vec, u8_zero),
        )
        out_refs = (
            out_sees_ref,
            out_ex_ref,
            out_ey_ref,
            out_ez_ref,
            out_chest_z_ref,
            out_has_cue_ref,
            out_cx_ref,
            out_cy_ref,
            out_cz_ref,
            out_lof_ref,
        )
        for ref, val in zip(out_refs, outs, strict=True):
            store_fn(ref.at[idx], val)

    return kernel


def scripted_perception_lof_pallas(
    *,
    pos: jax.Array,
    target_chest_z: jax.Array,
    team: jax.Array,
    live: jax.Array,
    want_cue: jax.Array,
    src_shooting: jax.Array,
    shot_max: jax.Array,
    hearing_scale: jax.Array,
    lof_clearance: jax.Array,
    sight_matrix: jax.Array,
    last_seen_tick: jax.Array,
    last_seen_pos: jax.Array,
    tick: jax.Array,
    mem_ticks: jax.Array,
    ord_pos: jax.Array,
    ord_valid_owner_att: jax.Array,
    enable_sound: bool,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run fused enemy visibility, defender investigation cue, and teammate LOF check.

    Returns ``(sees_enemy[B, A], enemy_pos[B, A, 3], enemy_chest_z[B, A], has_cue[B, A],
    cue_xyz[B, A, 3], teammate_in_lof[B, A])``.
    """
    batch_size, num_agents = int(live.shape[0]), int(live.shape[1])
    total_agents = batch_size * num_agents
    if total_agents == 0:
        return (
            jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
            jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
            jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        )

    num_ord = int(ord_pos.shape[1])
    if num_ord > 0:
        ord_pos_2d = ord_pos.astype(jnp.float32).reshape(batch_size * num_ord, 3)
        ord_valid_2d = ord_valid_owner_att.astype(jnp.uint8).reshape(batch_size, num_ord)
    else:
        ord_pos_2d = jnp.zeros((1, 3), dtype=jnp.float32)
        ord_valid_2d = jnp.zeros((batch_size, 1), dtype=jnp.uint8)

    mem_ticks_1d = jnp.broadcast_to(jnp.asarray(mem_ticks, dtype=jnp.int32), (batch_size,))
    num_blocks = (total_agents + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    padded_total = num_blocks * PALLAS_BLOCK_SIZE
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    kernel = _make_perception_lof_kernel(
        total_agents=total_agents,
        num_agents=num_agents,
        num_ord=num_ord,
        enable_sound=enable_sound,
        load_fn=triton_mod.load,
        store_fn=triton_mod.store,
    )
    f_spec = jax.ShapeDtypeStruct((padded_total,), jnp.float32)
    u8_spec = jax.ShapeDtypeStruct((padded_total,), jnp.uint8)
    sees_u8, ex_p, ey_p, ez_p, chest_p, hc_u8, cx_p, cy_p, cz_p, lof_u8 = pl.pallas_call(
        kernel,
        out_shape=(u8_spec, f_spec, f_spec, f_spec, f_spec, u8_spec, f_spec, f_spec, f_spec, u8_spec),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret),
        name="scripted_perception_lof_pallas",
    )(
        pos.astype(jnp.float32).reshape(total_agents, 3),
        target_chest_z.astype(jnp.float32).reshape(total_agents),
        team.astype(jnp.int8).reshape(total_agents),
        live.astype(jnp.uint8).reshape(total_agents),
        want_cue.astype(jnp.uint8).reshape(total_agents),
        src_shooting.astype(jnp.uint8).reshape(total_agents),
        shot_max.astype(jnp.float32).reshape(total_agents),
        hearing_scale.astype(jnp.float32).reshape(total_agents),
        lof_clearance.astype(jnp.float32).reshape(total_agents),
        sight_matrix.astype(jnp.uint8).reshape(total_agents, num_agents),
        last_seen_tick.astype(jnp.int32).reshape(total_agents, num_agents),
        last_seen_pos.astype(jnp.float32).reshape(total_agents * num_agents, 3),
        tick.astype(jnp.int32).reshape(batch_size),
        mem_ticks_1d,
        ord_pos_2d,
        ord_valid_2d,
    )
    enemy_pos = jnp.stack([ex_p[:total_agents], ey_p[:total_agents], ez_p[:total_agents]], axis=-1).reshape(
        batch_size, num_agents, 3
    )
    cue_xyz = jnp.stack([cx_p[:total_agents], cy_p[:total_agents], cz_p[:total_agents]], axis=-1).reshape(
        batch_size, num_agents, 3
    )
    return (
        (sees_u8[:total_agents] != jnp.uint8(0)).reshape(batch_size, num_agents),
        enemy_pos,
        chest_p[:total_agents].reshape(batch_size, num_agents),
        (hc_u8[:total_agents] != jnp.uint8(0)).reshape(batch_size, num_agents),
        cue_xyz,
        (lof_u8[:total_agents] != jnp.uint8(0)).reshape(batch_size, num_agents),
    )


def _triton_lookup_walk_dist(
    walk_dist_ref: Any,
    walk_target_col_ref: Any,
    *,
    src: jax.Array,
    dst: jax.Array,
    b_idx: jax.Array,
    n_areas: jax.Array,
    mask: jax.Array,
    cfg: _NavTableCfg,
    load_fn: Any,
) -> jax.Array:
    """Look up ``walk_dist[src, dst]`` in registers for dense or compact walk tables."""
    pos_inf = jnp.float32(jnp.inf)
    safe_src = jnp.clip(src, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    safe_dst = jnp.clip(dst, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    row = b_idx * jnp.int32(cfg.area_cap) + safe_src if cfg.batched_walk_dist else safe_src
    if not cfg.has_walk_target_col:
        return load_fn(walk_dist_ref.at[row, safe_dst], mask=mask, other=pos_inf)
    wtc_idx = b_idx * jnp.int32(cfg.area_cap) + safe_dst if cfg.batched_walk_target_col else safe_dst
    col = load_fn(walk_target_col_ref.at[wtc_idx], mask=mask, other=jnp.int32(NO_INDEX))
    col_ok = mask & (col >= jnp.int32(0)) & (col < jnp.int32(cfg.walk_cols))
    safe_col = jnp.clip(col, jnp.int32(0), jnp.int32(cfg.walk_cols - 1))
    raw = load_fn(walk_dist_ref.at[row, safe_col], mask=col_ok, other=pos_inf)
    same = mask & (src == dst) & (src >= jnp.int32(0)) & (src < n_areas)
    return jnp.where(same, jnp.float32(0.0), jnp.where(col_ok, raw, pos_inf))


def _triton_lookup_walk_next(
    walk_next_ref: Any,
    walk_target_col_ref: Any,
    *,
    src: jax.Array,
    dst: jax.Array,
    b_idx: jax.Array,
    n_areas: jax.Array,
    mask: jax.Array,
    cfg: _NavTableCfg,
    load_fn: Any,
) -> jax.Array:
    """Look up ``walk_next[src, dst]`` in registers for dense or compact walk tables."""
    no_idx = jnp.int32(NO_INDEX)
    safe_src = jnp.clip(src, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    safe_dst = jnp.clip(dst, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    row = b_idx * jnp.int32(cfg.area_cap) + safe_src if cfg.batched_walk_next else safe_src
    if not cfg.has_walk_target_col:
        return load_fn(walk_next_ref.at[row, safe_dst], mask=mask, other=no_idx)
    wtc_idx = b_idx * jnp.int32(cfg.area_cap) + safe_dst if cfg.batched_walk_target_col else safe_dst
    col = load_fn(walk_target_col_ref.at[wtc_idx], mask=mask, other=no_idx)
    col_ok = mask & (col >= jnp.int32(0)) & (col < jnp.int32(cfg.walk_cols))
    safe_col = jnp.clip(col, jnp.int32(0), jnp.int32(cfg.walk_cols - 1))
    raw = load_fn(walk_next_ref.at[row, safe_col], mask=col_ok, other=no_idx)
    same = mask & (src == dst) & (src >= jnp.int32(0)) & (src < n_areas)
    return jnp.where(same, src, jnp.where(col_ok, raw, no_idx))


def _triton_eval_reachable_candidate(
    centers_ref: Any,
    walk_dist_ref: Any,
    walk_target_col_ref: Any,
    cand: jax.Array,
    *,
    lpx: jax.Array,
    lpy: jax.Array,
    lpz: jax.Array,
    safe_anchor: jax.Array,
    b_idx: jax.Array,
    n_areas: jax.Array,
    active: jax.Array,
    carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    cfg: _NavTableCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Score one nav area candidate by Z-weighted 3D distance and reachability in registers."""
    best_r_d2, best_r_a, has_r, best_v_d2, best_v_a, has_v = carry
    zero = jnp.float32(0.0)
    c_valid = active & (cand >= jnp.int32(0)) & (cand < n_areas)
    safe_c = jnp.clip(cand, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    c_row = b_idx * jnp.int32(cfg.area_cap) + safe_c if cfg.batched_centers else safe_c
    cx = load_fn(centers_ref.at[c_row, 0], mask=c_valid, other=zero)
    cy = load_fn(centers_ref.at[c_row, 1], mask=c_valid, other=zero)
    cz = load_fn(centers_ref.at[c_row, 2], mask=c_valid, other=zero)
    dx, dy = lpx - cx, lpy - cy
    dz = (lpz - cz) * jnp.float32(_Z_DISTANCE_WEIGHT)
    d2 = dx * dx + dy * dy + dz * dz
    wd = _triton_lookup_walk_dist(
        walk_dist_ref,
        walk_target_col_ref,
        src=safe_anchor,
        dst=safe_c,
        b_idx=b_idx,
        n_areas=n_areas,
        mask=c_valid,
        cfg=cfg,
        load_fn=load_fn,
    )
    c_reach = c_valid & jnp.isfinite(wd)

    better_r = c_reach & ((~has_r) | (d2 < best_r_d2))
    best_r_d2 = jnp.where(better_r, d2, best_r_d2)
    best_r_a = jnp.where(better_r, cand, best_r_a)
    has_r = has_r | c_reach

    better_v = c_valid & ((~has_v) | (d2 < best_v_d2))
    best_v_d2 = jnp.where(better_v, d2, best_v_d2)
    best_v_a = jnp.where(better_v, cand, best_v_a)
    has_v = has_v | c_valid
    return best_r_d2, best_r_a, has_r, best_v_d2, best_v_a, has_v


def _triton_area_grid_lookup(
    refs: tuple[Any, Any, Any, Any, Any, Any, Any, Any],
    *,
    safe_idx: jax.Array,
    b_idx: jax.Array,
    safe_cur: jax.Array,
    obj_goal_area: jax.Array,
    is_live: jax.Array,
    use_engage: jax.Array,
    use_anchor_spread: jax.Array,
    need_lookup: jax.Array,
    cfg: _NavTableCfg,
    load_fn: Any,
) -> jax.Array:
    """Resolve Z-weighted nearest reachable area via ``area_grid`` K-slot loop in registers."""
    (
        grid_ref,
        meta_ref,
        centers_ref,
        walk_dist_ref,
        walk_target_col_ref,
        num_areas_ref,
        engage_xyz_ref,
        raw_anchor_xyz_ref,
    ) = refs
    zero = jnp.float32(0.0)
    pos_inf = jnp.float32(jnp.inf)
    i32_zero = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32)
    b_zero = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    eng_x = load_fn(engage_xyz_ref.at[safe_idx, 0], mask=is_live & use_engage, other=zero)
    eng_y = load_fn(engage_xyz_ref.at[safe_idx, 1], mask=is_live & use_engage, other=zero)
    eng_z = load_fn(engage_xyz_ref.at[safe_idx, 2], mask=is_live & use_engage, other=zero)
    anc_x = load_fn(raw_anchor_xyz_ref.at[safe_idx, 0], mask=is_live & use_anchor_spread, other=zero)
    anc_y = load_fn(raw_anchor_xyz_ref.at[safe_idx, 1], mask=is_live & use_anchor_spread, other=zero)
    anc_z = load_fn(raw_anchor_xyz_ref.at[safe_idx, 2], mask=is_live & use_anchor_spread, other=zero)
    lpx = jnp.where(use_engage, eng_x, anc_x)
    lpy = jnp.where(use_engage, eng_y, anc_y)
    lpz = jnp.where(use_engage, eng_z, anc_z)
    lookup_anchor = jnp.where(use_engage, safe_cur, obj_goal_area)
    safe_anchor = jnp.clip(lookup_anchor, jnp.int32(0), jnp.int32(cfg.area_cap - 1))

    min_x = load_fn(meta_ref.at[b_idx, 0], mask=need_lookup, other=zero)
    min_y = load_fn(meta_ref.at[b_idx, 1], mask=need_lookup, other=zero)
    inv_cell = load_fn(meta_ref.at[b_idx, 2], mask=need_lookup, other=zero)
    n_areas = load_fn(num_areas_ref.at[b_idx], mask=need_lookup, other=jnp.int32(0))

    ix = jnp.clip(jnp.floor((lpx - min_x) * inv_cell).astype(jnp.int32), jnp.int32(0), jnp.int32(cfg.grid_size - 1))
    iy = jnp.clip(jnp.floor((lpy - min_y) * inv_cell).astype(jnp.int32), jnp.int32(0), jnp.int32(cfg.grid_size - 1))
    cell_row = (
        (b_idx * jnp.int32(cfg.grid_size) + ix) * jnp.int32(cfg.grid_size) + iy
        if cfg.batched_grid
        else ix * jnp.int32(cfg.grid_size) + iy
    )

    init_c = (
        jnp.full((PALLAS_BLOCK_SIZE,), pos_inf, dtype=jnp.float32),
        i32_zero,
        b_zero,
        jnp.full((PALLAS_BLOCK_SIZE,), pos_inf, dtype=jnp.float32),
        i32_zero,
        b_zero,
    )

    def slot_body(
        k_i: jax.Array,
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        cand = load_fn(grid_ref.at[cell_row, k_i], mask=need_lookup, other=jnp.int32(NO_INDEX))
        return _triton_eval_reachable_candidate(
            centers_ref,
            walk_dist_ref,
            walk_target_col_ref,
            cand,
            lpx=lpx,
            lpy=lpy,
            lpz=lpz,
            safe_anchor=safe_anchor,
            b_idx=b_idx,
            n_areas=n_areas,
            active=need_lookup,
            carry=carry,
            cfg=cfg,
            load_fn=load_fn,
        )

    carry = jax.lax.fori_loop(jnp.int32(0), jnp.int32(cfg.k_slots), slot_body, init_c)
    anchor_cand = jnp.where(
        (lookup_anchor >= jnp.int32(0)) & (lookup_anchor < n_areas), lookup_anchor, jnp.int32(NO_INDEX)
    )
    _, best_r_a, has_r, _, best_v_a, has_v = _triton_eval_reachable_candidate(
        centers_ref,
        walk_dist_ref,
        walk_target_col_ref,
        anchor_cand,
        lpx=lpx,
        lpy=lpy,
        lpz=lpz,
        safe_anchor=safe_anchor,
        b_idx=b_idx,
        n_areas=n_areas,
        active=need_lookup,
        carry=carry,
        cfg=cfg,
        load_fn=load_fn,
    )
    return jnp.where(has_r, best_r_a, jnp.where(has_v, best_v_a, jnp.int32(0)))


def _triton_portal_midpoint(
    rects_ref: Any,
    *,
    px: jax.Array,
    py: jax.Array,
    hop_x: jax.Array,
    hop_y: jax.Array,
    safe_cur: jax.Array,
    safe_next: jax.Array,
    b_idx: jax.Array,
    valid_hop: jax.Array,
    hop_mask: jax.Array,
    cfg: _NavTableCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Return shared portal midpoint when transitioning between touching nav rects, else ``(hop_x, hop_y)``."""
    zero = jnp.float32(0.0)
    cur_r_row = b_idx * jnp.int32(cfg.area_cap) + safe_cur if cfg.batched_rects else safe_cur
    nxt_r_row = b_idx * jnp.int32(cfg.area_cap) + safe_next if cfg.batched_rects else safe_next
    cr0 = load_fn(rects_ref.at[cur_r_row, 0], mask=hop_mask, other=zero)
    cr1 = load_fn(rects_ref.at[cur_r_row, 1], mask=hop_mask, other=zero)
    cr2 = load_fn(rects_ref.at[cur_r_row, 2], mask=hop_mask, other=zero)
    cr3 = load_fn(rects_ref.at[cur_r_row, 3], mask=hop_mask, other=zero)
    nr0 = load_fn(rects_ref.at[nxt_r_row, 0], mask=hop_mask, other=zero)
    nr1 = load_fn(rects_ref.at[nxt_r_row, 1], mask=hop_mask, other=zero)
    nr2 = load_fn(rects_ref.at[nxt_r_row, 2], mask=hop_mask, other=zero)
    nr3 = load_fn(rects_ref.at[nxt_r_row, 3], mask=hop_mask, other=zero)
    px0, px1 = jnp.maximum(cr0, nr0), jnp.minimum(cr2, nr2)
    py0, py1 = jnp.maximum(cr1, nr1), jnp.minimum(cr3, nr3)
    touching = (
        (cr2 > cr0)
        & (cr3 > cr1)
        & (nr2 > nr0)
        & (nr3 > nr1)
        & (px1 >= px0 - jnp.float32(_PORTAL_TOUCH_TOL))
        & (py1 >= py0 - jnp.float32(_PORTAL_TOUCH_TOL))
    )
    portal_x, portal_y = jnp.float32(0.5) * (px0 + px1), jnp.float32(0.5) * (py0 + py1)
    in_next = (px >= nr0) & (px <= nr2) & (py >= nr1) & (py <= nr3)
    p_dx, p_dy = portal_x - px, portal_y - py
    near_portal = jnp.sqrt(p_dx * p_dx + p_dy * p_dy) <= jnp.float32(_PORTAL_ARRIVE_RADIUS)
    use_portal = valid_hop & touching & (~in_next) & (~near_portal)
    return jnp.where(use_portal, portal_x, hop_x), jnp.where(use_portal, portal_y, hop_y)


def _triton_nav_hop_and_portal(
    refs: tuple[Any, Any, Any, Any, Any, Any, Any],
    *,
    px: jax.Array,
    py: jax.Array,
    raw_area: jax.Array,
    safe_cur: jax.Array,
    goal_area: jax.Array,
    obj_goal_area: jax.Array,
    goal_x: jax.Array,
    goal_y: jax.Array,
    cur_tick: jax.Array,
    safe_idx: jax.Array,
    b_idx: jax.Array,
    is_live: jax.Array,
    use_patrol_hold: jax.Array,
    use_anchor_spread: jax.Array,
    cfg: _NavTableCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Resolve ``(nav_tx, nav_ty, hop_z, has_hop_for_jump, goal_area_z)`` in registers."""
    centers_ref, rects_ref, walk_next_ref, walk_dist_ref, walk_target_col_ref, num_areas_ref, held_wp_ref = refs
    zero = jnp.float32(0.0)
    safe_goal = jnp.clip(goal_area, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    safe_obj_goal = jnp.clip(obj_goal_area, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    n_areas = load_fn(num_areas_ref.at[b_idx], mask=is_live, other=jnp.int32(0))

    raw_next = _triton_lookup_walk_next(
        walk_next_ref,
        walk_target_col_ref,
        src=safe_cur,
        dst=safe_goal,
        b_idx=b_idx,
        n_areas=n_areas,
        mask=is_live,
        cfg=cfg,
        load_fn=load_fn,
    )
    raw_obj_next = _triton_lookup_walk_next(
        walk_next_ref,
        walk_target_col_ref,
        src=safe_cur,
        dst=safe_obj_goal,
        b_idx=b_idx,
        n_areas=n_areas,
        mask=is_live & use_anchor_spread,
        cfg=cfg,
        load_fn=load_fn,
    )
    direct_next = jnp.where(
        (goal_area >= jnp.int32(0)) & (goal_area < jnp.int32(cfg.area_cap)), raw_next, jnp.int32(NO_INDEX)
    )
    obj_next = jnp.where(
        (obj_goal_area >= jnp.int32(0)) & (obj_goal_area < jnp.int32(cfg.area_cap)), raw_obj_next, jnp.int32(NO_INDEX)
    )
    has_direct_next = (direct_next >= jnp.int32(0)) & (direct_next < jnp.int32(cfg.area_cap))
    has_obj_next = (obj_next >= jnp.int32(0)) & (obj_next < jnp.int32(cfg.area_cap))
    use_obj_fallback = (
        use_anchor_spread & (~has_direct_next) & (safe_cur != safe_goal) & (safe_cur != safe_obj_goal) & has_obj_next
    )
    next_area = jnp.where(use_obj_fallback, obj_next, direct_next)
    safe_next = jnp.clip(next_area, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    valid_hop = (
        (raw_area >= jnp.int32(0))
        & (next_area >= jnp.int32(0))
        & (next_area < jnp.int32(cfg.area_cap))
        & (next_area != safe_cur)
    )
    hop_mask = is_live & valid_hop
    nxt_c_row = b_idx * jnp.int32(cfg.area_cap) + safe_next if cfg.batched_centers else safe_next
    hop_x = load_fn(centers_ref.at[nxt_c_row, 0], mask=hop_mask, other=zero)
    hop_y = load_fn(centers_ref.at[nxt_c_row, 1], mask=hop_mask, other=zero)
    hop_z_raw = load_fn(centers_ref.at[nxt_c_row, 2], mask=hop_mask, other=zero)
    goal_c_row = b_idx * jnp.int32(cfg.area_cap) + safe_goal if cfg.batched_centers else safe_goal
    goal_area_z = load_fn(centers_ref.at[goal_c_row, 2], mask=is_live, other=zero)
    hop_tx, hop_ty = _triton_portal_midpoint(
        rects_ref,
        px=px,
        py=py,
        hop_x=hop_x,
        hop_y=hop_y,
        safe_cur=safe_cur,
        safe_next=safe_next,
        b_idx=b_idx,
        valid_hop=valid_hop,
        hop_mask=hop_mask,
        cfg=cfg,
        load_fn=load_fn,
    )

    routing_via_obj = (~use_patrol_hold) | use_obj_fallback
    in_held_wp_phase = ((cur_tick // jnp.int32(_HELD_WAYPOINT_PHASE_TICKS)) % jnp.int32(2)) == jnp.int32(1)
    held_wp = load_fn(
        held_wp_ref.at[safe_idx],
        mask=is_live & routing_via_obj & in_held_wp_phase,
        other=jnp.int32(NO_INDEX),
    )
    held_wp_valid = (
        is_live
        & routing_via_obj
        & in_held_wp_phase
        & (raw_area >= jnp.int32(0))
        & (safe_cur != safe_obj_goal)
        & (held_wp >= jnp.int32(0))
        & (held_wp < jnp.int32(cfg.area_cap))
    )
    safe_held = jnp.clip(held_wp, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    wd_cur = _triton_lookup_walk_dist(
        walk_dist_ref,
        walk_target_col_ref,
        src=safe_cur,
        dst=safe_obj_goal,
        b_idx=b_idx,
        n_areas=n_areas,
        mask=held_wp_valid,
        cfg=cfg,
        load_fn=load_fn,
    )
    wd_held = _triton_lookup_walk_dist(
        walk_dist_ref,
        walk_target_col_ref,
        src=safe_held,
        dst=safe_obj_goal,
        b_idx=b_idx,
        n_areas=n_areas,
        mask=held_wp_valid,
        cfg=cfg,
        load_fn=load_fn,
    )
    use_held_wp = held_wp_valid & jnp.isfinite(wd_held) & ((~jnp.isfinite(wd_cur)) | (wd_held <= wd_cur))
    held_c_row = b_idx * jnp.int32(cfg.area_cap) + safe_held if cfg.batched_centers else safe_held
    held_x = load_fn(centers_ref.at[held_c_row, 0], mask=use_held_wp, other=zero)
    held_y = load_fn(centers_ref.at[held_c_row, 1], mask=use_held_wp, other=zero)
    held_z = load_fn(centers_ref.at[held_c_row, 2], mask=use_held_wp, other=zero)

    nav_tx = jnp.where(use_held_wp, held_x, jnp.where(valid_hop, hop_tx, goal_x))
    nav_ty = jnp.where(use_held_wp, held_y, jnp.where(valid_hop, hop_ty, goal_y))
    hop_z = jnp.where(use_held_wp, held_z, hop_z_raw)
    return nav_tx, nav_ty, hop_z, valid_hop | use_held_wp, goal_area_z


def _triton_ray_avoid_and_stall(
    ray_dists_ref: Any,
    ray_dirs_ref: Any,
    *,
    move_x: jax.Array,
    move_y: jax.Array,
    vx: jax.Array,
    vy: jax.Array,
    cur_tick: jax.Array,
    safe_idx: jax.Array,
    a_idx: jax.Array,
    is_live: jax.Array,
    need_move: jax.Array,
    sees_enemy: jax.Array,
    num_rays: int,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Blend ``ray_ring`` wall repulsion and deterministic tangential stall nudge in registers."""
    zero = jnp.float32(0.0)
    z_vec = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)

    if num_rays > 0:
        wall_thresh = jnp.float32(_WALL_REPULSE_DIST)
        inv_thresh = jnp.float32(1.0 / _WALL_REPULSE_DIST)

        def ray_body(r_i: jax.Array, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            ax, ay = carry
            d = jnp.clip(
                load_fn(ray_dists_ref.at[safe_idx, r_i], mask=is_live, other=jnp.float32(1.0)),
                zero,
                jnp.float32(1.0),
            )
            pressure = jnp.where(d < wall_thresh, (wall_thresh - d) * inv_thresh, zero)
            r_vec = jnp.broadcast_to(r_i, (PALLAS_BLOCK_SIZE,))
            rdx = load_fn(ray_dirs_ref.at[r_vec, 0], mask=is_live, other=zero)
            rdy = load_fn(ray_dirs_ref.at[r_vec, 1], mask=is_live, other=zero)
            return ax - rdx * pressure, ay - rdy * pressure

        avoid_raw_x, avoid_raw_y = jax.lax.fori_loop(jnp.int32(0), jnp.int32(num_rays), ray_body, (z_vec, z_vec))
        avoid_x, avoid_y, avoid_norm = _triton_normalize_xy(avoid_raw_x, avoid_raw_y)
        blend_x, blend_y, _ = _triton_normalize_xy(
            move_x + jnp.float32(_WALL_AVOID_WEIGHT) * avoid_x,
            move_y + jnp.float32(_WALL_AVOID_WEIGHT) * avoid_y,
        )
        has_avoid = avoid_norm > jnp.float32(1e-4)
        steer_x = jnp.where(has_avoid, blend_x, move_x)
        steer_y = jnp.where(has_avoid, blend_y, move_y)
    else:
        steer_x, steer_y = move_x, move_y

    horiz_speed = jnp.sqrt(vx * vx + vy * vy)
    is_stalled = is_live & need_move & (~sees_enemy) & (horiz_speed < jnp.float32(_STALL_SPEED_THRESHOLD))
    tan_x, tan_y = zero - steer_y, steer_x
    phase = (cur_tick // jnp.int32(_STALL_NUDGE_PERIOD) + a_idx) % jnp.int32(2)
    nudge_sign = (phase * jnp.int32(2) - jnp.int32(1)).astype(jnp.float32)
    nudged_x, nudged_y, _ = _triton_normalize_xy(steer_x + tan_x * nudge_sign, steer_y + tan_y * nudge_sign)
    return jnp.where(is_stalled, nudged_x, steer_x), jnp.where(is_stalled, nudged_y, steer_y)


def _triton_nav_steer_active_block(
    refs: tuple[Any, ...],
    *,
    safe_idx: jax.Array,
    b_idx: jax.Array,
    a_idx: jax.Array,
    f1: jax.Array,
    is_live: jax.Array,
    cfg: _NavTableCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run active-block nav resolution, goal steering, wall avoidance, and stall nudge."""
    (
        grid_ref,
        meta_ref,
        centers_ref,
        rects_ref,
        walk_next_ref,
        walk_dist_ref,
        walk_target_col_ref,
        num_areas_ref,
        pos_ref,
        vel_xy_ref,
        raw_area_ref,
        held_wp_ref,
        obj_goal_area_ref,
        obj_xyz_ref,
        patrol_area_ref,
        patrol_xyz_ref,
        engage_xyz_ref,
        raw_anchor_xyz_ref,
        arrive_r_ref,
        tick_ref,
        ray_dists_ref,
        ray_dirs_ref,
        flags2_ref,
    ) = refs
    zero = jnp.float32(0.0)
    i32_zero = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32)
    f2 = load_fn(flags2_ref.at[safe_idx], mask=is_live, other=jnp.uint8(0)).astype(jnp.int32)
    is_att = (f1 & jnp.int32(_F1_IS_ATT)) != jnp.int32(0)
    has_obj = (f1 & jnp.int32(_F1_HAS_OBJ)) != jnp.int32(0)
    is_cache = (f1 & jnp.int32(_F1_IS_CACHE)) != jnp.int32(0)
    on_ground = (f1 & jnp.int32(_F1_ON_GROUND)) != jnp.int32(0)
    sees_enemy = (f1 & jnp.int32(_F1_SEES_ENEMY)) != jnp.int32(0)
    use_engage = (f1 & jnp.int32(_F1_USE_ENGAGE)) != jnp.int32(0)
    use_patrol_route = (f1 & jnp.int32(_F1_USE_PATROL_ROUTE)) != jnp.int32(0)
    use_anchor_spread = (f2 & jnp.int32(_F2_USE_ANCHOR_SPREAD)) != jnp.int32(0)
    use_rally_obj = (f2 & jnp.int32(_F2_USE_RALLY_OBJ)) != jnp.int32(0)

    px = load_fn(pos_ref.at[safe_idx, 0], mask=is_live, other=zero)
    py = load_fn(pos_ref.at[safe_idx, 1], mask=is_live, other=zero)
    pz = load_fn(pos_ref.at[safe_idx, 2], mask=is_live, other=zero)
    raw_area = load_fn(raw_area_ref.at[safe_idx], mask=is_live, other=jnp.int32(NO_INDEX))
    safe_cur = jnp.clip(raw_area, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    obj_goal_area = load_fn(obj_goal_area_ref.at[safe_idx], mask=is_live, other=jnp.int32(0))
    obj_x = load_fn(obj_xyz_ref.at[b_idx, 0], mask=is_live, other=zero)
    obj_y = load_fn(obj_xyz_ref.at[b_idx, 1], mask=is_live, other=zero)
    cur_tick = load_fn(tick_ref.at[b_idx], mask=is_live, other=jnp.int32(0))

    need_lookup = is_live & (use_engage | use_anchor_spread)
    resolved_area = jax.lax.cond(
        _any_lane_triton(need_lookup),
        lambda: _triton_area_grid_lookup(
            (
                grid_ref,
                meta_ref,
                centers_ref,
                walk_dist_ref,
                walk_target_col_ref,
                num_areas_ref,
                engage_xyz_ref,
                raw_anchor_xyz_ref,
            ),
            safe_idx=safe_idx,
            b_idx=b_idx,
            safe_cur=safe_cur,
            obj_goal_area=obj_goal_area,
            is_live=is_live,
            use_engage=use_engage,
            use_anchor_spread=use_anchor_spread,
            need_lookup=need_lookup,
            cfg=cfg,
            load_fn=load_fn,
        ),
        lambda: i32_zero,
    )

    pat_area = load_fn(patrol_area_ref.at[safe_idx], mask=is_live & use_patrol_route, other=jnp.int32(0))
    pat_x = load_fn(patrol_xyz_ref.at[safe_idx, 0], mask=is_live & use_patrol_route, other=zero)
    pat_y = load_fn(patrol_xyz_ref.at[safe_idx, 1], mask=is_live & use_patrol_route, other=zero)
    eng_x = load_fn(engage_xyz_ref.at[safe_idx, 0], mask=is_live & use_engage, other=zero)
    eng_y = load_fn(engage_xyz_ref.at[safe_idx, 1], mask=is_live & use_engage, other=zero)
    safe_res = jnp.clip(resolved_area, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    res_c_row = b_idx * jnp.int32(cfg.area_cap) + safe_res if cfg.batched_centers else safe_res
    anc_cx = load_fn(centers_ref.at[res_c_row, 0], mask=is_live & use_anchor_spread, other=zero)
    anc_cy = load_fn(centers_ref.at[res_c_row, 1], mask=is_live & use_anchor_spread, other=zero)

    use_custom_goal = use_engage | use_patrol_route | use_anchor_spread
    goal_area = jnp.where(
        use_engage,
        resolved_area,
        jnp.where(use_patrol_route, pat_area, jnp.where(use_anchor_spread, resolved_area, obj_goal_area)),
    )
    goal_x = jnp.where(
        use_engage, eng_x, jnp.where(use_patrol_route, pat_x, jnp.where(use_anchor_spread, anc_cx, obj_x))
    )
    goal_y = jnp.where(
        use_engage, eng_y, jnp.where(use_patrol_route, pat_y, jnp.where(use_anchor_spread, anc_cy, obj_y))
    )
    use_patrol_hold = use_custom_goal & (~use_rally_obj)

    nav_tx, nav_ty, hop_z, has_hop_for_jump, goal_area_z = _triton_nav_hop_and_portal(
        (centers_ref, rects_ref, walk_next_ref, walk_dist_ref, walk_target_col_ref, num_areas_ref, held_wp_ref),
        px=px,
        py=py,
        raw_area=raw_area,
        safe_cur=safe_cur,
        goal_area=goal_area,
        obj_goal_area=obj_goal_area,
        goal_x=goal_x,
        goal_y=goal_y,
        cur_tick=cur_tick,
        safe_idx=safe_idx,
        b_idx=b_idx,
        is_live=is_live,
        use_patrol_hold=use_patrol_hold,
        use_anchor_spread=use_anchor_spread,
        cfg=cfg,
        load_fn=load_fn,
    )

    to_goal_x, to_goal_y, dist_to_hop = _triton_normalize_xy(nav_tx - px, nav_ty - py)
    to_cache_x, to_cache_y, dist_to_obj = _triton_normalize_xy(obj_x - px, obj_y - py)
    dist_to_goal = jnp.sqrt((goal_x - px) * (goal_x - px) + (goal_y - py) * (goal_y - py))
    eff_arrive_r = load_fn(arrive_r_ref.at[b_idx], mask=is_live, other=zero)
    hold_r = jnp.where(
        is_att,
        jnp.where(is_cache, jnp.float32(_CACHE_HOLD_RADIUS), eff_arrive_r * jnp.float32(0.5)),
        jnp.where(use_patrol_hold, jnp.float32(_PATROL_HOLD_RADIUS), eff_arrive_r),
    )
    retreat = has_obj & is_att & is_cache & (dist_to_obj < jnp.float32(_CACHE_RETREAT_RADIUS))
    wrong_floor = (
        (goal_area >= jnp.int32(0))
        & (goal_area < jnp.int32(cfg.area_cap))
        & (jnp.abs(goal_area_z - pz) > jnp.float32(_GOAL_FLOOR_MAX_Z_DIFF))
    )
    need_move = (use_custom_goal | has_obj) & (
        retreat | (((dist_to_goal > hold_r) | wrong_floor) & (dist_to_hop > jnp.float32(1e-3)))
    )
    want_jump = is_live & need_move & has_hop_for_jump & on_ground & ((hop_z - pz) > jnp.float32(_LEDGE_JUMP_DELTA_Z))
    steer_x, steer_y = _triton_ray_avoid_and_stall(
        ray_dists_ref,
        ray_dirs_ref,
        move_x=jnp.where(retreat, zero - to_cache_x, to_goal_x),
        move_y=jnp.where(retreat, zero - to_cache_y, to_goal_y),
        vx=load_fn(vel_xy_ref.at[safe_idx, 0], mask=is_live, other=zero),
        vy=load_fn(vel_xy_ref.at[safe_idx, 1], mask=is_live, other=zero),
        cur_tick=cur_tick,
        safe_idx=safe_idx,
        a_idx=a_idx,
        is_live=is_live,
        need_move=need_move,
        sees_enemy=sees_enemy,
        num_rays=cfg.num_rays,
        load_fn=load_fn,
    )
    return (
        jnp.where(is_live, steer_x, zero),
        jnp.where(is_live, steer_y, zero),
        (is_live & need_move).astype(jnp.uint8),
        want_jump.astype(jnp.uint8),
    )


def _make_nav_steer_kernel(
    cfg: _NavTableCfg,
    *,
    load_fn: Any,
    store_fn: Any,
) -> Any:
    """Build fused tactical area_grid lookup, nav-hop/portal/waypoint, ray-avoid, and stall kernel."""

    def kernel(  # noqa: PLR0917
        grid_ref: Any,
        meta_ref: Any,
        centers_ref: Any,
        rects_ref: Any,
        walk_next_ref: Any,
        walk_dist_ref: Any,
        walk_target_col_ref: Any,
        num_areas_ref: Any,
        pos_ref: Any,
        vel_xy_ref: Any,
        raw_area_ref: Any,
        held_wp_ref: Any,
        obj_goal_area_ref: Any,
        obj_xyz_ref: Any,
        patrol_area_ref: Any,
        patrol_xyz_ref: Any,
        engage_xyz_ref: Any,
        raw_anchor_xyz_ref: Any,
        arrive_r_ref: Any,
        tick_ref: Any,
        ray_dists_ref: Any,
        ray_dirs_ref: Any,
        flags1_ref: Any,
        flags2_ref: Any,
        out_sx_ref: Any,
        out_sy_ref: Any,
        out_need_ref: Any,
        out_jump_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(cfg.total_agents)
        safe_idx = jnp.minimum(idx, jnp.int32(cfg.total_agents - 1))
        b_idx = safe_idx // jnp.int32(cfg.num_agents)
        a_idx = safe_idx - b_idx * jnp.int32(cfg.num_agents)

        z_vec = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
        u8_zero = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8)
        f1 = load_fn(flags1_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)).astype(jnp.int32)
        is_live = in_bounds & ((f1 & jnp.int32(_F1_LIVE)) != jnp.int32(0))
        active_refs = (
            grid_ref,
            meta_ref,
            centers_ref,
            rects_ref,
            walk_next_ref,
            walk_dist_ref,
            walk_target_col_ref,
            num_areas_ref,
            pos_ref,
            vel_xy_ref,
            raw_area_ref,
            held_wp_ref,
            obj_goal_area_ref,
            obj_xyz_ref,
            patrol_area_ref,
            patrol_xyz_ref,
            engage_xyz_ref,
            raw_anchor_xyz_ref,
            arrive_r_ref,
            tick_ref,
            ray_dists_ref,
            ray_dirs_ref,
            flags2_ref,
        )
        out_sx, out_sy, out_need, out_jump = jax.lax.cond(
            _any_lane_triton(is_live),
            lambda: _triton_nav_steer_active_block(
                active_refs,
                safe_idx=safe_idx,
                b_idx=b_idx,
                a_idx=a_idx,
                f1=f1,
                is_live=is_live,
                cfg=cfg,
                load_fn=load_fn,
            ),
            lambda: (z_vec, z_vec, u8_zero, u8_zero),
        )
        store_fn(out_sx_ref.at[idx], out_sx)
        store_fn(out_sy_ref.at[idx], out_sy)
        store_fn(out_need_ref.at[idx], out_need)
        store_fn(out_jump_ref.at[idx], out_jump)

    return kernel


def _flatten_nav_tables(
    tables: SimStaticTables,
    *,
    batch_size: int,
    num_agents: int,
    num_rays: int,
) -> tuple[
    _NavTableCfg,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Flatten batched/unbatched nav tables into 2D buffers and build ``_NavTableCfg``."""
    assert tables.area_grid is not None
    assert tables.area_grid_meta is not None
    area_grid = tables.area_grid.astype(jnp.int32)
    area_meta = tables.area_grid_meta.astype(jnp.float32)
    centers = tables.area_centers.astype(jnp.float32)
    rects = tables.area_rects.astype(jnp.float32)
    walk_next = tables.walk_next.astype(jnp.int32)
    walk_dist = tables.walk_dist.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    walk_cols = int(walk_next.shape[-1])

    batched_grid = area_grid.ndim == 4
    batched_centers = centers.ndim == 3
    batched_rects = rects.ndim == 3
    batched_walk_next = walk_next.ndim == 3
    batched_walk_dist = walk_dist.ndim == 3
    has_walk_target_col = tables.walk_target_col is not None
    batched_walk_target_col = False

    if batched_grid:
        grid_size, k_slots = int(area_grid.shape[1]), int(area_grid.shape[3])
        grid_2d = area_grid.reshape(batch_size * grid_size * grid_size, k_slots)
        meta_2d = area_meta.reshape(batch_size, 3)
    else:
        grid_size, k_slots = int(area_grid.shape[0]), int(area_grid.shape[2])
        grid_2d = area_grid.reshape(grid_size * grid_size, k_slots)
        meta_2d = jnp.broadcast_to(area_meta[None, :3], (batch_size, 3))

    centers_2d = centers.reshape(batch_size * area_cap, 3) if batched_centers else centers
    rects_2d = rects.reshape(batch_size * area_cap, 4) if batched_rects else rects
    walk_next_2d = walk_next.reshape(batch_size * area_cap, walk_cols) if batched_walk_next else walk_next
    walk_dist_2d = walk_dist.reshape(batch_size * area_cap, walk_cols) if batched_walk_dist else walk_dist
    if tables.walk_target_col is not None:
        wtc = tables.walk_target_col.astype(jnp.int32)
        batched_walk_target_col = wtc.ndim == 2
        walk_target_col_1d = wtc.reshape(batch_size * area_cap) if batched_walk_target_col else wtc.reshape(area_cap)
    else:
        walk_target_col_1d = jnp.full((1,), NO_INDEX, dtype=jnp.int32)
    num_areas_arr = tables.num_areas.astype(jnp.int32)
    num_areas_1d = (
        jnp.broadcast_to(num_areas_arr[None], (batch_size,))
        if num_areas_arr.ndim == 0
        else num_areas_arr.reshape(batch_size)
    )
    cfg = _NavTableCfg(
        total_agents=batch_size * num_agents,
        num_agents=num_agents,
        grid_size=grid_size,
        k_slots=k_slots,
        area_cap=area_cap,
        walk_cols=walk_cols,
        num_rays=num_rays,
        batched_grid=batched_grid,
        batched_centers=batched_centers,
        batched_rects=batched_rects,
        batched_walk_next=batched_walk_next,
        batched_walk_dist=batched_walk_dist,
        has_walk_target_col=has_walk_target_col,
        batched_walk_target_col=batched_walk_target_col,
    )
    return (
        cfg,
        grid_2d,
        meta_2d,
        centers_2d,
        rects_2d,
        walk_next_2d,
        walk_dist_2d,
        walk_target_col_1d,
        num_areas_1d,
    )


def scripted_nav_steer_pallas(
    tables: SimStaticTables,
    *,
    pos: jax.Array,
    vel_xy: jax.Array,
    raw_area_idx: jax.Array,
    held_wp_idx: jax.Array,
    obj_goal_area: jax.Array,
    obj_xyz: jax.Array,
    patrol_area: jax.Array,
    patrol_xyz: jax.Array,
    engage_xyz: jax.Array,
    raw_anchor_xyz: jax.Array,
    arrive_radius: float | jax.Array,
    tick: jax.Array,
    ray_ring: jax.Array,
    live: jax.Array,
    is_att: jax.Array,
    has_obj: jax.Array,
    is_cache: jax.Array,
    on_ground: jax.Array,
    sees_enemy: jax.Array,
    use_engage: jax.Array,
    use_patrol_route: jax.Array,
    use_anchor_spread: jax.Array,
    use_rally_obj: jax.Array,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run fused nav area resolution, hop/portal/waypoint selection, wall avoid, and stall nudge.

    Returns ``(steer_dir[B, A, 2], need_advance[B, A], want_jump[B, A])``.
    """
    batch_size, num_agents = int(live.shape[0]), int(live.shape[1])
    total_agents = batch_size * num_agents
    if total_agents == 0:
        return (
            jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32),
            jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        )

    num_rays = int(ray_ring.shape[-2])
    (
        cfg,
        grid_2d,
        meta_2d,
        centers_2d,
        rects_2d,
        walk_next_2d,
        walk_dist_2d,
        walk_target_col_1d,
        num_areas_1d,
    ) = _flatten_nav_tables(tables, batch_size=batch_size, num_agents=num_agents, num_rays=num_rays)
    arrive_arr = jnp.asarray(arrive_radius, dtype=jnp.float32)
    arrive_1d = (
        jnp.broadcast_to(arrive_arr[None], (batch_size,)) if arrive_arr.ndim == 0 else arrive_arr.reshape(batch_size)
    )
    if num_rays > 0:
        ray_dists_2d = ray_ring[..., 0].astype(jnp.float32).reshape(total_agents, num_rays)
        angles = jnp.arange(num_rays, dtype=jnp.float32) * jnp.float32(2.0 * math.pi / num_rays)
        ray_dirs_2d = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)
    else:
        ray_dists_2d = jnp.zeros((total_agents, 1), dtype=jnp.float32)
        ray_dirs_2d = jnp.zeros((1, 2), dtype=jnp.float32)

    flags1 = (
        live.astype(jnp.uint8) * jnp.uint8(_F1_LIVE)
        + is_att.astype(jnp.uint8) * jnp.uint8(_F1_IS_ATT)
        + jnp.broadcast_to(has_obj[:, None], (batch_size, num_agents)).astype(jnp.uint8) * jnp.uint8(_F1_HAS_OBJ)
        + jnp.broadcast_to(is_cache[:, None], (batch_size, num_agents)).astype(jnp.uint8) * jnp.uint8(_F1_IS_CACHE)
        + on_ground.astype(jnp.uint8) * jnp.uint8(_F1_ON_GROUND)
        + sees_enemy.astype(jnp.uint8) * jnp.uint8(_F1_SEES_ENEMY)
        + use_engage.astype(jnp.uint8) * jnp.uint8(_F1_USE_ENGAGE)
        + use_patrol_route.astype(jnp.uint8) * jnp.uint8(_F1_USE_PATROL_ROUTE)
    ).reshape(total_agents)
    flags2 = (
        use_anchor_spread.astype(jnp.uint8) * jnp.uint8(_F2_USE_ANCHOR_SPREAD)
        + use_rally_obj.astype(jnp.uint8) * jnp.uint8(_F2_USE_RALLY_OBJ)
    ).reshape(total_agents)

    num_blocks = (total_agents + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    padded_total = num_blocks * PALLAS_BLOCK_SIZE
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    kernel = _make_nav_steer_kernel(cfg, load_fn=triton_mod.load, store_fn=triton_mod.store)

    f_spec = jax.ShapeDtypeStruct((padded_total,), jnp.float32)
    u8_spec = jax.ShapeDtypeStruct((padded_total,), jnp.uint8)
    sx_p, sy_p, need_u8, jump_u8 = pl.pallas_call(
        kernel,
        out_shape=(f_spec, f_spec, u8_spec, u8_spec),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret),
        name="scripted_nav_steer_pallas",
    )(
        grid_2d,
        meta_2d,
        centers_2d,
        rects_2d,
        walk_next_2d,
        walk_dist_2d,
        walk_target_col_1d,
        num_areas_1d,
        pos.astype(jnp.float32).reshape(total_agents, 3),
        vel_xy.astype(jnp.float32).reshape(total_agents, 2),
        raw_area_idx.astype(jnp.int32).reshape(total_agents),
        held_wp_idx.astype(jnp.int32).reshape(total_agents),
        obj_goal_area.astype(jnp.int32).reshape(total_agents),
        obj_xyz.astype(jnp.float32).reshape(batch_size, 3),
        patrol_area.astype(jnp.int32).reshape(total_agents),
        patrol_xyz.astype(jnp.float32).reshape(total_agents, 3),
        engage_xyz.astype(jnp.float32).reshape(total_agents, 3),
        raw_anchor_xyz.astype(jnp.float32).reshape(total_agents, 3),
        arrive_1d,
        tick.astype(jnp.int32).reshape(batch_size),
        ray_dists_2d,
        ray_dirs_2d,
        flags1,
        flags2,
    )
    steer_dir = jnp.stack([sx_p[:total_agents], sy_p[:total_agents]], axis=-1).reshape(batch_size, num_agents, 2)
    return (
        steer_dir,
        (need_u8[:total_agents] != jnp.uint8(0)).reshape(batch_size, num_agents),
        (jump_u8[:total_agents] != jnp.uint8(0)).reshape(batch_size, num_agents),
    )


__all__ = [
    "PALLAS_BLOCK_SIZE",
    "resolve_scripted_use_pallas",
    "scripted_nav_steer_pallas",
    "scripted_perception_lof_pallas",
    "supports_pallas_scripted_policy",
]
