"""Fused native CUDA C++ (NVRTC + ``jax.ffi``) scripted NPC policy kernel.

Replaces the two per-tick Pallas-Triton scripted policy kernels
(``scripted_perception_lof_pallas`` and ``scripted_nav_steer_pallas``) plus the
surrounding XLA tactical-role, cache-ordnance, aim-noise, firing, reload, stance,
sprint, and lean assembly inside :func:`mapgen.sim.core.scripted_policy.scripted_sim_action`
with a single fused SIMT CUDA C++ kernel (``cuda_scripted_policy_kernel``).

Multiple batch lanes are packed into each thread block (up to 256 threads/block,
``lanes_per_block = min(B, max(1, 256 // A))``) so all agents of a batch lane
share one thread block, publish ``(pos, chest_z, team, flags, dist_to_cache)`` to
``__shared__`` memory with a single ``__syncthreads()``, and then execute
defender role assignment, pairwise enemy visibility, investigation cues,
teammate line-of-fire checks, ``area_grid`` candidate resolution, ``walk_next``
hops + portal midpoints + held-waypoint fallback, ``ray_ring`` wall repulsion,
stall recovery, cache C4 throw/detonation, and final action synthesis in one
command-buffer-compatible ``cuLaunchKernel`` call.
"""

from __future__ import annotations

import math
from typing import Final

import jax
import jax.numpy as jnp

from mapgen.sim.core._cuda_ffi import make_cuda_ffi_call
from mapgen.sim.core._movement_constants import MoveAction
from mapgen.sim.core.ballistics import (
    _BODY_HEIGHT_CROUCH,
    _BODY_HEIGHT_PRONE,
    _BODY_HEIGHT_STAND,
    _CHEST_AIM_FRAC_CROUCH,
    _CHEST_AIM_FRAC_PRONE,
    _CHEST_AIM_FRAC_STAND,
    _DEFAULT_EYE_CROUCH,
    _DEFAULT_EYE_PRONE,
    _DEFAULT_EYE_STAND,
    CombatAction,
)
from mapgen.sim.core.explosives import (
    DEFAULT_GRAVITY,
    ORD_C4,
    ORD_NONE,
    make_ordnance_action,
)
from mapgen.sim.core.scripted_policy_pallas import (
    _flatten_nav_tables,
    supports_pallas_scripted_policy,
)
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_NONE,
    WEAPON_SLOT_KNIFE,
    SimConfig,
    SimState,
    SimStaticTables,
)
from mapgen.sim.core.step import SimAction

CUDA_SCRIPTED_POLICY_KERNEL_NAME: Final[str] = "cuda_scripted_policy_kernel"
MAX_CUDA_SCRIPTED_AGENTS: Final[int] = 256
_MAX_BLOCK_THREADS: Final[int] = 256

# Lane flag bits.
_LF_HAS_OBJ: Final[int] = 1
_LF_IS_CACHE: Final[int] = 2
_LF_HAS_ATT_SPAWN: Final[int] = 4
_LF_HAS_PATROL_ROUTE: Final[int] = 8
_LF_OBJ_CAP_OR_COUNTER: Final[int] = 16

# Agent flag bits.
_AF_LIVE: Final[int] = 1
_AF_ON_GROUND: Final[int] = 2
_AF_SRC_SHOOTING: Final[int] = 4
_AF_SUPPRESSED_WPN: Final[int] = 8
_AF_IS_SHOTGUN: Final[int] = 16

# Policy geometry and combat constants matching mapgen.sim.core.scripted_policy.
_PORTAL_TOUCH_TOL: Final[float] = 8.0
_PORTAL_ARRIVE_RADIUS: Final[float] = 24.0
_LEDGE_JUMP_DELTA_Z: Final[float] = 14.0
_WALL_REPULSE_DIST: Final[float] = 0.15
_WALL_AVOID_WEIGHT: Final[float] = 0.45
_STALL_SPEED_THRESHOLD: Final[float] = 5.0
_STALL_NUDGE_PERIOD: Final[int] = 15
_HELD_WAYPOINT_PHASE_TICKS: Final[int] = 30
_GOAL_FLOOR_MAX_Z_DIFF: Final[float] = 64.0
_CACHE_THROW_RANGE: Final[float] = 320.0
_CACHE_HOLD_RADIUS: Final[float] = 305.0
_CACHE_RETREAT_RADIUS: Final[float] = 285.0
_CACHE_THROW_HEIGHT: Final[float] = 52.0
_CACHE_THROW_FLIGHT_S: Final[float] = 0.5
_CACHE_DETONATE_RADIUS: Final[float] = 80.0
_CACHE_SETTLE_SPEED: Final[float] = 15.0
_Z_DISTANCE_WEIGHT: Final[float] = 2.0
_AIM_ERR_STAND_MULT: Final[float] = 1.25
_AIM_ERR_PRONE_MULT: Final[float] = 0.75
_AIM_ERR_MOVE_SPEED_REF: Final[float] = 250.0
_AIM_ERR_MOVE_MAX_BONUS: Final[float] = 0.50
_AIM_ERR_DIST_REF: Final[float] = 300.0
_AIM_ERR_DIST_MIN_MULT: Final[float] = 0.85
_AIM_ERR_DIST_MAX_MULT: Final[float] = 1.05
_ANCHOR_SPREAD_SPAWN_DIST_FRAC: Final[float] = 0.20
_PATROL_GUNSHOT_MAX_DIST: Final[float] = 1800.0
_PATROL_GUNSHOT_SUPPRESSED_SCALE: Final[float] = 0.35
_PATROL_ORDNANCE_HEAR_DIST: Final[float] = 2400.0
_PATROL_CONTEST_RADIUS_MULT: Final[float] = 2.0
_PATROL_HOLD_RADIUS: Final[float] = 64.0
_LOF_CLEARANCE_NORMAL: Final[float] = 32.0
_LOF_CLEARANCE_SHOTGUN: Final[float] = 64.0


def _f32_lit(val: float) -> str:
    return f"{float(val)!r}f"


_CUDA_TYPEDEFS: Final[str] = """typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
"""


def _build_constants_header() -> str:
    lines = [
        f"static constexpr int32_t K_NO_INDEX = {int(NO_INDEX)};",
        f"static constexpr int8_t K_TEAM_NONE = {int(TEAM_NONE)};",
        f"static constexpr int8_t K_STANCE_STAND = {int(STANCE_STAND)};",
        f"static constexpr int8_t K_STANCE_CROUCH = {int(STANCE_CROUCH)};",
        f"static constexpr int8_t K_STANCE_PRONE = {int(STANCE_PRONE)};",
        f"static constexpr int8_t K_ORD_NONE = {int(ORD_NONE)};",
        f"static constexpr int8_t K_ORD_C4 = {int(ORD_C4)};",
        f"static constexpr float K_TWO_PI = {_f32_lit(2.0 * math.pi)};",
        f"static constexpr float K_RAD_TO_DEG = {_f32_lit(180.0 / math.pi)};",
        f"static constexpr float K_EYE_STAND = {_f32_lit(_DEFAULT_EYE_STAND)};",
        f"static constexpr float K_EYE_CROUCH = {_f32_lit(_DEFAULT_EYE_CROUCH)};",
        f"static constexpr float K_EYE_PRONE = {_f32_lit(_DEFAULT_EYE_PRONE)};",
        f"static constexpr float K_CHEST_STAND = {_f32_lit(_BODY_HEIGHT_STAND * _CHEST_AIM_FRAC_STAND)};",
        f"static constexpr float K_CHEST_CROUCH = {_f32_lit(_BODY_HEIGHT_CROUCH * _CHEST_AIM_FRAC_CROUCH)};",
        f"static constexpr float K_CHEST_PRONE = {_f32_lit(_BODY_HEIGHT_PRONE * _CHEST_AIM_FRAC_PRONE)};",
        f"static constexpr float K_PORTAL_TOUCH_TOL = {_f32_lit(_PORTAL_TOUCH_TOL)};",
        f"static constexpr float K_PORTAL_ARRIVE_RADIUS = {_f32_lit(_PORTAL_ARRIVE_RADIUS)};",
        f"static constexpr float K_LEDGE_JUMP_DELTA_Z = {_f32_lit(_LEDGE_JUMP_DELTA_Z)};",
        f"static constexpr float K_WALL_REPULSE_DIST = {_f32_lit(_WALL_REPULSE_DIST)};",
        f"static constexpr float K_WALL_AVOID_WEIGHT = {_f32_lit(_WALL_AVOID_WEIGHT)};",
        f"static constexpr float K_STALL_SPEED_THRESHOLD = {_f32_lit(_STALL_SPEED_THRESHOLD)};",
        f"static constexpr int32_t K_STALL_NUDGE_PERIOD = {int(_STALL_NUDGE_PERIOD)};",
        f"static constexpr int32_t K_HELD_WAYPOINT_PHASE_TICKS = {int(_HELD_WAYPOINT_PHASE_TICKS)};",
        f"static constexpr float K_GOAL_FLOOR_MAX_Z_DIFF = {_f32_lit(_GOAL_FLOOR_MAX_Z_DIFF)};",
        f"static constexpr float K_CACHE_THROW_RANGE = {_f32_lit(_CACHE_THROW_RANGE)};",
        f"static constexpr float K_CACHE_HOLD_RADIUS = {_f32_lit(_CACHE_HOLD_RADIUS)};",
        f"static constexpr float K_CACHE_RETREAT_RADIUS = {_f32_lit(_CACHE_RETREAT_RADIUS)};",
        f"static constexpr float K_CACHE_THROW_HEIGHT = {_f32_lit(_CACHE_THROW_HEIGHT)};",
        f"static constexpr float K_CACHE_THROW_FLIGHT_S = {_f32_lit(_CACHE_THROW_FLIGHT_S)};",
        f"static constexpr float K_CACHE_HALF_G_T = {_f32_lit(0.5 * DEFAULT_GRAVITY * _CACHE_THROW_FLIGHT_S)};",
        f"static constexpr float K_CACHE_DETONATE_RADIUS = {_f32_lit(_CACHE_DETONATE_RADIUS)};",
        f"static constexpr float K_CACHE_SETTLE_SPEED = {_f32_lit(_CACHE_SETTLE_SPEED)};",
        f"static constexpr float K_Z_DISTANCE_WEIGHT = {_f32_lit(_Z_DISTANCE_WEIGHT)};",
        f"static constexpr float K_AIM_ERR_STAND_MULT = {_f32_lit(_AIM_ERR_STAND_MULT)};",
        f"static constexpr float K_AIM_ERR_PRONE_MULT = {_f32_lit(_AIM_ERR_PRONE_MULT)};",
        f"static constexpr float K_AIM_ERR_MOVE_SPEED_REF = {_f32_lit(_AIM_ERR_MOVE_SPEED_REF)};",
        f"static constexpr float K_AIM_ERR_MOVE_MAX_BONUS = {_f32_lit(_AIM_ERR_MOVE_MAX_BONUS)};",
        f"static constexpr float K_AIM_ERR_DIST_REF = {_f32_lit(_AIM_ERR_DIST_REF)};",
        f"static constexpr float K_AIM_ERR_DIST_MIN_MULT = {_f32_lit(_AIM_ERR_DIST_MIN_MULT)};",
        f"static constexpr float K_AIM_ERR_DIST_MAX_MULT = {_f32_lit(_AIM_ERR_DIST_MAX_MULT)};",
        f"static constexpr float K_ANCHOR_SPREAD_SPAWN_DIST_FRAC = {_f32_lit(_ANCHOR_SPREAD_SPAWN_DIST_FRAC)};",
        f"static constexpr float K_PATROL_GUNSHOT_MAX_DIST = {_f32_lit(_PATROL_GUNSHOT_MAX_DIST)};",
        (
            "static constexpr float K_PATROL_GUNSHOT_SUPP_DIST = "
            f"{_f32_lit(_PATROL_GUNSHOT_MAX_DIST * _PATROL_GUNSHOT_SUPPRESSED_SCALE)};"
        ),
        f"static constexpr float K_PATROL_ORDNANCE_HEAR_DIST = {_f32_lit(_PATROL_ORDNANCE_HEAR_DIST)};",
        f"static constexpr float K_PATROL_CONTEST_RADIUS_MULT = {_f32_lit(_PATROL_CONTEST_RADIUS_MULT)};",
        f"static constexpr float K_PATROL_HOLD_RADIUS = {_f32_lit(_PATROL_HOLD_RADIUS)};",
        f"static constexpr float K_LOF_CLEARANCE_NORMAL = {_f32_lit(_LOF_CLEARANCE_NORMAL)};",
        f"static constexpr float K_LOF_CLEARANCE_SHOTGUN = {_f32_lit(_LOF_CLEARANCE_SHOTGUN)};",
    ]
    return "\n".join(lines) + "\n"


_CUDA_SCRIPTED_POLICY_BODY: Final[str] = r"""
static __device__ __forceinline__ float f_pos_inf() { return __int_as_float(0x7f800000); }
static __device__ __forceinline__ float f_neg_inf() { return __int_as_float(0xff800000); }
static __device__ __forceinline__ bool f_isfinite(float x) {
    return (x == x) && (x != f_pos_inf()) && (x != f_neg_inf());
}

static __device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

static __device__ __forceinline__ int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static __device__ __forceinline__ float wrap_yawf(float angle) {
    float x = angle + 180.0f;
    float wrapped = x - 360.0f * floorf(x * (1.0f / 360.0f)) - 180.0f;
    return (wrapped >= 180.0f) ? (wrapped - 360.0f) : wrapped;
}

static __device__ __forceinline__ void normalize_xy(
    float vx, float vy, float* out_ux, float* out_uy, float* out_norm
) {
    float norm = sqrtf(vx * vx + vy * vy);
    *out_norm = norm;
    if (norm > 1e-4f) {
        float inv = 1.0f / fmaxf(norm, 1e-5f);
        *out_ux = vx * inv;
        *out_uy = vy * inv;
    } else {
        *out_ux = 0.0f;
        *out_uy = 0.0f;
    }
}

static __device__ __forceinline__ float stance_eye_heightf(int8_t st, float motor_eye) {
    if (motor_eye > 0.0f) return motor_eye;
    if (st == K_STANCE_PRONE) return K_EYE_PRONE;
    if (st == K_STANCE_CROUCH) return K_EYE_CROUCH;
    return K_EYE_STAND;
}

static __device__ __forceinline__ float stance_chest_heightf(int8_t st) {
    if (st == K_STANCE_PRONE) return K_CHEST_PRONE;
    if (st == K_STANCE_CROUCH) return K_CHEST_CROUCH;
    return K_CHEST_STAND;
}

static __device__ __forceinline__ float lookup_walk_dist_dev(
    const float* __restrict__ walk_dist,
    const int32_t* __restrict__ walk_target_col,
    int32_t b, int32_t src, int32_t dst, int32_t n_areas, int32_t area_cap, int32_t walk_cols,
    int32_t batched_wd, int32_t has_wtc, int32_t batched_wtc
) {
    if (src < 0 || src >= area_cap || dst < 0 || dst >= area_cap) return f_pos_inf();
    int32_t row = batched_wd ? (b * area_cap + src) : src;
    if (has_wtc == 0) {
        return walk_dist[row * walk_cols + dst];
    }
    if (src == dst && src < n_areas) return 0.0f;
    int32_t wtc_idx = batched_wtc ? (b * area_cap + dst) : dst;
    int32_t col = walk_target_col[wtc_idx];
    if (col < 0 || col >= walk_cols) return f_pos_inf();
    return walk_dist[row * walk_cols + col];
}

static __device__ __forceinline__ int32_t lookup_walk_next_dev(
    const int32_t* __restrict__ walk_next,
    const int32_t* __restrict__ walk_target_col,
    int32_t b, int32_t src, int32_t dst, int32_t n_areas, int32_t area_cap, int32_t walk_cols,
    int32_t batched_wn, int32_t has_wtc, int32_t batched_wtc
) {
    if (src < 0 || src >= area_cap || dst < 0 || dst >= area_cap) return K_NO_INDEX;
    int32_t row = batched_wn ? (b * area_cap + src) : src;
    if (has_wtc == 0) {
        return walk_next[row * walk_cols + dst];
    }
    if (src == dst && src < n_areas) return src;
    int32_t wtc_idx = batched_wtc ? (b * area_cap + dst) : dst;
    int32_t col = walk_target_col[wtc_idx];
    if (col < 0 || col >= walk_cols) return K_NO_INDEX;
    return walk_next[row * walk_cols + col];
}

static __device__ __forceinline__ void eval_area_candidate(
    const float* __restrict__ area_centers,
    const float* __restrict__ walk_dist,
    const int32_t* __restrict__ walk_target_col,
    int32_t cand, int32_t b, int32_t n_areas, int32_t area_cap, int32_t walk_cols,
    int32_t batched_centers, int32_t batched_walk_dist, int32_t has_wtc, int32_t batched_wtc,
    int32_t safe_anchor,
    float lpx, float lpy, float lpz,
    float* best_r_d2, int32_t* best_r_a, bool* has_r,
    float* best_v_d2, int32_t* best_v_a, bool* has_v
) {
    if (cand < 0 || cand >= n_areas) return;
    int32_t safe_c = clamp_i32(cand, 0, area_cap - 1);
    int32_t c_row = batched_centers ? (b * area_cap + safe_c) : safe_c;
    float dx = lpx - area_centers[c_row * 3 + 0];
    float dy = lpy - area_centers[c_row * 3 + 1];
    float dz = (lpz - area_centers[c_row * 3 + 2]) * K_Z_DISTANCE_WEIGHT;
    float d2 = dx * dx + dy * dy + dz * dz;
    float wd = lookup_walk_dist_dev(
        walk_dist, walk_target_col, b, safe_anchor, safe_c, n_areas, area_cap, walk_cols,
        batched_walk_dist, has_wtc, batched_wtc
    );
    if (f_isfinite(wd)) {
        if (!(*has_r) || d2 < *best_r_d2) {
            *best_r_d2 = d2;
            *best_r_a = cand;
            *has_r = true;
        }
    }
    if (!(*has_v) || d2 < *best_v_d2) {
        *best_v_d2 = d2;
        *best_v_a = cand;
        *has_v = true;
    }
}

extern "C" __global__ void cuda_scripted_policy_kernel(
    // Input buffers (44)
    const int32_t* __restrict__ area_grid,
    const float* __restrict__ area_meta,
    const float* __restrict__ area_centers,
    const float* __restrict__ area_rects,
    const int32_t* __restrict__ walk_next,
    const float* __restrict__ walk_dist,
    const int32_t* __restrict__ walk_target_col,
    const int32_t* __restrict__ num_areas,
    const int32_t* __restrict__ tick,
    const float* __restrict__ obj_xyz,
    const float* __restrict__ att_spawn_xyz,
    const int32_t* __restrict__ wp_areas,
    const float* __restrict__ wp_xyz,
    const uint8_t* __restrict__ lane_flags,
    const float* __restrict__ lane_params,
    const float* __restrict__ ord_pos,
    const float* __restrict__ ord_vel,
    const int32_t* __restrict__ ord_owner,
    const int8_t* __restrict__ ord_kind,
    const uint8_t* __restrict__ ord_active,
    const float* __restrict__ pos,
    const float* __restrict__ vel,
    const float* __restrict__ yaw,
    const float* __restrict__ pitch,
    const float* __restrict__ health,
    const float* __restrict__ eye_height,
    const int8_t* __restrict__ stance,
    const int8_t* __restrict__ team,
    const int32_t* __restrict__ area_idx,
    const int32_t* __restrict__ waypoint_area_idx,
    const int32_t* __restrict__ obj_goal_area,
    const int16_t* __restrict__ ammo_in_clip,
    const int16_t* __restrict__ ammo_reserve,
    const int8_t* __restrict__ reload_kind,
    const float* __restrict__ suppression,
    const int16_t* __restrict__ blind_ticks,
    const int16_t* __restrict__ deaf_ticks,
    const float* __restrict__ deaf_hearing_scale,
    const uint8_t* __restrict__ agent_flags,
    const uint8_t* __restrict__ sight_matrix,
    const int32_t* __restrict__ last_seen_tick,
    const float* __restrict__ last_seen_pos,
    const float* __restrict__ ray_ring,
    const float* __restrict__ raw_yaw_noise,
    const float* __restrict__ raw_pitch_noise,
    // Output buffers (13)
    float* __restrict__ out_move_xy,
    float* __restrict__ out_yaw_delta,
    float* __restrict__ out_pitch_delta,
    int8_t* __restrict__ out_want_stance,
    uint8_t* __restrict__ out_want_sprint,
    uint8_t* __restrict__ out_want_jump,
    int8_t* __restrict__ out_want_lean,
    uint8_t* __restrict__ out_fire,
    uint8_t* __restrict__ out_reload,
    uint8_t* __restrict__ out_sights_up,
    int8_t* __restrict__ out_throw_kind,
    float* __restrict__ out_throw_vel,
    uint8_t* __restrict__ out_detonate_c4,
    // i32_args (18)
    int32_t batch_size,
    int32_t num_agents,
    int32_t lanes_per_block,
    int32_t grid_size,
    int32_t k_slots,
    int32_t area_cap,
    int32_t walk_cols,
    int32_t num_rays,
    int32_t num_ord,
    int32_t batched_grid,
    int32_t batched_centers,
    int32_t batched_rects,
    int32_t batched_walk_next,
    int32_t batched_walk_dist,
    int32_t has_walk_target_col,
    int32_t batched_walk_target_col,
    int32_t attacking_team,
    int32_t enable_sound,
    int32_t patrol_enabled,
    int32_t patrol_period_ticks,
    int32_t investigate_ticks,
    // f32_args (2)
    float defender_anchor_frac,
    float defender_anchor_spread_radius
) {
    __shared__ float s_px[256];
    __shared__ float s_py[256];
    __shared__ float s_pz[256];
    __shared__ float s_chest_z[256];
    __shared__ float s_dist_cache[256];
    __shared__ int8_t s_team[256];
    __shared__ uint8_t s_flags[256];

    // Shared flag bit layout:
    // bit 0 (1): live
    // bit 1 (2): src_shooting
    // bit 2 (4): suppressed_weapon
    // bit 3 (8): is_def
    // bit 4 (16): att_on_obj
    // bit 5 (32): in_throw_range
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t local_b = tid / num_agents;
    int32_t a = tid - local_b * num_agents;
    int32_t b = static_cast<int32_t>(blockIdx.x) * lanes_per_block + local_b;
    bool in_batch = (b < batch_size);

    int32_t idx = 0;
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float obj_x = 0.0f, obj_y = 0.0f, obj_z = 0.0f;
    float arrive_r = 0.0f, cover_hp = 0.0f, cover_sup = 0.0f;
    float max_yaw = 0.0f, max_pitch = 0.0f, fire_ang = 0.0f, aim_err_base = 0.0f;
    uint8_t lflags = 0u, aflags = 0u;
    int8_t my_team = K_TEAM_NONE, my_stance = K_STANCE_STAND;
    bool live = false, is_att = false, is_def = false;
    bool has_obj = false, is_cache = false, has_att_spawn = false, has_patrol_route = false;

    if (in_batch) {
        idx = b * num_agents + a;
        lflags = lane_flags[b];
        has_obj = (lflags & 1u) != 0u;
        is_cache = (lflags & 2u) != 0u;
        has_att_spawn = (lflags & 4u) != 0u;
        has_patrol_route = (lflags & 8u) != 0u;

        const float* lp = lane_params + b * 7;
        arrive_r = lp[0];
        cover_hp = lp[1];
        cover_sup = lp[2];
        max_yaw = lp[3];
        max_pitch = lp[4];
        fire_ang = lp[5];
        aim_err_base = lp[6];

        obj_x = obj_xyz[b * 3 + 0];
        obj_y = obj_xyz[b * 3 + 1];
        obj_z = obj_xyz[b * 3 + 2];

        px = pos[idx * 3 + 0];
        py = pos[idx * 3 + 1];
        pz = pos[idx * 3 + 2];
        my_team = team[idx];
        my_stance = stance[idx];
        aflags = agent_flags[idx];
        live = (aflags & 1u) != 0u;
        is_att = (static_cast<int32_t>(my_team) == attacking_team);
        is_def = live && (!is_att) && (my_team != K_TEAM_NONE);

        float dcx = obj_x - px;
        float dcy = obj_y - py;
        float dcz = obj_z - pz;
        float dist_to_obj_3d = sqrtf(dcx * dcx + dcy * dcy + dcz * dcz);
        bool att_on_obj = live && is_att && has_obj && (dist_to_obj_3d <= arrive_r * K_PATROL_CONTEST_RADIUS_MULT);
        bool cache_active = has_obj && is_cache;
        bool in_throw_range = live && is_att && cache_active && (dist_to_obj_3d <= K_CACHE_THROW_RANGE);

        uint8_t sf = 0u;
        if (live) sf |= 1u;
        if ((aflags & 4u) != 0u) sf |= 2u;
        if ((aflags & 8u) != 0u) sf |= 4u;
        if (is_def) sf |= 8u;
        if (att_on_obj) sf |= 16u;
        if (in_throw_range) sf |= 32u;

        s_px[tid] = px;
        s_py[tid] = py;
        s_pz[tid] = pz;
        s_chest_z[tid] = pz + stance_chest_heightf(my_stance);
        s_dist_cache[tid] = dist_to_obj_3d;
        s_team[tid] = my_team;
        s_flags[tid] = sf;
    } else {
        s_px[tid] = 0.0f;
        s_py[tid] = 0.0f;
        s_pz[tid] = 0.0f;
        s_chest_z[tid] = 0.0f;
        s_dist_cache[tid] = -1.0f;
        s_team[tid] = K_TEAM_NONE;
        s_flags[tid] = 0u;
    }

    __syncthreads();
    if (!in_batch) return;

    // Fast path for dead/inactive agents: exact parity with pure-JAX want_stance (unmasked).
    if (!live) {
        bool want_cover = (health[idx] < cover_hp) || (suppression[idx] > cover_sup) || (reload_kind[idx] > 0);
        out_move_xy[idx * 2 + 0] = 0.0f;
        out_move_xy[idx * 2 + 1] = 0.0f;
        out_yaw_delta[idx] = 0.0f;
        out_pitch_delta[idx] = 0.0f;
        out_want_stance[idx] = want_cover ? K_STANCE_CROUCH : K_STANCE_STAND;
        out_want_sprint[idx] = 0u;
        out_want_jump[idx] = 0u;
        out_want_lean[idx] = 0;
        out_fire[idx] = 0u;
        out_reload[idx] = 0u;
        out_sights_up[idx] = 0u;
        out_throw_kind[idx] = K_ORD_NONE;
        out_throw_vel[idx * 3 + 0] = 0.0f;
        out_throw_vel[idx * 3 + 1] = 0.0f;
        out_throw_vel[idx * 3 + 2] = 0.0f;
        out_detonate_c4[idx] = 0u;
        return;
    }

    int32_t base_s = local_b * num_agents;
    int32_t cur_tick = tick[b];

    // -------------------------------------------------------------------------
    // Stage 1: Lane-level defender roles, objective contest, and cache ordnance.
    // -------------------------------------------------------------------------
    int32_t def_rank = 0;
    int32_t def_count = 0;
    bool any_att_on_obj = false;
    bool any_in_throw_range = false;
    int32_t thrower_idx = 0;
    float best_throw_dist = -1.0f;

    for (int32_t j = 0; j < num_agents; ++j) {
        uint8_t jf = s_flags[base_s + j];
        if ((jf & 8u) != 0u) {
            if (j < a) def_rank += 1;
            def_count += 1;
        }
        if ((jf & 16u) != 0u) any_att_on_obj = true;
        if ((jf & 32u) != 0u) {
            float dc = s_dist_cache[base_s + j];
            if (!any_in_throw_range || dc > best_throw_dist) {
                best_throw_dist = dc;
                thrower_idx = j;
                any_in_throw_range = true;
            }
        }
    }
    if (!is_def) def_rank = def_rank - 1;

    float anchor_frac = clampf(defender_anchor_frac, 0.0f, 1.0f);
    int32_t anchor_count_raw = static_cast<int32_t>(static_cast<float>(def_count) * anchor_frac);
    int32_t anchor_count = (anchor_count_raw > 1) ? anchor_count_raw : 1;
    bool is_patrol_def = (patrol_enabled != 0) && is_def && (def_rank >= anchor_count);
    bool obj_contested = ((lflags & 16u) != 0u) || any_att_on_obj;

    // Cache C4 ordnance throws and remote detonations.
    bool cache_active = has_obj && is_cache;
    int8_t throw_kind_out = K_ORD_NONE;
    float tvx = 0.0f, tvy = 0.0f, tvz = 0.0f;
    bool detonate_out = false;
    if (cache_active) {
        bool live_ord_in_lane = false;
        int32_t ord_base = b * num_ord;
        for (int32_t o = 0; o < num_ord; ++o) {
            int32_t oidx = ord_base + o;
            if (ord_active[oidx] == 0u) continue;
            int32_t owner = ord_owner[oidx];
            if (owner < 0 || owner >= num_agents) continue;
            if ((s_flags[base_s + owner] & 1u) == 0u) continue;
            live_ord_in_lane = true;
            if (owner == a && ord_kind[oidx] == K_ORD_C4) {
                float odx = ord_pos[oidx * 3 + 0] - obj_x;
                float ody = ord_pos[oidx * 3 + 1] - obj_y;
                float odz = ord_pos[oidx * 3 + 2] - obj_z;
                float odist = sqrtf(odx * odx + ody * ody + odz * odz);
                float ovx = ord_vel[oidx * 3 + 0];
                float ovy = ord_vel[oidx * 3 + 1];
                float ovz = ord_vel[oidx * 3 + 2];
                float ospeed = sqrtf(ovx * ovx + ovy * ovy + ovz * ovz);
                if (odist <= K_CACHE_DETONATE_RADIUS || ospeed <= K_CACHE_SETTLE_SPEED) {
                    detonate_out = true;
                }
            }
        }
        if (!live_ord_in_lane && any_in_throw_range && a == thrower_idx) {
            float inv_t = 1.0f / K_CACHE_THROW_FLIGHT_S;
            throw_kind_out = K_ORD_C4;
            tvx = (obj_x - px) * inv_t;
            tvy = (obj_y - py) * inv_t;
            tvz = (obj_z - (pz + K_CACHE_THROW_HEIGHT)) * inv_t + K_CACHE_HALF_G_T;
        }
    }

    // -------------------------------------------------------------------------
    // Stage 2: Nearest visible enemy, defender investigation cues, and LOF.
    // -------------------------------------------------------------------------
    bool want_cue = is_patrol_def && (!obj_contested);
    float h_scale = (deaf_ticks[idx] > 0) ? clampf(deaf_hearing_scale[idx], 0.0f, 1.0f) : 1.0f;
    bool can_hear = want_cue && (h_scale > 0.0f);
    int32_t mem_t = (investigate_ticks > 0) ? investigate_ticks : 0;

    bool has_vis = false;
    float best_vis_d2 = f_pos_inf();
    float vis_x = 0.0f, vis_y = 0.0f, vis_z = 0.0f;
    int32_t best_vis_j = 0;

    bool has_shot = false;
    float best_shot_dist = f_pos_inf();
    float shot_x = 0.0f, shot_y = 0.0f, shot_z = 0.0f;

    bool has_seen = false;
    int32_t best_seen_age = 2147483647;
    int32_t best_seen_j = 0;

    int32_t sight_row = idx * num_agents;
    for (int32_t j = 0; j < num_agents; ++j) {
        uint8_t jf = s_flags[base_s + j];
        if ((jf & 1u) == 0u) continue;
        int8_t jt = s_team[base_s + j];
        if (my_team == jt || my_team == K_TEAM_NONE || jt == K_TEAM_NONE) continue;

        float jx = s_px[base_s + j];
        float jy = s_py[base_s + j];
        float jz = s_pz[base_s + j];
        float dx = jx - px;
        float dy = jy - py;
        float dz = jz - pz;
        float d2 = dx * dx + dy * dy + dz * dz;

        if (sight_matrix[sight_row + j] != 0u) {
            if (!has_vis || d2 < best_vis_d2) {
                has_vis = true;
                best_vis_d2 = d2;
                vis_x = jx;
                vis_y = jy;
                vis_z = jz;
                best_vis_j = j;
            }
        }

        if (want_cue) {
            if (enable_sound != 0 && can_hear && ((jf & 2u) != 0u)) {
                float dist = sqrtf(fmaxf(d2, 0.0f));
                float s_max = ((jf & 4u) != 0u) ? K_PATROL_GUNSHOT_SUPP_DIST : K_PATROL_GUNSHOT_MAX_DIST;
                if (dist <= s_max * h_scale) {
                    if (!has_shot || dist < best_shot_dist) {
                        has_shot = true;
                        best_shot_dist = dist;
                        shot_x = jx;
                        shot_y = jy;
                        shot_z = jz;
                    }
                }
            }
            int32_t ls_tick = last_seen_tick[sight_row + j];
            int32_t age = cur_tick - ls_tick;
            if (ls_tick >= 0 && age >= 0 && age <= mem_t) {
                if (!has_seen || age < best_seen_age) {
                    has_seen = true;
                    best_seen_age = age;
                    best_seen_j = j;
                }
            }
        }
    }

    float seen_x = 0.0f, seen_y = 0.0f, seen_z = 0.0f;
    if (has_seen && !has_shot && !has_vis) {
        int32_t ls_off = (sight_row + best_seen_j) * 3;
        seen_x = last_seen_pos[ls_off + 0];
        seen_y = last_seen_pos[ls_off + 1];
        seen_z = last_seen_pos[ls_off + 2];
    }

    bool has_ord = false;
    float ord_x = 0.0f, ord_y = 0.0f, ord_z = 0.0f;
    if (want_cue && !has_vis && !has_shot && !has_seen && enable_sound != 0 && can_hear && num_ord > 0) {
        float best_ord_dist = f_pos_inf();
        int32_t ord_base = b * num_ord;
        float max_ord_dist = K_PATROL_ORDNANCE_HEAR_DIST * h_scale;
        for (int32_t o = 0; o < num_ord; ++o) {
            int32_t oidx = ord_base + o;
            if (ord_active[oidx] == 0u) continue;
            int32_t owner = ord_owner[oidx];
            if (owner < 0 || owner >= num_agents) continue;
            if (static_cast<int32_t>(s_team[base_s + owner]) != attacking_team) continue;
            float opx = ord_pos[oidx * 3 + 0];
            float opy = ord_pos[oidx * 3 + 1];
            float opz = ord_pos[oidx * 3 + 2];
            float odx = opx - px;
            float ody = opy - py;
            float odz = opz - pz;
            float odist = sqrtf(fmaxf(odx * odx + ody * ody + odz * odz, 0.0f));
            if (odist <= max_ord_dist) {
                if (!has_ord || odist < best_ord_dist) {
                    has_ord = true;
                    best_ord_dist = odist;
                    ord_x = opx;
                    ord_y = opy;
                    ord_z = opz;
                }
            }
        }
    }

    bool has_cue = has_shot || has_seen || has_ord;
    float cue_x = has_shot ? shot_x : (has_seen ? seen_x : ord_x);
    float cue_y = has_shot ? shot_y : (has_seen ? seen_y : ord_y);
    float cue_z = has_shot ? shot_z : (has_seen ? seen_z : ord_z);

    // Teammate line-of-fire check and aim angles to nearest visible enemy.
    bool teammate_in_lof = false;
    float aim_yaw_enemy = 0.0f;
    float aim_pitch_enemy = 0.0f;
    float enemy_dist = 1e-4f;
    if (has_vis) {
        float ex_d = vis_x - px;
        float ey_d = vis_y - py;
        float ez_d = vis_z - pz;
        float seg_len = sqrtf(ex_d * ex_d + ey_d * ey_d + ez_d * ez_d);
        float inv_seg = 1.0f / fmaxf(seg_len, 1e-6f);
        float ux = ex_d * inv_seg;
        float uy = ey_d * inv_seg;
        float uz = ez_d * inv_seg;
        float clearance = ((aflags & 16u) != 0u) ? K_LOF_CLEARANCE_SHOTGUN : K_LOF_CLEARANCE_NORMAL;
        for (int32_t k = 0; k < num_agents; ++k) {
            if (k == a) continue;
            if ((s_flags[base_s + k] & 1u) == 0u) continue;
            if (s_team[base_s + k] != my_team || my_team == K_TEAM_NONE) continue;
            float wx = s_px[base_s + k] - px;
            float wy = s_py[base_s + k] - py;
            float wz = s_pz[base_s + k] - pz;
            float t = wx * ux + wy * uy + wz * uz;
            if (t > 0.0f && t < seg_len) {
                float ppx = wx - t * ux;
                float ppy = wy - t * uy;
                float ppz = wz - t * uz;
                if (sqrtf(ppx * ppx + ppy * ppy + ppz * ppz) <= clearance) {
                    teammate_in_lof = true;
                    break;
                }
            }
        }

        float shooter_eye_z = pz + stance_eye_heightf(my_stance, eye_height[idx]);
        float to_enemy_z = s_chest_z[base_s + best_vis_j] - shooter_eye_z;
        float enemy_dist_xy = fmaxf(sqrtf(ex_d * ex_d + ey_d * ey_d), 1e-4f);
        enemy_dist = sqrtf(enemy_dist_xy * enemy_dist_xy + to_enemy_z * to_enemy_z);
        aim_yaw_enemy = atan2f(ey_d, ex_d) * K_RAD_TO_DEG;
        aim_pitch_enemy = atan2f(to_enemy_z, enemy_dist_xy) * K_RAD_TO_DEG;
    }

    // -------------------------------------------------------------------------
    // Stage 3: Goal selection, area_grid lookup, nav hop/portal/held-wp, steering.
    // -------------------------------------------------------------------------
    bool use_enemy_target = is_patrol_def && has_vis;
    bool use_rally_obj = is_patrol_def && (!has_vis) && obj_contested;
    bool use_cue_target = is_patrol_def && (!has_vis) && (!obj_contested) && has_cue;
    bool use_patrol_route =
        is_patrol_def && (!has_vis) && (!obj_contested) && (!has_cue) && has_att_spawn && has_patrol_route;
    bool use_engage = use_enemy_target || use_cue_target;

    float att_sx = att_spawn_xyz[b * 3 + 0];
    float att_sy = att_spawn_xyz[b * 3 + 1];
    float raw_spread = fmaxf(defender_anchor_spread_radius, 0.0f);
    float sdx = obj_x - att_sx;
    float sdy = obj_y - att_sy;
    float spawn_dist = sqrtf(sdx * sdx + sdy * sdy);
    float max_spread = has_att_spawn ? (spawn_dist * K_ANCHOR_SPREAD_SPAWN_DIST_FRAC) : raw_spread;
    float eff_spread = fminf(raw_spread, max_spread);
    bool use_anchor_spread =
        (patrol_enabled != 0) && is_def && (!is_patrol_def) && (def_rank > 0) &&
        has_obj && (!obj_contested) && (eff_spread > 0.0f);

    int32_t raw_area = area_idx[idx];
    int32_t safe_cur = clamp_i32(raw_area, 0, area_cap - 1);
    int32_t obj_goal_a = obj_goal_area[idx];

    float eng_x = has_vis ? vis_x : cue_x;
    float eng_y = has_vis ? vis_y : cue_y;
    float eng_z = has_vis ? vis_z : cue_z;

    float raw_anc_x = obj_x;
    float raw_anc_y = obj_y;
    if (use_anchor_spread) {
        int32_t spread_slots = (anchor_count - 1 > 1) ? (anchor_count - 1) : 1;
        int32_t spread_idx = (def_rank - 1 > 0) ? (def_rank - 1) : 0;
        float spread_theta = (K_TWO_PI * static_cast<float>(spread_idx)) / static_cast<float>(spread_slots);
        float st_s, st_c;
        sincosf(spread_theta, &st_s, &st_c);
        raw_anc_x = obj_x + st_c * eff_spread;
        raw_anc_y = obj_y + st_s * eff_spread;
    }

    int32_t n_areas_b = num_areas[b];
    int32_t resolved_area = 0;
    if (use_engage || use_anchor_spread) {
        float lpx = use_engage ? eng_x : raw_anc_x;
        float lpy = use_engage ? eng_y : raw_anc_y;
        float lpz = use_engage ? eng_z : obj_z;
        int32_t lookup_anchor = use_engage ? safe_cur : obj_goal_a;
        int32_t safe_anchor = clamp_i32(lookup_anchor, 0, area_cap - 1);
        int32_t n_areas = n_areas_b;

        float min_x = area_meta[b * 3 + 0];
        float min_y = area_meta[b * 3 + 1];
        float inv_cell = area_meta[b * 3 + 2];
        int32_t ix = clamp_i32(static_cast<int32_t>(floorf((lpx - min_x) * inv_cell)), 0, grid_size - 1);
        int32_t iy = clamp_i32(static_cast<int32_t>(floorf((lpy - min_y) * inv_cell)), 0, grid_size - 1);
        int32_t cell_row = batched_grid ? ((b * grid_size + ix) * grid_size + iy) : (ix * grid_size + iy);

        float best_r_d2 = f_pos_inf(), best_v_d2 = f_pos_inf();
        int32_t best_r_a = 0, best_v_a = 0;
        bool has_r = false, has_v = false;
        const int32_t* cell_ptr = area_grid + cell_row * k_slots;
        for (int32_t k = 0; k < k_slots; ++k) {
            eval_area_candidate(
                area_centers, walk_dist, walk_target_col, cell_ptr[k], b, n_areas, area_cap, walk_cols,
                batched_centers, batched_walk_dist, has_walk_target_col, batched_walk_target_col, safe_anchor,
                lpx, lpy, lpz, &best_r_d2, &best_r_a, &has_r, &best_v_d2, &best_v_a, &has_v
            );
        }
        int32_t anchor_cand = (lookup_anchor >= 0 && lookup_anchor < n_areas) ? lookup_anchor : K_NO_INDEX;
        eval_area_candidate(
            area_centers, walk_dist, walk_target_col, anchor_cand, b, n_areas, area_cap, walk_cols,
            batched_centers, batched_walk_dist, has_walk_target_col, batched_walk_target_col, safe_anchor,
            lpx, lpy, lpz, &best_r_d2, &best_r_a, &has_r, &best_v_d2, &best_v_a, &has_v
        );
        resolved_area = has_r ? best_r_a : (has_v ? best_v_a : 0);
    }

    bool use_custom_goal = use_engage || use_patrol_route || use_anchor_spread;
    int32_t goal_area = obj_goal_a;
    float goal_x = obj_x;
    float goal_y = obj_y;
    if (use_engage) {
        goal_area = resolved_area;
        goal_x = eng_x;
        goal_y = eng_y;
    } else if (use_patrol_route) {
        int32_t period = (patrol_period_ticks > 3) ? patrol_period_ticks : 3;
        int32_t dwell = (period / 3 > 1) ? (period / 3) : 1;
        int32_t patrol_slot = (def_rank - anchor_count > 0) ? (def_rank - anchor_count) : 0;
        int32_t wp_idx = ((cur_tick / dwell) + patrol_slot) % 3;
        if (wp_idx < 0) wp_idx += 3;
        goal_area = wp_areas[b * 3 + wp_idx];
        int32_t wp_off = (b * 3 + wp_idx) * 3;
        goal_x = wp_xyz[wp_off + 0];
        goal_y = wp_xyz[wp_off + 1];
    } else if (use_anchor_spread) {
        goal_area = resolved_area;
        int32_t safe_res = clamp_i32(resolved_area, 0, area_cap - 1);
        int32_t res_c_row = batched_centers ? (b * area_cap + safe_res) : safe_res;
        goal_x = area_centers[res_c_row * 3 + 0];
        goal_y = area_centers[res_c_row * 3 + 1];
    }
    bool use_patrol_hold = use_custom_goal && (!use_rally_obj);

    // Nav hop, objective fallback, portal midpoint, and held-waypoint alternation.
    int32_t safe_goal = clamp_i32(goal_area, 0, area_cap - 1);
    int32_t safe_obj_goal = clamp_i32(obj_goal_a, 0, area_cap - 1);
    int32_t direct_next = (goal_area >= 0 && goal_area < area_cap)
        ? lookup_walk_next_dev(
              walk_next, walk_target_col, b, safe_cur, safe_goal, n_areas_b, area_cap, walk_cols,
              batched_walk_next, has_walk_target_col, batched_walk_target_col
          )
        : K_NO_INDEX;
    int32_t obj_next = K_NO_INDEX;
    if (use_anchor_spread && obj_goal_a >= 0 && obj_goal_a < area_cap) {
        obj_next = lookup_walk_next_dev(
            walk_next, walk_target_col, b, safe_cur, safe_obj_goal, n_areas_b, area_cap, walk_cols,
            batched_walk_next, has_walk_target_col, batched_walk_target_col
        );
    }
    bool has_direct_next = (direct_next >= 0 && direct_next < area_cap);
    bool has_obj_next = (obj_next >= 0 && obj_next < area_cap);
    bool use_obj_fallback =
        use_anchor_spread && (!has_direct_next) &&
        (safe_cur != safe_goal) && (safe_cur != safe_obj_goal) && has_obj_next;
    int32_t next_area = use_obj_fallback ? obj_next : direct_next;
    bool valid_hop = (raw_area >= 0) && (next_area >= 0) && (next_area < area_cap) && (next_area != safe_cur);

    int32_t goal_c_row = batched_centers ? (b * area_cap + safe_goal) : safe_goal;
    float goal_area_z = area_centers[goal_c_row * 3 + 2];

    float hop_tx = goal_x, hop_ty = goal_y, hop_z_raw = 0.0f;
    if (valid_hop) {
        int32_t safe_next = clamp_i32(next_area, 0, area_cap - 1);
        int32_t nxt_c_row = batched_centers ? (b * area_cap + safe_next) : safe_next;
        float hop_x = area_centers[nxt_c_row * 3 + 0];
        float hop_y = area_centers[nxt_c_row * 3 + 1];
        hop_z_raw = area_centers[nxt_c_row * 3 + 2];

        int32_t cur_r_row = batched_rects ? (b * area_cap + safe_cur) : safe_cur;
        int32_t nxt_r_row = batched_rects ? (b * area_cap + safe_next) : safe_next;
        float cr0 = area_rects[cur_r_row * 4 + 0], cr1 = area_rects[cur_r_row * 4 + 1];
        float cr2 = area_rects[cur_r_row * 4 + 2], cr3 = area_rects[cur_r_row * 4 + 3];
        float nr0 = area_rects[nxt_r_row * 4 + 0], nr1 = area_rects[nxt_r_row * 4 + 1];
        float nr2 = area_rects[nxt_r_row * 4 + 2], nr3 = area_rects[nxt_r_row * 4 + 3];
        float px0 = fmaxf(cr0, nr0), px1 = fminf(cr2, nr2);
        float py0 = fmaxf(cr1, nr1), py1 = fminf(cr3, nr3);
        bool touching =
            (cr2 > cr0) && (cr3 > cr1) && (nr2 > nr0) && (nr3 > nr1) &&
            (px1 >= px0 - K_PORTAL_TOUCH_TOL) && (py1 >= py0 - K_PORTAL_TOUCH_TOL);
        float portal_x = 0.5f * (px0 + px1);
        float portal_y = 0.5f * (py0 + py1);
        bool in_next = (px >= nr0) && (px <= nr2) && (py >= nr1) && (py <= nr3);
        float pdx = portal_x - px, pdy = portal_y - py;
        bool near_portal = sqrtf(pdx * pdx + pdy * pdy) <= K_PORTAL_ARRIVE_RADIUS;
        if (touching && (!in_next) && (!near_portal)) {
            hop_tx = portal_x;
            hop_ty = portal_y;
        } else {
            hop_tx = hop_x;
            hop_ty = hop_y;
        }
    }

    bool routing_via_obj = (!use_patrol_hold) || use_obj_fallback;
    int32_t wp_phase = (cur_tick / K_HELD_WAYPOINT_PHASE_TICKS) % 2;
    bool in_held_wp_phase = (wp_phase == 1 || wp_phase == -1);
    bool use_held_wp = false;
    float nav_tx = valid_hop ? hop_tx : goal_x;
    float nav_ty = valid_hop ? hop_ty : goal_y;
    float hop_z = hop_z_raw;
    if (routing_via_obj && in_held_wp_phase && raw_area >= 0 && safe_cur != safe_obj_goal) {
        int32_t held_wp = waypoint_area_idx[idx];
        if (held_wp >= 0 && held_wp < area_cap) {
            float wd_cur = lookup_walk_dist_dev(
                walk_dist, walk_target_col, b, safe_cur, safe_obj_goal, n_areas_b, area_cap, walk_cols,
                batched_walk_dist, has_walk_target_col, batched_walk_target_col
            );
            float wd_held = lookup_walk_dist_dev(
                walk_dist, walk_target_col, b, held_wp, safe_obj_goal, n_areas_b, area_cap, walk_cols,
                batched_walk_dist, has_walk_target_col, batched_walk_target_col
            );
            if (f_isfinite(wd_held) && ((!f_isfinite(wd_cur)) || (wd_held <= wd_cur))) {
                use_held_wp = true;
                int32_t held_c_row = batched_centers ? (b * area_cap + held_wp) : held_wp;
                nav_tx = area_centers[held_c_row * 3 + 0];
                nav_ty = area_centers[held_c_row * 3 + 1];
                hop_z = area_centers[held_c_row * 3 + 2];
            }
        }
    }
    bool has_hop_for_jump = valid_hop || use_held_wp;

    float to_goal_x, to_goal_y, dist_to_hop;
    normalize_xy(nav_tx - px, nav_ty - py, &to_goal_x, &to_goal_y, &dist_to_hop);
    float to_cache_x, to_cache_y, dist_to_obj_xy;
    normalize_xy(obj_x - px, obj_y - py, &to_cache_x, &to_cache_y, &dist_to_obj_xy);
    float gdx = goal_x - px, gdy = goal_y - py;
    float dist_to_goal = sqrtf(gdx * gdx + gdy * gdy);

    float hold_r = is_att
        ? (is_cache ? K_CACHE_HOLD_RADIUS : (arrive_r * 0.5f))
        : (use_patrol_hold ? K_PATROL_HOLD_RADIUS : arrive_r);
    bool retreat = has_obj && is_att && is_cache && (dist_to_obj_xy < K_CACHE_RETREAT_RADIUS);
    bool wrong_floor = (goal_area >= 0 && goal_area < area_cap) && (fabsf(goal_area_z - pz) > K_GOAL_FLOOR_MAX_Z_DIFF);
    bool need_advance = (use_custom_goal || has_obj) &&
        (retreat || (((dist_to_goal > hold_r) || wrong_floor) && (dist_to_hop > 1e-3f)));
    bool on_ground = (aflags & 2u) != 0u;
    bool want_jump = need_advance && has_hop_for_jump && on_ground && ((hop_z - pz) > K_LEDGE_JUMP_DELTA_Z);

    float move_x = retreat ? -to_cache_x : to_goal_x;
    float move_y = retreat ? -to_cache_y : to_goal_y;
    float steer_x = move_x, steer_y = move_y;

    if (num_rays > 0) {
        float inv_thresh = 1.0f / K_WALL_REPULSE_DIST;
        float angle_step = K_TWO_PI / static_cast<float>(num_rays);
        float ax = 0.0f, ay = 0.0f;
        int32_t ray_base = idx * num_rays * 3;
        for (int32_t r = 0; r < num_rays; ++r) {
            float d = clampf(ray_ring[ray_base + r * 3], 0.0f, 1.0f);
            if (d < K_WALL_REPULSE_DIST) {
                float pressure = (K_WALL_REPULSE_DIST - d) * inv_thresh;
                float s, c;
                sincosf(static_cast<float>(r) * angle_step, &s, &c);
                ax -= c * pressure;
                ay -= s * pressure;
            }
        }
        float avoid_x, avoid_y, avoid_norm;
        normalize_xy(ax, ay, &avoid_x, &avoid_y, &avoid_norm);
        if (avoid_norm > 1e-4f) {
            float bx, by, bn;
            normalize_xy(move_x + K_WALL_AVOID_WEIGHT * avoid_x, move_y + K_WALL_AVOID_WEIGHT * avoid_y, &bx, &by, &bn);
            steer_x = bx;
            steer_y = by;
        }
    }

    float vx = vel[idx * 3 + 0];
    float vy = vel[idx * 3 + 1];
    float horiz_speed = sqrtf(vx * vx + vy * vy);
    if (need_advance && (!has_vis) && (horiz_speed < K_STALL_SPEED_THRESHOLD)) {
        int32_t phase = ((cur_tick / K_STALL_NUDGE_PERIOD) + a) % 2;
        if (phase < 0) phase += 2;
        float nudge_sign = (phase == 0) ? -1.0f : 1.0f;
        float nx, ny, nn;
        normalize_xy(steer_x - steer_y * nudge_sign, steer_y + steer_x * nudge_sign, &nx, &ny, &nn);
        steer_x = nx;
        steer_y = ny;
    }

    // -------------------------------------------------------------------------
    // Stage 4: Final movement, aim noise, combat, reload, stance, and outputs.
    // -------------------------------------------------------------------------
    bool reloading = reload_kind[idx] > 0;
    int16_t clip = ammo_in_clip[idx];
    bool has_clip = clip > 0;
    bool has_res = ammo_reserve[idx] > 0;
    bool want_cover = (health[idx] < cover_hp) || (suppression[idx] > cover_sup) || reloading;

    float move_scale = (has_vis && (!want_cover)) ? 0.25f : 1.0f;
    out_move_xy[idx * 2 + 0] = need_advance ? (steer_x * move_scale) : 0.0f;
    out_move_xy[idx * 2 + 1] = need_advance ? (steer_y * move_scale) : 0.0f;

    float desired_yaw;
    float desired_pitch;
    if (has_vis) {
        float stance_mult = (my_stance == K_STANCE_PRONE)
            ? K_AIM_ERR_PRONE_MULT
            : ((my_stance == K_STANCE_CROUCH) ? 1.0f : K_AIM_ERR_STAND_MULT);
        float move_frac = clampf(horiz_speed / K_AIM_ERR_MOVE_SPEED_REF, 0.0f, 1.0f);
        float move_mult = 1.0f + move_frac * K_AIM_ERR_MOVE_MAX_BONUS;
        float dist_mult = clampf(
            K_AIM_ERR_DIST_MIN_MULT + (1.0f - K_AIM_ERR_DIST_MIN_MULT) * (enemy_dist / K_AIM_ERR_DIST_REF),
            K_AIM_ERR_DIST_MIN_MULT,
            K_AIM_ERR_DIST_MAX_MULT
        );
        float aim_err_deg = aim_err_base * stance_mult * move_mult * dist_mult;
        desired_yaw = wrap_yawf(aim_yaw_enemy + raw_yaw_noise[idx] * aim_err_deg);
        desired_pitch = clampf(aim_pitch_enemy + raw_pitch_noise[idx] * aim_err_deg, -89.0f, 89.0f);
    } else {
        desired_yaw = atan2f(steer_y, steer_x) * K_RAD_TO_DEG;
        desired_pitch = 0.0f;
    }

    float yaw_err = wrap_yawf(desired_yaw - yaw[idx]);
    float pitch_err = desired_pitch - pitch[idx];
    out_yaw_delta[idx] = clampf(yaw_err, -max_yaw, max_yaw);
    out_pitch_delta[idx] = clampf(pitch_err, -max_pitch, max_pitch);

    bool on_target = fabsf(yaw_err) <= fire_ang;
    bool fire_cmd =
        has_vis && on_target && (!teammate_in_lof) && has_clip && (!reloading) && (blind_ticks[idx] <= 0);
    bool reload_cmd = (!reloading) && has_res && ((!has_clip) || ((!has_vis) && (clip < 6)));

    out_want_stance[idx] = (want_cover || has_vis) ? K_STANCE_CROUCH : K_STANCE_STAND;
    out_want_sprint[idx] = (need_advance && (!has_vis) && (!want_cover) && (!reloading)) ? 1u : 0u;
    out_want_jump[idx] = want_jump ? 1u : 0u;
    out_want_lean[idx] = want_cover ? 1 : 0;
    out_fire[idx] = fire_cmd ? 1u : 0u;
    out_reload[idx] = reload_cmd ? 1u : 0u;
    out_sights_up[idx] = ((has_vis || want_cover) && (!reloading)) ? 1u : 0u;
    out_throw_kind[idx] = throw_kind_out;
    out_throw_vel[idx * 3 + 0] = tvx;
    out_throw_vel[idx * 3 + 1] = tvy;
    out_throw_vel[idx * 3 + 2] = tvz;
    out_detonate_c4[idx] = detonate_out ? 1u : 0u;
}
"""

CUDA_SCRIPTED_POLICY_SOURCE: Final[str] = _CUDA_TYPEDEFS + _build_constants_header() + _CUDA_SCRIPTED_POLICY_BODY


def supports_cuda_scripted_policy(tables: SimStaticTables, num_agents: int) -> bool:
    """Return ``True`` when ``tables`` and ``num_agents`` are eligible for fused CUDA scripted policy."""
    if num_agents < 1 or num_agents > MAX_CUDA_SCRIPTED_AGENTS:
        return False
    return supports_pallas_scripted_policy(tables)


def _broadcast_lane_scalar(val: float | jax.Array, batch_size: int) -> jax.Array:
    arr = jnp.asarray(val, dtype=jnp.float32)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr[None], (batch_size,))
    return arr.reshape(batch_size)


def cuda_scripted_sim_action(
    *,
    state: SimState,
    tables: SimStaticTables,
    config: SimConfig,
    obj_xyz: jax.Array,
    has_obj: jax.Array,
    is_cache: jax.Array,
    obj_goal_area: jax.Array,
    att_spawn_xyz: jax.Array,
    has_att_spawn: jax.Array,
    wp_areas: jax.Array,
    wp_xyz: jax.Array,
    has_patrol_route: jax.Array,
    is_shotgun: jax.Array,
    raw_yaw_noise: jax.Array,
    raw_pitch_noise: jax.Array,
    gear_toggles: jax.Array | None,
    attacking_team: int,
    arrive_r: float | jax.Array,
    cover_hp: float | jax.Array,
    cover_sup: float | jax.Array,
    max_yaw: float | jax.Array,
    max_pitch: float | jax.Array,
    fire_ang: float | jax.Array,
    aim_err_base: float | jax.Array,
    defender_patrol_enabled: bool,
    defender_anchor_frac: float,
    defender_anchor_spread_radius: float,
    defender_patrol_period_ticks: int,
    defender_investigate_ticks: int,
) -> SimAction:
    """Run the fused native CUDA C++ scripted policy kernel and return a full :class:`SimAction`."""
    agents = state.agents
    perc = state.perception
    world = state.world
    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    total_agents = batch_size * num_agents

    if total_agents == 0:
        return SimAction(
            move=MoveAction(
                move_xy=jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32),
                yaw_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
                pitch_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
                want_stance=jnp.full((batch_size, num_agents), STANCE_STAND, dtype=jnp.int8),
                want_sprint=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
                want_jump=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
                want_slide=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
                want_lean=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
            ),
            combat=CombatAction(
                fire=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
                reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
                switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
                sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
                aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
            ),
            ordnance=make_ordnance_action(
                throw_kind=jnp.full((batch_size, num_agents), ORD_NONE, dtype=jnp.int8),
                throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
                detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            ),
            gear_toggles=gear_toggles,
        )

    num_rays = int(perc.ray_ring.shape[-2])
    num_ord = int(world.ordnance_pos.shape[1])
    (
        nav_cfg,
        grid_2d,
        meta_2d,
        centers_2d,
        rects_2d,
        walk_next_2d,
        walk_dist_2d,
        walk_target_col_1d,
        num_areas_1d,
    ) = _flatten_nav_tables(tables, batch_size=batch_size, num_agents=num_agents, num_rays=num_rays)

    obj_cap_or_counter = (state.objectives.capture_progress > jnp.float32(0.0)) | state.objectives.counterattack
    lane_flags = (
        has_obj.astype(jnp.uint8) * jnp.uint8(_LF_HAS_OBJ)
        + is_cache.astype(jnp.uint8) * jnp.uint8(_LF_IS_CACHE)
        + has_att_spawn.astype(jnp.uint8) * jnp.uint8(_LF_HAS_ATT_SPAWN)
        + has_patrol_route.astype(jnp.uint8) * jnp.uint8(_LF_HAS_PATROL_ROUTE)
        + obj_cap_or_counter.astype(jnp.uint8) * jnp.uint8(_LF_OBJ_CAP_OR_COUNTER)
    ).reshape(batch_size)

    lane_params = jnp.stack(
        [
            _broadcast_lane_scalar(arrive_r, batch_size),
            _broadcast_lane_scalar(cover_hp, batch_size),
            _broadcast_lane_scalar(cover_sup, batch_size),
            _broadcast_lane_scalar(max_yaw, batch_size),
            _broadcast_lane_scalar(max_pitch, batch_size),
            _broadcast_lane_scalar(fire_ang, batch_size),
            _broadcast_lane_scalar(aim_err_base, batch_size),
        ],
        axis=-1,
    ).astype(jnp.float32)

    if num_ord > 0:
        ord_pos_flat = world.ordnance_pos.astype(jnp.float32).reshape(batch_size * num_ord, 3)
        ord_vel_flat = world.ordnance_vel.astype(jnp.float32).reshape(batch_size * num_ord, 3)
        ord_owner_flat = world.ordnance_owner.astype(jnp.int32).reshape(batch_size * num_ord)
        ord_kind_flat = world.ordnance_kind.astype(jnp.int8).reshape(batch_size * num_ord)
        ord_active_flat = world.ordnance_active.astype(jnp.uint8).reshape(batch_size * num_ord)
    else:
        ord_pos_flat = jnp.zeros((1, 3), dtype=jnp.float32)
        ord_vel_flat = jnp.zeros((1, 3), dtype=jnp.float32)
        ord_owner_flat = jnp.zeros((1,), dtype=jnp.int32)
        ord_kind_flat = jnp.full((1,), ORD_NONE, dtype=jnp.int8)
        ord_active_flat = jnp.zeros((1,), dtype=jnp.uint8)

    live = agents.alive & agents.active_mask
    src_shooting = (
        agents.alive
        & (agents.weapon.fire_cooldown.astype(jnp.float32) > jnp.float32(0.0))
        & (agents.weapon.slot != jnp.int8(WEAPON_SLOT_KNIFE))
    )
    agent_flags = (
        live.astype(jnp.uint8) * jnp.uint8(_AF_LIVE)
        + agents.on_ground.astype(jnp.uint8) * jnp.uint8(_AF_ON_GROUND)
        + src_shooting.astype(jnp.uint8) * jnp.uint8(_AF_SRC_SHOOTING)
        + agents.weapon.suppressed_weapon.astype(jnp.uint8) * jnp.uint8(_AF_SUPPRESSED_WPN)
        + is_shotgun.astype(jnp.uint8) * jnp.uint8(_AF_IS_SHOTGUN)
    ).reshape(total_agents)

    ray_ring_flat = (
        perc.ray_ring.astype(jnp.float32).reshape(total_agents * num_rays * 3)
        if num_rays > 0
        else jnp.zeros((1,), dtype=jnp.float32)
    )

    lanes_per_block = min(batch_size, max(1, _MAX_BLOCK_THREADS // num_agents))
    block_x = lanes_per_block * num_agents
    grid_x = (batch_size + lanes_per_block - 1) // lanes_per_block

    f2_spec = jax.ShapeDtypeStruct((total_agents, 2), jnp.float32)
    f3_spec = jax.ShapeDtypeStruct((total_agents, 3), jnp.float32)
    f1_spec = jax.ShapeDtypeStruct((total_agents,), jnp.float32)
    i8_spec = jax.ShapeDtypeStruct((total_agents,), jnp.int8)
    u8_spec = jax.ShapeDtypeStruct((total_agents,), jnp.uint8)

    launcher = make_cuda_ffi_call(
        CUDA_SCRIPTED_POLICY_SOURCE,
        CUDA_SCRIPTED_POLICY_KERNEL_NAME,
        (
            f2_spec,
            f1_spec,
            f1_spec,
            i8_spec,
            u8_spec,
            u8_spec,
            i8_spec,
            u8_spec,
            u8_spec,
            u8_spec,
            i8_spec,
            f3_spec,
            u8_spec,
        ),
        grid=grid_x,
        block=block_x,
        i32_args=(
            batch_size,
            num_agents,
            lanes_per_block,
            nav_cfg.grid_size,
            nav_cfg.k_slots,
            nav_cfg.area_cap,
            nav_cfg.walk_cols,
            num_rays,
            num_ord,
            1 if nav_cfg.batched_grid else 0,
            1 if nav_cfg.batched_centers else 0,
            1 if nav_cfg.batched_rects else 0,
            1 if nav_cfg.batched_walk_next else 0,
            1 if nav_cfg.batched_walk_dist else 0,
            1 if nav_cfg.has_walk_target_col else 0,
            1 if nav_cfg.batched_walk_target_col else 0,
            int(attacking_team),
            1 if config.enable_sound_perception else 0,
            1 if defender_patrol_enabled else 0,
            int(defender_patrol_period_ticks),
            int(defender_investigate_ticks),
        ),
        f32_args=(
            float(defender_anchor_frac),
            float(defender_anchor_spread_radius),
        ),
    )

    (
        out_move_xy,
        out_yaw_delta,
        out_pitch_delta,
        out_want_stance,
        out_want_sprint,
        out_want_jump,
        out_want_lean,
        out_fire,
        out_reload,
        out_sights_up,
        out_throw_kind,
        out_throw_vel,
        out_detonate_c4,
    ) = launcher(
        grid_2d,
        meta_2d,
        centers_2d,
        rects_2d,
        walk_next_2d,
        walk_dist_2d,
        walk_target_col_1d,
        num_areas_1d,
        state.tick.astype(jnp.int32).reshape(batch_size),
        obj_xyz.astype(jnp.float32).reshape(batch_size, 3),
        att_spawn_xyz.astype(jnp.float32).reshape(batch_size, 3),
        wp_areas.astype(jnp.int32).reshape(batch_size, 3),
        wp_xyz.astype(jnp.float32).reshape(batch_size, 3, 3),
        lane_flags,
        lane_params,
        ord_pos_flat,
        ord_vel_flat,
        ord_owner_flat,
        ord_kind_flat,
        ord_active_flat,
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.vel.astype(jnp.float32).reshape(total_agents, 3),
        agents.yaw.astype(jnp.float32).reshape(total_agents),
        agents.pitch.astype(jnp.float32).reshape(total_agents),
        agents.health.astype(jnp.float32).reshape(total_agents),
        agents.motor.eye_height.astype(jnp.float32).reshape(total_agents),
        agents.stance.astype(jnp.int8).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        agents.area_idx.astype(jnp.int32).reshape(total_agents),
        agents.waypoint_area_idx.astype(jnp.int32).reshape(total_agents),
        obj_goal_area.astype(jnp.int32).reshape(total_agents),
        agents.weapon.ammo_in_clip.astype(jnp.int16).reshape(total_agents),
        agents.weapon.ammo_reserve.astype(jnp.int16).reshape(total_agents),
        agents.weapon.reload_kind.astype(jnp.int8).reshape(total_agents),
        perc.suppression.astype(jnp.float32).reshape(total_agents),
        perc.blind_ticks.astype(jnp.int16).reshape(total_agents),
        perc.deaf_ticks.astype(jnp.int16).reshape(total_agents),
        perc.deaf_hearing_scale.astype(jnp.float32).reshape(total_agents),
        agent_flags,
        perc.sight_matrix.astype(jnp.uint8).reshape(total_agents, num_agents),
        perc.last_seen_tick.astype(jnp.int32).reshape(total_agents, num_agents),
        perc.last_seen_pos.astype(jnp.float32).reshape(total_agents * num_agents, 3),
        ray_ring_flat,
        raw_yaw_noise.astype(jnp.float32).reshape(total_agents),
        raw_pitch_noise.astype(jnp.float32).reshape(total_agents),
    )

    ba = (batch_size, num_agents)
    return SimAction(
        move=MoveAction(
            move_xy=out_move_xy.reshape(batch_size, num_agents, 2),
            yaw_delta=out_yaw_delta.reshape(ba),
            pitch_delta=out_pitch_delta.reshape(ba),
            want_stance=out_want_stance.reshape(ba),
            want_sprint=(out_want_sprint != jnp.uint8(0)).reshape(ba),
            want_jump=(out_want_jump != jnp.uint8(0)).reshape(ba),
            want_slide=jnp.zeros(ba, dtype=jnp.bool_),
            want_lean=out_want_lean.reshape(ba),
        ),
        combat=CombatAction(
            fire=(out_fire != jnp.uint8(0)).reshape(ba),
            reload=(out_reload != jnp.uint8(0)).reshape(ba),
            switch_slot=jnp.full(ba, NO_INDEX, dtype=jnp.int8),
            sights_up=(out_sights_up != jnp.uint8(0)).reshape(ba),
            aim_group=jnp.zeros(ba, dtype=jnp.int8),
        ),
        ordnance=make_ordnance_action(
            throw_kind=out_throw_kind.reshape(ba),
            throw_vel=out_throw_vel.reshape(batch_size, num_agents, 3),
            detonate_c4=(out_detonate_c4 != jnp.uint8(0)).reshape(ba),
        ),
        gear_toggles=gear_toggles,
    )


__all__ = [
    "CUDA_SCRIPTED_POLICY_KERNEL_NAME",
    "CUDA_SCRIPTED_POLICY_SOURCE",
    "MAX_CUDA_SCRIPTED_AGENTS",
    "cuda_scripted_sim_action",
    "supports_cuda_scripted_policy",
]
