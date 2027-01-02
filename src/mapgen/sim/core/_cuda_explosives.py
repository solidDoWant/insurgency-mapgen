"""Fused native CUDA C++ (NVRTC + ``jax.ffi``) explosives step kernel.

Replaces the 5 separate per-tick Pallas-Triton kernels in
:mod:`mapgen.sim.core.explosives_pallas` with a single SIMT CUDA kernel
(``cuda_explosives_step_kernel``, 1 thread block per environment lane ``b``,
``XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE`` via :mod:`mapgen.sim.core._cuda_ffi`):

1. Stage 1 (Spawn prep): hold-to-cook state transitions, free-slot assignment,
   launch velocity + pre-drawn rocket wobble, fuse countdown, and flight wobble.
2. Stage 2 (Ballistics): fused multi-substep ballistic integration, breakable window
   shattering, agent-body AABB collision + team rebound, and 3D BVH closest-hit
   (or ``hull_grid`` / ``hull_sdf_stand`` + floor / ``wall_bounds``) bounces.
3. Stage 3 (Detonate world): detonation/deactivation/dud masks, cache damage,
   smoke/fire cloud TTL decay and spawning, and breakable blast + glass damage.
4. Stage 4 (Agent effects): per-agent blast damage (with in-kernel BVH segment
   occlusion or ``sight_matrix`` cover and spawn-zone friendly-fire scaling),
   flashbang blind/deaf/suppression, unarmed 40mm / hand-grenade direct hits,
   fire DoT, health/alive update, stock consumption, throw-busy decay, and
   perception updates.
5. Stage 5 (Owner attribution): deterministic enemy/teammate blast damage and
   kill attribution across all victims in the lane.

All intermediate per-slot and per-agent state lives in dynamic shared memory
with zero intermediate global-memory buffers or padding allocations.
"""

from __future__ import annotations

import math
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim import settings as _sim_settings
from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._cuda_ffi import make_cuda_ffi_call
from mapgen.sim.core.bvh import _INV_DIR_MAX, RAY_EPSILON
from mapgen.sim.core.doors import active_breakable_blocks, resolve_breakable_tables
from mapgen.sim.core.explosives_pallas import (
    _AF_ACTIVE,
    _AF_ALIVE,
    _AF_CANNOT_THROW_BASE,
    _AF_COOK_UNDERHAND,
    _AF_HOLD_COOK,
    _AF_INCID_IMPACT,
    _AF_PRONE_CRAWLING,
    _AF_REQ_UNDERHAND,
    _BVH_RAY_BACKOFF,
    _BVH_SURFACE_OFFSET,
    _COOK_EQUIP_SECONDS,
    _COOK_FUSE_START_SECONDS,
    _DEFAULT_AT4_BUSY_SECONDS,
    _DEFAULT_C4_THROW_SPEED,
    _DEFAULT_EYE_CROUCH,
    _DEFAULT_EYE_PRONE,
    _DEFAULT_EYE_STAND,
    _DEFAULT_GL_BUSY_SECONDS,
    _DEFAULT_GL_DRAG,
    _DEFAULT_GL_GRAVITY,
    _DEFAULT_GL_LAUNCH_SPEED,
    _DEFAULT_GL_RELOAD_BUSY_SECONDS,
    _DEFAULT_ROCKET_ACCEL,
    _DEFAULT_ROCKET_MAX_SPEED,
    _DEFAULT_ROCKET_START_SPEED,
    _DEFAULT_RPG_BUSY_SECONDS,
    _DEFAULT_RPG_MAX_SPEED,
    _DEFAULT_RPG_RELOAD_BUSY_SECONDS,
    _DEFAULT_SUPPRESSION_RESISTANCE,
    _DEFAULT_THROW_BUSY_SECONDS,
    _DEFAULT_THROW_SPEED,
    _ET_ROCKET_DISP_DEG,
    _FLASH_HOLD_RATIO,
    _FLASH_MAX_SUPPRESSION_HOLD_SECONDS,
    _GRENADE_ENEMY_REBOUND_SPEED_SCALE,
    _GRENADE_GLASS_SPEED_SCALE,
    _GRENADE_TEAMMATE_REBOUND_SPEED_SCALE,
    _MOLOTOV_UNDERHAND_EARLIEST_RELEASE_SECONDS,
    _NUM_ORD_KINDS,
    _OVERHAND_EARLIEST_RELEASE_SECONDS,
    _PRONE_C4_THROW_SPEED,
    _PRONE_THROW_SPEED,
    _ROCKET_WOBBLE_INTERVAL_SECONDS,
    _SETTLE_SPEED,
    _UNDERHAND_C4_THROW_SPEED,
    _UNDERHAND_C4_UP_VEL,
    _UNDERHAND_EARLIEST_RELEASE_SECONDS,
    _UNDERHAND_THROW_SPEED,
    _UNDERHAND_UP_VEL,
    _pack_et_scalars,
    _prepare_bvh_buffers,
    _prepare_cache_pos,
    _prepare_fallback_grid,
    _prepare_spawn_zones,
)
from mapgen.sim.core.state import (
    BREAKABLE_WINDOW,
    DEFAULT_BREAKABLE_WINDOW_HP,
    STANCE_CROUCH,
    STANCE_PRONE,
    TEAM_NONE,
    UNDERBARREL_GP25_HE,
    UNDERBARREL_GP25_SMOKE,
    UNDERBARREL_M203_HE,
    UNDERBARREL_M203_INCID,
    UNDERBARREL_M203_SMOKE,
    UNDERBARREL_RIFLE_GRENADE,
    AgentState,
    PerceptionState,
    PickupState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
)
from mapgen.sim.deafness import BLAST_SECONDS, FLASH_ROWS, MUFFLED, SILENT
from mapgen.sim.flash import FACING_ANGLES, FLASH_HOLD, SIDE_SECONDS
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH, STANCE_HEIGHTS
from mapgen.sim.jaxsuppression import BLAST_RISE, FLASH_RISE, FLASH_SIDE_SHARES, HOLD_SECONDS, MAX_LEVEL

CRAWL_LOWER_SECONDS = float(_sim_settings.GAME_VALUES.crawl_grace)
MAX_STEP_UP = 24.0

CUDA_EXPLOSIVES_STEP_KERNEL_NAME: Final[str] = "cuda_explosives_step_kernel"
_MAX_SHARED_MEM_BYTES: Final[int] = 48 * 1024
_MAX_CUDA_BREAKABLES: Final[int] = 256

# Flag bit positions packed into i32_args[18].
_CF_HAS_PICKUPS: Final[int] = 1 << 0
_CF_ENFORCE_ALL_STOCKS: Final[int] = 1 << 1
_CF_HAS_HOLD_COOK: Final[int] = 1 << 2
_CF_HAS_IMM_THROW: Final[int] = 1 << 3
_CF_ET_INCID_IMPACT: Final[int] = 1 << 4
_CF_ET_FRAG_IMPACT: Final[int] = 1 << 5
_CF_HAS_BVH: Final[int] = 1 << 6
_CF_HAS_WALL_BOUNDS: Final[int] = 1 << 7
_CF_GRID_BATCHED: Final[int] = 1 << 8
_CF_HAS_BREAKABLES: Final[int] = 1 << 9
_CF_BREAKABLES_BATCHED: Final[int] = 1 << 10
_CF_USE_GL_ARMING_TICKS: Final[int] = 1 << 11
_CF_HAS_CACHE_POS: Final[int] = 1 << 12
_CF_CACHE_BATCHED: Final[int] = 1 << 13
_CF_DECAY_TIMERS: Final[int] = 1 << 14
_CF_USE_SIGHT_COVER: Final[int] = 1 << 15
_CF_HAS_SPAWN_ZONES: Final[int] = 1 << 16

_COS_FACING_0: Final[float] = math.cos(math.radians(FACING_ANGLES[0]))
_COS_FACING_1: Final[float] = math.cos(math.radians(FACING_ANGLES[1]))

CUDA_EXPLOSIVES_STEP_SOURCE: Final[str] = (
    r"""
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef int int32_t;
typedef unsigned int uint32_t;

// Ordnance kind codes.
static constexpr int32_t ORD_NONE = 0;
static constexpr int32_t ORD_FRAG = 1;
static constexpr int32_t ORD_SMOKE = 2;
static constexpr int32_t ORD_FLASH = 3;
static constexpr int32_t ORD_INCENDIARY = 4;
static constexpr int32_t ORD_C4 = 5;
static constexpr int32_t ORD_ROCKET = 6;
static constexpr int32_t ORD_GL_40MM = 7;
static constexpr int32_t ORD_GL_40MM_SMOKE = 8;
static constexpr int32_t NUM_ORD_KINDS = 9;

// Packed et_scalars indices.
static constexpr int32_t ET_GRAVITY = 0;
static constexpr int32_t ET_RESTITUTION = 1;
static constexpr int32_t ET_FRICTION = 2;
static constexpr int32_t ET_FLOOR_Z = 3;
static constexpr int32_t ET_FIRE_RADIUS = 4;
static constexpr int32_t ET_FIRE_DPS = 5;
static constexpr int32_t ET_FF_SCALE = 6;
static constexpr int32_t ET_SPAWN_FF_SCALE = 7;
static constexpr int32_t ET_CACHE_MULT = 8;
static constexpr int32_t ET_ROCKET_DISP_DEG = 9;
static constexpr int32_t ET_GL_ARMING_VAL = 10;
static constexpr int32_t ET_GL_SMOKE_ARM_TICKS = 11;
static constexpr int32_t ET_FLASH_MAX_BLIND = 12;
static constexpr int32_t ET_SMOKE_TTL = 13;
static constexpr int32_t ET_FIRE_TTL = 14;
static constexpr int32_t ET_ATT_TEAM = 15;

// Agent flags bitmask.
static constexpr uint8_t AF_ACTIVE = 1u;
static constexpr uint8_t AF_ALIVE = 2u;
static constexpr uint8_t AF_CANNOT_THROW_BASE = 4u;
static constexpr uint8_t AF_PRONE_CRAWLING = 8u;
static constexpr uint8_t AF_COOK_UNDERHAND = 16u;
static constexpr uint8_t AF_INCID_IMPACT = 32u;
static constexpr uint8_t AF_HOLD_COOK = 64u;
static constexpr uint8_t AF_REQ_UNDERHAND = 128u;

// Config flag bits.
static constexpr int32_t CF_HAS_PICKUPS = 1 << 0;
static constexpr int32_t CF_ENFORCE_ALL_STOCKS = 1 << 1;
static constexpr int32_t CF_HAS_HOLD_COOK = 1 << 2;
static constexpr int32_t CF_HAS_IMM_THROW = 1 << 3;
static constexpr int32_t CF_ET_INCID_IMPACT = 1 << 4;
static constexpr int32_t CF_ET_FRAG_IMPACT = 1 << 5;
static constexpr int32_t CF_HAS_BVH = 1 << 6;
static constexpr int32_t CF_HAS_WALL_BOUNDS = 1 << 7;
static constexpr int32_t CF_GRID_BATCHED = 1 << 8;
static constexpr int32_t CF_HAS_BREAKABLES = 1 << 9;
static constexpr int32_t CF_BREAKABLES_BATCHED = 1 << 10;
static constexpr int32_t CF_USE_GL_ARMING_TICKS = 1 << 11;
static constexpr int32_t CF_HAS_CACHE_POS = 1 << 12;
static constexpr int32_t CF_CACHE_BATCHED = 1 << 13;
static constexpr int32_t CF_DECAY_TIMERS = 1 << 14;
static constexpr int32_t CF_USE_SIGHT_COVER = 1 << 15;
static constexpr int32_t CF_HAS_SPAWN_ZONES = 1 << 16;

// Physics and gameplay constants synchronized from Python modules.
"""
    + f"""
static constexpr int32_t STANCE_CROUCH_V = {int(STANCE_CROUCH)};
static constexpr int32_t STANCE_PRONE_V = {int(STANCE_PRONE)};
static constexpr int32_t TEAM_NONE_V = {int(TEAM_NONE)};
static constexpr int32_t UB_M203_HE = {int(UNDERBARREL_M203_HE)};
static constexpr int32_t UB_GP25_HE = {int(UNDERBARREL_GP25_HE)};
static constexpr int32_t UB_RIFLE_GREN = {int(UNDERBARREL_RIFLE_GRENADE)};
static constexpr int32_t UB_M203_SMOKE = {int(UNDERBARREL_M203_SMOKE)};
static constexpr int32_t UB_GP25_SMOKE = {int(UNDERBARREL_GP25_SMOKE)};
static constexpr int32_t UB_M203_INCID = {int(UNDERBARREL_M203_INCID)};

static constexpr float FULL_HEALTH_F = {float(FULL_HEALTH)!r}f;
static constexpr float CELL_F = {float(CELL)!r}f;
static constexpr float INV_CELL_F = {float(1.0 / CELL)!r}f;
static constexpr float HULL_HW_F = {float(HULL_HALF_WIDTH)!r}f;
static constexpr float STANCE_H0_F = {float(STANCE_HEIGHTS[0])!r}f;
static constexpr float STANCE_H1_F = {float(STANCE_HEIGHTS[1])!r}f;
static constexpr float STANCE_H2_F = {float(STANCE_HEIGHTS[2])!r}f;
static constexpr float MAX_STEP_UP_F = {float(MAX_STEP_UP)!r}f;
static constexpr float DEFAULT_EYE_STAND_F = {float(_DEFAULT_EYE_STAND)!r}f;
static constexpr float DEFAULT_EYE_CROUCH_F = {float(_DEFAULT_EYE_CROUCH)!r}f;
static constexpr float DEFAULT_EYE_PRONE_F = {float(_DEFAULT_EYE_PRONE)!r}f;

static constexpr float GL_LAUNCH_SPEED_F = {float(_DEFAULT_GL_LAUNCH_SPEED)!r}f;
static constexpr float GL_GRAVITY_F = {float(_DEFAULT_GL_GRAVITY)!r}f;
static constexpr float GL_DRAG_F = {float(_DEFAULT_GL_DRAG)!r}f;
static constexpr float RKT_START_SPEED_F = {float(_DEFAULT_ROCKET_START_SPEED)!r}f;
static constexpr float RKT_MAX_SPEED_F = {float(_DEFAULT_ROCKET_MAX_SPEED)!r}f;
static constexpr float RPG_MAX_SPEED_F = {float(_DEFAULT_RPG_MAX_SPEED)!r}f;
static constexpr float RKT_ACCEL_F = {float(_DEFAULT_ROCKET_ACCEL)!r}f;
static constexpr float SETTLE_SPEED_F = {float(_SETTLE_SPEED)!r}f;
static constexpr float BVH_SURF_OFF_F = {float(_BVH_SURFACE_OFFSET)!r}f;
static constexpr float BVH_RAY_BACKOFF_F = {float(_BVH_RAY_BACKOFF)!r}f;
static constexpr float RAY_EPS_F = {float(RAY_EPSILON)!r}f;
static constexpr float INV_DIR_MAX_F = {float(_INV_DIR_MAX)!r}f;
static constexpr float INV_DIR_EPS_F = {float(1.0 / _INV_DIR_MAX)!r}f;

static constexpr float THROW_BUSY_F = {float(_DEFAULT_THROW_BUSY_SECONDS)!r}f;
static constexpr float AT4_BUSY_F = {float(_DEFAULT_AT4_BUSY_SECONDS)!r}f;
static constexpr float RPG_BUSY_F = {float(_DEFAULT_RPG_BUSY_SECONDS)!r}f;
static constexpr float RPG_RELOAD_BUSY_F = {float(_DEFAULT_RPG_RELOAD_BUSY_SECONDS)!r}f;
static constexpr float GL_BUSY_F = {float(_DEFAULT_GL_BUSY_SECONDS)!r}f;
static constexpr float GL_RELOAD_BUSY_F = {float(_DEFAULT_GL_RELOAD_BUSY_SECONDS)!r}f;
static constexpr float THROW_SPEED_F = {float(_DEFAULT_THROW_SPEED)!r}f;
static constexpr float PRONE_THROW_SPEED_F = {float(_PRONE_THROW_SPEED)!r}f;
static constexpr float C4_THROW_SPEED_F = {float(_DEFAULT_C4_THROW_SPEED)!r}f;
static constexpr float PRONE_C4_THROW_SPEED_F = {float(_PRONE_C4_THROW_SPEED)!r}f;
static constexpr float UNDER_THROW_SPEED_F = {float(_UNDERHAND_THROW_SPEED)!r}f;
static constexpr float UNDER_UP_VEL_F = {float(_UNDERHAND_UP_VEL)!r}f;
static constexpr float UNDER_C4_THROW_SPEED_F = {float(_UNDERHAND_C4_THROW_SPEED)!r}f;
static constexpr float UNDER_C4_UP_VEL_F = {float(_UNDERHAND_C4_UP_VEL)!r}f;

static constexpr float REBOUND_TM_F = {float(_GRENADE_TEAMMATE_REBOUND_SPEED_SCALE)!r}f;
static constexpr float REBOUND_EN_F = {float(_GRENADE_ENEMY_REBOUND_SPEED_SCALE)!r}f;
static constexpr float GLASS_SPEED_SCALE_F = {float(_GRENADE_GLASS_SPEED_SCALE)!r}f;

static constexpr float SUPP_RESIST_SCALE_F = {float(1.0 - _DEFAULT_SUPPRESSION_RESISTANCE)!r}f;
static constexpr float BLAST_RISE_F = {float(BLAST_RISE)!r}f;
static constexpr float FLASH_RISE_F = {float(FLASH_RISE)!r}f;
static constexpr float HOLD_SECONDS_F = {float(HOLD_SECONDS)!r}f;
static constexpr float MAX_LEVEL_F = {float(MAX_LEVEL)!r}f;
static constexpr float FLASH_HOLD_F = {float(FLASH_HOLD)!r}f;
static constexpr float FLASH_HOLD_RATIO_F = {float(_FLASH_HOLD_RATIO)!r}f;
static constexpr float FLASH_MAX_SUPP_HOLD_F = {float(_FLASH_MAX_SUPPRESSION_HOLD_SECONDS)!r}f;
static constexpr float MUFFLED_F = {float(MUFFLED)!r}f;
static constexpr float SILENT_F = {float(SILENT)!r}f;
static constexpr float COS_FACING_0_F = {float(_COS_FACING_0)!r}f;
static constexpr float COS_FACING_1_F = {float(_COS_FACING_1)!r}f;
static constexpr float SIDE_SEC_0_F = {float(SIDE_SECONDS[0])!r}f;
static constexpr float SIDE_SEC_1_F = {float(SIDE_SECONDS[1])!r}f;
static constexpr float SIDE_SEC_2_F = {float(SIDE_SECONDS[2])!r}f;
static constexpr float FLASH_SIDE_0_F = {float(FLASH_SIDE_SHARES[0])!r}f;
static constexpr float FLASH_SIDE_1_F = {float(FLASH_SIDE_SHARES[1])!r}f;
static constexpr float FLASH_SIDE_2_F = {float(FLASH_SIDE_SHARES[2])!r}f;
static constexpr float FLASH_ROW0_DIST_F = {float(FLASH_ROWS[0][0])!r}f;
static constexpr float FLASH_ROW0_SEC_F = {float(FLASH_ROWS[0][1])!r}f;
static constexpr float FLASH_ROW0_SHR_F = {float(FLASH_ROWS[0][2])!r}f;
static constexpr float FLASH_ROW1_DIST_F = {float(FLASH_ROWS[1][0])!r}f;
static constexpr float FLASH_ROW1_SEC_F = {float(FLASH_ROWS[1][1])!r}f;
static constexpr float FLASH_ROW1_SHR_F = {float(FLASH_ROWS[1][2])!r}f;
static constexpr float FLASH_ROW2_DIST_F = {float(FLASH_ROWS[2][0])!r}f;
static constexpr float FLASH_ROW2_SEC_F = {float(FLASH_ROWS[2][1])!r}f;
static constexpr float FLASH_ROW2_SHR_F = {float(FLASH_ROWS[2][2])!r}f;
static constexpr float DEG2RAD_F = {float(math.pi / 180.0)!r}f;
static constexpr float MIN_CP_WOBBLE_F = {float(math.cos(0.5 * math.pi - 1e-4))!r}f;
static constexpr float MAX_SP_WOBBLE_F = {float(math.sin(0.5 * math.pi - 1e-4))!r}f;
"""
    + r"""

static __device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

static __device__ __forceinline__ int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static __device__ __forceinline__ bool is_finite_f(float x) {
    return (x == x) && (x < 3.4e38f) && (x > -3.4e38f);
}

static __device__ __forceinline__ int32_t round_to_even_nonneg(float x) {
    float fl = floorf(x);
    float frac = x - fl;
    int32_t fl_i = static_cast<int32_t>(fl);
    bool is_odd = (fl_i & 1) != 0;
    bool up = (frac > 0.5f) || ((frac == 0.5f) && is_odd);
    return fl_i + (up ? 1 : 0);
}

static __device__ __forceinline__ int32_t underbarrel_ordnance_kind(int32_t uk) {
    if (uk == UB_M203_HE || uk == UB_GP25_HE || uk == UB_RIFLE_GREN) return ORD_GL_40MM;
    if (uk == UB_M203_SMOKE || uk == UB_GP25_SMOKE) return ORD_GL_40MM_SMOKE;
    if (uk == UB_M203_INCID) return ORD_INCENDIARY;
    return ORD_NONE;
}

static __device__ __forceinline__ float agent_eye_height(int32_t stance, float motor_eye_h) {
    if (motor_eye_h > 0.0f) return motor_eye_h;
    if (stance == STANCE_PRONE_V) return DEFAULT_EYE_PRONE_F;
    if (stance == STANCE_CROUCH_V) return DEFAULT_EYE_CROUCH_F;
    return DEFAULT_EYE_STAND_F;
}

static __device__ __forceinline__ void rotate_wobble(
    float& vx, float& vy, float& vz,
    float d_yaw, float d_pitch,
    float disp_deg
) {
    if (disp_deg <= 0.0f) return;
    float speed = sqrtf(vx * vx + vy * vy + vz * vz);
    if (speed <= 1e-6f) return;
    float horiz = sqrtf(vx * vx + vy * vy);
    float cy0 = (horiz > 1e-6f) ? (vx / horiz) : 1.0f;
    float sy0 = (horiz > 1e-6f) ? (vy / horiz) : 0.0f;
    float cp0 = horiz / speed;
    float sp0 = vz / speed;

    float cdy = cosf(d_yaw), sdy = sinf(d_yaw);
    float cdp = cosf(d_pitch), sdp = sinf(d_pitch);
    float cy = cy0 * cdy - sy0 * sdy;
    float sy = sy0 * cdy + cy0 * sdy;
    float cp = cp0 * cdp - sp0 * sdp;
    float sp = sp0 * cdp + cp0 * sdp;

    if (cp < MIN_CP_WOBBLE_F) {
        cp = MIN_CP_WOBBLE_F;
        sp = (sp >= 0.0f) ? MAX_SP_WOBBLE_F : -MAX_SP_WOBBLE_F;
    }
    vx = cp * cy * speed;
    vy = cp * sy * speed;
    vz = sp * speed;
}

static __device__ __forceinline__ void safe_inv_dir(
    float dx, float dy, float dz,
    float& idx, float& idy, float& idz
) {
    idx = (fabsf(dx) > INV_DIR_EPS_F) ? (1.0f / dx) : ((dx >= 0.0f) ? INV_DIR_MAX_F : -INV_DIR_MAX_F);
    idy = (fabsf(dy) > INV_DIR_EPS_F) ? (1.0f / dy) : ((dy >= 0.0f) ? INV_DIR_MAX_F : -INV_DIR_MAX_F);
    idz = (fabsf(dz) > INV_DIR_EPS_F) ? (1.0f / dz) : ((dz >= 0.0f) ? INV_DIR_MAX_F : -INV_DIR_MAX_F);
}

static __device__ __forceinline__ bool bvh_first_hit(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const int32_t* __restrict__ miss_next,
    const int32_t* __restrict__ leaf_idx,
    const float* __restrict__ leaf_v0,
    const float* __restrict__ leaf_e1,
    const float* __restrict__ leaf_e2,
    const float* __restrict__ origin,
    int32_t num_nodes,
    float ox_w, float oy_w, float oz_w,
    float dx, float dy, float dz,
    float tmax,
    float& out_t, float& out_nx, float& out_ny, float& out_nz
) {
    const float DET_EPS = 1e-8f;
    const float BARY_EPS = 1e-5f;

    float ox = ox_w - origin[0];
    float oy = oy_w - origin[1];
    float oz = oz_w - origin[2];
    float irx, iry, irz;
    safe_inv_dir(dx, dy, dz, irx, iry, irz);

    bool best_hit = false;
    float best_t = tmax;
    float raw_nx = 0.0f, raw_ny = 0.0f, raw_nz = 0.0f;

    int32_t node = 0;
    for (int32_t step = 0; step < num_nodes && node >= 0; ++step) {
        float tx0 = (bmin[node * 3 + 0] - ox) * irx;
        float tx1 = (bmax[node * 3 + 0] - ox) * irx;
        float ty0 = (bmin[node * 3 + 1] - oy) * iry;
        float ty1 = (bmax[node * 3 + 1] - oy) * iry;
        float tz0 = (bmin[node * 3 + 2] - oz) * irz;
        float tz1 = (bmax[node * 3 + 2] - oz) * irz;

        float t_lo = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fminf(tz0, tz1));
        float t_hi = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fmaxf(tz0, tz1));
        if (!(t_hi >= fmaxf(t_lo, 0.0f) && t_lo <= best_t)) {
            node = miss_next[node];
            continue;
        }
        int32_t lidx = leaf_idx[node];
        if (lidx < 0) {
            node = node + 1;
            continue;
        }
        int32_t base = lidx * 12;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int32_t off = base + k * 3;
            float v0x = leaf_v0[off + 0], v0y = leaf_v0[off + 1], v0z = leaf_v0[off + 2];
            float e1x = leaf_e1[off + 0], e1y = leaf_e1[off + 1], e1z = leaf_e1[off + 2];
            float e2x = leaf_e2[off + 0], e2y = leaf_e2[off + 1], e2z = leaf_e2[off + 2];

            float px = dy * e2z - dz * e2y;
            float py = dz * e2x - dx * e2z;
            float pz = dx * e2y - dy * e2x;
            float det = e1x * px + e1y * py + e1z * pz;
            if (fabsf(det) <= DET_EPS) continue;
            float inv_det = 1.0f / det;

            float tx = ox - v0x, ty = oy - v0y, tz = oz - v0z;
            float u = (tx * px + ty * py + tz * pz) * inv_det;
            if (u < -BARY_EPS) continue;

            float qx = ty * e1z - tz * e1y;
            float qy = tz * e1x - tx * e1z;
            float qz = tx * e1y - ty * e1x;
            float v = (dx * qx + dy * qy + dz * qz) * inv_det;
            if (v < -BARY_EPS || (u + v) > 1.0f + BARY_EPS) continue;

            float t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
            bool closer = best_hit ? (t < best_t) : (t <= best_t);
            if (t >= 0.0f && closer) {
                best_hit = true;
                best_t = t;
                raw_nx = e1y * e2z - e1z * e2y;
                raw_ny = e1z * e2x - e1x * e2z;
                raw_nz = e1x * e2y - e1y * e2x;
            }
        }
        node = miss_next[node];
    }

    out_t = best_t;
    float n_len = sqrtf(raw_nx * raw_nx + raw_ny * raw_ny + raw_nz * raw_nz);
    if (best_hit && n_len > 1e-6f) {
        float inv_n = 1.0f / n_len;
        out_nx = raw_nx * inv_n;
        out_ny = raw_ny * inv_n;
        out_nz = raw_nz * inv_n;
    } else {
        out_nx = 0.0f;
        out_ny = 0.0f;
        out_nz = 1.0f;
    }
    return best_hit;
}

static __device__ __forceinline__ bool bvh_segment_blocked(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const int32_t* __restrict__ miss_next,
    const int32_t* __restrict__ leaf_idx,
    const float* __restrict__ leaf_v0,
    const float* __restrict__ leaf_e1,
    const float* __restrict__ leaf_e2,
    const float* __restrict__ origin,
    int32_t num_nodes,
    float p0x, float p0y, float p0z,
    float p1x, float p1y, float p1z
) {
    const float DET_EPS = 1e-7f;
    const float BARY_EPS = 1e-5f;
    const float eps2 = 2.0f * RAY_EPS_F;

    float delx = p1x - p0x, dely = p1y - p0y, delz = p1z - p0z;
    float length = sqrtf(delx * delx + dely * dely + delz * delz);
    if (length <= eps2) return false;

    float inv_len = 1.0f / length;
    float dx = delx * inv_len, dy = dely * inv_len, dz = delz * inv_len;
    float ox = (p0x - origin[0]) + dx * RAY_EPS_F;
    float oy = (p0y - origin[1]) + dy * RAY_EPS_F;
    float oz = (p0z - origin[2]) + dz * RAY_EPS_F;
    float tmax = fmaxf(length - eps2, 0.0f);
    float irx, iry, irz;
    safe_inv_dir(dx, dy, dz, irx, iry, irz);

    int32_t node = 0;
    for (int32_t step = 0; step < num_nodes && node >= 0; ++step) {
        float tx0 = (bmin[node * 3 + 0] - ox) * irx;
        float tx1 = (bmax[node * 3 + 0] - ox) * irx;
        float ty0 = (bmin[node * 3 + 1] - oy) * iry;
        float ty1 = (bmax[node * 3 + 1] - oy) * iry;
        float tz0 = (bmin[node * 3 + 2] - oz) * irz;
        float tz1 = (bmax[node * 3 + 2] - oz) * irz;

        float t_lo = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fminf(tz0, tz1));
        float t_hi = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fmaxf(tz0, tz1));
        if (!(t_hi >= fmaxf(t_lo, 0.0f) && t_lo <= tmax)) {
            node = miss_next[node];
            continue;
        }
        int32_t lidx = leaf_idx[node];
        if (lidx < 0) {
            node = node + 1;
            continue;
        }
        int32_t base = lidx * 12;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int32_t off = base + k * 3;
            float v0x = leaf_v0[off + 0], v0y = leaf_v0[off + 1], v0z = leaf_v0[off + 2];
            float e1x = leaf_e1[off + 0], e1y = leaf_e1[off + 1], e1z = leaf_e1[off + 2];
            float e2x = leaf_e2[off + 0], e2y = leaf_e2[off + 1], e2z = leaf_e2[off + 2];

            float px = dy * e2z - dz * e2y;
            float py = dz * e2x - dx * e2z;
            float pz = dx * e2y - dy * e2x;
            float det = e1x * px + e1y * py + e1z * pz;
            if (fabsf(det) <= DET_EPS) continue;
            float inv_det = 1.0f / det;

            float tx = ox - v0x, ty = oy - v0y, tz = oz - v0z;
            float u = (tx * px + ty * py + tz * pz) * inv_det;
            if (u < -BARY_EPS) continue;

            float qx = ty * e1z - tz * e1y;
            float qy = tz * e1x - tx * e1z;
            float qz = tx * e1y - ty * e1x;
            float v = (dx * qx + dy * qy + dz * qz) * inv_det;
            if (v < -BARY_EPS || (u + v) > 1.0f + BARY_EPS) continue;

            float t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
            if (t >= 0.0f && t <= tmax) return true;
        }
        node = miss_next[node];
    }
    return false;
}

static __device__ __forceinline__ bool grid_walkable(
    const float* __restrict__ grid_2d,
    float px, float py,
    int32_t b, int32_t grid_mode, bool grid_batched,
    int32_t grid_layers, int32_t grid_w, int32_t grid_h
) {
    int32_t gx = static_cast<int32_t>(floorf(px * INV_CELL_F));
    int32_t gy = static_cast<int32_t>(floorf(py * INV_CELL_F));
    if (gx < 0 || gx >= grid_w || gy < 0 || gy >= grid_h) return false;
    if (grid_mode == 1) {
        for (int32_t layer = 0; layer < grid_layers; ++layer) {
            int32_t row = grid_batched ? ((b * grid_layers + layer) * grid_w + gx) : (layer * grid_w + gx);
            float val = grid_2d[row * grid_h + gy];
            if (is_finite_f(val)) return true;
        }
        return false;
    }
    if (grid_mode == 2) {
        int32_t row = grid_batched ? (b * grid_w + gx) : gx;
        return grid_2d[row * grid_h + gy] > 0.0f;
    }
    return grid_2d[gx * grid_h + gy] > 0.0f;
}

static __device__ __forceinline__ float sample_floor_z(
    const float* __restrict__ grid_2d,
    float px, float py, float cur_z, float fallback_z,
    int32_t b, int32_t grid_mode, bool grid_batched,
    int32_t grid_layers, int32_t grid_w, int32_t grid_h
) {
    if (grid_mode != 1) return fallback_z;
    int32_t gx = static_cast<int32_t>(floorf(px * INV_CELL_F));
    int32_t gy = static_cast<int32_t>(floorf(py * INV_CELL_F));
    if (gx < 0 || gx >= grid_w || gy < 0 || gy >= grid_h) return fallback_z;
    if (grid_layers == 1 && !grid_batched) {
        float raw = grid_2d[gx * grid_h + gy];
        return is_finite_f(raw) ? raw : fallback_z;
    }
    float limit_z = cur_z + MAX_STEP_UP_F;
    bool has_best = false;
    float best_z = -1e30f;
    for (int32_t layer = 0; layer < grid_layers; ++layer) {
        int32_t row = grid_batched ? ((b * grid_layers + layer) * grid_w + gx) : (layer * grid_w + gx);
        float val = grid_2d[row * grid_h + gy];
        if (is_finite_f(val) && val <= limit_z) {
            if (!has_best || val > best_z) {
                has_best = true;
                best_z = val;
            }
        }
    }
    return has_best ? best_z : fallback_z;
}

extern "C" __global__ void cuda_explosives_step_kernel(
    // Input buffers (64)
    const uint8_t* __restrict__ ord_active,
    const float* __restrict__ ord_pos,
    const float* __restrict__ ord_vel,
    const int8_t* __restrict__ ord_kind,
    const int16_t* __restrict__ ord_fuse,
    const int16_t* __restrict__ ord_owner,
    const uint8_t* __restrict__ ord_imp_det,
    const uint8_t* __restrict__ smk_active,
    const float* __restrict__ smk_pos,
    const int16_t* __restrict__ smk_ttl,
    const uint8_t* __restrict__ fir_active,
    const float* __restrict__ fir_pos,
    const int16_t* __restrict__ fir_ttl,
    const float* __restrict__ ag_pos,
    const float* __restrict__ ag_vel,
    const float* __restrict__ ag_yaw,
    const float* __restrict__ ag_pitch,
    const int8_t* __restrict__ ag_stance,
    const float* __restrict__ ag_eye_h,
    const float* __restrict__ ag_lean,
    const float* __restrict__ ag_health,
    const int8_t* __restrict__ ag_team,
    const uint8_t* __restrict__ ag_flags,
    const uint8_t* __restrict__ ag_imm,
    const uint8_t* __restrict__ ag_can_trig_c4,
    const int16_t* __restrict__ ag_frag_stock,
    const int16_t* __restrict__ ag_ord_stock,
    const int16_t* __restrict__ ag_pick_stock,
    const int8_t* __restrict__ ag_ub_kind,
    const int16_t* __restrict__ ag_ub_ammo,
    const float* __restrict__ ag_throw_busy,
    const int8_t* __restrict__ ag_cook_kind,
    const int16_t* __restrict__ ag_cook_hold,
    const int8_t* __restrict__ act_throw_kind,
    const float* __restrict__ act_throw_vel,
    const int16_t* __restrict__ perc_blind,
    const int16_t* __restrict__ perc_deaf,
    const float* __restrict__ perc_supp,
    const float* __restrict__ perc_hold,
    const float* __restrict__ perc_deaf_scale,
    const float* __restrict__ d_yaw_spawn,
    const float* __restrict__ d_pitch_spawn,
    const float* __restrict__ d_yaw_flight,
    const float* __restrict__ d_pitch_flight,
    const uint8_t* __restrict__ sight_mat,
    const float* __restrict__ bvh_bmin,
    const float* __restrict__ bvh_bmax,
    const int32_t* __restrict__ bvh_miss_next,
    const int32_t* __restrict__ bvh_leaf_idx,
    const float* __restrict__ bvh_leaf_v0,
    const float* __restrict__ bvh_leaf_e1,
    const float* __restrict__ bvh_leaf_e2,
    const float* __restrict__ bvh_origin,
    const float* __restrict__ grid_2d,
    const float* __restrict__ wall_bounds,
    const float* __restrict__ cache_pos,
    const float* __restrict__ spawn_zones,
    const float* __restrict__ brk_bounds,
    const uint8_t* __restrict__ brk_flags,
    const float* __restrict__ brk_hp,
    const int16_t* __restrict__ et_fuse,
    const float* __restrict__ et_radius,
    const float* __restrict__ et_damage,
    const float* __restrict__ et_scalars,
    // Output buffers (36)
    uint8_t* __restrict__ out_ord_active,
    float* __restrict__ out_ord_pos,
    float* __restrict__ out_ord_vel,
    int8_t* __restrict__ out_ord_kind,
    int16_t* __restrict__ out_ord_fuse,
    int16_t* __restrict__ out_ord_owner,
    uint8_t* __restrict__ out_ord_imp_det,
    uint8_t* __restrict__ out_smk_active,
    float* __restrict__ out_smk_pos,
    int16_t* __restrict__ out_smk_ttl,
    uint8_t* __restrict__ out_fir_active,
    float* __restrict__ out_fir_pos,
    int16_t* __restrict__ out_fir_ttl,
    float* __restrict__ out_health,
    uint8_t* __restrict__ out_alive,
    int16_t* __restrict__ out_frag_stock,
    int16_t* __restrict__ out_ord_stock,
    int16_t* __restrict__ out_pick_stock,
    int16_t* __restrict__ out_ub_ammo,
    float* __restrict__ out_throw_busy,
    int8_t* __restrict__ out_cook_kind,
    int16_t* __restrict__ out_cook_hold,
    uint8_t* __restrict__ out_cook_under,
    int16_t* __restrict__ out_blind,
    int16_t* __restrict__ out_deaf,
    float* __restrict__ out_supp,
    float* __restrict__ out_hold,
    float* __restrict__ out_deaf_scale,
    float* __restrict__ out_blast_dmg,
    float* __restrict__ out_cache_dmg,
    float* __restrict__ out_dmg_dealt,
    float* __restrict__ out_team_dmg,
    int32_t* __restrict__ out_kills,
    int32_t* __restrict__ out_team_kills,
    float* __restrict__ out_brk_dmg,
    int8_t* __restrict__ out_deployed_kind,
    // i32_args (24)
    int32_t batch_size,
    int32_t num_agents,
    int32_t k_ord,
    int32_t k_smk,
    int32_t k_fir,
    int32_t k_brk,
    int32_t fuse_len,
    int32_t rad_len,
    int32_t dmg_len,
    int32_t substeps,
    int32_t wobble_period,
    int32_t cook_fuse_start,
    int32_t start_hold_val,
    int32_t imm_cooked,
    int32_t min_rel_overhand,
    int32_t min_rel_underhand,
    int32_t min_rel_mol_underhand,
    int32_t blast_deaf_ticks,
    int32_t cfg_flags,
    int32_t num_bvh_nodes,
    int32_t grid_mode,
    int32_t grid_layers,
    int32_t grid_w,
    int32_t grid_h,
    // f32_args (2)
    float dt,
    float default_window_hp
) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) return;
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t bdim = static_cast<int32_t>(blockDim.x);

    const bool has_pickups = (cfg_flags & CF_HAS_PICKUPS) != 0;
    const bool enforce_all_stocks = (cfg_flags & CF_ENFORCE_ALL_STOCKS) != 0;
    const bool has_hold_cook = (cfg_flags & CF_HAS_HOLD_COOK) != 0;
    const bool has_imm_throw = (cfg_flags & CF_HAS_IMM_THROW) != 0;
    const bool et_incid_impact = (cfg_flags & CF_ET_INCID_IMPACT) != 0;
    const bool et_frag_impact = (cfg_flags & CF_ET_FRAG_IMPACT) != 0;
    const bool has_bvh = (cfg_flags & CF_HAS_BVH) != 0;
    const bool has_wall_bounds = (cfg_flags & CF_HAS_WALL_BOUNDS) != 0;
    const bool grid_batched = (cfg_flags & CF_GRID_BATCHED) != 0;
    const bool has_breakables = (cfg_flags & CF_HAS_BREAKABLES) != 0;
    const bool breakables_batched = (cfg_flags & CF_BREAKABLES_BATCHED) != 0;
    const bool use_gl_arming_ticks = (cfg_flags & CF_USE_GL_ARMING_TICKS) != 0;
    const bool has_cache_pos = (cfg_flags & CF_HAS_CACHE_POS) != 0;
    const bool cache_batched = (cfg_flags & CF_CACHE_BATCHED) != 0;
    const bool decay_timers = (cfg_flags & CF_DECAY_TIMERS) != 0;
    const bool use_sight_cover = (cfg_flags & CF_USE_SIGHT_COVER) != 0;
    const bool has_spawn_zones = (cfg_flags & CF_HAS_SPAWN_ZONES) != 0;

    // Partition dynamic shared memory (4-byte, then 2-byte, then 1-byte aligned).
    extern __shared__ unsigned char smem[];
    float* s_owner_dmg = reinterpret_cast<float*>(smem);
    float* s_imp_ticks = s_owner_dmg + num_agents * num_agents;
    float* s_imp_dist = s_imp_ticks + k_ord;
    float* s_body_spd = s_imp_dist + k_ord;
    float* s_dist_tr = s_body_spd + k_ord;
    int32_t* s_body_ag = reinterpret_cast<int32_t*>(s_dist_tr + k_ord);
    int32_t* s_flags = s_body_ag + k_ord;
    int16_t* s_fuse_ticked = reinterpret_cast<int16_t*>(s_flags + 8);
    int16_t* s_prior_ticks = s_fuse_ticked + k_ord;
    int16_t* s_best_killer = s_prior_ticks + k_ord;
    uint8_t* s_ord_act = reinterpret_cast<uint8_t*>(s_best_killer + num_agents);
    uint8_t* s_just_sp = s_ord_act + k_ord;
    uint8_t* s_force_det = s_just_sp + k_ord;
    uint8_t* s_stick = s_force_det + k_ord;
    uint8_t* s_any_imp = s_stick + k_ord;
    uint8_t* s_any_body = s_any_imp + k_ord;
    uint8_t* s_det = s_any_body + k_ord;
    uint8_t* s_direct = s_det + k_ord;
    uint8_t* s_ag_threw = s_direct + k_ord;
    int8_t* s_spawn_kind = reinterpret_cast<int8_t*>(s_ag_threw + num_agents);
    uint8_t* s_start_busy = reinterpret_cast<uint8_t*>(s_spawn_kind + num_agents);
    uint8_t* s_win_broken = s_start_busy + num_agents;
    uint8_t* s_win_broken_sub = s_win_broken + k_brk;

    const int32_t base_o = b * k_ord;
    const int32_t base_a = b * num_agents;
    const int32_t base_s = b * k_smk;
    const int32_t base_f = b * k_fir;
    const int32_t base_brk = b * k_brk;
    const int32_t fuse_max = (fuse_len > 0) ? (fuse_len - 1) : 0;
    const int32_t rad_max = (rad_len > 0) ? (rad_len - 1) : 0;
    const int32_t dmg_max = (dmg_len > 0) ? (dmg_len - 1) : 0;

    if (tid < 8) s_flags[tid] = 0;
    if (has_breakables) {
        for (int32_t j = tid; j < k_brk; j += bdim) {
            s_win_broken[j] = 0u;
            s_win_broken_sub[j] = 0u;
        }
    }
    __syncthreads();

    // =========================================================================
    // STAGE 1: Spawn prep, hold-to-cook, fuse countdown, rocket wobble
    // =========================================================================
    for (int32_t k = tid; k < k_ord; k += bdim) {
        if (ord_active[base_o + k] != 0u) s_flags[0] = 1;
    }
    for (int32_t a = tid; a < num_agents; a += bdim) {
        if (act_throw_kind[base_a + a] != 0 || ag_cook_kind[base_a + a] != 0) s_flags[1] = 1;
    }
    for (int32_t c = tid; c < k_smk; c += bdim) {
        if (smk_active[base_s + c] != 0u) s_flags[7] = 1;
    }
    for (int32_t c = tid; c < k_fir; c += bdim) {
        if (fir_active[base_f + c] != 0u) s_flags[7] = 1;
    }
    __syncthreads();

    const bool has_ord_init = (s_flags[0] != 0);
    const bool has_throw_or_cook = (s_flags[1] != 0);
    const float disp_deg = et_scalars[ET_ROCKET_DISP_DEG];

    // Copy ordnance slots into outputs / shared state.
    for (int32_t k = tid; k < k_ord; k += bdim) {
        int32_t ok = base_o + k;
        int16_t fs = ord_fuse[ok];
        s_ord_act[k] = has_ord_init ? ord_active[ok] : 0u;
        out_ord_pos[ok * 3 + 0] = ord_pos[ok * 3 + 0];
        out_ord_pos[ok * 3 + 1] = ord_pos[ok * 3 + 1];
        out_ord_pos[ok * 3 + 2] = ord_pos[ok * 3 + 2];
        out_ord_vel[ok * 3 + 0] = ord_vel[ok * 3 + 0];
        out_ord_vel[ok * 3 + 1] = ord_vel[ok * 3 + 1];
        out_ord_vel[ok * 3 + 2] = ord_vel[ok * 3 + 2];
        out_ord_kind[ok] = ord_kind[ok];
        out_ord_fuse[ok] = fs;
        out_ord_owner[ok] = ord_owner[ok];
        out_ord_imp_det[ok] = ord_imp_det[ok];
        s_just_sp[k] = 0u;
        s_force_det[k] = 0u;
        if (!has_ord_init && !has_throw_or_cook) {
            s_fuse_ticked[k] = fs;
            s_prior_ticks[k] = 0;
            s_stick[k] = 0u;
        }
    }

    if (!has_throw_or_cook) {
        for (int32_t a = tid; a < num_agents; a += bdim) {
            int32_t ba = base_a + a;
            uint8_t fl = ag_flags[ba];
            s_ag_threw[a] = 0u;
            s_spawn_kind[a] = 0;
            s_start_busy[a] = 0u;
            out_cook_kind[ba] = ag_cook_kind[ba];
            out_cook_hold[ba] = ag_cook_hold[ba];
            out_cook_under[ba] = ((fl & AF_COOK_UNDERHAND) != 0u) ? 1u : 0u;
        }
        if (tid == 0) {
            s_flags[2] = has_ord_init ? 1 : 0;
            s_flags[3] = 0;
        }
    }
    __syncthreads();

    if (has_throw_or_cook && tid == 0) {
        int32_t next_k = 0;
        bool lane_ord = has_ord_init;
        bool lane_threw = false;

        for (int32_t a = 0; a < num_agents; ++a) {
            int32_t ba = base_a + a;
            uint8_t fl = ag_flags[ba];
            int32_t tk = static_cast<int32_t>(act_throw_kind[ba]);
            int32_t ck = static_cast<int32_t>(ag_cook_kind[ba]);
            int32_t ch = static_cast<int32_t>(ag_cook_hold[ba]);

            // Check stock availability.
            int32_t frag_st = static_cast<int32_t>(ag_frag_stock[ba]);
            bool has_stock = true;
            if (!has_pickups && !enforce_all_stocks) {
                has_stock = (tk != ORD_FRAG) || (frag_st > 0);
            } else {
                int32_t safe_tk = clamp_i32(tk, 0, NUM_ORD_KINDS - 1);
                int32_t base_st = static_cast<int32_t>(ag_ord_stock[ba * NUM_ORD_KINDS + safe_tk]);
                if (has_pickups) {
                    int32_t pst = static_cast<int32_t>(ag_pick_stock[ba * NUM_ORD_KINDS + safe_tk]);
                    if (pst > base_st) base_st = pst;
                }
                if (tk == ORD_FRAG && frag_st > base_st) base_st = frag_st;
                int32_t ub_ord = underbarrel_ordnance_kind(static_cast<int32_t>(ag_ub_kind[ba]));
                int32_t ub_a = static_cast<int32_t>(ag_ub_ammo[ba]);
                if (ub_a < 0) ub_a = 0;
                if (ub_ord > 0 && ub_ord == tk) base_st += ub_a;
                has_stock = (tk == 0) || (base_st > 0);
                if (tk == ORD_C4 && has_stock) {
                    for (int32_t k = 0; k < k_ord; ++k) {
                        int32_t ok = base_o + k;
                        if (ord_active[ok] != 0u &&
                            static_cast<int32_t>(ord_kind[ok]) == ORD_C4 &&
                            static_cast<int32_t>(ord_owner[ok]) == a) {
                            has_stock = false;
                            break;
                        }
                    }
                }
            }

            // Resolve hold-to-cook and throw state.
            bool active_mask = (fl & AF_ACTIVE) != 0u;
            bool alive_now = active_mask && ((fl & AF_ALIVE) != 0u);
            bool cannot_base = (fl & AF_CANNOT_THROW_BASE) != 0u;
            bool prone_crawl = (fl & AF_PRONE_CRAWLING) != 0u;
            bool cook_under = (fl & AF_COOK_UNDERHAND) != 0u;
            bool incid_imp = (fl & AF_INCID_IMPACT) != 0u;
            bool hold_cook = (fl & AF_HOLD_COOK) != 0u;
            bool req_under = (fl & AF_REQ_UNDERHAND) != 0u;

            float busy = ag_throw_busy[ba];
            bool was_cooking = active_mask && (ck > 0) && (ck < NUM_ORD_KINDS);
            bool is_gl_req = (tk == ORD_GL_40MM) || (tk == ORD_GL_40MM_SMOKE);
            bool req_valid = (tk > 0) && (tk < NUM_ORD_KINDS) && has_stock && (busy <= 0.0f) &&
                             !(cannot_base || (prone_crawl && is_gl_req));

            int32_t next_hold = ch + 1;
            int32_t ck_base_f = static_cast<int32_t>(et_fuse[clamp_i32(ck, 0, fuse_max)]);
            bool is_mol = (ck == ORD_INCENDIARY) && incid_imp;
            bool can_cook = (!cook_under) && (!is_mol);
            int32_t cur_rem = 0;
            int32_t nxt_rem = 0;
            if (was_cooking) {
                int32_t c_sub = can_cook ? (ch > cook_fuse_start ? (ch - cook_fuse_start) : 0) : 0;
                int32_t n_sub = can_cook ? (next_hold > cook_fuse_start ? (next_hold - cook_fuse_start) : 0) : 0;
                cur_rem = (ck_base_f - c_sub > 0) ? (ck_base_f - c_sub) : 0;
                nxt_rem = (ck_base_f - n_sub > 0) ? (ck_base_f - n_sub) : 0;
            }
            bool drop_death = (!alive_now) && was_cooking && can_cook && (ch >= cook_fuse_start);
            int32_t min_rel = cook_under ? (is_mol ? min_rel_mol_underhand : min_rel_underhand) : min_rel_overhand;

            int32_t sp_kind = was_cooking ? ck : tk;
            int32_t def_fuse = static_cast<int32_t>(et_fuse[clamp_i32(sp_kind, 0, fuse_max)]);
            bool eff_under = was_cooking ? cook_under : req_under;
            bool sp_cookable = (sp_kind >= ORD_FRAG) && (sp_kind <= ORD_INCENDIARY);
            int32_t imm_def_fuse = def_fuse;
            if (sp_cookable && (!eff_under) && !((sp_kind == ORD_INCENDIARY) && incid_imp)) {
                imm_def_fuse = (def_fuse - imm_cooked > 1) ? (def_fuse - imm_cooked) : 1;
            }

            bool rel_cook, want_imm, det_hand, want_throw, drop_zvel;
            int32_t sp_fuse, new_ck, new_ch;
            bool new_cu;
            if (!has_hold_cook) {
                rel_cook = alive_now && was_cooking;
                want_imm = alive_now && (!was_cooking) && req_valid;
                det_hand = false;
                want_throw = want_imm || rel_cook || drop_death;
                drop_zvel = drop_death;
                sp_fuse = was_cooking ? cur_rem : imm_def_fuse;
                new_ck = was_cooking ? 0 : ck;
                new_ch = was_cooking ? 0 : ch;
                new_cu = was_cooking ? false : cook_under;
            } else {
                bool is_imm = has_imm_throw ? (ag_imm[ba] != 0u) : false;
                bool req_cookable = (tk >= ORD_FRAG) && (tk <= ORD_INCENDIARY) && (!is_imm);
                bool start_cook = alive_now && (!was_cooking) && hold_cook && req_cookable && req_valid;
                det_hand = alive_now && was_cooking && can_cook && (nxt_rem <= 0);
                rel_cook = alive_now && was_cooking && (!det_hand) && (!hold_cook) && (next_hold >= min_rel);
                bool still_cook = alive_now && was_cooking && (!det_hand) && (!rel_cook);
                want_imm = alive_now && (!was_cooking) && (is_imm || hold_cook) && (!req_cookable) && req_valid;
                want_throw = want_imm || rel_cook || det_hand || drop_death;
                drop_zvel = det_hand || drop_death;
                sp_fuse = det_hand ? 0 : (rel_cook ? nxt_rem : (drop_death ? cur_rem : imm_def_fuse));
                new_ck = start_cook ? tk : (still_cook ? ck : 0);
                new_ch = start_cook ? start_hold_val : (still_cook ? next_hold : 0);
                new_cu = start_cook ? req_under : (still_cook ? cook_under : false);
            }

            s_spawn_kind[a] = static_cast<int8_t>(sp_kind);
            s_start_busy[a] = (want_imm || rel_cook) ? 1u : 0u;
            out_cook_kind[ba] = static_cast<int8_t>(new_ck);
            out_cook_hold[ba] = static_cast<int16_t>(new_ch);
            out_cook_under[ba] = new_cu ? 1u : 0u;

            bool got_slot = false;
            int32_t slot_k = -1;
            if (want_throw) {
                for (int32_t k = next_k; k < k_ord; ++k) {
                    if (ord_active[base_o + k] == 0u) {
                        slot_k = k;
                        got_slot = true;
                        break;
                    }
                }
            }
            if (got_slot) {
                next_k = slot_k + 1;
                lane_ord = true;
                lane_threw = true;

                float yaw = ag_yaw[ba];
                float pitch = ag_pitch[ba];
                int32_t stance = static_cast<int32_t>(ag_stance[ba]);
                float avx = ag_vel[ba * 3 + 0], avy = ag_vel[ba * 3 + 1], avz = ag_vel[ba * 3 + 2];
                float yr = yaw * DEG2RAD_F;
                float pr = pitch * DEG2RAD_F;
                float cp = cosf(pr);
                float vdx = cp * cosf(yr), vdy = cp * sinf(yr), vdz = sinf(pr);

                bool is_prone = (stance == STANCE_PRONE_V);
                bool is_gl = (sp_kind == ORD_GL_40MM) || (sp_kind == ORD_GL_40MM_SMOKE);
                bool is_rkt = (sp_kind == ORD_ROCKET);
                bool is_c4 = (sp_kind == ORD_C4);

                float dvx, dvy, dvz;
                if (is_gl) {
                    dvx = vdx * GL_LAUNCH_SPEED_F;
                    dvy = vdy * GL_LAUNCH_SPEED_F;
                    dvz = vdz * GL_LAUNCH_SPEED_F;
                } else if (is_rkt) {
                    dvx = vdx * RKT_START_SPEED_F;
                    dvy = vdy * RKT_START_SPEED_F;
                    dvz = vdz * RKT_START_SPEED_F;
                } else if (is_c4) {
                    float c_spd = is_prone ? PRONE_C4_THROW_SPEED_F : C4_THROW_SPEED_F;
                    dvx = (eff_under ? (vdx * UNDER_C4_THROW_SPEED_F) : (vdx * c_spd)) + avx;
                    dvy = (eff_under ? (vdy * UNDER_C4_THROW_SPEED_F) : (vdy * c_spd)) + avy;
                    dvz = (eff_under ? (vdz * UNDER_C4_THROW_SPEED_F + UNDER_C4_UP_VEL_F) : (vdz * c_spd)) + avz;
                } else {
                    float h_spd = is_prone ? PRONE_THROW_SPEED_F : THROW_SPEED_F;
                    dvx = (eff_under ? (vdx * UNDER_THROW_SPEED_F) : (vdx * h_spd)) + avx;
                    dvy = (eff_under ? (vdy * UNDER_THROW_SPEED_F) : (vdy * h_spd)) + avy;
                    dvz = (eff_under ? (vdz * UNDER_THROW_SPEED_F + UNDER_UP_VEL_F) : (vdz * h_spd)) + avz;
                }

                float tvx = act_throw_vel[ba * 3 + 0];
                float tvy = act_throw_vel[ba * 3 + 1];
                float tvz = act_throw_vel[ba * 3 + 2];
                bool use_tv = (tvx * tvx + tvy * tvy + tvz * tvz) > 1e-6f;
                float rvx = use_tv ? tvx : dvx;
                float rvy = use_tv ? tvy : dvy;
                float rvz = use_tv ? tvz : dvz;

                if (is_rkt) {
                    rotate_wobble(rvx, rvy, rvz, d_yaw_spawn[ba], d_pitch_spawn[ba], disp_deg);
                }
                if (drop_zvel) {
                    rvx = 0.0f; rvy = 0.0f; rvz = 0.0f;
                }

                float apx = ag_pos[ba * 3 + 0], apy = ag_pos[ba * 3 + 1], apz = ag_pos[ba * 3 + 2];
                float eye_h = agent_eye_height(stance, ag_eye_h[ba]);
                float shot_y = ag_lean[ba * 3 + 0], shot_z = ag_lean[ba * 3 + 1];
                float spx = drop_death ? apx : (apx - sinf(yr) * shot_y);
                float spy = drop_death ? apy : (apy + cosf(yr) * shot_y);
                float spz = apz + (drop_death ? 16.0f : (eye_h + shot_z));
                bool sp_imp = ((sp_kind == ORD_INCENDIARY) && incid_imp) ||
                              (et_frag_impact && (sp_kind == ORD_FRAG));

                int32_t ok = base_o + slot_k;
                s_ord_act[slot_k] = 1u;
                out_ord_pos[ok * 3 + 0] = spx;
                out_ord_pos[ok * 3 + 1] = spy;
                out_ord_pos[ok * 3 + 2] = spz;
                out_ord_vel[ok * 3 + 0] = rvx;
                out_ord_vel[ok * 3 + 1] = rvy;
                out_ord_vel[ok * 3 + 2] = rvz;
                out_ord_kind[ok] = static_cast<int8_t>(sp_kind);
                out_ord_fuse[ok] = static_cast<int16_t>(sp_fuse);
                out_ord_owner[ok] = static_cast<int16_t>(a);
                out_ord_imp_det[ok] = sp_imp ? 1u : 0u;
                s_just_sp[slot_k] = 1u;
                s_force_det[slot_k] = det_hand ? 1u : 0u;
            }
            s_ag_threw[a] = got_slot ? 1u : 0u;
        }
        s_flags[2] = lane_ord ? 1 : 0;
        s_flags[3] = lane_threw ? 1 : 0;
    }
    __syncthreads();

    const bool lane_has_ord = (s_flags[2] != 0);
    const bool lane_has_throw = (s_flags[3] != 0);

    // Fuse countdown, prior ticks, stick mask, and flight rocket wobble.
    if (has_ord_init || has_throw_or_cook) {
        for (int32_t k = tid; k < k_ord; k += bdim) {
            int32_t ok = base_o + k;
            bool oa = (s_ord_act[k] != 0u);
            int32_t kd = static_cast<int32_t>(out_ord_kind[ok]);
            int32_t fs = static_cast<int32_t>(out_ord_fuse[ok]);
            bool im = (out_ord_imp_det[ok] != 0u);
            bool js = (s_just_sp[k] != 0u);

            bool is_c4 = (kd == ORD_C4);
            bool is_rkt = (kd == ORD_ROCKET);
            bool is_mol = et_incid_impact && (kd == ORD_INCENDIARY) && im;
            bool is_imp_frag = (kd == ORD_FRAG) && im;
            bool is_gl = (kd == ORD_GL_40MM) || (kd == ORD_GL_40MM_SMOKE);

            int32_t f_ticked = (oa && !(is_c4 || is_mol)) ? ((fs - 1 > 0) ? (fs - 1) : 0) : fs;
            int32_t init_f = static_cast<int32_t>(et_fuse[clamp_i32(kd, 0, fuse_max)]);
            int32_t p_ticks = (init_f - fs > 0) ? (init_f - fs) : 0;

            s_fuse_ticked[k] = static_cast<int16_t>(f_ticked);
            s_prior_ticks[k] = static_cast<int16_t>(p_ticks);
            s_stick[k] = (is_c4 || is_rkt || is_gl || is_mol || is_imp_frag) ? 1u : 0u;

            if (oa && is_rkt && !js && p_ticks > 0 && (p_ticks % wobble_period) == 0) {
                float vx = out_ord_vel[ok * 3 + 0];
                float vy = out_ord_vel[ok * 3 + 1];
                float vz = out_ord_vel[ok * 3 + 2];
                rotate_wobble(vx, vy, vz, d_yaw_flight[ok], d_pitch_flight[ok], disp_deg);
                out_ord_vel[ok * 3 + 0] = vx;
                out_ord_vel[ok * 3 + 1] = vy;
                out_ord_vel[ok * 3 + 2] = vz;
            }
        }
    }
    __syncthreads();

    // =========================================================================
    // STAGE 2: Fused multi-substep ballistics, glass, body AABB, BVH/grid bounce
    // =========================================================================
    const int32_t att_team = static_cast<int32_t>(et_scalars[ET_ATT_TEAM]);
    if (lane_has_ord) {
        const float gravity = et_scalars[ET_GRAVITY];
        const float restit = et_scalars[ET_RESTITUTION];
        const float friction = et_scalars[ET_FRICTION];
        const float floor_z = et_scalars[ET_FLOOR_Z];
        const float sub_dt = dt / static_cast<float>(substeps);

        for (int32_t k = tid; k < k_ord; k += bdim) {
            int32_t ok = base_o + k;
            float pt_f = static_cast<float>(s_prior_ticks[k]);
            s_any_imp[k] = 0u;
            s_imp_ticks[k] = pt_f + 1.0f;
            s_imp_dist[k] = 0.0f;
            s_any_body[k] = 0u;
            s_body_ag[k] = 0;
            s_body_spd[k] = 0.0f;
            if (s_ord_act[k] != 0u && s_prior_ticks[k] > 0) {
                float vx = out_ord_vel[ok * 3 + 0], vy = out_ord_vel[ok * 3 + 1], vz = out_ord_vel[ok * 3 + 2];
                int32_t kd = static_cast<int32_t>(out_ord_kind[ok]);
                bool is_gl = (kd == ORD_GL_40MM) || (kd == ORD_GL_40MM_SMOKE);
                float prior_t = pt_f * dt;
                float start_spd = sqrtf(vx * vx + vy * vy + vz * vz);
                s_dist_tr[k] = (is_gl ? (start_spd + 0.5f * GL_DRAG_F * prior_t) : start_spd) * prior_t;
            } else {
                s_dist_tr[k] = 0.0f;
            }
        }
        __syncthreads();

        for (int32_t sub = 0; sub < substeps; ++sub) {
            for (int32_t k = tid; k < k_ord; k += bdim) {
                if (s_ord_act[k] == 0u) continue;
                int32_t ok = base_o + k;
                int32_t kd = static_cast<int32_t>(out_ord_kind[ok]);
                bool is_rkt = (kd == ORD_ROCKET);
                bool is_gl = (kd == ORD_GL_40MM) || (kd == ORD_GL_40MM_SMOKE);
                bool ord_imp = (out_ord_imp_det[ok] != 0u);
                bool is_mol = et_incid_impact && (kd == ORD_INCENDIARY) && ord_imp;
                bool stick_mask = (s_stick[k] != 0u);
                bool stop_imp = stick_mask || is_gl;
                if (s_any_imp[k] != 0u && stop_imp) continue;

                float px = out_ord_pos[ok * 3 + 0], py = out_ord_pos[ok * 3 + 1], pz = out_ord_pos[ok * 3 + 2];
                float vx = out_ord_vel[ok * 3 + 0], vy = out_ord_vel[ok * 3 + 1], vz = out_ord_vel[ok * 3 + 2];
                int32_t owner = static_cast<int32_t>(out_ord_owner[ok]);
                bool js = (s_just_sp[k] != 0u);
                bool is_hand = (kd == ORD_FRAG) || (kd == ORD_SMOKE) || (kd == ORD_FLASH) ||
                               (kd == ORD_INCENDIARY) || (kd == ORD_C4);
                bool body_coll = is_rkt || is_gl || is_hand;
                bool valid_ow = (owner >= 0) && (owner < num_agents);
                int32_t ow_team = valid_ow ? static_cast<int32_t>(ag_team[base_a + owner]) : TEAM_NONE_V;
                float rkt_max = (is_rkt && valid_ow && (ow_team != att_team)) ? RPG_MAX_SPEED_F : RKT_MAX_SPEED_F;

                // Velocity integration.
                float svx = vx, svy = vy, svz = vz;
                if (is_rkt) {
                    float r_spd = sqrtf(vx * vx + vy * vy + vz * vz);
                    if (r_spd > 1e-6f) {
                        float r_scale = fminf(r_spd + RKT_ACCEL_F * sub_dt, rkt_max) / r_spd;
                        svx *= r_scale; svy *= r_scale; svz *= r_scale;
                    }
                } else {
                    float grav_s = is_gl ? GL_GRAVITY_F : gravity;
                    svz -= grav_s * sub_dt;
                }
                if (is_gl) {
                    float gl_spd = sqrtf(svx * svx + svy * svy + svz * svz);
                    float gl_scale = (gl_spd > 1e-6f) ? (fmaxf(gl_spd - GL_DRAG_F * sub_dt, 0.0f) / gl_spd) : 0.0f;
                    svx *= gl_scale; svy *= gl_scale; svz *= gl_scale;
                }

                float nx = px + svx * sub_dt;
                float ny = py + svy * sub_dt;
                float nz = pz + svz * sub_dt;

                // Breakable window check (against windows not yet broken in prior substeps).
                bool mol_glass_hit = false;
                if (has_breakables && k_brk > 0) {
                    float sx = nx - px, sy = ny - py, sz = nz - pz;
                    bool px_par = fabsf(sx) <= 1e-6f;
                    bool py_par = fabsf(sy) <= 1e-6f;
                    bool pz_par = fabsf(sz) <= 1e-6f;
                    float sx_s = px_par ? 1.0f : sx;
                    float sy_s = py_par ? 1.0f : sy;
                    float sz_s = pz_par ? 1.0f : sz;

                    bool hit_win = false;
                    float min_t = 2.0f;
                    for (int32_t j = 0; j < k_brk; ++j) {
                        if ((brk_flags[base_brk + j] & 2u) == 0u) continue;
                        if (s_win_broken[j] != 0u) continue;
                        int32_t row = breakables_batched ? (base_brk + j) : j;
                        const float* bb = brk_bounds + row * 6;
                        float bx0 = bb[0], by0 = bb[1], bz0 = bb[2];
                        float bx1 = bb[3], by1 = bb[4], bz1 = bb[5];

                        float t_ent = 0.0f, t_ext = 1.0f;
                        if (px_par) {
                            if (px < bx0 || px > bx1) continue;
                        } else {
                            float t0 = (bx0 - px) / sx_s, t1 = (bx1 - px) / sx_s;
                            t_ent = fmaxf(t_ent, fminf(t0, t1));
                            t_ext = fminf(t_ext, fmaxf(t0, t1));
                        }
                        if (py_par) {
                            if (py < by0 || py > by1) continue;
                        } else {
                            float t0 = (by0 - py) / sy_s, t1 = (by1 - py) / sy_s;
                            t_ent = fmaxf(t_ent, fminf(t0, t1));
                            t_ext = fminf(t_ext, fmaxf(t0, t1));
                        }
                        if (pz_par) {
                            if (pz < bz0 || pz > bz1) continue;
                        } else {
                            float t0 = (bz0 - pz) / sz_s, t1 = (bz1 - pz) / sz_s;
                            t_ent = fmaxf(t_ent, fminf(t0, t1));
                            t_ext = fminf(t_ext, fmaxf(t0, t1));
                        }
                        if (t_ent <= t_ext) {
                            hit_win = true;
                            s_win_broken_sub[j] = 1u;
                            if (t_ent < min_t) min_t = t_ent;
                        }
                    }
                    if (hit_win) {
                        float t_win = clampf(min_t, 0.0f, 1.0f);
                        if (is_mol) {
                            mol_glass_hit = true;
                            nx = px + sx * t_win;
                            ny = py + sy * t_win;
                            nz = pz + sz * t_win;
                            svx = 0.0f; svy = 0.0f; svz = 0.0f;
                        } else if (!is_rkt) {
                            float frac_slow = t_win + (1.0f - t_win) * GLASS_SPEED_SCALE_F;
                            nx = px + sx * frac_slow;
                            ny = py + sy * frac_slow;
                            nz = pz + sz * frac_slow;
                            svx *= GLASS_SPEED_SCALE_F;
                            svy *= GLASS_SPEED_SCALE_F;
                            svz *= GLASS_SPEED_SCALE_F;
                        }
                    }
                }

                // Agent body AABB collision.
                bool body_hit = false;
                int32_t hit_ag = 0;
                float hit_spd = 0.0f;
                if (!mol_glass_hit && body_coll) {
                    float sx = nx - px, sy = ny - py, sz = nz - pz;
                    bool px_par = fabsf(sx) < 1e-6f;
                    bool py_par = fabsf(sy) < 1e-6f;
                    bool pz_par = fabsf(sz) < 1e-6f;
                    float sx_s = px_par ? 1.0f : sx;
                    float sy_s = py_par ? 1.0f : sy;
                    float sz_s = pz_par ? 1.0f : sz;
                    const float HUGE_F = 1e30f;

                    float best_t = 2.0f;
                    int32_t best_a = 0;
                    int32_t best_ax = 0;
                    for (int32_t a = 0; a < num_agents; ++a) {
                        if (js && (owner == a)) continue;
                        int32_t ba = base_a + a;
                        uint8_t afl = ag_flags[ba];
                        if ((afl & (AF_ACTIVE | AF_ALIVE)) != (AF_ACTIVE | AF_ALIVE)) continue;

                        float ax = ag_pos[ba * 3 + 0], ay = ag_pos[ba * 3 + 1], az = ag_pos[ba * 3 + 2];
                        int32_t ast = static_cast<int32_t>(ag_stance[ba]);
                        float ah = (ast == STANCE_PRONE_V) ? STANCE_H2_F
                                 : ((ast == STANCE_CROUCH_V) ? STANCE_H1_F : STANCE_H0_F);

                        float lo_x, hi_x, lo_y, hi_y, lo_z, hi_z;
                        if (px_par) {
                            if (px < ax - HULL_HW_F || px > ax + HULL_HW_F) continue;
                            lo_x = -HUGE_F; hi_x = HUGE_F;
                        } else {
                            float t0 = (ax - HULL_HW_F - px) / sx_s;
                            float t1 = (ax + HULL_HW_F - px) / sx_s;
                            lo_x = fminf(t0, t1); hi_x = fmaxf(t0, t1);
                        }
                        if (py_par) {
                            if (py < ay - HULL_HW_F || py > ay + HULL_HW_F) continue;
                            lo_y = -HUGE_F; hi_y = HUGE_F;
                        } else {
                            float t0 = (ay - HULL_HW_F - py) / sy_s;
                            float t1 = (ay + HULL_HW_F - py) / sy_s;
                            lo_y = fminf(t0, t1); hi_y = fmaxf(t0, t1);
                        }
                        if (pz_par) {
                            if (pz < az || pz > az + ah) continue;
                            lo_z = -HUGE_F; hi_z = HUGE_F;
                        } else {
                            float t0 = (az - pz) / sz_s;
                            float t1 = (az + ah - pz) / sz_s;
                            lo_z = fminf(t0, t1); hi_z = fmaxf(t0, t1);
                        }

                        float t_ent = fmaxf(fmaxf(lo_x, lo_y), lo_z);
                        float t_ext = fminf(fminf(hi_x, hi_y), hi_z);
                        if (t_ent <= t_ext && t_ent >= 0.0f && t_ent <= 1.0f) {
                            float t_cand = fmaxf(t_ent, 0.0f);
                            if (t_cand < best_t) {
                                best_t = t_cand;
                                best_a = a;
                                best_ax = (lo_x >= lo_y && lo_x >= lo_z) ? 0 : ((lo_y >= lo_z) ? 1 : 2);
                            }
                        }
                    }

                    if (best_t <= 1.0f) {
                        body_hit = true;
                        hit_ag = best_a;
                        hit_spd = sqrtf(svx * svx + svy * svy + svz * svz);
                        nx = px + sx * best_t;
                        ny = py + sy * best_t;
                        nz = pz + sz * best_t;

                        float bnx = (best_ax == 0) ? (sx >= 0.0f ? -1.0f : 1.0f) : 0.0f;
                        float bny = (best_ax == 1) ? (sy >= 0.0f ? -1.0f : 1.0f) : 0.0f;
                        float bnz = (best_ax == 2) ? (sz >= 0.0f ? -1.0f : 1.0f) : 0.0f;
                        if (svx * bnx + svy * bny + svz * bnz > 0.0f) {
                            bnx = -bnx; bny = -bny; bnz = -bnz;
                        }
                        if (stop_imp) {
                            svx = 0.0f; svy = 0.0f; svz = 0.0f;
                        } else {
                            int32_t hit_tm = static_cast<int32_t>(ag_team[base_a + hit_ag]);
                            bool is_tm_hit = valid_ow && (ow_team == hit_tm) && (hit_tm != TEAM_NONE_V);
                            float reb_s = is_tm_hit ? REBOUND_TM_F : REBOUND_EN_F;
                            float v_dot_bn = svx * bnx + svy * bny + svz * bnz;
                            svx = (svx - 2.0f * v_dot_bn * bnx) * reb_s;
                            svy = (svy - 2.0f * v_dot_bn * bny) * reb_s;
                            svz = (svz - 2.0f * v_dot_bn * bnz) * reb_s;
                            nx += bnx * BVH_SURF_OFF_F;
                            ny += bny * BVH_SURF_OFF_F;
                            nz += bnz * BVH_SURF_OFF_F;
                        }
                    }
                }

                // Environment collision (BVH or fallback grid/floor + optional wall_bounds).
                float pox = nx, poy = ny, poz = nz;
                float vox = svx, voy = svy, voz = svz;
                bool env_hit = false;
                if (!mol_glass_hit && !body_hit) {
                    if (has_bvh) {
                        float segx = nx - px, segy = ny - py, segz = nz - pz;
                        float seg_len = sqrtf(segx * segx + segy * segy + segz * segz);
                        if (seg_len > 1e-6f) {
                            float inv_sl = 1.0f / seg_len;
                            float sdx = segx * inv_sl, sdy = segy * inv_sl, sdz = segz * inv_sl;
                            float h_dist, hnx, hny, hnz;
                            bool hit_b = bvh_first_hit(
                                bvh_bmin, bvh_bmax, bvh_miss_next, bvh_leaf_idx,
                                bvh_leaf_v0, bvh_leaf_e1, bvh_leaf_e2, bvh_origin, num_bvh_nodes,
                                px, py, pz, sdx, sdy, sdz, seg_len,
                                h_dist, hnx, hny, hnz
                            );
                            if (hit_b && h_dist <= seg_len) {
                                env_hit = true;
                                if (svx * hnx + svy * hny + svz * hnz > 0.0f) {
                                    hnx = -hnx; hny = -hny; hnz = -hnz;
                                }
                                float bk_d = fmaxf(h_dist - BVH_RAY_BACKOFF_F, 0.0f);
                                pox = px + sdx * bk_d + hnx * BVH_SURF_OFF_F;
                                poy = py + sdy * bk_d + hny * BVH_SURF_OFF_F;
                                poz = pz + sdz * bk_d + hnz * BVH_SURF_OFF_F;
                                if (stop_imp) {
                                    vox = 0.0f; voy = 0.0f; voz = 0.0f;
                                } else {
                                    float v_dot_n = svx * hnx + svy * hny + svz * hnz;
                                    float vnx = v_dot_n * hnx, vny = v_dot_n * hny, vnz = v_dot_n * hnz;
                                    float vtx = svx - vnx, vty = svy - vny, vtz = svz - vnz;
                                    if (hnz > 0.5f) {
                                        float vn_spd = fabsf(v_dot_n) * restit;
                                        bool settle = (vn_spd < SETTLE_SPEED_F);
                                        vox = vtx * friction + (settle ? 0.0f : (hnx * vn_spd));
                                        voy = vty * friction + (settle ? 0.0f : (hny * vn_spd));
                                        voz = vtz * friction + (settle ? 0.0f : (hnz * vn_spd));
                                    } else {
                                        vox = vtx - vnx * restit;
                                        voy = vty - vny * restit;
                                        voz = vtz - vnz * restit;
                                    }
                                }
                            }
                        }
                    } else {
                        if (grid_mode != 0) {
                            bool ok_full = grid_walkable(
                                grid_2d, pox, poy, b, grid_mode, grid_batched, grid_layers, grid_w, grid_h
                            );
                            if (!ok_full) {
                                env_hit = true;
                                bool ok_x = grid_walkable(
                                    grid_2d, pox, py, b, grid_mode, grid_batched, grid_layers, grid_w, grid_h
                                );
                                bool ok_y = grid_walkable(
                                    grid_2d, px, poy, b, grid_mode, grid_batched, grid_layers, grid_w, grid_h
                                );
                                bool hit_gx = (!ok_x) || (ok_x && ok_y);
                                bool hit_gy = (!ok_y) || (ok_x && ok_y);
                                if (hit_gx) pox = px;
                                if (hit_gy) poy = py;
                                if (stick_mask) {
                                    vox = 0.0f; voy = 0.0f; voz = 0.0f;
                                } else {
                                    if (hit_gx) vox = -vox * restit;
                                    if (hit_gy) voy = -voy * restit;
                                }
                            }
                        }
                        float loc_flr = sample_floor_z(
                            grid_2d, pox, poy, pz, floor_z, b, grid_mode, grid_batched, grid_layers, grid_w, grid_h
                        );
                        if (poz < loc_flr) {
                            env_hit = true;
                            float z_clp = stick_mask ? loc_flr : fmaxf(loc_flr + (loc_flr - poz) * restit, loc_flr);
                            poz = z_clp;
                            if (stick_mask) {
                                vox = 0.0f; voy = 0.0f; voz = 0.0f;
                            } else {
                                float vzb = fabsf(voz) * restit;
                                vox *= friction;
                                voy *= friction;
                                voz = (vzb < SETTLE_SPEED_F) ? 0.0f : vzb;
                            }
                        }
                    }

                    if (has_wall_bounds) {
                        float x_min = wall_bounds[0], x_max = wall_bounds[1];
                        float y_min = wall_bounds[2], y_max = wall_bounds[3];
                        bool hx_lo = (pox < x_min), hx_hi = (pox > x_max);
                        bool hy_lo = (poy < y_min), hy_hi = (poy > y_max);
                        bool hx = hx_lo || hx_hi, hy = hy_lo || hy_hi;
                        if (hx || hy) {
                            env_hit = true;
                            if (hx_lo) pox = x_min; else if (hx_hi) pox = x_max;
                            if (hy_lo) poy = y_min; else if (hy_hi) poy = y_max;
                            if (stick_mask) {
                                vox = 0.0f; voy = 0.0f; voz = 0.0f;
                            } else {
                                if (hx) vox = -vox * restit;
                                if (hy) voy = -voy * restit;
                            }
                        }
                    }
                }

                float ddx = pox - px, ddy = poy - py, ddz = poz - pz;
                float new_dtr = s_dist_tr[k] + sqrtf(ddx * ddx + ddy * ddy + ddz * ddz);
                s_dist_tr[k] = new_dtr;
                bool new_imp = mol_glass_hit || body_hit || env_hit;
                if (s_any_imp[k] == 0u && new_imp) {
                    float frac = static_cast<float>(sub + 1) / static_cast<float>(substeps);
                    s_imp_ticks[k] = static_cast<float>(s_prior_ticks[k]) + frac;
                    s_imp_dist[k] = new_dtr;
                }
                if (s_any_body[k] == 0u && body_hit) {
                    s_body_ag[k] = hit_ag;
                    s_body_spd[k] = hit_spd;
                }
                if (new_imp) s_any_imp[k] = 1u;
                if (body_hit) s_any_body[k] = 1u;
                out_ord_pos[ok * 3 + 0] = pox;
                out_ord_pos[ok * 3 + 1] = poy;
                out_ord_pos[ok * 3 + 2] = poz;
                out_ord_vel[ok * 3 + 0] = vox;
                out_ord_vel[ok * 3 + 1] = voy;
                out_ord_vel[ok * 3 + 2] = voz;
            }
            if (has_breakables && k_brk > 0) {
                __syncthreads();
                for (int32_t j = tid; j < k_brk; j += bdim) {
                    if (s_win_broken_sub[j] != 0u) s_win_broken[j] = 1u;
                }
                __syncthreads();
            }
        }

        for (int32_t k = tid; k < k_ord; k += bdim) {
            if (s_ord_act[k] != 0u && s_any_imp[k] == 0u) {
                s_imp_dist[k] = s_dist_tr[k];
            }
        }
    }
    __syncthreads();

    // =========================================================================
    // STAGE 3: Detonation masks, cache damage, smoke/fire clouds, breakables
    // =========================================================================
    const bool has_smk_or_fir = (s_flags[7] != 0);
    if (!lane_has_ord && !has_smk_or_fir) {
        for (int32_t k = tid; k < k_ord; k += bdim) {
            int32_t ok = base_o + k;
            out_ord_active[ok] = 0u;
            out_ord_fuse[ok] = s_fuse_ticked[k];
            out_ord_imp_det[ok] = 0u;
            s_det[k] = 0u;
            s_direct[k] = 0u;
        }
        for (int32_t c = tid; c < k_smk; c += bdim) {
            int32_t sc = base_s + c;
            out_smk_active[sc] = 0u;
            out_smk_pos[sc * 3 + 0] = smk_pos[sc * 3 + 0];
            out_smk_pos[sc * 3 + 1] = smk_pos[sc * 3 + 1];
            out_smk_pos[sc * 3 + 2] = smk_pos[sc * 3 + 2];
            out_smk_ttl[sc] = 0;
        }
        for (int32_t c = tid; c < k_fir; c += bdim) {
            int32_t fc = base_f + c;
            out_fir_active[fc] = 0u;
            out_fir_pos[fc * 3 + 0] = fir_pos[fc * 3 + 0];
            out_fir_pos[fc * 3 + 1] = fir_pos[fc * 3 + 1];
            out_fir_pos[fc * 3 + 2] = fir_pos[fc * 3 + 2];
            out_fir_ttl[fc] = 0;
        }
        if (tid == 0) out_cache_dmg[b] = 0.0f;
        if (has_breakables) {
            for (int32_t j = tid; j < k_brk; j += bdim) out_brk_dmg[base_brk + j] = 0.0f;
        }
    } else {
        if (tid == 0) {
            float cpx = 0.0f, cpy = 0.0f, cpz = 0.0f;
            if (has_cache_pos) {
                int32_t coff = cache_batched ? (b * 3) : 0;
                cpx = cache_pos[coff + 0];
                cpy = cache_pos[coff + 1];
                cpz = cache_pos[coff + 2];
            }
            const float gl_arm = et_scalars[ET_GL_ARMING_VAL];
            const float gl_smk_arm = et_scalars[ET_GL_SMOKE_ARM_TICKS];
            const float cache_mult = et_scalars[ET_CACHE_MULT];

            float c_dmg = 0.0f;
            bool lane_det = false;
            bool lane_direct = false;
            bool det_smk = false;
            bool det_fir = false;

            for (int32_t k = 0; k < k_ord; ++k) {
                int32_t ok = base_o + k;
                bool oa = (s_ord_act[k] != 0u);
                int32_t kd = static_cast<int32_t>(out_ord_kind[ok]);
                int32_t ft = static_cast<int32_t>(s_fuse_ticked[k]);
                int32_t ow = static_cast<int32_t>(out_ord_owner[ok]);
                bool im = (out_ord_imp_det[ok] != 0u);
                bool fd = oa && (s_force_det[k] != 0u);
                bool ai = oa && (s_any_imp[k] != 0u);
                float itk = oa ? s_imp_ticks[k] : 0.0f;
                float idst = oa ? s_imp_dist[k] : 0.0f;

                bool is_c4 = (kd == ORD_C4);
                bool is_rkt = (kd == ORD_ROCKET);
                bool is_mol = et_incid_impact && (kd == ORD_INCENDIARY) && im;
                bool is_imp_frag = (kd == ORD_FRAG) && im;
                bool is_gl_he = (kd == ORD_GL_40MM);
                bool is_gl_smk = (kd == ORD_GL_40MM_SMOKE);
                bool he_arm = use_gl_arming_ticks ? (itk >= (gl_arm - 1e-4f)) : (idst >= (gl_arm - 1e-3f));
                bool smk_arm = (itk >= (gl_smk_arm - 1e-4f));
                bool valid_ow = (ow >= 0) && (ow < num_agents);
                bool trig_c4 = (oa && is_c4 && valid_ow) ? (ag_can_trig_c4[base_a + ow] != 0u) : false;

                bool air_exp = ai || (ft <= 0);
                bool det =
                    (oa && !(is_c4 || is_mol) && !is_rkt && !is_gl_he && !is_gl_smk && (ft <= 0)) ||
                    (oa && is_mol && ai) ||
                    (oa && is_imp_frag && ai) ||
                    (oa && is_rkt && air_exp) ||
                    (oa && is_gl_he && he_arm && air_exp) ||
                    (oa && is_gl_smk && smk_arm && air_exp) ||
                    (oa && is_c4 && valid_ow && trig_c4) ||
                    (oa && fd);
                bool gl_dud = (oa && is_gl_he && !he_arm && air_exp) || (oa && is_gl_smk && !smk_arm && air_exp);
                bool deact = det || gl_dud;
                bool gl_un = gl_dud && ai;
                bool is_hand_non_c4 =
                    (kd == ORD_FRAG) || (kd == ORD_SMOKE) || (kd == ORD_FLASH) || (kd == ORD_INCENDIARY);
                bool direct_k = gl_un || (is_hand_non_c4 && lane_has_ord && (s_any_body[k] != 0u));

                out_ord_active[ok] = (oa && !deact) ? 1u : 0u;
                out_ord_fuse[ok] = deact ? 0 : static_cast<int16_t>(ft);
                out_ord_imp_det[ok] = (im && !deact) ? 1u : 0u;
                s_det[k] = det ? 1u : 0u;
                s_direct[k] = direct_k ? 1u : 0u;

                if (has_cache_pos && det && valid_ow &&
                    (kd == ORD_FRAG || kd == ORD_INCENDIARY || is_c4 || is_rkt || is_gl_he)) {
                    if (static_cast<int32_t>(ag_team[base_a + ow]) == att_team) {
                        float dx = out_ord_pos[ok * 3 + 0] - cpx;
                        float dy = out_ord_pos[ok * 3 + 1] - cpy;
                        float dz = out_ord_pos[ok * 3 + 2] - cpz;
                        float cd = sqrtf(dx * dx + dy * dy + dz * dz);
                        float rad = et_radius[clamp_i32(kd, 0, rad_max)];
                        if (cd <= rad) {
                            float dmg = et_damage[clamp_i32(kd, 0, dmg_max)];
                            float fall = clampf(1.0f - cd / fmaxf(rad, 1e-6f), 0.0f, 1.0f);
                            c_dmg += dmg * fall * cache_mult;
                        }
                    }
                }

                if (det) {
                    lane_det = true;
                    if (kd == ORD_SMOKE || is_gl_smk) det_smk = true;
                    if (kd == ORD_INCENDIARY) det_fir = true;
                }
                if (direct_k) lane_direct = true;
            }
            out_cache_dmg[b] = c_dmg;

            // Smoke clouds decay + spawn.
            int16_t smk_new_ttl = static_cast<int16_t>(et_scalars[ET_SMOKE_TTL]);
            for (int32_t c = 0; c < k_smk; ++c) {
                int32_t sc = base_s + c;
                bool ca = (smk_active[sc] != 0u);
                int32_t dec_t = static_cast<int32_t>(smk_ttl[sc]) - 1;
                int32_t nt = (ca && dec_t > 0) ? dec_t : 0;
                out_smk_active[sc] = (ca && nt > 0) ? 1u : 0u;
                out_smk_pos[sc * 3 + 0] = smk_pos[sc * 3 + 0];
                out_smk_pos[sc * 3 + 1] = smk_pos[sc * 3 + 1];
                out_smk_pos[sc * 3 + 2] = smk_pos[sc * 3 + 2];
                out_smk_ttl[sc] = static_cast<int16_t>(nt);
            }
            if (det_smk) {
                int32_t next_c = 0;
                for (int32_t k = 0; k < k_ord; ++k) {
                    if (s_det[k] == 0u) continue;
                    int32_t ok = base_o + k;
                    int32_t kd = static_cast<int32_t>(out_ord_kind[ok]);
                    if (kd != ORD_SMOKE && kd != ORD_GL_40MM_SMOKE) continue;
                    for (int32_t c = next_c; c < k_smk; ++c) {
                        int32_t sc = base_s + c;
                        if (out_smk_active[sc] == 0u) {
                            out_smk_active[sc] = 1u;
                            out_smk_pos[sc * 3 + 0] = out_ord_pos[ok * 3 + 0];
                            out_smk_pos[sc * 3 + 1] = out_ord_pos[ok * 3 + 1];
                            out_smk_pos[sc * 3 + 2] = out_ord_pos[ok * 3 + 2];
                            out_smk_ttl[sc] = smk_new_ttl;
                            next_c = c + 1;
                            break;
                        }
                    }
                }
            }

            // Fire clouds decay + spawn.
            int16_t fir_new_ttl = static_cast<int16_t>(et_scalars[ET_FIRE_TTL]);
            bool any_fire_after = false;
            for (int32_t c = 0; c < k_fir; ++c) {
                int32_t fc = base_f + c;
                bool ca = (fir_active[fc] != 0u);
                int32_t dec_t = static_cast<int32_t>(fir_ttl[fc]) - 1;
                int32_t nt = (ca && dec_t > 0) ? dec_t : 0;
                bool still = ca && (nt > 0);
                out_fir_active[fc] = still ? 1u : 0u;
                out_fir_pos[fc * 3 + 0] = fir_pos[fc * 3 + 0];
                out_fir_pos[fc * 3 + 1] = fir_pos[fc * 3 + 1];
                out_fir_pos[fc * 3 + 2] = fir_pos[fc * 3 + 2];
                out_fir_ttl[fc] = static_cast<int16_t>(nt);
                if (still) any_fire_after = true;
            }
            if (det_fir) {
                int32_t next_c = 0;
                for (int32_t k = 0; k < k_ord; ++k) {
                    if (s_det[k] == 0u) continue;
                    int32_t ok = base_o + k;
                    if (static_cast<int32_t>(out_ord_kind[ok]) != ORD_INCENDIARY) continue;
                    for (int32_t c = next_c; c < k_fir; ++c) {
                        int32_t fc = base_f + c;
                        if (out_fir_active[fc] == 0u) {
                            out_fir_active[fc] = 1u;
                            out_fir_pos[fc * 3 + 0] = out_ord_pos[ok * 3 + 0];
                            out_fir_pos[fc * 3 + 1] = out_ord_pos[ok * 3 + 1];
                            out_fir_pos[fc * 3 + 2] = out_ord_pos[ok * 3 + 2];
                            out_fir_ttl[fc] = fir_new_ttl;
                            any_fire_after = true;
                            next_c = c + 1;
                            break;
                        }
                    }
                }
            }

            s_flags[4] = lane_det ? 1 : 0;
            s_flags[5] = lane_direct ? 1 : 0;
            s_flags[6] = any_fire_after ? 1 : 0;
        }
        __syncthreads();

        // Breakable blast damage + glass shatter (parallel across breakables).
        if (has_breakables && k_brk > 0) {
            bool lane_det_now = (s_flags[4] != 0);
            for (int32_t j = tid; j < k_brk; j += bdim) {
                float bdmg = 0.0f;
                if (lane_det_now && ((brk_flags[base_brk + j] & 1u) != 0u)) {
                    int32_t row = breakables_batched ? (base_brk + j) : j;
                    const float* bb = brk_bounds + row * 6;
                    float bx0 = bb[0], by0 = bb[1], bz0 = bb[2];
                    float bx1 = bb[3], by1 = bb[4], bz1 = bb[5];
                    for (int32_t k = 0; k < k_ord; ++k) {
                        if (s_det[k] == 0u) continue;
                        int32_t ok = base_o + k;
                        int32_t kd = static_cast<int32_t>(out_ord_kind[ok]);
                        if (kd != ORD_FRAG && kd != ORD_INCENDIARY && kd != ORD_C4 &&
                            kd != ORD_ROCKET && kd != ORD_GL_40MM) {
                            continue;
                        }
                        float ox = out_ord_pos[ok * 3 + 0];
                        float oy = out_ord_pos[ok * 3 + 1];
                        float oz = out_ord_pos[ok * 3 + 2];
                        float dx = fmaxf(fmaxf(bx0 - ox, 0.0f), ox - bx1);
                        float dy = fmaxf(fmaxf(by0 - oy, 0.0f), oy - by1);
                        float dz = fmaxf(fmaxf(bz0 - oz, 0.0f), oz - bz1);
                        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
                        float rad = et_radius[clamp_i32(kd, 0, rad_max)];
                        if (dist <= rad) {
                            float dmg = et_damage[clamp_i32(kd, 0, dmg_max)];
                            float fall = clampf(1.0f - dist / fmaxf(rad, 1e-6f), 0.0f, 1.0f);
                            bdmg += dmg * fall;
                        }
                    }
                }
                if (s_win_broken[j] != 0u) {
                    bdmg += fmaxf(brk_hp[base_brk + j], default_window_hp);
                }
                out_brk_dmg[base_brk + j] = bdmg;
            }
        }
    }
    __syncthreads();

    // =========================================================================
    // STAGE 4: Per-agent blast, flash, unarmed direct hit, fire DoT, stocks, perc
    // =========================================================================
    const bool lane_any_det = (s_flags[4] != 0);
    const bool lane_any_direct = (s_flags[5] != 0);
    const bool lane_any_fire = (s_flags[6] != 0);
    const bool has_dmg_ev = lane_any_det || lane_any_direct;

    if (!has_dmg_ev && !lane_any_fire && !lane_has_throw) {
        for (int32_t a = tid; a < num_agents; a += bdim) {
            int32_t ba = base_a + a;
            uint8_t fl = ag_flags[ba];
            bool ag_act = (fl & AF_ACTIVE) != 0u;
            bool ag_alv = (fl & AF_ALIVE) != 0u;
            float hp = ag_health[ba];
            float new_hp = (ag_act && ag_alv) ? clampf(hp, 0.0f, FULL_HEALTH_F) : (ag_act ? hp : 0.0f);
            bool new_alv = ag_alv && (new_hp > 0.0f);
            float raw_dec = ag_throw_busy[ba] - dt;
            float new_busy = new_alv ? ((raw_dec <= 1e-4f) ? 0.0f : raw_dec) : 0.0f;

            int32_t blind = static_cast<int32_t>(perc_blind[ba]);
            int32_t deaf = static_cast<int32_t>(perc_deaf[ba]);
            if (decay_timers) {
                blind = (blind - 1 > 0) ? (blind - 1) : 0;
                deaf = (deaf - 1 > 0) ? (deaf - 1) : 0;
            }

            out_health[ba] = new_hp;
            out_alive[ba] = new_alv ? 1u : 0u;
            out_blast_dmg[ba] = 0.0f;
            out_frag_stock[ba] = ag_frag_stock[ba];
            out_ub_ammo[ba] = ag_ub_ammo[ba];
            out_throw_busy[ba] = new_busy;
            out_deployed_kind[ba] = 0;
            out_blind[ba] = static_cast<int16_t>(blind);
            out_deaf[ba] = static_cast<int16_t>(deaf);
            out_supp[ba] = perc_supp[ba];
            out_hold[ba] = perc_hold[ba];
            out_deaf_scale[ba] = perc_deaf_scale[ba];
            s_best_killer[a] = -1;
            for (int32_t ks = 0; ks < NUM_ORD_KINDS; ++ks) {
                out_ord_stock[ba * NUM_ORD_KINDS + ks] = ag_ord_stock[ba * NUM_ORD_KINDS + ks];
                if (has_pickups) {
                    out_pick_stock[ba * NUM_ORD_KINDS + ks] = ag_pick_stock[ba * NUM_ORD_KINDS + ks];
                }
            }
            out_dmg_dealt[ba] = 0.0f;
            out_team_dmg[ba] = 0.0f;
            out_kills[ba] = 0;
            out_team_kills[ba] = 0;
        }
        return;
    }

    const float ff_base = et_scalars[ET_FF_SCALE];
    const float ff_spawn = et_scalars[ET_SPAWN_FF_SCALE];
    const float flash_max_b = et_scalars[ET_FLASH_MAX_BLIND];
    const float fire_rad = et_scalars[ET_FIRE_RADIUS];
    const float fire_dps = et_scalars[ET_FIRE_DPS];

    for (int32_t a = tid; a < num_agents; a += bdim) {
        int32_t ba = base_a + a;
        uint8_t fl = ag_flags[ba];
        bool ag_act = (fl & AF_ACTIVE) != 0u;
        bool ag_alv = (fl & AF_ALIVE) != 0u;
        bool target_alive = ag_act && ag_alv;
        int32_t my_team = static_cast<int32_t>(ag_team[ba]);
        float px = ag_pos[ba * 3 + 0], py = ag_pos[ba * 3 + 1], pz = ag_pos[ba * 3 + 2];
        float yr = ag_yaw[ba] * DEG2RAD_F;
        float cos_y = cosf(yr), sin_y = sinf(yr);

        float ex = px, ey = py, ez = pz;
        if (has_bvh && target_alive && lane_any_det) {
            float eh = agent_eye_height(static_cast<int32_t>(ag_stance[ba]), ag_eye_h[ba]);
            float sy_off = ag_lean[ba * 3 + 0];
            ex = px - sin_y * sy_off;
            ey = py + cos_y * sy_off;
            ez = pz + eh + ag_lean[ba * 3 + 1];
        }

        bool my_in_spawn = false;
        if (has_spawn_zones && lane_any_det && my_team != TEAM_NONE_V) {
            int32_t sp_row = b * 2 + ((my_team == att_team) ? 0 : 1);
            const float* sz = spawn_zones + sp_row * 4;
            float sdx = px - sz[0], sdy = py - sz[1], sdz = pz - sz[2];
            my_in_spawn = (sqrtf(sdx * sdx + sdy * sdy + sdz * sdz) <= sz[3]);
        }

        if (has_dmg_ev) {
            for (int32_t o = 0; o < num_agents; ++o) {
                s_owner_dmg[a * num_agents + o] = 0.0f;
            }
        }

        float ord_dmg = 0.0f;
        int32_t blind_a = 0;
        int32_t fl_deaf_t = 0;
        float fl_deaf_s = 1.0f;
        bool any_b_deaf = false;
        bool blast_hit_any = false;
        bool fl_hit_any = false;
        float supp_a = 0.0f;

        if (target_alive && lane_any_det) {
            for (int32_t k = 0; k < k_ord; ++k) {
                if (s_det[k] == 0u) continue;
                int32_t ok = base_o + k;
                int32_t kd = static_cast<int32_t>(out_ord_kind[ok]);
                bool is_l = (kd == ORD_FRAG) || (kd == ORD_INCENDIARY) || (kd == ORD_C4) ||
                            (kd == ORD_ROCKET) || (kd == ORD_GL_40MM);
                bool is_fl = (kd == ORD_FLASH);
                if (!is_l && !is_fl) continue;

                float ox = out_ord_pos[ok * 3 + 0];
                float oy = out_ord_pos[ok * 3 + 1];
                float oz = out_ord_pos[ok * 3 + 2];
                float dist = sqrtf((px - ox) * (px - ox) + (py - oy) * (py - oy) + (pz - oz) * (pz - oz));
                float rad = et_radius[clamp_i32(kd, 0, rad_max)];
                if (dist > rad) continue;

                int32_t ow = static_cast<int32_t>(out_ord_owner[ok]);
                bool valid_ow = (ow >= 0) && (ow < num_agents);
                int32_t safe_ow = valid_ow ? ow : 0;
                bool is_self = valid_ow && (safe_ow == a);

                bool cover_ok = true;
                if (has_bvh) {
                    cover_ok = !bvh_segment_blocked(
                        bvh_bmin, bvh_bmax, bvh_miss_next, bvh_leaf_idx,
                        bvh_leaf_v0, bvh_leaf_e1, bvh_leaf_e2, bvh_origin, num_bvh_nodes,
                        ox, oy, oz, ex, ey, ez
                    );
                } else if (use_sight_cover) {
                    cover_ok = is_self || (sight_mat[(base_a + safe_ow) * num_agents + a] != 0u);
                }
                if (!cover_ok) continue;

                float falloff = clampf(1.0f - dist / fmaxf(rad, 1e-6f), 0.0f, 1.0f);
                if (is_l) {
                    blast_hit_any = true;
                    float dmg_b = et_damage[clamp_i32(kd, 0, dmg_max)];
                    int32_t ow_flat = base_a + safe_ow;
                    int32_t ow_tm = valid_ow ? static_cast<int32_t>(ag_team[ow_flat]) : TEAM_NONE_V;
                    bool is_tm = valid_ow && !is_self && (ow_tm == my_team) && (my_team != TEAM_NONE_V);
                    float ff_s = ff_base;
                    if (has_spawn_zones && is_tm) {
                        bool ow_in_sp = false;
                        if (ow_tm != TEAM_NONE_V) {
                            int32_t osp_row = b * 2 + ((ow_tm == att_team) ? 0 : 1);
                            const float* osz = spawn_zones + osp_row * 4;
                            float odx = ag_pos[ow_flat * 3 + 0] - osz[0];
                            float ody = ag_pos[ow_flat * 3 + 1] - osz[1];
                            float odz = ag_pos[ow_flat * 3 + 2] - osz[2];
                            ow_in_sp = (sqrtf(odx * odx + ody * ody + odz * odz) <= osz[3]);
                        }
                        ff_s = (my_in_spawn || ow_in_sp) ? ff_spawn : ff_base;
                    }
                    float slot_d = is_tm ? (dmg_b * falloff * ff_s) : (dmg_b * falloff);
                    ord_dmg += slot_d;
                    if (valid_ow && slot_d > 0.0f) {
                        s_owner_dmg[a * num_agents + safe_ow] += slot_d;
                    }
                    supp_a += BLAST_RISE_F * SUPP_RESIST_SCALE_F;
                    if (kd == ORD_FRAG || kd == ORD_C4 || kd == ORD_ROCKET || kd == ORD_GL_40MM) {
                        any_b_deaf = true;
                    }
                }
                if (is_fl) {
                    fl_hit_any = true;
                    float tx = ox - px, ty = oy - py;
                    float fdist = sqrtf(tx * tx + ty * ty);
                    int32_t side = 0;
                    if (fdist > 1e-6f) {
                        float cos_a = clampf((tx * cos_y + ty * sin_y) / fdist, -1.0f, 1.0f);
                        side = (cos_a <= COS_FACING_0_F ? 1 : 0) + (cos_a < COS_FACING_1_F ? 1 : 0);
                    }
                    float side_sec = (side == 0) ? SIDE_SEC_0_F : ((side == 1) ? SIDE_SEC_1_F : SIDE_SEC_2_F);
                    float side_sup = (side == 0) ? FLASH_SIDE_0_F : ((side == 1) ? FLASH_SIDE_1_F : FLASH_SIDE_2_F);
                    float d_scale = clampf(1.0f - dist / fmaxf(2.0f * rad, 1e-6f), 0.0f, 1.0f);
                    float dur_t = flash_max_b * d_scale * side_sec;
                    float stop_t = flash_max_b * (FLASH_HOLD_RATIO_F * falloff + 0.5f * d_scale) * side_sec;
                    blind_a += round_to_even_nonneg(fminf(dur_t, stop_t));

                    float d_sec = 0.0f, d_shr = 1.0f;
                    if (dist < FLASH_ROW2_DIST_F) { d_sec = FLASH_ROW2_SEC_F; d_shr = FLASH_ROW2_SHR_F; }
                    if (dist < FLASH_ROW1_DIST_F) { d_sec = FLASH_ROW1_SEC_F; d_shr = FLASH_ROW1_SHR_F; }
                    if (dist < FLASH_ROW0_DIST_F) { d_sec = FLASH_ROW0_SEC_F; d_shr = FLASH_ROW0_SHR_F; }
                    int32_t d_pair = round_to_even_nonneg(d_sec / dt);
                    if (d_pair > fl_deaf_t) fl_deaf_t = d_pair;
                    if (d_pair > 0 && d_shr < fl_deaf_s) fl_deaf_s = d_shr;
                    supp_a += FLASH_RISE_F * SUPP_RESIST_SCALE_F * falloff * side_sup;
                }
            }
        }

        // Unarmed 40mm / hand-grenade direct hits.
        float dir_dmg = 0.0f;
        if (target_alive && lane_any_direct) {
            for (int32_t k = 0; k < k_ord; ++k) {
                if (s_direct[k] == 0u || s_any_body[k] == 0u) continue;
                if (s_body_ag[k] != a) continue;
                int32_t ok = base_o + k;
                int32_t ow = static_cast<int32_t>(out_ord_owner[ok]);
                if (ow < 0 || ow >= num_agents || ow == a) continue;
                int32_t ow_tm = static_cast<int32_t>(ag_team[base_a + ow]);
                if (ow_tm == my_team || ow_tm == TEAM_NONE_V || my_team == TEAM_NONE_V) continue;

                float spd = s_body_spd[k];
                float sd;
                if (spd <= 1000.0f) {
                    sd = clampf(spd, 0.0f, 1000.0f) * (20.0f / 1000.0f);
                } else {
                    sd = 20.0f + clampf(spd - 1000.0f, 0.0f, 3000.0f) * (180.0f / 3000.0f);
                }
                dir_dmg += sd;
                s_owner_dmg[a * num_agents + ow] += sd;
            }
        }

        // Fire cloud DoT.
        float fir_dmg = 0.0f;
        if (target_alive && lane_any_fire) {
            for (int32_t f = 0; f < k_fir; ++f) {
                int32_t fc = base_f + f;
                if (out_fir_active[fc] == 0u) continue;
                float fx = out_fir_pos[fc * 3 + 0];
                float fy = out_fir_pos[fc * 3 + 1];
                float fz = out_fir_pos[fc * 3 + 2];
                float dist = sqrtf((px - fx) * (px - fx) + (py - fy) * (py - fy) + (pz - fz) * (pz - fz));
                if (dist <= fire_rad) {
                    float fall = clampf(1.0f - dist / fmaxf(fire_rad, 1e-6f), 0.0f, 1.0f);
                    fir_dmg += fire_dps * dt * fall;
                }
            }
        }

        float tot_dmg = ord_dmg + dir_dmg + fir_dmg;
        float hp = ag_health[ba];
        float new_hp = (ag_act && ag_alv) ? clampf(hp - tot_dmg, 0.0f, FULL_HEALTH_F) : (ag_act ? hp : 0.0f);
        bool new_alv = ag_alv && (new_hp > 0.0f);
        bool died = target_alive && (!new_alv);

        int32_t best_killer = -1;
        if (died && has_dmg_ev) {
            float best_d = 0.0f;
            for (int32_t o = 0; o < num_agents; ++o) {
                if (o == a) continue;
                float d_o = s_owner_dmg[a * num_agents + o];
                if (d_o > best_d) {
                    best_d = d_o;
                    best_killer = o;
                }
            }
        }

        out_health[ba] = new_hp;
        out_alive[ba] = new_alv ? 1u : 0u;
        out_blast_dmg[ba] = tot_dmg;
        s_best_killer[a] = static_cast<int16_t>(best_killer);

        // Stocks and throw_busy_timer.
        bool threw = (s_ag_threw[a] != 0u);
        int32_t dep_kd = threw ? static_cast<int32_t>(s_spawn_kind[a]) : 0;
        bool start_b = threw && (s_start_busy[a] != 0u);
        bool threw_frag = (dep_kd == ORD_FRAG);

        int32_t frag_st = static_cast<int32_t>(ag_frag_stock[ba]);
        int32_t new_frag = threw_frag ? ((frag_st - 1 > 0) ? (frag_st - 1) : 0) : frag_st;
        int32_t ub_ord = underbarrel_ordnance_kind(static_cast<int32_t>(ag_ub_kind[ba]));
        int32_t ub_a = static_cast<int32_t>(ag_ub_ammo[ba]);
        bool used_ub = threw && (ub_ord > 0) && (ub_ord == dep_kd) && (ub_a > 0);
        int32_t new_ub_a = used_ub ? ((ub_a - 1 > 0) ? (ub_a - 1) : 0) : ub_a;
        bool decr_non_ub = threw && (!used_ub);

        int32_t rem_for_dep = 0;
        for (int32_t ks = 0; ks < NUM_ORD_KINDS; ++ks) {
            bool dec_k = decr_non_ub && (dep_kd == ks);
            int32_t nos_k = static_cast<int32_t>(ag_ord_stock[ba * NUM_ORD_KINDS + ks]) - (dec_k ? 1 : 0);
            if (nos_k < 0) nos_k = 0;
            if (ks == ORD_FRAG && threw_frag && new_frag < nos_k) nos_k = new_frag;
            out_ord_stock[ba * NUM_ORD_KINDS + ks] = static_cast<int16_t>(nos_k);
            int32_t eff_k = nos_k;
            if (has_pickups) {
                int32_t nps_k = static_cast<int32_t>(ag_pick_stock[ba * NUM_ORD_KINDS + ks]) - (dec_k ? 1 : 0);
                if (nps_k < 0) nps_k = 0;
                if (ks == ORD_FRAG && threw_frag && new_frag < nps_k) nps_k = new_frag;
                out_pick_stock[ba * NUM_ORD_KINDS + ks] = static_cast<int16_t>(nps_k);
                if (nps_k > eff_k) eff_k = nps_k;
            }
            if (ks == ORD_FRAG && new_frag > eff_k) eff_k = new_frag;
            if (ks != ORD_NONE) {
                if (ub_ord > 0 && ub_ord == ks && new_ub_a > 0) eff_k += new_ub_a;
                if (dep_kd == ks) rem_for_dep = eff_k;
            }
        }

        bool has_rel = (rem_for_dep > 0);
        bool is_rkt_d = (dep_kd == ORD_ROCKET);
        bool is_gl_d = (dep_kd == ORD_GL_40MM) || (dep_kd == ORD_GL_40MM_SMOKE);
        float busy_sec = THROW_BUSY_F;
        if (is_rkt_d) {
            busy_sec = (my_team == att_team) ? AT4_BUSY_F : (has_rel ? RPG_RELOAD_BUSY_F : RPG_BUSY_F);
        } else if (is_gl_d) {
            busy_sec = has_rel ? GL_RELOAD_BUSY_F : GL_BUSY_F;
        }
        float raw_dec = ag_throw_busy[ba] - dt;
        float dec_busy = (raw_dec <= 1e-4f) ? 0.0f : raw_dec;
        out_frag_stock[ba] = static_cast<int16_t>(new_frag);
        out_ub_ammo[ba] = static_cast<int16_t>(new_ub_a);
        out_throw_busy[ba] = new_alv ? ((threw && start_b) ? busy_sec : dec_busy) : 0.0f;
        out_deployed_kind[ba] = static_cast<int8_t>(dep_kd);

        // Perception updates.
        int32_t bl_b = static_cast<int32_t>(perc_blind[ba]);
        int32_t df_b = static_cast<int32_t>(perc_deaf[ba]);
        if (decay_timers) {
            bl_b = (bl_b - 1 > 0) ? (bl_b - 1) : 0;
            df_b = (df_b - 1 > 0) ? (df_b - 1) : 0;
        }
        bool any_fl_d = (fl_deaf_t > 0);
        bool deaf_ev = any_fl_d || any_b_deaf;
        int32_t b_deaf_add = any_b_deaf ? blast_deaf_ticks : 0;
        int32_t deaf_add = (fl_deaf_t > b_deaf_add) ? fl_deaf_t : b_deaf_add;
        float dscale_new = any_fl_d
            ? fminf(fl_deaf_s, any_b_deaf ? MUFFLED_F : 1.0f)
            : (any_b_deaf ? MUFFLED_F : SILENT_F);

        float old_hold = perc_hold[ba];
        float blind_sec = static_cast<float>(blind_a) * dt;
        float flash_hold_sec = clampf(fmaxf(FLASH_HOLD_F, blind_sec), 0.0f, FLASH_MAX_SUPP_HOLD_F);
        float next_hold = blast_hit_any ? fmaxf(old_hold, HOLD_SECONDS_F) : old_hold;
        if (fl_hit_any) next_hold = fmaxf(next_hold, flash_hold_sec);

        float capped_supp = fminf(supp_a, MAX_LEVEL_F);
        out_blind[ba] = static_cast<int16_t>(bl_b + blind_a);
        out_deaf[ba] = static_cast<int16_t>(deaf_ev ? (df_b > deaf_add ? df_b : deaf_add) : df_b);
        out_supp[ba] = fminf(perc_supp[ba] + capped_supp, MAX_LEVEL_F);
        out_hold[ba] = next_hold;
        out_deaf_scale[ba] = deaf_ev ? dscale_new : perc_deaf_scale[ba];
    }
    __syncthreads();

    // =========================================================================
    // STAGE 5: Owner damage & kill attribution
    // =========================================================================
    for (int32_t o = tid; o < num_agents; o += bdim) {
        int32_t bo = base_a + o;
        if (!has_dmg_ev) {
            out_dmg_dealt[bo] = 0.0f;
            out_team_dmg[bo] = 0.0f;
            out_kills[bo] = 0;
            out_team_kills[bo] = 0;
            continue;
        }
        int32_t my_team = static_cast<int32_t>(ag_team[bo]);
        float d_en = 0.0f, d_tm = 0.0f;
        int32_t k_en = 0, k_tm = 0;
        if (my_team != TEAM_NONE_V) {
            for (int32_t v = 0; v < num_agents; ++v) {
                if (v == o) continue;
                int32_t v_team = static_cast<int32_t>(ag_team[base_a + v]);
                if (v_team == TEAM_NONE_V) continue;
                float dv = s_owner_dmg[v * num_agents + o];
                bool killed = (static_cast<int32_t>(s_best_killer[v]) == o);
                if (v_team == my_team) {
                    d_tm += dv;
                    if (killed) k_tm += 1;
                } else {
                    d_en += dv;
                    if (killed) k_en += 1;
                }
            }
        }
        out_dmg_dealt[bo] = d_en;
        out_team_dmg[bo] = d_tm;
        out_kills[bo] = k_en;
        out_team_kills[bo] = k_tm;
    }
}
"""
)


def cuda_explosives_shared_mem_bytes(num_agents: int, k_ord: int, k_brk: int) -> int:
    """Compute exact dynamic shared memory size in bytes for one environment block."""
    n_f32 = num_agents * num_agents + 5 * k_ord + 8
    n_i16 = 2 * k_ord + num_agents
    n_u8 = 8 * k_ord + 3 * num_agents + 2 * k_brk
    raw = n_f32 * 4 + n_i16 * 2 + n_u8
    return ((raw + 15) // 16) * 16


def cuda_explosives_supports_shapes(num_agents: int, k_ord: int, k_brk: int) -> bool:
    """Return ``True`` when the problem dimensions fit in default 48 KB per-block shared memory."""
    return (
        k_brk <= _MAX_CUDA_BREAKABLES
        and cuda_explosives_shared_mem_bytes(num_agents, k_ord, max(k_brk, 1)) <= _MAX_SHARED_MEM_BYTES
    )


def _choose_block_size(num_agents: int, k_ord: int, k_brk: int) -> int:
    need = max(num_agents, k_ord, k_brk, 32)
    block = 32
    while block < need and block < 128:
        block *= 2
    return block


def _pack_agent_flags_and_wobble(
    key: jax.Array,
    agents: AgentState,
    action: Any,
    et_scalars: jax.Array,
    *,
    batch_size: int,
    num_agents: int,
    k_ord: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, bool, bool]:
    k_spawn, k_flight = jax.random.split(key)
    k_sy, k_sp = jax.random.split(k_spawn)
    k_fy, k_fp = jax.random.split(k_flight)
    disp_rad = jnp.deg2rad(jnp.maximum(et_scalars[_ET_ROCKET_DISP_DEG], jnp.float32(0.0)))
    d_yaw_sp = jax.random.uniform(k_sy, (batch_size, num_agents), dtype=jnp.float32, minval=-1.0, maxval=1.0) * disp_rad
    d_pitch_sp = (
        jax.random.uniform(k_sp, (batch_size, num_agents), dtype=jnp.float32, minval=-1.0, maxval=1.0) * disp_rad
    )
    d_yaw_fl = jax.random.uniform(k_fy, (batch_size, k_ord), dtype=jnp.float32, minval=-1.0, maxval=1.0) * disp_rad
    d_pitch_fl = jax.random.uniform(k_fp, (batch_size, k_ord), dtype=jnp.float32, minval=-1.0, maxval=1.0) * disp_rad

    horiz_sq = jnp.sum(jnp.square(agents.vel[..., :2].astype(jnp.float32)), axis=-1)
    prone_crawl = (agents.stance == jnp.int8(STANCE_PRONE)) & (
        (agents.motor.crawl_time >= jnp.float32(CRAWL_LOWER_SECONDS))
        | (agents.motor.weapon_ready_timer > jnp.float32(0.0))
        | (horiz_sq > jnp.float32(1.0))
    )
    cannot_base = (
        (agents.motor.sprint_time > jnp.float32(0.0)) | (agents.motor.slide_ticks > jnp.int16(0)) | agents.on_ladder
    )
    has_hold = action.hold_cook is not None
    hold_b = (
        jnp.asarray(action.hold_cook, dtype=jnp.bool_)
        if has_hold
        else jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
    )
    under_b = (
        jnp.asarray(action.throw_underhand, dtype=jnp.bool_)
        if action.throw_underhand is not None
        else jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
    )
    has_imm = action.immediate_throw is not None
    imm_u8 = (
        jnp.asarray(action.immediate_throw, dtype=jnp.uint8)
        if has_imm
        else jnp.zeros((batch_size, num_agents), dtype=jnp.uint8)
    )
    ag_flags_u8 = (
        agents.active_mask.astype(jnp.uint8) * jnp.uint8(_AF_ACTIVE)
        + agents.alive.astype(jnp.uint8) * jnp.uint8(_AF_ALIVE)
        + cannot_base.astype(jnp.uint8) * jnp.uint8(_AF_CANNOT_THROW_BASE)
        + prone_crawl.astype(jnp.uint8) * jnp.uint8(_AF_PRONE_CRAWLING)
        + agents.cooking_underhand.astype(jnp.uint8) * jnp.uint8(_AF_COOK_UNDERHAND)
        + agents.incendiary_impact_detonate.astype(jnp.uint8) * jnp.uint8(_AF_INCID_IMPACT)
        + hold_b.astype(jnp.uint8) * jnp.uint8(_AF_HOLD_COOK)
        + under_b.astype(jnp.uint8) * jnp.uint8(_AF_REQ_UNDERHAND)
    )
    can_trig_c4_u8 = (agents.active_mask & agents.alive & action.detonate_c4).astype(jnp.uint8)
    return d_yaw_sp, d_pitch_sp, d_yaw_fl, d_pitch_fl, ag_flags_u8, imm_u8, can_trig_c4_u8, has_hold, has_imm


def _prepare_breakables_cuda(
    world: WorldDynamicState,
    tables: SimStaticTables,
    batch_size: int,
) -> tuple[int, bool, bool, jax.Array, jax.Array, jax.Array]:
    if tables.breakable_bounds is None:
        return (
            1,
            False,
            False,
            jnp.zeros((1, 6), dtype=jnp.float32),
            jnp.zeros((batch_size, 1), dtype=jnp.uint8),
            jnp.zeros((batch_size, 1), dtype=jnp.float32),
        )
    brk_bounds_b, brk_kind_b, brk_intact_b = active_breakable_blocks(world, tables, batch_size)
    k_brk = int(brk_bounds_b.shape[1])
    brk_batched = tables.breakable_bounds.ndim == 3
    brk_bounds_flat = (
        brk_bounds_b.astype(jnp.float32).reshape(batch_size * k_brk, 6)
        if brk_batched
        else resolve_breakable_tables(tables, 1)[0][0].astype(jnp.float32)
    )
    brk_flags_u8 = brk_intact_b.astype(jnp.uint8) + (brk_intact_b & (brk_kind_b == jnp.int8(BREAKABLE_WINDOW))).astype(
        jnp.uint8
    ) * jnp.uint8(2)
    return k_brk, brk_batched, True, brk_bounds_flat, brk_flags_u8, world.breakable_hp.astype(jnp.float32)


def step_explosives_cuda(  # noqa: PLR0917
    key: jax.Array,
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    action: Any,
    et: Any,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decay_timers: bool = True,
    stage_idx: jax.Array | None = None,
    attacking_team: int | None = None,
    pickups: PickupState | None = None,
    enforce_all_stocks: bool = False,
) -> tuple[
    AgentState,
    PerceptionState,
    WorldDynamicState,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array | None,
    PickupState | None,
    jax.Array,
]:
    """Execute ``step_explosives`` via 1 fused native CUDA C++ (NVRTC + ``jax.ffi``) kernel."""
    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    k_ord = int(world.ordnance_active.shape[1])
    k_smk = int(world.smoke_active.shape[1])
    k_fir = int(world.fire_active.shape[1])

    if batch_size == 0 or num_agents == 0:
        z_ba = jnp.zeros((batch_size, num_agents), dtype=jnp.float32)
        z_ba_i32 = jnp.zeros((batch_size, num_agents), dtype=jnp.int32)
        brk_out = (
            jnp.zeros((batch_size, int(tables.breakable_bounds.shape[-2])), dtype=jnp.float32)
            if tables.breakable_bounds is not None
            else None
        )
        return (
            agents,
            perception,
            world,
            z_ba,
            jnp.zeros((batch_size,), dtype=jnp.float32),
            z_ba,
            z_ba,
            z_ba_i32,
            z_ba_i32,
            brk_out,
            pickups,
            jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        )

    total_agents = batch_size * num_agents
    att_team = et.attacking_team if attacking_team is None else jnp.asarray(attacking_team, dtype=jnp.int8)
    et_scalars = _pack_et_scalars(et, att_team)
    has_bvh, num_bvh_nodes, bvh_bufs = _prepare_bvh_buffers(tables.sight_bvh)
    grid_mode, grid_batched, grid_layers, grid_w, grid_h, grid_2d = (
        (0, False, 1, 1, 1, jnp.zeros((1, 1), dtype=jnp.float32))
        if has_bvh
        else _prepare_fallback_grid(tables.hull_grid, tables.hull_sdf_stand)
    )
    wall_bounds_f32 = (
        et.wall_bounds.astype(jnp.float32) if et.wall_bounds is not None else jnp.zeros((4,), dtype=jnp.float32)
    )
    has_cache, cache_batched, cache_pos_arr = _prepare_cache_pos(et, tables, stage_idx, batch_size)
    has_sp_zones, sp_zones_2d = _prepare_spawn_zones(tables, stage_idx, batch_size)

    k_brk, brk_batched, has_brk, brk_bounds_flat, brk_flags_u8, brk_hp_f32 = _prepare_breakables_cuda(
        world, tables, batch_size
    )

    use_sight = (not has_bvh) and bool(et.use_sight_cover)
    sight_2d = (
        perception.sight_matrix.astype(jnp.uint8).reshape(total_agents, num_agents)
        if use_sight
        else jnp.zeros((1, 1), dtype=jnp.uint8)
    )

    d_yaw_sp, d_pitch_sp, d_yaw_fl, d_pitch_fl, ag_flags_u8, imm_u8, can_trig_c4_u8, has_hold, has_imm = (
        _pack_agent_flags_and_wobble(
            key,
            agents,
            action,
            et_scalars,
            batch_size=batch_size,
            num_agents=num_agents,
            k_ord=k_ord,
        )
    )

    has_pickups = pickups is not None
    ord_stock_i16 = agents.ordnance_stock.astype(jnp.int16)
    pick_stock_i16 = (
        pickups.grenade_stock.astype(jnp.int16) if pickups is not None else jnp.zeros((1,), dtype=jnp.int16)
    )

    dt_f = float(config.dt)
    cfg_flags = (
        (_CF_HAS_PICKUPS if has_pickups else 0)
        | (_CF_ENFORCE_ALL_STOCKS if enforce_all_stocks else 0)
        | (_CF_HAS_HOLD_COOK if has_hold else 0)
        | (_CF_HAS_IMM_THROW if has_imm else 0)
        | (_CF_ET_INCID_IMPACT if bool(et.incendiary_impact_detonate) else 0)
        | (_CF_ET_FRAG_IMPACT if bool(et.frag_impact_detonate) else 0)
        | (_CF_HAS_BVH if has_bvh else 0)
        | (_CF_HAS_WALL_BOUNDS if et.wall_bounds is not None else 0)
        | (_CF_GRID_BATCHED if grid_batched else 0)
        | (_CF_HAS_BREAKABLES if has_brk else 0)
        | (_CF_BREAKABLES_BATCHED if brk_batched else 0)
        | (_CF_USE_GL_ARMING_TICKS if et.gl_arming_ticks is not None else 0)
        | (_CF_HAS_CACHE_POS if has_cache else 0)
        | (_CF_CACHE_BATCHED if cache_batched else 0)
        | (_CF_DECAY_TIMERS if decay_timers else 0)
        | (_CF_USE_SIGHT_COVER if use_sight else 0)
        | (_CF_HAS_SPAWN_ZONES if has_sp_zones else 0)
    )

    smem_bytes = cuda_explosives_shared_mem_bytes(num_agents, k_ord, k_brk)
    block_size = _choose_block_size(num_agents, k_ord, k_brk)

    out_specs = (
        jax.ShapeDtypeStruct((batch_size, k_ord), jnp.uint8),  # 0: out_ord_active
        jax.ShapeDtypeStruct((batch_size, k_ord, 3), jnp.float32),  # 1: out_ord_pos
        jax.ShapeDtypeStruct((batch_size, k_ord, 3), jnp.float32),  # 2: out_ord_vel
        jax.ShapeDtypeStruct((batch_size, k_ord), jnp.int8),  # 3: out_ord_kind
        jax.ShapeDtypeStruct((batch_size, k_ord), jnp.int16),  # 4: out_ord_fuse
        jax.ShapeDtypeStruct((batch_size, k_ord), jnp.int16),  # 5: out_ord_owner
        jax.ShapeDtypeStruct((batch_size, k_ord), jnp.uint8),  # 6: out_ord_imp_det
        jax.ShapeDtypeStruct((batch_size, k_smk), jnp.uint8),  # 7: out_smk_active
        jax.ShapeDtypeStruct((batch_size, k_smk, 3), jnp.float32),  # 8: out_smk_pos
        jax.ShapeDtypeStruct((batch_size, k_smk), jnp.int16),  # 9: out_smk_ttl
        jax.ShapeDtypeStruct((batch_size, k_fir), jnp.uint8),  # 10: out_fir_active
        jax.ShapeDtypeStruct((batch_size, k_fir, 3), jnp.float32),  # 11: out_fir_pos
        jax.ShapeDtypeStruct((batch_size, k_fir), jnp.int16),  # 12: out_fir_ttl
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.float32),  # 13: out_health
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.uint8),  # 14: out_alive
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.int16),  # 15: out_frag_stock
        jax.ShapeDtypeStruct((batch_size, num_agents, _NUM_ORD_KINDS), jnp.int16),  # 16: out_ord_stock
        jax.ShapeDtypeStruct(
            (batch_size, num_agents, _NUM_ORD_KINDS) if has_pickups else (1,), jnp.int16
        ),  # 17: out_pick_stock
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.int16),  # 18: out_ub_ammo
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.float32),  # 19: out_throw_busy
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.int8),  # 20: out_cook_kind
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.int16),  # 21: out_cook_hold
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.uint8),  # 22: out_cook_under
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.int16),  # 23: out_blind
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.int16),  # 24: out_deaf
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.float32),  # 25: out_supp
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.float32),  # 26: out_hold
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.float32),  # 27: out_deaf_scale
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.float32),  # 28: out_blast_dmg
        jax.ShapeDtypeStruct((batch_size,), jnp.float32),  # 29: out_cache_dmg
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.float32),  # 30: out_dmg_dealt
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.float32),  # 31: out_team_dmg
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.int32),  # 32: out_kills
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.int32),  # 33: out_team_kills
        jax.ShapeDtypeStruct((batch_size, k_brk) if has_brk else (1,), jnp.float32),  # 34: out_brk_dmg
        jax.ShapeDtypeStruct((batch_size, num_agents), jnp.int8),  # 35: out_deployed_kind
    )

    launcher = make_cuda_ffi_call(
        CUDA_EXPLOSIVES_STEP_SOURCE,
        CUDA_EXPLOSIVES_STEP_KERNEL_NAME,
        out_specs,
        grid=batch_size,
        block=block_size,
        shared_mem=smem_bytes,
        i32_args=(
            batch_size,
            num_agents,
            k_ord,
            k_smk,
            k_fir,
            k_brk,
            int(et.fuse_ticks.shape[0]),
            int(et.blast_radius.shape[0]),
            int(et.blast_damage.shape[0]),
            int(config.max_bounce_substeps),
            max(1, round(_ROCKET_WOBBLE_INTERVAL_SECONDS / dt_f)),
            max(1, round(_COOK_FUSE_START_SECONDS / dt_f)),
            1 - max(0, round(_COOK_EQUIP_SECONDS / dt_f)),
            max(0, round((_OVERHAND_EARLIEST_RELEASE_SECONDS - _COOK_FUSE_START_SECONDS) / dt_f)),
            max(1, round(_OVERHAND_EARLIEST_RELEASE_SECONDS / dt_f)),
            max(1, round(_UNDERHAND_EARLIEST_RELEASE_SECONDS / dt_f)),
            max(1, round(_MOLOTOV_UNDERHAND_EARLIEST_RELEASE_SECONDS / dt_f)),
            round(BLAST_SECONDS / dt_f),
            cfg_flags,
            num_bvh_nodes,
            grid_mode,
            grid_layers,
            grid_w,
            grid_h,
        ),
        f32_args=(dt_f, float(DEFAULT_BREAKABLE_WINDOW_HP)),
    )

    outs = launcher(
        world.ordnance_active.astype(jnp.uint8),
        world.ordnance_pos.astype(jnp.float32),
        world.ordnance_vel.astype(jnp.float32),
        world.ordnance_kind.astype(jnp.int8),
        world.ordnance_fuse.astype(jnp.int16),
        world.ordnance_owner.astype(jnp.int16),
        world.ordnance_impact_detonate.astype(jnp.uint8),
        world.smoke_active.astype(jnp.uint8),
        world.smoke_pos.astype(jnp.float32),
        world.smoke_ttl.astype(jnp.int16),
        world.fire_active.astype(jnp.uint8),
        world.fire_pos.astype(jnp.float32),
        world.fire_ttl.astype(jnp.int16),
        agents.pos.astype(jnp.float32),
        agents.vel.astype(jnp.float32),
        agents.yaw.astype(jnp.float32),
        agents.pitch.astype(jnp.float32),
        agents.stance.astype(jnp.int8),
        agents.motor.eye_height.astype(jnp.float32),
        agents.motor.lean_offsets.astype(jnp.float32),
        agents.health.astype(jnp.float32),
        agents.team.astype(jnp.int8),
        ag_flags_u8,
        imm_u8,
        can_trig_c4_u8,
        agents.frag_stock.astype(jnp.int16),
        ord_stock_i16,
        pick_stock_i16,
        agents.weapon.underbarrel_kind.astype(jnp.int8),
        agents.weapon.underbarrel_ammo.astype(jnp.int16),
        agents.throw_busy_timer.astype(jnp.float32),
        agents.cooking_kind.astype(jnp.int8),
        agents.cooking_hold_ticks.astype(jnp.int16),
        action.throw_kind.astype(jnp.int8),
        action.throw_vel.astype(jnp.float32),
        perception.blind_ticks.astype(jnp.int16),
        perception.deaf_ticks.astype(jnp.int16),
        perception.suppression.astype(jnp.float32),
        perception.suppression_hold_timer.astype(jnp.float32),
        perception.deaf_hearing_scale.astype(jnp.float32),
        d_yaw_sp,
        d_pitch_sp,
        d_yaw_fl,
        d_pitch_fl,
        sight_2d,
        *bvh_bufs,
        grid_2d,
        wall_bounds_f32,
        cache_pos_arr,
        sp_zones_2d,
        brk_bounds_flat,
        brk_flags_u8,
        brk_hp_f32,
        et.fuse_ticks.astype(jnp.int16),
        et.blast_radius.astype(jnp.float32),
        et.blast_damage.astype(jnp.float32),
        et_scalars,
    )

    new_world = world._replace(
        ordnance_active=outs[0] != jnp.uint8(0),
        ordnance_pos=outs[1],
        ordnance_vel=outs[2],
        ordnance_kind=outs[3],
        ordnance_fuse=outs[4],
        ordnance_owner=outs[5],
        ordnance_impact_detonate=outs[6] != jnp.uint8(0),
        smoke_active=outs[7] != jnp.uint8(0),
        smoke_pos=outs[8],
        smoke_ttl=outs[9],
        fire_active=outs[10] != jnp.uint8(0),
        fire_pos=outs[11],
        fire_ttl=outs[12],
    )
    new_agents = agents._replace(
        health=outs[13],
        alive=outs[14] != jnp.uint8(0),
        frag_stock=outs[15],
        ordnance_stock=outs[16],
        weapon=agents.weapon._replace(underbarrel_ammo=outs[18]),
        throw_busy_timer=outs[19],
        cooking_kind=outs[20],
        cooking_hold_ticks=outs[21],
        cooking_underhand=outs[22] != jnp.uint8(0),
    )
    new_perception = perception._replace(
        blind_ticks=outs[23],
        deaf_ticks=outs[24],
        suppression=outs[25],
        suppression_hold_timer=outs[26],
        deaf_hearing_scale=outs[27],
    )
    new_pickups = pickups._replace(grenade_stock=outs[17]) if pickups is not None else None
    brk_dmg_out: jax.Array | None = outs[34] if has_brk else None

    return (
        new_agents,
        new_perception,
        new_world,
        outs[28],
        outs[29],
        outs[30],
        outs[31],
        outs[32],
        outs[33],
        brk_dmg_out,
        new_pickups,
        outs[35],
    )


__all__ = [
    "CUDA_EXPLOSIVES_STEP_KERNEL_NAME",
    "CUDA_EXPLOSIVES_STEP_SOURCE",
    "cuda_explosives_shared_mem_bytes",
    "cuda_explosives_supports_shapes",
    "step_explosives_cuda",
]
