"""Fused native CUDA C++ (NVRTC + ``jax.ffi``) ballistics step kernel.

Replaces the weapon-lifecycle XLA ops, barrel-obstruction BVH trace, two
Pallas-Triton pairwise kernels, bullet/melee BVH trace, near-miss geometric
LOS check, recoil/view-kick glue, and stamina deduction inside
:func:`mapgen.sim.core.ballistics.step_ballistics` with a single SIMT CUDA C++
kernel (``cuda_ballistics_step_kernel``).

Multiple batch lanes are packed into each thread block (up to 256 threads/block,
``lanes_per_block = min(B, max(1, 256 // A))``) so every agent in a lane:

1. Runs its weapon lifecycle (slot switch with draw commitment, tactical/dry/
   low-ammo/round-by-round/stripper-clip reload, sights, recoil/spread decay,
   barrel-obstruction 3D BVH trace, fire & melee swing gating, view-kick pack)
   in registers and publishes target/shooter geometry to ``__shared__`` memory.
2. When firing or landing a melee strike, scans all ``A`` targets in the lane
   from ``__shared__`` memory, evaluates 4-band stance body cylinders (with lean
   and crouch-ADS head shifts) or melee cone/reach + dynamic obstacles, traces
   the single 3D BVH impact ray, computes rounded damage with distance falloff,
   armour, door/crate penetration, and spawn-zone friendly-fire scaling, and
   finds the nearest hit breakable.
3. Reduces incoming damage, deterministic ``argmax`` killer selection, health/
   alive/stamina update, and near-miss suppression (with area-visibility + 3D
   BVH geometric LOS) per victim in exact shooter order ``0..A-1``.
4. Attributes enemy/team damage and kills back to each shooter in O(1) (since
   each shooter hits at most one target per tick) and deterministically sums
   breakable damage per lane.

All launches go through :func:`mapgen.sim.core._cuda_ffi.make_cuda_ffi_call`
with deterministic ``kernel_id`` and ``XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE``.
"""

from __future__ import annotations

import math
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._cuda_ffi import make_cuda_ffi_call
from mapgen.sim.core._movement_constants import CRAWL_LOWER_SECONDS, MAX_VIEW_PITCH
from mapgen.sim.core.ballistics_pallas import _prepare_ballistics_obstacles
from mapgen.sim.core.bvh import _DET_EPS, _INV_DIR_MAX, RAY_EPSILON
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    CLOSED_DOOR_DAMAGE_SCALE,
    DEFAULT_SPAWN_ZONE_RADIUS,
    INTACT_CRATE_DAMAGE_SCALE,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_NONE,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    AgentState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
    is_packed_sight_table,
)
from mapgen.sim.guns import BOT_DRAW_RATE
from mapgen.sim.hullfield import STANCE_HEIGHTS
from mapgen.sim.jaxsuppression import MAX_LEVEL, NEAR_MISS_RADIUS
from mapgen.sim.stamina import DAMAGE_TAKE_FRAC

CUDA_BALLISTICS_STEP_KERNEL_NAME: Final[str] = "cuda_ballistics_step_kernel"
MAX_CUDA_BALLISTICS_AGENTS: Final[int] = 256
_MAX_BLOCK_THREADS: Final[int] = 256

# Reload state codes matching ballistics.py.
_RELOAD_NONE: Final[int] = 0
_RELOAD_TACTICAL: Final[int] = 1
_RELOAD_DRY: Final[int] = 2
_RELOAD_LOW_AMMO: Final[int] = 3
_RELOAD_ROUND_INSERT: Final[int] = 4
_RELOAD_ROUND_FINISH: Final[int] = 5
_RELOAD_SECOND_CLIP: Final[int] = 6

# Aim/hit group codes matching ballistics.py.
_GROUP_CHEST: Final[int] = 0
_GROUP_HEAD: Final[int] = 1
_GROUP_LIMB: Final[int] = 2

# Config flag bits packed into i32_args.
_CF_ENABLE_SIGHTS: Final[int] = 1 << 0
_CF_ENABLE_BIPOD: Final[int] = 1 << 1
_CF_ENABLE_WEAPON_LOWERING: Final[int] = 1 << 2
_CF_ENABLE_STAMINA: Final[int] = 1 << 3
_CF_HAS_AGENT_ARMOUR: Final[int] = 1 << 4
_CF_HAS_MELEE_SWITCH_TIMES: Final[int] = 1 << 5
_CF_HAS_PER_AGENT_MELEE: Final[int] = 1 << 6
_CF_HAS_SPAWN_ZONES: Final[int] = 1 << 7
_CF_HAS_BREAKABLES_OUT: Final[int] = 1 << 8
_CF_AREA_RECTS_BATCHED: Final[int] = 1 << 9

# Per-weapon float32 table column count.
_WT_F32_COLS: Final[int] = 43
# Per-weapon int32 table column count.
_WT_I32_COLS: Final[int] = 4


def _f32_lit(val: float) -> str:
    return f"{float(val)!r}f"


_CUDA_TYPEDEFS: Final[str] = """typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
"""


def _build_constants_header() -> str:
    # Import ballistics constants lazily inside builder so there is no circular import at module load.
    from mapgen.sim.core import ballistics as bal  # noqa: PLC0415

    lines = [
        f"static constexpr int32_t K_STANCE_STAND = {int(STANCE_STAND)};",
        f"static constexpr int32_t K_STANCE_CROUCH = {int(STANCE_CROUCH)};",
        f"static constexpr int32_t K_STANCE_PRONE = {int(STANCE_PRONE)};",
        f"static constexpr int32_t K_TEAM_NONE = {int(TEAM_NONE)};",
        f"static constexpr int32_t K_SLOT_KNIFE = {int(WEAPON_SLOT_KNIFE)};",
        f"static constexpr int32_t K_BREAKABLE_CRATE = {int(BREAKABLE_CRATE)};",
        f"static constexpr int32_t K_GROUP_CHEST = {int(_GROUP_CHEST)};",
        f"static constexpr int32_t K_GROUP_HEAD = {int(_GROUP_HEAD)};",
        f"static constexpr int32_t K_GROUP_LIMB = {int(_GROUP_LIMB)};",
        f"static constexpr int32_t K_RELOAD_NONE = {int(_RELOAD_NONE)};",
        f"static constexpr int32_t K_RELOAD_TACTICAL = {int(_RELOAD_TACTICAL)};",
        f"static constexpr int32_t K_RELOAD_DRY = {int(_RELOAD_DRY)};",
        f"static constexpr int32_t K_RELOAD_LOW_AMMO = {int(_RELOAD_LOW_AMMO)};",
        f"static constexpr int32_t K_RELOAD_ROUND_INSERT = {int(_RELOAD_ROUND_INSERT)};",
        f"static constexpr int32_t K_RELOAD_ROUND_FINISH = {int(_RELOAD_ROUND_FINISH)};",
        f"static constexpr int32_t K_RELOAD_SECOND_CLIP = {int(_RELOAD_SECOND_CLIP)};",
        f"static constexpr int32_t K_WT_F32_COLS = {int(_WT_F32_COLS)};",
        f"static constexpr int32_t K_WT_I32_COLS = {int(_WT_I32_COLS)};",
        f"static constexpr int32_t CF_ENABLE_SIGHTS = {int(_CF_ENABLE_SIGHTS)};",
        f"static constexpr int32_t CF_ENABLE_BIPOD = {int(_CF_ENABLE_BIPOD)};",
        f"static constexpr int32_t CF_ENABLE_WEAPON_LOWERING = {int(_CF_ENABLE_WEAPON_LOWERING)};",
        f"static constexpr int32_t CF_ENABLE_STAMINA = {int(_CF_ENABLE_STAMINA)};",
        f"static constexpr int32_t CF_HAS_AGENT_ARMOUR = {int(_CF_HAS_AGENT_ARMOUR)};",
        f"static constexpr int32_t CF_HAS_MELEE_SWITCH_TIMES = {int(_CF_HAS_MELEE_SWITCH_TIMES)};",
        f"static constexpr int32_t CF_HAS_PER_AGENT_MELEE = {int(_CF_HAS_PER_AGENT_MELEE)};",
        f"static constexpr int32_t CF_HAS_SPAWN_ZONES = {int(_CF_HAS_SPAWN_ZONES)};",
        f"static constexpr int32_t CF_HAS_BREAKABLES_OUT = {int(_CF_HAS_BREAKABLES_OUT)};",
        f"static constexpr int32_t CF_AREA_RECTS_BATCHED = {int(_CF_AREA_RECTS_BATCHED)};",
        f"static constexpr float K_DEG2RAD = {_f32_lit(math.pi / 180.0)};",
        f"static constexpr float K_RAD2DEG = {_f32_lit(180.0 / math.pi)};",
        f"static constexpr float K_FULL_HEALTH = {_f32_lit(FULL_HEALTH)};",
        f"static constexpr float K_MAX_VIEW_PITCH = {_f32_lit(MAX_VIEW_PITCH)};",
        f"static constexpr float K_TIMER_EPS = {_f32_lit(bal._TIMER_EPS)};",
        f"static constexpr float K_NO_SPARE_BLOCK = {_f32_lit(bal.NO_SPARE_RELOAD_BLOCK_SECONDS)};",
        f"static constexpr float K_CRAWL_LOWER_SEC = {_f32_lit(CRAWL_LOWER_SECONDS)};",
        f"static constexpr float K_PRONE_FLOOR_PITCH = {_f32_lit(bal.PRONE_FLOOR_BLOCK_PITCH_DEG)};",
        f"static constexpr float K_BARREL_BLOCK_DIST = {_f32_lit(bal.BARREL_BLOCK_DISTANCE)};",
        f"static constexpr float K_LEAN_ROLL_MAX_DEG = {_f32_lit(bal.LEAN_ROLL_MAX_DEG)};",
        f"static constexpr float K_ADS_RECOIL_SCALE = {_f32_lit(bal._ADS_RECOIL_SCALE)};",
        f"static constexpr float K_BIPOD_SPREAD_SCALE = {_f32_lit(bal._BIPOD_SPREAD_SCALE)};",
        f"static constexpr float K_RECOIL_MOVE_FULL_SPEED = {_f32_lit(bal._RECOIL_MOVE_FULL_SPEED)};",
        f"static constexpr float K_RECOIL_LEAN_DEAD = {_f32_lit(bal._RECOIL_LEAN_DEAD)};",
        f"static constexpr float K_RECOIL_LEAN_GAIN = {_f32_lit(bal._RECOIL_LEAN_GAIN)};",
        f"static constexpr float K_MAX_BALLISTIC_RANGE = {_f32_lit(bal._MAX_BALLISTIC_RANGE)};",
        f"static constexpr float K_DEFAULT_EYE_STAND = {_f32_lit(bal._DEFAULT_EYE_STAND)};",
        f"static constexpr float K_DEFAULT_EYE_CROUCH = {_f32_lit(bal._DEFAULT_EYE_CROUCH)};",
        f"static constexpr float K_DEFAULT_EYE_PRONE = {_f32_lit(bal._DEFAULT_EYE_PRONE)};",
        f"static constexpr float K_SIGHT_EYE_PRONE = {_f32_lit(16.0)};",
        f"static constexpr float K_BODY_H_STAND = {_f32_lit(float(STANCE_HEIGHTS[0]))};",
        f"static constexpr float K_BODY_H_CROUCH = {_f32_lit(float(STANCE_HEIGHTS[1]))};",
        f"static constexpr float K_BODY_H_PRONE = {_f32_lit(float(STANCE_HEIGHTS[2]))};",
        f"static constexpr float K_CROUCH_ADS_HEAD_LO = {_f32_lit(bal.CROUCH_ADS_HEAD_Z_LO)};",
        f"static constexpr float K_CROUCH_ADS_HEAD_HI = {_f32_lit(bal.CROUCH_ADS_HEAD_Z_HI)};",
        f"static constexpr float K_CLOSED_DOOR_SCALE = {_f32_lit(CLOSED_DOOR_DAMAGE_SCALE)};",
        f"static constexpr float K_INTACT_CRATE_SCALE = {_f32_lit(INTACT_CRATE_DAMAGE_SCALE)};",
        f"static constexpr float K_NEAR_MISS_R2 = {_f32_lit(float(NEAR_MISS_RADIUS) * float(NEAR_MISS_RADIUS))};",
        f"static constexpr float K_MAX_SUPP_LEVEL = {_f32_lit(MAX_LEVEL)};",
        f"static constexpr float K_DAMAGE_TAKE_FRAC = {_f32_lit(DAMAGE_TAKE_FRAC)};",
        f"static constexpr float K_KNIFE_THEATER_RANGE = {_f32_lit(bal.KNIFE_THEATER_RANGE)};",
        f"static constexpr float K_KNIFE_DAMAGE_FRONT = {_f32_lit(bal.KNIFE_DAMAGE_FRONT)};",
        f"static constexpr float K_KNIFE_DAMAGE_BEHIND = {_f32_lit(bal.KNIFE_DAMAGE_BEHIND_BONUS)};",
        f"static constexpr float K_KNIFE_WINDUP = {_f32_lit(bal.KNIFE_WINDUP_SECONDS)};",
        f"static constexpr float K_KNIFE_COOLDOWN = {_f32_lit(bal.KNIFE_COOLDOWN_SECONDS)};",
        f"static constexpr float K_KNIFE_STAND_OFF = {_f32_lit(bal._KNIFE_STAND_REACH_OFFSET)};",
        f"static constexpr float K_KNIFE_CROUCH_STAND_OFF = {_f32_lit(bal._KNIFE_CROUCH_ON_STAND_REACH_OFFSET)};",
        f"static constexpr float K_KNIFE_PRONE_OFF = {_f32_lit(bal._KNIFE_PRONE_REACH_OFFSET)};",
        f"static constexpr float K_KNIFE_COS_MIN = {_f32_lit(math.cos(math.radians(bal.KNIFE_HIT_CONE_HALF_DEG)))};",
        f"static constexpr float K_KNIFE_DRAW_TIME = {_f32_lit(bal.KNIFE_DRAW_TIME)};",
        f"static constexpr float K_RAY_EPS = {_f32_lit(RAY_EPSILON)};",
        f"static constexpr float K_DET_EPS = {_f32_lit(_DET_EPS)};",
        f"static constexpr float K_INV_DIR_MAX = {_f32_lit(_INV_DIR_MAX)};",
        f"static constexpr float K_INV_DIR_EPS = {_f32_lit(1.0 / _INV_DIR_MAX)};",
    ]
    return "\n".join(lines) + "\n"


_CUDA_BALLISTICS_BODY: Final[str] = r"""
// Input boolean flags packed in in_flags[idx].
static constexpr uint32_t IF_ALIVE            = 1u << 0;
static constexpr uint32_t IF_ACTIVE_MASK      = 1u << 1;
static constexpr uint32_t IF_ON_GROUND        = 1u << 2;
static constexpr uint32_t IF_ON_LADDER        = 1u << 3;
static constexpr uint32_t IF_BIPOD_DEPLOYED   = 1u << 4;
static constexpr uint32_t IF_LOAD_STOP        = 1u << 5;
static constexpr uint32_t IF_RACKED           = 1u << 6;
static constexpr uint32_t IF_OTHER_RACKED     = 1u << 7;
static constexpr uint32_t IF_UNCOCKED         = 1u << 8;
static constexpr uint32_t IF_OTHER_UNCOCKED   = 1u << 9;
static constexpr uint32_t IF_ACT_FIRE         = 1u << 10;
static constexpr uint32_t IF_ACT_RELOAD       = 1u << 11;
static constexpr uint32_t IF_ACT_SIGHTS_UP    = 1u << 12;
static constexpr uint32_t IF_WILL_START_THROW = 1u << 13;
static constexpr uint32_t IF_HAS_MELEE        = 1u << 14;

// Per-weapon int32 flags in wt_i32[w, 3].
static constexpr int32_t WF_CLOSED_BOLT      = 1 << 0;
static constexpr int32_t WF_SINGLE_ROUND     = 1 << 1;
static constexpr int32_t WF_CAN_RELOAD_CRAWL = 1 << 2;
static constexpr int32_t WF_CAN_RELOAD_SPRINT= 1 << 3;
static constexpr int32_t WF_CAN_RELOAD_JUMP  = 1 << 4;
static constexpr int32_t WF_RELOAD_CLIP_WHOLE= 1 << 5;

// Shared memory per-agent flag bits in s_flags[tid].
static constexpr uint32_t SF_VALID_ALIVE = 1u << 16;
static constexpr uint32_t SF_CROUCH_ADS  = 1u << 17;
static constexpr uint32_t SF_IN_SPAWN    = 1u << 18;
static constexpr uint32_t SF_FIRED       = 1u << 19;
static constexpr uint32_t SF_EYE_H_GT0   = 1u << 20;
static constexpr uint32_t SF_BULLET_HIT  = 1u << 21;

static __device__ __forceinline__ float f_pos_inf() { return __int_as_float(0x7f800000); }
static __device__ __forceinline__ float f_neg_inf() { return __int_as_float(0xff800000); }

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

static __device__ __forceinline__ float clamp_pitchf(float pitch) {
    return clampf(pitch, -K_MAX_VIEW_PITCH, K_MAX_VIEW_PITCH);
}

static __device__ __forceinline__ void view_forward(float yaw_deg, float pitch_deg, float& fx, float& fy, float& fz) {
    float yr = yaw_deg * K_DEG2RAD;
    float pr = pitch_deg * K_DEG2RAD;
    float cp = cosf(pr);
    fx = cp * cosf(yr);
    fy = cp * sinf(yr);
    fz = sinf(pr);
}

static __device__ __forceinline__ float distance_falloff(
    float dist, float base_dmg, float min_dmg, float start, float end
) {
    float span = fmaxf(end - start, 1e-6f);
    float t = clampf((dist - start) / span, 0.0f, 1.0f);
    return base_dmg + (min_dmg - base_dmg) * t;
}

static __device__ __forceinline__ float engine_health_taken(float raw_damage) {
    return floorf(fminf(raw_damage, K_FULL_HEALTH) + 0.5f);
}

static __device__ __forceinline__ void safe_inv_dir(
    float dx, float dy, float dz,
    float& idx, float& idy, float& idz
) {
    idx = (fabsf(dx) > K_INV_DIR_EPS) ? (1.0f / dx) : ((dx >= 0.0f) ? K_INV_DIR_MAX : -K_INV_DIR_MAX);
    idy = (fabsf(dy) > K_INV_DIR_EPS) ? (1.0f / dy) : ((dy >= 0.0f) ? K_INV_DIR_MAX : -K_INV_DIR_MAX);
    idz = (fabsf(dz) > K_INV_DIR_EPS) ? (1.0f / dz) : ((dz >= 0.0f) ? K_INV_DIR_MAX : -K_INV_DIR_MAX);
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
    const float BARY_EPS = 1e-5f;
    const float eps2 = 2.0f * K_RAY_EPS;

    float delx = p1x - p0x, dely = p1y - p0y, delz = p1z - p0z;
    float length = sqrtf(delx * delx + dely * dely + delz * delz);
    if (length <= eps2) return false;

    float inv_len = 1.0f / length;
    float dx = delx * inv_len, dy = dely * inv_len, dz = delz * inv_len;
    float ox = (p0x - origin[0]) + dx * K_RAY_EPS;
    float oy = (p0y - origin[1]) + dy * K_RAY_EPS;
    float oz = (p0z - origin[2]) + dz * K_RAY_EPS;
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
            if (fabsf(det) <= K_DET_EPS) continue;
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

static __device__ __forceinline__ bool ray_hits_aabb_f(
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float max_dist,
    const float* __restrict__ b,
    float& out_t
) {
    const float eps = 1e-6f;
    float t_enter = 0.0f;
    float t_exit = max_dist;

    if (fabsf(dx) > eps) {
        float inv = 1.0f / dx;
        float t0 = (b[0] - ox) * inv;
        float t1 = (b[3] - ox) * inv;
        t_enter = fmaxf(t_enter, fminf(t0, t1));
        t_exit = fminf(t_exit, fmaxf(t0, t1));
    } else if (ox < b[0] || ox > b[3]) {
        out_t = f_pos_inf();
        return false;
    }

    if (fabsf(dy) > eps) {
        float inv = 1.0f / dy;
        float t0 = (b[1] - oy) * inv;
        float t1 = (b[4] - oy) * inv;
        t_enter = fmaxf(t_enter, fminf(t0, t1));
        t_exit = fminf(t_exit, fmaxf(t0, t1));
    } else if (oy < b[1] || oy > b[4]) {
        out_t = f_pos_inf();
        return false;
    }

    if (fabsf(dz) > eps) {
        float inv = 1.0f / dz;
        float t0 = (b[2] - oz) * inv;
        float t1 = (b[5] - oz) * inv;
        t_enter = fmaxf(t_enter, fminf(t0, t1));
        t_exit = fminf(t_exit, fmaxf(t0, t1));
    } else if (oz < b[2] || oz > b[5]) {
        out_t = f_pos_inf();
        return false;
    }

    bool hit = (t_enter <= t_exit);
    out_t = hit ? t_enter : f_pos_inf();
    return hit;
}

static __device__ __forceinline__ bool intersect_vertical_cyl(
    float ex, float ey, float ez,
    float dx, float dy, float dz,
    float cx, float cy,
    float z_lo, float z_hi,
    float radius,
    float& out_t
) {
    if (z_hi <= z_lo) {
        out_t = f_pos_inf();
        return false;
    }
    float ox = ex - cx;
    float oy = ey - cy;
    float a = dx * dx + dy * dy;
    float b = ox * dx + oy * dy;
    float c = ox * ox + oy * oy - radius * radius;
    bool has_xy = (a > 1e-8f);
    float txy_lo, txy_hi;
    bool cyl_ok;
    if (has_xy) {
        float disc = b * b - a * c;
        if (disc < 0.0f) {
            out_t = f_pos_inf();
            return false;
        }
        float sq = sqrtf(disc);
        float inv_a = 1.0f / a;
        float t0 = (-b - sq) * inv_a;
        float t1 = (-b + sq) * inv_a;
        txy_lo = fmaxf(t0, 0.0f);
        txy_hi = t1;
        cyl_ok = (t1 >= 0.0f);
    } else {
        bool in_xy = (c <= 0.0f);
        txy_lo = in_xy ? 0.0f : f_pos_inf();
        txy_hi = in_xy ? f_pos_inf() : f_neg_inf();
        cyl_ok = in_xy;
    }
    if (!cyl_ok) {
        out_t = f_pos_inf();
        return false;
    }

    float tz_lo, tz_hi;
    if (fabsf(dz) > 1e-6f) {
        float inv_dz = 1.0f / dz;
        float tz0 = (z_lo - ez) * inv_dz;
        float tz1 = (z_hi - ez) * inv_dz;
        tz_lo = fminf(tz0, tz1);
        tz_hi = fmaxf(tz0, tz1);
    } else {
        bool in_z = (ez >= z_lo && ez <= z_hi);
        tz_lo = in_z ? 0.0f : f_pos_inf();
        tz_hi = in_z ? f_pos_inf() : f_neg_inf();
    }

    float t_hit = fmaxf(txy_lo, tz_lo);
    float t_exit = fminf(txy_hi, tz_hi);
    bool hit = (t_hit <= t_exit) && (t_exit >= 0.0f) && (t_hit <= K_MAX_BALLISTIC_RANGE);
    out_t = hit ? fmaxf(t_hit, 0.0f) : f_pos_inf();
    return hit;
}

static __device__ __forceinline__ bool intersect_body_cylinders(
    float ex, float ey, float ez,
    float dx, float dy, float dz,
    float tpx, float tpy, float tpz,
    int8_t tstance, float tyaw,
    float tleansz, float tleanhy,
    bool tcrouch_ads,
    float& out_t, int32_t& out_group
) {
    bool is_prone = (tstance == K_STANCE_PRONE);
    bool is_crouch = (tstance == K_STANCE_CROUCH);

    float head_r = is_prone ? 3.7f : (is_crouch ? 4.0f : 3.9f);
    float head_lo = is_prone ? 15.0f : (is_crouch ? (tcrouch_ads ? K_CROUCH_ADS_HEAD_LO : 39.0f) : 65.0f);
    float head_hi = is_prone ? 21.0f : (is_crouch ? (tcrouch_ads ? K_CROUCH_ADS_HEAD_HI : 49.0f) : 75.0f);

    float chest_r = is_prone ? 12.1f : (is_crouch ? 9.8f : 9.1f);
    float chest_lo = is_prone ? 7.0f : (is_crouch ? 27.0f : 51.0f);
    float chest_hi = is_prone ? 15.0f : (is_crouch ? (tcrouch_ads ? K_CROUCH_ADS_HEAD_LO : 39.0f) : 65.0f);

    float stom_r = is_prone ? 0.0f : (is_crouch ? 11.8f : 9.5f);
    float stom_lo = is_prone ? 7.0f : (is_crouch ? 13.0f : 35.0f);
    float stom_hi = is_prone ? 7.0f : (is_crouch ? 27.0f : 51.0f);

    float legs_r = is_prone ? 26.4f : (is_crouch ? 11.0f : 7.0f);
    float legs_hi = is_prone ? 7.0f : (is_crouch ? 13.0f : 35.0f);

    float rad = tyaw * K_DEG2RAD;
    float hx = tpx - sinf(rad) * tleanhy;
    float hy = tpy + cosf(rad) * tleanhy;
    float hz_lo = fmaxf(tpz, tpz + head_lo + tleansz);
    float hz_hi = fmaxf(hz_lo + 1.0f, tpz + head_hi + tleansz);

    float ht, ct, st, lt;
    bool h_hit = intersect_vertical_cyl(ex, ey, ez, dx, dy, dz, hx, hy, hz_lo, hz_hi, head_r, ht);
    bool c_hit = intersect_vertical_cyl(ex, ey, ez, dx, dy, dz, tpx, tpy, tpz + chest_lo, tpz + chest_hi, chest_r, ct);
    bool s_hit = intersect_vertical_cyl(ex, ey, ez, dx, dy, dz, tpx, tpy, tpz + stom_lo, tpz + stom_hi, stom_r, st);
    bool l_hit = intersect_vertical_cyl(ex, ey, ez, dx, dy, dz, tpx, tpy, tpz, tpz + legs_hi, legs_r, lt);

    bool any_hit = h_hit || c_hit || s_hit || l_hit;
    if (!any_hit) {
        out_t = 0.0f;
        out_group = K_GROUP_CHEST;
        return false;
    }
    float best_t = ht;
    int32_t best_grp = K_GROUP_HEAD;
    if (ct < best_t) { best_t = ct; best_grp = K_GROUP_CHEST; }
    if (st < best_t) { best_t = st; best_grp = K_GROUP_CHEST; }
    if (lt < best_t) { best_t = lt; best_grp = K_GROUP_LIMB; }
    out_t = best_t;
    out_group = best_grp;
    return true;
}

static __device__ __forceinline__ bool lookup_area_sight_ij(
    const uint8_t* __restrict__ sight_table,
    const float* __restrict__ area_rects,
    int32_t sight_mode,
    int32_t area_cap,
    int32_t sight_grid_g,
    bool rects_batched,
    int32_t b,
    int32_t ai, int32_t aj,
    float tpx, float tpy
) {
    if (sight_mode == 0) return true;
    if (ai < 0 || ai >= area_cap || aj < 0 || aj >= area_cap) return false;
    if (sight_mode == 1) {
        return sight_table[ai * area_cap + aj] != 0u;
    }
    if (sight_mode == 2) {
        return sight_table[(b * area_cap + ai) * area_cap + aj] != 0u;
    }
    if (sight_mode == 5) {
        int32_t row_bytes = sight_grid_g;
        return (sight_table[ai * row_bytes + (aj >> 3)] & (0x80u >> (aj & 7))) != 0u;
    }
    if (sight_mode == 6) {
        int32_t row_bytes = sight_grid_g;
        return (sight_table[(b * area_cap + ai) * row_bytes + (aj >> 3)] & (0x80u >> (aj & 7))) != 0u;
    }
    int32_t rect_row = rects_batched ? (b * area_cap + aj) : aj;
    float x0 = area_rects[rect_row * 4 + 0];
    float y0 = area_rects[rect_row * 4 + 1];
    float x1 = area_rects[rect_row * 4 + 2];
    float y1 = area_rects[rect_row * 4 + 3];
    float last = static_cast<float>(sight_grid_g - 1);
    int32_t ix = static_cast<int32_t>(clampf(rintf((tpx - x0) / fmaxf(x1 - x0, 1e-3f) * last), 0.0f, last));
    int32_t iy = static_cast<int32_t>(clampf(rintf((tpy - y0) / fmaxf(y1 - y0, 1e-3f) * last), 0.0f, last));
    int32_t g2 = sight_grid_g * sight_grid_g;
    int32_t base = (sight_mode == 4) ? (((b * area_cap + ai) * area_cap + aj) * g2) : ((ai * area_cap + aj) * g2);
    return sight_table[base + ix * sight_grid_g + iy] != 0u;
}

extern "C" __global__ void cuda_ballistics_step_kernel(
    // Input buffers (66)
    const float* __restrict__ in_pos,
    const float* __restrict__ in_vel,
    const float* __restrict__ in_yaw,
    const float* __restrict__ in_pitch,
    const int8_t* __restrict__ in_stance,
    const float* __restrict__ in_health,
    const float* __restrict__ in_stamina,
    const int32_t* __restrict__ in_area_idx,
    const int8_t* __restrict__ in_team,
    const float* __restrict__ in_throw_busy,
    const int8_t* __restrict__ in_cooking_kind,
    const float* __restrict__ in_eye_height,
    const float* __restrict__ in_lean,
    const float* __restrict__ in_lean_offsets,
    const int8_t* __restrict__ in_stance_from,
    const float* __restrict__ in_stance_timer,
    const float* __restrict__ in_crawl_time,
    const float* __restrict__ in_sprint_time,
    const int16_t* __restrict__ in_slide_ticks,
    const float* __restrict__ in_weapon_ready_timer,
    const int8_t* __restrict__ in_slot,
    const int32_t* __restrict__ in_weapon_id,
    const int16_t* __restrict__ in_ammo_clip,
    const int16_t* __restrict__ in_ammo_reserve,
    const int16_t* __restrict__ in_spare_mags,
    const float* __restrict__ in_fire_cd,
    const float* __restrict__ in_reload_timer,
    const float* __restrict__ in_reload_elapsed,
    const int8_t* __restrict__ in_reload_kind,
    const int32_t* __restrict__ in_other_wid,
    const int16_t* __restrict__ in_other_clip,
    const int16_t* __restrict__ in_other_reserve,
    const int16_t* __restrict__ in_other_spare_mags,
    const float* __restrict__ in_draw_timer,
    const float* __restrict__ in_recoil_pitch,
    const float* __restrict__ in_recoil_yaw,
    const float* __restrict__ in_spread,
    const float* __restrict__ in_sights_up,
    const float* __restrict__ in_swing_timer,
    const float* __restrict__ in_melee_cd,
    const uint32_t* __restrict__ in_flags,
    const int8_t* __restrict__ act_switch_slot,
    const float* __restrict__ yaw_draw,
    const float* __restrict__ jitter_angles,
    const float* __restrict__ wt_f32,
    const int32_t* __restrict__ wt_i32,
    const float* __restrict__ wt_scalars,
    const int32_t* __restrict__ slot_weapon_id,
    const float* __restrict__ agent_armour_loss,
    const float* __restrict__ melee_params,
    const float* __restrict__ bvh_origin,
    const float* __restrict__ bvh_bmin,
    const float* __restrict__ bvh_bmax,
    const int32_t* __restrict__ bvh_miss_next,
    const int32_t* __restrict__ bvh_leaf_idx,
    const float* __restrict__ bvh_leaf_v0,
    const float* __restrict__ bvh_leaf_e1,
    const float* __restrict__ bvh_leaf_e2,
    const uint8_t* __restrict__ sight_table,
    const float* __restrict__ area_rects,
    const float* __restrict__ door_bounds,
    const uint8_t* __restrict__ door_blocking,
    const float* __restrict__ brk_bounds,
    const int8_t* __restrict__ brk_kind,
    const uint8_t* __restrict__ brk_intact,
    const float* __restrict__ spawn_zones,
    // Output buffers (41)
    float* __restrict__ out_yaw,
    float* __restrict__ out_pitch,
    float* __restrict__ out_health,
    uint8_t* __restrict__ out_alive,
    float* __restrict__ out_stamina,
    int8_t* __restrict__ out_slot,
    int32_t* __restrict__ out_weapon_id,
    int16_t* __restrict__ out_ammo_clip,
    int16_t* __restrict__ out_ammo_reserve,
    int16_t* __restrict__ out_spare_mags,
    float* __restrict__ out_fire_cd,
    float* __restrict__ out_reload_timer,
    float* __restrict__ out_reload_elapsed,
    int8_t* __restrict__ out_reload_kind,
    int32_t* __restrict__ out_other_wid,
    int16_t* __restrict__ out_other_clip,
    int16_t* __restrict__ out_other_reserve,
    int16_t* __restrict__ out_other_spare_mags,
    float* __restrict__ out_draw_timer,
    float* __restrict__ out_recoil_pitch,
    float* __restrict__ out_recoil_yaw,
    float* __restrict__ out_spread,
    float* __restrict__ out_sights_up,
    uint8_t* __restrict__ out_bipod_deployed,
    uint8_t* __restrict__ out_trigger_held,
    uint8_t* __restrict__ out_load_stop,
    uint8_t* __restrict__ out_racked,
    uint8_t* __restrict__ out_other_racked,
    uint8_t* __restrict__ out_uncocked,
    uint8_t* __restrict__ out_other_uncocked,
    float* __restrict__ out_swing_timer,
    float* __restrict__ out_melee_cd,
    float* __restrict__ out_damage_dealt,
    float* __restrict__ out_damage_taken,
    float* __restrict__ out_team_damage,
    int32_t* __restrict__ out_kills,
    int32_t* __restrict__ out_team_kills,
    int32_t* __restrict__ out_deaths,
    float* __restrict__ out_suppression_added,
    uint8_t* __restrict__ out_fired,
    float* __restrict__ out_breakable_damage,
    // i32_args (16)
    int32_t batch_size,
    int32_t num_agents,
    int32_t lanes_per_block,
    int32_t num_weapons,
    int32_t num_slots,
    int32_t max_mags,
    int32_t num_bvh_nodes,
    int32_t sight_mode,
    int32_t area_cap,
    int32_t sight_grid_g,
    int32_t num_doors,
    int32_t doors_batched,
    int32_t num_breakables,
    int32_t breakables_batched,
    int32_t attacking_team,
    int32_t cfg_flags,
    // f32_args (1)
    float dt
) {
    __shared__ float s_px[256];
    __shared__ float s_py[256];
    __shared__ float s_pz[256];
    __shared__ float s_ex[256];
    __shared__ float s_ey[256];
    __shared__ float s_ez[256];
    __shared__ float s_fx[256];
    __shared__ float s_fy[256];
    __shared__ float s_fz[256];
    __shared__ float s_yaw[256];
    __shared__ float s_lean_sz[256];
    __shared__ float s_lean_hy[256];
    __shared__ float s_supp_inc[256];
    __shared__ float s_dmg_val[256];
    __shared__ float s_brk_dmg[256];
    __shared__ int32_t s_area_idx[256];
    __shared__ int32_t s_dmg_tgt[256];
    __shared__ int32_t s_brk_k[256];
    __shared__ int32_t s_killer[256];
    __shared__ uint32_t s_flags[256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t local_b = tid / num_agents;
    const int32_t a = tid - local_b * num_agents;
    const int32_t b = static_cast<int32_t>(blockIdx.x) * lanes_per_block + local_b;
    const int32_t lane_base = local_b * num_agents;
    const bool in_batch = (b < batch_size);

    const bool enable_sights = (cfg_flags & CF_ENABLE_SIGHTS) != 0;
    const bool enable_bipod = (cfg_flags & CF_ENABLE_BIPOD) != 0;
    const bool enable_weapon_lowering = (cfg_flags & CF_ENABLE_WEAPON_LOWERING) != 0;
    const bool enable_stamina = (cfg_flags & CF_ENABLE_STAMINA) != 0;
    const bool has_agent_armour = (cfg_flags & CF_HAS_AGENT_ARMOUR) != 0;
    const bool has_melee_switch_times = (cfg_flags & CF_HAS_MELEE_SWITCH_TIMES) != 0;
    const bool has_per_agent_melee = (cfg_flags & CF_HAS_PER_AGENT_MELEE) != 0;
    const bool has_spawn_zones = (cfg_flags & CF_HAS_SPAWN_ZONES) != 0;
    const bool has_breakables_out = (cfg_flags & CF_HAS_BREAKABLES_OUT) != 0;
    const bool area_rects_batched = (cfg_flags & CF_AREA_RECTS_BATCHED) != 0;

    // Per-thread registers carried across __syncthreads().
    int32_t idx = 0;
    int32_t wid = 0;
    int8_t team = 0;
    int8_t stance = 0;
    bool alive = false;
    bool active_mask = false;
    bool valid_alive = false;
    bool fired = false;
    bool melee_struck = false;
    bool in_spawn = false;
    float yaw = 0.0f, pitch = 0.0f;
    float ex = 0.0f, ey = 0.0f, ez = 0.0f;
    float sdx = 0.0f, sdy = 0.0f, sdz = 0.0f;
    float mfx = 0.0f, mfy = 0.0f, mfz = 0.0f;
    float kick_pitch = 0.0f, kick_yaw = 0.0f, kick_spread = 0.0f;
    float rec_pitch = 0.0f, rec_yaw = 0.0f, mid_spread = 0.0f;

    // =========================================================================
    // STAGE 1: Per-agent weapon lifecycle + shot preparation
    // =========================================================================
    if (in_batch) {
        idx = b * num_agents + a;
        uint32_t fl = in_flags[idx];
        alive = (fl & IF_ALIVE) != 0u;
        active_mask = (fl & IF_ACTIVE_MASK) != 0u;
        valid_alive = alive && active_mask;
        bool on_ground = (fl & IF_ON_GROUND) != 0u;
        bool on_ladder = (fl & IF_ON_LADDER) != 0u;
        bool w_bipod = (fl & IF_BIPOD_DEPLOYED) != 0u;
        bool w_load_stop = (fl & IF_LOAD_STOP) != 0u;
        bool w_racked = (fl & IF_RACKED) != 0u;
        bool w_other_racked = (fl & IF_OTHER_RACKED) != 0u;
        bool w_uncocked = (fl & IF_UNCOCKED) != 0u;
        bool w_other_uncocked = (fl & IF_OTHER_UNCOCKED) != 0u;
        bool act_fire = (fl & IF_ACT_FIRE) != 0u;
        bool act_reload = (fl & IF_ACT_RELOAD) != 0u;
        bool act_sights = (fl & IF_ACT_SIGHTS_UP) != 0u;
        bool will_throw = (fl & IF_WILL_START_THROW) != 0u;
        bool agent_has_melee = (fl & IF_HAS_MELEE) != 0u;

        float px = in_pos[idx * 3 + 0];
        float py = in_pos[idx * 3 + 1];
        float pz = in_pos[idx * 3 + 2];
        float vx = in_vel[idx * 3 + 0];
        float vy = in_vel[idx * 3 + 1];
        float vz = in_vel[idx * 3 + 2];
        yaw = in_yaw[idx];
        pitch = in_pitch[idx];
        stance = in_stance[idx];
        team = in_team[idx];
        int32_t area_i = in_area_idx[idx];

        float motor_eye_h = in_eye_height[idx];
        float lean = in_lean[idx];
        float lean_sy = in_lean_offsets[idx * 3 + 0];
        float lean_sz = in_lean_offsets[idx * 3 + 1];
        float lean_hy = in_lean_offsets[idx * 3 + 2];
        int8_t stance_from = in_stance_from[idx];
        float stance_timer = in_stance_timer[idx];
        float crawl_time = in_crawl_time[idx];
        float sprint_time = in_sprint_time[idx];
        int16_t slide_ticks = in_slide_ticks[idx];
        float weapon_ready_timer = in_weapon_ready_timer[idx];

        int8_t w_slot = in_slot[idx];
        int32_t w_wid = in_weapon_id[idx];
        int16_t w_clip = in_ammo_clip[idx];
        int16_t w_res = in_ammo_reserve[idx];
        float w_fire_cd = in_fire_cd[idx];
        float w_rel_timer = in_reload_timer[idx];
        float w_rel_elapsed = in_reload_elapsed[idx];
        int8_t w_rel_kind = in_reload_kind[idx];
        int32_t w_other_wid = in_other_wid[idx];
        int16_t w_other_clip = in_other_clip[idx];
        int16_t w_other_res = in_other_reserve[idx];
        float w_draw_timer = in_draw_timer[idx];
        float w_rec_pitch = in_recoil_pitch[idx];
        float w_rec_yaw = in_recoil_yaw[idx];
        float w_spread = in_spread[idx];
        float w_sights = in_sights_up[idx];
        float w_swing_timer = in_swing_timer[idx];
        float w_melee_cd = in_melee_cd[idx];
        int8_t sw_slot = act_switch_slot[idx];

        bool hands_busy = (in_throw_busy[idx] > 0.0f) || (in_cooking_kind[idx] > 0) || will_throw;

        // --- Slot swap (_resolve_slot_swap) ---
        bool blocked_knife_sw = (sw_slot == K_SLOT_KNIFE) && (hands_busy || !agent_has_melee);
        bool draw_in_prog = (w_draw_timer > 0.0f);
        bool raw_switch = valid_alive && (sw_slot >= 0) && (sw_slot != w_slot) && !blocked_knife_sw && !draw_in_prog;
        bool to_knife = (sw_slot == K_SLOT_KNIFE) && !hands_busy && agent_has_melee;
        bool from_knife = (w_slot == K_SLOT_KNIFE);
        bool to_primary = (sw_slot == 0);
        bool to_secondary = (sw_slot == 1);
        bool is_01_swap = ((w_slot == 0) && to_secondary) || ((w_slot == 1) && to_primary);
        bool needs_swap = is_01_swap || ((w_slot == 1) && to_knife) || (from_knife && to_secondary);
        bool has_other_for_gun = (is_01_swap || (from_knife && to_secondary)) && (w_other_wid >= 0);
        bool has_primary_from_knife = from_knife && to_primary && (w_wid >= 0);

        int32_t table_wid = w_wid;
        bool has_table_weapon = false;
        if (num_slots > 0) {
            int32_t ts = static_cast<int32_t>(sw_slot);
            bool in_tbl = (ts >= 0) && (ts < num_slots);
            int32_t safe_s = clamp_i32(ts, 0, num_slots - 1);
            table_wid = slot_weapon_id[safe_s];
            has_table_weapon = !to_knife && in_tbl && (table_wid >= 0);
        }
        bool has_target_weapon = to_knife || has_other_for_gun || has_primary_from_knife || has_table_weapon;
        bool wants_switch = raw_switch && has_target_weapon;

        int8_t new_slot = wants_switch ? sw_slot : w_slot;
        bool swap_other = wants_switch && (((w_slot == 1) && to_knife) || (needs_swap && (w_other_wid >= 0)));
        bool use_table_fallback = (num_slots > 0) && wants_switch && !to_knife
            && !swap_other && !has_primary_from_knife;
        int32_t fallback_wid = use_table_fallback ? table_wid : w_wid;
        int32_t new_wid_raw = swap_other ? w_other_wid : fallback_wid;
        int32_t new_other_wid = swap_other ? w_wid : w_other_wid;

        int16_t sw_clip = swap_other ? w_other_clip : w_clip;
        int16_t sw_res = swap_other ? w_other_res : w_res;
        int16_t new_other_clip = swap_other ? w_clip : w_other_clip;
        int16_t new_other_res = swap_other ? w_res : w_other_res;
        bool sw_racked = use_table_fallback ? false : (swap_other ? w_other_racked : w_racked);
        bool new_other_racked = swap_other ? w_racked : w_other_racked;

        int32_t old_wid_safe = clamp_i32(w_wid, 0, num_weapons - 1);
        float old_cocking = wt_f32[old_wid_safe * K_WT_F32_COLS + 42];
        bool was_gun = (w_slot != K_SLOT_KNIFE) && (w_wid >= 0);
        bool old_uncocked_now = w_uncocked || (was_gun && (w_fire_cd > 0.0f) && (w_clip > 0) && (old_cocking > 0.0f));
        bool sw_uncocked = use_table_fallback ? false : (swap_other ? w_other_uncocked : old_uncocked_now);
        bool new_other_uncocked = swap_other ? old_uncocked_now : w_other_uncocked;
        bool has_weapon = (new_wid_raw >= 0);

        wid = clamp_i32(new_wid_raw, 0, num_weapons - 1);
        const float* wf = wt_f32 + wid * K_WT_F32_COLS;
        const int32_t* wi = wt_i32 + wid * K_WT_I32_COLS;
        const float* old_wf = wt_f32 + old_wid_safe * K_WT_F32_COLS;

        bool is_knife = (new_slot == K_SLOT_KNIFE);
        bool was_knife = (w_slot == K_SLOT_KNIFE);

        // --- Switch duration (_compute_switch_duration) ---
        bool is_coop_bot = (team != attacking_team) && (team != K_TEAM_NONE);
        float draw_rate = is_coop_bot ? wt_scalars[9] : 1.0f;
        bool has_old_gun = (!was_knife) && (w_wid >= 0);
        bool old_empty = (w_clip <= 0);
        float gun_put_away = has_old_gun ? (old_empty ? old_wf[31] : old_wf[29]) : 0.0f;
        bool new_empty = (sw_clip <= 0);
        bool is_first_draw = !sw_racked;
        float gun_draw = new_empty ? wf[32] : (is_first_draw ? wf[30] : wf[3]);
        float new_cocking = wf[42];
        float extra_cocking = (!is_knife && sw_uncocked && (new_cocking > 0.0f)) ? new_cocking : 0.0f;
        float switch_draw_time;
        if (has_melee_switch_times) {
            float old_pa = was_knife ? wt_scalars[10] : gun_put_away;
            float new_dr = is_knife ? wt_scalars[11] : gun_draw;
            switch_draw_time = old_pa + new_dr / draw_rate + extra_cocking;
        } else {
            float gun_sw = gun_put_away + gun_draw / draw_rate;
            float base_sw = (is_knife || was_knife) ? (K_KNIFE_DRAW_TIME / draw_rate) : gun_sw;
            switch_draw_time = base_sw + extra_cocking;
        }
        bool new_racked = (wants_switch && !is_knife) ? true : sw_racked;

        // --- Draw, fire cooldown, melee cooldown ticking ---
        float raw_draw = (w_draw_timer > 0.0f) ? (w_draw_timer - dt) : 0.0f;
        float draw_ticked = (raw_draw > K_TIMER_EPS) ? raw_draw : 0.0f;
        float draw_timer = wants_switch ? switch_draw_time : draw_ticked;

        float raw_fire_cd = (w_fire_cd > 0.0f) ? (w_fire_cd - dt) : 0.0f;
        float fire_cd_ticked = (raw_fire_cd > K_TIMER_EPS) ? raw_fire_cd : 0.0f;
        float melee_cd_ticked = fmaxf(w_melee_cd - dt, 0.0f);

        bool move_fire_blocked = (sprint_time > 0.0f) || (slide_ticks > 0) || on_ladder;

        // --- Reload gating masks (_reload_gating_masks) ---
        int32_t wflags = wi[3];
        bool is_closed_bolt = (wflags & WF_CLOSED_BOLT) != 0;
        bool is_single_round = (wflags & WF_SINGLE_ROUND) != 0;
        bool allow_crawl = (wflags & WF_CAN_RELOAD_CRAWL) != 0;
        bool allow_sprint = (wflags & WF_CAN_RELOAD_SPRINT) != 0;
        bool allow_jump = (wflags & WF_CAN_RELOAD_JUMP) != 0;
        bool clip_whole = (wflags & WF_RELOAD_CLIP_WHOLE) != 0;

        bool is_sprinting = (sprint_time > 0.0f);
        bool is_crawling = (stance == K_STANCE_PRONE)
            && ((crawl_time >= K_CRAWL_LOWER_SEC) || (weapon_ready_timer > 0.0f));
        bool crawl_cancel = is_crawling && !allow_crawl;
        bool sprint_cancel = is_sprinting && !allow_sprint;
        bool extra_cancel_reload = sprint_cancel || crawl_cancel || hands_busy || on_ladder;
        bool reload_blocked_start = crawl_cancel || sprint_cancel || (!on_ground && !allow_jump)
            || hands_busy || on_ladder || is_knife;

        // --- Spare mags & reload state (_step_reload_state) ---
        int32_t clip_cap = wi[0];
        int32_t low_ammo_cnt = wi[1];
        int32_t clip_load = wi[2];
        float gap_tac = wf[33];
        float gap_dry = wf[34];
        float time_low = wf[35];
        float gap_low = wf[36];
        float first_round = wf[37];
        float per_round = wf[38];
        float finish_t = wf[39];
        float interrupt_t = wf[40];
        float clip_next = wf[41];
        bool uses_by_round = is_single_round && (per_round > 0.0f);

        const int16_t* src_mags = swap_other
            ? (in_other_spare_mags + idx * max_mags) : (in_spare_mags + idx * max_mags);
        const int16_t* src_other_mags = swap_other
            ? (in_spare_mags + idx * max_mags) : (in_other_spare_mags + idx * max_mags);
        int16_t* dst_mags = out_spare_mags + idx * max_mags;
        int16_t* dst_other_mags = out_other_spare_mags + idx * max_mags;

        int32_t mags_sum = 0;
        for (int32_t m = 0; m < max_mags; ++m) {
            mags_sum += static_cast<int32_t>(src_mags[m]);
            dst_other_mags[m] = src_other_mags[m];
        }
        bool needs_mag_init = (!is_single_round) && (mags_sum == 0) && (sw_res > 0);
        int32_t fullest_idx = 0;
        int32_t fullest_mag = -32768;
        int32_t safe_clip = (clip_cap > 0) ? clip_cap : 1;
        int32_t res_nonneg = (sw_res > 0) ? static_cast<int32_t>(sw_res) : 0;
        for (int32_t m = 0; m < max_mags; ++m) {
            int16_t mv;
            if (needs_mag_init) {
                int32_t rem = res_nonneg - m * safe_clip;
                if (rem < 0) rem = 0;
                int32_t packed = (rem < safe_clip) ? rem : safe_clip;
                mv = (clip_cap > 0) ? static_cast<int16_t>(packed) : static_cast<int16_t>(0);
            } else {
                mv = src_mags[m];
            }
            dst_mags[m] = mv;
            int32_t mvi = static_cast<int32_t>(mv);
            if (m == 0 || mvi > fullest_mag) {
                fullest_mag = mvi;
                fullest_idx = m;
            }
        }

        bool cancel_reload = wants_switch || extra_cancel_reload;
        bool reloading_before = (w_rel_kind > K_RELOAD_NONE) && !cancel_reload;
        float raw_rel_left = w_rel_timer - dt;
        float rel_timer_ticked = (reloading_before && (raw_rel_left > K_TIMER_EPS)) ? raw_rel_left : 0.0f;
        bool reload_done = valid_alive && reloading_before && (raw_rel_left <= K_TIMER_EPS);

        bool is_round_insert = reloading_before && (w_rel_kind == K_RELOAD_ROUND_INSERT);
        bool is_round_finish = reloading_before && (w_rel_kind == K_RELOAD_ROUND_FINISH);
        bool is_second_clip = reloading_before && (w_rel_kind == K_RELOAD_SECOND_CLIP);
        bool is_mag_or_batch = reloading_before && (
            (w_rel_kind == K_RELOAD_TACTICAL) || (w_rel_kind == K_RELOAD_DRY) || (w_rel_kind == K_RELOAD_LOW_AMMO)
        );
        bool reload_req = act_reload && !is_knife;
        bool fire_req_rel = act_fire && !is_knife;
        bool aim_req_rel = act_sights && !is_knife;
        bool stop_req = w_load_stop || (is_round_insert && (fire_req_rel || aim_req_rel));

        int32_t old_ammo = static_cast<int32_t>(sw_clip);
        int32_t old_res_i32 = (sw_res > 0) ? static_cast<int32_t>(sw_res) : 0;
        int32_t missing = (clip_cap > old_ammo) ? (clip_cap - old_ammo) : 0;
        int32_t chambered = (is_closed_bolt && (old_ammo > 0)) ? 1 : 0;

        int32_t batch_xfer = (clip_load > 0)
            ? ((missing < clip_load) ? ((missing < old_res_i32) ? missing : old_res_i32)
                                     : ((clip_load < old_res_i32) ? clip_load : old_res_i32))
            : ((missing < old_res_i32) ? missing : old_res_i32);
        int16_t loose_new_clip = static_cast<int16_t>(old_ammo + batch_xfer);
        int16_t loose_new_res = static_cast<int16_t>(old_res_i32 - batch_xfer);

        bool round_insert_done = reload_done && is_round_insert;
        bool round_finish_done = reload_done && is_round_finish;
        bool mag_batch_done = reload_done && (is_mag_or_batch || is_second_clip);

        int32_t inserted = ((old_ammo < clip_cap) && (old_res_i32 > 0)) ? 1 : 0;
        int16_t round_new_clip = static_cast<int16_t>(old_ammo + inserted);
        int16_t round_new_res = static_cast<int16_t>(old_res_i32 - inserted);
        bool more_rounds = round_insert_done && (static_cast<int32_t>(round_new_clip) < clip_cap)
            && (round_new_res > 0) && !stop_req;
        bool finish_rounds = round_insert_done && !more_rounds;
        bool more_clips = mag_batch_done && is_single_round && (w_rel_kind == K_RELOAD_DRY)
            && (clip_load > 0) && (clip_next > 0.0f)
            && ((clip_cap - static_cast<int32_t>(loose_new_clip)) >= clip_load)
            && (static_cast<int32_t>(loose_new_res) >= clip_load);

        int16_t clip_after = sw_clip;
        int16_t res_after = sw_res;
        if (round_insert_done) {
            clip_after = round_new_clip;
            res_after = round_new_res;
        } else if (mag_batch_done) {
            if (is_single_round) {
                clip_after = loose_new_clip;
                res_after = loose_new_res;
            } else {
                int32_t returned_mag = (old_ammo > chambered) ? (old_ammo - chambered) : 0;
                dst_mags[fullest_idx] = static_cast<int16_t>(returned_mag);
                int32_t new_sum = 0;
                for (int32_t m = 0; m < max_mags; ++m) new_sum += static_cast<int32_t>(dst_mags[m]);
                clip_after = static_cast<int16_t>(fullest_mag + chambered);
                res_after = static_cast<int16_t>(new_sum);
            }
        }

        int8_t kind_after_done;
        float timer_after_done;
        if (cancel_reload || round_finish_done) {
            kind_after_done = K_RELOAD_NONE;
            timer_after_done = 0.0f;
        } else if (more_rounds) {
            kind_after_done = K_RELOAD_ROUND_INSERT;
            timer_after_done = fmaxf(raw_rel_left + per_round, 0.0f);
        } else if (finish_rounds) {
            if (finish_t > 0.0f) {
                kind_after_done = K_RELOAD_ROUND_FINISH;
                timer_after_done = fmaxf(raw_rel_left + finish_t, 0.0f);
            } else {
                kind_after_done = K_RELOAD_NONE;
                timer_after_done = 0.0f;
            }
        } else if (more_clips) {
            kind_after_done = K_RELOAD_SECOND_CLIP;
            timer_after_done = fmaxf(raw_rel_left + clip_next, 0.0f);
        } else if (mag_batch_done) {
            kind_after_done = K_RELOAD_NONE;
            timer_after_done = 0.0f;
        } else {
            kind_after_done = w_rel_kind;
            timer_after_done = rel_timer_ticked;
        }

        // --- Start reload (_resolve_reload_start) ---
        int32_t max_cap = (!is_single_round && is_closed_bolt) ? (clip_cap + 1) : clip_cap;
        bool has_spare = is_single_round ? (sw_res > 0) : (fullest_mag > 0);
        bool can_start_base = valid_alive && has_weapon && !cancel_reload && !reload_blocked_start
            && (w_rel_kind == K_RELOAD_NONE) && (draw_timer <= 0.0f);
        bool start_reload = can_start_base && has_spare && (old_ammo < max_cap) && reload_req;
        bool no_spare_refused = can_start_base && !has_spare && (old_ammo < clip_cap) && reload_req;

        int8_t new_rel_kind = kind_after_done;
        float new_rel_timer = timer_after_done;
        if (start_reload) {
            bool is_dry = (sw_clip <= 0);
            bool is_low = (!is_dry) && (!is_single_round) && (low_ammo_cnt >= 0)
                && ((old_ammo - chambered) <= low_ammo_cnt);
            bool use_clip_batch = is_single_round && (clip_load > 0)
                && (!clip_whole || ((missing >= clip_load) && (old_res_i32 >= clip_load)));
            bool start_by_round = uses_by_round && !use_clip_batch;
            if (start_by_round) {
                new_rel_kind = K_RELOAD_ROUND_INSERT;
                new_rel_timer = (first_round > 0.0f) ? first_round : per_round;
            } else if (is_dry) {
                new_rel_kind = K_RELOAD_DRY;
                new_rel_timer = wf[2];
            } else if (is_low) {
                new_rel_kind = K_RELOAD_LOW_AMMO;
                new_rel_timer = time_low;
            } else {
                new_rel_kind = K_RELOAD_TACTICAL;
                new_rel_timer = wf[1];
            }
        }
        float new_rel_elapsed = (reloading_before && !(round_finish_done || (mag_batch_done && !more_clips)))
            ? (w_rel_elapsed + dt) : 0.0f;
        bool new_load_stop = (cancel_reload || start_reload || finish_rounds || round_finish_done || !reloading_before)
            ? false : stop_req;

        float chosen_gap = ((w_rel_kind == K_RELOAD_DRY) || (w_rel_kind == K_RELOAD_SECOND_CLIP))
            ? gap_dry : ((w_rel_kind == K_RELOAD_LOW_AMMO) ? gap_low : gap_tac);
        float pfb0 = (mag_batch_done && !more_clips && (chosen_gap > 0.0f))
            ? fmaxf(raw_rel_left + chosen_gap, 0.0f) : 0.0f;
        float pfb1 = (finish_rounds && (interrupt_t > 0.0f)) ? fmaxf(raw_rel_left + interrupt_t, 0.0f) : 0.0f;
        float pfb2 = no_spare_refused ? K_NO_SPARE_BLOCK : 0.0f;
        float post_fire_block = fmaxf(fmaxf(pfb0, pfb1), pfb2);
        float fire_cd_ready = fmaxf(fire_cd_ticked, post_fire_block);

        // --- Sights & bipod ---
        float new_sights = 0.0f;
        if (enable_sights) {
            float sights_step = dt / fmaxf(wf[4], dt);
            bool sights_blocked = (new_rel_timer > 0.0f) || is_crawling || (stance_timer > 0.0f)
                || move_fire_blocked || (draw_timer > 0.0f) || hands_busy || is_knife;
            float sights_target = (act_sights && valid_alive && !wants_switch && !sights_blocked) ? 1.0f : 0.0f;
            float sights_moved = clampf(
                w_sights + clampf(sights_target - w_sights, -sights_step, sights_step), 0.0f, 1.0f
            );
            new_sights = (wants_switch || is_knife) ? 0.0f : sights_moved;
        }
        bool bipod_active = enable_bipod ? (w_bipod && !wants_switch && !is_knife) : false;

        // --- Eye position & raw view forward ---
        float stance_eye = (stance == K_STANCE_PRONE) ? K_DEFAULT_EYE_PRONE
            : ((stance == K_STANCE_CROUCH) ? K_DEFAULT_EYE_CROUCH : K_DEFAULT_EYE_STAND);
        float eye_h = (motor_eye_h > 0.0f) ? motor_eye_h : stance_eye;
        float yaw_rad = yaw * K_DEG2RAD;
        ex = px - sinf(yaw_rad) * lean_sy;
        ey = py + cosf(yaw_rad) * lean_sy;
        ez = pz + eye_h + lean_sz;
        view_forward(yaw, pitch, mfx, mfy, mfz);

        // --- Weapon lowering + barrel BVH obstruction ---
        bool weapon_lowered = false;
        if (enable_weapon_lowering) {
            bool prone_trans = (stance_timer > 0.0f) && ((stance == K_STANCE_PRONE) || (stance_from == K_STANCE_PRONE));
            bool prone_floor = (stance == K_STANCE_PRONE) && (pitch < K_PRONE_FLOOR_PITCH);
            bool other_low = (weapon_ready_timer > 0.0f) || prone_trans || prone_floor;
            bool pre_barrel_fire = valid_alive && has_weapon && !is_knife && !wants_switch && !start_reload
                && !hands_busy && !move_fire_blocked && !other_low && (w_rel_kind == K_RELOAD_NONE)
                && (draw_timer <= 0.0f) && (fire_cd_ready <= 0.0f) && (clip_after > 0) && act_fire;
            bool barrel_blk = false;
            if (pre_barrel_fire) {
                barrel_blk = bvh_segment_blocked(
                    bvh_bmin, bvh_bmax, bvh_miss_next, bvh_leaf_idx, bvh_leaf_v0, bvh_leaf_e1, bvh_leaf_e2,
                    bvh_origin, num_bvh_nodes,
                    ex, ey, ez,
                    ex + mfx * K_BARREL_BLOCK_DIST, ey + mfy * K_BARREL_BLOCK_DIST, ez + mfz * K_BARREL_BLOCK_DIST
                );
            }
            weapon_lowered = other_low || barrel_blk;
        }

        bool can_fire = valid_alive && has_weapon && !is_knife && !wants_switch && !start_reload
            && !hands_busy && !weapon_lowered && !move_fire_blocked && (w_rel_kind == K_RELOAD_NONE)
            && (draw_timer <= 0.0f) && (fire_cd_ready <= 0.0f) && (clip_after > 0);
        fired = can_fire && act_fire;
        int16_t new_clip = fired ? static_cast<int16_t>(static_cast<int32_t>(clip_after) - 1) : clip_after;

        // --- Melee swing (_step_melee_swing) ---
        bool melee_ok = valid_alive && is_knife && agent_has_melee
            && !wants_switch && !hands_busy && !move_fire_blocked;
        bool was_winding = (w_swing_timer > 0.0f);
        float windup_rem = w_swing_timer - dt;
        melee_struck = melee_ok && was_winding && (windup_rem <= 0.0f);
        bool start_melee = melee_ok && !was_winding && (draw_timer <= 0.0f) && (melee_cd_ticked <= 0.0f) && act_fire;
        float new_swing_timer = (melee_ok && was_winding)
            ? ((windup_rem <= 0.0f) ? 0.0f : windup_rem)
            : (start_melee ? K_KNIFE_WINDUP : 0.0f);

        float new_fire_cd = fired ? fmaxf(raw_fire_cd + wf[0], 0.0f) : fire_cd_ready;
        bool holstered_now = is_knife || hands_busy || on_ladder;
        bool stay_uncocked = sw_uncocked && (holstered_now || (draw_timer > 0.0f) || (new_fire_cd > 0.0f));
        bool shot_leaves_uncocked = fired && (new_clip > 0) && (new_cocking > 0.0f);
        bool new_uncocked = valid_alive && (stay_uncocked || shot_leaves_uncocked);
        float new_melee_cd = start_melee ? K_KNIFE_COOLDOWN : melee_cd_ticked;

        // --- Recoil & spread decay (_decay_recoil_and_spread) ---
        float rec_decay = wf[15] * dt;
        if (wants_switch) {
            rec_pitch = 0.0f;
            rec_yaw = 0.0f;
        } else {
            float rp_abs = fmaxf(fabsf(w_rec_pitch) - rec_decay, 0.0f);
            rec_pitch = (w_rec_pitch > 0.0f) ? rp_abs : ((w_rec_pitch < 0.0f) ? -rp_abs : 0.0f);
            float ry_abs = fmaxf(fabsf(w_rec_yaw) - rec_decay, 0.0f);
            rec_yaw = (w_rec_yaw > 0.0f) ? ry_abs : ((w_rec_yaw < 0.0f) ? -ry_abs : 0.0f);
        }
        float spread_hip = wf[16];
        float base_spread = spread_hip + (wf[17] - spread_hip) * new_sights;
        if (bipod_active) base_spread *= K_BIPOD_SPREAD_SCALE;
        float spread_dec = fmaxf(w_spread - wf[19] * dt, base_spread);
        mid_spread = wants_switch ? base_spread : spread_dec;

        // --- Shot kick pack (_compute_shot_kick_pack) ---
        bool is_view_kick = (team == attacking_team);
        if (fired) {
            float base_sc = wf[22];
            float move_sc = wf[23];
            float stand_sc = wf[24];
            float crouch_sc = wf[25];
            float prone_sc = wf[26];
            float max_sc = wf[27];
            float bipod_sc = wf[28];

            float spd = sqrtf(vx * vx + vy * vy + vz * vz);
            float moving = clampf(spd / K_RECOIL_MOVE_FULL_SPEED, 0.0f, 1.0f);
            float leaning = clampf((fabsf(lean) - K_RECOIL_LEAN_DEAD) * K_RECOIL_LEAN_GAIN, 0.0f, 1.0f);
            float st_sc = (stance == K_STANCE_PRONE) ? prone_sc : ((stance == K_STANCE_CROUCH) ? crouch_sc : stand_sc);
            float sights_f = 1.0f - K_ADS_RECOIL_SCALE * new_sights;
            float bipod_f = bipod_active ? bipod_sc : 1.0f;
            float raw_sc = base_sc * (1.0f + (move_sc - 1.0f) * moving) * st_sc
                * (1.0f + (base_sc - 1.0f) * leaning) * sights_f * bipod_f;
            float rec_scale = clampf(raw_sc, 0.0f, max_sc);

            float punch_raw = wf[21];
            float kick_share = 1.0f;
            if (punch_raw >= 0.0f) {
                float psh = clampf(punch_raw, 0.0f, 1.0f);
                kick_share = is_view_kick ? (1.0f - psh) : psh;
            }
            float raw_pk = wf[13] * rec_scale * kick_share;
            float raw_yk = yaw_draw[idx] * wf[14] * rec_scale * kick_share;
            float roll_rad = (lean * K_LEAN_ROLL_MAX_DEG) * K_DEG2RAD;
            float cr = cosf(roll_rad), sr = sinf(roll_rad);
            kick_pitch = raw_pk * cr + raw_yk * sr;
            kick_yaw = raw_yk * cr - raw_pk * sr;
            kick_spread = wf[18] * rec_scale;
        }

        // --- Effective aim fwd & shot_dir ---
        float eff_yaw = is_view_kick ? yaw : (yaw + rec_yaw);
        float eff_pitch = is_view_kick ? pitch : (pitch + rec_pitch);
        float fdx, fdy, fdz;
        view_forward(eff_yaw, eff_pitch, fdx, fdy, fdz);
        if (fired) {
            float eff_sp = fmaxf(mid_spread, 0.0f);
            if (team != attacking_team) eff_sp *= wt_scalars[8];
            float sp_rad = atanf(eff_sp);
            float j0 = jitter_angles[idx * 2 + 0];
            float j1 = jitter_angles[idx * 2 + 1];
            view_forward(eff_yaw + (j0 * sp_rad) * K_RAD2DEG, eff_pitch + (j1 * sp_rad) * K_RAD2DEG, sdx, sdy, sdz);
        }

        // --- Spawn zone check (in_team_spawn_area) ---
        if (has_spawn_zones && (team != K_TEAM_NONE)) {
            const float* sz = spawn_zones + (b * 2 + ((team == attacking_team) ? 0 : 1)) * 4;
            float dx_s = px - sz[0], dy_s = py - sz[1], dz_s = pz - sz[2];
            float dist_s = sqrtf(dx_s * dx_s + dy_s * dy_s + dz_s * dz_s);
            in_spawn = (dist_s <= sz[3]);
        }

        bool crouch_ads = enable_sights && (stance == K_STANCE_CROUCH) && (new_sights > 0.0f);

        // Write weapon/view outputs that do not depend on hit resolution.
        out_yaw[idx] = (is_view_kick && fired) ? wrap_yawf(yaw + kick_yaw) : yaw;
        out_pitch[idx] = (is_view_kick && fired) ? clamp_pitchf(pitch + kick_pitch) : pitch;
        out_slot[idx] = new_slot;
        out_weapon_id[idx] = new_wid_raw;
        out_ammo_clip[idx] = new_clip;
        out_ammo_reserve[idx] = res_after;
        out_fire_cd[idx] = new_fire_cd;
        out_reload_timer[idx] = new_rel_timer;
        out_reload_elapsed[idx] = new_rel_elapsed;
        out_reload_kind[idx] = new_rel_kind;
        out_other_wid[idx] = new_other_wid;
        out_other_clip[idx] = new_other_clip;
        out_other_reserve[idx] = new_other_res;
        out_draw_timer[idx] = draw_timer;
        out_recoil_pitch[idx] = is_view_kick ? 0.0f : (rec_pitch + kick_pitch);
        out_recoil_yaw[idx] = is_view_kick ? 0.0f : (rec_yaw + kick_yaw);
        out_spread[idx] = mid_spread + kick_spread;
        out_sights_up[idx] = new_sights;
        out_bipod_deployed[idx] = bipod_active ? 1u : 0u;
        out_trigger_held[idx] = (valid_alive && act_fire) ? 1u : 0u;
        out_load_stop[idx] = new_load_stop ? 1u : 0u;
        out_racked[idx] = new_racked ? 1u : 0u;
        out_other_racked[idx] = new_other_racked ? 1u : 0u;
        out_uncocked[idx] = new_uncocked ? 1u : 0u;
        out_other_uncocked[idx] = new_other_uncocked ? 1u : 0u;
        out_swing_timer[idx] = new_swing_timer;
        out_melee_cd[idx] = new_melee_cd;
        out_fired[idx] = fired ? 1u : 0u;

        // Publish per-agent state into shared memory.
        s_px[tid] = px;
        s_py[tid] = py;
        s_pz[tid] = pz;
        s_ex[tid] = ex;
        s_ey[tid] = ey;
        s_ez[tid] = ez;
        s_fx[tid] = fdx;
        s_fy[tid] = fdy;
        s_fz[tid] = fdz;
        s_yaw[tid] = yaw;
        s_lean_sz[tid] = lean_sz;
        s_lean_hy[tid] = lean_hy;
        s_supp_inc[tid] = wf[20];
        s_area_idx[tid] = area_i;
        uint32_t sf = (static_cast<uint32_t>(static_cast<uint8_t>(stance)))
            | (static_cast<uint32_t>(static_cast<uint8_t>(team)) << 8)
            | (valid_alive ? SF_VALID_ALIVE : 0u)
            | (crouch_ads ? SF_CROUCH_ADS : 0u)
            | (in_spawn ? SF_IN_SPAWN : 0u)
            | (fired ? SF_FIRED : 0u)
            | ((motor_eye_h > 0.0f) ? SF_EYE_H_GT0 : 0u);
        s_flags[tid] = sf;
    } else {
        s_flags[tid] = 0u;
    }

    __syncthreads();

    // =========================================================================
    // STAGE 2: Per-shooter hit selection, BVH visibility, damage & breakables
    // =========================================================================
    int32_t my_dmg_tgt = -1;
    float my_dmg_val = 0.0f;
    bool my_bullet_hit = false;
    int32_t my_brk_k = -1;
    float my_brk_dmg = 0.0f;

    if (in_batch && (fired || melee_struck)) {
        const float* wf = wt_f32 + wid * K_WT_F32_COLS;

        if (fired) {
            bool has_body_hit = false;
            int32_t best_j = -1;
            float best_t = f_pos_inf();
            int32_t best_grp = K_GROUP_CHEST;
            float best_eye_dist = 0.0f;

            for (int32_t j = 0; j < num_agents; ++j) {
                if (j == a) continue;
                uint32_t tf = s_flags[lane_base + j];
                if ((tf & SF_VALID_ALIVE) == 0u) continue;
                int8_t tst = static_cast<int8_t>(tf & 0xffu);
                bool tcads = (tf & SF_CROUCH_ADS) != 0u;
                float hit_t;
                int32_t hit_grp;
                if (intersect_body_cylinders(
                        ex, ey, ez, sdx, sdy, sdz,
                        s_px[lane_base + j], s_py[lane_base + j], s_pz[lane_base + j],
                        tst, s_yaw[lane_base + j], s_lean_sz[lane_base + j], s_lean_hy[lane_base + j],
                        tcads, hit_t, hit_grp)) {
                    if (!has_body_hit || (hit_t < best_t)) {
                        has_body_hit = true;
                        best_t = hit_t;
                        best_j = j;
                        best_grp = hit_grp;
                        float dex = s_ex[lane_base + j] - ex;
                        float dey = s_ey[lane_base + j] - ey;
                        float dez = s_ez[lane_base + j] - ez;
                        best_eye_dist = sqrtf(dex * dex + dey * dey + dez * dez);
                    }
                }
            }

            if (has_body_hit) {
                bool blocked = bvh_segment_blocked(
                    bvh_bmin, bvh_bmax, bvh_miss_next, bvh_leaf_idx, bvh_leaf_v0, bvh_leaf_e1, bvh_leaf_e2,
                    bvh_origin, num_bvh_nodes,
                    ex, ey, ez,
                    ex + sdx * best_t, ey + sdy * best_t, ez + sdz * best_t
                );
                if (!blocked) {
                    my_bullet_hit = true;
                    my_dmg_tgt = best_j;

                    // Compute bullet damage with falloff, hitgroup, armour, door/crate pen, defender & FF scaling.
                    float raw_dist_dmg = distance_falloff(best_eye_dist, wf[5], wf[6], wf[7], wf[8]);
                    float hg_mult = (best_grp == K_GROUP_HEAD) ? wf[10] : ((best_grp == K_GROUP_LIMB) ? wf[11] : wf[9]);
                    float target_loss = has_agent_armour ? agent_armour_loss[b * num_agents + best_j] : wt_scalars[0];
                    float pen_power = wf[12];
                    float arm_hg = (best_grp == K_GROUP_HEAD) ? wt_scalars[2]
                        : ((best_grp == K_GROUP_LIMB) ? wt_scalars[3] : wt_scalars[1]);
                    float armour_factor = (target_loss > 0.0f)
                        ? ((pen_power > target_loss) ? (arm_hg * wt_scalars[4]) : 0.0f)
                        : 1.0f;
                    float raw_dmg = raw_dist_dmg * hg_mult * armour_factor;

                    // Dynamic obstacle penetration attenuation.
                    if (num_doors > 0) {
                        int32_t d_flag_base = b * num_doors;
                        int32_t d_bnd_base = doors_batched ? d_flag_base : 0;
                        for (int32_t d = 0; d < num_doors; ++d) {
                            if (door_blocking[d_flag_base + d] == 0u) continue;
                            float dt_hit;
                            if (ray_hits_aabb_f(
                                    ex, ey, ez, sdx, sdy, sdz, best_t,
                                    door_bounds + (d_bnd_base + d) * 6, dt_hit)) {
                                raw_dmg *= K_CLOSED_DOOR_SCALE;
                                break;
                            }
                        }
                    }
                    if (num_breakables > 0) {
                        int32_t k_flag_base = b * num_breakables;
                        int32_t k_bnd_base = breakables_batched ? k_flag_base : 0;
                        for (int32_t k = 0; k < num_breakables; ++k) {
                            if (brk_intact[k_flag_base + k] == 0u) continue;
                            if (brk_kind[k_bnd_base + k] != K_BREAKABLE_CRATE) continue;
                            float kt_hit;
                            if (ray_hits_aabb_f(
                                    ex, ey, ez, sdx, sdy, sdz, best_t,
                                    brk_bounds + (k_bnd_base + k) * 6, kt_hit)) {
                                raw_dmg *= K_INTACT_CRATE_SCALE;
                                break;
                            }
                        }
                    }

                    if (team != attacking_team) {
                        raw_dmg *= wt_scalars[7];
                    }
                    uint32_t tf = s_flags[lane_base + best_j];
                    int8_t t_team = static_cast<int8_t>((tf >> 8) & 0xffu);
                    bool same_team = (team == t_team) && (team != K_TEAM_NONE);
                    bool either_spawn = in_spawn || ((tf & SF_IN_SPAWN) != 0u);
                    float ff_sc = either_spawn ? wt_scalars[6] : wt_scalars[5];
                    float scaled = same_team ? (raw_dmg * ff_sc) : raw_dmg;
                    my_dmg_val = engine_health_taken(scaled);
                }
            }

            // Breakable damage along fired ray.
            if (has_breakables_out && num_breakables > 0) {
                float max_ray_d = my_bullet_hit ? best_t : K_MAX_BALLISTIC_RANGE;
                int32_t k_flag_base = b * num_breakables;
                int32_t k_bnd_base = breakables_batched ? k_flag_base : 0;
                float best_kt = f_pos_inf();
                int32_t best_k = -1;
                for (int32_t k = 0; k < num_breakables; ++k) {
                    if (brk_intact[k_flag_base + k] == 0u) continue;
                    float kt_hit;
                    if (ray_hits_aabb_f(
                            ex, ey, ez, sdx, sdy, sdz, max_ray_d,
                            brk_bounds + (k_bnd_base + k) * 6, kt_hit)) {
                        if (best_k < 0 || kt_hit < best_kt) {
                            best_kt = kt_hit;
                            best_k = k;
                        }
                    }
                }
                if (best_k >= 0) {
                    my_brk_k = best_k;
                    my_brk_dmg = distance_falloff(best_kt, wf[5], wf[6], wf[7], wf[8]);
                }
            }
        } else {
            // melee_struck == true
            float base_mr = has_per_agent_melee ? melee_params[idx * 3 + 2] : K_KNIFE_THEATER_RANGE;
            bool att_crouch = (stance == K_STANCE_CROUCH);
            bool att_stand = (stance == K_STANCE_STAND);

            bool has_cand = false;
            int32_t best_j = -1;
            float best_d = f_pos_inf();
            float best_tx = 0.0f, best_ty = 0.0f, best_tz = 0.0f;

            for (int32_t j = 0; j < num_agents; ++j) {
                if (j == a) continue;
                uint32_t tf = s_flags[lane_base + j];
                if ((tf & SF_VALID_ALIVE) == 0u) continue;
                int8_t tst = static_cast<int8_t>(tf & 0xffu);
                float tpx = s_px[lane_base + j];
                float tpy = s_py[lane_base + j];
                float tpz = s_pz[lane_base + j];
                float body_h = (tst == K_STANCE_PRONE) ? K_BODY_H_PRONE
                    : ((tst == K_STANCE_CROUCH) ? K_BODY_H_CROUCH : K_BODY_H_STAND);
                float tz = clampf(ez, tpz, tpz + body_h);
                float to_x = tpx - ex, to_y = tpy - ey, to_z = tz - ez;
                float dist = sqrtf(to_x * to_x + to_y * to_y + to_z * to_z);

                float reach = base_mr + ((att_crouch && (tst == K_STANCE_STAND))
                    ? K_KNIFE_CROUCH_STAND_OFF
                    : (att_stand ? K_KNIFE_STAND_OFF : K_KNIFE_PRONE_OFF));
                if (dist > reach) continue;

                float cos_ang = (mfx * to_x + mfy * to_y + mfz * to_z) / fmaxf(dist, 1e-6f);
                if (dist > 1e-4f && cos_ang < K_KNIFE_COS_MIN) continue;

                // Dynamic obstacle blocking for melee.
                bool obst_blk = false;
                float inv_d = 1.0f / fmaxf(dist, 1e-6f);
                float mdx = to_x * inv_d, mdy = to_y * inv_d, mdz = to_z * inv_d;
                if (num_doors > 0) {
                    int32_t d_flag_base = b * num_doors;
                    int32_t d_bnd_base = doors_batched ? d_flag_base : 0;
                    for (int32_t d = 0; d < num_doors; ++d) {
                        if (door_blocking[d_flag_base + d] == 0u) continue;
                        float tmp_t;
                        if (ray_hits_aabb_f(
                                ex, ey, ez, mdx, mdy, mdz, dist,
                                door_bounds + (d_bnd_base + d) * 6, tmp_t)) {
                            obst_blk = true;
                            break;
                        }
                    }
                }
                if (!obst_blk && num_breakables > 0) {
                    int32_t k_flag_base = b * num_breakables;
                    int32_t k_bnd_base = breakables_batched ? k_flag_base : 0;
                    for (int32_t k = 0; k < num_breakables; ++k) {
                        if (brk_intact[k_flag_base + k] == 0u) continue;
                        float tmp_t;
                        if (ray_hits_aabb_f(
                                ex, ey, ez, mdx, mdy, mdz, dist,
                                brk_bounds + (k_bnd_base + k) * 6, tmp_t)) {
                            obst_blk = true;
                            break;
                        }
                    }
                }
                if (obst_blk) continue;

                if (!has_cand || (dist < best_d)) {
                    has_cand = true;
                    best_d = dist;
                    best_j = j;
                    best_tx = tpx;
                    best_ty = tpy;
                    best_tz = tz;
                }
            }

            if (has_cand) {
                bool blocked = bvh_segment_blocked(
                    bvh_bmin, bvh_bmax, bvh_miss_next, bvh_leaf_idx, bvh_leaf_v0, bvh_leaf_e1, bvh_leaf_e2,
                    bvh_origin, num_bvh_nodes,
                    ex, ey, ez, best_tx, best_ty, best_tz
                );
                if (!blocked) {
                    my_dmg_tgt = best_j;
                    float vy_rad = s_yaw[lane_base + best_j] * K_DEG2RAD;
                    float a2v_x = s_px[lane_base + best_j] - s_px[tid];
                    float a2v_y = s_py[lane_base + best_j] - s_py[tid];
                    bool is_backstab = (cosf(vy_rad) * a2v_x + sinf(vy_rad) * a2v_y) > 0.0f;
                    float f_dmg = has_per_agent_melee ? melee_params[idx * 3 + 0] : K_KNIFE_DAMAGE_FRONT;
                    float b_bon = has_per_agent_melee ? melee_params[idx * 3 + 1] : K_KNIFE_DAMAGE_BEHIND;
                    float raw_m = is_backstab ? (f_dmg + b_bon) : f_dmg;
                    uint32_t tf = s_flags[lane_base + best_j];
                    int8_t t_team = static_cast<int8_t>((tf >> 8) & 0xffu);
                    bool same_team = (team == t_team) && (team != K_TEAM_NONE);
                    bool either_spawn = in_spawn || ((tf & SF_IN_SPAWN) != 0u);
                    float ff_sc = either_spawn ? wt_scalars[6] : wt_scalars[5];
                    float scaled = same_team ? (raw_m * ff_sc) : raw_m;
                    my_dmg_val = engine_health_taken(scaled);
                }
            }
        }
    }

    s_dmg_tgt[tid] = my_dmg_tgt;
    s_dmg_val[tid] = my_dmg_val;
    s_brk_k[tid] = my_brk_k;
    s_brk_dmg[tid] = my_brk_dmg;
    if (my_bullet_hit) {
        s_flags[tid] |= SF_BULLET_HIT;
    }

    __syncthreads();

    // =========================================================================
    // STAGE 3: Per-victim damage/suppression accumulation & health/alive update
    // =========================================================================
    if (in_batch) {
        float dmg_taken = 0.0f;
        float max_dmg = 0.0f;
        int32_t best_killer = -1;
        float supp_sum = 0.0f;

        uint32_t my_f = s_flags[tid];
        float my_sight_ez = ez + (((my_f & SF_EYE_H_GT0) == 0u && stance == K_STANCE_PRONE)
            ? (K_SIGHT_EYE_PRONE - K_DEFAULT_EYE_PRONE) : 0.0f);
        int32_t my_area = s_area_idx[tid];
        float my_px = s_px[tid];
        float my_py = s_py[tid];

        for (int32_t i = 0; i < num_agents; ++i) {
            if (i == a) continue;
            int32_t s_tid = lane_base + i;
            int32_t dtgt = s_dmg_tgt[s_tid];
            uint32_t sf_i = s_flags[s_tid];
            bool s_fired = (sf_i & SF_FIRED) != 0u;
            if (dtgt != a && !s_fired) continue;

            if (dtgt == a) {
                float d = s_dmg_val[s_tid];
                dmg_taken += d;
                if (d > max_dmg) {
                    max_dmg = d;
                    best_killer = i;
                }
            }

            if (s_fired && valid_alive) {
                int8_t s_team = static_cast<int8_t>((sf_i >> 8) & 0xffu);
                bool same_team = (s_team == team) && (s_team != K_TEAM_NONE);
                if (!same_team) {
                    bool is_direct_bullet = (dtgt == a) && ((sf_i & SF_BULLET_HIT) != 0u);
                    if (is_direct_bullet) {
                        supp_sum += s_supp_inc[s_tid];
                    } else {
                        float dx = ex - s_ex[s_tid];
                        float dy = ey - s_ey[s_tid];
                        float dz = ez - s_ez[s_tid];
                        float fxi = s_fx[s_tid], fyi = s_fy[s_tid], fzi = s_fz[s_tid];
                        float proj = clampf(dx * fxi + dy * fyi + dz * fzi, 0.0f, K_MAX_BALLISTIC_RANGE);
                        float px_r = dx - proj * fxi;
                        float py_r = dy - proj * fyi;
                        float pz_r = dz - proj * fzi;
                        float perp_sq = px_r * px_r + py_r * py_r + pz_r * pz_r;
                        if (perp_sq <= K_NEAR_MISS_R2) {
                            bool vis = lookup_area_sight_ij(
                                sight_table, area_rects, sight_mode, area_cap, sight_grid_g,
                                area_rects_batched, b, s_area_idx[s_tid], my_area, my_px, my_py
                            );
                            if (vis) {
                                int8_t s_st = static_cast<int8_t>(sf_i & 0xffu);
                                bool prone_def = ((sf_i & SF_EYE_H_GT0) == 0u) && (s_st == K_STANCE_PRONE);
                                float src_sight_ez = s_ez[s_tid]
                                    + (prone_def ? (K_SIGHT_EYE_PRONE - K_DEFAULT_EYE_PRONE) : 0.0f);
                                bool blk = bvh_segment_blocked(
                                    bvh_bmin, bvh_bmax, bvh_miss_next, bvh_leaf_idx,
                                    bvh_leaf_v0, bvh_leaf_e1, bvh_leaf_e2, bvh_origin, num_bvh_nodes,
                                    s_ex[s_tid], s_ey[s_tid], src_sight_ez,
                                    ex, ey, my_sight_ez
                                );
                                if (!blk) {
                                    supp_sum += s_supp_inc[s_tid] * fmaxf(1.0f - perp_sq / K_NEAR_MISS_R2, 0.0f);
                                }
                            }
                        }
                    }
                }
            }
        }

        float old_h = in_health[idx];
        float new_h = valid_alive ? clampf(old_h - dmg_taken, 0.0f, K_FULL_HEALTH) : (active_mask ? old_h : 0.0f);
        bool died = valid_alive && (new_h <= 0.0f);
        bool new_alive = alive && !died;

        float stam = in_stamina[idx];
        if (enable_stamina) {
            float stam_loss = valid_alive ? (fmaxf(dmg_taken, 0.0f) * K_DAMAGE_TAKE_FRAC) : 0.0f;
            stam = fmaxf(stam - stam_loss, 0.0f);
        }

        out_health[idx] = new_h;
        out_alive[idx] = new_alive ? 1u : 0u;
        out_stamina[idx] = stam;
        out_damage_taken[idx] = dmg_taken;
        out_deaths[idx] = died ? 1 : 0;
        out_suppression_added[idx] = fminf(supp_sum, K_MAX_SUPP_LEVEL);

        s_killer[tid] = (died && (max_dmg > 0.0f)) ? best_killer : -1;

        // Deterministic breakable damage accumulation across shooters in this lane.
        if (has_breakables_out && num_breakables > 0) {
            for (int32_t k = a; k < num_breakables; k += num_agents) {
                float k_sum = 0.0f;
                for (int32_t s = 0; s < num_agents; ++s) {
                    if (s_brk_k[lane_base + s] == k) {
                        k_sum += s_brk_dmg[lane_base + s];
                    }
                }
                out_breakable_damage[b * num_breakables + k] = k_sum;
            }
        }
    } else {
        s_killer[tid] = -1;
    }

    __syncthreads();

    // =========================================================================
    // STAGE 4: O(1) shooter damage/kill attribution
    // =========================================================================
    if (in_batch) {
        float dmg_dealt = 0.0f;
        float team_dmg = 0.0f;
        int32_t kills = 0;
        int32_t team_kills = 0;
        if (my_dmg_tgt >= 0) {
            uint32_t tf = s_flags[lane_base + my_dmg_tgt];
            int8_t t_team = static_cast<int8_t>((tf >> 8) & 0xffu);
            bool is_same = (team == t_team) && (team != K_TEAM_NONE);
            bool is_enemy = (team != t_team) && (team != K_TEAM_NONE) && (t_team != K_TEAM_NONE);
            if (is_enemy) dmg_dealt = my_dmg_val;
            if (is_same) team_dmg = my_dmg_val;
            if (s_killer[lane_base + my_dmg_tgt] == a) {
                if (is_enemy) kills = 1;
                if (is_same) team_kills = 1;
            }
        }
        out_damage_dealt[idx] = dmg_dealt;
        out_team_damage[idx] = team_dmg;
        out_kills[idx] = kills;
        out_team_kills[idx] = team_kills;
    }
}
"""


def _build_kernel_source() -> str:
    return _CUDA_TYPEDEFS + _build_constants_header() + _CUDA_BALLISTICS_BODY


_KERNEL_SOURCE_CACHE: list[str] = []


def get_cuda_ballistics_source() -> str:
    """Return the full NVRTC CUDA C++ source for ``cuda_ballistics_step_kernel``."""
    if not _KERNEL_SOURCE_CACHE:
        _KERNEL_SOURCE_CACHE.append(_build_kernel_source())
    return _KERNEL_SOURCE_CACHE[0]


def supports_cuda_ballistics(tables: SimStaticTables | None, num_agents: int) -> bool:
    """Return ``True`` when ``tables`` and ``num_agents`` are eligible for the fused CUDA ballistics kernel."""
    if num_agents <= 0 or num_agents > MAX_CUDA_BALLISTICS_AGENTS:
        return False
    if tables is None or tables.sight_bvh is None or int(tables.sight_bvh.bmin.shape[0]) <= 0:
        return False
    return not (tables.sight_table is not None and tables.sight_table.ndim not in (2, 3, 4, 5))


def _pack_wt_f32(wt: Any) -> jax.Array:
    """Pack all per-weapon float32 columns into ``float32[W, 43]``."""
    from mapgen.sim.core import ballistics as bal  # noqa: PLC0415

    w_n = int(wt.clip_size.shape[0])
    zeros = jnp.zeros((w_n,), dtype=jnp.float32)
    ones = jnp.ones((w_n,), dtype=jnp.float32)

    def _opt(arr: jax.Array | None, default: jax.Array | float) -> jax.Array:
        if arr is None:
            return jnp.full((w_n,), float(default), dtype=jnp.float32) if isinstance(default, (int, float)) else default
        return arr.astype(jnp.float32)

    draw_t = wt.draw_time.astype(jnp.float32)
    put_away_t = _opt(wt.put_away_time, zeros)
    rel_tac = wt.reload_time_tactical.astype(jnp.float32)
    gap_tac = _opt(wt.reload_fire_gap_tactical, zeros)
    return jnp.stack(
        [
            wt.fire_interval.astype(jnp.float32),  # 0
            rel_tac,  # 1
            wt.reload_time_dry.astype(jnp.float32),  # 2
            draw_t,  # 3
            wt.sights_time.astype(jnp.float32),  # 4
            wt.base_damage.astype(jnp.float32),  # 5
            wt.min_damage.astype(jnp.float32),  # 6
            wt.falloff_start.astype(jnp.float32),  # 7
            wt.falloff_end.astype(jnp.float32),  # 8
            wt.hitgroup_mult[:, 0].astype(jnp.float32),  # 9
            wt.hitgroup_mult[:, 1].astype(jnp.float32),  # 10
            wt.hitgroup_mult[:, 2].astype(jnp.float32),  # 11
            wt.penetration_power.astype(jnp.float32),  # 12
            wt.recoil_pitch_per_shot.astype(jnp.float32),  # 13
            wt.recoil_yaw_per_shot.astype(jnp.float32),  # 14
            wt.recoil_recover_rate.astype(jnp.float32),  # 15
            wt.spread_hip.astype(jnp.float32),  # 16
            wt.spread_ads.astype(jnp.float32),  # 17
            wt.spread_per_shot.astype(jnp.float32),  # 18
            wt.spread_recover_rate.astype(jnp.float32),  # 19
            wt.suppression_increment.astype(jnp.float32),  # 20
            _opt(wt.recoil_aim_punch, -1.0),  # 21 (-1 sentinel for None -> kick_share=1)
            _opt(wt.recoil_base_scale, ones),  # 22
            _opt(wt.recoil_move_scale, ones),  # 23
            _opt(wt.recoil_stand_scale, ones),  # 24
            _opt(wt.recoil_crouch_scale, bal._CROUCH_RECOIL_SCALE),  # 25
            _opt(wt.recoil_prone_scale, bal._PRONE_RECOIL_SCALE),  # 26
            _opt(wt.recoil_max_scale, bal._DEFAULT_RECOIL_MAX_SCALE),  # 27
            _opt(wt.recoil_bipod_scale, bal._BIPOD_RECOIL_SCALE),  # 28
            put_away_t,  # 29
            _opt(wt.first_draw_time, draw_t),  # 30
            _opt(wt.put_away_empty_time, put_away_t),  # 31
            _opt(wt.draw_empty_time, draw_t),  # 32
            gap_tac,  # 33
            _opt(wt.reload_fire_gap_dry, zeros),  # 34
            _opt(wt.reload_time_low_ammo, rel_tac),  # 35
            _opt(wt.reload_fire_gap_low_ammo, gap_tac),  # 36
            _opt(wt.reload_first_round, zeros),  # 37
            _opt(wt.reload_per_round, zeros),  # 38
            _opt(wt.reload_finish, zeros),  # 39
            _opt(wt.reload_interrupt, zeros),  # 40
            _opt(wt.reload_clip_next, zeros),  # 41
            _opt(wt.cocking_time, zeros),  # 42
        ],
        axis=-1,
    )


def _pack_wt_i32(wt: Any) -> jax.Array:
    """Pack per-weapon int32 fields and boolean flags into ``int32[W, 4]``."""
    w_n = int(wt.clip_size.shape[0])
    ones_i = jnp.ones((w_n,), dtype=jnp.int32)
    zeros_i = jnp.zeros((w_n,), dtype=jnp.int32)
    closed_bolt = ones_i if wt.closed_bolt is None else wt.closed_bolt.astype(jnp.int32)
    single_round = zeros_i if wt.single_round is None else wt.single_round.astype(jnp.int32)
    can_crawl = zeros_i if wt.can_reload_crawl is None else wt.can_reload_crawl.astype(jnp.int32)
    can_sprint = ones_i if wt.can_reload_sprint is None else wt.can_reload_sprint.astype(jnp.int32)
    can_jump = zeros_i if wt.can_reload_jump is None else wt.can_reload_jump.astype(jnp.int32)
    clip_whole = zeros_i if wt.reload_clip_whole is None else wt.reload_clip_whole.astype(jnp.int32)
    flags = (
        (closed_bolt & 1)
        | ((single_round & 1) << 1)
        | ((can_crawl & 1) << 2)
        | ((can_sprint & 1) << 3)
        | ((can_jump & 1) << 4)
        | ((clip_whole & 1) << 5)
    )
    low_cnt = (
        jnp.full((w_n,), -1, dtype=jnp.int32)
        if wt.reload_low_ammo_count is None
        else wt.reload_low_ammo_count.astype(jnp.int32)
    )
    clip_load = zeros_i if wt.reload_clip_load is None else wt.reload_clip_load.astype(jnp.int32)
    return jnp.stack([wt.clip_size.astype(jnp.int32), low_cnt, clip_load, flags], axis=-1)


def _pack_wt_scalars(wt: Any) -> jax.Array:
    """Pack global/scalar ballistics parameters into ``float32[12]``."""
    from mapgen.sim.core import ballistics as bal  # noqa: PLC0415

    spawn_ff = (
        jnp.float32(bal.DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE)
        if wt.friendly_fire_spawn_scale is None
        else jnp.asarray(wt.friendly_fire_spawn_scale, dtype=jnp.float32)
    )
    def_dmg = (
        jnp.float32(1.0)
        if wt.defender_damage_scale is None
        else jnp.asarray(wt.defender_damage_scale, dtype=jnp.float32)
    )
    def_sp = (
        jnp.float32(1.0)
        if wt.defender_spread_scale is None
        else jnp.asarray(wt.defender_spread_scale, dtype=jnp.float32)
    )
    bot_rate = (
        jnp.float32(BOT_DRAW_RATE)
        if wt.coop_bot_draw_rate is None
        else jnp.maximum(jnp.asarray(wt.coop_bot_draw_rate, dtype=jnp.float32), jnp.float32(1e-6))
    )
    melee_pa = (
        jnp.float32(0.0) if wt.melee_put_away_time is None else jnp.asarray(wt.melee_put_away_time, dtype=jnp.float32)
    )
    melee_dr = (
        jnp.float32(bal.KNIFE_DRAW_TIME)
        if wt.melee_draw_time is None
        else jnp.asarray(wt.melee_draw_time, dtype=jnp.float32)
    )
    return jnp.stack(
        [
            jnp.asarray(wt.armour_loss, dtype=jnp.float32).reshape(()),
            wt.armour_hitgroup_mult[0].astype(jnp.float32),
            wt.armour_hitgroup_mult[1].astype(jnp.float32),
            wt.armour_hitgroup_mult[2].astype(jnp.float32),
            jnp.asarray(wt.armour_pen_damage_scale, dtype=jnp.float32).reshape(()),
            jnp.asarray(wt.friendly_fire_scale, dtype=jnp.float32).reshape(()),
            spawn_ff.reshape(()),
            def_dmg.reshape(()),
            def_sp.reshape(()),
            bot_rate.reshape(()),
            melee_pa.reshape(()),
            melee_dr.reshape(()),
        ]
    )


def _prepare_spawn_zones_buf(
    tables: SimStaticTables,
    stage_idx: jax.Array | None,
    batch_size: int,
) -> tuple[bool, jax.Array]:
    """Slice ``tables.spawn_zones`` for the active stage into ``float32[B, 2, 4]``."""
    spawns = tables.spawn_zones
    if spawns is None or spawns.ndim < 3 or int(spawns.shape[-3]) == 0:
        return False, jnp.zeros((1,), dtype=jnp.float32)
    num_stages = int(spawns.shape[-3])
    stage_vec = (
        jnp.zeros((batch_size,), dtype=jnp.int32)
        if stage_idx is None
        else jnp.broadcast_to(jnp.asarray(stage_idx, dtype=jnp.int32), (batch_size,))
    )
    safe_stage = jnp.clip(stage_vec, 0, num_stages - 1)
    pair = spawns[jnp.arange(batch_size, dtype=jnp.int32), safe_stage] if spawns.ndim == 4 else spawns[safe_stage]
    if int(pair.shape[-1]) >= 4:
        out = pair[:, :2, :4].astype(jnp.float32)
    else:
        radii = jnp.full((batch_size, 2, 1), DEFAULT_SPAWN_ZONE_RADIUS, dtype=jnp.float32)
        out = jnp.concatenate([pair[:, :2, :3].astype(jnp.float32), radii], axis=-1)
    return True, out.reshape(batch_size * 2 * 4)


def _prepare_sight_table_buf(tables: SimStaticTables) -> tuple[int, int, int, bool, jax.Array, jax.Array]:
    """Return ``(sight_mode, area_cap, sight_grid_g, rects_batched, sight_u8, area_rects_f32)``."""
    st = tables.sight_table
    if st is None:
        return 0, 1, 1, False, jnp.zeros((1,), dtype=jnp.uint8), jnp.zeros((1,), dtype=jnp.float32)
    area_cap = int(tables.area_centers.shape[-2])
    if is_packed_sight_table(st):
        row_bytes = int(st.shape[-1])
        mode = 5 if st.ndim == 2 else 6
        return mode, area_cap, row_bytes, False, st.reshape(-1), jnp.zeros((1,), dtype=jnp.float32)
    if st.ndim == 2:
        return 1, area_cap, 1, False, st.astype(jnp.uint8).reshape(-1), jnp.zeros((1,), dtype=jnp.float32)
    if st.ndim == 3:
        return 2, area_cap, 1, False, st.astype(jnp.uint8).reshape(-1), jnp.zeros((1,), dtype=jnp.float32)
    grid_g = int(st.shape[-1])
    mode = 3 if st.ndim == 4 else 4
    rects_batched = tables.area_rects.ndim == 3
    return (
        mode,
        area_cap,
        grid_g,
        rects_batched,
        st.astype(jnp.uint8).reshape(-1),
        tables.area_rects.astype(jnp.float32).reshape(-1),
    )


def _pack_in_flags(
    agents: AgentState,
    action: Any,
    wt: Any,
    will_start_throw: jax.Array | None,
    total_agents: int,
) -> jax.Array:
    """Pack all per-agent boolean inputs into ``uint32[B * A]``."""
    w = agents.weapon
    ba = agents.alive.shape
    will_thr = (
        jnp.zeros(ba, dtype=jnp.bool_)
        if will_start_throw is None
        else jnp.broadcast_to(jnp.asarray(will_start_throw, dtype=jnp.bool_), ba)
    )
    has_mel = (
        jnp.ones(ba, dtype=jnp.bool_)
        if wt.has_melee is None
        else jnp.broadcast_to(jnp.asarray(wt.has_melee, dtype=jnp.bool_), ba)
    )
    u32 = jnp.uint32
    flags = (
        agents.alive.astype(u32)
        | (agents.active_mask.astype(u32) << u32(1))
        | (agents.on_ground.astype(u32) << u32(2))
        | (agents.on_ladder.astype(u32) << u32(3))
        | (w.bipod_deployed.astype(u32) << u32(4))
        | (w.load_stop.astype(u32) << u32(5))
        | (w.racked.astype(u32) << u32(6))
        | (w.other_slot_racked.astype(u32) << u32(7))
        | (w.uncocked.astype(u32) << u32(8))
        | (w.other_slot_uncocked.astype(u32) << u32(9))
        | (action.fire.astype(u32) << u32(10))
        | (action.reload.astype(u32) << u32(11))
        | (action.sights_up.astype(u32) << u32(12))
        | (will_thr.astype(u32) << u32(13))
        | (has_mel.astype(u32) << u32(14))
    )
    return flags.reshape(total_agents)


def _output_specs(
    batch_size: int,
    total_agents: int,
    max_mags: int,
    num_breakables: int,
    has_breakables_out: bool,
) -> tuple[jax.ShapeDtypeStruct, ...]:
    f32 = jax.ShapeDtypeStruct((total_agents,), jnp.float32)
    i8 = jax.ShapeDtypeStruct((total_agents,), jnp.int8)
    u8 = jax.ShapeDtypeStruct((total_agents,), jnp.uint8)
    i16 = jax.ShapeDtypeStruct((total_agents,), jnp.int16)
    i16_m = jax.ShapeDtypeStruct((total_agents, max_mags), jnp.int16)
    i32 = jax.ShapeDtypeStruct((total_agents,), jnp.int32)
    brk_spec = jax.ShapeDtypeStruct((batch_size, num_breakables) if has_breakables_out else (1,), jnp.float32)
    return (
        f32,  # 0: out_yaw
        f32,  # 1: out_pitch
        f32,  # 2: out_health
        u8,  # 3: out_alive
        f32,  # 4: out_stamina
        i8,  # 5: out_slot
        i32,  # 6: out_weapon_id
        i16,  # 7: out_ammo_clip
        i16,  # 8: out_ammo_reserve
        i16_m,  # 9: out_spare_mags
        f32,  # 10: out_fire_cd
        f32,  # 11: out_reload_timer
        f32,  # 12: out_reload_elapsed
        i8,  # 13: out_reload_kind
        i32,  # 14: out_other_wid
        i16,  # 15: out_other_clip
        i16,  # 16: out_other_reserve
        i16_m,  # 17: out_other_spare_mags
        f32,  # 18: out_draw_timer
        f32,  # 19: out_recoil_pitch
        f32,  # 20: out_recoil_yaw
        f32,  # 21: out_spread
        f32,  # 22: out_sights_up
        u8,  # 23: out_bipod_deployed
        u8,  # 24: out_trigger_held
        u8,  # 25: out_load_stop
        u8,  # 26: out_racked
        u8,  # 27: out_other_racked
        u8,  # 28: out_uncocked
        u8,  # 29: out_other_uncocked
        f32,  # 30: out_swing_timer
        f32,  # 31: out_melee_cd
        f32,  # 32: out_damage_dealt
        f32,  # 33: out_damage_taken
        f32,  # 34: out_team_damage
        i32,  # 35: out_kills
        i32,  # 36: out_team_kills
        i32,  # 37: out_deaths
        f32,  # 38: out_suppression_added
        u8,  # 39: out_fired
        brk_spec,  # 40: out_breakable_damage
    )


def _prepare_melee_params_buf(
    wt: Any,
    batch_size: int,
    num_agents: int,
    total_agents: int,
) -> tuple[bool, jax.Array]:
    """Pack per-agent ``(melee_damage, melee_behind_bonus, melee_range)`` when overridden."""
    from mapgen.sim.core import ballistics as bal  # noqa: PLC0415

    has_per_agent_melee = wt.melee_damage is not None or wt.melee_behind_bonus is not None or wt.melee_range is not None
    if not has_per_agent_melee:
        return False, jnp.zeros((1,), dtype=jnp.float32)
    ba = (batch_size, num_agents)
    m_dmg = (
        jnp.full(ba, bal.KNIFE_DAMAGE_FRONT, dtype=jnp.float32)
        if wt.melee_damage is None
        else jnp.broadcast_to(jnp.asarray(wt.melee_damage, dtype=jnp.float32), ba)
    )
    m_bon = (
        jnp.full(ba, bal.KNIFE_DAMAGE_BEHIND_BONUS, dtype=jnp.float32)
        if wt.melee_behind_bonus is None
        else jnp.broadcast_to(jnp.asarray(wt.melee_behind_bonus, dtype=jnp.float32), ba)
    )
    m_rng = (
        jnp.full(ba, bal.KNIFE_THEATER_RANGE, dtype=jnp.float32)
        if wt.melee_range is None
        else jnp.broadcast_to(jnp.asarray(wt.melee_range, dtype=jnp.float32), ba)
    )
    return True, jnp.stack([m_dmg, m_bon, m_rng], axis=-1).reshape(total_agents, 3)


def _unpack_combat_out(
    agents: AgentState,
    outs: tuple[jax.Array, ...],
    *,
    batch_size: int,
    num_agents: int,
    max_mags: int,
    has_breakables_out: bool,
) -> Any:
    """Reconstruct ``CombatStepOut`` from flat FFI output buffers."""
    from mapgen.sim.core import ballistics as bal  # noqa: PLC0415

    ba = (batch_size, num_agents)
    bam = (batch_size, num_agents, max_mags)
    new_weapon = agents.weapon._replace(
        slot=outs[5].reshape(ba),
        weapon_id=outs[6].reshape(ba),
        ammo_in_clip=outs[7].reshape(ba),
        ammo_reserve=outs[8].reshape(ba),
        spare_mags=outs[9].reshape(bam),
        fire_cooldown=outs[10].reshape(ba),
        reload_timer=outs[11].reshape(ba),
        reload_elapsed=outs[12].reshape(ba),
        reload_kind=outs[13].reshape(ba),
        other_slot_weapon_id=outs[14].reshape(ba),
        other_slot_clip=outs[15].reshape(ba),
        other_slot_reserve=outs[16].reshape(ba),
        other_slot_spare_mags=outs[17].reshape(bam),
        draw_timer=outs[18].reshape(ba),
        recoil_pitch=outs[19].reshape(ba),
        recoil_yaw=outs[20].reshape(ba),
        spread=outs[21].reshape(ba),
        sights_up=outs[22].reshape(ba),
        bipod_deployed=(outs[23] != jnp.uint8(0)).reshape(ba),
        trigger_held=(outs[24] != jnp.uint8(0)).reshape(ba),
        load_stop=(outs[25] != jnp.uint8(0)).reshape(ba),
        racked=(outs[26] != jnp.uint8(0)).reshape(ba),
        other_slot_racked=(outs[27] != jnp.uint8(0)).reshape(ba),
        uncocked=(outs[28] != jnp.uint8(0)).reshape(ba),
        other_slot_uncocked=(outs[29] != jnp.uint8(0)).reshape(ba),
        swing_timer=outs[30].reshape(ba),
        melee_cooldown=outs[31].reshape(ba),
    )
    new_agents = agents._replace(
        yaw=outs[0].reshape(ba),
        pitch=outs[1].reshape(ba),
        health=outs[2].reshape(ba),
        alive=(outs[3] != jnp.uint8(0)).reshape(ba),
        stamina=outs[4].reshape(ba),
        weapon=new_weapon,
    )
    return bal.CombatStepOut(
        agents=new_agents,
        damage_dealt=outs[32].reshape(ba),
        damage_taken=outs[33].reshape(ba),
        team_damage=outs[34].reshape(ba),
        kills=outs[35].reshape(ba),
        team_kills=outs[36].reshape(ba),
        deaths=outs[37].reshape(ba),
        suppression_added=outs[38].reshape(ba),
        fired=(outs[39] != jnp.uint8(0)).reshape(ba),
        breakable_damage=outs[40] if has_breakables_out else None,
    )


def cuda_ballistics_step(
    key: jax.Array,
    agents: AgentState,
    action: Any,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    wt: Any,
    world: WorldDynamicState | None = None,
    attacking_team: int = TEAM_SECURITY,
    stage_idx: jax.Array | None = None,
    will_start_throw: jax.Array | None = None,
) -> Any:
    """Run the entire per-tick ballistics pipeline in a single fused CUDA C++ FFI kernel."""
    from mapgen.sim.core import ballistics as bal  # noqa: PLC0415

    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    total_agents = batch_size * num_agents
    max_mags = int(agents.weapon.spare_mags.shape[-1])
    has_breakables_out = world is not None and tables.breakable_bounds is not None

    if total_agents == 0:
        z_f = jnp.zeros((batch_size, num_agents), dtype=jnp.float32)
        z_i = jnp.zeros((batch_size, num_agents), dtype=jnp.int32)
        z_b = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
        brk_z = (
            jnp.zeros((batch_size, int(tables.breakable_bounds.shape[-2])), dtype=jnp.float32)
            if world is not None and tables.breakable_bounds is not None
            else None
        )
        return bal.CombatStepOut(
            agents=agents,
            damage_dealt=z_f,
            damage_taken=z_f,
            team_damage=z_f,
            kills=z_i,
            team_kills=z_i,
            deaths=z_i,
            suppression_added=z_f,
            fired=z_b,
            breakable_damage=brk_z,
        )

    # Identical RNG draws as pure-JAX _resolve_pairwise_hits.
    k_yaw, k_shot = jax.random.split(key)
    yaw_draw = jax.random.uniform(k_yaw, (batch_size, num_agents), dtype=jnp.float32, minval=-1.0, maxval=1.0)
    jitter_angles = jax.random.normal(k_shot, (batch_size, num_agents, 2), dtype=jnp.float32)

    wt_f32, wt_i32, wt_scalars = _pack_wt_f32(wt), _pack_wt_i32(wt), _pack_wt_scalars(wt)
    num_weapons = int(wt.clip_size.shape[0])
    num_slots = int(wt.slot_weapon_id.shape[0]) if wt.slot_weapon_id is not None else 0
    slot_wid_buf = (
        wt.slot_weapon_id.astype(jnp.int32).reshape(num_slots)
        if wt.slot_weapon_id is not None
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    has_agent_armour = wt.agent_armour_loss is not None
    armour_buf = (
        wt.agent_armour_loss.astype(jnp.float32).reshape(total_agents)
        if has_agent_armour
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    has_per_agent_melee, melee_params_buf = _prepare_melee_params_buf(wt, batch_size, num_agents, total_agents)

    bvh = tables.sight_bvh
    assert bvh is not None
    sight_mode, area_cap, sight_grid_g, rects_batched, sight_u8, area_rects_f32 = _prepare_sight_table_buf(tables)
    obst = _prepare_ballistics_obstacles(tables, world, batch_size)
    has_spawn_zones, spawn_zones_buf = _prepare_spawn_zones_buf(tables, stage_idx, batch_size)
    in_flags = _pack_in_flags(agents, action, wt, will_start_throw, total_agents)

    cfg_flags = (
        (_CF_ENABLE_SIGHTS if config.enable_sights else 0)
        | (_CF_ENABLE_BIPOD if config.enable_bipod else 0)
        | (_CF_ENABLE_WEAPON_LOWERING if config.enable_weapon_lowering else 0)
        | (_CF_ENABLE_STAMINA if config.enable_stamina else 0)
        | (_CF_HAS_AGENT_ARMOUR if has_agent_armour else 0)
        | (_CF_HAS_MELEE_SWITCH_TIMES if (wt.melee_draw_time is not None or wt.melee_put_away_time is not None) else 0)
        | (_CF_HAS_PER_AGENT_MELEE if has_per_agent_melee else 0)
        | (_CF_HAS_SPAWN_ZONES if has_spawn_zones else 0)
        | (_CF_HAS_BREAKABLES_OUT if has_breakables_out else 0)
        | (_CF_AREA_RECTS_BATCHED if rects_batched else 0)
    )

    lanes_per_block = min(batch_size, max(1, _MAX_BLOCK_THREADS // num_agents))
    launcher = make_cuda_ffi_call(
        get_cuda_ballistics_source(),
        CUDA_BALLISTICS_STEP_KERNEL_NAME,
        _output_specs(batch_size, total_agents, max_mags, obst.num_breakables, has_breakables_out),
        grid=(batch_size + lanes_per_block - 1) // lanes_per_block,
        block=lanes_per_block * num_agents,
        i32_args=(
            batch_size,
            num_agents,
            lanes_per_block,
            num_weapons,
            num_slots,
            max_mags,
            int(bvh.bmin.shape[0]),
            sight_mode,
            area_cap,
            sight_grid_g,
            obst.num_doors,
            1 if obst.doors_batched else 0,
            obst.num_breakables,
            1 if obst.breakables_batched else 0,
            int(attacking_team),
            cfg_flags,
        ),
        f32_args=(float(config.dt),),
    )

    m, w = agents.motor, agents.weapon
    outs = launcher(
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.vel.astype(jnp.float32).reshape(total_agents, 3),
        agents.yaw.astype(jnp.float32).reshape(total_agents),
        agents.pitch.astype(jnp.float32).reshape(total_agents),
        agents.stance.astype(jnp.int8).reshape(total_agents),
        agents.health.astype(jnp.float32).reshape(total_agents),
        agents.stamina.astype(jnp.float32).reshape(total_agents),
        agents.area_idx.astype(jnp.int32).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        agents.throw_busy_timer.astype(jnp.float32).reshape(total_agents),
        agents.cooking_kind.astype(jnp.int8).reshape(total_agents),
        m.eye_height.astype(jnp.float32).reshape(total_agents),
        m.lean.astype(jnp.float32).reshape(total_agents),
        m.lean_offsets.astype(jnp.float32).reshape(total_agents, 3),
        m.stance_from.astype(jnp.int8).reshape(total_agents),
        m.stance_timer.astype(jnp.float32).reshape(total_agents),
        m.crawl_time.astype(jnp.float32).reshape(total_agents),
        m.sprint_time.astype(jnp.float32).reshape(total_agents),
        m.slide_ticks.astype(jnp.int16).reshape(total_agents),
        m.weapon_ready_timer.astype(jnp.float32).reshape(total_agents),
        w.slot.astype(jnp.int8).reshape(total_agents),
        w.weapon_id.astype(jnp.int32).reshape(total_agents),
        w.ammo_in_clip.astype(jnp.int16).reshape(total_agents),
        w.ammo_reserve.astype(jnp.int16).reshape(total_agents),
        w.spare_mags.astype(jnp.int16).reshape(total_agents, max_mags),
        w.fire_cooldown.astype(jnp.float32).reshape(total_agents),
        w.reload_timer.astype(jnp.float32).reshape(total_agents),
        w.reload_elapsed.astype(jnp.float32).reshape(total_agents),
        w.reload_kind.astype(jnp.int8).reshape(total_agents),
        w.other_slot_weapon_id.astype(jnp.int32).reshape(total_agents),
        w.other_slot_clip.astype(jnp.int16).reshape(total_agents),
        w.other_slot_reserve.astype(jnp.int16).reshape(total_agents),
        w.other_slot_spare_mags.astype(jnp.int16).reshape(total_agents, max_mags),
        w.draw_timer.astype(jnp.float32).reshape(total_agents),
        w.recoil_pitch.astype(jnp.float32).reshape(total_agents),
        w.recoil_yaw.astype(jnp.float32).reshape(total_agents),
        w.spread.astype(jnp.float32).reshape(total_agents),
        w.sights_up.astype(jnp.float32).reshape(total_agents),
        w.swing_timer.astype(jnp.float32).reshape(total_agents),
        w.melee_cooldown.astype(jnp.float32).reshape(total_agents),
        in_flags,
        action.switch_slot.astype(jnp.int8).reshape(total_agents),
        yaw_draw.reshape(total_agents),
        jitter_angles.reshape(total_agents, 2),
        wt_f32.reshape(-1),
        wt_i32.reshape(-1),
        wt_scalars,
        slot_wid_buf,
        armour_buf,
        melee_params_buf.reshape(-1),
        bvh.origin.astype(jnp.float32).reshape(3),
        bvh.bmin.astype(jnp.float32).reshape(-1),
        bvh.bmax.astype(jnp.float32).reshape(-1),
        bvh.miss_next.astype(jnp.int32).reshape(-1),
        bvh.leaf_idx.astype(jnp.int32).reshape(-1),
        bvh.leaf_v0.astype(jnp.float32).reshape(-1),
        bvh.leaf_e1.astype(jnp.float32).reshape(-1),
        bvh.leaf_e2.astype(jnp.float32).reshape(-1),
        sight_u8,
        area_rects_f32,
        obst.door_bounds.reshape(-1),
        obst.door_blocking.reshape(-1),
        obst.brk_bounds.reshape(-1),
        obst.brk_kind.reshape(-1),
        obst.brk_intact.reshape(-1),
        spawn_zones_buf,
    )
    return _unpack_combat_out(
        agents,
        outs,
        batch_size=batch_size,
        num_agents=num_agents,
        max_mags=max_mags,
        has_breakables_out=has_breakables_out,
    )


__all__ = [
    "CUDA_BALLISTICS_STEP_KERNEL_NAME",
    "MAX_CUDA_BALLISTICS_AGENTS",
    "cuda_ballistics_step",
    "get_cuda_ballistics_source",
    "supports_cuda_ballistics",
]
