"""Fused native CUDA C++ (NVRTC + ``jax.ffi``) observation assembly kernel.

Replaces the Pallas-Triton / multi-op XLA observation assembly in
:func:`mapgen.sim.core.step_obs.build_obs_agents` and
:func:`mapgen.sim.core.step_obs.build_obs_single` with a single 2D-grid SIMT
CUDA C++ kernel (``cuda_obs_agents_kernel``) launched via
:func:`mapgen.sim.core._cuda_ffi.make_cuda_ffi_call`:

- 2D grid ``(ceil(B / 64), K, 1)``, block ``(64, 1, 1)`` — one thread per
  ``(lane, controlled_agent)`` pair with zero batch padding and zero shared
  memory requirements.
- Computes all L0 observation blocks (base scalars, ray ring, top-8 visible
  enemies with weapon properties and dropout, objective/waypoint nav lookup,
  directional hearing, equipped weapon stats, top-3 visible teammates, reserved
  light spots, grenade cooking) plus optional L1 utility and macro blocks
  (ordnance stock, active own C4, round/zone/contest flags) in a single
  command-buffer-compatible ``cuLaunchKernel`` call.
- Depends only on leaf ``sim.core`` modules (no import from ``step_obs``) to
  preserve a strictly acyclic import DAG.
"""

from __future__ import annotations

import math
from typing import Final

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._cuda_ffi import make_cuda_ffi_call
from mapgen.sim.core._obs_single_pallas import (
    _AF_ACTIVE,
    _AF_ALIVE,
    _AF_FIRED,
    _AF_ON_GROUND,
    _AF_SUPPRESSED,
    _AF_YAW_KNOWN,
    _BASE_OBS_DIM,
    _COOKING_OBS_DIM,
    _ENEMY_COUNT_TANH_SCALE,
    _ENEMY_DIST_SCALE,
    _ENEMY_LIGHT_SPOT_DIM,
    _ENEMY_SET_DIM,
    _ENEMY_SET_K,
    _ENEMY_SLOT_DIM,
    _FOOTSTEP_ATTEN_EXP,
    _FOOTSTEP_MAX_DIST,
    _FOOTSTEP_MIN_SPEED,
    _GUNSHOT_MAX_DIST,
    _GUNSHOT_SUPPRESSED_SCALE,
    _HEARING_OBS_DIM,
    _L1_C4_ACTIVE_OBS_DIM,
    _OBJECTIVE_OBS_DIM,
    _OF_COOK_UNDERHAND,
    _OF_HAS_LASER,
    _OF_HAS_LIGHT,
    _OF_INCENDIARY_IMPACT,
    _OF_LASER_ON,
    _OF_LIGHT_ON,
    _OF_ON_LADDER,
    _OF_WALL_BLOCKED,
    _ORDNANCE_STOCK_OBS_DIM,
    _TEAMMATE_OBS_DIM,
    _TEAMMATE_OBS_K,
    _WEAPON_OBS_DIM,
    _Z_DISTANCE_WEIGHT,
    _pack_agent_and_obs_flags_slice,
    _prepare_obj_nav_buffers,
    _prepare_optional_l1_buffers,
)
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
    PRONE_FLOOR_BLOCK_PITCH_DEG,
)
from mapgen.sim.core.explosives import (
    C4_DETONATE_MAX_RANGE,
    COOK_FUSE_START_SECONDS,
    DEFAULT_THROW_BUSY_SECONDS,
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FRAG,
    ORD_GL_40MM,
    ORD_GL_40MM_SMOKE,
    ORD_INCENDIARY,
    ORD_NONE,
    ORD_ROCKET,
    UNDERBARREL_GP25_HE,
    UNDERBARREL_GP25_SMOKE,
    UNDERBARREL_M203_HE,
    UNDERBARREL_M203_INCID,
    UNDERBARREL_M203_SMOKE,
    UNDERBARREL_RIFLE_GRENADE,
    ExplosivesTables,
    default_explosives_tables,
)
from mapgen.sim.core.movement import CRAWL_LOWER_SECONDS, MAX_VIEW_PITCH
from mapgen.sim.core.objectives import DEFAULT_INITIAL_CACHE_HEALTH, DEFAULT_ZONE_RADIUS
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_NONE,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    SimConfig,
    SimState,
    SimStaticTables,
)
from mapgen.sim.core.step_actions import DEFAULT_GRENADE_CARRY_LIMITS
from mapgen.sim.jaxsuppression import MAX_LEVEL
from mapgen.sim.map import MAX_RANGE

CUDA_OBS_AGENTS_KERNEL_NAME: Final[str] = "cuda_obs_agents_kernel"
CUDA_OBS_BLOCK_B: Final[int] = 64
_MAX_CUDA_GRID_Y: Final[int] = 65535


def _f32_lit(val: float) -> str:
    return f"{float(val)!r}f"


def _build_obs_constants_header() -> str:
    c4_range_sq = float(C4_DETONATE_MAX_RANGE * C4_DETONATE_MAX_RANGE)
    shot_sup_max = float(_GUNSHOT_MAX_DIST * _GUNSHOT_SUPPRESSED_SCALE)
    frag_limit = float(max(DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG], 1))
    chest_stand = float(_BODY_HEIGHT_STAND * _CHEST_AIM_FRAC_STAND)
    chest_crouch = float(_BODY_HEIGHT_CROUCH * _CHEST_AIM_FRAC_CROUCH)
    chest_prone = float(_BODY_HEIGHT_PRONE * _CHEST_AIM_FRAC_PRONE)
    carry_limits = ", ".join(_f32_lit(float(max(DEFAULT_GRENADE_CARRY_LIMITS[k], 1))) for k in range(NUM_ORD_KINDS))
    lines = [
        "typedef signed char int8_t;",
        "typedef unsigned char uint8_t;",
        "typedef short int16_t;",
        "typedef unsigned short uint16_t;",
        "typedef int int32_t;",
        "typedef unsigned int uint32_t;",
        "typedef long long int64_t;",
        "typedef unsigned long long uint64_t;",
        "",
        f"static constexpr int32_t K_NO_INDEX = {int(NO_INDEX)};",
        f"static constexpr int32_t K_STANCE_CROUCH = {int(STANCE_CROUCH)};",
        f"static constexpr int32_t K_STANCE_PRONE = {int(STANCE_PRONE)};",
        f"static constexpr int32_t K_TEAM_NONE = {int(TEAM_NONE)};",
        f"static constexpr int32_t K_TEAM_SECURITY = {int(TEAM_SECURITY)};",
        f"static constexpr int32_t K_TEAM_INSURGENT = {int(TEAM_INSURGENT)};",
        f"static constexpr int32_t K_WEAPON_SLOT_KNIFE = {int(WEAPON_SLOT_KNIFE)};",
        f"static constexpr int32_t K_NUM_ORD_KINDS = {int(NUM_ORD_KINDS)};",
        f"static constexpr int32_t K_ORD_NONE = {int(ORD_NONE)};",
        f"static constexpr int32_t K_ORD_INCENDIARY = {int(ORD_INCENDIARY)};",
        f"static constexpr int32_t K_ORD_C4 = {int(ORD_C4)};",
        f"static constexpr int32_t K_ORD_ROCKET = {int(ORD_ROCKET)};",
        f"static constexpr int32_t K_ORD_GL_40MM = {int(ORD_GL_40MM)};",
        f"static constexpr int32_t K_ORD_GL_40MM_SMOKE = {int(ORD_GL_40MM_SMOKE)};",
        f"static constexpr int32_t K_UB_M203_HE = {int(UNDERBARREL_M203_HE)};",
        f"static constexpr int32_t K_UB_GP25_HE = {int(UNDERBARREL_GP25_HE)};",
        f"static constexpr int32_t K_UB_RIFLE_GREN = {int(UNDERBARREL_RIFLE_GRENADE)};",
        f"static constexpr int32_t K_UB_M203_SMOKE = {int(UNDERBARREL_M203_SMOKE)};",
        f"static constexpr int32_t K_UB_GP25_SMOKE = {int(UNDERBARREL_GP25_SMOKE)};",
        f"static constexpr int32_t K_UB_M203_INCID = {int(UNDERBARREL_M203_INCID)};",
        f"static constexpr int32_t K_BASE_OBS_DIM = {int(_BASE_OBS_DIM)};",
        f"static constexpr int32_t K_ENEMY_SET_K = {int(_ENEMY_SET_K)};",
        f"static constexpr int32_t K_ENEMY_SLOT_DIM = {int(_ENEMY_SLOT_DIM)};",
        f"static constexpr int32_t K_ENEMY_SET_DIM = {int(_ENEMY_SET_DIM)};",
        f"static constexpr int32_t K_OBJECTIVE_OBS_DIM = {int(_OBJECTIVE_OBS_DIM)};",
        f"static constexpr int32_t K_HEARING_OBS_DIM = {int(_HEARING_OBS_DIM)};",
        f"static constexpr int32_t K_WEAPON_OBS_DIM = {int(_WEAPON_OBS_DIM)};",
        f"static constexpr int32_t K_TEAMMATE_OBS_K = {int(_TEAMMATE_OBS_K)};",
        f"static constexpr int32_t K_TEAMMATE_OBS_DIM = {int(_TEAMMATE_OBS_DIM)};",
        f"static constexpr int32_t K_ENEMY_LIGHT_SPOT_DIM = {int(_ENEMY_LIGHT_SPOT_DIM)};",
        f"static constexpr int32_t K_COOKING_OBS_DIM = {int(_COOKING_OBS_DIM)};",
        f"static constexpr int32_t K_ORDNANCE_STOCK_OBS_DIM = {int(_ORDNANCE_STOCK_OBS_DIM)};",
        f"static constexpr int32_t K_L1_C4_ACTIVE_OBS_DIM = {int(_L1_C4_ACTIVE_OBS_DIM)};",
        f"static constexpr int32_t K_AF_ACTIVE = {int(_AF_ACTIVE)};",
        f"static constexpr int32_t K_AF_ALIVE = {int(_AF_ALIVE)};",
        f"static constexpr int32_t K_AF_ON_GROUND = {int(_AF_ON_GROUND)};",
        f"static constexpr int32_t K_AF_SUPPRESSED = {int(_AF_SUPPRESSED)};",
        f"static constexpr int32_t K_AF_FIRED = {int(_AF_FIRED)};",
        f"static constexpr int32_t K_AF_YAW_KNOWN = {int(_AF_YAW_KNOWN)};",
        f"static constexpr int32_t K_OF_ON_LADDER = {int(_OF_ON_LADDER)};",
        f"static constexpr int32_t K_OF_WALL_BLOCKED = {int(_OF_WALL_BLOCKED)};",
        f"static constexpr int32_t K_OF_COOK_UNDERHAND = {int(_OF_COOK_UNDERHAND)};",
        f"static constexpr int32_t K_OF_INCENDIARY_IMPACT = {int(_OF_INCENDIARY_IMPACT)};",
        f"static constexpr int32_t K_OF_HAS_LIGHT = {int(_OF_HAS_LIGHT)};",
        f"static constexpr int32_t K_OF_HAS_LASER = {int(_OF_HAS_LASER)};",
        f"static constexpr int32_t K_OF_LIGHT_ON = {int(_OF_LIGHT_ON)};",
        f"static constexpr int32_t K_OF_LASER_ON = {int(_OF_LASER_ON)};",
        f"static constexpr float K_FULL_HEALTH = {_f32_lit(float(FULL_HEALTH))};",
        f"static constexpr float K_MAX_VIEW_PITCH = {_f32_lit(float(MAX_VIEW_PITCH))};",
        f"static constexpr float K_CRAWL_LOWER_SECONDS = {_f32_lit(float(CRAWL_LOWER_SECONDS))};",
        f"static constexpr float K_PRONE_FLOOR_BLOCK_PITCH_DEG = {_f32_lit(float(PRONE_FLOOR_BLOCK_PITCH_DEG))};",
        f"static constexpr float K_MAX_SUPPRESSION = {_f32_lit(float(MAX_LEVEL))};",
        f"static constexpr float K_DEFAULT_THROW_BUSY_SECONDS = {_f32_lit(float(DEFAULT_THROW_BUSY_SECONDS))};",
        f"static constexpr float K_C4_DETONATE_MAX_RANGE_SQ = {_f32_lit(c4_range_sq)};",
        f"static constexpr float K_DEFAULT_INITIAL_CACHE_HEALTH = {_f32_lit(float(DEFAULT_INITIAL_CACHE_HEALTH))};",
        f"static constexpr float K_DEFAULT_ZONE_RADIUS = {_f32_lit(float(DEFAULT_ZONE_RADIUS))};",
        f"static constexpr float K_RANGE_DENOM = {_f32_lit(max(float(MAX_RANGE), 1.0))};",
        f"static constexpr float K_ENEMY_DIST_SCALE = {_f32_lit(float(_ENEMY_DIST_SCALE))};",
        f"static constexpr float K_ENEMY_COUNT_TANH_SCALE = {_f32_lit(float(_ENEMY_COUNT_TANH_SCALE))};",
        f"static constexpr float K_FOOTSTEP_MAX_DIST = {_f32_lit(float(_FOOTSTEP_MAX_DIST))};",
        f"static constexpr float K_FOOTSTEP_ATTEN_EXP = {_f32_lit(float(_FOOTSTEP_ATTEN_EXP))};",
        f"static constexpr float K_FOOTSTEP_MIN_SPEED = {_f32_lit(float(_FOOTSTEP_MIN_SPEED))};",
        f"static constexpr float K_GUNSHOT_MAX_DIST = {_f32_lit(float(_GUNSHOT_MAX_DIST))};",
        f"static constexpr float K_GUNSHOT_SUPPRESSED_MAX_DIST = {_f32_lit(shot_sup_max)};",
        f"static constexpr float K_Z_DISTANCE_WEIGHT = {_f32_lit(float(_Z_DISTANCE_WEIGHT))};",
        f"static constexpr float K_DEG2RAD = {_f32_lit(math.pi / 180.0)};",
        f"static constexpr float K_RAD2DEG = {_f32_lit(180.0 / math.pi)};",
        f"static constexpr float K_DEFAULT_EYE_STAND = {_f32_lit(float(_DEFAULT_EYE_STAND))};",
        f"static constexpr float K_DEFAULT_EYE_CROUCH = {_f32_lit(float(_DEFAULT_EYE_CROUCH))};",
        f"static constexpr float K_DEFAULT_EYE_PRONE = {_f32_lit(float(_DEFAULT_EYE_PRONE))};",
        f"static constexpr float K_CHEST_HEIGHT_STAND = {_f32_lit(chest_stand)};",
        f"static constexpr float K_CHEST_HEIGHT_CROUCH = {_f32_lit(chest_crouch)};",
        f"static constexpr float K_CHEST_HEIGHT_PRONE = {_f32_lit(chest_prone)};",
        f"static constexpr float K_FRAG_CARRY_LIMIT = {_f32_lit(frag_limit)};",
        f"static constexpr float K_ORD_CARRY_LIMITS[{int(NUM_ORD_KINDS)}] = {{{carry_limits}}};",
        "",
    ]
    return "\n".join(lines)


_CUDA_OBS_BODY: Final[str] = r"""
static __device__ __forceinline__ float f_pos_inf() { return __int_as_float(0x7f800000); }
static __device__ __forceinline__ float f_neg_inf() { return __int_as_float(0xff800000); }
static __device__ __forceinline__ bool f_isfinite(float x) {
    return (x == x) && (x != f_pos_inf()) && (x != f_neg_inf());
}
static __device__ __forceinline__ float sanitize_f32(float x) {
    return f_isfinite(x) ? x : 0.0f;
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

static __device__ __forceinline__ void ego_dir_and_dist(
    float dx, float dy, float dz,
    float fwd_x, float fwd_y, float right_x, float right_y,
    float* out_fwd, float* out_right, float* out_up,
    float* out_dist, float* out_dist_xy
) {
    float dist_xy_sq = dx * dx + dy * dy;
    float dist_sq = dist_xy_sq + dz * dz;
    float dist_xy = sqrtf(fmaxf(dist_xy_sq, 0.0f));
    float dist = sqrtf(fmaxf(dist_sq, 0.0f));
    if (dist > 1e-4f) {
        float inv_d = 1.0f / dist;
        float ux = dx * inv_d;
        float uy = dy * inv_d;
        float uz = dz * inv_d;
        *out_fwd = ux * fwd_x + uy * fwd_y;
        *out_right = ux * right_x + uy * right_y;
        *out_up = uz;
    } else {
        *out_fwd = 0.0f;
        *out_right = 0.0f;
        *out_up = 0.0f;
    }
    *out_dist = dist;
    *out_dist_xy = dist_xy;
}

static __device__ __forceinline__ int32_t underbarrel_ord_kind(int32_t ub_kind) {
    if (ub_kind == K_UB_M203_HE || ub_kind == K_UB_GP25_HE || ub_kind == K_UB_RIFLE_GREN) {
        return K_ORD_GL_40MM;
    }
    if (ub_kind == K_UB_M203_SMOKE || ub_kind == K_UB_GP25_SMOKE) {
        return K_ORD_GL_40MM_SMOKE;
    }
    if (ub_kind == K_UB_M203_INCID) {
        return K_ORD_INCENDIARY;
    }
    return K_ORD_NONE;
}

template <int K>
static __device__ __forceinline__ void insert_topk(
    float (&d2_arr)[K],
    int32_t (&idx_arr)[K],
    float cand_d2,
    int32_t cand_j
) {
    float cur_d2 = cand_d2;
    int32_t cur_j = cand_j;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        bool better = (cur_j >= 0) && (
            (cur_d2 < d2_arr[k]) ||
            (cur_d2 == d2_arr[k] && (idx_arr[k] < 0 || cur_j < idx_arr[k]))
        );
        if (better) {
            float tmp_d2 = d2_arr[k];
            int32_t tmp_j = idx_arr[k];
            d2_arr[k] = cur_d2;
            idx_arr[k] = cur_j;
            cur_d2 = tmp_d2;
            cur_j = tmp_j;
        }
    }
}

static __device__ __forceinline__ bool agent_in_zone_check(
    float ax, float ay, float az, int32_t a_area,
    bool has_obj, float safe_ox, float safe_oy, float safe_oz, float zone_radius,
    int32_t has_obj_area_mask, bool has_sm, int32_t m_row, int32_t obj_area_mask_areas,
    const uint8_t* __restrict__ obj_mask
) {
    if (!has_obj) return false;
    if (has_obj_area_mask && has_sm) {
        if (a_area < 0 || a_area >= obj_area_mask_areas) return false;
        return obj_mask[m_row * obj_area_mask_areas + a_area] != 0u;
    }
    float dx = ax - safe_ox;
    float dy = ay - safe_oy;
    float dz = az - safe_oz;
    float dd = sqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 0.0f));
    return dd <= zone_radius;
}

extern "C" __global__ void cuda_obs_agents_kernel(
    // Input buffers (71)
    const float* __restrict__ pos,
    const float* __restrict__ vel,
    const float* __restrict__ yaw,
    const float* __restrict__ pitch,
    const int8_t* __restrict__ stance,
    const float* __restrict__ health,
    const float* __restrict__ stamina,
    const float* __restrict__ stamina_max,
    const int8_t* __restrict__ team,
    const int32_t* __restrict__ area_idx,
    const int32_t* __restrict__ held_wp_arr,
    const uint8_t* __restrict__ agent_flags,
    const uint8_t* __restrict__ sight,
    const uint8_t* __restrict__ obs_flags,
    const float* __restrict__ stance_timer,
    const float* __restrict__ lean,
    const float* __restrict__ crouch_frac,
    const float* __restrict__ crawl_time,
    const float* __restrict__ weapon_ready_timer,
    const float* __restrict__ sprint_time,
    const float* __restrict__ sights_up,
    const int16_t* __restrict__ ammo_in_clip,
    const int16_t* __restrict__ ammo_reserve,
    const int8_t* __restrict__ slot,
    const int32_t* __restrict__ other_slot_wid,
    const int16_t* __restrict__ other_slot_clip,
    const int8_t* __restrict__ reload_kind,
    const float* __restrict__ reload_elapsed,
    const float* __restrict__ draw_timer,
    const float* __restrict__ fire_cd,
    const float* __restrict__ melee_cd,
    const int32_t* __restrict__ weapon_id,
    const int16_t* __restrict__ blind_ticks,
    const int16_t* __restrict__ deaf_ticks,
    const float* __restrict__ deaf_scale,
    const float* __restrict__ suppression,
    const int16_t* __restrict__ frag_stock,
    const float* __restrict__ throw_busy,
    const int8_t* __restrict__ cook_kind,
    const int16_t* __restrict__ cook_hold,
    const int16_t* __restrict__ ord_stock,
    const float* __restrict__ ray_ring,
    const float* __restrict__ weapon_obs_tbl,
    const float* __restrict__ enemy_prop_tbl,
    const int32_t* __restrict__ rocket_idx,
    const int32_t* __restrict__ fuse_ticks,
    const int32_t* __restrict__ stage_arr,
    const float* __restrict__ zones,
    const float* __restrict__ centers,
    const int32_t* __restrict__ walk_next,
    const int32_t* __restrict__ walk_target_col,
    const int32_t* __restrict__ num_areas,
    const int32_t* __restrict__ obj_area_idx,
    const float* __restrict__ yaw_noise_arr,
    const float* __restrict__ pitch_noise_arr,
    const float* __restrict__ sp_noise_arr,
    const uint8_t* __restrict__ dropout_arr,
    const int16_t* __restrict__ pickup_stock,
    const int8_t* __restrict__ ub_kind_arr,
    const int16_t* __restrict__ ub_ammo_arr,
    const uint8_t* __restrict__ ord_active,
    const int8_t* __restrict__ ord_kind,
    const int16_t* __restrict__ ord_owner,
    const float* __restrict__ ord_pos,
    const float* __restrict__ cap_prog,
    const float* __restrict__ cache_hp,
    const uint8_t* __restrict__ counterattack,
    const int32_t* __restrict__ counter_ticks,
    const uint8_t* __restrict__ obj_mask,
    const uint8_t* __restrict__ has_stage_mask,
    const float* __restrict__ eye_height,
    // Output buffer (1)
    float* __restrict__ out,
    // i32_args (34)
    int32_t batch_size,
    int32_t num_agents,
    int32_t start_agent,
    int32_t num_slice,
    int32_t num_rays,
    int32_t obs_width,
    int32_t l0_only,
    int32_t enable_sound,
    int32_t has_aim_noise,
    int32_t has_weapon_dropout,
    int32_t dropout_k,
    int32_t num_firearms,
    int32_t total_prop_rows,
    int32_t has_launchers,
    int32_t fuse_max_idx,
    int32_t fuse_start_ticks,
    int32_t has_obj_tables,
    int32_t zones_batched,
    int32_t num_stages,
    int32_t zone_cols,
    int32_t has_nav,
    int32_t area_cap,
    int32_t walk_rows,
    int32_t walk_cols,
    int32_t centers_batched,
    int32_t walk_batched,
    int32_t has_walk_target_col,
    int32_t wtc_batched,
    int32_t has_obj_area_idx,
    int32_t obj_area_idx_batched,
    int32_t obj_area_idx_len,
    int32_t has_pickups,
    int32_t num_ord,
    int32_t has_obj_area_mask,
    int32_t obj_area_mask_batched,
    int32_t obj_area_mask_stages,
    int32_t obj_area_mask_areas,
    // f32_args (1)
    float dt
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t k_idx = static_cast<int32_t>(blockIdx.y);
    if (b >= batch_size || k_idx >= num_slice) return;

    int32_t agent_idx = start_agent + k_idx;
    int32_t base_b = b * num_agents;
    int32_t obs_flat = base_b + agent_idx;
    int32_t obs_slot = b * num_slice + k_idx;
    float* row = out + static_cast<int64_t>(obs_slot) * static_cast<int64_t>(obs_width);

    int32_t obs_af = static_cast<int32_t>(agent_flags[obs_flat]);
    if ((obs_af & K_AF_ACTIVE) == 0) {
        for (int32_t c = 0; c < obs_width; ++c) {
            row[c] = 0.0f;
        }
        return;
    }

    bool obs_alive = (obs_af & K_AF_ALIVE) != 0;
    bool obs_on_ground = (obs_af & K_AF_ON_GROUND) != 0;
    int32_t of = static_cast<int32_t>(obs_flags[obs_slot]);
    bool obs_on_ladder = (of & K_OF_ON_LADDER) != 0;
    bool obs_wall_blocked = (of & K_OF_WALL_BLOCKED) != 0;
    bool obs_cook_underhand = (of & K_OF_COOK_UNDERHAND) != 0;
    bool obs_inc_impact = (of & K_OF_INCENDIARY_IMPACT) != 0;
    float has_light = ((of & K_OF_HAS_LIGHT) != 0) ? 1.0f : 0.0f;
    float has_laser = ((of & K_OF_HAS_LASER) != 0) ? 1.0f : 0.0f;
    float siderail_on = (((of & K_OF_LIGHT_ON) != 0) || ((of & K_OF_LASER_ON) != 0)) ? 1.0f : 0.0f;

    // -------------------------------------------------------------------------
    // Observer kinematics
    // -------------------------------------------------------------------------
    float obs_px = pos[obs_flat * 3 + 0];
    float obs_py = pos[obs_flat * 3 + 1];
    float obs_pz = pos[obs_flat * 3 + 2];
    float obs_vx = vel[obs_flat * 3 + 0];
    float obs_vy = vel[obs_flat * 3 + 1];
    float obs_vz = vel[obs_flat * 3 + 2];
    float obs_yaw = yaw[obs_flat];
    float obs_pitch = pitch[obs_flat];
    int32_t obs_team = static_cast<int32_t>(team[obs_flat]);
    int32_t obs_stance_i = static_cast<int32_t>(stance[obs_flat]);

    float yaw_rad = obs_yaw * K_DEG2RAD;
    float sin_yaw = sinf(yaw_rad);
    float cos_yaw = cosf(yaw_rad);
    float fwd_x = cos_yaw;
    float fwd_y = sin_yaw;
    float right_x = sin_yaw;
    float right_y = -cos_yaw;

    float yaw_noise = has_aim_noise ? yaw_noise_arr[obs_slot] : 0.0f;
    float pitch_noise = has_aim_noise ? pitch_noise_arr[obs_slot] : 0.0f;
    float self_pitch_obs = has_aim_noise
        ? clampf(obs_pitch + sp_noise_arr[obs_slot], -K_MAX_VIEW_PITCH, K_MAX_VIEW_PITCH) / 90.0f
        : (obs_pitch / 90.0f);

    // -------------------------------------------------------------------------
    // Single-pass scan over all agents: top-8 enemies, top-3 teammates, hearing
    // -------------------------------------------------------------------------
    int32_t obs_deaf = static_cast<int32_t>(deaf_ticks[obs_flat]);
    float hearing_scale = (obs_deaf > 0) ? clampf(deaf_scale[obs_flat], 0.0f, 1.0f) : 1.0f;
    bool listener_ok = obs_alive && (hearing_scale > 0.0f);
    bool obs_has_team = (obs_team != K_TEAM_NONE);

    float vis_enemies = 0.0f;
    float own_total = 0.0f;
    float own_alive = 0.0f;
    float vis_allies = 0.0f;

    float pos_inf = f_pos_inf();
    float e_d2[K_ENEMY_SET_K];
    int32_t e_idx[K_ENEMY_SET_K];
    #pragma unroll
    for (int k = 0; k < K_ENEMY_SET_K; ++k) {
        e_d2[k] = pos_inf;
        e_idx[k] = -1;
    }
    float t_d2[K_TEAMMATE_OBS_K];
    int32_t t_idx[K_TEAMMATE_OBS_K];
    #pragma unroll
    for (int k = 0; k < K_TEAMMATE_OBS_K; ++k) {
        t_d2[k] = pos_inf;
        t_idx[k] = -1;
    }

    float shot_int = 0.0f, shot_fwd = 0.0f, shot_right = 0.0f;
    float step_int = 0.0f, step_fwd = 0.0f, step_right = 0.0f;
    int32_t sight_base = obs_slot * num_agents;

    for (int32_t j = 0; j < num_agents; ++j) {
        int32_t j_flat = base_b + j;
        int32_t af = static_cast<int32_t>(agent_flags[j_flat]);
        if ((af & K_AF_ACTIVE) == 0) continue;

        bool j_alive = (af & K_AF_ALIVE) != 0;
        bool j_sight = sight[sight_base + j] != 0u;
        int32_t j_team = static_cast<int32_t>(team[j_flat]);

        bool is_enemy_active = obs_has_team && (j_team != K_TEAM_NONE) && (obs_team != j_team);
        bool is_vis_enemy = is_enemy_active && j_alive && j_sight;
        bool same_team = obs_has_team && (obs_team == j_team);
        bool is_vis_ally = same_team && (j != agent_idx) && j_alive && j_sight;

        if (is_vis_enemy) vis_enemies += 1.0f;
        if (same_team) {
            own_total += 1.0f;
            if (j_alive) own_alive += 1.0f;
        }
        if (is_vis_ally) vis_allies += 1.0f;

        bool hear_j = (enable_sound != 0) && is_enemy_active && listener_ok;
        if (is_vis_enemy || is_vis_ally || hear_j) {
            float dx = pos[j_flat * 3 + 0] - obs_px;
            float dy = pos[j_flat * 3 + 1] - obs_py;
            float dz = pos[j_flat * 3 + 2] - obs_pz;
            float d2_xy = dx * dx + dy * dy;
            float d2 = d2_xy + dz * dz;

            if (is_vis_enemy) {
                insert_topk<K_ENEMY_SET_K>(e_d2, e_idx, d2, j);
            }
            if (is_vis_ally) {
                insert_topk<K_TEAMMATE_OBS_K>(t_d2, t_idx, d2, j);
            }
            if (hear_j) {
                float dist = sqrtf(fmaxf(d2, 0.0f));
                float dist_xy = sqrtf(fmaxf(d2_xy, 0.0f));
                float dfwd = 0.0f;
                float dright = 0.0f;
                if (dist_xy > 1e-4f) {
                    float inv_xy = 1.0f / dist_xy;
                    float ux = dx * inv_xy;
                    float uy = dy * inv_xy;
                    dfwd = ux * fwd_x + uy * fwd_y;
                    dright = ux * right_x + uy * right_y;
                }

                float j_fire_cd = fire_cd[j_flat];
                int32_t j_slot = static_cast<int32_t>(slot[j_flat]);
                bool j_fired = (af & K_AF_FIRED) != 0;
                bool recent_fire = (j_fire_cd > 0.0f) && (j_slot != K_WEAPON_SLOT_KNIFE);
                if (j_fired || (j_alive && recent_fire)) {
                    bool j_suppressed = (af & K_AF_SUPPRESSED) != 0;
                    float shot_max = j_suppressed ? K_GUNSHOT_SUPPRESSED_MAX_DIST : K_GUNSHOT_MAX_DIST;
                    float cand_shot = clampf(1.0f - dist / fmaxf(shot_max * hearing_scale, 1.0f), 0.0f, 1.0f);
                    if (cand_shot > shot_int) {
                        shot_int = cand_shot;
                        shot_fwd = dfwd;
                        shot_right = dright;
                    }
                }

                bool j_on_ground = (af & K_AF_ON_GROUND) != 0;
                if (j_alive && j_on_ground) {
                    float jvx = vel[j_flat * 3 + 0];
                    float jvy = vel[j_flat * 3 + 1];
                    float hspeed = sqrtf(fmaxf(jvx * jvx + jvy * jvy, 0.0f));
                    if (hspeed > K_FOOTSTEP_MIN_SPEED) {
                        float eff_step_max = K_FOOTSTEP_MAX_DIST * hearing_scale;
                        if (dist < eff_step_max) {
                            float step_lin = clampf(1.0f - dist / fmaxf(eff_step_max, 1.0f), 0.0f, 1.0f);
                            float cand_step = powf(fmaxf(step_lin, 1e-6f), K_FOOTSTEP_ATTEN_EXP);
                            if (cand_step > step_int) {
                                step_int = cand_step;
                                step_fwd = dfwd;
                                step_right = dright;
                            }
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Column offsets
    // -------------------------------------------------------------------------
    int32_t rays_start = K_BASE_OBS_DIM;
    int32_t enemy_start = rays_start + num_rays * 3;
    int32_t obj_start = enemy_start + K_ENEMY_SET_DIM;
    int32_t hearing_start = obj_start + K_OBJECTIVE_OBS_DIM;
    int32_t weapon_start = hearing_start + K_HEARING_OBS_DIM;
    int32_t tm_start = weapon_start + K_WEAPON_OBS_DIM;
    int32_t light_start = tm_start + K_TEAMMATE_OBS_DIM;
    int32_t cook_start = light_start + K_ENEMY_LIGHT_SPOT_DIM;
    int32_t l1_start = cook_start + K_COOKING_OBS_DIM;

    // -------------------------------------------------------------------------
    // Section 1: Base scalars (37 floats)
    // -------------------------------------------------------------------------
    int32_t obs_ammo_clip = static_cast<int32_t>(ammo_in_clip[obs_flat]);
    int32_t obs_slot_i = static_cast<int32_t>(slot[obs_flat]);
    bool has_other_slot = other_slot_wid[obs_flat] >= 0;
    float other_slot_ammo = has_other_slot ? (static_cast<float>(other_slot_clip[obs_flat]) / 30.0f) : 0.0f;
    bool is_reloading = static_cast<int32_t>(reload_kind[obs_flat]) > 0;
    float reload_el_norm = is_reloading ? clampf(reload_elapsed[obs_flat] / 10.0f, 0.0f, 1.0f) : 0.0f;
    float obs_draw_t = draw_timer[obs_flat];
    float active_cd = (obs_slot_i == K_WEAPON_SLOT_KNIFE) ? melee_cd[obs_flat] : fire_cd[obs_flat];
    float weapon_ready_norm = is_reloading ? 0.0f : clampf(fmaxf(obs_draw_t, active_cd) / 3.0f, 0.0f, 1.0f);
    float obs_crawl_t = crawl_time[obs_flat];
    float obs_wready_t = weapon_ready_timer[obs_flat];
    bool is_crawling = (obs_stance_i == K_STANCE_PRONE)
        && ((obs_crawl_t >= K_CRAWL_LOWER_SECONDS) || (obs_wready_t > 0.0f));
    bool prone_floor_blk = (obs_stance_i == K_STANCE_PRONE) && (obs_pitch < K_PRONE_FLOOR_BLOCK_PITCH_DEG);
    bool gun_lowered = (obs_wready_t > 0.0f)
        || (obs_draw_t > 0.0f)
        || obs_wall_blocked
        || obs_on_ladder
        || (sprint_time[obs_flat] > 0.0f)
        || (!obs_on_ground)
        || is_crawling
        || prone_floor_blk;

    int32_t obs_raw_wid = weapon_id[obs_flat];
    int32_t clip_obs_wid = clamp_i32(obs_raw_wid, 0, (num_firearms > 1) ? (num_firearms - 1) : 0);
    bool allow_crawl = (num_firearms > 0) && (weapon_obs_tbl[clip_obs_wid * 11 + 10] > 0.5f);
    float obs_stam_max = fmaxf(stamina_max[obs_flat], 1.0f);

    row[0] = sanitize_f32(clampf((obs_vx * fwd_x + obs_vy * fwd_y) / 300.0f, -1.0f, 1.0f));
    row[1] = sanitize_f32(clampf((obs_vx * right_x + obs_vy * right_y) / 300.0f, -1.0f, 1.0f));
    row[2] = sanitize_f32(clampf(obs_vz / 300.0f, -2.0f, 2.0f));
    row[3] = sanitize_f32(sin_yaw);
    row[4] = sanitize_f32(cos_yaw);
    row[5] = sanitize_f32(self_pitch_obs);
    row[6] = sanitize_f32(static_cast<float>(obs_stance_i) / 2.0f);
    row[7] = sanitize_f32(health[obs_flat] / K_FULL_HEALTH);
    row[8] = obs_alive ? 1.0f : 0.0f;
    row[9] = sanitize_f32(stamina[obs_flat] / obs_stam_max);
    row[10] = obs_on_ground ? 1.0f : 0.0f;
    row[11] = obs_on_ladder ? 1.0f : 0.0f;
    row[12] = (stance_timer[obs_flat] > 0.0f) ? 1.0f : 0.0f;
    row[13] = 1.0f;
    row[14] = sanitize_f32(lean[obs_flat]);
    row[15] = sanitize_f32(crouch_frac[obs_flat]);
    row[16] = sanitize_f32(sights_up[obs_flat]);
    row[17] = sanitize_f32(static_cast<float>(obs_ammo_clip) / 30.0f);
    row[18] = sanitize_f32(static_cast<float>(ammo_reserve[obs_flat]) / 120.0f);
    row[19] = (obs_ammo_clip <= 0) ? 1.0f : 0.0f;
    float slot_norm = clampf(static_cast<float>(obs_slot_i) / static_cast<float>(K_WEAPON_SLOT_KNIFE), 0.0f, 1.0f);
    row[20] = sanitize_f32(slot_norm);
    row[21] = has_other_slot ? 1.0f : 0.0f;
    row[22] = sanitize_f32(other_slot_ammo);
    row[23] = is_reloading ? 1.0f : 0.0f;
    row[24] = sanitize_f32(reload_el_norm);
    row[25] = sanitize_f32(weapon_ready_norm);
    row[26] = gun_lowered ? 1.0f : 0.0f;
    row[27] = (is_crawling && !allow_crawl) ? 1.0f : 0.0f;
    row[28] = has_light;
    row[29] = has_laser;
    row[30] = siderail_on;
    row[31] = (static_cast<int32_t>(blind_ticks[obs_flat]) > 0) ? 1.0f : 0.0f;
    row[32] = (obs_deaf > 0) ? 1.0f : 0.0f;
    row[33] = sanitize_f32(suppression[obs_flat] / K_MAX_SUPPRESSION);
    row[34] = sanitize_f32(tanhf(vis_enemies / K_ENEMY_COUNT_TANH_SCALE));
    row[35] = sanitize_f32(clampf(static_cast<float>(frag_stock[obs_flat]) / K_FRAG_CARRY_LIMIT, 0.0f, 1.0f));
    row[36] = sanitize_f32(clampf(throw_busy[obs_flat] / K_DEFAULT_THROW_BUSY_SECONDS, 0.0f, 1.0f));

    // -------------------------------------------------------------------------
    // Section 2: Ray ring (num_rays * 3 floats)
    // -------------------------------------------------------------------------
    if (num_rays > 0) {
        int32_t ray_stride = num_rays * 3;
        const float* r_src = ray_ring + static_cast<int64_t>(obs_flat) * static_cast<int64_t>(ray_stride);
        for (int32_t c = 0; c < ray_stride; ++c) {
            row[rays_start + c] = sanitize_f32(r_src[c]);
        }
    }

    // -------------------------------------------------------------------------
    // Section 3: Top-8 visible enemy slots (8 * 14 = 112 floats)
    // -------------------------------------------------------------------------
    float raw_eye_h = eye_height[obs_flat];
    float stance_eye_h = (obs_stance_i == K_STANCE_PRONE)
        ? K_DEFAULT_EYE_PRONE
        : ((obs_stance_i == K_STANCE_CROUCH) ? K_DEFAULT_EYE_CROUCH : K_DEFAULT_EYE_STAND);
    float obs_eye_z = obs_pz + ((raw_eye_h > 0.0f) ? raw_eye_h : stance_eye_h);

    int32_t first_rocket_idx = has_launchers ? rocket_idx[0] : -1;
    int32_t prop_max_idx = (total_prop_rows > 1) ? (total_prop_rows - 1) : 0;

    for (int32_t k = 0; k < K_ENEMY_SET_K; ++k) {
        int32_t col0 = enemy_start + k * K_ENEMY_SLOT_DIM;
        int32_t tgt_j = e_idx[k];
        if (tgt_j < 0) {
            #pragma unroll
            for (int c = 0; c < K_ENEMY_SLOT_DIM; ++c) {
                row[col0 + c] = 0.0f;
            }
            continue;
        }
        int32_t j_flat = base_b + tgt_j;
        int32_t tgt_stance_i = static_cast<int32_t>(stance[j_flat]);
        float tgt_chest_h = (tgt_stance_i == K_STANCE_PRONE)
            ? K_CHEST_HEIGHT_PRONE
            : ((tgt_stance_i == K_STANCE_CROUCH) ? K_CHEST_HEIGHT_CROUCH : K_CHEST_HEIGHT_STAND);
        float dx = pos[j_flat * 3 + 0] - obs_px;
        float dy = pos[j_flat * 3 + 1] - obs_py;
        float dz = (pos[j_flat * 3 + 2] + tgt_chest_h) - obs_eye_z;
        float dfwd, dright, dup, dist, dist_xy;
        ego_dir_and_dist(dx, dy, dz, fwd_x, fwd_y, right_x, right_y, &dfwd, &dright, &dup, &dist, &dist_xy);

        float dist_norm = tanhf(dist / K_ENEMY_DIST_SCALE);
        float raw_yaw_err = atan2f(dy, dx) * K_RAD2DEG - obs_yaw + yaw_noise;
        float yaw_err_norm = wrap_yawf(raw_yaw_err) / 180.0f;
        float raw_pitch_err = atan2f(dz, fmaxf(dist_xy, 1e-4f)) * K_RAD2DEG - obs_pitch + pitch_noise;
        float pitch_err_norm = clampf(raw_pitch_err / 90.0f, -1.0f, 1.0f);
        float stance_norm = static_cast<float>(tgt_stance_i) / 2.0f;

        float facing = 0.0f;
        int32_t af_j = static_cast<int32_t>(agent_flags[j_flat]);
        if ((af_j & K_AF_YAW_KNOWN) != 0 && dist_xy > 1e-4f) {
            float tgt_yaw_rad = yaw[j_flat] * K_DEG2RAD;
            float inv_xy = 1.0f / dist_xy;
            facing = clampf(
                cosf(tgt_yaw_rad) * (-dx * inv_xy) + sinf(tgt_yaw_rad) * (-dy * inv_xy),
                -1.0f,
                1.0f
            );
        }

        int32_t raw_wid = weapon_id[j_flat];
        int32_t resolved_wid = raw_wid;
        if (has_launchers && raw_wid < 0 && first_rocket_idx >= 0) {
            int32_t r_stock = static_cast<int32_t>(ord_stock[j_flat * K_NUM_ORD_KINDS + K_ORD_ROCKET]);
            if (r_stock > 0) {
                resolved_wid = first_rocket_idx;
            }
        }
        bool is_knife = static_cast<int32_t>(slot[j_flat]) == K_WEAPON_SLOT_KNIFE;
        bool w_known = (resolved_wid >= 0 && resolved_wid < total_prop_rows) || is_knife;
        if (has_weapon_dropout && k < dropout_k) {
            if (dropout_arr[obs_slot * dropout_k + k] != 0u) {
                w_known = false;
            }
        }

        row[col0 + 0] = 1.0f;
        row[col0 + 1] = sanitize_f32(dfwd);
        row[col0 + 2] = sanitize_f32(dright);
        row[col0 + 3] = sanitize_f32(dup);
        row[col0 + 4] = sanitize_f32(dist_norm);
        row[col0 + 5] = sanitize_f32(yaw_err_norm);
        row[col0 + 6] = sanitize_f32(pitch_err_norm);
        row[col0 + 7] = sanitize_f32(stance_norm);
        row[col0 + 8] = sanitize_f32(facing);
        row[col0 + 9] = w_known ? 1.0f : 0.0f;
        if (w_known) {
            int32_t lookup_wid = is_knife ? total_prop_rows : clamp_i32(resolved_wid, 0, prop_max_idx);
            const float* wp = enemy_prop_tbl + lookup_wid * 4;
            row[col0 + 10] = sanitize_f32(wp[0]);
            row[col0 + 11] = sanitize_f32(wp[1]);
            row[col0 + 12] = sanitize_f32(wp[2]);
            row[col0 + 13] = sanitize_f32(wp[3]);
        } else {
            row[col0 + 10] = 0.0f;
            row[col0 + 11] = 0.0f;
            row[col0 + 12] = 0.0f;
            row[col0 + 13] = 0.0f;
        }
    }

    // -------------------------------------------------------------------------
    // Section 4: Objective & waypoint (8 floats)
    // -------------------------------------------------------------------------
    int32_t cur_area = area_idx[obs_flat];
    int32_t held_wp = held_wp_arr[obs_flat];
    int32_t stage_i = stage_arr[b];
    int32_t safe_stage = clamp_i32(stage_i, 0, (num_stages > 1) ? (num_stages - 1) : 0);

    bool has_obj = false;
    float safe_ox = 0.0f, safe_oy = 0.0f, safe_oz = 0.0f;
    int32_t z_row = 0;

    if (!has_obj_tables) {
        #pragma unroll
        for (int c = 0; c < K_OBJECTIVE_OBS_DIM; ++c) {
            row[obj_start + c] = 0.0f;
        }
    } else {
        z_row = zones_batched ? (b * num_stages + safe_stage) : safe_stage;
        float ox = zones[z_row * zone_cols + 0];
        float oy = zones[z_row * zone_cols + 1];
        float oz = zones[z_row * zone_cols + 2];
        has_obj = f_isfinite(ox) && f_isfinite(oy) && f_isfinite(oz);
        if (has_obj) {
            safe_ox = ox;
            safe_oy = oy;
            safe_oz = oz;
            float ofwd, oright, oup, odist, odist_xy;
            ego_dir_and_dist(
                safe_ox - obs_px, safe_oy - obs_py, safe_oz - obs_pz,
                fwd_x, fwd_y, right_x, right_y,
                &ofwd, &oright, &oup, &odist, &odist_xy
            );
            row[obj_start + 0] = sanitize_f32(ofwd);
            row[obj_start + 1] = sanitize_f32(oright);
            row[obj_start + 2] = sanitize_f32(oup);
            row[obj_start + 3] = sanitize_f32(clampf(odist / K_RANGE_DENOM, 0.0f, 1.0f));
        } else {
            row[obj_start + 0] = 0.0f;
            row[obj_start + 1] = 0.0f;
            row[obj_start + 2] = 0.0f;
            row[obj_start + 3] = 0.0f;
        }

        if (!has_nav || !has_obj) {
            row[obj_start + 4] = 0.0f;
            row[obj_start + 5] = 0.0f;
            row[obj_start + 6] = 0.0f;
            row[obj_start + 7] = 0.0f;
        } else {
            int32_t goal_area = K_NO_INDEX;
            if (has_obj_area_idx) {
                int32_t o_stage = clamp_i32(safe_stage, 0, obj_area_idx_len - 1);
                int32_t oa_row = obj_area_idx_batched ? (b * obj_area_idx_len + o_stage) : o_stage;
                int32_t pre_goal = obj_area_idx[oa_row];
                if (pre_goal >= 0 && pre_goal < area_cap) {
                    goal_area = pre_goal;
                }
            }
            if (goal_area < 0) {
                int32_t n_areas = num_areas[b];
                int32_t scan_lim = (n_areas < area_cap) ? n_areas : area_cap;
                float best_d2 = pos_inf;
                int32_t best_a = K_NO_INDEX;
                int32_t c_base = centers_batched ? (b * area_cap) : 0;
                for (int32_t a = 0; a < scan_lim; ++a) {
                    const float* cc = centers + (c_base + a) * 3;
                    float dx = safe_ox - cc[0];
                    float dy = safe_oy - cc[1];
                    float dz = (safe_oz - cc[2]) * K_Z_DISTANCE_WEIGHT;
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (best_a < 0 || d2 < best_d2) {
                        best_d2 = d2;
                        best_a = a;
                    }
                }
                goal_area = best_a;
            }

            int32_t goal_limit = (has_walk_target_col != 0) ? area_cap : walk_cols;
            bool cur_valid = (cur_area >= 0) && (cur_area < walk_rows);
            bool goal_valid = (goal_area >= 0) && (goal_area < goal_limit);
            if (cur_valid && goal_valid) {
                int32_t direct_next = K_NO_INDEX;
                if (has_walk_target_col != 0) {
                    if (cur_area == goal_area && cur_area < num_areas[b]) {
                        direct_next = cur_area;
                    } else {
                        int32_t wtc_idx = wtc_batched ? (b * area_cap + goal_area) : goal_area;
                        int32_t col = walk_target_col[wtc_idx];
                        if (col >= 0 && col < walk_cols) {
                            int32_t w_row = walk_batched ? (b * walk_rows + cur_area) : cur_area;
                            direct_next = walk_next[w_row * walk_cols + col];
                        }
                    }
                } else {
                    int32_t w_row = walk_batched ? (b * walk_rows + cur_area) : cur_area;
                    direct_next = walk_next[w_row * walk_cols + goal_area];
                }
                bool held_valid = (held_wp >= 0) && (held_wp < area_cap);
                int32_t raw_next = held_valid ? held_wp : direct_next;
                bool next_valid = (raw_next >= 0) && (raw_next < area_cap);
                bool at_goal = (cur_area == goal_area);
                if (next_valid || at_goal) {
                    float wpx = safe_ox, wpy = safe_oy, wpz = safe_oz;
                    if (!at_goal) {
                        int32_t c_row = centers_batched ? (b * area_cap + raw_next) : raw_next;
                        wpx = centers[c_row * 3 + 0];
                        wpy = centers[c_row * 3 + 1];
                        wpz = centers[c_row * 3 + 2];
                    }
                    float wfwd, wright, wup, wdist, wdist_xy;
                    ego_dir_and_dist(
                        wpx - obs_px, wpy - obs_py, wpz - obs_pz,
                        fwd_x, fwd_y, right_x, right_y,
                        &wfwd, &wright, &wup, &wdist, &wdist_xy
                    );
                    row[obj_start + 4] = sanitize_f32(wfwd);
                    row[obj_start + 5] = sanitize_f32(wright);
                    row[obj_start + 6] = sanitize_f32(wup);
                    row[obj_start + 7] = sanitize_f32(clampf(wdist / K_RANGE_DENOM, 0.0f, 1.0f));
                } else {
                    row[obj_start + 4] = 0.0f;
                    row[obj_start + 5] = 0.0f;
                    row[obj_start + 6] = 0.0f;
                    row[obj_start + 7] = 0.0f;
                }
            } else {
                row[obj_start + 4] = 0.0f;
                row[obj_start + 5] = 0.0f;
                row[obj_start + 6] = 0.0f;
                row[obj_start + 7] = 0.0f;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Section 5: Hearing (6 floats)
    // -------------------------------------------------------------------------
    bool has_shot = shot_int > 0.0f;
    bool has_step = step_int > 0.0f;
    row[hearing_start + 0] = has_shot ? sanitize_f32(shot_fwd) : 0.0f;
    row[hearing_start + 1] = has_shot ? sanitize_f32(shot_right) : 0.0f;
    row[hearing_start + 2] = sanitize_f32(shot_int);
    row[hearing_start + 3] = has_step ? sanitize_f32(step_fwd) : 0.0f;
    row[hearing_start + 4] = has_step ? sanitize_f32(step_right) : 0.0f;
    row[hearing_start + 5] = sanitize_f32(step_int);

    // -------------------------------------------------------------------------
    // Section 6: Equipped weapon stats (10 floats)
    // -------------------------------------------------------------------------
    bool has_weapon = (obs_raw_wid >= 0) && (obs_raw_wid < num_firearms);
    if (has_weapon) {
        const float* wt_row = weapon_obs_tbl + clip_obs_wid * 11;
        #pragma unroll
        for (int c = 0; c < K_WEAPON_OBS_DIM; ++c) {
            row[weapon_start + c] = sanitize_f32(wt_row[c]);
        }
    } else {
        #pragma unroll
        for (int c = 0; c < K_WEAPON_OBS_DIM; ++c) {
            row[weapon_start + c] = 0.0f;
        }
    }

    // -------------------------------------------------------------------------
    // Section 7: Teammates (2 + 3 * 6 = 20 floats)
    // -------------------------------------------------------------------------
    row[tm_start + 0] = sanitize_f32(clampf(own_alive / fmaxf(own_total, 1.0f), 0.0f, 1.0f));
    row[tm_start + 1] = sanitize_f32(tanhf(vis_allies / K_ENEMY_COUNT_TANH_SCALE));
    for (int32_t k = 0; k < K_TEAMMATE_OBS_K; ++k) {
        int32_t col0 = tm_start + 2 + k * 6;
        int32_t tgt_j = t_idx[k];
        if (tgt_j < 0) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                row[col0 + c] = 0.0f;
            }
            continue;
        }
        int32_t j_flat = base_b + tgt_j;
        float dfwd, dright, dup, dist, dist_xy;
        ego_dir_and_dist(
            pos[j_flat * 3 + 0] - obs_px,
            pos[j_flat * 3 + 1] - obs_py,
            pos[j_flat * 3 + 2] - obs_pz,
            fwd_x, fwd_y, right_x, right_y,
            &dfwd, &dright, &dup, &dist, &dist_xy
        );
        row[col0 + 0] = 1.0f;
        row[col0 + 1] = sanitize_f32(dfwd);
        row[col0 + 2] = sanitize_f32(dright);
        row[col0 + 3] = sanitize_f32(dup);
        row[col0 + 4] = sanitize_f32(clampf(dist / K_RANGE_DENOM, 0.0f, 1.0f));
        row[col0 + 5] = sanitize_f32(static_cast<float>(stance[j_flat]) / 2.0f);
    }

    // -------------------------------------------------------------------------
    // Section 8: Reserved light spots (10 zeros)
    // -------------------------------------------------------------------------
    #pragma unroll
    for (int c = 0; c < K_ENEMY_LIGHT_SPOT_DIM; ++c) {
        row[light_start + c] = 0.0f;
    }

    // -------------------------------------------------------------------------
    // Section 9: Grenade cooking (2 floats)
    // -------------------------------------------------------------------------
    int32_t ck = static_cast<int32_t>(cook_kind[obs_flat]);
    int32_t hold_t = static_cast<int32_t>(cook_hold[obs_flat]);
    int32_t safe_ck = clamp_i32(ck, 0, fuse_max_idx);
    int32_t base_fuse = fuse_ticks[safe_ck];
    bool is_holding = (ck > K_ORD_NONE) && (ck < K_NUM_ORD_KINDS);
    bool can_cook = is_holding && (!obs_cook_underhand) && (!((ck == K_ORD_INCENDIARY) && obs_inc_impact));
    int32_t cooked = can_cook ? ((hold_t > fuse_start_ticks) ? (hold_t - fuse_start_ticks) : 0) : 0;
    int32_t rem_fuse = is_holding ? ((base_fuse > cooked) ? (base_fuse - cooked) : 0) : 0;
    bool is_cooking = (ck > K_ORD_NONE);
    float rem_frac = is_cooking
        ? clampf(static_cast<float>(rem_fuse) / fmaxf(static_cast<float>(base_fuse), 1.0f), 0.0f, 1.0f)
        : 0.0f;
    row[cook_start + 0] = is_cooking ? 1.0f : 0.0f;
    row[cook_start + 1] = sanitize_f32(rem_frac);

    // -------------------------------------------------------------------------
    // Section 10: L1 ordnance stock (7), own active C4 (1), and macro (10)
    // -------------------------------------------------------------------------
    if (l0_only != 0) return;

    int32_t ub_ord = underbarrel_ord_kind(static_cast<int32_t>(ub_kind_arr[obs_flat]));
    int32_t ub_ammo_v = static_cast<int32_t>(ub_ammo_arr[obs_flat]);
    if (ub_ammo_v < 0) ub_ammo_v = 0;

    #pragma unroll
    for (int kind = 2; kind < K_NUM_ORD_KINDS; ++kind) {
        int32_t base_s = static_cast<int32_t>(ord_stock[obs_flat * K_NUM_ORD_KINDS + kind]);
        if (has_pickups) {
            int32_t pk_s = static_cast<int32_t>(pickup_stock[obs_flat * K_NUM_ORD_KINDS + kind]);
            if (pk_s > base_s) base_s = pk_s;
        }
        int32_t add_s = (ub_ord > K_ORD_NONE && ub_ord == kind) ? ub_ammo_v : 0;
        float val = clampf(static_cast<float>(base_s + add_s) / K_ORD_CARRY_LIMITS[kind], 0.0f, 1.0f);
        row[l1_start + (kind - 2)] = sanitize_f32(val);
    }

    bool has_c4 = false;
    if (num_ord > 0) {
        int32_t ord_base = b * num_ord;
        for (int32_t o = 0; o < num_ord; ++o) {
            int32_t o_row = ord_base + o;
            if (ord_active[o_row] == 0u) continue;
            if (static_cast<int32_t>(ord_kind[o_row]) != K_ORD_C4) continue;
            if (static_cast<int32_t>(ord_owner[o_row]) != agent_idx) continue;
            float dx = ord_pos[o_row * 3 + 0] - obs_px;
            float dy = ord_pos[o_row * 3 + 1] - obs_py;
            float dz = ord_pos[o_row * 3 + 2] - obs_pz;
            if (dx * dx + dy * dy + dz * dz <= K_C4_DETONATE_MAX_RANGE_SQ) {
                has_c4 = true;
                break;
            }
        }
    }
    row[l1_start + K_ORDNANCE_STOCK_OBS_DIM] = has_c4 ? 1.0f : 0.0f;

    // Macro obs (10 floats)
    float team_code = (obs_team == K_TEAM_SECURITY) ? 1.0f : ((obs_team == K_TEAM_INSURGENT) ? -1.0f : 0.0f);
    float cap_b = cap_prog[b];
    float cache_hp_b = cache_hp[b];
    bool ctr_bool = counterattack[b] != 0u;
    float clock_sec = static_cast<float>(counter_ticks[b]) * dt;
    float round_time_rem = (!ctr_bool) ? clampf(clock_sec / 900.0f, 0.0f, 1.0f) : 0.0f;
    float ctr_time_rem = ctr_bool ? clampf(clock_sec / 120.0f, 0.0f, 1.0f) : 0.0f;

    bool in_cap = false;
    bool contested = false;
    bool is_cache = false;
    if (has_obj_tables && has_obj) {
        float zone_radius = (zone_cols >= 4) ? zones[z_row * zone_cols + 3] : K_DEFAULT_ZONE_RADIUS;
        is_cache = (zone_cols >= 5) && (zones[z_row * zone_cols + 4] > 0.5f);
        int32_t m_row = 0;
        bool has_sm = false;
        if (has_obj_area_mask) {
            int32_t m_stage = clamp_i32(stage_i, 0, obj_area_mask_stages - 1);
            m_row = obj_area_mask_batched ? (b * obj_area_mask_stages + m_stage) : m_stage;
            has_sm = has_stage_mask[m_row] != 0u;
        }
        in_cap = agent_in_zone_check(
            obs_px, obs_py, obs_pz, cur_area,
            has_obj, safe_ox, safe_oy, safe_oz, zone_radius,
            has_obj_area_mask, has_sm, m_row, obj_area_mask_areas, obj_mask
        );
        if (!is_cache) {
            int32_t sec_in = 0;
            int32_t ins_in = 0;
            for (int32_t j = 0; j < num_agents; ++j) {
                int32_t j_flat = base_b + j;
                int32_t af = static_cast<int32_t>(agent_flags[j_flat]);
                if ((af & K_AF_ACTIVE) == 0 || (af & K_AF_ALIVE) == 0) continue;
                int32_t j_team = static_cast<int32_t>(team[j_flat]);
                if (j_team != K_TEAM_SECURITY && j_team != K_TEAM_INSURGENT) continue;
                bool in_z = agent_in_zone_check(
                    pos[j_flat * 3 + 0], pos[j_flat * 3 + 1], pos[j_flat * 3 + 2], area_idx[j_flat],
                    has_obj, safe_ox, safe_oy, safe_oz, zone_radius,
                    has_obj_area_mask, has_sm, m_row, obj_area_mask_areas, obj_mask
                );
                if (in_z) {
                    if (j_team == K_TEAM_SECURITY) {
                        sec_in += 1;
                    } else {
                        ins_in += 1;
                    }
                    if (sec_in > 0 && ins_in > 0) {
                        contested = true;
                        break;
                    }
                }
            }
        }
    }
    float cache_bc = is_cache ? (cache_hp_b / K_DEFAULT_INITIAL_CACHE_HEALTH) : 0.0f;

    int32_t macro_start = l1_start + K_ORDNANCE_STOCK_OBS_DIM + K_L1_C4_ACTIVE_OBS_DIM;
    row[macro_start + 0] = sanitize_f32(team_code);
    row[macro_start + 1] = sanitize_f32(static_cast<float>(stage_i));
    row[macro_start + 2] = sanitize_f32(cap_b);
    row[macro_start + 3] = sanitize_f32(cache_bc);
    row[macro_start + 4] = ctr_bool ? 1.0f : 0.0f;
    row[macro_start + 5] = sanitize_f32(round_time_rem);
    row[macro_start + 6] = sanitize_f32(ctr_time_rem);
    row[macro_start + 7] = in_cap ? 1.0f : 0.0f;
    row[macro_start + 8] = contested ? 1.0f : 0.0f;
    row[macro_start + 9] = is_cache ? 1.0f : 0.0f;
}
"""

CUDA_OBS_AGENTS_SOURCE: Final[str] = _build_obs_constants_header() + _CUDA_OBS_BODY


def supports_cuda_obs(
    state: SimState,
    config: SimConfig,
    *,
    start_agent: int = 0,
    stop_agent: int | None = None,
    tables: SimStaticTables | None = None,
) -> bool:
    """Return ``True`` when the fused CUDA FFI obs kernel supports ``(state, config, slice, tables)``."""
    num_agents = int(state.agents.alive.shape[1])
    end_agent = num_agents if stop_agent is None else stop_agent
    if start_agent < 0 or end_agent < start_agent or end_agent > num_agents:
        return False
    num_slice = end_agent - start_agent
    if num_slice > _MAX_CUDA_GRID_Y:
        return False
    if int(config.caps.rays) < 0:
        return False
    return not (
        tables is not None
        and tables.objective_zones is not None
        and int(tables.objective_zones.shape[-2]) > 0
        and int(tables.objective_zones.shape[-1]) < 3
    )


def build_obs_agents_cuda(
    state: SimState,
    config: SimConfig,
    *,
    start_agent: int,
    stop_agent: int,
    obs_width: int,
    l0_only: bool,
    tables: SimStaticTables | None,
    fired: jax.Array | None,
    enemy_yaw_known: jax.Array | None,
    weapon_obs_table: jax.Array,
    enemy_prop_table_with_knife: jax.Array,
    first_rocket_idx: jax.Array | None,
    aim_noise: tuple[jax.Array, jax.Array, jax.Array] | None,
    weapon_dropout: jax.Array | None,
) -> jax.Array:
    """Run the fused 2D-grid CUDA FFI kernel for ``build_obs_agents`` and return ``float32[B, K, obs_width]``."""
    agents, perc = state.agents, state.perception
    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    num_slice = stop_agent - start_agent
    if batch_size == 0 or num_slice == 0:
        return jnp.zeros((batch_size, num_slice, obs_width), dtype=jnp.float32)

    total_agents, num_rays = batch_size * num_agents, int(config.caps.rays)
    et = (
        tables.explosive_tables
        if (tables is not None and isinstance(tables.explosive_tables, ExplosivesTables))
        else default_explosives_tables()
    )
    fuse_ticks = et.fuse_ticks.astype(jnp.int32)
    af_flat, sight_flat, of_flat = _pack_agent_and_obs_flags_slice(
        state,
        start_agent=start_agent,
        stop_agent=stop_agent,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
    )
    obj_meta, (zones_2d, centers_2d, walk_2d, wtc_1d, num_areas_1d, oa_idx_1d, obj_mask_2d, has_sm_1d) = (
        _prepare_obj_nav_buffers(tables, batch_size=batch_size, l0_only=l0_only)
    )
    has_aim_noise = aim_noise is not None
    yaw_n, pitch_n, sp_n = (
        (
            aim_noise[0].astype(jnp.float32).reshape(batch_size * num_slice),
            aim_noise[1].astype(jnp.float32).reshape(batch_size * num_slice),
            aim_noise[2].astype(jnp.float32).reshape(batch_size * num_slice),
        )
        if aim_noise is not None
        else (jnp.zeros((1,), dtype=jnp.float32),) * 3
    )
    has_dropout = weapon_dropout is not None
    dropout_k = int(weapon_dropout.shape[-1]) if weapon_dropout is not None else 0
    dropout_u8 = (
        weapon_dropout.astype(jnp.uint8).reshape(batch_size * num_slice, dropout_k)
        if weapon_dropout is not None
        else jnp.zeros((1, 1), dtype=jnp.uint8)
    )
    ray_2d = (
        perc.ray_ring.astype(jnp.float32).reshape(total_agents, num_rays * 3)
        if num_rays > 0
        else jnp.zeros((1, 1), dtype=jnp.float32)
    )
    has_pickups, num_ord, pickup_stock_2d, ord_act_1d, ord_kind_1d, ord_owner_1d, ord_pos_2d = (
        _prepare_optional_l1_buffers(state, batch_size=batch_size, total_agents=total_agents, l0_only=l0_only)
    )
    rocket_idx_1d = (
        jnp.asarray(first_rocket_idx, dtype=jnp.int32).reshape(1)
        if first_rocket_idx is not None
        else jnp.full((1,), -1, dtype=jnp.int32)
    )

    grid_x = (batch_size + CUDA_OBS_BLOCK_B - 1) // CUDA_OBS_BLOCK_B
    out_spec = jax.ShapeDtypeStruct((batch_size, num_slice, obs_width), jnp.float32)
    launcher = make_cuda_ffi_call(
        CUDA_OBS_AGENTS_SOURCE,
        CUDA_OBS_AGENTS_KERNEL_NAME,
        out_spec,
        grid=(grid_x, num_slice, 1),
        block=(CUDA_OBS_BLOCK_B, 1, 1),
        i32_args=(
            batch_size,
            num_agents,
            start_agent,
            num_slice,
            num_rays,
            obs_width,
            int(l0_only),
            int(bool(config.enable_sound_perception)),
            int(has_aim_noise),
            int(has_dropout),
            dropout_k,
            int(weapon_obs_table.shape[0]),
            int(enemy_prop_table_with_knife.shape[0]) - 1,
            int(first_rocket_idx is not None),
            max(int(fuse_ticks.shape[0]) - 1, 0),
            max(1, round(COOK_FUSE_START_SECONDS / float(config.dt))),
            int(obj_meta["has_obj_tables"]),
            int(obj_meta["zones_batched"]),
            int(obj_meta["num_stages"]),
            int(obj_meta["zone_cols"]),
            int(obj_meta["has_nav"]),
            int(obj_meta["area_cap"]),
            int(obj_meta["walk_rows"]),
            int(obj_meta["walk_cols"]),
            int(obj_meta["centers_batched"]),
            int(obj_meta["walk_batched"]),
            int(obj_meta["has_walk_target_col"]),
            int(obj_meta["wtc_batched"]),
            int(obj_meta["has_obj_area_idx"]),
            int(obj_meta["obj_area_idx_batched"]),
            int(obj_meta["obj_area_idx_len"]),
            int(has_pickups),
            int(num_ord),
            int(obj_meta["has_obj_area_mask"]),
            int(obj_meta["obj_area_mask_batched"]),
            int(obj_meta["obj_area_mask_stages"]),
            int(obj_meta["obj_area_mask_areas"]),
        ),
        f32_args=(float(config.dt),),
    )

    return launcher(
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.vel.astype(jnp.float32).reshape(total_agents, 3),
        agents.yaw.astype(jnp.float32).reshape(total_agents),
        agents.pitch.astype(jnp.float32).reshape(total_agents),
        agents.stance.astype(jnp.int8).reshape(total_agents),
        agents.health.astype(jnp.float32).reshape(total_agents),
        agents.stamina.astype(jnp.float32).reshape(total_agents),
        agents.motor.stamina_max.astype(jnp.float32).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        agents.area_idx.astype(jnp.int32).reshape(total_agents),
        agents.waypoint_area_idx.astype(jnp.int32).reshape(total_agents),
        af_flat,
        sight_flat,
        of_flat,
        agents.motor.stance_timer.astype(jnp.float32).reshape(total_agents),
        agents.motor.lean.astype(jnp.float32).reshape(total_agents),
        agents.motor.crouch_frac.astype(jnp.float32).reshape(total_agents),
        agents.motor.crawl_time.astype(jnp.float32).reshape(total_agents),
        agents.motor.weapon_ready_timer.astype(jnp.float32).reshape(total_agents),
        agents.motor.sprint_time.astype(jnp.float32).reshape(total_agents),
        agents.weapon.sights_up.astype(jnp.float32).reshape(total_agents),
        agents.weapon.ammo_in_clip.astype(jnp.int16).reshape(total_agents),
        agents.weapon.ammo_reserve.astype(jnp.int16).reshape(total_agents),
        agents.weapon.slot.astype(jnp.int8).reshape(total_agents),
        agents.weapon.other_slot_weapon_id.astype(jnp.int32).reshape(total_agents),
        agents.weapon.other_slot_clip.astype(jnp.int16).reshape(total_agents),
        agents.weapon.reload_kind.astype(jnp.int8).reshape(total_agents),
        agents.weapon.reload_elapsed.astype(jnp.float32).reshape(total_agents),
        agents.weapon.draw_timer.astype(jnp.float32).reshape(total_agents),
        agents.weapon.fire_cooldown.astype(jnp.float32).reshape(total_agents),
        agents.weapon.melee_cooldown.astype(jnp.float32).reshape(total_agents),
        agents.weapon.weapon_id.astype(jnp.int32).reshape(total_agents),
        perc.blind_ticks.astype(jnp.int16).reshape(total_agents),
        perc.deaf_ticks.astype(jnp.int16).reshape(total_agents),
        perc.deaf_hearing_scale.astype(jnp.float32).reshape(total_agents),
        perc.suppression.astype(jnp.float32).reshape(total_agents),
        agents.frag_stock.astype(jnp.int16).reshape(total_agents),
        agents.throw_busy_timer.astype(jnp.float32).reshape(total_agents),
        agents.cooking_kind.astype(jnp.int8).reshape(total_agents),
        agents.cooking_hold_ticks.astype(jnp.int16).reshape(total_agents),
        agents.ordnance_stock.astype(jnp.int16).reshape(total_agents, NUM_ORD_KINDS),
        ray_2d,
        weapon_obs_table.astype(jnp.float32),
        enemy_prop_table_with_knife.astype(jnp.float32),
        rocket_idx_1d,
        fuse_ticks,
        state.objectives.stage.astype(jnp.int32).reshape(batch_size),
        zones_2d,
        centers_2d,
        walk_2d,
        wtc_1d,
        num_areas_1d,
        oa_idx_1d,
        yaw_n,
        pitch_n,
        sp_n,
        dropout_u8,
        pickup_stock_2d,
        agents.weapon.underbarrel_kind.astype(jnp.int8).reshape(total_agents),
        agents.weapon.underbarrel_ammo.astype(jnp.int16).reshape(total_agents),
        ord_act_1d,
        ord_kind_1d,
        ord_owner_1d,
        ord_pos_2d,
        state.objectives.capture_progress.astype(jnp.float32).reshape(batch_size),
        state.objectives.cache_health.astype(jnp.float32).reshape(batch_size),
        state.objectives.counterattack.astype(jnp.uint8).reshape(batch_size),
        state.objectives.counter_ticks.astype(jnp.int32).reshape(batch_size),
        obj_mask_2d,
        has_sm_1d,
        agents.motor.eye_height.astype(jnp.float32).reshape(total_agents),
    )


def build_obs_single_cuda(
    state: SimState,
    config: SimConfig,
    *,
    agent_idx: int,
    obs_width: int,
    l0_only: bool,
    tables: SimStaticTables | None,
    fired: jax.Array | None,
    enemy_yaw_known: jax.Array | None,
    weapon_obs_table: jax.Array,
    enemy_prop_table_with_knife: jax.Array,
    first_rocket_idx: jax.Array | None,
    aim_noise: tuple[jax.Array, jax.Array, jax.Array] | None,
    weapon_dropout: jax.Array | None,
) -> jax.Array:
    """Run the fused CUDA FFI kernel for ``build_obs_single`` and return ``float32[B, obs_width]``."""
    return build_obs_agents_cuda(
        state,
        config,
        start_agent=agent_idx,
        stop_agent=agent_idx + 1,
        obs_width=obs_width,
        l0_only=l0_only,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        weapon_obs_table=weapon_obs_table,
        enemy_prop_table_with_knife=enemy_prop_table_with_knife,
        first_rocket_idx=first_rocket_idx,
        aim_noise=None if aim_noise is None else (aim_noise[0][:, None], aim_noise[1][:, None], aim_noise[2][:, None]),
        weapon_dropout=None if weapon_dropout is None else weapon_dropout[:, None, :],
    )[:, 0, :]


__all__ = [
    "CUDA_OBS_AGENTS_KERNEL_NAME",
    "CUDA_OBS_AGENTS_SOURCE",
    "CUDA_OBS_BLOCK_B",
    "build_obs_agents_cuda",
    "build_obs_single_cuda",
    "supports_cuda_obs",
]
