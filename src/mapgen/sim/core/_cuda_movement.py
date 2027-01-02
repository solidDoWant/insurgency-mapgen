"""Fused native CUDA C++ (NVRTC + ``jax.ffi``) movement step kernel.

Replaces the four separate per-tick Pallas-Triton movement kernels inside
:func:`mapgen.sim.core.movement.step_movement` (``sample_headroom_pallas``,
``lean_wall_blocked_pallas``, ``integrate_substeps_pallas``, and
``separation_slide_and_area_pallas``) plus the surrounding XLA stance, view/lean,
sprint/slide, jump, stamina, crawl, and weapon-ready glue with a single fused
SIMT CUDA C++ kernel (``cuda_movement_step_kernel``).

Multiple batch lanes are packed into each thread block (up to 256 threads/block,
``lanes_per_block = min(B, max(1, 256 // A))``) so every agent in a lane runs
per-agent movement substeps independently in SIMT registers, publishes its
post-substep ``(pos, team, sep_live)`` to fast ``__shared__`` memory with a
single ``__syncthreads()``, and then performs pairwise agent-agent separation,
gated separation wall-slide, and ``area_grid`` nearest-area lookup — all inside
one command-buffer-compatible ``cuLaunchKernel`` call.
"""

from __future__ import annotations

import json
import math
from typing import Final, Protocol

import jax
import jax.numpy as jnp

from mapgen.model.navgraph import LADDER_SPEED
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import jumping, settings, stamina, turning, weightmotion
from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._cuda_ffi import make_cuda_ffi_call
from mapgen.sim.core.doors import (
    active_breakable_blocks,
    active_door_blocks,
    resolve_breakable_tables,
    resolve_door_tables,
)
from mapgen.sim.core.movement_pallas import (
    _AreaGridFlat,
    _DynamicObstacles,
    _flatten_area_grid_tables,
    _flatten_hull_pair,
    supports_pallas_area_grid,
    supports_pallas_multifloor,
)
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    AgentState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
)
from mapgen.sim.flash import GOLDEN_FILE
from mapgen.sim.hullfield import CELL, GRAVITY, HULL_HALF_WIDTH, STANCE_HEIGHTS, STEP_HEIGHT
from mapgen.sim.keepapart import PUSH as KEEPAPART_PUSH
from mapgen.sim.keepapart import REACH as KEEPAPART_REACH
from mapgen.sim.limits import MAX_CROUCH_SPEED, MAX_SPEED, RUN_SPEED
from mapgen.sim.movement import BACK_MOVE_FRACTION, PRONE_SPEED, SIDE_MOVE_FRACTION
from mapgen.sim.policy import STANCES

CUDA_MOVEMENT_STEP_KERNEL_NAME: Final[str] = "cuda_movement_step_kernel"
MAX_CUDA_MOVEMENT_AGENTS: Final[int] = 256
_MAX_BLOCK_THREADS: Final[int] = 256

_ENGINE_TICKS_PER_SECOND: Final[int] = 64
_SLIDE_DURATION_SECONDS: Final[float] = 0.531
_SLIDE_DISTANCE_UNITS: Final[float] = 136.7
_SLIDE_FAST_SPEED: Final[float] = 270.0
_SLIDE_FAST_SECONDS: Final[float] = 0.4
_SLIDE_END_SPEED: Final[float] = (_SLIDE_DISTANCE_UNITS - _SLIDE_FAST_SPEED * _SLIDE_FAST_SECONDS) / (
    _SLIDE_DURATION_SECONDS - _SLIDE_FAST_SECONDS
)
_LEAN_BOX_HALF: Final[float] = 12.0
_LEAN_SHOT_LEFT_STAND_Y: Final[float] = 14.0
_LEAN_SHOT_RIGHT_STAND_Y: Final[float] = -27.0


class _MoveActionLike(Protocol):
    @property
    def move_xy(self) -> jax.Array: ...
    @property
    def yaw_delta(self) -> jax.Array: ...
    @property
    def pitch_delta(self) -> jax.Array: ...
    @property
    def want_stance(self) -> jax.Array: ...
    @property
    def want_sprint(self) -> jax.Array: ...
    @property
    def want_jump(self) -> jax.Array: ...
    @property
    def want_slide(self) -> jax.Array: ...
    @property
    def want_lean(self) -> jax.Array: ...


def _read_golden_ticks(prefix: str, suffix: str, *, required: bool) -> float:
    values = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]
    ticks = {
        int(entry["expected"])
        for entry in values
        if str(entry["name"]).startswith(prefix) and str(entry["name"]).endswith(suffix)
    }
    if not ticks:
        if required:
            raise ValueError(f"missing golden entries matching {prefix}*{suffix}")
        return 0.0
    moving = {t for t in ticks if t > 0}
    if len(moving) != 1:
        raise ValueError(f"golden entries matching {prefix}*{suffix} disagree: {sorted(ticks)}")
    return float(moving.pop()) / _ENGINE_TICKS_PER_SECOND


def _f32_lit(val: float) -> str:
    return f"{float(val)!r}f"


def _build_constants_header() -> str:
    lean_sec = _read_golden_ticks("lean.", ".ticks", required=True)
    crouch_sec = _read_golden_ticks("stance_ticks.", ".stand.crouch.ticks", required=True)
    stand_up_sec = _read_golden_ticks("stance_ticks.", ".crouch.stand.ticks", required=True)
    prone_down_sec = _read_golden_ticks("stance_ticks.", ".stand.prone.ticks", required=False)
    prone_from_crouch_sec = _read_golden_ticks("stance_ticks.", ".crouch.prone.ticks", required=False)
    prone_up_sec = _read_golden_ticks("stance_ticks.", ".prone.stand.ticks", required=False)
    prone_thresh = 0.85
    prone_rise_stand = crouch_sec + prone_thresh
    prone_rise_crouch = prone_thresh

    turn_states = (*STANCES, "sprint", "crawl", "lean")
    turn_rows = tuple((lim.yaw, lim.pitch) for lim in (turning.turn_limit(s) for s in turn_states))
    prone_lim = turning.prone_limit()
    prone_yaw_amt = float(prone_lim.yaw_amount or 80.0)
    prone_yaw_app = float(prone_lim.yaw_approach or 20.0)
    prone_yaw_frac = float(prone_lim.fraction or 0.0)

    gv = settings.GAME_VALUES
    fall_scale = float(jumping.FALL_FULL_HEALTH / (gv.fall_speed_fatal - gv.fall_speed_safe))

    lines = [
        f"static constexpr int32_t K_NO_INDEX = {int(NO_INDEX)};",
        f"static constexpr int8_t K_STANCE_STAND = {int(STANCE_STAND)};",
        f"static constexpr int8_t K_STANCE_CROUCH = {int(STANCE_CROUCH)};",
        f"static constexpr int8_t K_STANCE_PRONE = {int(STANCE_PRONE)};",
        f"static constexpr float K_PI_OVER_180 = {_f32_lit(math.pi / 180.0)};",
        f"static constexpr float K_TIME_SLACK = {_f32_lit(1e-3)};",
        f"static constexpr float K_AIR_TOUCH_TOL = {_f32_lit(1e-3)};",
        f"static constexpr float K_MAX_VIEW_PITCH = {_f32_lit(89.0)};",
        f"static constexpr float K_MAX_PRONE_ENTER_PITCH = {_f32_lit(10.0)};",
        f"static constexpr float K_CRAWL_TURNS_BODY_ABOVE = {_f32_lit(1.0)};",
        f"static constexpr float K_STEP_HEIGHT = {_f32_lit(STEP_HEIGHT)};",
        f"static constexpr float K_GRAVITY = {_f32_lit(GRAVITY)};",
        f"static constexpr float K_FULL_HEALTH = {_f32_lit(FULL_HEALTH)};",
        f"static constexpr float K_STANCE_H0 = {_f32_lit(STANCE_HEIGHTS[0])};",
        f"static constexpr float K_STANCE_H1 = {_f32_lit(STANCE_HEIGHTS[1])};",
        f"static constexpr float K_STANCE_H2 = {_f32_lit(STANCE_HEIGHTS[2])};",
        f"static constexpr float K_STAND_EYE_H = {_f32_lit(EYE_HEIGHT)};",
        f"static constexpr float K_CROUCH_EYE_H = {_f32_lit(44.0)};",
        f"static constexpr float K_CROUCH_ADS_LIFT = {_f32_lit(9.0)};",
        f"static constexpr float K_PRONE_EYE_H = {_f32_lit(16.0)};",
        f"static constexpr float K_LEAN_SPEED = {_f32_lit(1.0 / lean_sec)};",
        f"static constexpr float K_CROUCH_SEC = {_f32_lit(crouch_sec)};",
        f"static constexpr float K_STAND_UP_SEC = {_f32_lit(stand_up_sec)};",
        f"static constexpr float K_PRONE_DOWN_SEC = {_f32_lit(prone_down_sec)};",
        f"static constexpr float K_PRONE_FROM_CROUCH_SEC = {_f32_lit(prone_from_crouch_sec)};",
        f"static constexpr float K_PRONE_TO_CROUCH_SEC = {_f32_lit(0.5)};",
        f"static constexpr float K_PRONE_UP_SEC = {_f32_lit(prone_up_sec)};",
        f"static constexpr float K_PRONE_THRESH_SEC = {_f32_lit(prone_thresh)};",
        f"static constexpr float K_PRONE_RISE_STAND = {_f32_lit(prone_rise_stand)};",
        f"static constexpr float K_PRONE_RISE_CROUCH = {_f32_lit(prone_rise_crouch)};",
        f"static constexpr float K_LEAN_BOX_HALF = {_f32_lit(_LEAN_BOX_HALF)};",
        f"static constexpr float K_LEAN_L0_Y = {_f32_lit(14.0)};",
        f"static constexpr float K_LEAN_L0_Z = {_f32_lit(-11.0)};",
        f"static constexpr float K_LEAN_L1_Y = {_f32_lit(11.0)};",
        f"static constexpr float K_LEAN_L1_Z = {_f32_lit(-2.0)};",
        f"static constexpr float K_LEAN_R0_Y = {_f32_lit(-27.0)};",
        f"static constexpr float K_LEAN_R0_Z = {_f32_lit(-11.0)};",
        f"static constexpr float K_LEAN_R1_Y = {_f32_lit(-25.0)};",
        f"static constexpr float K_LEAN_R1_Z = {_f32_lit(-2.0)};",
        f"static constexpr float K_LEAN_HEAD_L = {_f32_lit(16.73)};",
        f"static constexpr float K_LEAN_HEAD_R = {_f32_lit(-29.66)};",
        f"static constexpr float K_LEAN_MOV_L0 = {_f32_lit(8.0 / 14.0)};",
        f"static constexpr float K_LEAN_MOV_L1 = {_f32_lit(5.0 / 11.0)};",
        f"static constexpr float K_LEAN_MOV_R0 = {_f32_lit(12.0 / 27.0)};",
        f"static constexpr float K_LEAN_MOV_R1 = {_f32_lit(8.0 / 25.0)};",
        f"static constexpr float K_LEAN_MOV_SPEED = {_f32_lit(1.0)};",
        f"static constexpr float K_SLIDE_FAST_SPEED = {_f32_lit(_SLIDE_FAST_SPEED)};",
        f"static constexpr float K_SLIDE_FAST_SEC = {_f32_lit(_SLIDE_FAST_SECONDS)};",
        f"static constexpr float K_SLIDE_END_SPEED = {_f32_lit(_SLIDE_END_SPEED)};",
        f"static constexpr float K_SLIDE_MIN_SPRINT = {_f32_lit(1.2)};",
        f"static constexpr float K_PRONE_YAW_AMT = {_f32_lit(prone_yaw_amt)};",
        f"static constexpr float K_PRONE_YAW_APP = {_f32_lit(prone_yaw_app)};",
        f"static constexpr float K_PRONE_YAW_FRAC = {_f32_lit(prone_yaw_frac)};",
        f"static constexpr float K_JUMP_WAIT = {_f32_lit(jumping.JUMP_WAIT)};",
        f"static constexpr float K_TAKE_OFF_SPEED = {_f32_lit(jumping.TAKE_OFF_SPEED)};",
        f"static constexpr float K_DEFAULT_STAM_MAX = {_f32_lit(float(stamina.stamina_max(60.0)))};",
        f"static constexpr float K_STAM_SPRINT_TAKE = {_f32_lit(stamina.SPRINT_TAKE)};",
        f"static constexpr float K_STAM_REGAIN = {_f32_lit(stamina.REGAIN)};",
        f"static constexpr float K_STAM_JUMP_TAKE = {_f32_lit(stamina.JUMP_TAKE)};",
        f"static constexpr float K_STAM_DMG_FRAC = {_f32_lit(stamina.DAMAGE_TAKE_FRAC)};",
        f"static constexpr float K_PRONE_SPEED = {_f32_lit(PRONE_SPEED)};",
        f"static constexpr float K_CROUCH_SPEED = {_f32_lit(MAX_CROUCH_SPEED)};",
        f"static constexpr float K_RUN_SPEED = {_f32_lit(RUN_SPEED)};",
        f"static constexpr float K_MAX_SPEED = {_f32_lit(MAX_SPEED)};",
        f"static constexpr float K_ADS_SPEED_SCALE = {_f32_lit(0.6)};",
        f"static constexpr float K_RELOAD_SPEED_SCALE = {_f32_lit(0.75)};",
        f"static constexpr float K_BACK_MOVE_FRAC = {_f32_lit(BACK_MOVE_FRACTION)};",
        f"static constexpr float K_SIDE_MOVE_FRAC = {_f32_lit(SIDE_MOVE_FRACTION)};",
        f"static constexpr float K_LADDER_SPEED = {_f32_lit(LADDER_SPEED)};",
        f"static constexpr float K_STOP_SPEED_STAND = {_f32_lit(weightmotion.STOP_SPEED)};",
        f"static constexpr float K_STOP_SPEED_LOW = {_f32_lit(gv.stop_speed_low)};",
        f"static constexpr float K_FRICTION = {_f32_lit(weightmotion.FRICTION[0][1])};",
        f"static constexpr float K_ACCEL = {_f32_lit(weightmotion.ACCELERATION[0][1])};",
        f"static constexpr float K_ACCEL_FLOOR = {_f32_lit(weightmotion.ACCELERATE_FLOOR)};",
        f"static constexpr float K_AIR_ACCEL = {_f32_lit(weightmotion.AIR_ACCELERATION)};",
        f"static constexpr float K_AIR_GAIN_SPEED = {_f32_lit(weightmotion.AIR_GAIN_SPEED)};",
        f"static constexpr float K_FALL_SAFE = {_f32_lit(gv.fall_speed_safe)};",
        f"static constexpr float K_FALL_SCALE = {_f32_lit(fall_scale)};",
        f"static constexpr float K_FALL_THRESH = {_f32_lit(gv.fall_damage_threshold)};",
        f"static constexpr float K_KEEPAPART_REACH = {_f32_lit(KEEPAPART_REACH)};",
        f"static constexpr float K_KEEPAPART_PUSH = {_f32_lit(KEEPAPART_PUSH)};",
        f"static constexpr float K_CRAWL_MIN_SPEED = {_f32_lit(5.0)};",
        f"static constexpr float K_CRAWL_LOWER_SEC = {_f32_lit(gv.crawl_grace)};",
        f"static constexpr float K_WEAPON_RAISE_SEC = {_f32_lit(0.25)};",
        "static __device__ __forceinline__ float turn_limit_yaw(int32_t row) {",
        "    switch (row) {",
        *[f"        case {i}: return {_f32_lit(r[0])};" for i, r in enumerate(turn_rows)],
        f"        default: return {_f32_lit(turn_rows[0][0])};",
        "    }",
        "}",
        "static __device__ __forceinline__ float turn_limit_pitch(int32_t row) {",
        "    switch (row) {",
        *[f"        case {i}: return {_f32_lit(r[1])};" for i, r in enumerate(turn_rows)],
        f"        default: return {_f32_lit(turn_rows[0][1])};",
        "    }",
        "}",
    ]
    return "\n".join(lines) + "\n"


_CUDA_TYPEDEFS: Final[str] = """typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
"""

_CUDA_MOVEMENT_BODY: Final[str] = r"""
static __device__ __forceinline__ float f_pos_inf() { return __int_as_float(0x7f800000); }
static __device__ __forceinline__ float f_neg_inf() { return __int_as_float(0xff800000); }
static __device__ __forceinline__ float f_nan() { return __int_as_float(0x7fc00000); }
static __device__ __forceinline__ bool f_isnan(float x) { return x != x; }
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

static __device__ __forceinline__ float prone_yaw_deltaf(float change, float offset) {
    float side = (change < 0.0f) ? -1.0f : 1.0f;
    float asked = fabsf(change);
    float start = side * offset;
    float free_arc = clampf(K_PRONE_YAW_AMT - K_PRONE_YAW_APP - start, 0.0f, asked);
    float past = fmaxf(start + free_arc - (K_PRONE_YAW_AMT - K_PRONE_YAW_APP), 0.0f);
    float loss = fmaxf((1.0f - K_PRONE_YAW_FRAC) / fmaxf(K_PRONE_YAW_APP, 1e-3f), 1e-6f);
    float slowed = (1.0f / loss - past) * (1.0f - expf(-loss * (asked - free_arc)));
    float end = clampf(start + free_arc + slowed, -K_PRONE_YAW_AMT, K_PRONE_YAW_AMT);
    return side * (end - start);
}

static __device__ __forceinline__ float stance_heightf(int8_t st) {
    return (st == K_STANCE_PRONE) ? K_STANCE_H2 : ((st == K_STANCE_CROUCH) ? K_STANCE_H1 : K_STANCE_H0);
}

static __device__ __forceinline__ float stance_eye_heightf(int8_t st, float sights_frac) {
    if (st == K_STANCE_PRONE) return K_PRONE_EYE_H;
    if (st == K_STANCE_CROUCH) return K_CROUCH_EYE_H + K_CROUCH_ADS_LIFT * sights_frac;
    return K_STAND_EYE_H;
}

static __device__ __forceinline__ float stance_trans_durf(int8_t from_s, int8_t to_s) {
    if (to_s == K_STANCE_PRONE) {
        return (from_s == K_STANCE_CROUCH) ? K_PRONE_FROM_CROUCH_SEC : K_PRONE_DOWN_SEC;
    }
    if (from_s == K_STANCE_PRONE) {
        return (to_s == K_STANCE_CROUCH) ? K_PRONE_TO_CROUCH_SEC : K_PRONE_UP_SEC;
    }
    return (to_s == K_STANCE_CROUCH) ? K_CROUCH_SEC : K_STAND_UP_SEC;
}

static __device__ __forceinline__ int32_t hull_offset(
    int32_t b, int32_t l, int32_t gx, int32_t gy,
    int32_t hull_batched, int32_t num_layers, int32_t grid_w, int32_t grid_h
) {
    int32_t row = hull_batched ? ((b * num_layers + l) * grid_w + gx) : (l * grid_w + gx);
    return row * grid_h + gy;
}

static __device__ __forceinline__ void sample_ceiling_and_headroom(
    const float* __restrict__ hull_grid,
    const float* __restrict__ hull_free,
    float px, float py, float cur_z,
    float ox, float oy,
    int32_t b,
    float max_rise,
    int32_t hull_batched, int32_t num_layers, int32_t grid_w, int32_t grid_h, int32_t span,
    float cell_size, float body_radius,
    float* out_ceil, float* out_head
) {
    float inv_cell = 1.0f / cell_size;
    float limit_z = cur_z + max_rise;
    int32_t base_x = static_cast<int32_t>(floorf((px - body_radius - ox) * inv_cell - 0.5f)) + 1;
    int32_t base_y = static_cast<int32_t>(floorf((py - body_radius - oy) * inv_cell - 0.5f)) + 1;
    float px_hi = px + body_radius;
    float py_hi = py + body_radius;

    float min_ceil = f_pos_inf();
    float min_head = f_pos_inf();
    for (int32_t ix = 0; ix < span; ++ix) {
        int32_t gx = base_x + ix;
        float cx = ox + (static_cast<float>(gx) + 0.5f) * cell_size;
        if (cx > px_hi) break;
        if (gx < 0 || gx >= grid_w) continue;
        for (int32_t iy = 0; iy < span; ++iy) {
            int32_t gy = base_y + iy;
            float cy = oy + (static_cast<float>(gy) + 0.5f) * cell_size;
            if (cy > py_hi) break;
            if (gy < 0 || gy >= grid_h) continue;
            bool has_layer = false;
            float best_floor = f_neg_inf();
            float best_free = f_pos_inf();
            for (int32_t l = 0; l < num_layers; ++l) {
                int32_t off = hull_offset(b, l, gx, gy, hull_batched, num_layers, grid_w, grid_h);
                float f_l = hull_grid[off];
                float free_l = hull_free[off];
                float ceil_l = f_l + free_l;
                if (f_isfinite(f_l) && (f_l <= limit_z) && (ceil_l > cur_z)) {
                    if (!has_layer || f_l > best_floor) {
                        best_floor = f_l;
                        best_free = free_l;
                        has_layer = true;
                    }
                }
            }
            if (has_layer) {
                float layer_ceil = best_floor + best_free;
                float layer_head = layer_ceil - fmaxf(cur_z, best_floor);
                min_ceil = fminf(min_ceil, layer_ceil);
                min_head = fminf(min_head, layer_head);
            }
        }
    }
    *out_ceil = min_ceil;
    *out_head = min_head;
}

static __device__ __forceinline__ bool sample_hullfield_floor(
    const float* __restrict__ hull_grid,
    const float* __restrict__ hull_free,
    float px, float py, float cur_z,
    float ox, float oy,
    int32_t b,
    float max_rise, float body_h,
    int32_t hull_batched, int32_t num_layers, int32_t grid_w, int32_t grid_h, int32_t span,
    float cell_size, float body_radius,
    float* out_sup_z
) {
    float inv_cell = 1.0f / cell_size;
    float limit_z = cur_z + max_rise;
    int32_t base_x = static_cast<int32_t>(floorf((px - body_radius - ox) * inv_cell - 0.5f)) + 1;
    int32_t base_y = static_cast<int32_t>(floorf((py - body_radius - oy) * inv_cell - 0.5f)) + 1;
    float px_hi = px + body_radius;
    float py_hi = py + body_radius;

    bool has_sup = false;
    float sup = f_neg_inf();
    for (int32_t ix = 0; ix < span; ++ix) {
        int32_t gx = base_x + ix;
        float cx = ox + (static_cast<float>(gx) + 0.5f) * cell_size;
        if (cx > px_hi) break;
        for (int32_t iy = 0; iy < span; ++iy) {
            int32_t gy = base_y + iy;
            float cy = oy + (static_cast<float>(gy) + 0.5f) * cell_size;
            if (cy > py_hi) break;
            if (gx < 0 || gx >= grid_w || gy < 0 || gy >= grid_h) {
                *out_sup_z = cur_z;
                return false;
            }
            bool cell_ok = false;
            float pt_floor = f_neg_inf();
            for (int32_t l = 0; l < num_layers; ++l) {
                int32_t off = hull_offset(b, l, gx, gy, hull_batched, num_layers, grid_w, grid_h);
                float f_l = hull_grid[off];
                float free_l = hull_free[off];
                if (f_isfinite(f_l) && (f_l <= limit_z) && f_isfinite(free_l)) {
                    if (((f_l + free_l) + K_AIR_TOUCH_TOL) >= (fmaxf(cur_z, f_l) + body_h)) {
                        if (!cell_ok || f_l > pt_floor) {
                            pt_floor = f_l;
                            cell_ok = true;
                        }
                    }
                }
            }
            if (!cell_ok) {
                *out_sup_z = cur_z;
                return false;
            }
            if (!has_sup || pt_floor > sup) {
                sup = pt_floor;
                has_sup = true;
            }
        }
    }
    if (has_sup && (sup <= limit_z)) {
        *out_sup_z = sup;
        return true;
    }
    *out_sup_z = cur_z;
    return false;
}

static __device__ __forceinline__ bool check_aabb_list_blocked(
    const float* __restrict__ bounds,
    const uint8_t* __restrict__ flags,
    int32_t count, int32_t batched, int32_t b,
    float ax_lo, float ax_hi, float ay_lo, float ay_hi, float az_lo, float az_hi
) {
    int32_t flag_base = b * count;
    int32_t bnd_base = batched ? flag_base : 0;
    for (int32_t i = 0; i < count; ++i) {
        if (flags[flag_base + i] == 0u) continue;
        const float* bb = bounds + (bnd_base + i) * 6;
        if (ax_hi > bb[0] && ax_lo < bb[3] && ay_hi > bb[1] && ay_lo < bb[4] && az_hi > bb[2] && az_lo < bb[5]) {
            return true;
        }
    }
    return false;
}

static __device__ __forceinline__ bool check_footprint(
    const float* __restrict__ hull_grid,
    const float* __restrict__ hull_free,
    const float* __restrict__ door_bounds,
    const uint8_t* __restrict__ door_blocking,
    const float* __restrict__ brk_bounds,
    const uint8_t* __restrict__ brk_intact,
    uint8_t lflags,
    float px, float py, float cur_z,
    float ox, float oy,
    int32_t b,
    float max_rise, float body_h,
    int32_t hull_batched, int32_t num_layers, int32_t grid_w, int32_t grid_h, int32_t span,
    int32_t num_doors, int32_t doors_batched,
    int32_t num_breakables, int32_t breakables_batched,
    float cell_size, float body_radius,
    float* out_sup_z
) {
    if (!sample_hullfield_floor(
            hull_grid, hull_free, px, py, cur_z, ox, oy, b, max_rise, body_h,
            hull_batched, num_layers, grid_w, grid_h, span, cell_size, body_radius, out_sup_z)) {
        return false;
    }
    if (lflags != 0u) {
        float ax_lo = px - body_radius;
        float ax_hi = px + body_radius;
        float ay_lo = py - body_radius;
        float ay_hi = py + body_radius;
        float az_lo = cur_z + 1.0f;
        float az_hi = cur_z + fmaxf(body_h, 2.0f);
        if (((lflags & 1u) != 0u) && num_doors > 0) {
            if (check_aabb_list_blocked(door_bounds, door_blocking, num_doors, doors_batched, b,
                                        ax_lo, ax_hi, ay_lo, ay_hi, az_lo, az_hi)) {
                return false;
            }
        }
        if (((lflags & 2u) != 0u) && num_breakables > 0) {
            if (check_aabb_list_blocked(brk_bounds, brk_intact, num_breakables, breakables_batched, b,
                                        ax_lo, ax_hi, ay_lo, ay_hi, az_lo, az_hi)) {
                return false;
            }
        }
    }
    return true;
}

static __device__ __forceinline__ void wall_slide_step(
    const float* __restrict__ hull_grid,
    const float* __restrict__ hull_free,
    const float* __restrict__ door_bounds,
    const uint8_t* __restrict__ door_blocking,
    const float* __restrict__ brk_bounds,
    const uint8_t* __restrict__ brk_intact,
    uint8_t lflags,
    float px, float py, float dx, float dy, float cur_z, bool og,
    float ox, float oy,
    int32_t b, float body_h,
    int32_t hull_batched, int32_t num_layers, int32_t grid_w, int32_t grid_h, int32_t span,
    int32_t num_doors, int32_t doors_batched,
    int32_t num_breakables, int32_t breakables_batched,
    float cell_size, float body_radius,
    float* out_x, float* out_y, float* out_z
) {
    float max_rise = og ? K_STEP_HEIGHT : K_AIR_TOUCH_TOL;
    float cx = px + dx;
    float cy = py + dy;
    float sup_z = cur_z;
    if (check_footprint(hull_grid, hull_free, door_bounds, door_blocking, brk_bounds, brk_intact, lflags,
                        cx, cy, cur_z, ox, oy, b, max_rise, body_h,
                        hull_batched, num_layers, grid_w, grid_h, span,
                        num_doors, doors_batched, num_breakables, breakables_batched,
                        cell_size, body_radius, &sup_z)) {
        *out_x = cx;
        *out_y = cy;
        *out_z = sup_z;
        return;
    }
    if (check_footprint(hull_grid, hull_free, door_bounds, door_blocking, brk_bounds, brk_intact, lflags,
                        cx, py, cur_z, ox, oy, b, max_rise, body_h,
                        hull_batched, num_layers, grid_w, grid_h, span,
                        num_doors, doors_batched, num_breakables, breakables_batched,
                        cell_size, body_radius, &sup_z)) {
        *out_x = cx;
        *out_y = py;
        *out_z = sup_z;
        return;
    }
    if (check_footprint(hull_grid, hull_free, door_bounds, door_blocking, brk_bounds, brk_intact, lflags,
                        px, cy, cur_z, ox, oy, b, max_rise, body_h,
                        hull_batched, num_layers, grid_w, grid_h, span,
                        num_doors, doors_batched, num_breakables, breakables_batched,
                        cell_size, body_radius, &sup_z)) {
        *out_x = px;
        *out_y = cy;
        *out_z = sup_z;
        return;
    }
    *out_x = px;
    *out_y = py;
    *out_z = cur_z;
}

static __device__ __forceinline__ bool check_lean_wall_blocked(
    const float* __restrict__ hull_grid,
    const float* __restrict__ hull_free,
    float px, float py, float pz, float eye_h,
    float cos_r, float sin_r, float req_lean, int8_t next_stance,
    float ox, float oy, int32_t b,
    int32_t hull_batched, int32_t num_layers, int32_t grid_w, int32_t grid_h,
    int32_t n_lean_samples, float cell_size
) {
    bool going_left = req_lean < 0.0f;
    bool is_crouch = (next_stance == K_STANCE_CROUCH);
    float y_reach = going_left
        ? (is_crouch ? (K_LEAN_L1_Y + K_LEAN_BOX_HALF) : (K_LEAN_L0_Y + K_LEAN_BOX_HALF))
        : (is_crouch ? (K_LEAN_R1_Y - K_LEAN_BOX_HALF) : (K_LEAN_R0_Y - K_LEAN_BOX_HALF));
    float z_drop = going_left
        ? (is_crouch ? K_LEAN_L1_Z : K_LEAN_L0_Z)
        : (is_crouch ? K_LEAN_R1_Z : K_LEAN_R0_Z);

    float lean_vx = -sin_r * y_reach;
    float lean_vy = cos_r * y_reach;
    float eye_z = pz + eye_h;
    float inv_cell = 1.0f / cell_size;
    float inv_n = 1.0f / static_cast<float>(n_lean_samples);
    const float fwd_shifts[3] = {-K_LEAN_BOX_HALF, 0.0f, K_LEAN_BOX_HALF};

    for (int32_t line = 0; line < 3; ++line) {
        float fs = fwd_shifts[line];
        float sx = px + cos_r * fs;
        float sy = py + sin_r * fs;
        for (int32_t s = 0; s < n_lean_samples; ++s) {
            float t = (static_cast<float>(s) + 1.0f) * inv_n;
            float qx = sx + lean_vx * t;
            float qy = sy + lean_vy * t;
            float qz = eye_z + z_drop * t;
            int32_t gx = static_cast<int32_t>(floorf((qx - ox) * inv_cell));
            int32_t gy = static_cast<int32_t>(floorf((qy - oy) * inv_cell));
            if (gx < 0 || gx >= grid_w || gy < 0 || gy >= grid_h) {
                return true;
            }
            bool pt_open = false;
            for (int32_t l = 0; l < num_layers; ++l) {
                int32_t off = hull_offset(b, l, gx, gy, hull_batched, num_layers, grid_w, grid_h);
                float f_l = hull_grid[off];
                float free_l = hull_free[off];
                if (f_isfinite(f_l) && !f_isnan(free_l) && (f_l <= qz) && (qz <= (f_l + free_l) + K_AIR_TOUCH_TOL)) {
                    pt_open = true;
                    break;
                }
            }
            if (!pt_open) return true;
        }
    }
    return false;
}

static __device__ __forceinline__ void eval_area_candidate(
    const float* __restrict__ area_centers,
    int32_t cand, int32_t b, int32_t n_areas, int32_t area_cap, int32_t batched_centers,
    float px, float py, float pz,
    float* best_d2, int32_t* best_a, bool* has_any
) {
    if (cand < 0 || cand >= n_areas) return;
    int32_t safe_c = clamp_i32(cand, 0, area_cap - 1);
    int32_t row = batched_centers ? (b * area_cap + safe_c) : safe_c;
    float dx = px - area_centers[row * 3 + 0];
    float dy = py - area_centers[row * 3 + 1];
    float dz = pz - area_centers[row * 3 + 2];
    float d2 = dx * dx + dy * dy + dz * dz;
    if (!(*has_any) || d2 < *best_d2) {
        *best_d2 = d2;
        *best_a = cand;
        *has_any = true;
    }
}

extern "C" __global__ void cuda_movement_step_kernel(
    // Input buffers (48)
    const float* __restrict__ hull_grid,
    const float* __restrict__ hull_free,
    const float* __restrict__ origin_xy,
    const float* __restrict__ door_bounds,
    const uint8_t* __restrict__ door_blocking,
    const float* __restrict__ brk_bounds,
    const uint8_t* __restrict__ brk_intact,
    const uint8_t* __restrict__ lane_obs_flags,
    const int32_t* __restrict__ area_grid,
    const float* __restrict__ area_meta,
    const float* __restrict__ area_centers,
    const int32_t* __restrict__ num_areas,
    const float* __restrict__ in_pos,
    const float* __restrict__ in_vel,
    const float* __restrict__ in_yaw,
    const float* __restrict__ in_pitch,
    const int8_t* __restrict__ in_stance,
    const float* __restrict__ in_health,
    const float* __restrict__ in_stamina,
    const int32_t* __restrict__ in_area_idx,
    const int8_t* __restrict__ in_team,
    const uint8_t* __restrict__ in_flags,
    const float* __restrict__ in_lean,
    const float* __restrict__ in_eye_height,
    const float* __restrict__ in_crouch_frac,
    const int8_t* __restrict__ in_stance_from,
    const float* __restrict__ in_stance_timer,
    const float* __restrict__ in_prone_cooldown,
    const float* __restrict__ in_prone_yaw,
    const float* __restrict__ in_crawl_time,
    const float* __restrict__ in_sprint_time,
    const int16_t* __restrict__ in_slide_ticks,
    const float* __restrict__ in_stamina_max,
    const float* __restrict__ in_jump_cooldown,
    const float* __restrict__ in_fall_start_z,
    const float* __restrict__ in_heading,
    const float* __restrict__ in_weapon_ready_timer,
    const float* __restrict__ in_turn_rate_scale,
    const float* __restrict__ in_sights_up,
    const int8_t* __restrict__ in_reload_kind,
    const float* __restrict__ in_weight_factor,
    const float* __restrict__ act_move_xy,
    const float* __restrict__ act_yaw_delta,
    const float* __restrict__ act_pitch_delta,
    const int8_t* __restrict__ act_want_stance,
    const int8_t* __restrict__ act_want_lean,
    const uint8_t* __restrict__ act_flags,
    const uint8_t* __restrict__ in_teammate_push,
    // Output buffers (29)
    float* __restrict__ out_pos,
    float* __restrict__ out_vel,
    float* __restrict__ out_yaw,
    float* __restrict__ out_pitch,
    int8_t* __restrict__ out_stance,
    float* __restrict__ out_health,
    uint8_t* __restrict__ out_alive,
    float* __restrict__ out_stamina,
    uint8_t* __restrict__ out_on_ground,
    uint8_t* __restrict__ out_on_ladder,
    int32_t* __restrict__ out_area_idx,
    float* __restrict__ out_lean,
    float* __restrict__ out_lean_offsets,
    float* __restrict__ out_eye_height,
    float* __restrict__ out_crouch_frac,
    int8_t* __restrict__ out_stance_from,
    float* __restrict__ out_stance_timer,
    float* __restrict__ out_prone_cooldown,
    float* __restrict__ out_prone_yaw,
    float* __restrict__ out_crawl_time,
    float* __restrict__ out_sprint_time,
    int16_t* __restrict__ out_slide_ticks,
    float* __restrict__ out_stamina_max,
    float* __restrict__ out_jump_cooldown,
    uint8_t* __restrict__ out_jump_held,
    uint8_t* __restrict__ out_airborne_jump,
    float* __restrict__ out_fall_start_z,
    float* __restrict__ out_heading,
    float* __restrict__ out_weapon_ready_timer,
    // i32_args (22)
    int32_t batch_size,
    int32_t num_agents,
    int32_t lanes_per_block,
    int32_t hull_batched,
    int32_t num_layers,
    int32_t grid_w,
    int32_t grid_h,
    int32_t span,
    int32_t num_doors,
    int32_t doors_batched,
    int32_t num_breakables,
    int32_t breakables_batched,
    int32_t area_grid_size,
    int32_t area_k_slots,
    int32_t area_cap,
    int32_t area_grid_batched,
    int32_t area_centers_batched,
    int32_t substeps,
    int32_t slide_ticks_total,
    int32_t n_lean_samples,
    int32_t has_weight_factor,
    int32_t cfg_flags,
    // f32_args (5)
    float dt,
    float h,
    float cell_size,
    float body_radius,
    float z_band
) {
    __shared__ float s_px[256];
    __shared__ float s_py[256];
    __shared__ float s_pz[256];
    __shared__ int8_t s_team[256];
    __shared__ uint8_t s_sep_live[256];

    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t local_b = tid / num_agents;
    int32_t a = tid - local_b * num_agents;
    int32_t b = static_cast<int32_t>(blockIdx.x) * lanes_per_block + local_b;
    bool in_batch = (b < batch_size);

    // State carried across __syncthreads() for in_batch threads.
    int32_t idx = 0;
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
    float next_yaw = 0.0f, next_pitch = 0.0f;
    int8_t next_stance = 0, next_stance_from = 0;
    float next_health = 0.0f, next_stamina = 0.0f, full_stamina = 0.0f;
    bool next_alive = false, og = false, on_ladder = false, live = false;
    bool in_active_mask = false, sep_live = false, z_unsnapped = false, teammate_push = false;
    bool sprinting = false, in_slide = false, next_jump_held = false, air_j = false;
    float next_lean = 0.0f, lean_sy = 0.0f, lean_sz = 0.0f, lean_hy = 0.0f;
    float next_eye = 0.0f, next_crouch_frac = 0.0f, next_stance_timer = 0.0f;
    float next_prone_cd = 0.0f, next_prone_yaw = 0.0f, next_sprint_time = 0.0f;
    int16_t next_slide_ticks = 0;
    float next_jump_cd = 0.0f, fall_z = 0.0f;
    float next_heading_x = 0.0f, next_heading_y = 0.0f;
    float body_h = K_STANCE_H0;
    float ox = 0.0f, oy = 0.0f;
    int8_t team = 0;
    int32_t cur_area = K_NO_INDEX;
    uint8_t lflags = 0u;

    bool enable_prone = (cfg_flags & 1) != 0;
    bool enable_sights = (cfg_flags & 2) != 0;
    bool enable_lean = (cfg_flags & 4) != 0;
    bool enable_bipod = (cfg_flags & 8) != 0;
    bool enable_slide = (cfg_flags & 16) != 0;
    bool enable_jump = (cfg_flags & 32) != 0;
    bool enable_stamina = (cfg_flags & 64) != 0;
    bool enable_weapon_lowering = (cfg_flags & 128) != 0;

    if (in_batch) {
        idx = b * num_agents + a;
        uint8_t flags = in_flags[idx];
        bool in_alive = (flags & 1u) != 0u;
        in_active_mask = (flags & 2u) != 0u;
        bool in_og = (flags & 4u) != 0u;
        bool in_lad = (flags & 8u) != 0u;
        bool in_jump_held = (flags & 16u) != 0u;
        bool in_air_j = (flags & 32u) != 0u;
        bool in_bipod = (flags & 64u) != 0u;
        bool is_firing = (flags & 128u) != 0u;

        live = in_alive && in_active_mask;
        on_ladder = live && in_lad;
        teammate_push = (in_teammate_push[idx] != 0u);

        px = in_pos[idx * 3 + 0];
        py = in_pos[idx * 3 + 1];
        pz = in_pos[idx * 3 + 2];
        float in_pz = pz;
        float in_vx = in_vel[idx * 3 + 0];
        float in_vy = in_vel[idx * 3 + 1];
        float in_vz = in_vel[idx * 3 + 2];
        float cur_yaw = in_yaw[idx];
        float cur_pitch = in_pitch[idx];
        int8_t cur_stance = in_stance[idx];
        float cur_health = in_health[idx];
        float cur_stamina = in_stamina[idx];
        cur_area = in_area_idx[idx];
        team = in_team[idx];
        ox = origin_xy[b * 2 + 0];
        oy = origin_xy[b * 2 + 1];
        lflags = lane_obs_flags[b];

        float cur_lean = in_lean[idx];
        float cur_eye = in_eye_height[idx];
        float cur_crouch = in_crouch_frac[idx];
        int8_t cur_stance_from = in_stance_from[idx];
        float cur_stance_timer = in_stance_timer[idx];
        float cur_prone_cd = in_prone_cooldown[idx];
        float cur_prone_yaw = in_prone_yaw[idx];
        float cur_sprint_time = in_sprint_time[idx];
        int16_t cur_slide_ticks = in_slide_ticks[idx];
        float cur_stam_max = in_stamina_max[idx];
        float cur_jump_cd = in_jump_cooldown[idx];
        float cur_fall_z = in_fall_start_z[idx];
        float cur_head_x = in_heading[idx * 2 + 0];
        float cur_head_y = in_heading[idx * 2 + 1];
        float cur_turn_scale = in_turn_rate_scale[idx];
        float cur_sights = in_sights_up[idx];
        int8_t cur_reload = in_reload_kind[idx];

        uint8_t af = act_flags[idx];
        bool prone_firing = live && (cur_stance == K_STANCE_PRONE) && is_firing;
        bool want_sprint = ((af & 1u) != 0u) && !prone_firing;
        bool want_jump = ((af & 2u) != 0u) && !prone_firing;
        bool want_slide = ((af & 4u) != 0u) && !prone_firing;

        float rm_x = act_move_xy[idx * 2 + 0];
        float rm_y = act_move_xy[idx * 2 + 1];
        float rm_norm = sqrtf(rm_x * rm_x + rm_y * rm_y);
        float cm_x = (rm_norm > 1.0f) ? (rm_x / fmaxf(rm_norm, 1e-6f)) : rm_x;
        float cm_y = (rm_norm > 1.0f) ? (rm_y / fmaxf(rm_norm, 1e-6f)) : rm_y;
        if (prone_firing) {
            cm_x = 0.0f;
            cm_y = 0.0f;
        }
        float cm_norm = sqrtf(cm_x * cm_x + cm_y * cm_y);
        bool has_move = cm_norm > 1e-3f;

        // ---------------------------------------------------------------------
        // Stage 1: Headroom query (only when rising and no stance transition).
        // ---------------------------------------------------------------------
        int8_t max_stance = enable_prone ? K_STANCE_PRONE : K_STANCE_CROUCH;
        int8_t raw_ws = act_want_stance[idx];
        int8_t want_stance = (raw_ws < K_STANCE_STAND) ? K_STANCE_STAND : ((raw_ws > max_stance) ? max_stance : raw_ws);
        bool need_headroom = live && (want_stance < cur_stance) && (cur_stance_timer <= K_TIME_SLACK);
        float headroom = f_pos_inf();
        if (need_headroom) {
            float dummy_ceil = f_pos_inf();
            float hr_rise = in_og ? K_STEP_HEIGHT : K_AIR_TOUCH_TOL;
            sample_ceiling_and_headroom(
                hull_grid, hull_free, px, py, pz, ox, oy, b, hr_rise,
                hull_batched, num_layers, grid_w, grid_h, span, cell_size, body_radius,
                &dummy_ceil, &headroom);
        }

        // ---------------------------------------------------------------------
        // Stage 2: Stance & eye height update.
        // ---------------------------------------------------------------------
        float prone_cd = fmaxf(cur_prone_cd - dt, 0.0f);
        bool rising = want_stance < cur_stance;
        bool blocked_prone = rising && (cur_stance == K_STANCE_PRONE) && ((prone_cd > K_TIME_SLACK) || !in_og);
        bool blocked_crouch = rising && (cur_stance == K_STANCE_CROUCH) && (prone_cd > K_TIME_SLACK);
        float avail_headroom = headroom + K_AIR_TOUCH_TOL;
        bool prone_stand_fb = (cur_stance == K_STANCE_PRONE) && (want_stance == K_STANCE_STAND)
            && (avail_headroom < K_STANCE_H0) && (avail_headroom >= K_STANCE_H1);
        int8_t eff_want_stance = prone_stand_fb ? K_STANCE_CROUCH : want_stance;
        bool blocked_headroom = rising && (avail_headroom < stance_heightf(eff_want_stance));
        bool blocked_enter_prone = (want_stance == K_STANCE_PRONE) && (cur_stance != K_STANCE_PRONE)
            && ((cur_pitch > K_MAX_PRONE_ENTER_PITCH) || !in_og);
        bool blocked_trans = cur_stance_timer > K_TIME_SLACK;
        bool blocked_any = blocked_prone || blocked_crouch || blocked_headroom
            || blocked_enter_prone || blocked_trans;
        int8_t target_stance = blocked_any ? cur_stance : eff_want_stance;

        bool changed = live && (target_stance != cur_stance);
        bool goes_prone = changed && (target_stance == K_STANCE_PRONE);
        bool rises_to_crouch = changed && (cur_stance == K_STANCE_PRONE) && (target_stance == K_STANCE_CROUCH);
        float wait_on_prone = (cur_stance == K_STANCE_CROUCH) ? K_PRONE_RISE_CROUCH : K_PRONE_RISE_STAND;
        next_prone_cd = goes_prone ? wait_on_prone : (rises_to_crouch ? K_PRONE_THRESH_SEC : prone_cd);
        next_stance_from = changed ? cur_stance : cur_stance_from;
        float trans_dur = stance_trans_durf(cur_stance, target_stance);
        next_stance_timer = changed ? trans_dur : fmaxf(cur_stance_timer - dt, 0.0f);
        next_stance = live ? target_stance : cur_stance;
        float prone_yaw_after = goes_prone ? cur_yaw : cur_prone_yaw;

        float target_crouch = (next_stance == K_STANCE_STAND) ? 0.0f : 1.0f;
        float crouch_rate = dt / fmaxf(fmaxf(K_CROUCH_SEC, K_STAND_UP_SEC), K_TIME_SLACK);
        float crouch_d = clampf(target_crouch - cur_crouch, -crouch_rate, crouch_rate);
        next_crouch_frac = clampf(cur_crouch + crouch_d, 0.0f, 1.0f);

        float sights_frac = enable_sights ? clampf(cur_sights, 0.0f, 1.0f) : 0.0f;
        float target_eye = stance_eye_heightf(next_stance, sights_frac);
        float from_eye = stance_eye_heightf(next_stance_from, sights_frac);
        float active_dur = stance_trans_durf(next_stance_from, next_stance);
        bool in_trans = (next_stance_timer > 0.0f) && (next_stance != next_stance_from) && (active_dur > K_TIME_SLACK);
        float blend = clampf(1.0f - fmaxf(next_stance_timer - dt, 0.0f) / fmaxf(active_dur, K_TIME_SLACK), 0.0f, 1.0f);
        float desired_eye = in_trans ? (from_eye + (target_eye - from_eye) * blend) : target_eye;
        next_eye = live ? desired_eye : cur_eye;

        // ---------------------------------------------------------------------
        // Stage 3: Sprint & slide update.
        // ---------------------------------------------------------------------
        bool sliding_now = cur_slide_ticks > 0;
        float rad_in = cur_yaw * K_PI_OVER_180;
        float cos_in = cosf(rad_in);
        float sin_in = sinf(rad_in);
        bool moving_fwd = (cm_x * cos_in + cm_y * sin_in) > 1e-3f;
        sprinting = live && want_sprint && in_og && (next_stance == K_STANCE_STAND)
            && has_move && moving_fwd && !is_firing && !(cur_sights > 0.0f) && !sliding_now && !on_ladder;
        next_sprint_time = sprinting ? (cur_sprint_time + dt) : 0.0f;

        bool can_slide = enable_slide && live && want_slide && in_og && !on_ladder
            && (next_stance != K_STANCE_PRONE) && !sliding_now
            && (cur_sprint_time >= K_SLIDE_MIN_SPRINT - K_TIME_SLACK);
        int32_t dec_slide = static_cast<int32_t>(cur_slide_ticks) - 1;
        next_slide_ticks = static_cast<int16_t>(can_slide ? slide_ticks_total : ((dec_slide > 0) ? dec_slide : 0));
        in_slide = next_slide_ticks > 0;
        float slide_elapsed = (static_cast<float>(slide_ticks_total) - static_cast<float>(next_slide_ticks)) * dt;
        float slide_speed = (slide_elapsed < K_SLIDE_FAST_SEC) ? K_SLIDE_FAST_SPEED : K_SLIDE_END_SPEED;

        // ---------------------------------------------------------------------
        // Stage 4: Lean wall-check, lean update, and turn-rate-limited view.
        // ---------------------------------------------------------------------
        float speed_xy = prone_firing ? 0.0f : sqrtf(in_vx * in_vx + in_vy * in_vy);
        bool moving = speed_xy > K_CRAWL_TURNS_BODY_ABOVE;
        if (enable_lean) {
            float req_lean = clampf(static_cast<float>(act_want_lean[idx]), -1.0f, 1.0f);
            bool bipod_active = in_bipod && enable_bipod;
            bool lean_refused = (next_stance == K_STANCE_PRONE) || sprinting || in_slide
                || (next_stance_timer > K_TIME_SLACK) || !in_og || on_ladder || bipod_active;
            if (!lean_refused && fabsf(req_lean) > 0.0f) {
                lean_refused = check_lean_wall_blocked(
                    hull_grid, hull_free, px, py, pz, next_eye, cos_in, sin_in, req_lean, next_stance,
                    ox, oy, b, hull_batched, num_layers, grid_w, grid_h, n_lean_samples, cell_size);
            }
            if (lean_refused) req_lean = 0.0f;
            bool is_crouch = (next_stance == K_STANCE_CROUCH);
            float move_lim = (req_lean < 0.0f)
                ? (is_crouch ? K_LEAN_MOV_L1 : K_LEAN_MOV_L0)
                : (is_crouch ? K_LEAN_MOV_R1 : K_LEAN_MOV_R0);
            float max_lean = (speed_xy > K_LEAN_MOV_SPEED) ? move_lim : 1.0f;
            float target_lean = req_lean * max_lean;
            float lean_step = K_LEAN_SPEED * dt;
            next_lean = live ? (cur_lean + clampf(target_lean - cur_lean, -lean_step, lean_step)) : cur_lean;
        } else {
            next_lean = 0.0f;
        }

        if (next_stance == K_STANCE_PRONE) {
            lean_sy = 0.0f;
            lean_sz = 0.0f;
            lean_hy = 0.0f;
        } else {
            bool is_crouch = (next_stance == K_STANCE_CROUCH);
            bool going_left = next_lean < 0.0f;
            float mag = fabsf(next_lean);
            lean_sy = (going_left ? (is_crouch ? K_LEAN_L1_Y : K_LEAN_L0_Y)
                                  : (is_crouch ? K_LEAN_R1_Y : K_LEAN_R0_Y)) * mag;
            lean_sz = (going_left ? (is_crouch ? K_LEAN_L1_Z : K_LEAN_L0_Z)
                                  : (is_crouch ? K_LEAN_R1_Z : K_LEAN_R0_Z)) * mag;
            lean_hy = (going_left ? K_LEAN_HEAD_L : K_LEAN_HEAD_R) * mag;
        }

        int32_t turn_row = static_cast<int32_t>(next_stance);
        if ((next_stance == K_STANCE_PRONE) && moving) {
            turn_row = 4;
        } else if ((next_stance == K_STANCE_STAND) && sprinting) {
            turn_row = 3;
        }
        if ((next_stance != K_STANCE_PRONE) && !sprinting && (next_lean != 0.0f)) {
            turn_row = 5;
        }
        float max_yaw_t = turn_limit_yaw(turn_row) * cur_turn_scale * dt;
        float max_pitch_t = turn_limit_pitch(turn_row) * cur_turn_scale * dt;
        float req_yaw_d = clampf(act_yaw_delta[idx], -max_yaw_t, max_yaw_t);
        float req_pitch_d = clampf(act_pitch_delta[idx], -max_pitch_t, max_pitch_t);
        float yaw_off = wrap_yawf(cur_yaw - prone_yaw_after);
        float eff_yaw_d = ((next_stance == K_STANCE_PRONE) && !moving)
            ? prone_yaw_deltaf(req_yaw_d, yaw_off) : req_yaw_d;
        next_prone_yaw = (live && (next_stance == K_STANCE_PRONE) && moving)
            ? wrap_yawf(cur_yaw + eff_yaw_d) : prone_yaw_after;
        next_yaw = live ? wrap_yawf(cur_yaw + eff_yaw_d) : cur_yaw;
        next_pitch = live ? clampf(cur_pitch + req_pitch_d, -K_MAX_VIEW_PITCH, K_MAX_VIEW_PITCH) : cur_pitch;

        // ---------------------------------------------------------------------
        // Stage 5: Jump takeoff & stamina update.
        // ---------------------------------------------------------------------
        float jump_cd = fmaxf(cur_jump_cd - dt, 0.0f);
        bool takes_off = enable_jump && live && want_jump && !in_jump_held
            && (jump_cd <= K_TIME_SLACK) && (next_stance == K_STANCE_STAND)
            && (next_stance_timer <= K_TIME_SLACK) && in_og && !on_ladder && !in_slide;
        next_jump_cd = takes_off ? K_JUMP_WAIT : jump_cd;
        next_jump_held = live ? want_jump : in_jump_held;

        full_stamina = (cur_stam_max > 0.0f) ? cur_stam_max : K_DEFAULT_STAM_MAX;
        if (enable_stamina) {
            float stam = sprinting
                ? fmaxf(cur_stamina - K_STAM_SPRINT_TAKE * dt, 0.0f)
                : fminf(cur_stamina + K_STAM_REGAIN * dt, full_stamina);
            if (takes_off) stam = fmaxf(stam - K_STAM_JUMP_TAKE, 0.0f);
            next_stamina = live ? clampf(stam, 0.0f, full_stamina) : cur_stamina;
        } else {
            next_stamina = cur_stamina;
        }

        // ---------------------------------------------------------------------
        // Stage 6: Move targets & heading.
        // ---------------------------------------------------------------------
        float w_factor = has_weight_factor ? clampf(in_weight_factor[idx], 0.1f, 2.0f) : 1.0f;
        float stance_cap = (next_stance == K_STANCE_PRONE)
            ? K_PRONE_SPEED
            : ((next_stance == K_STANCE_CROUCH) ? K_CROUCH_SPEED : (sprinting ? K_MAX_SPEED : K_RUN_SPEED));
        float ads_scale = (!in_slide && (cur_sights > 0.0f)) ? K_ADS_SPEED_SCALE : 1.0f;
        float reload_scale = (!in_slide && (cur_reload > 0)) ? K_RELOAD_SPEED_SCALE : 1.0f;
        float speed_cap = (in_slide ? slide_speed : stance_cap) * w_factor * ads_scale * reload_scale;

        float dir_x, dir_y;
        if (in_slide) {
            dir_x = cur_head_x;
            dir_y = cur_head_y;
        } else {
            float rad_ny = next_yaw * K_PI_OVER_180;
            float fwd_x = cosf(rad_ny), fwd_y = sinf(rad_ny);
            float rgt_x = sinf(rad_ny), rgt_y = -cosf(rad_ny);
            float along = cm_x * fwd_x + cm_y * fwd_y;
            float across = cm_x * rgt_x + cm_y * rgt_y;
            if (along < 0.0f) along *= K_BACK_MOVE_FRAC;
            across *= K_SIDE_MOVE_FRAC;
            dir_x = fwd_x * along + rgt_x * across;
            dir_y = fwd_y * along + rgt_y * across;
        }
        float dir_norm = sqrtf(dir_x * dir_x + dir_y * dir_y);
        float wish_speed = fminf(in_slide ? speed_cap : (dir_norm * speed_cap), speed_cap);
        float udx = (dir_norm > 1e-6f) ? (dir_x / fmaxf(dir_norm, 1e-6f)) : 0.0f;
        float udy = (dir_norm > 1e-6f) ? (dir_y / fmaxf(dir_norm, 1e-6f)) : 0.0f;

        if (has_move && !in_slide) {
            float safe_cm = fmaxf(cm_norm, 1e-6f);
            next_heading_x = cm_x / safe_cm;
            next_heading_y = cm_y / safe_cm;
        } else {
            next_heading_x = cur_head_x;
            next_heading_y = cur_head_y;
        }

        // ---------------------------------------------------------------------
        // Stage 7: Multi-substep velocity, wall-slide, gravity, and fall damage.
        // ---------------------------------------------------------------------
        vx = (live && !prone_firing) ? in_vx : 0.0f;
        vy = (live && !prone_firing) ? in_vy : 0.0f;
        vz = live ? (takes_off ? K_TAKE_OFF_SPEED : in_vz) : 0.0f;
        og = in_og && !takes_off && !on_ladder;
        bool init_og_step = og;
        air_j = (in_air_j || takes_off) && !on_ladder;
        fall_z = takes_off ? pz : ((og || on_ladder) ? f_nan() : cur_fall_z);
        body_h = stance_heightf(next_stance);
        float stop_s = (next_stance == K_STANCE_STAND) ? K_STOP_SPEED_STAND : K_STOP_SPEED_LOW;
        float lad_v = cm_x * K_LADDER_SPEED;
        float total_fall_dmg = 0.0f;

        if (!live) {
            vx = 0.0f;
            vy = 0.0f;
            vz = 0.0f;
            og = in_og;
            air_j = in_air_j;
        } else {
            for (int32_t s = 0; s < substeps; ++s) {
                float spd = sqrtf(vx * vx + vy * vy);
                float control = fmaxf(spd, stop_s);
                float new_spd = fmaxf(spd - control * K_FRICTION * h, 0.0f);
                float gscale = (spd > 1e-6f) ? (new_spd / fmaxf(spd, 1e-6f)) : 0.0f;
                float gvx = vx * gscale;
                float gvy = vy * gscale;

                float cur_along = gvx * udx + gvy * udy;
                float add_s = fmaxf(wish_speed - cur_along, 0.0f);
                float accel_s = fminf(K_ACCEL * fmaxf(wish_speed, K_ACCEL_FLOOR) * h, add_s);
                gvx += udx * accel_s;
                gvy += udy * accel_s;

                float air_along = vx * udx + vy * udy;
                float air_cap = fminf(wish_speed, K_AIR_GAIN_SPEED);
                float air_add = fmaxf(air_cap - air_along, 0.0f);
                float air_step = fminf(K_AIR_ACCEL * wish_speed * h, air_add);
                float avx = vx + udx * air_step;
                float avy = vy + udy * air_step;

                float bvx = og ? gvx : avx;
                float bvy = og ? gvy : avy;
                float bspd = sqrtf(bvx * bvx + bvy * bvy);
                float cscale = (bspd > speed_cap) ? (speed_cap / fmaxf(bspd, 1e-6f)) : 1.0f;
                vx = bvx * cscale;
                vy = bvy * cscale;

                float new_x = px, new_y = py, floor_z = pz;
                wall_slide_step(
                    hull_grid, hull_free, door_bounds, door_blocking, brk_bounds, brk_intact, lflags,
                    px, py, vx * h, vy * h, pz, og, ox, oy, b, body_h,
                    hull_batched, num_layers, grid_w, grid_h, span,
                    num_doors, doors_batched, num_breakables, breakables_batched,
                    cell_size, body_radius, &new_x, &new_y, &floor_z);
                vx = (new_x - px) / h;
                vy = (new_y - py) / h;
                px = new_x;
                py = new_y;

                float next_vz_air = vz - K_GRAVITY * h;
                float pred_z_air = pz + 0.5f * (vz + next_vz_air) * h;
                bool drops_off = og && ((pz - floor_z) > K_STEP_HEIGHT);
                bool in_air = !on_ladder && (!og || drops_off);
                float tracked_fall = f_isfinite(fall_z) ? fmaxf(fall_z, pz) : pz;
                fall_z = drops_off ? pz : (in_air ? tracked_fall : fall_z);

                bool hit_ceil = false;
                if (in_air && (pred_z_air > pz)) {
                    float ceil_z = f_pos_inf(), dummy_hr = f_pos_inf();
                    float ceil_rise = og ? K_STEP_HEIGHT : K_AIR_TOUCH_TOL;
                    sample_ceiling_and_headroom(
                        hull_grid, hull_free, px, py, pz, ox, oy, b, ceil_rise,
                        hull_batched, num_layers, grid_w, grid_h, span, cell_size, body_radius,
                        &ceil_z, &dummy_hr);
                    float ceil_cap_z = ceil_z - body_h;
                    if (f_isfinite(ceil_z) && (pred_z_air > ceil_cap_z)) {
                        hit_ceil = true;
                        pred_z_air = fmaxf(pz, fminf(pred_z_air, ceil_cap_z));
                        next_vz_air = fminf(next_vz_air, 0.0f);
                    }
                }

                bool lands = in_air && (next_vz_air <= 0.0f) && (pred_z_air <= floor_z);
                if (lands) {
                    float drop_h = fmaxf(pz - floor_z, 0.0f);
                    float eff_vz = hit_ceil ? fminf(vz, 0.0f) : vz;
                    float impact_speed = sqrtf(fmaxf(eff_vz * eff_vz + 2.0f * K_GRAVITY * drop_h, 0.0f));
                    float lost = fmaxf(impact_speed - K_FALL_SAFE, 0.0f) * K_FALL_SCALE;
                    if (lost >= K_FALL_THRESH) {
                        total_fall_dmg += lost;
                    }
                }

                float new_z = on_ladder ? (pz + lad_v * h) : (lands ? floor_z : (in_air ? pred_z_air : floor_z));
                float new_vz = on_ladder ? lad_v : (lands ? 0.0f : (in_air ? next_vz_air : 0.0f));
                og = !on_ladder && (lands || !in_air);
                air_j = air_j && !og && !on_ladder;
                if (og || on_ladder) fall_z = f_nan();
                pz = new_z;
                vz = new_vz;
            }
        }

        // ---------------------------------------------------------------------
        // Stage 8: Health, alive, fall-damage stamina, sep_live, z_unsnapped.
        // ---------------------------------------------------------------------
        next_health = live ? clampf(cur_health - total_fall_dmg, 0.0f, K_FULL_HEALTH) : cur_health;
        next_alive = in_alive && (!in_active_mask || (next_health > 0.0f));
        if (live && enable_stamina) {
            next_stamina = fmaxf(next_stamina - fmaxf(total_fall_dmg, 0.0f) * K_STAM_DMG_FRAC, 0.0f);
        }
        sep_live = live && next_alive;
        z_unsnapped = og && (!init_og_step || (pz != in_pz));

        s_px[tid] = px;
        s_py[tid] = py;
        s_pz[tid] = pz;
        s_team[tid] = team;
        s_sep_live[tid] = sep_live ? 1u : 0u;
    } else {
        s_sep_live[tid] = 0u;
    }

    __syncthreads();
    if (!in_batch) return;

    // -------------------------------------------------------------------------
    // Stage 9: Pairwise keepapart + enemy hard overlap separation + wall-slide.
    // -------------------------------------------------------------------------
    if (sep_live) {
        int32_t lane_base = local_b * num_agents;
        float soft_sum_x = 0.0f, soft_sum_y = 0.0f;
        float hard_push_x = 0.0f, hard_push_y = 0.0f;
        float min_sep = 2.0f * body_radius;
        for (int32_t j = 0; j < num_agents; ++j) {
            if (j == a) continue;
            int32_t slot = lane_base + j;
            if (s_sep_live[slot] == 0u) continue;
            if (fabsf(pz - s_pz[slot]) > z_band) continue;
            float ddx = px - s_px[slot];
            float ddy = py - s_py[slot];
            float dist = sqrtf(fmaxf(ddx * ddx + ddy * ddy, 1e-8f));
            float dir_x, dir_y;
            if (dist > 1e-4f) {
                dir_x = ddx / dist;
                dir_y = ddy / dist;
            } else {
                dir_x = (a < j) ? -1.0f : 1.0f;
                dir_y = 0.0f;
            }
            if (teammate_push && team == s_team[slot] && dist < K_KEEPAPART_REACH) {
                float w = 1.0f - dist / K_KEEPAPART_REACH;
                soft_sum_x += dir_x * w;
                soft_sum_y += dir_y * w;
            }
            if (team != s_team[slot] && dist < min_sep) {
                float half_ov = 0.5f * (min_sep - dist);
                hard_push_x += dir_x * half_ov;
                hard_push_y += dir_y * half_ov;
            }
        }
        float soft_len = sqrtf(soft_sum_x * soft_sum_x + soft_sum_y * soft_sum_y);
        float push_mag = K_KEEPAPART_PUSH * dt;
        float sep_dx = ((soft_len > 1e-6f) ? ((soft_sum_x / fmaxf(soft_len, 1e-6f)) * push_mag) : 0.0f) + hard_push_x;
        float sep_dy = ((soft_len > 1e-6f) ? ((soft_sum_y / fmaxf(soft_len, 1e-6f)) * push_mag) : 0.0f) + hard_push_y;

        if ((sep_dx != 0.0f) || (sep_dy != 0.0f) || z_unsnapped) {
            float sx = px, sy = py, sz = pz;
            wall_slide_step(
                hull_grid, hull_free, door_bounds, door_blocking, brk_bounds, brk_intact, lflags,
                px, py, sep_dx, sep_dy, pz, og, ox, oy, b, body_h,
                hull_batched, num_layers, grid_w, grid_h, span,
                num_doors, doors_batched, num_breakables, breakables_batched,
                cell_size, body_radius, &sx, &sy, &sz);
            px = sx;
            py = sy;
            if (og) pz = sz;
        }
    }

    // -------------------------------------------------------------------------
    // Stage 10: Nearest nav area index lookup via area_grid.
    // -------------------------------------------------------------------------
    int32_t next_area = K_NO_INDEX;
    if (in_active_mask) {
        if (!live) {
            next_area = cur_area;
        } else {
            float min_x = area_meta[b * 3 + 0];
            float min_y = area_meta[b * 3 + 1];
            float inv_cell_a = area_meta[b * 3 + 2];
            int32_t n_areas = num_areas[b];
            int32_t ix = clamp_i32(static_cast<int32_t>(floorf((px - min_x) * inv_cell_a)), 0, area_grid_size - 1);
            int32_t iy = clamp_i32(static_cast<int32_t>(floorf((py - min_y) * inv_cell_a)), 0, area_grid_size - 1);
            int32_t cell_row = area_grid_batched
                ? ((b * area_grid_size + ix) * area_grid_size + iy)
                : (ix * area_grid_size + iy);
            float best_d2 = f_pos_inf();
            int32_t best_a = cur_area;
            bool has_any = false;
            int32_t grid_base = cell_row * area_k_slots;
            for (int32_t k = 0; k < area_k_slots; ++k) {
                eval_area_candidate(area_centers, area_grid[grid_base + k], b, n_areas, area_cap, area_centers_batched,
                                    px, py, pz, &best_d2, &best_a, &has_any);
            }
            eval_area_candidate(area_centers, cur_area, b, n_areas, area_cap, area_centers_batched,
                                px, py, pz, &best_d2, &best_a, &has_any);
            next_area = has_any ? best_a : cur_area;
        }
    }

    // -------------------------------------------------------------------------
    // Stage 11: Crawl time, weapon ready timer, and final stores.
    // -------------------------------------------------------------------------
    bool in_prone_trans = (next_stance_timer > K_TIME_SLACK)
        && ((next_stance == K_STANCE_PRONE) || (next_stance_from == K_STANCE_PRONE));
    float post_spd_xy = sqrtf(vx * vx + vy * vy);
    bool is_crawling = sep_live && (next_stance == K_STANCE_PRONE)
        && !in_prone_trans && (post_spd_xy > K_CRAWL_MIN_SPEED);
    float next_crawl_time = is_crawling ? (in_crawl_time[idx] + dt) : 0.0f;

    float next_weapon_ready = 0.0f;
    if (enable_weapon_lowering && sep_live) {
        float ready_ticked = fmaxf(in_weapon_ready_timer[idx] - dt, 0.0f);
        float ready_from_trans = in_prone_trans ? fmaxf(ready_ticked, next_stance_timer) : ready_ticked;
        bool crawl_lowers = is_crawling && (next_crawl_time >= K_CRAWL_LOWER_SEC - K_TIME_SLACK);
        bool lowers = crawl_lowers || sprinting || in_slide;
        next_weapon_ready = lowers ? fmaxf(ready_from_trans, K_WEAPON_RAISE_SEC) : ready_from_trans;
    }

    out_pos[idx * 3 + 0] = px;
    out_pos[idx * 3 + 1] = py;
    out_pos[idx * 3 + 2] = pz;
    out_vel[idx * 3 + 0] = sep_live ? vx : 0.0f;
    out_vel[idx * 3 + 1] = sep_live ? vy : 0.0f;
    out_vel[idx * 3 + 2] = sep_live ? vz : 0.0f;
    out_yaw[idx] = next_yaw;
    out_pitch[idx] = next_pitch;
    out_stance[idx] = next_stance;
    out_health[idx] = next_health;
    out_alive[idx] = next_alive ? 1u : 0u;
    out_stamina[idx] = next_stamina;
    out_on_ground[idx] = og ? 1u : 0u;
    out_on_ladder[idx] = on_ladder ? 1u : 0u;
    out_area_idx[idx] = next_area;
    out_lean[idx] = next_lean;
    out_lean_offsets[idx * 3 + 0] = lean_sy;
    out_lean_offsets[idx * 3 + 1] = lean_sz;
    out_lean_offsets[idx * 3 + 2] = lean_hy;
    out_eye_height[idx] = next_eye;
    out_crouch_frac[idx] = next_crouch_frac;
    out_stance_from[idx] = next_stance_from;
    out_stance_timer[idx] = next_stance_timer;
    out_prone_cooldown[idx] = next_prone_cd;
    out_prone_yaw[idx] = next_prone_yaw;
    out_crawl_time[idx] = next_crawl_time;
    out_sprint_time[idx] = next_sprint_time;
    out_slide_ticks[idx] = next_slide_ticks;
    out_stamina_max[idx] = full_stamina;
    out_jump_cooldown[idx] = next_jump_cd;
    out_jump_held[idx] = next_jump_held ? 1u : 0u;
    out_airborne_jump[idx] = air_j ? 1u : 0u;
    out_fall_start_z[idx] = fall_z;
    out_heading[idx * 2 + 0] = next_heading_x;
    out_heading[idx * 2 + 1] = next_heading_y;
    out_weapon_ready_timer[idx] = next_weapon_ready;
}
"""

CUDA_MOVEMENT_STEP_SOURCE: Final[str] = _CUDA_TYPEDEFS + _build_constants_header() + _CUDA_MOVEMENT_BODY


def supports_cuda_movement(tables: SimStaticTables, num_agents: int) -> bool:
    """Return ``True`` when ``tables`` and ``num_agents`` are eligible for fused CUDA FFI movement."""
    return (
        1 <= num_agents <= MAX_CUDA_MOVEMENT_AGENTS
        and supports_pallas_multifloor(tables)
        and supports_pallas_area_grid(tables)
    )


def _prepare_safe_obstacles(
    tables: SimStaticTables,
    world: WorldDynamicState | None,
    batch_size: int,
) -> _DynamicObstacles:
    """Prepare flat non-empty obstacle buffers (guards 0-width door/breakable tables for CUDA FFI)."""
    dummy_bounds = jnp.zeros((1, 6), dtype=jnp.float32)
    dummy_flags = jnp.zeros((batch_size, 1), dtype=jnp.uint8)

    if world is not None and tables.door_bounds is not None and int(tables.door_bounds.shape[-2]) > 0:
        door_bounds_b, door_blocking_b = active_door_blocks(world, tables, batch_size)
        num_doors = int(door_bounds_b.shape[1])
        doors_batched = tables.door_bounds.ndim == 3
        if doors_batched:
            door_bounds_flat = door_bounds_b.astype(jnp.float32).reshape(batch_size * num_doors, 6)
        else:
            raw_b, _ = resolve_door_tables(tables, 1)
            door_bounds_flat = raw_b[0].astype(jnp.float32)
        door_blocking_u8 = door_blocking_b.astype(jnp.uint8)
        has_door_u8 = jnp.any(door_blocking_b, axis=-1).astype(jnp.uint8)
    else:
        num_doors, doors_batched = 0, False
        door_bounds_flat, door_blocking_u8 = dummy_bounds, dummy_flags
        has_door_u8 = jnp.zeros((batch_size,), dtype=jnp.uint8)

    if world is not None and tables.breakable_bounds is not None and int(tables.breakable_bounds.shape[-2]) > 0:
        brk_bounds_b, _, brk_intact_b = active_breakable_blocks(world, tables, batch_size)
        num_breakables = int(brk_bounds_b.shape[1])
        breakables_batched = tables.breakable_bounds.ndim == 3
        if breakables_batched:
            brk_bounds_flat = brk_bounds_b.astype(jnp.float32).reshape(batch_size * num_breakables, 6)
        else:
            raw_k, _, _ = resolve_breakable_tables(tables, 1)
            brk_bounds_flat = raw_k[0].astype(jnp.float32)
        brk_intact_u8 = brk_intact_b.astype(jnp.uint8)
        has_brk_u8 = jnp.where(jnp.any(brk_intact_b, axis=-1), jnp.uint8(2), jnp.uint8(0))
    else:
        num_breakables, breakables_batched = 0, False
        brk_bounds_flat, brk_intact_u8 = dummy_bounds, dummy_flags
        has_brk_u8 = jnp.zeros((batch_size,), dtype=jnp.uint8)

    return _DynamicObstacles(
        num_doors=num_doors,
        doors_batched=doors_batched,
        door_bounds=door_bounds_flat,
        door_blocking=door_blocking_u8,
        num_breakables=num_breakables,
        breakables_batched=breakables_batched,
        brk_bounds=brk_bounds_flat,
        brk_intact=brk_intact_u8,
        lane_obs_flags=(has_door_u8 | has_brk_u8).astype(jnp.uint8),
    )


def _pack_agent_and_action_flags(
    agents: AgentState,
    action: _MoveActionLike,
    ladder_mask: jax.Array | None,
    firing: jax.Array | None,
    total_agents: int,
) -> tuple[jax.Array, jax.Array]:
    lad = agents.on_ladder if ladder_mask is None else (agents.on_ladder | ladder_mask.astype(jnp.bool_))
    fir = (
        jnp.zeros(agents.alive.shape, dtype=jnp.bool_)
        if firing is None
        else jnp.broadcast_to(jnp.asarray(firing, dtype=jnp.bool_), agents.alive.shape)
    )
    in_flags = (
        agents.alive.astype(jnp.uint8)
        | (agents.active_mask.astype(jnp.uint8) << jnp.uint8(1))
        | (agents.on_ground.astype(jnp.uint8) << jnp.uint8(2))
        | (lad.astype(jnp.uint8) << jnp.uint8(3))
        | (agents.motor.jump_held.astype(jnp.uint8) << jnp.uint8(4))
        | (agents.motor.airborne_jump.astype(jnp.uint8) << jnp.uint8(5))
        | (agents.weapon.bipod_deployed.astype(jnp.uint8) << jnp.uint8(6))
        | (fir.astype(jnp.uint8) << jnp.uint8(7))
    ).reshape(total_agents)
    act_flags = (
        action.want_sprint.astype(jnp.uint8)
        | (action.want_jump.astype(jnp.uint8) << jnp.uint8(1))
        | (action.want_slide.astype(jnp.uint8) << jnp.uint8(2))
    ).reshape(total_agents)
    return in_flags, act_flags


def _config_flags(config: SimConfig) -> int:
    return (
        (1 if config.enable_prone else 0)
        | (2 if config.enable_sights else 0)
        | (4 if config.enable_lean else 0)
        | (8 if config.enable_bipod else 0)
        | (16 if config.enable_slide else 0)
        | (32 if config.enable_jump else 0)
        | (64 if config.enable_stamina else 0)
        | (128 if config.enable_weapon_lowering else 0)
    )


def _output_specs(total_agents: int) -> tuple[jax.ShapeDtypeStruct, ...]:
    f32 = jax.ShapeDtypeStruct((total_agents,), jnp.float32)
    f32_2 = jax.ShapeDtypeStruct((total_agents, 2), jnp.float32)
    f32_3 = jax.ShapeDtypeStruct((total_agents, 3), jnp.float32)
    i8 = jax.ShapeDtypeStruct((total_agents,), jnp.int8)
    u8 = jax.ShapeDtypeStruct((total_agents,), jnp.uint8)
    i16 = jax.ShapeDtypeStruct((total_agents,), jnp.int16)
    i32 = jax.ShapeDtypeStruct((total_agents,), jnp.int32)
    return (
        f32_3,  # out_pos
        f32_3,  # out_vel
        f32,  # out_yaw
        f32,  # out_pitch
        i8,  # out_stance
        f32,  # out_health
        u8,  # out_alive
        f32,  # out_stamina
        u8,  # out_on_ground
        u8,  # out_on_ladder
        i32,  # out_area_idx
        f32,  # out_lean
        f32_3,  # out_lean_offsets
        f32,  # out_eye_height
        f32,  # out_crouch_frac
        i8,  # out_stance_from
        f32,  # out_stance_timer
        f32,  # out_prone_cooldown
        f32,  # out_prone_yaw
        f32,  # out_crawl_time
        f32,  # out_sprint_time
        i16,  # out_slide_ticks
        f32,  # out_stamina_max
        f32,  # out_jump_cooldown
        u8,  # out_jump_held
        u8,  # out_airborne_jump
        f32,  # out_fall_start_z
        f32_2,  # out_heading
        f32,  # out_weapon_ready_timer
    )


def _unpack_agent_state(
    agents: AgentState,
    outs: tuple[jax.Array, ...],
    batch_size: int,
    num_agents: int,
) -> AgentState:
    ba = (batch_size, num_agents)
    ba2 = (batch_size, num_agents, 2)
    ba3 = (batch_size, num_agents, 3)
    next_motor = agents.motor._replace(
        lean=outs[11].reshape(ba),
        lean_offsets=outs[12].reshape(ba3),
        eye_height=outs[13].reshape(ba),
        crouch_frac=outs[14].reshape(ba),
        stance_from=outs[15].reshape(ba),
        stance_timer=outs[16].reshape(ba),
        prone_cooldown=outs[17].reshape(ba),
        prone_yaw=outs[18].reshape(ba),
        crawl_time=outs[19].reshape(ba),
        sprint_time=outs[20].reshape(ba),
        slide_ticks=outs[21].reshape(ba),
        stamina_max=outs[22].reshape(ba),
        jump_cooldown=outs[23].reshape(ba),
        jump_held=(outs[24] != jnp.uint8(0)).reshape(ba),
        airborne_jump=(outs[25] != jnp.uint8(0)).reshape(ba),
        fall_start_z=outs[26].reshape(ba),
        heading=outs[27].reshape(ba2),
        weapon_ready_timer=outs[28].reshape(ba),
    )
    return agents._replace(
        pos=outs[0].reshape(ba3),
        vel=outs[1].reshape(ba3),
        yaw=outs[2].reshape(ba),
        pitch=outs[3].reshape(ba),
        stance=outs[4].reshape(ba),
        health=outs[5].reshape(ba),
        alive=(outs[6] != jnp.uint8(0)).reshape(ba),
        stamina=outs[7].reshape(ba),
        on_ground=(outs[8] != jnp.uint8(0)).reshape(ba),
        on_ladder=(outs[9] != jnp.uint8(0)).reshape(ba),
        area_idx=outs[10].reshape(ba),
        motor=next_motor,
    )


def cuda_movement_step(
    agents: AgentState,
    action: _MoveActionLike,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    world: WorldDynamicState | None = None,
    weight_factor: jax.Array | None = None,
    origin_xy: jax.Array | None = None,
    cell_size: float = CELL,
    ladder_mask: jax.Array | None = None,
    body_radius: float = HULL_HALF_WIDTH,
    separation_z_band: float = 75.0,
    firing: jax.Array | None = None,
    teammate_push_mask: jax.Array | None = None,
) -> AgentState:
    """Run the entire per-tick movement pipeline in a single fused CUDA C++ FFI kernel."""
    assert tables.hull_grid is not None
    assert tables.hull_free is not None
    batch_size, num_agents = int(agents.pos.shape[0]), int(agents.pos.shape[1])
    total_agents = batch_size * num_agents
    if total_agents == 0:
        return agents

    dt = float(config.dt)
    substeps = int(config.max_move_substeps)
    h = dt / float(substeps)
    slide_ticks_total = max(1, round(_SLIDE_DURATION_SECONDS / dt))
    max_reach = max(_LEAN_SHOT_LEFT_STAND_Y, abs(_LEAN_SHOT_RIGHT_STAND_Y)) + _LEAN_BOX_HALF
    n_lean_samples = max(8, math.ceil(max_reach / (0.5 * float(cell_size))))

    g2d, f2d, cfg = _flatten_hull_pair(tables.hull_grid, tables.hull_free, cell_size=cell_size, body_radius=body_radius)
    obs = _prepare_safe_obstacles(tables, world, batch_size)
    ag: _AreaGridFlat = _flatten_area_grid_tables(tables, batch_size)

    if origin_xy is None:
        origin = jnp.zeros((batch_size, 2), dtype=jnp.float32)
    else:
        arr = origin_xy.astype(jnp.float32)
        origin = jnp.broadcast_to(arr[None, :], (batch_size, 2)) if arr.ndim == 1 else arr

    in_flags, act_flags = _pack_agent_and_action_flags(agents, action, ladder_mask, firing, total_agents)
    teammate_push_u8 = (
        jnp.ones((total_agents,), dtype=jnp.uint8)
        if teammate_push_mask is None
        else jnp.broadcast_to(jnp.asarray(teammate_push_mask, dtype=jnp.bool_), (batch_size, num_agents))
        .astype(jnp.uint8)
        .reshape(total_agents)
    )
    has_wf = 1 if weight_factor is not None else 0
    wf_buf = (
        jnp.broadcast_to(weight_factor.astype(jnp.float32), (batch_size, num_agents)).reshape(total_agents)
        if weight_factor is not None
        else jnp.zeros((1,), dtype=jnp.float32)
    )

    lanes_per_block = min(batch_size, max(1, _MAX_BLOCK_THREADS // num_agents))
    block_x = lanes_per_block * num_agents
    grid_x = (batch_size + lanes_per_block - 1) // lanes_per_block

    launcher = make_cuda_ffi_call(
        CUDA_MOVEMENT_STEP_SOURCE,
        CUDA_MOVEMENT_STEP_KERNEL_NAME,
        _output_specs(total_agents),
        grid=grid_x,
        block=block_x,
        i32_args=(
            batch_size,
            num_agents,
            lanes_per_block,
            1 if cfg.batched else 0,
            cfg.num_layers,
            cfg.grid_w,
            cfg.grid_h,
            cfg.span,
            obs.num_doors,
            1 if obs.doors_batched else 0,
            obs.num_breakables,
            1 if obs.breakables_batched else 0,
            ag.grid_size,
            ag.k_slots,
            ag.area_cap,
            1 if ag.batched_grid else 0,
            1 if ag.batched_centers else 0,
            substeps,
            slide_ticks_total,
            n_lean_samples,
            has_wf,
            _config_flags(config),
        ),
        f32_args=(
            dt,
            h,
            float(cell_size),
            float(body_radius),
            float(separation_z_band),
        ),
    )

    motor = agents.motor
    outs = launcher(
        g2d.reshape(-1),
        f2d.reshape(-1),
        origin.reshape(batch_size, 2),
        obs.door_bounds.reshape(-1),
        obs.door_blocking.reshape(-1),
        obs.brk_bounds.reshape(-1),
        obs.brk_intact.reshape(-1),
        obs.lane_obs_flags.reshape(batch_size),
        ag.grid_2d.reshape(-1),
        ag.meta_2d.reshape(batch_size, 3),
        ag.centers_2d.reshape(-1),
        ag.num_areas_1d.reshape(batch_size),
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.vel.astype(jnp.float32).reshape(total_agents, 3),
        agents.yaw.astype(jnp.float32).reshape(total_agents),
        agents.pitch.astype(jnp.float32).reshape(total_agents),
        agents.stance.astype(jnp.int8).reshape(total_agents),
        agents.health.astype(jnp.float32).reshape(total_agents),
        agents.stamina.astype(jnp.float32).reshape(total_agents),
        agents.area_idx.astype(jnp.int32).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        in_flags,
        motor.lean.astype(jnp.float32).reshape(total_agents),
        motor.eye_height.astype(jnp.float32).reshape(total_agents),
        motor.crouch_frac.astype(jnp.float32).reshape(total_agents),
        motor.stance_from.astype(jnp.int8).reshape(total_agents),
        motor.stance_timer.astype(jnp.float32).reshape(total_agents),
        motor.prone_cooldown.astype(jnp.float32).reshape(total_agents),
        motor.prone_yaw.astype(jnp.float32).reshape(total_agents),
        motor.crawl_time.astype(jnp.float32).reshape(total_agents),
        motor.sprint_time.astype(jnp.float32).reshape(total_agents),
        motor.slide_ticks.astype(jnp.int16).reshape(total_agents),
        motor.stamina_max.astype(jnp.float32).reshape(total_agents),
        motor.jump_cooldown.astype(jnp.float32).reshape(total_agents),
        motor.fall_start_z.astype(jnp.float32).reshape(total_agents),
        motor.heading.astype(jnp.float32).reshape(total_agents, 2),
        motor.weapon_ready_timer.astype(jnp.float32).reshape(total_agents),
        motor.turn_rate_scale.astype(jnp.float32).reshape(total_agents),
        agents.weapon.sights_up.astype(jnp.float32).reshape(total_agents),
        agents.weapon.reload_kind.astype(jnp.int8).reshape(total_agents),
        wf_buf,
        action.move_xy.astype(jnp.float32).reshape(total_agents, 2),
        action.yaw_delta.astype(jnp.float32).reshape(total_agents),
        action.pitch_delta.astype(jnp.float32).reshape(total_agents),
        action.want_stance.astype(jnp.int8).reshape(total_agents),
        action.want_lean.astype(jnp.int8).reshape(total_agents),
        act_flags,
        teammate_push_u8,
    )
    return _unpack_agent_state(agents, outs, batch_size, num_agents)


__all__ = [
    "CUDA_MOVEMENT_STEP_KERNEL_NAME",
    "CUDA_MOVEMENT_STEP_SOURCE",
    "MAX_CUDA_MOVEMENT_AGENTS",
    "cuda_movement_step",
    "supports_cuda_movement",
]
