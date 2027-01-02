"""Unified C++/CUDA FFI multi-kernel ``sim_step`` pipeline driver and fused post-step kernels.

Provides:
- :class:`CudaPipelineBuilder`: Ergonomic buffer-registry builder over
  :func:`mapgen.sim.core._cuda_ffi.make_cuda_ffi_pipeline` that chains multiple
  registered NVRTC kernels back-to-back on XLA's active ``CUstream`` inside a
  single command-buffer-compatible ``jax.ffi.ffi_call`` node (with optional
  ``input_output_aliases`` for zero-copy in-place ``SimState`` mutation).
- :func:`cuda_doors_breakables_step`: Fused SIMT CUDA C++ kernel replacing the
  pure-JAX ``step_doors_and_breakables`` pass.
- :func:`cuda_outcome_reward_step`: Fused SIMT CUDA C++ kernel replacing
  ``_outcome_reward``, tick advancement, truncation/termination flags, and
  terminal-lane freezing of ``tick`` / ``episode_return``.

This module performs no JAX array allocation at import time and keeps imports
strictly acyclic (depending only on ``_cuda_ffi`` and ``state``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._cuda_ffi import (
    CudaPipelineStage,
    make_cuda_ffi_call,
    make_cuda_ffi_pipeline,
)
from mapgen.sim.core.state import (
    DOOR_INTERACT_RANGE,
    NO_INDEX,
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_ONGOING,
    OUTCOME_TIMEOUT,
    TEAM_NONE,
    AgentState,
    ObjectiveState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
    valid_mask,
)

CUDA_DOORS_BREAKABLES_KERNEL_NAME: Final[str] = "cuda_doors_breakables_kernel"
CUDA_OUTCOME_REWARD_KERNEL_NAME: Final[str] = "cuda_outcome_reward_kernel"
CUDA_OBJECTIVES_CORE_KERNEL_NAME: Final[str] = "cuda_objectives_core_kernel"
CUDA_WAYPOINTS_STEP_KERNEL_NAME: Final[str] = "cuda_waypoints_step_kernel"

_INTERACT_HEIGHT: Final[float] = 36.0
_OBJ_TIMER_EPS: Final[float] = 1e-5
_MAX_BLOCK_THREADS: Final[int] = 256
_WP_REACH_RADIUS: Final[float] = 24.0
_WP_MAX_Z_DIFF: Final[float] = 96.0
_WP_MAX_XY_DIST: Final[float] = 600.0
_WP_SEG_MAX_XY_STEP: Final[float] = 128.0
_WP_STUCK_MIN_PROGRESS: Final[float] = 48.0
_WP_STUCK_MIN_Z_PROGRESS: Final[float] = 72.0
_WP_STUCK_TICKS: Final[int] = 40
_WP_STUCK_RECOVERED: Final[int] = -1
_WP_Z_WEIGHT: Final[float] = 2.0
_WP_DEFAULT_ZONE_RADIUS: Final[float] = 160.0

_CUDA_TYPEDEFS: Final[str] = """typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
"""


def _f32_lit(val: float) -> str:
    return f"{float(val)!r}f"


_CUDA_DOORS_BREAKABLES_CONSTANTS: Final[str] = (
    "\n".join(
        [
            f"static constexpr float K_INTERACT_HEIGHT = {_f32_lit(_INTERACT_HEIGHT)};",
        ]
    )
    + "\n"
)

_CUDA_DOORS_BREAKABLES_BODY: Final[str] = r"""
extern "C" __global__ void cuda_doors_breakables_kernel(
    // Inputs (12)
    const float* __restrict__ agent_pos,        // [B * A, 3]
    const uint8_t* __restrict__ agent_live,     // [B * A]
    const float* __restrict__ door_bounds,      // [D, 6] or [B * D, 6]
    const uint8_t* __restrict__ door_can_open,  // [B * D]
    const uint8_t* __restrict__ door_open_in,   // [B * D]
    const uint8_t* __restrict__ stage_adv,      // [B]
    const float* __restrict__ brk_hp_in,        // [B * K]
    const uint8_t* __restrict__ brk_valid,      // [B * K]
    const float* __restrict__ bullet_brk_dmg,   // [B * K]
    const float* __restrict__ blast_brk_dmg,    // [B * K]
    // Outputs (2)
    uint8_t* __restrict__ door_open_out,        // [B * D]
    float* __restrict__ brk_hp_out,             // [B * K]
    // i32_args (7)
    int32_t batch_size,
    int32_t num_agents,
    int32_t num_doors,
    int32_t doors_batched,
    int32_t num_breakables,
    int32_t has_bullet_dmg,
    int32_t has_blast_dmg,
    // f32_args (1)
    float interact_range_sq
) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) return;

    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t stride = static_cast<int32_t>(blockDim.x);

    // 1. Dynamic door proximity & stage-advance opening.
    if (num_doors > 0) {
        bool lane_stage_adv = (stage_adv[b] != 0u);
        int32_t a_base = b * num_agents;
        int32_t d_lane_base = b * num_doors;
        for (int32_t d = tid; d < num_doors; d += stride) {
            int32_t d_flat = d_lane_base + d;
            uint8_t prev_open = door_open_in[d_flat] != 0u ? 1u : 0u;
            if (door_can_open[d_flat] == 0u || prev_open != 0u) {
                door_open_out[d_flat] = prev_open;
                continue;
            }
            if (lane_stage_adv) {
                door_open_out[d_flat] = 1u;
                continue;
            }
            int32_t b_idx = (doors_batched != 0) ? d_flat : d;
            const float* bb = door_bounds + b_idx * 6;
            float lox = fminf(bb[0], bb[3]);
            float loy = fminf(bb[1], bb[4]);
            float loz = fminf(bb[2], bb[5]);
            float hix = fmaxf(bb[0], bb[3]);
            float hiy = fmaxf(bb[1], bb[4]);
            float hiz = fmaxf(bb[2], bb[5]);

            bool opened = false;
            for (int32_t a = 0; a < num_agents; ++a) {
                int32_t af = a_base + a;
                if (agent_live[af] == 0u) continue;
                float px = agent_pos[af * 3 + 0];
                float py = agent_pos[af * 3 + 1];
                float pz = agent_pos[af * 3 + 2] + K_INTERACT_HEIGHT;
                float cx = fminf(fmaxf(px, lox), hix);
                float cy = fminf(fmaxf(py, loy), hiy);
                float cz = fminf(fmaxf(pz, loz), hiz);
                float dx = px - cx;
                float dy = py - cy;
                float dz = pz - cz;
                if (dx * dx + dy * dy + dz * dz <= interact_range_sq) {
                    opened = true;
                    break;
                }
            }
            door_open_out[d_flat] = opened ? 1u : 0u;
        }
    }

    // 2. Breakable window/crate HP damage clamping.
    if (num_breakables > 0) {
        int32_t k_lane_base = b * num_breakables;
        for (int32_t k = tid; k < num_breakables; k += stride) {
            int32_t k_flat = k_lane_base + k;
            float cur_hp = brk_hp_in[k_flat];
            bool valid = (brk_valid[k_flat] != 0u);
            if (!valid) {
                brk_hp_out[k_flat] = cur_hp;
                continue;
            }
            if (cur_hp <= 0.0f) {
                brk_hp_out[k_flat] = 0.0f;
                continue;
            }
            float dmg = 0.0f;
            if (has_bullet_dmg != 0) {
                dmg += fmaxf(bullet_brk_dmg[k_flat], 0.0f);
            }
            if (has_blast_dmg != 0) {
                dmg += fmaxf(blast_brk_dmg[k_flat], 0.0f);
            }
            brk_hp_out[k_flat] = fmaxf(cur_hp - dmg, 0.0f);
        }
    }
}
"""

CUDA_DOORS_BREAKABLES_SOURCE: Final[str] = (
    _CUDA_TYPEDEFS + _CUDA_DOORS_BREAKABLES_CONSTANTS + _CUDA_DOORS_BREAKABLES_BODY
)

_CUDA_OUTCOME_REWARD_CONSTANTS: Final[str] = (
    "\n".join(
        [
            f"static constexpr int8_t K_OUTCOME_ONGOING = {int(OUTCOME_ONGOING)};",
            f"static constexpr int8_t K_OUTCOME_ATTACK_WIN = {int(OUTCOME_ATTACK_WIN)};",
            f"static constexpr int8_t K_OUTCOME_DEFEND_WIN = {int(OUTCOME_DEFEND_WIN)};",
            f"static constexpr int8_t K_OUTCOME_TIMEOUT = {int(OUTCOME_TIMEOUT)};",
            f"static constexpr int8_t K_TEAM_NONE = {int(TEAM_NONE)};",
        ]
    )
    + "\n"
)

_CUDA_OUTCOME_REWARD_BODY: Final[str] = r"""
extern "C" __global__ void cuda_outcome_reward_kernel(
    // Inputs (7)
    const int32_t* __restrict__ prev_tick,       // [B]
    const int8_t* __restrict__ prev_outcome,     // [B]
    const int8_t* __restrict__ next_outcome,     // [B]
    const float* __restrict__ prev_ep_return,    // [B * A]
    const uint8_t* __restrict__ active_mask,     // [B * A]
    const int8_t* __restrict__ team,             // [B * A]
    const int32_t* __restrict__ max_ticks_buf,   // [1] or [B]
    // Outputs (5)
    float* __restrict__ out_reward,              // [B * A]
    float* __restrict__ out_ep_return,           // [B * A]
    int32_t* __restrict__ out_tick,              // [B]
    uint8_t* __restrict__ out_terminated,        // [B]
    uint8_t* __restrict__ out_truncated,         // [B]
    // i32_args (5)
    int32_t batch_size,
    int32_t num_agents,
    int32_t max_ticks,
    int32_t attacking_team,
    int32_t max_ticks_mode
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batch_size) return;

    int32_t mt = (max_ticks_mode == 2) ? max_ticks_buf[b] : ((max_ticks_mode == 1) ? max_ticks_buf[0] : max_ticks);
    int32_t pt = prev_tick[b];
    int8_t po = prev_outcome[b];
    int8_t no = next_outcome[b];
    bool was_terminal = (po != K_OUTCOME_ONGOING);

    int32_t nt_raw = pt + 1;
    bool just_truncated = (!was_terminal) && (no == K_OUTCOME_ONGOING) && (pt < mt) && (nt_raw >= mt);
    bool just_terminated = (!was_terminal) && (no != K_OUTCOME_ONGOING);

    bool att_won = just_terminated && (no == K_OUTCOME_ATTACK_WIN);
    bool def_won = (just_terminated && ((no == K_OUTCOME_DEFEND_WIN) || (no == K_OUTCOME_TIMEOUT))) || just_truncated;

    int8_t att_t = static_cast<int8_t>(attacking_team);
    int32_t base = b * num_agents;
    for (int32_t a = 0; a < num_agents; ++a) {
        int32_t idx = base + a;
        bool act = (active_mask[idx] != 0u);
        int8_t t = team[idx];
        bool is_att = act && (t == att_t);
        bool is_def = act && (t != att_t) && (t != K_TEAM_NONE);
        float att_rew = is_att ? 1.0f : (is_def ? -1.0f : 0.0f);
        float def_rew = is_def ? 1.0f : (is_att ? -1.0f : 0.0f);
        float rew = (att_won ? att_rew : 0.0f) + (def_won ? def_rew : 0.0f);
        out_reward[idx] = rew;
        float prev_ret = prev_ep_return[idx];
        out_ep_return[idx] = was_terminal ? prev_ret : (prev_ret + rew);
    }

    int32_t final_tick = was_terminal ? pt : nt_raw;
    int8_t final_outcome = was_terminal ? po : no;
    bool terminated = (final_outcome != K_OUTCOME_ONGOING);
    bool truncated = (!terminated) && (final_tick >= mt);

    out_tick[b] = final_tick;
    out_terminated[b] = terminated ? 1u : 0u;
    out_truncated[b] = truncated ? 1u : 0u;
}
"""

CUDA_OUTCOME_REWARD_SOURCE: Final[str] = _CUDA_TYPEDEFS + _CUDA_OUTCOME_REWARD_CONSTANTS + _CUDA_OUTCOME_REWARD_BODY

_CUDA_OBJECTIVES_CORE_CONSTANTS: Final[str] = (
    "\n".join(
        [
            f"static constexpr int8_t K_OBJ_ONGOING = {int(OUTCOME_ONGOING)};",
            f"static constexpr int8_t K_OBJ_ATTACK_WIN = {int(OUTCOME_ATTACK_WIN)};",
            f"static constexpr int8_t K_OBJ_DEFEND_WIN = {int(OUTCOME_DEFEND_WIN)};",
            f"static constexpr int8_t K_OBJ_TIMEOUT = {int(OUTCOME_TIMEOUT)};",
            f"static constexpr int8_t K_OBJ_TEAM_NONE = {int(TEAM_NONE)};",
            f"static constexpr float K_OBJ_FULL_HEALTH = {_f32_lit(FULL_HEALTH)};",
            f"static constexpr float K_OBJ_TIMER_EPS = {_f32_lit(_OBJ_TIMER_EPS)};",
        ]
    )
    + "\n"
)

_CUDA_OBJECTIVES_CORE_BODY: Final[str] = r"""
extern "C" __global__ void cuda_objectives_core_kernel(
    // Inputs (25)
    const float* __restrict__ agent_pos,            // [B*A, 3]
    const uint8_t* __restrict__ agent_alive,        // [B*A]
    const uint8_t* __restrict__ agent_active,       // [B*A]
    const int8_t* __restrict__ agent_team,          // [B*A]
    const int32_t* __restrict__ agent_area_idx,     // [B*A]
    const float* __restrict__ agent_health,         // [B*A]
    const int16_t* __restrict__ agent_ammo_clip,    // [B*A]
    const int16_t* __restrict__ agent_ammo_reserve, // [B*A]
    const int16_t* __restrict__ agent_frag_stock,   // [B*A]
    const float* __restrict__ agent_life_age,       // [B*A]
    const float* __restrict__ agent_resupply_cd,    // [B*A]
    const uint8_t* __restrict__ agent_left_zone,    // [B*A]
    const int16_t* __restrict__ clip_cap,           // [B*A]
    const uint8_t* __restrict__ is_single_round,    // [B*A]
    const int16_t* __restrict__ obj_stage,          // [B]
    const float* __restrict__ obj_progress,         // [B]
    const float* __restrict__ obj_cache_hp,         // [B]
    const uint8_t* __restrict__ obj_counterattack,  // [B]
    const int32_t* __restrict__ obj_counter_ticks,  // [B]
    const int8_t* __restrict__ obj_outcome,         // [B]
    const float* __restrict__ cache_damage,         // [B]
    const float* __restrict__ obj_zones,            // [S*C] or [B*S*C] or [1]
    const uint8_t* __restrict__ stage_is_cache_tbl, // [S]
    const uint8_t* __restrict__ obj_area_mask,      // [MS*MC] or [B*MS*MC] or [1]
    const float* __restrict__ resupply_zones,       // [2*RC] or [B*2*RC] or [1]
    // Outputs (16)
    int16_t* __restrict__ out_stage,                // [B]
    float* __restrict__ out_progress,               // [B]
    float* __restrict__ out_cache_hp,               // [B]
    uint8_t* __restrict__ out_counterattack,        // [B]
    int32_t* __restrict__ out_counter_ticks,        // [B]
    int8_t* __restrict__ out_outcome,               // [B]
    uint8_t* __restrict__ out_stage_captured,       // [B]
    uint8_t* __restrict__ out_advance_stage,        // [B]
    uint8_t* __restrict__ out_heal_event,           // [B]
    uint8_t* __restrict__ out_round_over,           // [B]
    uint8_t* __restrict__ out_need_cap_lane,        // [B]
    float* __restrict__ out_life_age,               // [B*A]
    float* __restrict__ out_resupply_cd,            // [B*A]
    uint8_t* __restrict__ out_left_zone,            // [B*A]
    uint8_t* __restrict__ out_do_resupply,          // [B*A]
    uint8_t* __restrict__ out_can_heal,             // [B*A]
    // i32_args (20)
    int32_t batch_size,
    int32_t num_agents,
    int32_t num_stages,
    int32_t obj_zones_mode,
    int32_t obj_zones_cols,
    int32_t area_mask_mode,
    int32_t area_mask_stages,
    int32_t area_mask_cap,
    int32_t resupply_mode,
    int32_t resupply_cols,
    int32_t attacking_team,
    int32_t speedup_max,
    int32_t counterattack_disable,
    int32_t counterattack_duration_ticks,
    int32_t round_time_ticks,
    int32_t capture_respawns,
    int32_t resupply_heal,
    int32_t resupply_reserve,
    int32_t resupply_frag_stock,
    int32_t max_mags,
    // f32_args (8)
    float dt,
    float capture_time,
    float speedup_rate,
    float defender_clear_speedup,
    float empty_decay_rate,
    float initial_cache_health,
    float default_zone_radius,
    float resupply_health_min_age
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batch_size) return;

    int32_t stage_i = static_cast<int32_t>(obj_stage[b]);
    int32_t safe_stage = (stage_i < 0) ? 0 : ((stage_i >= num_stages) ? (num_stages - 1) : stage_i);
    bool ongoing = (obj_outcome[b] == K_OBJ_ONGOING);

    // 1. Active zone extraction and valid stage count.
    float zcx = 0.0f, zcy = 0.0f, zcz = 0.0f;
    float zrad = default_zone_radius;
    bool is_cache = (stage_is_cache_tbl[safe_stage] != 0u);
    int32_t valid_stages = num_stages;
    if (obj_zones_mode != 0) {
        int32_t z_lane_off = (obj_zones_mode == 2) ? (b * num_stages * obj_zones_cols) : 0;
        const float* row = obj_zones + z_lane_off + safe_stage * obj_zones_cols;
        zcx = row[0];
        zcy = row[1];
        zcz = row[2];
        if (obj_zones_cols >= 4) {
            zrad = row[3];
            int32_t cnt = 0;
            for (int32_t s = 0; s < num_stages; ++s) {
                if (obj_zones[z_lane_off + s * obj_zones_cols + 3] > 0.0f) cnt++;
            }
            valid_stages = (cnt > 0) ? cnt : num_stages;
        }
        if (obj_zones_cols >= 5) {
            is_cache = (row[4] > 0.5f);
        }
    }

    // Check whether objective_area_mask is non-empty for this stage.
    const uint8_t* stage_mask_row = nullptr;
    bool has_stage_mask = false;
    if (area_mask_mode != 0 && area_mask_stages > 0 && area_mask_cap > 0) {
        int32_t ms = (stage_i < 0) ? 0 : ((stage_i >= area_mask_stages) ? (area_mask_stages - 1) : stage_i);
        int32_t m_off = (area_mask_mode == 2)
            ? ((b * area_mask_stages + ms) * area_mask_cap)
            : (ms * area_mask_cap);
        stage_mask_row = obj_area_mask + m_off;
        for (int32_t i = 0; i < area_mask_cap; ++i) {
            if (stage_mask_row[i] != 0u) {
                has_stage_mask = true;
                break;
            }
        }
    }

    // 2. Count living attackers/defenders inside active objective zone & check dead active agents.
    int8_t att_t = static_cast<int8_t>(attacking_team);
    int32_t att_in_zone = 0;
    int32_t def_in_zone = 0;
    bool any_att_alive = false;
    bool any_dead_active = false;
    int32_t a_base = b * num_agents;
    for (int32_t a = 0; a < num_agents; ++a) {
        int32_t idx = a_base + a;
        bool act = (agent_active[idx] != 0u);
        bool alv = (agent_alive[idx] != 0u);
        if (act && !alv) any_dead_active = true;
        if (!act || !alv) continue;
        int8_t tm = agent_team[idx];
        bool is_att = (tm == att_t);
        bool is_def = (!is_att) && (tm != K_OBJ_TEAM_NONE);
        if (is_att) any_att_alive = true;
        if (!is_att && !is_def) continue;

        bool in_z;
        if (has_stage_mask) {
            int32_t ai = agent_area_idx[idx];
            in_z = (ai >= 0 && ai < area_mask_cap) && (stage_mask_row[ai] != 0u);
        } else {
            float dx = agent_pos[idx * 3 + 0] - zcx;
            float dy = agent_pos[idx * 3 + 1] - zcy;
            float dz = agent_pos[idx * 3 + 2] - zcz;
            in_z = (sqrtf(dx * dx + dy * dy + dz * dz) <= zrad);
        }
        if (in_z) {
            if (is_att) att_in_zone++;
            else def_in_zone++;
        }
    }

    // 3. Capture progress, cache health, clock, and round outcome transitions.
    bool att_eliminated = ongoing && (!any_att_alive);
    bool in_counter = (obj_counterattack[b] != 0u);
    bool contested = (att_in_zone > 0) && (def_in_zone > 0);
    int32_t att_extra = (att_in_zone - 1 < 0) ? 0 : ((att_in_zone - 1 > speedup_max) ? speedup_max : (att_in_zone - 1));
    int32_t def_extra = (def_in_zone - 1 < 0) ? 0 : ((def_in_zone - 1 > speedup_max) ? speedup_max : (def_in_zone - 1));
    float att_bonus = 1.0f + speedup_rate * static_cast<float>(att_extra);
    float def_bonus = defender_clear_speedup * (1.0f + speedup_rate * static_cast<float>(def_extra));
    int32_t net_diff = att_in_zone - def_in_zone;
    int32_t tot_in = (att_in_zone + def_in_zone > 1) ? (att_in_zone + def_in_zone) : 1;
    float contest_frac = fabsf(static_cast<float>(net_diff)) / static_cast<float>(tot_in);

    float delta_rate;
    if (contested) {
        if (net_diff > 0) delta_rate = (att_bonus * contest_frac) / capture_time;
        else if (net_diff < 0) delta_rate = -(def_bonus * contest_frac) / capture_time;
        else delta_rate = 0.0f;
    } else if (att_in_zone > 0) {
        delta_rate = att_bonus / capture_time;
    } else if (def_in_zone > 0) {
        delta_rate = -def_bonus / capture_time;
    } else {
        delta_rate = -empty_decay_rate / capture_time;
    }

    bool in_cap_phase = ongoing && (!att_eliminated) && (!is_cache) && (!in_counter);
    bool in_ctr_phase = ongoing && (!att_eliminated) && in_counter;
    float cur_prog = obj_progress[b];
    float new_progress = cur_prog;
    if (in_cap_phase) {
        float cap_max = (def_in_zone > 0) ? 0.999f : 1.0f;
        new_progress = fminf(fmaxf(cur_prog + delta_rate * dt, 0.0f), cap_max);
    } else if (in_ctr_phase) {
        float ctr_delta = 0.0f;
        if (contested) {
            if (def_in_zone > att_in_zone) ctr_delta = -(def_bonus * contest_frac) / capture_time;
        } else if (def_in_zone > 0) {
            ctr_delta = -def_bonus / capture_time;
        }
        new_progress = fminf(fmaxf(cur_prog + ctr_delta * dt, 0.0f), 1.0f);
    }
    bool zone_captured = in_cap_phase && (new_progress >= 1.0f) && (def_in_zone == 0);

    bool in_cache_phase = ongoing && (!att_eliminated) && is_cache;
    float cur_chp = obj_cache_hp[b];
    float new_cache_hp = in_cache_phase ? fmaxf(cur_chp - fmaxf(cache_damage[b], 0.0f), 0.0f) : cur_chp;
    bool cache_destroyed = in_cache_phase && (cur_chp > 0.0f) && (new_cache_hp <= 0.0f);

    int32_t cur_ticks = obj_counter_ticks[b];
    bool clock_active = ongoing && (!att_eliminated) && (cur_ticks > 0);
    int32_t ticked_clock = clock_active ? ((cur_ticks - 1 > 0) ? (cur_ticks - 1) : 0) : cur_ticks;
    bool clock_expired = clock_active && (ticked_clock == 0);

    bool def_retook = in_ctr_phase && (new_progress <= 0.0f);
    bool ctr_held = in_ctr_phase && (!def_retook) && clock_expired;

    bool raw_captured = zone_captured || cache_destroyed;
    bool starts_counter = zone_captured && (counterattack_disable == 0);
    bool stage_captured = (raw_captured && (!starts_counter)) || ctr_held;

    bool is_last_stage = (stage_i + 1) >= valid_stages;
    bool attack_win = stage_captured && is_last_stage;
    bool advance_stage = stage_captured && (!is_last_stage);
    bool defend_win = att_eliminated || def_retook;
    bool timeout = ongoing && (!att_eliminated) && (!in_counter) &&
                   (!stage_captured) && (!starts_counter) && clock_expired;

    int8_t new_outcome = defend_win
        ? K_OBJ_DEFEND_WIN
        : (attack_win ? K_OBJ_ATTACK_WIN : (timeout ? K_OBJ_TIMEOUT : obj_outcome[b]));
    int16_t new_stage = advance_stage ? static_cast<int16_t>(stage_i + 1) : obj_stage[b];
    bool new_ctr = starts_counter ? true : ((stage_captured || defend_win || timeout) ? false : in_counter);
    int32_t new_ctr_ticks = starts_counter
        ? counterattack_duration_ticks
        : (advance_stage ? round_time_ticks : ((attack_win || defend_win || timeout) ? 0 : ticked_clock));
    float final_progress = starts_counter ? 1.0f : (advance_stage ? 0.0f : new_progress);
    float final_cache_hp = advance_stage ? initial_cache_health : new_cache_hp;
    bool heal_event = raw_captured && (!defend_win);
    bool need_cap_lane = heal_event || ((capture_respawns != 0) && advance_stage && any_dead_active);

    out_stage[b] = new_stage;
    out_progress[b] = final_progress;
    out_cache_hp[b] = final_cache_hp;
    out_counterattack[b] = new_ctr ? 1u : 0u;
    out_counter_ticks[b] = new_ctr_ticks;
    out_outcome[b] = new_outcome;
    out_stage_captured[b] = stage_captured ? 1u : 0u;
    out_advance_stage[b] = advance_stage ? 1u : 0u;
    out_heal_event[b] = heal_event ? 1u : 0u;
    out_round_over[b] = (new_outcome != K_OBJ_ONGOING) ? 1u : 0u;
    out_need_cap_lane[b] = need_cap_lane ? 1u : 0u;

    // 4. Per-agent resupply timers & trigger check (exact when respawned == False).
    float att_rx = 0.0f, att_ry = 0.0f, att_rz = 0.0f, att_rr = default_zone_radius;
    float def_rx = 0.0f, def_ry = 0.0f, def_rz = 0.0f, def_rr = default_zone_radius;
    if (resupply_mode != 0) {
        int32_t r_off = (resupply_mode == 2) ? (b * 2 * resupply_cols) : 0;
        const float* rz_att = resupply_zones + r_off;
        const float* rz_def = resupply_zones + r_off + resupply_cols;
        att_rx = rz_att[0]; att_ry = rz_att[1]; att_rz = rz_att[2];
        def_rx = rz_def[0]; def_ry = rz_def[1]; def_rz = rz_def[2];
        if (resupply_cols >= 4) {
            att_rr = rz_att[3];
            def_rr = rz_def[3];
        }
    }

    int32_t res_clamp = (resupply_reserve > 0) ? resupply_reserve : 0;
    for (int32_t a = 0; a < num_agents; ++a) {
        int32_t idx = a_base + a;
        bool act = (agent_active[idx] != 0u);
        bool alv = (agent_alive[idx] != 0u);
        bool live_ex = act && alv;
        float la = live_ex ? (agent_life_age[idx] + dt) : agent_life_age[idx];
        float raw_cd = live_ex ? fmaxf(agent_resupply_cd[idx] - dt, 0.0f) : agent_resupply_cd[idx];
        float rcd = (raw_cd <= K_OBJ_TIMER_EPS) ? 0.0f : raw_cd;
        out_life_age[idx] = la;
        out_resupply_cd[idx] = rcd;

        if (resupply_mode == 0) {
            out_left_zone[idx] = agent_left_zone[idx];
            out_do_resupply[idx] = 0u;
            out_can_heal[idx] = 0u;
            continue;
        }

        int8_t tm = agent_team[idx];
        bool is_att = (tm == att_t);
        float ocx = is_att ? att_rx : def_rx;
        float ocy = is_att ? att_ry : def_ry;
        float ocz = is_att ? att_rz : def_rz;
        float orad = is_att ? att_rr : def_rr;
        float dx = agent_pos[idx * 3 + 0] - ocx;
        float dy = agent_pos[idx * 3 + 1] - ocy;
        float dz = agent_pos[idx * 3 + 2] - ocz;
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        bool live_team = live_ex && (tm != K_OBJ_TEAM_NONE);
        bool in_own = live_team && (dist <= orad);
        bool left_z = (agent_left_zone[idx] != 0u) || (live_team && (!in_own));
        out_left_zone[idx] = left_z ? 1u : 0u;

        int32_t ccap = static_cast<int32_t>(clip_cap[idx]);
        int32_t target_res;
        if (is_single_round[idx] != 0u) {
            target_res = resupply_reserve;
        } else if (ccap > 0) {
            int32_t max_cap = ccap * max_mags;
            target_res = (res_clamp < max_cap) ? res_clamp : max_cap;
        } else {
            target_res = 0;
        }
        bool can_h = (resupply_heal != 0) && ((la + K_OBJ_TIMER_EPS) >= resupply_health_min_age);
        bool needs = (static_cast<int32_t>(agent_ammo_clip[idx]) < ccap) ||
                     (static_cast<int32_t>(agent_ammo_reserve[idx]) < target_res) ||
                     (static_cast<int32_t>(agent_frag_stock[idx]) < resupply_frag_stock) ||
                     (can_h && (agent_health[idx] < K_OBJ_FULL_HEALTH));
        bool do_res = in_own && (rcd <= 0.0f) && needs;
        out_do_resupply[idx] = do_res ? 1u : 0u;
        out_can_heal[idx] = can_h ? 1u : 0u;
    }
}
"""

CUDA_OBJECTIVES_CORE_SOURCE: Final[str] = _CUDA_TYPEDEFS + _CUDA_OBJECTIVES_CORE_CONSTANTS + _CUDA_OBJECTIVES_CORE_BODY

_CUDA_WAYPOINTS_CONSTANTS: Final[str] = (
    "\n".join(
        [
            f"static constexpr int32_t K_WP_NO_INDEX = {int(NO_INDEX)};",
            f"static constexpr float K_WP_REACH_R = {_f32_lit(_WP_REACH_RADIUS)};",
            f"static constexpr float K_WP_MAX_Z_DIFF = {_f32_lit(_WP_MAX_Z_DIFF)};",
            f"static constexpr float K_WP_MAX_XY_DIST = {_f32_lit(_WP_MAX_XY_DIST)};",
            f"static constexpr float K_WP_SEG_MAX_XY_SQ = {_f32_lit(_WP_SEG_MAX_XY_STEP * _WP_SEG_MAX_XY_STEP)};",
            f"static constexpr float K_WP_STUCK_MIN_XY = {_f32_lit(_WP_STUCK_MIN_PROGRESS)};",
            f"static constexpr float K_WP_STUCK_MIN_Z = {_f32_lit(_WP_STUCK_MIN_Z_PROGRESS)};",
            f"static constexpr int32_t K_WP_STUCK_TICKS = {int(_WP_STUCK_TICKS)};",
            f"static constexpr int32_t K_WP_STUCK_RECOVERED = {int(_WP_STUCK_RECOVERED)};",
            f"static constexpr float K_WP_Z_WEIGHT = {_f32_lit(_WP_Z_WEIGHT)};",
            f"static constexpr float K_WP_DEFAULT_ZONE_R = {_f32_lit(_WP_DEFAULT_ZONE_RADIUS)};",
        ]
    )
    + "\n"
)

_CUDA_WAYPOINTS_BODY: Final[str] = r"""
extern "C" __global__ void cuda_waypoints_step_kernel(
    // Inputs (17)
    const float* __restrict__ pos,                 // [B*A, 3]
    const float* __restrict__ prev_pos,            // [B*A, 3] or [1]
    const uint8_t* __restrict__ alive,             // [B*A]
    const uint8_t* __restrict__ active_mask,       // [B*A]
    const int32_t* __restrict__ area_idx,          // [B*A]
    const int32_t* __restrict__ wp_area_in,        // [B*A]
    const float* __restrict__ wp_anchor_in,        // [B*A, 3]
    const int32_t* __restrict__ wp_stuck_in,       // [B*A]
    const uint8_t* __restrict__ reset_mask,        // [B*A] or [1]
    const uint8_t* __restrict__ moving_mask,       // [B*A] or [1]
    const int32_t* __restrict__ stage_in,          // [B]
    const float* __restrict__ obj_zones,           // [S*C] or [B*S*C]
    const float* __restrict__ area_centers,        // [AC*3] or [B*AC*3]
    const int32_t* __restrict__ num_areas,         // [1] or [B]
    const int32_t* __restrict__ walk_next,         // [WC*WC] or [B*WC*WC]
    const int32_t* __restrict__ obj_area_idx,      // [OS] or [B*OS] or [1]
    const uint8_t* __restrict__ obj_area_mask,     // [MS*MC] or [B*MS*MC] or [1]
    // Outputs (3)
    int32_t* __restrict__ out_wp_area,             // [B*A]
    float* __restrict__ out_wp_anchor,             // [B*A, 3]
    int32_t* __restrict__ out_wp_stuck,            // [B*A]
    // i32_args (18)
    int32_t batch_size,
    int32_t num_agents,
    int32_t num_stages,
    int32_t zones_batched,
    int32_t zones_cols,
    int32_t area_cap,
    int32_t centers_batched,
    int32_t num_areas_batched,
    int32_t walk_cap,
    int32_t walk_batched,
    int32_t obj_area_mode,
    int32_t obj_area_stages,
    int32_t area_mask_mode,
    int32_t area_mask_stages,
    int32_t area_mask_cap,
    int32_t has_prev_pos,
    int32_t has_reset_mask,
    int32_t has_moving_mask
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batch_size) return;

    int32_t st = stage_in[b];
    int32_t safe_st = (st < 0) ? 0 : ((st >= num_stages) ? (num_stages - 1) : st);
    int32_t z_off = ((zones_batched != 0) ? (b * num_stages + safe_st) : safe_st) * zones_cols;
    float ox = obj_zones[z_off + 0];
    float oy = obj_zones[z_off + 1];
    float oz = obj_zones[z_off + 2];
    float zrad = (zones_cols >= 4) ? obj_zones[z_off + 3] : K_WP_DEFAULT_ZONE_R;
    bool has_obj = isfinite(ox) && isfinite(oy) && isfinite(oz);
    float sox = has_obj ? ox : 0.0f;
    float soy = has_obj ? oy : 0.0f;
    float soz = has_obj ? oz : 0.0f;

    int32_t goal_area = K_WP_NO_INDEX;
    if (obj_area_mode != 0 && obj_area_stages > 0) {
        int32_t os = (safe_st < 0) ? 0 : ((safe_st >= obj_area_stages) ? (obj_area_stages - 1) : safe_st);
        int32_t o_off = (obj_area_mode == 2) ? (b * obj_area_stages + os) : os;
        int32_t pre = obj_area_idx[o_off];
        if (pre >= 0 && pre < area_cap) {
            goal_area = pre;
        }
    }
    const float* c_base = area_centers + ((centers_batched != 0) ? (b * area_cap * 3) : 0);
    if (goal_area == K_WP_NO_INDEX) {
        int32_t na = num_areas[(num_areas_batched != 0) ? b : 0];
        if (na > area_cap) na = area_cap;
        float best_d2 = 3.402823466e+38f;
        int32_t best_i = K_WP_NO_INDEX;
        for (int32_t i = 0; i < na; ++i) {
            float dx = sox - c_base[i * 3 + 0];
            float dy = soy - c_base[i * 3 + 1];
            float dz = K_WP_Z_WEIGHT * (soz - c_base[i * 3 + 2]);
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_i = i;
            }
        }
        goal_area = best_i;
    }

    const uint8_t* stage_mask_row = nullptr;
    bool has_stage_mask = false;
    if (area_mask_mode != 0 && area_mask_stages > 0 && area_mask_cap > 0) {
        int32_t ms = (st < 0) ? 0 : ((st >= area_mask_stages) ? (area_mask_stages - 1) : st);
        int32_t m_off = (area_mask_mode == 2)
            ? ((b * area_mask_stages + ms) * area_mask_cap)
            : (ms * area_mask_cap);
        stage_mask_row = obj_area_mask + m_off;
        for (int32_t i = 0; i < area_mask_cap; ++i) {
            if (stage_mask_row[i] != 0u) {
                has_stage_mask = true;
                break;
            }
        }
    }

    const int32_t* wn_base = walk_next + ((walk_batched != 0) ? (b * walk_cap * walk_cap) : 0);
    bool goal_valid = (goal_area >= 0 && goal_area < walk_cap);
    int32_t a_base = b * num_agents;

    for (int32_t a = 0; a < num_agents; ++a) {
        int32_t idx = a_base + a;
        float px = pos[idx * 3 + 0];
        float py = pos[idx * 3 + 1];
        float pz = pos[idx * 3 + 2];
        int32_t cur_a = area_idx[idx];

        bool in_obj = false;
        if (has_obj) {
            if (has_stage_mask) {
                in_obj = (cur_a >= 0 && cur_a < area_mask_cap) && (stage_mask_row[cur_a] != 0u);
            } else {
                float dx = px - sox;
                float dy = py - soy;
                float dz = pz - soz;
                in_obj = (sqrtf(dx * dx + dy * dy + dz * dz) <= zrad);
            }
        }

        int32_t fresh_wp = K_WP_NO_INDEX;
        if (has_obj && goal_valid && cur_a >= 0 && cur_a < walk_cap) {
            int32_t raw = wn_base[cur_a * walk_cap + goal_area];
            if (raw >= 0 && raw < area_cap) {
                fresh_wp = raw;
            }
        }

        bool reset = (has_reset_mask != 0) && (reset_mask[idx] != 0u);
        int32_t prev_wp = reset ? K_WP_NO_INDEX : wp_area_in[idx];
        bool prev_valid = (prev_wp >= 0 && prev_wp < area_cap);

        bool need_new = !prev_valid;
        if (prev_valid) {
            float pcx = c_base[prev_wp * 3 + 0];
            float pcy = c_base[prev_wp * 3 + 1];
            float pcz = c_base[prev_wp * 3 + 2];
            float ddx = pcx - px;
            float ddy = pcy - py;
            float d_xy = sqrtf(ddx * ddx + ddy * ddy);
            float dz = fabsf(pcz - pz);
            float reach_d_xy = d_xy;
            if (has_prev_pos != 0) {
                float ppx = prev_pos[idx * 3 + 0];
                float ppy = prev_pos[idx * 3 + 1];
                float ppz = prev_pos[idx * 3 + 2];
                if (isfinite(ppx) && isfinite(ppy) && isfinite(ppz)) {
                    float sx = px - ppx;
                    float sy = py - ppy;
                    float seg_len2 = sx * sx + sy * sy;
                    float seg_dz = fabsf(pz - ppz);
                    if (seg_len2 > 1e-6f && seg_len2 <= K_WP_SEG_MAX_XY_SQ && seg_dz <= K_WP_MAX_Z_DIFF) {
                        float apx = pcx - ppx;
                        float apy = pcy - ppy;
                        float t = fminf(fmaxf((apx * sx + apy * sy) / seg_len2, 0.0f), 1.0f);
                        float cx = ppx + t * sx;
                        float cy = ppy + t * sy;
                        float rdx = pcx - cx;
                        float rdy = pcy - cy;
                        reach_d_xy = sqrtf(rdx * rdx + rdy * rdy);
                    }
                }
            }
            if (reach_d_xy < K_WP_REACH_R || dz > K_WP_MAX_Z_DIFF || d_xy > K_WP_MAX_XY_DIST) {
                need_new = true;
            }
        }

        bool live = (active_mask[idx] != 0u) && (alive[idx] != 0u) && has_obj;
        bool moving = (has_moving_mask == 0) || (moving_mask[idx] != 0u);

        float anx = wp_anchor_in[idx * 3 + 0];
        float any = wp_anchor_in[idx * 3 + 1];
        float anz = wp_anchor_in[idx * 3 + 2];
        bool anchor_valid = isfinite(anx) && isfinite(any) && isfinite(anz);
        bool made_progress = false;
        if (anchor_valid) {
            float pdx = px - anx;
            float pdy = py - any;
            float pdz = fabsf(pz - anz);
            made_progress = (sqrtf(pdx * pdx + pdy * pdy) >= K_WP_STUCK_MIN_XY) || (pdz >= K_WP_STUCK_MIN_Z);
        }

        int32_t prev_stuck = wp_stuck_in[idx];
        bool already_rec = (prev_stuck < 0);
        bool clear_rec = (!live) || reset || (!anchor_valid) || made_progress;
        bool still_rec = already_rec && (!clear_rec);

        bool paused = in_obj || (!moving);
        bool can_count = live && (!need_new) && (!still_rec) && (!paused) && (!made_progress) && anchor_valid &&
                         (prev_wp != cur_a);
        int32_t cand_stuck = can_count ? ((prev_stuck > 0 ? prev_stuck : 0) + 1) : 0;
        bool stuck_trig = can_count && (cand_stuck >= K_WP_STUCK_TICKS);

        int32_t recover_wp = (cur_a >= 0 && cur_a < area_cap) ? cur_a : fresh_wp;
        int32_t next_wp = stuck_trig ? recover_wp : (need_new ? fresh_wp : prev_wp);
        out_wp_area[idx] = live ? next_wp : K_WP_NO_INDEX;
        out_wp_stuck[idx] = (stuck_trig || still_rec) ? K_WP_STUCK_RECOVERED : cand_stuck;

        bool keep_anchor = (can_count && (!stuck_trig)) || still_rec;
        out_wp_anchor[idx * 3 + 0] = keep_anchor ? anx : px;
        out_wp_anchor[idx * 3 + 1] = keep_anchor ? any : py;
        out_wp_anchor[idx * 3 + 2] = keep_anchor ? anz : pz;
    }
}
"""

CUDA_WAYPOINTS_STEP_SOURCE: Final[str] = _CUDA_TYPEDEFS + _CUDA_WAYPOINTS_CONSTANTS + _CUDA_WAYPOINTS_BODY


@dataclass(frozen=True)
class _PendingStage:
    source: str
    kernel_name: str
    grid: int | tuple[int, int, int]
    block: int | tuple[int, int, int]
    buffers: tuple[str, ...]
    shared_mem: int
    i32_args: tuple[int, ...]
    f32_args: tuple[float, ...]
    i64_args: tuple[int, ...]
    nvrtc_options: tuple[str, ...]


class CudaPipelineBuilder:
    """Ergonomic builder for chaining NVRTC kernels in one ``mapgen_cuda_nvrtc_pipeline`` FFI node.

    Buffers are registered by string name as inputs or outputs (with optional in-place
    ``alias_of=<input_name>`` so XLA aliases the input and output device buffers with
    zero copy). Stages reference buffers by name, so stage ``s+1`` can consume outputs
    written by stage ``s`` directly on the same ``CUstream``.
    """

    def __init__(self) -> None:
        self._input_names: list[str] = []
        self._input_arrays: list[jax.Array] = []
        self._output_names: list[str] = []
        self._output_specs: list[jax.ShapeDtypeStruct] = []
        self._aliases: dict[int, int] = {}
        self._stages: list[_PendingStage] = []

    def add_input(self, name: str, arr: jax.Array) -> CudaPipelineBuilder:
        if name in self._input_names or name in self._output_names:
            raise ValueError(f"Duplicate pipeline buffer name: {name!r}")
        self._input_names.append(name)
        self._input_arrays.append(arr)
        return self

    def add_output(
        self,
        name: str,
        spec: jax.ShapeDtypeStruct,
        *,
        alias_of: str | None = None,
    ) -> CudaPipelineBuilder:
        if name in self._input_names or name in self._output_names:
            raise ValueError(f"Duplicate pipeline buffer name: {name!r}")
        out_idx = len(self._output_names)
        if alias_of is not None:
            if alias_of not in self._input_names:
                raise ValueError(f"alias_of={alias_of!r} is not a registered input buffer")
            in_idx = self._input_names.index(alias_of)
            if in_idx in self._aliases:
                raise ValueError(f"Input buffer {alias_of!r} is already aliased")
            self._aliases[in_idx] = out_idx
        self._output_names.append(name)
        self._output_specs.append(spec)
        return self

    def add_stage(
        self,
        source: str,
        kernel_name: str,
        *,
        grid: int | tuple[int, int, int],
        block: int | tuple[int, int, int],
        buffers: Sequence[str],
        shared_mem: int = 0,
        i32_args: Sequence[int] = (),
        f32_args: Sequence[float] = (),
        i64_args: Sequence[int] = (),
        nvrtc_options: Sequence[str] = (),
    ) -> CudaPipelineBuilder:
        self._stages.append(
            _PendingStage(
                source=source,
                kernel_name=kernel_name,
                grid=grid,
                block=block,
                buffers=tuple(buffers),
                shared_mem=int(shared_mem),
                i32_args=tuple(int(x) for x in i32_args),
                f32_args=tuple(float(x) for x in f32_args),
                i64_args=tuple(int(x) for x in i64_args),
                nvrtc_options=tuple(nvrtc_options),
            )
        )
        return self

    def resolve_buffer_indices(
        self,
    ) -> tuple[list[CudaPipelineStage], tuple[jax.ShapeDtypeStruct, ...], dict[int, int]]:
        """Resolve named buffers into concrete :class:`CudaPipelineStage` descriptors."""
        num_inputs = len(self._input_names)
        name_to_idx: dict[str, int] = {n: i for i, n in enumerate(self._input_names)}
        for j, n in enumerate(self._output_names):
            name_to_idx[n] = num_inputs + j

        stages: list[CudaPipelineStage] = []
        for st in self._stages:
            indices: list[int] = []
            for bname in st.buffers:
                if bname not in name_to_idx:
                    raise KeyError(f"Unknown pipeline buffer {bname!r} in stage {st.kernel_name!r}")
                indices.append(name_to_idx[bname])
            stages.append(
                CudaPipelineStage(
                    source=st.source,
                    kernel_name=st.kernel_name,
                    grid=st.grid,
                    block=st.block,
                    buf_indices=tuple(indices),
                    shared_mem=st.shared_mem,
                    i32_args=st.i32_args,
                    f32_args=st.f32_args,
                    i64_args=st.i64_args,
                    nvrtc_options=st.nvrtc_options,
                )
            )
        return stages, tuple(self._output_specs), dict(self._aliases)

    def build_launcher(self, *, vmap_method: str | None = "sequential") -> Callable[..., Any]:
        """Compile all stages and return a callable taking the registered input arrays."""
        stages, out_specs, aliases = self.resolve_buffer_indices()
        return make_cuda_ffi_pipeline(
            stages,
            out_specs,
            vmap_method=vmap_method,
            input_output_aliases=aliases or None,
        )

    def run(self, *, vmap_method: str | None = "sequential") -> dict[str, jax.Array]:
        """Compile and invoke the pipeline on the registered input arrays, returning outputs by name."""
        launcher = self.build_launcher(vmap_method=vmap_method)
        outs = launcher(*self._input_arrays)
        if len(self._output_names) == 1:
            return {self._output_names[0]: outs[0] if isinstance(outs, tuple) else outs}
        return dict(zip(self._output_names, outs, strict=True))


def _broadcast_flag_u8(
    raw: jax.Array | None,
    count: jax.Array,
    batch_size: int,
    cap: int,
) -> jax.Array:
    if raw is not None:
        arr = raw.astype(jnp.bool_)
        if arr.ndim == 1:
            return jnp.broadcast_to(arr[None, :], (batch_size, cap)).astype(jnp.uint8)
        return arr.astype(jnp.uint8)
    mask = jnp.asarray(valid_mask(count.astype(jnp.int32), cap), dtype=jnp.bool_)
    if mask.ndim == 1:
        return jnp.broadcast_to(mask[None, :], (batch_size, cap)).astype(jnp.uint8)
    return mask.astype(jnp.uint8)


def _prepare_door_buffers(
    world: WorldDynamicState,
    tables: SimStaticTables,
    batch_size: int,
    stage_advanced: jax.Array | None,
) -> tuple[int, bool, jax.Array, jax.Array, jax.Array, jax.Array, jax.ShapeDtypeStruct]:
    dummy_f32 = jnp.zeros((1,), dtype=jnp.float32)
    dummy_u8 = jnp.zeros((1,), dtype=jnp.uint8)
    if tables.door_bounds is None:
        return (
            0,
            False,
            dummy_f32,
            dummy_u8,
            dummy_u8,
            jnp.zeros((max(batch_size, 1),), dtype=jnp.uint8),
            jax.ShapeDtypeStruct((1,), jnp.uint8),
        )
    num_doors = int(tables.door_bounds.shape[-2])
    doors_batched = tables.door_bounds.ndim == 3
    if int(world.door_open.shape[1]) != num_doors:
        raise ValueError(f"door_open width {world.door_open.shape[1]} does not match door_bounds width {num_doors}")
    door_bounds_flat = tables.door_bounds.astype(jnp.float32).reshape(-1)
    door_valid_u8 = _broadcast_flag_u8(tables.door_valid, tables.num_doors, batch_size, num_doors)
    if tables.door_player_openable is not None:
        openable = tables.door_player_openable.astype(jnp.bool_)
        if openable.ndim == 1:
            openable = jnp.broadcast_to(openable[None, :], (batch_size, num_doors))
        door_can_open_u8 = ((door_valid_u8 != jnp.uint8(0)) & openable).astype(jnp.uint8)
    else:
        door_can_open_u8 = door_valid_u8
    door_open_in_u8 = world.door_open.astype(jnp.uint8).reshape(batch_size * num_doors)
    door_can_open_flat = door_can_open_u8.reshape(batch_size * num_doors)
    stage_adv_u8 = (
        jnp.zeros((batch_size,), dtype=jnp.uint8)
        if stage_advanced is None
        else jnp.asarray(stage_advanced, dtype=jnp.bool_).astype(jnp.uint8).reshape(batch_size)
    )
    return (
        num_doors,
        doors_batched,
        door_bounds_flat,
        door_can_open_flat,
        door_open_in_u8,
        stage_adv_u8,
        jax.ShapeDtypeStruct((batch_size * num_doors,), jnp.uint8),
    )


def _prepare_breakable_buffers(
    world: WorldDynamicState,
    tables: SimStaticTables,
    batch_size: int,
    bullet_breakable_damage: jax.Array | None,
    blast_breakable_damage: jax.Array | None,
) -> tuple[int, jax.Array, jax.Array, bool, jax.Array, bool, jax.Array, jax.ShapeDtypeStruct]:
    dummy_f32 = jnp.zeros((1,), dtype=jnp.float32)
    dummy_u8 = jnp.zeros((1,), dtype=jnp.uint8)
    if tables.breakable_bounds is None:
        return (
            0,
            dummy_u8,
            dummy_f32,
            False,
            dummy_f32,
            False,
            dummy_f32,
            jax.ShapeDtypeStruct((1,), jnp.float32),
        )
    num_breakables = int(tables.breakable_bounds.shape[-2])
    if int(world.breakable_hp.shape[1]) != num_breakables:
        msg = f"breakable_hp width {world.breakable_hp.shape[1]} != breakable_bounds width {num_breakables}"
        raise ValueError(msg)
    brk_valid_flat = _broadcast_flag_u8(
        tables.breakable_valid, tables.num_breakables, batch_size, num_breakables
    ).reshape(batch_size * num_breakables)
    brk_hp_in_flat = world.breakable_hp.astype(jnp.float32).reshape(batch_size * num_breakables)
    has_bullet = bullet_breakable_damage is not None
    bullet_flat = (
        bullet_breakable_damage.astype(jnp.float32).reshape(batch_size * num_breakables)
        if bullet_breakable_damage is not None
        else dummy_f32
    )
    has_blast = blast_breakable_damage is not None
    blast_flat = (
        blast_breakable_damage.astype(jnp.float32).reshape(batch_size * num_breakables)
        if blast_breakable_damage is not None
        else dummy_f32
    )
    return (
        num_breakables,
        brk_valid_flat,
        brk_hp_in_flat,
        has_bullet,
        bullet_flat,
        has_blast,
        blast_flat,
        jax.ShapeDtypeStruct((batch_size * num_breakables,), jnp.float32),
    )


def cuda_doors_breakables_step(
    agents: AgentState,
    world: WorldDynamicState,
    tables: SimStaticTables,
    *,
    stage_advanced: jax.Array | None = None,
    bullet_breakable_damage: jax.Array | None = None,
    blast_breakable_damage: jax.Array | None = None,
    door_interact_range: float = DOOR_INTERACT_RANGE,
) -> WorldDynamicState:
    """Run ``step_doors_and_breakables`` in a single fused CUDA C++ FFI kernel."""
    if tables.door_bounds is None and tables.breakable_bounds is None:
        return world

    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    total_agents = batch_size * num_agents
    (
        num_doors,
        doors_batched,
        door_bounds_flat,
        door_can_open_flat,
        door_open_in_u8,
        stage_adv_u8,
        door_out_spec,
    ) = _prepare_door_buffers(world, tables, batch_size, stage_advanced)
    (
        num_breakables,
        brk_valid_flat,
        brk_hp_in_flat,
        has_bullet,
        bullet_flat,
        has_blast,
        blast_flat,
        brk_out_spec,
    ) = _prepare_breakable_buffers(world, tables, batch_size, bullet_breakable_damage, blast_breakable_damage)

    agent_pos_flat = (
        agents.pos.astype(jnp.float32).reshape(total_agents, 3) if total_agents > 0 else jnp.zeros((1, 3), jnp.float32)
    )
    agent_live_flat = (
        (agents.active_mask & agents.alive).astype(jnp.uint8).reshape(total_agents)
        if total_agents > 0
        else jnp.zeros((1,), dtype=jnp.uint8)
    )

    block_threads = min(_MAX_BLOCK_THREADS, max(1, num_doors, num_breakables))
    launcher = make_cuda_ffi_call(
        CUDA_DOORS_BREAKABLES_SOURCE,
        CUDA_DOORS_BREAKABLES_KERNEL_NAME,
        (door_out_spec, brk_out_spec),
        grid=batch_size,
        block=block_threads,
        i32_args=(
            batch_size,
            num_agents,
            num_doors,
            1 if doors_batched else 0,
            num_breakables,
            1 if has_bullet else 0,
            1 if has_blast else 0,
        ),
        f32_args=(float(door_interact_range * door_interact_range),),
    )
    out_door_u8, out_brk_hp = launcher(
        agent_pos_flat,
        agent_live_flat,
        door_bounds_flat,
        door_can_open_flat,
        door_open_in_u8,
        stage_adv_u8,
        brk_hp_in_flat,
        brk_valid_flat,
        bullet_flat,
        blast_flat,
    )
    next_door_open = (out_door_u8 != jnp.uint8(0)).reshape(batch_size, num_doors) if num_doors > 0 else world.door_open
    next_brk_hp = out_brk_hp.reshape(batch_size, num_breakables) if num_breakables > 0 else world.breakable_hp
    return world._replace(door_open=next_door_open, breakable_hp=next_brk_hp)


def _prepare_max_ticks_arg(max_ticks: int | jax.Array, batch_size: int) -> tuple[int, int, jax.Array]:
    """Resolve static ``int`` or dynamic ``jax.Array`` ``max_ticks`` into ``(scalar_i32, mode, buf)``."""
    if isinstance(max_ticks, int):
        return int(max_ticks), 0, jnp.zeros((1,), dtype=jnp.int32)
    arr = jnp.asarray(max_ticks, dtype=jnp.int32)
    if arr.ndim == 0 or arr.size == 1:
        return 0, 1, arr.reshape(1)
    return 0, 2, jnp.broadcast_to(arr, (batch_size,)).reshape(batch_size)


def cuda_outcome_reward_step(
    *,
    prev_tick: jax.Array,
    prev_outcome: jax.Array,
    next_outcome: jax.Array,
    prev_episode_return: jax.Array,
    active_mask: jax.Array,
    team: jax.Array,
    max_ticks: int | jax.Array,
    attacking_team: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``(reward, next_episode_return, next_tick, terminated, truncated)`` in one CUDA FFI kernel."""
    batch_size, num_agents = int(active_mask.shape[0]), int(active_mask.shape[1])
    total_agents = batch_size * num_agents
    mt_i32, mt_mode, mt_buf = _prepare_max_ticks_arg(max_ticks, batch_size)
    block = 64
    grid = (batch_size + block - 1) // block
    launcher = make_cuda_ffi_call(
        CUDA_OUTCOME_REWARD_SOURCE,
        CUDA_OUTCOME_REWARD_KERNEL_NAME,
        (
            jax.ShapeDtypeStruct((total_agents,), jnp.float32),
            jax.ShapeDtypeStruct((total_agents,), jnp.float32),
            jax.ShapeDtypeStruct((batch_size,), jnp.int32),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
        ),
        grid=grid,
        block=block,
        i32_args=(batch_size, num_agents, mt_i32, int(attacking_team), mt_mode),
    )
    rew, ep_ret, tick, term_u8, trunc_u8 = launcher(
        prev_tick.astype(jnp.int32).reshape(batch_size),
        prev_outcome.astype(jnp.int8).reshape(batch_size),
        next_outcome.astype(jnp.int8).reshape(batch_size),
        prev_episode_return.astype(jnp.float32).reshape(total_agents),
        active_mask.astype(jnp.uint8).reshape(total_agents),
        team.astype(jnp.int8).reshape(total_agents),
        mt_buf,
    )
    return (
        rew.reshape(batch_size, num_agents),
        ep_ret.reshape(batch_size, num_agents),
        tick.reshape(batch_size),
        (term_u8 != jnp.uint8(0)).reshape(batch_size),
        (trunc_u8 != jnp.uint8(0)).reshape(batch_size),
    )


def _prepare_obj_zone_buffers(
    tables: SimStaticTables,
    rules: Any,
) -> tuple[int, int, int, jax.Array, jax.Array]:
    zones = tables.objective_zones
    if zones is None:
        num_stages = int(rules.num_stages)
        mode, cols = 0, 0
        z_flat = jnp.zeros((1,), dtype=jnp.float32)
    else:
        mode = 2 if zones.ndim == 3 else 1
        num_stages = int(zones.shape[1] if zones.ndim == 3 else zones.shape[0])
        cols = int(zones.shape[-1])
        z_flat = zones.astype(jnp.float32).reshape(-1)
    flags = (
        list(rules.stage_is_cache[:num_stages]) + [False] * max(0, num_stages - len(rules.stage_is_cache))
        if rules.stage_is_cache
        else [False] * num_stages
    )
    return num_stages, mode, cols, z_flat, jnp.asarray(flags, dtype=jnp.uint8)


def _prepare_obj_mask_and_resupply_buffers(
    tables: SimStaticTables,
) -> tuple[int, int, int, jax.Array, int, int, jax.Array]:
    mask = tables.objective_area_mask
    if mask is None or int(mask.shape[-2]) == 0 or int(mask.shape[-1]) == 0:
        am_mode, am_stages, am_cap = 0, 0, 0
        am_flat = jnp.zeros((1,), dtype=jnp.uint8)
    else:
        am_mode = 2 if mask.ndim == 3 else 1
        am_stages = int(mask.shape[1] if mask.ndim == 3 else mask.shape[0])
        am_cap = int(mask.shape[-1])
        am_flat = mask.astype(jnp.uint8).reshape(-1)

    rz = tables.resupply_zones
    if rz is None:
        rz_mode, rz_cols = 0, 0
        rz_flat = jnp.zeros((1,), dtype=jnp.float32)
    else:
        rz_mode = 2 if rz.ndim == 3 else 1
        rz_cols = int(rz.shape[-1])
        rz_flat = rz.astype(jnp.float32).reshape(-1)
    return am_mode, am_stages, am_cap, am_flat, rz_mode, rz_cols, rz_flat


def cuda_objectives_core_step(  # noqa: PLR0917
    agents: AgentState,
    objectives: ObjectiveState,
    cache_damage: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    rules: Any,
    *,
    clip_cap: jax.Array,
    is_single_round: jax.Array,
) -> tuple[
    ObjectiveState,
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
    int,
]:
    """Run the per-tick objective transitions + resupply timer/trigger check in one CUDA FFI kernel.

    Returns ``(new_objectives, stage_captured, advance_stage, heal_event, round_over,
    need_cap_lane, life_age, resupply_cd, left_resupply_zone, do_resupply, can_heal, num_stages)``.
    """
    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    total_agents = batch_size * num_agents
    max_mags = int(agents.weapon.spare_mags.shape[-1])
    num_stages, oz_mode, oz_cols, oz_flat, cache_flags_u8 = _prepare_obj_zone_buffers(tables, rules)
    am_mode, am_stages, am_cap, am_flat, rz_mode, rz_cols, rz_flat = _prepare_obj_mask_and_resupply_buffers(tables)

    block = 64
    grid = (batch_size + block - 1) // block
    out_specs = (
        jax.ShapeDtypeStruct((batch_size,), jnp.int16),  # 0: stage
        jax.ShapeDtypeStruct((batch_size,), jnp.float32),  # 1: progress
        jax.ShapeDtypeStruct((batch_size,), jnp.float32),  # 2: cache_hp
        jax.ShapeDtypeStruct((batch_size,), jnp.uint8),  # 3: counterattack
        jax.ShapeDtypeStruct((batch_size,), jnp.int32),  # 4: counter_ticks
        jax.ShapeDtypeStruct((batch_size,), jnp.int8),  # 5: outcome
        jax.ShapeDtypeStruct((batch_size,), jnp.uint8),  # 6: stage_captured
        jax.ShapeDtypeStruct((batch_size,), jnp.uint8),  # 7: advance_stage
        jax.ShapeDtypeStruct((batch_size,), jnp.uint8),  # 8: heal_event
        jax.ShapeDtypeStruct((batch_size,), jnp.uint8),  # 9: round_over
        jax.ShapeDtypeStruct((batch_size,), jnp.uint8),  # 10: need_cap_lane
        jax.ShapeDtypeStruct((total_agents,), jnp.float32),  # 11: life_age
        jax.ShapeDtypeStruct((total_agents,), jnp.float32),  # 12: resupply_cd
        jax.ShapeDtypeStruct((total_agents,), jnp.uint8),  # 13: left_zone
        jax.ShapeDtypeStruct((total_agents,), jnp.uint8),  # 14: do_resupply
        jax.ShapeDtypeStruct((total_agents,), jnp.uint8),  # 15: can_heal
    )
    launcher = make_cuda_ffi_call(
        CUDA_OBJECTIVES_CORE_SOURCE,
        CUDA_OBJECTIVES_CORE_KERNEL_NAME,
        out_specs,
        grid=grid,
        block=block,
        i32_args=(
            batch_size,
            num_agents,
            num_stages,
            oz_mode,
            oz_cols,
            am_mode,
            am_stages,
            am_cap,
            rz_mode,
            rz_cols,
            int(rules.attacking_team),
            int(rules.speedup_max),
            1 if rules.counterattack_disable else 0,
            int(rules.counterattack_duration_ticks),
            int(rules.round_time_ticks),
            1 if rules.capture_respawns else 0,
            1 if rules.resupply_heal else 0,
            int(rules.resupply_reserve),
            int(rules.resupply_frag_stock),
            max_mags,
        ),
        f32_args=(
            float(config.dt),
            float(rules.capture_time),
            float(rules.speedup_rate),
            float(rules.defender_clear_speedup),
            float(rules.empty_decay_rate),
            float(rules.initial_cache_health),
            float(rules.default_zone_radius),
            float(rules.resupply_health_min_age),
        ),
    )
    outs = launcher(
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.alive.astype(jnp.uint8).reshape(total_agents),
        agents.active_mask.astype(jnp.uint8).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        agents.area_idx.astype(jnp.int32).reshape(total_agents),
        agents.health.astype(jnp.float32).reshape(total_agents),
        agents.weapon.ammo_in_clip.astype(jnp.int16).reshape(total_agents),
        agents.weapon.ammo_reserve.astype(jnp.int16).reshape(total_agents),
        agents.frag_stock.astype(jnp.int16).reshape(total_agents),
        agents.life_age.astype(jnp.float32).reshape(total_agents),
        agents.resupply_cooldown.astype(jnp.float32).reshape(total_agents),
        agents.left_resupply_zone.astype(jnp.uint8).reshape(total_agents),
        clip_cap.astype(jnp.int16).reshape(total_agents),
        is_single_round.astype(jnp.uint8).reshape(total_agents),
        objectives.stage.astype(jnp.int16).reshape(batch_size),
        objectives.capture_progress.astype(jnp.float32).reshape(batch_size),
        objectives.cache_health.astype(jnp.float32).reshape(batch_size),
        objectives.counterattack.astype(jnp.uint8).reshape(batch_size),
        objectives.counter_ticks.astype(jnp.int32).reshape(batch_size),
        objectives.outcome.astype(jnp.int8).reshape(batch_size),
        cache_damage.astype(jnp.float32).reshape(batch_size),
        oz_flat,
        cache_flags_u8,
        am_flat,
        rz_flat,
    )
    ba = (batch_size, num_agents)
    new_objectives = objectives._replace(
        stage=outs[0],
        capture_progress=outs[1],
        cache_health=outs[2],
        counterattack=(outs[3] != jnp.uint8(0)),
        counter_ticks=outs[4],
        outcome=outs[5],
    )
    return (
        new_objectives,
        outs[6] != jnp.uint8(0),
        outs[7] != jnp.uint8(0),
        outs[8] != jnp.uint8(0),
        outs[9] != jnp.uint8(0),
        outs[10] != jnp.uint8(0),
        outs[11].reshape(ba),
        outs[12].reshape(ba),
        (outs[13] != jnp.uint8(0)).reshape(ba),
        (outs[14] != jnp.uint8(0)).reshape(ba),
        (outs[15] != jnp.uint8(0)).reshape(ba),
        num_stages,
    )


def cuda_waypoints_step(
    agents: AgentState,
    tables: SimStaticTables,
    stage: jax.Array,
    *,
    reset_mask: jax.Array | None = None,
    prev_pos: jax.Array | None = None,
    moving_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Advance per-agent held nav waypoints and stuck-recovery state in one CUDA FFI kernel."""
    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    total_agents = batch_size * num_agents
    zones = tables.objective_zones
    assert zones is not None
    num_stages = int(zones.shape[1] if zones.ndim == 3 else zones.shape[0])
    zones_batched = 1 if zones.ndim == 3 else 0
    zones_cols = int(zones.shape[-1])
    centers = tables.area_centers
    area_cap = int(centers.shape[-2])
    centers_batched = 1 if centers.ndim == 3 else 0
    num_areas_arr = jnp.asarray(tables.num_areas, dtype=jnp.int32).reshape(-1)
    num_areas_batched = 1 if num_areas_arr.size >= batch_size and jnp.asarray(tables.num_areas).ndim >= 1 else 0
    walk_cap = int(tables.walk_next.shape[-1])
    walk_batched = 1 if tables.walk_next.ndim == 3 else 0

    if tables.objective_area_idx is not None and int(tables.objective_area_idx.shape[-1]) > 0:
        obj_area_mode = 2 if tables.objective_area_idx.ndim == 2 else 1
        obj_area_stages = int(tables.objective_area_idx.shape[-1])
        obj_area_flat = tables.objective_area_idx.astype(jnp.int32).reshape(-1)
    else:
        obj_area_mode, obj_area_stages = 0, 0
        obj_area_flat = jnp.zeros((1,), dtype=jnp.int32)

    am_mode, am_stages, am_cap, am_flat, _, _, _ = _prepare_obj_mask_and_resupply_buffers(tables)
    dummy_u8 = jnp.zeros((1,), dtype=jnp.uint8)
    dummy_f32 = jnp.zeros((1,), dtype=jnp.float32)

    block = 64
    grid = (batch_size + block - 1) // block
    launcher = make_cuda_ffi_call(
        CUDA_WAYPOINTS_STEP_SOURCE,
        CUDA_WAYPOINTS_STEP_KERNEL_NAME,
        (
            jax.ShapeDtypeStruct((total_agents,), jnp.int32),
            jax.ShapeDtypeStruct((total_agents, 3), jnp.float32),
            jax.ShapeDtypeStruct((total_agents,), jnp.int32),
        ),
        grid=grid,
        block=block,
        i32_args=(
            batch_size,
            num_agents,
            num_stages,
            zones_batched,
            zones_cols,
            area_cap,
            centers_batched,
            num_areas_batched,
            walk_cap,
            walk_batched,
            obj_area_mode,
            obj_area_stages,
            am_mode,
            am_stages,
            am_cap,
            1 if prev_pos is not None else 0,
            1 if reset_mask is not None else 0,
            1 if moving_mask is not None else 0,
        ),
    )
    wp_idx, wp_anchor, wp_stuck = launcher(
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        prev_pos.astype(jnp.float32).reshape(total_agents, 3) if prev_pos is not None else dummy_f32,
        agents.alive.astype(jnp.uint8).reshape(total_agents),
        agents.active_mask.astype(jnp.uint8).reshape(total_agents),
        agents.area_idx.astype(jnp.int32).reshape(total_agents),
        agents.waypoint_area_idx.astype(jnp.int32).reshape(total_agents),
        agents.waypoint_anchor_pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.waypoint_stuck_ticks.astype(jnp.int32).reshape(total_agents),
        reset_mask.astype(jnp.uint8).reshape(total_agents) if reset_mask is not None else dummy_u8,
        moving_mask.astype(jnp.uint8).reshape(total_agents) if moving_mask is not None else dummy_u8,
        stage.astype(jnp.int32).reshape(batch_size),
        zones.astype(jnp.float32).reshape(-1),
        centers.astype(jnp.float32).reshape(-1),
        num_areas_arr,
        tables.walk_next.astype(jnp.int32).reshape(-1),
        obj_area_flat,
        am_flat,
    )
    ba = (batch_size, num_agents)
    return wp_idx.reshape(ba), wp_anchor.reshape(*ba, 3), wp_stuck.reshape(ba)


def cuda_post_step_pipeline(  # noqa: PLR0915
    prev_agents: AgentState,
    work_agents: AgentState,
    world: WorldDynamicState,
    tables: SimStaticTables,
    *,
    prev_tick: jax.Array,
    prev_outcome: jax.Array,
    next_outcome: jax.Array,
    prev_stage: jax.Array,
    next_stage: jax.Array,
    prev_episode_return: jax.Array,
    stage_captured: jax.Array,
    bullet_breakable_damage: jax.Array | None,
    blast_breakable_damage: jax.Array | None,
    move_xy: jax.Array | None,
    enable_doors: bool,
    max_ticks: int | jax.Array,
    attacking_team: int,
    door_interact_range: float = DOOR_INTERACT_RANGE,
) -> tuple[
    WorldDynamicState,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Chain ``doors_breakables -> waypoints -> outcome_reward`` in ONE ``mapgen_cuda_nvrtc_pipeline`` node.

    Uses ``input_output_aliases`` for zero-copy in-place mutation of ``waypoint_*``,
    ``episode_return``, ``tick``, and (when enabled) ``door_open`` / ``breakable_hp``.
    Returns ``(next_world, wp_area, wp_anchor, wp_stuck, reward, ep_return, final_tick,
    terminated, truncated)``.
    """
    batch_size, num_agents = int(work_agents.alive.shape[0]), int(work_agents.alive.shape[1])
    total_agents = batch_size * num_agents
    dummy_f32 = jnp.zeros((1,), dtype=jnp.float32)
    dummy_u8 = jnp.zeros((1,), dtype=jnp.uint8)
    dummy_i32 = jnp.zeros((1,), dtype=jnp.int32)

    run_doors = enable_doors and (tables.door_bounds is not None or tables.breakable_bounds is not None)
    if run_doors:
        (
            num_doors,
            doors_batched,
            door_bounds_flat,
            door_can_open_flat,
            door_open_in_u8,
            stage_adv_u8,
            door_out_spec,
        ) = _prepare_door_buffers(world, tables, batch_size, stage_captured)
        (
            num_breakables,
            brk_valid_flat,
            brk_hp_in_flat,
            has_bullet,
            bullet_flat,
            has_blast,
            blast_flat,
            brk_out_spec,
        ) = _prepare_breakable_buffers(world, tables, batch_size, bullet_breakable_damage, blast_breakable_damage)
    else:
        num_doors, doors_batched = 0, False
        door_bounds_flat, door_can_open_flat, door_open_in_u8 = dummy_f32, dummy_u8, dummy_u8
        stage_adv_u8 = dummy_u8
        door_out_spec = jax.ShapeDtypeStruct((1,), jnp.uint8)
        num_breakables, has_bullet, has_blast = 0, False, False
        brk_valid_flat, brk_hp_in_flat, bullet_flat, blast_flat = dummy_u8, dummy_f32, dummy_f32, dummy_f32
        brk_out_spec = jax.ShapeDtypeStruct((1,), jnp.float32)

    run_wp = (
        tables.objective_zones is not None
        and int(tables.objective_zones.shape[-2]) > 0
        and int(tables.area_centers.shape[-2]) > 0
        and int(tables.walk_next.shape[-1]) > 0
    )
    if run_wp:
        zones = tables.objective_zones
        assert zones is not None
        wp_num_stages = int(zones.shape[1] if zones.ndim == 3 else zones.shape[0])
        wp_zones_batched = 1 if zones.ndim == 3 else 0
        wp_zones_cols = int(zones.shape[-1])
        wp_zones_flat = zones.astype(jnp.float32).reshape(-1)
        centers = tables.area_centers
        wp_area_cap = int(centers.shape[-2])
        wp_centers_batched = 1 if centers.ndim == 3 else 0
        wp_centers_flat = centers.astype(jnp.float32).reshape(-1)
        wp_num_areas = jnp.asarray(tables.num_areas, dtype=jnp.int32).reshape(-1)
        wp_na_batched = 1 if wp_num_areas.size >= batch_size and jnp.asarray(tables.num_areas).ndim >= 1 else 0
        wp_walk_cap = int(tables.walk_next.shape[-1])
        wp_walk_batched = 1 if tables.walk_next.ndim == 3 else 0
        wp_walk_flat = tables.walk_next.astype(jnp.int32).reshape(-1)
        if tables.objective_area_idx is not None and int(tables.objective_area_idx.shape[-1]) > 0:
            wp_oa_mode = 2 if tables.objective_area_idx.ndim == 2 else 1
            wp_oa_stages = int(tables.objective_area_idx.shape[-1])
            wp_oa_flat = tables.objective_area_idx.astype(jnp.int32).reshape(-1)
        else:
            wp_oa_mode, wp_oa_stages, wp_oa_flat = 0, 0, dummy_i32
        wp_am_mode, wp_am_stages, wp_am_cap, wp_am_flat, _, _, _ = _prepare_obj_mask_and_resupply_buffers(tables)
        wp_reset_u8 = (
            ((next_stage != prev_stage)[:, None] | (~work_agents.alive) | (work_agents.alive & (~prev_agents.alive)))
            .astype(jnp.uint8)
            .reshape(total_agents)
        )
        has_moving = move_xy is not None
        wp_moving_u8 = (
            (
                (move_xy.astype(jnp.float32)[..., 0] ** 2 + move_xy.astype(jnp.float32)[..., 1] ** 2)
                > jnp.float32(0.0025)
            )
            .astype(jnp.uint8)
            .reshape(total_agents)
            if move_xy is not None
            else dummy_u8
        )
    else:
        wp_num_stages = wp_zones_batched = wp_zones_cols = 0
        wp_area_cap = wp_centers_batched = wp_na_batched = wp_walk_cap = wp_walk_batched = 0
        wp_oa_mode = wp_oa_stages = wp_am_mode = wp_am_stages = wp_am_cap = 0
        has_moving = False
        wp_zones_flat = wp_centers_flat = dummy_f32
        wp_num_areas = wp_walk_flat = wp_oa_flat = dummy_i32
        wp_am_flat = wp_reset_u8 = wp_moving_u8 = dummy_u8

    b = CudaPipelineBuilder()
    b.add_input("pos", work_agents.pos.astype(jnp.float32).reshape(total_agents, 3))
    b.add_input("prev_pos", prev_agents.pos.astype(jnp.float32).reshape(total_agents, 3))
    b.add_input("alive", work_agents.alive.astype(jnp.uint8).reshape(total_agents))
    b.add_input("active", work_agents.active_mask.astype(jnp.uint8).reshape(total_agents))
    b.add_input("live", (work_agents.active_mask & work_agents.alive).astype(jnp.uint8).reshape(total_agents))
    b.add_input("team", work_agents.team.astype(jnp.int8).reshape(total_agents))
    b.add_input("area_idx", work_agents.area_idx.astype(jnp.int32).reshape(total_agents))
    b.add_input("door_bounds", door_bounds_flat)
    b.add_input("door_can_open", door_can_open_flat)
    b.add_input("door_open_in", door_open_in_u8)
    b.add_input("stage_adv", stage_adv_u8)
    b.add_input("brk_hp_in", brk_hp_in_flat)
    b.add_input("brk_valid", brk_valid_flat)
    b.add_input("bullet_brk", bullet_flat)
    b.add_input("blast_brk", blast_flat)
    b.add_input("wp_area_in", work_agents.waypoint_area_idx.astype(jnp.int32).reshape(total_agents))
    b.add_input("wp_anchor_in", work_agents.waypoint_anchor_pos.astype(jnp.float32).reshape(total_agents, 3))
    b.add_input("wp_stuck_in", work_agents.waypoint_stuck_ticks.astype(jnp.int32).reshape(total_agents))
    b.add_input("wp_reset", wp_reset_u8)
    b.add_input("wp_moving", wp_moving_u8)
    b.add_input("next_stage", next_stage.astype(jnp.int32).reshape(batch_size))
    b.add_input("wp_zones", wp_zones_flat)
    b.add_input("wp_centers", wp_centers_flat)
    b.add_input("wp_num_areas", wp_num_areas)
    b.add_input("wp_walk", wp_walk_flat)
    b.add_input("wp_oa", wp_oa_flat)
    b.add_input("wp_am", wp_am_flat)
    b.add_input("prev_tick", prev_tick.astype(jnp.int32).reshape(batch_size))
    b.add_input("prev_outcome", prev_outcome.astype(jnp.int8).reshape(batch_size))
    b.add_input("next_outcome", next_outcome.astype(jnp.int8).reshape(batch_size))
    b.add_input("prev_ep_ret", prev_episode_return.astype(jnp.float32).reshape(total_agents))
    mt_i32, mt_mode, mt_buf = _prepare_max_ticks_arg(max_ticks, batch_size)
    b.add_input("max_ticks_buf", mt_buf)

    # Avoid explicit FFI input/output aliases so CSE'd constant inputs never trigger
    # ``DynamicSliceFusionRewriterV2`` shared-operand aliasing skips on XLA:GPU.
    b.add_output("door_open_out", door_out_spec)
    b.add_output("brk_hp_out", brk_out_spec)
    b.add_output("wp_area_out", jax.ShapeDtypeStruct((total_agents,), jnp.int32))
    b.add_output("wp_anchor_out", jax.ShapeDtypeStruct((total_agents, 3), jnp.float32))
    b.add_output("wp_stuck_out", jax.ShapeDtypeStruct((total_agents,), jnp.int32))
    b.add_output("out_reward", jax.ShapeDtypeStruct((total_agents,), jnp.float32))
    b.add_output("out_ep_ret", jax.ShapeDtypeStruct((total_agents,), jnp.float32))
    b.add_output("out_tick", jax.ShapeDtypeStruct((batch_size,), jnp.int32))
    b.add_output("out_terminated", jax.ShapeDtypeStruct((batch_size,), jnp.uint8))
    b.add_output("out_truncated", jax.ShapeDtypeStruct((batch_size,), jnp.uint8))

    if run_doors:
        b.add_stage(
            CUDA_DOORS_BREAKABLES_SOURCE,
            CUDA_DOORS_BREAKABLES_KERNEL_NAME,
            grid=batch_size,
            block=min(_MAX_BLOCK_THREADS, max(1, num_doors, num_breakables)),
            buffers=(
                "pos",
                "live",
                "door_bounds",
                "door_can_open",
                "door_open_in",
                "stage_adv",
                "brk_hp_in",
                "brk_valid",
                "bullet_brk",
                "blast_brk",
                "door_open_out",
                "brk_hp_out",
            ),
            i32_args=(
                batch_size,
                num_agents,
                num_doors,
                1 if doors_batched else 0,
                num_breakables,
                1 if has_bullet else 0,
                1 if has_blast else 0,
            ),
            f32_args=(float(door_interact_range * door_interact_range),),
        )

    lane_grid = (batch_size + 63) // 64
    if run_wp:
        b.add_stage(
            CUDA_WAYPOINTS_STEP_SOURCE,
            CUDA_WAYPOINTS_STEP_KERNEL_NAME,
            grid=lane_grid,
            block=64,
            buffers=(
                "pos",
                "prev_pos",
                "alive",
                "active",
                "area_idx",
                "wp_area_in",
                "wp_anchor_in",
                "wp_stuck_in",
                "wp_reset",
                "wp_moving",
                "next_stage",
                "wp_zones",
                "wp_centers",
                "wp_num_areas",
                "wp_walk",
                "wp_oa",
                "wp_am",
                "wp_area_out",
                "wp_anchor_out",
                "wp_stuck_out",
            ),
            i32_args=(
                batch_size,
                num_agents,
                wp_num_stages,
                wp_zones_batched,
                wp_zones_cols,
                wp_area_cap,
                wp_centers_batched,
                wp_na_batched,
                wp_walk_cap,
                wp_walk_batched,
                wp_oa_mode,
                wp_oa_stages,
                wp_am_mode,
                wp_am_stages,
                wp_am_cap,
                1,
                1,
                1 if has_moving else 0,
            ),
        )

    b.add_stage(
        CUDA_OUTCOME_REWARD_SOURCE,
        CUDA_OUTCOME_REWARD_KERNEL_NAME,
        grid=lane_grid,
        block=64,
        buffers=(
            "prev_tick",
            "prev_outcome",
            "next_outcome",
            "prev_ep_ret",
            "active",
            "team",
            "max_ticks_buf",
            "out_reward",
            "out_ep_ret",
            "out_tick",
            "out_terminated",
            "out_truncated",
        ),
        i32_args=(batch_size, num_agents, mt_i32, int(attacking_team), mt_mode),
    )

    outs = b.run()
    ba = (batch_size, num_agents)
    next_door_open = (
        (outs["door_open_out"] != jnp.uint8(0)).reshape(batch_size, num_doors) if num_doors > 0 else world.door_open
    )
    next_brk_hp = outs["brk_hp_out"].reshape(batch_size, num_breakables) if num_breakables > 0 else world.breakable_hp
    next_world = world._replace(door_open=next_door_open, breakable_hp=next_brk_hp) if run_doors else world
    if run_wp:
        wp_area = outs["wp_area_out"].reshape(ba)
        wp_anchor = outs["wp_anchor_out"].reshape(*ba, 3)
        wp_stuck = outs["wp_stuck_out"].reshape(ba)
    else:
        wp_area = jnp.full(ba, NO_INDEX, dtype=jnp.int32)
        wp_anchor = jnp.copy(work_agents.pos.astype(jnp.float32))
        wp_stuck = jnp.zeros(ba, dtype=jnp.int32)
    return (
        next_world,
        wp_area,
        wp_anchor,
        wp_stuck,
        outs["out_reward"].reshape(ba),
        outs["out_ep_ret"].reshape(ba),
        outs["out_tick"].reshape(batch_size),
        (outs["out_terminated"] != jnp.uint8(0)).reshape(batch_size),
        (outs["out_truncated"] != jnp.uint8(0)).reshape(batch_size),
    )


__all__ = [
    "CUDA_DOORS_BREAKABLES_KERNEL_NAME",
    "CUDA_DOORS_BREAKABLES_SOURCE",
    "CUDA_OBJECTIVES_CORE_KERNEL_NAME",
    "CUDA_OBJECTIVES_CORE_SOURCE",
    "CUDA_OUTCOME_REWARD_KERNEL_NAME",
    "CUDA_OUTCOME_REWARD_SOURCE",
    "CUDA_WAYPOINTS_STEP_KERNEL_NAME",
    "CUDA_WAYPOINTS_STEP_SOURCE",
    "CudaPipelineBuilder",
    "cuda_doors_breakables_step",
    "cuda_objectives_core_step",
    "cuda_outcome_reward_step",
    "cuda_post_step_pipeline",
    "cuda_waypoints_step",
]
