"""Fused native CUDA C++ (NVRTC + ``jax.ffi``) pairwise perception/LOS kernel.

Replaces four separate per-tick GPU stages inside :func:`mapgen.sim.core.sight.step_perception`
with a single SIMT CUDA kernel (1 thread per ``(b, i, j)`` pair, 256 threads/block):

1. Smoke-sphere and fire-cylinder obscuration (exact ``_smoke_blocks_pairs`` + ``_fire_blocks_pairs``).
2. Immediate 1-cycle early-out for pairs that are dead, self, area-vis-blocked, out-of-range,
   out-of-FOV, flash-blinded, or obscured (unless needed for flashlight illumination/glare).
3. Dynamic solid AABB slab checks for closed doors and intact opaque crates
   (exact ``_dynamic_solid_blocks_pairs``).
4. Static foliage sphere occlusion with scripted-viewer near-range bypass
   (exact ``_foliage_blocks_pairs`` — eliminates the 25-50-iteration XLA ``fori_loop``!).
5. Exact stackless DFS-threaded 3D BVH segment traversal with Moller-Trumbore triangle
   intersection (exact ``bvh_segments_blocked``, running full 8-warp SIMT per block
   instead of ``num_warps=1`` Triton).
"""

from __future__ import annotations

import math
from typing import Final

import jax
import jax.numpy as jnp

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim.core._cuda_ffi import (
    CudaPipelineStage,
    make_cuda_ffi_call,
    make_cuda_ffi_pipeline,
)
from mapgen.sim.core.doors import (
    active_breakable_blocks,
    active_door_blocks,
    resolve_breakable_tables,
    resolve_door_tables,
)
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    STANCE_CROUCH,
    STANCE_PRONE,
    WEAPON_SLOT_KNIFE,
    AgentState,
    GearToggleState,
    PerceptionState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
)
from mapgen.sim.firesight import FLAME_HEIGHT
from mapgen.sim.foliage import BOT_RANGE as FOLIAGE_SCRIPTED_RANGE
from mapgen.sim.jaxsuppression import DECAY_PER_SECOND
from mapgen.sim.sight import LOOK_TICKS
from mapgen.sim.weaponlights import (
    BODY_HALF_WIDTH,
    CONE_FADE,
    CONE_FULL,
    CONE_HALF_ANGLE,
    CONE_REACH,
    OTHERS_RADIUS,
    OTHERS_REACH,
    SHOWS_HALF_ANGLE,
)

CUDA_PERCEPTION_LOS_KERNEL_NAME: Final[str] = "cuda_perception_los_kernel"
CUDA_PERCEPTION_AGENT_PRE_KERNEL_NAME: Final[str] = "cuda_perception_agent_pre_kernel"
CUDA_PERCEPTION_PAIR_PRE_KERNEL_NAME: Final[str] = "cuda_perception_pair_pre_kernel"
CUDA_PERCEPTION_POST_KERNEL_NAME: Final[str] = "cuda_perception_post_kernel"
_BLOCK_SIZE: Final[int] = 256
_AGENT_BLOCK_SIZE: Final[int] = 64
_CROUCH_EYE_HEIGHT: Final[float] = 44.0
_PRONE_EYE_HEIGHT: Final[float] = 16.0
_NIGHT_DARK_RANGE_SCALE: Final[float] = 0.25
_NIGHT_LIGHT_SPOT_SCALE: Final[float] = 1.0
_GLARE_RANGE: Final[float] = 400.0
_GLARE_BEAM_POWER: Final[float] = 4.0
_GLARE_VIEW_CONE: Final[float] = 90.0
_GLARE_HIDE_CONE: Final[float] = 25.0
_GLARE_FLASHLIGHT_LIGHT: Final[float] = 0.5
_FLASHLIGHT_SHOWS_HALF_ANGLE: Final[float] = float(SHOWS_HALF_ANGLE[1])
_LASER_SHOWS_HALF_ANGLE: Final[float] = float(SHOWS_HALF_ANGLE[2])

_LF_HAS_SMOKE: Final[int] = 1
_LF_HAS_FIRE: Final[int] = 2
_LF_HAS_DOOR: Final[int] = 4
_LF_HAS_CRATE: Final[int] = 8

CUDA_PERCEPTION_LOS_SOURCE: Final[str] = r"""
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef int int32_t;
typedef unsigned int uint32_t;

static __device__ __forceinline__ float clamp01f(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

static __device__ __forceinline__ bool aabb_segment_hit(
    float ox, float oy, float oz,
    float idx, float idy, float idz,
    bool hx, bool hy, bool hz,
    const float* __restrict__ b
) {
    float t_enter = 0.0f;
    float t_exit = 1.0f;

    float lox = b[0], loy = b[1], loz = b[2];
    float hix = b[3], hiy = b[4], hiz = b[5];

    if (hx) {
        float t0 = (lox - ox) * idx;
        float t1 = (hix - ox) * idx;
        t_enter = fmaxf(t_enter, fminf(t0, t1));
        t_exit = fminf(t_exit, fmaxf(t0, t1));
    } else if (ox < lox || ox > hix) {
        return false;
    }

    if (hy) {
        float t0 = (loy - oy) * idy;
        float t1 = (hiy - oy) * idy;
        t_enter = fmaxf(t_enter, fminf(t0, t1));
        t_exit = fminf(t_exit, fmaxf(t0, t1));
    } else if (oy < loy || oy > hiy) {
        return false;
    }

    if (hz) {
        float t0 = (loz - oz) * idz;
        float t1 = (hiz - oz) * idz;
        t_enter = fmaxf(t_enter, fminf(t0, t1));
        t_exit = fminf(t_exit, fmaxf(t0, t1));
    } else if (oz < loz || oz > hiz) {
        return false;
    }

    return t_enter <= t_exit;
}

extern "C" __global__ void cuda_perception_los_kernel(
    // Input buffers (24)
    const float* __restrict__ eyes,
    const float* __restrict__ feet,
    const uint8_t* __restrict__ fast_gate,
    const uint8_t* __restrict__ light_gate,
    const uint8_t* __restrict__ lane_flags,
    const float* __restrict__ smoke_pos,
    const float* __restrict__ smoke_r2,
    const uint8_t* __restrict__ smoke_act,
    const float* __restrict__ fire_pos,
    const uint8_t* __restrict__ fire_act,
    const float* __restrict__ door_bounds,
    const uint8_t* __restrict__ door_blk,
    const float* __restrict__ crate_bounds,
    const uint8_t* __restrict__ crate_blk,
    const float* __restrict__ foliage_spheres,
    const uint8_t* __restrict__ scripted_mask,
    const float* __restrict__ bvh_origin,
    const float* __restrict__ bvh_bmin,
    const float* __restrict__ bvh_bmax,
    const int32_t* __restrict__ bvh_miss_next,
    const int32_t* __restrict__ bvh_leaf_idx,
    const float* __restrict__ bvh_leaf_v0,
    const float* __restrict__ bvh_leaf_e1,
    const float* __restrict__ bvh_leaf_e2,
    // Output buffers (3)
    uint8_t* __restrict__ out_obscured,
    uint8_t* __restrict__ out_solid,
    uint8_t* __restrict__ out_bvh,
    // i32_args (12)
    int32_t total_pairs,
    int32_t num_agents,
    int32_t num_smoke,
    int32_t num_fire,
    int32_t num_doors,
    int32_t doors_batched,
    int32_t num_crates,
    int32_t crates_batched,
    int32_t num_foliage,
    int32_t foliage_batched,
    int32_t has_scripted_mask,
    int32_t num_bvh_nodes,
    // f32_args (3)
    float fire_radius_sq,
    float flame_height,
    float foliage_scripted_range_sq
) {
    int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_pairs) return;

    int32_t aa = num_agents * num_agents;
    int32_t b = idx / aa;
    int32_t rem = idx - b * aa;
    int32_t ai = rem / num_agents;
    int32_t aj = rem - ai * num_agents;

    uint8_t lflags = lane_flags[b];
    bool has_smoke = (lflags & 1u) != 0u;
    bool has_fire = (lflags & 2u) != 0u;
    bool fast_in = fast_gate[idx] != 0u;
    bool light_in = light_gate[idx] != 0u;

    // Fast 1-cycle exit when lane has no obscurants and pair is culled.
    if (!has_smoke && !has_fire && !fast_in && !light_in) {
        out_obscured[idx] = 0u;
        out_solid[idx] = 0u;
        out_bvh[idx] = 0u;
        return;
    }

    int32_t base_a = b * num_agents;
    int32_t i_flat = base_a + ai;
    int32_t j_flat = base_a + aj;
    // Canonical symmetric ordering (lo <= hi) for symmetric tests (smoke, fire, AABB, BVH).
    int32_t lo_flat = (ai <= aj) ? i_flat : j_flat;
    int32_t hi_flat = (ai <= aj) ? j_flat : i_flat;

    float ex0 = eyes[lo_flat * 3 + 0];
    float ey0 = eyes[lo_flat * 3 + 1];
    float ez0 = eyes[lo_flat * 3 + 2];
    float ex1 = eyes[hi_flat * 3 + 0];
    float ey1 = eyes[hi_flat * 3 + 1];
    float ez1 = eyes[hi_flat * 3 + 2];
    float dx = ex1 - ex0;
    float dy = ey1 - ey0;
    float dz = ez1 - ez0;

    // -------------------------------------------------------------------------
    // Stage 1: Smoke spheres & fire cylinders (symmetric, includes i == j).
    // -------------------------------------------------------------------------
    bool obscured = false;
    if (has_smoke && num_smoke > 0) {
        float seg_len_sq = fmaxf(dx * dx + dy * dy + dz * dz, 1e-6f);
        float inv_seg_len_sq = 1.0f / seg_len_sq;
        int32_t base_s = b * num_smoke;
        for (int32_t k = 0; k < num_smoke; ++k) {
            int32_t s_idx = base_s + k;
            if (smoke_act[s_idx] == 0u) continue;
            float tcx = smoke_pos[s_idx * 3 + 0] - ex0;
            float tcy = smoke_pos[s_idx * 3 + 1] - ey0;
            float tcz = smoke_pos[s_idx * 3 + 2] - ez0;
            float tc_sq = tcx * tcx + tcy * tcy + tcz * tcz;
            float along = dx * tcx + dy * tcy + dz * tcz;
            float t = clamp01f(along * inv_seg_len_sq);
            float cloud_d2 = tc_sq - t * (2.0f * along - t * seg_len_sq);
            if (cloud_d2 <= smoke_r2[s_idx]) {
                obscured = true;
                break;
            }
        }
    }

    if (!obscured && has_fire && num_fire > 0) {
        float dd = fmaxf(dx * dx + dy * dy, 1e-6f);
        float inv_dd = 1.0f / dd;
        int32_t base_f = b * num_fire;
        for (int32_t k = 0; k < num_fire; ++k) {
            int32_t f_idx = base_f + k;
            if (fire_act[f_idx] == 0u) continue;
            float fx = fire_pos[f_idx * 3 + 0];
            float fy = fire_pos[f_idx * 3 + 1];
            float fz = fire_pos[f_idx * 3 + 2];
            float fax = ex0 - fx, fay = ey0 - fy;
            float ff_a = fax * fax + fay * fay;
            if (ff_a < fire_radius_sq) continue;
            float fbx = ex1 - fx, fby = ey1 - fy;
            float ff_b = fbx * fbx + fby * fby;
            if (ff_b < fire_radius_sq) continue;

            float half = (fax * dx + fay * dy) * inv_dd;
            float gap = half * half - (ff_a - fire_radius_sq) * inv_dd;
            if (gap <= 0.0f) continue;
            float root = sqrtf(gap);
            float low = clamp01f(-half - root);
            float high = clamp01f(-half + root);
            if (low >= high) continue;

            float z_low = ez0 + low * dz;
            float z_high = ez0 + high * dz;
            if (fmaxf(z_low, z_high) >= fz && fminf(z_low, z_high) <= fz + flame_height) {
                obscured = true;
                break;
            }
        }
    }
    out_obscured[idx] = obscured ? 1u : 0u;

    // -------------------------------------------------------------------------
    // Early-out gate: skip doors, crates, foliage, and BVH for culled pairs.
    // -------------------------------------------------------------------------
    bool fast = fast_in && !obscured;
    bool need_solid = fast || light_in;
    if (!need_solid || ai == aj) {
        out_solid[idx] = 0u;
        out_bvh[idx] = 0u;
        return;
    }

    // -------------------------------------------------------------------------
    // Stage 2: Dynamic solids (closed doors & intact opaque crates).
    // -------------------------------------------------------------------------
    bool solid = false;
    bool has_door = ((lflags & 4u) != 0u) && (num_doors > 0);
    bool has_crate = ((lflags & 8u) != 0u) && (num_crates > 0);
    if (has_door || has_crate) {
        const float PARALLEL_EPS = 1e-6f;
        bool hx = fabsf(dx) > PARALLEL_EPS;
        bool hy = fabsf(dy) > PARALLEL_EPS;
        bool hz = fabsf(dz) > PARALLEL_EPS;
        float idx_s = hx ? (1.0f / dx) : 1.0f;
        float idy_s = hy ? (1.0f / dy) : 1.0f;
        float idz_s = hz ? (1.0f / dz) : 1.0f;

        if (has_door) {
            int32_t base_d = b * num_doors;
            int32_t bnd_base = doors_batched ? base_d : 0;
            for (int32_t k = 0; k < num_doors; ++k) {
                if (door_blk[base_d + k] == 0u) continue;
                if (aabb_segment_hit(ex0, ey0, ez0, idx_s, idy_s, idz_s, hx, hy, hz,
                                     door_bounds + (bnd_base + k) * 6)) {
                    solid = true;
                    break;
                }
            }
        }
        if (!solid && has_crate) {
            int32_t base_c = b * num_crates;
            int32_t bnd_base = crates_batched ? base_c : 0;
            for (int32_t k = 0; k < num_crates; ++k) {
                if (crate_blk[base_c + k] == 0u) continue;
                if (aabb_segment_hit(ex0, ey0, ez0, idx_s, idy_s, idz_s, hx, hy, hz,
                                     crate_bounds + (bnd_base + k) * 6)) {
                    solid = true;
                    break;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 3: Foliage spheres (with asymmetric scripted-viewer near bypass).
    // -------------------------------------------------------------------------
    if (!solid && num_foliage > 0) {
        bool check_foliage = true;
        if (has_scripted_mask && scripted_mask[i_flat] != 0u) {
            float fx = eyes[j_flat * 3 + 0] - feet[i_flat * 3 + 0];
            float fy = eyes[j_flat * 3 + 1] - feet[i_flat * 3 + 1];
            float fz = eyes[j_flat * 3 + 2] - feet[i_flat * 3 + 2];
            if (fx * fx + fy * fy + fz * fz < foliage_scripted_range_sq) {
                check_foliage = false;
            }
        }
        if (check_foliage) {
            float seg_len_sq = fmaxf(dx * dx + dy * dy + dz * dz, 1e-6f);
            float inv_seg_len_sq = 1.0f / seg_len_sq;
            int32_t f_base = foliage_batched ? (b * num_foliage) : 0;
            for (int32_t k = 0; k < num_foliage; ++k) {
                const float* sp = foliage_spheres + (f_base + k) * 4;
                float r = sp[3];
                if (r <= 0.0f) continue;
                float tcx = sp[0] - ex0;
                float tcy = sp[1] - ey0;
                float tcz = sp[2] - ez0;
                float tc_sq = tcx * tcx + tcy * tcy + tcz * tcz;
                float along = dx * tcx + dy * tcy + dz * tcz;
                float t = clamp01f(along * inv_seg_len_sq);
                float ball_d2 = tc_sq - t * (2.0f * along - t * seg_len_sq);
                if (ball_d2 <= r * r) {
                    solid = true;
                    break;
                }
            }
        }
    }
    out_solid[idx] = solid ? 1u : 0u;

    // -------------------------------------------------------------------------
    // Stage 4: Exact stackless DFS-threaded 3D BVH segment traversal.
    // -------------------------------------------------------------------------
    bool bvh_hit = false;
    if (fast && !solid && num_bvh_nodes > 0) {
        const float RAY_EPS = 1e-3f;
        const float BARY_EPS = 1e-5f;
        const float DET_EPS = 1e-8f;
        const float INV_DIR_MAX = 1e12f;
        const float INV_DIR_EPS = 1e-12f;

        float length = sqrtf(dx * dx + dy * dy + dz * dz);
        if (length > 2.0f * RAY_EPS) {
            float inv_len = 1.0f / length;
            float rdx = dx * inv_len;
            float rdy = dy * inv_len;
            float rdz = dz * inv_len;
            float ox = (ex0 - bvh_origin[0]) + rdx * RAY_EPS;
            float oy = (ey0 - bvh_origin[1]) + rdy * RAY_EPS;
            float oz = (ez0 - bvh_origin[2]) + rdz * RAY_EPS;
            float tmax = fmaxf(length - 2.0f * RAY_EPS, 0.0f);

            float irx = (fabsf(rdx) > INV_DIR_EPS) ? (1.0f / rdx) : ((rdx >= 0.0f) ? INV_DIR_MAX : -INV_DIR_MAX);
            float iry = (fabsf(rdy) > INV_DIR_EPS) ? (1.0f / rdy) : ((rdy >= 0.0f) ? INV_DIR_MAX : -INV_DIR_MAX);
            float irz = (fabsf(rdz) > INV_DIR_EPS) ? (1.0f / rdz) : ((rdz >= 0.0f) ? INV_DIR_MAX : -INV_DIR_MAX);

            int32_t node = 0;
            for (int32_t step = 0; step < num_bvh_nodes && node >= 0; ++step) {
                float tx0 = (bvh_bmin[node * 3 + 0] - ox) * irx;
                float tx1 = (bvh_bmax[node * 3 + 0] - ox) * irx;
                float ty0 = (bvh_bmin[node * 3 + 1] - oy) * iry;
                float ty1 = (bvh_bmax[node * 3 + 1] - oy) * iry;
                float tz0 = (bvh_bmin[node * 3 + 2] - oz) * irz;
                float tz1 = (bvh_bmax[node * 3 + 2] - oz) * irz;

                float t_lo = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fminf(tz0, tz1));
                float t_hi = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fmaxf(tz0, tz1));
                if (!(t_hi >= fmaxf(t_lo, 0.0f) && t_lo <= tmax)) {
                    node = bvh_miss_next[node];
                    continue;
                }

                int32_t lidx = bvh_leaf_idx[node];
                if (lidx < 0) {
                    node = node + 1;
                    continue;
                }

                int32_t base = lidx * 12;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int32_t off = base + k * 3;
                    float v0x = bvh_leaf_v0[off + 0];
                    float v0y = bvh_leaf_v0[off + 1];
                    float v0z = bvh_leaf_v0[off + 2];
                    float e1x = bvh_leaf_e1[off + 0];
                    float e1y = bvh_leaf_e1[off + 1];
                    float e1z = bvh_leaf_e1[off + 2];
                    float e2x = bvh_leaf_e2[off + 0];
                    float e2y = bvh_leaf_e2[off + 1];
                    float e2z = bvh_leaf_e2[off + 2];

                    float px = rdy * e2z - rdz * e2y;
                    float py = rdz * e2x - rdx * e2z;
                    float pz = rdx * e2y - rdy * e2x;
                    float det = e1x * px + e1y * py + e1z * pz;
                    if (fabsf(det) <= DET_EPS) continue;
                    float inv_det = 1.0f / det;

                    float tx = ox - v0x;
                    float ty = oy - v0y;
                    float tz = oz - v0z;
                    float u = (tx * px + ty * py + tz * pz) * inv_det;
                    if (u < -BARY_EPS || u > 1.0f + 2.0f * BARY_EPS) continue;

                    float qx = ty * e1z - tz * e1y;
                    float qy = tz * e1x - tx * e1z;
                    float qz = tx * e1y - ty * e1x;
                    float v = (rdx * qx + rdy * qy + rdz * qz) * inv_det;
                    if (v < -BARY_EPS || (u + v) > 1.0f + BARY_EPS) continue;

                    float t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
                    if (t >= 0.0f && t < tmax) {
                        bvh_hit = true;
                        break;
                    }
                }
                if (bvh_hit) break;
                node = bvh_miss_next[node];
            }
        }
    }
    out_bvh[idx] = bvh_hit ? 1u : 0u;
}
"""


def _prepare_obscurant_buffers(
    world: WorldDynamicState,
    smoke_radii: jax.Array,
    batch: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, int, int]:
    num_smoke = int(world.smoke_pos.shape[1])
    num_fire = int(world.fire_pos.shape[1])

    if num_smoke > 0:
        smoke_act = world.smoke_active.astype(jnp.bool_) & (world.smoke_ttl > 0)
        smoke_pos_flat = world.smoke_pos.astype(jnp.float32).reshape(batch * num_smoke, 3)
        smoke_r2_flat = (smoke_radii * smoke_radii).astype(jnp.float32).reshape(batch * num_smoke)
        smoke_act_u8 = smoke_act.astype(jnp.uint8).reshape(batch * num_smoke)
        lane_has_smoke = jnp.any(smoke_act, axis=-1)
    else:
        smoke_pos_flat = jnp.zeros((1, 3), dtype=jnp.float32)
        smoke_r2_flat = jnp.zeros((1,), dtype=jnp.float32)
        smoke_act_u8 = jnp.zeros((1,), dtype=jnp.uint8)
        lane_has_smoke = jnp.zeros((batch,), dtype=jnp.bool_)

    if num_fire > 0:
        fire_act = world.fire_active.astype(jnp.bool_) & (world.fire_ttl > 0)
        fire_pos_flat = world.fire_pos.astype(jnp.float32).reshape(batch * num_fire, 3)
        fire_act_u8 = fire_act.astype(jnp.uint8).reshape(batch * num_fire)
        lane_has_fire = jnp.any(fire_act, axis=-1)
    else:
        fire_pos_flat = jnp.zeros((1, 3), dtype=jnp.float32)
        fire_act_u8 = jnp.zeros((1,), dtype=jnp.uint8)
        lane_has_fire = jnp.zeros((batch,), dtype=jnp.bool_)

    return (
        smoke_pos_flat,
        smoke_r2_flat,
        smoke_act_u8,
        fire_pos_flat,
        fire_act_u8,
        lane_has_smoke,
        lane_has_fire,
        num_smoke,
        num_fire,
    )


def _prepare_solid_buffers(
    world: WorldDynamicState,
    tables: SimStaticTables,
    batch: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, int, int, int, int]:
    dummy_bounds = jnp.zeros((1, 6), dtype=jnp.float32)
    dummy_u8 = jnp.zeros((1,), dtype=jnp.uint8)
    zeros_b = jnp.zeros((batch,), dtype=jnp.bool_)

    if tables.door_bounds is not None and int(tables.door_bounds.shape[-2]) > 0:
        door_bounds_b, door_blocking_b = active_door_blocks(world, tables, batch)
        num_doors = int(door_bounds_b.shape[1])
        doors_batched = 1 if tables.door_bounds.ndim == 3 else 0
        if doors_batched:
            door_bounds_flat = door_bounds_b.astype(jnp.float32).reshape(batch * num_doors, 6)
        else:
            raw_b, _ = resolve_door_tables(tables, 1)
            door_bounds_flat = raw_b[0].astype(jnp.float32)
        door_blk_u8 = door_blocking_b.astype(jnp.uint8).reshape(batch * num_doors)
        lane_has_door = jnp.any(door_blocking_b, axis=-1)
    else:
        num_doors, doors_batched = 0, 0
        door_bounds_flat, door_blk_u8, lane_has_door = dummy_bounds, dummy_u8, zeros_b

    if tables.breakable_bounds is not None and int(tables.breakable_bounds.shape[-2]) > 0:
        brk_bounds_b, brk_kind_b, brk_intact_b = active_breakable_blocks(world, tables, batch)
        opaque_intact_b = brk_intact_b & (brk_kind_b == jnp.int8(BREAKABLE_CRATE))
        num_crates = int(brk_bounds_b.shape[1])
        crates_batched = 1 if tables.breakable_bounds.ndim == 3 else 0
        if crates_batched:
            crate_bounds_flat = brk_bounds_b.astype(jnp.float32).reshape(batch * num_crates, 6)
        else:
            raw_b, _, _ = resolve_breakable_tables(tables, 1)
            crate_bounds_flat = raw_b[0].astype(jnp.float32)
        crate_blk_u8 = opaque_intact_b.astype(jnp.uint8).reshape(batch * num_crates)
        lane_has_crate = jnp.any(opaque_intact_b, axis=-1)
    else:
        num_crates, crates_batched = 0, 0
        crate_bounds_flat, crate_blk_u8, lane_has_crate = dummy_bounds, dummy_u8, zeros_b

    return (
        door_bounds_flat,
        door_blk_u8,
        crate_bounds_flat,
        crate_blk_u8,
        lane_has_door,
        lane_has_crate,
        num_doors,
        doors_batched,
        num_crates,
        crates_batched,
    )


def _prepare_foliage_and_bvh_buffers(
    tables: SimStaticTables,
    scripted_viewer_mask: jax.Array | None,
    batch: int,
    num_agents: int,
) -> tuple[
    jax.Array,
    int,
    int,
    jax.Array,
    int,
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
    if tables.foliage_spheres is not None and int(tables.foliage_spheres.shape[-2]) > 0:
        spheres = tables.foliage_spheres.astype(jnp.float32)
        if spheres.ndim == 2:
            num_foliage = int(spheres.shape[0])
            foliage_batched = 0
            foliage_flat = spheres
        elif spheres.ndim == 3:
            num_foliage = int(spheres.shape[1])
            foliage_batched = 1
            foliage_flat = spheres.reshape(batch * num_foliage, 4)
        else:
            raise ValueError(f"foliage_spheres must have shape [F, 4] or [B, F, 4], got {spheres.shape}")
    else:
        num_foliage, foliage_batched = 0, 0
        foliage_flat = jnp.zeros((1, 4), dtype=jnp.float32)

    if scripted_viewer_mask is not None:
        has_scripted_mask = 1
        scripted_u8 = scripted_viewer_mask.astype(jnp.uint8).reshape(batch * num_agents)
    else:
        has_scripted_mask = 0
        scripted_u8 = jnp.zeros((1,), dtype=jnp.uint8)

    bvh = tables.sight_bvh
    if bvh is not None and int(bvh.bmin.shape[0]) > 0:
        num_bvh_nodes = int(bvh.bmin.shape[0])
        bvh_origin = bvh.origin.astype(jnp.float32).reshape(3)
        bvh_bmin = bvh.bmin.astype(jnp.float32).reshape(num_bvh_nodes, 3)
        bvh_bmax = bvh.bmax.astype(jnp.float32).reshape(num_bvh_nodes, 3)
        bvh_miss_next = bvh.miss_next.astype(jnp.int32).reshape(num_bvh_nodes)
        bvh_leaf_idx = bvh.leaf_idx.astype(jnp.int32).reshape(num_bvh_nodes)
        bvh_leaf_v0 = bvh.leaf_v0.astype(jnp.float32).reshape(-1)
        bvh_leaf_e1 = bvh.leaf_e1.astype(jnp.float32).reshape(-1)
        bvh_leaf_e2 = bvh.leaf_e2.astype(jnp.float32).reshape(-1)
    else:
        num_bvh_nodes = 0
        bvh_origin = jnp.zeros((3,), dtype=jnp.float32)
        bvh_bmin = jnp.zeros((1, 3), dtype=jnp.float32)
        bvh_bmax = jnp.zeros((1, 3), dtype=jnp.float32)
        bvh_miss_next = jnp.zeros((1,), dtype=jnp.int32)
        bvh_leaf_idx = jnp.zeros((1,), dtype=jnp.int32)
        bvh_leaf_v0 = jnp.zeros((12,), dtype=jnp.float32)
        bvh_leaf_e1 = jnp.zeros((12,), dtype=jnp.float32)
        bvh_leaf_e2 = jnp.zeros((12,), dtype=jnp.float32)

    return (
        foliage_flat,
        num_foliage,
        foliage_batched,
        scripted_u8,
        has_scripted_mask,
        bvh_origin,
        bvh_bmin,
        bvh_bmax,
        bvh_miss_next,
        bvh_leaf_idx,
        bvh_leaf_v0,
        bvh_leaf_e1,
        bvh_leaf_e2,
        num_bvh_nodes,
    )


def cuda_perception_los(
    eyes: jax.Array,
    feet: jax.Array,
    world: WorldDynamicState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    live: jax.Array,
    pair_live: jax.Array,
    area_vis: jax.Array,
    in_range: jax.Array,
    in_fov: jax.Array,
    flash_ok: jax.Array,
    smoke_radii: jax.Array,
    fire_radius: float,
    gear: GearToggleState | None = None,
    scripted_viewer_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fused native CUDA C++ pairwise obscurant, dynamic-solid, foliage, and 3D BVH LOS check.

    Returns ``(obscured, solid_blocked, bvh_blocked)``, each ``bool[B, A, A]``.
    """
    batch, num_agents = int(eyes.shape[0]), int(eyes.shape[1])
    if batch == 0 or num_agents == 0:
        empty = jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_)
        return empty, empty, empty

    total_pairs = batch * num_agents * num_agents
    fast_gate = (pair_live & area_vis & in_range & in_fov & flash_ok).astype(jnp.uint8).reshape(total_pairs)
    if gear is not None and (config.enable_low_light or config.enable_glare):
        lane_has_light = jnp.any(live & gear.light_on.astype(jnp.bool_), axis=-1)
        light_gate = (pair_live & area_vis & lane_has_light[:, None, None]).astype(jnp.uint8).reshape(total_pairs)
    else:
        light_gate = jnp.zeros((total_pairs,), dtype=jnp.uint8)

    (
        smoke_pos_flat,
        smoke_r2_flat,
        smoke_act_u8,
        fire_pos_flat,
        fire_act_u8,
        lane_has_smoke,
        lane_has_fire,
        num_smoke,
        num_fire,
    ) = _prepare_obscurant_buffers(world, smoke_radii, batch)

    (
        door_bounds_flat,
        door_blk_u8,
        crate_bounds_flat,
        crate_blk_u8,
        lane_has_door,
        lane_has_crate,
        num_doors,
        doors_batched,
        num_crates,
        crates_batched,
    ) = _prepare_solid_buffers(world, tables, batch)

    (
        foliage_flat,
        num_foliage,
        foliage_batched,
        scripted_u8,
        has_scripted_mask,
        bvh_origin,
        bvh_bmin,
        bvh_bmax,
        bvh_miss_next,
        bvh_leaf_idx,
        bvh_leaf_v0,
        bvh_leaf_e1,
        bvh_leaf_e2,
        num_bvh_nodes,
    ) = _prepare_foliage_and_bvh_buffers(tables, scripted_viewer_mask, batch, num_agents)

    lane_flags = (
        lane_has_smoke.astype(jnp.uint8) * jnp.uint8(_LF_HAS_SMOKE)
        + lane_has_fire.astype(jnp.uint8) * jnp.uint8(_LF_HAS_FIRE)
        + lane_has_door.astype(jnp.uint8) * jnp.uint8(_LF_HAS_DOOR)
        + lane_has_crate.astype(jnp.uint8) * jnp.uint8(_LF_HAS_CRATE)
    )

    grid_x = (total_pairs + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    out_spec = jax.ShapeDtypeStruct((total_pairs,), jnp.uint8)
    launcher = make_cuda_ffi_call(
        CUDA_PERCEPTION_LOS_SOURCE,
        CUDA_PERCEPTION_LOS_KERNEL_NAME,
        (out_spec, out_spec, out_spec),
        grid=grid_x,
        block=_BLOCK_SIZE,
        i32_args=(
            total_pairs,
            num_agents,
            num_smoke,
            num_fire,
            num_doors,
            doors_batched,
            num_crates,
            crates_batched,
            num_foliage,
            foliage_batched,
            has_scripted_mask,
            num_bvh_nodes,
        ),
        f32_args=(
            float(fire_radius * fire_radius),
            float(FLAME_HEIGHT),
            float(FOLIAGE_SCRIPTED_RANGE * FOLIAGE_SCRIPTED_RANGE),
        ),
    )

    out_obs_u8, out_solid_u8, out_bvh_u8 = launcher(
        eyes.astype(jnp.float32).reshape(batch * num_agents, 3),
        feet.astype(jnp.float32).reshape(batch * num_agents, 3),
        fast_gate,
        light_gate,
        lane_flags,
        smoke_pos_flat,
        smoke_r2_flat,
        smoke_act_u8,
        fire_pos_flat,
        fire_act_u8,
        door_bounds_flat,
        door_blk_u8,
        crate_bounds_flat,
        crate_blk_u8,
        foliage_flat,
        scripted_u8,
        bvh_origin,
        bvh_bmin,
        bvh_bmax,
        bvh_miss_next,
        bvh_leaf_idx,
        bvh_leaf_v0,
        bvh_leaf_e1,
        bvh_leaf_e2,
    )
    shape = (batch, num_agents, num_agents)
    return (
        (out_obs_u8 != jnp.uint8(0)).reshape(shape),
        (out_solid_u8 != jnp.uint8(0)).reshape(shape),
        (out_bvh_u8 != jnp.uint8(0)).reshape(shape),
    )


_COS_LIGHT_SHOWS_VAL: Final[float] = (
    0.0 if _FLASHLIGHT_SHOWS_HALF_ANGLE == 90.0 else float(math.cos(math.radians(_FLASHLIGHT_SHOWS_HALF_ANGLE)))
)
_PERCEPTION_GLUE_HEADER: Final[str] = "\n".join(
    [
        "typedef signed char int8_t;",
        "typedef unsigned char uint8_t;",
        "typedef short int16_t;",
        "typedef int int32_t;",
        "typedef unsigned int uint32_t;",
        f"static constexpr int8_t K_STANCE_CROUCH = {int(STANCE_CROUCH)};",
        f"static constexpr int8_t K_STANCE_PRONE = {int(STANCE_PRONE)};",
        f"static constexpr int8_t K_SLOT_KNIFE = {int(WEAPON_SLOT_KNIFE)};",
        f"static constexpr float K_DEG2RAD = {float(math.pi / 180.0)!r}f;",
        f"static constexpr float K_RAD2DEG = {float(180.0 / math.pi)!r}f;",
        f"static constexpr float K_STAND_EYE_H = {float(EYE_HEIGHT)!r}f;",
        f"static constexpr float K_CROUCH_EYE_H = {float(_CROUCH_EYE_HEIGHT)!r}f;",
        f"static constexpr float K_PRONE_EYE_H = {float(_PRONE_EYE_HEIGHT)!r}f;",
        f"static constexpr float K_CONE_REACH = {float(CONE_REACH)!r}f;",
        f"static constexpr float K_CONE_FADE_SPAN = {float(CONE_REACH * (1.0 - CONE_FADE))!r}f;",
        f"static constexpr float K_CONE_FULL = {float(CONE_FULL)!r}f;",
        f"static constexpr float K_CONE_COS_HALF = {float(math.cos(math.radians(CONE_HALF_ANGLE)))!r}f;",
        f"static constexpr float K_BODY_HALF_W = {float(BODY_HALF_WIDTH)!r}f;",
        f"static constexpr float K_OTHERS_REACH = {float(OTHERS_REACH)!r}f;",
        f"static constexpr float K_OTHERS_RADIUS = {float(OTHERS_RADIUS)!r}f;",
        f"static constexpr float K_COS_LIGHT_SHOWS = {_COS_LIGHT_SHOWS_VAL!r}f;",
        f"static constexpr float K_COS_LASER_SHOWS = {float(math.cos(math.radians(_LASER_SHOWS_HALF_ANGLE)))!r}f;",
        f"static constexpr float K_GLARE_INV_RANGE = {float(1.0 / max(_GLARE_RANGE, 1e-6))!r}f;",
        f"static constexpr float K_GLARE_BEAM_POW = {float(_GLARE_BEAM_POWER)!r}f;",
        f"static constexpr float K_GLARE_COS_VIEW = {float(math.cos(math.radians(_GLARE_VIEW_CONE * 0.5)))!r}f;",
        f"static constexpr float K_GLARE_HIDE_CONE = {float(max(_GLARE_HIDE_CONE, 1e-6))!r}f;",
        f"static constexpr float K_GLARE_BEARER_SHARE = {float(_GLARE_FLASHLIGHT_LIGHT)!r}f;",
        "",
    ]
)

_PERCEPTION_GLUE_BODY: Final[str] = r"""
static __device__ __forceinline__ float p_clamp01f(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

static __device__ __forceinline__ void p_beam_vec(float yaw_deg, float pitch_deg, float& bx, float& by, float& bz) {
    float sy = isfinite(yaw_deg) ? (yaw_deg * K_DEG2RAD) : 0.0f;
    float sp = isfinite(pitch_deg) ? (pitch_deg * K_DEG2RAD) : 0.0f;
    float cp = cosf(sp);
    bx = cp * cosf(sy);
    by = cp * sinf(sy);
    bz = sinf(sp);
}

// Agent flag bits in out_agent_flags[idx]:
// bit 0 = muzzle_flash, bit 1 = light_on, bit 2 = laser_on, bit 3 = nvg_on.
extern "C" __global__ void cuda_perception_agent_pre_kernel(
    // Inputs (21)
    const float* __restrict__ pos,             // [B*A, 3]
    const float* __restrict__ yaw,             // [B*A]
    const int8_t* __restrict__ stance,         // [B*A]
    const float* __restrict__ eye_height,      // [B*A]
    const float* __restrict__ lean_offsets,    // [B*A, 3]
    const uint8_t* __restrict__ live_in,       // [B*A]
    const int32_t* __restrict__ area_idx,      // [B*A]
    const float* __restrict__ fire_cd,         // [B*A]
    const uint8_t* __restrict__ suppressed_w,  // [B*A]
    const int8_t* __restrict__ weapon_slot,    // [B*A]
    const int16_t* __restrict__ blind_in,      // [B*A]
    const int16_t* __restrict__ deaf_in,       // [B*A]
    const float* __restrict__ supp_in,         // [B*A]
    const float* __restrict__ hold_in,         // [B*A]
    const float* __restrict__ deaf_scale_in,   // [B*A]
    const float* __restrict__ blind_roll,      // [B*A]
    const float* __restrict__ area_light,      // [A_cap] or [B*A_cap] or [1]
    const uint8_t* __restrict__ gear_light,    // [B*A] or [1]
    const uint8_t* __restrict__ gear_laser,    // [B*A] or [1]
    const uint8_t* __restrict__ gear_nvg,      // [B*A] or [1]
    const uint8_t* __restrict__ active_lanes,  // [B] or [1]
    // Outputs (9)
    float* __restrict__ out_eyes,              // [B*A, 3]
    uint8_t* __restrict__ out_flash_ok,        // [B*A]
    int16_t* __restrict__ out_blind,           // [B*A]
    int16_t* __restrict__ out_deaf,            // [B*A]
    float* __restrict__ out_supp,              // [B*A]
    float* __restrict__ out_hold,              // [B*A]
    float* __restrict__ out_deaf_scale,        // [B*A]
    float* __restrict__ out_area_light,        // [B*A]
    uint8_t* __restrict__ out_agent_flags,     // [B*A]
    // i32_args (8)
    int32_t total_agents,
    int32_t num_agents,
    int32_t flash_full_ticks,
    int32_t enable_low_light,
    int32_t area_light_mode,
    int32_t area_light_cap,
    int32_t has_gear,
    int32_t has_active_lanes,
    // f32_args (3)
    float dt,
    float decay_per_sec,
    float full_light
) {
    int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_agents) return;
    int32_t b = idx / num_agents;
    if (has_active_lanes != 0 && active_lanes[b] == 0u) return;

    int8_t st = stance[idx];
    float stance_eye = (st == K_STANCE_PRONE)
        ? K_PRONE_EYE_H
        : ((st == K_STANCE_CROUCH) ? K_CROUCH_EYE_H : K_STAND_EYE_H);
    float eh_in = eye_height[idx];
    float eh = (eh_in > 0.0f) ? eh_in : stance_eye;

    float rad = yaw[idx] * K_DEG2RAD;
    float shot_y = lean_offsets[idx * 3 + 0];
    float shot_z = lean_offsets[idx * 3 + 1];
    out_eyes[idx * 3 + 0] = pos[idx * 3 + 0] - sinf(rad) * shot_y;
    out_eyes[idx * 3 + 1] = pos[idx * 3 + 1] + cosf(rad) * shot_y;
    out_eyes[idx * 3 + 2] = pos[idx * 3 + 2] + eh + shot_z;

    int16_t bt = blind_in[idx];
    float denom = static_cast<float>(flash_full_ticks > 1 ? flash_full_ticks : 1);
    float blind_strength = p_clamp01f(static_cast<float>(bt) / denom);
    bool f_ok = (bt <= 0) || (blind_roll[idx] >= blind_strength);
    out_flash_ok[idx] = f_ok ? 1u : 0u;

    out_blind[idx] = (bt > 0) ? static_cast<int16_t>(bt - 1) : static_cast<int16_t>(0);
    int16_t dt_in = deaf_in[idx];
    int16_t next_deaf = (dt_in > 0) ? static_cast<int16_t>(dt_in - 1) : static_cast<int16_t>(0);
    out_deaf[idx] = next_deaf;

    float h_in = hold_in[idx];
    float falling_dt = fmaxf(dt - h_in, 0.0f);
    out_hold[idx] = fmaxf(h_in - dt, 0.0f);
    out_supp[idx] = fmaxf(supp_in[idx] - decay_per_sec * falling_dt, 0.0f);
    out_deaf_scale[idx] = (next_deaf > 0) ? deaf_scale_in[idx] : 0.0f;

    float al = full_light;
    if (enable_low_light != 0 && area_light_mode != 0) {
        int32_t ai = area_idx[idx];
        if (ai >= 0 && ai < area_light_cap) {
            int32_t al_off = (area_light_mode == 2) ? (b * area_light_cap + ai) : ai;
            al = area_light[al_off];
        }
    }
    out_area_light[idx] = al;

    bool is_live = (live_in[idx] != 0u);
    uint8_t flags = 0u;
    if (is_live && (fire_cd[idx] > 0.0f) && (suppressed_w[idx] == 0u) && (weapon_slot[idx] != K_SLOT_KNIFE)) {
        flags |= 1u;
    }
    if (has_gear != 0 && is_live) {
        if (gear_light[idx] != 0u) flags |= 2u;
        if (gear_laser[idx] != 0u) flags |= 4u;
        if (gear_nvg[idx] != 0u) flags |= 8u;
    }
    out_agent_flags[idx] = flags;
}

extern "C" __global__ void cuda_perception_pair_pre_kernel(
    // Inputs (12)
    const float* __restrict__ eyes,            // [B*A, 3]
    const float* __restrict__ pos,             // [B*A, 3]
    const float* __restrict__ yaw,             // [B*A]
    const float* __restrict__ pitch,           // [B*A]
    const uint8_t* __restrict__ live_in,       // [B*A]
    const uint8_t* __restrict__ flash_ok,      // [B*A]
    const int32_t* __restrict__ area_idx,      // [B*A]
    const uint8_t* __restrict__ sight_u8,      // sight_table flattened or [1]
    const float* __restrict__ area_rects,      // [area_cap, 4] or [B*area_cap, 4] or [1]
    const uint8_t* __restrict__ agent_flags,   // [B*A]
    const uint8_t* __restrict__ lane_has_lit,  // [B]
    const uint8_t* __restrict__ active_lanes,  // [B] or [1]
    // Outputs (3)
    uint8_t* __restrict__ out_fast_gate,       // [B*A*A]
    uint8_t* __restrict__ out_light_gate,      // [B*A*A]
    uint8_t* __restrict__ out_base_pair,       // [B*A*A] (pair_live & area_vis)
    // i32_args (10)
    int32_t total_pairs,
    int32_t num_agents,
    int32_t sight_mode,
    int32_t area_cap,
    int32_t sight_grid_g,
    int32_t rects_batched,
    int32_t is_night_map,
    int32_t has_gear,
    int32_t need_light_gate,
    int32_t has_active_lanes,
    // f32_args (3)
    float eff_range_sq,
    float night_full_range_sq,
    float cos_half_sq
) {
    int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_pairs) return;

    int32_t aa = num_agents * num_agents;
    int32_t b = idx / aa;
    if (has_active_lanes != 0 && active_lanes[b] == 0u) {
        out_fast_gate[idx] = 0u;
        out_light_gate[idx] = 0u;
        out_base_pair[idx] = 0u;
        return;
    }

    int32_t rem = idx - b * aa;
    int32_t ai = rem / num_agents;
    int32_t aj = rem - ai * num_agents;

    if (ai == aj) {
        out_fast_gate[idx] = 0u;
        out_light_gate[idx] = 0u;
        out_base_pair[idx] = 0u;
        return;
    }
    int32_t i_flat = b * num_agents + ai;
    int32_t j_flat = b * num_agents + aj;
    if (live_in[i_flat] == 0u || live_in[j_flat] == 0u) {
        out_fast_gate[idx] = 0u;
        out_light_gate[idx] = 0u;
        out_base_pair[idx] = 0u;
        return;
    }

    bool area_vis = true;
    if (sight_mode != 0) {
        int32_t a_i = area_idx[i_flat];
        int32_t a_j = area_idx[j_flat];
        if (a_i < 0 || a_i >= area_cap || a_j < 0 || a_j >= area_cap) {
            out_fast_gate[idx] = 0u;
            out_light_gate[idx] = 0u;
            out_base_pair[idx] = 0u;
            return;
        }
        if (sight_mode == 1) {
            area_vis = (sight_u8[a_i * area_cap + a_j] != 0u);
        } else if (sight_mode == 2) {
            area_vis = (sight_u8[(b * area_cap + a_i) * area_cap + a_j] != 0u);
        } else {
            int32_t rect_idx = (rects_batched != 0) ? (b * area_cap + a_j) : a_j;
            const float* r = area_rects + rect_idx * 4;
            float x0 = r[0], y0 = r[1], x1 = r[2], y1 = r[3];
            float last_f = static_cast<float>(sight_grid_g - 1);
            float tx = pos[j_flat * 3 + 0];
            float ty = pos[j_flat * 3 + 1];
            float fx = rintf((tx - x0) / fmaxf(x1 - x0, 1e-3f) * last_f);
            float fy = rintf((ty - y0) / fmaxf(y1 - y0, 1e-3f) * last_f);
            int32_t gx = static_cast<int32_t>(fminf(fmaxf(fx, 0.0f), last_f));
            int32_t gy = static_cast<int32_t>(fminf(fmaxf(fy, 0.0f), last_f));
            int32_t cell = ((a_i * area_cap + a_j) * sight_grid_g + gx) * sight_grid_g + gy;
            if (sight_mode == 4) {
                cell += b * area_cap * area_cap * sight_grid_g * sight_grid_g;
            }
            area_vis = (sight_u8[cell] != 0u);
        }
    }
    if (!area_vis) {
        out_fast_gate[idx] = 0u;
        out_light_gate[idx] = 0u;
        out_base_pair[idx] = 0u;
        return;
    }

    out_base_pair[idx] = 1u;
    out_light_gate[idx] = (need_light_gate != 0 && lane_has_lit[b] != 0u) ? 1u : 0u;

    if (flash_ok[i_flat] == 0u) {
        out_fast_gate[idx] = 0u;
        return;
    }

    float dx = eyes[j_flat * 3 + 0] - eyes[i_flat * 3 + 0];
    float dy = eyes[j_flat * 3 + 1] - eyes[i_flat * 3 + 1];
    float dz = eyes[j_flat * 3 + 2] - eyes[i_flat * 3 + 2];
    float d_sq = dx * dx + dy * dy + dz * dz;

    float r_sq = eff_range_sq;
    if (is_night_map != 0 && has_gear != 0) {
        bool viewer_aided = ((agent_flags[i_flat] & (2u | 8u)) != 0u);
        bool target_lit = false;
        if ((agent_flags[j_flat] & 2u) != 0u) {
            float tyaw = yaw[j_flat] * K_DEG2RAD;
            target_lit = (cosf(tyaw) * (-dx) + sinf(tyaw) * (-dy)) > 0.0f;
        }
        if (viewer_aided || target_lit) {
            r_sq = night_full_range_sq;
        }
    }
    if (d_sq > r_sq) {
        out_fast_gate[idx] = 0u;
        return;
    }

    float yaw_i = yaw[i_flat];
    bool in_fov = true;
    if (isfinite(yaw_i)) {
        float yr = yaw_i * K_DEG2RAD;
        float pr = pitch[i_flat] * K_DEG2RAD;
        float cp = cosf(pr);
        float ahead = dx * (cp * cosf(yr)) + dy * (cp * sinf(yr)) + dz * sinf(pr);
        in_fov = (ahead >= 0.0f) && (ahead * ahead >= d_sq * cos_half_sq);
    }
    out_fast_gate[idx] = in_fov ? 1u : 0u;
}

extern "C" __global__ void cuda_perception_post_kernel(
    // Inputs (19)
    const uint8_t* __restrict__ fast_gate,         // [B*A*A]
    const uint8_t* __restrict__ base_pair,         // [B*A*A]
    const uint8_t* __restrict__ obscured,          // [B*A*A]
    const uint8_t* __restrict__ solid_blk,         // [B*A*A]
    const uint8_t* __restrict__ bvh_blk,           // [B*A*A]
    const float* __restrict__ eyes,                // [B*A, 3]
    const float* __restrict__ yaw,                 // [B*A]
    const float* __restrict__ pitch,               // [B*A]
    const float* __restrict__ target_area_light,   // [B*A]
    const uint8_t* __restrict__ agent_flags,       // [B*A]
    const uint8_t* __restrict__ lane_has_lit,      // [B]
    const uint8_t* __restrict__ active_lanes,      // [B] or [1]
    const uint8_t* __restrict__ held_ok_in,        // [B*A*A]
    const int16_t* __restrict__ held_ttl_in,       // [B*A*A]
    const float* __restrict__ look_roll,           // [B*A*A] or [1]
    const float* __restrict__ agent_pos,           // [B*A, 3]
    const int32_t* __restrict__ cur_tick,          // [B]
    const float* __restrict__ last_pos_in,         // [B*A*A, 3]
    const int32_t* __restrict__ last_tick_in,      // [B*A*A]
    // Outputs (5)
    uint8_t* __restrict__ out_sight,               // [B*A*A]
    uint8_t* __restrict__ out_held_ok,             // [B*A*A]
    int16_t* __restrict__ out_held_ttl,            // [B*A*A]
    float* __restrict__ out_last_pos,              // [B*A*A, 3]
    int32_t* __restrict__ out_last_tick,           // [B*A*A]
    // i32_args (8)
    int32_t total_pairs,
    int32_t num_agents,
    int32_t no_light_glare_miss,
    int32_t look_ticks,
    int32_t enable_low_light,
    int32_t enable_glare,
    int32_t has_gear,
    int32_t has_active_lanes,
    // f32_args (3)
    float full_light,
    float dark_scale,
    float glare_scale
) {
    int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_pairs) return;

    int32_t aa = num_agents * num_agents;
    int32_t b = idx / aa;
    if (has_active_lanes != 0 && active_lanes[b] == 0u) return;

    int32_t rem = idx - b * aa;
    int32_t v = rem / num_agents;
    int32_t t = rem - v * num_agents;
    int32_t a_base = b * num_agents;
    int32_t v_flat = a_base + v;
    int32_t t_flat = a_base + t;

    int16_t dec_ttl = static_cast<int16_t>(held_ttl_in[idx] - 1);
    bool redraw = (dec_ttl <= 0);
    bool obs = (obscured[idx] != 0u);

    bool has_miss;
    bool fresh_ok;
    if (no_light_glare_miss != 0) {
        has_miss = obs;
        fresh_ok = false;
    } else {
        float dark_miss = 0.0f;
        float glare_miss = 0.0f;
        uint8_t vf = agent_flags[v_flat];
        uint8_t tf = agent_flags[t_flat];
        bool lane_lit = (has_gear != 0) && (lane_has_lit[b] != 0u);

        if (enable_low_light != 0) {
            bool shows = false;
            if (has_gear != 0 && v != t && ((tf & (2u | 4u)) != 0u)) {
                float btx, bty, btz;
                p_beam_vec(yaw[t_flat], pitch[t_flat], btx, bty, btz);
                float lx = eyes[v_flat * 3 + 0] - eyes[t_flat * 3 + 0];
                float ly = eyes[v_flat * 3 + 1] - eyes[t_flat * 3 + 1];
                float lz = eyes[v_flat * 3 + 2] - eyes[t_flat * 3 + 2];
                float away = fmaxf(sqrtf(lx * lx + ly * ly + lz * lz), 1e-6f);
                float aimed = (lx * btx + ly * bty + lz * btz) / away;
                if (((tf & 2u) != 0u && aimed >= K_COS_LIGHT_SHOWS) ||
                    ((tf & 4u) != 0u && aimed >= K_COS_LASER_SHOWS)) {
                    shows = true;
                }
            }
            bool revealed = shows || ((tf & 1u) != 0u) || ((vf & 8u) != 0u);
            if (!revealed) {
                float beam_light = 0.0f;
                if (lane_lit) {
                    int32_t pair_base = b * aa;
                    float etx = eyes[t_flat * 3 + 0];
                    float ety = eyes[t_flat * 3 + 1];
                    float etz = eyes[t_flat * 3 + 2];
                    for (int32_t u = 0; u < num_agents; ++u) {
                        int32_t u_flat = a_base + u;
                        if ((agent_flags[u_flat] & 2u) == 0u || u == t) continue;
                        int32_t ut_pair = pair_base + u * num_agents + t;
                        if (base_pair[ut_pair] == 0u || solid_blk[ut_pair] != 0u) continue;
                        float bux, buy, buz;
                        p_beam_vec(yaw[u_flat], pitch[u_flat], bux, buy, buz);
                        float eux = eyes[u_flat * 3 + 0];
                        float euy = eyes[u_flat * 3 + 1];
                        float euz = eyes[u_flat * 3 + 2];
                        if (u == v) {
                            float lx = etx - eux, ly = ety - euy, lz = etz - euz;
                            float away = fmaxf(sqrtf(lx * lx + ly * ly + lz * lz), 1e-6f);
                            float ahead = lx * bux + ly * buy + lz * buz;
                            if (ahead >= K_CONE_COS_HALF * away) {
                                float fade = p_clamp01f((K_CONE_REACH - away) / K_CONE_FADE_SPAN);
                                float cone = fminf(K_CONE_FULL / away, 1.0f) * fade;
                                if (cone > beam_light) beam_light = cone;
                            }
                        } else {
                            float end_d = K_OTHERS_REACH;
                            for (int32_t w = 0; w < num_agents; ++w) {
                                if (w == u) continue;
                                int32_t uw_pair = pair_base + u * num_agents + w;
                                if (base_pair[uw_pair] == 0u || solid_blk[uw_pair] != 0u) continue;
                                int32_t w_flat = a_base + w;
                                float wx = eyes[w_flat * 3 + 0] - eux;
                                float wy = eyes[w_flat * 3 + 1] - euy;
                                float wz = eyes[w_flat * 3 + 2] - euz;
                                float wahead = wx * bux + wy * buy + wz * buz;
                                if (wahead > 0.0f && wahead < end_d) {
                                    float w_d2 = wx * wx + wy * wy + wz * wz;
                                    float beside = sqrtf(fmaxf(w_d2 - wahead * wahead, 0.0f));
                                    if (beside <= K_BODY_HALF_W) {
                                        end_d = wahead;
                                    }
                                }
                            }
                            float sx = eux + end_d * bux;
                            float sy = euy + end_d * buy;
                            float sz = euz + end_d * buz;
                            float ox = etx - sx, oy = ety - sy, oz = etz - sz;
                            float ball = p_clamp01f(1.0f - sqrtf(ox * ox + oy * oy + oz * oz) / K_OTHERS_RADIUS);
                            if (ball > beam_light) beam_light = ball;
                        }
                    }
                }
                float full_safe = fmaxf(full_light, 1e-6f);
                float level = target_area_light[t_flat] + full_safe * beam_light;
                if (enable_glare != 0 && has_gear != 0 && ((tf & 2u) != 0u)) {
                    level += K_GLARE_BEARER_SHARE * full_safe;
                }
                float raw_share = p_clamp01f(1.0f - level / full_safe);
                dark_miss = p_clamp01f(dark_scale * raw_share);
            }
        }

        if (enable_glare != 0 && lane_lit) {
            int32_t pair_base = b * aa;
            float evx = eyes[v_flat * 3 + 0];
            float evy = eyes[v_flat * 3 + 1];
            float evz = eyes[v_flat * 3 + 2];
            float t_xy_x = eyes[t_flat * 3 + 0] - evx;
            float t_xy_y = eyes[t_flat * 3 + 1] - evy;
            float t_norm = sqrtf(t_xy_x * t_xy_x + t_xy_y * t_xy_y);
            float vyaw = yaw[v_flat];
            bool v_finite = isfinite(vyaw);
            float v_cos = v_finite ? cosf(vyaw * K_DEG2RAD) : 1.0f;
            float v_sin = v_finite ? sinf(vyaw * K_DEG2RAD) : 0.0f;
            float prod_ok = 1.0f;
            for (int32_t l = 0; l < num_agents; ++l) {
                if (l == v || l == t) continue;
                int32_t l_flat = a_base + l;
                if ((agent_flags[l_flat] & 2u) == 0u) continue;
                int32_t vl_pair = pair_base + v * num_agents + l;
                if (base_pair[vl_pair] == 0u || solid_blk[vl_pair] != 0u) continue;
                float tlx = eyes[l_flat * 3 + 0] - evx;
                float tly = eyes[l_flat * 3 + 1] - evy;
                float tlz = eyes[l_flat * 3 + 2] - evz;
                float dist = sqrtf(tlx * tlx + tly * tly + tlz * tlz);
                float inv_d = 1.0f / fmaxf(dist, 1e-6f);
                float ux = tlx * inv_d, uy = tly * inv_d, uz = tlz * inv_d;
                bool looking = (!v_finite) || ((ux * v_cos + uy * v_sin) >= K_GLARE_COS_VIEW);
                if (!looking) continue;
                float blx, bly, blz;
                p_beam_vec(yaw[l_flat], pitch[l_flat], blx, bly, blz);
                float aimed = p_clamp01f(-(ux * blx + uy * bly + uz * blz));
                float shape = powf(aimed, K_GLARE_BEAM_POW);
                float dr = dist * K_GLARE_INV_RANGE;
                float near_v = 1.0f / (1.0f + dr * dr);
                float blind = p_clamp01f(glare_scale * shape * near_v);
                float s_norm = sqrtf(tlx * tlx + tly * tly);
                float cos_ang = (t_xy_x * tlx + t_xy_y * tly) / fmaxf(t_norm * s_norm, 1e-6f);
                cos_ang = fminf(fmaxf(cos_ang, -1.0f), 1.0f);
                float off_deg = acosf(cos_ang) * K_RAD2DEG;
                float near_l = p_clamp01f(1.0f - off_deg / K_GLARE_HIDE_CONE);
                prod_ok *= (1.0f - blind * near_l);
            }
            glare_miss = 1.0f - prod_ok;
        }

        float seen_prob = (1.0f - dark_miss) * (1.0f - glare_miss);
        has_miss = obs || (seen_prob < 1.0f);
        float chance = obs ? 0.0f : seen_prob;
        fresh_ok = (look_roll[idx] < chance);
    }

    bool next_ok = has_miss ? (redraw ? fresh_ok : (held_ok_in[idx] != 0u)) : true;
    int16_t next_ttl = has_miss ? (redraw ? static_cast<int16_t>(look_ticks) : dec_ttl) : static_cast<int16_t>(0);

    bool new_sight = (fast_gate[idx] != 0u) && (!obs) && (solid_blk[idx] == 0u) && next_ok && (bvh_blk[idx] == 0u);
    out_sight[idx] = new_sight ? 1u : 0u;
    out_held_ok[idx] = next_ok ? 1u : 0u;
    out_held_ttl[idx] = next_ttl;

    if (new_sight) {
        out_last_pos[idx * 3 + 0] = agent_pos[t_flat * 3 + 0];
        out_last_pos[idx * 3 + 1] = agent_pos[t_flat * 3 + 1];
        out_last_pos[idx * 3 + 2] = agent_pos[t_flat * 3 + 2];
        out_last_tick[idx] = cur_tick[b];
    } else {
        out_last_pos[idx * 3 + 0] = last_pos_in[idx * 3 + 0];
        out_last_pos[idx * 3 + 1] = last_pos_in[idx * 3 + 1];
        out_last_pos[idx * 3 + 2] = last_pos_in[idx * 3 + 2];
        out_last_tick[idx] = last_tick_in[idx];
    }
}
"""

CUDA_PERCEPTION_GLUE_SOURCE: Final[str] = _PERCEPTION_GLUE_HEADER + _PERCEPTION_GLUE_BODY


def _prepare_sight_table_buffers(tables: SimStaticTables) -> tuple[int, int, int, int, jax.Array, jax.Array]:
    st = tables.sight_table
    if st is None:
        return 0, 1, 1, 0, jnp.zeros((1,), dtype=jnp.uint8), jnp.zeros((1,), dtype=jnp.float32)
    area_cap = int(tables.area_centers.shape[-2])
    if st.ndim == 2:
        return 1, area_cap, 1, 0, st.astype(jnp.uint8).reshape(-1), jnp.zeros((1,), dtype=jnp.float32)
    if st.ndim == 3:
        return 2, area_cap, 1, 0, st.astype(jnp.uint8).reshape(-1), jnp.zeros((1,), dtype=jnp.float32)
    grid_g = int(st.shape[-1])
    mode = 3 if st.ndim == 4 else 4
    rects_batched = 1 if tables.area_rects.ndim == 3 else 0
    return (
        mode,
        area_cap,
        grid_g,
        rects_batched,
        st.astype(jnp.uint8).reshape(-1),
        tables.area_rects.astype(jnp.float32).reshape(-1),
    )


def _prepare_area_light_buffers(tables: SimStaticTables) -> tuple[int, int, jax.Array]:
    al = tables.area_light
    if al is None:
        return 0, 1, jnp.zeros((1,), dtype=jnp.float32)
    area_cap = int(al.shape[-1])
    mode = 1 if al.ndim == 1 else 2
    return mode, area_cap, al.astype(jnp.float32).reshape(-1)


def cuda_perception_step_pipeline(  # noqa: PLR0915, PLR0917
    key: jax.Array,
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    cur_tick: jax.Array,
    sight_range: float,
    fov_deg: float,
    smoke_radii: jax.Array,
    fire_radius: float,
    flash_full_ticks: int,
    full_light: float,
    dark_miss_max: float,
    low_light_strength: float,
    glare_scale: float = 1.0,
    gear: GearToggleState | None = None,
    scripted_viewer_mask: jax.Array | None = None,
    active_lanes: jax.Array | None = None,
) -> PerceptionState:
    """Run the full ``step_perception`` pipeline (with or without ``gear``) in ONE ``mapgen_cuda_nvrtc_pipeline`` call.

    Chains ``agent_pre -> pair_pre -> cuda_perception_los_kernel -> post`` back-to-back on
    XLA's active ``CUstream`` with zero XLA glue between stages (ray_ring is preserved for
    optional post-refresh by the caller).
    """
    batch, num_agents = int(agents.pos.shape[0]), int(agents.pos.shape[1])
    total_agents = batch * num_agents
    total_pairs = batch * num_agents * num_agents
    if total_agents == 0:
        return perception

    key_look, key_blind = jax.random.split(key)
    blind_roll = jax.random.uniform(key_blind, (batch, num_agents), dtype=jnp.float32).reshape(total_agents)
    has_gear = gear is not None
    if not has_gear:
        no_light_glare_miss = (not config.enable_low_light) or (tables.area_light is None and full_light >= 1e-6)
    else:
        no_light_glare_miss = (not config.enable_low_light) and (not config.enable_glare)
    look_roll = (
        jnp.zeros((1,), dtype=jnp.float32)
        if no_light_glare_miss
        else jax.random.uniform(key_look, (batch, num_agents, num_agents), dtype=jnp.float32).reshape(total_pairs)
    )

    live_ba = agents.alive & agents.active_mask
    dummy_u8 = jnp.zeros((1,), dtype=jnp.uint8)
    if gear is not None:
        gear_light_u8 = gear.light_on.astype(jnp.uint8).reshape(total_agents)
        gear_laser_u8 = gear.laser_on.astype(jnp.uint8).reshape(total_agents)
        gear_nvg_u8 = gear.nvg_on.astype(jnp.uint8).reshape(total_agents)
        lane_has_lit = jnp.any(live_ba & gear.light_on.astype(jnp.bool_), axis=-1).astype(jnp.uint8)
    else:
        gear_light_u8 = dummy_u8
        gear_laser_u8 = dummy_u8
        gear_nvg_u8 = dummy_u8
        lane_has_lit = jnp.zeros((batch,), dtype=jnp.uint8)

    has_active_lanes = active_lanes is not None
    active_lanes_u8 = (
        jnp.asarray(active_lanes, dtype=jnp.bool_).astype(jnp.uint8).reshape(batch)
        if active_lanes is not None
        else dummy_u8
    )

    sight_mode, area_cap, sight_grid_g, rects_batched, sight_u8, area_rects_f32 = _prepare_sight_table_buffers(tables)
    al_mode, al_cap, area_light_f32 = _prepare_area_light_buffers(tables)
    (
        smoke_pos_flat,
        smoke_r2_flat,
        smoke_act_u8,
        fire_pos_flat,
        fire_act_u8,
        lane_has_smoke,
        lane_has_fire,
        num_smoke,
        num_fire,
    ) = _prepare_obscurant_buffers(world, smoke_radii, batch)
    (
        door_bounds_flat,
        door_blk_u8,
        crate_bounds_flat,
        crate_blk_u8,
        lane_has_door,
        lane_has_crate,
        num_doors,
        doors_batched,
        num_crates,
        crates_batched,
    ) = _prepare_solid_buffers(world, tables, batch)
    (
        foliage_flat,
        num_foliage,
        foliage_batched,
        scripted_u8,
        has_scripted_mask,
        bvh_origin,
        bvh_bmin,
        bvh_bmax,
        bvh_miss_next,
        bvh_leaf_idx,
        bvh_leaf_v0,
        bvh_leaf_e1,
        bvh_leaf_e2,
        num_bvh_nodes,
    ) = _prepare_foliage_and_bvh_buffers(tables, scripted_viewer_mask, batch, num_agents)

    lane_flags = (
        lane_has_smoke.astype(jnp.uint8) * jnp.uint8(_LF_HAS_SMOKE)
        + lane_has_fire.astype(jnp.uint8) * jnp.uint8(_LF_HAS_FIRE)
        + lane_has_door.astype(jnp.uint8) * jnp.uint8(_LF_HAS_DOOR)
        + lane_has_crate.astype(jnp.uint8) * jnp.uint8(_LF_HAS_CRATE)
    )
    if has_active_lanes:
        lane_flags = jnp.where(active_lanes_u8 != jnp.uint8(0), lane_flags, jnp.uint8(0))

    eff_range = sight_range * (_NIGHT_DARK_RANGE_SCALE if config.is_night_map else 1.0)
    night_full_range = sight_range * _NIGHT_LIGHT_SPOT_SCALE
    cos_half_sq = math.cos(math.radians(fov_deg) * 0.5) ** 2
    dark_scale = max(0.0, float(low_light_strength)) * max(0.0, min(1.0, float(dark_miss_max)))
    need_light_gate = 1 if (has_gear and (config.enable_low_light or config.enable_glare)) else 0

    # Unified buffer table: 51 inputs (0..50), 20 outputs (51..70).
    inputs = (
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),  # 0: pos
        agents.yaw.astype(jnp.float32).reshape(total_agents),  # 1: yaw
        agents.pitch.astype(jnp.float32).reshape(total_agents),  # 2: pitch
        agents.stance.astype(jnp.int8).reshape(total_agents),  # 3: stance
        agents.motor.eye_height.astype(jnp.float32).reshape(total_agents),  # 4: eye_height
        agents.motor.lean_offsets.astype(jnp.float32).reshape(total_agents, 3),  # 5: lean_offsets
        live_ba.astype(jnp.uint8).reshape(total_agents),  # 6: live_in
        agents.area_idx.astype(jnp.int32).reshape(total_agents),  # 7: area_idx
        agents.weapon.fire_cooldown.astype(jnp.float32).reshape(total_agents),  # 8: fire_cd
        agents.weapon.suppressed_weapon.astype(jnp.uint8).reshape(total_agents),  # 9: suppressed_w
        agents.weapon.slot.astype(jnp.int8).reshape(total_agents),  # 10: weapon_slot
        perception.blind_ticks.astype(jnp.int16).reshape(total_agents),  # 11: blind_in
        perception.deaf_ticks.astype(jnp.int16).reshape(total_agents),  # 12: deaf_in
        perception.suppression.astype(jnp.float32).reshape(total_agents),  # 13: supp_in
        perception.suppression_hold_timer.astype(jnp.float32).reshape(total_agents),  # 14: hold_in
        perception.deaf_hearing_scale.astype(jnp.float32).reshape(total_agents),  # 15: deaf_scale_in
        blind_roll,  # 16: blind_roll
        area_light_f32,  # 17: area_light
        sight_u8,  # 18: sight_u8
        area_rects_f32,  # 19: area_rects
        lane_flags,  # 20: lane_flags
        smoke_pos_flat,  # 21
        smoke_r2_flat,  # 22
        smoke_act_u8,  # 23
        fire_pos_flat,  # 24
        fire_act_u8,  # 25
        door_bounds_flat,  # 26
        door_blk_u8,  # 27
        crate_bounds_flat,  # 28
        crate_blk_u8,  # 29
        foliage_flat,  # 30
        scripted_u8,  # 31
        bvh_origin,  # 32
        bvh_bmin,  # 33
        bvh_bmax,  # 34
        bvh_miss_next,  # 35
        bvh_leaf_idx,  # 36
        bvh_leaf_v0,  # 37
        bvh_leaf_e1,  # 38
        bvh_leaf_e2,  # 39
        perception.held_look_ok.astype(jnp.uint8).reshape(total_pairs),  # 40: held_ok_in
        perception.held_look_ttl.astype(jnp.int16).reshape(total_pairs),  # 41: held_ttl_in
        look_roll,  # 42: look_roll
        cur_tick.astype(jnp.int32).reshape(batch),  # 43: cur_tick
        perception.last_seen_pos.astype(jnp.float32).reshape(total_pairs, 3),  # 44: last_pos_in
        perception.last_seen_tick.astype(jnp.int32).reshape(total_pairs),  # 45: last_tick_in
        gear_light_u8,  # 46: gear_light
        gear_laser_u8,  # 47: gear_laser
        gear_nvg_u8,  # 48: gear_nvg
        lane_has_lit,  # 49: lane_has_lit
        active_lanes_u8,  # 50: active_lanes
    )
    o = len(inputs)  # 51
    out_specs = (
        jax.ShapeDtypeStruct((total_agents, 3), jnp.float32),  # o+0: out_eyes (scratch)
        jax.ShapeDtypeStruct((total_agents,), jnp.uint8),  # o+1: out_flash_ok (scratch)
        jax.ShapeDtypeStruct((total_agents,), jnp.int16),  # o+2: out_blind
        jax.ShapeDtypeStruct((total_agents,), jnp.int16),  # o+3: out_deaf
        jax.ShapeDtypeStruct((total_agents,), jnp.float32),  # o+4: out_supp
        jax.ShapeDtypeStruct((total_agents,), jnp.float32),  # o+5: out_hold
        jax.ShapeDtypeStruct((total_agents,), jnp.float32),  # o+6: out_deaf_scale
        jax.ShapeDtypeStruct((total_agents,), jnp.float32),  # o+7: out_area_light (scratch)
        jax.ShapeDtypeStruct((total_agents,), jnp.uint8),  # o+8: out_agent_flags (scratch)
        jax.ShapeDtypeStruct((total_pairs,), jnp.uint8),  # o+9: out_fast_gate (scratch)
        jax.ShapeDtypeStruct((total_pairs,), jnp.uint8),  # o+10: out_light_gate (scratch)
        jax.ShapeDtypeStruct((total_pairs,), jnp.uint8),  # o+11: out_base_pair (scratch)
        jax.ShapeDtypeStruct((total_pairs,), jnp.uint8),  # o+12: out_obscured (scratch)
        jax.ShapeDtypeStruct((total_pairs,), jnp.uint8),  # o+13: out_solid (scratch)
        jax.ShapeDtypeStruct((total_pairs,), jnp.uint8),  # o+14: out_bvh (scratch)
        jax.ShapeDtypeStruct((total_pairs,), jnp.uint8),  # o+15: out_sight
        jax.ShapeDtypeStruct((total_pairs,), jnp.uint8),  # o+16: out_held_ok
        jax.ShapeDtypeStruct((total_pairs,), jnp.int16),  # o+17: out_held_ttl
        jax.ShapeDtypeStruct((total_pairs, 3), jnp.float32),  # o+18: out_last_pos
        jax.ShapeDtypeStruct((total_pairs,), jnp.int32),  # o+19: out_last_tick
    )
    agent_grid = (total_agents + _AGENT_BLOCK_SIZE - 1) // _AGENT_BLOCK_SIZE
    pair_grid = (total_pairs + _BLOCK_SIZE - 1) // _BLOCK_SIZE

    stages = (
        CudaPipelineStage(
            source=CUDA_PERCEPTION_GLUE_SOURCE,
            kernel_name=CUDA_PERCEPTION_AGENT_PRE_KERNEL_NAME,
            grid=agent_grid,
            block=_AGENT_BLOCK_SIZE,
            buf_indices=(
                0,
                1,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                46,
                47,
                48,
                50,
                o + 0,
                o + 1,
                o + 2,
                o + 3,
                o + 4,
                o + 5,
                o + 6,
                o + 7,
                o + 8,
            ),
            i32_args=(
                total_agents,
                num_agents,
                int(flash_full_ticks),
                1 if config.enable_low_light else 0,
                al_mode,
                al_cap,
                1 if has_gear else 0,
                1 if has_active_lanes else 0,
            ),
            f32_args=(float(config.dt), float(DECAY_PER_SECOND), float(full_light)),
        ),
        CudaPipelineStage(
            source=CUDA_PERCEPTION_GLUE_SOURCE,
            kernel_name=CUDA_PERCEPTION_PAIR_PRE_KERNEL_NAME,
            grid=pair_grid,
            block=_BLOCK_SIZE,
            buf_indices=(o + 0, 0, 1, 2, 6, o + 1, 7, 18, 19, o + 8, 49, 50, o + 9, o + 10, o + 11),
            i32_args=(
                total_pairs,
                num_agents,
                sight_mode,
                area_cap,
                sight_grid_g,
                rects_batched,
                1 if config.is_night_map else 0,
                1 if has_gear else 0,
                need_light_gate,
                1 if has_active_lanes else 0,
            ),
            f32_args=(float(eff_range * eff_range), float(night_full_range * night_full_range), float(cos_half_sq)),
        ),
        CudaPipelineStage(
            source=CUDA_PERCEPTION_LOS_SOURCE,
            kernel_name=CUDA_PERCEPTION_LOS_KERNEL_NAME,
            grid=pair_grid,
            block=_BLOCK_SIZE,
            buf_indices=(
                o + 0,
                0,
                o + 9,
                o + 10,
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                27,
                28,
                29,
                30,
                31,
                32,
                33,
                34,
                35,
                36,
                37,
                38,
                39,
                o + 12,
                o + 13,
                o + 14,
            ),
            i32_args=(
                total_pairs,
                num_agents,
                num_smoke,
                num_fire,
                num_doors,
                doors_batched,
                num_crates,
                crates_batched,
                num_foliage,
                foliage_batched,
                has_scripted_mask,
                num_bvh_nodes,
            ),
            f32_args=(
                float(fire_radius * fire_radius),
                float(FLAME_HEIGHT),
                float(FOLIAGE_SCRIPTED_RANGE * FOLIAGE_SCRIPTED_RANGE),
            ),
        ),
        CudaPipelineStage(
            source=CUDA_PERCEPTION_GLUE_SOURCE,
            kernel_name=CUDA_PERCEPTION_POST_KERNEL_NAME,
            grid=pair_grid,
            block=_BLOCK_SIZE,
            buf_indices=(
                o + 9,
                o + 11,
                o + 12,
                o + 13,
                o + 14,
                o + 0,
                1,
                2,
                o + 7,
                o + 8,
                49,
                50,
                40,
                41,
                42,
                0,
                43,
                44,
                45,
                o + 15,
                o + 16,
                o + 17,
                o + 18,
                o + 19,
            ),
            i32_args=(
                total_pairs,
                num_agents,
                1 if no_light_glare_miss else 0,
                int(LOOK_TICKS),
                1 if config.enable_low_light else 0,
                1 if config.enable_glare else 0,
                1 if has_gear else 0,
                1 if has_active_lanes else 0,
            ),
            f32_args=(float(full_light), dark_scale, float(glare_scale)),
        ),
    )
    # Alias in-place PerceptionState buffers (exact shape+dtype matches) for zero-copy updates.
    aliases = {
        11: 2,  # blind_ticks
        12: 3,  # deaf_ticks
        13: 4,  # suppression
        14: 5,  # suppression_hold_timer
        15: 6,  # deaf_hearing_scale
        40: 16,  # held_look_ok
        41: 17,  # held_look_ttl
        44: 18,  # last_seen_pos
        45: 19,  # last_seen_tick
    }
    launcher = make_cuda_ffi_pipeline(stages, out_specs, input_output_aliases=aliases)
    outs = launcher(*inputs)

    ba = (batch, num_agents)
    baa = (batch, num_agents, num_agents)
    return PerceptionState(
        sight_matrix=(outs[15] != jnp.uint8(0)).reshape(baa),
        held_look_ok=(outs[16] != jnp.uint8(0)).reshape(baa),
        held_look_ttl=outs[17].reshape(baa),
        last_seen_pos=outs[18].reshape(*baa, 3),
        last_seen_tick=outs[19].reshape(baa),
        ray_ring=perception.ray_ring.astype(jnp.float32),
        blind_ticks=outs[2].reshape(ba),
        deaf_ticks=outs[3].reshape(ba),
        suppression=outs[4].reshape(ba),
        suppression_hold_timer=outs[5].reshape(ba),
        deaf_hearing_scale=outs[6].reshape(ba),
    )


__all__ = [
    "CUDA_PERCEPTION_AGENT_PRE_KERNEL_NAME",
    "CUDA_PERCEPTION_GLUE_SOURCE",
    "CUDA_PERCEPTION_LOS_KERNEL_NAME",
    "CUDA_PERCEPTION_LOS_SOURCE",
    "CUDA_PERCEPTION_PAIR_PRE_KERNEL_NAME",
    "CUDA_PERCEPTION_POST_KERNEL_NAME",
    "cuda_perception_los",
    "cuda_perception_step_pipeline",
]
