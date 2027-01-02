"""Native CUDA C++ (NVRTC + CUDA Driver API) accelerator for hull-link construction and walks.

Zero extra Python dependencies: loads ``libcuda.so.1`` and ``libnvrtc.so*`` (CUDA-version-agnostic) via
``ctypes``, compiles the CUDA C++ kernels via NVRTC with on-disk PTX caching keyed by SHA-256 of source,
device compute capability, and NVRTC version, and coexists safely with JAX's primary CUDA context.

Gracefully returns ``False`` from ``cuda_hull_links_available()`` on CPU-only machines or when disabled via
``MAPGEN_SIM_DEVICE=cpu`` / ``MAPGEN_CUDA_HULL_LINKS=0``.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import logging
import math
import os
import re
import sys
import tempfile
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import _INSIDE_DIRECTIONS, CollisionMesh
from mapgen.sim._gpu_lock import JAX_DEVICE_LOCK
from mapgen.sim._hullfield_build import (
    _WALL_EDGE,
    CELL,
    LAYERS,
    FieldHits,
    MeshTriangles,
    SheetWalls,
    _area_distance,
    _begun,
    _faces,
    _fill_layers,
    _grid,
    _hit_order,
    _left_inside,
    _may_widen,
    _non_wall_index,
    _open_undersides,
    _upright_sheet_index,
)

logger = logging.getLogger(__name__)

_SIM_DEVICE_ENV: Final = "MAPGEN_SIM_DEVICE"
_CUDA_ENABLE_ENV: Final = "MAPGEN_CUDA_HULL_LINKS"
_CUDA_CACHE_ENV: Final = "MAPGEN_CUDA_CACHE_DIR"
_NVRTC_PATH_ENV: Final = "MAPGEN_NVRTC_PATH"

_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: Final = 75
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: Final = 76
_CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED: Final = 115
_CU_STREAM_NON_BLOCKING: Final = 1
_BLOCK_SIZE: Final = 256
_SCAN_BLOCK: Final = 256

# ---------------------------------------------------------------------------
# CUDA C++ kernel source (zero external #include dependencies for NVRTC)
# ---------------------------------------------------------------------------

_CUDA_SOURCE: Final = r"""
#define HULL_HALF_WIDTH 17.0f
#define HULL_HALF_WIDTH_D 17.0
#define STANCE_STAND    75.0f
#define STANCE_PRONE    24.0
#define STANCE_CROUCH_CLR_D 49.03125
#define STEP_HEIGHT     18.0f
#define STEP_HEIGHT_D   18.0
#define PAD_D           64.0
#define CLEARANCE       0.03125f
#define LAYERS          4
#define MAX_CHOSEN_FLOORS 64
#define CELL_F          8.0f
#define STRIDE_F        4.0f
#define FATAL_DROP_F    324.0f
#define FREE_SLACK_F    1e-2f
#define OPEN_D          1e4
#define SAME_D          1.0
#define EDGE_D          1e-6
#define WALL_EDGE_D     0.002
#define EDGE_GAP_D      0.01
#define TOUCHING_D      0.01
#define MOST_TOUCHING   16

__device__ __forceinline__ float f_pos_inf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ float f_neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ double d_pos_inf() { return __longlong_as_double(0x7ff0000000000000LL); }
__device__ __forceinline__ double d_neg_inf() { return __longlong_as_double(0xfff0000000000000LL); }
__device__ __forceinline__ bool f_is_finite(float x) { return (x == x) && (x != f_pos_inf()) && (x != f_neg_inf()); }
__device__ __forceinline__ bool d_is_finite(double x) { return (x == x) && (x != d_pos_inf()) && (x != d_neg_inf()); }

// ---------------------------------------------------------------------------
// 1. Exclusive Prefix Sum (int32)
// ---------------------------------------------------------------------------

extern "C" __global__ void scan_block_i32(
    const int* __restrict__ in_arr,
    int* __restrict__ out_arr,
    int* __restrict__ block_sums,
    int n
) {
    __shared__ int smem[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * 256 + tid;
    int val = (gid < n) ? in_arr[gid] : 0;
    smem[tid] = val;
    __syncthreads();

    // Up-sweep
    for (int offset = 1; offset < 256; offset <<= 1) {
        int idx = (tid + 1) * (offset << 1) - 1;
        if (idx < 256) {
            smem[idx] += smem[idx - offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (block_sums != nullptr) {
            block_sums[blockIdx.x] = smem[255];
        }
        smem[255] = 0;
    }
    __syncthreads();

    // Down-sweep
    for (int offset = 128; offset >= 1; offset >>= 1) {
        int idx = (tid + 1) * (offset << 1) - 1;
        if (idx < 256) {
            int t = smem[idx - offset];
            smem[idx - offset] = smem[idx];
            smem[idx] += t;
        }
        __syncthreads();
    }

    if (gid < n) {
        out_arr[gid] = smem[tid];
    }
    if (gid == n - 1 && block_sums == nullptr) {
        out_arr[n] = smem[tid] + val;
    }
}

extern "C" __global__ void scan_add_block_i32(
    int* __restrict__ out_arr,
    const int* __restrict__ block_offsets,
    const int* __restrict__ in_arr,
    int n
) {
    int gid = blockIdx.x * 256 + threadIdx.x;
    if (gid >= n) return;
    int v = out_arr[gid] + block_offsets[blockIdx.x];
    out_arr[gid] = v;
    if (gid == n - 1) {
        out_arr[n] = v + in_arr[gid];
    }
}

// ---------------------------------------------------------------------------
// 2. Karras 2012 Parallel LBVH Construction & float64 Inside-Solid Raytrace
// ---------------------------------------------------------------------------

__device__ __forceinline__ int common_prefix(
    const unsigned long long* __restrict__ keys, int n, int i, int j
) {
    if (j < 0 || j >= n) return -1;
    unsigned long long ki = keys[i];
    unsigned long long kj = keys[j];
    if (ki == kj) return 64 + __clz(i ^ j);
    return __clzll(ki ^ kj);
}

extern "C" __global__ void lbvh_build_topology(
    const unsigned long long* __restrict__ keys,
    int* __restrict__ left_child,
    int* __restrict__ right_child,
    int* __restrict__ parent,
    int* __restrict__ leaf_parent,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n - 1) return;

    int d = (common_prefix(keys, n, i, i + 1) - common_prefix(keys, n, i, i - 1)) >= 0 ? 1 : -1;
    int delta_min = common_prefix(keys, n, i, i - d);
    int lmax = 2;
    while (common_prefix(keys, n, i, i + lmax * d) > delta_min) {
        lmax <<= 1;
    }
    int l = 0;
    for (int t = lmax >> 1; t >= 1; t >>= 1) {
        if (common_prefix(keys, n, i, i + (l + t) * d) > delta_min) {
            l += t;
        }
    }
    int j = i + l * d;
    int delta_node = common_prefix(keys, n, i, j);
    int s = 0;
    int div = 2;
    while (true) {
        int t = (l + div - 1) / div;
        if (common_prefix(keys, n, i, i + (s + t) * d) > delta_node) {
            s += t;
        }
        if (t <= 1) break;
        div <<= 1;
    }
    int gamma = i + s * d + (d < 0 ? -1 : 0);
    int first = (i < j) ? i : j;
    int last = (i < j) ? j : i;

    int lc, rc;
    if (first == gamma) {
        lc = -(gamma + 1);
        leaf_parent[gamma] = i;
    } else {
        lc = gamma;
        parent[gamma] = i;
    }
    if (last == gamma + 1) {
        rc = -(gamma + 2);
        leaf_parent[gamma + 1] = i;
    } else {
        rc = gamma + 1;
        parent[gamma + 1] = i;
    }
    left_child[i] = lc;
    right_child[i] = rc;
    if (i == 0) {
        parent[0] = -1;
    }
}

extern "C" __global__ void lbvh_fit_aabbs(
    const int* __restrict__ left_child,
    const int* __restrict__ right_child,
    const int* __restrict__ parent,
    const int* __restrict__ leaf_parent,
    const double* __restrict__ tri_lo,
    const double* __restrict__ tri_hi,
    double* __restrict__ node_lo,
    double* __restrict__ node_hi,
    int* __restrict__ visited,
    int n
) {
    int leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= n) return;
    int curr = leaf_parent[leaf];
    while (curr >= 0) {
        __threadfence();
        if (atomicExch(&visited[curr], 1) == 0) {
            return;
        }
        int lc = left_child[curr];
        int rc = right_child[curr];
        const double* l_lo = (lc < 0) ? &tri_lo[(-lc - 1) * 3] : &node_lo[lc * 3];
        const double* l_hi = (lc < 0) ? &tri_hi[(-lc - 1) * 3] : &node_hi[lc * 3];
        const double* r_lo = (rc < 0) ? &tri_lo[(-rc - 1) * 3] : &node_lo[rc * 3];
        const double* r_hi = (rc < 0) ? &tri_hi[(-rc - 1) * 3] : &node_hi[rc * 3];
        node_lo[curr * 3 + 0] = fmin(l_lo[0], r_lo[0]);
        node_lo[curr * 3 + 1] = fmin(l_lo[1], r_lo[1]);
        node_lo[curr * 3 + 2] = fmin(l_lo[2], r_lo[2]);
        node_hi[curr * 3 + 0] = fmax(l_hi[0], r_hi[0]);
        node_hi[curr * 3 + 1] = fmax(l_hi[1], r_hi[1]);
        node_hi[curr * 3 + 2] = fmax(l_hi[2], r_hi[2]);
        curr = parent[curr];
    }
}

__device__ __forceinline__ bool ray_aabb_hit(
    double ox, double oy, double oz,
    double idx, double idy, double idz,
    const double* lo, const double* hi,
    double t_max_cur
) {
    double tx0 = (lo[0] - ox) * idx;
    double tx1 = (hi[0] - ox) * idx;
    double tmin = fmin(tx0, tx1);
    double tmax = fmax(tx0, tx1);

    double ty0 = (lo[1] - oy) * idy;
    double ty1 = (hi[1] - oy) * idy;
    tmin = fmax(tmin, fmin(ty0, ty1));
    tmax = fmin(tmax, fmax(ty0, ty1));

    double tz0 = (lo[2] - oz) * idz;
    double tz1 = (hi[2] - oz) * idz;
    tmin = fmax(tmin, fmin(tz0, tz1));
    tmax = fmin(tmax, fmax(tz0, tz1));

    return (tmax >= 0.0) && (tmin <= tmax) && (tmin <= t_max_cur);
}

__device__ __forceinline__ void test_leaf_tri(
    int tri_idx,
    const double* __restrict__ tri_v,
    const unsigned char* __restrict__ tri_own,
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double& out_t, unsigned char& out_own,
    double& into_t
) {
    const double* v = &tri_v[tri_idx * 9];
    double e1x = v[3] - v[0], e1y = v[4] - v[1], e1z = v[5] - v[2];
    double e2x = v[6] - v[0], e2y = v[7] - v[1], e2z = v[8] - v[2];
    double px = dy * e2z - dz * e2y;
    double py = dz * e2x - dx * e2z;
    double pz = dx * e2y - dy * e2x;
    double det = e1x * px + e1y * py + e1z * pz;
    if (fabs(det) <= 1e-12) return;
    double inv_det = 1.0 / det;
    double tx = ox - v[0], ty = oy - v[1], tz = oz - v[2];
    double u = (tx * px + ty * py + tz * pz) * inv_det;
    if (u < -1e-9 || u > 1.0 + 1e-9) return;
    double qx = ty * e1z - tz * e1y;
    double qy = tz * e1x - tx * e1z;
    double qz = tx * e1y - ty * e1x;
    double vv = (dx * qx + dy * qy + dz * qz) * inv_det;
    if (vv < -1e-9 || u + vv > 1.0 + 1e-9) return;
    double t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
    if (t < 0.0) return;
    // normal = cross(e1, e2); along = dot(dir, normal) = -det
    double along = -det;
    if (along > 0.0) {
        if (t < out_t) {
            out_t = t;
            out_own = tri_own[tri_idx];
        }
    } else if (along < 0.0) {
        if (t < into_t) {
            into_t = t;
        }
    }
}

__device__ __forceinline__ void trace_bvh_both_sides(
    const int* __restrict__ left_child,
    const int* __restrict__ right_child,
    const double* __restrict__ node_lo,
    const double* __restrict__ node_hi,
    const double* __restrict__ tri_lo,
    const double* __restrict__ tri_hi,
    const double* __restrict__ tri_v,
    const unsigned char* __restrict__ tri_own,
    int n_tris,
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double& out_t, unsigned char& out_own,
    double& into_t
) {
    out_t = d_pos_inf();
    into_t = d_pos_inf();
    out_own = 0;
    if (n_tris == 0) return;
    if (n_tris == 1) {
        test_leaf_tri(0, tri_v, tri_own, ox, oy, oz, dx, dy, dz, out_t, out_own, into_t);
        return;
    }
    double idx = 1.0 / dx, idy = 1.0 / dy, idz = 1.0 / dz;
    int stack[128];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int node = stack[--sp];
        double bound = fmax(out_t, into_t);
        if (!ray_aabb_hit(ox, oy, oz, idx, idy, idz, &node_lo[node * 3], &node_hi[node * 3], bound)) {
            continue;
        }
        int lc = left_child[node];
        int rc = right_child[node];
        if (lc < 0) {
            int li = -lc - 1;
            if (ray_aabb_hit(ox, oy, oz, idx, idy, idz, &tri_lo[li * 3], &tri_hi[li * 3], fmax(out_t, into_t))) {
                test_leaf_tri(li, tri_v, tri_own, ox, oy, oz, dx, dy, dz, out_t, out_own, into_t);
            }
        } else if (sp < 128) {
            stack[sp++] = lc;
        }
        if (rc < 0) {
            int ri = -rc - 1;
            if (ray_aabb_hit(ox, oy, oz, idx, idy, idz, &tri_lo[ri * 3], &tri_hi[ri * 3], fmax(out_t, into_t))) {
                test_leaf_tri(ri, tri_v, tri_own, ox, oy, oz, dx, dy, dz, out_t, out_own, into_t);
            }
        } else if (sp < 128) {
            stack[sp++] = rc;
        }
    }
}

__device__ __forceinline__ int find_box_for_cell(
    const int* __restrict__ box_cell_offsets, int n_boxes, int g_ray
) {
    int lo = 0, hi = n_boxes - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (box_cell_offsets[mid] <= g_ray) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

extern "C" __global__ void inside_solid_grids(
    const int* __restrict__ left_child,
    const int* __restrict__ right_child,
    const double* __restrict__ node_lo,
    const double* __restrict__ node_hi,
    const double* __restrict__ tri_lo,
    const double* __restrict__ tri_hi,
    const double* __restrict__ tri_v,
    const unsigned char* __restrict__ tri_own,
    int n_tris,
    double root_lo_x, double root_lo_y, double root_lo_z,
    double root_hi_x, double root_hi_y, double root_hi_z,
    double d0x, double d0y, double d0z,
    double d1x, double d1y, double d1z,
    const double* __restrict__ box_origins,
    const int* __restrict__ box_nys,
    const double* __restrict__ box_z_hi,
    const int* __restrict__ box_cell_offsets,
    int n_boxes,
    double cell,
    unsigned char* __restrict__ inside_flags,
    unsigned char bit_mask,
    int total_cells
) {
    int g_ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_ray >= total_cells || n_tris <= 0) return;

    int b = find_box_for_cell(box_cell_offsets, n_boxes, g_ray);
    int local = g_ray - box_cell_offsets[b];
    int ny = box_nys[b];
    int ix = local / ny;
    int iy = local - ix * ny;
    double px = box_origins[b * 2 + 0] + ix * cell;
    double py = box_origins[b * 2 + 1] + iy * cell;
    double pz = box_z_hi[b];

    if (px < root_lo_x - TOUCHING_D || px > root_hi_x + TOUCHING_D ||
        py < root_lo_y - TOUCHING_D || py > root_hi_y + TOUCHING_D ||
        pz < root_lo_z - TOUCHING_D || pz > root_hi_z + TOUCHING_D) {
        return;
    }

    double dirs[2][3] = {{d0x, d0y, d0z}, {d1x, d1y, d1z}};
    unsigned char first_own = 0;
    bool all_inside = true;

    for (int dn = 0; dn < 2; ++dn) {
        double ox = px, oy = py, oz = pz;
        double dx = dirs[dn][0], dy = dirs[dn][1], dz = dirs[dn][2];
        bool found = false;
        unsigned char found_own = 0;
        bool gave_up = false;
        for (int step = 0; step < MOST_TOUCHING; ++step) {
            double out_t, into_t;
            unsigned char out_own;
            trace_bvh_both_sides(
                left_child, right_child, node_lo, node_hi,
                tri_lo, tri_hi, tri_v, tri_own, n_tris,
                ox, oy, oz, dx, dy, dz, out_t, out_own, into_t
            );
            bool touches = (out_t <= into_t + TOUCHING_D) && (into_t <= out_t + TOUCHING_D) && d_is_finite(out_t);
            bool inside = (out_t < into_t - TOUCHING_D);
            if (inside) {
                if (!found) {
                    found = true;
                    found_own = out_own;
                }
                break;
            } else if (touches) {
                if (!found) {
                    found = true;
                    found_own = out_own;
                }
                double adv = out_t + 2.0 * TOUCHING_D;
                ox += adv * dx;
                oy += adv * dy;
                oz += adv * dz;
                if (step == MOST_TOUCHING - 1) {
                    gave_up = true;
                }
            } else {
                found = false;
                break;
            }
        }
        if (gave_up || !found) {
            all_inside = false;
            break;
        }
        if (dn == 0) {
            first_own = found_own;
        }
    }

    if (all_inside && first_own) {
        inside_flags[g_ray] |= bit_mask;
    }
}

// ---------------------------------------------------------------------------
// 3. Vertical Triangle Rasterization (exact float64)
// ---------------------------------------------------------------------------

extern "C" __global__ void filter_nw_tris(
    const double* __restrict__ nw_lo,
    const double* __restrict__ nw_hi,
    const double* __restrict__ nw_tri,
    int n_nw,
    const double* __restrict__ box_bounds,
    const double* __restrict__ box_zspan,
    int n_boxes,
    double u_lo_x,
    double u_lo_y,
    double u_lo_z,
    double u_hi_x,
    double u_hi_y,
    double u_hi_z,
    int* __restrict__ out_box,
    int* __restrict__ out_tri,
    int* __restrict__ d_count
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_nw) return;

    double lx = nw_lo[t * 3 + 0], ly = nw_lo[t * 3 + 1], lz = nw_lo[t * 3 + 2];
    double hx = nw_hi[t * 3 + 0], hy = nw_hi[t * 3 + 1], hz = nw_hi[t * 3 + 2];
    if (hx < u_lo_x || lx > u_hi_x || hy < u_lo_y || ly > u_hi_y || hz < u_lo_z || lz > u_hi_z) return;

    const double* v = &nw_tri[t * 9];
    double v0x = v[6] - v[0], v0y = v[7] - v[1];
    double v1x = v[3] - v[0], v1y = v[4] - v[1];
    if (fabs(v0x * v1y - v1x * v0y) <= 1e-9) return;

    int local_cnt = 0;
    for (int b = 0; b < n_boxes; ++b) {
        if (hx >= box_bounds[b * 4 + 0] && lx <= box_bounds[b * 4 + 2] &&
            hy >= box_bounds[b * 4 + 1] && ly <= box_bounds[b * 4 + 3] &&
            hz >= box_zspan[b * 2 + 0]  && lz <= box_zspan[b * 2 + 1]) {
            ++local_cnt;
        }
    }
    if (local_cnt == 0) return;
    int pos = atomicAdd(d_count, local_cnt);
    if (out_box != nullptr) {
        for (int b = 0; b < n_boxes; ++b) {
            if (hx >= box_bounds[b * 4 + 0] && lx <= box_bounds[b * 4 + 2] &&
                hy >= box_bounds[b * 4 + 1] && ly <= box_bounds[b * 4 + 3] &&
                hz >= box_zspan[b * 2 + 0]  && lz <= box_zspan[b * 2 + 1]) {
                out_box[pos] = b;
                out_tri[pos] = t;
                ++pos;
            }
        }
    }
}

extern "C" __global__ void vertical_hits_pass(
    const int* __restrict__ pair_box,
    const int* __restrict__ pair_tri,
    int n_pairs,
    const double* __restrict__ nw_tri,
    const double* __restrict__ nw_lo,
    const double* __restrict__ nw_hi,
    const double* __restrict__ nw_thin_margin,
    const unsigned char* __restrict__ nw_flags,
    const double* __restrict__ box_origins,
    const int* __restrict__ box_nxs,
    const int* __restrict__ box_nys,
    const double* __restrict__ box_z_hi,
    const int* __restrict__ box_cell_offsets,
    double cell,
    int is_scatter,
    int* __restrict__ ray_counts,
    int* __restrict__ ray_entered,
    const int* __restrict__ ray_offsets,
    int* __restrict__ ray_cursor,
    double* __restrict__ hit_z,
    int* __restrict__ hit_face,
    unsigned char* __restrict__ hit_meta
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;

    int b = pair_box[p];
    int t = pair_tri[p];
    unsigned char flags = nw_flags[t];
    bool may_widen = (flags & 1) != 0;
    bool thin_face = (flags & 2) != 0;
    bool walkable  = (flags & 4) != 0;
    int crossing   = ((int)((flags >> 3) & 3)) - 1;  // -1, 0, +1

    double lx = nw_lo[t * 3 + 0], ly = nw_lo[t * 3 + 1];
    double hx = nw_hi[t * 3 + 0], hy = nw_hi[t * 3 + 1];
    double tmx = nw_thin_margin[t * 2 + 0];
    double tmy = nw_thin_margin[t * 2 + 1];
    double mx = may_widen ? tmx : 0.0;
    double my = may_widen ? tmy : 0.0;

    double ox = box_origins[b * 2 + 0];
    double oy = box_origins[b * 2 + 1];
    int nx = box_nxs[b];
    int ny = box_nys[b];
    int base_cell = box_cell_offsets[b];
    double z_top_thresh = box_z_hi[b] - WALL_EDGE_D;

    int lo_i = (int)floor((lx - mx - ox) / cell);
    int hi_i = (int)floor((hx + mx - ox) / cell);
    int lo_j = (int)floor((ly - my - oy) / cell);
    int hi_j = (int)floor((hy + my - oy) / cell);
    if (lo_i < 0) lo_i = 0;
    if (lo_j < 0) lo_j = 0;
    if (hi_i >= nx) hi_i = nx - 1;
    if (hi_j >= ny) hi_j = ny - 1;
    if (lo_i > hi_i || lo_j > hi_j) return;

    const double* v = &nw_tri[t * 9];
    double ax = v[0], ay = v[1], az = v[2];
    double v0x = v[6] - ax, v0y = v[7] - ay, v0z = v[8] - az;
    double v1x = v[3] - ax, v1y = v[4] - ay, v1z = v[5] - az;
    double den = v0x * v1y - v1x * v0y;
    if (fabs(den) <= 1e-9) return;

    for (int i = lo_i; i <= hi_i; ++i) {
        double px = ox + i * cell;
        double v2x = px - ax;
        for (int j = lo_j; j <= hi_j; ++j) {
            double py = oy + j * cell;
            double v2y = py - ay;
            double u = (v2x * v1y - v1x * v2y) / den;
            double vv = (v0x * v2y - v2x * v0y) / den;
            bool hit = (u >= -1e-9) && (vv >= -1e-9) && (u + vv <= 1.0 + 1e-9);
            if (!hit && thin_face) {
                if (px >= lx - tmx && px <= hx + tmx && py >= ly - tmy && py <= hy + tmy) {
                    hit = true;
                }
            }
            if (!hit) continue;
            double z = rint((az + u * v0z + vv * v1z) * 1e6) / 1e6;
            int g_ray = base_cell + i * ny + j;
            if (!is_scatter) {
                atomicAdd(&ray_counts[g_ray], 1);
                if (z > z_top_thresh && crossing != 0) {
                    atomicAdd(&ray_entered[g_ray], crossing);
                }
            } else {
                bool within = (!thin_face) && (u > EDGE_D) && (vv > EDGE_D) && (u + vv < 1.0 - EDGE_D);
                int slot = ray_offsets[g_ray] + atomicAdd(&ray_cursor[g_ray], 1);
                hit_z[slot] = z;
                hit_face[slot] = t;
                unsigned char meta = (unsigned char)((crossing + 1) | (walkable ? 4 : 0) | (within ? 8 : 0));
                hit_meta[slot] = meta;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Upright Displacement Sheets (exact float64 _heights_in_cells + _joined_walls)
// ---------------------------------------------------------------------------

extern "C" __global__ void filter_sh_tris(
    const double* __restrict__ sh_lo,
    const double* __restrict__ sh_hi,
    int n_sh,
    const double* __restrict__ box_bounds,
    double half_cell,
    int n_boxes,
    int* __restrict__ out_box,
    int* __restrict__ out_sh,
    int* __restrict__ d_count
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_sh) return;
    double lx = sh_lo[s * 2 + 0], ly = sh_lo[s * 2 + 1];
    double hx = sh_hi[s * 2 + 0], hy = sh_hi[s * 2 + 1];
    for (int b = 0; b < n_boxes; ++b) {
        if (hx >= box_bounds[b * 4 + 0] - half_cell && lx <= box_bounds[b * 4 + 2] + half_cell &&
            hy >= box_bounds[b * 4 + 1] - half_cell && ly <= box_bounds[b * 4 + 3] + half_cell) {
            int pos = atomicAdd(d_count, 1);
            if (out_box != nullptr) {
                out_box[pos] = b;
                out_sh[pos] = s;
            }
        }
    }
}

__device__ __forceinline__ void heights_in_cell_one(
    const double* v, double mx, double my, double half, double& out_low, double& out_high
) {
    double low = d_pos_inf();
    double high = d_neg_inf();
    double reach = half + 1e-6;

    auto take = [&](double x, double y, double z, bool real) {
        if (real && fabs(x - mx) <= reach && fabs(y - my) <= reach) {
            if (z < low) low = z;
            if (z > high) high = z;
        }
    };

    for (int k = 0; k < 3; ++k) {
        int kn = (k + 1) % 3;
        double ax = v[k * 3 + 0], ay = v[k * 3 + 1], az = v[k * 3 + 2];
        double bx = v[kn * 3 + 0], by = v[kn * 3 + 1], bz = v[kn * 3 + 2];
        take(ax, ay, az, true);
        double rx = bx - ax;
        if (fabs(rx) > 1e-9) {
            double s0 = (mx - half - ax) / rx;
            if (s0 >= 0.0 && s0 <= 1.0) take(ax + rx * s0, ay + (by - ay) * s0, az + (bz - az) * s0, true);
            double s1 = (mx + half - ax) / rx;
            if (s1 >= 0.0 && s1 <= 1.0) take(ax + rx * s1, ay + (by - ay) * s1, az + (bz - az) * s1, true);
        }
        double ry = by - ay;
        if (fabs(ry) > 1e-9) {
            double s0 = (my - half - ay) / ry;
            if (s0 >= 0.0 && s0 <= 1.0) take(ax + (bx - ax) * s0, ay + ry * s0, az + (bz - az) * s0, true);
            double s1 = (my + half - ay) / ry;
            if (s1 >= 0.0 && s1 <= 1.0) take(ax + (bx - ax) * s1, ay + ry * s1, az + (bz - az) * s1, true);
        }
    }
    double ux = v[3] - v[0], uy = v[4] - v[1], uz = v[5] - v[2];
    double vx = v[6] - v[0], vy = v[7] - v[1], vz = v[8] - v[2];
    double area = ux * vy - uy * vx;
    if (fabs(area) > 1e-9) {
        double dxs[4] = {-half, -half, half, half};
        double dys[4] = {-half, half, -half, half};
        for (int c = 0; c < 4; ++c) {
            double x = mx + dxs[c], y = my + dys[c];
            double wx = x - v[0], wy = y - v[1];
            double s = (wx * vy - wy * vx) / area;
            double tt = (ux * wy - uy * wx) / area;
            if (s >= 0.0 && tt >= 0.0 && s + tt <= 1.0) {
                take(x, y, v[2] + s * uz + tt * vz, true);
            }
        }
    }
    out_low = low;
    out_high = high;
}

extern "C" __global__ void sheet_hits_pass(
    const int* __restrict__ pair_box,
    const int* __restrict__ pair_sh,
    int n_pairs,
    const double* __restrict__ sh_tri,
    const double* __restrict__ sh_lo,
    const double* __restrict__ sh_hi,
    const int* __restrict__ sh_ids,
    const double* __restrict__ box_origins,
    const int* __restrict__ box_nxs,
    const int* __restrict__ box_nys,
    const int* __restrict__ box_cell_offsets,
    double cell,
    int is_scatter,
    int* __restrict__ sh_ray_counts,
    const int* __restrict__ sh_ray_offsets,
    int* __restrict__ sh_ray_cursor,
    double* __restrict__ out_low,
    double* __restrict__ out_high,
    int* __restrict__ out_tid
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    int b = pair_box[p];
    int s = pair_sh[p];
    double half = cell * 0.5;
    double ox = box_origins[b * 2 + 0];
    double oy = box_origins[b * 2 + 1];
    int nx = box_nxs[b];
    int ny = box_nys[b];
    int base_cell = box_cell_offsets[b];

    int i0 = (int)ceil((sh_lo[s * 2 + 0] - half - ox) / cell);
    int i1 = (int)floor((sh_hi[s * 2 + 0] + half - ox) / cell);
    int j0 = (int)ceil((sh_lo[s * 2 + 1] - half - oy) / cell);
    int j1 = (int)floor((sh_hi[s * 2 + 1] + half - oy) / cell);
    if (i0 < 0) i0 = 0;
    if (j0 < 0) j0 = 0;
    if (i1 >= nx) i1 = nx - 1;
    if (j1 >= ny) j1 = ny - 1;
    if (i0 > i1 || j0 > j1) return;

    const double* v = &sh_tri[s * 9];
    int tid_val = sh_ids[s];
    for (int i = i0; i <= i1; ++i) {
        double mx = ox + i * cell;
        for (int j = j0; j <= j1; ++j) {
            double my = oy + j * cell;
            double lo_z, hi_z;
            heights_in_cell_one(v, mx, my, half, lo_z, hi_z);
            if (hi_z < lo_z) continue;
            int g_ray = base_cell + i * ny + j;
            if (!is_scatter) {
                atomicAdd(&sh_ray_counts[g_ray], 1);
            } else {
                int slot = sh_ray_offsets[g_ray] + atomicAdd(&sh_ray_cursor[g_ray], 1);
                out_low[slot] = lo_z;
                out_high[slot] = hi_z;
                out_tid[slot] = tid_val;
            }
        }
    }
}

extern "C" __global__ void sheet_join_walls(
    const int* __restrict__ sh_ray_offsets,
    double* __restrict__ sh_low,
    double* __restrict__ sh_high,
    int* __restrict__ sh_tid,
    const double* __restrict__ box_zspan,
    const int* __restrict__ box_cell_offsets,
    int n_boxes,
    int* __restrict__ sh_joined_counts,
    int total_cells
) {
    int g_ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_ray >= total_cells) return;
    int start = sh_ray_offsets[g_ray];
    int end = sh_ray_offsets[g_ray + 1];
    int n = end - start;
    if (n <= 0) {
        sh_joined_counts[g_ray] = 0;
        return;
    }
    // Insertion sort by (low, tid) ascending
    for (int i = start + 1; i < end; ++i) {
        double kl = sh_low[i], kh = sh_high[i];
        int kt = sh_tid[i];
        int j = i - 1;
        while (j >= start && (sh_low[j] > kl || (sh_low[j] == kl && sh_tid[j] > kt))) {
            sh_low[j + 1] = sh_low[j];
            sh_high[j + 1] = sh_high[j];
            sh_tid[j + 1] = sh_tid[j];
            --j;
        }
        sh_low[j + 1] = kl;
        sh_high[j + 1] = kh;
        sh_tid[j + 1] = kt;
    }
    int b = find_box_for_cell(box_cell_offsets, n_boxes, g_ray);
    double z_lo = box_zspan[b * 2 + 0];
    double z_hi = box_zspan[b * 2 + 1];

    int out_n = 0;
    double cur_lo = sh_low[start];
    double cur_hi = sh_high[start];
    for (int i = start + 1; i < end; ++i) {
        if (sh_low[i] <= cur_hi + SAME_D) {
            if (sh_high[i] > cur_hi) cur_hi = sh_high[i];
        } else {
            if (cur_hi >= z_lo && cur_lo <= z_hi) {
                sh_low[start + out_n] = cur_lo;
                sh_high[start + out_n] = cur_hi;
                ++out_n;
            }
            cur_lo = sh_low[i];
            cur_hi = sh_high[i];
        }
    }
    if (cur_hi >= z_lo && cur_lo <= z_hi) {
        sh_low[start + out_n] = cur_lo;
        sh_high[start + out_n] = cur_hi;
        ++out_n;
    }
    sh_joined_counts[g_ray] = out_n;
}

// ---------------------------------------------------------------------------
// 5. Merge inside-solid + upright-sheet counts & scatter, then Per-Ray Layer Scan
// ---------------------------------------------------------------------------

extern "C" __global__ void add_solid_and_sheet_counts(
    const unsigned char* __restrict__ inside_flags,
    const int* __restrict__ ray_entered,
    const int* __restrict__ sh_joined_counts,
    int* __restrict__ ray_counts,
    unsigned char* __restrict__ is_full,
    int total_cells
) {
    int g_ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_ray >= total_cells) return;
    unsigned char f = inside_flags[g_ray];
    int ent = ray_entered[g_ray];
    int extra = 0;
    unsigned char full = 0;
    if ((f & 1) && ent <= 0) {
        extra += 1;
        full = 1;
    }
    if ((f & 2) && ent <= 1) {
        extra += 1;
    }
    if (sh_joined_counts != nullptr) {
        extra += 2 * sh_joined_counts[g_ray];
    }
    if (extra > 0) {
        ray_counts[g_ray] += extra;
    }
    is_full[g_ray] = full;
}

extern "C" __global__ void scatter_solid_and_sheet_hits(
    const unsigned char* __restrict__ inside_flags,
    const int* __restrict__ ray_entered,
    const int* __restrict__ sh_ray_offsets,
    const int* __restrict__ sh_joined_counts,
    const double* __restrict__ sh_low,
    const double* __restrict__ sh_high,
    const double* __restrict__ box_z_hi,
    const int* __restrict__ box_cell_offsets,
    int n_boxes,
    int face_base,
    const int* __restrict__ ray_offsets,
    int* __restrict__ ray_cursor,
    double* __restrict__ hit_z,
    int* __restrict__ hit_face,
    unsigned char* __restrict__ hit_meta,
    int total_cells
) {
    int g_ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_ray >= total_cells) return;
    unsigned char f = inside_flags[g_ray];
    int ent = ray_entered[g_ray];
    int sh_n = (sh_joined_counts != nullptr) ? sh_joined_counts[g_ray] : 0;
    if (f == 0 && sh_n == 0) return;

    int b = find_box_for_cell(box_cell_offsets, n_boxes, g_ray);
    double top = box_z_hi[b];
    if ((f & 1) && ent <= 0) {
        int slot = ray_offsets[g_ray] + atomicAdd(&ray_cursor[g_ray], 1);
        hit_z[slot] = top + 4.0 * WALL_EDGE_D;
        hit_face[slot] = face_base;
        hit_meta[slot] = (unsigned char)(2 | 8);  // crossing=+1, walkable=0, inner=1
    }
    if ((f & 2) && ent <= 1) {
        int slot = ray_offsets[g_ray] + atomicAdd(&ray_cursor[g_ray], 1);
        hit_z[slot] = top + 2.0 * WALL_EDGE_D;
        hit_face[slot] = face_base + 1;
        hit_meta[slot] = (unsigned char)(2 | 8);  // crossing=+1, walkable=0, inner=1
    }
    if (sh_n > 0) {
        int sh_s = sh_ray_offsets[g_ray];
        for (int k = 0; k < sh_n; ++k) {
            int s_top = ray_offsets[g_ray] + atomicAdd(&ray_cursor[g_ray], 1);
            hit_z[s_top] = sh_high[sh_s + k] + WALL_EDGE_D;
            hit_face[s_top] = face_base + 16 + k;
            hit_meta[s_top] = (unsigned char)(2 | 4 | 8);  // crossing=+1, walkable=1, inner=1

            int s_bot = ray_offsets[g_ray] + atomicAdd(&ray_cursor[g_ray], 1);
            hit_z[s_bot] = sh_low[sh_s + k] - WALL_EDGE_D;
            hit_face[s_bot] = face_base + 16 + sh_n + k;
            hit_meta[s_bot] = (unsigned char)(0 | 8);      // crossing=-1, walkable=0, inner=1
        }
    }
}

__device__ __forceinline__ bool hit_less(
    double z1, int f1, unsigned char m1,
    double z2, int f2, unsigned char m2
) {
    long long q1 = -llrint(z1 * 1000.0);
    long long q2 = -llrint(z2 * 1000.0);
    if (q1 != q2) return q1 < q2;
    int s1 = ((int)(m1 & 3)) - 1;
    int s2 = ((int)(m2 & 3)) - 1;
    if (s1 != s2) return s1 < s2;
    return f1 < f2;
}

__device__ __forceinline__ void sort_ray_hits(
    double* hz, int* hf, unsigned char* hm, int start, int n
) {
    if (n <= 32) {
        for (int i = 1; i < n; ++i) {
            double kz = hz[start + i];
            int kf = hf[start + i];
            unsigned char km = hm[start + i];
            int j = i - 1;
            while (j >= 0 && hit_less(kz, kf, km, hz[start + j], hf[start + j], hm[start + j])) {
                hz[start + j + 1] = hz[start + j];
                hf[start + j + 1] = hf[start + j];
                hm[start + j + 1] = hm[start + j];
                --j;
            }
            hz[start + j + 1] = kz;
            hf[start + j + 1] = kf;
            hm[start + j + 1] = km;
        }
        return;
    }
    // Iterative heapsort (O(n log n) worst case, O(1) stack)
    auto sift_down = [&](int root, int end) {
        while (2 * root + 1 < end) {
            int child = 2 * root + 1;
            if (child + 1 < end && hit_less(
                hz[start + child], hf[start + child], hm[start + child],
                hz[start + child + 1], hf[start + child + 1], hm[start + child + 1])) {
                child += 1;
            }
            if (hit_less(hz[start + root], hf[start + root], hm[start + root],
                         hz[start + child], hf[start + child], hm[start + child])) {
                double tz = hz[start + root]; hz[start + root] = hz[start + child]; hz[start + child] = tz;
                int tf = hf[start + root]; hf[start + root] = hf[start + child]; hf[start + child] = tf;
                unsigned char tm = hm[start + root]; hm[start + root] = hm[start + child]; hm[start + child] = tm;
                root = child;
            } else {
                return;
            }
        }
    };
    for (int i = n / 2 - 1; i >= 0; --i) sift_down(i, n);
    for (int end = n - 1; end > 0; --end) {
        double tz = hz[start]; hz[start] = hz[start + end]; hz[start + end] = tz;
        int tf = hf[start]; hf[start] = hf[start + end]; hf[start + end] = tf;
        unsigned char tm = hm[start]; hm[start] = hm[start + end]; hm[start + end] = tm;
        sift_down(0, end);
    }
}

__device__ __forceinline__ int binary_search_i64_idx(
    const long long* __restrict__ keys, int n, long long target
) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        long long v = keys[mid];
        if (v == target) return mid;
        if (v < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

#define MAX_OPEN_BASE_HITS   128
#define MAX_OPEN_MERGED_HITS 256

__device__ __forceinline__ bool merged_hit_less(
    double z1, int s1, int f1,
    double z2, int s2, int f2
) {
    long long q1 = -llrint(z1 * 1000.0);
    long long q2 = -llrint(z2 * 1000.0);
    if (q1 != q2) return q1 < q2;
    if (s1 != s2) return s1 < s2;
    return f1 < f2;
}

__device__ __forceinline__ void sort_merged_hits(
    double* hz, int* hf, int* hs, unsigned char* hfl, int n
) {
    if (n <= 32) {
        for (int i = 1; i < n; ++i) {
            double kz = hz[i];
            int kf = hf[i];
            int ks = hs[i];
            unsigned char kfl = hfl[i];
            int j = i - 1;
            while (j >= 0 && merged_hit_less(kz, ks, kf, hz[j], hs[j], hf[j])) {
                hz[j + 1] = hz[j];
                hf[j + 1] = hf[j];
                hs[j + 1] = hs[j];
                hfl[j + 1] = hfl[j];
                --j;
            }
            hz[j + 1] = kz;
            hf[j + 1] = kf;
            hs[j + 1] = ks;
            hfl[j + 1] = kfl;
        }
        return;
    }
    auto sift_down = [&](int root, int end) {
        while (2 * root + 1 < end) {
            int child = 2 * root + 1;
            if (child + 1 < end && merged_hit_less(
                hz[child], hs[child], hf[child],
                hz[child + 1], hs[child + 1], hf[child + 1])) {
                child += 1;
            }
            if (merged_hit_less(hz[root], hs[root], hf[root],
                                hz[child], hs[child], hf[child])) {
                double tz = hz[root]; hz[root] = hz[child]; hz[child] = tz;
                int tf = hf[root]; hf[root] = hf[child]; hf[child] = tf;
                int ts = hs[root]; hs[root] = hs[child]; hs[child] = ts;
                unsigned char tfl = hfl[root]; hfl[root] = hfl[child]; hfl[child] = tfl;
                root = child;
            } else {
                return;
            }
        }
    };
    for (int i = n / 2 - 1; i >= 0; --i) sift_down(i, n);
    for (int end = n - 1; end > 0; --end) {
        double tz = hz[0]; hz[0] = hz[end]; hz[end] = tz;
        int tf = hf[0]; hf[0] = hf[end]; hf[end] = tf;
        int ts = hs[0]; hs[0] = hs[end]; hs[end] = ts;
        unsigned char tfl = hfl[0]; hfl[0] = hfl[end]; hfl[end] = tfl;
        sift_down(0, end);
    }
}

__device__ __noinline__ void select_chosen_layers(
    double px,
    double py,
    const double* all_z,
    const double* all_room,
    int found,
    const double* __restrict__ w_lo_x,
    const double* __restrict__ w_hi_x,
    const double* __restrict__ w_lo_y,
    const double* __restrict__ w_hi_y,
    const double* __restrict__ w_z0,
    const double* __restrict__ w_z1,
    const double* __restrict__ w_z2,
    const double* __restrict__ w_z3,
    const int* __restrict__ w_bin_off,
    const int* __restrict__ w_bin_ids,
    double w_gx0,
    double w_gy0,
    double w_inv_bin,
    int w_nbx,
    int w_nby,
    int n_walked,
    float* __restrict__ out_floors,
    float* __restrict__ out_free,
    int g_ray
) {
    double dist[MAX_CHOSEN_FLOORS];
    for (int f = 0; f < found; ++f) {
        dist[f] = d_pos_inf();
    }
    if (n_walked > 0 && w_nbx > 0 && w_nby > 0) {
        int bx = (int)floor((px - w_gx0) * w_inv_bin);
        int by = (int)floor((py - w_gy0) * w_inv_bin);
        if (bx >= 0 && bx < w_nbx && by >= 0 && by < w_nby) {
            int bi = bx * w_nby + by;
            int s0 = w_bin_off[bi];
            int s1 = w_bin_off[bi + 1];
            for (int k = s0; k < s1; ++k) {
                int a = w_bin_ids[k];
                double ox = fmax(fmax(w_lo_x[a] - px, px - w_hi_x[a]) - HULL_HALF_WIDTH_D, 0.0);
                double oy = fmax(fmax(w_lo_y[a] - py, py - w_hi_y[a]) - HULL_HALF_WIDTH_D, 0.0);
                double off = fmax(ox, oy);
                if (off < PAD_D) {
                    double dx = fmax(w_hi_x[a] - w_lo_x[a], 1e-9);
                    double dy = fmax(w_hi_y[a] - w_lo_y[a], 1e-9);
                    double ux = fmin(fmax((px - w_lo_x[a]) / dx, 0.0), 1.0);
                    double uy = fmin(fmax((py - w_lo_y[a]) / dy, 0.0), 1.0);
                    double north = w_z0[a] + (w_z1[a] - w_z0[a]) * ux;
                    double south = w_z3[a] + (w_z2[a] - w_z3[a]) * ux;
                    double height = north + (south - north) * uy;
                    for (int f = 0; f < found; ++f) {
                        if (fabs(all_z[f] - height) <= STEP_HEIGHT_D && off < dist[f]) {
                            dist[f] = off;
                        }
                    }
                }
            }
        }
    }

    double rank[MAX_CHOSEN_FLOORS];
    bool used[MAX_CHOSEN_FLOORS];
    for (int f = 0; f < found; ++f) {
        bool crouch = (all_room[f] >= STANCE_CROUCH_CLR_D);
        double d_clamped = fmin(dist[f], 2.0 * PAD_D);
        rank[f] = (crouch ? 0.0 : (4.0 * PAD_D)) + d_clamped;
        used[f] = false;
    }

    int picked[LAYERS];
    for (int s = 0; s < LAYERS; ++s) {
        int best_f = -1;
        double best_r = d_pos_inf();
        for (int f = 0; f < found; ++f) {
            if (used[f]) continue;
            if (best_f < 0 || rank[f] < best_r) {
                best_f = f;
                best_r = rank[f];
            }
        }
        used[best_f] = true;
        picked[s] = best_f;
    }
    for (int i = 1; i < LAYERS; ++i) {
        int key = picked[i];
        int j = i - 1;
        while (j >= 0 && picked[j] > key) {
            picked[j + 1] = picked[j];
            --j;
        }
        picked[j + 1] = key;
    }
    for (int slot = 0; slot < LAYERS; ++slot) {
        int src = picked[LAYERS - 1 - slot];
        out_floors[g_ray * LAYERS + slot] = (float)all_z[src];
        out_free[g_ray * LAYERS + slot] = (float)all_room[src];
    }
}

__device__ __noinline__ int scan_opening_ray_inline(
    const double* __restrict__ hit_z,
    const int* __restrict__ hit_face,
    const unsigned char* __restrict__ hit_meta,
    int start,
    int n,
    int face_base,
    const float* __restrict__ open_low,
    const float* __restrict__ open_high,
    const unsigned long long* __restrict__ open_mask,
    int open_r0,
    int open_r1,
    unsigned long long bit_mask,
    double px_area,
    double py_area,
    const double* __restrict__ w_lo_x,
    const double* __restrict__ w_hi_x,
    const double* __restrict__ w_lo_y,
    const double* __restrict__ w_hi_y,
    const double* __restrict__ w_z0,
    const double* __restrict__ w_z1,
    const double* __restrict__ w_z2,
    const double* __restrict__ w_z3,
    const int* __restrict__ w_bin_off,
    const int* __restrict__ w_bin_ids,
    double w_gx0,
    double w_gy0,
    double w_inv_bin,
    int w_nbx,
    int w_nby,
    int n_walked,
    float* __restrict__ out_floors,
    float* __restrict__ out_free,
    int g_ray
) {
    if (n <= 0) return 0;
    if (n > MAX_OPEN_BASE_HITS) return -1;

    int base_depth[MAX_OPEN_BASE_HITS];
    unsigned char base_flags[MAX_OPEN_BASE_HITS]; // bit 0: to_end, bit 1: from_top

    double m_z[MAX_OPEN_MERGED_HITS];
    int m_face[MAX_OPEN_MERGED_HITS];
    int m_step[MAX_OPEN_MERGED_HITS];
    unsigned char m_flags[MAX_OPEN_MERGED_HITS]; // bit 0: walkable, bit 1: inner

    int d = 0;
    long long prev_q = 0;
    int prev_step = 0;
    bool prev_inner = false;
    for (int k = 0; k < n; ++k) {
        double h = hit_z[start + k];
        int f = hit_face[start + k];
        unsigned char meta = hit_meta[start + k];
        int step = ((int)(meta & 3)) - 1;
        bool walk = (meta & 4) != 0;
        bool inner = (meta & 8) != 0;
        long long q = llrint(h * 1000.0);
        bool repeat = (k > 0) && (q == prev_q) && (step == prev_step) && (step != 0) && !(inner || prev_inner);
        prev_q = q;
        prev_step = step;
        prev_inner = inner;

        d += (repeat ? 0 : step);
        if (d < 0) d = 0;
        base_depth[k] = d;
        base_flags[k] = 0;

        m_z[k] = h;
        m_face[k] = f;
        m_step[k] = step;
        m_flags[k] = (unsigned char)((walk ? 1 : 0) | (inner ? 2 : 0));
    }

    int m_n = n;
    int next_face = face_base + 2;

    int k = 0;
    while (k < n) {
        if (base_depth[k] <= 0) {
            ++k;
            continue;
        }
        int rs = k;
        while (k + 1 < n && base_depth[k + 1] > 0) {
            ++k;
        }
        int re = k;
        double r_top = hit_z[start + rs];
        double r_low = (re + 1 < n) ? hit_z[start + re + 1] : d_neg_inf();

        for (int j = rs; j <= re; ++j) {
            double zj = hit_z[start + j];
            double bj = (j + 1 < n) ? hit_z[start + j + 1] : d_neg_inf();
            if (!(zj - bj > 2.0 * WALL_EDGE_D)) continue;
            for (int r = open_r0; r < open_r1; ++r) {
                if ((open_mask[r] & bit_mask) == 0ULL) continue;
                double low = (double)open_low[r];
                double high = (double)open_high[r];
                double top = fmin(high, zj - WALL_EDGE_D);
                double whole = fmin(high, r_top - WALL_EDGE_D) - fmax(low, r_low);
                if ((whole > SAME_D) && (top - fmax(low, bj) > 2.0 * WALL_EDGE_D)) {
                    bool again = (low > bj + SAME_D);
                    int need = again ? 2 : 1;
                    if (m_n + need > MAX_OPEN_MERGED_HITS) return -1;
                    m_z[m_n] = top;
                    m_face[m_n] = next_face++;
                    m_step[m_n] = -base_depth[j];
                    m_flags[m_n] = 2;
                    ++m_n;
                    if (again) {
                        m_z[m_n] = low;
                        m_face[m_n] = next_face++;
                        m_step[m_n] = base_depth[j];
                        m_flags[m_n] = 2;
                        ++m_n;
                    } else {
                        base_flags[j] |= 1;
                    }
                    if (top >= zj - SAME_D) {
                        base_flags[j] |= 2;
                    }
                }
            }
        }
        ++k;
    }

    int ended_cnt = 0;
    for (int j = 0; j < n; ++j) {
        double zj = hit_z[start + j];
        double bj = (j + 1 < n) ? hit_z[start + j + 1] : d_neg_inf();
        if (ended_cnt > 0 && base_depth[j] > 0 && (zj - bj > SAME_D) && ((base_flags[j] & 2) == 0)) {
            if (m_n + 2 > MAX_OPEN_MERGED_HITS) return -1;
            m_z[m_n] = zj - WALL_EDGE_D;
            m_face[m_n] = next_face++;
            m_step[m_n] = -base_depth[j];
            m_flags[m_n] = 2;
            ++m_n;
            m_z[m_n] = zj - 2.0 * WALL_EDGE_D;
            m_face[m_n] = next_face++;
            m_step[m_n] = base_depth[j];
            m_flags[m_n] = 2;
            ++m_n;
        }
        if (base_flags[j] & 1) {
            ++ended_cnt;
        }
    }

    if (m_n > n) {
        sort_merged_hits(m_z, m_face, m_step, m_flags, m_n);
    }

    int depth = 0;
    double ceiling = d_pos_inf();
    double last = 0.0;
    double kept_z[LAYERS];
    double kept_room[LAYERS];
    int found = 0;

    prev_q = 0;
    prev_step = 0;
    prev_inner = false;
    for (int i = 0; i < m_n; ++i) {
        double h = m_z[i];
        int step = m_step[i];
        bool walk = (m_flags[i] & 1) != 0;
        bool inner = (m_flags[i] & 2) != 0;
        long long q = llrint(h * 1000.0);

        bool repeat = (i > 0) && (q == prev_q) && (step == prev_step) && (step != 0) && !(inner || prev_inner);
        prev_q = q;
        prev_step = step;
        prev_inner = inner;
        if (repeat) continue;

        double room = fmin(ceiling - h, OPEN_D);
        bool is_floor = (step >= 0) && (depth == 0) && walk && (room >= STANCE_PRONE) &&
                        ((found == 0) || (last - h >= SAME_D));
        if (is_floor) {
            if (found < LAYERS) {
                kept_z[found] = h;
                kept_room[found] = room;
            }
            found += 1;
            last = h;
        }
        bool zero_depth = (depth == 0);
        if (step == 0 && zero_depth) {
            ceiling = h;
        }
        depth += step;
        if (depth < 0) depth = 0;
        if (step < 0 && depth == 0) {
            ceiling = h;
        }
    }

    if (found > LAYERS) {
        if (found > MAX_CHOSEN_FLOORS) {
            return -1;
        }
        double all_z[MAX_CHOSEN_FLOORS];
        double all_room[MAX_CHOSEN_FLOORS];
        int depth2 = 0;
        double ceiling2 = d_pos_inf();
        double last2 = 0.0;
        int f2 = 0;
        long long pq2 = 0;
        int ps2 = 0;
        bool pi2 = false;
        for (int i = 0; i < m_n; ++i) {
            double h = m_z[i];
            int step = m_step[i];
            bool walk = (m_flags[i] & 1) != 0;
            bool inner = (m_flags[i] & 2) != 0;
            long long q = llrint(h * 1000.0);
            bool repeat = (i > 0) && (q == pq2) && (step == ps2) && (step != 0) && !(inner || pi2);
            pq2 = q;
            ps2 = step;
            pi2 = inner;
            if (repeat) continue;
            double room = fmin(ceiling2 - h, OPEN_D);
            bool is_floor = (step >= 0) && (depth2 == 0) && walk && (room >= STANCE_PRONE) &&
                            ((f2 == 0) || (last2 - h >= SAME_D));
            if (is_floor) {
                all_z[f2] = h;
                all_room[f2] = room;
                f2 += 1;
                last2 = h;
            }
            bool zero_depth = (depth2 == 0);
            if (step == 0 && zero_depth) ceiling2 = h;
            depth2 += step;
            if (depth2 < 0) depth2 = 0;
            if (step < 0 && depth2 == 0) ceiling2 = h;
        }
        select_chosen_layers(
            px_area, py_area, all_z, all_room, f2,
            w_lo_x, w_hi_x, w_lo_y, w_hi_y, w_z0, w_z1, w_z2, w_z3,
            w_bin_off, w_bin_ids, w_gx0, w_gy0, w_inv_bin, w_nbx, w_nby, n_walked,
            out_floors, out_free, g_ray
        );
        return f2;
    }
    for (int slot = 0; slot < found; ++slot) {
        int src = found - 1 - slot;
        out_floors[g_ray * LAYERS + slot] = (float)kept_z[src];
        out_free[g_ray * LAYERS + slot] = (float)kept_room[src];
    }
    return found;
}

extern "C" __global__ void scan_layers_kernel(
    const int* __restrict__ ray_offsets,
    double* __restrict__ hit_z,
    int* __restrict__ hit_face,
    unsigned char* __restrict__ hit_meta,
    const unsigned char* __restrict__ is_full,
    const int* __restrict__ sh_joined_counts,
    int face_base,
    const long long* __restrict__ open_cell_keys,
    const int* __restrict__ open_cell_offsets,
    const float* __restrict__ open_low,
    const float* __restrict__ open_high,
    const unsigned long long* __restrict__ open_mask,
    int n_open_cells,
    const double* __restrict__ w_lo_x,
    const double* __restrict__ w_hi_x,
    const double* __restrict__ w_lo_y,
    const double* __restrict__ w_hi_y,
    const double* __restrict__ w_z0,
    const double* __restrict__ w_z1,
    const double* __restrict__ w_z2,
    const double* __restrict__ w_z3,
    const int* __restrict__ w_bin_off,
    const int* __restrict__ w_bin_ids,
    double w_gx0,
    double w_gy0,
    double w_inv_bin,
    int w_nbx,
    int w_nby,
    int n_walked,
    const double* __restrict__ box_origins,
    const int* __restrict__ box_nys,
    const int* __restrict__ box_cell_offsets,
    int n_boxes,
    double cell,
    float* __restrict__ out_floors,
    float* __restrict__ out_free,
    unsigned char* __restrict__ patch_flags,
    int* __restrict__ d_patch_count,
    int total_cells
) {
    int g_ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_ray >= total_cells) return;

    float nf = f_neg_inf();
    for (int s = 0; s < LAYERS; ++s) {
        out_floors[g_ray * LAYERS + s] = nf;
        out_free[g_ray * LAYERS + s] = 0.0f;
    }

    int open_r0 = 0;
    int open_r1 = 0;
    unsigned long long open_bit_mask = 0ULL;
    bool has_open = false;
    double px_area = 0.0;
    double py_area = 0.0;
    bool have_area_xy = false;

    if (n_open_cells > 0) {
        int b = find_box_for_cell(box_cell_offsets, n_boxes, g_ray);
        int local = g_ray - box_cell_offsets[b];
        int ny = box_nys[b];
        int ix = local / ny;
        int iy = local - ix * ny;
        double px = box_origins[b * 2 + 0] + ix * cell;
        double py = box_origins[b * 2 + 1] + iy * cell;
        px_area = (double)((float)box_origins[b * 2 + 0]) + (double)ix * cell;
        py_area = (double)((float)box_origins[b * 2 + 1]) + (double)iy * cell;
        have_area_xy = true;
        long long cx = (long long)floor(px / 8.0);
        long long cy = (long long)floor(py / 8.0);
        long long key = cx * (1LL << 32) + cy;
        int c_idx = binary_search_i64_idx(open_cell_keys, n_open_cells, key);
        if (c_idx >= 0) {
            int sh_n = (sh_joined_counts != nullptr) ? sh_joined_counts[g_ray] : 0;
            if (sh_n > 0) {
                patch_flags[g_ray] = 2;
                atomicAdd(d_patch_count, 1);
                return;
            }
            double inner_x = px - (double)cx * 8.0 - 0.5;
            double inner_y = py - (double)cy * 8.0 - 0.5;
            if (inner_x == rint(inner_x) && inner_y == rint(inner_y)) {
                int ix_in = (int)inner_x;
                int iy_in = (int)inner_y;
                if (ix_in >= 0 && ix_in < 8 && iy_in >= 0 && iy_in < 8) {
                    unsigned long long bm = 1ULL << (unsigned int)(ix_in * 8 + iy_in);
                    int r0 = open_cell_offsets[c_idx];
                    int r1 = open_cell_offsets[c_idx + 1];
                    for (int r = r0; r < r1; ++r) {
                        if ((open_mask[r] & bm) != 0ULL) {
                            has_open = true;
                            open_r0 = r0;
                            open_r1 = r1;
                            open_bit_mask = bm;
                            break;
                        }
                    }
                }
            }
        }
    }

    int start = ray_offsets[g_ray];
    int end = ray_offsets[g_ray + 1];
    int n = end - start;
    int found = 0;
    if (n > 0) {
        sort_ray_hits(hit_z, hit_face, hit_meta, start, n);

        if (has_open) {
            int res = scan_opening_ray_inline(
                hit_z, hit_face, hit_meta, start, n, face_base,
                open_low, open_high, open_mask, open_r0, open_r1, open_bit_mask,
                px_area, py_area,
                w_lo_x, w_hi_x, w_lo_y, w_hi_y, w_z0, w_z1, w_z2, w_z3,
                w_bin_off, w_bin_ids, w_gx0, w_gy0, w_inv_bin, w_nbx, w_nby, n_walked,
                out_floors, out_free, g_ray
            );
            if (res < 0) {
                patch_flags[g_ray] = 2;
                atomicAdd(d_patch_count, 1);
                return;
            }
            found = res;
            if (is_full[g_ray] && found == 0) {
                out_floors[g_ray * LAYERS + 0] = f_pos_inf();
            }
            return;
        }

        int depth = 0;
        double ceiling = d_pos_inf();
        double last = 0.0;
        double kept_z[LAYERS];
        double kept_room[LAYERS];

        long long prev_q = 0;
        int prev_step = 0;
        bool prev_inner = false;

        for (int k = 0; k < n; ++k) {
            double h = hit_z[start + k];
            unsigned char meta = hit_meta[start + k];
            int step = ((int)(meta & 3)) - 1;
            bool walk = (meta & 4) != 0;
            bool inner = (meta & 8) != 0;
            long long q = llrint(h * 1000.0);

            bool repeat = (k > 0) && (q == prev_q) && (step == prev_step) && (step != 0) && !(inner || prev_inner);
            prev_q = q;
            prev_step = step;
            prev_inner = inner;

            if (repeat) continue;

            double room = fmin(ceiling - h, OPEN_D);
            bool is_floor = (step >= 0) && (depth == 0) && walk && (room >= STANCE_PRONE) &&
                            ((found == 0) || (last - h >= SAME_D));
            if (is_floor) {
                if (found < LAYERS) {
                    kept_z[found] = h;
                    kept_room[found] = room;
                }
                found += 1;
                last = h;
            }
            bool zero_depth = (depth == 0);
            if (step == 0 && zero_depth) {
                ceiling = h;
            }
            depth += step;
            if (depth < 0) depth = 0;
            if (step < 0 && depth == 0) {
                ceiling = h;
            }
        }

        if (found > LAYERS) {
            if (found <= MAX_CHOSEN_FLOORS) {
                if (!have_area_xy) {
                    int b = find_box_for_cell(box_cell_offsets, n_boxes, g_ray);
                    int local = g_ray - box_cell_offsets[b];
                    int ny = box_nys[b];
                    int ix = local / ny;
                    int iy = local - ix * ny;
                    px_area = (double)((float)box_origins[b * 2 + 0]) + (double)ix * cell;
                    py_area = (double)((float)box_origins[b * 2 + 1]) + (double)iy * cell;
                }
                double all_z[MAX_CHOSEN_FLOORS];
                double all_room[MAX_CHOSEN_FLOORS];
                int depth2 = 0;
                double ceiling2 = d_pos_inf();
                double last2 = 0.0;
                int f2 = 0;
                long long pq2 = 0;
                int ps2 = 0;
                bool pi2 = false;
                for (int k = 0; k < n; ++k) {
                    double h = hit_z[start + k];
                    unsigned char meta = hit_meta[start + k];
                    int step = ((int)(meta & 3)) - 1;
                    bool walk = (meta & 4) != 0;
                    bool inner = (meta & 8) != 0;
                    long long q = llrint(h * 1000.0);
                    bool repeat = (k > 0) && (q == pq2) && (step == ps2) && (step != 0) && !(inner || pi2);
                    pq2 = q;
                    ps2 = step;
                    pi2 = inner;
                    if (repeat) continue;
                    double room = fmin(ceiling2 - h, OPEN_D);
                    bool is_floor = (step >= 0) && (depth2 == 0) && walk && (room >= STANCE_PRONE) &&
                                    ((f2 == 0) || (last2 - h >= SAME_D));
                    if (is_floor) {
                        all_z[f2] = h;
                        all_room[f2] = room;
                        f2 += 1;
                        last2 = h;
                    }
                    bool zero_depth = (depth2 == 0);
                    if (step == 0 && zero_depth) ceiling2 = h;
                    depth2 += step;
                    if (depth2 < 0) depth2 = 0;
                    if (step < 0 && depth2 == 0) ceiling2 = h;
                }
                select_chosen_layers(
                    px_area, py_area, all_z, all_room, f2,
                    w_lo_x, w_hi_x, w_lo_y, w_hi_y, w_z0, w_z1, w_z2, w_z3,
                    w_bin_off, w_bin_ids, w_gx0, w_gy0, w_inv_bin, w_nbx, w_nby, n_walked,
                    out_floors, out_free, g_ray
                );
            } else {
                for (int slot = 0; slot < LAYERS; ++slot) {
                    int src = LAYERS - 1 - slot;
                    out_floors[g_ray * LAYERS + slot] = (float)kept_z[src];
                    out_free[g_ray * LAYERS + slot] = (float)kept_room[src];
                }
                patch_flags[g_ray] = 1;
                atomicAdd(d_patch_count, 1);
            }
        } else {
            for (int slot = 0; slot < found; ++slot) {
                int src = found - 1 - slot;
                out_floors[g_ray * LAYERS + slot] = (float)kept_z[src];
                out_free[g_ray * LAYERS + slot] = (float)kept_room[src];
            }
        }
    }

    if (is_full[g_ray] && found == 0) {
        out_floors[g_ray * LAYERS + 0] = f_pos_inf();
    }
}

extern "C" __global__ void compact_flagged_rays_kernel(
    const unsigned char* __restrict__ patch_flags,
    const int* __restrict__ ray_offsets,
    const int* __restrict__ sh_joined_counts,
    const unsigned char* __restrict__ is_full,
    const unsigned char* __restrict__ inside_flags,
    const int* __restrict__ ray_entered,
    int* __restrict__ d_cursor,
    int* __restrict__ out_g_rays,
    unsigned char* __restrict__ out_flags,
    unsigned char* __restrict__ out_is_full,
    unsigned char* __restrict__ out_inside,
    int* __restrict__ out_entered,
    int* __restrict__ out_hit_counts,
    int* __restrict__ out_sh_counts,
    int total_cells
) {
    int g_ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_ray >= total_cells) return;
    unsigned char pf = patch_flags[g_ray];
    if (pf == 0) return;
    int idx = atomicAdd(d_cursor, 1);
    out_g_rays[idx] = g_ray;
    out_flags[idx] = pf;
    out_is_full[idx] = is_full[g_ray];
    out_inside[idx] = inside_flags[g_ray];
    out_entered[idx] = ray_entered[g_ray];
    out_hit_counts[idx] = ray_offsets[g_ray + 1] - ray_offsets[g_ray];
    out_sh_counts[idx] = (sh_joined_counts != nullptr) ? sh_joined_counts[g_ray] : 0;
}

extern "C" __global__ void gather_flagged_hits_kernel(
    const int* __restrict__ flagged_g_rays,
    const int* __restrict__ ray_offsets,
    const double* __restrict__ hit_z,
    const int* __restrict__ hit_face,
    const unsigned char* __restrict__ hit_meta,
    const int* __restrict__ dst_offsets,
    double* __restrict__ out_hit_z,
    int* __restrict__ out_hit_face,
    unsigned char* __restrict__ out_hit_meta,
    int n_flagged
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_flagged) return;
    int g_ray = flagged_g_rays[idx];
    int src = ray_offsets[g_ray];
    int cnt = ray_offsets[g_ray + 1] - src;
    int dst = dst_offsets[idx];
    for (int k = 0; k < cnt; ++k) {
        out_hit_z[dst + k] = hit_z[src + k];
        out_hit_face[dst + k] = hit_face[src + k];
        out_hit_meta[dst + k] = hit_meta[src + k];
    }
}

extern "C" __global__ void gather_flagged_sheets_kernel(
    const int* __restrict__ flagged_g_rays,
    const int* __restrict__ sh_ray_offsets,
    const int* __restrict__ sh_joined_counts,
    const double* __restrict__ sh_low,
    const double* __restrict__ sh_high,
    const int* __restrict__ dst_offsets,
    double* __restrict__ out_sh_low,
    double* __restrict__ out_sh_high,
    int n_flagged
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_flagged) return;
    int g_ray = flagged_g_rays[idx];
    int cnt = sh_joined_counts[g_ray];
    if (cnt <= 0) return;
    int src = sh_ray_offsets[g_ray];
    int dst = dst_offsets[idx];
    for (int k = 0; k < cnt; ++k) {
        out_sh_low[dst + k] = sh_low[src + k];
        out_sh_high[dst + k] = sh_high[src + k];
    }
}

extern "C" __global__ void scatter_patched_layers_kernel(
    const int* __restrict__ flagged_g_rays,
    const float* __restrict__ patched_floors,
    const float* __restrict__ patched_free,
    float* __restrict__ out_floors,
    float* __restrict__ out_free,
    int n_flagged
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_flagged) return;
    int g_ray = flagged_g_rays[idx];
    for (int s = 0; s < LAYERS; ++s) {
        out_floors[g_ray * LAYERS + s] = patched_floors[idx * LAYERS + s];
        out_free[g_ray * LAYERS + s] = patched_free[idx * LAYERS + s];
    }
}

// ---------------------------------------------------------------------------
// 6. Thin Walls (exact float64 _thin_walls + _stand_thin_walls)
// ---------------------------------------------------------------------------

extern "C" __global__ void filter_up_tris(
    const double* __restrict__ up_lo,
    const double* __restrict__ up_hi,
    const double* __restrict__ up_normal,
    int n_up,
    const double* __restrict__ box_origins,
    const int* __restrict__ box_nxs,
    const int* __restrict__ box_nys,
    double cell,
    int axis,
    int n_boxes,
    double u_lo_x,
    double u_lo_y,
    double u_hi_x,
    double u_hi_y,
    int* __restrict__ out_box,
    int* __restrict__ out_up,
    int* __restrict__ d_count
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n_up) return;
    if (fabs(up_normal[u * 3 + axis]) <= EDGE_D) return;
    double lx = up_lo[u * 2 + 0], ly = up_lo[u * 2 + 1];
    double hx = up_hi[u * 2 + 0], hy = up_hi[u * 2 + 1];
    if (hx < u_lo_x || lx > u_hi_x || hy < u_lo_y || ly > u_hi_y) return;
    int local_cnt = 0;
    for (int b = 0; b < n_boxes; ++b) {
        double cx = box_origins[b * 2 + 0], cy = box_origins[b * 2 + 1];
        double rx = cx + (box_nxs[b] - 1) * cell;
        double ry = cy + (box_nys[b] - 1) * cell;
        if (hx >= cx - cell && lx <= rx + cell && hy >= cy - cell && ly <= ry + cell) {
            ++local_cnt;
        }
    }
    if (local_cnt == 0) return;
    int pos = atomicAdd(d_count, local_cnt);
    if (out_box != nullptr) {
        for (int b = 0; b < n_boxes; ++b) {
            double cx = box_origins[b * 2 + 0], cy = box_origins[b * 2 + 1];
            double rx = cx + (box_nxs[b] - 1) * cell;
            double ry = cy + (box_nys[b] - 1) * cell;
            if (hx >= cx - cell && lx <= rx + cell && hy >= cy - cell && ly <= ry + cell) {
                out_box[pos] = b;
                out_up[pos] = u;
                ++pos;
            }
        }
    }
}

extern "C" __global__ void thin_cuts_pass(
    const int* __restrict__ pair_box,
    const int* __restrict__ pair_up,
    int n_pairs,
    const double* __restrict__ up_tri,
    const double* __restrict__ up_normal,
    const double* __restrict__ box_origins,
    const int* __restrict__ box_rows,
    const int* __restrict__ box_row_offsets,
    double cell,
    int axis,
    int is_scatter,
    int* __restrict__ into_counts,
    int* __restrict__ out_counts,
    const int* __restrict__ into_offsets,
    const int* __restrict__ out_offsets,
    int* __restrict__ into_cursor,
    int* __restrict__ out_cursor,
    double* __restrict__ into_at,
    double* __restrict__ into_lo,
    double* __restrict__ into_hi,
    double* __restrict__ out_at,
    double* __restrict__ out_lo,
    double* __restrict__ out_hi
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    int b = pair_box[p];
    int u = pair_up[p];
    int across = 1 - axis;
    double start_coord = box_origins[b * 2 + across];
    int rows = box_rows[b];
    int row_base = box_row_offsets[b];
    const double* v = &up_tri[u * 9];

    double c0 = v[0 * 3 + across], c1 = v[1 * 3 + across], c2 = v[2 * 3 + across];
    double lo_a = fmin(c0, fmin(c1, c2));
    double hi_a = fmax(c0, fmax(c1, c2));
    int first = (int)ceil((lo_a - start_coord) / cell);
    int last = (int)floor((hi_a - start_coord) / cell);
    if (first < 0) first = 0;
    if (last >= rows) last = rows - 1;
    if (first > last) return;

    bool enters = up_normal[u * 3 + axis] < 0.0;
    int after[3] = {1, 2, 0};

    for (int r = first; r <= last; ++r) {
        double r_coord = start_coord + r * cell;
        double off[3] = {c0 - r_coord, c1 - r_coord, c2 - r_coord};
        double min_along = d_pos_inf(), max_along = d_neg_inf();
        double min_z = d_pos_inf(), max_z = d_neg_inf();
        bool any = false;
        for (int e = 0; e < 3; ++e) {
            int en = after[e];
            if ((off[e] > 0.0) != (off[en] > 0.0)) {
                double part = off[e] / (off[e] - off[en]);
                double along = v[e * 3 + axis] + part * (v[en * 3 + axis] - v[e * 3 + axis]);
                double z = v[e * 3 + 2] + part * (v[en * 3 + 2] - v[e * 3 + 2]);
                if (along < min_along) min_along = along;
                if (along > max_along) max_along = along;
                if (z < min_z) min_z = z;
                if (z > max_z) max_z = z;
                any = true;
            }
        }
        if (!any) continue;
        double middle = 0.5 * (min_along + max_along);
        int g_row = row_base + r;
        if (!is_scatter) {
            if (enters) atomicAdd(&into_counts[g_row], 1);
            else        atomicAdd(&out_counts[g_row], 1);
        } else {
            if (enters) {
                int slot = into_offsets[g_row] + atomicAdd(&into_cursor[g_row], 1);
                into_at[slot] = middle;
                into_lo[slot] = min_z;
                into_hi[slot] = max_z;
            } else {
                int slot = out_offsets[g_row] + atomicAdd(&out_cursor[g_row], 1);
                out_at[slot] = middle;
                out_lo[slot] = min_z;
                out_hi[slot] = max_z;
            }
        }
    }
}

__device__ __forceinline__ void sort_out_cuts(
    double* at, double* lo, double* hi, int start, int n, double corner_ax, double max_clip, double cell
) {
    auto key_of = [&](double a) -> double {
        double d = a - corner_ax;
        if (d < -cell) d = -cell;
        if (d > max_clip) d = max_clip;
        return d;
    };
    if (n <= 32) {
        for (int i = 1; i < n; ++i) {
            double ka = at[start + i], kl = lo[start + i], kh = hi[start + i];
            double kk = key_of(ka);
            int j = i - 1;
            while (j >= 0 && key_of(at[start + j]) > kk) {
                at[start + j + 1] = at[start + j];
                lo[start + j + 1] = lo[start + j];
                hi[start + j + 1] = hi[start + j];
                --j;
            }
            at[start + j + 1] = ka;
            lo[start + j + 1] = kl;
            hi[start + j + 1] = kh;
        }
        return;
    }
    auto sift = [&](int root, int end) {
        while (2 * root + 1 < end) {
            int ch = 2 * root + 1;
            if (ch + 1 < end && key_of(at[start + ch]) < key_of(at[start + ch + 1])) ch += 1;
            if (key_of(at[start + root]) < key_of(at[start + ch])) {
                double ta = at[start + root]; at[start + root] = at[start + ch]; at[start + ch] = ta;
                double tl = lo[start + root]; lo[start + root] = lo[start + ch]; lo[start + ch] = tl;
                double th = hi[start + root]; hi[start + root] = hi[start + ch]; hi[start + ch] = th;
                root = ch;
            } else {
                return;
            }
        }
    };
    for (int i = n / 2 - 1; i >= 0; --i) sift(i, n);
    for (int end = n - 1; end > 0; --end) {
        double ta = at[start]; at[start] = at[start + end]; at[start + end] = ta;
        double tl = lo[start]; lo[start] = lo[start + end]; lo[start + end] = tl;
        double th = hi[start]; hi[start] = hi[start + end]; hi[start + end] = th;
        sift(0, end);
    }
}

extern "C" __global__ void thin_pair_rows(
    const int* __restrict__ into_offsets,
    const double* __restrict__ into_at,
    const double* __restrict__ into_lo,
    const double* __restrict__ into_hi,
    const int* __restrict__ out_offsets,
    double* __restrict__ out_at,
    double* __restrict__ out_lo,
    double* __restrict__ out_hi,
    const double* __restrict__ box_origins,
    const int* __restrict__ box_nxs,
    const int* __restrict__ box_nys,
    const int* __restrict__ box_row_offsets,
    const int* __restrict__ box_cell_offsets,
    int n_boxes,
    double cell,
    int axis,
    int total_rows,
    int is_scatter,
    int* __restrict__ thin_counts,
    const int* __restrict__ thin_offsets,
    int* __restrict__ thin_cursor,
    int* __restrict__ thin_other,
    double* __restrict__ thin_low,
    double* __restrict__ thin_high
) {
    int g_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_row >= total_rows) return;
    int i_s = into_offsets[g_row], i_e = into_offsets[g_row + 1];
    int o_s = out_offsets[g_row], o_e = out_offsets[g_row + 1];
    int n_i = i_e - i_s, n_o = o_e - o_s;
    if (n_i <= 0 || n_o <= 0) return;

    int b = find_box_for_cell(box_row_offsets, n_boxes, g_row);
    int r = g_row - box_row_offsets[b];
    int nx = box_nxs[b], ny = box_nys[b];
    int points = (axis == 0) ? nx : ny;
    double corner_ax = box_origins[b * 2 + axis];
    double max_clip = points * cell;
    int base_cell = box_cell_offsets[b];

    if (!is_scatter) {
        sort_out_cuts(out_at, out_lo, out_hi, o_s, n_o, corner_ax, max_clip, cell);
    }

    auto key_of = [&](double a) -> double {
        double d = a - corner_ax;
        if (d < -cell) d = -cell;
        if (d > max_clip) d = max_clip;
        return d;
    };

    for (int ii = i_s; ii < i_e; ++ii) {
        double a1 = into_at[ii];
        double k1 = key_of(a1);
        double lo_bound = k1 + EDGE_D;
        double hi_bound = k1 + cell;

        // upper_bound(lo_bound)
        int lo = 0, hi = n_o;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (key_of(out_at[o_s + mid]) <= lo_bound) lo = mid + 1;
            else hi = mid;
        }
        int begin = lo;

        // lower_bound(hi_bound)
        lo = begin; hi = n_o;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (key_of(out_at[o_s + mid]) < hi_bound) lo = mid + 1;
            else hi = mid;
        }
        int end = lo;

        double b1 = into_lo[ii], t1 = into_hi[ii];
        for (int oi = begin; oi < end; ++oi) {
            double b2 = out_lo[o_s + oi], t2 = out_hi[o_s + oi];
            double w_lo = fmax(b1, b2);
            double w_hi = fmin(t1, t2);
            if (w_hi - w_lo <= EDGE_D) continue;

            double a2 = out_at[o_s + oi];
            double enter = (a1 - corner_ax) / cell;
            double leave = (a2 - corner_ax) / cell;
            double mid_p = 0.5 * (enter + leave);
            int gap = (int)floor(mid_p);
            int nearer = (int)floor(mid_p + 0.5);
            int other = gap + (gap + 1 - nearer);
            if (enter <= nearer && nearer <= leave) other = -1;
            bool beyond = (nearer < 0 || nearer >= points);
            if (beyond) {
                nearer = gap + (gap + 1 - nearer);
                other = -1;
            } else if (other < 0 || other >= points) {
                other = -1;
            }
            if (nearer < 0 || nearer >= points) continue;

            int g_ray = base_cell + ((axis == 0) ? (nearer * ny + r) : (r * ny + nearer));
            if (!is_scatter) {
                atomicAdd(&thin_counts[g_ray], 1);
            } else {
                int g_other = (other < 0) ? -1 : (base_cell + ((axis == 0) ? (other * ny + r) : (r * ny + other)));
                int slot = thin_offsets[g_ray] + atomicAdd(&thin_cursor[g_ray], 1);
                thin_other[slot] = g_other;
                thin_low[slot] = w_lo;
                thin_high[slot] = w_hi;
            }
        }
    }
}

extern "C" __global__ void stand_thin_walls_kernel(
    const float* __restrict__ floors_in,
    const float* __restrict__ free_in,
    float* __restrict__ floors_out,
    float* __restrict__ free_out,
    const int* __restrict__ thin_offsets,
    const int* __restrict__ thin_other,
    const double* __restrict__ thin_low,
    const double* __restrict__ thin_high,
    int total_cells
) {
    int g_ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_ray >= total_cells) return;
    int t_s = thin_offsets[g_ray];
    int t_e = thin_offsets[g_ray + 1];
    if (t_s == t_e) return;

    float fl[LAYERS], fr[LAYERS];
    for (int l = 0; l < LAYERS; ++l) {
        fl[l] = floors_in[g_ray * LAYERS + l];
        fr[l] = free_in[g_ray * LAYERS + l];
    }

    // Up to 16 tops per cell (4 layers x 4)
    double top_orig_low[16];
    float top_h[16], top_r[16];
    int n_tops = 0;

    // Small per-layer span buffer (most cells have 1..8 thin walls; cap 128)
    double s_lo[128], s_hi[128];

    for (int l = 0; l < LAYERS; ++l) {
        if (!f_is_finite(fl[l])) continue;
        float base_f = fl[l];
        int cnt = 0;
        for (int k = t_s; k < t_e; ++k) {
            if (!(thin_high[k] > (double)base_f)) continue;
            int oth = thin_other[k];
            bool open_side = (oth < 0);
            if (!open_side) {
                for (int ol = 0; ol < LAYERS; ++ol) {
                    float ofl = floors_in[oth * LAYERS + ol];
                    float ofr = free_in[oth * LAYERS + ol];
                    if ((ofl <= base_f + STEP_HEIGHT) && (ofl + ofr >= base_f + (float)STANCE_PRONE)) {
                        open_side = true;
                        break;
                    }
                }
            }
            if (!open_side) continue;
            if (cnt < 128) {
                s_lo[cnt] = thin_low[k];
                s_hi[cnt] = thin_high[k] + EDGE_GAP_D;
                ++cnt;
            }
        }
        if (cnt == 0) continue;

        // Sort spans by (s_lo, s_hi) ascending
        for (int i = 1; i < cnt; ++i) {
            double kl = s_lo[i], kh = s_hi[i];
            int j = i - 1;
            while (j >= 0 && (s_lo[j] > kl || (s_lo[j] == kl && s_hi[j] > kh))) {
                s_lo[j + 1] = s_lo[j];
                s_hi[j + 1] = s_hi[j];
                --j;
            }
            s_lo[j + 1] = kl;
            s_hi[j + 1] = kh;
        }
        // Merge overlapping spans
        int m = 0;
        double cl = s_lo[0], ch = s_hi[0];
        for (int i = 1; i < cnt; ++i) {
            if (s_lo[i] <= ch) {
                if (s_hi[i] > ch) ch = s_hi[i];
            } else {
                s_lo[m] = cl;
                s_hi[m] = ch - EDGE_GAP_D;
                ++m;
                cl = s_lo[i];
                ch = s_hi[i];
            }
        }
        s_lo[m] = cl;
        s_hi[m] = ch - EDGE_GAP_D;
        ++m;

        // Process highest low first
        for (int i = m - 1; i >= 0; --i) {
            double base = (double)fl[l];
            double roof = base + (double)fr[l];
            double wlo = s_lo[i];
            double whi = s_hi[i];
            if (whi <= base + (double)STEP_HEIGHT || wlo >= fmin(roof, base + (double)STANCE_STAND)) {
                continue;
            }
            if (wlo > base + (double)STEP_HEIGHT) {
                fr[l] = (float)(wlo - base);
                if (roof - whi >= STANCE_PRONE && n_tops < 16) {
                    top_orig_low[n_tops] = wlo;
                    top_h[n_tops] = (float)whi;
                    top_r[n_tops] = (float)(roof - whi);
                    ++n_tops;
                }
            } else if (whi < roof) {
                fl[l] = (float)whi;
                fr[l] = (float)(roof - (double)fl[l]);
            } else {
                fr[l] = 0.0f;
            }
        }
    }

    // Sort tops by descending orig_low (stable)
    for (int i = 1; i < n_tops; ++i) {
        double kl = top_orig_low[i];
        float kh = top_h[i], kr = top_r[i];
        int j = i - 1;
        while (j >= 0 && top_orig_low[j] < kl) {
            top_orig_low[j + 1] = top_orig_low[j];
            top_h[j + 1] = top_h[j];
            top_r[j + 1] = top_r[j];
            --j;
        }
        top_orig_low[j + 1] = kl;
        top_h[j + 1] = kh;
        top_r[j + 1] = kr;
    }

    // _add_floors
    float nf = f_neg_inf();
    for (int t = 0; t < n_tops; ++t) {
        int empty_slot = -1;
        for (int l = 0; l < LAYERS; ++l) {
            if (fl[l] == nf) {
                empty_slot = l;
                break;
            }
        }
        if (empty_slot < 0) break;
        fl[empty_slot] = top_h[t];
        fr[empty_slot] = top_r[t];
        // Sort layers ascending (-inf at end)
        for (int a = 1; a < LAYERS; ++a) {
            float kf = fl[a], kr = fr[a];
            float kk = (kf == nf) ? f_pos_inf() : kf;
            int j = a - 1;
            while (j >= 0) {
                float kj = (fl[j] == nf) ? f_pos_inf() : fl[j];
                if (kj > kk) {
                    fl[j + 1] = fl[j];
                    fr[j + 1] = fr[j];
                    --j;
                } else {
                    break;
                }
            }
            fl[j + 1] = kf;
            fr[j + 1] = kr;
        }
    }

    for (int l = 0; l < LAYERS; ++l) {
        floors_out[g_ray * LAYERS + l] = fl[l];
        free_out[g_ray * LAYERS + l] = fr[l];
    }
}

// ---------------------------------------------------------------------------
// 7. Hull Standing, Link Walk, and Mover Walk Kernels (exact float32)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool hull_fits(
    const float* __restrict__ flat_floors,
    const float* __restrict__ flat_free,
    int total_cells,
    float ox, float oy, int offset, int nx, int ny,
    float z, float xy_x, float xy_y, float height, float rise,
    float& out_support
) {
    int bx = (int)floorf((xy_x - HULL_HALF_WIDTH - ox) / CELL_F) + 1;
    int by = (int)floorf((xy_y - HULL_HALF_WIDTH - oy) / CELL_F) + 1;
    float max_reach = z + rise;
    float nf = f_neg_inf();

    // Pass 1: find support (highest reachable floor under footprint)
    float support = nf;
    bool all_inside = true;
    int max_idx = total_cells - 1;

    float cell_floor[25];
    float cell_room[25];
    bool cell_near[25];

    for (int dx = 0; dx < 5; ++dx) {
        int ii = bx + dx;
        bool in_x = (ii >= 0) && (ii < nx);
        bool near_x = (ox + ii * CELL_F <= xy_x + HULL_HALF_WIDTH);
        int ci = ii < 0 ? 0 : (ii >= nx ? (nx > 0 ? nx - 1 : 0) : ii);
        for (int dy = 0; dy < 5; ++dy) {
            int jj = by + dy;
            bool in_y = (jj >= 0) && (jj < ny);
            bool near_y = (oy + jj * CELL_F <= xy_y + HULL_HALF_WIDTH);
            bool inside = in_x && in_y;
            bool near = near_x && near_y;
            int k = dx * 5 + dy;
            cell_near[k] = near;
            if (near && !inside) all_inside = false;

            int cj = jj < 0 ? 0 : (jj >= ny ? (ny > 0 ? ny - 1 : 0) : jj);
            int flat_idx = offset + ci * ny + cj;
            if (flat_idx > max_idx) flat_idx = max_idx;
            if (flat_idx < 0) flat_idx = 0;

            float best_f = nf;
            float best_r = 0.0f;
            if (inside && near) {
                for (int l = 0; l < LAYERS; ++l) {
                    float f = flat_floors[flat_idx * LAYERS + l];
                    if (f <= max_reach) {
                        if (f > support) support = f;
                        if (f > best_f) {
                            best_f = f;
                            best_r = flat_free[flat_idx * LAYERS + l];
                        }
                    }
                }
            }
            cell_floor[k] = best_f;
            cell_room[k] = best_r;
        }
    }

    out_support = support;
    if (!all_inside) return false;

    float head = support + height;
    float head_clear = head + CLEARANCE;

    // Pass 2: check solid, low, and wall
    for (int dx = 0; dx < 5; ++dx) {
        int ii = bx + dx;
        bool in_x = (ii >= 0) && (ii < nx);
        int ci = ii < 0 ? 0 : (ii >= nx ? (nx > 0 ? nx - 1 : 0) : ii);
        for (int dy = 0; dy < 5; ++dy) {
            int k = dx * 5 + dy;
            if (!cell_near[k]) continue;
            float fl = cell_floor[k];
            if (!f_is_finite(fl)) return false;  // solid
            if (fl + cell_room[k] < head_clear) return false;  // low

            int jj = by + dy;
            if (in_x && jj >= 0 && jj < ny) {
                int flat_idx = offset + ci * ny + jj;
                if (flat_idx > max_idx) flat_idx = max_idx;
                for (int l = 0; l < LAYERS; ++l) {
                    float f = flat_floors[flat_idx * LAYERS + l];
                    if (f > max_reach && f < head) return false;  // wall
                }
            }
        }
    }
    return true;
}

__device__ __forceinline__ void hull_move_by(
    const float* __restrict__ flat_floors,
    const float* __restrict__ flat_free,
    int total_cells,
    float ox, float oy, int offset, int nx, int ny,
    float sx, float sy, float sz,
    float dx, float dy,
    float height,
    float& out_x, float& out_y, float& out_z
) {
    // Check stuck (try 6: start) and whole move (try 0: start + delta) first for fast exact early-exit
    float s_start = f_neg_inf();
    bool ok_start = hull_fits(
        flat_floors, flat_free, total_cells, ox, oy, offset, nx, ny, sz, sx, sy, height, STEP_HEIGHT, s_start
    );
    bool stuck = !ok_start;

    float tx0 = sx + dx, ty0 = sy + dy;
    float s0 = f_neg_inf();
    bool ok0 = hull_fits(
        flat_floors, flat_free, total_cells, ox, oy, offset, nx, ny, sz, tx0, ty0, height, STEP_HEIGHT, s0
    );
    bool moves0 = (tx0 != sx) || (ty0 != sy);
    if ((ok0 && moves0) || stuck) {
        out_x = tx0;
        out_y = ty0;
        out_z = f_is_finite(s0) ? s0 : sz;
        return;
    }

    // Remaining tries: along x, along y, 0.5, 0.25, 0.125
    float cand_x[5] = {sx + dx, sx,      sx + dx * 0.5f, sx + dx * 0.25f, sx + dx * 0.125f};
    float cand_y[5] = {sy,      sy + dy, sy + dy * 0.5f, sy + dy * 0.25f, sy + dy * 0.125f};
    for (int t = 0; t < 5; ++t) {
        if (cand_x[t] == sx && cand_y[t] == sy) continue;
        float sc = f_neg_inf();
        bool okc = hull_fits(
            flat_floors, flat_free, total_cells, ox, oy, offset, nx, ny,
            sz, cand_x[t], cand_y[t], height, STEP_HEIGHT, sc
        );
        if (okc) {
            out_x = cand_x[t];
            out_y = cand_y[t];
            out_z = f_is_finite(sc) ? sc : sz;
            return;
        }
    }

    // Fallback: stay at start
    out_x = sx;
    out_y = sy;
    out_z = f_is_finite(s_start) ? s_start : sz;
}

__device__ __forceinline__ void hull_move_substeps(
    const float* __restrict__ flat_floors,
    const float* __restrict__ flat_free,
    int total_cells,
    float ox, float oy, int offset, int nx, int ny,
    float sx, float sy, float sz,
    float ex, float ey,
    float height,
    float& out_x, float& out_y, float& out_z
) {
    float wx, wy, wz;
    hull_move_by(
        flat_floors, flat_free, total_cells, ox, oy, offset, nx, ny,
        sx, sy, sz, ex - sx, ey - sy, height, wx, wy, wz
    );
    float ddx = wx - ex, ddy = wy - ey;
    if (sqrtf(ddx * ddx + ddy * ddy) <= FREE_SLACK_F) {
        out_x = wx; out_y = wy; out_z = wz;
        return;
    }
    float px = (ex - sx) * 0.5f;
    float py = (ey - sy) * 0.5f;
    float hx, hy, hz;
    hull_move_by(
        flat_floors, flat_free, total_cells, ox, oy, offset, nx, ny,
        sx, sy, sz, px, py, height, hx, hy, hz
    );
    hull_move_by(
        flat_floors, flat_free, total_cells, ox, oy, offset, nx, ny,
        hx, hy, hz, px, py, height, out_x, out_y, out_z
    );
}

extern "C" __global__ void standing_kernel(
    const float* __restrict__ flat_floors,
    const float* __restrict__ flat_free,
    int total_cells,
    const float* __restrict__ origins,
    const int* __restrict__ offsets,
    const int* __restrict__ nxs,
    const int* __restrict__ nys,
    const float* __restrict__ feet,
    unsigned char* __restrict__ out_fits,
    int n_feet
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_feet) return;
    float sup = f_neg_inf();
    bool ok = hull_fits(
        flat_floors, flat_free, total_cells,
        origins[k * 2 + 0], origins[k * 2 + 1], offsets[k], nxs[k], nys[k],
        feet[k * 3 + 2], feet[k * 3 + 0], feet[k * 3 + 1],
        STANCE_STAND, STEP_HEIGHT, sup
    );
    out_fits[k] = ok ? 1 : 0;
}

extern "C" __global__ void floors_at_kernel(
    const float* __restrict__ flat_floors,
    const float* __restrict__ flat_free,
    int total_cells,
    const float* __restrict__ origins,
    const int* __restrict__ offsets,
    const int* __restrict__ nxs,
    const int* __restrict__ nys,
    const float* __restrict__ feet,
    float* __restrict__ out_support,
    int n_feet
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_feet) return;
    float sup = f_neg_inf();
    hull_fits(
        flat_floors, flat_free, total_cells,
        origins[k * 2 + 0], origins[k * 2 + 1], offsets[k], nxs[k], nys[k],
        feet[k * 3 + 2], feet[k * 3 + 0], feet[k * 3 + 1],
        STANCE_STAND, STEP_HEIGHT, sup
    );
    out_support[k] = sup;
}

extern "C" __global__ void walk_links_kernel(
    const float* __restrict__ flat_floors,
    const float* __restrict__ flat_free,
    int total_cells,
    const float* __restrict__ origins,
    const int* __restrict__ offsets,
    const int* __restrict__ nxs,
    const int* __restrict__ nys,
    const float* __restrict__ starts,
    const float* __restrict__ ends,
    const int* __restrict__ moves,
    unsigned char* __restrict__ out_pass,
    int n_links
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_links) return;

    float ox = origins[k * 2 + 0], oy = origins[k * 2 + 1];
    int offset = offsets[k], nx = nxs[k], ny = nys[k];
    float hx = starts[k * 3 + 0], hy = starts[k * 3 + 1], hz = starts[k * 3 + 2];
    float ex = ends[k * 3 + 0], ey = ends[k * 3 + 1], ez = ends[k * 3 + 2];
    int n_moves = moves[k];

    float sup = f_neg_inf();
    bool start_ok = hull_fits(
        flat_floors, flat_free, total_cells, ox, oy, offset, nx, ny,
        hz, hx, hy, STANCE_STAND, STEP_HEIGHT, sup
    );
    if (!start_ok) {
        out_pass[k] = 0;
        return;
    }

    for (int step = 0; step < n_moves; ++step) {
        float off_x = ex - hx, off_y = ey - hy;
        float dist = sqrtf(off_x * off_x + off_y * off_y);
        float scale = fminf(1.0f, STRIDE_F / fmaxf(dist, 1e-6f));
        float mx = off_x * scale, my = off_y * scale;
        float nx_p, ny_p, nz_p;
        hull_move_by(
            flat_floors, flat_free, total_cells, ox, oy, offset, nx, ny,
            hx, hy, hz, mx, my, STANCE_STAND, nx_p, ny_p, nz_p
        );
        float dummy = f_neg_inf();
        bool fits_m = hull_fits(
            flat_floors, flat_free, total_cells, ox, oy, offset, nx, ny,
            nz_p, nx_p, ny_p, STANCE_STAND, 0.0f, dummy
        );
        if (!fits_m || !(hz - nz_p < FATAL_DROP_F)) {
            out_pass[k] = 0;
            return;
        }
        bool same = (nx_p == hx && ny_p == hy && nz_p == hz);
        hx = nx_p; hy = ny_p; hz = nz_p;
        if (same) break;
    }

    float settled = f_neg_inf();
    hull_fits(
        flat_floors, flat_free, total_cells, ox, oy, offset, nx, ny,
        ez, ex, ey, STANCE_STAND, STEP_HEIGHT, settled
    );
    float level = f_is_finite(settled) ? settled : ez;
    float ddx = hx - ex, ddy = hy - ey;
    bool close = (sqrtf(ddx * ddx + ddy * ddy) <= CELL_F) && (fabsf(hz - level) <= STEP_HEIGHT);
    out_pass[k] = close ? 1 : 0;
}

extern "C" __global__ void mover_walk_kernel(
    const float* __restrict__ flat_floors,
    const float* __restrict__ flat_free,
    int total_cells,
    const float* __restrict__ origins,
    const int* __restrict__ offsets,
    const int* __restrict__ nxs,
    const int* __restrict__ nys,
    const float* __restrict__ starts,
    const float* __restrict__ ends,
    const float* __restrict__ reaches,
    const int* __restrict__ moves,
    float step_len,
    float most_fall,
    unsigned char* __restrict__ out_pass,
    int n_links
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_links) return;

    float ox = origins[k * 2 + 0], oy = origins[k * 2 + 1];
    int offset = offsets[k], nx = nxs[k], ny = nys[k];
    float hx = starts[k * 3 + 0], hy = starts[k * 3 + 1], hz = starts[k * 3 + 2];
    float ex = ends[k * 3 + 0], ey = ends[k * 3 + 1], ez = ends[k * 3 + 2];
    float reach = reaches[k];
    int n_moves = moves[k];

    for (int tick = 0; tick < n_moves; ++tick) {
        float off_x = ex - hx, off_y = ey - hy;
        float dist = sqrtf(off_x * off_x + off_y * off_y);
        float scale = fminf(1.0f, step_len / fmaxf(dist, 1e-6f));
        float tx = hx + off_x * scale, ty = hy + off_y * scale;
        float nx_p, ny_p, nz_p;
        hull_move_substeps(
            flat_floors, flat_free, total_cells, ox, oy, offset, nx, ny,
            hx, hy, hz, tx, ty, STANCE_STAND, nx_p, ny_p, nz_p
        );
        if (hz - nz_p > most_fall) {
            out_pass[k] = 0;
            return;
        }
        bool same = (nx_p == hx && ny_p == hy && nz_p == hz);
        hx = nx_p; hy = ny_p; hz = nz_p;
        if (same) break;
    }

    float ddx = hx - ex, ddy = hy - ey;
    bool close = (sqrtf(ddx * ddx + ddy * ddy) <= reach) && (fabsf(hz - ez) < reach);
    out_pass[k] = close ? 1 : 0;
}

// ---------------------------------------------------------------------------
// 8. Exact float64 Box-Walk Triangle Filter & _stand(_heights_under) Kernel
// ---------------------------------------------------------------------------

#define BW_SKIN 0.03
#define BW_HALF (17.0 - 0.03)
#define BW_HEIGHT (75.0 - 0.03)
#define BW_STEP 18.0

extern "C" __global__ void filter_boxwalk_tris(
    const double* __restrict__ tri_lo,
    const double* __restrict__ tri_hi,
    int n_tris,
    const double* __restrict__ link_lo,
    const double* __restrict__ link_hi,
    int n_links,
    double u_lo_x,
    double u_lo_y,
    double u_lo_z,
    double u_hi_x,
    double u_hi_y,
    double u_hi_z,
    int is_scatter,
    int* __restrict__ link_counts,
    const int* __restrict__ link_offsets,
    int* __restrict__ link_cursor,
    int* __restrict__ link_tris
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tris) return;
    double lx = tri_lo[t * 3 + 0], ly = tri_lo[t * 3 + 1], lz = tri_lo[t * 3 + 2];
    double hx = tri_hi[t * 3 + 0], hy = tri_hi[t * 3 + 1], hz = tri_hi[t * 3 + 2];
    if (hx < u_lo_x || lx > u_hi_x || hy < u_lo_y || ly > u_hi_y || hz < u_lo_z || lz > u_hi_z) return;
    for (int k = 0; k < n_links; ++k) {
        if (lx <= link_hi[k * 3 + 0] && hx >= link_lo[k * 3 + 0] &&
            ly <= link_hi[k * 3 + 1] && hy >= link_lo[k * 3 + 1] &&
            lz <= link_hi[k * 3 + 2] && hz >= link_lo[k * 3 + 2]) {
            if (!is_scatter) {
                atomicAdd(&link_counts[k], 1);
            } else {
                int slot = link_offsets[k] + atomicAdd(&link_cursor[k], 1);
                link_tris[slot] = t;
            }
        }
    }
}

__device__ __forceinline__ bool bw_tri_z_span(
    const double* __restrict__ v, double x, double y, double& out_zmin, double& out_zmax
) {
    double lx[3] = {v[0] - x, v[3] - x, v[6] - x};
    double ly[3] = {v[1] - y, v[4] - y, v[7] - y};
    double lz[3] = {v[2], v[5], v[8]};
    double zmin = d_pos_inf(), zmax = d_neg_inf();
    bool touched = false;

    for (int c = 0; c < 3; ++c) {
        if (fabs(lx[c]) <= BW_HALF && fabs(ly[c]) <= BW_HALF) {
            if (lz[c] < zmin) zmin = lz[c];
            if (lz[c] > zmax) zmax = lz[c];
            touched = true;
        }
    }
    double sx[3] = {lx[1] - lx[0], lx[2] - lx[1], lx[0] - lx[2]};
    double sy[3] = {ly[1] - ly[0], ly[2] - ly[1], ly[0] - ly[2]};
    double sz[3] = {lz[1] - lz[0], lz[2] - lz[1], lz[0] - lz[2]};

    for (int e = 0; e < 3; ++e) {
        if (fabs(sx[e]) >= 1e-9) {
            double s0 = (-BW_HALF - lx[e]) / sx[e];
            if (s0 >= 0.0 && s0 <= 1.0 && fabs(ly[e] + s0 * sy[e]) <= BW_HALF) {
                double z = lz[e] + s0 * sz[e];
                if (z < zmin) zmin = z;
                if (z > zmax) zmax = z;
                touched = true;
            }
            double s1 = (BW_HALF - lx[e]) / sx[e];
            if (s1 >= 0.0 && s1 <= 1.0 && fabs(ly[e] + s1 * sy[e]) <= BW_HALF) {
                double z = lz[e] + s1 * sz[e];
                if (z < zmin) zmin = z;
                if (z > zmax) zmax = z;
                touched = true;
            }
        }
        if (fabs(sy[e]) >= 1e-9) {
            double s0 = (-BW_HALF - ly[e]) / sy[e];
            if (s0 >= 0.0 && s0 <= 1.0 && fabs(lx[e] + s0 * sx[e]) <= BW_HALF) {
                double z = lz[e] + s0 * sz[e];
                if (z < zmin) zmin = z;
                if (z > zmax) zmax = z;
                touched = true;
            }
            double s1 = (BW_HALF - ly[e]) / sy[e];
            if (s1 >= 0.0 && s1 <= 1.0 && fabs(lx[e] + s1 * sx[e]) <= BW_HALF) {
                double z = lz[e] + s1 * sz[e];
                if (z < zmin) zmin = z;
                if (z > zmax) zmax = z;
                touched = true;
            }
        }
    }

    double nx = sy[0] * sz[1] - sz[0] * sy[1];
    double ny = sz[0] * sx[1] - sx[0] * sz[1];
    double nz = sx[0] * sy[1] - sy[0] * sx[1];
    if (fabs(nz) >= 1e-9) {
        double cxs[4] = {-BW_HALF, -BW_HALF, BW_HALF, BW_HALF};
        double cys[4] = {-BW_HALF, BW_HALF, -BW_HALF, BW_HALF};
        for (int ci = 0; ci < 4; ++ci) {
            double cx = cxs[ci], cy = cys[ci];
            double t0 = sx[0] * (cy - ly[0]) - sy[0] * (cx - lx[0]);
            double t1 = sx[1] * (cy - ly[1]) - sy[1] * (cx - lx[1]);
            double t2 = sx[2] * (cy - ly[2]) - sy[2] * (cx - lx[2]);
            bool within = (t0 >= 0.0 && t1 >= 0.0 && t2 >= 0.0) || (t0 <= 0.0 && t1 <= 0.0 && t2 <= 0.0);
            if (within) {
                double rise = (cx - lx[0]) * nx + (cy - ly[0]) * ny;
                double z = lz[0] - rise / nz;
                if (z < zmin) zmin = z;
                if (z > zmax) zmax = z;
                touched = true;
            }
        }
    }
    out_zmin = zmin;
    out_zmax = zmax;
    return touched;
}

__device__ __forceinline__ double bw_stand_at(
    const double* __restrict__ tri_v,
    const double* __restrict__ tri_lo,
    const double* __restrict__ tri_hi,
    const int* __restrict__ link_tris,
    int s,
    int e,
    double x,
    double y,
    double feet
) {
    double x_lo = x - BW_HALF, x_hi = x + BW_HALF;
    double y_lo = y - BW_HALF, y_hi = y + BW_HALF;

    double nf = d_neg_inf();
    double under0 = nf;
    double max_hi = nf;
    bool any_touch = false;

    for (int p = s; p < e; ++p) {
        int ti = link_tris[p];
        if (!(tri_lo[ti * 3 + 0] < x_hi && tri_hi[ti * 3 + 0] > x_lo &&
              tri_lo[ti * 3 + 1] < y_hi && tri_hi[ti * 3 + 1] > y_lo)) {
            continue;
        }
        if (tri_lo[ti * 3 + 2] - BW_HEIGHT >= feet || tri_hi[ti * 3 + 2] - BW_SKIN <= under0) {
            continue;
        }
        double zmin, zmax;
        if (!bw_tri_z_span(&tri_v[ti * 9], x, y, zmin, zmax)) continue;
        double lo = zmin - BW_HEIGHT;
        double hi = zmax - BW_SKIN;
        if (hi <= feet && hi > under0) under0 = hi;
        if (lo < feet && feet < hi) {
            if (hi > max_hi) max_hi = hi;
            any_touch = true;
        }
    }
    if (!any_touch) {
        return under0;
    }
    double at = max_hi;
    if (at > feet + BW_STEP) {
        return nf;
    }

    for (int iter = 1; iter < 64; ++iter) {
        double next_hi = nf;
        bool touched = false;
        for (int p = s; p < e; ++p) {
            int ti = link_tris[p];
            if (!(tri_lo[ti * 3 + 0] < x_hi && tri_hi[ti * 3 + 0] > x_lo &&
                  tri_lo[ti * 3 + 1] < y_hi && tri_hi[ti * 3 + 1] > y_lo)) {
                continue;
            }
            if (tri_lo[ti * 3 + 2] - BW_HEIGHT >= at || tri_hi[ti * 3 + 2] - BW_SKIN <= at) {
                continue;
            }
            double zmin, zmax;
            if (!bw_tri_z_span(&tri_v[ti * 9], x, y, zmin, zmax)) continue;
            double lo = zmin - BW_HEIGHT;
            double hi = zmax - BW_SKIN;
            if (lo < at && at < hi) {
                if (hi > next_hi) next_hi = hi;
                touched = true;
            }
        }
        if (!touched) break;
        at = next_hi;
        if (at > feet + BW_STEP) {
            return nf;
        }
    }

    double under = under0;
    for (int p = s; p < e; ++p) {
        int ti = link_tris[p];
        if (!(tri_lo[ti * 3 + 0] < x_hi && tri_hi[ti * 3 + 0] > x_lo &&
              tri_lo[ti * 3 + 1] < y_hi && tri_hi[ti * 3 + 1] > y_lo)) {
            continue;
        }
        if (tri_lo[ti * 3 + 2] - BW_SKIN > at || tri_hi[ti * 3 + 2] - BW_SKIN <= under) {
            continue;
        }
        double zmin, zmax;
        if (!bw_tri_z_span(&tri_v[ti * 9], x, y, zmin, zmax)) continue;
        double hi = zmax - BW_SKIN;
        if (hi <= at && hi > under) under = hi;
    }
    return under;
}

extern "C" __global__ void boxwalk_stand_batch(
    const double* __restrict__ tri_v,
    const double* __restrict__ tri_lo,
    const double* __restrict__ tri_hi,
    const int* __restrict__ link_offsets,
    const int* __restrict__ link_tris,
    const int* __restrict__ q_link,
    const double* __restrict__ q_x,
    const double* __restrict__ q_y,
    const double* __restrict__ q_feet,
    double* __restrict__ out_z,
    int n_queries
) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_queries) return;

    int k = q_link[q];
    out_z[q] = bw_stand_at(
        tri_v,
        tri_lo,
        tri_hi,
        link_tris,
        link_offsets[k],
        link_offsets[k + 1],
        q_x[q],
        q_y[q],
        q_feet[q]
    );
}

#define BW_BFS_BLOCK 128

extern "C" __global__ void boxwalk_bfs_kernel(
    const double* __restrict__ tri_v,
    const double* __restrict__ tri_lo,
    const double* __restrict__ tri_hi,
    const int* __restrict__ link_offsets,
    const int* __restrict__ link_tris,
    const int* __restrict__ bfs_link_ids,
    const double* __restrict__ origins,
    const double* __restrict__ lows,
    const double* __restrict__ highs,
    const int* __restrict__ grid_imin,
    const int* __restrict__ grid_jmin,
    const int* __restrict__ grid_nx,
    const int* __restrict__ grid_ny,
    const int* __restrict__ cell_offsets,
    const int* __restrict__ wave_offsets,
    const int* __restrict__ wave_caps,
    const int* __restrict__ init_wave_lens,
    double most_fall,
    double* __restrict__ reached_buf,
    double* __restrict__ lowest_buf,
    const double* __restrict__ ends_buf,
    const unsigned char* __restrict__ has_end_buf,
    int* __restrict__ visit_wave_buf,
    int* __restrict__ wave_a_buf,
    int* __restrict__ wave_b_buf,
    unsigned char* __restrict__ out_status
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int k = bfs_link_ids[b];
    int tri_s = link_offsets[k];
    int tri_e = link_offsets[k + 1];

    double ox = origins[k * 3 + 0];
    double oy = origins[k * 3 + 1];
    double lo_x = lows[k * 3 + 0];
    double lo_y = lows[k * 3 + 1];
    double hi_x = highs[k * 3 + 0];
    double hi_y = highs[k * 3 + 1];

    int imin = grid_imin[b];
    int jmin = grid_jmin[b];
    int nx = grid_nx[b];
    int ny = grid_ny[b];
    int c_off = cell_offsets[b];
    int w_off = wave_offsets[b];
    int w_cap = wave_caps[b];

    double* reached = &reached_buf[c_off];
    double* lowest = &lowest_buf[c_off];
    const double* ends = &ends_buf[c_off];
    const unsigned char* has_end = &has_end_buf[c_off];
    int* visit_wave = &visit_wave_buf[c_off];
    int* wave_a = &wave_a_buf[w_off];
    int* wave_b = &wave_b_buf[w_off];

    __shared__ int s_step[BW_BFS_BLOCK];
    __shared__ double s_x[BW_BFS_BLOCK];
    __shared__ double s_y[BW_BFS_BLOCK];
    __shared__ double s_feet[BW_BFS_BLOCK];
    __shared__ double s_low[BW_BFS_BLOCK];
    __shared__ double s_z[BW_BFS_BLOCK];
    __shared__ int s_wave_len;
    __shared__ int s_next_len;
    __shared__ int s_cand_cnt;
    __shared__ int s_status;
    __shared__ int s_w_idx;
    __shared__ int s_d_idx;
    __shared__ int s_cur_wave;

    if (tid == 0) {
        s_wave_len = init_wave_lens[b];
        s_next_len = 0;
        s_cand_cnt = 0;
        s_status = 0;
        s_w_idx = 0;
        s_d_idx = 0;
        s_cur_wave = 2;
    }
    __syncthreads();

    int* cur_wave_arr = wave_a;
    int* next_wave_arr = wave_b;
    const int d_i[4] = {1, -1, 0, 0};
    const int d_j[4] = {0, 0, 1, -1};

    while (s_wave_len > 0 && s_status == 0) {
        if (tid == 0) {
            s_next_len = 0;
            s_w_idx = 0;
            s_d_idx = 0;
        }
        __syncthreads();

        while (s_w_idx < s_wave_len && s_status == 0) {
            if (tid == 0) {
                int cnt = 0;
                int w = s_w_idx;
                int d = s_d_idx;
                int cw = s_cur_wave;
                while (w < s_wave_len && cnt < BW_BFS_BLOCK) {
                    int place = cur_wave_arr[w];
                    double feet = reached[place];
                    if (d == 0 && has_end[place] && fabs(ends[place] - feet) <= BW_STEP) {
                        s_status = 1;
                        cnt = 0;
                        break;
                    }
                    double cur_low = lowest[place];
                    int pi = place / ny;
                    int pj = place - pi * ny;
                    while (d < 4 && cnt < BW_BFS_BLOCK) {
                        int ni = pi + d_i[d];
                        int nj = pj + d_j[d];
                        ++d;
                        if (ni < 0 || ni >= nx || nj < 0 || nj >= ny) continue;
                        int step = ni * ny + nj;
                        int vw = visit_wave[step];
                        if (vw > 0 && vw < cw) continue;
                        double x = ox + (double)(imin + ni) * 4.0;
                        double y = oy + (double)(jmin + nj) * 4.0;
                        if (lo_x <= x && x <= hi_x && lo_y <= y && y <= hi_y) {
                            s_step[cnt] = step;
                            s_x[cnt] = x;
                            s_y[cnt] = y;
                            s_feet[cnt] = feet;
                            s_low[cnt] = cur_low;
                            ++cnt;
                        }
                    }
                    if (d >= 4) {
                        d = 0;
                        ++w;
                    }
                }
                s_w_idx = w;
                s_d_idx = d;
                s_cand_cnt = cnt;
            }
            __syncthreads();

            int cnt = s_cand_cnt;
            if (s_status != 0) break;
            if (cnt > 0 && tid < cnt) {
                s_z[tid] = bw_stand_at(
                    tri_v,
                    tri_lo,
                    tri_hi,
                    link_tris,
                    tri_s,
                    tri_e,
                    s_x[tid],
                    s_y[tid],
                    s_feet[tid]
                );
            }
            __syncthreads();

            if (tid == 0 && cnt > 0) {
                int cw = s_cur_wave;
                int nlen = s_next_len;
                for (int c = 0; c < cnt; ++c) {
                    double there = s_z[c];
                    if (!d_is_finite(there)) continue;
                    if (s_feet[c] - there >= most_fall) continue;
                    double cur_low = s_low[c];
                    double bottom = (cur_low < there) ? cur_low : there;
                    int step = s_step[c];
                    if (visit_wave[step] == 0 || bottom > lowest[step]) {
                        reached[step] = there;
                        lowest[step] = bottom;
                        if (visit_wave[step] == 0) {
                            visit_wave[step] = cw;
                        }
                        if (nlen >= w_cap) {
                            s_status = 2;
                            break;
                        }
                        next_wave_arr[nlen++] = step;
                    }
                }
                s_next_len = nlen;
            }
            __syncthreads();
        }

        if (s_status != 0) break;
        int* tmp = cur_wave_arr;
        cur_wave_arr = next_wave_arr;
        next_wave_arr = tmp;
        if (tid == 0) {
            s_wave_len = s_next_len;
            s_cur_wave += 1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_status[b] = (unsigned char)s_status;
    }
}
"""

# ---------------------------------------------------------------------------
# CUDA Driver API + CUDA-version-agnostic NVRTC ctypes wrapper
# ---------------------------------------------------------------------------

_LOCK: Final = JAX_DEVICE_LOCK
_RUNTIME: _CudaRuntime | None = None
_RUNTIME_CHECKED: bool = False


class CudaError(RuntimeError):
    """Error raised by the CUDA Driver API or NVRTC."""


def _parse_so_version(path: Path) -> tuple[int, ...]:
    """Extract numeric version tuple from a shared library filename for descending sort."""
    nums = re.findall(r"\d+", path.name)
    return tuple(int(n) for n in nums) if nums else (0,)


def _discover_nvrtc_paths() -> list[Path]:
    """Discover ``libnvrtc.so*`` libraries across Python site-packages and standard CUDA directories.

    CUDA-version-agnostic: prefers higher major versions (e.g. CUDA 13 over CUDA 12) and avoids
    hardcoding any CUDA version or vendor package name.
    """
    candidates: list[Path] = []
    seen: set[Path] = set()

    def add(p: Path) -> None:
        try:
            rp = p.resolve()
        except OSError:
            return
        if rp.is_file() and rp not in seen:
            seen.add(rp)
            candidates.append(p)

    env_path = os.environ.get(_NVRTC_PATH_ENV, "").strip()
    if env_path:
        add(Path(env_path))

    # Search Python site-packages (e.g. nvidia/cuda_nvrtc/lib/libnvrtc.so.*)
    for entry in sys.path:
        if not entry:
            continue
        base = Path(entry)
        nvidia_dir = base / "nvidia"
        if nvidia_dir.is_dir():
            for hit in nvidia_dir.rglob("libnvrtc.so*"):
                if "builtins" not in hit.name:
                    add(hit)

    # Search standard CUDA toolkit locations
    for root_str in (
        os.environ.get("CUDA_HOME", ""),
        os.environ.get("CUDA_PATH", ""),
        "/usr/local/cuda/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
    ):
        if not root_str:
            continue
        root = Path(root_str)
        for sub in (root, root / "lib64", root / "lib"):
            if sub.is_dir():
                for hit in sub.glob("libnvrtc.so*"):
                    if "builtins" not in hit.name:
                        add(hit)

    candidates.sort(key=_parse_so_version, reverse=True)
    return candidates


def _preload_nvrtc_builtins(nvrtc_path: Path) -> None:
    """Preload ``libnvrtc-builtins.so*`` from the same directory if present so dlopen resolves builtins."""
    parent = nvrtc_path.parent
    if not parent.is_dir():
        return
    builtins = sorted(parent.glob("libnvrtc-builtins.so*"), key=_parse_so_version, reverse=True)
    for b in builtins:
        if b.is_file():
            try:
                ctypes.CDLL(str(b), mode=ctypes.RTLD_GLOBAL)
                return
            except OSError:
                continue


def _load_nvrtc_lib() -> ctypes.CDLL | None:
    """Load NVRTC shared library in a CUDA-version-agnostic manner."""
    # First try discovered paths (preferring venv / newest CUDA version)
    for path in _discover_nvrtc_paths():
        try:
            _preload_nvrtc_builtins(path)
            return ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
    # Fallback to system loader search paths
    for name in ("libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11"):
        try:
            return ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
    return None


def _load_cuda_driver() -> ctypes.CDLL | None:
    """Load the CUDA Driver API shared library (``libcuda.so.1``)."""
    for name in ("libcuda.so.1", "libcuda.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _cache_dir() -> Path:
    custom = os.environ.get(_CUDA_CACHE_ENV, "").strip()
    if custom:
        return Path(custom)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "mapgen" / "cuda_nvrtc"


class _CudaRuntime:
    """Manages CUDA Driver API calls, primary context interop with JAX, and NVRTC PTX caching."""

    def __init__(self, cuda: ctypes.CDLL, nvrtc: ctypes.CDLL) -> None:
        self._cuda = cuda
        self._nvrtc = nvrtc
        self._bind_prototypes()

        self._check_cu(self._cuda.cuInit(0), "cuInit")
        count = ctypes.c_int(0)
        self._check_cu(self._cuda.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
        if count.value <= 0:
            raise CudaError("no CUDA devices available")

        self._device = ctypes.c_int(0)
        self._check_cu(self._cuda.cuDeviceGet(ctypes.byref(self._device), 0), "cuDeviceGet")

        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        self._check_cu(
            self._cuda.cuDeviceGetAttribute(
                ctypes.byref(major), _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, self._device
            ),
            "cuDeviceGetAttribute(MAJOR)",
        )
        self._check_cu(
            self._cuda.cuDeviceGetAttribute(
                ctypes.byref(minor), _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, self._device
            ),
            "cuDeviceGetAttribute(MINOR)",
        )
        self.cc_major = major.value
        self.cc_minor = minor.value

        nv_maj = ctypes.c_int(0)
        nv_min = ctypes.c_int(0)
        self._check_nvrtc(self._nvrtc.nvrtcVersion(ctypes.byref(nv_maj), ctypes.byref(nv_min)), "nvrtcVersion")
        self.nvrtc_version = (nv_maj.value, nv_min.value)

        self._primary_ctx = ctypes.c_void_p(0)
        self._check_cu(
            self._cuda.cuDevicePrimaryCtxRetain(ctypes.byref(self._primary_ctx), self._device),
            "cuDevicePrimaryCtxRetain",
        )
        self._use_async_alloc = False
        if self._mem_alloc_async is not None and self._mem_free_async is not None:
            pools_supported = ctypes.c_int(0)
            err = self._cuda.cuDeviceGetAttribute(
                ctypes.byref(pools_supported), _CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, self._device
            )
            self._use_async_alloc = err == 0 and pools_supported.value != 0
        self._active_ctx_id: int | None = None
        self._modules: dict[int, tuple[ctypes.c_void_p, dict[str, ctypes.c_void_p]]] = {}
        self._streams: dict[int, ctypes.c_void_p] = {}
        self._ptx: bytes | None = None

    def _bind_prototypes(self) -> None:
        self._bind_cuda_prototypes()
        self._bind_cuda_mem_prototypes()
        self._bind_nvrtc_prototypes()

    def _bind_cuda_mem_prototypes(self) -> None:
        c = self._cuda

        def _sym(v2: str, v1: str) -> Any:
            return getattr(c, v2) if hasattr(c, v2) else getattr(c, v1)

        self._mem_alloc = _sym("cuMemAlloc_v2", "cuMemAlloc")
        self._mem_alloc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self._mem_alloc.restype = ctypes.c_int
        self._mem_free = _sym("cuMemFree_v2", "cuMemFree")
        self._mem_free.argtypes = [ctypes.c_uint64]
        self._mem_free.restype = ctypes.c_int
        if hasattr(c, "cuMemAllocAsync") and hasattr(c, "cuMemFreeAsync"):
            self._mem_alloc_async: Any = c.cuMemAllocAsync
            self._mem_alloc_async.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_void_p]
            self._mem_alloc_async.restype = ctypes.c_int
            self._mem_free_async: Any = c.cuMemFreeAsync
            self._mem_free_async.argtypes = [ctypes.c_uint64, ctypes.c_void_p]
            self._mem_free_async.restype = ctypes.c_int
        else:
            self._mem_alloc_async = None
            self._mem_free_async = None
        self._memcpy_htod = _sym("cuMemcpyHtoDAsync_v2", "cuMemcpyHtoD_v2")
        self._memcpy_htod.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self._memcpy_htod.restype = ctypes.c_int
        self._memcpy_dtoh = _sym("cuMemcpyDtoHAsync_v2", "cuMemcpyDtoH_v2")
        self._memcpy_dtoh.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        self._memcpy_dtoh.restype = ctypes.c_int
        self._memcpy_dtod = _sym("cuMemcpyDtoDAsync_v2", "cuMemcpyDtoD_v2")
        self._memcpy_dtod.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        self._memcpy_dtod.restype = ctypes.c_int
        self._memset_d8 = _sym("cuMemsetD8Async", "cuMemsetD8_v2")
        self._memset_d8.argtypes = [ctypes.c_uint64, ctypes.c_uint8, ctypes.c_size_t, ctypes.c_void_p]
        self._memset_d8.restype = ctypes.c_int

    def _bind_cuda_prototypes(self) -> None:
        c = self._cuda

        def _sym(v2: str, v1: str) -> Any:
            return getattr(c, v2) if hasattr(c, v2) else getattr(c, v1)

        c.cuInit.argtypes = [ctypes.c_uint]
        c.cuInit.restype = ctypes.c_int
        c.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        c.cuDeviceGetCount.restype = ctypes.c_int
        c.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        c.cuDeviceGet.restype = ctypes.c_int
        c.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        c.cuDeviceGetAttribute.restype = ctypes.c_int
        c.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        c.cuCtxGetCurrent.restype = ctypes.c_int
        c.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        c.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        self._ctx_push = _sym("cuCtxPushCurrent_v2", "cuCtxPushCurrent")
        self._ctx_push.argtypes = [ctypes.c_void_p]
        self._ctx_push.restype = ctypes.c_int
        self._ctx_pop = _sym("cuCtxPopCurrent_v2", "cuCtxPopCurrent")
        self._ctx_pop.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._ctx_pop.restype = ctypes.c_int
        c.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        c.cuModuleLoadData.restype = ctypes.c_int
        c.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        c.cuModuleGetFunction.restype = ctypes.c_int
        c.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        c.cuStreamCreate.restype = ctypes.c_int
        c.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
        c.cuStreamSynchronize.restype = ctypes.c_int
        c.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        c.cuLaunchKernel.restype = ctypes.c_int
        c.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        c.cuGetErrorString.restype = ctypes.c_int

    def _bind_nvrtc_prototypes(self) -> None:
        n = self._nvrtc
        n.nvrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        n.nvrtcVersion.restype = ctypes.c_int
        n.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        n.nvrtcCreateProgram.restype = ctypes.c_int
        n.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        n.nvrtcDestroyProgram.restype = ctypes.c_int
        n.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        n.nvrtcCompileProgram.restype = ctypes.c_int
        n.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        n.nvrtcGetProgramLogSize.restype = ctypes.c_int
        n.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        n.nvrtcGetProgramLog.restype = ctypes.c_int
        n.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        n.nvrtcGetPTXSize.restype = ctypes.c_int
        n.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        n.nvrtcGetPTX.restype = ctypes.c_int
        n.nvrtcGetErrorString.argtypes = [ctypes.c_int]
        n.nvrtcGetErrorString.restype = ctypes.c_char_p

    def _check_cu(self, err: int, op: str) -> None:
        if err != 0:
            msg_ptr = ctypes.c_char_p()
            self._cuda.cuGetErrorString(err, ctypes.byref(msg_ptr))
            msg = msg_ptr.value.decode("utf-8", errors="replace") if msg_ptr.value else f"code {err}"
            raise CudaError(f"{op} failed: {msg} ({err})")

    def _check_nvrtc(self, err: int, op: str) -> None:
        if err != 0:
            raw = self._nvrtc.nvrtcGetErrorString(err)
            msg = raw.decode("utf-8", errors="replace") if raw else f"code {err}"
            raise CudaError(f"{op} failed: {msg} ({err})")

    @contextlib.contextmanager
    def context(self) -> Generator[int]:
        """Ensure a valid CUDA context is current without disturbing JAX's active context."""
        cur = ctypes.c_void_p(0)
        self._check_cu(self._cuda.cuCtxGetCurrent(ctypes.byref(cur)), "cuCtxGetCurrent")
        pushed = False
        if not cur.value:
            self._check_cu(self._ctx_push(self._primary_ctx), "cuCtxPushCurrent")
            pushed = True
            ctx_id = int(self._primary_ctx.value or 0)
        else:
            ctx_id = int(cur.value)
        prev_ctx_id = self._active_ctx_id
        self._active_ctx_id = ctx_id
        try:
            yield ctx_id
        finally:
            self._active_ctx_id = prev_ctx_id
            if pushed:
                popped = ctypes.c_void_p(0)
                self._ctx_pop(ctypes.byref(popped))

    def _get_stream(self, ctx_id: int) -> ctypes.c_void_p:
        stream = self._streams.get(ctx_id)
        if stream is None:
            stream = ctypes.c_void_p(0)
            self._check_cu(self._cuda.cuStreamCreate(ctypes.byref(stream), _CU_STREAM_NON_BLOCKING), "cuStreamCreate")
            self._streams[ctx_id] = stream
        return stream

    def _compile_ptx(self) -> bytes:
        if self._ptx is not None:
            return self._ptx
        arch = f"compute_{self.cc_major}{self.cc_minor}"
        nv_ver = f"{self.nvrtc_version[0]}.{self.nvrtc_version[1]}"
        digest = hashlib.sha256(f"{arch}|{nv_ver}|v2|{_CUDA_SOURCE}".encode()).hexdigest()
        cache_path = _cache_dir() / f"hull_links_{arch}_{digest[:24]}.ptx"
        if cache_path.is_file():
            try:
                self._ptx = cache_path.read_bytes()
                return self._ptx
            except OSError:
                pass

        prog = ctypes.c_void_p(0)
        self._check_nvrtc(
            self._nvrtc.nvrtcCreateProgram(
                ctypes.byref(prog), _CUDA_SOURCE.encode("utf-8"), b"hull_links.cu", 0, None, None
            ),
            "nvrtcCreateProgram",
        )
        try:
            opts = [f"--gpu-architecture={arch}".encode("ascii"), b"--std=c++17", b"--fmad=false"]
            c_opts = (ctypes.c_char_p * len(opts))(*opts)
            err = self._nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
            if err != 0:
                log_size = ctypes.c_size_t(0)
                self._nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
                log_buf = ctypes.create_string_buffer(max(1, log_size.value))
                self._nvrtc.nvrtcGetProgramLog(prog, log_buf)
                log_txt = log_buf.value.decode("utf-8", errors="replace")
                raise CudaError(f"NVRTC compilation failed ({err}):\n{log_txt}")
            ptx_size = ctypes.c_size_t(0)
            self._check_nvrtc(self._nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size)), "nvrtcGetPTXSize")
            ptx_buf = ctypes.create_string_buffer(ptx_size.value)
            self._check_nvrtc(self._nvrtc.nvrtcGetPTX(prog, ptx_buf), "nvrtcGetPTX")
            ptx_bytes = ptx_buf.raw
        finally:
            self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=cache_path.parent, suffix=".tmp")
            tmp_path = Path(tmp_name)
            try:
                os.write(fd, ptx_bytes)
                os.close(fd)
                tmp_path.replace(cache_path)
            except OSError:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
        except OSError:
            pass

        self._ptx = ptx_bytes
        return ptx_bytes

    def get_function(self, ctx_id: int, name: str) -> ctypes.c_void_p:
        entry = self._modules.get(ctx_id)
        if entry is None:
            ptx = self._compile_ptx()
            mod = ctypes.c_void_p(0)
            self._check_cu(self._cuda.cuModuleLoadData(ctypes.byref(mod), ptx), "cuModuleLoadData")
            entry = (mod, {})
            self._modules[ctx_id] = entry
        mod, funcs = entry
        fn = funcs.get(name)
        if fn is None:
            fn = ctypes.c_void_p(0)
            self._check_cu(
                self._cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("ascii")),
                f"cuModuleGetFunction({name})",
            )
            funcs[name] = fn
        return fn

    def _current_ctx_id(self) -> int:
        if self._active_ctx_id is not None:
            return self._active_ctx_id
        cur = ctypes.c_void_p(0)
        self._check_cu(self._cuda.cuCtxGetCurrent(ctypes.byref(cur)), "cuCtxGetCurrent")
        return int(cur.value or self._primary_ctx.value or 0)

    def alloc(self, nbytes: int, ctx_id: int | None = None) -> DeviceBuffer:
        size = max(1, int(nbytes))
        ptr = ctypes.c_uint64(0)
        if self._use_async_alloc:
            stream = self._get_stream(self._current_ctx_id() if ctx_id is None else ctx_id)
            self._check_cu(self._mem_alloc_async(ctypes.byref(ptr), size, stream), f"cuMemAllocAsync({size})")
        else:
            self._check_cu(self._mem_alloc(ctypes.byref(ptr), size), f"cuMemAlloc({size})")
        return DeviceBuffer(self, ptr.value, size)

    def free_ptr(self, ptr: int) -> None:
        if ptr == 0:
            return
        with contextlib.suppress(Exception), _LOCK, self.context() as ctx_id:
            if self._use_async_alloc:
                stream = self._get_stream(ctx_id)
                self._mem_free_async(ptr, stream)
            else:
                self._mem_free(ptr)

    def htod(self, ctx_id: int, dst: DeviceBuffer, arr: npt.NDArray[Any]) -> None:
        if arr.nbytes == 0:
            return
        c_arr = np.ascontiguousarray(arr)
        stream = self._get_stream(ctx_id)
        self._check_cu(self._memcpy_htod(dst.ptr, c_arr.ctypes.data, c_arr.nbytes, stream), "cuMemcpyHtoDAsync")

    def upload(self, ctx_id: int, arr: npt.NDArray[Any]) -> DeviceBuffer:
        c_arr = np.ascontiguousarray(arr)
        buf = self.alloc(max(1, c_arr.nbytes), ctx_id=ctx_id)
        if c_arr.nbytes > 0:
            self.htod(ctx_id, buf, c_arr)
        return buf

    def dtoh(self, ctx_id: int, src: DeviceBuffer, shape: tuple[int, ...], dtype: Any) -> npt.NDArray[Any]:
        out = np.empty(shape, dtype=dtype)
        if out.nbytes > 0:
            stream = self._get_stream(ctx_id)
            self._check_cu(self._memcpy_dtoh(out.ctypes.data, src.ptr, out.nbytes, stream), "cuMemcpyDtoHAsync")
            self.sync(ctx_id)
        return out

    def dtod(self, ctx_id: int, dst: DeviceBuffer, src: DeviceBuffer, nbytes: int) -> None:
        if nbytes <= 0:
            return
        stream = self._get_stream(ctx_id)
        self._check_cu(self._memcpy_dtod(dst.ptr, src.ptr, nbytes, stream), "cuMemcpyDtoDAsync")

    def zero(self, ctx_id: int, buf: DeviceBuffer, nbytes: int | None = None) -> None:
        n = buf.nbytes if nbytes is None else nbytes
        if n <= 0:
            return
        stream = self._get_stream(ctx_id)
        self._check_cu(self._memset_d8(buf.ptr, 0, n, stream), "cuMemsetD8Async")

    def sync(self, ctx_id: int) -> None:
        stream = self._get_stream(ctx_id)
        self._check_cu(self._cuda.cuStreamSynchronize(stream), "cuStreamSynchronize")

    def launch(self, ctx_id: int, name: str, grid_x: int, block_x: int, *args: Any) -> None:
        if grid_x <= 0:
            return
        fn = self.get_function(ctx_id, name)
        stream = self._get_stream(ctx_id)
        c_args: list[Any] = []
        ptrs = (ctypes.c_void_p * len(args))()
        for i, a in enumerate(args):
            if isinstance(a, DeviceBuffer):
                v = ctypes.c_uint64(a.ptr)
            elif a is None:
                v = ctypes.c_uint64(0)
            elif isinstance(a, ctypes._SimpleCData):
                v = a
            elif isinstance(a, int):
                v = ctypes.c_int(a)
            elif isinstance(a, float):
                v = ctypes.c_double(a)
            else:
                raise TypeError(f"unsupported kernel arg type {type(a)!r}")
            c_args.append(v)
            ptrs[i] = ctypes.cast(ctypes.byref(v), ctypes.c_void_p)
        self._check_cu(
            self._cuda.cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, stream, ptrs, None),
            f"cuLaunchKernel({name})",
        )


class DeviceBuffer:
    """RAII wrapper for a CUDA device allocation."""

    __slots__ = ("_rt", "nbytes", "ptr")

    def __init__(self, rt: _CudaRuntime, ptr: int, nbytes: int) -> None:
        self._rt = rt
        self.ptr = ptr
        self.nbytes = nbytes

    def free(self) -> None:
        if self.ptr:
            ptr = self.ptr
            self.ptr = 0
            self._rt.free_ptr(ptr)

    def __del__(self) -> None:
        self.free()


def _get_runtime() -> _CudaRuntime | None:
    global _RUNTIME, _RUNTIME_CHECKED  # noqa: PLW0603
    if _RUNTIME_CHECKED:
        return _RUNTIME
    with _LOCK:
        if _RUNTIME_CHECKED:
            return _RUNTIME
        _RUNTIME_CHECKED = True
        cuda = _load_cuda_driver()
        nvrtc = _load_nvrtc_lib()
        if cuda is None or nvrtc is None:
            return None
        try:
            _RUNTIME = _CudaRuntime(cuda, nvrtc)
        except Exception as err:
            logger.debug("CUDA hull-links runtime unavailable: %s", err)
            _RUNTIME = None
        return _RUNTIME


def cuda_hull_links_available() -> bool:
    """Return ``True`` when the native CUDA C++ NVRTC hull-links engine can be used."""
    if os.environ.get(_SIM_DEVICE_ENV, "").strip().lower() == "cpu":
        return False
    if os.environ.get(_CUDA_ENABLE_ENV, "").strip().lower() in {"0", "false", "off", "no"}:
        return False
    return _get_runtime() is not None


# ---------------------------------------------------------------------------
# Public VRAM flat-grid handle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CudaFlatBuffer:
    """Shared VRAM allocation holding packed `(total_cells, LAYERS)` float32 floors and free heights."""

    floors: DeviceBuffer
    free: DeviceBuffer
    total_cells: int


@dataclass(frozen=True)
class CudaFlatGrid:
    """One hull field residing inside a shared `CudaFlatBuffer`."""

    buffer: CudaFlatBuffer
    origin: npt.NDArray[np.float32]
    offset: int
    nx: int
    ny: int


# ---------------------------------------------------------------------------
# Prefix sum helper
# ---------------------------------------------------------------------------


def _exclusive_scan_i32(rt: _CudaRuntime, ctx_id: int, d_in: DeviceBuffer, n: int) -> tuple[DeviceBuffer, int]:
    """Exclusive prefix sum of `n` int32 values in `d_in`; returns `(d_offsets[n+1], total)`."""
    d_out = rt.alloc((n + 1) * 4)
    if n == 0:
        rt.zero(ctx_id, d_out, 4)
        return d_out, 0
    num_blocks = (n + _SCAN_BLOCK - 1) // _SCAN_BLOCK
    if num_blocks == 1:
        rt.launch(ctx_id, "scan_block_i32", 1, _SCAN_BLOCK, d_in, d_out, None, n)
    else:
        d_block_sums = rt.alloc(num_blocks * 4)
        rt.launch(ctx_id, "scan_block_i32", num_blocks, _SCAN_BLOCK, d_in, d_out, d_block_sums, n)
        d_block_offsets, _ = _exclusive_scan_i32(rt, ctx_id, d_block_sums, num_blocks)
        rt.launch(ctx_id, "scan_add_block_i32", num_blocks, _SCAN_BLOCK, d_out, d_block_offsets, d_in, n)
    total_buf = np.empty(1, dtype=np.int32)
    stream = rt._get_stream(ctx_id)
    rt._check_cu(rt._memcpy_dtoh(total_buf.ctypes.data, d_out.ptr + n * 4, 4, stream), "cuMemcpyDtoHAsync(total)")
    rt.sync(ctx_id)
    return d_out, int(total_buf[0])


# ---------------------------------------------------------------------------
# Per-mesh VRAM cache (LBVH + non-wall tris + upright faces + upright sheets)
# ---------------------------------------------------------------------------


@dataclass
class _CudaLBVH:
    n_tris: int
    left_child: DeviceBuffer | None
    right_child: DeviceBuffer | None
    node_lo: DeviceBuffer | None
    node_hi: DeviceBuffer | None
    tri_lo: DeviceBuffer | None
    tri_hi: DeviceBuffer | None
    tri_v: DeviceBuffer | None
    tri_own: DeviceBuffer | None
    root_lo: tuple[float, float, float]
    root_hi: tuple[float, float, float]


def _expand_bits_10(v: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
    v = (v | (v << np.uint64(16))) & np.uint64(0x030000FF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x0300F00F)
    v = (v | (v << np.uint64(4))) & np.uint64(0x030C30C3)
    v = (v | (v << np.uint64(2))) & np.uint64(0x09249249)
    return v


def _build_cuda_lbvh(
    rt: _CudaRuntime,
    ctx_id: int,
    mesh: CollisionMesh,
    own_mask: npt.NDArray[np.bool_] | None,
    *,
    is_clip: bool,
) -> _CudaLBVH:
    """Build a float64 Karras-2012 LBVH in VRAM for closed solids (`is_clip=False` or `True`)."""
    face_ids = np.flatnonzero((mesh.clip_faces if is_clip else ~mesh.clip_faces) & ~mesh.sheet_faces)
    n = len(face_ids)
    if n == 0:
        return _CudaLBVH(0, None, None, None, None, None, None, None, None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    tri = np.asarray(mesh.vertices, np.float64)[mesh.faces[face_ids]]  # (n, 3, 3)
    tri_lo = tri.min(axis=1)
    tri_hi = tri.max(axis=1)
    root_lo = (float(tri_lo[:, 0].min()), float(tri_lo[:, 1].min()), float(tri_lo[:, 2].min()))
    root_hi = (float(tri_hi[:, 0].max()), float(tri_hi[:, 1].max()), float(tri_hi[:, 2].max()))

    if own_mask is None:
        own = np.ones(n, dtype=np.uint8)
    elif own_mask.size == 0:
        own = np.zeros(n, dtype=np.uint8)
    else:
        own = own_mask[face_ids].astype(np.uint8)

    if n == 1:
        return _CudaLBVH(
            1,
            None,
            None,
            None,
            None,
            rt.upload(ctx_id, tri_lo.astype(np.float64)),
            rt.upload(ctx_id, tri_hi.astype(np.float64)),
            rt.upload(ctx_id, tri.reshape(1, 9)),
            rt.upload(ctx_id, own),
            root_lo,
            root_hi,
        )

    centroids = 0.5 * (tri_lo + tri_hi)
    span = np.maximum(np.array(root_hi, np.float64) - np.array(root_lo, np.float64), 1e-9)
    norm = np.clip((centroids - np.array(root_lo, np.float64)) / span, 0.0, 1.0)
    qx = np.minimum((norm[:, 0] * 1024.0).astype(np.uint64), np.uint64(1023))
    qy = np.minimum((norm[:, 1] * 1024.0).astype(np.uint64), np.uint64(1023))
    qz = np.minimum((norm[:, 2] * 1024.0).astype(np.uint64), np.uint64(1023))
    morton30 = (_expand_bits_10(qx) << np.uint64(2)) | (_expand_bits_10(qy) << np.uint64(1)) | _expand_bits_10(qz)
    keys = (morton30 << np.uint64(32)) | np.arange(n, dtype=np.uint64)
    order = np.argsort(keys, kind="quicksort")

    d_keys = rt.upload(ctx_id, keys[order])
    d_tri_v = rt.upload(ctx_id, np.ascontiguousarray(tri[order].reshape(n, 9), dtype=np.float64))
    d_tri_lo = rt.upload(ctx_id, np.ascontiguousarray(tri_lo[order], dtype=np.float64))
    d_tri_hi = rt.upload(ctx_id, np.ascontiguousarray(tri_hi[order], dtype=np.float64))
    d_tri_own = rt.upload(ctx_id, np.ascontiguousarray(own[order], dtype=np.uint8))

    d_left = rt.alloc((n - 1) * 4)
    d_right = rt.alloc((n - 1) * 4)
    d_parent = rt.alloc((n - 1) * 4)
    d_leaf_parent = rt.alloc(n * 4)
    d_node_lo = rt.alloc((n - 1) * 3 * 8)
    d_node_hi = rt.alloc((n - 1) * 3 * 8)
    d_visited = rt.alloc((n - 1) * 4)
    rt.zero(ctx_id, d_visited)

    grid_int = (n - 1 + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(ctx_id, "lbvh_build_topology", grid_int, _BLOCK_SIZE, d_keys, d_left, d_right, d_parent, d_leaf_parent, n)
    grid_leaf = (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "lbvh_fit_aabbs",
        grid_leaf,
        _BLOCK_SIZE,
        d_left,
        d_right,
        d_parent,
        d_leaf_parent,
        d_tri_lo,
        d_tri_hi,
        d_node_lo,
        d_node_hi,
        d_visited,
        n,
    )
    rt.sync(ctx_id)
    return _CudaLBVH(n, d_left, d_right, d_node_lo, d_node_hi, d_tri_lo, d_tri_hi, d_tri_v, d_tri_own, root_lo, root_hi)


@dataclass
class _CudaMeshCache:
    cell: float
    # Non-wall triangles
    n_nw: int
    nw_tri: DeviceBuffer | None
    nw_lo: DeviceBuffer | None
    nw_hi: DeviceBuffer | None
    nw_thin_margin: DeviceBuffer | None
    nw_flags: DeviceBuffer | None
    # Upright faces (thin walls)
    n_up: int
    up_tri: DeviceBuffer | None
    up_normal: DeviceBuffer | None
    up_lo: DeviceBuffer | None
    up_hi: DeviceBuffer | None
    # Upright displacement sheets
    n_sh: int
    sh_tri: DeviceBuffer | None
    sh_lo: DeviceBuffer | None
    sh_hi: DeviceBuffer | None
    sh_ids: DeviceBuffer | None
    # Inside-solid LBVHs
    bvh_solid: _CudaLBVH | None
    bvh_clip: _CudaLBVH | None
    # Openings CSR for triangles.clip (unique sorted int64 cell keys + per-row intervals/masks)
    n_open_cells: int
    open_cell_keys: DeviceBuffer | None
    open_cell_offsets: DeviceBuffer | None
    open_low: DeviceBuffer | None
    open_high: DeviceBuffer | None
    open_mask: DeviceBuffer | None
    # Walked nav areas + 2D spatial bin grid for GPU-native `_chosen` / `_area_distance` when `found > LAYERS`
    n_walked: int
    w_lo_x: DeviceBuffer | None
    w_hi_x: DeviceBuffer | None
    w_lo_y: DeviceBuffer | None
    w_hi_y: DeviceBuffer | None
    w_z0: DeviceBuffer | None
    w_z1: DeviceBuffer | None
    w_z2: DeviceBuffer | None
    w_z3: DeviceBuffer | None
    w_bin_off: DeviceBuffer | None
    w_bin_ids: DeviceBuffer | None
    w_gx0: float
    w_gy0: float
    w_inv_bin: float
    w_nbx: int
    w_nby: int


def _build_walked_bins_2d(
    lo_x: npt.NDArray[np.float64],
    hi_x: npt.NDArray[np.float64],
    lo_y: npt.NDArray[np.float64],
    hi_y: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], float, float, float, int, int]:
    """Build a padded 2D CSR spatial bin grid over walked nav area AABBs (`pad = HULL_HALF_WIDTH + PAD`)."""
    n = len(lo_x)
    pad = 81.0 + 1e-6
    lx, hx = lo_x - pad, hi_x + pad
    ly, hy = lo_y - pad, hi_y + pad
    bsize = 64.0
    gx0 = float(np.floor(lx.min() / bsize) * bsize)
    gy0 = float(np.floor(ly.min() / bsize) * bsize)
    gx1 = float(np.ceil(hx.max() / bsize) * bsize)
    gy1 = float(np.ceil(hy.max() / bsize) * bsize)
    nbx = max(1, int(np.ceil((gx1 - gx0) / bsize)) + 1)
    nby = max(1, int(np.ceil((gy1 - gy0) / bsize)) + 1)
    while nbx * nby > 65_536:
        bsize *= 2.0
        nbx = max(1, int(np.ceil((gx1 - gx0) / bsize)) + 1)
        nby = max(1, int(np.ceil((gy1 - gy0) / bsize)) + 1)
    inv_b = 1.0 / bsize
    bx0 = np.clip(np.floor((lx - gx0) * inv_b).astype(np.int32), 0, nbx - 1)
    bx1 = np.clip(np.floor((hx - gx0) * inv_b).astype(np.int32), 0, nbx - 1)
    by0 = np.clip(np.floor((ly - gy0) * inv_b).astype(np.int32), 0, nby - 1)
    by1 = np.clip(np.floor((hy - gy0) * inv_b).astype(np.int32), 0, nby - 1)
    sx, sy = bx1 - bx0 + 1, by1 - by0 + 1
    cnt = sx.astype(np.int64) * sy.astype(np.int64)
    total = int(cnt.sum())
    if total == 0:
        return np.zeros(nbx * nby + 1, dtype=np.int32), np.zeros(0, dtype=np.int32), gx0, gy0, inv_b, nbx, nby
    owner = np.repeat(np.arange(n, dtype=np.int32), cnt)
    starts = np.empty(n, dtype=np.int64)
    starts[0] = 0
    if n > 1:
        np.cumsum(cnt[:-1], out=starts[1:])
    local = np.arange(total, dtype=np.int64) - np.repeat(starts, cnt)
    dx, dy = np.divmod(local, sy[owner])
    b_idx = (bx0[owner] + dx.astype(np.int32)) * nby + (by0[owner] + dy.astype(np.int32))
    order = np.argsort(b_idx, kind="quicksort")
    bin_ids = np.ascontiguousarray(owner[order], dtype=np.int32)
    counts = np.bincount(b_idx, minlength=nbx * nby).astype(np.int32, copy=False)
    bin_off = np.empty(nbx * nby + 1, dtype=np.int32)
    bin_off[0] = 0
    np.cumsum(counts, out=bin_off[1:])
    return bin_off, bin_ids, gx0, gy0, inv_b, nbx, nby


def _upload_walked_grid(
    rt: _CudaRuntime,
    ctx_id: int,
    walked: npt.NDArray[np.float64] | None,
) -> tuple[
    int,
    DeviceBuffer | None,
    DeviceBuffer | None,
    DeviceBuffer | None,
    DeviceBuffer | None,
    DeviceBuffer | None,
    DeviceBuffer | None,
    DeviceBuffer | None,
    DeviceBuffer | None,
    DeviceBuffer | None,
    DeviceBuffer | None,
    float,
    float,
    float,
    int,
    int,
]:
    """Pack walked nav area corners and a padded 2D CSR spatial bin grid into VRAM."""
    if walked is None or len(walked) == 0:
        return 0, None, None, None, None, None, None, None, None, None, None, 0.0, 0.0, 1.0, 0, 0
    corners = np.asarray(walked, dtype=np.float64).reshape(-1, 4, 3)
    lo_x = np.ascontiguousarray(corners[:, :, 0].min(axis=1), dtype=np.float64)
    hi_x = np.ascontiguousarray(corners[:, :, 0].max(axis=1), dtype=np.float64)
    lo_y = np.ascontiguousarray(corners[:, :, 1].min(axis=1), dtype=np.float64)
    hi_y = np.ascontiguousarray(corners[:, :, 1].max(axis=1), dtype=np.float64)
    bin_off, bin_ids, gx0, gy0, inv_b, nbx, nby = _build_walked_bins_2d(lo_x, hi_x, lo_y, hi_y)
    return (
        len(corners),
        rt.upload(ctx_id, lo_x),
        rt.upload(ctx_id, hi_x),
        rt.upload(ctx_id, lo_y),
        rt.upload(ctx_id, hi_y),
        rt.upload(ctx_id, np.ascontiguousarray(corners[:, 0, 2], dtype=np.float64)),
        rt.upload(ctx_id, np.ascontiguousarray(corners[:, 1, 2], dtype=np.float64)),
        rt.upload(ctx_id, np.ascontiguousarray(corners[:, 2, 2], dtype=np.float64)),
        rt.upload(ctx_id, np.ascontiguousarray(corners[:, 3, 2], dtype=np.float64)),
        rt.upload(ctx_id, bin_off),
        rt.upload(ctx_id, bin_ids),
        gx0,
        gy0,
        inv_b,
        nbx,
        nby,
    )


def _pack_openings_csr(
    openings: Any,
    *,
    clip: bool,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.uint64],
]:
    """Pack `openings` rows matching `clip` into CSR arrays keyed by unique sorted int64 cell keys."""
    empty = (
        np.zeros(0, np.int64),
        np.zeros(1, np.int32),
        np.zeros(0, np.float32),
        np.zeros(0, np.float32),
        np.zeros(0, np.uint64),
    )
    if openings is None:
        return empty
    rows, keys = openings._rows[clip]
    if len(rows) == 0:
        return empty
    if len(keys) > 1 and bool(np.any(keys[1:] < keys[:-1])):
        order = np.argsort(keys, kind="stable")
        rows = rows[order]
        keys = keys[order]
    starts = np.flatnonzero(np.concatenate([[True], keys[1:] != keys[:-1]]))
    cell_keys = np.ascontiguousarray(keys[starts], dtype=np.int64)
    cell_offsets = np.ascontiguousarray(np.concatenate([starts, [len(rows)]]), dtype=np.int32)
    low = np.ascontiguousarray(openings.low[rows], dtype=np.float32)
    high = np.ascontiguousarray(openings.high[rows], dtype=np.float32)
    mask = np.ascontiguousarray(openings.mask[rows], dtype=np.uint64)
    return cell_keys, cell_offsets, low, high, mask


def _upload_non_wall_tris(
    rt: _CudaRuntime, ctx_id: int, triangles: MeshTriangles, cell: float
) -> tuple[
    int, DeviceBuffer | None, DeviceBuffer | None, DeviceBuffer | None, DeviceBuffer | None, DeviceBuffer | None
]:
    nw_ids, nw_nz, nw_lo, nw_hi = _non_wall_index(triangles)
    n_nw = len(nw_ids)
    if n_nw == 0:
        return 0, None, None, None, None, None
    nw_tri_np = np.ascontiguousarray(triangles.tri[nw_ids].reshape(n_nw, 9), dtype=np.float64)
    spans = nw_hi[:, :2] - nw_lo[:, :2]
    thin_margin = np.maximum(float(cell) - spans, 0.0) * 0.5
    may_widen = _may_widen(triangles, nw_ids, nw_nz, cell)
    thin_face = may_widen & (spans.min(axis=1) < float(cell))
    crossing, walkable = _faces(triangles.sheet[nw_ids], nw_nz)
    flags = (
        may_widen.astype(np.uint8)
        | (thin_face.astype(np.uint8) << np.uint8(1))
        | (walkable.astype(np.uint8) << np.uint8(2))
        | ((crossing + 1).astype(np.uint8) << np.uint8(3))
    )
    return (
        n_nw,
        rt.upload(ctx_id, nw_tri_np),
        rt.upload(ctx_id, np.ascontiguousarray(nw_lo, dtype=np.float64)),
        rt.upload(ctx_id, np.ascontiguousarray(nw_hi, dtype=np.float64)),
        rt.upload(ctx_id, np.ascontiguousarray(thin_margin, dtype=np.float64)),
        rt.upload(ctx_id, flags),
    )


def _get_static_mesh_cache(
    rt: _CudaRuntime, ctx_id: int, triangles: MeshTriangles, cell: float
) -> tuple[tuple[Any, ...], bool]:
    static_key = ("cuda_static_mesh", float(cell), bool(triangles.clip))
    static = triangles._gpu_cache.get(static_key)
    if static is not None:
        return static, False

    n_nw, d_nw_tri, d_nw_lo, d_nw_hi, d_nw_tm, d_nw_fl = _upload_non_wall_tris(rt, ctx_id, triangles, cell)
    up = triangles.upright
    n_up = len(up.ids)
    if n_up > 0:
        d_up_tri = rt.upload(ctx_id, np.ascontiguousarray(triangles.tri[up.ids].reshape(n_up, 9), dtype=np.float64))
        d_up_norm = rt.upload(ctx_id, np.ascontiguousarray(up.normal, dtype=np.float64))
        d_up_lo = rt.upload(ctx_id, np.ascontiguousarray(up.lo, dtype=np.float64))
        d_up_hi = rt.upload(ctx_id, np.ascontiguousarray(up.hi, dtype=np.float64))
    else:
        d_up_tri = d_up_norm = d_up_lo = d_up_hi = None

    sh_ids_np, sh_lo_np, sh_hi_np = _upright_sheet_index(triangles, cell)
    n_sh = len(sh_ids_np)
    if n_sh > 0:
        d_sh_tri = rt.upload(ctx_id, np.ascontiguousarray(triangles.tri[sh_ids_np].reshape(n_sh, 9), dtype=np.float64))
        d_sh_lo = rt.upload(ctx_id, np.ascontiguousarray(sh_lo_np, dtype=np.float64))
        d_sh_hi = rt.upload(ctx_id, np.ascontiguousarray(sh_hi_np, dtype=np.float64))
        d_sh_ids = rt.upload(ctx_id, np.ascontiguousarray(sh_ids_np, dtype=np.int32))
    else:
        d_sh_tri = d_sh_lo = d_sh_hi = d_sh_ids = None

    bvh_solid: _CudaLBVH | None = None
    bvh_clip: _CudaLBVH | None = None
    if triangles.mesh is not None:
        bvh_solid = _build_cuda_lbvh(rt, ctx_id, triangles.mesh, triangles.own, is_clip=False)
        if triangles.clip:
            bvh_clip = _build_cuda_lbvh(rt, ctx_id, triangles.mesh, triangles.own, is_clip=True)
    static = (
        n_nw,
        d_nw_tri,
        d_nw_lo,
        d_nw_hi,
        d_nw_tm,
        d_nw_fl,
        n_up,
        d_up_tri,
        d_up_norm,
        d_up_lo,
        d_up_hi,
        n_sh,
        d_sh_tri,
        d_sh_lo,
        d_sh_hi,
        d_sh_ids,
        bvh_solid,
        bvh_clip,
    )
    triangles._gpu_cache[static_key] = static
    return static, True


def _get_openings_cache(
    rt: _CudaRuntime, ctx_id: int, triangles: MeshTriangles, openings_id: int
) -> tuple[tuple[Any, ...], bool]:
    openings_key = ("cuda_openings_csr", openings_id, bool(triangles.clip))
    open_entry = triangles._gpu_cache.get(openings_key)
    if open_entry is not None:
        return open_entry, False
    n_open_cells = 0
    d_open_keys: DeviceBuffer | None = None
    d_open_offsets: DeviceBuffer | None = None
    d_open_low: DeviceBuffer | None = None
    d_open_high: DeviceBuffer | None = None
    d_open_mask: DeviceBuffer | None = None
    if triangles.mesh is not None:
        o_keys, o_offsets, o_low, o_high, o_mask = _pack_openings_csr(triangles.mesh.openings, clip=triangles.clip)
        if len(o_keys):
            n_open_cells = len(o_keys)
            d_open_keys = rt.upload(ctx_id, o_keys)
            d_open_offsets = rt.upload(ctx_id, o_offsets)
            d_open_low = rt.upload(ctx_id, o_low)
            d_open_high = rt.upload(ctx_id, o_high)
            d_open_mask = rt.upload(ctx_id, o_mask)
    open_entry = (n_open_cells, d_open_keys, d_open_offsets, d_open_low, d_open_high, d_open_mask)
    triangles._gpu_cache[openings_key] = open_entry
    return open_entry, True


def _get_mesh_cache(rt: _CudaRuntime, ctx_id: int, triangles: MeshTriangles, cell: float) -> _CudaMeshCache:
    openings_id = 0 if (triangles.mesh is None or triangles.mesh.openings is None) else id(triangles.mesh.openings)
    walked_arr = None if triangles.mesh is None else triangles.mesh.walked
    walked_id = 0 if walked_arr is None else id(walked_arr)
    gpu_cache = triangles._gpu_cache
    key = ("cuda_mesh_cache", float(cell), openings_id, walked_id, bool(triangles.clip))
    cached = gpu_cache.get(key)
    if cached is not None:
        return cached

    static, sync_static = _get_static_mesh_cache(rt, ctx_id, triangles, cell)
    open_entry, sync_open = _get_openings_cache(rt, ctx_id, triangles, openings_id)
    walked_key = ("cuda_walked_grid", walked_id)
    walked_entry = gpu_cache.get(walked_key)
    sync_walked = walked_entry is None
    if walked_entry is None:
        walked_entry = _upload_walked_grid(rt, ctx_id, walked_arr)
        gpu_cache[walked_key] = walked_entry

    if sync_static or sync_open or sync_walked:
        rt.sync(ctx_id)
    cache = _CudaMeshCache(float(cell), *static, *open_entry, *walked_entry)
    gpu_cache[key] = cache
    return cache


# ---------------------------------------------------------------------------
# Grid construction in native CUDA C++
# ---------------------------------------------------------------------------

_MAX_BATCH_CELLS: Final = 1_500_000


@dataclass(frozen=True)
class _BatchCtx:
    rt: _CudaRuntime
    ctx_id: int
    cache: _CudaMeshCache
    triangles: MeshTriangles
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]]
    origins: npt.NDArray[np.float64]
    nxs: npt.NDArray[np.int32]
    nys: npt.NDArray[np.int32]
    cell_offsets: npt.NDArray[np.int32]
    d_origins: DeviceBuffer
    d_nxs: DeviceBuffer
    d_nys: DeviceBuffer
    d_bounds: DeviceBuffer
    d_zspan: DeviceBuffer
    d_z_hi: DeviceBuffer
    d_cell_offsets: DeviceBuffer
    n_boxes: int
    total_cells: int
    cell: float
    u_lo_x: float = -math.inf
    u_lo_y: float = -math.inf
    u_lo_z: float = -math.inf
    u_hi_x: float = math.inf
    u_hi_y: float = math.inf
    u_hi_z: float = math.inf
    up_u_lo_x: float = -math.inf
    up_u_lo_y: float = -math.inf
    up_u_hi_x: float = math.inf
    up_u_hi_y: float = math.inf


@dataclass(frozen=True)
class _CompactedPatchData:
    g_rays: npt.NDArray[np.int32]
    flags: npt.NDArray[np.uint8]
    is_full: npt.NDArray[np.uint8]
    inside: npt.NDArray[np.uint8]
    entered: npt.NDArray[np.int32]
    hit_offsets: npt.NDArray[np.int32]
    hit_z: npt.NDArray[np.float64]
    hit_face: npt.NDArray[np.int32]
    hit_meta: npt.NDArray[np.uint8]
    sh_offsets: npt.NDArray[np.int32] | None
    sh_lo: npt.NDArray[np.float64] | None
    sh_hi: npt.NDArray[np.float64] | None


def _collect_box_flagged_hits(
    c_indices: npt.NDArray[np.int64],
    base: int,
    face_base: int,
    data: _CompactedPatchData,
) -> tuple[
    list[npt.NDArray[np.int64]],
    list[npt.NDArray[np.float64]],
    list[npt.NDArray[np.int64]],
    list[npt.NDArray[np.int64]],
    list[npt.NDArray[np.bool_]],
    list[npt.NDArray[np.bool_]],
]:
    local_rays: list[npt.NDArray[np.int64]] = []
    zs: list[npt.NDArray[np.float64]] = []
    faces: list[npt.NDArray[np.int64]] = []
    steps: list[npt.NDArray[np.int64]] = []
    walks: list[npt.NDArray[np.bool_]] = []
    inners: list[npt.NDArray[np.bool_]] = []
    for ci in c_indices.tolist():
        s, e = int(data.hit_offsets[ci]), int(data.hit_offsets[ci + 1])
        if s == e:
            continue
        hz = data.hit_z[s:e]
        hf = data.hit_face[s:e].astype(np.int64)
        hm = data.hit_meta[s:e]
        if data.flags[ci] & 2:
            vert = hf < face_base
            hz, hf, hm = hz[vert], hf[vert], hm[vert]
        if len(hz) == 0:
            continue
        gr = int(data.g_rays[ci])
        local_rays.append(np.full(len(hz), gr - base, dtype=np.int64))
        zs.append(hz)
        faces.append(hf)
        steps.append((hm & 3).astype(np.int64) - 1)
        walks.append(((hm & 4) != 0).astype(np.bool_))
        inners.append(((hm & 8) != 0).astype(np.bool_))
    return local_rays, zs, faces, steps, walks, inners


def _reconstruct_box_sheet_walls(open_ci: npt.NDArray[np.int64], base: int, data: _CompactedPatchData) -> SheetWalls:
    w_r, w_lo, w_hi = [], [], []
    if data.sh_offsets is not None and data.sh_lo is not None and data.sh_hi is not None:
        for ci in open_ci.tolist():
            ss, se = int(data.sh_offsets[ci]), int(data.sh_offsets[ci + 1])
            c = se - ss
            if c > 0:
                gr = int(data.g_rays[ci])
                w_r.append(np.full(c, gr - base, np.int64))
                w_lo.append(data.sh_lo[ss:se])
                w_hi.append(data.sh_hi[ss:se])
    if w_r:
        return SheetWalls(
            np.concatenate(w_r),
            np.concatenate(w_lo),
            np.concatenate(w_hi),
            np.zeros(sum(len(x) for x in w_r), np.int64),
        )
    empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
    return SheetWalls(empty_i, empty_f, empty_f, empty_i)


def _reconstruct_opening_hits(
    bc: _BatchCtx,
    b: int,
    open_ci: npt.NDArray[np.int64],
    collected: tuple[
        list[npt.NDArray[np.int64]],
        list[npt.NDArray[np.float64]],
        list[npt.NDArray[np.int64]],
        list[npt.NDArray[np.int64]],
        list[npt.NDArray[np.bool_]],
        list[npt.NDArray[np.bool_]],
    ],
    data: _CompactedPatchData,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
]:
    local_rays, zs, faces, steps, walks, inners = collected
    base, nx, ny = int(bc.cell_offsets[b]), int(bc.nxs[b]), int(bc.nys[b])
    origin_f32 = bc.origins[b].astype(np.float32)
    top = float(bc.requests[b][1][1])

    v_rays = np.concatenate(local_rays) if local_rays else np.zeros(0, np.int64)
    v_z = np.concatenate(zs) if zs else np.zeros(0, np.float64)
    v_face = np.concatenate(faces) if faces else np.zeros(0, np.int64)
    v_step = np.concatenate(steps) if steps else np.zeros(0, np.int64)
    v_walk = np.concatenate(walks) if walks else np.zeros(0, np.bool_)
    v_inner = np.concatenate(inners) if inners else np.zeros(0, np.bool_)

    u_faces, inv_f = np.unique(v_face, return_inverse=True)
    f_step = np.zeros(len(u_faces), np.int64)
    f_walk = np.zeros(len(u_faces), np.bool_)
    if len(v_face):
        f_step[inv_f] = v_step
        f_walk[inv_f] = v_walk
    base_fh = FieldHits(origin_f32, nx, ny, v_rays, inv_f.astype(np.int64), v_z, f_step, f_walk, None, inner=v_inner)

    in_rays: list[npt.NDArray[np.int64]] = []
    in_heights: list[npt.NDArray[np.float64]] = []
    in_steps: list[npt.NDArray[np.int64]] = []
    for k in (0, 1):
        bit = 1 << k
        ok_gr = [int(data.g_rays[ci]) for ci in open_ci.tolist() if (data.inside[ci] & bit) and data.entered[ci] <= k]
        if ok_gr:
            in_rays.append(np.array([gr - base for gr in ok_gr], np.int64))
            in_heights.append(np.full(len(ok_gr), top + (2 - k) * 2 * _WALL_EDGE, np.float64))
            in_steps.append(np.ones(len(ok_gr), np.int64))
    started = np.zeros(nx * ny, np.int64)
    if in_rays:
        np.add.at(started, np.concatenate(in_rays), 1)
    cuts = _open_undersides(_begun(base_fh, in_rays, in_heights, in_steps), bc.triangles, bc.cell)

    walls = _reconstruct_box_sheet_walls(open_ci, base, data)
    empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
    extra_r: list[npt.NDArray[np.int64]] = [*in_rays, cuts[0]]
    extra_z: list[npt.NDArray[np.float64]] = [*in_heights, cuts[1]]
    extra_s: list[npt.NDArray[np.int64]] = [*in_steps, cuts[2]]
    if len(walls.rays):
        lr, lz, ls, _ = _left_inside(base_fh, started, cuts, walls)
        extra_r.append(lr)
        extra_z.append(lz)
        extra_s.append(ls)
    starts_n = sum(len(x) for x in extra_r)
    if len(walls.rays):
        extra_r.extend([walls.rays, walls.rays])
        extra_z.extend([walls.high + _WALL_EDGE, walls.low - _WALL_EDGE])
        extra_s.extend([np.ones(len(walls.rays), np.int64), -np.ones(len(walls.rays), np.int64)])
    more_r = np.concatenate(extra_r) if extra_r else empty_i
    more_z = np.concatenate(extra_z) if extra_z else empty_f
    more_s = np.concatenate(extra_s) if extra_s else empty_i
    more_w = (
        np.concatenate([np.zeros(starts_n, np.bool_), more_s[starts_n:] > 0]) if len(more_s) else np.zeros(0, np.bool_)
    )
    return (
        np.concatenate([v_rays, more_r]),
        np.concatenate([inv_f.astype(np.int64), len(u_faces) + np.arange(len(more_r), dtype=np.int64)]),
        np.concatenate([v_z, more_z]),
        np.concatenate([f_step, more_s]),
        np.concatenate([f_walk, more_w]),
        np.concatenate([v_inner, np.ones(len(more_r), np.bool_)]),
    )


def _gather_compacted_sheets(
    bc: _BatchCtx,
    patch_count: int,
    d_g_rays: DeviceBuffer,
    d_c_sh_counts: DeviceBuffer,
    buffers: dict[str, DeviceBuffer | None],
) -> tuple[npt.NDArray[np.int32] | None, npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None]:
    d_sh_off = buffers["sh_ray_offsets"]
    d_sh_cnt = buffers["sh_joined_counts"]
    d_sh_lo = buffers["sh_low"]
    d_sh_hi = buffers["sh_high"]
    if d_sh_off is None or d_sh_cnt is None or d_sh_lo is None or d_sh_hi is None:
        return None, None, None
    rt, ctx_id = bc.rt, bc.ctx_id
    d_c_sh_offsets, total_flagged_sh = _exclusive_scan_i32(rt, ctx_id, d_c_sh_counts, patch_count)
    c_sh_offsets = rt.dtoh(ctx_id, d_c_sh_offsets, (patch_count + 1,), np.int32)
    if total_flagged_sh <= 0:
        return c_sh_offsets, None, None
    d_c_sh_lo = rt.alloc(total_flagged_sh * 8, ctx_id=ctx_id)
    d_c_sh_hi = rt.alloc(total_flagged_sh * 8, ctx_id=ctx_id)
    grid_flagged = (patch_count + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "gather_flagged_sheets_kernel",
        grid_flagged,
        _BLOCK_SIZE,
        d_g_rays,
        d_sh_off,
        d_sh_cnt,
        d_sh_lo,
        d_sh_hi,
        d_c_sh_offsets,
        d_c_sh_lo,
        d_c_sh_hi,
        patch_count,
    )
    return (
        c_sh_offsets,
        rt.dtoh(ctx_id, d_c_sh_lo, (total_flagged_sh,), np.float64),
        rt.dtoh(ctx_id, d_c_sh_hi, (total_flagged_sh,), np.float64),
    )


def _download_compacted_patch_data(
    bc: _BatchCtx,
    patch_count: int,
    d_patch_flags: DeviceBuffer,
    buffers: dict[str, DeviceBuffer | None],
) -> tuple[DeviceBuffer, _CompactedPatchData]:
    """Compact only the `patch_count` flagged rays on GPU and download their tiny hit/sheet slices."""
    rt, ctx_id, tc = bc.rt, bc.ctx_id, bc.total_cells
    d_ray_offsets = buffers["ray_offsets"]
    d_is_full = buffers["is_full"]
    d_inside = buffers["inside_flags"]
    d_entered = buffers["ray_entered"]
    assert d_ray_offsets is not None
    assert d_is_full is not None
    assert d_inside is not None
    assert d_entered is not None

    d_cursor = rt.alloc(4, ctx_id=ctx_id)
    rt.zero(ctx_id, d_cursor)
    d_g_rays = rt.alloc(patch_count * 4, ctx_id=ctx_id)
    d_flags = rt.alloc(patch_count, ctx_id=ctx_id)
    d_c_is_full = rt.alloc(patch_count, ctx_id=ctx_id)
    d_c_inside = rt.alloc(patch_count, ctx_id=ctx_id)
    d_c_entered = rt.alloc(patch_count * 4, ctx_id=ctx_id)
    d_c_hit_counts = rt.alloc(patch_count * 4, ctx_id=ctx_id)
    d_c_sh_counts = rt.alloc(patch_count * 4, ctx_id=ctx_id)

    grid_cells = (tc + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "compact_flagged_rays_kernel",
        grid_cells,
        _BLOCK_SIZE,
        d_patch_flags,
        d_ray_offsets,
        buffers["sh_joined_counts"],
        d_is_full,
        d_inside,
        d_entered,
        d_cursor,
        d_g_rays,
        d_flags,
        d_c_is_full,
        d_c_inside,
        d_c_entered,
        d_c_hit_counts,
        d_c_sh_counts,
        tc,
    )

    d_c_hit_offsets, total_flagged_hits = _exclusive_scan_i32(rt, ctx_id, d_c_hit_counts, patch_count)
    grid_flagged = (patch_count + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    d_hit_z, d_hit_face, d_hit_meta = buffers["hit_z"], buffers["hit_face"], buffers["hit_meta"]
    if total_flagged_hits > 0 and d_hit_z is not None and d_hit_face is not None and d_hit_meta is not None:
        d_c_hit_z = rt.alloc(total_flagged_hits * 8, ctx_id=ctx_id)
        d_c_hit_face = rt.alloc(total_flagged_hits * 4, ctx_id=ctx_id)
        d_c_hit_meta = rt.alloc(total_flagged_hits, ctx_id=ctx_id)
        rt.launch(
            ctx_id,
            "gather_flagged_hits_kernel",
            grid_flagged,
            _BLOCK_SIZE,
            d_g_rays,
            d_ray_offsets,
            d_hit_z,
            d_hit_face,
            d_hit_meta,
            d_c_hit_offsets,
            d_c_hit_z,
            d_c_hit_face,
            d_c_hit_meta,
            patch_count,
        )
        c_hit_z = rt.dtoh(ctx_id, d_c_hit_z, (total_flagged_hits,), np.float64)
        c_hit_face = rt.dtoh(ctx_id, d_c_hit_face, (total_flagged_hits,), np.int32)
        c_hit_meta = rt.dtoh(ctx_id, d_c_hit_meta, (total_flagged_hits,), np.uint8)
    else:
        c_hit_z = np.zeros(0, np.float64)
        c_hit_face = np.zeros(0, np.int32)
        c_hit_meta = np.zeros(0, np.uint8)

    c_sh_offsets, c_sh_lo, c_sh_hi = _gather_compacted_sheets(bc, patch_count, d_g_rays, d_c_sh_counts, buffers)
    data = _CompactedPatchData(
        g_rays=rt.dtoh(ctx_id, d_g_rays, (patch_count,), np.int32),
        flags=rt.dtoh(ctx_id, d_flags, (patch_count,), np.uint8),
        is_full=rt.dtoh(ctx_id, d_c_is_full, (patch_count,), np.uint8),
        inside=rt.dtoh(ctx_id, d_c_inside, (patch_count,), np.uint8),
        entered=rt.dtoh(ctx_id, d_c_entered, (patch_count,), np.int32),
        hit_offsets=rt.dtoh(ctx_id, d_c_hit_offsets, (patch_count + 1,), np.int32),
        hit_z=c_hit_z,
        hit_face=c_hit_face,
        hit_meta=c_hit_meta,
        sh_offsets=c_sh_offsets,
        sh_lo=c_sh_lo,
        sh_hi=c_sh_hi,
    )
    return d_g_rays, data


def _compute_patched_layers_host(
    bc: _BatchCtx,
    data: _CompactedPatchData,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Compute patched `(floors, free)` rows on host for ONLY the compacted flagged rays."""
    n_flagged = len(data.g_rays)
    patched_floors = np.full((n_flagged, LAYERS), -np.inf, np.float32)
    patched_free = np.zeros((n_flagged, LAYERS), np.float32)
    if n_flagged == 0:
        return patched_floors, patched_free

    g_rays_i64 = data.g_rays.astype(np.int64)
    box_ids = np.searchsorted(bc.cell_offsets, g_rays_i64, side="right") - 1
    walked = None if bc.triangles.mesh is None else bc.triangles.mesh.walked

    for b in np.unique(box_ids).tolist():
        c_idx = np.flatnonzero(box_ids == b)
        base, nx, ny = int(bc.cell_offsets[b]), int(bc.nxs[b]), int(bc.nys[b])
        collected = _collect_box_flagged_hits(c_idx, base, bc.cache.n_nw, data)
        has_open = bool(np.any(data.flags[c_idx] & 2))
        if has_open and bc.triangles.mesh is not None and bc.triangles.mesh.openings is not None:
            open_ci = c_idx[(data.flags[c_idx] & 2) != 0]
            all_r, all_f, all_z, all_c, all_w, all_in = _reconstruct_opening_hits(bc, b, open_ci, collected, data)
        else:
            if not collected[0]:
                continue
            all_r = np.concatenate(collected[0])
            all_z = np.concatenate(collected[1])
            raw_f = np.concatenate(collected[2])
            all_s = np.concatenate(collected[3])
            all_wk = np.concatenate(collected[4])
            all_in = np.concatenate(collected[5])
            u_faces, inv_f = np.unique(raw_f, return_inverse=True)
            all_c = np.zeros(len(u_faces), np.int64)
            all_w = np.zeros(len(u_faces), np.bool_)
            all_c[inv_f] = all_s
            all_w[inv_f] = all_wk
            all_f = inv_f.astype(np.int64)

        origin_f32 = bc.origins[b].astype(np.float32)
        fh = FieldHits(
            origin_f32, nx, ny, all_r, all_f, all_z, all_c, all_w, None, cell=bc.cell, walked=walked, inner=all_in
        )
        fl_box = np.full((nx, ny, LAYERS), -np.inf, np.float32)
        fr_box = np.zeros((nx, ny, LAYERS), np.float32)
        if len(all_r):
            order = _hit_order(all_r, all_f, all_c[all_f], all_z)
            _fill_layers(
                floors=fl_box,
                free=fr_box,
                rays=all_r[order],
                heights=all_z[order],
                faces=all_f[order],
                crossing=all_c,
                walkable=all_w,
                ny=ny,
                inner=all_in[order],
                from_area=lambda ray, floor, _fh=fh: _area_distance(_fh, ray, floor),
            )
        fl_flat, fr_flat = fl_box.reshape(-1, LAYERS), fr_box.reshape(-1, LAYERS)
        for ci in c_idx.tolist():
            lr = int(data.g_rays[ci]) - base
            patched_floors[ci] = fl_flat[lr]
            patched_free[ci] = fr_flat[lr]
            if data.is_full[ci] and not np.isfinite(patched_floors[ci]).any():
                patched_floors[ci, 0] = np.inf

    return patched_floors, patched_free


def _patch_special_rays_host(
    bc: _BatchCtx,
    patch_count: int,
    d_patch_flags: DeviceBuffer,
    buffers: dict[str, DeviceBuffer | None],
    *,
    d_floors: DeviceBuffer,
    d_free: DeviceBuffer,
) -> None:
    """Resolve rare flagged rays (`found > LAYERS` or opening fallback) via compacted gather/scatter."""
    if patch_count <= 0:
        return
    rt, ctx_id = bc.rt, bc.ctx_id
    d_g_rays, data = _download_compacted_patch_data(bc, patch_count, d_patch_flags, buffers)
    patched_floors, patched_free = _compute_patched_layers_host(bc, data)

    d_patched_floors = rt.upload(ctx_id, np.ascontiguousarray(patched_floors, dtype=np.float32))
    d_patched_free = rt.upload(ctx_id, np.ascontiguousarray(patched_free, dtype=np.float32))
    grid_flagged = (patch_count + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "scatter_patched_layers_kernel",
        grid_flagged,
        _BLOCK_SIZE,
        d_g_rays,
        d_patched_floors,
        d_patched_free,
        d_floors,
        d_free,
        patch_count,
    )
    rt.sync(ctx_id)


def _run_inside_stage(bc: _BatchCtx) -> DeviceBuffer:
    d_inside_flags = bc.rt.alloc(bc.total_cells)
    bc.rt.zero(bc.ctx_id, d_inside_flags)
    d0, d1 = _INSIDE_DIRECTIONS[0], _INSIDE_DIRECTIONS[1]
    grid_cells = (bc.total_cells + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    for bvh, bit_mask in ((bc.cache.bvh_solid, 1), (bc.cache.bvh_clip, 2)):
        if bvh is not None and bvh.n_tris > 0:
            bc.rt.launch(
                bc.ctx_id,
                "inside_solid_grids",
                grid_cells,
                _BLOCK_SIZE,
                bvh.left_child,
                bvh.right_child,
                bvh.node_lo,
                bvh.node_hi,
                bvh.tri_lo,
                bvh.tri_hi,
                bvh.tri_v,
                bvh.tri_own,
                bvh.n_tris,
                bvh.root_lo[0],
                bvh.root_lo[1],
                bvh.root_lo[2],
                bvh.root_hi[0],
                bvh.root_hi[1],
                bvh.root_hi[2],
                float(d0[0]),
                float(d0[1]),
                float(d0[2]),
                float(d1[0]),
                float(d1[1]),
                float(d1[2]),
                bc.d_origins,
                bc.d_nys,
                bc.d_z_hi,
                bc.d_cell_offsets,
                bc.n_boxes,
                float(bc.cell),
                d_inside_flags,
                ctypes.c_uint8(bit_mask),
                bc.total_cells,
            )
    return d_inside_flags


def _run_vertical_count_stage(
    bc: _BatchCtx,
) -> tuple[DeviceBuffer, DeviceBuffer, DeviceBuffer | None, DeviceBuffer | None, int]:
    rt, ctx_id, cache = bc.rt, bc.ctx_id, bc.cache
    d_ray_counts = rt.alloc(bc.total_cells * 4)
    d_ray_entered = rt.alloc(bc.total_cells * 4)
    rt.zero(ctx_id, d_ray_counts)
    rt.zero(ctx_id, d_ray_entered)
    if cache.n_nw == 0:
        return d_ray_counts, d_ray_entered, None, None, 0
    d_cnt = rt.alloc(4)
    rt.zero(ctx_id, d_cnt)
    grid_nw = (cache.n_nw + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "filter_nw_tris",
        grid_nw,
        _BLOCK_SIZE,
        cache.nw_lo,
        cache.nw_hi,
        cache.nw_tri,
        cache.n_nw,
        bc.d_bounds,
        bc.d_zspan,
        bc.n_boxes,
        bc.u_lo_x,
        bc.u_lo_y,
        bc.u_lo_z,
        bc.u_hi_x,
        bc.u_hi_y,
        bc.u_hi_z,
        None,
        None,
        d_cnt,
    )
    n_nw_pairs = int(rt.dtoh(ctx_id, d_cnt, (1,), np.int32)[0])
    if n_nw_pairs == 0:
        return d_ray_counts, d_ray_entered, None, None, 0
    d_nw_pbox = rt.alloc(n_nw_pairs * 4)
    d_nw_ptri = rt.alloc(n_nw_pairs * 4)
    rt.zero(ctx_id, d_cnt)
    rt.launch(
        ctx_id,
        "filter_nw_tris",
        grid_nw,
        _BLOCK_SIZE,
        cache.nw_lo,
        cache.nw_hi,
        cache.nw_tri,
        cache.n_nw,
        bc.d_bounds,
        bc.d_zspan,
        bc.n_boxes,
        bc.u_lo_x,
        bc.u_lo_y,
        bc.u_lo_z,
        bc.u_hi_x,
        bc.u_hi_y,
        bc.u_hi_z,
        d_nw_pbox,
        d_nw_ptri,
        d_cnt,
    )
    grid_np = (n_nw_pairs + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "vertical_hits_pass",
        grid_np,
        _BLOCK_SIZE,
        d_nw_pbox,
        d_nw_ptri,
        n_nw_pairs,
        cache.nw_tri,
        cache.nw_lo,
        cache.nw_hi,
        cache.nw_thin_margin,
        cache.nw_flags,
        bc.d_origins,
        bc.d_nxs,
        bc.d_nys,
        bc.d_z_hi,
        bc.d_cell_offsets,
        float(bc.cell),
        0,
        d_ray_counts,
        d_ray_entered,
        None,
        None,
        None,
        None,
        None,
    )
    return d_ray_counts, d_ray_entered, d_nw_pbox, d_nw_ptri, n_nw_pairs


def _run_sheets_stage(
    bc: _BatchCtx,
) -> tuple[DeviceBuffer | None, DeviceBuffer | None, DeviceBuffer | None, DeviceBuffer | None]:
    rt, ctx_id, cache = bc.rt, bc.ctx_id, bc.cache
    if cache.n_sh == 0:
        return None, None, None, None
    d_cnt = rt.alloc(4)
    rt.zero(ctx_id, d_cnt)
    grid_sh = (cache.n_sh + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "filter_sh_tris",
        grid_sh,
        _BLOCK_SIZE,
        cache.sh_lo,
        cache.sh_hi,
        cache.n_sh,
        bc.d_bounds,
        float(bc.cell) * 0.5,
        bc.n_boxes,
        None,
        None,
        d_cnt,
    )
    n_sh_pairs = int(rt.dtoh(ctx_id, d_cnt, (1,), np.int32)[0])
    if n_sh_pairs == 0:
        return None, None, None, None
    d_sh_pbox, d_sh_psh = rt.alloc(n_sh_pairs * 4), rt.alloc(n_sh_pairs * 4)
    rt.zero(ctx_id, d_cnt)
    rt.launch(
        ctx_id,
        "filter_sh_tris",
        grid_sh,
        _BLOCK_SIZE,
        cache.sh_lo,
        cache.sh_hi,
        cache.n_sh,
        bc.d_bounds,
        float(bc.cell) * 0.5,
        bc.n_boxes,
        d_sh_pbox,
        d_sh_psh,
        d_cnt,
    )
    d_sh_rc = rt.alloc(bc.total_cells * 4)
    rt.zero(ctx_id, d_sh_rc)
    grid_sp = (n_sh_pairs + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "sheet_hits_pass",
        grid_sp,
        _BLOCK_SIZE,
        d_sh_pbox,
        d_sh_psh,
        n_sh_pairs,
        cache.sh_tri,
        cache.sh_lo,
        cache.sh_hi,
        cache.sh_ids,
        bc.d_origins,
        bc.d_nxs,
        bc.d_nys,
        bc.d_cell_offsets,
        float(bc.cell),
        0,
        d_sh_rc,
        None,
        None,
        None,
        None,
        None,
    )
    d_sh_ray_offsets, total_sh_hits = _exclusive_scan_i32(rt, ctx_id, d_sh_rc, bc.total_cells)
    if total_sh_hits == 0:
        return None, None, None, None
    d_sh_cur = rt.alloc(bc.total_cells * 4)
    rt.zero(ctx_id, d_sh_cur)
    d_sh_low = rt.alloc(total_sh_hits * 8)
    d_sh_high = rt.alloc(total_sh_hits * 8)
    d_sh_tid = rt.alloc(total_sh_hits * 4)
    rt.launch(
        ctx_id,
        "sheet_hits_pass",
        grid_sp,
        _BLOCK_SIZE,
        d_sh_pbox,
        d_sh_psh,
        n_sh_pairs,
        cache.sh_tri,
        cache.sh_lo,
        cache.sh_hi,
        cache.sh_ids,
        bc.d_origins,
        bc.d_nxs,
        bc.d_nys,
        bc.d_cell_offsets,
        float(bc.cell),
        1,
        d_sh_rc,
        d_sh_ray_offsets,
        d_sh_cur,
        d_sh_low,
        d_sh_high,
        d_sh_tid,
    )
    d_sh_joined_counts = rt.alloc(bc.total_cells * 4)
    grid_cells = (bc.total_cells + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "sheet_join_walls",
        grid_cells,
        _BLOCK_SIZE,
        d_sh_ray_offsets,
        d_sh_low,
        d_sh_high,
        d_sh_tid,
        bc.d_zspan,
        bc.d_cell_offsets,
        bc.n_boxes,
        d_sh_joined_counts,
        bc.total_cells,
    )
    return d_sh_ray_offsets, d_sh_joined_counts, d_sh_low, d_sh_high


def _collect_thin_axis_state(
    bc: _BatchCtx,
    axis: int,
    d_cnt: DeviceBuffer,
    d_thin_counts: DeviceBuffer,
) -> tuple[Any, ...] | None:
    rt, ctx_id, cache = bc.rt, bc.ctx_id, bc.cache
    rows_np = bc.nys if axis == 0 else bc.nxs
    row_offsets_np = np.zeros(bc.n_boxes + 1, dtype=np.int32)
    np.cumsum(rows_np, out=row_offsets_np[1:])
    total_rows = int(row_offsets_np[-1])
    if total_rows == 0:
        return None
    grid_up = (cache.n_up + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.zero(ctx_id, d_cnt)
    rt.launch(
        ctx_id,
        "filter_up_tris",
        grid_up,
        _BLOCK_SIZE,
        cache.up_lo,
        cache.up_hi,
        cache.up_normal,
        cache.n_up,
        bc.d_origins,
        bc.d_nxs,
        bc.d_nys,
        float(bc.cell),
        axis,
        bc.n_boxes,
        bc.up_u_lo_x,
        bc.up_u_lo_y,
        bc.up_u_hi_x,
        bc.up_u_hi_y,
        None,
        None,
        d_cnt,
    )
    n_up_pairs = int(rt.dtoh(ctx_id, d_cnt, (1,), np.int32)[0])
    if n_up_pairs == 0:
        return None
    d_up_pbox, d_up_pup = rt.alloc(n_up_pairs * 4), rt.alloc(n_up_pairs * 4)
    rt.zero(ctx_id, d_cnt)
    rt.launch(
        ctx_id,
        "filter_up_tris",
        grid_up,
        _BLOCK_SIZE,
        cache.up_lo,
        cache.up_hi,
        cache.up_normal,
        cache.n_up,
        bc.d_origins,
        bc.d_nxs,
        bc.d_nys,
        float(bc.cell),
        axis,
        bc.n_boxes,
        bc.up_u_lo_x,
        bc.up_u_lo_y,
        bc.up_u_hi_x,
        bc.up_u_hi_y,
        d_up_pbox,
        d_up_pup,
        d_cnt,
    )
    d_rows = bc.d_nys if axis == 0 else bc.d_nxs
    d_row_offsets = rt.upload(ctx_id, row_offsets_np[: bc.n_boxes])
    d_into_c, d_out_c = rt.alloc(total_rows * 4), rt.alloc(total_rows * 4)
    rt.zero(ctx_id, d_into_c)
    rt.zero(ctx_id, d_out_c)
    grid_upp = (n_up_pairs + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "thin_cuts_pass",
        grid_upp,
        _BLOCK_SIZE,
        d_up_pbox,
        d_up_pup,
        n_up_pairs,
        cache.up_tri,
        cache.up_normal,
        bc.d_origins,
        d_rows,
        d_row_offsets,
        float(bc.cell),
        axis,
        0,
        d_into_c,
        d_out_c,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    d_into_off, n_into = _exclusive_scan_i32(rt, ctx_id, d_into_c, total_rows)
    d_out_off, n_out = _exclusive_scan_i32(rt, ctx_id, d_out_c, total_rows)
    if n_into == 0 or n_out == 0:
        return None
    d_into_cur, d_out_cur = rt.alloc(total_rows * 4), rt.alloc(total_rows * 4)
    rt.zero(ctx_id, d_into_cur)
    rt.zero(ctx_id, d_out_cur)
    d_into_at, d_into_lo, d_into_hi = rt.alloc(n_into * 8), rt.alloc(n_into * 8), rt.alloc(n_into * 8)
    d_out_at, d_out_lo, d_out_hi = rt.alloc(n_out * 8), rt.alloc(n_out * 8), rt.alloc(n_out * 8)
    rt.launch(
        ctx_id,
        "thin_cuts_pass",
        grid_upp,
        _BLOCK_SIZE,
        d_up_pbox,
        d_up_pup,
        n_up_pairs,
        cache.up_tri,
        cache.up_normal,
        bc.d_origins,
        d_rows,
        d_row_offsets,
        float(bc.cell),
        axis,
        1,
        d_into_c,
        d_out_c,
        d_into_off,
        d_out_off,
        d_into_cur,
        d_out_cur,
        d_into_at,
        d_into_lo,
        d_into_hi,
        d_out_at,
        d_out_lo,
        d_out_hi,
    )
    grid_rows = (total_rows + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "thin_pair_rows",
        grid_rows,
        _BLOCK_SIZE,
        d_into_off,
        d_into_at,
        d_into_lo,
        d_into_hi,
        d_out_off,
        d_out_at,
        d_out_lo,
        d_out_hi,
        bc.d_origins,
        bc.d_nxs,
        bc.d_nys,
        d_row_offsets,
        bc.d_cell_offsets,
        bc.n_boxes,
        float(bc.cell),
        axis,
        total_rows,
        0,
        d_thin_counts,
        None,
        None,
        None,
        None,
        None,
    )
    return (
        axis,
        total_rows,
        d_row_offsets,
        d_into_off,
        d_into_at,
        d_into_lo,
        d_into_hi,
        d_out_off,
        d_out_at,
        d_out_lo,
        d_out_hi,
    )


def _run_thin_walls_stage(bc: _BatchCtx, d_floors: DeviceBuffer, d_free: DeviceBuffer) -> None:
    if bc.cache.n_up == 0:
        return
    rt, ctx_id = bc.rt, bc.ctx_id
    d_thin_counts = rt.alloc(bc.total_cells * 4)
    rt.zero(ctx_id, d_thin_counts)
    d_cnt = rt.alloc(4)
    axis_state = [st for axis in (0, 1) if (st := _collect_thin_axis_state(bc, axis, d_cnt, d_thin_counts)) is not None]
    if not axis_state:
        return
    d_thin_off, total_thin = _exclusive_scan_i32(rt, ctx_id, d_thin_counts, bc.total_cells)
    if total_thin == 0:
        return
    d_thin_cur = rt.alloc(bc.total_cells * 4)
    rt.zero(ctx_id, d_thin_cur)
    d_thin_other = rt.alloc(total_thin * 4)
    d_thin_low, d_thin_high = rt.alloc(total_thin * 8), rt.alloc(total_thin * 8)
    for (
        axis,
        total_rows,
        d_row_offsets,
        d_into_off,
        d_into_at,
        d_into_lo,
        d_into_hi,
        d_out_off,
        d_out_at,
        d_out_lo,
        d_out_hi,
    ) in axis_state:
        grid_rows = (total_rows + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        rt.launch(
            ctx_id,
            "thin_pair_rows",
            grid_rows,
            _BLOCK_SIZE,
            d_into_off,
            d_into_at,
            d_into_lo,
            d_into_hi,
            d_out_off,
            d_out_at,
            d_out_lo,
            d_out_hi,
            bc.d_origins,
            bc.d_nxs,
            bc.d_nys,
            d_row_offsets,
            bc.d_cell_offsets,
            bc.n_boxes,
            float(bc.cell),
            axis,
            total_rows,
            1,
            d_thin_counts,
            d_thin_off,
            d_thin_cur,
            d_thin_other,
            d_thin_low,
            d_thin_high,
        )
    nbytes = bc.total_cells * LAYERS * 4
    d_floors_snap, d_free_snap = rt.alloc(nbytes), rt.alloc(nbytes)
    rt.dtod(ctx_id, d_floors_snap, d_floors, nbytes)
    rt.dtod(ctx_id, d_free_snap, d_free, nbytes)
    grid_cells = (bc.total_cells + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "stand_thin_walls_kernel",
        grid_cells,
        _BLOCK_SIZE,
        d_floors_snap,
        d_free_snap,
        d_floors,
        d_free,
        d_thin_off,
        d_thin_other,
        d_thin_low,
        d_thin_high,
        bc.total_cells,
    )


def _prepare_batch_ctx(
    rt: _CudaRuntime,
    ctx_id: int,
    cache: _CudaMeshCache,
    triangles: MeshTriangles,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    *,
    cell: float,
) -> _BatchCtx | list[CudaFlatGrid]:
    n_boxes = len(requests)
    origins = np.empty((n_boxes, 2), dtype=np.float64)
    nxs = np.empty(n_boxes, dtype=np.int32)
    nys = np.empty(n_boxes, dtype=np.int32)
    box_bounds = np.empty((n_boxes, 4), dtype=np.float64)
    box_zspan = np.empty((n_boxes, 2), dtype=np.float64)
    cell_offsets = np.empty(n_boxes + 1, dtype=np.int32)

    cur_cell = 0
    for b, (box, z_span) in enumerate(requests):
        corner, nx, ny = _grid(box, cell)
        origins[b] = corner
        nxs[b] = nx
        nys[b] = ny
        box_bounds[b] = box
        box_zspan[b, 0] = float(z_span[0])
        box_zspan[b, 1] = float(z_span[1])
        cell_offsets[b] = cur_cell
        cur_cell += nx * ny
    cell_offsets[n_boxes] = cur_cell
    if cur_cell == 0:
        empty_buf = CudaFlatBuffer(rt.alloc(4), rt.alloc(4), 0)
        return [
            CudaFlatGrid(empty_buf, origins[b].astype(np.float32), 0, int(nxs[b]), int(nys[b])) for b in range(n_boxes)
        ]
    return _BatchCtx(
        rt=rt,
        ctx_id=ctx_id,
        cache=cache,
        triangles=triangles,
        requests=requests,
        origins=origins,
        nxs=nxs,
        nys=nys,
        cell_offsets=cell_offsets,
        d_origins=rt.upload(ctx_id, origins),
        d_nxs=rt.upload(ctx_id, nxs),
        d_nys=rt.upload(ctx_id, nys),
        d_bounds=rt.upload(ctx_id, box_bounds),
        d_zspan=rt.upload(ctx_id, box_zspan),
        d_z_hi=rt.upload(ctx_id, np.ascontiguousarray(box_zspan[:, 1], dtype=np.float64)),
        d_cell_offsets=rt.upload(ctx_id, cell_offsets[:n_boxes]),
        n_boxes=n_boxes,
        total_cells=cur_cell,
        cell=cell,
        u_lo_x=float(box_bounds[:, 0].min()),
        u_lo_y=float(box_bounds[:, 1].min()),
        u_lo_z=float(box_zspan[:, 0].min()),
        u_hi_x=float(box_bounds[:, 2].max()),
        u_hi_y=float(box_bounds[:, 3].max()),
        u_hi_z=float(box_zspan[:, 1].max()),
        up_u_lo_x=float(origins[:, 0].min()) - float(cell),
        up_u_lo_y=float(origins[:, 1].min()) - float(cell),
        up_u_hi_x=float((origins[:, 0] + (nxs - 1) * float(cell)).max()) + float(cell),
        up_u_hi_y=float((origins[:, 1] + (nys - 1) * float(cell)).max()) + float(cell),
    )


def _build_grids_batch_cuda(
    rt: _CudaRuntime,
    ctx_id: int,
    cache: _CudaMeshCache,
    triangles: MeshTriangles,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    *,
    cell: float,
) -> list[CudaFlatGrid]:
    prep = _prepare_batch_ctx(rt, ctx_id, cache, triangles, requests, cell=cell)
    if isinstance(prep, list):
        return prep
    bc = prep
    total_cells, n_boxes = bc.total_cells, bc.n_boxes
    origins, nxs, nys, cell_offsets = bc.origins, bc.nxs, bc.nys, bc.cell_offsets

    d_inside_flags = _run_inside_stage(bc)
    d_ray_counts, d_ray_entered, d_nw_pbox, d_nw_ptri, n_nw_pairs = _run_vertical_count_stage(bc)
    d_sh_ray_offsets, d_sh_joined_counts, d_sh_low, d_sh_high = _run_sheets_stage(bc)

    grid_cells = (total_cells + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    d_is_full = rt.alloc(total_cells)
    rt.launch(
        ctx_id,
        "add_solid_and_sheet_counts",
        grid_cells,
        _BLOCK_SIZE,
        d_inside_flags,
        d_ray_entered,
        d_sh_joined_counts,
        d_ray_counts,
        d_is_full,
        total_cells,
    )
    d_ray_offsets, total_hits = _exclusive_scan_i32(rt, ctx_id, d_ray_counts, total_cells)
    d_hit_z = rt.alloc(max(1, total_hits) * 8)
    d_hit_face = rt.alloc(max(1, total_hits) * 4)
    d_hit_meta = rt.alloc(max(1, total_hits))

    if total_hits > 0:
        d_ray_cursor = rt.alloc(total_cells * 4)
        rt.zero(ctx_id, d_ray_cursor)
        if n_nw_pairs > 0 and d_nw_pbox is not None and d_nw_ptri is not None:
            grid_np = (n_nw_pairs + _BLOCK_SIZE - 1) // _BLOCK_SIZE
            rt.launch(
                ctx_id,
                "vertical_hits_pass",
                grid_np,
                _BLOCK_SIZE,
                d_nw_pbox,
                d_nw_ptri,
                n_nw_pairs,
                cache.nw_tri,
                cache.nw_lo,
                cache.nw_hi,
                cache.nw_thin_margin,
                cache.nw_flags,
                bc.d_origins,
                bc.d_nxs,
                bc.d_nys,
                bc.d_z_hi,
                bc.d_cell_offsets,
                float(cell),
                1,
                d_ray_counts,
                d_ray_entered,
                d_ray_offsets,
                d_ray_cursor,
                d_hit_z,
                d_hit_face,
                d_hit_meta,
            )
        rt.launch(
            ctx_id,
            "scatter_solid_and_sheet_hits",
            grid_cells,
            _BLOCK_SIZE,
            d_inside_flags,
            d_ray_entered,
            d_sh_ray_offsets,
            d_sh_joined_counts,
            d_sh_low,
            d_sh_high,
            bc.d_z_hi,
            bc.d_cell_offsets,
            n_boxes,
            cache.n_nw,
            d_ray_offsets,
            d_ray_cursor,
            d_hit_z,
            d_hit_face,
            d_hit_meta,
            total_cells,
        )

    d_floors = rt.alloc(total_cells * LAYERS * 4)
    d_free = rt.alloc(total_cells * LAYERS * 4)
    d_patch_flags = rt.alloc(total_cells)
    rt.zero(ctx_id, d_patch_flags)
    d_patch_count = rt.alloc(4)
    rt.zero(ctx_id, d_patch_count)
    rt.launch(
        ctx_id,
        "scan_layers_kernel",
        grid_cells,
        _BLOCK_SIZE,
        d_ray_offsets,
        d_hit_z,
        d_hit_face,
        d_hit_meta,
        d_is_full,
        d_sh_joined_counts,
        cache.n_nw,
        cache.open_cell_keys,
        cache.open_cell_offsets,
        cache.open_low,
        cache.open_high,
        cache.open_mask,
        cache.n_open_cells,
        cache.w_lo_x,
        cache.w_hi_x,
        cache.w_lo_y,
        cache.w_hi_y,
        cache.w_z0,
        cache.w_z1,
        cache.w_z2,
        cache.w_z3,
        cache.w_bin_off,
        cache.w_bin_ids,
        float(cache.w_gx0),
        float(cache.w_gy0),
        float(cache.w_inv_bin),
        cache.w_nbx,
        cache.w_nby,
        cache.n_walked,
        bc.d_origins,
        bc.d_nys,
        bc.d_cell_offsets,
        n_boxes,
        float(cell),
        d_floors,
        d_free,
        d_patch_flags,
        d_patch_count,
        total_cells,
    )
    patch_count = int(rt.dtoh(ctx_id, d_patch_count, (1,), np.int32)[0])
    if patch_count > 0:
        _patch_special_rays_host(
            bc,
            patch_count,
            d_patch_flags,
            {
                "ray_offsets": d_ray_offsets,
                "hit_z": d_hit_z,
                "hit_face": d_hit_face,
                "hit_meta": d_hit_meta,
                "is_full": d_is_full,
                "inside_flags": d_inside_flags,
                "ray_entered": d_ray_entered,
                "sh_ray_offsets": d_sh_ray_offsets,
                "sh_joined_counts": d_sh_joined_counts,
                "sh_low": d_sh_low,
                "sh_high": d_sh_high,
            },
            d_floors=d_floors,
            d_free=d_free,
        )

    _run_thin_walls_stage(bc, d_floors, d_free)
    flat_buf = CudaFlatBuffer(d_floors, d_free, total_cells)
    return [
        CudaFlatGrid(flat_buf, origins[b].astype(np.float32), int(cell_offsets[b]), int(nxs[b]), int(nys[b]))
        for b in range(n_boxes)
    ]


def cuda_build_grids(
    triangles: MeshTriangles,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    cell: float = CELL,
) -> list[CudaFlatGrid]:
    """Build VRAM-resident `CudaFlatGrid` objects for `requests` in cell-budgeted native CUDA batches."""
    if not requests:
        return []
    rt = _get_runtime()
    if rt is None:
        raise CudaError("CUDA hull-links runtime is not available")

    # Group requests into cell-bounded batches so VRAM stays small and predictable
    batches: list[list[tuple[npt.NDArray[np.float64], tuple[float, float]]]] = []
    current: list[tuple[npt.NDArray[np.float64], tuple[float, float]]] = []
    cells = 0
    for req in requests:
        _, nx, ny = _grid(req[0], cell)
        rc = nx * ny
        if current and (cells + rc > _MAX_BATCH_CELLS or len(current) >= 256):
            batches.append(current)
            current = []
            cells = 0
        current.append(req)
        cells += rc
    if current:
        batches.append(current)

    out: list[CudaFlatGrid] = []
    with _LOCK, rt.context() as ctx_id:
        cache = _get_mesh_cache(rt, ctx_id, triangles, cell)
        for batch in batches:
            out.extend(_build_grids_batch_cuda(rt, ctx_id, cache, triangles, batch, cell=cell))
    return out


# ---------------------------------------------------------------------------
# Walk, Mover, and Standing kernels operating directly on CudaFlatGrid VRAM
# ---------------------------------------------------------------------------


def _pack_cuda_meta(
    grids: Sequence[CudaFlatGrid], counts: Sequence[int]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    origins = np.concatenate([np.repeat(g.origin[None], c, axis=0) for g, c in zip(grids, counts, strict=True)]).astype(
        np.float32
    )
    offsets = np.concatenate([np.full(c, g.offset, np.int32) for g, c in zip(grids, counts, strict=True)])
    nxs = np.concatenate([np.full(c, g.nx, np.int32) for g, c in zip(grids, counts, strict=True)])
    nys = np.concatenate([np.full(c, g.ny, np.int32) for g, c in zip(grids, counts, strict=True)])
    return origins, offsets, nxs, nys


def cuda_walk_jobs(
    jobs: Sequence[tuple[CudaFlatGrid, npt.NDArray[np.float32], npt.NDArray[np.float32], int]],
) -> list[npt.NDArray[np.bool_]]:
    """Run `hullfield.link_passable` for all `CudaFlatGrid` walk jobs in native CUDA C++."""
    out = [np.zeros(len(j[1]), np.bool_) for j in jobs]
    groups: dict[int, list[int]] = {}
    for idx, (grid, starts, _, _) in enumerate(jobs):
        if len(starts):
            groups.setdefault(id(grid.buffer), []).append(idx)
    if not groups:
        return out
    rt = _get_runtime()
    if rt is None:
        raise CudaError("CUDA hull-links runtime is not available")

    with _LOCK, rt.context() as ctx_id:
        for members in groups.values():
            buf = jobs[members[0]][0].buffer
            counts = [len(jobs[m][1]) for m in members]
            origins, offsets, nxs, nys = _pack_cuda_meta([jobs[m][0] for m in members], counts)
            starts = np.concatenate([jobs[m][1] for m in members]).astype(np.float32)
            ends = np.concatenate([jobs[m][2] for m in members]).astype(np.float32)
            moves = np.concatenate([np.full(c, jobs[m][3], np.int32) for m, c in zip(members, counts, strict=True)])
            n_links = len(starts)

            d_origins = rt.upload(ctx_id, origins)
            d_offsets = rt.upload(ctx_id, offsets)
            d_nxs = rt.upload(ctx_id, nxs)
            d_nys = rt.upload(ctx_id, nys)
            d_starts = rt.upload(ctx_id, starts)
            d_ends = rt.upload(ctx_id, ends)
            d_moves = rt.upload(ctx_id, moves)
            d_out = rt.alloc(n_links)

            grid_x = (n_links + _BLOCK_SIZE - 1) // _BLOCK_SIZE
            rt.launch(
                ctx_id,
                "walk_links_kernel",
                grid_x,
                _BLOCK_SIZE,
                buf.floors,
                buf.free,
                buf.total_cells,
                d_origins,
                d_offsets,
                d_nxs,
                d_nys,
                d_starts,
                d_ends,
                d_moves,
                d_out,
                n_links,
            )
            res = rt.dtoh(ctx_id, d_out, (n_links,), np.uint8).astype(np.bool_)
            at = 0
            for m, c in zip(members, counts, strict=True):
                out[m] = res[at : at + c]
                at += c
    return out


def cuda_mover_passes_jobs(
    jobs: Sequence[tuple[CudaFlatGrid, npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32], int]],
    *,
    step: float,
    most_fall: float = math.inf,
) -> list[npt.NDArray[np.bool_]]:
    """Run `mover_passes` for all `CudaFlatGrid` jobs in native CUDA C++."""
    out = [np.zeros(len(j[1]), np.bool_) for j in jobs]
    groups: dict[int, list[int]] = {}
    for idx, (grid, starts, _, _, _) in enumerate(jobs):
        if len(starts):
            groups.setdefault(id(grid.buffer), []).append(idx)
    if not groups:
        return out
    rt = _get_runtime()
    if rt is None:
        raise CudaError("CUDA hull-links runtime is not available")

    step_f = ctypes.c_float(float(step))
    fall_f = ctypes.c_float(float(most_fall))
    with _LOCK, rt.context() as ctx_id:
        for members in groups.values():
            buf = jobs[members[0]][0].buffer
            counts = [len(jobs[m][1]) for m in members]
            origins, offsets, nxs, nys = _pack_cuda_meta([jobs[m][0] for m in members], counts)
            starts = np.concatenate([jobs[m][1] for m in members]).astype(np.float32)
            ends = np.concatenate([jobs[m][2] for m in members]).astype(np.float32)
            reaches = np.concatenate([jobs[m][3] for m in members]).astype(np.float32)
            moves = np.concatenate([np.full(c, jobs[m][4], np.int32) for m, c in zip(members, counts, strict=True)])
            n_links = len(starts)

            d_origins = rt.upload(ctx_id, origins)
            d_offsets = rt.upload(ctx_id, offsets)
            d_nxs = rt.upload(ctx_id, nxs)
            d_nys = rt.upload(ctx_id, nys)
            d_starts = rt.upload(ctx_id, starts)
            d_ends = rt.upload(ctx_id, ends)
            d_reaches = rt.upload(ctx_id, reaches)
            d_moves = rt.upload(ctx_id, moves)
            d_out = rt.alloc(n_links)

            grid_x = (n_links + _BLOCK_SIZE - 1) // _BLOCK_SIZE
            rt.launch(
                ctx_id,
                "mover_walk_kernel",
                grid_x,
                _BLOCK_SIZE,
                buf.floors,
                buf.free,
                buf.total_cells,
                d_origins,
                d_offsets,
                d_nxs,
                d_nys,
                d_starts,
                d_ends,
                d_reaches,
                d_moves,
                step_f,
                fall_f,
                d_out,
                n_links,
            )
            res = rt.dtoh(ctx_id, d_out, (n_links,), np.uint8).astype(np.bool_)
            at = 0
            for m, c in zip(members, counts, strict=True):
                out[m] = res[at : at + c]
                at += c
    return out


def cuda_standing_jobs(
    jobs: Sequence[tuple[CudaFlatGrid, npt.NDArray[np.float32]]],
) -> list[npt.NDArray[np.bool_]]:
    """Run `_standing` (`hullfield._fits`) for all `CudaFlatGrid` jobs in native CUDA C++."""
    out = [np.zeros(len(j[1]), np.bool_) for j in jobs]
    groups: dict[int, list[int]] = {}
    for idx, (grid, feet) in enumerate(jobs):
        if len(feet):
            groups.setdefault(id(grid.buffer), []).append(idx)
    if not groups:
        return out
    rt = _get_runtime()
    if rt is None:
        raise CudaError("CUDA hull-links runtime is not available")

    with _LOCK, rt.context() as ctx_id:
        for members in groups.values():
            buf = jobs[members[0]][0].buffer
            counts = [len(jobs[m][1]) for m in members]
            origins, offsets, nxs, nys = _pack_cuda_meta([jobs[m][0] for m in members], counts)
            feet = np.concatenate([jobs[m][1] for m in members]).astype(np.float32)
            n_feet = len(feet)

            d_origins = rt.upload(ctx_id, origins)
            d_offsets = rt.upload(ctx_id, offsets)
            d_nxs = rt.upload(ctx_id, nxs)
            d_nys = rt.upload(ctx_id, nys)
            d_feet = rt.upload(ctx_id, feet)
            d_out = rt.alloc(n_feet)

            grid_x = (n_feet + _BLOCK_SIZE - 1) // _BLOCK_SIZE
            rt.launch(
                ctx_id,
                "standing_kernel",
                grid_x,
                _BLOCK_SIZE,
                buf.floors,
                buf.free,
                buf.total_cells,
                d_origins,
                d_offsets,
                d_nxs,
                d_nys,
                d_feet,
                d_out,
                n_feet,
            )
            res = rt.dtoh(ctx_id, d_out, (n_feet,), np.uint8).astype(np.bool_)
            at = 0
            for m, c in zip(members, counts, strict=True):
                out[m] = res[at : at + c]
                at += c
    return out


def cuda_floors_at_jobs(
    grids: Sequence[CudaFlatGrid],
    feet: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Return the support floor height (`hullfield._fits(...)[1]`) for `feet` (`(n_links, n_places, 3)`) on
    `grids` (`len == n_links`), matching `borderledges._floors_at_flat` bit-for-bit in native CUDA C++."""
    n_links, n_places = int(feet.shape[0]), int(feet.shape[1])
    out = np.full((n_links, n_places), -np.inf, dtype=np.float32)
    if n_links == 0 or n_places == 0:
        return out
    groups: dict[int, list[int]] = {}
    for idx, grid in enumerate(grids):
        groups.setdefault(id(grid.buffer), []).append(idx)
    rt = _get_runtime()
    if rt is None:
        raise CudaError("CUDA hull-links runtime is not available")

    with _LOCK, rt.context() as ctx_id:
        for members in groups.values():
            buf = grids[members[0]].buffer
            counts = [n_places] * len(members)
            origins, offsets, nxs, nys = _pack_cuda_meta([grids[m] for m in members], counts)
            flat_feet = np.ascontiguousarray(feet[members].reshape(-1, 3), dtype=np.float32)
            n_feet = len(flat_feet)

            d_origins = rt.upload(ctx_id, origins)
            d_offsets = rt.upload(ctx_id, offsets)
            d_nxs = rt.upload(ctx_id, nxs)
            d_nys = rt.upload(ctx_id, nys)
            d_feet = rt.upload(ctx_id, flat_feet)
            d_out = rt.alloc(n_feet * 4)

            grid_x = (n_feet + _BLOCK_SIZE - 1) // _BLOCK_SIZE
            rt.launch(
                ctx_id,
                "floors_at_kernel",
                grid_x,
                _BLOCK_SIZE,
                buf.floors,
                buf.free,
                buf.total_cells,
                d_origins,
                d_offsets,
                d_nxs,
                d_nys,
                d_feet,
                d_out,
                n_feet,
            )
            res = rt.dtoh(ctx_id, d_out, (len(members), n_places), np.float32)
            out[members] = res
    return out


# ---------------------------------------------------------------------------
# Exact float64 CUDA box_walks_many (zero JAX/Pallas-Triton overhead)
# ---------------------------------------------------------------------------

_BW_MOVE: Final = 4.0
_BW_NEAR: Final = 8.0
_BW_DETOUR: Final = 48.0
_BW_STEP_HEIGHT: Final = 18.0
_BW_FATAL_DROP: Final = 324.0


@dataclass(frozen=True)
class _CudaBoxwalkMesh:
    n_tris: int
    tri_v: DeviceBuffer | None
    tri_lo: DeviceBuffer | None
    tri_hi: DeviceBuffer | None


def _get_boxwalk_mesh(rt: _CudaRuntime, ctx_id: int, triangles: MeshTriangles) -> _CudaBoxwalkMesh:
    key = "cuda_boxwalk_mesh"
    cached = triangles._gpu_cache.get(key)
    if cached is not None:
        return cached
    n = len(triangles.tri)
    if n == 0:
        mesh = _CudaBoxwalkMesh(0, None, None, None)
    else:
        mesh = _CudaBoxwalkMesh(
            n,
            rt.upload(ctx_id, np.ascontiguousarray(triangles.tri.reshape(n, 9), dtype=np.float64)),
            rt.upload(ctx_id, np.ascontiguousarray(triangles.lo, dtype=np.float64)),
            rt.upload(ctx_id, np.ascontiguousarray(triangles.hi, dtype=np.float64)),
        )
        rt.sync(ctx_id)
    triangles._gpu_cache[key] = mesh
    return mesh


@dataclass(frozen=True)
class _BoxwalkCtx:
    rt: _CudaRuntime
    ctx_id: int
    bw_mesh: _CudaBoxwalkMesh
    d_link_off: DeviceBuffer
    d_link_tris: DeviceBuffer


def _bw_stand_batch(
    bw: _BoxwalkCtx,
    queries: Sequence[tuple[int, float, float, float]],
) -> npt.NDArray[np.float64]:
    nq = len(queries)
    if nq == 0:
        return np.zeros(0, dtype=np.float64)
    rt, ctx_id = bw.rt, bw.ctx_id
    q_link = np.fromiter((q[0] for q in queries), dtype=np.int32, count=nq)
    q_x = np.fromiter((q[1] for q in queries), dtype=np.float64, count=nq)
    q_y = np.fromiter((q[2] for q in queries), dtype=np.float64, count=nq)
    q_feet = np.fromiter((q[3] for q in queries), dtype=np.float64, count=nq)
    d_ql = rt.upload(ctx_id, q_link)
    d_qx = rt.upload(ctx_id, q_x)
    d_qy = rt.upload(ctx_id, q_y)
    d_qf = rt.upload(ctx_id, q_feet)
    d_out = rt.alloc(nq * 8)
    grid_q = (nq + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "boxwalk_stand_batch",
        grid_q,
        _BLOCK_SIZE,
        bw.bw_mesh.tri_v,
        bw.bw_mesh.tri_lo,
        bw.bw_mesh.tri_hi,
        bw.d_link_off,
        bw.d_link_tris,
        d_ql,
        d_qx,
        d_qy,
        d_qf,
        d_out,
        nq,
    )
    return rt.dtoh(ctx_id, d_out, (nq,), np.float64)


def _bw_find_places(
    bw: _BoxwalkCtx,
    origins: npt.NDArray[np.float64],
    corners_arr: npt.NDArray[np.float64],
) -> list[dict[tuple[int, int], float]]:
    n_links = len(corners_arr)
    results: list[dict[tuple[int, int], float]] = [{} for _ in range(n_links)]
    centres = corners_arr.mean(axis=1)
    halves = np.ptp(corners_arr[:, :, :2], axis=1) * 0.5
    pending = list(range(n_links))

    for use_half in (False, True):
        if not pending:
            break
        queries: list[tuple[int, float, float, float]] = []
        meta: list[tuple[int, int, int, float]] = []
        for k in pending:
            reach = halves[k] if use_half else np.array([_BW_NEAR, _BW_NEAR], dtype=np.float64)
            c, o = centres[k], origins[k]
            i0 = math.ceil((c[0] - reach[0] - o[0]) / _BW_MOVE)
            i1 = math.floor((c[0] + reach[0] - o[0]) / _BW_MOVE)
            j0 = math.ceil((c[1] - reach[1] - o[1]) / _BW_MOVE)
            j1 = math.floor((c[1] + reach[1] - o[1]) / _BW_MOVE)
            cz = float(c[2])
            for ii in range(i0, i1 + 1):
                px = float(o[0]) + ii * _BW_MOVE
                for jj in range(j0, j1 + 1):
                    py = float(o[1]) + jj * _BW_MOVE
                    queries.append((k, px, py, cz))
                    meta.append((k, ii, jj, cz))
        if not queries:
            continue
        zs = _bw_stand_batch(bw, queries)
        for (k, ii, jj, cz), z_val in zip(meta, zs.tolist(), strict=True):
            if math.isfinite(z_val) and abs(z_val - cz) <= _BW_STEP_HEIGHT:
                results[k][ii, jj] = z_val
        pending = [k for k in pending if not results[k]]
    return results


def _bw_filter_link_tris(
    rt: _CudaRuntime,
    ctx_id: int,
    bw_mesh: _CudaBoxwalkMesh,
    link_lo: npt.NDArray[np.float64],
    link_hi: npt.NDArray[np.float64],
) -> _BoxwalkCtx:
    n = len(link_lo)
    u_lo = link_lo.min(axis=0)
    u_hi = link_hi.max(axis=0)
    u_lo_x, u_lo_y, u_lo_z = float(u_lo[0]), float(u_lo[1]), float(u_lo[2])
    u_hi_x, u_hi_y, u_hi_z = float(u_hi[0]), float(u_hi[1]), float(u_hi[2])
    d_link_lo = rt.upload(ctx_id, link_lo)
    d_link_hi = rt.upload(ctx_id, link_hi)
    d_lcnt = rt.alloc(n * 4)
    rt.zero(ctx_id, d_lcnt)
    grid_t = (bw_mesh.n_tris + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    rt.launch(
        ctx_id,
        "filter_boxwalk_tris",
        grid_t,
        _BLOCK_SIZE,
        bw_mesh.tri_lo,
        bw_mesh.tri_hi,
        bw_mesh.n_tris,
        d_link_lo,
        d_link_hi,
        n,
        u_lo_x,
        u_lo_y,
        u_lo_z,
        u_hi_x,
        u_hi_y,
        u_hi_z,
        0,
        d_lcnt,
        None,
        None,
        None,
    )
    d_link_off, total_lt = _exclusive_scan_i32(rt, ctx_id, d_lcnt, n)
    d_link_tris = rt.alloc(max(1, total_lt) * 4)
    if total_lt > 0:
        d_lcur = rt.alloc(n * 4)
        rt.zero(ctx_id, d_lcur)
        rt.launch(
            ctx_id,
            "filter_boxwalk_tris",
            grid_t,
            _BLOCK_SIZE,
            bw_mesh.tri_lo,
            bw_mesh.tri_hi,
            bw_mesh.n_tris,
            d_link_lo,
            d_link_hi,
            n,
            u_lo_x,
            u_lo_y,
            u_lo_z,
            u_hi_x,
            u_hi_y,
            u_hi_z,
            1,
            d_lcnt,
            d_link_off,
            d_lcur,
            d_link_tris,
        )
    return _BoxwalkCtx(rt, ctx_id, bw_mesh, d_link_off, d_link_tris)


def _bw_expand_wave(
    active: list[int],
    waves: list[list[tuple[int, int]]],
    ends_list: list[dict[tuple[int, int], float]],
    reached_list: list[dict[tuple[int, int], float]],
    lowest_list: list[dict[tuple[int, int], float]],
    *,
    origins: npt.NDArray[np.float64],
    lows: npt.NDArray[np.float64],
    highs: npt.NDArray[np.float64],
    finite_rise: bool,
    passed: npt.NDArray[np.bool_],
) -> tuple[
    list[tuple[int, float, float, float]],
    list[tuple[int, tuple[int, int], float, float]],
    dict[int, list[tuple[int, int]]],
]:
    queries: list[tuple[int, float, float, float]] = []
    q_meta: list[tuple[int, tuple[int, int], float, float]] = []
    next_waves: dict[int, list[tuple[int, int]]] = {}
    for k in active:
        ends, reached, lowest = ends_list[k], reached_list[k], lowest_list[k]
        ox, oy = float(origins[k, 0]), float(origins[k, 1])
        lo_x, lo_y = float(lows[k, 0]), float(lows[k, 1])
        hi_x, hi_y = float(highs[k, 0]), float(highs[k, 1])
        hit = False
        for place in waves[k]:
            feet = reached[place]
            if place in ends and abs(ends[place] - feet) <= _BW_STEP_HEIGHT:
                passed[k] = True
                hit = True
                break
            cur_low = lowest[place]
            px0, py0 = place
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                step = (px0 + di, py0 + dj)
                if step in reached and not (finite_rise and cur_low > lowest[step]):
                    continue
                x, y = ox + step[0] * _BW_MOVE, oy + step[1] * _BW_MOVE
                if lo_x <= x <= hi_x and lo_y <= y <= hi_y:
                    queries.append((k, x, y, feet))
                    q_meta.append((k, step, feet, cur_low))
        if not hit:
            next_waves[k] = []
    return queries, q_meta, next_waves


_BW_BFS_MAX_CELLS_PER_LINK: Final = 65_536
_BW_BFS_MAX_BATCH_CELLS: Final = 4_000_000
_BW_BFS_BLOCK: Final = 128


def _bw_plan_bfs_batches(
    active: list[int],
    ends_list: list[dict[tuple[int, int], float]],
    reached_list: list[dict[tuple[int, int], float]],
    *,
    origins: npt.NDArray[np.float64],
    lows: npt.NDArray[np.float64],
    highs: npt.NDArray[np.float64],
) -> tuple[list[list[tuple[int, int, int, int, int]]], list[int]]:
    gpu_specs: list[tuple[int, int, int, int, int]] = []
    fallback: list[int] = []
    for k in active:
        ox, oy = float(origins[k, 0]), float(origins[k, 1])
        imin = math.floor((float(lows[k, 0]) - ox) / _BW_MOVE) - 1
        imax = math.ceil((float(highs[k, 0]) - ox) / _BW_MOVE) + 1
        jmin = math.floor((float(lows[k, 1]) - oy) / _BW_MOVE) - 1
        jmax = math.ceil((float(highs[k, 1]) - oy) / _BW_MOVE) + 1
        for ii, jj in (*reached_list[k], *ends_list[k]):
            imin, imax = min(imin, ii), max(imax, ii)
            jmin, jmax = min(jmin, jj), max(jmax, jj)
        nx, ny = imax - imin + 1, jmax - jmin + 1
        if nx * ny > _BW_BFS_MAX_CELLS_PER_LINK:
            fallback.append(k)
        else:
            gpu_specs.append((k, imin, jmin, nx, ny))

    batches: list[list[tuple[int, int, int, int, int]]] = []
    cur_batch: list[tuple[int, int, int, int, int]] = []
    cur_cells = 0
    for spec in gpu_specs:
        nc = spec[3] * spec[4]
        if cur_batch and cur_cells + nc > _BW_BFS_MAX_BATCH_CELLS:
            batches.append(cur_batch)
            cur_batch = []
            cur_cells = 0
        cur_batch.append(spec)
        cur_cells += nc
    if cur_batch:
        batches.append(cur_batch)
    return batches, fallback


def _bw_launch_bfs_batch(
    bw: _BoxwalkCtx,
    batch: list[tuple[int, int, int, int, int]],
    ends_list: list[dict[tuple[int, int], float]],
    reached_list: list[dict[tuple[int, int], float]],
    *,
    d_origins: DeviceBuffer,
    d_lows: DeviceBuffer,
    d_highs: DeviceBuffer,
    most_fall: float,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.uint8]]:
    rt, ctx_id = bw.rt, bw.ctx_id
    nb = len(batch)
    bfs_ids = np.array([s[0] for s in batch], dtype=np.int32)
    imins = np.array([s[1] for s in batch], dtype=np.int32)
    jmins = np.array([s[2] for s in batch], dtype=np.int32)
    nxs = np.array([s[3] for s in batch], dtype=np.int32)
    nys = np.array([s[4] for s in batch], dtype=np.int32)
    init_lens = np.array([len(reached_list[s[0]]) for s in batch], dtype=np.int32)
    cell_counts = nxs * nys
    wave_caps = np.maximum(2 * cell_counts, init_lens + 16).astype(np.int32)
    cell_offs = np.zeros(nb, dtype=np.int32)
    wave_offs = np.zeros(nb, dtype=np.int32)
    if nb > 1:
        np.cumsum(cell_counts[:-1], out=cell_offs[1:])
        np.cumsum(wave_caps[:-1], out=wave_offs[1:])
    c_cur = int(cell_counts.sum())
    w_cur = int(wave_caps.sum())

    reached_buf = np.zeros(c_cur, dtype=np.float64)
    lowest_buf = np.zeros(c_cur, dtype=np.float64)
    ends_buf = np.zeros(c_cur, dtype=np.float64)
    has_end_buf = np.zeros(c_cur, dtype=np.uint8)
    visit_wave_buf = np.zeros(c_cur, dtype=np.int32)
    wave_a_buf = np.zeros(w_cur, dtype=np.int32)
    for b, (k, imin, jmin, _, ny) in enumerate(batch):
        c_off, w_off = int(cell_offs[b]), int(wave_offs[b])
        for (ii, jj), z_val in ends_list[k].items():
            idx = (ii - imin) * ny + (jj - jmin)
            ends_buf[c_off + idx] = z_val
            has_end_buf[c_off + idx] = 1
        for wi, ((ii, jj), z_val) in enumerate(reached_list[k].items()):
            idx = (ii - imin) * ny + (jj - jmin)
            reached_buf[c_off + idx] = z_val
            lowest_buf[c_off + idx] = z_val
            visit_wave_buf[c_off + idx] = 1
            wave_a_buf[w_off + wi] = idx

    tmp_bufs = (
        rt.upload(ctx_id, bfs_ids),
        rt.upload(ctx_id, imins),
        rt.upload(ctx_id, jmins),
        rt.upload(ctx_id, nxs),
        rt.upload(ctx_id, nys),
        rt.upload(ctx_id, cell_offs),
        rt.upload(ctx_id, wave_offs),
        rt.upload(ctx_id, wave_caps),
        rt.upload(ctx_id, init_lens),
        rt.upload(ctx_id, reached_buf),
        rt.upload(ctx_id, lowest_buf),
        rt.upload(ctx_id, ends_buf),
        rt.upload(ctx_id, has_end_buf),
        rt.upload(ctx_id, visit_wave_buf),
        rt.upload(ctx_id, wave_a_buf),
        rt.alloc(max(1, w_cur) * 4),
    )
    d_status = rt.alloc(nb)
    rt.launch(
        ctx_id,
        "boxwalk_bfs_kernel",
        nb,
        _BW_BFS_BLOCK,
        bw.bw_mesh.tri_v,
        bw.bw_mesh.tri_lo,
        bw.bw_mesh.tri_hi,
        bw.d_link_off,
        bw.d_link_tris,
        tmp_bufs[0],
        d_origins,
        d_lows,
        d_highs,
        tmp_bufs[1],
        tmp_bufs[2],
        tmp_bufs[3],
        tmp_bufs[4],
        tmp_bufs[5],
        tmp_bufs[6],
        tmp_bufs[7],
        tmp_bufs[8],
        float(most_fall),
        tmp_bufs[9],
        tmp_bufs[10],
        tmp_bufs[11],
        tmp_bufs[12],
        tmp_bufs[13],
        tmp_bufs[14],
        tmp_bufs[15],
        d_status,
    )
    statuses = rt.dtoh(ctx_id, d_status, (nb,), np.uint8)
    del tmp_bufs
    return bfs_ids, statuses


def _bw_run_bfs_gpu(
    bw: _BoxwalkCtx,
    active: list[int],
    ends_list: list[dict[tuple[int, int], float]],
    reached_list: list[dict[tuple[int, int], float]],
    *,
    origins: npt.NDArray[np.float64],
    lows: npt.NDArray[np.float64],
    highs: npt.NDArray[np.float64],
    most_fall: float,
    passed: npt.NDArray[np.bool_],
) -> list[int]:
    """Run exact GPU-native block-per-link BFS for `finite_rise=False`; returns any links needing host fallback."""
    batches, fallback = _bw_plan_bfs_batches(active, ends_list, reached_list, origins=origins, lows=lows, highs=highs)
    if not batches:
        return fallback
    rt, ctx_id = bw.rt, bw.ctx_id
    d_origins = rt.upload(ctx_id, np.ascontiguousarray(origins, dtype=np.float64))
    d_lows = rt.upload(ctx_id, np.ascontiguousarray(lows, dtype=np.float64))
    d_highs = rt.upload(ctx_id, np.ascontiguousarray(highs, dtype=np.float64))
    for batch in batches:
        bfs_ids, statuses = _bw_launch_bfs_batch(
            bw,
            batch,
            ends_list,
            reached_list,
            d_origins=d_origins,
            d_lows=d_lows,
            d_highs=d_highs,
            most_fall=most_fall,
        )
        for b, st in enumerate(statuses.tolist()):
            k = int(bfs_ids[b])
            if st == 1:
                passed[k] = True
            elif st == 2:
                fallback.append(k)
    return fallback


def cuda_box_walks_many(
    triangles: MeshTriangles,
    sources: npt.NDArray[np.float64],
    targets: npt.NDArray[np.float64],
    *,
    most_fall: float = _BW_FATAL_DROP,
    most_rise: float = math.inf,
) -> npt.NDArray[np.bool_]:
    """Exact float64 batched `box_walks` in native CUDA C++ with zero JAX/Pallas-Triton overhead."""
    n = len(sources)
    if n == 0:
        return np.zeros(0, np.bool_)
    rt = _get_runtime()
    if rt is None:
        raise CudaError("CUDA hull-links runtime is not available")

    src = np.asarray(sources, np.float64).reshape(n, 4, 3)
    dst = np.asarray(targets, np.float64).reshape(n, 4, 3)
    both = np.concatenate([src, dst], axis=1)
    lows = both.min(axis=1) - _BW_DETOUR
    highs = both.max(axis=1) + _BW_DETOUR
    pad = np.array([17.0, 17.0, 75.0], dtype=np.float64)
    origins = src.mean(axis=1)

    with _LOCK, rt.context() as ctx_id:
        bw_mesh = _get_boxwalk_mesh(rt, ctx_id, triangles)
        if bw_mesh.n_tris == 0:
            return np.zeros(n, np.bool_)
        bw = _bw_filter_link_tris(
            rt,
            ctx_id,
            bw_mesh,
            np.ascontiguousarray(lows - pad, dtype=np.float64),
            np.ascontiguousarray(highs + pad, dtype=np.float64),
        )
        ends_list = _bw_find_places(bw, origins, dst)
        reached_list = _bw_find_places(bw, origins, src)
        lowest_list = [dict(r) for r in reached_list]
        waves: list[list[tuple[int, int]]] = [list(r) for r in reached_list]
        passed = np.zeros(n, np.bool_)
        finite_rise = math.isfinite(most_rise)

        active = [k for k in range(n) if waves[k] and ends_list[k]]
        if active and not finite_rise:
            active = _bw_run_bfs_gpu(
                bw,
                active,
                ends_list,
                reached_list,
                origins=origins,
                lows=lows,
                highs=highs,
                most_fall=most_fall,
                passed=passed,
            )
        while active:
            queries, q_meta, next_waves = _bw_expand_wave(
                active,
                waves,
                ends_list,
                reached_list,
                lowest_list,
                origins=origins,
                lows=lows,
                highs=highs,
                finite_rise=finite_rise,
                passed=passed,
            )
            if not queries:
                break
            zs = _bw_stand_batch(bw, queries)
            for (k, step, feet, cur_low), there in zip(q_meta, zs.tolist(), strict=True):
                if passed[k] or not math.isfinite(there):
                    continue
                if feet - there >= most_fall or there - cur_low > most_rise:
                    continue
                bottom = min(cur_low, there)
                if step not in reached_list[k] or bottom > lowest_list[k][step]:
                    reached_list[k][step] = there
                    lowest_list[k][step] = bottom
                    next_waves[k].append(step)
            for k, nw in next_waves.items():
                waves[k] = nw
            active = [k for k in next_waves if not passed[k] and waves[k]]

    return passed


__all__ = [
    "CudaError",
    "CudaFlatBuffer",
    "CudaFlatGrid",
    "cuda_box_walks_many",
    "cuda_build_grids",
    "cuda_floors_at_jobs",
    "cuda_hull_links_available",
    "cuda_mover_passes_jobs",
    "cuda_standing_jobs",
    "cuda_walk_jobs",
]
