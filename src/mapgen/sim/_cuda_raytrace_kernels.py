"""Native CUDA C++ kernel sources (compiled via NVRTC) for GPU LBVH construction and raytracing.

All kernels are self-contained with zero external header dependencies (compatible with CUDA 12,
CUDA 13, and future NVRTC versions) and compiled with ``--fmad=false`` so inline IEEE-754
``double`` borderline re-verification matches CPU Embree bit-for-bit with near-zero CPU fallback.
"""

from __future__ import annotations

from typing import Final

# ---------------------------------------------------------------------------
# GPU Karras-2012 LBVH Construction Kernels (Morton + 4-pass 8-bit Radix Sort + Tree + Refit)
# ---------------------------------------------------------------------------
LBVH_BUILD_CUDA: Final = r"""
typedef signed char i8;
typedef unsigned char u8;
typedef int i32;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;

__device__ __forceinline__ u32 expand_bits_10(u32 v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

extern "C" __global__ void compute_morton_kernel(
    const float* __restrict__ verts_f32,
    const i32* __restrict__ faces,
    i32 num_faces,
    float smin_x, float smin_y, float smin_z,
    float inv_ext_x, float inv_ext_y, float inv_ext_z,
    u32* __restrict__ out_morton,
    i32* __restrict__ out_tri_idx
) {
    i32 t = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= num_faces) return;

    i32 i0 = faces[3 * t + 0];
    i32 i1 = faces[3 * t + 1];
    i32 i2 = faces[3 * t + 2];

    float cx = (verts_f32[3 * i0 + 0] + verts_f32[3 * i1 + 0] + verts_f32[3 * i2 + 0]) * (1.0f / 3.0f);
    float cy = (verts_f32[3 * i0 + 1] + verts_f32[3 * i1 + 1] + verts_f32[3 * i2 + 1]) * (1.0f / 3.0f);
    float cz = (verts_f32[3 * i0 + 2] + verts_f32[3 * i1 + 2] + verts_f32[3 * i2 + 2]) * (1.0f / 3.0f);

    float nx = fminf(fmaxf((cx - smin_x) * inv_ext_x, 0.0f), 1.0f);
    float ny = fminf(fmaxf((cy - smin_y) * inv_ext_y, 0.0f), 1.0f);
    float nz = fminf(fmaxf((cz - smin_z) * inv_ext_z, 0.0f), 1.0f);

    u32 qx = (u32)(nx * 1024.0f);
    u32 qy = (u32)(ny * 1024.0f);
    u32 qz = (u32)(nz * 1024.0f);
    if (qx > 1023u) qx = 1023u;
    if (qy > 1023u) qy = 1023u;
    if (qz > 1023u) qz = 1023u;

    out_morton[t] = (expand_bits_10(qx) << 2u) | (expand_bits_10(qy) << 1u) | expand_bits_10(qz);
    out_tri_idx[t] = t;
}

// ---------------------------------------------------------------------------
// 4-pass 8-bit Stable GPU Radix Sort (blockDim.x == 256)
// ---------------------------------------------------------------------------

extern "C" __global__ void radix_histogram_kernel(
    const u32* __restrict__ keys_in,
    i32 n,
    i32 shift,
    i32 num_blocks,
    u32* __restrict__ block_hist
) {
    __shared__ u32 s_hist[256];
    u32 tid = threadIdx.x;
    s_hist[tid] = 0u;
    __syncthreads();

    i32 gid = (i32)(blockIdx.x * 256u + tid);
    if (gid < n) {
        u32 digit = (keys_in[gid] >> (u32)shift) & 0xFFu;
        atomicAdd(&s_hist[digit], 1u);
    }
    __syncthreads();

    // Column-major layout: [digit * num_blocks + blockIdx.x]
    block_hist[(i32)tid * num_blocks + (i32)blockIdx.x] = s_hist[tid];
}

extern "C" __global__ void scan_block_kernel(
    const u32* __restrict__ data_in,
    u32* __restrict__ data_out,
    u32* __restrict__ block_sums,
    i32 n
) {
    __shared__ u32 s_buf[256];
    u32 tid = threadIdx.x;
    i32 gid = (i32)(blockIdx.x * 256u + tid);
    u32 val = (gid < n) ? data_in[gid] : 0u;
    s_buf[tid] = val;
    __syncthreads();

    // Inclusive Hillis-Steele scan in shared memory (8 steps for 256 threads).
    for (u32 offset = 1u; offset < 256u; offset <<= 1u) {
        u32 add = (tid >= offset) ? s_buf[tid - offset] : 0u;
        __syncthreads();
        s_buf[tid] += add;
        __syncthreads();
    }

    // Convert inclusive -> exclusive by subtracting original element.
    u32 excl = s_buf[tid] - val;
    if (gid < n) {
        data_out[gid] = excl;
    }
    if (block_sums != nullptr && tid == 255u) {
        block_sums[blockIdx.x] = s_buf[255];
    }
}

extern "C" __global__ void scan_add_kernel(
    u32* __restrict__ data,
    const u32* __restrict__ block_sums,
    i32 n
) {
    i32 gid = (i32)(blockIdx.x * 256u + threadIdx.x);
    if (gid < n) {
        data[gid] += block_sums[blockIdx.x];
    }
}

extern "C" __global__ void radix_scatter_kernel(
    const u32* __restrict__ keys_in,
    const i32* __restrict__ vals_in,
    const u32* __restrict__ scanned_hist,
    i32 n,
    i32 shift,
    i32 num_blocks,
    u32* __restrict__ keys_out,
    i32* __restrict__ vals_out
) {
    __shared__ u32 s_warp_hist[8][256];
    __shared__ u32 s_block_off[256];

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5u;

    for (u32 w = 0u; w < 8u; ++w) {
        s_warp_hist[w][tid] = 0u;
    }
    s_block_off[tid] = scanned_hist[(i32)tid * num_blocks + (i32)blockIdx.x];
    __syncthreads();

    i32 gid = (i32)(blockIdx.x * 256u + tid);
    bool valid = gid < n;
    u32 key = valid ? keys_in[gid] : 0u;
    i32 val = valid ? vals_in[gid] : 0;
    u32 digit = valid ? ((key >> (u32)shift) & 0xFFu) : 0u;

    // Exact 8-bit warp-match mask in 8 ballots: zero atomics, deterministic stable rank.
    u32 eq_mask = __ballot_sync(0xFFFFFFFFu, valid ? 1 : 0);
    for (u32 b = 0u; b < 8u; ++b) {
        u32 bit_set = (digit >> b) & 1u;
        u32 bm = __ballot_sync(0xFFFFFFFFu, (valid && bit_set != 0u) ? 1 : 0);
        eq_mask &= bit_set ? bm : ~bm;
    }
    u32 lane_lt = (1u << lane) - 1u;
    u32 rank_in_warp = (u32)__popc(eq_mask & lane_lt);
    u32 warp_count = (u32)__popc(eq_mask);

    if (valid && rank_in_warp == 0u) {
        s_warp_hist[warp][digit] = warp_count;
    }
    __syncthreads();

    // Exclusive prefix sum across the 8 warps for digit == tid.
    u32 running = 0u;
    for (u32 w = 0u; w < 8u; ++w) {
        u32 c = s_warp_hist[w][tid];
        s_warp_hist[w][tid] = running;
        running += c;
    }
    __syncthreads();

    if (valid) {
        u32 dst = s_block_off[digit] + s_warp_hist[warp][digit] + rank_in_warp;
        keys_out[dst] = key;
        vals_out[dst] = val;
    }
}

// ---------------------------------------------------------------------------
// Karras 2012 Radix Tree Construction (internal nodes 0..F-2, leaves F-1..2F-2)
// ---------------------------------------------------------------------------

__device__ __forceinline__ i32 karras_delta(const u32* __restrict__ morton, i32 F, i32 i, i32 j) {
    if (j < 0 || j >= F) return -1;
    u32 ki = morton[i];
    u32 kj = morton[j];
    if (ki == kj) {
        return 32 + __clz((u32)(i ^ j));
    }
    return __clz(ki ^ kj);
}

extern "C" __global__ void build_radix_tree_kernel(
    const u32* __restrict__ sorted_morton,
    i32 num_faces,
    i32* __restrict__ left_child,
    i32* __restrict__ right_child,
    i32* __restrict__ parent
) {
    i32 n_internal = num_faces - 1;
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_internal) return;

    if (i == 0) {
        parent[0] = -1;
    }

    i32 d = (karras_delta(sorted_morton, num_faces, i, i + 1) -
             karras_delta(sorted_morton, num_faces, i, i - 1)) >= 0 ? 1 : -1;
    i32 delta_min = karras_delta(sorted_morton, num_faces, i, i - d);

    i32 l_max = 2;
    while (karras_delta(sorted_morton, num_faces, i, i + l_max * d) > delta_min) {
        l_max <<= 1;
    }

    i32 l = 0;
    for (i32 t = l_max >> 1; t >= 1; t >>= 1) {
        if (karras_delta(sorted_morton, num_faces, i, i + (l + t) * d) > delta_min) {
            l += t;
        }
    }
    i32 j = i + l * d;

    i32 delta_node = karras_delta(sorted_morton, num_faces, i, j);
    i32 s = 0;
    i32 t = l;
    do {
        t = (t + 1) >> 1;
        if (karras_delta(sorted_morton, num_faces, i, i + (s + t) * d) > delta_node) {
            s += t;
        }
    } while (t > 1);
    i32 gamma = i + s * d + (d < 0 ? d : 0);

    i32 first = (i < j) ? i : j;
    i32 last = (i > j) ? i : j;
    i32 lc = (first == gamma) ? (n_internal + gamma) : gamma;
    i32 rc = (last == gamma + 1) ? (n_internal + gamma + 1) : (gamma + 1);

    left_child[i] = lc;
    right_child[i] = rc;
    parent[lc] = i;
    parent[rc] = i;
}

// ---------------------------------------------------------------------------
// Bottom-Up AABB Refitting + Leaf Triangle Packing
// ---------------------------------------------------------------------------

extern "C" __global__ void refit_aabbs_kernel(
    const float* __restrict__ verts_f32,
    const i32* __restrict__ faces,
    const i32* __restrict__ face_ids,
    const i32* __restrict__ sorted_tri,
    const i32* __restrict__ left_child,
    const i32* __restrict__ right_child,
    const i32* __restrict__ parent,
    i32 num_faces,
    float aabb_pad,
    u32* __restrict__ visited,
    volatile float* __restrict__ bmin,
    volatile float* __restrict__ bmax,
    float* __restrict__ leaf_v0,
    float* __restrict__ leaf_e1,
    float* __restrict__ leaf_e2,
    i32* __restrict__ leaf_face_ids
) {
    i32 k = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= num_faces) return;

    i32 n_internal = num_faces - 1;
    i32 tri = sorted_tri[k];
    i32 i0 = faces[3 * tri + 0];
    i32 i1 = faces[3 * tri + 1];
    i32 i2 = faces[3 * tri + 2];

    float v0x = verts_f32[3 * i0 + 0], v0y = verts_f32[3 * i0 + 1], v0z = verts_f32[3 * i0 + 2];
    float v1x = verts_f32[3 * i1 + 0], v1y = verts_f32[3 * i1 + 1], v1z = verts_f32[3 * i1 + 2];
    float v2x = verts_f32[3 * i2 + 0], v2y = verts_f32[3 * i2 + 1], v2z = verts_f32[3 * i2 + 2];

    leaf_v0[3 * k + 0] = v0x;
    leaf_v0[3 * k + 1] = v0y;
    leaf_v0[3 * k + 2] = v0z;
    leaf_e1[3 * k + 0] = v1x - v0x;
    leaf_e1[3 * k + 1] = v1y - v0y;
    leaf_e1[3 * k + 2] = v1z - v0z;
    leaf_e2[3 * k + 0] = v2x - v0x;
    leaf_e2[3 * k + 1] = v2y - v0y;
    leaf_e2[3 * k + 2] = v2z - v0z;
    leaf_face_ids[k] = (face_ids != nullptr) ? face_ids[tri] : tri;

    i32 node = n_internal + k;
    bmin[3 * node + 0] = fminf(fminf(v0x, v1x), v2x) - aabb_pad;
    bmin[3 * node + 1] = fminf(fminf(v0y, v1y), v2y) - aabb_pad;
    bmin[3 * node + 2] = fminf(fminf(v0z, v1z), v2z) - aabb_pad;
    bmax[3 * node + 0] = fmaxf(fmaxf(v0x, v1x), v2x) + aabb_pad;
    bmax[3 * node + 1] = fmaxf(fmaxf(v0y, v1y), v2y) + aabb_pad;
    bmax[3 * node + 2] = fmaxf(fmaxf(v0z, v1z), v2z) + aabb_pad;

    if (n_internal == 0) {
        return;
    }

    __threadfence();
    i32 cur = parent[node];
    while (cur >= 0) {
        u32 prev = atomicAdd(&visited[cur], 1u);
        if (prev == 0u) {
            return;
        }
        __threadfence();
        i32 lc = left_child[cur];
        i32 rc = right_child[cur];
        bmin[3 * cur + 0] = fminf(bmin[3 * lc + 0], bmin[3 * rc + 0]);
        bmin[3 * cur + 1] = fminf(bmin[3 * lc + 1], bmin[3 * rc + 1]);
        bmin[3 * cur + 2] = fminf(bmin[3 * lc + 2], bmin[3 * rc + 2]);
        bmax[3 * cur + 0] = fmaxf(bmax[3 * lc + 0], bmax[3 * rc + 0]);
        bmax[3 * cur + 1] = fmaxf(bmax[3 * lc + 1], bmax[3 * rc + 1]);
        bmax[3 * cur + 2] = fmaxf(bmax[3 * lc + 2], bmax[3 * rc + 2]);
        __threadfence();
        cur = parent[cur];
    }
}
"""

# ---------------------------------------------------------------------------
# Native CUDA C++ Raytracing Kernels (Stack Traversal + Inline Double Re-Verification)
# ---------------------------------------------------------------------------
RAYTRACE_CUDA: Final = r"""
typedef signed char i8;
typedef unsigned char u8;
typedef int i32;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;

#define BVH_STACK_CAP 64

__device__ __forceinline__ float safe_inv_f(float d) {
    return (fabsf(d) > 1e-12f) ? (1.0f / d) : ((d >= 0.0f) ? 1e12f : -1e12f);
}

__device__ __forceinline__ bool slab_hit_t(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    i32 node,
    float ox, float oy, float oz,
    float ix, float iy, float iz,
    float max_t,
    float& out_tmin
) {
    float x0 = (bmin[3 * node + 0] - ox) * ix;
    float x1 = (bmax[3 * node + 0] - ox) * ix;
    float y0 = (bmin[3 * node + 1] - oy) * iy;
    float y1 = (bmax[3 * node + 1] - oy) * iy;
    float z0 = (bmin[3 * node + 2] - oz) * iz;
    float z1 = (bmax[3 * node + 2] - oz) * iz;
    float tmin = fmaxf(fmaxf(fminf(x0, x1), fminf(y0, y1)), fmaxf(fminf(z0, z1), 0.0f));
    float tmax = fminf(fminf(fmaxf(x0, x1), fmaxf(y0, y1)), fminf(fmaxf(z0, z1), max_t));
    out_tmin = tmin;
    return tmax >= tmin;
}

// Exact IEEE-754 double-precision Moller-Trumbore (compiled with --fmad=false).
__device__ __forceinline__ bool mt_exact_double(
    const double* __restrict__ verts_f64,
    const i32* __restrict__ faces,
    i32 tri_idx,
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double t_max,
    double& out_t,
    double& out_det,
    bool& out_border
) {
    i32 i0 = faces[3 * tri_idx + 0];
    i32 i1 = faces[3 * tri_idx + 1];
    i32 i2 = faces[3 * tri_idx + 2];

    double v0x = verts_f64[3 * i0 + 0], v0y = verts_f64[3 * i0 + 1], v0z = verts_f64[3 * i0 + 2];
    double e1x = verts_f64[3 * i1 + 0] - v0x, e1y = verts_f64[3 * i1 + 1] - v0y, e1z = verts_f64[3 * i1 + 2] - v0z;
    double e2x = verts_f64[3 * i2 + 0] - v0x, e2y = verts_f64[3 * i2 + 1] - v0y, e2z = verts_f64[3 * i2 + 2] - v0z;

    double px = dy * e2z - dz * e2y;
    double py = dz * e2x - dx * e2z;
    double pz = dx * e2y - dy * e2x;
    double det = e1x * px + e1y * py + e1z * pz;
    double abs_det = fabs(det);
    out_det = det;

    if (abs_det <= 1e-12) {
        out_t = 0.0;
        out_border = (abs_det > 0.0);
        return false;
    }

    double inv_det = 1.0 / det;
    double tx = ox - v0x, ty = oy - v0y, tz = oz - v0z;
    double u = (tx * px + ty * py + tz * pz) * inv_det;
    double qx = ty * e1z - tz * e1y;
    double qy = tz * e1x - tx * e1z;
    double qz = tx * e1y - ty * e1x;
    double v = (dx * qx + dy * qy + dz * qz) * inv_det;
    double t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
    double uv = u + v;
    out_t = t;

    const double BARY_D_EPS = 1e-11;
    const double BARY_D_B = 1e-9;
    const double T_D_B = 1e-9;

    bool hit = (u >= -BARY_D_EPS) && (v >= -BARY_D_EPS) && (uv <= 1.0 + BARY_D_EPS) &&
               (t >= 0.0) && (t < t_max);
    bool wide_bary = (u >= -BARY_D_B) && (v >= -BARY_D_B) && (uv <= 1.0 + BARY_D_B);
    bool near_edge = (u <= BARY_D_B) || (v <= BARY_D_B) || (uv >= 1.0 - BARY_D_B);
    bool near_t0 = (t >= -T_D_B) && (t <= T_D_B);
    bool near_tmax = (t_max < 1e29) && (fabs(t - t_max) <= T_D_B);
    out_border = wide_bary && (t >= -T_D_B) && (t <= t_max + T_D_B) && (near_edge || near_t0 || near_tmax);
    return hit;
}

// ---------------------------------------------------------------------------
// Any-Hit Stack Traversal with Inline Double Borderline Verification
// ---------------------------------------------------------------------------
__device__ void trace_any_hit_exact(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const i32* __restrict__ left_child,
    const i32* __restrict__ right_child,
    const float* __restrict__ leaf_v0,
    const float* __restrict__ leaf_e1,
    const float* __restrict__ leaf_e2,
    const i32* __restrict__ sorted_tri,
    const double* __restrict__ verts_f64,
    const i32* __restrict__ faces,
    i32 n_internal,
    double ox_d, double oy_d, double oz_d,
    double dx_d, double dy_d, double dz_d,
    double tmax_d,
    double mesh_ox, double mesh_oy, double mesh_oz,
    bool& out_hit,
    bool& out_border
) {
    const float BARY_EPS = 1e-5f;
    const float DET_EPS = 1e-8f;
    const float BARY_B = 2e-4f;
    const float T_B = 1e-3f;
    const float DET_B = 1e-7f;

    float ox = (float)(ox_d - mesh_ox);
    float oy = (float)(oy_d - mesh_oy);
    float oz = (float)(oz_d - mesh_oz);
    float dx = (float)dx_d;
    float dy = (float)dy_d;
    float dz = (float)dz_d;
    float ix = safe_inv_f(dx);
    float iy = safe_inv_f(dy);
    float iz = safe_inv_f(dz);
    float tmax_f = (float)tmax_d;
    float cull_t = tmax_f + T_B;

    float root_t = 0.0f;
    if (!slab_hit_t(bmin, bmax, 0, ox, oy, oz, ix, iy, iz, cull_t, root_t)) {
        out_hit = false;
        out_border = false;
        return;
    }

    i32 stack[BVH_STACK_CAP];
    i32 sp = 0;
    i32 cur = 0;
    bool any_border = false;
    bool any_hit = false;

    while (true) {
        if (cur >= n_internal) {
            i32 leaf = cur - n_internal;
            float v0x = leaf_v0[3 * leaf + 0], v0y = leaf_v0[3 * leaf + 1], v0z = leaf_v0[3 * leaf + 2];
            float e1x = leaf_e1[3 * leaf + 0], e1y = leaf_e1[3 * leaf + 1], e1z = leaf_e1[3 * leaf + 2];
            float e2x = leaf_e2[3 * leaf + 0], e2y = leaf_e2[3 * leaf + 1], e2z = leaf_e2[3 * leaf + 2];

            float px = dy * e2z - dz * e2y;
            float py = dz * e2x - dx * e2z;
            float pz = dx * e2y - dy * e2x;
            float det = e1x * px + e1y * py + e1z * pz;
            float abs_det = fabsf(det);
            bool valid_det = abs_det > DET_EPS;
            float inv_det = valid_det ? (1.0f / det) : 0.0f;
            float tx = ox - v0x, ty = oy - v0y, tz = oz - v0z;
            float u = (tx * px + ty * py + tz * pz) * inv_det;
            float qx = ty * e1z - tz * e1y;
            float qy = tz * e1x - tx * e1z;
            float qz = tx * e1y - ty * e1x;
            float v = (dx * qx + dy * qy + dz * qz) * inv_det;
            float t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
            float uv = u + v;

            bool clean_hit = (abs_det > DET_B) && (u > BARY_B) && (v > BARY_B) &&
                             (uv < 1.0f - BARY_B) && (t > T_B) && (t < tmax_f - T_B);
            if (clean_hit) {
                out_hit = true;
                out_border = false;
                return;
            }

            bool tri_hit = valid_det && (u >= -BARY_EPS) && (v >= -BARY_EPS) &&
                           (uv <= 1.0f + BARY_EPS) && (t >= 0.0f) && (t < tmax_f);
            bool wide_bary = (u >= -BARY_B) && (v >= -BARY_B) && (uv <= 1.0f + BARY_B);
            bool near_edge = (u <= BARY_B) || (v <= BARY_B) || (uv >= 1.0f - BARY_B);
            bool near_t0 = (t >= -T_B) && (t <= T_B);
            bool near_tmax = fabsf(t - tmax_f) <= T_B;
            bool near_det = (abs_det > 0.0f) && (abs_det <= DET_B);
            bool tri_border = near_det || (valid_det && wide_bary && (t >= -T_B) &&
                              (t <= cull_t) && (near_edge || near_t0 || near_tmax));

            if (tri_hit || tri_border) {
                double dt = 0.0, ddet = 0.0;
                bool dborder = false;
                bool dhit = mt_exact_double(
                    verts_f64, faces, sorted_tri[leaf],
                    ox_d, oy_d, oz_d, dx_d, dy_d, dz_d, tmax_d,
                    dt, ddet, dborder
                );
                if (dhit && !dborder) {
                    out_hit = true;
                    out_border = false;
                    return;
                }
                if (dhit) any_hit = true;
                if (dborder) any_border = true;
            }

            if (sp == 0) break;
            cur = stack[--sp];
        } else {
            i32 lc = left_child[cur];
            i32 rc = right_child[cur];
            float tl = 0.0f, tr = 0.0f;
            bool hl = slab_hit_t(bmin, bmax, lc, ox, oy, oz, ix, iy, iz, cull_t, tl);
            bool hr = slab_hit_t(bmin, bmax, rc, ox, oy, oz, ix, iy, iz, cull_t, tr);
            if (hl && hr) {
                i32 near_c = (tl <= tr) ? lc : rc;
                i32 far_c = (tl <= tr) ? rc : lc;
                if (sp < BVH_STACK_CAP) {
                    stack[sp++] = far_c;
                } else {
                    any_border = true;
                }
                cur = near_c;
            } else if (hl) {
                cur = lc;
            } else if (hr) {
                cur = rc;
            } else {
                if (sp == 0) break;
                cur = stack[--sp];
            }
        }
    }

    out_hit = any_hit;
    out_border = any_border;
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused Area-Pair Visibility (1 thread per pair, early-out on clear)
// ---------------------------------------------------------------------------
extern "C" __global__ void pair_visible_kernel(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const i32* __restrict__ left_child,
    const i32* __restrict__ right_child,
    const float* __restrict__ leaf_v0,
    const float* __restrict__ leaf_e1,
    const float* __restrict__ leaf_e2,
    const i32* __restrict__ sorted_tri,
    const double* __restrict__ verts_f64,
    const i32* __restrict__ faces,
    i32 n_internal,
    double mesh_ox, double mesh_oy, double mesh_oz,
    const double* __restrict__ points,
    const i32* __restrict__ src_idx,
    const i32* __restrict__ dst_idx,
    i32 num_pairs,
    i32 samples,
    double ray_eps,
    u8* __restrict__ out_visible,
    u8* __restrict__ out_border
) {
    i32 p = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= num_pairs) return;

    i32 a = src_idx[p];
    i32 b = dst_idx[p];
    i64 base_a = (i64)a * (i64)samples * 3LL;
    i64 base_b = (i64)b * (i64)samples * 3LL;
    double two_eps = 2.0 * ray_eps;
    bool pair_border = false;

    for (i32 si = 0; si < samples; ++si) {
        i64 off_a = base_a + (i64)si * 3LL;
        double ax = points[off_a + 0];
        double ay = points[off_a + 1];
        double az = points[off_a + 2];
        for (i32 di = 0; di < samples; ++di) {
            i64 off_b = base_b + (i64)di * 3LL;
            double dx = points[off_b + 0] - ax;
            double dy = points[off_b + 1] - ay;
            double dz = points[off_b + 2] - az;
            double len = sqrt(dx * dx + dy * dy + dz * dz);
            if (len <= two_eps) {
                if (fabs(len - two_eps) <= 1e-10) {
                    pair_border = true;
                } else {
                    out_visible[p] = 1;
                    out_border[p] = 0;
                    return;
                }
                continue;
            }
            double inv_len = 1.0 / len;
            double ux = dx * inv_len;
            double uy = dy * inv_len;
            double uz = dz * inv_len;
            double ox_d = ax + ux * ray_eps;
            double oy_d = ay + uy * ray_eps;
            double oz_d = az + uz * ray_eps;
            double tmax_d = len - two_eps;

            bool hit = false;
            bool border = false;
            trace_any_hit_exact(
                bmin, bmax, left_child, right_child,
                leaf_v0, leaf_e1, leaf_e2, sorted_tri,
                verts_f64, faces, n_internal,
                ox_d, oy_d, oz_d, ux, uy, uz, tmax_d,
                mesh_ox, mesh_oy, mesh_oz,
                hit, border
            );
            if (!hit && !border) {
                out_visible[p] = 1;
                out_border[p] = 0;
                return;
            }
            if (border) {
                pair_border = true;
            }
        }
    }

    out_visible[p] = 0;
    out_border[p] = pair_border ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Kernel 2: Batched Segment Any-Hit (visible_many / walkable_many)
// ---------------------------------------------------------------------------
extern "C" __global__ void any_hit_kernel(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const i32* __restrict__ left_child,
    const i32* __restrict__ right_child,
    const float* __restrict__ leaf_v0,
    const float* __restrict__ leaf_e1,
    const float* __restrict__ leaf_e2,
    const i32* __restrict__ sorted_tri,
    const double* __restrict__ verts_f64,
    const i32* __restrict__ faces,
    i32 n_internal,
    double mesh_ox, double mesh_oy, double mesh_oz,
    const double* __restrict__ segments,
    i32 num_rays,
    double ray_eps,
    u8* __restrict__ out_visible,
    u8* __restrict__ out_border
) {
    i32 r = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= num_rays) return;

    i64 off = (i64)r * 6LL;
    double ax = segments[off + 0], ay = segments[off + 1], az = segments[off + 2];
    double dx = segments[off + 3] - ax;
    double dy = segments[off + 4] - ay;
    double dz = segments[off + 5] - az;
    double len = sqrt(dx * dx + dy * dy + dz * dz);
    double two_eps = 2.0 * ray_eps;

    if (len <= two_eps) {
        out_visible[r] = 1;
        out_border[r] = (fabs(len - two_eps) <= 1e-10) ? 1 : 0;
        return;
    }

    double inv_len = 1.0 / len;
    double ux = dx * inv_len, uy = dy * inv_len, uz = dz * inv_len;
    double ox_d = ax + ux * ray_eps;
    double oy_d = ay + uy * ray_eps;
    double oz_d = az + uz * ray_eps;
    double tmax_d = len - two_eps;

    bool hit = false;
    bool border = false;
    trace_any_hit_exact(
        bmin, bmax, left_child, right_child,
        leaf_v0, leaf_e1, leaf_e2, sorted_tri,
        verts_f64, faces, n_internal,
        ox_d, oy_d, oz_d, ux, uy, uz, tmax_d,
        mesh_ox, mesh_oy, mesh_oz,
        hit, border
    );
    out_visible[r] = hit ? 0 : 1;
    out_border[r] = border ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Kernel 3: Batched Closest-Hit (intersects_first / floor_below)
// ---------------------------------------------------------------------------
extern "C" __global__ void first_hit_kernel(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const i32* __restrict__ left_child,
    const i32* __restrict__ right_child,
    const float* __restrict__ leaf_v0,
    const float* __restrict__ leaf_e1,
    const float* __restrict__ leaf_e2,
    const i32* __restrict__ leaf_face_ids,
    const i32* __restrict__ sorted_tri,
    const double* __restrict__ verts_f64,
    const i32* __restrict__ faces,
    i32 n_internal,
    double mesh_ox, double mesh_oy, double mesh_oz,
    const double* __restrict__ origins,
    const double* __restrict__ dirs,
    i32 num_rays,
    double max_dist,
    i32* __restrict__ out_face,
    u8* __restrict__ out_border
) {
    i32 r = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= num_rays) return;

    const float DET_EPS = 1e-8f;
    const float BARY_B = 2e-4f;
    const float T_B = 1e-3f;
    const float DET_B = 1e-7f;
    const float BIG_T_F = 1e30f;

    i64 off = (i64)r * 3LL;
    double ox_d = origins[off + 0], oy_d = origins[off + 1], oz_d = origins[off + 2];
    double rdx = dirs[off + 0], rdy = dirs[off + 1], rdz = dirs[off + 2];
    double norm = sqrt(rdx * rdx + rdy * rdy + rdz * rdz);
    if (norm <= 0.0 || max_dist <= 0.0) {
        out_face[r] = -1;
        out_border[r] = 0;
        return;
    }

    double inv_norm = 1.0 / norm;
    double dx_d = rdx * inv_norm, dy_d = rdy * inv_norm, dz_d = rdz * inv_norm;

    float ox = (float)(ox_d - mesh_ox);
    float oy = (float)(oy_d - mesh_oy);
    float oz = (float)(oz_d - mesh_oz);
    float dx = (float)dx_d, dy = (float)dy_d, dz = (float)dz_d;
    float ix = safe_inv_f(dx), iy = safe_inv_f(dy), iz = safe_inv_f(dz);

    double best_t_d = (max_dist < 1e30) ? max_dist : 1e30;
    float best_t_f = (float)best_t_d;
    i32 best_face = -1;
    double border_t_d = 1e30;
    bool overflow = false;

    float root_t = 0.0f;
    if (!slab_hit_t(bmin, bmax, 0, ox, oy, oz, ix, iy, iz, fminf(best_t_f + T_B, BIG_T_F), root_t)) {
        out_face[r] = -1;
        out_border[r] = 0;
        return;
    }

    i32 stack[BVH_STACK_CAP];
    i32 sp = 0;
    i32 cur = 0;

    while (true) {
        if (cur >= n_internal) {
            i32 leaf = cur - n_internal;
            float v0x = leaf_v0[3 * leaf + 0], v0y = leaf_v0[3 * leaf + 1], v0z = leaf_v0[3 * leaf + 2];
            float e1x = leaf_e1[3 * leaf + 0], e1y = leaf_e1[3 * leaf + 1], e1z = leaf_e1[3 * leaf + 2];
            float e2x = leaf_e2[3 * leaf + 0], e2y = leaf_e2[3 * leaf + 1], e2z = leaf_e2[3 * leaf + 2];

            float px = dy * e2z - dz * e2y;
            float py = dz * e2x - dx * e2z;
            float pz = dx * e2y - dy * e2x;
            float det = e1x * px + e1y * py + e1z * pz;
            float abs_det = fabsf(det);
            bool valid_det = abs_det > DET_EPS;
            float inv_det = valid_det ? (1.0f / det) : 0.0f;
            float tx = ox - v0x, ty = oy - v0y, tz = oz - v0z;
            float u = (tx * px + ty * py + tz * pz) * inv_det;
            float qx = ty * e1z - tz * e1y;
            float qy = tz * e1x - tx * e1z;
            float qz = tx * e1y - ty * e1x;
            float v = (dx * qx + dy * qy + dz * qz) * inv_det;
            float t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
            float uv = u + v;

            float cull_f = fminf(best_t_f + T_B, BIG_T_F);
            bool wide_bary = (u >= -BARY_B) && (v >= -BARY_B) && (uv <= 1.0f + BARY_B);
            bool cand = (abs_det > 0.0f && abs_det <= DET_B) ||
                        (valid_det && wide_bary && (t >= -T_B) && (t <= cull_f));

            if (cand) {
                double dt = 0.0, ddet = 0.0;
                bool dborder = false;
                bool dhit = mt_exact_double(
                    verts_f64, faces, sorted_tri[leaf],
                    ox_d, oy_d, oz_d, dx_d, dy_d, dz_d, max_dist,
                    dt, ddet, dborder
                );
                i32 f_id = leaf_face_ids[leaf];
                if (dborder) {
                    double cand_bt = (fabs(ddet) <= 1e-12) ? 0.0 : fmax(dt, 0.0);
                    if (cand_bt < border_t_d) border_t_d = cand_bt;
                }
                if (dhit) {
                    if (best_face >= 0 && f_id != best_face && fabs(dt - best_t_d) <= 1e-9) {
                        double cand_bt = fmin(dt, best_t_d);
                        if (cand_bt < border_t_d) border_t_d = cand_bt;
                    }
                    if (dt < best_t_d) {
                        best_t_d = dt;
                        best_t_f = (float)dt;
                        best_face = f_id;
                    }
                }
            }

            if (sp == 0) break;
            cur = stack[--sp];
        } else {
            i32 lc = left_child[cur];
            i32 rc = right_child[cur];
            float cull_f = fminf(best_t_f + T_B, BIG_T_F);
            float tl = 0.0f, tr = 0.0f;
            bool hl = slab_hit_t(bmin, bmax, lc, ox, oy, oz, ix, iy, iz, cull_f, tl);
            bool hr = slab_hit_t(bmin, bmax, rc, ox, oy, oz, ix, iy, iz, cull_f, tr);
            if (hl && hr) {
                i32 near_c = (tl <= tr) ? lc : rc;
                i32 far_c = (tl <= tr) ? rc : lc;
                if (sp < BVH_STACK_CAP) {
                    stack[sp++] = far_c;
                } else {
                    overflow = true;
                }
                cur = near_c;
            } else if (hl) {
                cur = lc;
            } else if (hr) {
                cur = rc;
            } else {
                if (sp == 0) break;
                cur = stack[--sp];
            }
        }
    }

    out_face[r] = best_face;
    bool is_border = overflow || ((border_t_d < 1e29) && (border_t_d <= best_t_d + 1e-6));
    out_border[r] = is_border ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Inside-Solid Helper + Kernels (Points & 2D Grids)
// ---------------------------------------------------------------------------
__device__ void inside_one_dir_exact(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const i32* __restrict__ left_child,
    const i32* __restrict__ right_child,
    const float* __restrict__ leaf_v0,
    const float* __restrict__ leaf_e1,
    const float* __restrict__ leaf_e2,
    const i32* __restrict__ leaf_face_ids,
    const i32* __restrict__ sorted_tri,
    const double* __restrict__ verts_f64,
    const i32* __restrict__ faces,
    i32 n_internal,
    double mesh_ox, double mesh_oy, double mesh_oz,
    double px0_d, double py0_d, double pz0_d,
    double dx_d, double dy_d, double dz_d,
    double touching_d, i32 most_touching,
    i32& out_face,
    bool& out_border
) {
    const float DET_EPS = 1e-8f;
    const float BARY_B = 2e-4f;
    const float T_B = 1e-3f;
    const float DET_B = 1e-7f;
    const float TOUCH_B_F = 1e-3f;
    const float BIG_T_F = 1e30f;
    const double BIG_T_D = 1e30;
    const double BIG_T_HIT_D = 1e29;
    const double two_touch_d = 2.0 * touching_d;
    const float two_touch_f = (float)two_touch_d;

    float dx = (float)dx_d, dy = (float)dy_d, dz = (float)dz_d;
    float ix = safe_inv_f(dx), iy = safe_inv_f(dy), iz = safe_inv_f(dz);

    double cx_d = px0_d, cy_d = py0_d, cz_d = pz0_d;
    i32 saved_face = -1;

    for (i32 t_step = 0; t_step < most_touching; ++t_step) {
        double out_t_d = BIG_T_D;
        i32 out_f = -1;
        double into_t_d = BIG_T_D;
        double border_t_d = BIG_T_D;
        float out_t_f = BIG_T_F;
        float into_t_f = BIG_T_F;
        bool overflow = false;

        float cx = (float)(cx_d - mesh_ox);
        float cy = (float)(cy_d - mesh_oy);
        float cz = (float)(cz_d - mesh_oz);

        float root_t = 0.0f;
        if (slab_hit_t(bmin, bmax, 0, cx, cy, cz, ix, iy, iz, BIG_T_F, root_t)) {
            i32 stack[BVH_STACK_CAP];
            i32 sp = 0;
            i32 cur = 0;

            while (true) {
                if (cur >= n_internal) {
                    i32 leaf = cur - n_internal;
                    float v0x = leaf_v0[3 * leaf + 0], v0y = leaf_v0[3 * leaf + 1], v0z = leaf_v0[3 * leaf + 2];
                    float e1x = leaf_e1[3 * leaf + 0], e1y = leaf_e1[3 * leaf + 1], e1z = leaf_e1[3 * leaf + 2];
                    float e2x = leaf_e2[3 * leaf + 0], e2y = leaf_e2[3 * leaf + 1], e2z = leaf_e2[3 * leaf + 2];

                    float px = dy * e2z - dz * e2y;
                    float py = dz * e2x - dx * e2z;
                    float pz = dx * e2y - dy * e2x;
                    float det = e1x * px + e1y * py + e1z * pz;
                    float abs_det = fabsf(det);
                    bool valid_det = abs_det > DET_EPS;
                    float inv_det = valid_det ? (1.0f / det) : 0.0f;
                    float tx = cx - v0x, ty = cy - v0y, tz = cz - v0z;
                    float u = (tx * px + ty * py + tz * pz) * inv_det;
                    float qx = ty * e1z - tz * e1y;
                    float qy = tz * e1x - tx * e1z;
                    float qz = tx * e1y - ty * e1x;
                    float v = (dx * qx + dy * qy + dz * qz) * inv_det;
                    float t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
                    float uv = u + v;

                    float cull_f = fminf(fmaxf(out_t_f, into_t_f), fminf(out_t_f, into_t_f) + two_touch_f) + TOUCH_B_F;
                    bool wide_bary = (u >= -BARY_B) && (v >= -BARY_B) && (uv <= 1.0f + BARY_B);
                    bool cand = (abs_det > 0.0f && abs_det <= DET_B) ||
                                (valid_det && wide_bary && (t >= -T_B) && (t <= cull_f + T_B));

                    if (cand) {
                        double dt = 0.0, ddet = 0.0;
                        bool dborder = false;
                        bool dhit = mt_exact_double(
                            verts_f64, faces, sorted_tri[leaf],
                            cx_d, cy_d, cz_d, dx_d, dy_d, dz_d, BIG_T_D,
                            dt, ddet, dborder
                        );
                        i32 f_id = leaf_face_ids[leaf];
                        if (dborder) {
                            double cand_bt = (fabs(ddet) <= 1e-12) ? 0.0 : fmax(dt, 0.0);
                            if (cand_bt < border_t_d) border_t_d = cand_bt;
                        }
                        if (dhit) {
                            if (ddet < -1e-12) {
                                // Leaving solid (normal . dir > 0)
                                if (out_f >= 0 && f_id != out_f && fabs(dt - out_t_d) <= 1e-9) {
                                    double cand_bt = fmin(dt, out_t_d);
                                    if (cand_bt < border_t_d) border_t_d = cand_bt;
                                }
                                if (dt < out_t_d) {
                                    out_t_d = dt;
                                    out_t_f = (float)dt;
                                    out_f = f_id;
                                }
                            } else if (ddet > 1e-12) {
                                // Entering solid (normal . dir < 0)
                                if (dt < into_t_d) {
                                    into_t_d = dt;
                                    into_t_f = (float)dt;
                                }
                            }
                        }
                    }

                    if (sp == 0) break;
                    cur = stack[--sp];
                } else {
                    i32 lc = left_child[cur];
                    i32 rc = right_child[cur];
                    float cull_f = fminf(fmaxf(out_t_f, into_t_f), fminf(out_t_f, into_t_f) + two_touch_f) + TOUCH_B_F;
                    float tl = 0.0f, tr = 0.0f;
                    bool hl = slab_hit_t(bmin, bmax, lc, cx, cy, cz, ix, iy, iz, cull_f, tl);
                    bool hr = slab_hit_t(bmin, bmax, rc, cx, cy, cz, ix, iy, iz, cull_f, tr);
                    if (hl && hr) {
                        i32 near_c = (tl <= tr) ? lc : rc;
                        i32 far_c = (tl <= tr) ? rc : lc;
                        if (sp < BVH_STACK_CAP) {
                            stack[sp++] = far_c;
                        } else {
                            overflow = true;
                        }
                        cur = near_c;
                    } else if (hl) {
                        cur = lc;
                    } else if (hr) {
                        cur = rc;
                    } else {
                        if (sp == 0) break;
                        cur = stack[--sp];
                    }
                }
            }
        }

        bool out_hit = out_t_d < BIG_T_HIT_D;
        double final_cull_d = fmin(fmax(out_t_d, into_t_d), fmin(out_t_d, into_t_d) + two_touch_d);
        bool hit_border = overflow || ((border_t_d < BIG_T_HIT_D) && (border_t_d <= final_cull_d + 1e-6));
        bool touch_border = out_hit && (fabs(fabs(out_t_d - into_t_d) - touching_d) <= 1e-7);
        if (hit_border || touch_border) {
            out_face = saved_face;
            out_border = true;
            return;
        }
        bool touches = out_hit && (out_t_d <= into_t_d + touching_d) && (into_t_d <= out_t_d + touching_d);
        bool inside = out_hit && (out_t_d < into_t_d - touching_d);
        if ((inside || touches) && saved_face < 0) {
            saved_face = out_f;
        }
        if (!inside && !touches) {
            out_face = -1;
            out_border = false;
            return;
        }
        if (!touches) {
            out_face = saved_face;
            out_border = false;
            return;
        }
        double step_dist = out_t_d + two_touch_d;
        cx_d += step_dist * dx_d;
        cy_d += step_dist * dy_d;
        cz_d += step_dist * dz_d;
    }

    // Exhausted most_touching steps -> flag borderline for exact CPU check.
    out_face = -1;
    out_border = true;
}

extern "C" __global__ void inside_solid_kernel(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const i32* __restrict__ left_child,
    const i32* __restrict__ right_child,
    const float* __restrict__ leaf_v0,
    const float* __restrict__ leaf_e1,
    const float* __restrict__ leaf_e2,
    const i32* __restrict__ leaf_face_ids,
    const i32* __restrict__ sorted_tri,
    const double* __restrict__ verts_f64,
    const i32* __restrict__ faces,
    i32 n_internal,
    double mesh_ox, double mesh_oy, double mesh_oz,
    const double* __restrict__ points,
    i32 num_points,
    double d0x, double d0y, double d0z,
    double d1x, double d1y, double d1z,
    double touching, i32 most_touching,
    i32* __restrict__ out_face,
    u8* __restrict__ out_border
) {
    i32 idx = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= num_points) return;

    i64 off = (i64)idx * 3LL;
    double px_d = points[off + 0], py_d = points[off + 1], pz_d = points[off + 2];
    float px = (float)(px_d - mesh_ox);
    float py = (float)(py_d - mesh_oy);
    float pz = (float)(pz_d - mesh_oz);
    float touch_f = (float)touching + 1e-3f;

    if (px < bmin[0] - touch_f || px > bmax[0] + touch_f ||
        py < bmin[1] - touch_f || py > bmax[1] + touch_f ||
        pz < bmin[2] - touch_f || pz > bmax[2] + touch_f) {
        out_face[idx] = -1;
        out_border[idx] = 0;
        return;
    }

    i32 f0 = -1;
    bool b0 = false;
    inside_one_dir_exact(
        bmin, bmax, left_child, right_child,
        leaf_v0, leaf_e1, leaf_e2, leaf_face_ids, sorted_tri,
        verts_f64, faces, n_internal, mesh_ox, mesh_oy, mesh_oz,
        px_d, py_d, pz_d, d0x, d0y, d0z, touching, most_touching, f0, b0
    );
    if (b0 || f0 < 0) {
        out_face[idx] = f0;
        out_border[idx] = b0 ? 1 : 0;
        return;
    }

    i32 f1 = -1;
    bool b1 = false;
    inside_one_dir_exact(
        bmin, bmax, left_child, right_child,
        leaf_v0, leaf_e1, leaf_e2, leaf_face_ids, sorted_tri,
        verts_f64, faces, n_internal, mesh_ox, mesh_oy, mesh_oz,
        px_d, py_d, pz_d, d1x, d1y, d1z, touching, most_touching, f1, b1
    );
    out_face[idx] = (f1 < 0) ? -1 : f0;
    out_border[idx] = b1 ? 1 : 0;
}

extern "C" __global__ void inside_solid_grids_kernel(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const i32* __restrict__ left_child,
    const i32* __restrict__ right_child,
    const float* __restrict__ leaf_v0,
    const float* __restrict__ leaf_e1,
    const float* __restrict__ leaf_e2,
    const i32* __restrict__ leaf_face_ids,
    const i32* __restrict__ sorted_tri,
    const double* __restrict__ verts_f64,
    const i32* __restrict__ faces,
    i32 n_internal,
    double mesh_ox, double mesh_oy, double mesh_oz,
    const i32* __restrict__ grid_starts,
    const i32* __restrict__ grid_ny,
    const double* __restrict__ grid_ox,
    const double* __restrict__ grid_oy,
    const double* __restrict__ grid_oz,
    const double* __restrict__ grid_cell,
    i32 n_grids, i32 total_pts,
    double d0x, double d0y, double d0z,
    double d1x, double d1y, double d1z,
    double touching, i32 most_touching,
    i32* __restrict__ out_face,
    u8* __restrict__ out_border
) {
    i32 idx = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_pts) return;

    i32 lo = 0, hi = n_grids - 1;
    while (lo < hi) {
        i32 mid = (lo + hi + 1) >> 1;
        if (grid_starts[mid] <= idx) lo = mid;
        else hi = mid - 1;
    }
    i32 g = lo;
    i32 local = idx - grid_starts[g];
    i32 ny = grid_ny[g];
    i32 ix = local / ny;
    i32 iy = local - ix * ny;
    double cell = grid_cell[g];
    double px_d = grid_ox[g] + (double)ix * cell;
    double py_d = grid_oy[g] + (double)iy * cell;
    double pz_d = grid_oz[g];

    float px = (float)(px_d - mesh_ox);
    float py = (float)(py_d - mesh_oy);
    float pz = (float)(pz_d - mesh_oz);
    float touch_f = (float)touching + 1e-3f;

    if (px < bmin[0] - touch_f || px > bmax[0] + touch_f ||
        py < bmin[1] - touch_f || py > bmax[1] + touch_f ||
        pz < bmin[2] - touch_f || pz > bmax[2] + touch_f) {
        out_face[idx] = -1;
        out_border[idx] = 0;
        return;
    }

    i32 f0 = -1;
    bool b0 = false;
    inside_one_dir_exact(
        bmin, bmax, left_child, right_child,
        leaf_v0, leaf_e1, leaf_e2, leaf_face_ids, sorted_tri,
        verts_f64, faces, n_internal, mesh_ox, mesh_oy, mesh_oz,
        px_d, py_d, pz_d, d0x, d0y, d0z, touching, most_touching, f0, b0
    );
    if (b0 || f0 < 0) {
        out_face[idx] = f0;
        out_border[idx] = b0 ? 1 : 0;
        return;
    }

    i32 f1 = -1;
    bool b1 = false;
    inside_one_dir_exact(
        bmin, bmax, left_child, right_child,
        leaf_v0, leaf_e1, leaf_e2, leaf_face_ids, sorted_tri,
        verts_f64, faces, n_internal, mesh_ox, mesh_oy, mesh_oz,
        px_d, py_d, pz_d, d1x, d1y, d1z, touching, most_touching, f1, b1
    );
    out_face[idx] = (f1 < 0) ? -1 : f0;
    out_border[idx] = b1 ? 1 : 0;
}
"""

__all__ = ["LBVH_BUILD_CUDA", "RAYTRACE_CUDA"]
