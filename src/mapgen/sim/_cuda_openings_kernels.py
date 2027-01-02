"""Native CUDA C++ kernel sources (compiled via NVRTC) for the `with_openings` pipeline.

All kernels are self-contained with zero external header dependencies (compatible with CUDA 12,
CUDA 13, and future NVRTC versions) and compiled with ``--fmad=false`` so IEEE-754 ``double``
arithmetic matches CPU NumPy bit-for-bit.
"""

from __future__ import annotations

from typing import Final

# Shared device typedefs, interval helpers, and exact double-precision solid/triangle/sheet evaluators.
_COMMON_CUDA: Final = r"""
typedef signed char i8;
typedef unsigned char u8;
typedef int i32;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;

__device__ __forceinline__ double pos_inf_d() {
    return __longlong_as_double(0x7ff0000000000000LL);
}
__device__ __forceinline__ double neg_inf_d() {
    return __longlong_as_double(0xfff0000000000000LL);
}
__device__ __forceinline__ float pos_inf_f() {
    return __int_as_float(0x7f800000);
}
__device__ __forceinline__ float neg_inf_f() {
    return __int_as_float(0xff800000);
}

#define MAX_SPANS 64
#define MAX_RAY_HITS 256
#define MAX_WALLS 32
#define MAX_CELL_SOLIDS 512
#define MAX_CELL_GAPS 1024

struct SolidSetView {
    const double* lo_x;
    const double* hi_x;
    const double* lo_y;
    const double* hi_y;
    const double* eff_lo_z;
    const double* eff_hi_z;
    const u8* is_box;
    const i32* v_off;
    const i32* v_cnt;
    const i32* u_off;
    const i32* u_cnt;
    const i32* d_off;
    const i32* d_cnt;
    const double* v_nx;
    const double* v_ny;
    const double* v_d;
    const double* u_nx;
    const double* u_ny;
    const double* u_d;
    const double* u_nz;
    const double* d_nx;
    const double* d_ny;
    const double* d_d;
    const double* d_nz;
    const i32* bin_offsets;
    const i32* bin_ids;
    double grid_x0;
    double grid_y0;
    double inv_bin;
    i32 nbx;
    i32 nby;
    i32 count;
};

__device__ __forceinline__ bool eval_solid_at(
    const SolidSetView& ss, i32 s, double px, double py, double& out_bot, double& out_top
) {
    if (px < ss.lo_x[s] || px > ss.hi_x[s] || py < ss.lo_y[s] || py > ss.hi_y[s]) {
        return false;
    }
    double bot = ss.eff_lo_z[s];
    double top = ss.eff_hi_z[s];
    if (ss.is_box[s]) {
        out_bot = bot;
        out_top = top;
        return top > bot;
    }
    i32 vo = ss.v_off[s];
    i32 vc = ss.v_cnt[s];
    for (i32 p = 0; p < vc; ++p) {
        if (px * ss.v_nx[vo + p] + py * ss.v_ny[vo + p] > ss.v_d[vo + p]) {
            return false;
        }
    }
    i32 uo = ss.u_off[s];
    i32 uc = ss.u_cnt[s];
    for (i32 p = 0; p < uc; ++p) {
        double ct = (ss.u_d[uo + p] - (px * ss.u_nx[uo + p] + py * ss.u_ny[uo + p])) / ss.u_nz[uo + p];
        if (ct < top) top = ct;
    }
    i32 doff = ss.d_off[s];
    i32 dc = ss.d_cnt[s];
    for (i32 p = 0; p < dc; ++p) {
        double cb = (ss.d_d[doff + p] - (px * ss.d_nx[doff + p] + py * ss.d_ny[doff + p])) / ss.d_nz[doff + p];
        if (cb > bot) bot = cb;
    }
    if (top > bot) {
        out_bot = bot;
        out_top = top;
        return true;
    }
    return false;
}

__device__ __forceinline__ bool span_is_covered(
    const double* lo, const double* hi, i32 cnt, double a, double b
) {
    for (i32 i = 0; i < cnt; ++i) {
        if (lo[i] <= a && hi[i] >= b) return true;
        if (lo[i] > a) return false;
    }
    return false;
}

// Insert [a, b] into sorted disjoint spans (lo[], hi[], cnt), merging overlapping/touching intervals.
// Returns false on overflow.
__device__ __forceinline__ bool span_insert_cap(
    double* lo, double* hi, i32& cnt, double a, double b, i32 max_cap
) {
    if (!(b > a)) return true;
    // Find first index i where hi[i] >= a
    i32 i = 0;
    while (i < cnt && hi[i] < a) ++i;
    // Find merge range [i, j) where lo[j] <= b
    i32 j = i;
    double nlo = a;
    double nhi = b;
    while (j < cnt && lo[j] <= nhi) {
        if (lo[j] < nlo) nlo = lo[j];
        if (hi[j] > nhi) nhi = hi[j];
        ++j;
    }
    i32 removed = j - i;
    if (removed == 0) {
        if (cnt >= max_cap) return false;
        for (i32 k = cnt; k > i; --k) {
            lo[k] = lo[k - 1];
            hi[k] = hi[k - 1];
        }
        lo[i] = nlo;
        hi[i] = nhi;
        ++cnt;
    } else {
        lo[i] = nlo;
        hi[i] = nhi;
        if (removed > 1) {
            i32 shift = removed - 1;
            for (i32 k = j; k < cnt; ++k) {
                lo[k - shift] = lo[k];
                hi[k - shift] = hi[k];
            }
            cnt -= shift;
        }
    }
    return true;
}

__device__ __forceinline__ bool span_insert(
    double* lo, double* hi, i32& cnt, double a, double b
) {
    return span_insert_cap(lo, hi, cnt, a, b, MAX_SPANS);
}

// Intersect two sorted disjoint span lists and insert intersections into dst.
__device__ __forceinline__ bool span_intersect_into(
    const double* a_lo, const double* a_hi, i32 a_cnt,
    const double* b_lo, const double* b_hi, i32 b_cnt,
    double* dst_lo, double* dst_hi, i32& dst_cnt
) {
    i32 ia = 0, ib = 0;
    while (ia < a_cnt && ib < b_cnt) {
        double lo = a_lo[ia] > b_lo[ib] ? a_lo[ia] : b_lo[ib];
        double hi = a_hi[ia] < b_hi[ib] ? a_hi[ia] : b_hi[ib];
        if (hi > lo) {
            if (!span_insert(dst_lo, dst_hi, dst_cnt, lo, hi)) return false;
        }
        if (a_hi[ia] < b_hi[ib]) ++ia;
        else ++ib;
    }
    return true;
}

// Return true iff there is an interval > same_tol covered by `held`
// and not by sorted disjoint `real`.
__device__ __forceinline__ bool more_than_single(
    const double* h_lo, const double* h_hi, i32 h_cnt,
    const double* r_lo, const double* r_hi, i32 r_cnt,
    double same_tol
) {
    // Check each held interval against sorted disjoint real.
    for (i32 i = 0; i < h_cnt; ++i) {
        double cur = h_lo[i];
        double end = h_hi[i];
        if (!(end - cur > same_tol)) continue;
        for (i32 j = 0; j < r_cnt; ++j) {
            if (r_hi[j] <= cur) continue;
            if (r_lo[j] >= end) break;
            if (r_lo[j] - cur > same_tol) return true;
            if (r_hi[j] > cur) cur = r_hi[j];
            if (!(end - cur > same_tol)) break;
        }
        if (end - cur > same_tol) return true;
    }
    return false;
}

__device__ __forceinline__ void collect_solids_at(
    const SolidSetView& ss, double px, double py,
    double* out_lo, double* out_hi, i32& out_cnt, bool& overflow
) {
    if (ss.count == 0 || ss.nbx <= 0 || ss.nby <= 0) return;
    i32 bx = (i32)floor((px - ss.grid_x0) * ss.inv_bin);
    i32 by = (i32)floor((py - ss.grid_y0) * ss.inv_bin);
    if (bx < 0 || bx >= ss.nbx || by < 0 || by >= ss.nby) return;
    i32 b = bx * ss.nby + by;
    i32 s0 = ss.bin_offsets[b];
    i32 s1 = ss.bin_offsets[b + 1];
    for (i32 k = s0; k < s1; ++k) {
        double bot, top;
        if (eval_solid_at(ss, ss.bin_ids[k], px, py, bot, top)) {
            if (!span_insert(out_lo, out_hi, out_cnt, bot, top)) {
                overflow = true;
                return;
            }
        }
    }
}
"""

# ---------------------------------------------------------------------------
# Stage 2: Native CUDA C++ `openings_among` kernel (1 block of 64 threads / cell)
# ---------------------------------------------------------------------------
OPENINGS_AMONG_CUDA: Final = (
    _COMMON_CUDA
    + r"""
__device__ __forceinline__ bool eval_solid_at_diag(
    const SolidSetView& ss, i32 s, double x, double y, double sx, double sy, double& out_bot, double& out_top
) {
    double ex = x - sx;
    double ey = y - sy;
    if (ex < ss.lo_x[s] || ex > ss.hi_x[s] || ey < ss.lo_y[s] || ey > ss.hi_y[s]) {
        return false;
    }
    double bot = ss.eff_lo_z[s];
    double top = ss.eff_hi_z[s];
    if (ss.is_box[s]) {
        out_bot = bot;
        out_top = top;
        return top > bot;
    }
    i32 vo = ss.v_off[s];
    i32 vc = ss.v_cnt[s];
    for (i32 p = 0; p < vc; ++p) {
        double v_d_s = ss.v_d[vo + p] + (ss.v_nx[vo + p] * sx + ss.v_ny[vo + p] * sy);
        if (x * ss.v_nx[vo + p] + y * ss.v_ny[vo + p] > v_d_s) {
            return false;
        }
    }
    i32 uo = ss.u_off[s];
    i32 uc = ss.u_cnt[s];
    for (i32 p = 0; p < uc; ++p) {
        double u_d_s = ss.u_d[uo + p] + (ss.u_nx[uo + p] * sx + ss.u_ny[uo + p] * sy);
        double ct = (u_d_s - (x * ss.u_nx[uo + p] + y * ss.u_ny[uo + p])) / ss.u_nz[uo + p];
        if (ct < top) top = ct;
    }
    i32 doff = ss.d_off[s];
    i32 dc = ss.d_cnt[s];
    for (i32 p = 0; p < dc; ++p) {
        double d_d_s = ss.d_d[doff + p] + (ss.d_nx[doff + p] * sx + ss.d_ny[doff + p] * sy);
        double cb = (d_d_s - (x * ss.d_nx[doff + p] + y * ss.d_ny[doff + p])) / ss.d_nz[doff + p];
        if (cb > bot) bot = cb;
    }
    if (top > bot) {
        out_bot = bot;
        out_top = top;
        return true;
    }
    return false;
}

__device__ __forceinline__ void eval_cell_solids_at(
    const SolidSetView& ss,
    const i32* sids, i32 n_sids,
    double px, double py,
    const double* cover_lo, const double* cover_hi, i32 cover_cnt,
    double* out_lo, double* out_hi, i32& out_cnt, bool& overflow
) {
    for (i32 i = 0; i < n_sids; ++i) {
        double bot, top;
        if (eval_solid_at(ss, sids[i], px, py, bot, top)) {
            if (cover_cnt > 0 && span_is_covered(cover_lo, cover_hi, cover_cnt, bot, top)) {
                continue;
            }
            if (!span_insert(out_lo, out_hi, out_cnt, bot, top)) {
                overflow = true;
                return;
            }
        }
    }
}

__device__ __forceinline__ void eval_cell_solids_at_diag(
    const SolidSetView& ss,
    const i32* sids, i32 n_sids,
    double x, double y, double sx, double sy,
    const double* cover_lo, const double* cover_hi, i32 cover_cnt,
    double* out_lo, double* out_hi, i32& out_cnt, bool& overflow
) {
    for (i32 i = 0; i < n_sids; ++i) {
        double bot, top;
        if (eval_solid_at_diag(ss, sids[i], x, y, sx, sy, bot, top)) {
            if (cover_cnt > 0 && span_is_covered(cover_lo, cover_hi, cover_cnt, bot, top)) {
                continue;
            }
            if (!span_insert(out_lo, out_hi, out_cnt, bot, top)) {
                overflow = true;
                return;
            }
        }
    }
}

__device__ __forceinline__ bool emit_gaps_for_filled(
    const double* f_lo, const double* f_hi, i32 f_cnt,
    float* g_lo, float* g_hi, i32& g_cnt, i32 max_g
) {
    const double STEP_INV = 32.0;
    const double STEP = 1.0 / 32.0;
    const double MIN_GAP = 1.0;
    g_cnt = 0;
    i32 n_raw = f_cnt + 1;
    for (i32 i = 0; i < n_raw; ++i) {
        double gl = (i == 0) ? neg_inf_d() : f_hi[i - 1];
        double gh = (i == f_cnt) ? pos_inf_d() : f_lo[i];
        double ql = (gl == neg_inf_d()) ? neg_inf_d() : (ceil(gl * STEP_INV) * STEP);
        double qh = (gh == pos_inf_d()) ? pos_inf_d() : (floor(gh * STEP_INV) * STEP);
        if (qh - ql >= MIN_GAP) {
            if (g_cnt >= max_g) return false;
            g_lo[g_cnt] = (float)ql;
            g_hi[g_cnt] = (float)qh;
            ++g_cnt;
        }
    }
    return true;
}

__device__ __forceinline__ bool gap_less(float alo, float ahi, float blo, float bhi) {
    if (alo < blo) return true;
    if (alo > blo) return false;
    return ahi < bhi;
}

__device__ void dedup_and_write_cell(
    i32 cell_idx,
    i32 tid,
    const float* my_lo, const float* my_hi, i32 my_cnt,
    bool my_overflow,
    i32* sh_cnt,
    float* sh_lo,
    float* sh_hi,
    u64* sh_mask,
    i32* sh_meta,
    i32* out_cell,
    float* out_lo,
    float* out_hi,
    u64* out_mask,
    i32* out_count,
    i32 out_cap,
    u8* overflow_flag
) {
    sh_cnt[tid] = my_overflow ? -1 : my_cnt;
    __syncthreads();
    if (tid == 0) {
        i32 tot = 0;
        bool ov = false;
        for (i32 t = 0; t < 64; ++t) {
            if (sh_cnt[t] < 0) {
                ov = true;
                break;
            }
            i32 c = sh_cnt[t];
            sh_cnt[t] = tot;
            tot += c;
        }
        if (ov || tot > MAX_CELL_GAPS) {
            overflow_flag[cell_idx] = 1;
            sh_meta[0] = -1;
        } else {
            sh_meta[0] = tot;
        }
    }
    __syncthreads();
    i32 tot = sh_meta[0];
    if (tot <= 0) return;

    i32 off = sh_cnt[tid];
    u64 bit = 1ULL << tid;
    for (i32 k = 0; k < my_cnt; ++k) {
        sh_lo[off + k] = my_lo[k];
        sh_hi[off + k] = my_hi[k];
        sh_mask[off + k] = bit;
    }
    __syncthreads();

    if (tid == 0) {
        // Shell sort on (sh_lo, sh_hi) in shared memory (typically 64..160 items).
        for (i32 gap = tot >> 1; gap > 0; gap >>= 1) {
            for (i32 i = gap; i < tot; ++i) {
                float vlo = sh_lo[i];
                float vhi = sh_hi[i];
                u64 vmk = sh_mask[i];
                i32 j = i;
                while (j >= gap && gap_less(vlo, vhi, sh_lo[j - gap], sh_hi[j - gap])) {
                    sh_lo[j] = sh_lo[j - gap];
                    sh_hi[j] = sh_hi[j - gap];
                    sh_mask[j] = sh_mask[j - gap];
                    j -= gap;
                }
                sh_lo[j] = vlo;
                sh_hi[j] = vhi;
                sh_mask[j] = vmk;
            }
        }
        // Compact identical (lo, hi) pairs by ORing masks.
        i32 u = 0;
        for (i32 i = 1; i < tot; ++i) {
            if (sh_lo[i] == sh_lo[u] && sh_hi[i] == sh_hi[u]) {
                sh_mask[u] |= sh_mask[i];
            } else {
                ++u;
                sh_lo[u] = sh_lo[i];
                sh_hi[u] = sh_hi[i];
                sh_mask[u] = sh_mask[i];
            }
        }
        i32 n_unique = u + 1;
        i32 base = atomicAdd(out_count, n_unique);
        sh_meta[1] = n_unique;
        sh_meta[2] = base;
    }
    __syncthreads();

    i32 n_unique = sh_meta[1];
    i32 base = sh_meta[2];
    for (i32 k = tid; k < n_unique; k += 64) {
        if (base + k < out_cap) {
            out_cell[base + k] = cell_idx;
            out_lo[base + k] = sh_lo[k];
            out_hi[base + k] = sh_hi[k];
            out_mask[base + k] = sh_mask[k];
        }
    }
}

extern "C" __global__ void openings_among_kernel(
    const i64* cells_xy, i32 n_cells,
    // View solids
    const double* v_lo_x, const double* v_hi_x, const double* v_lo_y, const double* v_hi_y,
    const double* v_eff_lo_z, const double* v_eff_hi_z, const u8* v_is_box,
    const i32* v_voff, const i32* v_vcnt, const i32* v_uoff, const i32* v_ucnt, const i32* v_doff, const i32* v_dcnt,
    const double* v_vnx, const double* v_vny, const double* v_vd,
    const double* v_unx, const double* v_uny, const double* v_ud, const double* v_unz,
    const double* v_dnx, const double* v_dny, const double* v_dd, const double* v_dnz,
    const i32* v_bin_off, const i32* v_bin_ids,
    double v_gx0, double v_gy0, double v_inv_bin, i32 v_nbx, i32 v_nby, i32 v_count,
    // Clip solids
    const double* c_lo_x, const double* c_hi_x, const double* c_lo_y, const double* c_hi_y,
    const double* c_eff_lo_z, const double* c_eff_hi_z, const u8* c_is_box,
    const i32* c_voff, const i32* c_vcnt, const i32* c_uoff, const i32* c_ucnt, const i32* c_doff, const i32* c_dcnt,
    const double* c_vnx, const double* c_vny, const double* c_vd,
    const double* c_unx, const double* c_uny, const double* c_ud, const double* c_unz,
    const double* c_dnx, const double* c_dny, const double* c_dd, const double* c_dnz,
    const i32* c_bin_off, const i32* c_bin_ids,
    double c_gx0, double c_gy0, double c_inv_bin, i32 c_nbx, i32 c_nby, i32 c_count,
    // Outputs (view and mover separately)
    i32* out_v_cell, float* out_v_lo, float* out_v_hi, u64* out_v_mask, i32* out_v_count, i32 out_v_cap,
    i32* out_m_cell, float* out_m_lo, float* out_m_hi, u64* out_m_mask, i32* out_m_count, i32 out_m_cap,
    u8* overflow_flag
) {
    i32 c = blockIdx.x;
    if (c >= n_cells) return;
    i32 tid = threadIdx.x;
    i32 a = tid >> 3;
    i32 b = tid & 7;

    i64 cx = cells_xy[2 * c];
    i64 cy = cells_xy[2 * c + 1];
    double cell_x0 = (double)cx * 8.0;
    double cell_y0 = (double)cy * 8.0;
    double x = cell_x0 + (double)a + 0.5;
    double y = cell_y0 + (double)b + 0.5;

    SolidSetView vss = {
        v_lo_x, v_hi_x, v_lo_y, v_hi_y, v_eff_lo_z, v_eff_hi_z, v_is_box,
        v_voff, v_vcnt, v_uoff, v_ucnt, v_doff, v_dcnt,
        v_vnx, v_vny, v_vd, v_unx, v_uny, v_ud, v_unz, v_dnx, v_dny, v_dd, v_dnz,
        v_bin_off, v_bin_ids, v_gx0, v_gy0, v_inv_bin, v_nbx, v_nby, v_count
    };
    SolidSetView css = {
        c_lo_x, c_hi_x, c_lo_y, c_hi_y, c_eff_lo_z, c_eff_hi_z, c_is_box,
        c_voff, c_vcnt, c_uoff, c_ucnt, c_doff, c_dcnt,
        c_vnx, c_vny, c_vd, c_unx, c_uny, c_ud, c_unz, c_dnx, c_dny, c_dd, c_dnz,
        c_bin_off, c_bin_ids, c_gx0, c_gy0, c_inv_bin, c_nbx, c_nby, c_count
    };

    __shared__ i32 sh_v_sids[MAX_CELL_SOLIDS];
    __shared__ i32 sh_c_sids[MAX_CELL_SOLIDS];
    __shared__ i32 sh_scnt[2];
    __shared__ i32 sh_cnt[64];
    __shared__ float sh_lo[MAX_CELL_GAPS];
    __shared__ float sh_hi[MAX_CELL_GAPS];
    __shared__ u64 sh_mask[MAX_CELL_GAPS];
    __shared__ i32 sh_meta[4];

    if (tid == 0) {
        sh_scnt[0] = 0;
        sh_scnt[1] = 0;
    }
    __syncthreads();

    // Cell expanded AABB for crack radius 1.0: [cell_x0 - 0.5, cell_x0 + 8.5]
    double qx0 = cell_x0 - 0.5;
    double qx1 = cell_x0 + 8.5;
    double qy0 = cell_y0 - 0.5;
    double qy1 = cell_y0 + 8.5;

    // Cooperatively filter view bin solids into shared memory.
    i32 v_b0 = 0, v_b1 = 0;
    if (vss.count > 0 && vss.nbx > 0 && vss.nby > 0) {
        i32 bx = (i32)floor((cell_x0 + 4.0 - vss.grid_x0) * vss.inv_bin);
        i32 by = (i32)floor((cell_y0 + 4.0 - vss.grid_y0) * vss.inv_bin);
        if (bx >= 0 && bx < vss.nbx && by >= 0 && by < vss.nby) {
            i32 bi = bx * vss.nby + by;
            v_b0 = vss.bin_offsets[bi];
            v_b1 = vss.bin_offsets[bi + 1];
        }
    }
    for (i32 k = v_b0 + tid; k < v_b1; k += 64) {
        i32 s = vss.bin_ids[k];
        if (vss.hi_x[s] >= qx0 && vss.lo_x[s] <= qx1 && vss.hi_y[s] >= qy0 && vss.lo_y[s] <= qy1) {
            i32 pos = atomicAdd(&sh_scnt[0], 1);
            if (pos < MAX_CELL_SOLIDS) sh_v_sids[pos] = s;
        }
    }

    i32 c_b0 = 0, c_b1 = 0;
    if (css.count > 0 && css.nbx > 0 && css.nby > 0) {
        i32 bx = (i32)floor((cell_x0 + 4.0 - css.grid_x0) * css.inv_bin);
        i32 by = (i32)floor((cell_y0 + 4.0 - css.grid_y0) * css.inv_bin);
        if (bx >= 0 && bx < css.nbx && by >= 0 && by < css.nby) {
            i32 bi = bx * css.nby + by;
            c_b0 = css.bin_offsets[bi];
            c_b1 = css.bin_offsets[bi + 1];
        }
    }
    for (i32 k = c_b0 + tid; k < c_b1; k += 64) {
        i32 s = css.bin_ids[k];
        if (css.hi_x[s] >= qx0 && css.lo_x[s] <= qx1 && css.hi_y[s] >= qy0 && css.lo_y[s] <= qy1) {
            i32 pos = atomicAdd(&sh_scnt[1], 1);
            if (pos < MAX_CELL_SOLIDS) sh_c_sids[pos] = s;
        }
    }
    __syncthreads();

    const i32* v_list = (sh_scnt[0] <= MAX_CELL_SOLIDS) ? sh_v_sids : (vss.bin_ids + v_b0);
    i32 v_n = (sh_scnt[0] <= MAX_CELL_SOLIDS) ? sh_scnt[0] : (v_b1 - v_b0);
    const i32* c_list = (sh_scnt[1] <= MAX_CELL_SOLIDS) ? sh_c_sids : (css.bin_ids + c_b0);
    i32 c_n = (sh_scnt[1] <= MAX_CELL_SOLIDS) ? sh_scnt[1] : (c_b1 - c_b0);

    const double DIAG = 0.70710678118654752440;  // sqrt(0.5)
    const double ways_x[4] = {1.0, 0.0, DIAG, DIAG};
    const double ways_y[4] = {0.0, 1.0, DIAG, -DIAG};

    double vf_lo[MAX_SPANS], vf_hi[MAX_SPANS];
    i32 vf_cnt = 0;
    bool ov = false;

    // 1. View unshifted + 4 crack axes
    eval_cell_solids_at(vss, v_list, v_n, x, y, 0, 0, 0, vf_lo, vf_hi, vf_cnt, ov);
    for (i32 w = 0; w < 4 && !ov; ++w) {
        double ah_lo[MAX_SPANS], ah_hi[MAX_SPANS];
        i32 ah_cnt = 0;
        if (w < 2) {
            eval_cell_solids_at(
                vss, v_list, v_n, x - ways_x[w], y - ways_y[w], vf_lo, vf_hi, vf_cnt, ah_lo, ah_hi, ah_cnt, ov
            );
        } else {
            eval_cell_solids_at_diag(
                vss, v_list, v_n, x, y, ways_x[w], ways_y[w], vf_lo, vf_hi, vf_cnt, ah_lo, ah_hi, ah_cnt, ov
            );
        }
        if (ah_cnt > 0 && !ov) {
            double bh_lo[MAX_SPANS], bh_hi[MAX_SPANS];
            i32 bh_cnt = 0;
            if (w < 2) {
                eval_cell_solids_at(
                    vss, v_list, v_n, x + ways_x[w], y + ways_y[w], vf_lo, vf_hi, vf_cnt, bh_lo, bh_hi, bh_cnt, ov
                );
            } else {
                eval_cell_solids_at_diag(
                    vss, v_list, v_n, x, y, -ways_x[w], -ways_y[w], vf_lo, vf_hi, vf_cnt, bh_lo, bh_hi, bh_cnt, ov
                );
            }
            if (bh_cnt > 0 && !ov) {
                if (!span_intersect_into(ah_lo, ah_hi, ah_cnt, bh_lo, bh_hi, bh_cnt, vf_lo, vf_hi, vf_cnt)) {
                    ov = true;
                }
            }
        }
    }

    float g_lo[MAX_SPANS + 1], g_hi[MAX_SPANS + 1];
    i32 g_cnt = 0;
    if (!ov) {
        if (!emit_gaps_for_filled(vf_lo, vf_hi, vf_cnt, g_lo, g_hi, g_cnt, MAX_SPANS + 1)) {
            ov = true;
        }
    }

    dedup_and_write_cell(
        c, tid, g_lo, g_hi, g_cnt, ov,
        sh_cnt, sh_lo, sh_hi, sh_mask, sh_meta,
        out_v_cell, out_v_lo, out_v_hi, out_v_mask, out_v_count, out_v_cap,
        overflow_flag
    );

    // 2. Mover (clip = True): if no nearby clip solids, duplicate the view rows directly!
    if (c_n == 0) {
        if (sh_meta[0] > 0) {
            i32 n_unique = sh_meta[1];
            if (tid == 0) {
                sh_meta[3] = atomicAdd(out_m_count, n_unique);
            }
            __syncthreads();
            i32 base_m = sh_meta[3];
            for (i32 k = tid; k < n_unique; k += 64) {
                if (base_m + k < out_m_cap) {
                    out_m_cell[base_m + k] = c;
                    out_m_lo[base_m + k] = sh_lo[k];
                    out_m_hi[base_m + k] = sh_hi[k];
                    out_m_mask[base_m + k] = sh_mask[k];
                }
            }
        }
        return;
    }

    // Nearby clip solids present: start from vf_lo/vf_hi, add clip unshifted + 4 crack axes over (view | clip).
    if (!ov) {
        eval_cell_solids_at(css, c_list, c_n, x, y, 0, 0, 0, vf_lo, vf_hi, vf_cnt, ov);
        for (i32 w = 0; w < 4 && !ov; ++w) {
            double ah_lo[MAX_SPANS], ah_hi[MAX_SPANS];
            i32 ah_cnt = 0;
            if (w < 2) {
                eval_cell_solids_at(
                    vss, v_list, v_n, x - ways_x[w], y - ways_y[w], vf_lo, vf_hi, vf_cnt, ah_lo, ah_hi, ah_cnt, ov
                );
                if (!ov) {
                    eval_cell_solids_at(
                        css, c_list, c_n, x - ways_x[w], y - ways_y[w], vf_lo, vf_hi, vf_cnt, ah_lo, ah_hi, ah_cnt, ov
                    );
                }
            } else {
                eval_cell_solids_at_diag(
                    vss, v_list, v_n, x, y, ways_x[w], ways_y[w], vf_lo, vf_hi, vf_cnt, ah_lo, ah_hi, ah_cnt, ov
                );
                if (!ov) {
                    eval_cell_solids_at_diag(
                        css, c_list, c_n, x, y, ways_x[w], ways_y[w], vf_lo, vf_hi, vf_cnt, ah_lo, ah_hi, ah_cnt, ov
                    );
                }
            }
            if (ah_cnt > 0 && !ov) {
                double bh_lo[MAX_SPANS], bh_hi[MAX_SPANS];
                i32 bh_cnt = 0;
                if (w < 2) {
                    eval_cell_solids_at(
                        vss, v_list, v_n, x + ways_x[w], y + ways_y[w], vf_lo, vf_hi, vf_cnt, bh_lo, bh_hi, bh_cnt, ov
                    );
                    if (!ov) {
                        eval_cell_solids_at(
                            css, c_list, c_n, x + ways_x[w], y + ways_y[w],
                            vf_lo, vf_hi, vf_cnt, bh_lo, bh_hi, bh_cnt, ov
                        );
                    }
                } else {
                    eval_cell_solids_at_diag(
                        vss, v_list, v_n, x, y, -ways_x[w], -ways_y[w],
                        vf_lo, vf_hi, vf_cnt, bh_lo, bh_hi, bh_cnt, ov
                    );
                    if (!ov) {
                        eval_cell_solids_at_diag(
                            css, c_list, c_n, x, y, -ways_x[w], -ways_y[w],
                            vf_lo, vf_hi, vf_cnt, bh_lo, bh_hi, bh_cnt, ov
                        );
                    }
                }
                if (bh_cnt > 0 && !ov) {
                    if (!span_intersect_into(ah_lo, ah_hi, ah_cnt, bh_lo, bh_hi, bh_cnt, vf_lo, vf_hi, vf_cnt)) {
                        ov = true;
                    }
                }
            }
        }
        if (!ov) {
            if (!emit_gaps_for_filled(vf_lo, vf_hi, vf_cnt, g_lo, g_hi, g_cnt, MAX_SPANS + 1)) {
                ov = true;
            }
        }
    }

    dedup_and_write_cell(
        c, tid, g_lo, g_hi, g_cnt, ov,
        sh_cnt, sh_lo, sh_hi, sh_mask, sh_meta,
        out_m_cell, out_m_lo, out_m_hi, out_m_mask, out_m_count, out_m_cap,
        overflow_flag
    );
}
"""
)

# ---------------------------------------------------------------------------
# Inside-solid BVH kernel (independent per-thread stackless BVH traversal)
# ---------------------------------------------------------------------------
INSIDE_SOLID_BVH_CUDA: Final = r"""
typedef unsigned char u8;
typedef int i32;

__device__ __forceinline__ bool slab_hit(
    const float* bmin, const float* bmax, i32 node,
    float ox, float oy, float oz,
    float ix, float iy, float iz,
    float max_t
) {
    float x0 = (bmin[3 * node + 0] - ox) * ix;
    float x1 = (bmax[3 * node + 0] - ox) * ix;
    float y0 = (bmin[3 * node + 1] - oy) * iy;
    float y1 = (bmax[3 * node + 1] - oy) * iy;
    float z0 = (bmin[3 * node + 2] - oz) * iz;
    float z1 = (bmax[3 * node + 2] - oz) * iz;
    float tmin = fmaxf(fmaxf(fminf(x0, x1), fminf(y0, y1)), fmaxf(fminf(z0, z1), 0.0f));
    float tmax = fminf(fminf(fmaxf(x0, x1), fmaxf(y0, y1)), fminf(fmaxf(z0, z1), max_t));
    return tmax >= tmin;
}

__device__ void inside_one_dir(
    const float* bmin, const float* bmax, const i32* miss_next, const i32* leaf_idx,
    const float* leaf_v0, const float* leaf_e1, const float* leaf_e2, const i32* leaf_faces,
    i32 num_nodes,
    float px0, float py0, float pz0,
    float dx, float dy, float dz,
    float ix, float iy, float iz,
    float touching, i32 most_touching,
    i32& out_face, bool& out_border
) {
    const float BIG_T = 1e30f;
    const float BIG_T_HIT = 1e29f;
    const float BARY_EPS = 1e-5f;
    const float DET_EPS = 1e-8f;
    const float BARY_B = 2e-4f;
    const float T_B = 1e-3f;
    const float DET_B = 1e-7f;
    const float TOUCH_B = 1e-3f;
    const float FACE_TIE_B = 1e-4f;
    const float two_touch = 2.0f * touching;

    float cx = px0, cy = py0, cz = pz0;
    i32 saved_face = -1;
    bool border = false;

    for (i32 t_step = 0; t_step < most_touching; ++t_step) {
        float out_t = BIG_T;
        i32 out_f = -1;
        float into_t = BIG_T;
        float border_t = BIG_T;

        i32 node = 0;
        i32 guard = 0;
        while (node >= 0 && guard < num_nodes) {
            ++guard;
            float cull_t = fminf(fmaxf(out_t, into_t), fminf(out_t, into_t) + two_touch) + TOUCH_B;
            bool hit = slab_hit(bmin, bmax, node, cx, cy, cz, ix, iy, iz, cull_t);
            i32 lidx = leaf_idx[node];
            if (hit && lidx >= 0) {
                // LEAF_SIZE == 4
                i32 base_t = lidx * 4;
                for (i32 k = 0; k < 4; ++k) {
                    i32 tidx = base_t + k;
                    i32 f_id = leaf_faces[tidx];
                    float v0x = leaf_v0[3 * tidx + 0], v0y = leaf_v0[3 * tidx + 1], v0z = leaf_v0[3 * tidx + 2];
                    float e1x = leaf_e1[3 * tidx + 0], e1y = leaf_e1[3 * tidx + 1], e1z = leaf_e1[3 * tidx + 2];
                    float e2x = leaf_e2[3 * tidx + 0], e2y = leaf_e2[3 * tidx + 1], e2z = leaf_e2[3 * tidx + 2];

                    float px = dy * e2z - dz * e2y;
                    float py = dz * e2x - dx * e2z;
                    float pz = dx * e2y - dy * e2x;
                    float det = e1x * px + e1y * py + e1z * pz;
                    bool valid_det = fabsf(det) > DET_EPS;
                    float inv_det = valid_det ? (1.0f / det) : 0.0f;

                    float tx = cx - v0x, ty = cy - v0y, tz = cz - v0z;
                    float u = (tx * px + ty * py + tz * pz) * inv_det;
                    float qx = ty * e1z - tz * e1y;
                    float qy = tz * e1x - tx * e1z;
                    float qz = tx * e1y - ty * e1x;
                    float v = (dx * qx + dy * qy + dz * qz) * inv_det;
                    float t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
                    float uv = u + v;

                    bool is_out = det < -DET_EPS;
                    bool is_into = det > DET_EPS;
                    bool base_hit = valid_det && (u >= -BARY_EPS) && (v >= -BARY_EPS) &&
                                    (uv <= 1.0f + BARY_EPS) && (t >= 0.0f);

                    if (f_id >= 0) {
                        bool near_det = fabsf(det) <= DET_B;
                        bool wide_bary = (u >= -BARY_B) && (v >= -BARY_B) && (uv <= 1.0f + BARY_B);
                        bool near_edge = (u <= BARY_B) || (v <= BARY_B) || (uv >= 1.0f - BARY_B);
                        bool near_t0 = (t >= -T_B) && (t <= T_B);
                        bool tri_border = near_det || (valid_det && wide_bary && (t >= -T_B) && (near_edge || near_t0));
                        bool out_tie = base_hit && is_out && (f_id != out_f) && (fabsf(t - out_t) <= FACE_TIE_B);
                        if (tri_border || out_tie) {
                            float cand_bt = near_det ? 0.0f : fmaxf(t, 0.0f);
                            if (cand_bt < border_t) border_t = cand_bt;
                        }
                    }

                    if (base_hit && is_out && t < out_t) {
                        out_t = t;
                        out_f = f_id;
                    }
                    if (base_hit && is_into && t < into_t) {
                        into_t = t;
                    }
                }
            }
            node = (hit && lidx < 0) ? (node + 1) : miss_next[node];
        }

        bool out_hit = out_t < BIG_T_HIT;
        float final_cull_t = fminf(fmaxf(out_t, into_t), fminf(out_t, into_t) + two_touch);
        bool hit_border = (border_t < BIG_T_HIT) && (border_t <= final_cull_t + TOUCH_B);
        bool touch_border = out_hit && (fabsf(fabsf(out_t - into_t) - touching) <= TOUCH_B);
        if (hit_border || touch_border) {
            out_face = saved_face;
            out_border = true;
            return;
        }
        bool touches = out_hit && (out_t <= into_t + touching) && (into_t <= out_t + touching);
        bool inside = out_hit && (out_t < into_t - touching);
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
        float step_dist = out_t + two_touch;
        cx += step_dist * dx;
        cy += step_dist * dy;
        cz += step_dist * dz;
    }
    // Exhausted most_touching steps -> flag borderline for CPU exact check.
    out_face = -1;
    out_border = true;
}

extern "C" __global__ void inside_solid_grids_kernel(
    const float* bmin, const float* bmax, const i32* miss_next, const i32* leaf_idx,
    const float* leaf_v0, const float* leaf_e1, const float* leaf_e2, const i32* leaf_faces,
    i32 num_nodes,
    // Grid wave metadata
    const i32* grid_starts, const i32* grid_ny,
    const float* grid_ox, const float* grid_oy, const float* grid_oz, const float* grid_cell,
    i32 n_grids, i32 total_pts,
    // 2 normalized directions + safe inv dirs
    float d0x, float d0y, float d0z, float i0x, float i0y, float i0z,
    float d1x, float d1y, float d1z, float i1x, float i1y, float i1z,
    float touching, i32 most_touching,
    i32* out_face, u8* out_border
) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pts) return;

    // Binary search grid_starts for owning grid g.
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
    float cell = grid_cell[g];
    float px = grid_ox[g] + (float)ix * cell;
    float py = grid_oy[g] + (float)iy * cell;
    float pz = grid_oz[g];

    // Quick root AABB reject
    if (px < bmin[0] - touching || px > bmax[0] + touching ||
        py < bmin[1] - touching || py > bmax[1] + touching ||
        pz < bmin[2] - touching || pz > bmax[2] + touching) {
        out_face[idx] = -1;
        out_border[idx] = 0;
        return;
    }

    i32 f0 = -1;
    bool b0 = false;
    inside_one_dir(
        bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces, num_nodes,
        px, py, pz, d0x, d0y, d0z, i0x, i0y, i0z, touching, most_touching, f0, b0
    );
    if (b0 || f0 < 0) {
        out_face[idx] = f0;
        out_border[idx] = b0 ? 1 : 0;
        return;
    }
    i32 f1 = -1;
    bool b1 = false;
    inside_one_dir(
        bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces, num_nodes,
        px, py, pz, d1x, d1y, d1z, i1x, i1y, i1z, touching, most_touching, f1, b1
    );
    out_face[idx] = (f1 < 0) ? -1 : f0;
    out_border[idx] = b1 ? 1 : 0;
}
"""

# ---------------------------------------------------------------------------
# Stage 1 & Stage 3: Fused per-column opening_cells & unended_columns kernels
# ---------------------------------------------------------------------------
OPENING_FIELDS_CUDA: Final = (
    _COMMON_CUDA
    + r"""
struct TriGridView {
    const double* ax; const double* ay; const double* az;
    const double* bx; const double* by; const double* bz;
    const double* cx; const double* cy; const double* cz;
    const double* lo_x; const double* hi_x; const double* lo_y; const double* hi_y;
    const double* lo_z; const double* hi_z;
    const double* tm8_x; const double* tm8_y;  // <0 if not thin for cell=8
    const double* tm4_x; const double* tm4_y;  // <0 if not thin for cell=4
    const i8* crossing;
    const u8* in_whole;
    const u8* in_sight;
    const i32* whole_rank;
    const i32* sight_rank;
    const i32* bin_offsets;
    const i32* bin_ids;
    double grid_x0;
    double grid_y0;
    double inv_bin;
    i32 nbx;
    i32 nby;
    i32 n_tris;
};

struct SheetGridView {
    const double* ax; const double* ay; const double* az;
    const double* bx; const double* by; const double* bz;
    const double* cx; const double* cy; const double* cz;
    const double* lo_x; const double* hi_x; const double* lo_y; const double* hi_y;
    // bit 0: whole_upright_8, bit 1: sight_upright_8, bit 2: sight_upright_4,
    // bit 3: in_whole, bit 4: in_sight
    const u8* flags;
    const i32* bin_offsets;
    const i32* bin_ids;
    double grid_x0;
    double grid_y0;
    double inv_bin;
    i32 nbx;
    i32 nby;
    i32 n_sheets;
};

struct RayHit {
    double z;
    i64 q_tie;   // -llrint(rint(z * 1000.0)) for exact _hit_order descending tie key
    i32 step;
    i32 order_id;
    u8 inner;
};

__device__ __forceinline__ bool ray_hit_less(const RayHit& a, const RayHit& b) {
    if (a.q_tie != b.q_tie) return a.q_tie < b.q_tie;
    if (a.step != b.step) return a.step < b.step;
    return a.order_id < b.order_id;
}

__device__ __forceinline__ void sort_ray_hits(RayHit* hits, i32 n) {
    for (i32 i = 1; i < n; ++i) {
        RayHit v = hits[i];
        i32 j = i - 1;
        while (j >= 0 && ray_hit_less(v, hits[j])) {
            hits[j + 1] = hits[j];
            --j;
        }
        hits[j + 1] = v;
    }
}

__device__ __forceinline__ void heights_in_cell_one(
    double ax, double ay, double az,
    double bx, double by, double bz,
    double cx, double cy, double cz,
    double mx, double my, double half,
    double& out_lo, double& out_hi
) {
    double lo = pos_inf_d();
    double hi = neg_inf_d();
    double reach = half + 1e-6;

    double vx[3] = {ax, bx, cx};
    double vy[3] = {ay, by, cy};
    double vz[3] = {az, bz, cz};

    for (i32 k = 0; k < 3; ++k) {
        i32 kn = (k == 2) ? 0 : (k + 1);
        double px = vx[k], py = vy[k], pz = vz[k];
        if (fabs(px - mx) <= reach && fabs(py - my) <= reach) {
            if (pz < lo) lo = pz;
            if (pz > hi) hi = pz;
        }
        double rx = vx[kn] - px;
        double ry = vy[kn] - py;
        double rz = vz[kn] - pz;
        if (fabs(rx) > 1e-9) {
            for (i32 s = -1; s <= 1; s += 2) {
                double sh = (mx + (double)s * half - px) / rx;
                if (sh >= 0.0 && sh <= 1.0) {
                    double qx = px + rx * sh;
                    double qy = py + ry * sh;
                    double qz = pz + rz * sh;
                    if (fabs(qx - mx) <= reach && fabs(qy - my) <= reach) {
                        if (qz < lo) lo = qz;
                        if (qz > hi) hi = qz;
                    }
                }
            }
        }
        if (fabs(ry) > 1e-9) {
            for (i32 s = -1; s <= 1; s += 2) {
                double sh = (my + (double)s * half - py) / ry;
                if (sh >= 0.0 && sh <= 1.0) {
                    double qx = px + rx * sh;
                    double qy = py + ry * sh;
                    double qz = pz + rz * sh;
                    if (fabs(qx - mx) <= reach && fabs(qy - my) <= reach) {
                        if (qz < lo) lo = qz;
                        if (qz > hi) hi = qz;
                    }
                }
            }
        }
    }
    double ux = bx - ax, uy = by - ay, uz = bz - az;
    double vtx = cx - ax, vty = cy - ay, vtz = cz - az;
    double area = ux * vty - uy * vtx;
    if (fabs(area) > 1e-9) {
        for (i32 sx = -1; sx <= 1; sx += 2) {
            for (i32 sy = -1; sy <= 1; sy += 2) {
                double qx = mx + (double)sx * half;
                double qy = my + (double)sy * half;
                double wx = qx - ax, wy = qy - ay;
                double s = (wx * vty - wy * vtx) / area;
                double t = (ux * wy - uy * wx) / area;
                if (s >= 0.0 && t >= 0.0 && s + t <= 1.0) {
                    double qz = az + s * uz + t * vtz;
                    if (qz < lo) lo = qz;
                    if (qz > hi) hi = qz;
                }
            }
        }
    }
    out_lo = lo;
    out_hi = hi;
}

// Collect joined upright walls (merging intervals within _SAME = 1.0 on the fly) at (px, py) for half = cell/2,
// clipping candidate sheet triangles to the shifted box expanded by half (matching CPU `sheet_columns`).
__device__ void collect_upright_walls(
    const SheetGridView& sg, double px, double py, double half, u8 flag_bit,
    double clip_x0, double clip_y0, double clip_x1, double clip_y1,
    double* w_lo, double* w_hi, i32& w_cnt, bool& overflow
) {
    w_cnt = 0;
    if (sg.n_sheets == 0 || sg.nbx <= 0 || sg.nby <= 0) return;
    i32 bx = (i32)floor((px - sg.grid_x0) * sg.inv_bin);
    i32 by = (i32)floor((py - sg.grid_y0) * sg.inv_bin);
    if (bx < 0 || bx >= sg.nbx || by < 0 || by >= sg.nby) return;
    i32 b = bx * sg.nby + by;
    i32 s0 = sg.bin_offsets[b];
    i32 s1 = sg.bin_offsets[b + 1];
    for (i32 k = s0; k < s1; ++k) {
        i32 s = sg.bin_ids[k];
        if ((sg.flags[s] & flag_bit) == 0) continue;
        if (sg.hi_x[s] < clip_x0 - half || sg.lo_x[s] > clip_x1 + half ||
            sg.hi_y[s] < clip_y0 - half || sg.lo_y[s] > clip_y1 + half) {
            continue;
        }
        if (sg.hi_x[s] < px - half || sg.lo_x[s] > px + half ||
            sg.hi_y[s] < py - half || sg.lo_y[s] > py + half) {
            continue;
        }
        double zlo, zhi;
        heights_in_cell_one(
            sg.ax[s], sg.ay[s], sg.az[s],
            sg.bx[s], sg.by[s], sg.bz[s],
            sg.cx[s], sg.cy[s], sg.cz[s],
            px, py, half, zlo, zhi
        );
        if (zhi >= zlo) {
            // Intervals within _SAME = 1.0 overlap iff [zlo - 0.5, zhi + 0.5] overlap.
            if (!span_insert_cap(w_lo, w_hi, w_cnt, zlo - 0.5, zhi + 0.5, MAX_WALLS)) {
                overflow = true;
                return;
            }
        }
    }
    for (i32 i = 0; i < w_cnt; ++i) {
        w_lo[i] += 0.5;
        w_hi[i] -= 0.5;
    }
}

// Compute solid_stretches from sorted RayHits (modifies step in-place to zero out repeats).
__device__ void compute_solid_stretches(
    RayHit* hits, i32 n_hits, double bottom,
    double* st_lo, double* st_hi, i32& st_cnt, bool& overflow
) {
    st_cnt = 0;
    if (n_hits == 0) return;
    sort_ray_hits(hits, n_hits);
    // Zero out _repeats: same rounded z (to 3 decimals), same non-zero step, neither inner.
    i32 eff_step[MAX_RAY_HITS];
    eff_step[0] = hits[0].step;
    for (i32 i = 1; i < n_hits; ++i) {
        bool is_rep = (hits[i].q_tie == hits[i - 1].q_tie) &&
                      (hits[i].step == hits[i - 1].step) &&
                      (hits[i].step != 0) &&
                      ((hits[i].inner | hits[i - 1].inner) == 0);
        eff_step[i] = is_rep ? 0 : hits[i].step;
    }
    // Depth scan (never drops below 0).
    i32 depth = 0;
    bool in_solid = false;
    double cur_top = 0.0;
    for (i32 i = 0; i < n_hits; ++i) {
        depth += eff_step[i];
        if (depth < 0) depth = 0;
        double below = (i + 1 < n_hits) ? hits[i + 1].z : bottom;
        if (depth > 0) {
            if (!in_solid) {
                cur_top = hits[i].z;
                in_solid = true;
            }
            if (i + 1 == n_hits) {
                if (cur_top > below) {
                    if (st_cnt >= MAX_SPANS) { overflow = true; return; }
                    st_lo[st_cnt] = below;
                    st_hi[st_cnt] = cur_top;
                    ++st_cnt;
                }
                in_solid = false;
            }
        } else if (in_solid) {
            double lo = hits[i].z;
            if (cur_top > lo) {
                if (st_cnt >= MAX_SPANS) { overflow = true; return; }
                st_lo[st_cnt] = lo;
                st_hi[st_cnt] = cur_top;
                ++st_cnt;
            }
            in_solid = false;
        }
    }
}

// Collect vertical triangle hits at (px, py) for mode (is_whole, cell_is_4), clipping candidate triangles
// to the shifted box [clip_x0, clip_x1] x [clip_y0, clip_y1] (matching CPU `tile_hits_many`).
__device__ void collect_tri_hits(
    const TriGridView& tg, double px, double py, bool is_whole, bool cell_is_4,
    double clip_x0, double clip_y0, double clip_x1, double clip_y1,
    double z_lo, double z_hi,
    RayHit* hits, i32& n_hits, bool& overflow
) {
    if (tg.n_tris == 0 || tg.nbx <= 0 || tg.nby <= 0) return;
    i32 bx = (i32)floor((px - tg.grid_x0) * tg.inv_bin);
    i32 by = (i32)floor((py - tg.grid_y0) * tg.inv_bin);
    if (bx < 0 || bx >= tg.nbx || by < 0 || by >= tg.nby) return;
    i32 b = bx * tg.nby + by;
    i32 t0 = tg.bin_offsets[b];
    i32 t1 = tg.bin_offsets[b + 1];
    const double EDGE = 1e-6;
    for (i32 k = t0; k < t1; ++k) {
        i32 t = tg.bin_ids[k];
        if (is_whole ? (tg.in_whole[t] == 0) : (tg.in_sight[t] == 0)) continue;
        if (tg.hi_x[t] < clip_x0 || tg.lo_x[t] > clip_x1 ||
            tg.hi_y[t] < clip_y0 || tg.lo_y[t] > clip_y1) {
            continue;
        }
        if (tg.hi_z[t] < z_lo || tg.lo_z[t] > z_hi) continue;
        double tmx = cell_is_4 ? tg.tm4_x[t] : tg.tm8_x[t];
        double tmy = cell_is_4 ? tg.tm4_y[t] : tg.tm8_y[t];
        bool is_thin = (tmx >= 0.0);
        double pad_x = is_thin ? tmx : 0.0;
        double pad_y = is_thin ? tmy : 0.0;
        if (px < tg.lo_x[t] - pad_x - 1e-9 || px > tg.hi_x[t] + pad_x + 1e-9 ||
            py < tg.lo_y[t] - pad_y - 1e-9 || py > tg.hi_y[t] + pad_y + 1e-9) {
            continue;
        }
        double ax = tg.ax[t], ay = tg.ay[t];
        double v0x = tg.cx[t] - ax, v0y = tg.cy[t] - ay;
        double v1x = tg.bx[t] - ax, v1y = tg.by[t] - ay;
        double den = v0x * v1y - v1x * v0y;
        if (!(fabs(den) > 1e-9)) continue;
        double v2x = px - ax, v2y = py - ay;
        double u = (v2x * v1y - v1x * v2y) / den;
        double v = (v0x * v2y - v2x * v0y) / den;
        bool hit = (u >= -1e-9) && (v >= -1e-9) && (u + v <= 1.0 + 1e-9);
        if (!hit && is_thin) {
            hit = (px >= tg.lo_x[t] - tmx) && (px <= tg.hi_x[t] + tmx) &&
                  (py >= tg.lo_y[t] - tmy) && (py <= tg.hi_y[t] + tmy);
        }
        if (!hit) continue;
        if (n_hits >= MAX_RAY_HITS) {
            overflow = true;
            return;
        }
        double az = tg.az[t];
        double z_raw = az + u * (tg.cz[t] - az) + v * (tg.bz[t] - az);
        double z_r = rint(z_raw * 1000000.0) / 1000000.0;
        u8 inner = (!is_thin && (u > EDGE) && (v > EDGE) && (u + v < 1.0 - EDGE)) ? 1 : 0;
        hits[n_hits].z = z_r;
        hits[n_hits].q_tie = -llrint(rint(z_r * 1000.0));
        hits[n_hits].step = (i32)tg.crossing[t];
        hits[n_hits].order_id = is_whole ? tg.whole_rank[t] : tg.sight_rank[t];
        hits[n_hits].inner = inner;
        ++n_hits;
    }
}

struct CachedTriHit {
    double z;
    i64 q_tie;
    i32 tid;
    u8 inner;
};

// Traverse the cell=8 triangle bin ONCE per (px, py) for both `whole` and `sight` across [z_all_lo, z_all_hi].
__device__ void collect_tri_hits_cell8_both(
    const TriGridView& tg, double px, double py,
    double clip_x0, double clip_y0, double clip_x1, double clip_y1,
    double z_all_lo, double z_all_hi,
    CachedTriHit* out_hits, i32& n_hits, bool& overflow
) {
    n_hits = 0;
    if (tg.n_tris == 0 || tg.nbx <= 0 || tg.nby <= 0) return;
    i32 bx = (i32)floor((px - tg.grid_x0) * tg.inv_bin);
    i32 by = (i32)floor((py - tg.grid_y0) * tg.inv_bin);
    if (bx < 0 || bx >= tg.nbx || by < 0 || by >= tg.nby) return;
    i32 b = bx * tg.nby + by;
    i32 t0 = tg.bin_offsets[b];
    i32 t1 = tg.bin_offsets[b + 1];
    const double EDGE = 1e-6;
    for (i32 k = t0; k < t1; ++k) {
        i32 t = tg.bin_ids[k];
        if ((tg.in_whole[t] | tg.in_sight[t]) == 0) continue;
        if (tg.hi_x[t] < clip_x0 || tg.lo_x[t] > clip_x1 ||
            tg.hi_y[t] < clip_y0 || tg.lo_y[t] > clip_y1) {
            continue;
        }
        if (tg.hi_z[t] < z_all_lo || tg.lo_z[t] > z_all_hi) continue;
        double tmx = tg.tm8_x[t];
        double tmy = tg.tm8_y[t];
        bool is_thin = (tmx >= 0.0);
        double pad_x = is_thin ? tmx : 0.0;
        double pad_y = is_thin ? tmy : 0.0;
        if (px < tg.lo_x[t] - pad_x - 1e-9 || px > tg.hi_x[t] + pad_x + 1e-9 ||
            py < tg.lo_y[t] - pad_y - 1e-9 || py > tg.hi_y[t] + pad_y + 1e-9) {
            continue;
        }
        double ax = tg.ax[t], ay = tg.ay[t];
        double v0x = tg.cx[t] - ax, v0y = tg.cy[t] - ay;
        double v1x = tg.bx[t] - ax, v1y = tg.by[t] - ay;
        double den = v0x * v1y - v1x * v0y;
        if (!(fabs(den) > 1e-9)) continue;
        double v2x = px - ax, v2y = py - ay;
        double u = (v2x * v1y - v1x * v2y) / den;
        double v = (v0x * v2y - v2x * v0y) / den;
        bool hit = (u >= -1e-9) && (v >= -1e-9) && (u + v <= 1.0 + 1e-9);
        if (!hit && is_thin) {
            hit = (px >= tg.lo_x[t] - tmx) && (px <= tg.hi_x[t] + tmx) &&
                  (py >= tg.lo_y[t] - tmy) && (py <= tg.hi_y[t] + tmy);
        }
        if (!hit) continue;
        if (n_hits >= MAX_RAY_HITS) {
            overflow = true;
            return;
        }
        double az = tg.az[t];
        double z_raw = az + u * (tg.cz[t] - az) + v * (tg.bz[t] - az);
        double z_r = rint(z_raw * 1000000.0) / 1000000.0;
        u8 inner = (!is_thin && (u > EDGE) && (v > EDGE) && (u + v < 1.0 - EDGE)) ? 1 : 0;
        out_hits[n_hits].z = z_r;
        out_hits[n_hits].q_tie = -llrint(rint(z_r * 1000.0));
        out_hits[n_hits].tid = t;
        out_hits[n_hits].inner = inner;
        ++n_hits;
    }
}

__device__ __forceinline__ void filter_cached_tri_hits(
    const TriGridView& tg,
    const CachedTriHit* cached, i32 n_cached,
    bool is_whole, double z_lo, double z_hi,
    RayHit* hits, i32& n_hits
) {
    n_hits = 0;
    for (i32 i = 0; i < n_cached; ++i) {
        i32 t = cached[i].tid;
        if (is_whole ? (tg.in_whole[t] == 0) : (tg.in_sight[t] == 0)) continue;
        if (tg.hi_z[t] < z_lo || tg.lo_z[t] > z_hi) continue;
        hits[n_hits].z = cached[i].z;
        hits[n_hits].q_tie = cached[i].q_tie;
        hits[n_hits].step = (i32)tg.crossing[t];
        hits[n_hits].order_id = is_whole ? tg.whole_rank[t] : tg.sight_rank[t];
        hits[n_hits].inner = cached[i].inner;
        ++n_hits;
    }
}

__device__ bool check_mode_window_opening(
    const TriGridView& tg,
    double px, double py,
    bool is_whole, bool cell_is_4,
    double clip_x0, double clip_y0, double clip_x1, double clip_y1,
    double z_lo, double z_hi,
    i32 inside_v_ok, i32 inside_c_ok,
    const double* w_lo, const double* w_hi, i32 w_cnt,
    const double* real_lo, const double* real_hi, i32 real_cnt,
    const double* chk_lo, const double* chk_hi, i32 n_chk,
    const CachedTriHit* cached, i32 n_cached,
    bool& overflow
) {
    const double WALL_EDGE = 0.002;
    RayHit hits[MAX_RAY_HITS];
    i32 n_hits = 0;
    if (cached != 0) {
        filter_cached_tri_hits(tg, cached, n_cached, is_whole, z_lo, z_hi, hits, n_hits);
    } else {
        collect_tri_hits(
            tg, px, py, is_whole, cell_is_4, clip_x0, clip_y0, clip_x1, clip_y1,
            z_lo, z_hi, hits, n_hits, overflow
        );
        if (overflow) return false;
    }

    // Count entered above z_hi - WALL_EDGE
    i32 entered = 0;
    for (i32 i = 0; i < n_hits; ++i) {
        if (hits[i].z > z_hi - WALL_EDGE) entered += hits[i].step;
    }
    i32 base_oid = tg.n_tris + 10;
    if (inside_v_ok && entered <= 0) {
        if (n_hits >= MAX_RAY_HITS) { overflow = true; return false; }
        double iz = z_hi + 4.0 * WALL_EDGE;
        hits[n_hits] = {iz, -llrint(rint(iz * 1000.0)), 1, base_oid, 1};
        ++n_hits;
    }
    if (is_whole && inside_c_ok && entered <= 1) {
        if (n_hits >= MAX_RAY_HITS) { overflow = true; return false; }
        double iz = z_hi + 2.0 * WALL_EDGE;
        hits[n_hits] = {iz, -llrint(rint(iz * 1000.0)), 1, base_oid + 1, 1};
        ++n_hits;
    }
    // Add upright walls overlapping [z_lo, z_hi]
    for (i32 w = 0; w < w_cnt; ++w) {
        if (w_hi[w] < z_lo || w_lo[w] > z_hi) continue;
        if (n_hits + 2 > MAX_RAY_HITS) { overflow = true; return false; }
        double zh = w_hi[w] + WALL_EDGE;
        double zl = w_lo[w] - WALL_EDGE;
        hits[n_hits] = {zh, -llrint(rint(zh * 1000.0)), 1, base_oid + 1000 + w, 1};
        ++n_hits;
        hits[n_hits] = {zl, -llrint(rint(zl * 1000.0)), -1, base_oid + 2000 + w, 1};
        ++n_hits;
    }
    if (n_hits == 0) return false;

    double st_lo[MAX_SPANS], st_hi[MAX_SPANS];
    i32 st_cnt = 0;
    compute_solid_stretches(hits, n_hits, z_lo, st_lo, st_hi, st_cnt, overflow);
    if (overflow || st_cnt == 0) return false;

    for (i32 cw = 0; cw < n_chk; ++cw) {
        double clo = chk_lo[cw], chi = chk_hi[cw];
        double h_lo[MAX_SPANS], h_hi[MAX_SPANS];
        i32 h_cnt = 0;
        for (i32 s = 0; s < st_cnt; ++s) {
            double a = st_lo[s] < clo ? clo : (st_lo[s] > chi ? chi : st_lo[s]);
            double b = st_hi[s] < clo ? clo : (st_hi[s] > chi ? chi : st_hi[s]);
            if (b > a) {
                if (!span_insert(h_lo, h_hi, h_cnt, a, b)) {
                    overflow = true;
                    return false;
                }
            }
        }
        if (h_cnt > 0 && more_than_single(h_lo, h_hi, h_cnt, real_lo, real_hi, real_cnt, 1.0)) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void opening_cells_kernel(
    double box_x0, double box_y0, double box_x1, double box_y1,
    double corner_x, double corner_y, i32 nx, i32 ny, i32 nx_half, i32 ny_half,
    i32 part_side, i32 n_parts_y,
    double over_lo, double over_hi,
    const double* win_lo, const double* win_hi, i32 n_win,
    const double* ow_lo, const double* ow_hi, i32 n_ow,
    // Precomputed inside-solid boolean flags (n_win * total_pts) for whole_v, whole_c, sight_v
    const u8* in_whole_v, const u8* in_whole_c, const u8* in_sight_v,
    // View solids
    const double* v_lo_x, const double* v_hi_x, const double* v_lo_y, const double* v_hi_y,
    const double* v_eff_lo_z, const double* v_eff_hi_z, const u8* v_is_box,
    const i32* v_voff, const i32* v_vcnt, const i32* v_uoff, const i32* v_ucnt, const i32* v_doff, const i32* v_dcnt,
    const double* v_vnx, const double* v_vny, const double* v_vd,
    const double* v_unx, const double* v_uny, const double* v_ud, const double* v_unz,
    const double* v_dnx, const double* v_dny, const double* v_dd, const double* v_dnz,
    const i32* v_bin_off, const i32* v_bin_ids,
    double v_gx0, double v_gy0, double v_inv_bin, i32 v_nbx, i32 v_nby, i32 v_count,
    // Clip solids
    const double* c_lo_x, const double* c_hi_x, const double* c_lo_y, const double* c_hi_y,
    const double* c_eff_lo_z, const double* c_eff_hi_z, const u8* c_is_box,
    const i32* c_voff, const i32* c_vcnt, const i32* c_uoff, const i32* c_ucnt, const i32* c_doff, const i32* c_dcnt,
    const double* c_vnx, const double* c_vny, const double* c_vd,
    const double* c_unx, const double* c_uny, const double* c_ud, const double* c_unz,
    const double* c_dnx, const double* c_dny, const double* c_dd, const double* c_dnz,
    const i32* c_bin_off, const i32* c_bin_ids,
    double c_gx0, double c_gy0, double c_inv_bin, i32 c_nbx, i32 c_nby, i32 c_count,
    // Triangle grid
    const double* t_ax, const double* t_ay, const double* t_az,
    const double* t_bx, const double* t_by, const double* t_bz,
    const double* t_cx, const double* t_cy, const double* t_cz,
    const double* t_lo_x, const double* t_hi_x, const double* t_lo_y, const double* t_hi_y,
    const double* t_lo_z, const double* t_hi_z,
    const double* t_tm8_x, const double* t_tm8_y, const double* t_tm4_x, const double* t_tm4_y,
    const i8* t_cross, const u8* t_in_whole, const u8* t_in_sight,
    const i32* t_wrank, const i32* t_srank,
    const i32* t_bin_off, const i32* t_bin_ids,
    double t_gx0, double t_gy0, double t_inv_bin, i32 t_nbx, i32 t_nby, i32 n_tris,
    // Sheet grid
    const double* s_ax, const double* s_ay, const double* s_az,
    const double* s_bx, const double* s_by, const double* s_bz,
    const double* s_cx, const double* s_cy, const double* s_cz,
    const double* s_lo_x, const double* s_hi_x, const double* s_lo_y, const double* s_hi_y,
    const u8* s_flags, const i32* s_bin_off, const i32* s_bin_ids,
    double s_gx0, double s_gy0, double s_inv_bin, i32 s_nbx, i32 s_nby, i32 n_sheets,
    // Outputs
    u8* out_found_pt,
    u8* out_overflow_part
) {
    i32 total_pts = nx * ny * 4;
    i32 pt = blockIdx.x * blockDim.x + threadIdx.x;
    if (pt >= total_pts) return;

    i32 k = pt & 3;
    i32 cell_ij = pt >> 2;
    i32 gi = cell_ij / ny;
    i32 gj = cell_ij - gi * ny;
    i32 sa = k >> 1;
    i32 sb = k & 1;
    double px = corner_x + (double)gi * 8.0 + (double)sa * 4.0;
    double py = corner_y + (double)gj * 8.0 + (double)sb * 4.0;
    i32 part_id = (gi / part_side) * n_parts_y + (gj / part_side);

    SolidSetView vss = {
        v_lo_x, v_hi_x, v_lo_y, v_hi_y, v_eff_lo_z, v_eff_hi_z, v_is_box,
        v_voff, v_vcnt, v_uoff, v_ucnt, v_doff, v_dcnt,
        v_vnx, v_vny, v_vd, v_unx, v_uny, v_ud, v_unz, v_dnx, v_dny, v_dd, v_dnz,
        v_bin_off, v_bin_ids, v_gx0, v_gy0, v_inv_bin, v_nbx, v_nby, v_count
    };
    SolidSetView css = {
        c_lo_x, c_hi_x, c_lo_y, c_hi_y, c_eff_lo_z, c_eff_hi_z, c_is_box,
        c_voff, c_vcnt, c_uoff, c_ucnt, c_doff, c_dcnt,
        c_vnx, c_vny, c_vd, c_unx, c_uny, c_ud, c_unz, c_dnx, c_dny, c_dd, c_dnz,
        c_bin_off, c_bin_ids, c_gx0, c_gy0, c_inv_bin, c_nbx, c_nby, c_count
    };
    TriGridView tg = {
        t_ax, t_ay, t_az, t_bx, t_by, t_bz, t_cx, t_cy, t_cz,
        t_lo_x, t_hi_x, t_lo_y, t_hi_y, t_lo_z, t_hi_z,
        t_tm8_x, t_tm8_y, t_tm4_x, t_tm4_y,
        t_cross, t_in_whole, t_in_sight, t_wrank, t_srank,
        t_bin_off, t_bin_ids, t_gx0, t_gy0, t_inv_bin, t_nbx, t_nby, n_tris
    };
    SheetGridView sg = {
        s_ax, s_ay, s_az, s_bx, s_by, s_bz, s_cx, s_cy, s_cz,
        s_lo_x, s_hi_x, s_lo_y, s_hi_y, s_flags,
        s_bin_off, s_bin_ids, s_gx0, s_gy0, s_inv_bin, s_nbx, s_nby, n_sheets
    };

    bool ov = false;
    double real_v_lo[MAX_SPANS], real_v_hi[MAX_SPANS];
    i32 real_v_cnt = 0;
    collect_solids_at(vss, px, py, real_v_lo, real_v_hi, real_v_cnt, ov);

    double real_all_lo[MAX_SPANS], real_all_hi[MAX_SPANS];
    i32 real_all_cnt = real_v_cnt;
    for (i32 i = 0; i < real_v_cnt; ++i) {
        real_all_lo[i] = real_v_lo[i];
        real_all_hi[i] = real_v_hi[i];
    }
    if (!ov) collect_solids_at(css, px, py, real_all_lo, real_all_hi, real_all_cnt, ov);
    if (ov) {
        out_overflow_part[part_id] = 1;
        return;
    }

    double shift_x = (double)sa * 4.0;
    double shift_y = (double)sb * 4.0;
    double clip8_x0 = box_x0 + shift_x;
    double clip8_y0 = box_y0 + shift_y;
    double clip8_x1 = box_x1 + shift_x;
    double clip8_y1 = box_y1 + shift_y;

    double z_all_lo = over_lo;
    double z_all_hi = over_hi;
    for (i32 wi = 0; wi < n_win; ++wi) {
        if (win_lo[wi] < z_all_lo) z_all_lo = win_lo[wi];
        if (win_hi[wi] > z_all_hi) z_all_hi = win_hi[wi];
    }
    CachedTriHit c8_hits[MAX_RAY_HITS];
    i32 n_c8 = 0;
    collect_tri_hits_cell8_both(
        tg, px, py, clip8_x0, clip8_y0, clip8_x1, clip8_y1, z_all_lo, z_all_hi, c8_hits, n_c8, ov
    );
    if (ov) { out_overflow_part[part_id] = 1; return; }

    // 1. Whole (cell=8): over_all + windows
    double w_lo[MAX_WALLS], w_hi[MAX_WALLS];
    i32 w_cnt = 0;
    collect_upright_walls(sg, px, py, 4.0, 1, clip8_x0, clip8_y0, clip8_x1, clip8_y1, w_lo, w_hi, w_cnt, ov);
    if (ov) { out_overflow_part[part_id] = 1; return; }

    if (check_mode_window_opening(
            tg, px, py, true, false, clip8_x0, clip8_y0, clip8_x1, clip8_y1,
            over_lo, over_hi, 0, 0, w_lo, w_hi, w_cnt,
            real_all_lo, real_all_hi, real_all_cnt, ow_lo, ow_hi, n_ow, c8_hits, n_c8, ov)) {
        out_found_pt[pt] = 1;
        return;
    }
    if (ov) { out_overflow_part[part_id] = 1; return; }

    for (i32 wi = 0; wi < n_win; ++wi) {
        i32 iv = (i32)in_whole_v[wi * total_pts + pt];
        i32 ic = (i32)in_whole_c[wi * total_pts + pt];
        if (check_mode_window_opening(
                tg, px, py, true, false, clip8_x0, clip8_y0, clip8_x1, clip8_y1,
                win_lo[wi], win_hi[wi], iv, ic, w_lo, w_hi, w_cnt,
                real_all_lo, real_all_hi, real_all_cnt, &win_lo[wi], &win_hi[wi], 1, c8_hits, n_c8, ov)) {
            out_found_pt[pt] = 1;
            return;
        }
        if (ov) { out_overflow_part[part_id] = 1; return; }
    }

    // 2. Sight (cell=8): over_all + windows
    collect_upright_walls(sg, px, py, 4.0, 2, clip8_x0, clip8_y0, clip8_x1, clip8_y1, w_lo, w_hi, w_cnt, ov);
    if (ov) { out_overflow_part[part_id] = 1; return; }

    if (check_mode_window_opening(
            tg, px, py, false, false, clip8_x0, clip8_y0, clip8_x1, clip8_y1,
            over_lo, over_hi, 0, 0, w_lo, w_hi, w_cnt,
            real_v_lo, real_v_hi, real_v_cnt, ow_lo, ow_hi, n_ow, c8_hits, n_c8, ov)) {
        out_found_pt[pt] = 1;
        return;
    }
    if (ov) { out_overflow_part[part_id] = 1; return; }

    for (i32 wi = 0; wi < n_win; ++wi) {
        i32 iv = (i32)in_sight_v[wi * total_pts + pt];
        if (check_mode_window_opening(
                tg, px, py, false, false, clip8_x0, clip8_y0, clip8_x1, clip8_y1,
                win_lo[wi], win_hi[wi], iv, 0, w_lo, w_hi, w_cnt,
                real_v_lo, real_v_hi, real_v_cnt, &win_lo[wi], &win_hi[wi], 1, c8_hits, n_c8, ov)) {
            out_found_pt[pt] = 1;
            return;
        }
        if (ov) { out_overflow_part[part_id] = 1; return; }
    }

    // 3. Sight (cell=4, half-cell grid): last window only, if within (nx_half, ny_half)
    if (n_win > 0 && (2 * gi + sa < nx_half) && (2 * gj + sb < ny_half)) {
        collect_upright_walls(sg, px, py, 2.0, 4, box_x0, box_y0, box_x1, box_y1, w_lo, w_hi, w_cnt, ov);
        if (ov) { out_overflow_part[part_id] = 1; return; }
        i32 wi = n_win - 1;
        i32 iv = (i32)in_sight_v[wi * total_pts + pt];
        if (check_mode_window_opening(
                tg, px, py, false, true, box_x0, box_y0, box_x1, box_y1,
                win_lo[wi], win_hi[wi], iv, 0, w_lo, w_hi, w_cnt,
                real_v_lo, real_v_hi, real_v_cnt, &win_lo[wi], &win_hi[wi], 1, 0, 0, ov)) {
            out_found_pt[pt] = 1;
            return;
        }
        if (ov) { out_overflow_part[part_id] = 1; return; }
    }
}

// Lookup Openings intervals for (px, py) in sorted (op_keys, op_lo, op_hi, op_mask).
__device__ void lookup_openings(
    double px, double py,
    const i64* op_keys, const float* op_lo, const float* op_hi, const u64* op_mask, i32 op_n,
    double* out_lo, double* out_hi, i32& out_cnt, bool& overflow
) {
    out_cnt = 0;
    if (op_n <= 0) return;
    i64 cx = (i64)floor(px / 8.0);
    i64 cy = (i64)floor(py / 8.0);
    double ax = px - (double)cx * 8.0 - 0.5;
    double ay = py - (double)cy * 8.0 - 0.5;
    if (ax != rint(ax) || ay != rint(ay)) return;
    i32 bit = (i32)ax * 8 + (i32)ay;
    if (bit < 0 || bit >= 64) return;
    u64 bit_mask = 1ULL << bit;
    i64 key = (cx << 32) + cy;
    // Lower bound
    i32 lo = 0, hi = op_n;
    while (lo < hi) {
        i32 mid = (lo + hi) >> 1;
        if (op_keys[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    for (i32 i = lo; i < op_n && op_keys[i] == key; ++i) {
        if ((op_mask[i] & bit_mask) != 0) {
            if (out_cnt >= MAX_SPANS) { overflow = true; return; }
            out_lo[out_cnt] = (double)op_lo[i];
            out_hi[out_cnt] = (double)op_hi[i];
            ++out_cnt;
        }
    }
}

__device__ bool check_mode_window_unended(
    const TriGridView& tg,
    const SolidSetView& vss,
    const SolidSetView& css,
    double px, double py,
    bool is_whole, bool cell_is_4,
    double clip_x0, double clip_y0, double clip_x1, double clip_y1,
    double z_lo, double z_hi,
    i32 inside_v_ok, i32 inside_c_ok,
    const double* w_lo, const double* w_hi, i32 w_cnt,
    const i64* op_keys, const float* op_lo, const float* op_hi, const u64* op_mask, i32 op_n,
    const double* real_lo, const double* real_hi, i32 real_cnt,
    const CachedTriHit* cached, i32 n_cached,
    bool& overflow
) {
    const double WALL_EDGE = 0.002;
    const double SAME = 1.0;

    RayHit raw_hits[MAX_RAY_HITS];
    i32 n_raw = 0;
    if (cached != 0) {
        filter_cached_tri_hits(tg, cached, n_cached, is_whole, z_lo, z_hi, raw_hits, n_raw);
    } else {
        collect_tri_hits(
            tg, px, py, is_whole, cell_is_4, clip_x0, clip_y0, clip_x1, clip_y1,
            z_lo, z_hi, raw_hits, n_raw, overflow
        );
        if (overflow) return false;
    }

    i32 entered = 0;
    for (i32 i = 0; i < n_raw; ++i) {
        if (raw_hits[i].z > z_hi - WALL_EDGE) entered += raw_hits[i].step;
    }

    // Build begun = raw_hits + inside_entries in-place (reuse raw_hits buffer for b_sorted/final_h!).
    i32 n_begun = n_raw;
    i32 base_oid = tg.n_tris + 10;
    i32 started_cnt = 0;
    if (inside_v_ok && entered <= 0) {
        if (n_begun >= MAX_RAY_HITS) { overflow = true; return false; }
        double iz = z_hi + 4.0 * WALL_EDGE;
        raw_hits[n_begun++] = {iz, -llrint(rint(iz * 1000.0)), 1, base_oid, 1};
        ++started_cnt;
    }
    if (is_whole && inside_c_ok && entered <= 1) {
        if (n_begun >= MAX_RAY_HITS) { overflow = true; return false; }
        double iz = z_hi + 2.0 * WALL_EDGE;
        raw_hits[n_begun++] = {iz, -llrint(rint(iz * 1000.0)), 1, base_oid + 1, 1};
        ++started_cnt;
    }

    // 1. _open_undersides_from_depths on begun (sort a copy only if open_cnt > 0 && n_begun > 0)
    double cut_z[MAX_RAY_HITS];
    i32 cut_s[MAX_RAY_HITS];
    i32 n_cuts = 0;
    double open_lo[MAX_SPANS], open_hi[MAX_SPANS];
    i32 open_cnt = 0;
    lookup_openings(px, py, op_keys, op_lo, op_hi, op_mask, op_n, open_lo, open_hi, open_cnt, overflow);
    if (overflow) return false;

    RayHit work_h[MAX_RAY_HITS];
    if (open_cnt > 0 && n_begun > 0) {
        for (i32 i = 0; i < n_begun; ++i) work_h[i] = raw_hits[i];
        sort_ray_hits(work_h, n_begun);
        i32 depth_arr[MAX_RAY_HITS];
        i32 dep = 0;
        for (i32 i = 0; i < n_begun; ++i) {
            bool is_rep = (i > 0) && (work_h[i].q_tie == work_h[i - 1].q_tie) &&
                          (work_h[i].step == work_h[i - 1].step) &&
                          (work_h[i].step != 0) && ((work_h[i].inner | work_h[i - 1].inner) == 0);
            i32 st = is_rep ? 0 : work_h[i].step;
            dep += st;
            if (dep < 0) dep = 0;
            depth_arr[i] = dep;
        }
        bool to_end[MAX_RAY_HITS];
        bool from_top[MAX_RAY_HITS];
        for (i32 i = 0; i < n_begun; ++i) { to_end[i] = false; from_top[i] = false; }

        // Apply the 1 u minimum to each joined solid stretch [run_low, run_top] before cutting pieces.
        i32 run_s = 0;
        while (run_s < n_begun) {
            if (depth_arr[run_s] <= 0) { ++run_s; continue; }
            i32 run_e = run_s;
            while (run_e + 1 < n_begun && depth_arr[run_e + 1] > 0) ++run_e;
            double run_top = work_h[run_s].z;
            double run_low = (run_e + 1 < n_begun) ? work_h[run_e + 1].z : neg_inf_d();
            for (i32 i = run_s; i <= run_e; ++i) {
                double below = (i + 1 < n_begun) ? work_h[i + 1].z : neg_inf_d();
                if (!(work_h[i].z - below > 2.0 * WALL_EDGE)) continue;
                for (i32 oi = 0; oi < open_cnt; ++oi) {
                    double top = fmin(open_hi[oi], work_h[i].z - WALL_EDGE);
                    double whole = fmin(open_hi[oi], run_top - WALL_EDGE) - fmax(open_lo[oi], run_low);
                    double lo_eff = fmax(open_lo[oi], below);
                    if (!(whole > SAME && top - lo_eff > 2.0 * WALL_EDGE)) continue;
                    bool again = open_lo[oi] > below + SAME;
                    if (!again) to_end[i] = true;
                    if (top >= work_h[i].z - SAME) from_top[i] = true;
                    if (n_cuts >= MAX_RAY_HITS) { overflow = true; return false; }
                    cut_z[n_cuts] = top;
                    cut_s[n_cuts] = -depth_arr[i];
                    ++n_cuts;
                    if (again) {
                        if (n_cuts >= MAX_RAY_HITS) { overflow = true; return false; }
                        cut_z[n_cuts] = open_lo[oi];
                        cut_s[n_cuts] = depth_arr[i];
                        ++n_cuts;
                    }
                }
            }
            run_s = run_e + 1;
        }
        i32 ended = 0;
        for (i32 i = 0; i < n_begun; ++i) {
            double below = (i + 1 < n_begun) ? work_h[i + 1].z : neg_inf_d();
            if (ended > 0 && depth_arr[i] > 0 && work_h[i].z - below > SAME && !from_top[i]) {
                if (n_cuts + 2 > MAX_RAY_HITS) { overflow = true; return false; }
                cut_z[n_cuts] = work_h[i].z - WALL_EDGE;
                cut_s[n_cuts] = -depth_arr[i];
                ++n_cuts;
                cut_z[n_cuts] = work_h[i].z - 2.0 * WALL_EDGE;
                cut_s[n_cuts] = depth_arr[i];
                ++n_cuts;
            }
            if (to_end[i]) ++ended;
        }
    }

    // Filter active upright walls to [z_lo, z_hi]
    double aw_lo[MAX_WALLS], aw_hi[MAX_WALLS];
    i32 aw_cnt = 0;
    for (i32 w = 0; w < w_cnt; ++w) {
        if (w_hi[w] >= z_lo && w_lo[w] <= z_hi) {
            aw_lo[aw_cnt] = w_lo[w];
            aw_hi[aw_cnt] = w_hi[w];
            ++aw_cnt;
        }
    }

    // 2. _left_inside when aw_cnt > 0 (reuse work_h)
    double li_z[MAX_RAY_HITS];
    i32 li_s[MAX_RAY_HITS];
    i32 n_li = 0;
    if (aw_cnt > 0 && (n_raw + n_cuts) > 0) {
        i32 n_near = 0;
        for (i32 i = 0; i < n_raw; ++i) {
            if (n_near >= MAX_RAY_HITS) { overflow = true; return false; }
            work_h[n_near++] = raw_hits[i];
        }
        for (i32 i = 1; i < n_near; ++i) {
            RayHit v = work_h[i];
            i32 j = i - 1;
            while (j >= 0 && work_h[j].order_id > v.order_id) {
                work_h[j + 1] = work_h[j];
                --j;
            }
            work_h[j + 1] = v;
        }
        for (i32 i = 0; i < n_near; ++i) work_h[i].order_id = i;
        for (i32 i = 0; i < n_cuts; ++i) {
            if (n_near >= MAX_RAY_HITS) { overflow = true; return false; }
            double cz = cut_z[i];
            work_h[n_near] = {cz, -llrint(rint(cz * 1000.0)), cut_s[i], n_near, 1};
            ++n_near;
        }
        sort_ray_hits(work_h, n_near);
        i32 dep = started_cnt;
        for (i32 i = 0; i < n_near; ++i) {
            bool is_rep = (i > 0) && (work_h[i].q_tie == work_h[i - 1].q_tie) &&
                          (work_h[i].step == work_h[i - 1].step) &&
                          (work_h[i].step != 0) && ((work_h[i].inner | work_h[i - 1].inner) == 0);
            i32 st = is_rep ? 0 : work_h[i].step;
            i32 before = dep;
            dep = dep + st;
            if (dep < 0) dep = 0;
            i32 extra = dep - before - st;
            if (extra > 0) {
                i32 w_match = -1;
                for (i32 w = 0; w < aw_cnt; ++w) {
                    if (aw_lo[w] - WALL_EDGE <= work_h[i].z) w_match = w;
                    else break;
                }
                if (w_match >= 0) {
                    double rz = rint(work_h[i].z * 1000.0) / 1000.0;
                    double rw = rint((aw_hi[w_match] + WALL_EDGE) * 1000.0) / 1000.0;
                    if (rz < rw) {
                        if (n_li >= MAX_RAY_HITS) { overflow = true; return false; }
                        li_z[n_li] = fmin(work_h[i].z, aw_hi[w_match]) + WALL_EDGE;
                        li_s[n_li] = extra;
                        ++n_li;
                    }
                }
            }
        }
    }

    // 3. Final combined hits in-place in raw_hits = begun + cuts + left_inside + walls
    i32 n_fin = n_begun;
    i32 oid = base_oid + 100;
    for (i32 i = 0; i < n_cuts; ++i) {
        if (n_fin >= MAX_RAY_HITS) { overflow = true; return false; }
        raw_hits[n_fin++] = {cut_z[i], -llrint(rint(cut_z[i] * 1000.0)), cut_s[i], oid++, 1};
    }
    for (i32 i = 0; i < n_li; ++i) {
        if (n_fin >= MAX_RAY_HITS) { overflow = true; return false; }
        raw_hits[n_fin++] = {li_z[i], -llrint(rint(li_z[i] * 1000.0)), li_s[i], oid++, 1};
    }
    for (i32 w = 0; w < aw_cnt; ++w) {
        if (n_fin + 2 > MAX_RAY_HITS) { overflow = true; return false; }
        double zh = aw_hi[w] + WALL_EDGE;
        double zl = aw_lo[w] - WALL_EDGE;
        raw_hits[n_fin++] = {zh, -llrint(rint(zh * 1000.0)), 1, oid + w, 1};
        raw_hits[n_fin++] = {zl, -llrint(rint(zl * 1000.0)), -1, oid + 1000 + w, 1};
    }
    if (n_fin == 0) return false;

    double st_lo[MAX_SPANS], st_hi[MAX_SPANS];
    i32 st_cnt = 0;
    compute_solid_stretches(raw_hits, n_fin, z_lo, st_lo, st_hi, st_cnt, overflow);
    if (overflow || st_cnt == 0) return false;

    // _to_the_bottom: st_lo/st_hi are currently in descending order (highest first); reverse to ascending low.
    for (i32 i = 0; i < st_cnt / 2; ++i) {
        double tl = st_lo[i], th = st_hi[i];
        st_lo[i] = st_lo[st_cnt - 1 - i];
        st_hi[i] = st_hi[st_cnt - 1 - i];
        st_lo[st_cnt - 1 - i] = tl;
        st_hi[st_cnt - 1 - i] = th;
    }
    if (!(st_lo[0] <= z_lo + SAME)) return false;
    i32 g_cnt = 1;
    while (g_cnt < st_cnt && st_lo[g_cnt] <= st_hi[g_cnt - 1] + SAME) ++g_cnt;

    if (!more_than_single(st_lo, st_hi, g_cnt, real_lo, real_hi, real_cnt, SAME)) {
        return false;
    }
    // Suspect column: resolve against exact 4-axis crack_spans (widened by +-OPENING_STEP) on GPU.
    double ext_lo[MAX_SPANS], ext_hi[MAX_SPANS];
    i32 ext_cnt = real_cnt;
    for (i32 i = 0; i < real_cnt; ++i) {
        ext_lo[i] = real_lo[i];
        ext_hi[i] = real_hi[i];
    }
    const double DIAG = 0.70710678118654752440;
    const double STEP = 1.0 / 32.0;
    const double ways_x[4] = {1.0, 0.0, DIAG, DIAG};
    const double ways_y[4] = {0.0, 1.0, DIAG, -DIAG};
    for (i32 w = 0; w < 4 && !overflow; ++w) {
        double ah_lo[MAX_SPANS], ah_hi[MAX_SPANS];
        i32 ah_cnt = 0;
        collect_solids_at(vss, px - ways_x[w], py - ways_y[w], ah_lo, ah_hi, ah_cnt, overflow);
        if (is_whole && !overflow) {
            collect_solids_at(css, px - ways_x[w], py - ways_y[w], ah_lo, ah_hi, ah_cnt, overflow);
        }
        if (ah_cnt == 0 || overflow) continue;
        double bh_lo[MAX_SPANS], bh_hi[MAX_SPANS];
        i32 bh_cnt = 0;
        collect_solids_at(vss, px + ways_x[w], py + ways_y[w], bh_lo, bh_hi, bh_cnt, overflow);
        if (is_whole && !overflow) {
            collect_solids_at(css, px + ways_x[w], py + ways_y[w], bh_lo, bh_hi, bh_cnt, overflow);
        }
        if (bh_cnt == 0 || overflow) continue;
        double cr_lo[MAX_SPANS], cr_hi[MAX_SPANS];
        i32 cr_cnt = 0;
        if (!span_intersect_into(ah_lo, ah_hi, ah_cnt, bh_lo, bh_hi, bh_cnt, cr_lo, cr_hi, cr_cnt)) {
            overflow = true;
            return false;
        }
        for (i32 ci = 0; ci < cr_cnt; ++ci) {
            if (!span_insert(ext_lo, ext_hi, ext_cnt, cr_lo[ci] - STEP, cr_hi[ci] + STEP)) {
                overflow = true;
                return false;
            }
        }
    }
    if (overflow) return false;
    return more_than_single(st_lo, st_hi, g_cnt, ext_lo, ext_hi, ext_cnt, SAME);
}

__device__ void add_sheet_columns_to_real(
    const SheetGridView& sg, double px, double py, double half, u8 flag_bit,
    double clip_x0, double clip_y0, double clip_x1, double clip_y1,
    double* real_lo, double* real_hi, i32& real_cnt, bool& overflow
) {
    if (sg.n_sheets == 0 || sg.nbx <= 0 || sg.nby <= 0) return;
    i32 bx = (i32)floor((px - sg.grid_x0) * sg.inv_bin);
    i32 by = (i32)floor((py - sg.grid_y0) * sg.inv_bin);
    if (bx < 0 || bx >= sg.nbx || by < 0 || by >= sg.nby) return;
    i32 b = bx * sg.nby + by;
    i32 s0 = sg.bin_offsets[b];
    i32 s1 = sg.bin_offsets[b + 1];
    for (i32 k = s0; k < s1; ++k) {
        i32 s = sg.bin_ids[k];
        if ((sg.flags[s] & flag_bit) == 0) continue;
        if (sg.hi_x[s] < clip_x0 - half || sg.lo_x[s] > clip_x1 + half ||
            sg.hi_y[s] < clip_y0 - half || sg.lo_y[s] > clip_y1 + half) {
            continue;
        }
        if (sg.hi_x[s] < px - half || sg.lo_x[s] > px + half ||
            sg.hi_y[s] < py - half || sg.lo_y[s] > py + half) {
            continue;
        }
        double zlo, zhi;
        heights_in_cell_one(
            sg.ax[s], sg.ay[s], sg.az[s],
            sg.bx[s], sg.by[s], sg.bz[s],
            sg.cx[s], sg.cy[s], sg.cz[s],
            px, py, half, zlo, zhi
        );
        if (zhi >= zlo) {
            if (!span_insert(real_lo, real_hi, real_cnt, zlo - 1.0, zhi + 1.0)) {
                overflow = true;
                return;
            }
        }
    }
}

extern "C" __global__ void unended_columns_kernel(
    const i32* active_pts, i32 n_active,
    double box_x0, double box_y0, double box_x1, double box_y1,
    double corner_x, double corner_y, i32 nx, i32 ny, i32 nx_half, i32 ny_half,
    i32 part_side, i32 n_parts_y,
    const double* win_lo, const double* win_hi, i32 n_win,
    const u8* in_whole_v, const u8* in_whole_c, const u8* in_sight_v,
    // Openings tables (view = clip False, mover = clip True)
    const i64* op_v_keys, const float* op_v_lo, const float* op_v_hi, const u64* op_v_mask, i32 op_v_n,
    const i64* op_m_keys, const float* op_m_lo, const float* op_m_hi, const u64* op_m_mask, i32 op_m_n,
    // View solids
    const double* v_lo_x, const double* v_hi_x, const double* v_lo_y, const double* v_hi_y,
    const double* v_eff_lo_z, const double* v_eff_hi_z, const u8* v_is_box,
    const i32* v_voff, const i32* v_vcnt, const i32* v_uoff, const i32* v_ucnt, const i32* v_doff, const i32* v_dcnt,
    const double* v_vnx, const double* v_vny, const double* v_vd,
    const double* v_unx, const double* v_uny, const double* v_ud, const double* v_unz,
    const double* v_dnx, const double* v_dny, const double* v_dd, const double* v_dnz,
    const i32* v_bin_off, const i32* v_bin_ids,
    double v_gx0, double v_gy0, double v_inv_bin, i32 v_nbx, i32 v_nby, i32 v_count,
    // Clip solids
    const double* c_lo_x, const double* c_hi_x, const double* c_lo_y, const double* c_hi_y,
    const double* c_eff_lo_z, const double* c_eff_hi_z, const u8* c_is_box,
    const i32* c_voff, const i32* c_vcnt, const i32* c_uoff, const i32* c_ucnt, const i32* c_doff, const i32* c_dcnt,
    const double* c_vnx, const double* c_vny, const double* c_vd,
    const double* c_unx, const double* c_uny, const double* c_ud, const double* c_unz,
    const double* c_dnx, const double* c_dny, const double* c_dd, const double* c_dnz,
    const i32* c_bin_off, const i32* c_bin_ids,
    double c_gx0, double c_gy0, double c_inv_bin, i32 c_nbx, i32 c_nby, i32 c_count,
    // Triangle grid
    const double* t_ax, const double* t_ay, const double* t_az,
    const double* t_bx, const double* t_by, const double* t_bz,
    const double* t_cx, const double* t_cy, const double* t_cz,
    const double* t_lo_x, const double* t_hi_x, const double* t_lo_y, const double* t_hi_y,
    const double* t_lo_z, const double* t_hi_z,
    const double* t_tm8_x, const double* t_tm8_y, const double* t_tm4_x, const double* t_tm4_y,
    const i8* t_cross, const u8* t_in_whole, const u8* t_in_sight,
    const i32* t_wrank, const i32* t_srank,
    const i32* t_bin_off, const i32* t_bin_ids,
    double t_gx0, double t_gy0, double t_inv_bin, i32 t_nbx, i32 t_nby, i32 n_tris,
    // Sheet grid
    const double* s_ax, const double* s_ay, const double* s_az,
    const double* s_bx, const double* s_by, const double* s_bz,
    const double* s_cx, const double* s_cy, const double* s_cz,
    const double* s_lo_x, const double* s_hi_x, const double* s_lo_y, const double* s_hi_y,
    const u8* s_flags, const i32* s_bin_off, const i32* s_bin_ids,
    double s_gx0, double s_gy0, double s_inv_bin, i32 s_nbx, i32 s_nby, i32 n_sheets,
    // Outputs (per-part flags for suspects / overflows -> CPU resolves any suspect part cleanly)
    u8* out_suspect_part
) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_active) return;

    i32 total_pts = nx * ny * 4;
    i32 pt = active_pts[idx];
    i32 k = pt & 3;
    i32 cell_ij = pt >> 2;
    i32 gi = cell_ij / ny;
    i32 gj = cell_ij - gi * ny;
    i32 sa = k >> 1;
    i32 sb = k & 1;
    double px = corner_x + (double)gi * 8.0 + (double)sa * 4.0;
    double py = corner_y + (double)gj * 8.0 + (double)sb * 4.0;
    i32 part_id = (gi / part_side) * n_parts_y + (gj / part_side);

    SolidSetView vss = {
        v_lo_x, v_hi_x, v_lo_y, v_hi_y, v_eff_lo_z, v_eff_hi_z, v_is_box,
        v_voff, v_vcnt, v_uoff, v_ucnt, v_doff, v_dcnt,
        v_vnx, v_vny, v_vd, v_unx, v_uny, v_ud, v_unz, v_dnx, v_dny, v_dd, v_dnz,
        v_bin_off, v_bin_ids, v_gx0, v_gy0, v_inv_bin, v_nbx, v_nby, v_count
    };
    SolidSetView css = {
        c_lo_x, c_hi_x, c_lo_y, c_hi_y, c_eff_lo_z, c_eff_hi_z, c_is_box,
        c_voff, c_vcnt, c_uoff, c_ucnt, c_doff, c_dcnt,
        c_vnx, c_vny, c_vd, c_unx, c_uny, c_ud, c_unz, c_dnx, c_dny, c_dd, c_dnz,
        c_bin_off, c_bin_ids, c_gx0, c_gy0, c_inv_bin, c_nbx, c_nby, c_count
    };
    TriGridView tg = {
        t_ax, t_ay, t_az, t_bx, t_by, t_bz, t_cx, t_cy, t_cz,
        t_lo_x, t_hi_x, t_lo_y, t_hi_y, t_lo_z, t_hi_z,
        t_tm8_x, t_tm8_y, t_tm4_x, t_tm4_y,
        t_cross, t_in_whole, t_in_sight, t_wrank, t_srank,
        t_bin_off, t_bin_ids, t_gx0, t_gy0, t_inv_bin, t_nbx, t_nby, n_tris
    };
    SheetGridView sg = {
        s_ax, s_ay, s_az, s_bx, s_by, s_bz, s_cx, s_cy, s_cz,
        s_lo_x, s_hi_x, s_lo_y, s_hi_y, s_flags,
        s_bin_off, s_bin_ids, s_gx0, s_gy0, s_inv_bin, s_nbx, s_nby, n_sheets
    };

    const double STEP = 1.0 / 32.0;
    bool ov = false;

    // Base widened solid spans (_as_stored: +- OPENING_STEP)
    double base_v_lo[MAX_SPANS], base_v_hi[MAX_SPANS];
    i32 base_v_cnt = 0;
    collect_solids_at(vss, px, py, base_v_lo, base_v_hi, base_v_cnt, ov);
    double wid_v_lo[MAX_SPANS], wid_v_hi[MAX_SPANS];
    i32 wid_v_cnt = 0;
    for (i32 i = 0; i < base_v_cnt && !ov; ++i) {
        if (!span_insert(wid_v_lo, wid_v_hi, wid_v_cnt, base_v_lo[i] - STEP, base_v_hi[i] + STEP)) ov = true;
    }

    double base_c_lo[MAX_SPANS], base_c_hi[MAX_SPANS];
    i32 base_c_cnt = 0;
    if (!ov) collect_solids_at(css, px, py, base_c_lo, base_c_hi, base_c_cnt, ov);
    double wid_all_lo[MAX_SPANS], wid_all_hi[MAX_SPANS];
    i32 wid_all_cnt = wid_v_cnt;
    for (i32 i = 0; i < wid_v_cnt; ++i) { wid_all_lo[i] = wid_v_lo[i]; wid_all_hi[i] = wid_v_hi[i]; }
    for (i32 i = 0; i < base_c_cnt && !ov; ++i) {
        if (!span_insert(wid_all_lo, wid_all_hi, wid_all_cnt, base_c_lo[i] - STEP, base_c_hi[i] + STEP)) ov = true;
    }
    if (ov) { out_suspect_part[part_id] = 1; return; }

    double shift_x = (double)sa * 4.0;
    double shift_y = (double)sb * 4.0;
    double clip8_x0 = box_x0 + shift_x;
    double clip8_y0 = box_y0 + shift_y;
    double clip8_x1 = box_x1 + shift_x;
    double clip8_y1 = box_y1 + shift_y;

    CachedTriHit c8_hits[MAX_RAY_HITS];
    i32 n_c8 = 0;
    if (n_win > 0) {
        double z_all_lo = win_lo[0];
        double z_all_hi = win_hi[0];
        for (i32 wi = 1; wi < n_win; ++wi) {
            if (win_lo[wi] < z_all_lo) z_all_lo = win_lo[wi];
            if (win_hi[wi] > z_all_hi) z_all_hi = win_hi[wi];
        }
        collect_tri_hits_cell8_both(
            tg, px, py, clip8_x0, clip8_y0, clip8_x1, clip8_y1, z_all_lo, z_all_hi, c8_hits, n_c8, ov
        );
        if (ov) { out_suspect_part[part_id] = 1; return; }
    }

    // 1. Whole (cell=8): add whole sheet_columns to real
    double real_lo[MAX_SPANS], real_hi[MAX_SPANS];
    i32 real_cnt = wid_all_cnt;
    for (i32 i = 0; i < wid_all_cnt; ++i) { real_lo[i] = wid_all_lo[i]; real_hi[i] = wid_all_hi[i]; }
    add_sheet_columns_to_real(
        sg, px, py, 4.0, 8, clip8_x0, clip8_y0, clip8_x1, clip8_y1,
        real_lo, real_hi, real_cnt, ov
    );
    double w_lo[MAX_WALLS], w_hi[MAX_WALLS];
    i32 w_cnt = 0;
    if (!ov) collect_upright_walls(sg, px, py, 4.0, 1, clip8_x0, clip8_y0, clip8_x1, clip8_y1, w_lo, w_hi, w_cnt, ov);
    if (ov) { out_suspect_part[part_id] = 1; return; }

    for (i32 wi = 0; wi < n_win; ++wi) {
        i32 iv = (i32)in_whole_v[wi * total_pts + pt];
        i32 ic = (i32)in_whole_c[wi * total_pts + pt];
        bool bad = check_mode_window_unended(
            tg, vss, css, px, py, true, false, clip8_x0, clip8_y0, clip8_x1, clip8_y1,
            win_lo[wi], win_hi[wi], iv, ic, w_lo, w_hi, w_cnt,
            op_m_keys, op_m_lo, op_m_hi, op_m_mask, op_m_n, real_lo, real_hi, real_cnt, c8_hits, n_c8, ov
        );
        if (bad || ov) {
            out_suspect_part[part_id] = 1;
            return;
        }
    }

    // 2. Sight (cell=8)
    real_cnt = wid_v_cnt;
    for (i32 i = 0; i < wid_v_cnt; ++i) { real_lo[i] = wid_v_lo[i]; real_hi[i] = wid_v_hi[i]; }
    add_sheet_columns_to_real(
        sg, px, py, 4.0, 16, clip8_x0, clip8_y0, clip8_x1, clip8_y1,
        real_lo, real_hi, real_cnt, ov
    );
    if (!ov) collect_upright_walls(sg, px, py, 4.0, 2, clip8_x0, clip8_y0, clip8_x1, clip8_y1, w_lo, w_hi, w_cnt, ov);
    if (ov) { out_suspect_part[part_id] = 1; return; }

    for (i32 wi = 0; wi < n_win; ++wi) {
        i32 iv = (i32)in_sight_v[wi * total_pts + pt];
        bool bad = check_mode_window_unended(
            tg, vss, css, px, py, false, false, clip8_x0, clip8_y0, clip8_x1, clip8_y1,
            win_lo[wi], win_hi[wi], iv, 0, w_lo, w_hi, w_cnt,
            op_v_keys, op_v_lo, op_v_hi, op_v_mask, op_v_n, real_lo, real_hi, real_cnt, c8_hits, n_c8, ov
        );
        if (bad || ov) {
            out_suspect_part[part_id] = 1;
            return;
        }
    }

    // 3. Sight (cell=4, half-cell grid): last window only
    if (n_win > 0 && (2 * gi + sa < nx_half) && (2 * gj + sb < ny_half)) {
        real_cnt = wid_v_cnt;
        for (i32 i = 0; i < wid_v_cnt; ++i) { real_lo[i] = wid_v_lo[i]; real_hi[i] = wid_v_hi[i]; }
        add_sheet_columns_to_real(sg, px, py, 2.0, 16, box_x0, box_y0, box_x1, box_y1, real_lo, real_hi, real_cnt, ov);
        if (!ov) collect_upright_walls(sg, px, py, 2.0, 4, box_x0, box_y0, box_x1, box_y1, w_lo, w_hi, w_cnt, ov);
        if (ov) { out_suspect_part[part_id] = 1; return; }
        i32 wi = n_win - 1;
        i32 iv = (i32)in_sight_v[wi * total_pts + pt];
        bool bad = check_mode_window_unended(
            tg, vss, css, px, py, false, true, box_x0, box_y0, box_x1, box_y1,
            win_lo[wi], win_hi[wi], iv, 0, w_lo, w_hi, w_cnt,
            op_v_keys, op_v_lo, op_v_hi, op_v_mask, op_v_n, real_lo, real_hi, real_cnt, 0, 0, ov
        );
        if (bad || ov) {
            out_suspect_part[part_id] = 1;
            return;
        }
    }
}
"""
)
