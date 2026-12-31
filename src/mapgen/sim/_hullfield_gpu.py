"""GPU-accelerated hullfield rasterization, sorting, depth scanning, and layer scanning via JAX + Pallas-Triton.

Replaces per-part CPU NumPy `_vertical_hits_many`, `_depths`, and `_hit_order` + `_ranked` + `_scan_layers_np`
with 32-bit JAX / Pallas-Triton kernels using coarse power-of-four shape bucketing so XLA/Triton compiles only
a small fixed set of shapes.

All device arrays are strictly 32-bit or 8-bit (`int32`, `float32`, `uint8`, `bool_`) with zero
64-bit JAX requirement. Rays with `found > LAYERS` (<1% overflow) fall back cleanly to the
host `_fill_layers` / `_area_distance` / `_chosen` selector on just those rays for exact parity.
"""

from __future__ import annotations

import functools
import importlib
import os
from collections.abc import Sequence
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax.experimental import pallas as pl

from mapgen.sim._hullfield_build import (
    _EDGE,
    _HEIGHT_DIGITS,
    _SAME,
    _TIE,
    LAYERS,
    OPEN,
    STANCE_HEIGHTS,
    FieldHits,
    _area_distance,
    _fill_layers,
    _hit_order,
    _Hits,
    _store_kept,
)
from mapgen.sim.gpu_raytrace import JAX_DEVICE_LOCK, _pallas_triton_available

# Rays processed per Pallas-Triton program (power of 2; 1 lane per active ray).
PALLAS_SCAN_BLOCK: Final[int] = 128
# Candidate (triangle, cell) pairs processed per Pallas-Triton program.
PALLAS_RASTER_BLOCK: Final[int] = 128
# Coupled (H_cap, R_cap) ladder for `_sort_and_scan_gpu` so XLA/Triton compiles at most 5 binaries total.
_SCAN_LADDER: Final[tuple[tuple[int, int], ...]] = (
    (16384, 16384),
    (65536, 65536),
    (262144, 262144),
    (1048576, 524288),
    (4194304, 1048576),
)
# Coupled (T_cap, P_cap) ladder for `_raster_pairs_gpu` so XLA/Triton compiles at most 5 binaries total.
_RASTER_LADDER: Final[tuple[tuple[int, int], ...]] = (
    (4096, 16384),
    (16384, 65536),
    (65536, 262144),
    (262144, 1048576),
    (524288, 4194304),
)
_MIN_DEPTHS_PAD: Final[int] = 4096
# Minimum workload sizes before dispatching to GPU (smaller batches stay faster on CPU).
_GPU_SCAN_MIN_HITS: Final[int] = 4096
_GPU_RASTER_MIN_PAIRS: Final[int] = 4096
_GPU_DEPTHS_MIN_HITS: Final[int] = 4096
# Maximum total hits / pairs per GPU batch to keep VRAM bounded.
_MAX_BATCH_HITS: Final[int] = 1 << 22
_MAX_GPU_RASTER_PAIRS: Final[int] = 1 << 22
# Conservative float32 margins in the GPU rasterizer; near-edge / thin hits are refined in exact float64 on host.
_GPU_BARY_EPS: Final[float] = 1e-5
_GPU_THIN_EPS: Final[float] = 1e-4
# Sentinel ray id strictly greater than any real global ray id so padded hits sort to the end.
_SENTINEL_RAY: Final[int] = (1 << 30) - 1
# Safe signed int32 bound for quantized depth keys and face/step values.
_INT32_LIMIT: Final[int] = (1 << 30) - 1
_SIM_DEVICE_ENV: Final[str] = "MAPGEN_SIM_DEVICE"


def gpu_hullfield_available() -> bool:
    """Return ``True`` when the GPU Pallas-Triton hullfield path should be used."""
    if os.environ.get(_SIM_DEVICE_ENV, "").strip().lower() == "cpu":
        return False
    if bool(jax.config.jax_disable_jit):
        return False
    return _pallas_triton_available()


def _next_pow4(count: int, minimum: int) -> int:
    """Round ``count`` up to the next power of four, at least ``minimum``."""
    size = minimum
    while size < count:
        size <<= 2
    return size


def _any_lane_triton(mask: jax.Array) -> jax.Array:
    """Triton-safe reduction equivalent to ``jnp.any(mask)``."""
    return jnp.max(mask.astype(jnp.int32)) > jnp.int32(0)


def _scan_hit_step(
    state: tuple[jax.Array, ...],
    end: jax.Array,
    hit_refs: tuple[Any, Any, Any, Any, Any],
    load_fn: Any,
    consts: tuple[float, float, float],
) -> tuple[jax.Array, ...]:
    """Advance one Pallas-Triton layer-scan iteration across all lanes."""
    q_depth_ref, steps_ref, heights_ref, walk_ref, inner_ref = hit_refs
    open_f, min_h_f, same_f = consts
    (
        k,
        depth,
        ceiling,
        found,
        last_z,
        prev_q,
        prev_s,
        prev_inner,
        has_prev,
        kz0,
        kz1,
        kz2,
        kz3,
        kr0,
        kr1,
        kr2,
        kr3,
    ) = state
    zero_i, one_i = jnp.int32(0), jnp.int32(1)
    active = k < end
    safe_k = jnp.where(active, k, zero_i)

    q = load_fn(q_depth_ref.at[safe_k], mask=active, other=zero_i)
    s = load_fn(steps_ref.at[safe_k], mask=active, other=zero_i)
    h = load_fn(heights_ref.at[safe_k], mask=active, other=jnp.float32(0.0))
    w = load_fn(walk_ref.at[safe_k], mask=active, other=jnp.uint8(0)) != jnp.uint8(0)
    inn = load_fn(inner_ref.at[safe_k], mask=active, other=jnp.uint8(0)) != jnp.uint8(0)

    is_repeat = has_prev & (q == prev_q) & (s == prev_s) & (s != zero_i) & (~(inn | prev_inner))
    live = active & (~is_repeat)
    room = jnp.minimum(ceiling - h, jnp.float32(open_f))
    is_floor = (
        live
        & (s >= zero_i)
        & (depth == zero_i)
        & w
        & (room >= jnp.float32(min_h_f))
        & ((found == zero_i) | (last_z - h >= jnp.float32(same_f)))
    )

    kz0, kr0 = jnp.where(is_floor & (found == zero_i), h, kz0), jnp.where(is_floor & (found == zero_i), room, kr0)
    kz1, kr1 = jnp.where(is_floor & (found == one_i), h, kz1), jnp.where(is_floor & (found == one_i), room, kr1)
    s2, s3 = is_floor & (found == jnp.int32(2)), is_floor & (found == jnp.int32(3))
    kz2, kr2 = jnp.where(s2, h, kz2), jnp.where(s2, room, kr2)
    kz3, kr3 = jnp.where(s3, h, kz3), jnp.where(s3, room, kr3)

    found = jnp.where(is_floor, found + one_i, found)
    last_z = jnp.where(is_floor, h, last_z)
    zero_depth = depth == zero_i
    ceiling = jnp.where(live & (s == zero_i) & zero_depth, h, ceiling)
    depth = jnp.where(live, jnp.maximum(depth + s, zero_i), depth)
    ceiling = jnp.where(live & (s < zero_i) & (depth == zero_i), h, ceiling)

    return (
        jnp.where(active, k + one_i, k),
        depth,
        ceiling,
        found,
        last_z,
        jnp.where(active, q, prev_q),
        jnp.where(active, s, prev_s),
        jnp.where(active, inn, prev_inner),
        has_prev | active,
        kz0,
        kz1,
        kz2,
        kz3,
        kr0,
        kr1,
        kr2,
        kr3,
    )


def _make_scan_layers_pallas_kernel(num_rays: int) -> Any:
    """Create the fused Pallas-Triton layer-scan kernel for static ``num_rays``."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store
    consts = (float(OPEN), float(STANCE_HEIGHTS[-1]), float(_SAME))

    def kernel(  # noqa: PLR0917
        ray_starts_ref: Any,
        ray_ends_ref: Any,
        q_depth_ref: Any,
        steps_ref: Any,
        heights_ref: Any,
        walk_ref: Any,
        inner_ref: Any,
        out_found_ref: Any,
        out_z_ref: Any,
        out_room_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        r_idx = pid * jnp.int32(PALLAS_SCAN_BLOCK) + jnp.arange(0, PALLAS_SCAN_BLOCK, dtype=jnp.int32)
        in_bounds = r_idx < jnp.int32(num_rays)
        safe_r = jnp.minimum(r_idx, jnp.int32(num_rays - 1))

        zero_i = jnp.int32(0)
        start = load_fn(ray_starts_ref.at[safe_r], mask=in_bounds, other=zero_i)
        end = load_fn(ray_ends_ref.at[safe_r], mask=in_bounds, other=zero_i)
        zeros_i = jnp.zeros((PALLAS_SCAN_BLOCK,), dtype=jnp.int32)
        zeros_f = jnp.zeros((PALLAS_SCAN_BLOCK,), dtype=jnp.float32)
        zeros_b = jnp.zeros((PALLAS_SCAN_BLOCK,), dtype=jnp.bool_)
        inf_f = jnp.full((PALLAS_SCAN_BLOCK,), jnp.float32(jnp.inf), dtype=jnp.float32)
        hit_refs = (q_depth_ref, steps_ref, heights_ref, walk_ref, inner_ref)
        init_state = (
            start,
            zeros_i,
            inf_f,
            zeros_i,
            zeros_f,
            zeros_i,
            zeros_i,
            zeros_b,
            zeros_b,
            zeros_f,
            zeros_f,
            zeros_f,
            zeros_f,
            zeros_f,
            zeros_f,
            zeros_f,
            zeros_f,
        )
        final = jax.lax.while_loop(
            lambda st: _any_lane_triton(st[0] < end),
            lambda st: _scan_hit_step(st, end, hit_refs, load_fn, consts),
            init_state,
        )
        _, _, _, found, _, _, _, _, _, kz0, kz1, kz2, kz3, kr0, kr1, kr2, kr3 = final

        store_fn(out_found_ref.at[safe_r], found, mask=in_bounds)
        for slot, (kz, kr) in enumerate(((kz0, kr0), (kz1, kr1), (kz2, kr2), (kz3, kr3))):
            store_fn(out_z_ref.at[safe_r, slot], kz, mask=in_bounds)
            store_fn(out_room_ref.at[safe_r, slot], kr, mask=in_bounds)

    return kernel


@functools.partial(jax.jit, static_argnames=("num_rays_pad", "interpret"))
def _sort_and_scan_gpu(  # noqa: PLR0917
    g_ray: jax.Array,
    q_depth: jax.Array,
    steps: jax.Array,
    faces: jax.Array,
    heights: jax.Array,
    walk_u8: jax.Array,
    inner_u8: jax.Array,
    *,
    num_rays_pad: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort hits lexicographically on device, build CSR ray runs, and run the Pallas-Triton layer scan."""
    s_ray, s_q, s_step, _s_face, s_z, s_walk, s_inner = jax.lax.sort(
        (g_ray, q_depth, steps, faces, heights, walk_u8, inner_u8),
        num_keys=4,
    )
    h_pad = int(s_ray.shape[0])
    valid_hit = s_ray < jnp.int32(_SENTINEL_RAY)
    diff_prev = jnp.concatenate([jnp.ones((1,), dtype=jnp.bool_), s_ray[1:] != s_ray[:-1]])
    diff_next = jnp.concatenate([s_ray[1:] != s_ray[:-1], jnp.ones((1,), dtype=jnp.bool_)])
    is_start = valid_hit & diff_prev
    is_end = valid_hit & diff_next

    ray_starts = jnp.nonzero(is_start, size=num_rays_pad, fill_value=h_pad)[0].astype(jnp.int32)
    ray_ends = (jnp.nonzero(is_end, size=num_rays_pad, fill_value=h_pad - 1)[0] + jnp.int32(1)).astype(jnp.int32)
    ray_ids = jnp.where(
        ray_starts < jnp.int32(h_pad),
        s_ray[jnp.minimum(ray_starts, jnp.int32(h_pad - 1))],
        jnp.int32(-1),
    )

    num_blocks = (num_rays_pad + PALLAS_SCAN_BLOCK - 1) // PALLAS_SCAN_BLOCK
    compiler_params = (
        None
        if interpret or not _pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=4)
    )
    found, kept_z, kept_room = pl.pallas_call(
        _make_scan_layers_pallas_kernel(num_rays_pad),
        out_shape=(
            jax.ShapeDtypeStruct((num_rays_pad,), jnp.int32),
            jax.ShapeDtypeStruct((num_rays_pad, LAYERS), jnp.float32),
            jax.ShapeDtypeStruct((num_rays_pad, LAYERS), jnp.float32),
        ),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="hullfield_scan_layers_pallas",
    )(ray_starts, ray_ends, s_q, s_step, s_z, s_walk, s_inner)
    return ray_ids, found, kept_z, kept_room


def _fill_layers_cpu_fallback(
    p: FieldHits,
    floors: npt.NDArray[np.float32],
    free: npt.NDArray[np.float32],
    *,
    only_rays: npt.NDArray[np.int64] | None = None,
) -> None:
    """Fill `floors` and `free` for `p` (or only `only_rays`) using the reference CPU NumPy path."""
    if len(p.rays) == 0:
        return
    if only_rays is not None:
        mask = np.isin(p.rays, only_rays)
        if not mask.any():
            return
        rays = p.rays[mask]
        faces = p.faces[mask]
        heights = p.heights[mask]
        inner = np.zeros(len(rays), np.bool_) if p.inner is None else p.inner[mask]
        i, j = np.divmod(only_rays, p.ny)
        floors[i, j, :] = -np.inf
        free[i, j, :] = 0.0
    else:
        rays = p.rays
        faces = p.faces
        heights = p.heights
        inner = np.zeros(len(rays), np.bool_) if p.inner is None else p.inner
    order = _hit_order(rays, faces, p.crossing[faces], heights)
    _fill_layers(
        floors=floors,
        free=free,
        rays=rays[order],
        heights=heights[order],
        faces=faces[order],
        crossing=p.crossing,
        walkable=p.walkable,
        ny=p.ny,
        inner=inner[order],
        from_area=lambda ray, floor: _area_distance(p, ray, floor),
    )


def _prepare_part_inputs(
    p: FieldHits, ray_offset: int
) -> (
    tuple[
        npt.NDArray[np.int32],
        npt.NDArray[np.int32],
        npt.NDArray[np.int32],
        npt.NDArray[np.int32],
        npt.NDArray[np.float32],
        npt.NDArray[np.uint8],
        npt.NDArray[np.uint8],
    ]
    | None
):
    """Pack one `FieldHits` into 32-bit/8-bit device arrays, or return ``None`` if host fallback is needed."""
    n_hits = len(p.rays)
    if n_hits == 0:
        return None
    if not np.isfinite(p.heights).all():
        return None
    depth = -np.round(p.heights, _TIE) + 0.0
    q_f = np.rint(depth * (10**_TIE))
    if float(np.abs(q_f).max()) > _INT32_LIMIT:
        return None
    steps = p.crossing[p.faces]
    if int(np.abs(steps).max()) > _INT32_LIMIT or int(p.faces.max()) > _INT32_LIMIT:
        return None
    g_ray = (p.rays + ray_offset).astype(np.int32)
    q_depth = q_f.astype(np.int32)
    steps_i32 = steps.astype(np.int32)
    faces_i32 = p.faces.astype(np.int32)
    heights_f32 = p.heights.astype(np.float32)
    walk_u8 = p.walkable[p.faces].astype(np.uint8)
    inner_u8 = np.zeros(n_hits, np.uint8) if p.inner is None else p.inner.astype(np.uint8)
    return g_ray, q_depth, steps_i32, faces_i32, heights_f32, walk_u8, inner_u8


def _select_coupled_caps(
    a: int, b: int, ladder: tuple[tuple[int, int], ...], *, small: tuple[int, int] | None = None
) -> tuple[int, int]:
    """Pick the smallest coupled ``(cap_a, cap_b)`` from ``ladder`` fitting ``(a, b)``."""
    if small is not None and a <= small[0] and b <= small[1]:
        return small
    for cap_a, cap_b in ladder:
        if a <= cap_a and b <= cap_b:
            return cap_a, cap_b
    return _next_pow4(a, ladder[-1][0]), _next_pow4(b, ladder[-1][1])


def _pack_and_pad_chunk(
    packed: Sequence[tuple[npt.NDArray[Any], ...]],
    h_cap: int,
) -> tuple[tuple[npt.NDArray[Any], ...], int]:
    """Concatenate packed hit tuples and pad to ``h_cap``."""
    arrays = [np.concatenate([item[k] for item in packed]) for k in range(7)]
    n_hits = len(arrays[0])
    pad_n = h_cap - n_hits
    if pad_n > 0:
        arrays[0] = np.pad(arrays[0], (0, pad_n), constant_values=_SENTINEL_RAY)
        for k in range(1, 7):
            arrays[k] = np.pad(arrays[k], (0, pad_n))
    return tuple(arrays), n_hits


def _run_gpu_chunk(
    chunk_parts: Sequence[tuple[int, FieldHits]],
    out_floors: list[npt.NDArray[np.float32]],
    out_free: list[npt.NDArray[np.float32]],
    *,
    interpret: bool,
) -> None:
    """Execute one memory-bounded batch of `FieldHits` on GPU and scatter results into `out_floors`/`out_free`."""
    gpu_indices: list[int] = []
    gpu_parts: list[FieldHits] = []
    ray_offsets: list[int] = []
    packed: list[tuple[npt.NDArray[Any], ...]] = []
    total_cells = 0

    for idx, p in chunk_parts:
        cells = p.nx * p.ny
        if len(p.rays) == 0:
            continue
        prep = None if total_cells + cells >= _SENTINEL_RAY else _prepare_part_inputs(p, total_cells)
        if prep is None:
            _fill_layers_cpu_fallback(p, out_floors[idx], out_free[idx])
            continue
        gpu_indices.append(idx)
        gpu_parts.append(p)
        ray_offsets.append(total_cells)
        packed.append(prep)
        total_cells += cells

    if not gpu_parts:
        return

    total_hits = sum(len(item[0]) for item in packed)
    if not interpret and total_hits < _GPU_SCAN_MIN_HITS:
        for idx, p in zip(gpu_indices, gpu_parts, strict=True):
            _fill_layers_cpu_fallback(p, out_floors[idx], out_free[idx])
        return

    h_cap, num_rays_pad = _select_coupled_caps(
        total_hits,
        min(total_cells, total_hits),
        _SCAN_LADDER,
        small=(1024, 1024) if interpret else None,
    )
    padded_inputs, _ = _pack_and_pad_chunk(packed, h_cap)
    with JAX_DEVICE_LOCK:
        dev_in = jax.device_put(padded_inputs)
        ray_ids_d, found_d, kept_z_d, kept_room_d = _sort_and_scan_gpu(
            *dev_in, num_rays_pad=num_rays_pad, interpret=interpret
        )
        ray_ids_np = np.asarray(ray_ids_d, dtype=np.int64)
        found_np = np.asarray(found_d, dtype=np.int64)
        kept_z_np = np.asarray(kept_z_d, dtype=np.float64)
        kept_room_np = np.asarray(kept_room_d, dtype=np.float64)

    valid = ray_ids_np >= 0
    if not valid.any():
        return
    ray_ids_v, found_v = ray_ids_np[valid], found_np[valid]
    kept_z_v, kept_room_v = kept_z_np[valid], kept_room_np[valid]
    owner = np.searchsorted(np.asarray(ray_offsets, dtype=np.int64), ray_ids_v, side="right") - 1
    for local_k, (idx, p) in enumerate(zip(gpu_indices, gpu_parts, strict=True)):
        sel = np.flatnonzero(owner == local_k)
        if len(sel) == 0:
            continue
        local_rays = ray_ids_v[sel] - ray_offsets[local_k]
        local_found = found_v[sel]
        _store_kept(
            floors=out_floors[idx],
            free=out_free[idx],
            ray_ids=local_rays,
            ny=p.ny,
            found=local_found,
            kept_z=kept_z_v[sel],
            kept_room=kept_room_v[sel],
        )
        over = np.flatnonzero(local_found > LAYERS)
        if len(over):
            _fill_layers_cpu_fallback(p, out_floors[idx], out_free[idx], only_rays=local_rays[over])


def fill_layers_batch_gpu(
    parts: Sequence[FieldHits],
    *,
    interpret: bool = False,
) -> list[tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]]:
    """Compute ``(floors, free)`` for every `FieldHits` in `parts` via batched GPU sort + Pallas-Triton scan."""
    out_floors = [np.full((p.nx, p.ny, LAYERS), -np.inf, np.float32) for p in parts]
    out_free = [np.zeros((p.nx, p.ny, LAYERS), np.float32) for p in parts]
    chunk: list[tuple[int, FieldHits]] = []
    chunk_hits = 0
    for idx, p in enumerate(parts):
        n = len(p.rays)
        if n == 0:
            continue
        if chunk and chunk_hits + n > _MAX_BATCH_HITS:
            _run_gpu_chunk(chunk, out_floors, out_free, interpret=interpret)
            chunk = []
            chunk_hits = 0
        chunk.append((idx, p))
        chunk_hits += n
    if chunk:
        _run_gpu_chunk(chunk, out_floors, out_free, interpret=interpret)
    return list(zip(out_floors, out_free, strict=True))


def _eval_vertical_hit(  # noqa: PLR0917
    px: jax.Array,
    py: jax.Array,
    ax: jax.Array,
    ay: jax.Array,
    uvx: jax.Array,
    uvy: jax.Array,
    vvx: jax.Array,
    vvy: jax.Array,
    dz_ca: jax.Array,
    dz_ba: jax.Array,
    thin: jax.Array,
    tlo_x: jax.Array,
    thi_x: jax.Array,
    tlo_y: jax.Array,
    thi_y: jax.Array,
    active: jax.Array,
    edge_f: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate barycentric hit, thin-face AABB fallback, flags, and height delta for a block of pairs."""
    v2x, v2y = px - ax, py - ay
    u = v2x * uvx + v2y * uvy
    v = v2x * vvx + v2y * vvy
    uv = u + v
    bary_eps = jnp.float32(_GPU_BARY_EPS)
    neg_bary_eps = jnp.float32(-_GPU_BARY_EPS)
    one_plus_bary_eps = jnp.float32(1.0 + _GPU_BARY_EPS)
    one_minus_bary_eps = jnp.float32(1.0 - _GPU_BARY_EPS)
    thin_eps = jnp.float32(_GPU_THIN_EPS)
    bary_hit = (u >= neg_bary_eps) & (v >= neg_bary_eps) & (uv <= one_plus_bary_eps)
    thin_hit = (
        thin
        & (~bary_hit)
        & (px >= tlo_x - thin_eps)
        & (px <= thi_x + thin_eps)
        & (py >= tlo_y - thin_eps)
        & (py <= thi_y + thin_eps)
    )
    hit = active & (bary_hit | thin_hit)
    within = (~thin) & (u > jnp.float32(edge_f)) & (v > jnp.float32(edge_f)) & (uv < jnp.float32(1.0 - edge_f))
    needs_refine = hit & (thin_hit | (u <= bary_eps) | (v <= bary_eps) | (uv >= one_minus_bary_eps))
    flags = within.astype(jnp.uint8) | (needs_refine.astype(jnp.uint8) * jnp.uint8(2))
    return hit.astype(jnp.uint8), flags, u * dz_ca + v * dz_ba


def _make_vertical_hits_pallas_kernel(num_pairs: int) -> Any:
    """Create the Pallas-Triton vertical ray-triangle rasterization kernel for static ``num_pairs``."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store
    edge_f = float(_EDGE)

    def kernel(  # noqa: PLR0917
        local_tri_ref: Any,
        tri_starts_ref: Any,
        tri_lo0_ref: Any,
        tri_lo1_ref: Any,
        tri_w_ref: Any,
        tri_rows_ref: Any,
        tri_ax_ref: Any,
        tri_ay_ref: Any,
        tri_uvx_ref: Any,
        tri_uvy_ref: Any,
        tri_vvx_ref: Any,
        tri_vvy_ref: Any,
        tri_dz_ca_ref: Any,
        tri_dz_ba_ref: Any,
        tri_thin_ref: Any,
        tri_tlo_x_ref: Any,
        tri_thi_x_ref: Any,
        tri_tlo_y_ref: Any,
        tri_thi_y_ref: Any,
        out_hit_ref: Any,
        out_flags_ref: Any,
        out_cell_ref: Any,
        out_tri_ref: Any,
        out_dz_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        p = pid * jnp.int32(PALLAS_RASTER_BLOCK) + jnp.arange(0, PALLAS_RASTER_BLOCK, dtype=jnp.int32)
        in_bounds = p < jnp.int32(num_pairs)
        safe_p = jnp.minimum(p, jnp.int32(num_pairs - 1))
        t = load_fn(local_tri_ref.at[safe_p], mask=in_bounds, other=jnp.int32(-1))
        active = in_bounds & (t >= jnp.int32(0))
        safe_t = jnp.maximum(t, jnp.int32(0))

        zero_i, one_i, zero_f = jnp.int32(0), jnp.int32(1), jnp.float32(0.0)
        start = load_fn(tri_starts_ref.at[safe_t], mask=active, other=zero_i)
        lo0 = load_fn(tri_lo0_ref.at[safe_t], mask=active, other=zero_i)
        lo1 = load_fn(tri_lo1_ref.at[safe_t], mask=active, other=zero_i)
        w = load_fn(tri_w_ref.at[safe_t], mask=active, other=one_i)
        rows = load_fn(tri_rows_ref.at[safe_t], mask=active, other=one_i)
        ax = load_fn(tri_ax_ref.at[safe_t], mask=active, other=zero_f)
        ay = load_fn(tri_ay_ref.at[safe_t], mask=active, other=zero_f)
        uvx = load_fn(tri_uvx_ref.at[safe_t], mask=active, other=zero_f)
        uvy = load_fn(tri_uvy_ref.at[safe_t], mask=active, other=zero_f)
        vvx = load_fn(tri_vvx_ref.at[safe_t], mask=active, other=zero_f)
        vvy = load_fn(tri_vvy_ref.at[safe_t], mask=active, other=zero_f)
        dz_ca = load_fn(tri_dz_ca_ref.at[safe_t], mask=active, other=zero_f)
        dz_ba = load_fn(tri_dz_ba_ref.at[safe_t], mask=active, other=zero_f)
        thin = load_fn(tri_thin_ref.at[safe_t], mask=active, other=jnp.uint8(0)) != jnp.uint8(0)
        tlo_x = load_fn(tri_tlo_x_ref.at[safe_t], mask=active, other=zero_f)
        thi_x = load_fn(tri_thi_x_ref.at[safe_t], mask=active, other=zero_f)
        tlo_y = load_fn(tri_tlo_y_ref.at[safe_t], mask=active, other=zero_f)
        thi_y = load_fn(tri_thi_y_ref.at[safe_t], mask=active, other=zero_f)

        off = jnp.where(active, p - start, zero_i)
        q = off // w
        i, j = lo0 + q, lo1 + (off - q * w)
        hit_u8, flags, dz = _eval_vertical_hit(
            i.astype(jnp.float32),
            j.astype(jnp.float32),
            ax,
            ay,
            uvx,
            uvy,
            vvx,
            vvy,
            dz_ca,
            dz_ba,
            thin,
            tlo_x,
            thi_x,
            tlo_y,
            thi_y,
            active,
            edge_f,
        )
        store_fn(out_hit_ref.at[safe_p], hit_u8, mask=in_bounds)
        store_fn(out_flags_ref.at[safe_p], flags, mask=in_bounds)
        store_fn(out_cell_ref.at[safe_p], i * rows + j, mask=in_bounds)
        store_fn(out_tri_ref.at[safe_p], safe_t, mask=in_bounds)
        store_fn(out_dz_ref.at[safe_p], dz, mask=in_bounds)

    return kernel


@functools.partial(jax.jit, static_argnames=("num_pairs_pad", "interpret"))
def _raster_pairs_gpu(  # noqa: PLR0917
    tri_ends: jax.Array,
    tri_starts: jax.Array,
    tri_lo0: jax.Array,
    tri_lo1: jax.Array,
    tri_w: jax.Array,
    tri_rows: jax.Array,
    tri_ax: jax.Array,
    tri_ay: jax.Array,
    tri_uvx: jax.Array,
    tri_uvy: jax.Array,
    tri_vvx: jax.Array,
    tri_vvy: jax.Array,
    tri_dz_ca: jax.Array,
    tri_dz_ba: jax.Array,
    tri_thin: jax.Array,
    tri_tlo_x: jax.Array,
    tri_thi_x: jax.Array,
    tri_tlo_y: jax.Array,
    tri_thi_y: jax.Array,
    total_pairs: jax.Array,
    *,
    num_pairs_pad: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Expand triangle-cell pairs on GPU, evaluate hits via Pallas-Triton, and compact actual hits."""
    p_idx = jnp.arange(num_pairs_pad, dtype=jnp.int32)
    raw_t = jnp.searchsorted(tri_ends, p_idx, side="right").astype(jnp.int32)
    local_tri = jnp.where(
        p_idx < total_pairs,
        jnp.minimum(raw_t, jnp.int32(tri_ends.shape[0] - 1)),
        jnp.int32(-1),
    )
    num_blocks = (num_pairs_pad + PALLAS_RASTER_BLOCK - 1) // PALLAS_RASTER_BLOCK
    compiler_params = (
        None
        if interpret or not _pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=4)
    )
    out_hit, out_flags, out_cell, out_tri, out_dz = pl.pallas_call(
        _make_vertical_hits_pallas_kernel(num_pairs_pad),
        out_shape=(
            jax.ShapeDtypeStruct((num_pairs_pad,), jnp.uint8),
            jax.ShapeDtypeStruct((num_pairs_pad,), jnp.uint8),
            jax.ShapeDtypeStruct((num_pairs_pad,), jnp.int32),
            jax.ShapeDtypeStruct((num_pairs_pad,), jnp.int32),
            jax.ShapeDtypeStruct((num_pairs_pad,), jnp.float32),
        ),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="hullfield_vertical_hits_pallas",
    )(
        local_tri,
        tri_starts,
        tri_lo0,
        tri_lo1,
        tri_w,
        tri_rows,
        tri_ax,
        tri_ay,
        tri_uvx,
        tri_uvy,
        tri_vvx,
        tri_vvy,
        tri_dz_ca,
        tri_dz_ba,
        tri_thin,
        tri_tlo_x,
        tri_thi_x,
        tri_tlo_y,
        tri_thi_y,
    )
    hit_bool = out_hit != jnp.uint8(0)
    hit_i32 = hit_bool.astype(jnp.int32)
    pos = jnp.cumsum(hit_i32) - jnp.int32(1)
    n_hits = jnp.sum(hit_i32, dtype=jnp.int32)
    dst = jnp.where(hit_bool, pos, jnp.int32(num_pairs_pad))
    c_cell = jnp.zeros((num_pairs_pad,), dtype=jnp.int32).at[dst].set(out_cell, mode="drop")
    c_tri = jnp.zeros((num_pairs_pad,), dtype=jnp.int32).at[dst].set(out_tri, mode="drop")
    c_dz = jnp.zeros((num_pairs_pad,), dtype=jnp.float32).at[dst].set(out_dz, mode="drop")
    c_flags = jnp.zeros((num_pairs_pad,), dtype=jnp.uint8).at[dst].set(out_flags, mode="drop")
    return n_hits, c_cell, c_tri, c_dz, c_flags


def _pad_1d(arr: npt.NDArray[Any], target: int, value: int | float = 0) -> npt.NDArray[Any]:
    pad = target - len(arr)
    return arr if pad <= 0 else np.pad(arr, (0, pad), constant_values=value)


def _refine_vertical_hits_f64(
    *,
    rf: npt.NDArray[np.int64],
    part: npt.NDArray[np.int64],
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    c: npt.NDArray[np.float64],
    v0x: npt.NDArray[np.float64],
    v0y: npt.NDArray[np.float64],
    v1x: npt.NDArray[np.float64],
    v1y: npt.NDArray[np.float64],
    den_tri: npt.NDArray[np.float64],
    low: npt.NDArray[np.float64],
    high: npt.NDArray[np.float64],
    thin_margin: npt.NDArray[np.float64],
    part_thin: npt.NDArray[np.bool_],
    part_box0: npt.NDArray[np.float64],
    part_box1: npt.NDArray[np.float64],
    part_rows: npt.NDArray[np.int64],
    cell_f: float,
    h_cell: npt.NDArray[np.int64],
    h_local: npt.NDArray[np.int64],
    h_z: npt.NDArray[np.float64],
    h_within: npt.NDArray[np.bool_],
) -> _Hits | None:
    """Refine near-edge and thin-face GPU candidate hits in exact float64."""
    rf_loc = h_local[rf]
    rf_owner = part[rf_loc]
    rf_i, rf_j = np.divmod(h_cell[rf], part_rows[rf_loc])
    rf_px, rf_py = part_box0[rf_loc] + rf_i * cell_f, part_box1[rf_loc] + rf_j * cell_f
    rf_v2x, rf_v2y = rf_px - a[rf_loc, 0], rf_py - a[rf_loc, 1]
    rf_den = den_tri[rf_loc]
    rf_u = (rf_v2x * v1y[rf_loc] - v1x[rf_loc] * rf_v2y) / rf_den
    rf_v = (v0x[rf_loc] * rf_v2y - rf_v2x * v0y[rf_loc]) / rf_den
    rf_hit = (rf_u >= -1e-9) & (rf_v >= -1e-9) & (rf_u + rf_v <= 1.0 + 1e-9)
    if np.any(part_thin[rf_loc]):
        tf = np.flatnonzero(part_thin[rf_loc] & ~rf_hit)
        if len(tf):
            tf_owner = rf_owner[tf]
            tf_px, tf_py = rf_px[tf], rf_py[tf]
            inside = (tf_px >= low[tf_owner, 0] - thin_margin[tf_owner, 0]) & (
                tf_px <= high[tf_owner, 0] + thin_margin[tf_owner, 0]
            )
            inside &= (tf_py >= low[tf_owner, 1] - thin_margin[tf_owner, 1]) & (
                tf_py <= high[tf_owner, 1] + thin_margin[tf_owner, 1]
            )
            rf_hit[tf[inside]] = True
    h_within[rf] = (~part_thin[rf_loc]) & (rf_u > _EDGE) & (rf_v > _EDGE) & (rf_u + rf_v < 1.0 - _EDGE)
    h_z[rf] = a[rf_loc, 2] + rf_u * (c[rf_loc, 2] - a[rf_loc, 2]) + rf_v * (b[rf_loc, 2] - a[rf_loc, 2])
    if not np.all(rf_hit):
        keep = np.ones(len(h_cell), dtype=np.bool_)
        keep[rf[~rf_hit]] = False
        if not np.any(keep):
            return None
        h_cell, h_local, h_z, h_within = h_cell[keep], h_local[keep], h_z[keep], h_within[keep]
    return h_cell, part[h_local], np.round(h_z, _HEIGHT_DIGITS), h_within


def vertical_hits_chunk_gpu(
    part: npt.NDArray[np.int64],
    *,
    tri: npt.NDArray[np.float64],
    low: npt.NDArray[np.float64],
    high: npt.NDArray[np.float64],
    thin_margin: npt.NDArray[np.float64],
    thin_face: npt.NDArray[np.bool_],
    lo: npt.NDArray[np.int64],
    width: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    box: npt.NDArray[np.float64],
    rows_i64: npt.NDArray[np.int64],
    cell_f: float,
    interpret: bool = False,
) -> tuple[bool, _Hits | None]:
    """GPU Pallas-Triton equivalent of `_hits_chunk_np`.

    Returns ``(handled, hits)``. When ``handled`` is ``False`` (e.g. pairs exceed int32/VRAM bounds),
    the caller should fall back to `_hits_chunk_np`.
    """
    part_counts = counts[part]
    part_tri = tri[part]
    a, b, c = part_tri[:, 0, :], part_tri[:, 1, :], part_tri[:, 2, :]
    v0x, v0y = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    v1x, v1y = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    den_tri = v0x * v1y - v1x * v0y
    ok_tri = np.abs(den_tri) > 1e-9
    if not np.any(ok_tri):
        return True, None
    if not np.all(ok_tri):
        part, part_counts = part[ok_tri], part_counts[ok_tri]
        a, b, c = a[ok_tri], b[ok_tri], c[ok_tri]
        v0x, v0y, v1x, v1y, den_tri = v0x[ok_tri], v0y[ok_tri], v1x[ok_tri], v1y[ok_tri], den_tri[ok_tri]

    total_pairs = int(part_counts.sum())
    if total_pairs == 0:
        return True, None
    part_lo0, part_lo1 = np.ascontiguousarray(lo[part, 0]), np.ascontiguousarray(lo[part, 1])
    part_w, part_rows = np.ascontiguousarray(width[part]), np.ascontiguousarray(rows_i64[part])
    max_i = int((part_lo0 + (part_counts + part_w - 1) // part_w).max())
    if (
        total_pairs > _MAX_GPU_RASTER_PAIRS
        or max_i * int(part_rows.max()) + int((part_lo1 + part_w).max()) >= _INT32_LIMIT
    ):
        return False, None

    part_box0, part_box1 = np.ascontiguousarray(box[part, 0]), np.ascontiguousarray(box[part, 1])
    part_thin = np.ascontiguousarray(thin_face[part])
    ends_i64 = np.cumsum(part_counts)
    inv_cell, scale = 1.0 / cell_f, cell_f / den_tri
    num_tris_pad, num_pairs_pad = _select_coupled_caps(
        len(part),
        total_pairs,
        _RASTER_LADDER,
        small=(256, 4096) if interpret else None,
    )
    host_inputs = (
        _pad_1d(ends_i64.astype(np.int32), num_tris_pad, total_pairs),
        _pad_1d((ends_i64 - part_counts).astype(np.int32), num_tris_pad, 0),
        _pad_1d(part_lo0.astype(np.int32), num_tris_pad, 0),
        _pad_1d(part_lo1.astype(np.int32), num_tris_pad, 0),
        _pad_1d(part_w.astype(np.int32), num_tris_pad, 1),
        _pad_1d(part_rows.astype(np.int32), num_tris_pad, 1),
        _pad_1d(((a[:, 0] - part_box0) * inv_cell).astype(np.float32), num_tris_pad, 0.0),
        _pad_1d(((a[:, 1] - part_box1) * inv_cell).astype(np.float32), num_tris_pad, 0.0),
        _pad_1d((v1y * scale).astype(np.float32), num_tris_pad, 0.0),
        _pad_1d((-v1x * scale).astype(np.float32), num_tris_pad, 0.0),
        _pad_1d((-v0y * scale).astype(np.float32), num_tris_pad, 0.0),
        _pad_1d((v0x * scale).astype(np.float32), num_tris_pad, 0.0),
        _pad_1d((c[:, 2] - a[:, 2]).astype(np.float32), num_tris_pad, 0.0),
        _pad_1d((b[:, 2] - a[:, 2]).astype(np.float32), num_tris_pad, 0.0),
        _pad_1d(part_thin.astype(np.uint8), num_tris_pad, 0),
        _pad_1d(((low[part, 0] - thin_margin[part, 0] - part_box0) * inv_cell).astype(np.float32), num_tris_pad, 0.0),
        _pad_1d(((high[part, 0] + thin_margin[part, 0] - part_box0) * inv_cell).astype(np.float32), num_tris_pad, 0.0),
        _pad_1d(((low[part, 1] - thin_margin[part, 1] - part_box1) * inv_cell).astype(np.float32), num_tris_pad, 0.0),
        _pad_1d(((high[part, 1] + thin_margin[part, 1] - part_box1) * inv_cell).astype(np.float32), num_tris_pad, 0.0),
        np.int32(total_pairs),
    )

    with JAX_DEVICE_LOCK:
        dev_in = jax.device_put(host_inputs)
        n_hits_d, c_cell_d, c_tri_d, c_dz_d, c_flags_d = _raster_pairs_gpu(
            *dev_in, num_pairs_pad=num_pairs_pad, interpret=interpret
        )
        n_hits = int(n_hits_d)
        if n_hits == 0:
            return True, None
        h_cell = np.asarray(c_cell_d[:n_hits], dtype=np.int64)
        h_local = np.asarray(c_tri_d[:n_hits], dtype=np.int64)
        h_dz = np.asarray(c_dz_d[:n_hits], dtype=np.float64)
        h_flags = np.asarray(c_flags_d[:n_hits], dtype=np.uint8)

    h_within, h_z = (h_flags & 1) != 0, a[h_local, 2] + h_dz
    rf = np.flatnonzero((h_flags & 2) != 0)
    if len(rf):
        return True, _refine_vertical_hits_f64(
            rf=rf,
            part=part,
            a=a,
            b=b,
            c=c,
            v0x=v0x,
            v0y=v0y,
            v1x=v1x,
            v1y=v1y,
            den_tri=den_tri,
            low=low,
            high=high,
            thin_margin=thin_margin,
            part_thin=part_thin,
            part_box0=part_box0,
            part_box1=part_box1,
            part_rows=part_rows,
            cell_f=cell_f,
            h_cell=h_cell,
            h_local=h_local,
            h_z=h_z,
            h_within=h_within,
        )
    return True, (h_cell, part[h_local], np.round(h_z, _HEIGHT_DIGITS), h_within)


@jax.jit
def _sort_and_depths_gpu(  # noqa: PLR0917
    rays: jax.Array,
    q_depth: jax.Array,
    steps: jax.Array,
    faces: jax.Array,
    inner_u8: jax.Array,
    orig_idx: jax.Array,
    start_vals: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort hits lexicographically on device and run segmented prefix sums for `_depths`."""
    s_ray, s_q, s_step, _s_face, s_inner_u8, s_idx, s_start = jax.lax.sort(
        (rays, q_depth, steps, faces, inner_u8, orig_idx, start_vals),
        num_keys=4,
    )
    same_ray = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), s_ray[1:] == s_ray[:-1]])
    s_inner = s_inner_u8 != jnp.uint8(0)
    prev_q = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), s_q[:-1]])
    prev_s = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), s_step[:-1]])
    prev_inner = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), s_inner[:-1]])
    is_repeat = same_ray & (s_q == prev_q) & (s_step == prev_s) & (s_step != jnp.int32(0)) & (~(s_inner | prev_inner))
    eff_step = jnp.where(is_repeat, jnp.int32(0), s_step)

    is_first = ~same_ray
    seg_id = jnp.cumsum(is_first.astype(jnp.int32)) - jnp.int32(1)
    step_init = jnp.where(is_first, eff_step + s_start, eff_step)

    def seg_add(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b[0], jnp.where(a[0] == b[0], a[1] + b[1], b[1])

    def seg_min(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b[0], jnp.where(a[0] == b[0], jnp.minimum(a[1], b[1]), b[1])

    _, total = jax.lax.associative_scan(seg_add, (seg_id, step_init))
    _, lowest = jax.lax.associative_scan(seg_min, (seg_id, jnp.minimum(total, jnp.int32(0))))
    depth = total - lowest
    before = jnp.where(is_first, s_start, jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), depth[:-1]]))
    extra = depth - before - eff_step
    return s_ray, s_idx, depth, extra


def depths_gpu(
    hits: FieldHits,
    some: npt.NDArray[np.int64],
    start: npt.NDArray[np.int64] | None = None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]] | None:
    """GPU-accelerated `_depths` via 32-bit `jax.lax.sort` and segmented `associative_scan`.

    Returns ``None`` if inputs exceed 32-bit device bounds so the caller can fall back to CPU `_depths`.
    """
    n = len(some)
    if n == 0:
        empty_i = np.zeros(0, np.int64)
        return empty_i, np.zeros(0, np.float64), empty_i, empty_i
    rays_sel = hits.rays[some]
    faces_sel = hits.faces[some]
    heights_sel = hits.heights[some]
    if (
        not np.isfinite(heights_sel).all()
        or int(rays_sel.max()) >= _SENTINEL_RAY
        or int(faces_sel.max()) > _INT32_LIMIT
    ):
        return None
    q_f = np.rint((-np.round(heights_sel, _TIE) + 0.0) * (10**_TIE))
    steps_sel = hits.crossing[faces_sel]
    start_raw = None if start is None else start[rays_sel]
    if (
        float(np.abs(q_f).max()) > _INT32_LIMIT
        or int(np.abs(steps_sel).max()) > _INT32_LIMIT
        or (start_raw is not None and int(np.abs(start_raw).max()) > _INT32_LIMIT)
    ):
        return None
    start_sel = np.zeros(n, np.int32) if start_raw is None else start_raw.astype(np.int32)

    n_pad = _next_pow4(n, _MIN_DEPTHS_PAD)
    host_inputs = (
        _pad_1d(rays_sel.astype(np.int32), n_pad, _SENTINEL_RAY),
        _pad_1d(q_f.astype(np.int32), n_pad, 0),
        _pad_1d(steps_sel.astype(np.int32), n_pad, 0),
        _pad_1d(faces_sel.astype(np.int32), n_pad, 0),
        _pad_1d(np.zeros(n, np.uint8) if hits.inner is None else hits.inner[some].astype(np.uint8), n_pad, 0),
        _pad_1d(np.arange(n, dtype=np.int32), n_pad, 0),
        _pad_1d(start_sel, n_pad, 0),
    )
    with JAX_DEVICE_LOCK:
        dev_in = jax.device_put(host_inputs)
        s_ray_d, s_idx_d, depth_d, extra_d = _sort_and_depths_gpu(*dev_in)
        rays_out = np.asarray(s_ray_d[:n], dtype=np.int64)
        idx_out = np.asarray(s_idx_d[:n], dtype=np.int64)
        depth_out = np.asarray(depth_d[:n], dtype=np.int64)
        extra_out = np.asarray(extra_d[:n], dtype=np.int64)
    return rays_out, heights_sel[idx_out], depth_out, extra_out


__all__ = [
    "PALLAS_RASTER_BLOCK",
    "PALLAS_SCAN_BLOCK",
    "_GPU_DEPTHS_MIN_HITS",
    "_GPU_RASTER_MIN_PAIRS",
    "depths_gpu",
    "fill_layers_batch_gpu",
    "gpu_hullfield_available",
    "vertical_hits_chunk_gpu",
]
