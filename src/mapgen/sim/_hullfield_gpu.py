"""GPU-accelerated batched hullfield hit sorting and layer scanning via JAX + Pallas-Triton.

Replaces per-part CPU NumPy `_hit_order` + `_ranked` + `_scan_layers_np` with a single batched
32-bit JAX sort (`jax.lax.sort`), CSR ray-run compaction, and a fused Pallas-Triton kernel
(1 lane per active ray, block size 128) that scans each ray's hits in registers.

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
    _SAME,
    _TIE,
    LAYERS,
    OPEN,
    STANCE_HEIGHTS,
    FieldHits,
    _area_distance,
    _fill_layers,
    _hit_order,
    _store_kept,
)
from mapgen.sim.gpu_raytrace import JAX_DEVICE_LOCK, _pallas_triton_available

# Rays processed per Pallas-Triton program (power of 2; 1 lane per active ray).
PALLAS_SCAN_BLOCK: Final[int] = 128
# Minimum power-of-two padded hit count so XLA compiles only a small set of static shapes.
_MIN_HITS_PAD: Final[int] = 1024
# Maximum total hits per GPU batch to keep VRAM bounded.
_MAX_BATCH_HITS: Final[int] = 1 << 22
# Sentinel ray id strictly greater than any real global ray id so padded hits sort to the end.
_SENTINEL_RAY: Final[int] = (1 << 30) - 1
# Safe signed int32 bound for quantized depth keys and face/step values.
_INT32_LIMIT: Final[int] = (1 << 30) - 1
_SIM_DEVICE_ENV: Final[str] = "MAPGEN_SIM_DEVICE"


def gpu_hullfield_available() -> bool:
    """Return ``True`` when the GPU Pallas-Triton hullfield layer-scan path should be used."""
    if os.environ.get(_SIM_DEVICE_ENV, "").strip().lower() == "cpu":
        return False
    if bool(jax.config.jax_disable_jit):
        return False
    return _pallas_triton_available()


def _next_pow2(count: int, minimum: int) -> int:
    """Round ``count`` up to the next power of two, at least ``minimum``."""
    return max(minimum, 1 << max(count - 1, 0).bit_length())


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


def _pack_and_pad_chunk(
    packed: Sequence[tuple[npt.NDArray[Any], ...]],
) -> tuple[tuple[npt.NDArray[Any], ...], int]:
    """Concatenate packed hit tuples and pad to the next power-of-two length."""
    arrays = [np.concatenate([item[k] for item in packed]) for k in range(7)]
    n_hits = len(arrays[0])
    pad_n = _next_pow2(n_hits, _MIN_HITS_PAD) - n_hits
    if pad_n:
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

    padded_inputs, n_hits = _pack_and_pad_chunk(packed)
    num_rays_pad = _next_pow2(min(total_cells, n_hits), PALLAS_SCAN_BLOCK)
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


__all__ = [
    "PALLAS_SCAN_BLOCK",
    "fill_layers_batch_gpu",
    "gpu_hullfield_available",
]
