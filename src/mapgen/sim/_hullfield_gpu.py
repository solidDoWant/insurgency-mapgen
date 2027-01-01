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
    _EDGE_GAP,
    _HEIGHT_DIGITS,
    _SAME,
    _TIE,
    LAYERS,
    OPEN,
    STANCE_HEIGHTS,
    STEP_HEIGHT,
    FieldHits,
    ThinWalls,
    _area_distance,
    _fill_layers,
    _hit_order,
    _Hits,
    _merge_spans,
    _stand_thin_walls,
    _store_kept,
    solid_stretches,
)
from mapgen.sim.gpu_raytrace import JAX_DEVICE_LOCK, _pallas_triton_available

# Rays processed per Pallas-Triton program (power of 2; 1 lane per active ray).
PALLAS_SCAN_BLOCK: Final[int] = 128
# Candidate (triangle, cell) pairs processed per Pallas-Triton program.
PALLAS_RASTER_BLOCK: Final[int] = 128
# Coupled (H_cap, R_cap) ladder for `_sort_and_scan_gpu` so XLA/Triton compiles at most 5 binaries total
# while keeping peak VRAM per kernel bounded to <= 1 << 20 elements.
_SCAN_LADDER: Final[tuple[tuple[int, int], ...]] = (
    (16384, 16384),
    (65536, 65536),
    (262144, 262144),
    (524288, 524288),
    (1048576, 1048576),
)
# Coupled (T_cap, P_cap) ladder for `_raster_pairs_gpu` so XLA/Triton compiles at most 5 binaries total
# while keeping peak VRAM per kernel bounded to <= 1 << 20 pairs.
_RASTER_LADDER: Final[tuple[tuple[int, int], ...]] = (
    (4096, 16384),
    (16384, 65536),
    (65536, 262144),
    (131072, 524288),
    (524288, 1048576),
)
_MIN_DEPTHS_PAD: Final[int] = 4096
# Power-of-four ladder for GPU `_stand_thin_walls_flat_gpu` wall count (at most 4 compiled sizes, <= 1M VRAM).
_THIN_WALL_LADDER: Final[tuple[int, ...]] = (16384, 65536, 262144, 1048576)
_MAX_GPU_STAND_THIN_WALLS: Final[int] = _THIN_WALL_LADDER[-1]
_MIN_FLAT_CELLS_PAD: Final[int] = 4096
# Minimum workload sizes before dispatching to GPU (smaller batches stay faster on CPU).
_GPU_SCAN_MIN_HITS: Final[int] = 4096
_GPU_RASTER_MIN_PAIRS: Final[int] = 4096
_GPU_DEPTHS_MIN_HITS: Final[int] = 4096
# Maximum total hits / pairs per GPU batch to keep VRAM bounded (<= 1M elements per launch).
_MAX_BATCH_HITS: Final[int] = 1 << 20
_MAX_GPU_RASTER_PAIRS: Final[int] = 1 << 20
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


@functools.partial(jax.jit, static_argnames=("total_cells_pad",))
def _scatter_layers_flat_gpu(
    ray_ids: jax.Array,
    found: jax.Array,
    kept_z: jax.Array,
    kept_room: jax.Array,
    *,
    total_cells_pad: int,
) -> tuple[jax.Array, jax.Array]:
    """Scatter scanned `(kept_z, kept_room)` directly into flat `(total_cells_pad, LAYERS)` GPU buffers."""
    floors = jnp.full((total_cells_pad, LAYERS), jnp.float32(-jnp.inf), dtype=jnp.float32)
    free = jnp.zeros((total_cells_pad, LAYERS), dtype=jnp.float32)
    kept = jnp.minimum(found, jnp.int32(LAYERS))
    valid_ray = ray_ids >= jnp.int32(0)
    num_rays = ray_ids.shape[0]
    row_idx = jnp.arange(num_rays, dtype=jnp.int32)
    oob = jnp.int32(total_cells_pad)
    for slot in range(LAYERS):
        has = valid_ray & (kept > jnp.int32(slot))
        src = jnp.maximum(kept - jnp.int32(1 + slot), jnp.int32(0))
        dst = jnp.where(has, ray_ids, oob)
        floors = floors.at[dst, slot].set(kept_z[row_idx, src], mode="drop")
        free = free.at[dst, slot].set(kept_room[row_idx, src], mode="drop")
    return floors, free


@jax.jit
def _apply_full_flat_gpu(floors_flat: jax.Array, full_rays: jax.Array) -> jax.Array:
    """Mark cells whose vertical line starts inside a solid and meets no floor as solid (`inf` in slot 0)."""
    safe_r = jnp.maximum(full_rays, jnp.int32(0))
    valid = full_rays >= jnp.int32(0)
    closed = valid & (~jnp.any(jnp.isfinite(floors_flat[safe_r]), axis=1))
    dst = jnp.where(closed, safe_r, jnp.int32(floors_flat.shape[0]))
    return floors_flat.at[dst, 0].set(jnp.float32(jnp.inf), mode="drop")


def _sort4_network_triton(
    floors: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    rooms: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Stable 4-element sorting network in registers (empty `-inf` slots sort last, ascending otherwise)."""
    f0, f1, f2, f3 = floors
    r0, r1, r2, r3 = rooms
    empty_thresh = jnp.float32(-1e30)
    pos_inf = jnp.float32(jnp.inf)

    def _cswap(
        fa: jax.Array, ra: jax.Array, fb: jax.Array, rb: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        ka = jnp.where(fa < empty_thresh, pos_inf, fa)
        kb = jnp.where(fb < empty_thresh, pos_inf, fb)
        swap = ka > kb
        return (
            jnp.where(swap, fb, fa),
            jnp.where(swap, rb, ra),
            jnp.where(swap, fa, fb),
            jnp.where(swap, ra, rb),
        )

    f0, r0, f1, r1 = _cswap(f0, r0, f1, r1)
    f2, r2, f3, r3 = _cswap(f2, r2, f3, r3)
    f0, r0, f2, r2 = _cswap(f0, r0, f2, r2)
    f1, r1, f3, r3 = _cswap(f1, r1, f3, r3)
    f1, r1, f2, r2 = _cswap(f1, r1, f2, r2)
    return (f0, f1, f2, f3), (r0, r1, r2, r3)


def _thin_wall_span_step(
    st: tuple[jax.Array, ...],
    end: jax.Array,
    span_refs: tuple[Any, Any, Any],
    load_fn: Any,
    heights: tuple[float, float, float],
) -> tuple[jax.Array, ...]:
    """Advance one thin-wall span iteration across all lanes in Pallas-Triton."""
    span_layer_ref, span_low_ref, span_high_ref = span_refs
    step_h, stand_h, prone_h = (jnp.float32(h) for h in heights)
    zero_i, one_i, zero_f = jnp.int32(0), jnp.int32(1), jnp.float32(0.0)
    (
        k,
        cf0,
        cf1,
        cf2,
        cf3,
        cr0,
        cr1,
        cr2,
        cr3,
        n_tops,
        tz0,
        tz1,
        tz2,
        tz3,
        tr0,
        tr1,
        tr2,
        tr3,
    ) = st
    active = k < end
    safe_k = jnp.where(active, k, zero_i)
    lay = load_fn(span_layer_ref.at[safe_k], mask=active, other=zero_i)
    lo = load_fn(span_low_ref.at[safe_k], mask=active, other=zero_f)
    hi = load_fn(span_high_ref.at[safe_k], mask=active, other=zero_f)

    m0, m1, m2, m3 = lay == zero_i, lay == one_i, lay == jnp.int32(2), lay == jnp.int32(3)
    base = jnp.where(m0, cf0, jnp.where(m1, cf1, jnp.where(m2, cf2, cf3)))
    room = jnp.where(m0, cr0, jnp.where(m1, cr1, jnp.where(m2, cr2, cr3)))
    roof = base + room

    skip = (~active) | (hi <= base + step_h) | (lo >= jnp.minimum(roof, base + stand_h))
    hanging = (~skip) & (lo > base + step_h)
    standing = (~skip) & (~hanging) & (hi < roof)
    full_blk = (~skip) & (~hanging) & (~standing)

    nf = jnp.where(standing, hi, base)
    nr = jnp.where(hanging, lo - base, jnp.where(standing, roof - hi, jnp.where(full_blk, zero_f, room)))

    cf0, cr0 = jnp.where(m0, nf, cf0), jnp.where(m0, nr, cr0)
    cf1, cr1 = jnp.where(m1, nf, cf1), jnp.where(m1, nr, cr1)
    cf2, cr2 = jnp.where(m2, nf, cf2), jnp.where(m2, nr, cr2)
    cf3, cr3 = jnp.where(m3, nf, cf3), jnp.where(m3, nr, cr3)

    add_top = hanging & ((roof - hi) >= prone_h)
    top_r = roof - hi
    tz0, tr0 = (
        jnp.where(add_top & (n_tops == zero_i), hi, tz0),
        jnp.where(add_top & (n_tops == zero_i), top_r, tr0),
    )
    tz1, tr1 = (
        jnp.where(add_top & (n_tops == one_i), hi, tz1),
        jnp.where(add_top & (n_tops == one_i), top_r, tr1),
    )
    t2, t3 = add_top & (n_tops == jnp.int32(2)), add_top & (n_tops == jnp.int32(3))
    tz2, tr2 = jnp.where(t2, hi, tz2), jnp.where(t2, top_r, tr2)
    tz3, tr3 = jnp.where(t3, hi, tz3), jnp.where(t3, top_r, tr3)
    return (
        jnp.where(active, k + one_i, k),
        cf0,
        cf1,
        cf2,
        cf3,
        cr0,
        cr1,
        cr2,
        cr3,
        jnp.where(add_top, n_tops + one_i, n_tops),
        tz0,
        tz1,
        tz2,
        tz3,
        tr0,
        tr1,
        tr2,
        tr3,
    )


def _make_stand_thin_walls_pallas_kernel(num_cells: int) -> Any:
    """Create the Pallas-Triton per-cell thin-wall stamping kernel matching `_stand_thin_walls`."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store
    heights = (float(STEP_HEIGHT), float(STANCE_HEIGHTS[0]), float(STANCE_HEIGHTS[-1]))

    def kernel(  # noqa: PLR0917
        cell_starts_ref: Any,
        cell_ends_ref: Any,
        span_layer_ref: Any,
        span_low_ref: Any,
        span_high_ref: Any,
        init_f_ref: Any,
        init_r_ref: Any,
        out_f_ref: Any,
        out_r_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        c_idx = pid * jnp.int32(PALLAS_SCAN_BLOCK) + jnp.arange(0, PALLAS_SCAN_BLOCK, dtype=jnp.int32)
        in_bounds = c_idx < jnp.int32(num_cells)
        safe_c = jnp.minimum(c_idx, jnp.int32(num_cells - 1))

        zero_i, zero_f, empty_thresh = jnp.int32(0), jnp.float32(0.0), jnp.float32(-1e30)
        start = load_fn(cell_starts_ref.at[safe_c], mask=in_bounds, other=zero_i)
        end = load_fn(cell_ends_ref.at[safe_c], mask=in_bounds, other=zero_i)
        f_init = [load_fn(init_f_ref.at[safe_c, s], mask=in_bounds, other=zero_f) for s in range(LAYERS)]
        r_init = [load_fn(init_r_ref.at[safe_c, s], mask=in_bounds, other=zero_f) for s in range(LAYERS)]

        zeros_i = jnp.zeros((PALLAS_SCAN_BLOCK,), dtype=jnp.int32)
        zeros_f = jnp.zeros((PALLAS_SCAN_BLOCK,), dtype=jnp.float32)
        span_refs = (span_layer_ref, span_low_ref, span_high_ref)
        init_st = (start, *f_init, *r_init, zeros_i, *([zeros_f] * 8))
        final = jax.lax.while_loop(
            lambda st: _any_lane_triton(st[0] < end),
            lambda st: _thin_wall_span_step(st, end, span_refs, load_fn, heights),
            init_st,
        )
        _, f0, f1, f2, f3, r0, r1, r2, r3, n_tops, tz0, tz1, tz2, tz3, tr0, tr1, tr2, tr3 = final

        for t_idx, (tz, tr) in enumerate(((tz0, tr0), (tz1, tr1), (tz2, tr2), (tz3, tr3))):
            want = n_tops > jnp.int32(t_idx)
            e0 = f0 < empty_thresh
            e1 = (~e0) & (f1 < empty_thresh)
            e2 = (~e0) & (~e1) & (f2 < empty_thresh)
            e3 = (~e0) & (~e1) & (~e2) & (f3 < empty_thresh)
            f0, r0 = jnp.where(want & e0, tz, f0), jnp.where(want & e0, tr, r0)
            f1, r1 = jnp.where(want & e1, tz, f1), jnp.where(want & e1, tr, r1)
            f2, r2 = jnp.where(want & e2, tz, f2), jnp.where(want & e2, tr, r2)
            f3, r3 = jnp.where(want & e3, tz, f3), jnp.where(want & e3, tr, r3)

        fs, rs = _sort4_network_triton((f0, f1, f2, f3), (r0, r1, r2, r3))
        for slot, (fv, rv) in enumerate(zip(fs, rs, strict=True)):
            store_fn(out_f_ref.at[safe_c, slot], fv, mask=in_bounds)
            store_fn(out_r_ref.at[safe_c, slot], rv, mask=in_bounds)

    return kernel


@functools.partial(jax.jit, static_argnames=("c_cap", "interpret"))
def _stand_thin_walls_flat_gpu(  # noqa: PLR0917
    floors_flat: jax.Array,
    free_flat: jax.Array,
    w_ray: jax.Array,
    w_other: jax.Array,
    w_low: jax.Array,
    w_high: jax.Array,
    *,
    c_cap: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Apply thin walls to flat `(N, LAYERS)` GPU buffers with zero host round-trips."""
    valid_w = w_ray >= jnp.int32(0)
    safe_r = jnp.maximum(w_ray, jnp.int32(0))
    safe_o = jnp.maximum(w_other, jnp.int32(0))
    floor = floors_flat[safe_r]
    other_floor = floors_flat[safe_o]
    other_room = free_flat[safe_o]
    takes = (other_floor[:, None, :] <= floor[:, :, None] + jnp.float32(STEP_HEIGHT)) & (
        other_floor[:, None, :] + other_room[:, None, :] >= floor[:, :, None] + jnp.float32(STANCE_HEIGHTS[-1])
    )
    open_side = (w_other < jnp.int32(0))[:, None] | jnp.any(takes, axis=2)
    active = valid_w[:, None] & jnp.isfinite(floor) & open_side & (w_high[:, None] > floor)

    layer_ids = jnp.arange(LAYERS, dtype=jnp.int32)[None, :]
    slot = jnp.where(active, safe_r[:, None] * jnp.int32(LAYERS) + layer_ids, jnp.int32(_SENTINEL_RAY)).reshape(-1)
    lo_f = jnp.where(active, w_low[:, None], jnp.float32(0.0)).reshape(-1)
    hi_f = jnp.where(active, w_high[:, None] + jnp.float32(_EDGE_GAP), jnp.float32(0.0)).reshape(-1)

    s_slot, s_lo, s_hi = jax.lax.sort((slot, lo_f, hi_f), num_keys=2)
    is_valid = s_slot < jnp.int32(_SENTINEL_RAY)
    same_slot = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), s_slot[1:] == s_slot[:-1]])
    seg_id = jnp.cumsum((~same_slot).astype(jnp.int32)) - jnp.int32(1)

    def seg_max(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b[0], jnp.where(a[0] == b[0], jnp.maximum(a[1], b[1]), b[1])

    _, cum_hi = jax.lax.associative_scan(seg_max, (seg_id, s_hi))
    prev_hi = jnp.concatenate([jnp.full((1,), jnp.float32(-jnp.inf), dtype=jnp.float32), cum_hi[:-1]])
    is_fresh = is_valid & ((~same_slot) | (s_lo > prev_hi))
    span_id = jnp.cumsum(is_fresh.astype(jnp.int32)) - jnp.int32(1)
    _, rev_hi = jax.lax.associative_scan(seg_max, (span_id[::-1], s_hi[::-1]))
    merged_hi = rev_hi[::-1] - jnp.float32(_EDGE_GAP)

    c_id = jnp.where(is_fresh, s_slot // jnp.int32(LAYERS), jnp.int32(_SENTINEL_RAY))
    c_layer = jnp.where(is_fresh, s_slot % jnp.int32(LAYERS), jnp.int32(0))
    neg_lo = jnp.where(is_fresh, -s_lo, jnp.float32(0.0))
    s_cid, _s_neg, s_layer, s_mlo, s_mhi = jax.lax.sort((c_id, neg_lo, c_layer, s_lo, merged_hi), num_keys=3)

    s_len = int(s_cid.shape[0])
    m_valid = s_cid < jnp.int32(_SENTINEL_RAY)
    diff_prev = jnp.concatenate([jnp.ones((1,), dtype=jnp.bool_), s_cid[1:] != s_cid[:-1]])
    diff_next = jnp.concatenate([s_cid[1:] != s_cid[:-1], jnp.ones((1,), dtype=jnp.bool_)])
    cell_starts = jnp.nonzero(m_valid & diff_prev, size=c_cap, fill_value=s_len)[0].astype(jnp.int32)
    cell_ends = (jnp.nonzero(m_valid & diff_next, size=c_cap, fill_value=s_len - 1)[0] + jnp.int32(1)).astype(jnp.int32)
    cell_ids = jnp.where(
        cell_starts < jnp.int32(s_len),
        s_cid[jnp.minimum(cell_starts, jnp.int32(s_len - 1))],
        jnp.int32(-1),
    )

    safe_cells = jnp.maximum(cell_ids, jnp.int32(0))
    init_f = floors_flat[safe_cells]
    init_r = free_flat[safe_cells]
    num_blocks = (c_cap + PALLAS_SCAN_BLOCK - 1) // PALLAS_SCAN_BLOCK
    compiler_params = (
        None
        if interpret or not _pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=4)
    )
    out_f, out_r = pl.pallas_call(
        _make_stand_thin_walls_pallas_kernel(c_cap),
        out_shape=(
            jax.ShapeDtypeStruct((c_cap, LAYERS), jnp.float32),
            jax.ShapeDtypeStruct((c_cap, LAYERS), jnp.float32),
        ),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="hullfield_stand_thin_walls_pallas",
    )(cell_starts, cell_ends, s_layer, s_mlo, s_mhi, init_f, init_r)

    dst = jnp.where(cell_ids >= jnp.int32(0), cell_ids, jnp.int32(floors_flat.shape[0]))
    floors_out = floors_flat.at[dst].set(out_f, mode="drop")
    free_out = free_flat.at[dst].set(out_r, mode="drop")
    return floors_out, free_out


def _select_thin_cap(n_walls: int, *, interpret: bool) -> int:
    if interpret and n_walls <= 256:
        return 256
    for cap in _THIN_WALL_LADDER:
        if n_walls <= cap:
            return cap
    return _next_pow4(n_walls, _THIN_WALL_LADDER[-1])


@jax.jit
def _count_thin_in_cell_range_gpu(w_ray: jax.Array, r_lo: jax.Array, r_hi: jax.Array) -> jax.Array:
    """Count thin walls whose target ray lies in `[r_lo, r_hi)`."""
    return jnp.sum((w_ray >= r_lo) & (w_ray < r_hi), dtype=jnp.int32)


@functools.partial(jax.jit, static_argnames=("out_cap",))
def _compact_thin_in_cell_range_gpu(  # noqa: PLR0917
    w_ray: jax.Array,
    w_other: jax.Array,
    w_low: jax.Array,
    w_high: jax.Array,
    r_lo: jax.Array,
    r_hi: jax.Array,
    *,
    out_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact thin walls with `r_lo <= w_ray < r_hi` into a ladder-sized buffer."""
    keep = (w_ray >= r_lo) & (w_ray < r_hi)
    pos = jnp.cumsum(keep.astype(jnp.int32)) - jnp.int32(1)
    dst = jnp.where(keep, pos, jnp.int32(out_cap))
    return (
        jnp.full((out_cap,), jnp.int32(-1), dtype=jnp.int32).at[dst].set(w_ray, mode="drop"),
        jnp.full((out_cap,), jnp.int32(-1), dtype=jnp.int32).at[dst].set(w_other, mode="drop"),
        jnp.zeros((out_cap,), dtype=jnp.float32).at[dst].set(w_low, mode="drop"),
        jnp.zeros((out_cap,), dtype=jnp.float32).at[dst].set(w_high, mode="drop"),
    )


def _stand_thin_walls_flat_chunked_gpu(  # noqa: PLR0917
    floors_flat: jax.Array,
    free_flat: jax.Array,
    w_ray: jax.Array,
    w_other: jax.Array,
    w_low: jax.Array,
    w_high: jax.Array,
    *,
    n_thin: int,
    total_cells: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Apply thin walls on GPU strictly within `_THIN_WALL_LADDER` chunks (<= `_MAX_GPU_STAND_THIN_WALLS` each).

    When `n_thin` or `w_ray.shape[0]` exceeds `_MAX_GPU_STAND_THIN_WALLS` (or is not a ladder size), partitions
    `[0, total_cells)` into disjoint cell ranges so every cell's walls merge together (0-diff exact) while
    keeping `_stand_thin_walls_flat_gpu` bounded to at most 4 compiled sizes and <= 1M VRAM.
    """
    if n_thin <= 0:
        return floors_flat, free_flat
    arr_len = int(w_ray.shape[0])
    max_chunk = _MAX_GPU_STAND_THIN_WALLS
    valid_caps = (*_THIN_WALL_LADDER, 256) if interpret else _THIN_WALL_LADDER
    if n_thin <= max_chunk and arr_len <= max_chunk and arr_len in valid_caps:
        return _stand_thin_walls_flat_gpu(
            floors_flat,
            free_flat,
            w_ray,
            w_other,
            w_low,
            w_high,
            c_cap=arr_len,
            interpret=interpret,
        )
    n_parts = max(1, (n_thin + max_chunk - 1) // max_chunk)
    stack: list[tuple[int, int]] = []
    for p in range(n_parts - 1, -1, -1):
        lo = (p * total_cells) // n_parts
        hi = ((p + 1) * total_cells) // n_parts
        if hi > lo:
            stack.append((lo, hi))
    fl, fr = floors_flat, free_flat
    while stack:
        r_lo, r_hi = stack.pop()
        cnt = int(_count_thin_in_cell_range_gpu(w_ray, np.int32(r_lo), np.int32(r_hi)))
        if cnt == 0:
            continue
        if cnt > max_chunk and (r_hi - r_lo) > 1:
            mid = (r_lo + r_hi) // 2
            stack.append((mid, r_hi))
            stack.append((r_lo, mid))
            continue
        c_cap = _select_thin_cap(cnt, interpret=interpret)
        c_r, c_o, c_l, c_h = _compact_thin_in_cell_range_gpu(
            w_ray, w_other, w_low, w_high, np.int32(r_lo), np.int32(r_hi), out_cap=c_cap
        )
        fl, fr = _stand_thin_walls_flat_gpu(fl, fr, c_r, c_o, c_l, c_h, c_cap=c_cap, interpret=interpret)
    return fl, fr


def stand_thin_walls_gpu(
    floors_d: jax.Array,
    free_d: jax.Array,
    walls: ThinWalls,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """GPU-resident equivalent of `_stand_thin_walls` operating directly on device `(floors, free)`."""
    n_walls = len(walls.rays)
    if n_walls == 0:
        return floors_d, free_d
    shape = floors_d.shape
    w_cap = _select_thin_cap(n_walls, interpret=interpret)
    w_ray = _pad_1d(walls.rays.astype(np.int32), w_cap, -1)
    w_other = _pad_1d(walls.other.astype(np.int32), w_cap, -1)
    w_low = _pad_1d(walls.low.astype(np.float32), w_cap, 0.0)
    w_high = _pad_1d(walls.high.astype(np.float32), w_cap, 0.0)
    with JAX_DEVICE_LOCK:
        dev_w = jax.device_put((w_ray, w_other, w_low, w_high))
        fl_out, fr_out = _stand_thin_walls_flat_chunked_gpu(
            floors_d.reshape(-1, LAYERS),
            free_d.reshape(-1, LAYERS),
            *dev_w,
            n_thin=n_walls,
            total_cells=shape[0] * shape[1],
            interpret=interpret,
        )
    return fl_out.reshape(shape), fr_out.reshape(shape)


def _cpu_finish_to_device(p: FieldHits, *, pad_bucket: int = 1) -> tuple[jax.Array, jax.Array, npt.NDArray[np.float32]]:
    """Fallback for one part: compute `(floors, free)` on CPU and upload once to device."""
    floors = np.full((p.nx, p.ny, LAYERS), -np.inf, np.float32)
    free = np.zeros((p.nx, p.ny, LAYERS), np.float32)
    _fill_layers_cpu_fallback(p, floors, free)
    if p.full is not None and len(p.full):
        i, j = np.divmod(p.full, p.ny)
        closed = ~np.isfinite(floors[i, j]).any(axis=1)
        floors[i[closed], j[closed], 0] = np.inf
    if p.thin is not None:
        _stand_thin_walls(floors, free, p.thin, None)
    if pad_bucket > 1:
        px, py = -p.nx % pad_bucket, -p.ny % pad_bucket
        if px or py:
            pad = ((0, px), (0, py), (0, 0))
            floors = np.pad(floors, pad, constant_values=-np.inf)
            free = np.pad(free, pad)
    with JAX_DEVICE_LOCK:
        fl_d, fr_d = jax.device_put((floors, free))
    return fl_d, fr_d, p.origin


@jax.jit
def _has_overflow_rays_gpu(found_d: jax.Array) -> jax.Array:
    """Return scalar bool indicating whether any scanned ray exceeded `LAYERS`."""
    return jnp.any(found_d > jnp.int32(LAYERS))


@functools.partial(jax.jit, static_argnames=("cells_pad",))
def _alloc_empty_fields_flat_gpu(*, cells_pad: int) -> tuple[jax.Array, jax.Array]:
    """Allocate empty ladder-padded `(floors, free)` flat GPU buffers."""
    return (
        jnp.full((cells_pad, LAYERS), jnp.float32(-jnp.inf), dtype=jnp.float32),
        jnp.zeros((cells_pad, LAYERS), dtype=jnp.float32),
    )


@jax.jit
def _compact_overflow_hits_gpu(  # noqa: PLR0917
    g_ray: jax.Array,
    steps: jax.Array,
    faces: jax.Array,
    heights: jax.Array,
    walk_u8: jax.Array,
    inner_u8: jax.Array,
    mask_d: jax.Array,
    n_hits: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact hits belonging to overflow rays into ladder-sized VRAM buffers without dynamic shapes."""
    h_cap = g_ray.shape[0]
    cells_pad = mask_d.shape[0]
    idx = jnp.arange(h_cap, dtype=jnp.int32)
    valid = (idx < n_hits) & (g_ray >= jnp.int32(0)) & (g_ray < jnp.int32(cells_pad))
    safe_ray = jnp.where(valid, g_ray, jnp.int32(0))
    keep = valid & mask_d[safe_ray]
    keep_i32 = keep.astype(jnp.int32)
    n_keep = jnp.sum(keep_i32, dtype=jnp.int32)
    dst = jnp.where(keep, jnp.cumsum(keep_i32) - jnp.int32(1), jnp.int32(h_cap))
    return (
        n_keep,
        jnp.zeros((h_cap,), dtype=jnp.int32).at[dst].set(g_ray, mode="drop"),
        jnp.zeros((h_cap,), dtype=jnp.int32).at[dst].set(steps, mode="drop"),
        jnp.zeros((h_cap,), dtype=jnp.int32).at[dst].set(faces, mode="drop"),
        jnp.zeros((h_cap,), dtype=jnp.float32).at[dst].set(heights, mode="drop"),
        jnp.zeros((h_cap,), dtype=jnp.uint8).at[dst].set(walk_u8, mode="drop"),
        jnp.zeros((h_cap,), dtype=jnp.uint8).at[dst].set(inner_u8, mode="drop"),
    )


@jax.jit
def _apply_overflow_patch_gpu(
    flat_floors: jax.Array,
    flat_free: jax.Array,
    p_idx: jax.Array,
    p_fl: jax.Array,
    p_fr: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Scatter ladder-padded CPU overflow-ray patches into flat `(floors, free)` GPU buffers."""
    oob = jnp.int32(flat_floors.shape[0])
    dst = jnp.where(p_idx >= jnp.int32(0), p_idx, oob)
    return (
        flat_floors.at[dst].set(p_fl, mode="drop"),
        flat_free.at[dst].set(p_fr, mode="drop"),
    )


@functools.partial(jax.jit, static_argnames=("nx_pad", "ny_pad"))
def _extract_grid_gpu(
    flat_floors: jax.Array,
    flat_free: jax.Array,
    offset: jax.Array,
    nx: jax.Array,
    ny: jax.Array,
    *,
    nx_pad: int,
    ny_pad: int,
) -> tuple[jax.Array, jax.Array]:
    """Extract a `(nx, ny, LAYERS)` grid from flat VRAM buffers directly into `(nx_pad, ny_pad, LAYERS)`."""
    ix = jnp.arange(nx_pad, dtype=jnp.int32)[:, None]
    iy = jnp.arange(ny_pad, dtype=jnp.int32)[None, :]
    valid = (ix < nx) & (iy < ny)
    flat_idx = jnp.where(valid, offset + ix * ny + iy, jnp.int32(0))
    safe_idx = jnp.minimum(flat_idx, jnp.int32(flat_floors.shape[0] - 1))
    fl = jnp.where(valid[:, :, None], flat_floors[safe_idx], jnp.float32(-jnp.inf))
    fr = jnp.where(valid[:, :, None], flat_free[safe_idx], jnp.float32(0.0))
    return fl, fr


def _pad_and_apply_overflow_patch_device(
    flat_floors: jax.Array,
    flat_free: jax.Array,
    patch_idx: Sequence[npt.NDArray[np.int32]],
    patch_fl: Sequence[npt.NDArray[np.float32]],
    patch_fr: Sequence[npt.NDArray[np.float32]],
) -> tuple[jax.Array, jax.Array]:
    """Pad CPU overflow patches in NumPy to a power-of-four ladder size and scatter on GPU."""
    idx_cat = np.concatenate(patch_idx)
    fl_cat = np.concatenate(patch_fl)
    fr_cat = np.concatenate(patch_fr)
    p_pad = _next_pow4(len(idx_cat), 256)
    pad_n = p_pad - len(idx_cat)
    idx_p = _pad_1d(idx_cat, p_pad, -1)
    fl_p = fl_cat if pad_n <= 0 else np.pad(fl_cat, ((0, pad_n), (0, 0)), constant_values=-np.inf)
    fr_p = fr_cat if pad_n <= 0 else np.pad(fr_cat, ((0, pad_n), (0, 0)), constant_values=0.0)
    p_idx_d, p_fl_d, p_fr_d = jax.device_put((idx_p, fl_p, fr_p))
    return _apply_overflow_patch_gpu(flat_floors, flat_free, p_idx_d, p_fl_d, p_fr_d)


def _patch_overflow_rays_device(
    flat_floors: jax.Array,
    flat_free: jax.Array,
    ray_ids_d: jax.Array,
    found_d: jax.Array,
    *,
    gpu_parts: Sequence[FieldHits],
    ray_offsets: Sequence[int],
) -> tuple[jax.Array, jax.Array]:
    """Patch rare (> LAYERS) overflow rays using the CPU selector on only those rays."""
    ray_ids_np = np.asarray(ray_ids_d, dtype=np.int64)
    found_np = np.asarray(found_d, dtype=np.int64)
    over_global = ray_ids_np[(ray_ids_np >= 0) & (found_np > LAYERS)]
    owner = np.searchsorted(np.asarray(ray_offsets, dtype=np.int64), over_global, side="right") - 1
    patch_idx: list[npt.NDArray[np.int32]] = []
    patch_fl: list[npt.NDArray[np.float32]] = []
    patch_fr: list[npt.NDArray[np.float32]] = []
    for local_k, p in enumerate(gpu_parts):
        sel = np.flatnonzero(owner == local_k)
        if len(sel) == 0:
            continue
        local_rays = over_global[sel] - ray_offsets[local_k]
        tmp_fl = np.full((p.nx, p.ny, LAYERS), -np.inf, np.float32)
        tmp_fr = np.zeros((p.nx, p.ny, LAYERS), np.float32)
        _fill_layers_cpu_fallback(p, tmp_fl, tmp_fr, only_rays=local_rays)
        i_o, j_o = np.divmod(local_rays, p.ny)
        patch_idx.append(over_global[sel].astype(np.int32))
        patch_fl.append(tmp_fl[i_o, j_o])
        patch_fr.append(tmp_fr[i_o, j_o])
    if not patch_idx:
        return flat_floors, flat_free
    return _pad_and_apply_overflow_patch_device(flat_floors, flat_free, patch_idx, patch_fl, patch_fr)


def _gather_chunk_thin_walls(
    gpu_parts: Sequence[FieldHits], ray_offsets: Sequence[int]
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.float32], npt.NDArray[np.float32]] | None:
    """Concatenate and offset thin-wall arrays across a GPU chunk, or return ``None`` if empty."""
    rays_l, other_l, low_l, high_l = [], [], [], []
    for p, off in zip(gpu_parts, ray_offsets, strict=True):
        if p.thin is not None and len(p.thin.rays):
            off_i32 = np.int32(off)
            rays_l.append(p.thin.rays.astype(np.int32) + off_i32)
            other_l.append(np.where(p.thin.other >= 0, p.thin.other.astype(np.int32) + off_i32, np.int32(-1)))
            low_l.append(p.thin.low.astype(np.float32))
            high_l.append(p.thin.high.astype(np.float32))
    if not rays_l:
        return None
    return np.concatenate(rays_l), np.concatenate(other_l), np.concatenate(low_l), np.concatenate(high_l)


def _run_gpu_chunk_device(
    chunk_parts: Sequence[tuple[int, FieldHits]],
    out_grids: list[tuple[Any, ...] | None],
    *,
    interpret: bool,
    pad_bucket: int = 1,
    flat: bool = False,
) -> None:
    """Execute one batch of `FieldHits` end-to-end on GPU, keeping `(floors, free)` device-resident."""
    gpu_indices: list[int] = []
    gpu_parts: list[FieldHits] = []
    ray_offsets: list[int] = []
    packed: list[tuple[npt.NDArray[Any], ...]] = []
    total_cells = 0
    max_flat_cells = _SENTINEL_RAY // LAYERS

    for idx, p in chunk_parts:
        cells = p.nx * p.ny
        prep = (
            None
            if (len(p.rays) == 0 or total_cells + cells >= max_flat_cells)
            else _prepare_part_inputs(p, total_cells)
        )
        if prep is None:
            out_grids[idx] = _cpu_finish_to_device(p, pad_bucket=pad_bucket)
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
            out_grids[idx] = _cpu_finish_to_device(p, pad_bucket=pad_bucket)
        return

    h_cap, num_rays_pad = _select_coupled_caps(
        total_hits, min(total_cells, total_hits), _SCAN_LADDER, small=(1024, 1024) if interpret else None
    )
    cells_pad = 1024 if (interpret and total_cells <= 1024) else _next_pow4(total_cells, _MIN_FLAT_CELLS_PAD)
    padded_inputs, _ = _pack_and_pad_chunk(packed, h_cap)
    full_parts = [
        p.full.astype(np.int32) + np.int32(off)
        for p, off in zip(gpu_parts, ray_offsets, strict=True)
        if p.full is not None and len(p.full)
    ]
    thin_packed = _gather_chunk_thin_walls(gpu_parts, ray_offsets)

    with JAX_DEVICE_LOCK:
        ray_ids_d, found_d, kept_z_d, kept_room_d = _sort_and_scan_gpu(
            *jax.device_put(padded_inputs), num_rays_pad=num_rays_pad, interpret=interpret
        )
        flat_floors, flat_free = _scatter_layers_flat_gpu(
            ray_ids_d, found_d, kept_z_d, kept_room_d, total_cells_pad=cells_pad
        )
        if bool(_has_overflow_rays_gpu(found_d)):
            flat_floors, flat_free = _patch_overflow_rays_device(
                flat_floors, flat_free, ray_ids_d, found_d, gpu_parts=gpu_parts, ray_offsets=ray_offsets
            )
        if full_parts:
            full_all = np.concatenate(full_parts)
            full_pad = _next_pow4(len(full_all), 1024 if interpret else 4096)
            flat_floors = _apply_full_flat_gpu(flat_floors, jax.device_put(_pad_1d(full_all, full_pad, -1)))
        if thin_packed is not None:
            w_ray_all, w_other_all, w_low_all, w_high_all = thin_packed
            w_cap = _select_thin_cap(len(w_ray_all), interpret=interpret)
            dev_w = jax.device_put(
                (
                    _pad_1d(w_ray_all, w_cap, -1),
                    _pad_1d(w_other_all, w_cap, -1),
                    _pad_1d(w_low_all, w_cap, 0.0),
                    _pad_1d(w_high_all, w_cap, 0.0),
                )
            )
            flat_floors, flat_free = _stand_thin_walls_flat_chunked_gpu(
                flat_floors,
                flat_free,
                *dev_w,
                n_thin=len(w_ray_all),
                total_cells=total_cells,
                interpret=interpret,
            )
        if flat:
            for idx, p, off in zip(gpu_indices, gpu_parts, ray_offsets, strict=True):
                out_grids[idx] = (flat_floors, flat_free, p.origin, off, p.nx, p.ny)
        else:
            for idx, p, off in zip(gpu_indices, gpu_parts, ray_offsets, strict=True):
                nx_pad = p.nx + (-p.nx % pad_bucket) if pad_bucket > 1 else p.nx
                ny_pad = p.ny + (-p.ny % pad_bucket) if pad_bucket > 1 else p.ny
                fl_g, fr_g = _extract_grid_gpu(
                    flat_floors, flat_free, np.int32(off), np.int32(p.nx), np.int32(p.ny), nx_pad=nx_pad, ny_pad=ny_pad
                )
                out_grids[idx] = (fl_g, fr_g, p.origin)


_D2H_MIN_CAP: Final = 1024


def _d2h_ladder_cap(n: int, length: int) -> int:
    """Smallest power-of-4 cap >= `n` (starting at `_D2H_MIN_CAP`), clamped to `length`."""
    cap = _D2H_MIN_CAP
    while cap < n and cap < length:
        cap *= 4
    return min(cap, length)


@functools.partial(jax.jit, static_argnames=("cap",))
def _slice_prefix_gpu(arrays: tuple[jax.Array, ...], *, cap: int) -> tuple[jax.Array, ...]:
    """Slice the first `cap` elements of each 1D device array before host readback."""
    return tuple(a[:cap] for a in arrays)


def _device_get_prefix(arrays: tuple[jax.Array, ...], n: int) -> tuple[npt.NDArray[Any], ...]:
    """Read only the first `n` elements of padded 1D device arrays using a power-of-4 device slice."""
    if not arrays:
        return ()
    length = int(arrays[0].shape[0])
    cap = _d2h_ladder_cap(n, length)
    to_get = _slice_prefix_gpu(arrays, cap=cap) if cap < length else arrays
    host: tuple[npt.NDArray[Any], ...] = jax.device_get(to_get)
    return tuple(np.asarray(a)[:n] for a in host)


def _patch_overflow_rays_from_vram_batch(
    flat_floors: jax.Array,
    flat_free: jax.Array,
    ray_ids_d: jax.Array,
    found_d: jax.Array,
    batch: Any,
) -> tuple[jax.Array, jax.Array]:
    """Patch rare (> LAYERS) overflow rays by downloading only their hits from a VRAM `GpuFieldBatch`."""
    ray_ids_np = np.asarray(ray_ids_d, dtype=np.int64)
    found_np = np.asarray(found_d, dtype=np.int64)
    over_global = ray_ids_np[(ray_ids_np >= 0) & (found_np > LAYERS)]
    if len(over_global) == 0:
        return flat_floors, flat_free

    cells_pad = int(flat_floors.shape[0])
    mask_np = np.zeros(cells_pad, dtype=np.bool_)
    mask_np[over_global] = True
    n = batch.n_hits
    mask_d = jax.device_put(mask_np)
    n_keep_d, c_ray, c_step, c_face, c_z, c_walk, c_inner = _compact_overflow_hits_gpu(
        batch.g_ray,
        batch.steps,
        batch.faces,
        batch.heights,
        batch.walk_u8,
        batch.inner_u8,
        mask_d,
        np.int32(n),
    )
    n_keep = int(n_keep_d)
    if n_keep > 0:
        r_raw, st_raw, f_raw, z_raw, w_raw, i_raw = _device_get_prefix(
            (c_ray, c_step, c_face, c_z, c_walk, c_inner), n_keep
        )
        s_ray = r_raw.astype(np.int64, copy=False)
        s_step = st_raw.astype(np.int64, copy=False)
        s_face = f_raw.astype(np.int64, copy=False)
        s_z = z_raw.astype(np.float64, copy=False)
        s_walk = w_raw.astype(np.bool_, copy=False)
        s_inner = i_raw.astype(np.bool_, copy=False)
    else:
        s_ray = s_step = s_face = np.zeros(0, dtype=np.int64)
        s_z = np.zeros(0, dtype=np.float64)
        s_walk = s_inner = np.zeros(0, dtype=np.bool_)

    offsets_np = np.asarray(batch.ray_offsets, dtype=np.int64)
    owner_over = np.searchsorted(offsets_np, over_global, side="right") - 1
    owner_hits = np.searchsorted(offsets_np, s_ray, side="right") - 1 if len(s_ray) else np.zeros(0, np.int64)

    patch_idx: list[npt.NDArray[np.int32]] = []
    patch_fl: list[npt.NDArray[np.float32]] = []
    patch_fr: list[npt.NDArray[np.float32]] = []
    for k, (origin, nx, ny, off) in enumerate(
        zip(batch.origins, batch.nx_list, batch.ny_list, batch.ray_offsets, strict=True)
    ):
        sel_o = np.flatnonzero(owner_over == k)
        if len(sel_o) == 0:
            continue
        sel_h = np.flatnonzero(owner_hits == k)
        if len(sel_h) == 0:
            continue
        f_ord = np.argsort(s_face[sel_h], kind="stable")
        sel_h = sel_h[f_ord]
        local_rays_over = over_global[sel_o] - off
        sub_p = FieldHits(
            origin=origin,
            nx=nx,
            ny=ny,
            rays=s_ray[sel_h] - off,
            faces=np.arange(len(sel_h), dtype=np.int64),
            heights=s_z[sel_h],
            crossing=s_step[sel_h],
            walkable=s_walk[sel_h],
            inner=s_inner[sel_h],
            cell=batch.cell,
            walked=batch.walked,
        )
        tmp_fl = np.full((nx, ny, LAYERS), -np.inf, np.float32)
        tmp_fr = np.zeros((nx, ny, LAYERS), np.float32)
        _fill_layers_cpu_fallback(sub_p, tmp_fl, tmp_fr, only_rays=local_rays_over)
        i_o, j_o = np.divmod(local_rays_over, ny)
        patch_idx.append(over_global[sel_o].astype(np.int32))
        patch_fl.append(tmp_fl[i_o, j_o])
        patch_fr.append(tmp_fr[i_o, j_o])
    if not patch_idx:
        return flat_floors, flat_free
    return _pad_and_apply_overflow_patch_device(flat_floors, flat_free, patch_idx, patch_fl, patch_fr)


def fill_fields_from_gpu_batch_device(
    batch: Any,
    *,
    interpret: bool = False,
    pad_bucket: int = 1,
    flat: bool = False,
) -> list[tuple[Any, ...]]:
    """Consume a VRAM-resident `GpuFieldBatch` directly into device-resident grids.

    When `flat=True`, returns 6-tuples `(flat_floors, flat_free, origin, offset, nx, ny)` sharing the flat
    `(cells_pad, LAYERS)` device buffers directly without 3D grid extraction or padding.
    """
    total_cells = batch.total_cells
    cells_pad = 1024 if (interpret and total_cells <= 1024) else _next_pow4(max(total_cells, 1), _MIN_FLAT_CELLS_PAD)

    with JAX_DEVICE_LOCK:
        if batch.n_hits > 0:
            _, num_rays_pad = _select_coupled_caps(
                batch.n_hits,
                min(total_cells, batch.n_hits),
                _SCAN_LADDER,
                small=(1024, 1024) if interpret else None,
            )
            ray_ids_d, found_d, kept_z_d, kept_room_d = _sort_and_scan_gpu(
                batch.g_ray,
                batch.q_depth,
                batch.steps,
                batch.faces,
                batch.heights,
                batch.walk_u8,
                batch.inner_u8,
                num_rays_pad=num_rays_pad,
                interpret=interpret,
            )
            flat_floors, flat_free = _scatter_layers_flat_gpu(
                ray_ids_d, found_d, kept_z_d, kept_room_d, total_cells_pad=cells_pad
            )
            if bool(_has_overflow_rays_gpu(found_d)):
                flat_floors, flat_free = _patch_overflow_rays_from_vram_batch(
                    flat_floors, flat_free, ray_ids_d, found_d, batch
                )
        else:
            flat_floors, flat_free = _alloc_empty_fields_flat_gpu(cells_pad=cells_pad)

        if batch.full_rays is not None and batch.n_full > 0:
            flat_floors = _apply_full_flat_gpu(flat_floors, batch.full_rays)

        if (
            batch.n_thin > 0
            and batch.thin_ray is not None
            and batch.thin_other is not None
            and batch.thin_low is not None
            and batch.thin_high is not None
        ):
            flat_floors, flat_free = _stand_thin_walls_flat_chunked_gpu(
                flat_floors,
                flat_free,
                batch.thin_ray,
                batch.thin_other,
                batch.thin_low,
                batch.thin_high,
                n_thin=batch.n_thin,
                total_cells=total_cells,
                interpret=interpret,
            )

        if flat:
            return [
                (flat_floors, flat_free, origin, off, nx, ny)
                for origin, nx, ny, off in zip(
                    batch.origins, batch.nx_list, batch.ny_list, batch.ray_offsets, strict=True
                )
            ]

        out: list[tuple[Any, ...]] = []
        for origin, nx, ny, off in zip(batch.origins, batch.nx_list, batch.ny_list, batch.ray_offsets, strict=True):
            nx_pad = nx + (-nx % pad_bucket) if pad_bucket > 1 else nx
            ny_pad = ny + (-ny % pad_bucket) if pad_bucket > 1 else ny
            fl_g, fr_g = _extract_grid_gpu(
                flat_floors, flat_free, np.int32(off), np.int32(nx), np.int32(ny), nx_pad=nx_pad, ny_pad=ny_pad
            )
            out.append((fl_g, fr_g, origin))
    return out


def fill_fields_batch_gpu_device(
    parts: Sequence[FieldHits],
    *,
    interpret: bool = False,
    pad_bucket: int = 1,
    flat: bool = False,
) -> list[tuple[Any, ...]]:
    """Build device-resident grid tuples for `parts` without copying fields to host."""
    if parts:
        shared = parts[0]._gpu_batch
        if (
            shared is not None
            and len(parts) == len(shared.origins)
            and all(p._gpu_batch is shared and p._gpu_index == k for k, p in enumerate(parts))
        ):
            return fill_fields_from_gpu_batch_device(shared, interpret=interpret, pad_bucket=pad_bucket, flat=flat)
    out_grids: list[tuple[Any, ...] | None] = [None] * len(parts)
    chunk: list[tuple[int, FieldHits]] = []
    chunk_hits = 0
    for idx, p in enumerate(parts):
        n = len(p.rays)
        if chunk and chunk_hits + n > _MAX_BATCH_HITS:
            _run_gpu_chunk_device(chunk, out_grids, interpret=interpret, pad_bucket=pad_bucket, flat=flat)
            chunk = []
            chunk_hits = 0
        chunk.append((idx, p))
        chunk_hits += n
    if chunk:
        _run_gpu_chunk_device(chunk, out_grids, interpret=interpret, pad_bucket=pad_bucket, flat=flat)
    return [g for g in out_grids if g is not None]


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
        h_cell = np.asarray(c_cell_d, dtype=np.int64)[:n_hits]
        h_local = np.asarray(c_tri_d, dtype=np.int64)[:n_hits]
        h_dz = np.asarray(c_dz_d, dtype=np.float64)[:n_hits]
        h_flags = np.asarray(c_flags_d, dtype=np.uint8)[:n_hits]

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
        rays_out = np.asarray(s_ray_d, dtype=np.int64)[:n]
        idx_out = np.asarray(s_idx_d, dtype=np.int64)[:n]
        depth_out = np.asarray(depth_d, dtype=np.int64)[:n]
        extra_out = np.asarray(extra_d, dtype=np.int64)[:n]
    return rays_out, heights_sel[idx_out], depth_out, extra_out


_STRETCH_PAD_LADDER: Final[tuple[int, ...]] = tuple(h for h, _ in _SCAN_LADDER)


def _select_stretch_cap(count: int, *, interpret: bool) -> int:
    if interpret and count <= 1024:
        return 1024
    for cap in _STRETCH_PAD_LADDER:
        if count <= cap:
            return cap
    return _next_pow4(count, _STRETCH_PAD_LADDER[-1])


@jax.jit
def _sort_and_stretches_gpu(  # noqa: PLR0917
    rays: jax.Array,
    q_depth: jax.Array,
    steps: jax.Array,
    faces: jax.Array,
    inner_u8: jax.Array,
    orig_idx: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort hits, compute inside-solid depths, and compact merged solid stretches on device."""
    s_ray, s_q, s_step, _s_face, s_inner_u8, s_idx = jax.lax.sort(
        (rays, q_depth, steps, faces, inner_u8, orig_idx),
        num_keys=4,
    )
    n_pad = int(s_ray.shape[0])
    same_prev = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), s_ray[1:] == s_ray[:-1]])
    same_next = jnp.concatenate([s_ray[1:] == s_ray[:-1], jnp.zeros((1,), dtype=jnp.bool_)])
    s_inner = s_inner_u8 != jnp.uint8(0)
    prev_q = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), s_q[:-1]])
    prev_s = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), s_step[:-1]])
    prev_inner = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), s_inner[:-1]])
    is_repeat = same_prev & (s_q == prev_q) & (s_step == prev_s) & (s_step != jnp.int32(0)) & (~(s_inner | prev_inner))
    eff_step = jnp.where(is_repeat, jnp.int32(0), s_step)

    seg_id = jnp.cumsum((~same_prev).astype(jnp.int32)) - jnp.int32(1)

    def seg_add(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b[0], jnp.where(a[0] == b[0], a[1] + b[1], b[1])

    def seg_min(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b[0], jnp.where(a[0] == b[0], jnp.minimum(a[1], b[1]), b[1])

    _, total = jax.lax.associative_scan(seg_add, (seg_id, eff_step))
    _, lowest = jax.lax.associative_scan(seg_min, (seg_id, jnp.minimum(total, jnp.int32(0))))
    depth = total - lowest

    valid = s_ray < jnp.int32(_SENTINEL_RAY)
    in_solid = valid & (depth > jnp.int32(0))
    prev_in = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), in_solid[:-1]])
    next_in = jnp.concatenate([in_solid[1:], jnp.zeros((1,), dtype=jnp.bool_)])
    starts = in_solid & ((~same_prev) | (~prev_in))
    ends = in_solid & ((~same_next) | (~next_in))

    next_orig = jnp.concatenate([s_idx[1:], jnp.full((1,), jnp.int32(-1), dtype=jnp.int32)])
    end_next_orig = jnp.where(same_next, next_orig, jnp.int32(-1))

    pos_s = jnp.cumsum(starts.astype(jnp.int32)) - jnp.int32(1)
    pos_e = jnp.cumsum(ends.astype(jnp.int32)) - jnp.int32(1)
    n_stretches = jnp.sum(starts.astype(jnp.int32), dtype=jnp.int32)
    oob = jnp.int32(n_pad)
    out_ray = jnp.zeros((n_pad,), dtype=jnp.int32).at[jnp.where(starts, pos_s, oob)].set(s_ray, mode="drop")
    out_start = jnp.zeros((n_pad,), dtype=jnp.int32).at[jnp.where(starts, pos_s, oob)].set(s_idx, mode="drop")
    out_next = (
        jnp.full((n_pad,), jnp.int32(-1), dtype=jnp.int32)
        .at[jnp.where(ends, pos_e, oob)]
        .set(end_next_orig, mode="drop")
    )
    return n_stretches, out_ray, out_start, out_next


def _run_stretches_gpu_chunk(
    chunk: Sequence[
        tuple[
            int,
            FieldHits,
            float,
            npt.NDArray[np.bool_] | None,
            int,
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.uint8],
            npt.NDArray[np.float64],
        ]
    ],
    results: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]],
    *,
    interpret: bool,
) -> None:
    """Execute one batched `solid_stretches` GPU launch and scatter exact float64 stretches into `results`."""
    total_hits = sum(len(item[5]) for item in chunk)
    if not interpret and total_hits < _GPU_DEPTHS_MIN_HITS:
        for idx, hits, bottom, only_rays, *_ in chunk:
            results[idx] = solid_stretches(hits, bottom, only_rays=only_rays)
        return

    all_rays = np.concatenate([item[5] for item in chunk])
    all_q = np.concatenate([item[6] for item in chunk])
    all_steps = np.concatenate([item[7] for item in chunk])
    all_faces = np.concatenate([item[8] for item in chunk])
    all_inner = np.concatenate([item[9] for item in chunk])
    all_heights = np.concatenate([item[10] for item in chunk])
    orig_idx = np.arange(total_hits, dtype=np.int32)

    n_pad = _select_stretch_cap(total_hits, interpret=interpret)
    host_inputs = (
        _pad_1d(all_rays, n_pad, _SENTINEL_RAY),
        _pad_1d(all_q, n_pad, 0),
        _pad_1d(all_steps, n_pad, 0),
        _pad_1d(all_faces, n_pad, 0),
        _pad_1d(all_inner, n_pad, 0),
        _pad_1d(orig_idx, n_pad, 0),
    )
    with JAX_DEVICE_LOCK:
        dev_in = jax.device_put(host_inputs)
        n_s_d, out_ray_d, out_start_d, out_next_d = _sort_and_stretches_gpu(*dev_in)
        n_s = int(n_s_d)
        if n_s == 0:
            return
        r_raw, s_raw, n_raw = _device_get_prefix((out_ray_d, out_start_d, out_next_d), n_s)
    st_ray = np.asarray(r_raw, dtype=np.int64)
    st_start = np.asarray(s_raw, dtype=np.int64)
    st_next = np.asarray(n_raw, dtype=np.int64)

    offsets = [item[4] for item in chunk]
    ends = np.searchsorted(st_ray, [*offsets[1:], _SENTINEL_RAY], side="left")
    starts = np.concatenate([[0], ends[:-1]])
    for local_k, item in enumerate(chunk):
        lo_k, hi_k = int(starts[local_k]), int(ends[local_k])
        if lo_k >= hi_k:
            continue
        idx, _, bottom, _, ray_off = item[0], item[1], item[2], item[3], item[4]
        top = all_heights[st_start[lo_k:hi_k]]
        nxt = st_next[lo_k:hi_k]
        low = np.where(nxt >= 0, all_heights[np.maximum(nxt, 0)], bottom)
        keep = top > low
        if keep.any():
            results[idx] = (st_ray[lo_k:hi_k][keep] - ray_off, top[keep], low[keep])


def solid_stretches_batch_gpu(
    items: Sequence[tuple[FieldHits, float, npt.NDArray[np.bool_] | None]],
    *,
    interpret: bool = False,
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """Batched GPU `solid_stretches` across many `(hits, bottom, only_rays)` items in shared device launches."""
    empty_i = np.zeros(0, np.int64)
    empty_f = np.zeros(0, np.float64)
    results: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]] = [
        (empty_i, empty_f, empty_f) for _ in items
    ]
    chunk: list[
        tuple[
            int,
            FieldHits,
            float,
            npt.NDArray[np.bool_] | None,
            int,
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.uint8],
            npt.NDArray[np.float64],
        ]
    ] = []
    chunk_hits = 0
    ray_cursor = 0
    max_cells = _SENTINEL_RAY // 4

    for idx, (hits, bottom, only_rays) in enumerate(items):
        if len(hits.rays) == 0:
            continue
        some = np.arange(len(hits.rays), dtype=np.int64) if only_rays is None else np.flatnonzero(only_rays[hits.rays])
        n = len(some)
        if n == 0:
            continue
        cells = hits.nx * hits.ny
        if chunk and (chunk_hits + n > _MAX_BATCH_HITS or ray_cursor + cells >= max_cells):
            _run_stretches_gpu_chunk(chunk, results, interpret=interpret)
            chunk = []
            chunk_hits = 0
            ray_cursor = 0

        rays_sel = hits.rays[some]
        faces_sel = hits.faces[some]
        heights_sel = hits.heights[some]
        q_f = np.rint(heights_sel * float(-(10**_TIE))) if np.isfinite(heights_sel).all() else None
        steps_sel = hits.crossing[faces_sel]
        if (
            q_f is None
            or n > _MAX_BATCH_HITS
            or ray_cursor + cells >= max_cells
            or int(faces_sel.max()) > _INT32_LIMIT
            or float(np.abs(q_f).max()) > _INT32_LIMIT
            or int(np.abs(steps_sel).max()) > _INT32_LIMIT
        ):
            results[idx] = solid_stretches(hits, bottom, only_rays=only_rays)
            continue

        chunk.append(
            (
                idx,
                hits,
                bottom,
                only_rays,
                ray_cursor,
                (rays_sel + ray_cursor).astype(np.int32),
                q_f.astype(np.int32),
                steps_sel.astype(np.int32),
                faces_sel.astype(np.int32),
                np.zeros(n, np.uint8) if hits.inner is None else hits.inner[some].astype(np.uint8),
                heights_sel,
            )
        )
        chunk_hits += n
        ray_cursor += cells

    if chunk:
        _run_stretches_gpu_chunk(chunk, results, interpret=interpret)
    return results


def _run_depths_gpu_chunk(
    chunk: Sequence[
        tuple[
            int,
            FieldHits,
            npt.NDArray[np.int64],
            npt.NDArray[np.int64] | None,
            int,
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.uint8],
            npt.NDArray[np.int32],
            npt.NDArray[np.float64],
        ]
    ],
    results: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]],
    *,
    need_extra: bool,
    interpret: bool,
) -> None:
    """Execute one batched `_depths` GPU launch and scatter exact float64 results into `results`."""
    from mapgen.sim._hullfield_build import _depths  # noqa: PLC0415

    total_hits = sum(len(item[5]) for item in chunk)
    if not interpret and total_hits < _GPU_DEPTHS_MIN_HITS:
        for idx, hits, some, start, *_ in chunk:
            results[idx] = _depths(hits, some, start)
        return

    all_rays = np.concatenate([item[5] for item in chunk])
    all_q = np.concatenate([item[6] for item in chunk])
    all_steps = np.concatenate([item[7] for item in chunk])
    all_faces = np.concatenate([item[8] for item in chunk])
    all_inner = np.concatenate([item[9] for item in chunk])
    all_start = np.concatenate([item[10] for item in chunk])
    all_heights = np.concatenate([item[11] for item in chunk])
    orig_idx = np.arange(total_hits, dtype=np.int32)

    n_pad = _select_stretch_cap(total_hits, interpret=interpret)
    host_inputs = (
        _pad_1d(all_rays, n_pad, _SENTINEL_RAY),
        _pad_1d(all_q, n_pad, 0),
        _pad_1d(all_steps, n_pad, 0),
        _pad_1d(all_faces, n_pad, 0),
        _pad_1d(all_inner, n_pad, 0),
        _pad_1d(orig_idx, n_pad, 0),
        _pad_1d(all_start, n_pad, 0),
    )
    with JAX_DEVICE_LOCK:
        dev_in = jax.device_put(host_inputs)
        s_ray_d, s_idx_d, depth_d, extra_d = _sort_and_depths_gpu(*dev_in)
        if need_extra:
            r_raw, i_raw, d_raw, e_raw = _device_get_prefix((s_ray_d, s_idx_d, depth_d, extra_d), total_hits)
        else:
            r_raw, i_raw, d_raw = _device_get_prefix((s_ray_d, s_idx_d, depth_d), total_hits)
            e_raw = None
    s_ray_np = np.asarray(r_raw, dtype=np.int64)
    s_idx_np = np.asarray(i_raw, dtype=np.int64)
    depth_np = np.asarray(d_raw, dtype=np.int64)
    extra_np = np.asarray(e_raw, dtype=np.int64) if e_raw is not None else np.zeros(0, np.int64)

    offsets = [item[4] for item in chunk]
    ends = np.searchsorted(s_ray_np, [*offsets[1:], _SENTINEL_RAY], side="left")
    starts = np.concatenate([[0], ends[:-1]])
    for local_k, item in enumerate(chunk):
        lo_k, hi_k = int(starts[local_k]), int(ends[local_k])
        if lo_k >= hi_k:
            continue
        idx, ray_off = item[0], item[4]
        results[idx] = (
            s_ray_np[lo_k:hi_k] - ray_off,
            all_heights[s_idx_np[lo_k:hi_k]],
            depth_np[lo_k:hi_k],
            extra_np[lo_k:hi_k] if need_extra else np.zeros(hi_k - lo_k, np.int64),
        )


def depths_batch_gpu(
    items: Sequence[tuple[FieldHits, npt.NDArray[np.int64], npt.NDArray[np.int64] | None]],
    *,
    need_extra: bool = True,
    interpret: bool = False,
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]]:
    """Batched GPU `_depths` across many `(hits, some, start)` items in shared device launches."""
    from mapgen.sim._hullfield_build import _depths  # noqa: PLC0415

    empty_i = np.zeros(0, np.int64)
    empty_f = np.zeros(0, np.float64)
    results: list[
        tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]
    ] = [(empty_i, empty_f, empty_i, empty_i) for _ in items]
    chunk: list[
        tuple[
            int,
            FieldHits,
            npt.NDArray[np.int64],
            npt.NDArray[np.int64] | None,
            int,
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.int32],
            npt.NDArray[np.uint8],
            npt.NDArray[np.int32],
            npt.NDArray[np.float64],
        ]
    ] = []
    chunk_hits = 0
    ray_cursor = 0
    max_cells = _SENTINEL_RAY // 4

    for idx, (hits, some, start) in enumerate(items):
        n = len(some)
        if n == 0:
            continue
        cells = hits.nx * hits.ny
        if chunk and (chunk_hits + n > _MAX_BATCH_HITS or ray_cursor + cells >= max_cells):
            _run_depths_gpu_chunk(chunk, results, need_extra=need_extra, interpret=interpret)
            chunk = []
            chunk_hits = 0
            ray_cursor = 0

        rays_sel = hits.rays[some]
        faces_sel = hits.faces[some]
        heights_sel = hits.heights[some]
        q_f = np.rint(heights_sel * float(-(10**_TIE))) if np.isfinite(heights_sel).all() else None
        steps_sel = hits.crossing[faces_sel]
        start_raw = None if start is None else start[rays_sel]
        if (
            q_f is None
            or n > _MAX_BATCH_HITS
            or ray_cursor + cells >= max_cells
            or int(faces_sel.max()) > _INT32_LIMIT
            or float(np.abs(q_f).max()) > _INT32_LIMIT
            or int(np.abs(steps_sel).max()) > _INT32_LIMIT
            or (start_raw is not None and int(np.abs(start_raw).max()) > _INT32_LIMIT)
        ):
            results[idx] = _depths(hits, some, start)
            continue

        chunk.append(
            (
                idx,
                hits,
                some,
                start,
                ray_cursor,
                (rays_sel + ray_cursor).astype(np.int32),
                q_f.astype(np.int32),
                steps_sel.astype(np.int32),
                faces_sel.astype(np.int32),
                np.zeros(n, np.uint8) if hits.inner is None else hits.inner[some].astype(np.uint8),
                np.zeros(n, np.int32) if start_raw is None else start_raw.astype(np.int32),
                heights_sel,
            )
        )
        chunk_hits += n
        ray_cursor += cells

    if chunk:
        _run_depths_gpu_chunk(chunk, results, need_extra=need_extra, interpret=interpret)
    return results


def _f64_to_ordered_i32_pair(vals: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Map non-NaN float64 values to an order-preserving pair of signed int32 `(hi, lo)` keys."""
    bits = np.ascontiguousarray(vals + 0.0, dtype=np.float64).view(np.uint64)
    ordered = np.where((bits >> np.uint64(63)).astype(np.bool_), ~bits, bits ^ np.uint64(1 << 63))
    hi = ((ordered >> np.uint64(32)).astype(np.uint32) ^ np.uint32(0x80000000)).view(np.int32)
    lo = ((ordered & np.uint64(0xFFFFFFFF)).astype(np.uint32) ^ np.uint32(0x80000000)).view(np.int32)
    return hi, lo


@jax.jit
def _merge_spans_gpu_kernel(  # noqa: PLR0917
    col: jax.Array,
    lo_h: jax.Array,
    lo_l: jax.Array,
    hi_h: jax.Array,
    hi_l: jax.Array,
    orig_idx: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort and merge overlapping spans per column on device in exact float64 order via 32-bit split keys."""
    s_col, s_loh, s_lol, s_hih, s_hil, s_idx = jax.lax.sort(
        (col, lo_h, lo_l, hi_h, hi_l, orig_idx),
        num_keys=3,
    )
    n_pad = int(s_col.shape[0])
    valid = s_col < jnp.int32(_SENTINEL_RAY)
    same_prev = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), s_col[1:] == s_col[:-1]])
    seg_id = jnp.cumsum((~same_prev).astype(jnp.int32)) - jnp.int32(1)

    def seg_max_pair(
        a: tuple[jax.Array, jax.Array, jax.Array],
        b: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        same_s = a[0] == b[0]
        a_gt = (a[1] > b[1]) | ((a[1] == b[1]) & (a[2] > b[2]))
        pick_a = same_s & a_gt
        return b[0], jnp.where(pick_a, a[1], b[1]), jnp.where(pick_a, a[2], b[2])

    _, cum_hih, cum_hil = jax.lax.associative_scan(seg_max_pair, (seg_id, s_hih, s_hil))
    min_i32 = jnp.int32(-2147483648)
    prev_hih = jnp.concatenate([jnp.full((1,), min_i32, dtype=jnp.int32), cum_hih[:-1]])
    prev_hil = jnp.concatenate([jnp.full((1,), min_i32, dtype=jnp.int32), cum_hil[:-1]])
    lo_gt_prev = (s_loh > prev_hih) | ((s_loh == prev_hih) & (s_lol > prev_hil))
    fresh = valid & ((~same_prev) | lo_gt_prev)

    span_id = jnp.cumsum(fresh.astype(jnp.int32)) - jnp.int32(1)

    def seg_max_with_idx(
        a: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        b: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        same_s = a[0] == b[0]
        a_gt = (a[1] > b[1]) | ((a[1] == b[1]) & (a[2] > b[2]))
        pick_a = same_s & a_gt
        return (
            b[0],
            jnp.where(pick_a, a[1], b[1]),
            jnp.where(pick_a, a[2], b[2]),
            jnp.where(pick_a, a[3], b[3]),
        )

    _, _, _, rev_hi_idx = jax.lax.associative_scan(
        seg_max_with_idx,
        (span_id[::-1], s_hih[::-1], s_hil[::-1], s_idx[::-1]),
    )
    hi_idx = rev_hi_idx[::-1]

    f_i32 = fresh.astype(jnp.int32)
    n_out = jnp.sum(f_i32, dtype=jnp.int32)
    dst = jnp.where(fresh, jnp.cumsum(f_i32) - jnp.int32(1), jnp.int32(n_pad))
    out_col = jnp.zeros((n_pad,), dtype=jnp.int32).at[dst].set(s_col, mode="drop")
    out_lo_idx = jnp.zeros((n_pad,), dtype=jnp.int32).at[dst].set(s_idx, mode="drop")
    out_hi_idx = jnp.zeros((n_pad,), dtype=jnp.int32).at[dst].set(hi_idx, mode="drop")
    return n_out, out_col, out_lo_idx, out_hi_idx


def _run_merge_spans_gpu_chunk(
    chunk: Sequence[
        tuple[
            int,
            int,
            npt.NDArray[np.int32],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]
    ],
    results: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]],
    *,
    interpret: bool,
) -> None:
    """Execute one batched `_merge_spans` GPU launch and scatter exact float64 merged spans into `results`."""
    total_n = sum(len(item[2]) for item in chunk)
    if not interpret and total_n < _GPU_DEPTHS_MIN_HITS:
        for idx, col_off, col_i32, lo_f64, hi_f64 in chunk:
            results[idx] = _merge_spans((col_i32.astype(np.int64) - col_off, lo_f64, hi_f64))
        return

    all_col = np.concatenate([item[2] for item in chunk])
    all_lo = np.concatenate([item[3] for item in chunk])
    all_hi = np.concatenate([item[4] for item in chunk])
    lo_h, lo_l = _f64_to_ordered_i32_pair(all_lo)
    hi_h, hi_l = _f64_to_ordered_i32_pair(all_hi)
    orig_idx = np.arange(total_n, dtype=np.int32)

    n_pad = _select_stretch_cap(total_n, interpret=interpret)
    host_in = (
        _pad_1d(all_col, n_pad, _SENTINEL_RAY),
        _pad_1d(lo_h, n_pad, 0),
        _pad_1d(lo_l, n_pad, 0),
        _pad_1d(hi_h, n_pad, 0),
        _pad_1d(hi_l, n_pad, 0),
        _pad_1d(orig_idx, n_pad, 0),
    )
    with JAX_DEVICE_LOCK:
        dev_in = jax.device_put(host_in)
        n_out_d, col_d, lo_idx_d, hi_idx_d = _merge_spans_gpu_kernel(*dev_in)
        n_out = int(n_out_d)
        if n_out == 0:
            return
        c_raw, li_raw, hi_raw = _device_get_prefix((col_d, lo_idx_d, hi_idx_d), n_out)
    out_col = np.asarray(c_raw, dtype=np.int64)
    out_lo_i = np.asarray(li_raw, dtype=np.int64)
    out_hi_i = np.asarray(hi_raw, dtype=np.int64)

    offsets = [item[1] for item in chunk]
    ends = np.searchsorted(out_col, [*offsets[1:], _SENTINEL_RAY], side="left")
    starts = np.concatenate([[0], ends[:-1]])
    for local_k, (idx, col_off, _, _, _) in enumerate(chunk):
        lo_k, hi_k = int(starts[local_k]), int(ends[local_k])
        if lo_k < hi_k:
            results[idx] = (
                out_col[lo_k:hi_k] - col_off,
                all_lo[out_lo_i[lo_k:hi_k]],
                all_hi[out_hi_i[lo_k:hi_k]],
            )


def merge_spans_batch_gpu(
    items: Sequence[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]],
    *,
    interpret: bool = False,
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """Batched exact-float64 GPU `_merge_spans` across many `Spans` items in shared device launches."""
    empty_i = np.zeros(0, np.int64)
    empty_f = np.zeros(0, np.float64)
    results: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]] = [
        (empty_i, empty_f, empty_f) for _ in items
    ]
    chunk: list[tuple[int, int, npt.NDArray[np.int32], npt.NDArray[np.float64], npt.NDArray[np.float64]]] = []
    chunk_n = 0
    col_cursor = 0
    max_cols = _SENTINEL_RAY // 4

    for idx, (col, lo, hi) in enumerate(items):
        n = len(col)
        if n == 0:
            continue
        if n == 1:
            results[idx] = (col, lo, hi)
            continue
        min_c, max_c = int(col.min()), int(col.max())
        span_c = max_c + 1
        if min_c < 0 or n > _MAX_BATCH_HITS or span_c >= max_cols or np.isnan(lo).any() or np.isnan(hi).any():
            results[idx] = _merge_spans((col, lo, hi))
            continue
        if chunk and (chunk_n + n > _MAX_BATCH_HITS or col_cursor + span_c >= max_cols):
            _run_merge_spans_gpu_chunk(chunk, results, interpret=interpret)
            chunk = []
            chunk_n = 0
            col_cursor = 0
        chunk.append((idx, col_cursor, (col + col_cursor).astype(np.int32), lo, hi))
        chunk_n += n
        col_cursor += span_c

    if chunk:
        _run_merge_spans_gpu_chunk(chunk, results, interpret=interpret)
    return results


@jax.jit
def _sort_and_stretches_vram_gpu(  # noqa: PLR0917
    rays: jax.Array,
    q_depth: jax.Array,
    steps: jax.Array,
    faces: jax.Array,
    inner_u8: jax.Array,
    heights: jax.Array,
    bottom: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort VRAM hits, compute inside-solid depths, and compact solid stretches directly in VRAM."""
    s_ray, s_q, s_step, _s_face, s_inner_u8, s_z = jax.lax.sort(
        (rays, q_depth, steps, faces, inner_u8, heights),
        num_keys=4,
    )
    n_pad = int(s_ray.shape[0])
    same_prev = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), s_ray[1:] == s_ray[:-1]])
    same_next = jnp.concatenate([s_ray[1:] == s_ray[:-1], jnp.zeros((1,), dtype=jnp.bool_)])
    s_inner = s_inner_u8 != jnp.uint8(0)
    prev_q = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), s_q[:-1]])
    prev_s = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), s_step[:-1]])
    prev_inner = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), s_inner[:-1]])
    is_repeat = same_prev & (s_q == prev_q) & (s_step == prev_s) & (s_step != jnp.int32(0)) & (~(s_inner | prev_inner))
    eff_step = jnp.where(is_repeat, jnp.int32(0), s_step)

    seg_id = jnp.cumsum((~same_prev).astype(jnp.int32)) - jnp.int32(1)

    def seg_add(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b[0], jnp.where(a[0] == b[0], a[1] + b[1], b[1])

    def seg_min(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b[0], jnp.where(a[0] == b[0], jnp.minimum(a[1], b[1]), b[1])

    _, total = jax.lax.associative_scan(seg_add, (seg_id, eff_step))
    _, lowest = jax.lax.associative_scan(seg_min, (seg_id, jnp.minimum(total, jnp.int32(0))))
    depth = total - lowest

    valid = s_ray < jnp.int32(_SENTINEL_RAY)
    in_solid = valid & (depth > jnp.int32(0))
    prev_in = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), in_solid[:-1]])
    next_in = jnp.concatenate([in_solid[1:], jnp.zeros((1,), dtype=jnp.bool_)])
    starts = in_solid & ((~same_prev) | (~prev_in))
    ends = in_solid & ((~same_next) | (~next_in))

    next_z = jnp.concatenate([s_z[1:], jnp.zeros((1,), dtype=jnp.float32)])
    end_low_z = jnp.where(same_next, next_z, bottom)

    pos_s = jnp.cumsum(starts.astype(jnp.int32)) - jnp.int32(1)
    pos_e = jnp.cumsum(ends.astype(jnp.int32)) - jnp.int32(1)
    n_raw = jnp.sum(starts.astype(jnp.int32), dtype=jnp.int32)
    oob = jnp.int32(n_pad)
    raw_ray = (
        jnp.full((n_pad,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32)
        .at[jnp.where(starts, pos_s, oob)]
        .set(s_ray, mode="drop")
    )
    raw_high = jnp.zeros((n_pad,), dtype=jnp.float32).at[jnp.where(starts, pos_s, oob)].set(s_z, mode="drop")
    raw_low = jnp.zeros((n_pad,), dtype=jnp.float32).at[jnp.where(ends, pos_e, oob)].set(end_low_z, mode="drop")
    raw_is_bot = (
        jnp.zeros((n_pad,), dtype=jnp.uint8)
        .at[jnp.where(ends, pos_e, oob)]
        .set((~same_next).astype(jnp.uint8), mode="drop")
    )

    # Filter out zero-height stretches (`high <= low`, with a small float32 margin when `low` is `bottom`) and compact.
    idx = jnp.arange(n_pad, dtype=jnp.int32)
    bot_eps = jnp.where(raw_is_bot != jnp.uint8(0), jnp.float32(1e-3), jnp.float32(0.0))
    keep = (idx < n_raw) & (raw_high > raw_low - bot_eps)
    keep_i32 = keep.astype(jnp.int32)
    n_st = jnp.sum(keep_i32, dtype=jnp.int32)
    dst = jnp.where(keep, jnp.cumsum(keep_i32) - jnp.int32(1), oob)
    st_ray = jnp.full((n_pad,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32).at[dst].set(raw_ray, mode="drop")
    st_high = jnp.zeros((n_pad,), dtype=jnp.float32).at[dst].set(raw_high, mode="drop")
    st_low = jnp.zeros((n_pad,), dtype=jnp.float32).at[dst].set(raw_low, mode="drop")
    st_is_bot = jnp.zeros((n_pad,), dtype=jnp.uint8).at[dst].set(raw_is_bot, mode="drop")
    return n_st, st_ray, st_high, st_low, st_is_bot


@jax.jit
def _grounded_stretches_mask_gpu(
    st_ray: jax.Array,
    st_high: jax.Array,
    st_low: jax.Array,
    n_st: jax.Array,
    bottom: jax.Array,
) -> jax.Array:
    """Conservative VRAM `_to_the_bottom` mask on stretches sorted descending by height within each ray."""
    n_pad = int(st_ray.shape[0])
    idx = jnp.arange(n_pad, dtype=jnp.int32)
    valid = idx < n_st
    # Reversing puts each ray's stretches in ascending height order (lowest first).
    r_valid = valid[::-1]
    r_ray = st_ray[::-1]
    r_high = st_high[::-1]
    r_low = st_low[::-1]

    prev_valid = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), r_valid[:-1]])
    prev_ray = jnp.concatenate([jnp.full((1,), jnp.int32(-1), dtype=jnp.int32), r_ray[:-1]])
    prev_high = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float32), r_high[:-1]])

    same_prev = r_valid & prev_valid & (r_ray == prev_ray)
    eps = jnp.float32(_SAME + 1e-3)
    fresh = r_valid & ((~same_prev) | (r_low > prev_high + eps))
    comp_id = jnp.cumsum(fresh.astype(jnp.int32)) - jnp.int32(1)
    comp_bot = fresh & (r_low <= bottom + eps)

    def seg_or(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b[0], jnp.where(a[0] == b[0], a[1] | b[1], b[1])

    _, seg_grounded = jax.lax.associative_scan(seg_or, (comp_id, comp_bot))
    grounded_rev = r_valid & seg_grounded
    return grounded_rev[::-1]


@functools.partial(jax.jit, static_argnames=("clip_window",))
def _uncovered_mask_for_window_gpu(  # noqa: PLR0917
    st_ray: jax.Array,
    st_high: jax.Array,
    st_low: jax.Array,
    active_mask: jax.Array,
    global_col_of_ray: jax.Array,
    real_gcol: jax.Array,
    real_lo_up: jax.Array,
    real_hi_dn: jax.Array,
    w_lo: jax.Array,
    w_hi: jax.Array,
    *,
    clip_window: bool,
) -> jax.Array:
    """Return a conservative mask of stretches NOT guaranteed wholly covered by a single span of `real`."""
    lo = jnp.clip(st_low, w_lo, w_hi) if clip_window else st_low
    hi = jnp.clip(st_high, w_lo, w_hi) if clip_window else st_high
    long_enough = active_mask & ((hi - lo) > jnp.float32(_SAME - 1e-3))

    cells_pad = int(global_col_of_ray.shape[0])
    safe_ray = jnp.clip(st_ray, jnp.int32(0), jnp.int32(cells_pad - 1))
    gcol = global_col_of_ray[safe_ray]
    real_cap = int(real_gcol.shape[0])
    lo_idx = jnp.searchsorted(real_gcol, gcol, side="left").astype(jnp.int32)
    hi_idx = jnp.searchsorted(real_gcol, gcol, side="right").astype(jnp.int32)

    lo_margin = jnp.where(lo == jnp.rint(lo), jnp.float32(0.0), jnp.float32(1e-5))
    hi_margin = jnp.where(hi == jnp.rint(hi), jnp.float32(0.0), jnp.float32(1e-5))
    target_lo = lo - lo_margin
    target_hi = hi + hi_margin
    last_real = jnp.int32(real_cap - 1)

    def _bsearch_step(_: jax.Array, state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        l_i, r_i = state
        active = l_i < r_i
        mid = (l_i + r_i) >> jnp.int32(1)
        safe_mid = jnp.minimum(mid, last_real)
        le = real_lo_up[safe_mid] <= target_lo
        return jnp.where(active & le, mid + jnp.int32(1), l_i), jnp.where(active & (~le), mid, r_i)

    end_l, _ = jax.lax.fori_loop(0, 12, _bsearch_step, (lo_idx, hi_idx))
    cand = end_l - jnp.int32(1)
    safe_cand = jnp.clip(cand, jnp.int32(0), last_real)
    covered = (
        (cand >= lo_idx) & (cand < hi_idx) & (real_lo_up[safe_cand] <= target_lo) & (real_hi_dn[safe_cand] >= target_hi)
    )
    return long_enough & (~covered)


@functools.partial(jax.jit, static_argnames=("cells_pad",))
def _expand_suspect_ray_mask_gpu(
    st_ray: jax.Array,
    suspect_mask: jax.Array,
    valid_mask: jax.Array,
    *,
    cells_pad: int,
) -> jax.Array:
    """Keep all `valid_mask` stretches on any ray that has at least one `suspect_mask` stretch."""
    safe_ray = jnp.where(suspect_mask, st_ray, jnp.int32(cells_pad))
    ray_hit = jnp.zeros((cells_pad,), dtype=jnp.bool_).at[safe_ray].set(True, mode="drop")
    safe_valid = jnp.clip(st_ray, jnp.int32(0), jnp.int32(cells_pad - 1))
    return valid_mask & ray_hit[safe_valid]


@jax.jit
def _compact_stretches_by_mask_gpu(
    st_ray: jax.Array,
    st_high: jax.Array,
    st_low: jax.Array,
    st_is_bot: jax.Array,
    keep_mask: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact stretches flagged by `keep_mask` into prefix-dense VRAM arrays for sliced D2H readback."""
    n_pad = int(st_ray.shape[0])
    keep_i32 = keep_mask.astype(jnp.int32)
    n_keep = jnp.sum(keep_i32, dtype=jnp.int32)
    oob = jnp.int32(n_pad)
    dst = jnp.where(keep_mask, jnp.cumsum(keep_i32) - jnp.int32(1), oob)
    return (
        n_keep,
        jnp.full((n_pad,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32).at[dst].set(st_ray, mode="drop"),
        jnp.zeros((n_pad,), dtype=jnp.float32).at[dst].set(st_high, mode="drop"),
        jnp.zeros((n_pad,), dtype=jnp.float32).at[dst].set(st_low, mode="drop"),
        jnp.zeros((n_pad,), dtype=jnp.uint8).at[dst].set(st_is_bot, mode="drop"),
    )


def pack_real_spans_conservative_f32(
    real_gcol: npt.NDArray[np.int32],
    real_lo: npt.NDArray[np.float64],
    real_hi: npt.NDArray[np.float64],
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Upload sorted disjoint `real` spans to VRAM with directed float32 rounding (`lo` +inf, `hi` -inf)."""
    n = len(real_gcol)
    r_pad = _select_stretch_cap(max(n, 1), interpret=interpret)
    if n == 0:
        with JAX_DEVICE_LOCK:
            return jax.device_put(
                (
                    np.full(r_pad, _SENTINEL_RAY, dtype=np.int32),
                    np.zeros(r_pad, dtype=np.float32),
                    np.zeros(r_pad, dtype=np.float32),
                )
            )
    lo_f32 = real_lo.astype(np.float32)
    hi_f32 = real_hi.astype(np.float32)
    lo_up = np.where(lo_f32.astype(np.float64) < real_lo, np.nextafter(lo_f32, np.float32(np.inf)), lo_f32)
    hi_dn = np.where(hi_f32.astype(np.float64) > real_hi, np.nextafter(hi_f32, np.float32(-np.inf)), hi_f32)
    with JAX_DEVICE_LOCK:
        return jax.device_put(
            (
                _pad_1d(real_gcol, r_pad, _SENTINEL_RAY),
                _pad_1d(lo_up, r_pad, 0.0),
                _pad_1d(hi_dn, r_pad, 0.0),
            )
        )


__all__ = [
    "PALLAS_RASTER_BLOCK",
    "PALLAS_SCAN_BLOCK",
    "_GPU_DEPTHS_MIN_HITS",
    "_GPU_RASTER_MIN_PAIRS",
    "_compact_stretches_by_mask_gpu",
    "_expand_suspect_ray_mask_gpu",
    "_grounded_stretches_mask_gpu",
    "_sort_and_stretches_vram_gpu",
    "_uncovered_mask_for_window_gpu",
    "depths_batch_gpu",
    "depths_gpu",
    "fill_fields_batch_gpu_device",
    "fill_fields_from_gpu_batch_device",
    "fill_layers_batch_gpu",
    "gpu_hullfield_available",
    "merge_spans_batch_gpu",
    "pack_real_spans_conservative_f32",
    "solid_stretches_batch_gpu",
    "stand_thin_walls_gpu",
    "vertical_hits_chunk_gpu",
]
