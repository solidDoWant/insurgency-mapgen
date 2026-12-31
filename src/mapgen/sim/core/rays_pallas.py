"""Fused Pallas-Triton sphere-traced ray-ring kernel with CPU interpret support.

Computes the same ``(norm_dist, norm_floor_delta, low_cover)`` ray-ring channels as
``mapgen.sim.core.sight.cast_ray_ring_sdf`` using one Triton program per ``(batch, agent)``
pair vectorized across all ``R_rays`` (power of 2, ``>= 16``) in registers.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Final, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton

from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH, STANCE_HEIGHTS, STEP_HEIGHT
from mapgen.sim.rays import FLOOR_SCALE
from mapgen.sim.rays import RANGE as DEFAULT_RAY_RANGE

RayKind = Literal["view", "walk", "bullet", "blast", "thing", "sound"]
RAY_KINDS: Final[tuple[RayKind, ...]] = ("view", "walk", "bullet", "blast", "thing", "sound")

# Per-kind collision policy: (blocks_glass, blocks_grate, uses_hull_clearance).
_RAY_KIND_POLICY: Final[dict[str, tuple[bool, bool, bool]]] = {
    "view": (False, False, False),
    "walk": (True, True, True),
    "bullet": (True, False, False),
    "blast": (True, False, False),
    "thing": (True, True, False),
    "sound": (True, False, False),
}

DEFAULT_SDF_STEPS: Final = 8
LONG_LINE_RANGE: Final = 800.0
DEFAULT_LONG_SDF_STEPS: Final = 64
MAX_ADAPTIVE_SDF_STEPS: Final = 256
MAX_RAY_OPEN_STEPS: Final = 512
DEFAULT_SDF_MIN_STEP: Final = 1.0
DEFAULT_SDF_EPS: Final = 0.5
LONG_LINE_EPS: Final = 0.05
SDF_OVER_RELAX: Final = 1.6
MIN_PALLAS_RAYS: Final = 16

# Fixed-point int16 packing for multi-floor ray-ring grids: 0.25u uniform resolution across
# [-8191.75, +8191.75] units with -32768 (0x8000) as NaN / invalid-layer sentinel.
# Each int32 stores (free_i16 << 16) | uint16(floor_i16), so all L_pad=4 layers fit in 16 bytes.
HULL_RAY_PACKED_SCALE: Final[float] = 0.25
HULL_RAY_PACKED_INV_SCALE: Final[float] = 4.0
HULL_RAY_PACKED_MAX_ABS: Final[float] = 8191.75
HULL_RAY_PACKED_NAN_I16: Final[int] = -32768
HULL_RAY_PACKED_NAN: Final[int] = -2147450880  # int32((0x8000 << 16) | 0x8000)


def pack_hull_ray_grid(
    floor_grid: Any,
    free_grid: Any | None = None,
) -> np.ndarray[Any, np.dtype[np.int32]] | None:
    """Pack 3D ``(L, W, H)`` floor and optional free grids into coalesced ``int32[W, H, L_pad]``.

    Each ``int32`` packs ``(floor_i16, free_i16)`` at ``0.25u`` fixed-point resolution
    (``[-8191.75, +8191.75]`` units, ``-32768`` = ``NaN``/invalid) with the layer axis
    padded to the next power of two so Triton loads all layers for a cell in ONE coalesced
    vectorized load. Returns ``None`` when ``floor_grid`` is not a 3D floating-point array
    or any finite floor height exceeds ``±8191.75`` units.
    """
    floor_np = np.asarray(floor_grid)
    if floor_np.ndim != 3 or not np.issubdtype(floor_np.dtype, np.floating):
        return None
    num_layers, width, height = int(floor_np.shape[0]), int(floor_np.shape[1]), int(floor_np.shape[2])
    if num_layers <= 0 or width <= 0 or height <= 0:
        return None

    floor_f32 = floor_np.astype(np.float32, copy=False)
    floor_finite = np.isfinite(floor_f32)
    if bool(np.any(floor_finite)) and float(np.max(np.abs(floor_f32[floor_finite]))) > HULL_RAY_PACKED_MAX_ABS:
        return None

    floor_whl = np.transpose(floor_f32, (1, 2, 0))
    floor_fin_whl = np.transpose(floor_finite, (1, 2, 0))
    floor_safe = np.where(floor_fin_whl, floor_whl, np.float32(0.0))
    floor_q = np.where(
        floor_fin_whl,
        np.clip(np.rint(floor_safe * np.float32(HULL_RAY_PACKED_INV_SCALE)), -32767.0, 32767.0),
        float(HULL_RAY_PACKED_NAN_I16),
    ).astype(np.int16)

    if free_grid is not None:
        free_np = np.asarray(free_grid)
        if free_np.ndim != 3 or tuple(int(d) for d in free_np.shape) != (num_layers, width, height):
            return None
        free_f32 = free_np.astype(np.float32, copy=False)
        free_whl = np.transpose(free_f32, (1, 2, 0))
        free_fin_whl = np.isfinite(free_whl)
        free_safe = np.where(free_fin_whl, free_whl, np.float32(0.0))
        free_q = np.where(
            free_fin_whl,
            np.clip(np.rint(free_safe * np.float32(HULL_RAY_PACKED_INV_SCALE)), -32767.0, 32767.0),
            float(HULL_RAY_PACKED_NAN_I16),
        ).astype(np.int16)
    else:
        free_q = np.full((width, height, num_layers), HULL_RAY_PACKED_NAN_I16, dtype=np.int16)

    packed_valid = (free_q.astype(np.int32) << np.int32(16)) | floor_q.view(np.uint16).astype(np.int32)
    packed_layers = 1 << (num_layers - 1).bit_length()
    if packed_layers == num_layers:
        return np.ascontiguousarray(packed_valid, dtype=np.int32)
    out = np.full((width, height, packed_layers), HULL_RAY_PACKED_NAN, dtype=np.int32)
    out[:, :, :num_layers] = packed_valid
    return out


@dataclass(frozen=True, slots=True)
class _TraceCfg:
    num_agents: int
    num_rays: int
    chunk_rays: int
    ray_stride: int
    batched_origin: bool
    has_floor: bool
    has_crouch: bool
    has_alive_mask: bool
    has_full_mask: bool
    sdf_shape: tuple[int, int]
    floor_shape: tuple[int, int]
    crouch_shape: tuple[int, int]
    cell_size: float
    max_range: float
    steps: int
    min_step: float
    eps: float
    long_refine: bool


@dataclass(frozen=True, slots=True)
class _MultifloorTraceCfg:
    num_agents: int
    num_rays: int
    chunk_rays: int
    ray_stride: int
    batched_origin: bool
    num_layers: int
    has_free: bool
    has_alive_mask: bool
    has_full_mask: bool
    use_packed: bool
    grid_shape: tuple[int, int]
    cell_size: float
    max_range: float
    steps: int


def multifloor_dda_steps(steps: int | None, max_range: float, cell_size: float) -> int:
    """Resolve grid-DDA step budget covering ``max_range`` at every angle."""
    if steps is not None:
        return max(1, int(steps))
    return math.ceil(float(max_range) * math.sqrt(2.0) / max(float(cell_size), 1e-3)) + 2


def effective_sdf_steps(steps: int | None, max_range: float, cell_size: float) -> int:
    """Resolve sphere-tracing step count, expanding budget for long lines when omitted."""
    if steps is not None:
        return max(0, int(steps))
    if max_range <= LONG_LINE_RANGE:
        return DEFAULT_SDF_STEPS
    probe_stride = max(float(cell_size) * 0.75, 1.0)
    needed = math.ceil(float(max_range) / probe_stride) + 2
    return max(DEFAULT_LONG_SDF_STEPS, min(MAX_ADAPTIVE_SDF_STEPS, needed))


def is_valid_pallas_ray_count(num_rays: int) -> bool:
    """Return ``True`` when ``num_rays`` is a power of two at least ``MIN_PALLAS_RAYS``."""
    return num_rays >= MIN_PALLAS_RAYS and (num_rays & (num_rays - 1)) == 0


def is_valid_pallas_ray_stride(num_rays: int, ray_stride: int) -> bool:
    """Return ``True`` when ``ray_stride`` is a positive power of two dividing ``num_rays``."""
    if ray_stride < 1 or (ray_stride & (ray_stride - 1)) != 0:
        return False
    if num_rays == 0:
        return True
    return num_rays >= ray_stride and (num_rays % ray_stride) == 0


def pallas_triton_available() -> bool:
    """Return ``True`` only when running on a GPU backend and Pallas-Triton imports cleanly."""
    try:
        if jax.default_backend() != "gpu":
            return False
        importlib.import_module("jax.experimental.pallas.triton")
    except Exception:
        return False
    return True


def _as_2d_f32(grid: jax.Array) -> jax.Array:
    """Extract layer 0 if 3D and cast to ``float32``."""
    return (grid[0] if grid.ndim == 3 else grid).astype(jnp.float32)


def _as_2d_bool(grid: jax.Array) -> jax.Array:
    """Extract layer 0 if 3D and cast to ``bool``."""
    return (grid[0] if grid.ndim == 3 else grid).astype(jnp.bool_)


def _validate_ray_kind(kind: str) -> tuple[bool, bool, bool]:
    """Validate ray kind and return ``(blocks_glass, blocks_grate, uses_hull_clearance)``."""
    policy = _RAY_KIND_POLICY.get(kind)
    if policy is None:
        raise ValueError(f"Unknown ray kind {kind!r}; expected one of {RAY_KINDS}")
    return policy


def _prepare_optional_grid(grid: jax.Array | None) -> tuple[bool, jax.Array, tuple[int, int]]:
    """Normalize an optional 2D/3D grid into ``(present, array_2d, (width, height))``."""
    if grid is None:
        return False, jnp.zeros((1, 1), dtype=jnp.float32), (1, 1)
    grid_2d = _as_2d_f32(grid)
    return True, grid_2d, (int(grid_2d.shape[0]), int(grid_2d.shape[1]))


def _sample_sdf_bilinear_vec(
    sdf_ref: Any,
    px: jax.Array,
    py: jax.Array,
    ox: jax.Array,
    oy: jax.Array,
    *,
    shape: tuple[int, int],
    cell_size: float,
) -> jax.Array:
    """Bilinearly sample a 2D clearance SDF ref for a vector of ray positions."""
    width, height = shape
    cs = jnp.float32(cell_size)
    half, zero, one = jnp.float32(0.5), jnp.float32(0.0), jnp.float32(1.0)
    u = (px - ox) / cs - half
    v = (py - oy) / cs - half
    inside = (
        (px >= ox)
        & (px <= ox + jnp.float32(width * cell_size))
        & (py >= oy)
        & (py <= oy + jnp.float32(height * cell_size))
    )
    u_floor, v_floor = jnp.floor(u), jnp.floor(v)
    i0 = jnp.clip(u_floor.astype(jnp.int32), 0, width - 1)
    j0 = jnp.clip(v_floor.astype(jnp.int32), 0, height - 1)
    i1, j1 = jnp.clip(i0 + 1, 0, width - 1), jnp.clip(j0 + 1, 0, height - 1)
    fu, fv = jnp.clip(u - u_floor, zero, one), jnp.clip(v - v_floor, zero, one)
    val = (
        (one - fu) * (one - fv) * sdf_ref[i0, j0]
        + fu * (one - fv) * sdf_ref[i1, j0]
        + (one - fu) * fv * sdf_ref[i0, j1]
        + fu * fv * sdf_ref[i1, j1]
    )
    return jnp.where(inside, val, jnp.float32(-cell_size))


def _sample_floor_nearest_vec(
    floor_ref: Any,
    px: jax.Array,
    py: jax.Array,
    ox: jax.Array,
    oy: jax.Array,
    *,
    fallback_z: jax.Array,
    shape: tuple[int, int],
    cell_size: float,
) -> jax.Array:
    """Nearest-sample a 2D floor-height ref with finite fallback for a vector of ray positions."""
    width, height = shape
    cs = jnp.float32(cell_size)
    ix = jnp.floor((px - ox) / cs).astype(jnp.int32)
    iy = jnp.floor((py - oy) / cs).astype(jnp.int32)
    inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    raw = floor_ref[jnp.clip(ix, 0, width - 1), jnp.clip(iy, 0, height - 1)]
    return jnp.where(inside & jnp.isfinite(raw), raw, fallback_z)


def _any_lane_triton(mask: jax.Array) -> jax.Array:
    """Triton-safe reduction equivalent to ``jnp.any(mask)`` using ``reduce_max``."""
    return jnp.max(mask.astype(jnp.int32)) > jnp.int32(0)


def _trace_ring_vec(
    sdf_ref: Any,
    floor_ref: Any | None,
    *,
    origin_xyz: tuple[jax.Array, jax.Array, jax.Array],
    dir_xy: tuple[jax.Array, jax.Array],
    grid_origin: tuple[jax.Array, jax.Array],
    sdf_shape: tuple[int, int],
    cfg: _TraceCfg,
) -> tuple[jax.Array, jax.Array]:
    """Run SDF sphere tracing across all ``num_rays`` lanes in registers with early exit."""
    x0, y0, z0 = origin_xyz
    dx, dy = dir_xy
    ox, oy = grid_origin
    max_r = jnp.float32(cfg.max_range)
    min_s = jnp.float32(cfg.min_step)
    eff_eps = jnp.float32(min(cfg.eps, LONG_LINE_EPS) if cfg.long_refine else cfg.eps)
    over_relax = jnp.float32(SDF_OVER_RELAX)
    probe_stride = jnp.float32(max(cfg.cell_size * 0.75, cfg.min_step))
    half = jnp.float32(0.5)
    max_steps = jnp.int32(cfg.steps)
    t_init = jnp.full((cfg.chunk_rays,), jnp.float32(0.0), dtype=jnp.float32)
    alive_init = jnp.full((cfg.chunk_rays,), True, dtype=jnp.bool_)
    low_floor_init = jnp.full((cfg.chunk_rays,), z0, dtype=jnp.float32)

    def cond(state: tuple[jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        _, alive, _, step = state
        return _any_lane_triton(alive) & (step < max_steps)

    def body(
        state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        t, alive, low_floor, step = state
        px, py = x0 + dx * t, y0 + dy * t
        d = _sample_sdf_bilinear_vec(sdf_ref, px, py, ox, oy, shape=sdf_shape, cell_size=cfg.cell_size)
        if floor_ref is not None:
            sample_z = _sample_floor_nearest_vec(
                floor_ref, px, py, ox, oy, fallback_z=z0, shape=cfg.floor_shape, cell_size=cfg.cell_size
            )
            low_floor = jnp.where(alive, jnp.minimum(low_floor, sample_z), low_floor)
        moving = alive & (d > eff_eps) & (t < max_r)
        safe_t = jnp.minimum(max_r, t + jnp.maximum(min_s, d))
        if cfg.long_refine:
            over_step = jnp.maximum(min_s, d * over_relax)
            is_grazing = d < probe_stride
            cand_step = jnp.where(is_grazing, jnp.maximum(over_step, probe_stride), over_step)
            cand_t = jnp.minimum(max_r, t + cand_step)
            mid_t = half * (t + cand_t)
            d_cand = _sample_sdf_bilinear_vec(
                sdf_ref, x0 + dx * cand_t, y0 + dy * cand_t, ox, oy, shape=sdf_shape, cell_size=cfg.cell_size
            )
            d_mid = _sample_sdf_bilinear_vec(
                sdf_ref, x0 + dx * mid_t, y0 + dy * mid_t, ox, oy, shape=sdf_shape, cell_size=cfg.cell_size
            )
            or_ok = (d_cand > eff_eps) & (d_mid > eff_eps) & (d + d_cand >= (cand_t - t))
            probe_ok = (d_cand > eff_eps) & (d_mid > eff_eps)
            accept = jnp.where(is_grazing, probe_ok, or_ok)
            next_t = jnp.where(moving, jnp.where(accept, cand_t, safe_t), t)
        else:
            next_t = jnp.where(moving, safe_t, t)
        next_alive = moving & (next_t < max_r)
        return next_t, next_alive, low_floor, step + jnp.int32(1)

    t_out, _, low_floor_out, _ = jax.lax.while_loop(cond, body, (t_init, alive_init, low_floor_init, jnp.int32(0)))
    return t_out, low_floor_out - z0


def _validate_inputs(pos: jax.Array, yaw: jax.Array, origin_xy: jax.Array, num_rays: int) -> tuple[int, int]:
    """Validate array shapes and ray count, returning ``(batch, num_agents)``."""
    if pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError(f"pos must have shape (B, A, 3), got {pos.shape}")
    batch, num_agents = int(pos.shape[0]), int(pos.shape[1])
    if yaw.shape != (batch, num_agents):
        raise ValueError(f"yaw must have shape {(batch, num_agents)}, got {yaw.shape}")
    if (origin_xy.ndim == 1 and origin_xy.shape != (2,)) or (origin_xy.ndim == 2 and origin_xy.shape != (batch, 2)):
        raise ValueError(f"origin_xy must have shape (2,) or {(batch, 2)}, got {origin_xy.shape}")
    if origin_xy.ndim not in (1, 2):
        raise ValueError(f"origin_xy must have shape (2,) or (B, 2), got {origin_xy.shape}")
    if num_rays != 0 and not is_valid_pallas_ray_count(num_rays):
        raise ValueError(f"num_rays must be 0 or a power of 2 >= {MIN_PALLAS_RAYS}, got {num_rays}")
    return batch, num_agents


def _build_compiler_params(num_rays: int, *, interpret: bool) -> Any:
    """Build Pallas-Triton ``CompilerParams`` on GPU runs, or ``None`` for interpret mode."""
    if interpret or not pallas_triton_available():
        return None
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    return triton_mod.CompilerParams(num_warps=1 if num_rays <= 64 else 4)


def _ray_chunk_angles(
    yaw: jax.Array,
    chunk_id: jax.Array,
    *,
    chunk_rays: int,
    ray_stride: int,
    deg_to_rad_f: float,
    angle_step_f: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute ``(cos, sin)`` unit directions for the active ray chunk."""
    k = jnp.arange(0, chunk_rays, dtype=jnp.int32)
    ray_idx = (k * jnp.int32(ray_stride) + chunk_id if ray_stride > 1 else k).astype(jnp.float32)
    angles = yaw * jnp.float32(deg_to_rad_f) + ray_idx * jnp.float32(angle_step_f)
    return jnp.cos(angles), jnp.sin(angles)


def _prepare_staggered_args(
    *,
    batch: int,
    num_agents: int,
    num_rays: int,
    stride: int,
    prev_ray_ring: jax.Array | None,
    phase: jax.Array | None,
    full_refresh_mask: jax.Array | None,
) -> tuple[
    int,
    jax.ShapeDtypeStruct,
    tuple[int, ...],
    jax.Array,
    bool,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Validate and normalize staggered-refresh buffers and Pallas grid parameters."""
    if prev_ray_ring is not None and prev_ray_ring.shape != (batch, num_agents, num_rays, 3):
        raise ValueError(f"prev_ray_ring must have shape {(batch, num_agents, num_rays, 3)}, got {prev_ray_ring.shape}")
    if full_refresh_mask is not None and full_refresh_mask.shape != (batch, num_agents):
        raise ValueError(f"full_refresh_mask must have shape {(batch, num_agents)}, got {full_refresh_mask.shape}")
    if phase is not None and phase.shape not in ((), (batch,)):
        raise ValueError(f"phase must have shape () or {(batch,)}, got {phase.shape}")

    total_agents = batch * num_agents
    chunk_rays = num_rays // stride
    if stride == 1:
        prev_dummy = jnp.zeros((1, 1, 1), dtype=jnp.float32)
        return (
            chunk_rays,
            jax.ShapeDtypeStruct((total_agents, num_rays), jnp.float32),
            (total_agents,),
            jnp.zeros((1,), dtype=jnp.int32),
            False,
            jnp.zeros((1,), dtype=jnp.uint8),
            prev_dummy,
            prev_dummy,
            prev_dummy,
        )

    out_spec = jax.ShapeDtypeStruct((total_agents, chunk_rays, stride), jnp.float32)
    phase_i32 = (
        jnp.zeros((batch,), dtype=jnp.int32)
        if phase is None
        else jnp.remainder(jnp.broadcast_to(phase.astype(jnp.int32), (batch,)), jnp.int32(stride))
    )
    has_full_mask = full_refresh_mask is not None
    full_u8 = (
        full_refresh_mask.astype(jnp.uint8).reshape(total_agents)
        if full_refresh_mask is not None
        else jnp.zeros((1,), dtype=jnp.uint8)
    )
    if prev_ray_ring is None:
        prev_zero = jnp.zeros((total_agents, chunk_rays, stride), dtype=jnp.float32)
        prev_dist, prev_floor, prev_low = prev_zero, prev_zero, prev_zero
    else:
        prev_f32 = prev_ray_ring.astype(jnp.float32).reshape(total_agents, chunk_rays, stride, 3)
        prev_dist, prev_floor, prev_low = prev_f32[..., 0], prev_f32[..., 1], prev_f32[..., 2]
    return (
        chunk_rays,
        out_spec,
        (total_agents, stride),
        phase_i32,
        has_full_mask,
        full_u8,
        prev_dist,
        prev_floor,
        prev_low,
    )


def _make_kernel(cfg: _TraceCfg) -> Any:
    """Create the Pallas-Triton kernel function parameterized only by static Python config."""
    deg_to_rad_f = float(np.pi / 180.0)
    angle_step_f = float(2.0 * np.pi / cfg.num_rays)
    inv_max_range_f = float(1.0 / cfg.max_range)
    inv_floor_scale_f = float(1.0 / FLOOR_SCALE)

    def kernel(  # noqa: PLR0917
        sdf_ref: Any,
        floor_ref: Any,
        crouch_ref: Any,
        pos_ref: Any,
        yaw_ref: Any,
        orig_ref: Any,
        alive_ref: Any,
        phase_ref: Any,
        full_ref: Any,
        prev_dist_ref: Any,
        prev_floor_ref: Any,
        prev_low_ref: Any,
        out_dist_ref: Any,
        out_floor_ref: Any,
        out_low_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        chunk_id = pl.program_id(1) if cfg.ray_stride > 1 else jnp.int32(0)
        zero, one, neg_one = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(-1.0)
        inv_range = jnp.float32(inv_max_range_f)

        def _run_trace() -> tuple[jax.Array, jax.Array, jax.Array]:
            origin_xyz = (pos_ref[pid, 0], pos_ref[pid, 1], pos_ref[pid, 2])
            if cfg.batched_origin:
                b_idx = pid // cfg.num_agents
                grid_origin = (orig_ref[b_idx, 0], orig_ref[b_idx, 1])
            else:
                grid_origin = (orig_ref[0], orig_ref[1])

            dir_xy = _ray_chunk_angles(
                yaw_ref[pid],
                chunk_id,
                chunk_rays=cfg.chunk_rays,
                ray_stride=cfg.ray_stride,
                deg_to_rad_f=deg_to_rad_f,
                angle_step_f=angle_step_f,
            )

            stand_dist, floor_delta = _trace_ring_vec(
                sdf_ref,
                floor_ref if cfg.has_floor else None,
                origin_xyz=origin_xyz,
                dir_xy=dir_xy,
                grid_origin=grid_origin,
                sdf_shape=cfg.sdf_shape,
                cfg=cfg,
            )
            if cfg.has_crouch:
                crouch_dist, _ = _trace_ring_vec(
                    crouch_ref,
                    None,
                    origin_xyz=origin_xyz,
                    dir_xy=dir_xy,
                    grid_origin=grid_origin,
                    sdf_shape=cfg.crouch_shape,
                    cfg=cfg,
                )
                low_cover = jnp.maximum(crouch_dist - stand_dist, zero) * inv_range
            else:
                low_cover = jnp.full((cfg.chunk_rays,), zero, dtype=jnp.float32)

            return (
                jnp.clip(stand_dist * inv_range, zero, one),
                jnp.clip(floor_delta * jnp.float32(inv_floor_scale_f), neg_one, one),
                jnp.clip(low_cover, zero, one),
            )

        def _copy_prev() -> tuple[jax.Array, jax.Array, jax.Array]:
            return (
                prev_dist_ref[pid, :, chunk_id],
                prev_floor_ref[pid, :, chunk_id],
                prev_low_ref[pid, :, chunk_id],
            )

        def _skip_trace() -> tuple[jax.Array, jax.Array, jax.Array]:
            zeros = jnp.full((cfg.chunk_rays,), zero, dtype=jnp.float32)
            return zeros, zeros, zeros

        def _run_live() -> tuple[jax.Array, jax.Array, jax.Array]:
            if cfg.ray_stride == 1:
                return _run_trace()
            b_idx = pid // cfg.num_agents
            need_trace = chunk_id == phase_ref[b_idx]
            if cfg.has_full_mask:
                need_trace = need_trace | (full_ref[pid] != jnp.uint8(0))
            return jax.lax.cond(need_trace, _run_trace, _copy_prev)

        if cfg.has_alive_mask:
            out_dist, out_floor, out_low = jax.lax.cond(
                alive_ref[pid] != jnp.uint8(0),
                _run_live,
                _skip_trace,
            )
        else:
            out_dist, out_floor, out_low = _run_live()

        if cfg.ray_stride > 1:
            out_dist_ref[pid, :, chunk_id] = out_dist
            out_floor_ref[pid, :, chunk_id] = out_floor
            out_low_ref[pid, :, chunk_id] = out_low
        else:
            out_dist_ref[pid, :] = out_dist
            out_floor_ref[pid, :] = out_floor
            out_low_ref[pid, :] = out_low

    return kernel


def _cell_reachable_3d_fused_vec(
    floor_ref: Any,
    free_ref: Any | None,
    ix: jax.Array,
    iy: jax.Array,
    *,
    active_mask: jax.Array,
    stand_z: jax.Array,
    crouch_z: jax.Array,
    stand_h: jax.Array,
    crouch_h: jax.Array,
    cfg: _MultifloorTraceCfg,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(stand_ok, stand_sup, crouch_ok, crouch_sup)`` loading each layer once with masked loads."""
    width, height = cfg.grid_shape
    inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    load_mask = active_mask & inside
    cx = jnp.clip(ix, 0, width - 1)
    cy = jnp.clip(iy, 0, height - 1)
    nan_f = jnp.float32(jnp.nan)
    neg_inf = jnp.float32(-1e30)
    step_h = jnp.float32(STEP_HEIGHT)

    stand_any = jnp.full((cfg.chunk_rays,), False, dtype=jnp.bool_)
    stand_sup = jnp.full((cfg.chunk_rays,), neg_inf, dtype=jnp.float32)
    stand_lim = stand_z + step_h

    if free_ref is not None:
        crouch_any = jnp.full((cfg.chunk_rays,), False, dtype=jnp.bool_)
        crouch_sup = jnp.full((cfg.chunk_rays,), neg_inf, dtype=jnp.float32)
        crouch_lim = crouch_z + step_h
    else:
        crouch_any = stand_any
        crouch_sup = stand_sup
        crouch_lim = stand_lim

    for layer_idx in range(cfg.num_layers):
        row = jnp.int32(layer_idx * width) + cx
        f_l = pltriton.load(floor_ref.at[row, cy], mask=load_mask, other=nan_f)
        f_finite = load_mask & jnp.isfinite(f_l)
        s_ok_l = f_finite & (f_l <= stand_lim)
        if free_ref is not None:
            free_l = pltriton.load(free_ref.at[row, cy], mask=load_mask, other=nan_f)
            free_finite = jnp.isfinite(free_l)
            ceil_l = f_l + free_l
            s_ok_l = s_ok_l & free_finite & (ceil_l >= (jnp.maximum(stand_z, f_l) + stand_h))
            c_ok_l = f_finite & (f_l <= crouch_lim) & free_finite & (ceil_l >= (jnp.maximum(crouch_z, f_l) + crouch_h))
            crouch_sup = jnp.where(c_ok_l & ((~crouch_any) | (f_l > crouch_sup)), f_l, crouch_sup)
            crouch_any = crouch_any | c_ok_l
        stand_sup = jnp.where(s_ok_l & ((~stand_any) | (f_l > stand_sup)), f_l, stand_sup)
        stand_any = stand_any | s_ok_l

    out_stand_sup = jnp.where(stand_any, stand_sup, stand_z)
    out_crouch_sup = jnp.where(crouch_any, crouch_sup, crouch_z) if free_ref is not None else out_stand_sup
    return stand_any, out_stand_sup, crouch_any, out_crouch_sup


def _cell_reachable_3d_packed_vec(
    packed_ref: Any,
    ix: jax.Array,
    iy: jax.Array,
    *,
    active_mask: jax.Array,
    stand_z: jax.Array,
    crouch_z: jax.Array,
    stand_h: jax.Array,
    crouch_h: jax.Array,
    cfg: _MultifloorTraceCfg,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(stand_ok, stand_sup, crouch_ok, crouch_sup)`` via ONE coalesced packed ``int32`` load."""
    width, height = cfg.grid_shape
    inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    load_mask = active_mask & inside
    cx = jnp.clip(ix, 0, width - 1)
    cy = jnp.clip(iy, 0, height - 1)
    cell_idx = cx * jnp.int32(height) + cy
    layer_idx = jnp.arange(0, cfg.num_layers, dtype=jnp.int32)
    mask_2d = jnp.broadcast_to(load_mask[:, None], (cfg.chunk_rays, cfg.num_layers))
    raw = pltriton.load(
        packed_ref.at[cell_idx[:, None], layer_idx[None, :]],
        mask=mask_2d,
        other=jnp.int32(HULL_RAY_PACKED_NAN),
    )

    shift16 = jnp.int32(16)
    nan_i32 = jnp.int32(HULL_RAY_PACKED_NAN_I16)
    scale = jnp.float32(HULL_RAY_PACKED_SCALE)
    neg_inf = jnp.float32(-1e30)
    neg_inf_thresh = jnp.float32(-1e20)
    step_h = jnp.float32(STEP_HEIGHT)

    floor_codes = jnp.right_shift(jnp.left_shift(raw, shift16), shift16)
    f_finite = mask_2d & (floor_codes != nan_i32)
    f_l = floor_codes.astype(jnp.float32) * scale
    stand_lim = (stand_z + step_h)[:, None]
    s_ok_l = f_finite & (f_l <= stand_lim)

    if cfg.has_free:
        free_codes = jnp.right_shift(raw, shift16)
        free_finite = free_codes != nan_i32
        free_l = free_codes.astype(jnp.float32) * scale
        ceil_l = f_l + free_l
        s_ok_l = s_ok_l & free_finite & (ceil_l >= (jnp.maximum(stand_z[:, None], f_l) + stand_h))
        crouch_lim = (crouch_z + step_h)[:, None]
        c_ok_l = (
            f_finite & (f_l <= crouch_lim) & free_finite & (ceil_l >= (jnp.maximum(crouch_z[:, None], f_l) + crouch_h))
        )
        crouch_sup = jnp.max(jnp.where(c_ok_l, f_l, neg_inf), axis=1)
        crouch_any = crouch_sup > neg_inf_thresh
        out_crouch_sup = jnp.where(crouch_any, crouch_sup, crouch_z)
        stand_sup = jnp.max(jnp.where(s_ok_l, f_l, neg_inf), axis=1)
        stand_any = stand_sup > neg_inf_thresh
        out_stand_sup = jnp.where(stand_any, stand_sup, stand_z)
        return stand_any, out_stand_sup, crouch_any, out_crouch_sup

    stand_sup = jnp.max(jnp.where(s_ok_l, f_l, neg_inf), axis=1)
    stand_any = stand_sup > neg_inf_thresh
    out_stand_sup = jnp.where(stand_any, stand_sup, stand_z)
    return stand_any, out_stand_sup, stand_any, out_stand_sup


def _eval_multifloor_cell_vec(
    floor_ref: Any,
    free_ref: Any | None,
    ix: jax.Array,
    iy: jax.Array,
    *,
    active_mask: jax.Array,
    stand_z: jax.Array,
    crouch_z: jax.Array,
    stand_h: jax.Array,
    crouch_h: jax.Array,
    cfg: _MultifloorTraceCfg,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Dispatch cell reachability evaluation to packed or unpacked multi-floor loader."""
    if cfg.use_packed:
        return _cell_reachable_3d_packed_vec(
            floor_ref,
            ix,
            iy,
            active_mask=active_mask,
            stand_z=stand_z,
            crouch_z=crouch_z,
            stand_h=stand_h,
            crouch_h=crouch_h,
            cfg=cfg,
        )
    return _cell_reachable_3d_fused_vec(
        floor_ref,
        free_ref,
        ix,
        iy,
        active_mask=active_mask,
        stand_z=stand_z,
        crouch_z=crouch_z,
        stand_h=stand_h,
        crouch_h=crouch_h,
        cfg=cfg,
    )


def _init_dda_rays_vec(
    origin_xy: tuple[jax.Array, jax.Array],
    dir_xy: tuple[jax.Array, jax.Array],
    grid_origin: tuple[jax.Array, jax.Array],
    cfg: _MultifloorTraceCfg,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Initialize grid DDA cell indices, step directions, and boundary distances for ``num_rays``."""
    x0, y0 = origin_xy
    dx, dy = dir_xy
    ox, oy = grid_origin
    cs = jnp.float32(cfg.cell_size)
    one, inf = jnp.float32(1.0), jnp.float32(1e30)
    eps_dir, neg_eps_dir = jnp.float32(1e-7), jnp.float32(-1e-7)
    pos_one_i, neg_one_i, zero_i = jnp.int32(1), jnp.int32(-1), jnp.int32(0)

    gx0 = (x0 - ox) / cs
    gy0 = (y0 - oy) / cs
    ix0 = jnp.full((cfg.chunk_rays,), jnp.floor(gx0).astype(jnp.int32), dtype=jnp.int32)
    iy0 = jnp.full((cfg.chunk_rays,), jnp.floor(gy0).astype(jnp.int32), dtype=jnp.int32)

    has_x, has_y = jnp.abs(dx) > eps_dir, jnp.abs(dy) > eps_dir
    step_x = jnp.where(dx > eps_dir, pos_one_i, jnp.where(dx < neg_eps_dir, neg_one_i, zero_i))
    step_y = jnp.where(dy > eps_dir, pos_one_i, jnp.where(dy < neg_eps_dir, neg_one_i, zero_i))
    safe_dx, safe_dy = jnp.where(has_x, dx, one), jnp.where(has_y, dy, one)
    next_bx = jnp.where(step_x > 0, (ix0 + 1).astype(jnp.float32), ix0.astype(jnp.float32))
    next_by = jnp.where(step_y > 0, (iy0 + 1).astype(jnp.float32), iy0.astype(jnp.float32))
    t_max_x0 = jnp.where(has_x, (next_bx - gx0) * cs / safe_dx, inf)
    t_max_y0 = jnp.where(has_y, (next_by - gy0) * cs / safe_dy, inf)
    t_delta_x = jnp.where(has_x, jnp.abs(cs / safe_dx), inf)
    t_delta_y = jnp.where(has_y, jnp.abs(cs / safe_dy), inf)
    return ix0, iy0, step_x, step_y, t_max_x0, t_max_y0, t_delta_x, t_delta_y


def _trace_multifloor_dda_stand_only_vec(
    floor_ref: Any,
    *,
    dda_init: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    s_z0: jax.Array,
    s_ok0: jax.Array,
    low0: jax.Array,
    z0: jax.Array,
    stand_h: jax.Array,
    crouch_h: jax.Array,
    cfg: _MultifloorTraceCfg,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run stand-only 2D grid DDA when no headroom ``free_grid`` is provided."""
    ix0, iy0, step_x, step_y, t_max_x0, t_max_y0, t_delta_x, t_delta_y = dda_init
    max_r = jnp.float32(cfg.max_range)
    max_steps = jnp.int32(cfg.steps)
    t_init = jnp.full((cfg.chunk_rays,), jnp.float32(0.0), dtype=jnp.float32)

    def cond_stand(
        state: tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ],
    ) -> jax.Array:
        return _any_lane_triton(state[5]) & (state[8] < max_steps)

    def body_stand(
        state: tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ],
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        ix, iy, tmx, tmy, s_z, s_alive, low_floor, s_t, step = state
        go_x = tmx <= tmy
        t_next = jnp.minimum(tmx, tmy)
        reached_max = t_next >= max_r
        s_can_step = s_alive & (~reached_max)
        nx_i = jnp.where(s_can_step & go_x, ix + step_x, ix)
        ny_i = jnp.where(s_can_step & (~go_x), iy + step_y, iy)
        ntmx = jnp.where(s_can_step & go_x, tmx + t_delta_x, tmx)
        ntmy = jnp.where(s_can_step & (~go_x), tmy + t_delta_y, tmy)
        s_ok, s_sup, _c_ok, _c_sup = _eval_multifloor_cell_vec(
            floor_ref,
            None,
            nx_i,
            ny_i,
            active_mask=s_can_step,
            stand_z=s_z,
            crouch_z=s_z,
            stand_h=stand_h,
            crouch_h=crouch_h,
            cfg=cfg,
        )
        s_stepped = s_can_step & s_ok
        next_s_t = jnp.where(s_alive & reached_max, max_r, jnp.where(s_can_step, t_next, s_t))
        next_s_z = jnp.where(s_stepped, s_sup, s_z)
        next_low = jnp.where(s_stepped, jnp.minimum(low_floor, s_sup), low_floor)
        return nx_i, ny_i, ntmx, ntmy, next_s_z, s_stepped, next_low, next_s_t, step + jnp.int32(1)

    init_stand = (ix0, iy0, t_max_x0, t_max_y0, s_z0, s_ok0, low0, t_init, jnp.int32(0))
    _, _, _, _, _, s_alive_out, low_out, s_t_out, _ = jax.lax.while_loop(cond_stand, body_stand, init_stand)
    stand_dist = jnp.minimum(max_r, jnp.where(s_alive_out, max_r, s_t_out))
    return stand_dist, low_out - z0, stand_dist


def _trace_multifloor_dda_fused_vec(
    floor_ref: Any,
    free_ref: Any | None,
    *,
    origin_xyz: tuple[jax.Array, jax.Array, jax.Array],
    dir_xy: tuple[jax.Array, jax.Array],
    grid_origin: tuple[jax.Array, jax.Array],
    stand_h: jax.Array,
    crouch_h: jax.Array,
    cfg: _MultifloorTraceCfg,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run fused stand+crouch 2D grid DDA over multi-floor ``(L, W, H)`` grids in a single pass."""
    x0, y0, z0 = origin_xyz
    max_r = jnp.float32(cfg.max_range)
    dda_init = _init_dda_rays_vec((x0, y0), dir_xy, grid_origin, cfg)
    ix0, iy0, step_x, step_y, t_max_x0, t_max_y0, t_delta_x, t_delta_y = dda_init
    z0_vec = jnp.full((cfg.chunk_rays,), z0, dtype=jnp.float32)
    all_true = jnp.full((cfg.chunk_rays,), True, dtype=jnp.bool_)
    s_ok0, s_sup0, c_ok0, c_sup0 = _eval_multifloor_cell_vec(
        floor_ref,
        free_ref,
        ix0,
        iy0,
        active_mask=all_true,
        stand_z=z0_vec,
        crouch_z=z0_vec,
        stand_h=stand_h,
        crouch_h=crouch_h,
        cfg=cfg,
    )
    s_z0 = jnp.where(s_ok0, s_sup0, z0_vec)
    low0 = jnp.where(s_ok0, jnp.minimum(z0_vec, s_sup0), z0_vec)
    if not cfg.has_free:
        return _trace_multifloor_dda_stand_only_vec(
            floor_ref,
            dda_init=dda_init,
            s_z0=s_z0,
            s_ok0=s_ok0,
            low0=low0,
            z0=z0,
            stand_h=stand_h,
            crouch_h=crouch_h,
            cfg=cfg,
        )

    max_steps = jnp.int32(cfg.steps)
    t_init = jnp.full((cfg.chunk_rays,), jnp.float32(0.0), dtype=jnp.float32)
    c_z0 = jnp.where(c_ok0, c_sup0, z0_vec)

    def cond_fused(
        state: tuple[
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
            jax.Array,
            jax.Array,
        ],
    ) -> jax.Array:
        return _any_lane_triton(state[5] | state[9]) & (state[11] < max_steps)

    def body_fused(
        state: tuple[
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
            jax.Array,
            jax.Array,
        ],
    ) -> tuple[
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
        jax.Array,
        jax.Array,
    ]:
        ix, iy, tmx, tmy, s_z, s_alive, low_floor, s_t, c_z, c_alive, c_t, step = state
        go_x = tmx <= tmy
        t_next = jnp.minimum(tmx, tmy)
        reached_max = t_next >= max_r
        s_can_step = s_alive & (~reached_max)
        c_can_step = c_alive & (~reached_max)
        active_ray = s_can_step | c_can_step
        nx_i = jnp.where(active_ray & go_x, ix + step_x, ix)
        ny_i = jnp.where(active_ray & (~go_x), iy + step_y, iy)
        ntmx = jnp.where(active_ray & go_x, tmx + t_delta_x, tmx)
        ntmy = jnp.where(active_ray & (~go_x), tmy + t_delta_y, tmy)
        s_ok, s_sup, c_ok, c_sup = _eval_multifloor_cell_vec(
            floor_ref,
            free_ref,
            nx_i,
            ny_i,
            active_mask=active_ray,
            stand_z=s_z,
            crouch_z=c_z,
            stand_h=stand_h,
            crouch_h=crouch_h,
            cfg=cfg,
        )
        s_stepped = s_can_step & s_ok
        c_stepped = c_can_step & c_ok
        next_s_t = jnp.where(s_alive & reached_max, max_r, jnp.where(s_can_step, t_next, s_t))
        next_c_t = jnp.where(c_alive & reached_max, max_r, jnp.where(c_can_step, t_next, c_t))
        next_s_z = jnp.where(s_stepped, s_sup, s_z)
        next_c_z = jnp.where(c_stepped, c_sup, c_z)
        next_low = jnp.where(s_stepped, jnp.minimum(low_floor, s_sup), low_floor)
        return (
            nx_i,
            ny_i,
            ntmx,
            ntmy,
            next_s_z,
            s_stepped,
            next_low,
            next_s_t,
            next_c_z,
            c_stepped,
            next_c_t,
            step + jnp.int32(1),
        )

    init_fused = (ix0, iy0, t_max_x0, t_max_y0, s_z0, s_ok0, low0, t_init, c_z0, c_ok0, t_init, jnp.int32(0))
    _, _, _, _, _, s_alive_out, low_out, s_t_out, _, c_alive_out, c_t_out, _ = jax.lax.while_loop(
        cond_fused, body_fused, init_fused
    )
    stand_dist = jnp.minimum(max_r, jnp.where(s_alive_out, max_r, s_t_out))
    crouch_dist = jnp.minimum(max_r, jnp.where(c_alive_out, max_r, c_t_out))
    return stand_dist, low_out - z0, crouch_dist


def _make_multifloor_kernel(cfg: _MultifloorTraceCfg) -> Any:
    """Create the Pallas-Triton kernel for fused stand+crouch multi-floor 3D DDA ray rings."""
    deg_to_rad_f = float(np.pi / 180.0)
    angle_step_f = float(2.0 * np.pi / cfg.num_rays)
    inv_max_range_f = float(1.0 / cfg.max_range)
    inv_floor_scale_f = float(1.0 / FLOOR_SCALE)
    stand_h_f = float(STANCE_HEIGHTS[0])
    crouch_h_f = float(STANCE_HEIGHTS[1])

    def kernel(  # noqa: PLR0917
        floor_ref: Any,
        free_ref: Any,
        pos_ref: Any,
        yaw_ref: Any,
        orig_ref: Any,
        alive_ref: Any,
        phase_ref: Any,
        full_ref: Any,
        prev_dist_ref: Any,
        prev_floor_ref: Any,
        prev_low_ref: Any,
        out_dist_ref: Any,
        out_floor_ref: Any,
        out_low_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        chunk_id = pl.program_id(1) if cfg.ray_stride > 1 else jnp.int32(0)
        zero, one, neg_one = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(-1.0)
        inv_range = jnp.float32(inv_max_range_f)
        eff_free = free_ref if cfg.has_free else None

        def _run_trace() -> tuple[jax.Array, jax.Array, jax.Array]:
            origin_xyz = (pos_ref[pid, 0], pos_ref[pid, 1], pos_ref[pid, 2])
            grid_origin = (
                (orig_ref[pid // cfg.num_agents, 0], orig_ref[pid // cfg.num_agents, 1])
                if cfg.batched_origin
                else (orig_ref[0], orig_ref[1])
            )
            dir_xy = _ray_chunk_angles(
                yaw_ref[pid],
                chunk_id,
                chunk_rays=cfg.chunk_rays,
                ray_stride=cfg.ray_stride,
                deg_to_rad_f=deg_to_rad_f,
                angle_step_f=angle_step_f,
            )

            stand_dist, floor_delta, crouch_dist = _trace_multifloor_dda_fused_vec(
                floor_ref,
                eff_free,
                origin_xyz=origin_xyz,
                dir_xy=dir_xy,
                grid_origin=grid_origin,
                stand_h=jnp.float32(stand_h_f),
                crouch_h=jnp.float32(crouch_h_f),
                cfg=cfg,
            )
            low_cover = (
                jnp.maximum(crouch_dist - stand_dist, zero) * inv_range
                if cfg.has_free
                else jnp.full((cfg.chunk_rays,), zero, dtype=jnp.float32)
            )
            return (
                jnp.clip(stand_dist * inv_range, zero, one),
                jnp.clip(floor_delta * jnp.float32(inv_floor_scale_f), neg_one, one),
                jnp.clip(low_cover, zero, one),
            )

        def _copy_prev() -> tuple[jax.Array, jax.Array, jax.Array]:
            return (
                prev_dist_ref[pid, :, chunk_id],
                prev_floor_ref[pid, :, chunk_id],
                prev_low_ref[pid, :, chunk_id],
            )

        def _skip_trace() -> tuple[jax.Array, jax.Array, jax.Array]:
            zeros = jnp.full((cfg.chunk_rays,), zero, dtype=jnp.float32)
            return zeros, zeros, zeros

        def _run_live() -> tuple[jax.Array, jax.Array, jax.Array]:
            if cfg.ray_stride == 1:
                return _run_trace()
            need_trace = chunk_id == phase_ref[pid // cfg.num_agents]
            if cfg.has_full_mask:
                need_trace = need_trace | (full_ref[pid] != jnp.uint8(0))
            return jax.lax.cond(need_trace, _run_trace, _copy_prev)

        out_dist, out_floor, out_low = (
            jax.lax.cond(alive_ref[pid] != jnp.uint8(0), _run_live, _skip_trace) if cfg.has_alive_mask else _run_live()
        )
        if cfg.ray_stride > 1:
            out_dist_ref[pid, :, chunk_id] = out_dist
            out_floor_ref[pid, :, chunk_id] = out_floor
            out_low_ref[pid, :, chunk_id] = out_low
        else:
            out_dist_ref[pid, :] = out_dist
            out_floor_ref[pid, :] = out_floor
            out_low_ref[pid, :] = out_low

    return kernel


def cast_ray_ring_pallas(  # noqa: PLR0917
    sdf_grid: jax.Array,
    floor_grid: jax.Array | None,
    origin_xy: jax.Array,
    cell_size: float,
    pos: jax.Array,
    yaw: jax.Array,
    num_rays: int,
    max_range: float = DEFAULT_RAY_RANGE,
    steps: int | None = None,
    *,
    min_step: float = DEFAULT_SDF_MIN_STEP,
    eps: float = DEFAULT_SDF_EPS,
    sdf_crouch: jax.Array | None = None,
    free_grid: jax.Array | None = None,
    hull_ray_packed: jax.Array | None = None,
    alive_mask: jax.Array | None = None,
    prev_ray_ring: jax.Array | None = None,
    ray_stride: int = 1,
    phase: jax.Array | None = None,
    full_refresh_mask: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Cast yaw-relative ray rings for a batch of agents via a fused Pallas-Triton kernel.

    Uses multi-floor 3D grid DDA when ``floor_grid`` is 3D ``(L, W, H)`` (checking step height
    and optional ``free_grid`` headroom at the agent's elevation) and 2D SDF sphere tracing
    otherwise. When ``alive_mask`` (``bool[B, A]``) is provided, dead/inactive agent thread
    blocks short-circuit immediately and emit zeros without traversing the grid/SDF.

    When ``ray_stride > 1`` (power of 2 dividing ``num_rays``), launches a 2D
    ``(B * A, ray_stride)`` grid where each thread block handles ``chunk_rays = num_rays //
    ray_stride`` interleaved slots ``k * ray_stride + chunk_id``. Inactive chunks skip DDA/SDF
    traversal entirely and copy their slice directly from ``prev_ray_ring`` (or zeros if
    omitted). Agents with ``full_refresh_mask[b, a] == True`` trace all ``ray_stride`` chunks
    (full ring every tick), while ``False`` agents trace only ``chunk_id == phase[b] %
    ray_stride``.

    Returns ``float32`` array of shape ``(B, A, num_rays, 3)`` with channels
    ``(norm_dist, norm_floor_delta, low_cover)``, matching ``cast_ray_ring_sdf``.
    """
    batch, num_agents = _validate_inputs(pos, yaw, origin_xy, num_rays)
    stride = int(ray_stride)
    if not is_valid_pallas_ray_stride(num_rays, stride):
        raise ValueError(f"ray_stride must be a power of 2 dividing num_rays={num_rays}, got {ray_stride}")
    if alive_mask is not None and alive_mask.shape != (batch, num_agents):
        raise ValueError(f"alive_mask must have shape {(batch, num_agents)}, got {alive_mask.shape}")
    if num_rays == 0 or batch == 0 or num_agents == 0:
        return jnp.zeros((batch, num_agents, num_rays, 3), dtype=jnp.float32)

    total_agents = batch * num_agents
    orig_f32 = origin_xy.astype(jnp.float32)
    has_alive_mask = alive_mask is not None
    alive_u8 = (
        alive_mask.astype(jnp.uint8).reshape(total_agents)
        if alive_mask is not None
        else jnp.ones((1,), dtype=jnp.uint8)
    )
    chunk_rays, out_spec, grid, phase_i32, has_full_mask, full_u8, prev_dist, prev_floor, prev_low = (
        _prepare_staggered_args(
            batch=batch,
            num_agents=num_agents,
            num_rays=num_rays,
            stride=stride,
            prev_ray_ring=prev_ray_ring,
            phase=phase,
            full_refresh_mask=full_refresh_mask,
        )
    )

    use_packed = (
        hull_ray_packed is not None
        and hull_ray_packed.ndim == 3
        and hull_ray_packed.dtype == jnp.int32
        and int(hull_ray_packed.shape[2]) >= 1
        and (int(hull_ray_packed.shape[2]) & (int(hull_ray_packed.shape[2]) - 1)) == 0
    )
    if use_packed or (floor_grid is not None and floor_grid.ndim == 3):
        if use_packed:
            assert hull_ray_packed is not None
            width, height, num_layers = (
                int(hull_ray_packed.shape[0]),
                int(hull_ray_packed.shape[1]),
                int(hull_ray_packed.shape[2]),
            )
            if (
                floor_grid is not None
                and floor_grid.ndim == 3
                and (int(floor_grid.shape[1]), int(floor_grid.shape[2])) != (width, height)
            ):
                raise ValueError(
                    f"hull_ray_packed XY shape {(width, height)} must match floor_grid XY shape "
                    f"{(int(floor_grid.shape[1]), int(floor_grid.shape[2]))}"
                )
            has_free = (
                free_grid is not None
                and free_grid.ndim == 3
                and (int(free_grid.shape[1]), int(free_grid.shape[2])) == (width, height)
            ) or (floor_grid is None)
            floor_2d_packed = hull_ray_packed.reshape(width * height, num_layers)
            free_2d_packed = jnp.zeros((1, 1), dtype=jnp.float32)
        else:
            assert floor_grid is not None
            floor_3d = floor_grid.astype(jnp.float32)
            num_layers, width, height = int(floor_3d.shape[0]), int(floor_3d.shape[1]), int(floor_3d.shape[2])
            floor_2d_packed = floor_3d.reshape(num_layers * width, height)
            if free_grid is not None and free_grid.ndim == 3 and tuple(free_grid.shape) == (num_layers, width, height):
                has_free = True
                free_2d_packed = free_grid.astype(jnp.float32).reshape(num_layers * width, height)
            else:
                has_free = False
                free_2d_packed = jnp.zeros((1, 1), dtype=jnp.float32)
        mf_cfg = _MultifloorTraceCfg(
            num_agents=num_agents,
            num_rays=num_rays,
            chunk_rays=chunk_rays,
            ray_stride=stride,
            batched_origin=orig_f32.ndim == 2,
            num_layers=num_layers,
            has_free=has_free,
            has_alive_mask=has_alive_mask,
            has_full_mask=has_full_mask,
            use_packed=use_packed,
            grid_shape=(width, height),
            cell_size=float(cell_size),
            max_range=float(max_range),
            steps=multifloor_dda_steps(steps, float(max_range), float(cell_size)),
        )
        norm_dist, norm_floor, norm_low = pl.pallas_call(
            _make_multifloor_kernel(mf_cfg),
            out_shape=(out_spec, out_spec, out_spec),
            grid=grid,
            interpret=interpret,
            compiler_params=_build_compiler_params(chunk_rays, interpret=interpret),
            name="cast_ray_ring_pallas_multifloor",
        )(
            floor_2d_packed,
            free_2d_packed,
            pos.astype(jnp.float32).reshape(total_agents, 3),
            yaw.astype(jnp.float32).reshape(total_agents),
            orig_f32,
            alive_u8,
            phase_i32,
            full_u8,
            prev_dist,
            prev_floor,
            prev_low,
        )
        return jnp.stack([norm_dist, norm_floor, norm_low], axis=-1).reshape(batch, num_agents, num_rays, 3)

    sdf_2d = _as_2d_f32(sdf_grid)
    has_floor, floor_2d, floor_shape = _prepare_optional_grid(floor_grid)
    has_crouch, crouch_2d, crouch_shape = _prepare_optional_grid(sdf_crouch)
    resolved_steps = effective_sdf_steps(steps, float(max_range), float(cell_size))
    cfg = _TraceCfg(
        num_agents=num_agents,
        num_rays=num_rays,
        chunk_rays=chunk_rays,
        ray_stride=stride,
        batched_origin=orig_f32.ndim == 2,
        has_floor=has_floor,
        has_crouch=has_crouch,
        has_alive_mask=has_alive_mask,
        has_full_mask=has_full_mask,
        sdf_shape=(int(sdf_2d.shape[0]), int(sdf_2d.shape[1])),
        floor_shape=floor_shape,
        crouch_shape=crouch_shape,
        cell_size=float(cell_size),
        max_range=float(max_range),
        steps=resolved_steps,
        min_step=float(min_step),
        eps=float(eps),
        long_refine=float(max_range) > LONG_LINE_RANGE,
    )
    norm_dist, norm_floor, norm_low = pl.pallas_call(
        _make_kernel(cfg),
        out_shape=(out_spec, out_spec, out_spec),
        grid=grid,
        interpret=interpret,
        compiler_params=_build_compiler_params(chunk_rays, interpret=interpret),
        name="cast_ray_ring_pallas",
    )(
        sdf_2d,
        floor_2d,
        crouch_2d,
        pos.astype(jnp.float32).reshape(total_agents, 3),
        yaw.astype(jnp.float32).reshape(total_agents),
        orig_f32,
        alive_u8,
        phase_i32,
        full_u8,
        prev_dist,
        prev_floor,
        prev_low,
    )
    return jnp.stack([norm_dist, norm_floor, norm_low], axis=-1).reshape(batch, num_agents, num_rays, 3)


def _sample_sdf_bilinear_scalar(
    sdf_2d: jax.Array,
    px: jax.Array,
    py: jax.Array,
    origin_xy: jax.Array,
    cell_size: float,
) -> jax.Array:
    """Bilinearly interpolate a 2D clearance SDF at scalar world coordinates."""
    width, height = int(sdf_2d.shape[0]), int(sdf_2d.shape[1])
    cs = jnp.float32(cell_size)
    half, zero, one = jnp.float32(0.5), jnp.float32(0.0), jnp.float32(1.0)
    ox, oy = origin_xy[0], origin_xy[1]
    u = (px - ox) / cs - half
    v = (py - oy) / cs - half
    inside = (
        (px >= ox)
        & (px <= ox + jnp.float32(width * cell_size))
        & (py >= oy)
        & (py <= oy + jnp.float32(height * cell_size))
    )
    u_floor, v_floor = jnp.floor(u), jnp.floor(v)
    i0 = jnp.clip(u_floor.astype(jnp.int32), 0, width - 1)
    j0 = jnp.clip(v_floor.astype(jnp.int32), 0, height - 1)
    i1, j1 = jnp.clip(i0 + 1, 0, width - 1), jnp.clip(j0 + 1, 0, height - 1)
    fu, fv = jnp.clip(u - u_floor, zero, one), jnp.clip(v - v_floor, zero, one)
    val = (
        (one - fu) * (one - fv) * sdf_2d[i0, j0]
        + fu * (one - fv) * sdf_2d[i1, j0]
        + (one - fu) * fv * sdf_2d[i0, j1]
        + fu * fv * sdf_2d[i1, j1]
    )
    return jnp.where(inside, val, jnp.float32(-cell_size)).astype(jnp.float32)


def _segment_hits_mask_dda(
    mask_2d: jax.Array,
    start_xy: jax.Array,
    end_xy: jax.Array,
    origin_xy: jax.Array,
    cell_size: float,
) -> jax.Array:
    """Return ``True`` if a 2D segment intersects any ``True`` cell via exact grid DDA."""
    width, height = int(mask_2d.shape[0]), int(mask_2d.shape[1])
    cs = jnp.float32(cell_size)
    zero, one, inf = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(1e30)
    gx0 = (start_xy[0] - origin_xy[0]) / cs
    gy0 = (start_xy[1] - origin_xy[1]) / cs
    g_dx = (end_xy[0] - start_xy[0]) / cs
    g_dy = (end_xy[1] - start_xy[1]) / cs

    ix0 = jnp.floor(gx0).astype(jnp.int32)
    iy0 = jnp.floor(gy0).astype(jnp.int32)
    step_x = jnp.where(g_dx > zero, 1, jnp.where(g_dx < zero, -1, 0)).astype(jnp.int32)
    step_y = jnp.where(g_dy > zero, 1, jnp.where(g_dy < zero, -1, 0)).astype(jnp.int32)
    safe_dx = jnp.where(step_x != 0, g_dx, one)
    safe_dy = jnp.where(step_y != 0, g_dy, one)
    next_bx = jnp.where(step_x > 0, (ix0 + 1).astype(jnp.float32), ix0.astype(jnp.float32))
    next_by = jnp.where(step_y > 0, (iy0 + 1).astype(jnp.float32), iy0.astype(jnp.float32))
    t_max_x = jnp.where(step_x != 0, (next_bx - gx0) / safe_dx, inf)
    t_max_y = jnp.where(step_y != 0, (next_by - gy0) / safe_dy, inf)
    t_delta_x = jnp.where(step_x != 0, jnp.abs(one / safe_dx), inf)
    t_delta_y = jnp.where(step_y != 0, jnp.abs(one / safe_dy), inf)

    def body(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], None]:
        ix, iy, tmx, tmy, t_cur, blocked = carry
        active = t_cur <= one
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        cell_hit = mask_2d[jnp.clip(ix, 0, width - 1), jnp.clip(iy, 0, height - 1)]
        blocked = blocked | (active & inside & cell_hit)
        go_x = tmx <= tmy
        next_ix = jnp.where(active & go_x, ix + step_x, ix)
        next_iy = jnp.where(active & (~go_x), iy + step_y, iy)
        next_t = jnp.where(active, jnp.minimum(tmx, tmy), t_cur)
        next_tmx = jnp.where(active & go_x, tmx + t_delta_x, tmx)
        next_tmy = jnp.where(active & (~go_x), tmy + t_delta_y, tmy)
        return (next_ix, next_iy, next_tmx, next_tmy, next_t, blocked), None

    init = (ix0, iy0, t_max_x, t_max_y, zero, jnp.bool_(False))
    (_, _, _, _, _, blocked), _ = jax.lax.scan(body, init, xs=None, length=width + height + 2)
    return blocked


def _segment_open_sdf(
    sdf_2d: jax.Array,
    start_xy: jax.Array,
    end_xy: jax.Array,
    origin_xy: jax.Array,
    cell_size: float,
    *,
    clearance: float,
    eps: float,
    min_step: float,
    steps: int,
) -> jax.Array:
    """Return ``True`` when the 2D segment clears ``sdf_2d > clearance + eps`` end to end."""
    delta = end_xy - start_xy
    dist = jnp.sqrt(jnp.sum(delta * delta))
    safe_dist = jnp.maximum(dist, jnp.float32(1e-6))
    dx = delta[0] / safe_dist
    dy = delta[1] / safe_dist
    thresh = jnp.float32(clearance + eps)
    over_relax = jnp.float32(SDF_OVER_RELAX)
    probe_stride = jnp.float32(max(cell_size * 0.5, min_step))
    min_s = jnp.float32(min_step)
    half = jnp.float32(0.5)

    def sample_margin(t_val: jax.Array) -> jax.Array:
        return (
            _sample_sdf_bilinear_scalar(
                sdf_2d, start_xy[0] + dx * t_val, start_xy[1] + dy * t_val, origin_xy, cell_size
            )
            - thresh
        )

    def body(
        carry: tuple[jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        t, blocked = carry
        active = (~blocked) & (t < dist)
        margin = sample_margin(t)
        hit = active & (margin <= jnp.float32(0.0))
        over_step = jnp.maximum(min_s, margin * over_relax)
        is_grazing = margin < probe_stride
        cand_step = jnp.where(is_grazing, jnp.maximum(over_step, probe_stride), over_step)
        cand_t = jnp.minimum(dist, t + cand_step)
        mid_t = half * (t + cand_t)
        m_cand = sample_margin(cand_t)
        m_mid = sample_margin(mid_t)
        or_ok = (m_cand > jnp.float32(0.0)) & (m_mid > jnp.float32(0.0)) & (margin + m_cand >= (cand_t - t))
        probe_ok = (m_cand > jnp.float32(0.0)) & (m_mid > jnp.float32(0.0))
        accept = jnp.where(is_grazing, probe_ok, or_ok)
        safe_t = jnp.minimum(dist, t + jnp.maximum(min_s, margin))
        next_t = jnp.where(active & (~hit), jnp.where(accept, cand_t, safe_t), t)
        return (next_t, blocked | hit), None

    start_ok = sample_margin(jnp.float32(0.0)) > jnp.float32(0.0)
    end_ok = sample_margin(dist) > jnp.float32(0.0)
    init = (jnp.float32(0.0), ~(start_ok & end_ok))
    (final_t, blocked), _ = jax.lax.scan(body, init, xs=None, length=steps)
    reached = final_t >= dist - jnp.float32(1e-3)
    return (~blocked) & reached


def _build_extra_block_mask(
    sdf_shape: tuple[int, int],
    *,
    blocks_glass: bool,
    blocks_grate: bool,
    glass_mask: jax.Array | None,
    grate_mask: jax.Array | None,
) -> jax.Array | None:
    """Combine active optional glass/grate boolean masks into a single 2D blocking grid."""
    combined: jax.Array | None = None
    for active, mask, name in (
        (blocks_glass, glass_mask, "glass_mask"),
        (blocks_grate, grate_mask, "grate_mask"),
    ):
        if not active or mask is None:
            continue
        mask_2d = _as_2d_bool(mask)
        if mask_2d.shape != sdf_shape:
            raise ValueError(f"{name} shape {mask_2d.shape} must match sdf_grid shape {sdf_shape}")
        combined = mask_2d if combined is None else (combined | mask_2d)
    return combined


def ray_open(
    sdf_grid: jax.Array,
    start_xy: jax.Array,
    end_xy: jax.Array,
    *,
    kind: RayKind,
    origin_xy: jax.Array | None = None,
    cell_size: float = CELL,
    glass_mask: jax.Array | None = None,
    grate_mask: jax.Array | None = None,
    walk_clearance: float = HULL_HALF_WIDTH,
    steps: int | None = None,
    min_step: float = DEFAULT_SDF_MIN_STEP,
    eps: float = LONG_LINE_EPS,
) -> jax.Array:
    """Test whether the straight line from ``start_xy`` to ``end_xy`` is open for ``kind``.

    Requires an explicit keyword-only ``kind`` naming what travels along the ray:
    - ``"view"``: ignores ``glass_mask`` and ``grate_mask``.
    - ``"walk"``: blocked by walls, glass, and grates, requiring ``walk_clearance`` SDF margin.
    - ``"bullet"``, ``"blast"``, ``"sound"``: blocked by walls and glass; pass grates.
    - ``"thing"``: blocked by walls, glass, and grates.

    Supports single ``(2,)``/``(3,)`` endpoints and arbitrarily batched ``(..., 2)``/``(..., 3)``
    endpoints under ``jax.jit``, ``jax.vmap``, and ``jax.disable_jit()``.
    """
    blocks_glass, blocks_grate, uses_hull_clearance = _validate_ray_kind(kind)
    cs = float(cell_size)
    if cs <= 0.0:
        raise ValueError(f"cell_size must be > 0, got {cell_size}")

    sdf_2d = _as_2d_f32(sdf_grid)
    sdf_shape = (int(sdf_2d.shape[0]), int(sdf_2d.shape[1]))
    extra_mask = _build_extra_block_mask(
        sdf_shape,
        blocks_glass=blocks_glass,
        blocks_grate=blocks_grate,
        glass_mask=glass_mask,
        grate_mask=grate_mask,
    )
    orig = jnp.zeros((2,), dtype=jnp.float32) if origin_xy is None else origin_xy.astype(jnp.float32)[:2]
    clearance = float(walk_clearance) if uses_hull_clearance else 0.0
    eff_eps = 0.0 if uses_hull_clearance else float(eps)

    if steps is None:
        grid_diag = math.hypot(sdf_shape[0], sdf_shape[1]) * cs
        diag_steps = math.ceil(grid_diag / max(cs * 0.5, 1.0)) + 2
        resolved_steps = max(DEFAULT_LONG_SDF_STEPS, min(MAX_RAY_OPEN_STEPS, diag_steps))
    else:
        resolved_steps = max(1, int(steps))

    s_xy = start_xy.astype(jnp.float32)[..., :2]
    e_xy = end_xy.astype(jnp.float32)[..., :2]
    batch_shape = jnp.broadcast_shapes(s_xy.shape[:-1], e_xy.shape[:-1])
    s_flat = jnp.broadcast_to(s_xy, (*batch_shape, 2)).reshape(-1, 2)
    e_flat = jnp.broadcast_to(e_xy, (*batch_shape, 2)).reshape(-1, 2)

    def check_one(a: jax.Array, b: jax.Array) -> jax.Array:
        sdf_clear = _segment_open_sdf(
            sdf_2d,
            a,
            b,
            orig,
            cs,
            clearance=clearance,
            eps=eff_eps,
            min_step=float(min_step),
            steps=resolved_steps,
        )
        if extra_mask is None:
            return sdf_clear
        return sdf_clear & (~_segment_hits_mask_dda(extra_mask, a, b, orig, cs))

    out = jax.vmap(check_one)(s_flat, e_flat)
    return out.reshape(batch_shape)


__all__ = [
    "DEFAULT_LONG_SDF_STEPS",
    "DEFAULT_SDF_EPS",
    "DEFAULT_SDF_MIN_STEP",
    "DEFAULT_SDF_STEPS",
    "HULL_RAY_PACKED_INV_SCALE",
    "HULL_RAY_PACKED_MAX_ABS",
    "HULL_RAY_PACKED_NAN",
    "HULL_RAY_PACKED_NAN_I16",
    "HULL_RAY_PACKED_SCALE",
    "LONG_LINE_EPS",
    "LONG_LINE_RANGE",
    "MAX_ADAPTIVE_SDF_STEPS",
    "MIN_PALLAS_RAYS",
    "RAY_KINDS",
    "SDF_OVER_RELAX",
    "RayKind",
    "cast_ray_ring_pallas",
    "effective_sdf_steps",
    "is_valid_pallas_ray_count",
    "is_valid_pallas_ray_stride",
    "multifloor_dda_steps",
    "pack_hull_ray_grid",
    "pallas_triton_available",
    "ray_open",
]
