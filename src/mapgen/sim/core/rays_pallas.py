"""Fused Pallas-Triton sphere-traced ray-ring kernel with CPU interpret support.

Computes the same ``(norm_dist, norm_floor_delta, low_cover)`` ray-ring channels as
``mapgen.sim.core.sight.cast_ray_ring_sdf`` using one Triton program per ``(batch, agent)``
pair vectorized across all ``R_rays`` (power of 2, ``>= 16``) in registers.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from mapgen.sim.rays import FLOOR_SCALE
from mapgen.sim.rays import RANGE as DEFAULT_RAY_RANGE

DEFAULT_SDF_STEPS: Final = 8
DEFAULT_SDF_MIN_STEP: Final = 1.0
DEFAULT_SDF_EPS: Final = 0.5
MIN_PALLAS_RAYS: Final = 16


@dataclass(frozen=True, slots=True)
class _TraceCfg:
    num_agents: int
    num_rays: int
    batched_origin: bool
    has_floor: bool
    has_crouch: bool
    sdf_shape: tuple[int, int]
    floor_shape: tuple[int, int]
    crouch_shape: tuple[int, int]
    cell_size: float
    max_range: float
    steps: int
    min_step: float
    eps: float


def is_valid_pallas_ray_count(num_rays: int) -> bool:
    """Return ``True`` when ``num_rays`` is a power of two at least ``MIN_PALLAS_RAYS``."""
    return num_rays >= MIN_PALLAS_RAYS and (num_rays & (num_rays - 1)) == 0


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
    """Run fixed-step SDF sphere tracing across all ``num_rays`` lanes in registers."""
    x0, y0, z0 = origin_xyz
    dx, dy = dir_xy
    ox, oy = grid_origin
    max_r, min_s, eps_f = jnp.float32(cfg.max_range), jnp.float32(cfg.min_step), jnp.float32(cfg.eps)
    t = jnp.full((cfg.num_rays,), jnp.float32(0.0), dtype=jnp.float32)
    alive = jnp.full((cfg.num_rays,), True, dtype=jnp.bool_)
    low_floor = jnp.full((cfg.num_rays,), z0, dtype=jnp.float32)

    for _ in range(cfg.steps):
        px, py = x0 + dx * t, y0 + dy * t
        d = _sample_sdf_bilinear_vec(sdf_ref, px, py, ox, oy, shape=sdf_shape, cell_size=cfg.cell_size)
        if floor_ref is not None:
            sample_z = _sample_floor_nearest_vec(
                floor_ref, px, py, ox, oy, fallback_z=z0, shape=cfg.floor_shape, cell_size=cfg.cell_size
            )
            low_floor = jnp.where(alive, jnp.minimum(low_floor, sample_z), low_floor)
        moving = alive & (d > eps_f) & (t < max_r)
        next_t = jnp.where(moving, jnp.minimum(max_r, t + jnp.maximum(min_s, d)), t)
        alive = moving & (next_t < max_r)
        t = next_t

    return t, low_floor - z0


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
        out_dist_ref: Any,
        out_floor_ref: Any,
        out_low_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        origin_xyz = (pos_ref[pid, 0], pos_ref[pid, 1], pos_ref[pid, 2])
        if cfg.batched_origin:
            b_idx = pid // cfg.num_agents
            grid_origin = (orig_ref[b_idx, 0], orig_ref[b_idx, 1])
        else:
            grid_origin = (orig_ref[0], orig_ref[1])

        ray_idx = jnp.arange(0, cfg.num_rays, dtype=jnp.int32).astype(jnp.float32)
        angles = yaw_ref[pid] * jnp.float32(deg_to_rad_f) + ray_idx * jnp.float32(angle_step_f)
        dir_xy = (jnp.cos(angles), jnp.sin(angles))
        zero, one, neg_one = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(-1.0)
        inv_range = jnp.float32(inv_max_range_f)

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
            low_cover = jnp.full((cfg.num_rays,), zero, dtype=jnp.float32)

        out_dist_ref[pid, :] = jnp.clip(stand_dist * inv_range, zero, one)
        out_floor_ref[pid, :] = jnp.clip(floor_delta * jnp.float32(inv_floor_scale_f), neg_one, one)
        out_low_ref[pid, :] = jnp.clip(low_cover, zero, one)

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
    steps: int = DEFAULT_SDF_STEPS,
    *,
    min_step: float = DEFAULT_SDF_MIN_STEP,
    eps: float = DEFAULT_SDF_EPS,
    sdf_crouch: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Cast yaw-relative SDF ray rings for a batch of agents via a fused Pallas-Triton kernel.

    Returns ``float32`` array of shape ``(B, A, num_rays, 3)`` with channels
    ``(norm_dist, norm_floor_delta, low_cover)``, matching ``cast_ray_ring_sdf``.
    """
    batch, num_agents = _validate_inputs(pos, yaw, origin_xy, num_rays)
    if num_rays == 0 or batch == 0 or num_agents == 0:
        return jnp.zeros((batch, num_agents, num_rays, 3), dtype=jnp.float32)

    sdf_2d = _as_2d_f32(sdf_grid)
    has_floor, floor_2d, floor_shape = _prepare_optional_grid(floor_grid)
    has_crouch, crouch_2d, crouch_shape = _prepare_optional_grid(sdf_crouch)
    total_agents = batch * num_agents
    orig_f32 = origin_xy.astype(jnp.float32)
    cfg = _TraceCfg(
        num_agents=num_agents,
        num_rays=num_rays,
        batched_origin=orig_f32.ndim == 2,
        has_floor=has_floor,
        has_crouch=has_crouch,
        sdf_shape=(int(sdf_2d.shape[0]), int(sdf_2d.shape[1])),
        floor_shape=floor_shape,
        crouch_shape=crouch_shape,
        cell_size=float(cell_size),
        max_range=float(max_range),
        steps=max(0, int(steps)),
        min_step=float(min_step),
        eps=float(eps),
    )
    out_spec = jax.ShapeDtypeStruct((total_agents, num_rays), jnp.float32)
    norm_dist, norm_floor, norm_low = pl.pallas_call(
        _make_kernel(cfg),
        out_shape=(out_spec, out_spec, out_spec),
        grid=(total_agents,),
        interpret=interpret,
        compiler_params=_build_compiler_params(num_rays, interpret=interpret),
        name="cast_ray_ring_pallas",
    )(
        sdf_2d,
        floor_2d,
        crouch_2d,
        pos.astype(jnp.float32).reshape(total_agents, 3),
        yaw.astype(jnp.float32).reshape(total_agents),
        orig_f32,
    )
    return jnp.stack([norm_dist, norm_floor, norm_low], axis=-1).reshape(batch, num_agents, num_rays, 3)


__all__ = [
    "DEFAULT_SDF_EPS",
    "DEFAULT_SDF_MIN_STEP",
    "DEFAULT_SDF_STEPS",
    "MIN_PALLAS_RAYS",
    "cast_ray_ring_pallas",
    "is_valid_pallas_ray_count",
    "pallas_triton_available",
]
