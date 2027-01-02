"""Pure-JAX perception, visibility, obscurant blocking, and SDF sphere-traced ray rings.

Provides:
- ``bake_clearance_sdf``: offline NumPy/SciPy 2D signed distance field generator in world units.
- ``cast_ray_ring_sdf``: fixed-step sphere-tracing ``jax.lax.scan`` emitting world-aligned
  ``(norm_dist, norm_floor_delta, low_cover)`` features with branchless early wall stop.
- ``step_perception``: batched ``(B, A, A)`` visibility matrix update combining bucketed
  area tables, optional exact 3D collision-mesh BVH eye-to-eye tracing, sight range,
  FOV cones, smoke/fire segment blocking, flash blind/deaf/suppression timers, held
  obscurant look draws, ``last_seen`` memory, and staggered ray-ring refreshes.

All runtime functions avoid ``lax.cond``, ``float64``, and host callbacks (exact 3D BVH
traversal uses ``jax.lax.while_loop`` only when a non-empty ``tables.sight_bvh`` is present).
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import distance_transform_edt

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim.constants import TICK
from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._cuda_perception import cuda_perception_los, cuda_perception_step_pipeline
from mapgen.sim.core.bvh import SightBVH, bvh_segments_blocked
from mapgen.sim.core.doors import (
    active_breakable_blocks,
    active_door_blocks,
    segment_intersects_aabb,
)
from mapgen.sim.core.perception_pallas import (
    dynamic_solid_blocks_pairs_pallas,
    obscurants_blocks_pairs_pallas,
    resolve_perception_use_pallas,
)
from mapgen.sim.core.rays_pallas import (
    DEFAULT_LONG_SDF_STEPS,
    DEFAULT_SDF_EPS,
    DEFAULT_SDF_MIN_STEP,
    DEFAULT_SDF_STEPS,
    LONG_LINE_EPS,
    LONG_LINE_RANGE,
    RAY_KINDS,
    SDF_OVER_RELAX,
    RayKind,
    cast_ray_ring_pallas,
    effective_sdf_steps,
    is_valid_pallas_ray_count,
    is_valid_pallas_ray_stride,
    multifloor_dda_steps,
    pallas_triton_available,
    ray_open,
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
from mapgen.sim.explosive_use import (
    DEFAULT_SMOKE_LIFE_TICKS,
    DEFAULT_SMOKE_RADIUS,
    SMOKE_GROW_SECONDS,
    SMOKE_START_RADIUS,
)
from mapgen.sim.firesight import FLAME_HEIGHT
from mapgen.sim.flash import FLASH_SECONDS
from mapgen.sim.foliage import BOT_RANGE as FOLIAGE_SCRIPTED_RANGE
from mapgen.sim.hullfield import CELL, STANCE_HEIGHTS, STEP_HEIGHT
from mapgen.sim.jaxsuppression import DECAY_PER_SECOND
from mapgen.sim.map import MAX_RANGE
from mapgen.sim.rays import FLOOR_SCALE
from mapgen.sim.rays import RANGE as DEFAULT_RAY_RANGE
from mapgen.sim.sight import IDLE_CONE, LOOK_TICKS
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

DEFAULT_FIRE_RADIUS: Final = 128.0
DEFAULT_FLASH_FULL_TICKS: Final = max(1, round(FLASH_SECONDS / TICK))
DEFAULT_NIGHT_DARK_RANGE_SCALE: Final = 0.25
DEFAULT_NIGHT_LIGHT_SPOT_SCALE: Final = 1.0
DEFAULT_FULL_LIGHT: Final = 300.0
DEFAULT_DARK_MISS_MAX: Final = 0.5
DEFAULT_GLARE_SCALE: Final = 1.0
DEFAULT_GLARE_RANGE: Final = 400.0
DEFAULT_GLARE_BEAM_POWER: Final = 4.0
DEFAULT_GLARE_VIEW_CONE: Final = 90.0
DEFAULT_GLARE_HIDE_CONE: Final = 25.0
DEFAULT_GLARE_FLASHLIGHT_LIGHT: Final = 0.5
_FLASHLIGHT_SHOWS_HALF_ANGLE: Final = SHOWS_HALF_ANGLE[1]
_LASER_SHOWS_HALF_ANGLE: Final = SHOWS_HALF_ANGLE[2]
_CROUCH_EYE_HEIGHT: Final = 44.0
_PRONE_EYE_HEIGHT: Final = 16.0


def _flatten_walkable_grids(
    walkable_grids: Sequence[np.ndarray[Any, Any]],
) -> tuple[list[tuple[bool, int, int]], list[np.ndarray[Any, np.dtype[np.bool_]]]]:
    """Normalize 2D/3D walkability grids into 2D boolean slices with output shape metadata."""
    grid_meta: list[tuple[bool, int, int]] = []
    slices: list[np.ndarray[Any, np.dtype[np.bool_]]] = []
    for grid in walkable_grids:
        arr = np.asarray(grid)
        if arr.ndim == 2:
            walkable = arr.astype(np.bool_) if arr.dtype == np.bool_ else (arr > 0)
            grid_meta.append((False, len(slices), 1))
            slices.append(walkable)
        elif arr.ndim == 3:
            walkable_3d = arr.astype(np.bool_) if arr.dtype == np.bool_ else (arr > 0)
            start = len(slices)
            slices.extend(walkable_3d[layer] for layer in range(walkable_3d.shape[0]))
            grid_meta.append((True, start, int(walkable_3d.shape[0])))
        else:
            raise ValueError(f"walkable_grid must be 2D or 3D, got shape {arr.shape}")
    return grid_meta, slices


def _run_pending_edts(
    pending: Sequence[tuple[int, np.ndarray[Any, np.dtype[np.bool_]]]],
    cs: float,
) -> list[tuple[int, np.ndarray[Any, np.dtype[np.float32]]]]:
    """Run open/solid SciPy EDTs for all non-trivial slices, using up to 4 threads when large."""
    half = 0.5 * cs
    max_slice_size = max(int(w.size) for _, w in pending)
    total_jobs = len(pending) * 2
    out: list[tuple[int, np.ndarray[Any, np.dtype[np.float32]]]] = []
    if total_jobs >= 2 and max_slice_size >= 16_384:
        # SciPy C distance_transform_edt releases the GIL; run up to 4 EDTs concurrently in one pool.
        with ThreadPoolExecutor(max_workers=min(4, total_jobs)) as pool:
            futures = [
                (
                    idx,
                    walkable,
                    pool.submit(distance_transform_edt, walkable, sampling=(cs, cs)),
                    pool.submit(distance_transform_edt, ~walkable, sampling=(cs, cs)),
                )
                for idx, walkable in pending
            ]
            for idx, walkable, fut_open, fut_solid in futures:
                dist_open = np.asarray(fut_open.result(), dtype=np.float64)
                dist_solid = np.asarray(fut_solid.result(), dtype=np.float64)
                out.append((idx, np.where(walkable, dist_open - half, -(dist_solid - half)).astype(np.float32)))
        return out

    for idx, walkable in pending:
        dist_open = np.asarray(distance_transform_edt(walkable, sampling=(cs, cs)), dtype=np.float64)
        dist_solid = np.asarray(distance_transform_edt(~walkable, sampling=(cs, cs)), dtype=np.float64)
        out.append((idx, np.where(walkable, dist_open - half, -(dist_solid - half)).astype(np.float32)))
    return out


def bake_clearance_sdfs(
    walkable_grids: Sequence[np.ndarray[Any, Any]],
    cell_size: float = CELL,
) -> tuple[np.ndarray[Any, np.dtype[np.float32]], ...]:
    """Bake one or more ``float32`` 2D/3D signed clearance SDFs, running up to 4 EDTs concurrently.

    Running both ``walk_stand`` and ``walk_crouch`` through a single call executes all four
    SciPy C ``distance_transform_edt`` transforms concurrently in one 4-worker pool with
    bit-identical results to serial :func:`bake_clearance_sdf` calls.
    """
    cs = float(cell_size)
    if cs <= 0.0:
        raise ValueError(f"cell_size must be > 0, got {cell_size}")
    if not walkable_grids:
        return ()

    grid_meta, slices = _flatten_walkable_grids(walkable_grids)
    results: list[np.ndarray[Any, np.dtype[np.float32]] | None] = [None] * len(slices)
    pending: list[tuple[int, np.ndarray[Any, np.dtype[np.bool_]]]] = []
    for idx, walkable in enumerate(slices):
        w, h = walkable.shape
        max_dist = float(np.hypot(w, h) * cs)
        if not bool(np.any(~walkable)):
            results[idx] = np.full((w, h), max_dist, dtype=np.float32)
        elif not bool(np.any(walkable)):
            results[idx] = np.full((w, h), -max_dist, dtype=np.float32)
        else:
            pending.append((idx, walkable))

    if pending:
        for idx, sdf in _run_pending_edts(pending, cs):
            results[idx] = sdf

    out: list[np.ndarray[Any, np.dtype[np.float32]]] = []
    for is_3d, start, count in grid_meta:
        if is_3d:
            layer_arrays = [results[i] for i in range(start, start + count)]
            out.append(np.stack([a for a in layer_arrays if a is not None], axis=0).astype(np.float32))
        else:
            arr_2d = results[start]
            assert arr_2d is not None
            out.append(arr_2d)
    return tuple(out)


def bake_clearance_sdf(
    walkable_grid: np.ndarray[Any, Any],
    cell_size: float = CELL,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Bake an offline ``float32`` 2D (or per-layer 3D) signed clearance SDF in world units.

    Accepts ``(W, H)`` or ``(L, W, H)`` arrays where ``True`` / ``> 0`` cells are walkable
    and ``False`` / ``<= 0`` cells are solid obstacles.
    """
    return bake_clearance_sdfs((walkable_grid,), cell_size=cell_size)[0]


def _sample_sdf_bilinear(
    sdf_grid: jax.Array,
    xy: jax.Array,
    origin_xy: jax.Array,
    cell_size: float,
) -> jax.Array:
    """Bilinearly interpolate a 2D clearance SDF at world position ``xy`` (cell centers at ``i + 0.5``)."""
    w, h = sdf_grid.shape[0], sdf_grid.shape[1]
    u = (xy[0] - origin_xy[0]) / jnp.float32(cell_size) - jnp.float32(0.5)
    v = (xy[1] - origin_xy[1]) / jnp.float32(cell_size) - jnp.float32(0.5)
    inside = (
        (xy[0] >= origin_xy[0])
        & (xy[0] <= origin_xy[0] + jnp.float32(w * cell_size))
        & (xy[1] >= origin_xy[1])
        & (xy[1] <= origin_xy[1] + jnp.float32(h * cell_size))
    )
    i0 = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, w - 1)
    j0 = jnp.clip(jnp.floor(v).astype(jnp.int32), 0, h - 1)
    i1 = jnp.clip(i0 + 1, 0, w - 1)
    j1 = jnp.clip(j0 + 1, 0, h - 1)
    fu = jnp.clip(u - jnp.floor(u), jnp.float32(0.0), jnp.float32(1.0))
    fv = jnp.clip(v - jnp.floor(v), jnp.float32(0.0), jnp.float32(1.0))

    c00 = sdf_grid[i0, j0].astype(jnp.float32)
    c10 = sdf_grid[i1, j0].astype(jnp.float32)
    c01 = sdf_grid[i0, j1].astype(jnp.float32)
    c11 = sdf_grid[i1, j1].astype(jnp.float32)
    val = (
        (jnp.float32(1.0) - fu) * (jnp.float32(1.0) - fv) * c00
        + fu * (jnp.float32(1.0) - fv) * c10
        + (jnp.float32(1.0) - fu) * fv * c01
        + fu * fv * c11
    )
    return jnp.where(inside, val, jnp.float32(-cell_size)).astype(jnp.float32)


def _sample_floor_nearest(
    floor_grid: jax.Array,
    xy: jax.Array,
    origin_xy: jax.Array,
    cell_size: float,
    fallback_z: jax.Array,
) -> jax.Array:
    """Read nearest floor height from a 2D ``float32`` floor grid with finite fallback."""
    w, h = floor_grid.shape[0], floor_grid.shape[1]
    ix = jnp.floor((xy[0] - origin_xy[0]) / jnp.float32(cell_size)).astype(jnp.int32)
    iy = jnp.floor((xy[1] - origin_xy[1]) / jnp.float32(cell_size)).astype(jnp.int32)
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    val = floor_grid[jnp.clip(ix, 0, w - 1), jnp.clip(iy, 0, h - 1)].astype(jnp.float32)
    return jnp.where(inside & jnp.isfinite(val), val, fallback_z).astype(jnp.float32)


def _sphere_trace_ray(
    sdf_2d: jax.Array,
    floor_2d: jax.Array | None,
    origin_xy: jax.Array,
    cell_size: float,
    pos: jax.Array,
    *,
    direction: jax.Array,
    max_range: float,
    steps: int,
    min_step: float,
    eps: float,
    long_refine: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Trace a single ray with fixed-iteration SDF sphere tracing via ``jax.lax.scan``."""
    start_z = pos[2].astype(jnp.float32)
    max_r = jnp.float32(max_range)
    min_s = jnp.float32(min_step)
    eff_eps = jnp.float32(min(eps, LONG_LINE_EPS) if long_refine else eps)
    over_relax = jnp.float32(SDF_OVER_RELAX)
    probe_stride = jnp.float32(max(cell_size * 0.75, min_step))
    half = jnp.float32(0.5)
    xy0 = pos[:2].astype(jnp.float32)

    def body(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
        t, alive, low_floor = carry
        xy = xy0 + direction * t
        d = _sample_sdf_bilinear(sdf_2d, xy, origin_xy, cell_size)
        if floor_2d is not None:
            sample_z = _sample_floor_nearest(floor_2d, xy, origin_xy, cell_size, start_z)
            low_floor = jnp.where(alive, jnp.minimum(low_floor, sample_z), low_floor)
        moving = alive & (d > eff_eps) & (t < max_r)
        safe_t = jnp.minimum(max_r, t + jnp.maximum(min_s, d))
        if long_refine:
            over_step = jnp.maximum(min_s, d * over_relax)
            is_grazing = d < probe_stride
            cand_step = jnp.where(is_grazing, jnp.maximum(over_step, probe_stride), over_step)
            cand_t = jnp.minimum(max_r, t + cand_step)
            mid_t = half * (t + cand_t)
            d_cand = _sample_sdf_bilinear(sdf_2d, xy0 + direction * cand_t, origin_xy, cell_size)
            d_mid = _sample_sdf_bilinear(sdf_2d, xy0 + direction * mid_t, origin_xy, cell_size)
            or_ok = (d_cand > eff_eps) & (d_mid > eff_eps) & (d + d_cand >= (cand_t - t))
            probe_ok = (d_cand > eff_eps) & (d_mid > eff_eps)
            accept = jnp.where(is_grazing, probe_ok, or_ok)
            next_t = jnp.where(moving, jnp.where(accept, cand_t, safe_t), t)
        else:
            next_t = jnp.where(moving, safe_t, t)
        next_alive = moving & (next_t < max_r)
        return (next_t, next_alive, low_floor), None

    init = (jnp.float32(0.0), jnp.bool_(True), start_z)
    (dist, _, low_floor), _ = jax.lax.scan(body, init, xs=None, length=steps)
    return dist.astype(jnp.float32), (low_floor - start_z).astype(jnp.float32)


def _cell_reachable_3d_scalar(
    floor_3d: jax.Array,
    free_3d: jax.Array | None,
    ix: jax.Array,
    iy: jax.Array,
    *,
    cur_z: jax.Array,
    body_h: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(ok, support_z)`` for a single grid cell against ``(L, W, H)`` multi-floor layers."""
    width, height = int(floor_3d.shape[1]), int(floor_3d.shape[2])
    inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    cx = jnp.clip(ix, 0, width - 1)
    cy = jnp.clip(iy, 0, height - 1)
    layers_f = floor_3d[:, cx, cy].astype(jnp.float32)
    limit_z = cur_z + jnp.float32(STEP_HEIGHT)
    reachable = inside & jnp.isfinite(layers_f) & (layers_f <= limit_z)
    if free_3d is not None:
        layers_free = free_3d[:, cx, cy].astype(jnp.float32)
        clears = jnp.isfinite(layers_free) & ((layers_f + layers_free) >= (jnp.maximum(cur_z, layers_f) + body_h))
        reachable = reachable & clears
    any_ok = jnp.any(reachable)
    support = jnp.max(jnp.where(reachable, layers_f, jnp.float32(-1e30)))
    return any_ok, jnp.where(any_ok, support, cur_z).astype(jnp.float32)


def _trace_multifloor_dda_ray(
    floor_3d: jax.Array,
    free_3d: jax.Array | None,
    origin_xy: jax.Array,
    cell_size: float,
    pos: jax.Array,
    *,
    direction: jax.Array,
    body_h: float,
    max_range: float,
    steps: int,
) -> tuple[jax.Array, jax.Array]:
    """Trace a single ray via exact 2D grid DDA over ``(L, W, H)`` multi-floor grids."""
    cs = jnp.float32(cell_size)
    max_r = jnp.float32(max_range)
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    inf = jnp.float32(1e30)
    eps_dir = jnp.float32(1e-7)
    bh = jnp.float32(body_h)

    x0 = pos[0].astype(jnp.float32)
    y0 = pos[1].astype(jnp.float32)
    z0 = pos[2].astype(jnp.float32)
    dx = direction[0].astype(jnp.float32)
    dy = direction[1].astype(jnp.float32)

    gx0 = (x0 - origin_xy[0]) / cs
    gy0 = (y0 - origin_xy[1]) / cs
    ix0 = jnp.floor(gx0).astype(jnp.int32)
    iy0 = jnp.floor(gy0).astype(jnp.int32)

    has_x = jnp.abs(dx) > eps_dir
    has_y = jnp.abs(dy) > eps_dir
    step_x = jnp.where(dx > eps_dir, 1, jnp.where(dx < -eps_dir, -1, 0)).astype(jnp.int32)
    step_y = jnp.where(dy > eps_dir, 1, jnp.where(dy < -eps_dir, -1, 0)).astype(jnp.int32)
    safe_dx = jnp.where(has_x, dx, one)
    safe_dy = jnp.where(has_y, dy, one)
    next_bx = jnp.where(step_x > 0, (ix0 + 1).astype(jnp.float32), ix0.astype(jnp.float32))
    next_by = jnp.where(step_y > 0, (iy0 + 1).astype(jnp.float32), iy0.astype(jnp.float32))
    t_max_x0 = jnp.where(has_x, (next_bx - gx0) * cs / safe_dx, inf)
    t_max_y0 = jnp.where(has_y, (next_by - gy0) * cs / safe_dy, inf)
    t_delta_x = jnp.where(has_x, jnp.abs(cs / safe_dx), inf)
    t_delta_y = jnp.where(has_y, jnp.abs(cs / safe_dy), inf)

    ok0, sup0 = _cell_reachable_3d_scalar(floor_3d, free_3d, ix0, iy0, cur_z=z0, body_h=bh)
    z_init = jnp.where(ok0, sup0, z0)
    low_init = jnp.where(ok0, jnp.minimum(z0, sup0), z0)

    def body(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], None]:
        ix, iy, tmx, tmy, z_cur, alive, low_floor, t_hit = carry
        go_x = tmx <= tmy
        t_next = jnp.minimum(tmx, tmy)
        reached_max = t_next >= max_r
        can_step = alive & (~reached_max)
        nx_i = jnp.where(can_step & go_x, ix + step_x, ix)
        ny_i = jnp.where(can_step & (~go_x), iy + step_y, iy)
        ntmx = jnp.where(can_step & go_x, tmx + t_delta_x, tmx)
        ntmy = jnp.where(can_step & (~go_x), tmy + t_delta_y, tmy)
        cell_ok, sup = _cell_reachable_3d_scalar(floor_3d, free_3d, nx_i, ny_i, cur_z=z_cur, body_h=bh)
        stepped_ok = can_step & cell_ok
        next_t_hit = jnp.where(alive & reached_max, max_r, jnp.where(can_step, t_next, t_hit))
        next_z = jnp.where(stepped_ok, sup, z_cur)
        next_low = jnp.where(stepped_ok, jnp.minimum(low_floor, sup), low_floor)
        return (nx_i, ny_i, ntmx, ntmy, next_z, stepped_ok, next_low, next_t_hit), None

    init = (ix0, iy0, t_max_x0, t_max_y0, z_init, ok0, low_init, zero)
    (_, _, _, _, _, alive_out, low_out, t_out), _ = jax.lax.scan(body, init, xs=None, length=steps)
    final_t = jnp.minimum(max_r, jnp.where(alive_out, max_r, t_out))
    return final_t.astype(jnp.float32), (low_out - z0).astype(jnp.float32)


def _cast_ray_ring_multifloor(
    floor_grid: jax.Array,
    free_grid: jax.Array | None,
    orig: jax.Array,
    directions: jax.Array,
    pos: jax.Array,
    *,
    cell_size: float,
    max_range: float,
    steps: int | None,
) -> jax.Array:
    """Cast a ray ring via 3D multi-floor grid DDA over ``(L, W, H)`` floor and clearance grids."""
    floor_3d = floor_grid.astype(jnp.float32)
    if free_grid is not None and free_grid.ndim == 3 and tuple(free_grid.shape) == tuple(floor_3d.shape):
        free_3d: jax.Array | None = free_grid.astype(jnp.float32)
    else:
        free_3d = None
    dda_steps = multifloor_dda_steps(steps, float(max_range), float(cell_size))
    stand_dist, floor_delta = jax.vmap(
        lambda d: _trace_multifloor_dda_ray(
            floor_3d,
            free_3d,
            orig,
            cell_size,
            pos,
            direction=d,
            body_h=float(STANCE_HEIGHTS[0]),
            max_range=max_range,
            steps=dda_steps,
        )
    )(directions)
    if free_3d is not None:
        crouch_dist, _ = jax.vmap(
            lambda d: _trace_multifloor_dda_ray(
                floor_3d,
                free_3d,
                orig,
                cell_size,
                pos,
                direction=d,
                body_h=float(STANCE_HEIGHTS[1]),
                max_range=max_range,
                steps=dda_steps,
            )
        )(directions)
        low_cover = jnp.maximum(crouch_dist - stand_dist, jnp.float32(0.0)) / jnp.float32(max_range)
    else:
        low_cover = jnp.zeros_like(stand_dist)
    norm_dist = jnp.clip(stand_dist / jnp.float32(max_range), jnp.float32(0.0), jnp.float32(1.0))
    norm_floor = jnp.clip(floor_delta / jnp.float32(FLOOR_SCALE), jnp.float32(-1.0), jnp.float32(1.0))
    norm_low = jnp.clip(low_cover, jnp.float32(0.0), jnp.float32(1.0))
    return jnp.stack([norm_dist, norm_floor, norm_low], axis=-1).astype(jnp.float32)


def cast_ray_ring_sdf(  # noqa: PLR0917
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
    slots: jax.Array | None = None,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Cast a yaw-relative ring of rays via multi-floor 3D DDA or 2D SDF sphere tracing.

    Uses exact 2D grid DDA over ``(L, W, H)`` multi-floor height (and optional ``free_grid``
    headroom) layers when ``floor_grid`` is 3D so walls beneath roofs, skyboxes, or upper
    storeys stop rays at the agent's elevation. Falls back to fixed-step 2D SDF sphere
    tracing when ``floor_grid`` is 2D or ``None``.

    Returns a ``float32`` array of shape ``(len(slots), 3)`` (or ``(num_rays, 3)`` when
    ``slots`` is ``None``) with channels ``(norm_dist, norm_floor_delta, low_cover)``.
    When ``use_pallas`` is ``None``, automatically dispatches to the fused Pallas-Triton
    kernel on GPU for power-of-two ``num_rays >= 16`` when casting a full ring; ``False``
    forces the pure-JAX reference and ``True`` forces Pallas-Triton (raising ``ValueError``
    for invalid ``num_rays``).
    """
    if use_pallas is True:
        if num_rays == 0:
            return jnp.zeros((0, 3), dtype=jnp.float32)
        if not is_valid_pallas_ray_count(num_rays):
            raise ValueError(f"num_rays must be 0 or a power of 2 >= 16 when use_pallas=True, got {num_rays}")
        should_use_pallas = True
    elif use_pallas is False:
        should_use_pallas = False
    else:
        should_use_pallas = slots is None and pallas_triton_available() and is_valid_pallas_ray_count(num_rays)

    if num_rays <= 0:
        return jnp.zeros((0, 3), dtype=jnp.float32)

    if should_use_pallas:
        ring = cast_ray_ring_pallas(
            sdf_grid,
            floor_grid,
            origin_xy,
            cell_size,
            pos[None, None, :],
            jnp.reshape(yaw.astype(jnp.float32), (1, 1)),
            num_rays,
            max_range=max_range,
            steps=steps,
            min_step=min_step,
            eps=eps,
            sdf_crouch=sdf_crouch,
            free_grid=free_grid,
            hull_ray_packed=hull_ray_packed,
        )[0, 0]
        if slots is not None:
            return ring[slots.astype(jnp.int32)]
        return ring

    orig = origin_xy.astype(jnp.float32)
    ray_slots = jnp.arange(num_rays, dtype=jnp.int32) if slots is None else slots.astype(jnp.int32)
    angles = jnp.radians(yaw.astype(jnp.float32)) + ray_slots.astype(jnp.float32) * jnp.float32(2.0 * np.pi / num_rays)
    directions = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1).astype(jnp.float32)

    if floor_grid is not None and floor_grid.ndim == 3:
        return _cast_ray_ring_multifloor(
            floor_grid,
            free_grid,
            orig,
            directions,
            pos,
            cell_size=cell_size,
            max_range=max_range,
            steps=steps,
        )

    resolved_steps = effective_sdf_steps(steps, float(max_range), float(cell_size))
    long_refine = float(max_range) > LONG_LINE_RANGE
    sdf_2d = (sdf_grid[0] if sdf_grid.ndim == 3 else sdf_grid).astype(jnp.float32)
    floor_2d = (
        None if floor_grid is None else (floor_grid[0] if floor_grid.ndim == 3 else floor_grid).astype(jnp.float32)
    )

    def trace_one(grid: jax.Array, d: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _sphere_trace_ray(
            grid,
            floor_2d,
            orig,
            cell_size,
            pos,
            direction=d,
            max_range=max_range,
            steps=resolved_steps,
            min_step=min_step,
            eps=eps,
            long_refine=long_refine,
        )

    stand_dist, floor_delta = jax.vmap(lambda d: trace_one(sdf_2d, d))(directions)
    if sdf_crouch is not None:
        crouch_2d = (sdf_crouch[0] if sdf_crouch.ndim == 3 else sdf_crouch).astype(jnp.float32)
        crouch_dist, _ = jax.vmap(lambda d: trace_one(crouch_2d, d))(directions)
        low_cover = jnp.maximum(crouch_dist - stand_dist, jnp.float32(0.0)) / jnp.float32(max_range)
    else:
        low_cover = jnp.zeros_like(stand_dist)

    norm_dist = jnp.clip(stand_dist / jnp.float32(max_range), jnp.float32(0.0), jnp.float32(1.0))
    norm_floor = jnp.clip(floor_delta / jnp.float32(FLOOR_SCALE), jnp.float32(-1.0), jnp.float32(1.0))
    norm_low = jnp.clip(low_cover, jnp.float32(0.0), jnp.float32(1.0))
    return jnp.stack([norm_dist, norm_floor, norm_low], axis=-1).astype(jnp.float32)


def _lookup_area_sight(
    agents: AgentState,
    tables: SimStaticTables,
) -> jax.Array:
    """Gather pairwise ``(B, A, A)`` base visibility from bucketed ``tables.sight_table``."""
    batch, num_agents = agents.pos.shape[0], agents.pos.shape[1]
    table = tables.sight_table
    if table is None:
        return jnp.ones((batch, num_agents, num_agents), dtype=jnp.bool_)

    area_cap = int(tables.area_centers.shape[-2])
    area_idx = agents.area_idx.astype(jnp.int32)
    valid_area = (area_idx >= 0) & (area_idx < area_cap)
    safe_idx = jnp.clip(area_idx, 0, area_cap - 1)

    if table.ndim == 2:
        vis = table[safe_idx[:, :, None], safe_idx[:, None, :]]
    elif table.ndim == 3:
        b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None, None]
        vis = table[b_idx, safe_idx[:, :, None], safe_idx[:, None, :]]
    elif table.ndim == 4:
        g = table.shape[-1]
        vis = _lookup_coarse_grid(table, safe_idx, agents.pos, tables.area_rects, g, batched=False)
    else:
        g = table.shape[-1]
        vis = _lookup_coarse_grid(table, safe_idx, agents.pos, tables.area_rects, g, batched=True)

    return vis.astype(jnp.bool_) & valid_area[:, :, None] & valid_area[:, None, :]


def _lookup_coarse_grid(
    table: jax.Array,
    area_idx: jax.Array,
    pos: jax.Array,
    area_rects: jax.Array,
    grid_size: int,
    *,
    batched: bool,
) -> jax.Array:
    """Index ``(A, A, G, G)`` or ``(B, A, A, G, G)`` coarse area sight grid by target XY."""
    batch = pos.shape[0]
    last = grid_size - 1
    if area_rects.ndim == 2:
        rect = area_rects[area_idx]  # [B, A, 4]
    else:
        b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None]
        rect = area_rects[b_idx, area_idx]
    x0, y0, x1, y1 = rect[..., 0], rect[..., 1], rect[..., 2], rect[..., 3]
    ix = jnp.clip(
        jnp.round((pos[..., 0] - x0) / jnp.maximum(x1 - x0, jnp.float32(1e-3)) * jnp.float32(last)),
        jnp.float32(0.0),
        jnp.float32(last),
    ).astype(jnp.int32)
    iy = jnp.clip(
        jnp.round((pos[..., 1] - y0) / jnp.maximum(y1 - y0, jnp.float32(1e-3)) * jnp.float32(last)),
        jnp.float32(0.0),
        jnp.float32(last),
    ).astype(jnp.int32)

    if batched:
        b_i = jnp.arange(batch, dtype=jnp.int32)[:, None, None]
        return table[b_i, area_idx[:, :, None], area_idx[:, None, :], ix[:, None, :], iy[:, None, :]]
    return table[area_idx[:, :, None], area_idx[:, None, :], ix[:, None, :], iy[:, None, :]]


def _fov_cone_mask(
    eyes: jax.Array,
    yaw_deg: jax.Array,
    pitch_deg: jax.Array,
    fov_deg: float,
    *,
    diff: jax.Array | None = None,
    dist_sq: jax.Array | None = None,
) -> jax.Array:
    """Vectorized ``(B, A, A)`` FOV cone check matching ``mapgen.sim.sight.in_cone``."""
    gap = (eyes[:, None, :, :] - eyes[:, :, None, :]) if diff is None else diff  # [B, A_view, A_tgt, 3]
    yaw = jnp.radians(yaw_deg.astype(jnp.float32))
    pitch = jnp.radians(pitch_deg.astype(jnp.float32))
    cos_p = jnp.cos(pitch)
    look = jnp.stack([cos_p * jnp.cos(yaw), cos_p * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)
    ahead = jnp.sum(gap * look[:, :, None, :], axis=-1)
    d_sq = jnp.sum(gap * gap, axis=-1) if dist_sq is None else dist_sq
    cos_half_sq = jnp.float32(np.cos(np.radians(fov_deg) * 0.5) ** 2)
    finite_view = jnp.isfinite(yaw_deg)[:, :, None]
    return ((ahead >= jnp.float32(0.0)) & (ahead * ahead >= d_sq * cos_half_sq)) | (~finite_view)


def _smoke_sphere_radius(smoke_ttl: jax.Array, peak_radius: float, smoke_life: int) -> jax.Array:
    """Compute active smoke sphere radii matching the engine grow/hold/shrink curve."""
    life = jnp.float32(max(smoke_life, 1))
    ttl = smoke_ttl.astype(jnp.float32)
    grow_ticks = jnp.float32(max(SMOKE_GROW_SECONDS / TICK, 1.0))
    elapsed = jnp.clip(life - ttl, jnp.float32(0.0), life)
    start_r = jnp.float32(SMOKE_START_RADIUS)
    peak_r = jnp.float32(peak_radius)
    grown = start_r + (peak_r - start_r) * jnp.clip(elapsed / grow_ticks, jnp.float32(0.0), jnp.float32(1.0))
    shrunk = peak_r * jnp.clip(ttl / grow_ticks, jnp.float32(0.0), jnp.float32(1.0))
    return jnp.minimum(grown, shrunk).astype(jnp.float32)


def _smoke_blocks_pairs(
    eyes: jax.Array,
    world: WorldDynamicState,
    peak_radius: float,
    smoke_life: int,
    *,
    diff: jax.Array | None = None,
    dist_sq: jax.Array | None = None,
) -> jax.Array:
    """Vectorized ``(B, A, A)`` segment-sphere intersection test against active smoke clouds."""
    # eyes: [B, A, 3], smoke_pos: [B, K, 3]
    line = (eyes[:, None, :, :] - eyes[:, :, None, :]) if diff is None else diff  # [B, A_i, A_j, 3]
    seg_len_sq = jnp.maximum(
        jnp.sum(line * line, axis=-1) if dist_sq is None else dist_sq,
        jnp.float32(1e-6),
    )[..., None]  # [B, A_i, A_j, 1]
    to_cloud_ak = world.smoke_pos[:, None, :, :].astype(jnp.float32) - eyes[:, :, None, :]  # [B, A_i, K, 3]
    to_cloud_sq_ak = jnp.sum(to_cloud_ak * to_cloud_ak, axis=-1)  # [B, A_i, K]
    along = jnp.einsum("bijd,bikd->bijk", line, to_cloud_ak)
    t = jnp.clip(along / seg_len_sq, jnp.float32(0.0), jnp.float32(1.0))
    cloud_dist_sq = to_cloud_sq_ak[:, :, None, :] - t * (jnp.float32(2.0) * along - t * seg_len_sq)

    radii = _smoke_sphere_radius(world.smoke_ttl, peak_radius, smoke_life)
    active = world.smoke_active & (world.smoke_ttl > 0)
    inside = (cloud_dist_sq <= (radii * radii)[:, None, None, :]) & active[:, None, None, :]
    return jnp.any(inside, axis=-1)


def _fire_blocks_pairs(
    eyes: jax.Array,
    world: WorldDynamicState,
    fire_radius: float,
    *,
    diff: jax.Array | None = None,
) -> jax.Array:
    """Vectorized ``(B, A, A)`` flame cylinder intersection test matching ``firesight.flames_block``."""
    d_xy = (eyes[:, None, :, :2] - eyes[:, :, None, :2]) if diff is None else diff[..., :2]  # [B, A_i, A_j, 2]
    f_ak = eyes[:, :, None, :2] - world.fire_pos[:, None, :, :2].astype(jnp.float32)  # [B, A_i, K, 2]
    ff_ak = jnp.sum(f_ak * f_ak, axis=-1)  # [B, A_i, K]
    dd = jnp.maximum(jnp.sum(d_xy * d_xy, axis=-1), jnp.float32(1e-6))[..., None]  # [B, A_i, A_j, 1]
    r = jnp.float32(fire_radius)
    r_sq = r * r
    half = jnp.einsum("bikd,bijd->bijk", f_ak, d_xy) / dd
    gap = half * half - (ff_ak[:, :, None, :] - r_sq) / dd
    root = jnp.sqrt(jnp.maximum(gap, jnp.float32(0.0)))
    low = jnp.clip(-half - root, jnp.float32(0.0), jnp.float32(1.0))
    high = jnp.clip(-half + root, jnp.float32(0.0), jnp.float32(1.0))
    crosses = (gap > jnp.float32(0.0)) & (low < high)

    za = eyes[:, :, None, None, 2]
    zb = eyes[:, None, :, None, 2]
    z_low = za + low * (zb - za)
    z_high = za + high * (zb - za)
    floor_z = world.fire_pos[:, None, None, :, 2].astype(jnp.float32)
    in_z = (jnp.maximum(z_low, z_high) >= floor_z) & (jnp.minimum(z_low, z_high) <= floor_z + jnp.float32(FLAME_HEIGHT))
    inside_ak = ff_ak < r_sq
    inside_a = inside_ak[:, :, None, :]
    inside_b = inside_ak[:, None, :, :]
    active = world.fire_active & (world.fire_ttl > 0)
    return jnp.any(crosses & in_z & (~inside_a) & (~inside_b) & active[:, None, None, :], axis=-1)


def _aabb_blocks_pairs(
    eyes: jax.Array,
    bounds: jax.Array,
    blocking: jax.Array,
) -> jax.Array:
    """Vectorized ``(B, A, A)`` segment-AABB test against active opaque boxes."""
    p0 = eyes[:, :, None, None, :]
    p1 = eyes[:, None, :, None, :]
    hits = segment_intersects_aabb(p0, p1, bounds[:, None, None, :, :])
    return jnp.any(hits & blocking[:, None, None, :], axis=-1)


def _dynamic_solid_blocks_pairs(
    eyes: jax.Array,
    world: WorldDynamicState,
    tables: SimStaticTables,
) -> jax.Array:
    """Return ``(B, A, A)`` mask blocked by closed doors or intact opaque crates."""
    batch, num_agents = eyes.shape[0], eyes.shape[1]
    blocked = jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_)
    if tables.door_bounds is not None:
        door_bounds, door_blocking = active_door_blocks(world, tables, batch)
        blocked = blocked | _aabb_blocks_pairs(eyes, door_bounds, door_blocking)
    if tables.breakable_bounds is not None:
        brk_bounds, brk_kind, brk_intact = active_breakable_blocks(world, tables, batch)
        # Glass windows allow sight even while intact; only opaque crates block sight.
        opaque_intact = brk_intact & (brk_kind == jnp.int8(BREAKABLE_CRATE))
        blocked = blocked | _aabb_blocks_pairs(eyes, brk_bounds, opaque_intact)
    return blocked


_FOLIAGE_CHUNK_SIZE: Final[int] = 8


def _foliage_chunk_hit(
    eyes: jax.Array,
    line: jax.Array,
    seg_len_sq: jax.Array,
    *,
    centers: jax.Array,
    radii_sq: jax.Array,
    active: jax.Array,
) -> jax.Array:
    """Test ``[B, A, A]`` eye segments against one ``[B_or_1, K, 3]`` chunk of foliage spheres."""
    to_ball = centers[:, None, :, :] - eyes[:, :, None, :]
    to_ball_sq = jnp.sum(to_ball * to_ball, axis=-1)
    along = jnp.einsum("bijd,bifd->bijf", line, to_ball)
    t = jnp.clip(along / seg_len_sq, jnp.float32(0.0), jnp.float32(1.0))
    ball_dist_sq = to_ball_sq[:, :, None, :] - t * (jnp.float32(2.0) * along - t * seg_len_sq)
    return jnp.any((ball_dist_sq <= radii_sq[:, None, None, :]) & active[:, None, None, :], axis=-1)


def _foliage_blocks_pairs(
    eyes: jax.Array,
    feet: jax.Array,
    foliage_spheres: jax.Array,
    *,
    diff: jax.Array | None = None,
    dist_sq: jax.Array | None = None,
    scripted_viewer_mask: jax.Array | None = None,
) -> jax.Array:
    """Vectorized ``(B, A, A)`` segment-sphere sight occlusion test against static map plants.

    Supports unbatched ``float32[F, 4]`` or batched ``float32[B, F, 4]`` spheres storing
    ``(x, y, z, radius)``. Rows with ``radius <= 0`` are inert padding. Processes spheres
    in fixed-size chunks via ``jax.lax.fori_loop`` so peak temporary memory stays
    ``O(B * A * A)`` regardless of sphere count ``F``. Trained viewers are blocked at every
    range; scripted viewers (``scripted_viewer_mask[b, i] == True``) see through plants when
    ``||target_eye - viewer_feet|| < FOLIAGE_SCRIPTED_RANGE`` (250 units).
    """
    batch, num_agents = eyes.shape[0], eyes.shape[1]
    spheres = foliage_spheres.astype(jnp.float32)
    if spheres.ndim == 2:
        centers = spheres[None, :, :3]
        radii = spheres[None, :, 3]
    elif spheres.ndim == 3:
        centers = spheres[:, :, :3]
        radii = spheres[:, :, 3]
    else:
        raise ValueError(f"foliage_spheres must have shape [F, 4] or [B, F, 4], got {spheres.shape}")

    num_spheres = int(centers.shape[1])
    if num_spheres == 0:
        return jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_)

    line = (eyes[:, None, :, :] - eyes[:, :, None, :]) if diff is None else diff
    seg_len_sq = jnp.maximum(
        jnp.sum(line * line, axis=-1) if dist_sq is None else dist_sq,
        jnp.float32(1e-6),
    )[..., None]
    radii_sq = radii * radii
    active = radii > jnp.float32(0.0)

    if num_spheres <= _FOLIAGE_CHUNK_SIZE:
        hit = _foliage_chunk_hit(eyes, line, seg_len_sq, centers=centers, radii_sq=radii_sq, active=active)
    else:
        chunk = _FOLIAGE_CHUNK_SIZE
        num_chunks = (num_spheres + chunk - 1) // chunk
        pad_n = num_chunks * chunk - num_spheres
        if pad_n > 0:
            centers = jnp.pad(centers, ((0, 0), (0, pad_n), (0, 0)), mode="constant", constant_values=jnp.float32(0.0))
            radii_sq = jnp.pad(radii_sq, ((0, 0), (0, pad_n)), mode="constant", constant_values=jnp.float32(0.0))
            active = jnp.pad(active, ((0, 0), (0, pad_n)), mode="constant", constant_values=False)

        def _chunk_body(chunk_idx: jax.Array, acc_hit: jax.Array) -> jax.Array:
            start = chunk_idx * jnp.int32(chunk)
            c_slice = jax.lax.dynamic_slice_in_dim(centers, start, chunk, axis=1)
            r2_slice = jax.lax.dynamic_slice_in_dim(radii_sq, start, chunk, axis=1)
            act_slice = jax.lax.dynamic_slice_in_dim(active, start, chunk, axis=1)
            return acc_hit | _foliage_chunk_hit(
                eyes, line, seg_len_sq, centers=c_slice, radii_sq=r2_slice, active=act_slice
            )

        init_hit = jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_)
        hit = jax.lax.fori_loop(0, num_chunks, _chunk_body, init_hit)

    if scripted_viewer_mask is None:
        return hit
    feet_to_eye = eyes[:, None, :, :] - feet[:, :, None, :].astype(jnp.float32)
    feet_to_eye_sq = jnp.sum(feet_to_eye * feet_to_eye, axis=-1)
    near_clear = scripted_viewer_mask.astype(jnp.bool_)[:, :, None] & (
        feet_to_eye_sq < jnp.float32(FOLIAGE_SCRIPTED_RANGE * FOLIAGE_SCRIPTED_RANGE)
    )
    return hit & (~near_clear)


def _bvh_blocks_pairs(
    eyes: jax.Array,
    cand_mask: jax.Array,
    bvh: SightBVH,
) -> jax.Array:
    """Return ``(B, A, A)`` symmetric mask blocked by the 3D collision-mesh BVH.

    Traces only upper-triangle pairs ``i < j`` where at least one direction passed all
    fast filters (``cand_mask[i, j] | cand_mask[j, i]``), then scatters symmetrically.
    """
    batch, num_agents = eyes.shape[0], eyes.shape[1]
    if num_agents <= 1 or int(bvh.bmin.shape[0]) == 0:
        return jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_)
    tri_i, tri_j = np.triu_indices(num_agents, k=1)
    idx_i = jnp.asarray(tri_i, dtype=jnp.int32)
    idx_j = jnp.asarray(tri_j, dtype=jnp.int32)
    p0 = eyes[:, idx_i, :]
    p1 = eyes[:, idx_j, :]
    need_trace = cand_mask[:, idx_i, idx_j] | cand_mask[:, idx_j, idx_i]
    pair_blocked = bvh_segments_blocked(bvh, p0, p1, active_mask=need_trace)
    blocked = jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_)
    blocked = blocked.at[:, idx_i, idx_j].set(pair_blocked)
    blocked = blocked.at[:, idx_j, idx_i].set(pair_blocked)
    return blocked


def geometric_los_pairs(
    agents: AgentState,
    tables: SimStaticTables,
    *,
    cand_mask: jax.Array | None = None,
) -> jax.Array:
    """Return ``(B, A, A)`` geometric line-of-sight using area visibility and optional 3D BVH.

    Ignores visual obscurants (smoke, fire, flash blindness, darkness, FOV) and dynamic
    opaque obstacles (closed doors, intact crates) so ballistic traces respect static map
    walls without making visual obscurants or penetrable obstacles bulletproof.
    """
    area_vis = _lookup_area_sight(agents, tables)
    if tables.sight_bvh is not None and int(tables.sight_bvh.bmin.shape[0]) > 0:
        eyes = _agent_eyes(agents)
        trace_mask = area_vis if cand_mask is None else (area_vis & cand_mask)
        geom_blocked = _bvh_blocks_pairs(eyes, trace_mask, tables.sight_bvh)
        return area_vis & (~geom_blocked)
    return area_vis


def _refresh_ray_rings(
    ray_ring: jax.Array,
    agents: AgentState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    cur_tick: jax.Array,
    origin_xy: jax.Array | None,
    cell_size: float,
    ray_refresh_stride: int,
    full_refresh_mask: jax.Array | None = None,
) -> jax.Array:
    """Optionally refresh world-aligned SDF ray rings with optional staggered slot strides."""
    if not config.enable_rays or config.caps.rays <= 0 or (tables.hull_sdf_stand is None and tables.hull_grid is None):
        return ray_ring

    batch = agents.pos.shape[0]
    num_rays = int(ray_ring.shape[-2])
    sdf_stand = (
        jnp.zeros((1, 1), dtype=jnp.float32)
        if tables.hull_sdf_stand is None
        else tables.hull_sdf_stand.astype(jnp.float32)
    )
    sdf_crouch = None if tables.hull_sdf_crouch is None else tables.hull_sdf_crouch.astype(jnp.float32)
    floor_grid = (
        None
        if (tables.hull_grid is None or not bool(jnp.issubdtype(tables.hull_grid.dtype, jnp.floating)))
        else tables.hull_grid.astype(jnp.float32)
    )
    free_grid = None if tables.hull_free is None else tables.hull_free.astype(jnp.float32)
    if origin_xy is None:
        orig = jnp.zeros((batch, 2), dtype=jnp.float32)
    elif origin_xy.ndim == 1:
        orig = jnp.broadcast_to(origin_xy.astype(jnp.float32)[None, :], (batch, 2))
    else:
        orig = origin_xy.astype(jnp.float32)

    live = agents.alive & agents.active_mask
    stride = max(1, int(ray_refresh_stride))
    if (
        pallas_triton_available()
        and is_valid_pallas_ray_count(num_rays)
        and is_valid_pallas_ray_stride(num_rays, stride)
    ):
        yaw = jnp.zeros((batch, agents.pos.shape[1]), dtype=jnp.float32)
        return cast_ray_ring_pallas(
            sdf_stand,
            floor_grid,
            orig,
            cell_size,
            agents.pos.astype(jnp.float32),
            yaw,
            num_rays,
            sdf_crouch=sdf_crouch,
            free_grid=free_grid,
            hull_ray_packed=tables.hull_ray_packed,
            alive_mask=live,
            prev_ray_ring=ray_ring if stride > 1 else None,
            ray_stride=stride,
            phase=cur_tick if stride > 1 else None,
            full_refresh_mask=full_refresh_mask if stride > 1 else None,
        ).astype(jnp.float32)

    offsets = jnp.arange(0, num_rays, stride, dtype=jnp.int32)
    phase = jnp.remainder(cur_tick.astype(jnp.int32), jnp.int32(stride))
    slots = (offsets[None, :] + phase[:, None]) % jnp.int32(num_rays)  # [B, S]

    if stride > 1 and full_refresh_mask is not None:
        full_slots = jnp.arange(0, num_rays, dtype=jnp.int32)

        def cast_lane_full(pos_b: jax.Array, orig_b: jax.Array) -> jax.Array:
            return jax.vmap(
                lambda p: cast_ray_ring_sdf(
                    sdf_stand,
                    floor_grid,
                    orig_b,
                    cell_size,
                    p,
                    jnp.float32(0.0),
                    num_rays,
                    sdf_crouch=sdf_crouch,
                    free_grid=free_grid,
                    hull_ray_packed=tables.hull_ray_packed,
                    slots=full_slots,
                )
            )(pos_b)

        full_ring = jax.vmap(cast_lane_full)(agents.pos, orig).astype(jnp.float32)
        slot_in_phase = jnp.remainder(full_slots[None, None, :], jnp.int32(stride)) == phase[:, None, None]
        slot_active = full_refresh_mask.astype(jnp.bool_)[..., None] | slot_in_phase
        refreshed = jnp.where(slot_active[..., None], full_ring, ray_ring).astype(jnp.float32)
        return jnp.where(live[..., None, None], refreshed, jnp.float32(0.0)).astype(jnp.float32)

    def cast_lane(pos_b: jax.Array, orig_b: jax.Array, slots_b: jax.Array, prev_b: jax.Array) -> jax.Array:
        fresh = jax.vmap(
            lambda p: cast_ray_ring_sdf(
                sdf_stand,
                floor_grid,
                orig_b,
                cell_size,
                p,
                jnp.float32(0.0),
                num_rays,
                sdf_crouch=sdf_crouch,
                free_grid=free_grid,
                hull_ray_packed=tables.hull_ray_packed,
                slots=slots_b,
            )
        )(pos_b)
        if stride == 1:
            return fresh
        return prev_b.at[:, slots_b, :].set(fresh)

    refreshed = jax.vmap(cast_lane)(agents.pos, orig, slots, ray_ring).astype(jnp.float32)
    return jnp.where(live[..., None, None], refreshed, jnp.float32(0.0)).astype(jnp.float32)


def _night_pair_range(
    diff: jax.Array,
    yaw: jax.Array,
    sight_range: float,
    gear: GearToggleState | None,
) -> jax.Array:
    """Compute per-pair ``[B, viewer, target]`` visibility range on night maps."""
    dark_range = jnp.float32(sight_range * DEFAULT_NIGHT_DARK_RANGE_SCALE)
    if gear is None:
        return dark_range
    full_range = jnp.float32(sight_range * DEFAULT_NIGHT_LIGHT_SPOT_SCALE)
    viewer_aided = gear.light_on.astype(jnp.bool_) | gear.nvg_on.astype(jnp.bool_)
    # A flashlight only reveals its carrier at full range from the front
    # hemisphere (dot(target_forward_xy, target_to_viewer_xy) > 0); NVG
    # never reveals the wearer.
    target_yaw_rad = jnp.deg2rad(yaw.astype(jnp.float32))
    target_fwd_xy = jnp.stack([jnp.cos(target_yaw_rad), jnp.sin(target_yaw_rad)], axis=-1)
    facing_viewer = jnp.sum(target_fwd_xy[:, None, :, :] * (-diff[..., :2]), axis=-1) > jnp.float32(0.0)
    target_lit = gear.light_on.astype(jnp.bool_)[:, None, :] & facing_viewer
    return jnp.where(viewer_aided[:, :, None] | target_lit, full_range, dark_range)


def _agent_eyes(agents: AgentState) -> jax.Array:
    """Compute world-space eye coordinates ``float32[B, A, 3]`` with stance height and lean offsets."""
    stance_eye = jnp.where(
        agents.stance == STANCE_PRONE,
        jnp.float32(_PRONE_EYE_HEIGHT),
        jnp.where(
            agents.stance == STANCE_CROUCH,
            jnp.float32(_CROUCH_EYE_HEIGHT),
            jnp.float32(EYE_HEIGHT),
        ),
    )
    eye_h = jnp.where(agents.motor.eye_height > jnp.float32(0.0), agents.motor.eye_height, stance_eye)
    rad = jnp.deg2rad(agents.yaw.astype(jnp.float32))
    shot_y = agents.motor.lean_offsets[..., 0].astype(jnp.float32)
    shot_z = agents.motor.lean_offsets[..., 1].astype(jnp.float32)
    eye_x = agents.pos[..., 0] - jnp.sin(rad) * shot_y
    eye_y = agents.pos[..., 1] + jnp.cos(rad) * shot_y
    eye_z = agents.pos[..., 2] + eye_h + shot_z
    return jnp.stack([eye_x, eye_y, eye_z], axis=-1).astype(jnp.float32)


def _lookup_area_light(
    agents: AgentState,
    tables: SimStaticTables,
    full_light: float,
) -> jax.Array:
    """Gather per-agent ``float32[B, A]`` eye light levels, defaulting to ``full_light``."""
    batch, num_agents = agents.pos.shape[0], agents.pos.shape[1]
    full = jnp.float32(full_light)
    table = tables.area_light
    if table is None:
        return jnp.full((batch, num_agents), full, dtype=jnp.float32)
    area_cap = int(table.shape[-1])
    area_idx = agents.area_idx.astype(jnp.int32)
    valid_area = (area_idx >= 0) & (area_idx < area_cap)
    safe_idx = jnp.clip(area_idx, 0, max(area_cap - 1, 0))
    if table.ndim == 1:
        gathered = table[safe_idx].astype(jnp.float32)
    else:
        b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None]
        gathered = table[b_idx, safe_idx].astype(jnp.float32)
    return jnp.where(valid_area, gathered, full).astype(jnp.float32)


def _beam_unit_vectors(yaw_deg: jax.Array, pitch_deg: jax.Array) -> jax.Array:
    """Compute NaN-safe 3D unit view vectors ``float32[B, A, 3]`` from yaw and pitch degrees."""
    safe_yaw = jnp.where(jnp.isfinite(yaw_deg), yaw_deg, jnp.float32(0.0)).astype(jnp.float32)
    safe_pitch = jnp.where(jnp.isfinite(pitch_deg), pitch_deg, jnp.float32(0.0)).astype(jnp.float32)
    y = jnp.radians(safe_yaw)
    p = jnp.radians(safe_pitch)
    cos_p = jnp.cos(p)
    return jnp.stack([cos_p * jnp.cos(y), cos_p * jnp.sin(y), jnp.sin(p)], axis=-1).astype(jnp.float32)


def flashlight_beam_light(
    eyes: jax.Array,
    yaw_deg: jax.Array,
    pitch_deg: jax.Array,
    *,
    sight: jax.Array,
    lit: jax.Array,
) -> jax.Array:
    """Compute ``float32[B, V, T]`` flashlight illumination share (0..1) on each target for each viewer.

    An active flashlight projects a 48-degree cone up to 2,600 units for its user (full light up
    to 130 units, fading over the final 40% of reach) and a 200-unit reach + 100-unit radius
    splash ball (stopped early by an intervening player) for other viewers.
    """
    num_agents = eyes.shape[1]
    beam = _beam_unit_vectors(yaw_deg, pitch_deg)  # [B, U, 3]
    line = eyes[:, None, :, :] - eyes[:, :, None, :]  # [B, U, T, 3]
    away = jnp.maximum(jnp.sqrt(jnp.sum(line * line, axis=-1)), jnp.float32(1e-6))
    ahead = jnp.sum(line * beam[:, :, None, :], axis=-1)
    itself = jnp.eye(num_agents, dtype=jnp.bool_)[None, :, :]
    falls = lit.astype(jnp.bool_)[:, :, None] & sight.astype(jnp.bool_) & (~itself)

    fade = jnp.clip(
        (jnp.float32(CONE_REACH) - away) / jnp.float32(CONE_REACH * (1.0 - CONE_FADE)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    cos_half = jnp.float32(np.cos(np.radians(CONE_HALF_ANGLE)))
    cone = (
        jnp.minimum(jnp.float32(CONE_FULL) / away, jnp.float32(1.0))
        * fade
        * (ahead >= cos_half * away).astype(jnp.float32)
    )

    beside = jnp.sqrt(jnp.maximum(away * away - ahead * ahead, jnp.float32(0.0)))
    meets = falls & (beside <= jnp.float32(BODY_HALF_WIDTH)) & (ahead > jnp.float32(0.0))
    end = jnp.minimum(
        jnp.min(jnp.where(meets, ahead, jnp.float32(OTHERS_REACH)), axis=-1),
        jnp.float32(OTHERS_REACH),
    )  # [B, U]
    splash_center = eyes + end[:, :, None] * beam  # [B, U, 3]
    off = eyes[:, None, :, :] - splash_center[:, :, None, :]  # [B, U, T, 3]
    ball = jnp.clip(
        jnp.float32(1.0) - jnp.sqrt(jnp.sum(off * off, axis=-1)) / jnp.float32(OTHERS_RADIUS),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )

    own = jnp.where(falls, cone, jnp.float32(0.0))  # [B, V=U, T]
    others = jnp.where(falls, ball, jnp.float32(0.0))  # [B, U, T]
    others_for_viewer = jnp.max(
        jnp.where(itself[:, :, :, None], jnp.float32(0.0), others[:, None, :, :]),
        axis=2,
    )
    return jnp.maximum(own, others_for_viewer).astype(jnp.float32)


def weaponlight_shows_to(
    eyes: jax.Array,
    yaw_deg: jax.Array,
    pitch_deg: jax.Array,
    *,
    light_on: jax.Array,
    laser_on: jax.Array,
) -> jax.Array:
    """Return ``bool[B, V, U]`` where user ``U``'s active flashlight (90 deg) or laser (15 deg) faces viewer ``V``."""
    num_agents = eyes.shape[1]
    beam = _beam_unit_vectors(yaw_deg, pitch_deg)  # [B, U, 3]
    line = eyes[:, :, None, :] - eyes[:, None, :, :]  # [B, V, U, 3] (from U to V)
    away = jnp.maximum(jnp.sqrt(jnp.sum(line * line, axis=-1)), jnp.float32(1e-6))
    aimed = jnp.sum(line * beam[:, None, :, :], axis=-1) / away  # [B, V, U]
    itself = jnp.eye(num_agents, dtype=jnp.bool_)[None, :, :]
    cos_light = jnp.float32(
        0.0 if _FLASHLIGHT_SHOWS_HALF_ANGLE == 90.0 else np.cos(np.radians(_FLASHLIGHT_SHOWS_HALF_ANGLE))
    )
    cos_laser = jnp.float32(np.cos(np.radians(_LASER_SHOWS_HALF_ANGLE)))
    light_shows = light_on.astype(jnp.bool_)[:, None, :] & (aimed >= cos_light)
    laser_shows = laser_on.astype(jnp.bool_)[:, None, :] & (aimed >= cos_laser)
    return (light_shows | laser_shows) & (~itself)


def darkness_miss_chance(
    target_area_light: jax.Array,
    *,
    beam_light: jax.Array,
    shows: jax.Array,
    muzzle_flash: jax.Array,
    nvg_on: jax.Array,
    target_lit: jax.Array,
    full_light: float = DEFAULT_FULL_LIGHT,
    dark_miss_max: float = DEFAULT_DARK_MISS_MAX,
    low_light_strength: float = 1.0,
    add_bearer_light: bool = False,
    bearer_light_share: float = DEFAULT_GLARE_FLASHLIGHT_LIGHT,
) -> jax.Array:
    """Compute ``float32[B, V, T]`` miss probability caused by low area light."""
    full = jnp.float32(max(full_light, 1e-6))
    level = target_area_light[:, None, :].astype(jnp.float32) + full * beam_light.astype(jnp.float32)
    if add_bearer_light:
        level = level + jnp.where(
            target_lit.astype(jnp.bool_)[:, None, :],
            jnp.float32(bearer_light_share) * full,
            jnp.float32(0.0),
        )
    raw_share = jnp.clip(jnp.float32(1.0) - level / full, jnp.float32(0.0), jnp.float32(1.0))
    revealed = (
        shows.astype(jnp.bool_) | muzzle_flash.astype(jnp.bool_)[:, None, :] | nvg_on.astype(jnp.bool_)[:, :, None]
    )
    share = jnp.where(revealed, jnp.float32(0.0), raw_share)
    scale = jnp.float32(max(0.0, low_light_strength) * max(0.0, min(1.0, dark_miss_max)))
    return jnp.clip(scale * share, jnp.float32(0.0), jnp.float32(1.0)).astype(jnp.float32)


def glare_miss_chance(
    eyes: jax.Array,
    yaw_deg: jax.Array,
    pitch_deg: jax.Array,
    *,
    lit: jax.Array,
    sight: jax.Array,
    glare_scale: float = DEFAULT_GLARE_SCALE,
    glare_range: float = DEFAULT_GLARE_RANGE,
    beam_power: float = DEFAULT_GLARE_BEAM_POWER,
    view_cone: float = DEFAULT_GLARE_VIEW_CONE,
    hide_cone: float = DEFAULT_GLARE_HIDE_CONE,
) -> jax.Array:
    """Compute ``float32[B, V, T]`` miss probability from active flashlights blinding viewer ``V``.

    Strength is 1 at point-blank and 0.5 at ``glare_range`` (400u), falls off as ``cos^4`` of
    beam angle, requires viewer ``V`` to look within ``view_cone`` (90 deg) of the light, and
    hides targets within ``hide_cone`` (25 deg) of the light in ``V``'s view. A flashlight
    never hides its own carrier.
    """
    num_agents = eyes.shape[1]
    beam = _beam_unit_vectors(yaw_deg, pitch_deg)  # [B, L, 3]
    itself = jnp.eye(num_agents, dtype=jnp.bool_)[None, :, :]
    shines = lit.astype(jnp.bool_)[:, None, :] & sight.astype(jnp.bool_) & (~itself)  # [B, V, L]

    to_light = eyes[:, None, :, :] - eyes[:, :, None, :]  # [B, V, L, 3]
    dist = jnp.sqrt(jnp.sum(to_light * to_light, axis=-1))
    unit = to_light / jnp.maximum(dist, jnp.float32(1e-6))[..., None]

    safe_yaw = jnp.where(jnp.isfinite(yaw_deg), yaw_deg, jnp.float32(0.0)).astype(jnp.float32)
    yaw_rad = jnp.radians(safe_yaw)
    facing = unit[..., 0] * jnp.cos(yaw_rad)[:, :, None] + unit[..., 1] * jnp.sin(yaw_rad)[:, :, None]
    cos_view = jnp.float32(np.cos(np.radians(view_cone * 0.5)))
    looking = (facing >= cos_view) | (~jnp.isfinite(yaw_deg))[:, :, None]

    aimed = jnp.clip(-jnp.sum(unit * beam[:, None, :, :], axis=-1), jnp.float32(0.0), jnp.float32(1.0))
    shape = jnp.power(aimed, jnp.float32(beam_power))
    inv_range = jnp.float32(1.0 / max(glare_range, 1e-6))
    near = jnp.float32(1.0) / (jnp.float32(1.0) + (dist * inv_range) ** 2)
    blind = jnp.clip(
        jnp.float32(glare_scale) * looking.astype(jnp.float32) * shape * near * shines.astype(jnp.float32),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )  # [B, V, L]

    t_xy = (eyes[:, None, :, :2] - eyes[:, :, None, :2])[:, :, :, None, :]  # [B, V, T, 1, 2]
    s_xy = to_light[:, :, None, :, :2]  # [B, V, 1, L, 2]
    t_norm = jnp.sqrt(jnp.sum(t_xy * t_xy, axis=-1))
    s_norm = jnp.sqrt(jnp.sum(s_xy * s_xy, axis=-1))
    cos_ang = jnp.sum(t_xy * s_xy, axis=-1) / jnp.maximum(t_norm * s_norm, jnp.float32(1e-6))
    off_deg = jnp.degrees(jnp.arccos(jnp.clip(cos_ang, jnp.float32(-1.0), jnp.float32(1.0))))
    near_light = jnp.clip(
        jnp.float32(1.0) - off_deg / jnp.float32(max(hide_cone, 1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    hide = blind[:, :, None, :] * near_light  # [B, V, T, L]
    own_light = jnp.eye(num_agents, dtype=jnp.bool_)[None, None, :, :]
    hide = jnp.where(own_light, jnp.float32(0.0), hide)
    return (jnp.float32(1.0) - jnp.prod(jnp.float32(1.0) - hide, axis=-1)).astype(jnp.float32)


def _lighting_and_glare_miss(
    eyes: jax.Array,
    agents: AgentState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    live: jax.Array,
    base_los: jax.Array,
    gear: GearToggleState | None,
    full_light: float,
    dark_miss_max: float,
    low_light_strength: float,
    glare_scale: float,
) -> tuple[jax.Array, jax.Array, bool]:
    """Compute per-pair ``(dark_miss, glare_miss, statically_zero)`` from area light, flashlights, lasers, and NVG.

    When ``gear is None``, all weapon lights, lasers, and NVGs are statically off, so the
    ``[B, A, A, A]`` flashlight-beam, weaponlight-reveal, and glare-cone kernels are skipped
    at trace time with bit-exact zero output.
    """
    batch, num_agents = agents.pos.shape[0], agents.pos.shape[1]
    if gear is None:
        glare_miss = jnp.zeros((batch, num_agents, num_agents), dtype=jnp.float32)
        if not config.enable_low_light or (tables.area_light is None and full_light >= 1e-6):
            dark_miss = jnp.zeros((batch, num_agents, num_agents), dtype=jnp.float32)
            return dark_miss, glare_miss, True
        target_area_light = _lookup_area_light(agents, tables, full_light)
        muzzle_flash = (
            live
            & (agents.weapon.fire_cooldown.astype(jnp.float32) > jnp.float32(0.0))
            & (~agents.weapon.suppressed_weapon.astype(jnp.bool_))
            & (agents.weapon.slot != jnp.int8(WEAPON_SLOT_KNIFE))
        )
        full = jnp.float32(max(full_light, 1e-6))
        raw_share = jnp.clip(jnp.float32(1.0) - target_area_light / full, jnp.float32(0.0), jnp.float32(1.0))
        share = jnp.where(muzzle_flash, jnp.float32(0.0), raw_share)
        scale = jnp.float32(max(0.0, low_light_strength) * max(0.0, min(1.0, dark_miss_max)))
        dark_miss_target = jnp.clip(scale * share, jnp.float32(0.0), jnp.float32(1.0)).astype(jnp.float32)
        dark_miss = jnp.broadcast_to(dark_miss_target[:, None, :], (batch, num_agents, num_agents))
        return dark_miss, glare_miss, False

    light_on = live & gear.light_on.astype(jnp.bool_)
    laser_on = live & gear.laser_on.astype(jnp.bool_)
    nvg_on = live & gear.nvg_on.astype(jnp.bool_)

    if config.enable_low_light:
        target_area_light = _lookup_area_light(agents, tables, full_light)
        beam_light = flashlight_beam_light(eyes, agents.yaw, agents.pitch, sight=base_los, lit=light_on)
        shows = weaponlight_shows_to(eyes, agents.yaw, agents.pitch, light_on=light_on, laser_on=laser_on)
        muzzle_flash = (
            live
            & (agents.weapon.fire_cooldown.astype(jnp.float32) > jnp.float32(0.0))
            & (~agents.weapon.suppressed_weapon.astype(jnp.bool_))
            & (agents.weapon.slot != jnp.int8(WEAPON_SLOT_KNIFE))
        )
        dark_miss = darkness_miss_chance(
            target_area_light,
            beam_light=beam_light,
            shows=shows,
            muzzle_flash=muzzle_flash,
            nvg_on=nvg_on,
            target_lit=light_on,
            full_light=full_light,
            dark_miss_max=dark_miss_max,
            low_light_strength=low_light_strength,
            add_bearer_light=config.enable_glare,
        )
    else:
        dark_miss = jnp.zeros((batch, num_agents, num_agents), dtype=jnp.float32)

    if config.enable_glare:
        glare_miss = glare_miss_chance(
            eyes,
            agents.yaw,
            agents.pitch,
            lit=light_on,
            sight=base_los,
            glare_scale=glare_scale,
        )
    else:
        glare_miss = jnp.zeros((batch, num_agents, num_agents), dtype=jnp.float32)

    return dark_miss, glare_miss, (not config.enable_low_light) and (not config.enable_glare)


def _decay_sensory_timers(
    key_blind: jax.Array,
    perception: PerceptionState,
    *,
    dt: float,
    flash_full_ticks: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Roll flash blindness gate and decay blind, deaf, and suppression timers by one tick."""
    blind_ticks_in = perception.blind_ticks.astype(jnp.int16)
    blind_strength = jnp.clip(
        blind_ticks_in.astype(jnp.float32) / jnp.float32(max(flash_full_ticks, 1)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    blind_roll = jax.random.uniform(key_blind, blind_ticks_in.shape, dtype=jnp.float32)
    flash_ok = ((blind_ticks_in <= 0) | (blind_roll >= blind_strength))[:, :, None]

    next_blind = jnp.maximum(blind_ticks_in - jnp.int16(1), jnp.int16(0)).astype(jnp.int16)
    next_deaf = jnp.maximum(perception.deaf_ticks.astype(jnp.int16) - jnp.int16(1), jnp.int16(0)).astype(jnp.int16)
    hold_in = perception.suppression_hold_timer.astype(jnp.float32)
    dt_f = jnp.float32(dt)
    falling_dt = jnp.maximum(dt_f - hold_in, jnp.float32(0.0))
    next_hold = jnp.maximum(hold_in - dt_f, jnp.float32(0.0)).astype(jnp.float32)
    next_suppression = jnp.maximum(
        perception.suppression.astype(jnp.float32) - jnp.float32(DECAY_PER_SECOND) * falling_dt,
        jnp.float32(0.0),
    ).astype(jnp.float32)
    next_deaf_scale = jnp.where(
        next_deaf > jnp.int16(0),
        perception.deaf_hearing_scale.astype(jnp.float32),
        jnp.float32(0.0),
    ).astype(jnp.float32)
    return flash_ok, next_blind, next_deaf, next_suppression, next_hold, next_deaf_scale


def _update_held_look(
    key_look: jax.Array,
    perception: PerceptionState,
    *,
    obscured: jax.Array,
    dark_miss: jax.Array,
    glare_miss: jax.Array,
    no_light_glare_miss: bool,
) -> tuple[jax.Array, jax.Array]:
    """Update per-pair held obscurant/darkness/glare look draws with ``LOOK_TICKS`` persistence."""
    dec_ttl = (perception.held_look_ttl.astype(jnp.int16) - jnp.int16(1)).astype(jnp.int16)
    redraw = dec_ttl <= 0
    if no_light_glare_miss:
        has_miss = obscured
        fresh_ok = jnp.zeros(obscured.shape, dtype=jnp.bool_)
    else:
        seen_prob = (jnp.float32(1.0) - dark_miss) * (jnp.float32(1.0) - glare_miss)
        has_miss = obscured | (seen_prob < jnp.float32(1.0))
        chance = jnp.where(obscured, jnp.float32(0.0), seen_prob)
        fresh_ok = jax.random.uniform(key_look, obscured.shape, dtype=jnp.float32) < chance
    next_held_ok = jnp.where(
        has_miss,
        jnp.where(redraw, fresh_ok, perception.held_look_ok.astype(jnp.bool_)),
        jnp.bool_(True),
    )
    next_held_ttl = jnp.where(
        has_miss,
        jnp.where(redraw, jnp.int16(LOOK_TICKS), dec_ttl),
        jnp.int16(0),
    ).astype(jnp.int16)
    return next_held_ok, next_held_ttl


def _resolve_obscurants_and_solids(
    eyes: jax.Array,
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
    diff: jax.Array,
    dist_sq: jax.Array,
    smoke_radius: float,
    smoke_life: int,
    fire_radius: float,
    gear: GearToggleState | None,
    use_pallas: bool | None,
    pallas_interpret: bool,
) -> tuple[jax.Array, jax.Array]:
    """Compute ``(obscured, solid_blocked)`` via Pallas-Triton on GPU or pure JAX fallback."""
    if resolve_perception_use_pallas(use_pallas=use_pallas, pallas_interpret=pallas_interpret):
        smoke_radii = _smoke_sphere_radius(world.smoke_ttl, smoke_radius, smoke_life)
        obscured = obscurants_blocks_pairs_pallas(eyes, world, smoke_radii, fire_radius, interpret=pallas_interpret)
        fast_gate = pair_live & area_vis & in_range & in_fov & (~obscured) & flash_ok
        if gear is not None and (config.enable_low_light or config.enable_glare):
            lane_has_light = jnp.any(live & gear.light_on.astype(jnp.bool_), axis=-1)
            need_solid = fast_gate | (pair_live & area_vis & lane_has_light[:, None, None])
        else:
            need_solid = fast_gate
        solid_blocked = dynamic_solid_blocks_pairs_pallas(eyes, world, tables, need_solid, interpret=pallas_interpret)
        return obscured, solid_blocked
    smoke_blocked = _smoke_blocks_pairs(eyes, world, smoke_radius, smoke_life, diff=diff, dist_sq=dist_sq)
    fire_blocked = _fire_blocks_pairs(eyes, world, fire_radius, diff=diff)
    return smoke_blocked | fire_blocked, _dynamic_solid_blocks_pairs(eyes, world, tables)


def _resolve_ray_refresh_stride(
    config: SimConfig,
    ray_refresh_stride: int | None,
    full_refresh_mask: jax.Array | None,
) -> int:
    if ray_refresh_stride is not None:
        return max(1, int(ray_refresh_stride))
    if config.npc_ray_refresh_stride > 1 and full_refresh_mask is not None:
        return int(config.npc_ray_refresh_stride)
    return int(config.ray_refresh_stride)


def _step_perception_cuda_pipeline(  # noqa: PLR0917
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
    smoke_radius: float,
    smoke_life: int,
    fire_radius: float,
    flash_full_ticks: int,
    ray_refresh_stride: int | None,
    full_refresh_mask: jax.Array | None,
    origin_xy: jax.Array | None,
    cell_size: float,
    full_light: float,
    dark_miss_max: float,
    low_light_strength: float,
    scripted_viewer_mask: jax.Array | None,
) -> PerceptionState:
    smoke_radii = _smoke_sphere_radius(world.smoke_ttl, smoke_radius, smoke_life)
    perc_out = cuda_perception_step_pipeline(
        key,
        agents,
        perception,
        world,
        tables,
        config,
        cur_tick=cur_tick,
        sight_range=sight_range,
        fov_deg=fov_deg,
        smoke_radii=smoke_radii,
        fire_radius=fire_radius,
        flash_full_ticks=flash_full_ticks,
        full_light=full_light,
        dark_miss_max=dark_miss_max,
        low_light_strength=low_light_strength,
        scripted_viewer_mask=scripted_viewer_mask,
    )
    next_ray_ring = _refresh_ray_rings(
        perc_out.ray_ring,
        agents,
        tables,
        config,
        cur_tick=cur_tick,
        origin_xy=origin_xy,
        cell_size=cell_size,
        ray_refresh_stride=_resolve_ray_refresh_stride(config, ray_refresh_stride, full_refresh_mask),
        full_refresh_mask=full_refresh_mask,
    )
    return perc_out._replace(ray_ring=next_ray_ring.astype(jnp.float32))


def step_perception(  # noqa: PLR0917
    key: jax.Array,
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    tick: jax.Array | None = None,
    sight_range: float = MAX_RANGE,
    fov_deg: float = IDLE_CONE,
    smoke_radius: float = DEFAULT_SMOKE_RADIUS,
    smoke_life: int = DEFAULT_SMOKE_LIFE_TICKS,
    fire_radius: float = DEFAULT_FIRE_RADIUS,
    flash_full_ticks: int = DEFAULT_FLASH_FULL_TICKS,
    ray_refresh_stride: int | None = None,
    full_refresh_mask: jax.Array | None = None,
    origin_xy: jax.Array | None = None,
    cell_size: float = CELL,
    gear: GearToggleState | None = None,
    full_light: float = DEFAULT_FULL_LIGHT,
    dark_miss_max: float = DEFAULT_DARK_MISS_MAX,
    low_light_strength: float = 1.0,
    glare_scale: float = DEFAULT_GLARE_SCALE,
    scripted_viewer_mask: jax.Array | None = None,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> PerceptionState:
    """Update visibility matrix, obscurants, timers, sight memory, and optional SDF ray rings.

    Pure JAX function with zero ``lax.cond``, zero ``float64``, and zero host callbacks.
    When ``tables.sight_bvh`` is present and non-empty, candidate pairs that pass the fast
    area-visibility, range, FOV, and obscurant gates are checked with exact 3D eye-to-eye
    BVH segment traversal. On GPU backends (with JIT enabled), dispatches the pairwise
    visibility, obscurant, dynamic-solid, lighting/glare, and held-look pipeline to fused
    Pallas-Triton kernel(s). Compatible with ``jax.jit``, ``donate_argnums``, and ``jax.vmap``.
    """
    batch, num_agents = agents.pos.shape[0], agents.pos.shape[1]
    cur_tick = jnp.zeros((batch,), dtype=jnp.int32) if tick is None else tick.astype(jnp.int32)
    cur_tick = jnp.broadcast_to(cur_tick, (batch,)) if cur_tick.ndim == 0 else cur_tick

    use_cuda_ffi = (
        use_pallas is None and not pallas_interpret and (not bool(jax.config.jax_disable_jit)) and cuda_ffi_available()
    )
    if use_cuda_ffi and gear is None:
        return _step_perception_cuda_pipeline(
            key,
            agents,
            perception,
            world,
            tables,
            config,
            cur_tick=cur_tick,
            sight_range=sight_range,
            fov_deg=fov_deg,
            smoke_radius=smoke_radius,
            smoke_life=smoke_life,
            fire_radius=fire_radius,
            flash_full_ticks=flash_full_ticks,
            ray_refresh_stride=ray_refresh_stride,
            full_refresh_mask=full_refresh_mask,
            origin_xy=origin_xy,
            cell_size=cell_size,
            full_light=full_light,
            dark_miss_max=dark_miss_max,
            low_light_strength=low_light_strength,
            scripted_viewer_mask=scripted_viewer_mask,
        )

    live = agents.alive & agents.active_mask
    eyes = _agent_eyes(agents)

    # Flash blind, deaf, and suppression timer decay.
    key_look, key_blind = jax.random.split(key)
    flash_ok, next_blind, next_deaf, next_suppression, next_hold, next_deaf_scale = _decay_sensory_timers(
        key_blind,
        perception,
        dt=config.dt,
        flash_full_ticks=flash_full_ticks,
    )

    # Base area-visibility lookup and range/FOV gating.
    eye_self = jnp.eye(num_agents, dtype=jnp.bool_)[None, :, :]
    pair_live = live[:, :, None] & live[:, None, :] & (~eye_self)
    area_vis = _lookup_area_sight(agents, tables)

    diff = eyes[:, None, :, :] - eyes[:, :, None, :]
    dist_sq = jnp.sum(diff * diff, axis=-1)
    if config.is_night_map:
        pair_range = _night_pair_range(diff, agents.yaw, sight_range, gear)
        in_range = dist_sq <= (pair_range * pair_range)
    else:
        in_range = dist_sq <= jnp.float32(sight_range * sight_range)
    in_fov = _fov_cone_mask(eyes, agents.yaw, agents.pitch, fov_deg, diff=diff, dist_sq=dist_sq)

    if use_cuda_ffi:
        smoke_radii = _smoke_sphere_radius(world.smoke_ttl, smoke_radius, smoke_life)
        obscured, solid_blocked, bvh_blocked = cuda_perception_los(
            eyes,
            agents.pos,
            world,
            tables,
            config,
            live=live,
            pair_live=pair_live,
            area_vis=area_vis,
            in_range=in_range,
            in_fov=in_fov,
            flash_ok=flash_ok,
            smoke_radii=smoke_radii,
            fire_radius=fire_radius,
            gear=gear,
            scripted_viewer_mask=scripted_viewer_mask,
        )
    else:
        obscured, solid_blocked = _resolve_obscurants_and_solids(
            eyes,
            world,
            tables,
            config,
            live=live,
            pair_live=pair_live,
            area_vis=area_vis,
            in_range=in_range,
            in_fov=in_fov,
            flash_ok=flash_ok,
            diff=diff,
            dist_sq=dist_sq,
            smoke_radius=smoke_radius,
            smoke_life=smoke_life,
            fire_radius=fire_radius,
            gear=gear,
            use_pallas=use_pallas,
            pallas_interpret=pallas_interpret,
        )
        if tables.foliage_spheres is not None and int(tables.foliage_spheres.shape[-2]) > 0:
            foliage_blocked = _foliage_blocks_pairs(
                eyes,
                agents.pos,
                tables.foliage_spheres,
                diff=diff,
                dist_sq=dist_sq,
                scripted_viewer_mask=scripted_viewer_mask,
            )
            solid_blocked = solid_blocked | foliage_blocked
        bvh_blocked = None

    # Per-area darkness, flashlight illumination/reveal, laser reveal, and flashlight glare.
    base_los = pair_live & area_vis & (~solid_blocked)
    dark_miss, glare_miss, no_light_glare_miss = _lighting_and_glare_miss(
        eyes,
        agents,
        tables,
        config,
        live=live,
        base_los=base_los,
        gear=gear,
        full_light=full_light,
        dark_miss_max=dark_miss_max,
        low_light_strength=low_light_strength,
        glare_scale=glare_scale,
    )

    # Held obscurant, darkness, and glare look draws per pair with LOOK_TICKS persistence.
    next_held_ok, next_held_ttl = _update_held_look(
        key_look,
        perception,
        obscured=obscured,
        dark_miss=dark_miss,
        glare_miss=glare_miss,
        no_light_glare_miss=no_light_glare_miss,
    )

    pre_bvh_sight = pair_live & area_vis & in_range & in_fov & (~obscured) & (~solid_blocked) & flash_ok & next_held_ok
    if bvh_blocked is not None:
        new_sight = pre_bvh_sight & (~bvh_blocked)
    elif tables.sight_bvh is not None and int(tables.sight_bvh.bmin.shape[0]) > 0:
        geom_blocked = _bvh_blocks_pairs(eyes, pre_bvh_sight, tables.sight_bvh)
        new_sight = pre_bvh_sight & (~geom_blocked)
    else:
        new_sight = pre_bvh_sight

    # Update sight memory for newly visible pairs.
    target_pos = agents.pos[:, None, :, :].astype(jnp.float32)
    next_last_pos = jnp.where(new_sight[..., None], target_pos, perception.last_seen_pos.astype(jnp.float32))
    next_last_tick = jnp.where(new_sight, cur_tick[:, None, None], perception.last_seen_tick.astype(jnp.int32))

    # Optional staggered SDF ray-ring refresh.
    next_ray_ring = _refresh_ray_rings(
        perception.ray_ring.astype(jnp.float32),
        agents,
        tables,
        config,
        cur_tick=cur_tick,
        origin_xy=origin_xy,
        cell_size=cell_size,
        ray_refresh_stride=_resolve_ray_refresh_stride(config, ray_refresh_stride, full_refresh_mask),
        full_refresh_mask=full_refresh_mask,
    )

    return PerceptionState(
        sight_matrix=new_sight.astype(jnp.bool_),
        held_look_ok=next_held_ok.astype(jnp.bool_),
        held_look_ttl=next_held_ttl.astype(jnp.int16),
        last_seen_pos=next_last_pos.astype(jnp.float32),
        last_seen_tick=next_last_tick.astype(jnp.int32),
        ray_ring=next_ray_ring.astype(jnp.float32),
        blind_ticks=next_blind.astype(jnp.int16),
        deaf_ticks=next_deaf.astype(jnp.int16),
        suppression=next_suppression.astype(jnp.float32),
        suppression_hold_timer=next_hold.astype(jnp.float32),
        deaf_hearing_scale=next_deaf_scale.astype(jnp.float32),
    )


__all__ = [
    "DEFAULT_DARK_MISS_MAX",
    "DEFAULT_FIRE_RADIUS",
    "DEFAULT_FLASH_FULL_TICKS",
    "DEFAULT_FULL_LIGHT",
    "DEFAULT_GLARE_BEAM_POWER",
    "DEFAULT_GLARE_FLASHLIGHT_LIGHT",
    "DEFAULT_GLARE_HIDE_CONE",
    "DEFAULT_GLARE_RANGE",
    "DEFAULT_GLARE_SCALE",
    "DEFAULT_GLARE_VIEW_CONE",
    "DEFAULT_LONG_SDF_STEPS",
    "DEFAULT_NIGHT_DARK_RANGE_SCALE",
    "DEFAULT_NIGHT_LIGHT_SPOT_SCALE",
    "DEFAULT_SDF_EPS",
    "DEFAULT_SDF_MIN_STEP",
    "DEFAULT_SDF_STEPS",
    "FOLIAGE_SCRIPTED_RANGE",
    "LONG_LINE_EPS",
    "LONG_LINE_RANGE",
    "RAY_KINDS",
    "RayKind",
    "bake_clearance_sdf",
    "bake_clearance_sdfs",
    "cast_ray_ring_sdf",
    "darkness_miss_chance",
    "flashlight_beam_light",
    "geometric_los_pairs",
    "glare_miss_chance",
    "ray_open",
    "step_perception",
    "weaponlight_shows_to",
]
