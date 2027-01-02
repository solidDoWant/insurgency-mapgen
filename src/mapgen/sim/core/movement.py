"""Pure-JAX branchless fixed-substep kinematic movement for the GPU simulator core.

All routines operate on batched ``AgentState`` PyTrees with leading axes ``[B, A]``
using strictly ``float32`` / ``int32`` / ``int16`` / ``int8`` / ``bool`` arithmetic.
Substep movement uses static unrolling rather than ``while_loop`` or ``lax.cond`` so
every lane executes in lockstep with zero host round-trips and zero warp divergence.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import json
import math
from typing import Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.model.navgraph import LADDER_SPEED
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import jumping, settings, stamina, turning, weightmotion
from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._cuda_movement import cuda_movement_step, supports_cuda_movement
from mapgen.sim.core.doors import (
    active_breakable_blocks,
    active_door_blocks,
    footprint_overlaps_aabb,
)
from mapgen.sim.core.movement_pallas import (
    integrate_substeps_pallas,
    lean_wall_blocked_pallas,
    sample_headroom_pallas,
    separation_slide_and_area_pallas,
    supports_pallas_area_grid,
    supports_pallas_multifloor,
    update_area_indices_pallas,
    wall_slide_step_pallas,
)
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    AgentState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
    valid_mask,
)
from mapgen.sim.flash import GOLDEN_FILE
from mapgen.sim.hullfield import CELL, GRAVITY, HULL_HALF_WIDTH, STANCE_HEIGHTS, STEP_HEIGHT
from mapgen.sim.keepapart import PUSH as KEEPAPART_PUSH
from mapgen.sim.keepapart import REACH as KEEPAPART_REACH
from mapgen.sim.limits import MAX_CROUCH_SPEED, MAX_SPEED, RUN_SPEED
from mapgen.sim.movement import BACK_MOVE_FRACTION, PRONE_SPEED, SIDE_MOVE_FRACTION
from mapgen.sim.policy import STANCES

# View clamping and body-facing thresholds.
MAX_VIEW_PITCH: Final = 89.0
MAX_PRONE_ENTER_PITCH: Final = 10.0
MAX_STEP_UP: Final[float] = 24.0
CRAWL_TURNS_BODY_ABOVE: Final = 1.0
TIME_SLACK: Final = 1e-3
AIR_TOUCH_TOLERANCE: Final = 1e-3
DEFAULT_SEPARATION_Z_BAND: Final = 75.0
ENGINE_TICKS_PER_SECOND: Final = 64

# Eye heights above feet (units) per stance and crouched ADS lift.
STAND_EYE_HEIGHT: Final = float(EYE_HEIGHT)
CROUCH_EYE_HEIGHT: Final = 44.0
CROUCH_ADS_EYE_LIFT: Final = 9.0
PRONE_EYE_HEIGHT: Final = 16.0
STANCE_EYE_HEIGHTS: Final[tuple[float, float, float]] = (
    STAND_EYE_HEIGHT,
    CROUCH_EYE_HEIGHT,
    PRONE_EYE_HEIGHT,
)

# Lean offsets in world units: (left/right y, up z) for shots and y for head hitbox.
LEAN_SHOT_LEFT: Final = ((14.0, -11.0), (11.0, -2.0))
LEAN_SHOT_RIGHT: Final = ((-27.0, -11.0), (-25.0, -2.0))
LEAN_HEAD_LEFT_Y: Final = 16.73
LEAN_HEAD_RIGHT_Y: Final = -29.66
LEAN_MOVING_LEFT: Final = (8.0 / 14.0, 5.0 / 11.0)
LEAN_MOVING_RIGHT: Final = (12.0 / 27.0, 8.0 / 25.0)
LEAN_MOVING_SPEED: Final = 1.0
LEAN_BOX_HALF: Final = 12.0

# Measured slide course parameters from engine checks.
SLIDE_DURATION_SECONDS: Final = 0.531
SLIDE_DISTANCE_UNITS: Final = 136.7
SLIDE_FAST_SPEED: Final = 270.0
SLIDE_FAST_SECONDS: Final = 0.4
SLIDE_END_SECONDS: Final = SLIDE_DURATION_SECONDS - SLIDE_FAST_SECONDS
SLIDE_END_SPEED: Final = (SLIDE_DISTANCE_UNITS - SLIDE_FAST_SPEED * SLIDE_FAST_SECONDS) / SLIDE_END_SECONDS
SLIDE_MIN_SPRINT_SECONDS: Final = 1.2
SLIDE_EYE_HEIGHT: Final = 44.0

# Prone stance wait and weapon-lowering thresholds from engine measurements.
PRONE_TO_CROUCH_SECONDS: Final = 0.5
PRONE_THRESHOLD_SECONDS: Final = 0.85
CRAWL_LOWER_SECONDS: Final = float(settings.GAME_VALUES.crawl_grace)
CRAWL_MIN_SPEED: Final = 5.0
WEAPON_RAISE_SECONDS: Final = 0.25
ADS_SPEED_SCALE: Final = 0.6
RELOAD_SPEED_SCALE: Final = 0.75
STOP_SPEED_STAND: Final = float(weightmotion.STOP_SPEED)
STOP_SPEED_LOW: Final = float(settings.GAME_VALUES.stop_speed_low)

# Default weight used when AgentState carries zero stamina_max.
DEFAULT_LOADOUT_WEIGHT: Final = 60.0

# Turn-limit table row indices: stand, crouch, prone, sprint, crawl, lean.
_TURN_STATES: Final = (*STANCES, "sprint", "crawl", "lean")
_SPRINT_ROW: Final = len(STANCES)
_CRAWL_ROW: Final = len(STANCES) + 1
_LEAN_ROW: Final = len(STANCES) + 2
TURN_LIMIT_ROWS: Final[tuple[tuple[float, float], ...]] = tuple(
    (lim.yaw, lim.pitch) for lim in (turning.turn_limit(state) for state in _TURN_STATES)
)

_PRONE_LIMIT: Final = turning.prone_limit()
PRONE_YAW_AMOUNT: Final = float(_PRONE_LIMIT.yaw_amount or 80.0)
PRONE_YAW_APPROACH: Final = float(_PRONE_LIMIT.yaw_approach or 20.0)
PRONE_YAW_FRACTION: Final = float(_PRONE_LIMIT.fraction or 0.0)


def _read_golden_ticks(prefix: str, suffix: str, *, required: bool) -> float:
    """Read a unique positive tick count from engine golden fixtures, converted to seconds."""
    values = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]
    ticks = {
        int(entry["expected"])
        for entry in values
        if str(entry["name"]).startswith(prefix) and str(entry["name"]).endswith(suffix)
    }
    if not ticks:
        if required:
            raise ValueError(f"missing golden entries matching {prefix}*{suffix}")
        return 0.0
    moving = {t for t in ticks if t > 0}
    if len(moving) != 1:
        raise ValueError(f"golden entries matching {prefix}*{suffix} disagree: {sorted(ticks)}")
    return float(moving.pop()) / ENGINE_TICKS_PER_SECOND


LEAN_SECONDS: Final = _read_golden_ticks("lean.", ".ticks", required=True)
LEAN_SPEED: Final = 1.0 / LEAN_SECONDS
CROUCH_SECONDS: Final = _read_golden_ticks("stance_ticks.", ".stand.crouch.ticks", required=True)
STAND_UP_SECONDS: Final = _read_golden_ticks("stance_ticks.", ".crouch.stand.ticks", required=True)
PRONE_DOWN_SECONDS: Final = _read_golden_ticks("stance_ticks.", ".stand.prone.ticks", required=False)
PRONE_FROM_CROUCH_SECONDS: Final = _read_golden_ticks("stance_ticks.", ".crouch.prone.ticks", required=False)
PRONE_UP_SECONDS: Final = _read_golden_ticks("stance_ticks.", ".prone.stand.ticks", required=False)
PRONE_RISE_WAIT_STAND: Final = CROUCH_SECONDS + PRONE_THRESHOLD_SECONDS
PRONE_RISE_WAIT_CROUCH: Final = PRONE_THRESHOLD_SECONDS


class MoveAction(NamedTuple):
    """Batched per-agent movement intent consumed by ``step_movement``.

    All leaves carry leading axes ``[B, A]``.
    """

    move_xy: jax.Array  # float32[B, A, 2]  desired ground direction (clamped to unit norm)
    yaw_delta: jax.Array  # float32[B, A]  requested yaw turn (deg)
    pitch_delta: jax.Array  # float32[B, A]  requested pitch turn (deg)
    want_stance: jax.Array  # int8[B, A]  0=stand, 1=crouch, 2=prone
    want_sprint: jax.Array  # bool[B, A]  sprint request when standing and moving forward
    want_jump: jax.Array  # bool[B, A]  jump button state (rising edge triggers takeoff)
    want_slide: jax.Array  # bool[B, A]  slide request after sprinting long enough
    want_lean: jax.Array  # int8[B, A]  -1=left, 0=none, 1=right


def idle_move_action(batch_size: int, num_agents: int) -> MoveAction:
    """Return a zeroed ``MoveAction`` requesting stand-still, no turn, no lean."""
    return MoveAction(
        move_xy=jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32),
        yaw_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        pitch_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        want_stance=jnp.full((batch_size, num_agents), STANCE_STAND, dtype=jnp.int8),
        want_sprint=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        want_jump=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        want_slide=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        want_lean=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )


def wrap_yaw(angle: jax.Array) -> jax.Array:
    """Wrap yaw angles in degrees into ``[-180, 180)`` using float32 arithmetic."""
    wrapped = (angle.astype(jnp.float32) + jnp.float32(180.0)) % jnp.float32(360.0) - jnp.float32(180.0)
    return jnp.where(wrapped >= jnp.float32(180.0), wrapped - jnp.float32(360.0), wrapped).astype(jnp.float32)


def clamp_pitch(pitch: jax.Array) -> jax.Array:
    """Clamp view pitch in degrees to ``[-89, 89]``."""
    return jnp.clip(pitch.astype(jnp.float32), jnp.float32(-MAX_VIEW_PITCH), jnp.float32(MAX_VIEW_PITCH))


def _prone_yaw_delta(change: jax.Array, offset: jax.Array) -> jax.Array:
    """Limit yaw turning while prone and stationary to the theater prone yaw arc."""
    amount = jnp.float32(PRONE_YAW_AMOUNT)
    approach = jnp.float32(PRONE_YAW_APPROACH)
    fraction = jnp.float32(PRONE_YAW_FRACTION)
    side = jnp.where(change < jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0))
    asked = jnp.abs(change)
    start = side * offset
    free = jnp.clip(amount - approach - start, jnp.float32(0.0), asked)
    past = jnp.maximum(start + free - (amount - approach), jnp.float32(0.0))
    loss = jnp.maximum((jnp.float32(1.0) - fraction) / jnp.maximum(approach, jnp.float32(1e-3)), jnp.float32(1e-6))
    slowed = (jnp.float32(1.0) / loss - past) * (jnp.float32(1.0) - jnp.exp(-loss * (asked - free)))
    end = jnp.clip(start + free + slowed, -amount, amount)
    return (side * (end - start)).astype(jnp.float32)


def weight_speed_factor(weight: jax.Array) -> jax.Array:
    """Compute a smooth loadout speed multiplier in ``[0.8, 1.0]`` from carried weight."""
    w = jnp.clip(weight.astype(jnp.float32), jnp.float32(60.0), jnp.float32(weightmotion.MAX_WEIGHT))
    frac = (w - jnp.float32(60.0)) / jnp.float32(weightmotion.MAX_WEIGHT - 60.0)
    return (jnp.float32(1.0) - jnp.float32(0.2) * frac).astype(jnp.float32)


def _apply_view_fractions(wish_xy: jax.Array, yaw_deg: jax.Array) -> jax.Array:
    """Scale backward and lateral movement components relative to view yaw."""
    rad = jnp.radians(yaw_deg)
    fwd = jnp.stack([jnp.cos(rad), jnp.sin(rad)], axis=-1)
    right = jnp.stack([jnp.sin(rad), -jnp.cos(rad)], axis=-1)
    along = jnp.sum(wish_xy * fwd, axis=-1)
    across = jnp.sum(wish_xy * right, axis=-1)
    along = jnp.where(along < jnp.float32(0.0), along * jnp.float32(BACK_MOVE_FRACTION), along)
    across = across * jnp.float32(SIDE_MOVE_FRACTION)
    return (fwd * along[..., None] + right * across[..., None]).astype(jnp.float32)


def _lean_offsets(lean: jax.Array, stance: jax.Array) -> jax.Array:
    """Compute shot (y, z) and head (y) offsets from lean fraction in ``[-1, 1]`` and stance."""
    is_crouch = (stance == STANCE_CROUCH).astype(jnp.float32)
    is_prone = stance == STANCE_PRONE
    left_y = jnp.float32(LEAN_SHOT_LEFT[0][0]) * (jnp.float32(1.0) - is_crouch) + (
        jnp.float32(LEAN_SHOT_LEFT[1][0]) * is_crouch
    )
    left_z = jnp.float32(LEAN_SHOT_LEFT[0][1]) * (jnp.float32(1.0) - is_crouch) + (
        jnp.float32(LEAN_SHOT_LEFT[1][1]) * is_crouch
    )
    right_y = jnp.float32(LEAN_SHOT_RIGHT[0][0]) * (jnp.float32(1.0) - is_crouch) + (
        jnp.float32(LEAN_SHOT_RIGHT[1][0]) * is_crouch
    )
    right_z = jnp.float32(LEAN_SHOT_RIGHT[0][1]) * (jnp.float32(1.0) - is_crouch) + (
        jnp.float32(LEAN_SHOT_RIGHT[1][1]) * is_crouch
    )
    mag = jnp.abs(lean)
    going_left = lean < jnp.float32(0.0)
    shot_y = jnp.where(going_left, left_y, right_y) * mag
    shot_z = jnp.where(going_left, left_z, right_z) * mag
    head_y = jnp.where(going_left, jnp.float32(LEAN_HEAD_LEFT_Y), jnp.float32(LEAN_HEAD_RIGHT_Y)) * mag
    zero = jnp.zeros_like(lean)
    shot_y = jnp.where(is_prone, zero, shot_y)
    shot_z = jnp.where(is_prone, zero, shot_z)
    head_y = jnp.where(is_prone, zero, head_y)
    return jnp.stack([shot_y, shot_z, head_y], axis=-1).astype(jnp.float32)


def _gather_multifloor_layers(grid: jax.Array, gx: jax.Array, gy: jax.Array) -> jax.Array:
    """Gather ``float32[..., L]`` floor or clearance layers at grid coordinates ``(gx, gy)``."""
    if grid.ndim == 4:
        return jax.vmap(lambda g, xi, yi: jnp.moveaxis(g[:, xi, yi], 0, -1))(grid, gx, gy).astype(jnp.float32)
    return jnp.moveaxis(grid[:, gx, gy], 0, -1).astype(jnp.float32)


def _hullfield_footprint_cells(
    xy: jax.Array,
    *,
    origin_xy: jax.Array,
    cell_size: float,
    body_radius: float,
    grid_w: int,
    grid_h: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute cell masks and clipped indices for every cell whose center lies in ``(xy - r, xy + r]``."""
    inv_cell = jnp.float32(1.0 / cell_size)
    r = jnp.float32(body_radius)
    span = max(1, round(2.0 * float(body_radius) / float(cell_size)) + 1)

    ox, oy = origin_xy[:, None, 0], origin_xy[:, None, 1]
    base_x = jnp.floor((xy[..., 0] - r - ox) * inv_cell - jnp.float32(0.5)).astype(jnp.int32) + 1
    base_y = jnp.floor((xy[..., 1] - r - oy) * inv_cell - jnp.float32(0.5)).astype(jnp.int32) + 1
    offs = jnp.arange(span, dtype=jnp.int32)
    gx_1d, gy_1d = base_x[..., None] + offs, base_y[..., None] + offs

    cx = ox[..., None] + (gx_1d.astype(jnp.float32) + jnp.float32(0.5)) * jnp.float32(cell_size)
    cy = oy[..., None] + (gy_1d.astype(jnp.float32) + jnp.float32(0.5)) * jnp.float32(cell_size)
    near = ((cx <= (xy[..., 0:1] + r))[..., :, None] & (cy <= (xy[..., 1:2] + r))[..., None, :]).reshape(
        xy.shape[0], xy.shape[1], span * span
    )

    gx_f = jnp.broadcast_to(gx_1d[..., :, None], (xy.shape[0], xy.shape[1], span, span)).reshape(
        xy.shape[0], xy.shape[1], span * span
    )
    gy_f = jnp.broadcast_to(gy_1d[..., None, :], (xy.shape[0], xy.shape[1], span, span)).reshape(
        xy.shape[0], xy.shape[1], span * span
    )
    inside = (gx_f >= 0) & (gx_f < grid_w) & (gy_f >= 0) & (gy_f < grid_h)
    gx, gy = jnp.clip(gx_f, 0, grid_w - 1), jnp.clip(gy_f, 0, grid_h - 1)
    return near, inside, gx, gy


def _sample_hullfield_floor(
    hull_grid: jax.Array,
    hull_free: jax.Array,
    xy: jax.Array,
    cur_z: jax.Array,
    *,
    origin_xy: jax.Array,
    cell_size: float,
    body_radius: float,
    max_step_up: float | jax.Array,
    body_height: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """Sample a multi-floor ``HullField`` over every cell whose center lies in ``(xy - r, xy + r]``.

    Avoids both the 0.5-cell wall over-thickening of rounded perimeter probes and thin-wall
    tunneling across single-cell walls.
    """
    grid_w, grid_h = hull_grid.shape[-2], hull_grid.shape[-1]
    near, inside, gx, gy = _hullfield_footprint_cells(
        xy,
        origin_xy=origin_xy,
        cell_size=cell_size,
        body_radius=body_radius,
        grid_w=grid_w,
        grid_h=grid_h,
    )

    layers_f = _gather_multifloor_layers(hull_grid, gx, gy)
    layers_free = _gather_multifloor_layers(hull_free, gx, gy)
    cur_z_exp = cur_z.astype(jnp.float32)[..., None, None]
    limit_z = (cur_z.astype(jnp.float32) + jnp.asarray(max_step_up, dtype=jnp.float32))[..., None, None]
    body_h = jnp.float32(STANCE_HEIGHTS[0]) if body_height is None else body_height.astype(jnp.float32)[..., None, None]
    reachable = inside[..., None] & jnp.isfinite(layers_f) & (layers_f <= limit_z)
    clears_body = jnp.isfinite(layers_free) & (
        (layers_f + layers_free) + jnp.float32(AIR_TOUCH_TOLERANCE) >= (jnp.maximum(cur_z_exp, layers_f) + body_h)
    )
    point_floor = jnp.max(jnp.where(reachable & clears_body, layers_f, jnp.float32(-jnp.inf)), axis=-1)
    cell_ok = jnp.isfinite(point_floor)
    support = jnp.max(jnp.where(near & cell_ok, point_floor, jnp.float32(-jnp.inf)), axis=-1)
    all_ok = jnp.all((~near) | cell_ok, axis=-1) & jnp.isfinite(support)
    return all_ok, jnp.where(jnp.isfinite(support), support, cur_z).astype(jnp.float32)


def _sample_grid_ceiling_and_headroom(
    hull_grid: jax.Array,
    hull_free: jax.Array,
    xy: jax.Array,
    cur_z: jax.Array,
    *,
    origin_xy: jax.Array,
    cell_size: float,
    body_radius: float,
    max_step_up: float | jax.Array = STEP_HEIGHT,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(ceiling_z, headroom)`` over the ``HullField`` footprint cells for the active floor layer.

    Checks the exact same cells as ``_sample_hullfield_floor`` (cell centers in ``(xy - r, xy + r]``),
    picking at each cell the highest finite floor layer ``<= cur_z + max_step_up`` whose ceiling
    ``floor + free`` lies strictly above ``cur_z`` so lower storeys never constrain upper storeys.
    Returns ``+inf`` where no finite layer constrains the footprint.
    """
    grid_w, grid_h = hull_grid.shape[-2], hull_grid.shape[-1]
    near, inside, gx, gy = _hullfield_footprint_cells(
        xy,
        origin_xy=origin_xy,
        cell_size=cell_size,
        body_radius=body_radius,
        grid_w=grid_w,
        grid_h=grid_h,
    )
    layers_f = _gather_multifloor_layers(hull_grid, gx, gy)
    layers_free = _gather_multifloor_layers(hull_free, gx, gy)
    step_tol = jnp.asarray(max_step_up, dtype=jnp.float32)
    cur_z_f = cur_z.astype(jnp.float32)
    cur_z_exp = cur_z_f[..., None, None]
    limit_z = (cur_z_f + step_tol)[..., None, None]
    layer_ceil_all = layers_f + layers_free
    valid_layer = (
        near[..., None]
        & inside[..., None]
        & jnp.isfinite(layers_f)
        & (layers_f <= limit_z)
        & (layer_ceil_all > cur_z_exp)
    )

    masked_f = jnp.where(valid_layer, layers_f, jnp.float32(-jnp.inf))
    best_idx = jnp.argmax(masked_f, axis=-1, keepdims=True)
    has_layer = jnp.any(valid_layer, axis=-1)
    best_floor = jnp.take_along_axis(layers_f, best_idx, axis=-1)[..., 0]
    best_free = jnp.take_along_axis(layers_free, best_idx, axis=-1)[..., 0]

    layer_ceil = best_floor + best_free
    layer_headroom = layer_ceil - jnp.maximum(cur_z_f[..., None], best_floor)
    point_ceil = jnp.where(has_layer, layer_ceil, jnp.float32(jnp.inf))
    point_headroom = jnp.where(has_layer, layer_headroom, jnp.float32(jnp.inf))
    ceiling_z = jnp.min(point_ceil, axis=-1).astype(jnp.float32)
    headroom = jnp.min(point_headroom, axis=-1).astype(jnp.float32)
    return ceiling_z, headroom


def _sample_grid_floor(
    hull_grid: jax.Array,
    xy: jax.Array,
    cur_z: jax.Array,
    *,
    origin_xy: jax.Array,
    cell_size: float,
    body_radius: float,
    max_step_up: float | jax.Array = MAX_STEP_UP,
    hull_free: jax.Array | None = None,
    body_height: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Query walkability and floor height for a 2D hull footprint on ``hull_grid``.

    Supports:
    - 2D ``[W, H]`` float height grids (finite z = walkable floor, non-finite = wall).
    - 3D ``[L, W, H]`` float multi-floor height grids (any ``L >= 1``); picks the highest
      finite floor ``<= cur_z + max_step_up`` across layers at each footprint point so agents
      on upper and lower storeys remain separated while climbing ramps smoothly.
    - 4D ``[B, L, W, H]`` batched float multi-floor height grids.
    - 2D ``[W, H]`` or batched 3D ``[B, W, H]`` boolean/integer walkable masks (where
      ``True`` / ``> 0`` is passable at ``cur_z``).

    Checks the center, four footprint corners, and four edge midpoints around ``body_radius``
    so thin walls, corners, and props cannot clip through the perimeter.
    """
    ndim = hull_grid.ndim
    grid_w = hull_grid.shape[-2]
    grid_h = hull_grid.shape[-1]
    is_height_grid = bool(jnp.issubdtype(hull_grid.dtype, jnp.floating))

    inv_cell = jnp.float32(1.0 / cell_size)
    r = jnp.float32(body_radius)

    if is_height_grid and ndim >= 3 and hull_free is not None:
        return _sample_hullfield_floor(
            hull_grid,
            hull_free,
            xy,
            cur_z,
            origin_xy=origin_xy,
            cell_size=cell_size,
            body_radius=body_radius,
            max_step_up=max_step_up,
            body_height=body_height,
        )

    offsets = jnp.asarray(
        [
            [0.0, 0.0],
            [r, r],
            [r, -r],
            [-r, r],
            [-r, -r],
            [r, 0.0],
            [-r, 0.0],
            [0.0, r],
            [0.0, -r],
        ],
        dtype=jnp.float32,
    )
    pts = xy[..., None, :] + offsets  # [B, A, 9, 2]
    gx_f = jnp.floor((pts[..., 0] - origin_xy[:, None, 0:1]) * inv_cell).astype(jnp.int32)
    gy_f = jnp.floor((pts[..., 1] - origin_xy[:, None, 1:2]) * inv_cell).astype(jnp.int32)
    inside = (gx_f >= 0) & (gx_f < grid_w) & (gy_f >= 0) & (gy_f < grid_h)
    gx = jnp.clip(gx_f, 0, grid_w - 1)
    gy = jnp.clip(gy_f, 0, grid_h - 1)

    if is_height_grid and ndim >= 3:
        layers_f = _gather_multifloor_layers(hull_grid, gx, gy)
        step_tol = jnp.asarray(max_step_up, dtype=jnp.float32)
        limit_z = (cur_z.astype(jnp.float32) + step_tol)[..., None, None]
        reachable = inside[..., None] & jnp.isfinite(layers_f) & (layers_f <= limit_z)
        point_floor = jnp.max(jnp.where(reachable, layers_f, jnp.float32(-jnp.inf)), axis=-1)
        cell_ok = jnp.isfinite(point_floor)
        floor_vals = jnp.where(cell_ok, point_floor, jnp.float32(-jnp.inf))
        support = jnp.max(floor_vals, axis=-1)
        all_ok = jnp.all(cell_ok, axis=-1) & jnp.isfinite(support)
        support = jnp.where(jnp.isfinite(support), support, cur_z)
        return all_ok, support.astype(jnp.float32)

    is_batched_grid = ndim == 3
    if is_batched_grid:
        b_idx = jnp.arange(xy.shape[0], dtype=jnp.int32)[:, None, None]
        raw = hull_grid[b_idx, gx, gy]
    else:
        raw = hull_grid[gx, gy]

    if is_height_grid:
        raw_f = raw.astype(jnp.float32)
        cell_ok = inside & jnp.isfinite(raw_f)
        floor_vals = jnp.where(cell_ok, raw_f, jnp.float32(-jnp.inf))
        support = jnp.max(floor_vals, axis=-1)
        all_ok = jnp.all(cell_ok, axis=-1) & jnp.isfinite(support)
        support = jnp.where(jnp.isfinite(support), support, cur_z)
        return all_ok, support.astype(jnp.float32)

    cell_ok = inside & (raw.astype(jnp.int32) > 0)
    return jnp.all(cell_ok, axis=-1), cur_z.astype(jnp.float32)


def _sample_sdf_clearance(
    sdf_grid: jax.Array,
    xy: jax.Array,
    origin_xy: jax.Array,
    cell_size: float,
) -> jax.Array:
    """Query nearest-cell SDF clearance (world units) for positions ``xy``."""
    grid = sdf_grid[0] if sdf_grid.ndim == 3 else sdf_grid
    grid_w, grid_h = grid.shape[-2], grid.shape[-1]
    inv_cell = jnp.float32(1.0 / cell_size)
    gx = jnp.floor((xy[..., 0] - origin_xy[:, None, 0]) * inv_cell).astype(jnp.int32)
    gy = jnp.floor((xy[..., 1] - origin_xy[:, None, 1]) * inv_cell).astype(jnp.int32)
    inside = (gx >= 0) & (gx < grid_w) & (gy >= 0) & (gy < grid_h)
    vals = grid[jnp.clip(gx, 0, grid_w - 1), jnp.clip(gy, 0, grid_h - 1)].astype(jnp.float32)
    return jnp.where(inside, vals, jnp.float32(-1.0))


def _dynamic_footprint_blocked(
    xy: jax.Array,
    cur_z: jax.Array,
    tables: SimStaticTables,
    *,
    world: WorldDynamicState | None,
    body_radius: float,
    body_height: jax.Array | None,
) -> jax.Array:
    """Return ``bool[B, A]`` marking positions overlapping closed doors or intact breakables."""
    batch_size = int(xy.shape[0])
    blocked = jnp.zeros(xy.shape[:-1], dtype=jnp.bool_)
    if world is None or (tables.door_bounds is None and tables.breakable_bounds is None):
        return blocked
    z_lo = cur_z.astype(jnp.float32) + jnp.float32(1.0)
    h = (
        jnp.float32(STANCE_HEIGHTS[0])
        if body_height is None
        else jnp.maximum(body_height.astype(jnp.float32), jnp.float32(2.0))
    )
    z_hi = cur_z.astype(jnp.float32) + h
    if tables.door_bounds is not None:
        door_bounds, door_blocking = active_door_blocks(world, tables, batch_size)
        hits = footprint_overlaps_aabb(xy, z_lo, z_hi, body_radius, door_bounds[:, None, :, :])
        blocked = blocked | jnp.any(hits & door_blocking[:, None, :], axis=-1)
    if tables.breakable_bounds is not None:
        brk_bounds, _, brk_intact = active_breakable_blocks(world, tables, batch_size)
        hits = footprint_overlaps_aabb(xy, z_lo, z_hi, body_radius, brk_bounds[:, None, :, :])
        blocked = blocked | jnp.any(hits & brk_intact[:, None, :], axis=-1)
    return blocked


def _check_footprint(
    xy: jax.Array,
    cur_z: jax.Array,
    on_ground: jax.Array,
    tables: SimStaticTables,
    *,
    origin_xy: jax.Array,
    cell_size: float,
    body_radius: float,
    world: WorldDynamicState | None = None,
    body_height: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(fits, support_z)`` for candidate XY coordinates against available geometry."""
    if tables.hull_grid is not None:
        max_rise = jnp.where(
            on_ground,
            jnp.float32(STEP_HEIGHT),
            jnp.float32(AIR_TOUCH_TOLERANCE),
        )
        cells_ok, support_z = _sample_grid_floor(
            tables.hull_grid,
            xy,
            cur_z,
            origin_xy=origin_xy,
            cell_size=cell_size,
            body_radius=body_radius,
            max_step_up=max_rise,
            hull_free=tables.hull_free,
            body_height=body_height,
        )
        height_ok = support_z <= cur_z + max_rise
        base_ok = cells_ok & height_ok
    elif tables.hull_sdf_stand is not None:
        clearance = _sample_sdf_clearance(tables.hull_sdf_stand, xy, origin_xy, cell_size)
        base_ok = clearance > jnp.float32(0.0)
        support_z = cur_z.astype(jnp.float32)
    else:
        base_ok = jnp.ones(xy.shape[:-1], dtype=jnp.bool_)
        support_z = cur_z.astype(jnp.float32)
    dyn_blocked = _dynamic_footprint_blocked(
        xy,
        cur_z,
        tables,
        world=world,
        body_radius=body_radius,
        body_height=body_height,
    )
    return base_ok & (~dyn_blocked), support_z


def _wall_slide_step(
    xy: jax.Array,
    delta_xy: jax.Array,
    cur_z: jax.Array,
    on_ground: jax.Array,
    tables: SimStaticTables,
    *,
    origin_xy: jax.Array,
    cell_size: float,
    body_radius: float,
    world: WorldDynamicState | None = None,
    body_height: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Attempt full move, X-axis slide, Y-axis slide, or stay without branching."""
    cand_full = xy + delta_xy
    cand_x = jnp.stack([xy[..., 0] + delta_xy[..., 0], xy[..., 1]], axis=-1)
    cand_y = jnp.stack([xy[..., 0], xy[..., 1] + delta_xy[..., 1]], axis=-1)

    ok_full, z_full = _check_footprint(
        cand_full,
        cur_z,
        on_ground,
        tables,
        origin_xy=origin_xy,
        cell_size=cell_size,
        body_radius=body_radius,
        world=world,
        body_height=body_height,
    )
    ok_x, z_x = _check_footprint(
        cand_x,
        cur_z,
        on_ground,
        tables,
        origin_xy=origin_xy,
        cell_size=cell_size,
        body_radius=body_radius,
        world=world,
        body_height=body_height,
    )
    ok_y, z_y = _check_footprint(
        cand_y,
        cur_z,
        on_ground,
        tables,
        origin_xy=origin_xy,
        cell_size=cell_size,
        body_radius=body_radius,
        world=world,
        body_height=body_height,
    )

    # Prefer full move, then X slide, then Y slide, otherwise stay put.
    new_xy = jnp.where(
        ok_full[..., None],
        cand_full,
        jnp.where(ok_x[..., None], cand_x, jnp.where(ok_y[..., None], cand_y, xy)),
    )
    new_floor_z = jnp.where(ok_full, z_full, jnp.where(ok_x, z_x, jnp.where(ok_y, z_y, cur_z)))
    moved_any = ok_full | ok_x | ok_y
    return new_xy.astype(jnp.float32), new_floor_z.astype(jnp.float32), moved_any


def _update_ground_velocity(
    vel_xy: jax.Array,
    wish_dir_xy: jax.Array,
    wish_speed: jax.Array,
    speed_cap: jax.Array,
    on_ground: jax.Array,
    *,
    h: float,
    stop_speed: jax.Array | None = None,
) -> jax.Array:
    """Update horizontal velocity using Source-style friction and acceleration."""
    hf = jnp.float32(h)
    accel = jnp.float32(weightmotion.ACCELERATION[0][1])
    friction = jnp.float32(weightmotion.FRICTION[0][1])
    eff_stop_speed = jnp.float32(STOP_SPEED_STAND) if stop_speed is None else stop_speed.astype(jnp.float32)
    accel_floor = jnp.float32(weightmotion.ACCELERATE_FLOOR)
    air_accel = jnp.float32(weightmotion.AIR_ACCELERATION)
    air_gain_cap = jnp.float32(weightmotion.AIR_GAIN_SPEED)

    # Ground friction pass.
    speed = jnp.linalg.norm(vel_xy, axis=-1)
    control = jnp.maximum(speed, eff_stop_speed)
    drop = control * friction * hf
    new_speed = jnp.maximum(speed - drop, jnp.float32(0.0))
    scale = jnp.where(speed > jnp.float32(1e-6), new_speed / jnp.maximum(speed, jnp.float32(1e-6)), jnp.float32(0.0))
    ground_vel = vel_xy * scale[..., None]

    # Ground accelerate pass toward wish_dir * wish_speed.
    wish_norm = jnp.linalg.norm(wish_dir_xy, axis=-1, keepdims=True)
    unit_dir = jnp.where(
        wish_norm > jnp.float32(1e-6),
        wish_dir_xy / jnp.maximum(wish_norm, jnp.float32(1e-6)),
        jnp.zeros_like(wish_dir_xy),
    )
    current_along = jnp.sum(ground_vel * unit_dir, axis=-1)
    add_speed = jnp.maximum(wish_speed - current_along, jnp.float32(0.0))
    accel_speed = jnp.minimum(accel * jnp.maximum(wish_speed, accel_floor) * hf, add_speed)
    ground_vel = ground_vel + unit_dir * accel_speed[..., None]

    # Air accelerate pass with reduced control and no ground friction.
    air_along = jnp.sum(vel_xy * unit_dir, axis=-1)
    air_wish_cap = jnp.minimum(wish_speed, air_gain_cap)
    air_add = jnp.maximum(air_wish_cap - air_along, jnp.float32(0.0))
    air_step = jnp.minimum(air_accel * wish_speed * hf, air_add)
    air_vel = vel_xy + unit_dir * air_step[..., None]

    blended = jnp.where(on_ground[..., None], ground_vel, air_vel)
    blended_speed = jnp.linalg.norm(blended, axis=-1, keepdims=True)
    cap_scale = jnp.where(
        blended_speed > speed_cap[..., None],
        speed_cap[..., None] / jnp.maximum(blended_speed, jnp.float32(1e-6)),
        jnp.float32(1.0),
    )
    return (blended * cap_scale).astype(jnp.float32)


def _pairwise_separation(
    pos: jax.Array,
    live: jax.Array,
    team: jax.Array,
    *,
    dt: float,
    body_radius: float,
    z_band: float,
    teammate_push_mask: jax.Array | None = None,
) -> jax.Array:
    """Compute vectorized ``(B, A, 2)`` separation deltas between active nearby agents."""
    count = pos.shape[1]
    eye = jnp.eye(count, dtype=jnp.bool_)[None, :, :]
    same_z = jnp.abs(pos[:, :, None, 2] - pos[:, None, :, 2]) <= jnp.float32(z_band)
    pair_ok = live[:, :, None] & live[:, None, :] & (~eye) & same_z
    enemy_pair = team[:, :, None] != team[:, None, :]

    delta = pos[:, :, None, :2] - pos[:, None, :, :2]  # [B, A, A, 2]
    dist_sq = jnp.sum(delta * delta, axis=-1)
    dist = jnp.sqrt(jnp.maximum(dist_sq, jnp.float32(1e-8)))

    # Deterministic tie-breaker when two agents overlap at the exact same XY.
    idx = jnp.arange(count, dtype=jnp.float32)
    tie_dir_x = jnp.where(idx[:, None] < idx[None, :], jnp.float32(-1.0), jnp.float32(1.0))
    tie_dir = jnp.stack([tie_dir_x, jnp.zeros_like(tie_dir_x)], axis=-1)[None, :, :, :]
    dir_xy = jnp.where((dist > jnp.float32(1e-4))[..., None], delta / dist[..., None], tie_dir)

    # Soft keepapart repulsion within KEEPAPART_REACH (teammates only, gated by teammate_push_mask)
    # plus enemy-only hard overlap separation inside 2 * radius (all agents).
    same_team_push = ~enemy_pair
    if teammate_push_mask is not None:
        push_mask = jnp.broadcast_to(jnp.asarray(teammate_push_mask, dtype=jnp.bool_), live.shape)
        same_team_push = same_team_push & push_mask[:, :, None]
    soft_w = jnp.where(
        pair_ok & same_team_push & (dist < jnp.float32(KEEPAPART_REACH)),
        jnp.float32(1.0) - dist / jnp.float32(KEEPAPART_REACH),
        jnp.float32(0.0),
    )
    soft_sum = jnp.sum(dir_xy * soft_w[..., None], axis=2)
    soft_len = jnp.linalg.norm(soft_sum, axis=-1, keepdims=True)
    soft_push = jnp.where(
        soft_len > jnp.float32(1e-6),
        soft_sum / jnp.maximum(soft_len, jnp.float32(1e-6)),
        jnp.zeros_like(soft_sum),
    ) * jnp.float32(KEEPAPART_PUSH * dt)

    min_sep = jnp.float32(2.0 * body_radius)
    overlap = jnp.where(pair_ok & enemy_pair & (dist < min_sep), min_sep - dist, jnp.float32(0.0))
    hard_push = jnp.sum(dir_xy * (jnp.float32(0.5) * overlap)[..., None], axis=2)
    return (soft_push + hard_push).astype(jnp.float32)


def _lookup_area_grid_candidates(
    xy: jax.Array,
    area_grid: jax.Array,
    area_grid_meta: jax.Array,
) -> jax.Array:
    """Gather ``int32[B, A, K]`` candidate nav area indices from ``area_grid`` at ``xy[B, A, 2]``."""
    if area_grid.ndim == 4:
        grid_size = int(area_grid.shape[1])
        min_x = area_grid_meta[:, None, 0].astype(jnp.float32)
        min_y = area_grid_meta[:, None, 1].astype(jnp.float32)
        inv_cell = area_grid_meta[:, None, 2].astype(jnp.float32)
        ix = jnp.clip(jnp.floor((xy[..., 0] - min_x) * inv_cell).astype(jnp.int32), 0, grid_size - 1)
        iy = jnp.clip(jnp.floor((xy[..., 1] - min_y) * inv_cell).astype(jnp.int32), 0, grid_size - 1)
        b_idx = jnp.arange(xy.shape[0], dtype=jnp.int32)[:, None]
        return area_grid[b_idx, ix, iy].astype(jnp.int32)

    grid_size = int(area_grid.shape[0])
    min_x = area_grid_meta[0].astype(jnp.float32)
    min_y = area_grid_meta[1].astype(jnp.float32)
    inv_cell = area_grid_meta[2].astype(jnp.float32)
    ix = jnp.clip(jnp.floor((xy[..., 0] - min_x) * inv_cell).astype(jnp.int32), 0, grid_size - 1)
    iy = jnp.clip(jnp.floor((xy[..., 1] - min_y) * inv_cell).astype(jnp.int32), 0, grid_size - 1)
    return area_grid[ix, iy].astype(jnp.int32)


def _update_area_indices(
    pos: jax.Array,
    current_area: jax.Array,
    tables: SimStaticTables,
) -> jax.Array:
    """Assign each agent the nearest valid nav area center inside bucketed tables."""
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])

    if tables.area_grid is not None and tables.area_grid_meta is not None:
        cands = _lookup_area_grid_candidates(pos[..., :2], tables.area_grid, tables.area_grid_meta)
        num_areas = tables.num_areas.astype(jnp.int32)
        num_areas_ba = num_areas if num_areas.ndim == 0 else num_areas[:, None]
        cur_valid = (current_area >= 0) & (current_area < num_areas_ba)
        cur_cand = jnp.where(cur_valid, current_area, jnp.int32(NO_INDEX))[..., None]
        all_cands = jnp.concatenate([cands, cur_cand], axis=-1)
        num_areas_bak = num_areas if num_areas.ndim == 0 else num_areas[:, None, None]
        cand_valid = (all_cands >= 0) & (all_cands < num_areas_bak)
        safe_cands = jnp.clip(all_cands, 0, area_cap - 1)
        if centers.ndim == 2:
            cand_centers = centers[safe_cands]
        else:
            b_idx3 = jnp.arange(pos.shape[0], dtype=jnp.int32)[:, None, None]
            cand_centers = centers[b_idx3, safe_cands]
        diff = pos[:, :, None, :] - cand_centers
        d2 = jnp.sum(diff * diff, axis=-1)
        masked_d2 = jnp.where(cand_valid, d2, jnp.float32(jnp.inf))
        best_k = jnp.argmin(masked_d2, axis=-1)
        nearest = jnp.take_along_axis(all_cands, best_k[..., None], axis=-1)[..., 0]
        has_any = jnp.any(cand_valid, axis=-1)
        return jnp.where(has_any, nearest, current_area).astype(jnp.int32)

    area_valid = valid_mask(tables.num_areas, area_cap)

    if centers.ndim == 2:
        diff = pos[:, :, None, :] - centers[None, None, :, :]
        mask = area_valid[None, None, :]
    else:
        diff = pos[:, :, None, :] - centers[:, None, :, :]
        mask = area_valid[:, None, :]

    d2 = jnp.sum(diff * diff, axis=-1)
    masked_d2 = jnp.where(mask, d2, jnp.float32(jnp.inf))
    has_any = jnp.any(mask, axis=-1)
    nearest = jnp.argmin(masked_d2, axis=-1).astype(jnp.int32)
    return jnp.where(has_any, nearest, current_area).astype(jnp.int32)


def _normalize_origin(origin_xy: jax.Array | None, batch_size: int) -> jax.Array:
    if origin_xy is None:
        return jnp.zeros((batch_size, 2), dtype=jnp.float32)
    arr = origin_xy.astype(jnp.float32)
    if arr.ndim == 1:
        return jnp.broadcast_to(arr[None, :], (batch_size, 2))
    return arr


def _stance_eye_height(stance: jax.Array, sights_frac: jax.Array) -> jax.Array:
    """Return eye height above feet for ``stance``, including crouched ADS lift."""
    crouch_eye = jnp.float32(CROUCH_EYE_HEIGHT) + jnp.float32(CROUCH_ADS_EYE_LIFT) * sights_frac
    return jnp.where(
        stance == STANCE_PRONE,
        jnp.float32(PRONE_EYE_HEIGHT),
        jnp.where(stance == STANCE_CROUCH, crouch_eye, jnp.float32(STAND_EYE_HEIGHT)),
    ).astype(jnp.float32)


def _stance_transition_duration(from_stance: jax.Array, to_stance: jax.Array) -> jax.Array:
    """Return the transition duration in seconds from ``from_stance`` to ``to_stance``."""
    return jnp.where(
        to_stance == STANCE_PRONE,
        jnp.where(
            from_stance == STANCE_CROUCH,
            jnp.float32(PRONE_FROM_CROUCH_SECONDS),
            jnp.float32(PRONE_DOWN_SECONDS),
        ),
        jnp.where(
            from_stance == STANCE_PRONE,
            jnp.where(
                to_stance == STANCE_CROUCH,
                jnp.float32(PRONE_TO_CROUCH_SECONDS),
                jnp.float32(PRONE_UP_SECONDS),
            ),
            jnp.where(to_stance == STANCE_CROUCH, jnp.float32(CROUCH_SECONDS), jnp.float32(STAND_UP_SECONDS)),
        ),
    ).astype(jnp.float32)


def _update_stance_and_eye(
    agents: AgentState,
    action: MoveAction,
    config: SimConfig,
    live: jax.Array,
    dt_f: jax.Array,
    *,
    headroom: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance stance, transition timer, prone cooldown, prone yaw anchor, crouch_frac, and eye_height."""
    motor = agents.motor
    cur_stance = agents.stance.astype(jnp.int8)
    max_stance = STANCE_PRONE if config.enable_prone else STANCE_CROUCH
    want_stance = jnp.clip(action.want_stance.astype(jnp.int8), STANCE_STAND, max_stance)

    # Cannot stand or crouch up out of prone on the ground during prone cooldown or in air.
    prone_cd = jnp.maximum(motor.prone_cooldown - dt_f, jnp.float32(0.0))
    rising = want_stance < cur_stance
    blocked_prone = rising & (cur_stance == STANCE_PRONE) & ((prone_cd > jnp.float32(TIME_SLACK)) | ~agents.on_ground)
    blocked_crouch = rising & (cur_stance == STANCE_CROUCH) & (prone_cd > jnp.float32(TIME_SLACK))
    # Prevent rising into a taller stance when ceiling headroom is insufficient;
    # a prone-to-stand request under a crouch-high ceiling falls back to crouch.
    if headroom is not None:
        stance_height_table = jnp.asarray(STANCE_HEIGHTS, dtype=jnp.float32)
        avail_headroom = headroom + jnp.float32(AIR_TOUCH_TOLERANCE)
        prone_stand_fallback = (
            (cur_stance == STANCE_PRONE)
            & (want_stance == STANCE_STAND)
            & (avail_headroom < jnp.float32(STANCE_HEIGHTS[STANCE_STAND]))
            & (avail_headroom >= jnp.float32(STANCE_HEIGHTS[STANCE_CROUCH]))
        )
        eff_want_stance = jnp.where(prone_stand_fallback, jnp.int8(STANCE_CROUCH), want_stance).astype(jnp.int8)
        target_body_h = stance_height_table[eff_want_stance.astype(jnp.int32)]
        blocked_headroom = rising & (avail_headroom < target_body_h)
    else:
        eff_want_stance = want_stance
        blocked_headroom = jnp.zeros_like(rising)
    # Cannot enter prone from standing or crouching while looking more than 10 degrees upward
    # or while airborne.
    blocked_enter_prone = (
        (want_stance == STANCE_PRONE)
        & (cur_stance != STANCE_PRONE)
        & ((agents.pitch.astype(jnp.float32) > jnp.float32(MAX_PRONE_ENTER_PITCH)) | ~agents.on_ground)
    )
    # Ignore new stance-change orders while a stance transition is still running.
    blocked_transition = motor.stance_timer > jnp.float32(TIME_SLACK)
    target_stance = jnp.where(
        blocked_prone | blocked_crouch | blocked_headroom | blocked_enter_prone | blocked_transition,
        cur_stance,
        eff_want_stance,
    ).astype(jnp.int8)

    changed = live & (target_stance != cur_stance)
    goes_prone = changed & (target_stance == STANCE_PRONE)
    rises_to_crouch = changed & (cur_stance == STANCE_PRONE) & (target_stance == STANCE_CROUCH)

    wait_on_prone = jnp.where(
        cur_stance == STANCE_CROUCH,
        jnp.float32(PRONE_RISE_WAIT_CROUCH),
        jnp.float32(PRONE_RISE_WAIT_STAND),
    )
    next_prone_cd = jnp.where(
        goes_prone,
        wait_on_prone,
        jnp.where(rises_to_crouch, jnp.float32(PRONE_THRESHOLD_SECONDS), prone_cd),
    )
    next_stance_from = jnp.where(changed, cur_stance, motor.stance_from).astype(jnp.int8)

    trans_dur = _stance_transition_duration(cur_stance, target_stance)
    next_stance_timer = jnp.where(
        changed,
        trans_dur,
        jnp.maximum(motor.stance_timer - dt_f, jnp.float32(0.0)),
    )
    next_stance = jnp.where(live, target_stance, cur_stance).astype(jnp.int8)
    next_prone_yaw = jnp.where(goes_prone, agents.yaw, motor.prone_yaw).astype(jnp.float32)

    target_crouch_frac = jnp.where(
        next_stance == STANCE_STAND,
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    crouch_rate = dt_f / jnp.float32(max(CROUCH_SECONDS, STAND_UP_SECONDS, TIME_SLACK))
    crouch_delta = jnp.clip(target_crouch_frac - motor.crouch_frac, -crouch_rate, crouch_rate)
    next_crouch_frac = jnp.clip(motor.crouch_frac + crouch_delta, jnp.float32(0.0), jnp.float32(1.0))

    sights_frac = (
        jnp.clip(agents.weapon.sights_up.astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
        if config.enable_sights
        else jnp.zeros_like(motor.eye_height, dtype=jnp.float32)
    )
    target_eye = _stance_eye_height(next_stance, sights_frac)
    from_eye = _stance_eye_height(next_stance_from, sights_frac)
    active_dur = _stance_transition_duration(next_stance_from, next_stance)
    in_transition = (
        (next_stance_timer > jnp.float32(0.0))
        & (next_stance != next_stance_from)
        & (active_dur > jnp.float32(TIME_SLACK))
    )
    blend = jnp.clip(
        jnp.float32(1.0)
        - jnp.maximum(next_stance_timer - dt_f, jnp.float32(0.0)) / jnp.maximum(active_dur, jnp.float32(TIME_SLACK)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    desired_eye = jnp.where(in_transition, from_eye + (target_eye - from_eye) * blend, target_eye)
    next_eye = jnp.where(live, desired_eye, motor.eye_height).astype(jnp.float32)

    return (
        next_stance,
        next_stance_from,
        next_stance_timer,
        next_prone_cd,
        next_prone_yaw,
        next_crouch_frac,
        next_eye,
    )


def _sample_lean_points_clear(
    hull_grid: jax.Array,
    hull_free: jax.Array | None,
    pts_xy: jax.Array,
    pts_z: jax.Array,
    *,
    origin_xy: jax.Array,
    cell_size: float,
) -> jax.Array:
    """Return ``bool[B, A, P]`` marking 3D sample points that lie in open space of ``hull_grid``."""
    grid_w, grid_h = hull_grid.shape[-2], hull_grid.shape[-1]
    inv_cell = jnp.float32(1.0 / cell_size)
    gx_f = jnp.floor((pts_xy[..., 0] - origin_xy[:, None, 0:1]) * inv_cell).astype(jnp.int32)
    gy_f = jnp.floor((pts_xy[..., 1] - origin_xy[:, None, 1:2]) * inv_cell).astype(jnp.int32)
    inside = (gx_f >= 0) & (gx_f < grid_w) & (gy_f >= 0) & (gy_f < grid_h)
    gx = jnp.clip(gx_f, 0, grid_w - 1)
    gy = jnp.clip(gy_f, 0, grid_h - 1)

    is_height_grid = bool(jnp.issubdtype(hull_grid.dtype, jnp.floating))
    ndim = hull_grid.ndim

    if is_height_grid and ndim >= 3 and hull_free is not None:
        layers_f = _gather_multifloor_layers(hull_grid, gx, gy)
        layers_free = _gather_multifloor_layers(hull_free, gx, gy)
        z_exp = pts_z[..., None]
        open_layer = (
            jnp.isfinite(layers_f)
            & (~jnp.isnan(layers_free))
            & (layers_f <= z_exp)
            & (z_exp <= (layers_f + layers_free) + jnp.float32(AIR_TOUCH_TOLERANCE))
        )
        return inside & jnp.any(open_layer, axis=-1)
    if is_height_grid and ndim >= 3:
        layers_f = _gather_multifloor_layers(hull_grid, gx, gy)
        return inside & jnp.any(jnp.isfinite(layers_f) & (layers_f <= pts_z[..., None]), axis=-1)

    if ndim == 3:
        b_idx = jnp.arange(pts_xy.shape[0], dtype=jnp.int32)[:, None, None]
        raw = hull_grid[b_idx, gx, gy]
    else:
        raw = hull_grid[gx, gy]
    if is_height_grid:
        raw_f = raw.astype(jnp.float32)
        return inside & jnp.isfinite(raw_f) & (raw_f <= pts_z)
    return inside & (raw.astype(jnp.int32) > 0)


def _lean_wall_blocked(
    pos: jax.Array,
    yaw: jax.Array,
    *,
    eye_height: jax.Array,
    req_lean: jax.Array,
    next_stance: jax.Array,
    tables: SimStaticTables,
    origin_xy: jax.Array,
    cell_size: float,
) -> jax.Array:
    """Return ``bool[B, A]`` marking requested leans blocked by a near wall in ``tables.hull_grid``.

    Sweeps a 24-unit-wide box (3 parallel lines at ``-LEAN_BOX_HALF``, ``0``, ``+LEAN_BOX_HALF``
    along the view forward axis) from the agent eye to the full lean eye plus ``LEAN_BOX_HALF``
    in the lean direction, matching ``CINSPlayer::HandleLeaning`` (26u left / 39u right standing;
    23u left / 37u right crouched).
    """
    hull_grid = tables.hull_grid
    if hull_grid is None:
        return jnp.zeros(req_lean.shape, dtype=jnp.bool_)

    going_left = req_lean < jnp.float32(0.0)
    has_req = jnp.abs(req_lean) > jnp.float32(0.0)
    is_crouch = next_stance == STANCE_CROUCH

    left_reach = jnp.where(
        is_crouch,
        jnp.float32(LEAN_SHOT_LEFT[1][0] + LEAN_BOX_HALF),
        jnp.float32(LEAN_SHOT_LEFT[0][0] + LEAN_BOX_HALF),
    )
    right_reach = jnp.where(
        is_crouch,
        jnp.float32(LEAN_SHOT_RIGHT[1][0] - LEAN_BOX_HALF),
        jnp.float32(LEAN_SHOT_RIGHT[0][0] - LEAN_BOX_HALF),
    )
    y_reach = jnp.where(going_left, left_reach, right_reach)
    z_drop = jnp.where(
        going_left,
        jnp.where(is_crouch, jnp.float32(LEAN_SHOT_LEFT[1][1]), jnp.float32(LEAN_SHOT_LEFT[0][1])),
        jnp.where(is_crouch, jnp.float32(LEAN_SHOT_RIGHT[1][1]), jnp.float32(LEAN_SHOT_RIGHT[0][1])),
    )

    rad = jnp.radians(yaw.astype(jnp.float32))
    fwd_xy = jnp.stack([jnp.cos(rad), jnp.sin(rad)], axis=-1)
    left_xy = jnp.stack([-jnp.sin(rad), jnp.cos(rad)], axis=-1)

    max_reach = max(float(LEAN_SHOT_LEFT[0][0]), abs(float(LEAN_SHOT_RIGHT[0][0]))) + float(LEAN_BOX_HALF)
    n_samples = max(8, math.ceil(max_reach / (0.5 * float(cell_size))))
    t = (jnp.arange(n_samples, dtype=jnp.float32) + jnp.float32(1.0)) / jnp.float32(n_samples)
    fwd_shifts = jnp.asarray([-LEAN_BOX_HALF, 0.0, LEAN_BOX_HALF], dtype=jnp.float32)

    eye_xy = pos[..., :2].astype(jnp.float32)
    eye_z = pos[..., 2].astype(jnp.float32) + eye_height.astype(jnp.float32)
    line_start_xy = eye_xy[..., None, :] + fwd_xy[..., None, :] * fwd_shifts[None, None, :, None]
    lean_vec_xy = left_xy * y_reach[..., None]
    pts_xy = (line_start_xy[..., :, None, :] + lean_vec_xy[..., None, None, :] * t[None, None, None, :, None]).reshape(
        pos.shape[0], pos.shape[1], 3 * n_samples, 2
    )
    pts_z = jnp.broadcast_to(
        (eye_z[..., None] + z_drop[..., None] * t[None, None, :])[..., None, :],
        (pos.shape[0], pos.shape[1], 3, n_samples),
    ).reshape(pos.shape[0], pos.shape[1], 3 * n_samples)

    point_clear = _sample_lean_points_clear(
        hull_grid,
        tables.hull_free,
        pts_xy,
        pts_z,
        origin_xy=origin_xy,
        cell_size=cell_size,
    )
    return has_req & (~jnp.all(point_clear, axis=-1))


def _update_view_and_lean(
    agents: AgentState,
    action: MoveAction,
    config: SimConfig,
    *,
    next_stance: jax.Array,
    next_stance_timer: jax.Array,
    next_eye: jax.Array,
    next_prone_yaw: jax.Array,
    sprinting: jax.Array,
    in_slide: jax.Array,
    on_ladder: jax.Array,
    prone_firing: jax.Array,
    live: jax.Array,
    dt_f: jax.Array,
    tables: SimStaticTables,
    origin_xy: jax.Array,
    cell_size: float,
    use_pallas: bool = False,
    pallas_interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Update lean angle/offsets, turn-rate-limited view yaw/pitch, and prone yaw anchor."""
    motor = agents.motor
    speed_xy = jnp.where(prone_firing, jnp.float32(0.0), jnp.linalg.norm(agents.vel[..., :2], axis=-1))
    moving = speed_xy > jnp.float32(CRAWL_TURNS_BODY_ABOVE)
    if config.enable_lean:
        req_lean = jnp.clip(action.want_lean.astype(jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
        bipod_active = agents.weapon.bipod_deployed & jnp.bool_(config.enable_bipod)
        if use_pallas and supports_pallas_multifloor(tables):
            assert tables.hull_grid is not None
            assert tables.hull_free is not None
            lean_wall_blocked = lean_wall_blocked_pallas(
                tables.hull_grid,
                tables.hull_free,
                agents.pos,
                agents.yaw,
                eye_height=next_eye,
                req_lean=req_lean,
                next_stance=next_stance,
                origin_xy=origin_xy,
                cell_size=cell_size,
                interpret=pallas_interpret,
            )
        else:
            lean_wall_blocked = _lean_wall_blocked(
                agents.pos,
                agents.yaw,
                eye_height=next_eye,
                req_lean=req_lean,
                next_stance=next_stance,
                tables=tables,
                origin_xy=origin_xy,
                cell_size=cell_size,
            )
        lean_refused = (
            (next_stance == STANCE_PRONE)
            | sprinting
            | in_slide
            | (next_stance_timer > jnp.float32(TIME_SLACK))
            | (~agents.on_ground)
            | on_ladder
            | bipod_active
            | lean_wall_blocked
        )
        req_lean = jnp.where(lean_refused, jnp.float32(0.0), req_lean)
        is_crouch = next_stance == STANCE_CROUCH
        move_lim = jnp.where(
            req_lean < jnp.float32(0.0),
            jnp.where(is_crouch, jnp.float32(LEAN_MOVING_LEFT[1]), jnp.float32(LEAN_MOVING_LEFT[0])),
            jnp.where(is_crouch, jnp.float32(LEAN_MOVING_RIGHT[1]), jnp.float32(LEAN_MOVING_RIGHT[0])),
        )
        max_lean = jnp.where(speed_xy > jnp.float32(LEAN_MOVING_SPEED), move_lim, jnp.float32(1.0))
        target_lean = req_lean * max_lean
        lean_step = jnp.float32(LEAN_SPEED) * dt_f
        next_lean = jnp.where(
            live,
            motor.lean + jnp.clip(target_lean - motor.lean, -lean_step, lean_step),
            motor.lean,
        ).astype(jnp.float32)
    else:
        next_lean = jnp.zeros_like(motor.lean)
    next_lean_offsets = _lean_offsets(next_lean, next_stance)

    turn_table = jnp.asarray(TURN_LIMIT_ROWS, dtype=jnp.float32)
    turn_row = jnp.where(
        (next_stance == STANCE_PRONE) & moving,
        jnp.int32(_CRAWL_ROW),
        jnp.where((next_stance == STANCE_STAND) & sprinting, jnp.int32(_SPRINT_ROW), next_stance.astype(jnp.int32)),
    )
    turn_row = jnp.where(
        (next_stance != STANCE_PRONE) & (~sprinting) & (next_lean != jnp.float32(0.0)),
        jnp.int32(_LEAN_ROW),
        turn_row,
    )
    max_turn = turn_table[turn_row] * motor.turn_rate_scale[..., None] * dt_f
    req_yaw_d = jnp.clip(action.yaw_delta.astype(jnp.float32), -max_turn[..., 0], max_turn[..., 0])
    req_pitch_d = jnp.clip(action.pitch_delta.astype(jnp.float32), -max_turn[..., 1], max_turn[..., 1])

    yaw_offset_from_body = wrap_yaw(agents.yaw - next_prone_yaw)
    prone_limited_d = _prone_yaw_delta(req_yaw_d, yaw_offset_from_body)
    eff_yaw_d = jnp.where((next_stance == STANCE_PRONE) & (~moving), prone_limited_d, req_yaw_d)
    updated_prone_yaw = jnp.where(
        live & (next_stance == STANCE_PRONE) & moving,
        wrap_yaw(agents.yaw + eff_yaw_d),
        next_prone_yaw,
    )
    next_yaw = jnp.where(live, wrap_yaw(agents.yaw + eff_yaw_d), agents.yaw)
    next_pitch = jnp.where(live, clamp_pitch(agents.pitch + req_pitch_d), agents.pitch)
    return next_lean, next_lean_offsets, next_yaw, next_pitch, updated_prone_yaw


def _integrate_substeps(
    pos: jax.Array,
    vel_xy: jax.Array,
    vz: jax.Array,
    on_ground: jax.Array,
    airborne_jump: jax.Array,
    *,
    fall_start_z: jax.Array,
    dir_scaled: jax.Array,
    wish_speed: jax.Array,
    speed_cap: jax.Array,
    ladder_climb_speed: jax.Array,
    on_ladder: jax.Array,
    live: jax.Array,
    tables: SimStaticTables,
    origin: jax.Array,
    cell_size: float,
    body_radius: float,
    substeps: int,
    h: float,
    init_on_ground: jax.Array,
    init_airborne_jump: jax.Array,
    world: WorldDynamicState | None = None,
    body_height: jax.Array | None = None,
    stop_speed: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run statically unrolled movement substeps with wall-slide, gravity, and fall damage."""
    h_f = jnp.float32(h)
    total_fall_dmg = jnp.zeros_like(vz)
    has_ceil_grid = (
        tables.hull_grid is not None
        and tables.hull_free is not None
        and tables.hull_grid.ndim >= 3
        and bool(jnp.issubdtype(tables.hull_grid.dtype, jnp.floating))
    )
    for _ in range(substeps):
        vel_xy_next = _update_ground_velocity(
            vel_xy, dir_scaled, wish_speed, speed_cap, on_ground, h=h, stop_speed=stop_speed
        )
        vel_xy = jnp.where(live[..., None], vel_xy_next, jnp.zeros_like(vel_xy))

        xy = pos[..., :2]
        cur_z = pos[..., 2]
        new_xy, floor_z, _ = _wall_slide_step(
            xy,
            vel_xy * h_f,
            cur_z,
            on_ground,
            tables,
            origin_xy=origin,
            cell_size=cell_size,
            body_radius=body_radius,
            world=world,
            body_height=body_height,
        )
        vel_xy = jnp.where(live[..., None], (new_xy - xy) / h_f, jnp.zeros_like(vel_xy))
        new_xy = jnp.where(live[..., None], new_xy, xy)

        next_vz_air = vz - jnp.float32(GRAVITY) * h_f
        pred_z_air = cur_z + jnp.float32(0.5) * (vz + next_vz_air) * h_f
        drops_off = on_ground & ((cur_z - floor_z) > jnp.float32(STEP_HEIGHT))
        in_air = (~on_ladder) & ((~on_ground) | drops_off)
        tracked_fall = jnp.where(jnp.isfinite(fall_start_z), jnp.maximum(fall_start_z, cur_z), cur_z)
        fall_start_z = jnp.where(drops_off, cur_z, jnp.where(in_air, tracked_fall, fall_start_z))

        hit_ceiling = jnp.zeros_like(in_air)
        if has_ceil_grid:
            assert tables.hull_grid is not None
            assert tables.hull_free is not None
            ceiling_z, _ = _sample_grid_ceiling_and_headroom(
                tables.hull_grid,
                tables.hull_free,
                new_xy,
                cur_z,
                origin_xy=origin,
                cell_size=cell_size,
                body_radius=body_radius,
                max_step_up=jnp.where(on_ground, jnp.float32(STEP_HEIGHT), jnp.float32(AIR_TOUCH_TOLERANCE)),
            )
            body_h = jnp.float32(STANCE_HEIGHTS[0]) if body_height is None else body_height.astype(jnp.float32)
            ceil_cap_z = ceiling_z - body_h
            hit_ceiling = in_air & jnp.isfinite(ceiling_z) & (pred_z_air > cur_z) & (pred_z_air > ceil_cap_z)
            pred_z_air = jnp.where(hit_ceiling, jnp.maximum(cur_z, jnp.minimum(pred_z_air, ceil_cap_z)), pred_z_air)
            next_vz_air = jnp.where(hit_ceiling, jnp.minimum(next_vz_air, jnp.float32(0.0)), next_vz_air)

        lands = in_air & (next_vz_air <= jnp.float32(0.0)) & (pred_z_air <= floor_z)
        drop_h = jnp.maximum(cur_z - floor_z, jnp.float32(0.0))
        eff_vz = jnp.where(hit_ceiling, jnp.minimum(vz, jnp.float32(0.0)), vz)
        impact_speed = jnp.sqrt(jnp.maximum(eff_vz * eff_vz + jnp.float32(2.0 * GRAVITY) * drop_h, jnp.float32(0.0)))
        raw_dmg = jumping.fall_damage(impact_speed, settings.GAME_VALUES).astype(jnp.float32)
        total_fall_dmg = total_fall_dmg + jnp.where(lands & live, raw_dmg, jnp.float32(0.0))

        z_ladder = cur_z + ladder_climb_speed * h_f
        new_z = jnp.where(on_ladder, z_ladder, jnp.where(lands, floor_z, jnp.where(in_air, pred_z_air, floor_z)))
        new_vz = jnp.where(
            on_ladder,
            ladder_climb_speed,
            jnp.where(lands, jnp.float32(0.0), jnp.where(in_air, next_vz_air, jnp.float32(0.0))),
        )
        new_on_ground = (~on_ladder) & (lands | (~in_air))
        new_airborne = airborne_jump & (~new_on_ground) & (~on_ladder)
        fall_start_z = jnp.where(new_on_ground | on_ladder, jnp.float32(jnp.nan), fall_start_z)

        pos = jnp.concatenate([new_xy, jnp.where(live, new_z, cur_z)[..., None]], axis=-1)
        vz = jnp.where(live, new_vz, jnp.float32(0.0))
        on_ground = jnp.where(live, new_on_ground, init_on_ground)
        airborne_jump = jnp.where(live, new_airborne, init_airborne_jump)

    return pos, vel_xy, vz, on_ground, airborne_jump, fall_start_z, total_fall_dmg


def _update_sprint_slide(
    agents: AgentState,
    action: MoveAction,
    config: SimConfig,
    *,
    next_stance: jax.Array,
    clamped_move: jax.Array,
    has_move: jax.Array,
    is_firing: jax.Array,
    on_ladder: jax.Array,
    live: jax.Array,
    dt: float,
    dt_f: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance sprint duration and slide countdown/speed."""
    motor = agents.motor
    sliding_now = motor.slide_ticks > 0
    rad = jnp.radians(agents.yaw.astype(jnp.float32))
    fwd = jnp.stack([jnp.cos(rad), jnp.sin(rad)], axis=-1)
    along = jnp.sum(clamped_move * fwd, axis=-1)
    moving_forward = along > jnp.float32(1e-3)
    sprinting = (
        live
        & action.want_sprint
        & agents.on_ground
        & (next_stance == STANCE_STAND)
        & has_move
        & moving_forward
        & (~is_firing)
        & (~(agents.weapon.sights_up > jnp.float32(0.0)))
        & (~sliding_now)
        & (~on_ladder)
    )
    next_sprint_time = jnp.where(sprinting, motor.sprint_time + dt_f, jnp.float32(0.0))

    slide_ticks_total = max(1, round(SLIDE_DURATION_SECONDS / dt))
    can_slide = (
        jnp.bool_(config.enable_slide)
        & live
        & action.want_slide
        & agents.on_ground
        & (~on_ladder)
        & (next_stance != STANCE_PRONE)
        & (~sliding_now)
        & (motor.sprint_time >= jnp.float32(SLIDE_MIN_SPRINT_SECONDS - TIME_SLACK))
    )
    next_slide_ticks = jnp.where(
        can_slide,
        jnp.int16(slide_ticks_total),
        jnp.maximum(motor.slide_ticks - jnp.int16(1), jnp.int16(0)),
    ).astype(jnp.int16)
    in_slide = next_slide_ticks > 0
    slide_elapsed = (jnp.float32(slide_ticks_total) - next_slide_ticks.astype(jnp.float32)) * dt_f
    slide_speed = jnp.where(
        slide_elapsed < jnp.float32(SLIDE_FAST_SECONDS),
        jnp.float32(SLIDE_FAST_SPEED),
        jnp.float32(SLIDE_END_SPEED),
    )
    return sprinting, next_sprint_time, next_slide_ticks, in_slide, slide_speed


def _compute_move_targets(
    clamped_move: jax.Array,
    next_yaw: jax.Array,
    next_stance: jax.Array,
    motor_heading: jax.Array,
    *,
    sprinting: jax.Array,
    in_slide: jax.Array,
    slide_speed: jax.Array,
    has_move: jax.Array,
    sights_up: jax.Array,
    reload_kind: jax.Array,
    weight_factor: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute stance/weight-limited speed cap, wish direction, wish speed, and heading."""
    w_factor = (
        jnp.ones(next_yaw.shape, dtype=jnp.float32)
        if weight_factor is None
        else jnp.clip(weight_factor.astype(jnp.float32), jnp.float32(0.1), jnp.float32(2.0))
    )
    stance_cap = jnp.where(
        next_stance == STANCE_PRONE,
        jnp.float32(PRONE_SPEED),
        jnp.where(
            next_stance == STANCE_CROUCH,
            jnp.float32(MAX_CROUCH_SPEED),
            jnp.where(sprinting, jnp.float32(MAX_SPEED), jnp.float32(RUN_SPEED)),
        ),
    )
    ads_scale = jnp.where(
        (~in_slide) & (sights_up > jnp.float32(0.0)),
        jnp.float32(ADS_SPEED_SCALE),
        jnp.float32(1.0),
    )
    reload_scale = jnp.where(
        (~in_slide) & (reload_kind > jnp.int8(0)),
        jnp.float32(RELOAD_SPEED_SCALE),
        jnp.float32(1.0),
    )
    speed_cap = jnp.where(in_slide, slide_speed, stance_cap) * w_factor * ads_scale * reload_scale
    dir_scaled = jnp.where(in_slide[..., None], motor_heading, _apply_view_fractions(clamped_move, next_yaw))
    wish_speed = jnp.minimum(
        jnp.where(in_slide, speed_cap, jnp.linalg.norm(dir_scaled, axis=-1) * speed_cap),
        speed_cap,
    )
    unit_move = clamped_move / jnp.maximum(jnp.linalg.norm(clamped_move, axis=-1, keepdims=True), jnp.float32(1e-6))
    next_heading = jnp.where((has_move & (~in_slide))[..., None], unit_move, motor_heading)
    return speed_cap, dir_scaled, wish_speed, next_heading


def _apply_prone_fire_freeze(
    agents: AgentState,
    action: MoveAction,
    firing: jax.Array | None,
    live: jax.Array,
) -> tuple[jax.Array, jax.Array, MoveAction, jax.Array, jax.Array]:
    """Freeze prone movement and drop jump/sprint/slide orders when firing while prone.

    Preserves ``action.want_stance`` so a prone player holding fire can still rise out of prone.
    """
    is_firing = (
        jnp.zeros(live.shape, dtype=jnp.bool_)
        if firing is None
        else jnp.broadcast_to(jnp.asarray(firing, dtype=jnp.bool_), live.shape)
    )
    prone_firing = live & (agents.stance == STANCE_PRONE) & is_firing
    effective_action = action._replace(
        want_jump=action.want_jump & (~prone_firing),
        want_sprint=action.want_sprint & (~prone_firing),
        want_slide=action.want_slide & (~prone_firing),
    )
    raw_move = effective_action.move_xy.astype(jnp.float32)
    raw_norm = jnp.linalg.norm(raw_move, axis=-1, keepdims=True)
    clamped_move = jnp.where(raw_norm > jnp.float32(1.0), raw_move / jnp.maximum(raw_norm, jnp.float32(1e-6)), raw_move)
    clamped_move = jnp.where(prone_firing[..., None], jnp.float32(0.0), clamped_move)
    has_move = jnp.linalg.norm(clamped_move, axis=-1) > jnp.float32(1e-3)
    return is_firing, prone_firing, effective_action, clamped_move, has_move


def _update_crawl_and_weapon_ready(
    motor_crawl_time: jax.Array,
    motor_weapon_ready_timer: jax.Array,
    vel_xy: jax.Array,
    *,
    next_stance: jax.Array,
    next_stance_from: jax.Array,
    next_stance_timer: jax.Array,
    sprinting: jax.Array,
    in_slide: jax.Array,
    sep_live: jax.Array,
    dt_f: jax.Array,
    enable_weapon_lowering: bool,
) -> tuple[jax.Array, jax.Array]:
    """Update prone crawl duration and weapon-ready timer for crawling, sprint, slide, and prone transitions."""
    in_prone_transition = (next_stance_timer > jnp.float32(TIME_SLACK)) & (
        (next_stance == STANCE_PRONE) | (next_stance_from == STANCE_PRONE)
    )
    post_speed_xy = jnp.linalg.norm(vel_xy, axis=-1)
    is_crawling = (
        sep_live
        & (next_stance == STANCE_PRONE)
        & (~in_prone_transition)
        & (post_speed_xy > jnp.float32(CRAWL_MIN_SPEED))
    )
    next_crawl_time = jnp.where(is_crawling, motor_crawl_time + dt_f, jnp.float32(0.0)).astype(jnp.float32)
    if not enable_weapon_lowering:
        return next_crawl_time, jnp.zeros_like(motor_weapon_ready_timer)
    ready_ticked = jnp.maximum(motor_weapon_ready_timer - dt_f, jnp.float32(0.0))
    ready_from_trans = jnp.where(
        in_prone_transition,
        jnp.maximum(ready_ticked, next_stance_timer),
        ready_ticked,
    )
    crawl_lowers_weapon = is_crawling & (next_crawl_time >= jnp.float32(CRAWL_LOWER_SECONDS - TIME_SLACK))
    lowers_weapon = crawl_lowers_weapon | sprinting | in_slide
    next_weapon_ready_timer = jnp.where(
        sep_live,
        jnp.where(
            lowers_weapon,
            jnp.maximum(ready_from_trans, jnp.float32(WEAPON_RAISE_SECONDS)),
            ready_from_trans,
        ),
        jnp.float32(0.0),
    ).astype(jnp.float32)
    return next_crawl_time, next_weapon_ready_timer


def _query_headroom(
    agents: AgentState,
    tables: SimStaticTables,
    *,
    need_headroom: jax.Array,
    origin: jax.Array,
    cell_size: float,
    body_radius: float,
    use_pallas: bool = False,
    pallas_interpret: bool = False,
) -> jax.Array | None:
    """Query ceiling headroom when multi-floor height and clearance grids are present."""
    if (
        tables.hull_grid is None
        or tables.hull_free is None
        or tables.hull_grid.ndim < 3
        or not bool(jnp.issubdtype(tables.hull_grid.dtype, jnp.floating))
    ):
        return None
    if use_pallas and supports_pallas_multifloor(tables):
        return sample_headroom_pallas(
            tables.hull_grid,
            tables.hull_free,
            agents.pos,
            agents.on_ground,
            need_headroom,
            origin_xy=origin,
            cell_size=cell_size,
            body_radius=body_radius,
            interpret=pallas_interpret,
        )
    _, headroom = _sample_grid_ceiling_and_headroom(
        tables.hull_grid,
        tables.hull_free,
        agents.pos[..., :2].astype(jnp.float32),
        agents.pos[..., 2].astype(jnp.float32),
        origin_xy=origin,
        cell_size=cell_size,
        body_radius=body_radius,
        max_step_up=jnp.where(agents.on_ground, jnp.float32(STEP_HEIGHT), jnp.float32(AIR_TOUCH_TOLERANCE)),
    )
    return headroom


def _run_substeps(
    pos: jax.Array,
    vel_xy: jax.Array,
    vz: jax.Array,
    on_ground: jax.Array,
    airborne_jump: jax.Array,
    *,
    fall_start_z: jax.Array,
    dir_scaled: jax.Array,
    wish_speed: jax.Array,
    speed_cap: jax.Array,
    ladder_climb_speed: jax.Array,
    on_ladder: jax.Array,
    live: jax.Array,
    tables: SimStaticTables,
    origin: jax.Array,
    cell_size: float,
    body_radius: float,
    substeps: int,
    h: float,
    init_on_ground: jax.Array,
    init_airborne_jump: jax.Array,
    world: WorldDynamicState | None,
    body_height: jax.Array,
    stop_speed: jax.Array,
    use_pallas: bool,
    pallas_interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Dispatch movement substeps to fused Pallas-Triton kernel or XLA implementation."""
    if use_pallas:
        return integrate_substeps_pallas(
            pos,
            vel_xy,
            vz,
            on_ground,
            airborne_jump,
            fall_start_z=fall_start_z,
            dir_scaled=dir_scaled,
            wish_speed=wish_speed,
            speed_cap=speed_cap,
            ladder_climb_speed=ladder_climb_speed,
            on_ladder=on_ladder,
            live=live,
            tables=tables,
            origin=origin,
            cell_size=cell_size,
            body_radius=body_radius,
            substeps=substeps,
            h=h,
            init_on_ground=init_on_ground,
            init_airborne_jump=init_airborne_jump,
            world=world,
            body_height=body_height,
            stop_speed=stop_speed,
            interpret=pallas_interpret,
        )
    return _integrate_substeps(
        pos,
        vel_xy,
        vz,
        on_ground,
        airborne_jump,
        fall_start_z=fall_start_z,
        dir_scaled=dir_scaled,
        wish_speed=wish_speed,
        speed_cap=speed_cap,
        ladder_climb_speed=ladder_climb_speed,
        on_ladder=on_ladder,
        live=live,
        tables=tables,
        origin=origin,
        cell_size=cell_size,
        body_radius=body_radius,
        substeps=substeps,
        h=h,
        init_on_ground=init_on_ground,
        init_airborne_jump=init_airborne_jump,
        world=world,
        body_height=body_height,
        stop_speed=stop_speed,
    )


def _apply_separation_and_area(
    pos: jax.Array,
    agents: AgentState,
    on_ground: jax.Array,
    live: jax.Array,
    sep_live: jax.Array,
    *,
    tables: SimStaticTables,
    dt: float,
    origin: jax.Array,
    cell_size: float,
    body_radius: float,
    separation_z_band: float,
    world: WorldDynamicState | None,
    body_height: jax.Array,
    z_unsnapped: jax.Array,
    teammate_push_mask: jax.Array | None,
    pallas_active: bool,
    pallas_mf: bool,
    pallas_interpret: bool,
) -> tuple[jax.Array, jax.Array]:
    """Resolve pairwise keepapart separation wall-slide and update nearest nav area indices."""
    if pallas_mf and supports_pallas_area_grid(tables):
        return separation_slide_and_area_pallas(
            pos,
            agents.team,
            agents.area_idx,
            tables,
            on_ground=on_ground,
            live=live,
            sep_live=sep_live,
            active_mask=agents.active_mask,
            dt=dt,
            origin_xy=origin,
            cell_size=cell_size,
            body_radius=body_radius,
            z_band=separation_z_band,
            world=world,
            body_height=body_height,
            z_unsnapped=z_unsnapped,
            teammate_push_mask=teammate_push_mask,
            interpret=pallas_interpret,
        )
    sep_delta = _pairwise_separation(
        pos,
        sep_live,
        agents.team,
        dt=dt,
        body_radius=body_radius,
        z_band=separation_z_band,
        teammate_push_mask=teammate_push_mask,
    )
    if pallas_mf:
        sep_xy, sep_floor_z = wall_slide_step_pallas(
            pos[..., :2],
            sep_delta,
            pos[..., 2],
            on_ground,
            tables,
            active_mask=sep_live,
            origin_xy=origin,
            cell_size=cell_size,
            body_radius=body_radius,
            world=world,
            body_height=body_height,
            interpret=pallas_interpret,
        )
    else:
        sep_xy, sep_floor_z, _ = _wall_slide_step(
            pos[..., :2],
            sep_delta,
            pos[..., 2],
            on_ground,
            tables,
            origin_xy=origin,
            cell_size=cell_size,
            body_radius=body_radius,
            world=world,
            body_height=body_height,
        )
    sep_pos_xy = jnp.where(sep_live[..., None], sep_xy, pos[..., :2])
    sep_pos_z = jnp.where(sep_live & on_ground, sep_floor_z, pos[..., 2])
    out_pos = jnp.concatenate([sep_pos_xy, sep_pos_z[..., None]], axis=-1)
    if pallas_active and supports_pallas_area_grid(tables):
        next_area_idx = update_area_indices_pallas(out_pos, agents.area_idx, live, tables, interpret=pallas_interpret)
    else:
        next_area_idx = jnp.where(live, _update_area_indices(out_pos, agents.area_idx, tables), agents.area_idx)
    next_area_idx = jnp.where(agents.active_mask, next_area_idx, jnp.int32(NO_INDEX))
    return out_pos, next_area_idx


def _resolve_use_pallas(use_pallas: bool | None, pallas_interpret: bool) -> bool:
    """Resolve whether ``step_movement`` should dispatch to fused Pallas-Triton kernels."""
    if pallas_interpret:
        return True
    if use_pallas is False:
        return False
    if use_pallas is True:
        return True
    return (not bool(jax.config.jax_disable_jit)) and pallas_triton_available()


def _resolve_use_cuda_ffi(
    use_pallas: bool | None,
    pallas_interpret: bool,
    tables: SimStaticTables,
    num_agents: int,
) -> bool:
    """Resolve whether ``step_movement`` should dispatch to the fused CUDA FFI kernel."""
    return (
        use_pallas is None
        and not pallas_interpret
        and (not bool(jax.config.jax_disable_jit))
        and cuda_ffi_available()
        and supports_cuda_movement(tables, num_agents)
    )


def step_movement(
    agents: AgentState,
    action: MoveAction,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    world: WorldDynamicState | None = None,
    weight_factor: jax.Array | None = None,
    origin_xy: jax.Array | None = None,
    cell_size: float = CELL,
    ladder_mask: jax.Array | None = None,
    body_radius: float = HULL_HALF_WIDTH,
    separation_z_band: float = DEFAULT_SEPARATION_Z_BAND,
    firing: jax.Array | None = None,
    teammate_push_mask: jax.Array | None = None,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> AgentState:
    """Advance agent view, posture, stamina, velocity, collision, and nav area by one tick.

    Pure JAX function with zero ``while_loop``, zero ``lax.cond``, zero ``float64``, and
    zero host callbacks. Compatible with ``jax.jit``, ``donate_argnums``, and ``jax.vmap``.
    On GPU backends, automatically dispatches multi-floor hull collision, substep integration,
    and ``area_grid`` lookups to fused Pallas-Triton kernels with XLA fallback on CPU.
    """
    if _resolve_use_cuda_ffi(use_pallas, pallas_interpret, tables, int(agents.pos.shape[1])):
        return cuda_movement_step(
            agents,
            action,
            tables,
            config,
            world=world,
            weight_factor=weight_factor,
            origin_xy=origin_xy,
            cell_size=cell_size,
            ladder_mask=ladder_mask,
            body_radius=body_radius,
            separation_z_band=separation_z_band,
            firing=firing,
            teammate_push_mask=teammate_push_mask,
        )

    dt = float(config.dt)
    dt_f = jnp.float32(dt)
    substeps = int(config.max_move_substeps)
    h = dt / float(substeps)
    pallas_active = _resolve_use_pallas(use_pallas, pallas_interpret)
    pallas_mf = pallas_active and supports_pallas_multifloor(tables)

    live = agents.alive & agents.active_mask
    motor = agents.motor
    origin = _normalize_origin(origin_xy, int(agents.pos.shape[0]))
    is_firing, prone_firing, effective_action, clamped_move, has_move = _apply_prone_fire_freeze(
        agents, action, firing, live
    )

    max_stance = STANCE_PRONE if config.enable_prone else STANCE_CROUCH
    want_stance = jnp.clip(effective_action.want_stance.astype(jnp.int8), STANCE_STAND, max_stance)
    need_headroom = (
        live & (want_stance < agents.stance.astype(jnp.int8)) & (motor.stance_timer <= jnp.float32(TIME_SLACK))
    )
    headroom = _query_headroom(
        agents,
        tables,
        need_headroom=need_headroom,
        origin=origin,
        cell_size=cell_size,
        body_radius=body_radius,
        use_pallas=pallas_mf,
        pallas_interpret=pallas_interpret,
    )
    (
        next_stance,
        next_stance_from,
        next_stance_timer,
        next_prone_cd,
        prone_yaw_after_stance,
        next_crouch_frac,
        next_eye,
    ) = _update_stance_and_eye(
        agents,
        effective_action,
        config,
        live,
        dt_f,
        headroom=headroom,
    )

    on_ladder = live & (agents.on_ladder if ladder_mask is None else (agents.on_ladder | ladder_mask.astype(jnp.bool_)))
    sprinting, next_sprint_time, next_slide_ticks, in_slide, slide_speed = _update_sprint_slide(
        agents,
        effective_action,
        config,
        next_stance=next_stance,
        clamped_move=clamped_move,
        has_move=has_move,
        is_firing=is_firing,
        on_ladder=on_ladder,
        live=live,
        dt=dt,
        dt_f=dt_f,
    )

    next_lean, next_lean_offsets, next_yaw, next_pitch, next_prone_yaw = _update_view_and_lean(
        agents,
        effective_action,
        config,
        next_stance=next_stance,
        next_stance_timer=next_stance_timer,
        next_eye=next_eye,
        next_prone_yaw=prone_yaw_after_stance,
        sprinting=sprinting,
        in_slide=in_slide,
        on_ladder=on_ladder,
        prone_firing=prone_firing,
        live=live,
        dt_f=dt_f,
        tables=tables,
        origin_xy=origin,
        cell_size=cell_size,
        use_pallas=pallas_mf,
        pallas_interpret=pallas_interpret,
    )

    jump_cd = jnp.maximum(motor.jump_cooldown - dt_f, jnp.float32(0.0))
    takes_off = (
        jnp.bool_(config.enable_jump)
        & live
        & effective_action.want_jump
        & (~motor.jump_held)
        & (jump_cd <= jnp.float32(TIME_SLACK))
        & (next_stance == STANCE_STAND)
        & (next_stance_timer <= jnp.float32(TIME_SLACK))
        & agents.on_ground
        & (~on_ladder)
        & (~in_slide)
    )
    next_jump_cd = jnp.where(takes_off, jnp.float32(jumping.JUMP_WAIT), jump_cd)
    next_jump_held = jnp.where(live, effective_action.want_jump, motor.jump_held)

    default_stam_max = jnp.float32(stamina.stamina_max(DEFAULT_LOADOUT_WEIGHT))
    full_stamina = jnp.where(motor.stamina_max > jnp.float32(0.0), motor.stamina_max, default_stam_max)
    if config.enable_stamina:
        stam = stamina.step(agents.stamina, full_stamina, sprinting, dt=dt)
        stam = jnp.where(takes_off, jnp.maximum(stam - jnp.float32(stamina.JUMP_TAKE), jnp.float32(0.0)), stam)
        next_stamina = jnp.where(live, jnp.clip(stam, jnp.float32(0.0), full_stamina), agents.stamina)
    else:
        next_stamina = agents.stamina

    speed_cap, dir_scaled, wish_speed, next_heading = _compute_move_targets(
        clamped_move,
        next_yaw,
        next_stance,
        motor.heading,
        sprinting=sprinting,
        in_slide=in_slide,
        slide_speed=slide_speed,
        has_move=has_move,
        sights_up=agents.weapon.sights_up,
        reload_kind=agents.weapon.reload_kind,
        weight_factor=weight_factor,
    )

    init_vel_xy = jnp.where(
        (live & (~prone_firing))[..., None],
        agents.vel[..., :2].astype(jnp.float32),
        jnp.zeros_like(agents.vel[..., :2]),
    )
    init_vz = jnp.where(live, jnp.where(takes_off, jnp.float32(jumping.TAKE_OFF_SPEED), agents.vel[..., 2]), 0.0)
    init_on_ground = agents.on_ground & (~takes_off) & (~on_ladder)
    init_airborne = (motor.airborne_jump | takes_off) & (~on_ladder)
    init_fall_z = jnp.where(
        takes_off,
        agents.pos[..., 2].astype(jnp.float32),
        jnp.where(init_on_ground | on_ladder, jnp.float32(jnp.nan), motor.fall_start_z),
    )

    body_height = jnp.where(
        next_stance == STANCE_PRONE,
        jnp.float32(STANCE_HEIGHTS[2]),
        jnp.where(
            next_stance == STANCE_CROUCH,
            jnp.float32(STANCE_HEIGHTS[1]),
            jnp.float32(STANCE_HEIGHTS[0]),
        ),
    )
    stop_speed = jnp.where(
        next_stance == STANCE_STAND,
        jnp.float32(STOP_SPEED_STAND),
        jnp.float32(STOP_SPEED_LOW),
    )

    pos, vel_xy, vz, on_ground, airborne_jump, fall_start_z, total_fall_dmg = _run_substeps(
        agents.pos.astype(jnp.float32),
        init_vel_xy,
        init_vz.astype(jnp.float32),
        init_on_ground,
        init_airborne,
        fall_start_z=init_fall_z,
        dir_scaled=dir_scaled,
        wish_speed=wish_speed,
        speed_cap=speed_cap,
        ladder_climb_speed=clamped_move[..., 0] * jnp.float32(LADDER_SPEED),
        on_ladder=on_ladder,
        live=live,
        tables=tables,
        origin=origin,
        cell_size=cell_size,
        body_radius=body_radius,
        substeps=substeps,
        h=h,
        init_on_ground=agents.on_ground,
        init_airborne_jump=motor.airborne_jump,
        world=world,
        body_height=body_height,
        stop_speed=stop_speed,
        use_pallas=pallas_mf,
        pallas_interpret=pallas_interpret,
    )

    next_health = jnp.where(
        live,
        jnp.clip(agents.health.astype(jnp.float32) - total_fall_dmg, jnp.float32(0.0), jnp.float32(FULL_HEALTH)),
        agents.health.astype(jnp.float32),
    )
    next_alive = agents.alive & ((~agents.active_mask) | (next_health > jnp.float32(0.0)))
    next_stamina = jnp.maximum(
        next_stamina
        - jnp.where(
            live & jnp.bool_(config.enable_stamina),
            jnp.maximum(total_fall_dmg, jnp.float32(0.0)) * jnp.float32(stamina.DAMAGE_TAKE_FRAC),
            jnp.float32(0.0),
        ),
        jnp.float32(0.0),
    ).astype(jnp.float32)

    sep_live = live & next_alive
    z_unsnapped = on_ground & ((~init_on_ground) | (pos[..., 2] != agents.pos[..., 2].astype(jnp.float32)))
    pos, next_area_idx = _apply_separation_and_area(
        pos,
        agents,
        on_ground,
        live,
        sep_live,
        tables=tables,
        dt=dt,
        origin=origin,
        cell_size=cell_size,
        body_radius=body_radius,
        separation_z_band=separation_z_band,
        world=world,
        body_height=body_height,
        z_unsnapped=z_unsnapped,
        teammate_push_mask=teammate_push_mask,
        pallas_active=pallas_active,
        pallas_mf=pallas_mf,
        pallas_interpret=pallas_interpret,
    )
    next_vel = jnp.where(
        sep_live[..., None],
        jnp.concatenate([vel_xy, vz[..., None]], axis=-1).astype(jnp.float32),
        jnp.zeros_like(agents.vel),
    )

    next_crawl_time, next_weapon_ready_timer = _update_crawl_and_weapon_ready(
        motor.crawl_time,
        motor.weapon_ready_timer,
        vel_xy,
        next_stance=next_stance,
        next_stance_from=next_stance_from,
        next_stance_timer=next_stance_timer,
        sprinting=sprinting,
        in_slide=in_slide,
        sep_live=sep_live,
        dt_f=dt_f,
        enable_weapon_lowering=config.enable_weapon_lowering,
    )

    next_motor = motor._replace(
        lean=next_lean,
        lean_offsets=next_lean_offsets,
        eye_height=next_eye,
        crouch_frac=next_crouch_frac,
        stance_from=next_stance_from,
        stance_timer=next_stance_timer,
        prone_cooldown=next_prone_cd,
        prone_yaw=next_prone_yaw,
        crawl_time=next_crawl_time,
        sprint_time=next_sprint_time,
        slide_ticks=next_slide_ticks,
        stamina_max=full_stamina,
        jump_cooldown=next_jump_cd,
        jump_held=next_jump_held,
        airborne_jump=airborne_jump,
        fall_start_z=fall_start_z,
        heading=next_heading,
        weapon_ready_timer=next_weapon_ready_timer,
    )

    return AgentState(
        pos=pos.astype(jnp.float32),
        vel=next_vel.astype(jnp.float32),
        yaw=next_yaw.astype(jnp.float32),
        pitch=next_pitch.astype(jnp.float32),
        stance=next_stance.astype(jnp.int8),
        health=next_health.astype(jnp.float32),
        alive=next_alive.astype(jnp.bool_),
        stamina=next_stamina.astype(jnp.float32),
        on_ground=on_ground.astype(jnp.bool_),
        on_ladder=on_ladder.astype(jnp.bool_),
        area_idx=next_area_idx.astype(jnp.int32),
        team=agents.team,
        active_mask=agents.active_mask,
        motor=next_motor,
        weapon=agents.weapon,
        frag_stock=agents.frag_stock,
        throw_busy_timer=agents.throw_busy_timer,
        life_age=agents.life_age,
        resupply_cooldown=agents.resupply_cooldown,
        resupply_count=agents.resupply_count,
        left_resupply_zone=agents.left_resupply_zone,
        waypoint_area_idx=agents.waypoint_area_idx,
        waypoint_anchor_pos=agents.waypoint_anchor_pos,
        waypoint_stuck_ticks=agents.waypoint_stuck_ticks,
        ordnance_stock=agents.ordnance_stock,
        cooking_kind=agents.cooking_kind,
        cooking_hold_ticks=agents.cooking_hold_ticks,
        cooking_underhand=agents.cooking_underhand,
        incendiary_impact_detonate=agents.incendiary_impact_detonate,
    )


__all__ = [
    "ADS_SPEED_SCALE",
    "CRAWL_LOWER_SECONDS",
    "CRAWL_MIN_SPEED",
    "CROUCH_ADS_EYE_LIFT",
    "CROUCH_EYE_HEIGHT",
    "CROUCH_SECONDS",
    "LEAN_BOX_HALF",
    "LEAN_SECONDS",
    "LEAN_SPEED",
    "MAX_PRONE_ENTER_PITCH",
    "MAX_STEP_UP",
    "MAX_VIEW_PITCH",
    "PRONE_EYE_HEIGHT",
    "RELOAD_SPEED_SCALE",
    "SLIDE_DURATION_SECONDS",
    "SLIDE_END_SPEED",
    "SLIDE_FAST_SPEED",
    "SLIDE_MIN_SPRINT_SECONDS",
    "STAND_EYE_HEIGHT",
    "STAND_UP_SECONDS",
    "STOP_SPEED_LOW",
    "STOP_SPEED_STAND",
    "TURN_LIMIT_ROWS",
    "WEAPON_RAISE_SECONDS",
    "MoveAction",
    "clamp_pitch",
    "idle_move_action",
    "step_movement",
    "weight_speed_factor",
    "wrap_yaw",
]
