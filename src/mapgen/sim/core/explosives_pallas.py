"""Fused Pallas-Triton GPU kernels for ``mapgen.sim.core.explosives`` with CPU interpret support.

Replaces the unfused pure-JAX explosives pipeline and its two XLA ``jax.lax.cond`` barriers
with 5 focused Pallas-Triton kernels that perform in-kernel per-block early-out via
Triton-native warp branches (``_any_lane_triton``):

1. ``explosives_spawn_prep_pallas``: per-lane hold-to-cook state transitions, free-slot
   assignment, launch velocity + pre-drawn rocket wobble, fuse countdown, and flight wobble.
2. ``explosives_ballistics_pallas``: fused multi-substep ballistic integration, agent-body
   AABB collision, and 3D BVH closest-hit (or ``hull_grid``/``hull_sdf_stand`` + floor)
   bounces in a single kernel launch with per-block early-out.
3. ``explosives_detonate_world_pallas``: per-lane detonation/deactivation/dud masks,
   cache destruction damage, smoke/fire cloud TTL decay and spawning, and breakable blast
   damage.
4. ``explosives_agent_effects_pallas``: per-agent blast damage (with in-kernel BVH segment
   occlusion or ``sight_matrix`` cover and spawn-zone friendly-fire scaling), flashbang
   blinding/deafening/suppression, unarmed 40mm direct hits, fire DoT, health/alive update,
   stock consumption, throw-busy decay, and perception updates.
5. ``explosives_attribute_pallas``: per-agent enemy/teammate blast damage and kill
   attribution with immediate early-out when no lane detonated or scored an unarmed hit.

When a block of lanes has zero active ordnance, zero active clouds, and zero throw/cook
activity, every kernel immediately takes its idle fast path with zero BVH traversal, zero
trig, and zero pairwise loops. All PRNG draws are pre-drawn outside the kernels so results
match the pure-JAX reference.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from mapgen.sim import settings as _sim_settings
from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.bvh import (
    _INV_DIR_MAX,
    LEAF_SIZE,
    RAY_EPSILON,
    SightBVH,
    _pallas_load_tri_closest_hit,
    _pallas_slab_hit,
)
from mapgen.sim.core.doors import active_breakable_blocks, resolve_breakable_tables
from mapgen.sim.core.movement_pallas import (
    PALLAS_BLOCK_SIZE,
    _any_lane_triton,
    _compiler_params,
)
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import (
    BREAKABLE_WINDOW,
    DEFAULT_BREAKABLE_WINDOW_HP,
    DEFAULT_SPAWN_ZONE_RADIUS,
    STANCE_CROUCH,
    STANCE_PRONE,
    TEAM_NONE,
    UNDERBARREL_GP25_HE,
    UNDERBARREL_GP25_SMOKE,
    UNDERBARREL_M203_HE,
    UNDERBARREL_M203_INCID,
    UNDERBARREL_M203_SMOKE,
    UNDERBARREL_RIFLE_GRENADE,
    AgentState,
    PerceptionState,
    PickupState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
)
from mapgen.sim.deafness import BLAST_SECONDS, FLASH_ROWS, MUFFLED, SILENT
from mapgen.sim.flash import FACING_ANGLES, FLASH_HOLD, FLASH_SECONDS, SIDE_SECONDS
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH, STANCE_HEIGHTS
from mapgen.sim.jaxsuppression import BLAST_RISE, FLASH_RISE, FLASH_SIDE_SHARES, HOLD_SECONDS, MAX_LEVEL

CRAWL_LOWER_SECONDS = float(_sim_settings.GAME_VALUES.crawl_grace)
MAX_STEP_UP = 24.0

# Mirror ordnance constants locally to avoid circular imports with explosives.py.
_ORD_NONE: Final[int] = 0
_ORD_FRAG: Final[int] = 1
_ORD_SMOKE: Final[int] = 2
_ORD_FLASH: Final[int] = 3
_ORD_INCENDIARY: Final[int] = 4
_ORD_C4: Final[int] = 5
_ORD_ROCKET: Final[int] = 6
_ORD_GL_40MM: Final[int] = 7
_ORD_GL_40MM_SMOKE: Final[int] = 8
_NUM_ORD_KINDS: Final[int] = 9

_DEFAULT_GL_ARMING_DISTANCE: Final[float] = 480.0
_DEFAULT_GL_SMOKE_ARMING_TICKS: Final[float] = 0.0
_DEFAULT_GL_LAUNCH_SPEED: Final[float] = 3000.0
_DEFAULT_GL_GRAVITY: Final[float] = 675.0
_DEFAULT_GL_DRAG: Final[float] = 92.0
_DEFAULT_ROCKET_START_SPEED: Final[float] = 200.0
_DEFAULT_ROCKET_MAX_SPEED: Final[float] = 3500.0
_DEFAULT_RPG_MAX_SPEED: Final[float] = 2600.0
_DEFAULT_ROCKET_ACCEL: Final[float] = 25600.0
_DEFAULT_ROCKET_DISPERSION_DEG: Final[float] = 1.0
_ROCKET_WOBBLE_INTERVAL_SECONDS: Final[float] = 0.25
_SETTLE_SPEED: Final[float] = 15.0
_BVH_SURFACE_OFFSET: Final[float] = 0.25
_BVH_RAY_BACKOFF: Final[float] = 0.05
_DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE: Final[float] = 0.0
_DEFAULT_THROW_BUSY_SECONDS: Final[float] = 2.90
_DEFAULT_AT4_BUSY_SECONDS: Final[float] = 4.40
_DEFAULT_RPG_BUSY_SECONDS: Final[float] = 4.20
_DEFAULT_RPG_RELOAD_BUSY_SECONDS: Final[float] = 7.00
_DEFAULT_GL_BUSY_SECONDS: Final[float] = 2.30
_DEFAULT_GL_RELOAD_BUSY_SECONDS: Final[float] = 5.20
_DEFAULT_THROW_SPEED: Final[float] = 1000.0
_PRONE_THROW_SPEED: Final[float] = 620.0
_DEFAULT_C4_THROW_SPEED: Final[float] = 400.0
_PRONE_C4_THROW_SPEED: Final[float] = 350.0
_COOK_EQUIP_SECONDS: Final[float] = 1.2
_COOK_FUSE_START_SECONDS: Final[float] = 1.4
_OVERHAND_EARLIEST_RELEASE_SECONDS: Final[float] = 1.8
_UNDERHAND_EARLIEST_RELEASE_SECONDS: Final[float] = 1.56
_MOLOTOV_UNDERHAND_EARLIEST_RELEASE_SECONDS: Final[float] = 2.2
_UNDERHAND_THROW_SPEED: Final[float] = 425.0
_UNDERHAND_UP_VEL: Final[float] = 250.0
_UNDERHAND_C4_THROW_SPEED: Final[float] = 250.0
_UNDERHAND_C4_UP_VEL: Final[float] = 100.0
_DEFAULT_SUPPRESSION_RESISTANCE: Final[float] = 0.15
_FLASH_HOLD_RATIO: Final[float] = FLASH_HOLD / FLASH_SECONDS
_GRENADE_TEAMMATE_REBOUND_SPEED_SCALE: Final[float] = 0.4
_GRENADE_ENEMY_REBOUND_SPEED_SCALE: Final[float] = 0.06
_GRENADE_GLASS_SPEED_SCALE: Final[float] = 0.5
_FLASH_MAX_SUPPRESSION_HOLD_SECONDS: Final[float] = 12.0
_DEFAULT_EYE_STAND: Final[float] = 64.0
_DEFAULT_EYE_CROUCH: Final[float] = 44.0
_DEFAULT_EYE_PRONE: Final[float] = 18.0

# Indices into the packed float32[16] ExplosivesTables scalar buffer.
_ET_GRAVITY: Final[int] = 0
_ET_RESTITUTION: Final[int] = 1
_ET_FRICTION: Final[int] = 2
_ET_FLOOR_Z: Final[int] = 3
_ET_FIRE_RADIUS: Final[int] = 4
_ET_FIRE_DPS: Final[int] = 5
_ET_FF_SCALE: Final[int] = 6
_ET_SPAWN_FF_SCALE: Final[int] = 7
_ET_CACHE_MULT: Final[int] = 8
_ET_ROCKET_DISP_DEG: Final[int] = 9
_ET_GL_ARMING_VAL: Final[int] = 10
_ET_GL_SMOKE_ARM_TICKS: Final[int] = 11
_ET_FLASH_MAX_BLIND: Final[int] = 12
_ET_SMOKE_TTL: Final[int] = 13
_ET_FIRE_TTL: Final[int] = 14
_ET_ATT_TEAM: Final[int] = 15

# Bit positions in packed agent flags_u8 for Kernel 1.
_AF_ACTIVE: Final[int] = 1
_AF_ALIVE: Final[int] = 2
_AF_CANNOT_THROW_BASE: Final[int] = 4
_AF_PRONE_CRAWLING: Final[int] = 8
_AF_COOK_UNDERHAND: Final[int] = 16
_AF_INCID_IMPACT: Final[int] = 32
_AF_HOLD_COOK: Final[int] = 64
_AF_REQ_UNDERHAND: Final[int] = 128


@dataclass(frozen=True, slots=True)
class _SpawnCfg:
    batch_size: int
    num_agents: int
    k_ord: int
    fuse_len: int
    dt: float
    wobble_period: int
    has_pickups: bool
    enforce_all_stocks: bool
    has_hold_cook: bool
    has_imm_throw: bool
    et_incendiary_impact: bool
    et_frag_impact: bool


@dataclass(frozen=True, slots=True)
class _BallisticsCfg:
    batch_size: int
    num_agents: int
    k_ord: int
    dt: float
    substeps: int
    has_bvh: bool
    num_bvh_nodes: int
    has_wall_bounds: bool
    grid_mode: int  # 0=none, 1=hull_height, 2=hull_mask, 3=sdf_stand
    grid_batched: bool
    grid_layers: int
    grid_w: int
    grid_h: int
    et_incendiary_impact: bool
    has_breakables: bool
    breakables_batched: bool
    k_brk: int


@dataclass(frozen=True, slots=True)
class _WorldDetCfg:
    batch_size: int
    num_agents: int
    k_ord: int
    k_smk: int
    k_fir: int
    k_brk: int
    rad_len: int
    dmg_len: int
    use_gl_arming_ticks: bool
    et_incendiary_impact: bool
    has_cache_pos: bool
    cache_batched: bool
    has_breakables: bool
    breakables_batched: bool


@dataclass(frozen=True, slots=True)
class _AgentEffCfg:
    batch_size: int
    num_agents: int
    k_ord: int
    k_fir: int
    rad_len: int
    dmg_len: int
    dt: float
    decay_timers: bool
    has_bvh: bool
    num_bvh_nodes: int
    use_sight_cover: bool
    has_spawn_zones: bool
    has_pickups: bool


def resolve_explosives_use_pallas(
    *,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> bool:
    """Resolve Pallas dispatch for ``step_explosives`` with strict erroring on explicit ``use_pallas=True``."""
    if use_pallas is False:
        return False
    if use_pallas is True or pallas_interpret:
        if not pallas_interpret and not pallas_triton_available():
            raise ValueError(
                "use_pallas=True requested on a backend without Pallas-Triton GPU support "
                "(pass pallas_interpret=True to run in CPU interpret mode)."
            )
        return True
    return (not bool(jax.config.jax_disable_jit)) and pallas_triton_available()


# ---------------------------------------------------------------------------
# Shared Triton-safe math, BVH, and grid helpers
# ---------------------------------------------------------------------------


def _triton_round_to_even_nonneg(x: jax.Array) -> jax.Array:
    """IEEE round-to-nearest-even for non-negative float32 using only ``floor`` (Triton-safe)."""
    fl = jnp.floor(x)
    frac = x - fl
    half = jnp.float32(0.5)
    is_odd = (fl.astype(jnp.int32) & jnp.int32(1)) != jnp.int32(0)
    up = (frac > half) | ((frac == half) & is_odd)
    return fl + jnp.where(up, jnp.float32(1.0), jnp.float32(0.0))


def _triton_underbarrel_ordnance_kind(ub_kind: jax.Array) -> jax.Array:
    """Map ``UNDERBARREL_*`` code vector to ``ORD_*`` code (int32)."""
    uk = ub_kind.astype(jnp.int32)
    is_he = (
        (uk == jnp.int32(UNDERBARREL_M203_HE))
        | (uk == jnp.int32(UNDERBARREL_GP25_HE))
        | (uk == jnp.int32(UNDERBARREL_RIFLE_GRENADE))
    )
    is_smoke = (uk == jnp.int32(UNDERBARREL_M203_SMOKE)) | (uk == jnp.int32(UNDERBARREL_GP25_SMOKE))
    is_incid = uk == jnp.int32(UNDERBARREL_M203_INCID)
    return jnp.where(
        is_he,
        jnp.int32(_ORD_GL_40MM),
        jnp.where(
            is_smoke,
            jnp.int32(_ORD_GL_40MM_SMOKE),
            jnp.where(is_incid, jnp.int32(_ORD_INCENDIARY), jnp.int32(_ORD_NONE)),
        ),
    )


def _triton_eye_height(stance: jax.Array, motor_eye_h: jax.Array) -> jax.Array:
    """Compute per-agent eye height above feet in registers."""
    st = stance.astype(jnp.int32)
    stance_eye = jnp.where(
        st == jnp.int32(STANCE_PRONE),
        jnp.float32(_DEFAULT_EYE_PRONE),
        jnp.where(
            st == jnp.int32(STANCE_CROUCH),
            jnp.float32(_DEFAULT_EYE_CROUCH),
            jnp.float32(_DEFAULT_EYE_STAND),
        ),
    )
    return jnp.where(motor_eye_h > jnp.float32(0.0), motor_eye_h, stance_eye)


def _triton_rotate_wobble(
    vx: jax.Array,
    vy: jax.Array,
    vz: jax.Array,
    *,
    d_yaw: jax.Array,
    d_pitch: jax.Array,
    mask: jax.Array,
    disp_deg: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Apply yaw/pitch wobble rotation preserving speed using pure cos/sin/sqrt (no arctan2)."""
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    eps = jnp.float32(1e-6)
    speed = jnp.sqrt(vx * vx + vy * vy + vz * vz)
    safe_speed = jnp.maximum(speed, eps)
    horiz = jnp.sqrt(vx * vx + vy * vy)
    has_horiz = horiz > eps
    safe_horiz = jnp.maximum(horiz, eps)

    cy0 = jnp.where(has_horiz, vx / safe_horiz, one)
    sy0 = jnp.where(has_horiz, vy / safe_horiz, zero)
    cp0 = horiz / safe_speed
    sp0 = vz / safe_speed

    cdy, sdy = jnp.cos(d_yaw), jnp.sin(d_yaw)
    cdp, sdp = jnp.cos(d_pitch), jnp.sin(d_pitch)
    cy = cy0 * cdy - sy0 * sdy
    sy = sy0 * cdy + cy0 * sdy
    cp = cp0 * cdp - sp0 * sdp
    sp = sp0 * cdp + cp0 * sdp

    min_cp = jnp.float32(math.cos(0.5 * math.pi - 1e-4))
    max_sp = jnp.float32(math.sin(0.5 * math.pi - 1e-4))
    over_pole = cp < min_cp
    cp = jnp.where(over_pole, min_cp, cp)
    sp = jnp.where(over_pole, jnp.where(sp >= zero, max_sp, zero - max_sp), sp)

    apply_m = mask & (disp_deg > zero) & (speed > eps)
    return (
        jnp.where(apply_m, cp * cy * safe_speed, vx),
        jnp.where(apply_m, cp * sy * safe_speed, vy),
        jnp.where(apply_m, sp * safe_speed, vz),
    )


def _triton_safe_inv_dir(dx: jax.Array, dy: jax.Array, dz: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute clamped inverse ray direction components without division by zero."""
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    inv_eps = jnp.float32(1.0 / _INV_DIR_MAX)
    pos_max = jnp.float32(_INV_DIR_MAX)
    neg_max = jnp.float32(-_INV_DIR_MAX)
    nz_x, nz_y, nz_z = jnp.abs(dx) > inv_eps, jnp.abs(dy) > inv_eps, jnp.abs(dz) > inv_eps
    idx = jnp.where(nz_x, one / jnp.where(nz_x, dx, one), jnp.where(dx >= zero, pos_max, neg_max))
    idy = jnp.where(nz_y, one / jnp.where(nz_y, dy, one), jnp.where(dy >= zero, pos_max, neg_max))
    idz = jnp.where(nz_z, one / jnp.where(nz_z, dz, one), jnp.where(dz >= zero, pos_max, neg_max))
    return idx, idy, idz


def _triton_bvh_first_hit(
    bvh_refs: tuple[Any, ...],
    *,
    ox_w: jax.Array,
    oy_w: jax.Array,
    oz_w: jax.Array,
    dx: jax.Array,
    dy: jax.Array,
    dz: jax.Array,
    tmax: jax.Array,
    active_init: jax.Array,
    num_nodes: int,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """In-kernel closest-hit BVH traversal returning ``(hit, best_t, nx, ny, nz)``."""
    bmin_ref, bmax_ref, miss_next_ref, leaf_idx_ref, leaf_v0_ref, leaf_e1_ref, leaf_e2_ref, bvh_origin_ref = bvh_refs
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    ray_orig = (ox_w - bvh_origin_ref[0], oy_w - bvh_origin_ref[1], oz_w - bvh_origin_ref[2])
    ray_dir = (dx, dy, dz)
    ray_inv_dir = _triton_safe_inv_dir(dx, dy, dz)
    leaf_refs = (leaf_v0_ref, leaf_e1_ref, leaf_e2_ref)
    max_steps = jnp.int32(num_nodes)

    init_node = jnp.where(active_init, jnp.int32(0), jnp.int32(-1))
    init_hit = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    init_zeros = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)

    def cond(state: tuple[jax.Array, ...]) -> jax.Array:
        return _any_lane_triton(state[0] >= jnp.int32(0)) & (state[6] < max_steps)

    def body(state: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        node, best_hit, best_t, best_nx, best_ny, best_nz, step = state
        active = node >= jnp.int32(0)
        safe_node = jnp.maximum(node, jnp.int32(0))
        aabb_hit = _pallas_slab_hit(
            bmin_ref,
            bmax_ref,
            safe_node,
            active,
            ray_orig=ray_orig,
            ray_inv_dir=ray_inv_dir,
            tmax=best_t,
            load_fn=load_fn,
        )
        lidx = load_fn(leaf_idx_ref.at[safe_node], mask=aabb_hit, other=jnp.int32(-1))
        is_leaf = lidx >= jnp.int32(0)
        mnext = load_fn(miss_next_ref.at[safe_node], mask=active & ((~aabb_hit) | is_leaf), other=jnp.int32(-1))
        test_leaf = aabb_hit & is_leaf
        new_hit, new_t, new_nx, new_ny, new_nz = jax.lax.cond(
            _any_lane_triton(test_leaf),
            lambda: _pallas_load_tri_closest_hit(
                leaf_refs,
                jnp.maximum(lidx, jnp.int32(0)),
                test_leaf,
                best_hit,
                best_t,
                best_nx,
                best_ny,
                best_nz,
                ray_orig=ray_orig,
                ray_dir=ray_dir,
                load_fn=load_fn,
            ),
            lambda: (best_hit, best_t, best_nx, best_ny, best_nz),
        )
        next_node = jnp.where(~active, jnp.int32(-1), jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), mnext))
        return next_node, new_hit, new_t, new_nx, new_ny, new_nz, step + jnp.int32(1)

    _, final_hit, final_t, raw_nx, raw_ny, raw_nz, _ = jax.lax.while_loop(
        cond, body, (init_node, init_hit, tmax, init_zeros, init_zeros, init_zeros, jnp.int32(0))
    )
    n_len = jnp.sqrt(raw_nx * raw_nx + raw_ny * raw_ny + raw_nz * raw_nz)
    valid_n = final_hit & (n_len > jnp.float32(1e-6))
    safe_n = jnp.where(valid_n, n_len, one)
    return (
        final_hit,
        final_t,
        jnp.where(valid_n, raw_nx / safe_n, zero),
        jnp.where(valid_n, raw_ny / safe_n, zero),
        jnp.where(valid_n, raw_nz / safe_n, one),
    )


def _triton_load_tri_hit(
    leaf_refs: tuple[Any, Any, Any],
    safe_lidx: jax.Array,
    test_leaf: jax.Array,
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    tmax: jax.Array,
    load_fn: Any,
) -> jax.Array:
    """Block-size-agnostic Moller-Trumbore any-hit triangle test for ``PALLAS_BLOCK_SIZE``."""
    leaf_v0_ref, leaf_e1_ref, leaf_e2_ref = leaf_refs
    ox, oy, oz = ray_orig
    dx, dy, dz = ray_dir
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    det_eps = jnp.float32(1e-7)
    neg_bary_eps = jnp.float32(-1e-5)
    one_plus_bary_eps = jnp.float32(1.0 + 1e-5)
    hit_any = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    for tri_k in range(LEAF_SIZE):
        lane_mask = test_leaf & (~hit_any)
        v0x = load_fn(leaf_v0_ref.at[safe_lidx, tri_k, 0], mask=lane_mask, other=zero)
        v0y = load_fn(leaf_v0_ref.at[safe_lidx, tri_k, 1], mask=lane_mask, other=zero)
        v0z = load_fn(leaf_v0_ref.at[safe_lidx, tri_k, 2], mask=lane_mask, other=zero)
        e1x = load_fn(leaf_e1_ref.at[safe_lidx, tri_k, 0], mask=lane_mask, other=zero)
        e1y = load_fn(leaf_e1_ref.at[safe_lidx, tri_k, 1], mask=lane_mask, other=zero)
        e1z = load_fn(leaf_e1_ref.at[safe_lidx, tri_k, 2], mask=lane_mask, other=zero)
        e2x = load_fn(leaf_e2_ref.at[safe_lidx, tri_k, 0], mask=lane_mask, other=zero)
        e2y = load_fn(leaf_e2_ref.at[safe_lidx, tri_k, 1], mask=lane_mask, other=zero)
        e2z = load_fn(leaf_e2_ref.at[safe_lidx, tri_k, 2], mask=lane_mask, other=zero)

        px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x
        det = e1x * px + e1y * py + e1z * pz
        valid_det = jnp.abs(det) > det_eps
        inv_det = one / jnp.where(valid_det, det, one)

        tx, ty, tz = ox - v0x, oy - v0y, oz - v0z
        u = (tx * px + ty * py + tz * pz) * inv_det
        qx, qy, qz = ty * e1z - tz * e1y, tz * e1x - tx * e1z, tx * e1y - ty * e1x
        v = (dx * qx + dy * qy + dz * qz) * inv_det
        t = (e2x * qx + e2y * qy + e2z * qz) * inv_det

        tri_hit = (
            lane_mask
            & valid_det
            & (u >= neg_bary_eps)
            & (v >= neg_bary_eps)
            & (u + v <= one_plus_bary_eps)
            & (t >= zero)
            & (t <= tmax)
        )
        hit_any = hit_any | tri_hit
    return hit_any


def _triton_bvh_segment_blocked(
    bvh_refs: tuple[Any, ...],
    *,
    p0x: jax.Array,
    p0y: jax.Array,
    p0z: jax.Array,
    p1x: jax.Array,
    p1y: jax.Array,
    p1z: jax.Array,
    active_init: jax.Array,
    num_nodes: int,
    load_fn: Any,
) -> jax.Array:
    """In-kernel any-hit BVH segment occlusion check matching ``bvh_segments_blocked``."""
    bmin_ref, bmax_ref, miss_next_ref, leaf_idx_ref, leaf_v0_ref, leaf_e1_ref, leaf_e2_ref, bvh_origin_ref = bvh_refs
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    eps = jnp.float32(RAY_EPSILON)
    eps2 = jnp.float32(2.0 * RAY_EPSILON)

    delx, dely, delz = p1x - p0x, p1y - p0y, p1z - p0z
    length = jnp.sqrt(delx * delx + dely * dely + delz * delz)
    has_len = length > eps2
    safe_len = jnp.where(has_len, length, one)
    dx, dy, dz = delx / safe_len, dely / safe_len, delz / safe_len

    ray_orig = (
        (p0x - bvh_origin_ref[0]) + dx * eps,
        (p0y - bvh_origin_ref[1]) + dy * eps,
        (p0z - bvh_origin_ref[2]) + dz * eps,
    )
    ray_dir = (dx, dy, dz)
    ray_inv_dir = _triton_safe_inv_dir(dx, dy, dz)
    tmax = jnp.maximum(length - eps2, zero)
    leaf_refs = (leaf_v0_ref, leaf_e1_ref, leaf_e2_ref)
    max_steps = jnp.int32(num_nodes)

    init_node = jnp.where(active_init & has_len, jnp.int32(0), jnp.int32(-1))
    init_hit = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    def cond(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        return _any_lane_triton((state[0] >= jnp.int32(0)) & (~state[1])) & (state[2] < max_steps)

    def body(state: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        node, hit, step = state
        active = (node >= jnp.int32(0)) & (~hit)
        safe_node = jnp.maximum(node, jnp.int32(0))
        aabb_hit = _pallas_slab_hit(
            bmin_ref,
            bmax_ref,
            safe_node,
            active,
            ray_orig=ray_orig,
            ray_inv_dir=ray_inv_dir,
            tmax=tmax,
            load_fn=load_fn,
        )
        lidx = load_fn(leaf_idx_ref.at[safe_node], mask=aabb_hit, other=jnp.int32(-1))
        is_leaf = lidx >= jnp.int32(0)
        mnext = load_fn(miss_next_ref.at[safe_node], mask=active & ((~aabb_hit) | is_leaf), other=jnp.int32(-1))
        test_leaf = aabb_hit & is_leaf
        leaf_hit = jax.lax.cond(
            _any_lane_triton(test_leaf),
            lambda: _triton_load_tri_hit(
                leaf_refs,
                jnp.maximum(lidx, jnp.int32(0)),
                test_leaf,
                ray_orig=ray_orig,
                ray_dir=ray_dir,
                tmax=tmax,
                load_fn=load_fn,
            ),
            lambda: jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        )
        next_node = jnp.where(
            (~active) | leaf_hit, jnp.int32(-1), jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), mnext)
        )
        return next_node, hit | leaf_hit, step + jnp.int32(1)

    _, final_hit, _ = jax.lax.while_loop(cond, body, (init_node, init_hit, jnp.int32(0)))
    return final_hit


def _triton_grid_walkable(
    grid_ref: Any,
    px: jax.Array,
    py: jax.Array,
    *,
    b_idx: jax.Array,
    mask: jax.Array,
    cfg: _BallisticsCfg,
    load_fn: Any,
) -> jax.Array:
    """Check walkability at ``(px, py)`` against flattened hull/SDF grid."""
    inv_cell = jnp.float32(1.0 / CELL)
    gx_f = jnp.floor(px * inv_cell).astype(jnp.int32)
    gy_f = jnp.floor(py * inv_cell).astype(jnp.int32)
    inside = (
        mask
        & (gx_f >= jnp.int32(0))
        & (gx_f < jnp.int32(cfg.grid_w))
        & (gy_f >= jnp.int32(0))
        & (gy_f < jnp.int32(cfg.grid_h))
    )
    gx = jnp.clip(gx_f, jnp.int32(0), jnp.int32(cfg.grid_w - 1))
    gy = jnp.clip(gy_f, jnp.int32(0), jnp.int32(cfg.grid_h - 1))

    if cfg.grid_mode == 1:
        ok = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
        for layer in range(cfg.grid_layers):
            row = (
                (b_idx * jnp.int32(cfg.grid_layers) + jnp.int32(layer)) * jnp.int32(cfg.grid_w) + gx
                if cfg.grid_batched
                else jnp.int32(layer * cfg.grid_w) + gx
            )
            val = load_fn(grid_ref.at[row, gy], mask=inside, other=jnp.float32(jnp.nan))
            ok = ok | (inside & jnp.isfinite(val))
        return ok
    if cfg.grid_mode == 2:
        row = (b_idx * jnp.int32(cfg.grid_w) + gx) if cfg.grid_batched else gx
        return inside & (load_fn(grid_ref.at[row, gy], mask=inside, other=jnp.float32(0.0)) > jnp.float32(0.0))
    return inside & (load_fn(grid_ref.at[gx, gy], mask=inside, other=jnp.float32(0.0)) > jnp.float32(0.0))


def _triton_sample_floor_z(
    grid_ref: Any,
    px: jax.Array,
    py: jax.Array,
    *,
    cur_z: jax.Array,
    b_idx: jax.Array,
    mask: jax.Array,
    fallback_z: jax.Array,
    cfg: _BallisticsCfg,
    load_fn: Any,
) -> jax.Array:
    """Sample local floor elevation matching ``_sample_local_floor_z``."""
    if cfg.grid_mode != 1:
        return jnp.full((PALLAS_BLOCK_SIZE,), fallback_z, dtype=jnp.float32)

    inv_cell = jnp.float32(1.0 / CELL)
    gx_f = jnp.floor(px * inv_cell).astype(jnp.int32)
    gy_f = jnp.floor(py * inv_cell).astype(jnp.int32)
    inside = (
        mask
        & (gx_f >= jnp.int32(0))
        & (gx_f < jnp.int32(cfg.grid_w))
        & (gy_f >= jnp.int32(0))
        & (gy_f < jnp.int32(cfg.grid_h))
    )
    gx = jnp.clip(gx_f, jnp.int32(0), jnp.int32(cfg.grid_w - 1))
    gy = jnp.clip(gy_f, jnp.int32(0), jnp.int32(cfg.grid_h - 1))

    if cfg.grid_layers == 1 and not cfg.grid_batched:
        raw = load_fn(grid_ref.at[gx, gy], mask=inside, other=jnp.float32(jnp.nan))
        return jnp.where(inside & jnp.isfinite(raw), raw, fallback_z)

    limit_z = cur_z + jnp.float32(MAX_STEP_UP)
    has_best = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    best_z = jnp.full((PALLAS_BLOCK_SIZE,), jnp.float32(-1e30), dtype=jnp.float32)
    for layer in range(cfg.grid_layers):
        row = (
            (b_idx * jnp.int32(cfg.grid_layers) + jnp.int32(layer)) * jnp.int32(cfg.grid_w) + gx
            if cfg.grid_batched
            else jnp.int32(layer * cfg.grid_w) + gx
        )
        val = load_fn(grid_ref.at[row, gy], mask=inside, other=jnp.float32(jnp.nan))
        reach = inside & jnp.isfinite(val) & (val <= limit_z)
        better = reach & ((~has_best) | (val > best_z))
        has_best = has_best | reach
        best_z = jnp.where(better, val, best_z)
    return jnp.where(has_best, best_z, fallback_z)


# ---------------------------------------------------------------------------
# Kernel 1 helpers & builder: Spawn, hold-to-cook, fuse countdown, wobble prep
# ---------------------------------------------------------------------------


def _triton_spawn_copy_ord(
    in_ord_refs: tuple[Any, ...],
    out_ord_refs: tuple[Any, ...],
    *,
    b_idx: jax.Array,
    safe_b: jax.Array,
    in_b: jax.Array,
    k_ord: int,
    idle_mode: bool,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Copy ordnance slots from input refs to output refs (also zeroing prep outputs when idle)."""
    ord_act_r, ord_pos_r, ord_vel_r, ord_kd_r, ord_fs_r, ord_ow_r, ord_im_r = in_ord_refs
    (
        o_act_r,
        o_pos_r,
        o_vel_r,
        o_kd_r,
        o_fs_r,
        o_ow_r,
        o_im_r,
        o_js_r,
        o_fd_r,
        o_ft_r,
        o_pt_r,
        o_st_r,
    ) = out_ord_refs
    zero = jnp.float32(0.0)
    u8_0, i8_0, i16_0, i32_0 = jnp.uint8(0), jnp.int8(0), jnp.int16(0), jnp.int32(0)

    def body(k: jax.Array, _: jax.Array) -> jax.Array:
        ok_idx = safe_b * jnp.int32(k_ord) + k
        out_ok = b_idx * jnp.int32(k_ord) + k
        fs = load_fn(ord_fs_r.at[safe_b, k], mask=in_b, other=i16_0)
        act_v = (
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8)
            if idle_mode
            else load_fn(ord_act_r.at[safe_b, k], mask=in_b, other=u8_0)
        )
        store_fn(o_act_r.at[b_idx, k], act_v)
        for c in range(3):
            store_fn(o_pos_r.at[out_ok, c], load_fn(ord_pos_r.at[ok_idx, c], mask=in_b, other=zero))
            store_fn(o_vel_r.at[out_ok, c], load_fn(ord_vel_r.at[ok_idx, c], mask=in_b, other=zero))
        store_fn(o_kd_r.at[b_idx, k], load_fn(ord_kd_r.at[safe_b, k], mask=in_b, other=i8_0))
        store_fn(o_fs_r.at[b_idx, k], fs)
        store_fn(o_ow_r.at[b_idx, k], load_fn(ord_ow_r.at[safe_b, k], mask=in_b, other=i16_0))
        store_fn(o_im_r.at[b_idx, k], load_fn(ord_im_r.at[safe_b, k], mask=in_b, other=u8_0))
        store_fn(o_js_r.at[b_idx, k], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8))
        store_fn(o_fd_r.at[b_idx, k], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8))
        if idle_mode:
            store_fn(o_ft_r.at[b_idx, k], fs)
            store_fn(o_pt_r.at[b_idx, k], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int16))
            store_fn(o_st_r.at[b_idx, k], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8))
        return i32_0

    jax.lax.fori_loop(i32_0, jnp.int32(k_ord), body, i32_0)


def _triton_spawn_copy_ag_unchanged(
    in_ag_refs: tuple[Any, Any, Any],
    out_ag_refs: tuple[Any, Any, Any, Any, Any, Any],
    *,
    b_idx: jax.Array,
    safe_b: jax.Array,
    in_b: jax.Array,
    num_agents: int,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Copy unchanged cooking state and zero throw outputs when no agent throws or cooks."""
    ag_flags_r, ag_ck_r, ag_ch_r = in_ag_refs
    o_threw_r, o_sp_kd_r, o_st_busy_r, o_ck_r, o_ch_r, o_cu_r = out_ag_refs
    u8_0, i8_0, i16_0, i32_0 = jnp.uint8(0), jnp.int8(0), jnp.int16(0), jnp.int32(0)

    def body(a: jax.Array, _: jax.Array) -> jax.Array:
        fl = load_fn(ag_flags_r.at[safe_b, a], mask=in_b, other=u8_0)
        cu = ((fl & jnp.uint8(_AF_COOK_UNDERHAND)) != u8_0).astype(jnp.uint8)
        store_fn(o_threw_r.at[b_idx, a], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8))
        store_fn(o_sp_kd_r.at[b_idx, a], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int8))
        store_fn(o_st_busy_r.at[b_idx, a], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8))
        store_fn(o_ck_r.at[b_idx, a], load_fn(ag_ck_r.at[safe_b, a], mask=in_b, other=i8_0))
        store_fn(o_ch_r.at[b_idx, a], load_fn(ag_ch_r.at[safe_b, a], mask=in_b, other=i16_0))
        store_fn(o_cu_r.at[b_idx, a], cu)
        return i32_0

    jax.lax.fori_loop(i32_0, jnp.int32(num_agents), body, i32_0)


def _triton_spawn_has_stock(
    stock_refs: tuple[Any, ...],
    *,
    a: jax.Array,
    safe_b: jax.Array,
    ba_idx: jax.Array,
    in_b: jax.Array,
    tk: jax.Array,
    cfg: _SpawnCfg,
    load_fn: Any,
) -> jax.Array:
    """Evaluate per-agent stock availability (including C4 single-active cap) for requested ``tk``."""
    frag_r, ord_st_r, pick_st_r, ub_k_r, ub_a_r, ord_act_r, ord_kd_r, ord_ow_r = stock_refs
    u8_0, i8_0, i16_0, i32_0 = jnp.uint8(0), jnp.int8(0), jnp.int16(0), jnp.int32(0)
    frag_st = load_fn(frag_r.at[safe_b, a], mask=in_b, other=i16_0).astype(jnp.int32)
    if (not cfg.has_pickups) and (not cfg.enforce_all_stocks):
        return (tk != jnp.int32(_ORD_FRAG)) | (frag_st > i32_0)

    safe_tk = jnp.clip(tk, i32_0, jnp.int32(_NUM_ORD_KINDS - 1))
    base_st = load_fn(ord_st_r.at[ba_idx, safe_tk], mask=in_b, other=i16_0).astype(jnp.int32)
    if cfg.has_pickups:
        base_st = jnp.maximum(base_st, load_fn(pick_st_r.at[ba_idx, safe_tk], mask=in_b, other=i16_0).astype(jnp.int32))
    base_st = jnp.where(tk == jnp.int32(_ORD_FRAG), jnp.maximum(base_st, frag_st), base_st)
    ub_ord = _triton_underbarrel_ordnance_kind(load_fn(ub_k_r.at[safe_b, a], mask=in_b, other=i8_0))
    ub_a = jnp.maximum(load_fn(ub_a_r.at[safe_b, a], mask=in_b, other=i16_0).astype(jnp.int32), i32_0)
    base_st = base_st + jnp.where((ub_ord > i32_0) & (ub_ord == tk), ub_a, i32_0)
    has_stock = (tk == i32_0) | (base_st > i32_0)
    is_req_c4 = in_b & (tk == jnp.int32(_ORD_C4)) & has_stock

    def _chk_c4() -> jax.Array:
        def c4_body(k: jax.Array, found: jax.Array) -> jax.Array:
            oa = load_fn(ord_act_r.at[safe_b, k], mask=is_req_c4, other=u8_0) != u8_0
            okd = load_fn(ord_kd_r.at[safe_b, k], mask=is_req_c4, other=i8_0).astype(jnp.int32)
            oow = load_fn(ord_ow_r.at[safe_b, k], mask=is_req_c4, other=i16_0).astype(jnp.int32)
            return found | (is_req_c4 & oa & (okd == jnp.int32(_ORD_C4)) & (oow == a))

        return jax.lax.fori_loop(i32_0, jnp.int32(cfg.k_ord), c4_body, jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_))

    own_c4 = jax.lax.cond(
        _any_lane_triton(is_req_c4), _chk_c4, lambda: jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    )
    return has_stock & (~own_c4)


def _triton_spawn_resolve_cook(
    cook_refs: tuple[Any, Any, Any],
    *,
    a: jax.Array,
    safe_b: jax.Array,
    in_b: jax.Array,
    fl: jax.Array,
    tk: jax.Array,
    ck: jax.Array,
    ch: jax.Array,
    has_stock: jax.Array,
    cfg: _SpawnCfg,
    load_fn: Any,
) -> tuple[jax.Array, ...]:
    """Compute per-agent hold-to-cook state transitions matching ``_resolve_cook_and_throw_state``."""
    busy_r, imm_r, et_fuse_r = cook_refs
    zero, u8_0, i16_0, i32_0 = jnp.float32(0.0), jnp.uint8(0), jnp.int16(0), jnp.int32(0)
    fuse_max = jnp.int32(max(cfg.fuse_len - 1, 0))
    cook_fuse_start = max(1, round(_COOK_FUSE_START_SECONDS / cfg.dt))
    start_hold_val = 1 - max(0, round(_COOK_EQUIP_SECONDS / cfg.dt))
    imm_cooked = max(0, round((_OVERHAND_EARLIEST_RELEASE_SECONDS - _COOK_FUSE_START_SECONDS) / cfg.dt))

    active_mask = in_b & ((fl & jnp.uint8(_AF_ACTIVE)) != u8_0)
    alive_now = active_mask & ((fl & jnp.uint8(_AF_ALIVE)) != u8_0)
    cannot_base, prone_crawl = (
        (fl & jnp.uint8(_AF_CANNOT_THROW_BASE)) != u8_0,
        (fl & jnp.uint8(_AF_PRONE_CRAWLING)) != u8_0,
    )
    cook_under, incid_imp = (fl & jnp.uint8(_AF_COOK_UNDERHAND)) != u8_0, (fl & jnp.uint8(_AF_INCID_IMPACT)) != u8_0
    hold_cook, req_under = (fl & jnp.uint8(_AF_HOLD_COOK)) != u8_0, (fl & jnp.uint8(_AF_REQ_UNDERHAND)) != u8_0

    busy = load_fn(busy_r.at[safe_b, a], mask=in_b, other=zero)
    was_cooking = active_mask & (ck > i32_0) & (ck < jnp.int32(_NUM_ORD_KINDS))
    is_gl_req = (tk == jnp.int32(_ORD_GL_40MM)) | (tk == jnp.int32(_ORD_GL_40MM_SMOKE))
    req_valid = (
        (tk > i32_0)
        & (tk < jnp.int32(_NUM_ORD_KINDS))
        & has_stock
        & (busy <= zero)
        & (~(cannot_base | (prone_crawl & is_gl_req)))
    )

    next_hold = ch + jnp.int32(1)
    ck_base_f = load_fn(et_fuse_r.at[jnp.clip(ck, i32_0, fuse_max)], mask=in_b, other=i16_0).astype(jnp.int32)
    is_mol = (ck == jnp.int32(_ORD_INCENDIARY)) & incid_imp
    can_cook = (~cook_under) & (~is_mol)
    cur_rem = jnp.where(
        was_cooking,
        jnp.maximum(ck_base_f - jnp.where(can_cook, jnp.maximum(ch - jnp.int32(cook_fuse_start), i32_0), i32_0), i32_0),
        i32_0,
    )
    nxt_rem = jnp.where(
        was_cooking,
        jnp.maximum(
            ck_base_f - jnp.where(can_cook, jnp.maximum(next_hold - jnp.int32(cook_fuse_start), i32_0), i32_0), i32_0
        ),
        i32_0,
    )
    drop_death = (~alive_now) & was_cooking & can_cook & (ch >= jnp.int32(cook_fuse_start))
    min_rel = jnp.where(
        cook_under,
        jnp.where(
            is_mol,
            jnp.int32(max(1, round(_MOLOTOV_UNDERHAND_EARLIEST_RELEASE_SECONDS / cfg.dt))),
            jnp.int32(max(1, round(_UNDERHAND_EARLIEST_RELEASE_SECONDS / cfg.dt))),
        ),
        jnp.int32(max(1, round(_OVERHAND_EARLIEST_RELEASE_SECONDS / cfg.dt))),
    )

    sp_kind = jnp.where(was_cooking, ck, tk)
    def_fuse = load_fn(et_fuse_r.at[jnp.clip(sp_kind, i32_0, fuse_max)], mask=in_b, other=i16_0).astype(jnp.int32)
    eff_under = jnp.where(was_cooking, cook_under, req_under)
    sp_cookable = (sp_kind >= jnp.int32(_ORD_FRAG)) & (sp_kind <= jnp.int32(_ORD_INCENDIARY))
    imm_def_fuse = jnp.where(
        sp_cookable & (~eff_under) & (~((sp_kind == jnp.int32(_ORD_INCENDIARY)) & incid_imp)),
        jnp.maximum(def_fuse - jnp.int32(imm_cooked), jnp.int32(1)),
        def_fuse,
    )
    b_zero = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    if not cfg.has_hold_cook:
        rel_cook, want_imm, det_hand = alive_now & was_cooking, alive_now & (~was_cooking) & req_valid, b_zero
        want_throw, drop_zvel = want_imm | rel_cook | drop_death, drop_death
        sp_fuse = jnp.where(was_cooking, cur_rem, imm_def_fuse)
        new_ck, new_ch, new_cu = (
            jnp.where(was_cooking, i32_0, ck),
            jnp.where(was_cooking, i32_0, ch),
            jnp.where(was_cooking, b_zero, cook_under),
        )
    else:
        is_imm = (load_fn(imm_r.at[safe_b, a], mask=in_b, other=u8_0) != u8_0) if cfg.has_imm_throw else b_zero
        req_cookable = (tk >= jnp.int32(_ORD_FRAG)) & (tk <= jnp.int32(_ORD_INCENDIARY)) & (~is_imm)
        start_cook = alive_now & (~was_cooking) & hold_cook & req_cookable & req_valid
        det_hand = alive_now & was_cooking & can_cook & (nxt_rem <= i32_0)
        rel_cook = alive_now & was_cooking & (~det_hand) & (~hold_cook) & (next_hold >= min_rel)
        still_cook = alive_now & was_cooking & (~det_hand) & (~rel_cook)
        want_imm = alive_now & (~was_cooking) & (is_imm | hold_cook) & (~req_cookable) & req_valid
        want_throw, drop_zvel = want_imm | rel_cook | det_hand | drop_death, det_hand | drop_death
        sp_fuse = jnp.where(det_hand, i32_0, jnp.where(rel_cook, nxt_rem, jnp.where(drop_death, cur_rem, imm_def_fuse)))
        new_ck = jnp.where(start_cook, tk, jnp.where(still_cook, ck, i32_0))
        new_ch = jnp.where(start_cook, jnp.int32(start_hold_val), jnp.where(still_cook, next_hold, i32_0))
        new_cu = jnp.where(start_cook, req_under, jnp.where(still_cook, cook_under, b_zero))
    return (
        want_throw,
        det_hand,
        drop_death,
        drop_zvel,
        sp_kind,
        sp_fuse,
        want_imm | rel_cook,
        eff_under,
        incid_imp,
        new_ck,
        new_ch,
        new_cu,
    )


def _triton_spawn_launch_vel(
    vel_refs: tuple[Any, ...],
    *,
    a: jax.Array,
    safe_b: jax.Array,
    ba_idx: jax.Array,
    got_slot: jax.Array,
    sp_kind: jax.Array,
    eff_under: jax.Array,
    drop_zvel: jax.Array,
    disp_deg: jax.Array,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute launch velocity (with rocket spawn wobble) and stance for newly assigned slots."""
    ag_vel_r, ag_yaw_r, ag_pitch_r, ag_st_r, act_tv_r, dy_sp_r, dp_sp_r = vel_refs
    zero = jnp.float32(0.0)
    deg2rad = jnp.float32(math.pi / 180.0)

    yaw = load_fn(ag_yaw_r.at[safe_b, a], mask=got_slot, other=zero)
    pitch = load_fn(ag_pitch_r.at[safe_b, a], mask=got_slot, other=zero)
    stance = load_fn(ag_st_r.at[safe_b, a], mask=got_slot, other=jnp.int8(0)).astype(jnp.int32)
    av_x = load_fn(ag_vel_r.at[ba_idx, 0], mask=got_slot, other=zero)
    av_y = load_fn(ag_vel_r.at[ba_idx, 1], mask=got_slot, other=zero)
    av_z = load_fn(ag_vel_r.at[ba_idx, 2], mask=got_slot, other=zero)
    yr, pr = yaw * deg2rad, pitch * deg2rad
    cp = jnp.cos(pr)
    vdx, vdy, vdz = cp * jnp.cos(yr), cp * jnp.sin(yr), jnp.sin(pr)

    is_prone = stance == jnp.int32(STANCE_PRONE)
    is_gl = (sp_kind == jnp.int32(_ORD_GL_40MM)) | (sp_kind == jnp.int32(_ORD_GL_40MM_SMOKE))
    is_rkt = sp_kind == jnp.int32(_ORD_ROCKET)
    is_c4 = sp_kind == jnp.int32(_ORD_C4)

    h_spd = jnp.where(is_prone, jnp.float32(_PRONE_THROW_SPEED), jnp.float32(_DEFAULT_THROW_SPEED))
    u_hs = jnp.float32(_UNDERHAND_THROW_SPEED)
    hvx = jnp.where(eff_under, vdx * u_hs, vdx * h_spd) + av_x
    hvy = jnp.where(eff_under, vdy * u_hs, vdy * h_spd) + av_y
    hvz = jnp.where(eff_under, vdz * u_hs + jnp.float32(_UNDERHAND_UP_VEL), vdz * h_spd) + av_z

    c_spd = jnp.where(is_prone, jnp.float32(_PRONE_C4_THROW_SPEED), jnp.float32(_DEFAULT_C4_THROW_SPEED))
    u_cs = jnp.float32(_UNDERHAND_C4_THROW_SPEED)
    cvx = jnp.where(eff_under, vdx * u_cs, vdx * c_spd) + av_x
    cvy = jnp.where(eff_under, vdy * u_cs, vdy * c_spd) + av_y
    cvz = jnp.where(eff_under, vdz * u_cs + jnp.float32(_UNDERHAND_C4_UP_VEL), vdz * c_spd) + av_z

    gl_s, rkt_s = jnp.float32(_DEFAULT_GL_LAUNCH_SPEED), jnp.float32(_DEFAULT_ROCKET_START_SPEED)
    dvx = jnp.where(is_gl, vdx * gl_s, jnp.where(is_rkt, vdx * rkt_s, jnp.where(is_c4, cvx, hvx)))
    dvy = jnp.where(is_gl, vdy * gl_s, jnp.where(is_rkt, vdy * rkt_s, jnp.where(is_c4, cvy, hvy)))
    dvz = jnp.where(is_gl, vdz * gl_s, jnp.where(is_rkt, vdz * rkt_s, jnp.where(is_c4, cvz, hvz)))

    tvx = load_fn(act_tv_r.at[ba_idx, 0], mask=got_slot, other=zero)
    tvy = load_fn(act_tv_r.at[ba_idx, 1], mask=got_slot, other=zero)
    tvz = load_fn(act_tv_r.at[ba_idx, 2], mask=got_slot, other=zero)
    use_tv = (tvx * tvx + tvy * tvy + tvz * tvz) > jnp.float32(1e-6)
    rvx, rvy, rvz = jnp.where(use_tv, tvx, dvx), jnp.where(use_tv, tvy, dvy), jnp.where(use_tv, tvz, dvz)

    dys = load_fn(dy_sp_r.at[safe_b, a], mask=got_slot & is_rkt, other=zero)
    dps = load_fn(dp_sp_r.at[safe_b, a], mask=got_slot & is_rkt, other=zero)
    rvx, rvy, rvz = _triton_rotate_wobble(
        rvx, rvy, rvz, d_yaw=dys, d_pitch=dps, mask=got_slot & is_rkt, disp_deg=disp_deg
    )
    return jnp.where(drop_zvel, zero, rvx), jnp.where(drop_zvel, zero, rvy), jnp.where(drop_zvel, zero, rvz), stance


def _triton_spawn_assign_slot(
    assign_refs: tuple[Any, ...],
    out_slot_refs: tuple[Any, ...],
    *,
    a: jax.Array,
    b_idx: jax.Array,
    safe_b: jax.Array,
    ba_idx: jax.Array,
    next_k: jax.Array,
    cook_state: tuple[jax.Array, ...],
    disp_deg: jax.Array,
    k_ord: int,
    et_frag_impact: bool,
    load_fn: Any,
    store_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Assign free slot and store spawned ordnance for wanting lanes."""
    ord_act_r, ag_pos_r, ag_eye_r, ag_lean_r, *vel_refs = assign_refs
    ag_yaw_r = vel_refs[1]
    o_act_r, o_pos_r, o_vel_r, o_kd_r, o_fs_r, o_ow_r, o_im_r, o_js_r, o_fd_r = out_slot_refs
    want_throw, det_hand, drop_death, drop_zvel, sp_kind, sp_fuse, _, eff_under, incid_imp, _, _, _ = cook_state
    zero = jnp.float32(0.0)
    u8_0, i32_0 = jnp.uint8(0), jnp.int32(0)

    def find_slot(k: jax.Array, st: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        fk, hf = st
        cand = want_throw & (~hf) & (k >= next_k)
        is_free = cand & (load_fn(ord_act_r.at[safe_b, k], mask=cand, other=jnp.uint8(1)) == u8_0)
        return jnp.where(is_free, k, fk), hf | is_free

    slot_k, got_slot = jax.lax.fori_loop(
        i32_0,
        jnp.int32(k_ord),
        find_slot,
        (
            jnp.full((PALLAS_BLOCK_SIZE,), jnp.int32(-1), dtype=jnp.int32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        ),
    )
    rvx, rvy, rvz, stance = _triton_spawn_launch_vel(
        tuple(vel_refs),
        a=a,
        safe_b=safe_b,
        ba_idx=ba_idx,
        got_slot=got_slot,
        sp_kind=sp_kind,
        eff_under=eff_under,
        drop_zvel=drop_zvel,
        disp_deg=disp_deg,
        load_fn=load_fn,
    )
    apx = load_fn(ag_pos_r.at[ba_idx, 0], mask=got_slot, other=zero)
    apy = load_fn(ag_pos_r.at[ba_idx, 1], mask=got_slot, other=zero)
    apz = load_fn(ag_pos_r.at[ba_idx, 2], mask=got_slot, other=zero)
    eye_h = _triton_eye_height(stance, load_fn(ag_eye_r.at[safe_b, a], mask=got_slot, other=zero))
    yaw_r = load_fn(ag_yaw_r.at[safe_b, a], mask=got_slot, other=zero) * jnp.float32(math.pi / 180.0)
    shot_y = load_fn(ag_lean_r.at[ba_idx, 0], mask=got_slot, other=zero)
    shot_z = load_fn(ag_lean_r.at[ba_idx, 1], mask=got_slot, other=zero)
    spx = jnp.where(drop_death, apx, apx - jnp.sin(yaw_r) * shot_y)
    spy = jnp.where(drop_death, apy, apy + jnp.cos(yaw_r) * shot_y)
    spz = apz + jnp.where(drop_death, jnp.float32(16.0), eye_h + shot_z)
    sp_imp = (sp_kind == jnp.int32(_ORD_INCENDIARY)) & incid_imp
    if et_frag_impact:
        sp_imp = sp_imp | (sp_kind == jnp.int32(_ORD_FRAG))

    safe_k = jnp.maximum(slot_k, i32_0)
    out_ok = b_idx * jnp.int32(k_ord) + safe_k
    ones_u8 = jnp.ones((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8)
    store_fn(o_act_r.at[b_idx, safe_k], ones_u8, mask=got_slot)
    store_fn(o_pos_r.at[out_ok, 0], spx, mask=got_slot)
    store_fn(o_pos_r.at[out_ok, 1], spy, mask=got_slot)
    store_fn(o_pos_r.at[out_ok, 2], spz, mask=got_slot)
    store_fn(o_vel_r.at[out_ok, 0], rvx, mask=got_slot)
    store_fn(o_vel_r.at[out_ok, 1], rvy, mask=got_slot)
    store_fn(o_vel_r.at[out_ok, 2], rvz, mask=got_slot)
    store_fn(o_kd_r.at[b_idx, safe_k], sp_kind.astype(jnp.int8), mask=got_slot)
    store_fn(o_fs_r.at[b_idx, safe_k], sp_fuse.astype(jnp.int16), mask=got_slot)
    store_fn(
        o_ow_r.at[b_idx, safe_k], jnp.full((PALLAS_BLOCK_SIZE,), a, dtype=jnp.int32).astype(jnp.int16), mask=got_slot
    )
    store_fn(o_im_r.at[b_idx, safe_k], sp_imp.astype(jnp.uint8), mask=got_slot)
    store_fn(o_js_r.at[b_idx, safe_k], ones_u8, mask=got_slot)
    store_fn(o_fd_r.at[b_idx, safe_k], det_hand.astype(jnp.uint8), mask=got_slot)
    return jnp.where(got_slot, slot_k + jnp.int32(1), next_k), got_slot


def _triton_spawn_prep_fuse_wobble(
    prep_refs: tuple[Any, ...],
    *,
    b_idx: jax.Array,
    safe_b: jax.Array,
    in_b: jax.Array,
    disp_deg: jax.Array,
    cfg: _SpawnCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Compute fuse countdown, prior flight ticks, stick mask, and flight rocket wobble."""
    o_act_r, o_vel_r, o_kd_r, o_fs_r, o_im_r, o_js_r, o_ft_r, o_pt_r, o_st_r, et_f_r, dy_f_r, dp_f_r = prep_refs
    zero = jnp.float32(0.0)
    u8_0, i8_0, i16_0, i32_0 = jnp.uint8(0), jnp.int8(0), jnp.int16(0), jnp.int32(0)
    fuse_max = jnp.int32(max(cfg.fuse_len - 1, 0))

    def body(k: jax.Array, _: jax.Array) -> jax.Array:
        out_ok = b_idx * jnp.int32(cfg.k_ord) + k
        oa = (load_fn(o_act_r.at[b_idx, k], mask=in_b, other=u8_0) != u8_0) & in_b
        kd = load_fn(o_kd_r.at[b_idx, k], mask=in_b, other=i8_0).astype(jnp.int32)
        fs = load_fn(o_fs_r.at[b_idx, k], mask=in_b, other=i16_0).astype(jnp.int32)
        im = load_fn(o_im_r.at[b_idx, k], mask=in_b, other=u8_0) != u8_0
        js = load_fn(o_js_r.at[b_idx, k], mask=in_b, other=u8_0) != u8_0

        is_c4 = kd == jnp.int32(_ORD_C4)
        is_rkt = kd == jnp.int32(_ORD_ROCKET)
        is_mol = (
            (kd == jnp.int32(_ORD_INCENDIARY)) & im
            if cfg.et_incendiary_impact
            else jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
        )
        is_imp_frag = (kd == jnp.int32(_ORD_FRAG)) & im
        is_gl = (kd == jnp.int32(_ORD_GL_40MM)) | (kd == jnp.int32(_ORD_GL_40MM_SMOKE))
        f_ticked = jnp.where(oa & (~(is_c4 | is_mol)), jnp.maximum(fs - jnp.int32(1), i32_0), fs)
        init_f = load_fn(et_f_r.at[jnp.clip(kd, i32_0, fuse_max)], mask=in_b, other=i16_0).astype(jnp.int32)
        p_ticks = jnp.maximum(init_f - fs, i32_0)

        store_fn(o_ft_r.at[b_idx, k], f_ticked.astype(jnp.int16))
        store_fn(o_pt_r.at[b_idx, k], p_ticks.astype(jnp.int16))
        store_fn(o_st_r.at[b_idx, k], (is_c4 | is_rkt | is_gl | is_mol | is_imp_frag).astype(jnp.uint8))

        wobble_m = oa & is_rkt & (~js) & (p_ticks > i32_0) & ((p_ticks % jnp.int32(cfg.wobble_period)) == i32_0)

        def _do_wobble() -> None:
            vx = load_fn(o_vel_r.at[out_ok, 0], mask=wobble_m, other=zero)
            vy = load_fn(o_vel_r.at[out_ok, 1], mask=wobble_m, other=zero)
            vz = load_fn(o_vel_r.at[out_ok, 2], mask=wobble_m, other=zero)
            dyf = load_fn(dy_f_r.at[safe_b, k], mask=wobble_m, other=zero)
            dpf = load_fn(dp_f_r.at[safe_b, k], mask=wobble_m, other=zero)
            nvx, nvy, nvz = _triton_rotate_wobble(vx, vy, vz, d_yaw=dyf, d_pitch=dpf, mask=wobble_m, disp_deg=disp_deg)
            store_fn(o_vel_r.at[out_ok, 0], nvx, mask=wobble_m)
            store_fn(o_vel_r.at[out_ok, 1], nvy, mask=wobble_m)
            store_fn(o_vel_r.at[out_ok, 2], nvz, mask=wobble_m)

        jax.lax.cond(_any_lane_triton(wobble_m), _do_wobble, lambda: None)
        return i32_0

    jax.lax.fori_loop(i32_0, jnp.int32(cfg.k_ord), body, i32_0)


def _make_spawn_prep_kernel(cfg: _SpawnCfg, *, load_fn: Any, store_fn: Any) -> Any:
    """Build per-lane Pallas-Triton kernel for ``_spawn_ordnance`` + fuse/wobble prep."""

    def kernel(  # noqa: PLR0917
        ord_active_ref: Any,
        ord_pos_ref: Any,
        ord_vel_ref: Any,
        ord_kind_ref: Any,
        ord_fuse_ref: Any,
        ord_owner_ref: Any,
        ord_imp_det_ref: Any,
        ag_pos_ref: Any,
        ag_vel_ref: Any,
        ag_yaw_ref: Any,
        ag_pitch_ref: Any,
        ag_stance_ref: Any,
        ag_eye_h_ref: Any,
        ag_lean_ref: Any,
        ag_flags_ref: Any,
        ag_imm_ref: Any,
        ag_frag_stock_ref: Any,
        ag_ord_stock_ref: Any,
        ag_pick_stock_ref: Any,
        ag_ub_kind_ref: Any,
        ag_ub_ammo_ref: Any,
        ag_throw_busy_ref: Any,
        ag_cook_kind_ref: Any,
        ag_cook_hold_ref: Any,
        act_throw_kind_ref: Any,
        act_throw_vel_ref: Any,
        d_yaw_spawn_ref: Any,
        d_pitch_spawn_ref: Any,
        d_yaw_flight_ref: Any,
        d_pitch_flight_ref: Any,
        et_fuse_ref: Any,
        et_scalars_ref: Any,
        out_ord_active_ref: Any,
        out_ord_pos_ref: Any,
        out_ord_vel_ref: Any,
        out_ord_kind_ref: Any,
        out_ord_fuse_ref: Any,
        out_ord_owner_ref: Any,
        out_ord_imp_det_ref: Any,
        out_just_spawned_ref: Any,
        out_force_det_ref: Any,
        out_fuse_ticked_ref: Any,
        out_prior_ticks_ref: Any,
        out_stick_ref: Any,
        out_ag_threw_ref: Any,
        out_spawn_kind_ref: Any,
        out_start_busy_ref: Any,
        out_cook_kind_ref: Any,
        out_cook_hold_ref: Any,
        out_cook_under_ref: Any,
        out_lane_has_ord_ref: Any,
        out_lane_has_throw_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        b_idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_b = b_idx < jnp.int32(cfg.batch_size)
        safe_b = jnp.minimum(b_idx, jnp.int32(cfg.batch_size - 1))
        u8_0, i8_0, i16_0, i32_0 = jnp.uint8(0), jnp.int8(0), jnp.int16(0), jnp.int32(0)

        in_ord_refs = (
            ord_active_ref,
            ord_pos_ref,
            ord_vel_ref,
            ord_kind_ref,
            ord_fuse_ref,
            ord_owner_ref,
            ord_imp_det_ref,
        )
        out_ord_refs = (
            out_ord_active_ref,
            out_ord_pos_ref,
            out_ord_vel_ref,
            out_ord_kind_ref,
            out_ord_fuse_ref,
            out_ord_owner_ref,
            out_ord_imp_det_ref,
            out_just_spawned_ref,
            out_force_det_ref,
            out_fuse_ticked_ref,
            out_prior_ticks_ref,
            out_stick_ref,
        )
        in_ag_cook_refs = (ag_flags_ref, ag_cook_kind_ref, ag_cook_hold_ref)
        out_ag_refs = (
            out_ag_threw_ref,
            out_spawn_kind_ref,
            out_start_busy_ref,
            out_cook_kind_ref,
            out_cook_hold_ref,
            out_cook_under_ref,
        )

        has_ord_init = jax.lax.fori_loop(
            i32_0,
            jnp.int32(cfg.k_ord),
            lambda k, acc: acc | (in_b & (load_fn(ord_active_ref.at[safe_b, k], mask=in_b, other=u8_0) != u8_0)),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        )
        has_throw_or_cook = jax.lax.fori_loop(
            i32_0,
            jnp.int32(cfg.num_agents),
            lambda a, acc: (
                acc
                | (
                    in_b
                    & (
                        (load_fn(act_throw_kind_ref.at[safe_b, a], mask=in_b, other=i8_0) != i8_0)
                        | (load_fn(ag_cook_kind_ref.at[safe_b, a], mask=in_b, other=i8_0) != i8_0)
                    )
                )
            ),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        )

        def _idle_block() -> None:
            _triton_spawn_copy_ord(
                in_ord_refs,
                out_ord_refs,
                b_idx=b_idx,
                safe_b=safe_b,
                in_b=in_b,
                k_ord=cfg.k_ord,
                idle_mode=True,
                load_fn=load_fn,
                store_fn=store_fn,
            )
            _triton_spawn_copy_ag_unchanged(
                in_ag_cook_refs,
                out_ag_refs,
                b_idx=b_idx,
                safe_b=safe_b,
                in_b=in_b,
                num_agents=cfg.num_agents,
                load_fn=load_fn,
                store_fn=store_fn,
            )
            store_fn(out_lane_has_ord_ref.at[b_idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8))
            store_fn(out_lane_has_throw_ref.at[b_idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8))

        def _active_block() -> None:
            disp_deg = et_scalars_ref[_ET_ROCKET_DISP_DEG]
            _triton_spawn_copy_ord(
                in_ord_refs,
                out_ord_refs,
                b_idx=b_idx,
                safe_b=safe_b,
                in_b=in_b,
                k_ord=cfg.k_ord,
                idle_mode=False,
                load_fn=load_fn,
                store_fn=store_fn,
            )
            stock_refs = (
                ag_frag_stock_ref,
                ag_ord_stock_ref,
                ag_pick_stock_ref,
                ag_ub_kind_ref,
                ag_ub_ammo_ref,
                ord_active_ref,
                ord_kind_ref,
                ord_owner_ref,
            )
            assign_refs = (
                ord_active_ref,
                ag_pos_ref,
                ag_eye_h_ref,
                ag_lean_ref,
                ag_vel_ref,
                ag_yaw_ref,
                ag_pitch_ref,
                ag_stance_ref,
                act_throw_vel_ref,
                d_yaw_spawn_ref,
                d_pitch_spawn_ref,
            )

            def _run_spawn() -> tuple[jax.Array, jax.Array]:
                def ag_body(a: jax.Array, carry: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, ...]:
                    next_k, lane_ord, lane_threw = carry
                    ba_idx = safe_b * jnp.int32(cfg.num_agents) + a
                    fl = load_fn(ag_flags_ref.at[safe_b, a], mask=in_b, other=u8_0)
                    tk = load_fn(act_throw_kind_ref.at[safe_b, a], mask=in_b, other=i8_0).astype(jnp.int32)
                    ck = load_fn(ag_cook_kind_ref.at[safe_b, a], mask=in_b, other=i8_0).astype(jnp.int32)
                    ch = load_fn(ag_cook_hold_ref.at[safe_b, a], mask=in_b, other=i16_0).astype(jnp.int32)
                    has_st = _triton_spawn_has_stock(
                        stock_refs, a=a, safe_b=safe_b, ba_idx=ba_idx, in_b=in_b, tk=tk, cfg=cfg, load_fn=load_fn
                    )
                    cook_st = _triton_spawn_resolve_cook(
                        (ag_throw_busy_ref, ag_imm_ref, et_fuse_ref),
                        a=a,
                        safe_b=safe_b,
                        in_b=in_b,
                        fl=fl,
                        tk=tk,
                        ck=ck,
                        ch=ch,
                        has_stock=has_st,
                        cfg=cfg,
                        load_fn=load_fn,
                    )
                    store_fn(out_spawn_kind_ref.at[b_idx, a], cook_st[4].astype(jnp.int8))
                    store_fn(out_start_busy_ref.at[b_idx, a], cook_st[6].astype(jnp.uint8))
                    store_fn(out_cook_kind_ref.at[b_idx, a], cook_st[9].astype(jnp.int8))
                    store_fn(out_cook_hold_ref.at[b_idx, a], cook_st[10].astype(jnp.int16))
                    store_fn(out_cook_under_ref.at[b_idx, a], cook_st[11].astype(jnp.uint8))
                    new_nk, threw_a = jax.lax.cond(
                        _any_lane_triton(cook_st[0]),
                        lambda: _triton_spawn_assign_slot(
                            assign_refs,
                            out_ord_refs[:9],
                            a=a,
                            b_idx=b_idx,
                            safe_b=safe_b,
                            ba_idx=ba_idx,
                            next_k=next_k,
                            cook_state=cook_st,
                            disp_deg=disp_deg,
                            k_ord=cfg.k_ord,
                            et_frag_impact=cfg.et_frag_impact,
                            load_fn=load_fn,
                            store_fn=store_fn,
                        ),
                        lambda: (next_k, jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)),
                    )
                    store_fn(out_ag_threw_ref.at[b_idx, a], threw_a.astype(jnp.uint8))
                    return new_nk, lane_ord | threw_a, lane_threw | threw_a

                _, lo, lt = jax.lax.fori_loop(
                    i32_0,
                    jnp.int32(cfg.num_agents),
                    ag_body,
                    (
                        jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
                        has_ord_init,
                        jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
                    ),
                )
                return lo, lt

            def _skip_spawn() -> tuple[jax.Array, jax.Array]:
                _triton_spawn_copy_ag_unchanged(
                    in_ag_cook_refs,
                    out_ag_refs,
                    b_idx=b_idx,
                    safe_b=safe_b,
                    in_b=in_b,
                    num_agents=cfg.num_agents,
                    load_fn=load_fn,
                    store_fn=store_fn,
                )
                return has_ord_init, jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

            lane_ord, lane_threw = jax.lax.cond(_any_lane_triton(has_throw_or_cook), _run_spawn, _skip_spawn)
            prep_refs = (
                out_ord_active_ref,
                out_ord_vel_ref,
                out_ord_kind_ref,
                out_ord_fuse_ref,
                out_ord_imp_det_ref,
                out_just_spawned_ref,
                out_fuse_ticked_ref,
                out_prior_ticks_ref,
                out_stick_ref,
                et_fuse_ref,
                d_yaw_flight_ref,
                d_pitch_flight_ref,
            )
            _triton_spawn_prep_fuse_wobble(
                prep_refs,
                b_idx=b_idx,
                safe_b=safe_b,
                in_b=in_b,
                disp_deg=disp_deg,
                cfg=cfg,
                load_fn=load_fn,
                store_fn=store_fn,
            )
            store_fn(out_lane_has_ord_ref.at[b_idx], lane_ord.astype(jnp.uint8))
            store_fn(out_lane_has_throw_ref.at[b_idx], lane_threw.astype(jnp.uint8))

        jax.lax.cond(_any_lane_triton(has_ord_init | has_throw_or_cook), _active_block, _idle_block)

    return kernel


# ---------------------------------------------------------------------------
# Kernel 2 helpers & builder: Fused multi-substep ballistics + BVH/grid bounce
# ---------------------------------------------------------------------------


def _triton_ballistics_body_check(
    ag_refs: tuple[Any, Any, Any],
    *,
    p0: tuple[jax.Array, jax.Array, jax.Array],
    p1: tuple[jax.Array, jax.Array, jax.Array],
    vel: tuple[jax.Array, jax.Array, jax.Array],
    base_a: jax.Array,
    owner: jax.Array,
    js: jax.Array,
    need_body: jax.Array,
    num_agents: int,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Check projectile segment ``p0 -> p1`` against alive agent AABBs, returning hit normal."""
    ag_pos_ref, ag_stance_ref, ag_live_ref = ag_refs
    px, py, pz = p0
    nx, ny, nz = p1
    svx, svy, svz = vel
    zero, one, eps = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(1e-6)
    pos_inf, neg_inf = jnp.float32(math.inf), jnp.float32(-math.inf)
    sx, sy, sz = nx - px, ny - py, nz - pz
    px_par, py_par, pz_par = jnp.abs(sx) < eps, jnp.abs(sy) < eps, jnp.abs(sz) < eps
    sx_s, sy_s, sz_s = jnp.where(px_par, one, sx), jnp.where(py_par, one, sy), jnp.where(pz_par, one, sz)
    hw = jnp.float32(HULL_HALF_WIDTH)
    u8_0, i32_0 = jnp.uint8(0), jnp.int32(0)

    def ab_body(a: jax.Array, st: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        best_t, best_a, best_ax = st
        a_flat = base_a + a
        cand = need_body & (~(js & (owner == a)))
        live_a = cand & (load_fn(ag_live_ref.at[a_flat], mask=cand, other=u8_0) != u8_0)
        ax = load_fn(ag_pos_ref.at[a_flat, 0], mask=live_a, other=zero)
        ay = load_fn(ag_pos_ref.at[a_flat, 1], mask=live_a, other=zero)
        az = load_fn(ag_pos_ref.at[a_flat, 2], mask=live_a, other=zero)
        ast = load_fn(ag_stance_ref.at[a_flat], mask=live_a, other=jnp.int8(0)).astype(jnp.int32)
        ah = jnp.where(
            ast == jnp.int32(STANCE_PRONE),
            jnp.float32(STANCE_HEIGHTS[2]),
            jnp.where(ast == jnp.int32(STANCE_CROUCH), jnp.float32(STANCE_HEIGHTS[1]), jnp.float32(STANCE_HEIGHTS[0])),
        )
        tx0, tx1 = (ax - hw - px) / sx_s, (ax + hw - px) / sx_s
        ty0, ty1 = (ay - hw - py) / sy_s, (ay + hw - py) / sy_s
        tz0, tz1 = (az - pz) / sz_s, (az + ah - pz) / sz_s
        in_x, in_y, in_z = (
            (px >= ax - hw) & (px <= ax + hw),
            (py >= ay - hw) & (py <= ay + hw),
            (pz >= az) & (pz <= az + ah),
        )
        lo_x = jnp.where(px_par, jnp.where(in_x, neg_inf, pos_inf), jnp.minimum(tx0, tx1))
        lo_y = jnp.where(py_par, jnp.where(in_y, neg_inf, pos_inf), jnp.minimum(ty0, ty1))
        lo_z = jnp.where(pz_par, jnp.where(in_z, neg_inf, pos_inf), jnp.minimum(tz0, tz1))
        t_ent = jnp.maximum(jnp.maximum(lo_x, lo_y), lo_z)
        t_ext = jnp.minimum(
            jnp.minimum(
                jnp.where(px_par, jnp.where(in_x, pos_inf, neg_inf), jnp.maximum(tx0, tx1)),
                jnp.where(py_par, jnp.where(in_y, pos_inf, neg_inf), jnp.maximum(ty0, ty1)),
            ),
            jnp.where(pz_par, jnp.where(in_z, pos_inf, neg_inf), jnp.maximum(tz0, tz1)),
        )
        hit_a = live_a & (t_ent <= t_ext) & (t_ent >= zero) & (t_ent <= one)
        t_cand = jnp.maximum(t_ent, zero)
        better = hit_a & (t_cand < best_t)
        ent_ax = jnp.where(
            (lo_x >= lo_y) & (lo_x >= lo_z),
            i32_0,
            jnp.where(lo_y >= lo_z, jnp.int32(1), jnp.int32(2)),
        )
        return jnp.where(better, t_cand, best_t), jnp.where(better, a, best_a), jnp.where(better, ent_ax, best_ax)

    min_t, hit_a, hit_ax = jax.lax.fori_loop(
        i32_0,
        jnp.int32(num_agents),
        ab_body,
        (
            jnp.full((PALLAS_BLOCK_SIZE,), pos_inf, dtype=jnp.float32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
        ),
    )
    b_hit = jnp.isfinite(min_t)
    t_use = jnp.where(b_hit, min_t, one)
    rnx = jnp.where(hit_ax == i32_0, jnp.where(sx >= zero, zero - one, one), zero)
    rny = jnp.where(hit_ax == jnp.int32(1), jnp.where(sy >= zero, zero - one, one), zero)
    rnz = jnp.where(hit_ax == jnp.int32(2), jnp.where(sz >= zero, zero - one, one), zero)
    flip_n = (svx * rnx + svy * rny + svz * rnz) > zero
    bnx = jnp.where(flip_n, zero - rnx, rnx)
    bny = jnp.where(flip_n, zero - rny, rny)
    bnz = jnp.where(flip_n, zero - rnz, rnz)
    return (
        jnp.where(b_hit, px + sx * t_use, nx),
        jnp.where(b_hit, py + sy * t_use, ny),
        jnp.where(b_hit, pz + sz * t_use, nz),
        b_hit,
        hit_a,
        jnp.sqrt(svx * svx + svy * svy + svz * svz),
        bnx,
        bny,
        bnz,
    )


def _triton_ballistics_bvh_collide(
    bvh_refs: tuple[Any, ...],
    *,
    p0: tuple[jax.Array, jax.Array, jax.Array],
    p1: tuple[jax.Array, jax.Array, jax.Array],
    vel: tuple[jax.Array, jax.Array, jax.Array],
    env_active: jax.Array,
    stop_on_impact: jax.Array,
    restit: jax.Array,
    friction: jax.Array,
    num_bvh_nodes: int,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Resolve 3D BVH closest-hit collision and normal-based bounce for one substep."""
    px, py, pz = p0
    nx, ny, nz = p1
    svx, svy, svz = vel
    zero, eps = jnp.float32(0.0), jnp.float32(1e-6)
    segx, segy, segz = nx - px, ny - py, nz - pz
    seg_len = jnp.sqrt(segx * segx + segy * segy + segz * segz)
    has_seg = env_active & (seg_len > eps)
    safe_sl = jnp.maximum(seg_len, eps)
    sdx, sdy, sdz = segx / safe_sl, segy / safe_sl, segz / safe_sl
    b_hit_raw, h_dist, hnx, hny, hnz = jax.lax.cond(
        _any_lane_triton(has_seg),
        lambda: _triton_bvh_first_hit(
            bvh_refs,
            ox_w=px,
            oy_w=py,
            oz_w=pz,
            dx=sdx,
            dy=sdy,
            dz=sdz,
            tmax=seg_len,
            active_init=has_seg,
            num_nodes=num_bvh_nodes,
            load_fn=load_fn,
        ),
        lambda: (
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
            seg_len,
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
            jnp.ones((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
        ),
    )
    bvh_hit = env_active & b_hit_raw & (h_dist <= seg_len)
    flip_n = (svx * hnx + svy * hny + svz * hnz) > zero
    nnx, nny, nnz = (
        jnp.where(flip_n, zero - hnx, hnx),
        jnp.where(flip_n, zero - hny, hny),
        jnp.where(flip_n, zero - hnz, hnz),
    )
    bk_d, off = jnp.maximum(h_dist - jnp.float32(_BVH_RAY_BACKOFF), zero), jnp.float32(_BVH_SURFACE_OFFSET)
    v_dot_n = svx * nnx + svy * nny + svz * nnz
    vnx, vny, vnz = v_dot_n * nnx, v_dot_n * nny, v_dot_n * nnz
    vtx, vty, vtz = svx - vnx, svy - vny, svz - vnz
    is_flr, vn_spd = nnz > jnp.float32(0.5), jnp.abs(v_dot_n) * restit
    settle = vn_spd < jnp.float32(_SETTLE_SPEED)
    vbx = jnp.where(is_flr, vtx * friction + jnp.where(settle, zero, nnx * vn_spd), vtx - vnx * restit)
    vby = jnp.where(is_flr, vty * friction + jnp.where(settle, zero, nny * vn_spd), vty - vny * restit)
    vbz = jnp.where(is_flr, vtz * friction + jnp.where(settle, zero, nnz * vn_spd), vtz - vnz * restit)
    return (
        jnp.where(bvh_hit, px + sdx * bk_d + nnx * off, nx),
        jnp.where(bvh_hit, py + sdy * bk_d + nny * off, ny),
        jnp.where(bvh_hit, pz + sdz * bk_d + nnz * off, nz),
        jnp.where(bvh_hit, jnp.where(stop_on_impact, zero, vbx), svx),
        jnp.where(bvh_hit, jnp.where(stop_on_impact, zero, vby), svy),
        jnp.where(bvh_hit, jnp.where(stop_on_impact, zero, vbz), svz),
        bvh_hit,
    )


def _triton_ballistics_env_collide(
    bvh_refs: tuple[Any, ...],
    grid_ref: Any,
    wall_bounds_ref: Any,
    *,
    p0: tuple[jax.Array, jax.Array, jax.Array],
    p1: tuple[jax.Array, jax.Array, jax.Array],
    vel: tuple[jax.Array, jax.Array, jax.Array],
    b_idx: jax.Array,
    env_active: jax.Array,
    stick_mask: jax.Array,
    stop_on_impact: jax.Array,
    phys: tuple[jax.Array, jax.Array, jax.Array],
    cfg: _BallisticsCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Resolve BVH or fallback grid/floor + optional ``wall_bounds`` collision for one substep."""
    px, py, pz = p0
    nx, ny, nz = p1
    svx, svy, svz = vel
    restit, friction, floor_z = phys
    zero = jnp.float32(0.0)

    if cfg.has_bvh:
        pox, poy, poz, vox, voy, voz, env_hit = _triton_ballistics_bvh_collide(
            bvh_refs,
            p0=p0,
            p1=p1,
            vel=vel,
            env_active=env_active,
            stop_on_impact=stop_on_impact,
            restit=restit,
            friction=friction,
            num_bvh_nodes=cfg.num_bvh_nodes,
            load_fn=load_fn,
        )
    else:
        env_hit = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
        if cfg.grid_mode != 0:
            ok_full = _triton_grid_walkable(grid_ref, nx, ny, b_idx=b_idx, mask=env_active, cfg=cfg, load_fn=load_fn)
            hit_gw = env_active & (~ok_full)
            ok_x = _triton_grid_walkable(grid_ref, nx, py, b_idx=b_idx, mask=hit_gw, cfg=cfg, load_fn=load_fn)
            ok_y = _triton_grid_walkable(grid_ref, px, ny, b_idx=b_idx, mask=hit_gw, cfg=cfg, load_fn=load_fn)
            hit_gx, hit_gy = hit_gw & ((~ok_x) | (ok_x & ok_y)), hit_gw & ((~ok_y) | (ok_x & ok_y))
            nx, ny = jnp.where(hit_gx, px, nx), jnp.where(hit_gy, py, ny)
            svx = jnp.where(hit_gw & stick_mask, zero, jnp.where(hit_gx, (zero - svx) * restit, svx))
            svy = jnp.where(hit_gw & stick_mask, zero, jnp.where(hit_gy, (zero - svy) * restit, svy))
            svz = jnp.where(hit_gw & stick_mask, zero, svz)
            env_hit = env_hit | hit_gw
        loc_flr = _triton_sample_floor_z(
            grid_ref, nx, ny, cur_z=pz, b_idx=b_idx, mask=env_active, fallback_z=floor_z, cfg=cfg, load_fn=load_fn
        )
        below = env_active & (nz < loc_flr)
        z_clp = jnp.maximum(jnp.where(stick_mask, loc_flr, loc_flr + (loc_flr - nz) * restit), loc_flr)
        pox, poy, poz = nx, ny, jnp.where(below, z_clp, nz)
        vzb = jnp.abs(svz) * restit
        vox = jnp.where(below, jnp.where(stick_mask, zero, svx * friction), svx)
        voy = jnp.where(below, jnp.where(stick_mask, zero, svy * friction), svy)
        voz = jnp.where(below, jnp.where(stick_mask | (vzb < jnp.float32(_SETTLE_SPEED)), zero, vzb), svz)
        env_hit = env_hit | below

    if cfg.has_wall_bounds:
        x_min, x_max, y_min, y_max = wall_bounds_ref[0], wall_bounds_ref[1], wall_bounds_ref[2], wall_bounds_ref[3]
        hx_lo, hx_hi = env_active & (pox < x_min), env_active & (pox > x_max)
        hy_lo, hy_hi = env_active & (poy < y_min), env_active & (poy > y_max)
        hx, hy = hx_lo | hx_hi, hy_lo | hy_hi
        bhit = hx | hy
        pox = jnp.where(hx_lo, x_min, jnp.where(hx_hi, x_max, pox))
        poy = jnp.where(hy_lo, y_min, jnp.where(hy_hi, y_max, poy))
        vox = jnp.where(bhit & stick_mask, zero, jnp.where(hx, (zero - vox) * restit, vox))
        voy = jnp.where(bhit & stick_mask, zero, jnp.where(hy, (zero - voy) * restit, voy))
        voz = jnp.where(bhit & stick_mask, zero, voz)
        env_hit = env_hit | bhit
    return pox, poy, poz, vox, voy, voz, env_hit


def _triton_ballistics_glass_check(
    brk_refs: tuple[Any, Any, Any],
    *,
    p0: tuple[jax.Array, jax.Array, jax.Array],
    p1: tuple[jax.Array, jax.Array, jax.Array],
    vel: tuple[jax.Array, jax.Array, jax.Array],
    b_idx: jax.Array,
    slot_idx: jax.Array,
    still: jax.Array,
    is_rocket: jax.Array,
    is_molotov: jax.Array,
    cfg: _BallisticsCfg,
    load_fn: Any,
    store_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Check segment ``p0 -> p1`` against intact breakable windows and update per-slot broken flags."""
    brk_b_r, brk_win_r, o_wbrk_r = brk_refs
    px, py, pz = p0
    nx, ny, nz = p1
    svx, svy, svz = vel
    zero, one, eps = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(1e-6)
    pos_inf, neg_inf = jnp.float32(math.inf), jnp.float32(-math.inf)
    u8_0, i32_0 = jnp.uint8(0), jnp.int32(0)
    sx, sy, sz = nx - px, ny - py, nz - pz
    px_par, py_par, pz_par = jnp.abs(sx) <= eps, jnp.abs(sy) <= eps, jnp.abs(sz) <= eps
    sx_s, sy_s, sz_s = jnp.where(px_par, one, sx), jnp.where(py_par, one, sy), jnp.where(pz_par, one, sz)

    def win_body(j: jax.Array, st: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        any_h, best_t = st
        avail = still & (load_fn(brk_win_r.at[b_idx, j], mask=still, other=u8_0) != u8_0)
        avail = avail & (load_fn(o_wbrk_r.at[slot_idx, j], mask=avail, other=u8_0) == u8_0)
        row = (
            b_idx * jnp.int32(cfg.k_brk) + j
            if cfg.breakables_batched
            else jnp.full((PALLAS_BLOCK_SIZE,), j, dtype=jnp.int32)
        )
        bx0 = load_fn(brk_b_r.at[row, 0], mask=avail, other=zero)
        by0 = load_fn(brk_b_r.at[row, 1], mask=avail, other=zero)
        bz0 = load_fn(brk_b_r.at[row, 2], mask=avail, other=zero)
        bx1 = load_fn(brk_b_r.at[row, 3], mask=avail, other=zero)
        by1 = load_fn(brk_b_r.at[row, 4], mask=avail, other=zero)
        bz1 = load_fn(brk_b_r.at[row, 5], mask=avail, other=zero)
        tx0, tx1 = (bx0 - px) / sx_s, (bx1 - px) / sx_s
        ty0, ty1 = (by0 - py) / sy_s, (by1 - py) / sy_s
        tz0, tz1 = (bz0 - pz) / sz_s, (bz1 - pz) / sz_s
        in_x, in_y, in_z = (px >= bx0) & (px <= bx1), (py >= by0) & (py <= by1), (pz >= bz0) & (pz <= bz1)
        t_ent = jnp.maximum(
            zero,
            jnp.maximum(
                jnp.maximum(
                    jnp.where(px_par, jnp.where(in_x, zero, pos_inf), jnp.minimum(tx0, tx1)),
                    jnp.where(py_par, jnp.where(in_y, zero, pos_inf), jnp.minimum(ty0, ty1)),
                ),
                jnp.where(pz_par, jnp.where(in_z, zero, pos_inf), jnp.minimum(tz0, tz1)),
            ),
        )
        t_ext = jnp.minimum(
            one,
            jnp.minimum(
                jnp.minimum(
                    jnp.where(px_par, jnp.where(in_x, one, neg_inf), jnp.maximum(tx0, tx1)),
                    jnp.where(py_par, jnp.where(in_y, one, neg_inf), jnp.maximum(ty0, ty1)),
                ),
                jnp.where(pz_par, jnp.where(in_z, one, neg_inf), jnp.maximum(tz0, tz1)),
            ),
        )
        hit_j = avail & (t_ent <= t_ext)
        jax.lax.cond(
            _any_lane_triton(hit_j),
            lambda: store_fn(o_wbrk_r.at[slot_idx, j], jnp.ones((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8), mask=hit_j),
            lambda: None,
        )
        return any_h | hit_j, jnp.where(hit_j & (t_ent < best_t), t_ent, best_t)

    hit_win, min_t = jax.lax.fori_loop(
        i32_0,
        jnp.int32(cfg.k_brk),
        win_body,
        (jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_), jnp.full((PALLAS_BLOCK_SIZE,), pos_inf, dtype=jnp.float32)),
    )
    t_win = jnp.where(hit_win, jnp.clip(min_t, zero, one), one)
    mol_hit = hit_win & is_molotov
    slow_g = hit_win & (~is_rocket) & (~is_molotov)
    g_scale = jnp.float32(_GRENADE_GLASS_SPEED_SCALE)
    frac_slow = t_win + (one - t_win) * g_scale
    ox = jnp.where(mol_hit, px + sx * t_win, jnp.where(slow_g, px + sx * frac_slow, nx))
    oy = jnp.where(mol_hit, py + sy * t_win, jnp.where(slow_g, py + sy * frac_slow, ny))
    oz = jnp.where(mol_hit, pz + sz * t_win, jnp.where(slow_g, pz + sz * frac_slow, nz))
    ovx = jnp.where(mol_hit, zero, jnp.where(slow_g, svx * g_scale, svx))
    ovy = jnp.where(mol_hit, zero, jnp.where(slow_g, svy * g_scale, svy))
    ovz = jnp.where(mol_hit, zero, jnp.where(slow_g, svz * g_scale, svz))
    return ox, oy, oz, ovx, ovy, ovz, mol_hit


def _triton_ballistics_body_rebound(
    pos: tuple[jax.Array, jax.Array, jax.Array],
    vel: tuple[jax.Array, jax.Array, jax.Array],
    norm: tuple[jax.Array, jax.Array, jax.Array],
    *,
    ag_tm_r: Any,
    base_a: jax.Array,
    hit_ag: jax.Array,
    body_hit: jax.Array,
    stop_imp: jax.Array,
    valid_ow: jax.Array,
    ow_team: jax.Array,
    num_agents: int,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Stop impact projectiles on body hits and rebound timed grenades by team."""
    nx, ny, nz = pos
    svx, svy, svz = vel
    bnx, bny, bnz = norm
    zero = jnp.float32(0.0)
    rebound_b = body_hit & (~stop_imp)
    safe_hit_a = jnp.clip(hit_ag, jnp.int32(0), jnp.int32(num_agents - 1))
    hit_tm = load_fn(ag_tm_r.at[base_a + safe_hit_a], mask=rebound_b, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    is_tm_hit = valid_ow & (ow_team == hit_tm) & (hit_tm != jnp.int32(TEAM_NONE))
    reb_s = jnp.where(
        is_tm_hit,
        jnp.float32(_GRENADE_TEAMMATE_REBOUND_SPEED_SCALE),
        jnp.float32(_GRENADE_ENEMY_REBOUND_SPEED_SCALE),
    )
    v_dot_bn = svx * bnx + svy * bny + svz * bnz
    rvx = (svx - jnp.float32(2.0) * v_dot_bn * bnx) * reb_s
    rvy = (svy - jnp.float32(2.0) * v_dot_bn * bny) * reb_s
    rvz = (svz - jnp.float32(2.0) * v_dot_bn * bnz) * reb_s
    off_b = jnp.float32(_BVH_SURFACE_OFFSET)
    stop_b = body_hit & stop_imp
    return (
        jnp.where(rebound_b, nx + bnx * off_b, nx),
        jnp.where(rebound_b, ny + bny * off_b, ny),
        jnp.where(rebound_b, nz + bnz * off_b, nz),
        jnp.where(stop_b, zero, jnp.where(rebound_b, rvx, svx)),
        jnp.where(stop_b, zero, jnp.where(rebound_b, rvy, svy)),
        jnp.where(stop_b, zero, jnp.where(rebound_b, rvz, svz)),
    )


def _triton_ballistics_substep(
    substep_i: int,
    state: tuple[jax.Array, ...],
    *,
    ag_refs: tuple[Any, Any, Any, Any],
    brk_refs: tuple[Any, Any, Any],
    bvh_refs: tuple[Any, ...],
    grid_ref: Any,
    wall_bounds_ref: Any,
    slot_meta: tuple[jax.Array, ...],
    phys_all: tuple[jax.Array, ...],
    cfg: _BallisticsCfg,
    load_fn: Any,
    store_fn: Any,
) -> tuple[jax.Array, ...]:
    """Execute one ballistic substep (velocity integration, glass, body AABB/rebound, environment bounce)."""
    px, py, pz, vx, vy, vz, dist_tr, any_imp, any_body, imp_ticks, imp_dist, body_ag, body_spd = state
    (
        active,
        is_rocket,
        is_gl,
        is_molotov,
        body_coll,
        stick_mask,
        stop_imp,
        b_idx,
        slot_idx,
        base_a,
        owner,
        valid_ow,
        ow_team,
        js,
        pt_f,
        rkt_max,
    ) = slot_meta
    ag_pos_r, ag_st_r, ag_tm_r, ag_lv_r = ag_refs
    gravity, restit, friction, floor_z = phys_all
    zero, one, eps = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(1e-6)
    sub_dt = jnp.float32(cfg.dt / float(cfg.substeps))

    still = active & (~(any_imp & stop_imp))
    r_spd = jnp.sqrt(vx * vx + vy * vy + vz * vz)
    r_scale = jnp.where(
        r_spd > eps,
        jnp.minimum(r_spd + jnp.float32(_DEFAULT_ROCKET_ACCEL) * sub_dt, rkt_max) / jnp.maximum(r_spd, eps),
        one,
    )
    grav_s = jnp.where(is_gl, jnp.float32(_DEFAULT_GL_GRAVITY), gravity)
    svx = jnp.where(still & is_rocket, vx * r_scale, vx)
    svy = jnp.where(still & is_rocket, vy * r_scale, vy)
    svz = jnp.where(still & is_rocket, vz * r_scale, jnp.where(still & (~is_rocket), vz - grav_s * sub_dt, vz))
    gl_spd = jnp.sqrt(svx * svx + svy * svy + svz * svz)
    gl_scale = jnp.where(
        gl_spd > eps,
        jnp.maximum(gl_spd - jnp.float32(_DEFAULT_GL_DRAG) * sub_dt, zero) / jnp.maximum(gl_spd, eps),
        zero,
    )
    apply_gl = still & is_gl
    svx, svy, svz = (
        jnp.where(apply_gl, svx * gl_scale, svx),
        jnp.where(apply_gl, svy * gl_scale, svy),
        jnp.where(apply_gl, svz * gl_scale, svz),
    )

    nx = jnp.where(still, px + svx * sub_dt, px)
    ny = jnp.where(still, py + svy * sub_dt, py)
    nz = jnp.where(still, pz + svz * sub_dt, pz)

    if cfg.has_breakables:
        nx, ny, nz, svx, svy, svz, mol_glass_hit = _triton_ballistics_glass_check(
            brk_refs,
            p0=(px, py, pz),
            p1=(nx, ny, nz),
            vel=(svx, svy, svz),
            b_idx=b_idx,
            slot_idx=slot_idx,
            still=still,
            is_rocket=is_rocket,
            is_molotov=is_molotov,
            cfg=cfg,
            load_fn=load_fn,
            store_fn=store_fn,
        )
    else:
        mol_glass_hit = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    need_body = still & (~mol_glass_hit) & body_coll
    nx, ny, nz, body_hit, hit_ag, hit_spd, bnx, bny, bnz = jax.lax.cond(
        _any_lane_triton(need_body),
        lambda: _triton_ballistics_body_check(
            (ag_pos_r, ag_st_r, ag_lv_r),
            p0=(px, py, pz),
            p1=(nx, ny, nz),
            vel=(svx, svy, svz),
            base_a=base_a,
            owner=owner,
            js=js,
            need_body=need_body,
            num_agents=cfg.num_agents,
            load_fn=load_fn,
        ),
        lambda: (
            nx,
            ny,
            nz,
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
        ),
    )
    nx, ny, nz, svx, svy, svz = _triton_ballistics_body_rebound(
        (nx, ny, nz),
        (svx, svy, svz),
        (bnx, bny, bnz),
        ag_tm_r=ag_tm_r,
        base_a=base_a,
        hit_ag=hit_ag,
        body_hit=body_hit,
        stop_imp=stop_imp,
        valid_ow=valid_ow,
        ow_team=ow_team,
        num_agents=cfg.num_agents,
        load_fn=load_fn,
    )

    pox, poy, poz, vox, voy, voz, env_hit = _triton_ballistics_env_collide(
        bvh_refs,
        grid_ref,
        wall_bounds_ref,
        p0=(px, py, pz),
        p1=(nx, ny, nz),
        vel=(svx, svy, svz),
        b_idx=b_idx,
        env_active=still & (~mol_glass_hit) & (~body_hit),
        stick_mask=stick_mask,
        stop_on_impact=stop_imp,
        phys=(restit, friction, floor_z),
        cfg=cfg,
        load_fn=load_fn,
    )
    dist_tr = dist_tr + jnp.where(
        still, jnp.sqrt((pox - px) * (pox - px) + (poy - py) * (poy - py) + (poz - pz) * (poz - pz)), zero
    )
    new_imp = still & (mol_glass_hit | body_hit | env_hit)
    first_imp = (~any_imp) & new_imp
    imp_ticks = jnp.where(first_imp, pt_f + jnp.float32((substep_i + 1) / float(cfg.substeps)), imp_ticks)
    imp_dist = jnp.where(first_imp, dist_tr, imp_dist)
    first_body = (~any_body) & body_hit
    return (
        pox,
        poy,
        poz,
        jnp.where(still, vox, vx),
        jnp.where(still, voy, vy),
        jnp.where(still, voz, vz),
        dist_tr,
        any_imp | new_imp,
        any_body | body_hit,
        imp_ticks,
        imp_dist,
        jnp.where(first_body, hit_ag, body_ag),
        jnp.where(first_body, hit_spd, body_spd),
    )


def _triton_ballistics_active_block(
    in_refs: tuple[Any, ...],
    env_refs: tuple[Any, ...],
    out_refs: tuple[Any, ...],
    *,
    slot_idx: jax.Array,
    safe_s: jax.Array,
    in_b: jax.Array,
    active: jax.Array,
    cfg: _BallisticsCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Run all ballistics substeps for an active block and store final slot outputs."""
    (
        ord_pos_r,
        ord_vel_r,
        ord_kd_r,
        ord_ow_r,
        ord_imp_r,
        js_r,
        pt_r,
        stick_r,
        ag_pos_r,
        ag_st_r,
        ag_tm_r,
        ag_lv_r,
    ) = in_refs
    *bvh_refs, grid_r, wall_r, brk_b_r, brk_win_r, et_s_r = env_refs
    o_pos_r, o_vel_r, o_imp_r, o_itk_r, o_idst_r, o_body_r, o_bag_r, o_bspd_r, o_wbrk_r = out_refs
    zero, one, u8_0, i32_0 = jnp.float32(0.0), jnp.float32(1.0), jnp.uint8(0), jnp.int32(0)

    if cfg.has_breakables:
        z_u8 = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8)
        jax.lax.fori_loop(
            i32_0, jnp.int32(cfg.k_brk), lambda j, _: (store_fn(o_wbrk_r.at[slot_idx, j], z_u8), i32_0)[1], i32_0
        )

    b_idx = safe_s // jnp.int32(cfg.k_ord)
    base_a = b_idx * jnp.int32(cfg.num_agents)
    px, py, pz = (load_fn(ord_pos_r.at[safe_s, c], mask=in_b, other=zero) for c in range(3))
    vx, vy, vz = (load_fn(ord_vel_r.at[safe_s, c], mask=in_b, other=zero) for c in range(3))
    kd = load_fn(ord_kd_r.at[safe_s], mask=in_b, other=jnp.int8(0)).astype(jnp.int32)
    owner = load_fn(ord_ow_r.at[safe_s], mask=in_b, other=jnp.int16(-1)).astype(jnp.int32)
    ord_imp = load_fn(ord_imp_r.at[safe_s], mask=in_b, other=u8_0) != u8_0
    js = load_fn(js_r.at[safe_s], mask=in_b, other=u8_0) != u8_0
    pt_i32 = load_fn(pt_r.at[safe_s], mask=in_b, other=jnp.int16(0)).astype(jnp.int32)
    pt_f = pt_i32.astype(jnp.float32)
    stick_mask = load_fn(stick_r.at[safe_s], mask=in_b, other=u8_0) != u8_0

    is_rkt = kd == jnp.int32(_ORD_ROCKET)
    is_gl = (kd == jnp.int32(_ORD_GL_40MM)) | (kd == jnp.int32(_ORD_GL_40MM_SMOKE))
    is_mol = (
        (kd == jnp.int32(_ORD_INCENDIARY)) & ord_imp
        if cfg.et_incendiary_impact
        else jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    )
    is_hand = (
        (kd == jnp.int32(_ORD_FRAG))
        | (kd == jnp.int32(_ORD_SMOKE))
        | (kd == jnp.int32(_ORD_FLASH))
        | (kd == jnp.int32(_ORD_INCENDIARY))
        | (kd == jnp.int32(_ORD_C4))
    )
    valid_ow = (owner >= i32_0) & (owner < jnp.int32(cfg.num_agents))
    safe_ow = jnp.clip(owner, i32_0, jnp.int32(cfg.num_agents - 1))
    ow_team = load_fn(ag_tm_r.at[base_a + safe_ow], mask=active & valid_ow, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    rkt_max = jnp.where(
        is_rkt & valid_ow & (ow_team != et_s_r[_ET_ATT_TEAM].astype(jnp.int32)),
        jnp.float32(_DEFAULT_RPG_MAX_SPEED),
        jnp.float32(_DEFAULT_ROCKET_MAX_SPEED),
    )
    prior_t, start_spd = pt_f * jnp.float32(cfg.dt), jnp.sqrt(vx * vx + vy * vy + vz * vz)
    dist_tr = jnp.where(
        pt_i32 > i32_0,
        jnp.where(is_gl, start_spd + jnp.float32(0.5 * _DEFAULT_GL_DRAG) * prior_t, start_spd) * prior_t,
        zero,
    )
    st: tuple[jax.Array, ...] = (
        px,
        py,
        pz,
        vx,
        vy,
        vz,
        dist_tr,
        jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        pt_f + one,
        jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
        jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
        jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
    )
    slot_meta = (
        active,
        is_rkt,
        is_gl,
        is_mol,
        is_rkt | is_gl | is_hand,
        stick_mask,
        stick_mask | is_gl,
        b_idx,
        slot_idx,
        base_a,
        owner,
        valid_ow,
        ow_team,
        js,
        pt_f,
        rkt_max,
    )
    phys_all = (et_s_r[_ET_GRAVITY], et_s_r[_ET_RESTITUTION], et_s_r[_ET_FRICTION], et_s_r[_ET_FLOOR_Z])
    for substep_i in range(cfg.substeps):
        st = _triton_ballistics_substep(
            substep_i,
            st,
            ag_refs=(ag_pos_r, ag_st_r, ag_tm_r, ag_lv_r),
            brk_refs=(brk_b_r, brk_win_r, o_wbrk_r),
            bvh_refs=tuple(bvh_refs),
            grid_ref=grid_r,
            wall_bounds_ref=wall_r,
            slot_meta=slot_meta,
            phys_all=phys_all,
            cfg=cfg,
            load_fn=load_fn,
            store_fn=store_fn,
        )
    f_px, f_py, f_pz, f_vx, f_vy, f_vz, f_dtr, f_imp, f_body, f_itk, f_idst, f_bag, f_bspd = st
    store_fn(o_pos_r.at[slot_idx, 0], f_px)
    store_fn(o_pos_r.at[slot_idx, 1], f_py)
    store_fn(o_pos_r.at[slot_idx, 2], f_pz)
    store_fn(o_vel_r.at[slot_idx, 0], f_vx)
    store_fn(o_vel_r.at[slot_idx, 1], f_vy)
    store_fn(o_vel_r.at[slot_idx, 2], f_vz)
    store_fn(o_imp_r.at[slot_idx], f_imp.astype(jnp.uint8))
    store_fn(o_itk_r.at[slot_idx], f_itk)
    store_fn(o_idst_r.at[slot_idx], jnp.where(f_imp, f_idst, f_dtr))
    store_fn(o_body_r.at[slot_idx], f_body.astype(jnp.uint8))
    store_fn(o_bag_r.at[slot_idx], f_bag)
    store_fn(o_bspd_r.at[slot_idx], f_bspd)


def _make_ballistics_kernel(cfg: _BallisticsCfg, *, load_fn: Any, store_fn: Any) -> Any:
    """Build per-slot Pallas-Triton kernel fusing all ballistics substeps with block early-out."""
    total_slots = cfg.batch_size * cfg.k_ord

    def kernel(  # noqa: PLR0917
        ord_active_ref: Any,
        ord_pos_ref: Any,
        ord_vel_ref: Any,
        ord_kind_ref: Any,
        ord_owner_ref: Any,
        ord_imp_ref: Any,
        just_spawned_ref: Any,
        prior_ticks_ref: Any,
        stick_ref: Any,
        ag_pos_ref: Any,
        ag_stance_ref: Any,
        ag_team_ref: Any,
        ag_live_ref: Any,
        bmin_ref: Any,
        bmax_ref: Any,
        miss_next_ref: Any,
        leaf_idx_ref: Any,
        leaf_v0_ref: Any,
        leaf_e1_ref: Any,
        leaf_e2_ref: Any,
        bvh_origin_ref: Any,
        grid_ref: Any,
        wall_bounds_ref: Any,
        brk_bounds_ref: Any,
        brk_win_ref: Any,
        et_scalars_ref: Any,
        out_pos_ref: Any,
        out_vel_ref: Any,
        out_any_imp_ref: Any,
        out_imp_ticks_ref: Any,
        out_imp_dist_ref: Any,
        out_any_body_ref: Any,
        out_body_ag_ref: Any,
        out_body_spd_ref: Any,
        out_win_brk_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        slot_idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_b = slot_idx < jnp.int32(total_slots)
        safe_s = jnp.minimum(slot_idx, jnp.int32(total_slots - 1))
        zero, one, u8_0 = jnp.float32(0.0), jnp.float32(1.0), jnp.uint8(0)
        active = in_b & (load_fn(ord_active_ref.at[safe_s], mask=in_b, other=u8_0) != u8_0)

        def _idle_block() -> None:
            for c in range(3):
                store_fn(out_pos_ref.at[slot_idx, c], load_fn(ord_pos_ref.at[safe_s, c], mask=in_b, other=zero))
                store_fn(out_vel_ref.at[slot_idx, c], load_fn(ord_vel_ref.at[safe_s, c], mask=in_b, other=zero))
            pt = load_fn(prior_ticks_ref.at[safe_s], mask=in_b, other=jnp.int16(0)).astype(jnp.float32)
            store_fn(out_any_imp_ref.at[slot_idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8))
            store_fn(out_imp_ticks_ref.at[slot_idx], pt + one)
            store_fn(out_imp_dist_ref.at[slot_idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32))
            store_fn(out_any_body_ref.at[slot_idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8))
            store_fn(out_body_ag_ref.at[slot_idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32))
            store_fn(out_body_spd_ref.at[slot_idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32))
            if cfg.has_breakables:
                z_u8 = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8)
                jax.lax.fori_loop(
                    jnp.int32(0),
                    jnp.int32(cfg.k_brk),
                    lambda j, _: (store_fn(out_win_brk_ref.at[slot_idx, j], z_u8), jnp.int32(0))[1],
                    jnp.int32(0),
                )

        def _active_block() -> None:
            _triton_ballistics_active_block(
                (
                    ord_pos_ref,
                    ord_vel_ref,
                    ord_kind_ref,
                    ord_owner_ref,
                    ord_imp_ref,
                    just_spawned_ref,
                    prior_ticks_ref,
                    stick_ref,
                    ag_pos_ref,
                    ag_stance_ref,
                    ag_team_ref,
                    ag_live_ref,
                ),
                (
                    bmin_ref,
                    bmax_ref,
                    miss_next_ref,
                    leaf_idx_ref,
                    leaf_v0_ref,
                    leaf_e1_ref,
                    leaf_e2_ref,
                    bvh_origin_ref,
                    grid_ref,
                    wall_bounds_ref,
                    brk_bounds_ref,
                    brk_win_ref,
                    et_scalars_ref,
                ),
                (
                    out_pos_ref,
                    out_vel_ref,
                    out_any_imp_ref,
                    out_imp_ticks_ref,
                    out_imp_dist_ref,
                    out_any_body_ref,
                    out_body_ag_ref,
                    out_body_spd_ref,
                    out_win_brk_ref,
                ),
                slot_idx=slot_idx,
                safe_s=safe_s,
                in_b=in_b,
                active=active,
                cfg=cfg,
                load_fn=load_fn,
                store_fn=store_fn,
            )

        jax.lax.cond(_any_lane_triton(active), _active_block, _idle_block)

    return kernel


# ---------------------------------------------------------------------------
# Kernel 3 helpers & builder: Detonation masks, cache, clouds, breakables
# ---------------------------------------------------------------------------


def _triton_wdet_idle_block(
    in_refs: tuple[Any, ...],
    out_refs: tuple[Any, ...],
    *,
    b_idx: jax.Array,
    safe_b: jax.Array,
    in_b: jax.Array,
    cfg: _WorldDetCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Fast idle path for Kernel 3 when a block has zero active ordnance/smoke/fire."""
    ord_ft_r, smk_pos_r, fir_pos_r = in_refs
    (
        o_oa_r,
        o_of_r,
        o_oi_r,
        o_det_r,
        o_un_r,
        o_sa_r,
        o_sp_r,
        o_st_r,
        o_fa_r,
        o_fp_r,
        o_ft_r,
        o_cd_r,
        o_bd_r,
        o_ld_r,
        o_lu_r,
        o_lf_r,
    ) = out_refs
    zero, i16_0, i32_0 = jnp.float32(0.0), jnp.int16(0), jnp.int32(0)
    z_u8 = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8)
    z_i16 = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int16)
    z_f32 = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)

    def idle_ord(k: jax.Array, _: jax.Array) -> jax.Array:
        store_fn(o_oa_r.at[b_idx, k], z_u8)
        store_fn(o_of_r.at[b_idx, k], load_fn(ord_ft_r.at[safe_b, k], mask=in_b, other=i16_0))
        store_fn(o_oi_r.at[b_idx, k], z_u8)
        store_fn(o_det_r.at[b_idx, k], z_u8)
        store_fn(o_un_r.at[b_idx, k], z_u8)
        return i32_0

    jax.lax.fori_loop(i32_0, jnp.int32(cfg.k_ord), idle_ord, i32_0)

    def idle_cloud(c: jax.Array, _: jax.Array, *, k_cap: int, in_p: Any, o_a: Any, o_p: Any, o_t: Any) -> jax.Array:
        idx_in, idx_out = safe_b * jnp.int32(k_cap) + c, b_idx * jnp.int32(k_cap) + c
        store_fn(o_a.at[b_idx, c], z_u8)
        for ax in range(3):
            store_fn(o_p.at[idx_out, ax], load_fn(in_p.at[idx_in, ax], mask=in_b, other=zero))
        store_fn(o_t.at[b_idx, c], z_i16)
        return i32_0

    jax.lax.fori_loop(
        i32_0,
        jnp.int32(cfg.k_smk),
        lambda c, s: idle_cloud(c, s, k_cap=cfg.k_smk, in_p=smk_pos_r, o_a=o_sa_r, o_p=o_sp_r, o_t=o_st_r),
        i32_0,
    )
    jax.lax.fori_loop(
        i32_0,
        jnp.int32(cfg.k_fir),
        lambda c, s: idle_cloud(c, s, k_cap=cfg.k_fir, in_p=fir_pos_r, o_a=o_fa_r, o_p=o_fp_r, o_t=o_ft_r),
        i32_0,
    )
    store_fn(o_cd_r.at[b_idx], z_f32)
    if cfg.has_breakables:
        jax.lax.fori_loop(
            i32_0, jnp.int32(cfg.k_brk), lambda j, _: (store_fn(o_bd_r.at[b_idx, j], z_f32), i32_0)[1], i32_0
        )
    store_fn(o_ld_r.at[b_idx], z_u8)
    store_fn(o_lu_r.at[b_idx], z_u8)
    store_fn(o_lf_r.at[b_idx], z_u8)


def _triton_wdet_update_clouds(
    cloud_refs: tuple[Any, Any, Any, Any, Any, Any],
    ord_refs: tuple[Any, Any, Any],
    *,
    b_idx: jax.Array,
    safe_b: jax.Array,
    in_b: jax.Array,
    k_cloud: int,
    k_ord: int,
    new_ttl: jax.Array,
    any_det_match: jax.Array,
    kind1: int,
    kind2: int,
    load_fn: Any,
    store_fn: Any,
) -> jax.Array:
    """Decay existing clouds and spawn new clouds from detonating matching ordnance slots."""
    c_act_r, c_pos_r, c_ttl_r, o_act_r, o_pos_r, o_ttl_r = cloud_refs
    o_det_r, ord_kd_r, ord_pos_r = ord_refs
    zero, u8_0, i16_0, i32_0 = jnp.float32(0.0), jnp.uint8(0), jnp.int16(0), jnp.int32(0)

    def decay_body(c: jax.Array, acc: jax.Array) -> jax.Array:
        ci, co = safe_b * jnp.int32(k_cloud) + c, b_idx * jnp.int32(k_cloud) + c
        ca = (load_fn(c_act_r.at[safe_b, c], mask=in_b, other=u8_0) != u8_0) & in_b
        ct = load_fn(c_ttl_r.at[safe_b, c], mask=in_b, other=i16_0).astype(jnp.int32)
        nt = jnp.where(ca, jnp.maximum(ct - jnp.int32(1), i32_0), i32_0)
        still = ca & (nt > i32_0)
        store_fn(o_act_r.at[b_idx, c], still.astype(jnp.uint8))
        for ax in range(3):
            store_fn(o_pos_r.at[co, ax], load_fn(c_pos_r.at[ci, ax], mask=in_b, other=zero))
        store_fn(o_ttl_r.at[b_idx, c], nt.astype(jnp.int16))
        return acc | still

    any_after = jax.lax.fori_loop(
        i32_0, jnp.int32(k_cloud), decay_body, jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    )

    def _spawn() -> jax.Array:
        def sp_ord(k: jax.Array, st: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            next_c, any_c = st
            det = (load_fn(o_det_r.at[b_idx, k], mask=in_b, other=u8_0) != u8_0) & in_b
            kd = load_fn(ord_kd_r.at[safe_b, k], mask=det, other=jnp.int8(0)).astype(jnp.int32)
            want = det & ((kd == jnp.int32(kind1)) | (kd == jnp.int32(kind2)))

            def find_c(c: jax.Array, fst: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
                fc, hf = fst
                cand = want & (~hf) & (c >= next_c)
                free = cand & (load_fn(o_act_r.at[b_idx, c], mask=cand, other=jnp.uint8(1)) == u8_0)
                return jnp.where(free, c, fc), hf | free

            slot_c, got = jax.lax.fori_loop(
                i32_0,
                jnp.int32(k_cloud),
                find_c,
                (
                    jnp.full((PALLAS_BLOCK_SIZE,), jnp.int32(-1), dtype=jnp.int32),
                    jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
                ),
            )
            safe_c = jnp.maximum(slot_c, i32_0)
            ok_i, oc_i = safe_b * jnp.int32(k_ord) + k, b_idx * jnp.int32(k_cloud) + safe_c
            store_fn(o_act_r.at[b_idx, safe_c], jnp.ones((PALLAS_BLOCK_SIZE,), dtype=jnp.uint8), mask=got)
            for ax in range(3):
                store_fn(o_pos_r.at[oc_i, ax], load_fn(ord_pos_r.at[ok_i, ax], mask=got, other=zero), mask=got)
            store_fn(o_ttl_r.at[b_idx, safe_c], jnp.full((PALLAS_BLOCK_SIZE,), new_ttl, dtype=jnp.int16), mask=got)
            return jnp.where(got, slot_c + jnp.int32(1), next_c), any_c | got

        _, out_any = jax.lax.fori_loop(
            i32_0, jnp.int32(k_ord), sp_ord, (jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32), any_after)
        )
        return out_any

    return jax.lax.cond(_any_lane_triton(any_det_match), _spawn, lambda: any_after)


def _triton_wdet_breakables(
    brk_refs: tuple[Any, Any, Any, Any, Any, Any, Any, Any],
    *,
    b_idx: jax.Array,
    safe_b: jax.Array,
    lane_any_det: jax.Array,
    cfg: _WorldDetCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Compute breakable blast damage for all intact breakables when any lane detonated."""
    brk_b_r, brk_int_r, o_det_r, ord_kd_r, ord_pos_r, et_rad_r, et_dmg_r, o_bd_r = brk_refs
    zero, one, u8_0, i32_0 = jnp.float32(0.0), jnp.float32(1.0), jnp.uint8(0), jnp.int32(0)
    rad_max, dmg_max = jnp.int32(max(cfg.rad_len - 1, 0)), jnp.int32(max(cfg.dmg_len - 1, 0))

    def _run() -> None:
        def brk_body(j: jax.Array, _: jax.Array) -> jax.Array:
            intact = lane_any_det & (load_fn(brk_int_r.at[safe_b, j], mask=lane_any_det, other=u8_0) != u8_0)
            row = (
                safe_b * jnp.int32(cfg.k_brk) + j
                if cfg.breakables_batched
                else jnp.full((PALLAS_BLOCK_SIZE,), j, dtype=jnp.int32)
            )
            bx0 = load_fn(brk_b_r.at[row, 0], mask=intact, other=zero)
            by0 = load_fn(brk_b_r.at[row, 1], mask=intact, other=zero)
            bz0 = load_fn(brk_b_r.at[row, 2], mask=intact, other=zero)
            bx1 = load_fn(brk_b_r.at[row, 3], mask=intact, other=zero)
            by1 = load_fn(brk_b_r.at[row, 4], mask=intact, other=zero)
            bz1 = load_fn(brk_b_r.at[row, 5], mask=intact, other=zero)

            def ord_body(k: jax.Array, acc: jax.Array) -> jax.Array:
                det_k = intact & (load_fn(o_det_r.at[b_idx, k], mask=intact, other=u8_0) != u8_0)
                kd = load_fn(ord_kd_r.at[safe_b, k], mask=det_k, other=jnp.int8(0)).astype(jnp.int32)
                use_k = det_k & (
                    (kd == jnp.int32(_ORD_FRAG))
                    | (kd == jnp.int32(_ORD_INCENDIARY))
                    | (kd == jnp.int32(_ORD_C4))
                    | (kd == jnp.int32(_ORD_ROCKET))
                    | (kd == jnp.int32(_ORD_GL_40MM))
                )
                ok_i = safe_b * jnp.int32(cfg.k_ord) + k
                ox = load_fn(ord_pos_r.at[ok_i, 0], mask=use_k, other=zero)
                oy = load_fn(ord_pos_r.at[ok_i, 1], mask=use_k, other=zero)
                oz = load_fn(ord_pos_r.at[ok_i, 2], mask=use_k, other=zero)
                dx = jnp.maximum(jnp.maximum(bx0 - ox, zero), ox - bx1)
                dy = jnp.maximum(jnp.maximum(by0 - oy, zero), oy - by1)
                dz = jnp.maximum(jnp.maximum(bz0 - oz, zero), oz - bz1)
                dist = jnp.sqrt(dx * dx + dy * dy + dz * dz)
                rad = load_fn(et_rad_r.at[jnp.clip(kd, i32_0, rad_max)], mask=use_k, other=zero)
                dmg = load_fn(et_dmg_r.at[jnp.clip(kd, i32_0, dmg_max)], mask=use_k, other=zero)
                fall = jnp.clip(one - dist / jnp.maximum(rad, jnp.float32(1e-6)), zero, one)
                return acc + jnp.where(use_k & (dist <= rad), dmg * fall, zero)

            store_fn(
                o_bd_r.at[b_idx, j],
                jax.lax.fori_loop(
                    i32_0, jnp.int32(cfg.k_ord), ord_body, jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
                ),
            )
            return i32_0

        jax.lax.fori_loop(i32_0, jnp.int32(cfg.k_brk), brk_body, i32_0)

    def _zero() -> None:
        z_f32 = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
        jax.lax.fori_loop(
            i32_0, jnp.int32(cfg.k_brk), lambda j, _: (store_fn(o_bd_r.at[b_idx, j], z_f32), i32_0)[1], i32_0
        )

    jax.lax.cond(_any_lane_triton(lane_any_det), _run, _zero)


def _triton_wdet_ord_loop(
    refs: tuple[Any, ...],
    *,
    b_idx: jax.Array,
    safe_b: jax.Array,
    in_b: jax.Array,
    cpos: tuple[jax.Array, jax.Array, jax.Array],
    et_scalars_ref: Any,
    cfg: _WorldDetCfg,
    load_fn: Any,
    store_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute detonation/deactivation masks and cache damage across all ``K_ord`` slots."""
    (
        ord_act_r,
        ord_pos_r,
        ord_kd_r,
        ord_ft_r,
        ord_ow_r,
        ord_im_r,
        fd_r,
        ai_r,
        itk_r,
        idst_r,
        c4_r,
        ag_tm_r,
        et_rad_r,
        et_dmg_r,
        o_oa_r,
        o_of_r,
        o_oi_r,
        o_det_r,
        o_un_r,
    ) = refs
    cpx, cpy, cpz = cpos
    zero, one, u8_0, i16_0, i32_0 = jnp.float32(0.0), jnp.float32(1.0), jnp.uint8(0), jnp.int16(0), jnp.int32(0)
    gl_arm, gl_smk_arm = et_scalars_ref[_ET_GL_ARMING_VAL], et_scalars_ref[_ET_GL_SMOKE_ARM_TICKS]
    att_team, cache_mult = et_scalars_ref[_ET_ATT_TEAM].astype(jnp.int32), et_scalars_ref[_ET_CACHE_MULT]
    rad_max, dmg_max = jnp.int32(max(cfg.rad_len - 1, 0)), jnp.int32(max(cfg.dmg_len - 1, 0))

    def body(k: jax.Array, carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        c_dmg, any_det, any_un, any_smk, any_fir = carry
        ok_i = safe_b * jnp.int32(cfg.k_ord) + k
        oa = (load_fn(ord_act_r.at[safe_b, k], mask=in_b, other=u8_0) != u8_0) & in_b
        kd = load_fn(ord_kd_r.at[safe_b, k], mask=in_b, other=jnp.int8(0)).astype(jnp.int32)
        ft = load_fn(ord_ft_r.at[safe_b, k], mask=in_b, other=i16_0).astype(jnp.int32)
        ow = load_fn(ord_ow_r.at[safe_b, k], mask=in_b, other=jnp.int16(-1)).astype(jnp.int32)
        im = load_fn(ord_im_r.at[safe_b, k], mask=in_b, other=u8_0) != u8_0
        fd = load_fn(fd_r.at[safe_b, k], mask=oa, other=u8_0) != u8_0
        ai = load_fn(ai_r.at[safe_b, k], mask=oa, other=u8_0) != u8_0
        itk, idst = (
            load_fn(itk_r.at[safe_b, k], mask=oa, other=zero),
            load_fn(idst_r.at[safe_b, k], mask=oa, other=zero),
        )

        is_c4, is_rkt = kd == jnp.int32(_ORD_C4), kd == jnp.int32(_ORD_ROCKET)
        is_mol = (
            (kd == jnp.int32(_ORD_INCENDIARY)) & im
            if cfg.et_incendiary_impact
            else jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
        )
        is_imp_frag = (kd == jnp.int32(_ORD_FRAG)) & im
        is_gl_he, is_gl_smk = kd == jnp.int32(_ORD_GL_40MM), kd == jnp.int32(_ORD_GL_40MM_SMOKE)
        he_arm = (
            (itk >= (gl_arm - jnp.float32(1e-4))) if cfg.use_gl_arming_ticks else (idst >= (gl_arm - jnp.float32(1e-3)))
        )
        smk_arm = itk >= (gl_smk_arm - jnp.float32(1e-4))
        valid_ow = (ow >= i32_0) & (ow < jnp.int32(cfg.num_agents))
        safe_ow = jnp.clip(ow, i32_0, jnp.int32(cfg.num_agents - 1))
        trig_c4 = load_fn(c4_r.at[safe_b, safe_ow], mask=oa & is_c4 & valid_ow, other=u8_0) != u8_0

        air_exp = ai | (ft <= i32_0)
        det = (
            (oa & (~(is_c4 | is_mol)) & (~is_rkt) & (~is_gl_he) & (~is_gl_smk) & (ft <= i32_0))
            | (oa & is_mol & ai)
            | (oa & is_imp_frag & ai)
            | (oa & is_rkt & air_exp)
            | (oa & is_gl_he & he_arm & air_exp)
            | (oa & is_gl_smk & smk_arm & air_exp)
            | (oa & is_c4 & valid_ow & trig_c4)
            | (oa & fd)
        )
        gl_dud = (oa & is_gl_he & (~he_arm) & air_exp) | (oa & is_gl_smk & (~smk_arm) & air_exp)
        deact, gl_un = det | gl_dud, gl_dud & ai

        store_fn(o_oa_r.at[b_idx, k], (oa & (~deact)).astype(jnp.uint8))
        store_fn(o_of_r.at[b_idx, k], jnp.where(deact, i32_0, ft).astype(jnp.int16))
        store_fn(o_oi_r.at[b_idx, k], (im & (~deact)).astype(jnp.uint8))
        store_fn(o_det_r.at[b_idx, k], det.astype(jnp.uint8))
        store_fn(o_un_r.at[b_idx, k], gl_un.astype(jnp.uint8))

        if cfg.has_cache_pos:
            chk = (
                det
                & ((kd == jnp.int32(_ORD_FRAG)) | (kd == jnp.int32(_ORD_INCENDIARY)) | is_c4 | is_rkt | is_gl_he)
                & valid_ow
            )
            fa = chk & (
                load_fn(ag_tm_r.at[safe_b, safe_ow], mask=chk, other=jnp.int8(TEAM_NONE)).astype(jnp.int32) == att_team
            )
            opx, opy, opz = (load_fn(ord_pos_r.at[ok_i, c], mask=fa, other=zero) for c in range(3))
            cd = jnp.sqrt((opx - cpx) * (opx - cpx) + (opy - cpy) * (opy - cpy) + (opz - cpz) * (opz - cpz))
            rad = load_fn(et_rad_r.at[jnp.clip(kd, i32_0, rad_max)], mask=fa, other=zero)
            dmg = load_fn(et_dmg_r.at[jnp.clip(kd, i32_0, dmg_max)], mask=fa, other=zero)
            c_dmg = c_dmg + jnp.where(
                fa & (cd <= rad),
                dmg * jnp.clip(one - cd / jnp.maximum(rad, jnp.float32(1e-6)), zero, one) * cache_mult,
                zero,
            )

        return (
            c_dmg,
            any_det | det,
            any_un | gl_un,
            any_smk | (det & ((kd == jnp.int32(_ORD_SMOKE)) | is_gl_smk)),
            any_fir | (det & (kd == jnp.int32(_ORD_INCENDIARY))),
        )

    b_z = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    return jax.lax.fori_loop(
        i32_0, jnp.int32(cfg.k_ord), body, (jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32), b_z, b_z, b_z, b_z)
    )


def _make_detonate_world_kernel(cfg: _WorldDetCfg, *, load_fn: Any, store_fn: Any) -> Any:
    """Build per-lane Pallas-Triton kernel for detonation masks, clouds, cache, and breakables."""

    def kernel(  # noqa: PLR0917
        lane_has_ord_ref: Any,
        ord_active_ref: Any,
        ord_pos_ref: Any,
        ord_kind_ref: Any,
        ord_fuse_ticked_ref: Any,
        ord_owner_ref: Any,
        ord_imp_det_ref: Any,
        force_det_ref: Any,
        any_imp_ref: Any,
        imp_ticks_ref: Any,
        imp_dist_ref: Any,
        ag_can_trig_c4_ref: Any,
        ag_team_ref: Any,
        smk_active_ref: Any,
        smk_pos_ref: Any,
        smk_ttl_ref: Any,
        fir_active_ref: Any,
        fir_pos_ref: Any,
        fir_ttl_ref: Any,
        cache_pos_ref: Any,
        brk_bounds_ref: Any,
        brk_intact_ref: Any,
        et_radius_ref: Any,
        et_damage_ref: Any,
        et_scalars_ref: Any,
        out_ord_active_ref: Any,
        out_ord_fuse_ref: Any,
        out_ord_imp_det_ref: Any,
        out_det_ref: Any,
        out_gl_unarmed_ref: Any,
        out_smk_active_ref: Any,
        out_smk_pos_ref: Any,
        out_smk_ttl_ref: Any,
        out_fir_active_ref: Any,
        out_fir_pos_ref: Any,
        out_fir_ttl_ref: Any,
        out_cache_dmg_ref: Any,
        out_brk_dmg_ref: Any,
        out_lane_any_det_ref: Any,
        out_lane_any_unarmed_ref: Any,
        out_lane_any_fire_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        b_idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_b = b_idx < jnp.int32(cfg.batch_size)
        safe_b = jnp.minimum(b_idx, jnp.int32(cfg.batch_size - 1))
        zero, u8_0, i32_0 = jnp.float32(0.0), jnp.uint8(0), jnp.int32(0)

        has_ord = in_b & (load_fn(lane_has_ord_ref.at[safe_b], mask=in_b, other=u8_0) != u8_0)
        has_smk = jax.lax.fori_loop(
            i32_0,
            jnp.int32(cfg.k_smk),
            lambda k, acc: acc | (in_b & (load_fn(smk_active_ref.at[safe_b, k], mask=in_b, other=u8_0) != u8_0)),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        )
        has_fir = jax.lax.fori_loop(
            i32_0,
            jnp.int32(cfg.k_fir),
            lambda k, acc: acc | (in_b & (load_fn(fir_active_ref.at[safe_b, k], mask=in_b, other=u8_0) != u8_0)),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        )

        out_all = (
            out_ord_active_ref,
            out_ord_fuse_ref,
            out_ord_imp_det_ref,
            out_det_ref,
            out_gl_unarmed_ref,
            out_smk_active_ref,
            out_smk_pos_ref,
            out_smk_ttl_ref,
            out_fir_active_ref,
            out_fir_pos_ref,
            out_fir_ttl_ref,
            out_cache_dmg_ref,
            out_brk_dmg_ref,
            out_lane_any_det_ref,
            out_lane_any_unarmed_ref,
            out_lane_any_fire_ref,
        )

        def _idle() -> None:
            _triton_wdet_idle_block(
                (ord_fuse_ticked_ref, smk_pos_ref, fir_pos_ref),
                out_all,
                b_idx=b_idx,
                safe_b=safe_b,
                in_b=in_b,
                cfg=cfg,
                load_fn=load_fn,
                store_fn=store_fn,
            )

        def _active() -> None:
            if cfg.has_cache_pos and cfg.cache_batched:
                cpos = (
                    load_fn(cache_pos_ref.at[safe_b, 0], mask=in_b, other=zero),
                    load_fn(cache_pos_ref.at[safe_b, 1], mask=in_b, other=zero),
                    load_fn(cache_pos_ref.at[safe_b, 2], mask=in_b, other=zero),
                )
            elif cfg.has_cache_pos:
                cpos = (
                    jnp.full((PALLAS_BLOCK_SIZE,), cache_pos_ref[0], dtype=jnp.float32),
                    jnp.full((PALLAS_BLOCK_SIZE,), cache_pos_ref[1], dtype=jnp.float32),
                    jnp.full((PALLAS_BLOCK_SIZE,), cache_pos_ref[2], dtype=jnp.float32),
                )
            else:
                z_v = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
                cpos = (z_v, z_v, z_v)

            ord_refs = (
                ord_active_ref,
                ord_pos_ref,
                ord_kind_ref,
                ord_fuse_ticked_ref,
                ord_owner_ref,
                ord_imp_det_ref,
                force_det_ref,
                any_imp_ref,
                imp_ticks_ref,
                imp_dist_ref,
                ag_can_trig_c4_ref,
                ag_team_ref,
                et_radius_ref,
                et_damage_ref,
                out_ord_active_ref,
                out_ord_fuse_ref,
                out_ord_imp_det_ref,
                out_det_ref,
                out_gl_unarmed_ref,
            )
            cache_dmg, lane_det, lane_unarm, det_smk, det_fir = _triton_wdet_ord_loop(
                ord_refs,
                b_idx=b_idx,
                safe_b=safe_b,
                in_b=in_b,
                cpos=cpos,
                et_scalars_ref=et_scalars_ref,
                cfg=cfg,
                load_fn=load_fn,
                store_fn=store_fn,
            )
            store_fn(out_cache_dmg_ref.at[b_idx], cache_dmg)
            _triton_wdet_update_clouds(
                (smk_active_ref, smk_pos_ref, smk_ttl_ref, out_smk_active_ref, out_smk_pos_ref, out_smk_ttl_ref),
                (out_det_ref, ord_kind_ref, ord_pos_ref),
                b_idx=b_idx,
                safe_b=safe_b,
                in_b=in_b,
                k_cloud=cfg.k_smk,
                k_ord=cfg.k_ord,
                new_ttl=et_scalars_ref[_ET_SMOKE_TTL].astype(jnp.int16),
                any_det_match=det_smk,
                kind1=_ORD_SMOKE,
                kind2=_ORD_GL_40MM_SMOKE,
                load_fn=load_fn,
                store_fn=store_fn,
            )
            lane_fire = _triton_wdet_update_clouds(
                (fir_active_ref, fir_pos_ref, fir_ttl_ref, out_fir_active_ref, out_fir_pos_ref, out_fir_ttl_ref),
                (out_det_ref, ord_kind_ref, ord_pos_ref),
                b_idx=b_idx,
                safe_b=safe_b,
                in_b=in_b,
                k_cloud=cfg.k_fir,
                k_ord=cfg.k_ord,
                new_ttl=et_scalars_ref[_ET_FIRE_TTL].astype(jnp.int16),
                any_det_match=det_fir,
                kind1=_ORD_INCENDIARY,
                kind2=_ORD_INCENDIARY,
                load_fn=load_fn,
                store_fn=store_fn,
            )
            if cfg.has_breakables:
                _triton_wdet_breakables(
                    (
                        brk_bounds_ref,
                        brk_intact_ref,
                        out_det_ref,
                        ord_kind_ref,
                        ord_pos_ref,
                        et_radius_ref,
                        et_damage_ref,
                        out_brk_dmg_ref,
                    ),
                    b_idx=b_idx,
                    safe_b=safe_b,
                    lane_any_det=lane_det,
                    cfg=cfg,
                    load_fn=load_fn,
                    store_fn=store_fn,
                )
            store_fn(out_lane_any_det_ref.at[b_idx], lane_det.astype(jnp.uint8))
            store_fn(out_lane_any_unarmed_ref.at[b_idx], lane_unarm.astype(jnp.uint8))
            store_fn(out_lane_any_fire_ref.at[b_idx], lane_fire.astype(jnp.uint8))

        jax.lax.cond(_any_lane_triton(has_ord | has_smk | has_fir), _active, _idle)

    return kernel


# ---------------------------------------------------------------------------
# Kernel 4 helpers & builder: Per-agent blast, flash, fire, stocks, perception
# ---------------------------------------------------------------------------


def _triton_ageff_idle_block(
    in_refs: tuple[Any, ...],
    out_refs: tuple[Any, ...],
    *,
    idx: jax.Array,
    safe_idx: jax.Array,
    in_b: jax.Array,
    cfg: _AgentEffCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Fast idle path for Kernel 4 when no lane in the block has active explosives/clouds/throws."""
    (
        ag_hp_r,
        ag_act_r,
        ag_alv_r,
        ag_frag_r,
        ag_ost_r,
        ag_pst_r,
        ag_uba_r,
        ag_busy_r,
        p_bl_r,
        p_df_r,
        p_sp_r,
        p_hl_r,
        p_ds_r,
    ) = in_refs
    (
        o_hp_r,
        o_alv_r,
        o_bdmg_r,
        o_frag_r,
        o_ost_r,
        o_pst_r,
        o_uba_r,
        o_busy_r,
        o_dep_r,
        o_bl_r,
        o_df_r,
        o_sp_r,
        o_hl_r,
        o_ds_r,
        o_bk_r,
    ) = out_refs
    zero, one, u8_0, i16_0, i32_0 = jnp.float32(0.0), jnp.float32(1.0), jnp.uint8(0), jnp.int16(0), jnp.int32(0)

    ag_act = load_fn(ag_act_r.at[safe_idx], mask=in_b, other=u8_0) != u8_0
    ag_alv = load_fn(ag_alv_r.at[safe_idx], mask=in_b, other=u8_0) != u8_0
    hp = load_fn(ag_hp_r.at[safe_idx], mask=in_b, other=zero)
    new_hp = jnp.where(ag_act & ag_alv, jnp.clip(hp, zero, jnp.float32(FULL_HEALTH)), jnp.where(ag_act, hp, zero))
    new_alv = ag_alv & (new_hp > zero)
    raw_dec = load_fn(ag_busy_r.at[safe_idx], mask=in_b, other=zero) - jnp.float32(cfg.dt)
    new_busy = jnp.where(new_alv, jnp.where(raw_dec <= jnp.float32(1e-4), zero, raw_dec), zero)

    blind = load_fn(p_bl_r.at[safe_idx], mask=in_b, other=i16_0).astype(jnp.int32)
    deaf = load_fn(p_df_r.at[safe_idx], mask=in_b, other=i16_0).astype(jnp.int32)
    if cfg.decay_timers:
        blind, deaf = jnp.maximum(blind - jnp.int32(1), i32_0), jnp.maximum(deaf - jnp.int32(1), i32_0)

    store_fn(o_hp_r.at[idx], new_hp)
    store_fn(o_alv_r.at[idx], new_alv.astype(jnp.uint8))
    store_fn(o_bdmg_r.at[idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32))
    store_fn(o_frag_r.at[idx], load_fn(ag_frag_r.at[safe_idx], mask=in_b, other=i16_0))
    store_fn(o_uba_r.at[idx], load_fn(ag_uba_r.at[safe_idx], mask=in_b, other=i16_0))
    store_fn(o_busy_r.at[idx], new_busy)
    store_fn(o_dep_r.at[idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int8))
    store_fn(o_bl_r.at[idx], blind.astype(jnp.int16))
    store_fn(o_df_r.at[idx], deaf.astype(jnp.int16))
    store_fn(o_sp_r.at[idx], load_fn(p_sp_r.at[safe_idx], mask=in_b, other=zero))
    store_fn(o_hl_r.at[idx], load_fn(p_hl_r.at[safe_idx], mask=in_b, other=zero))
    store_fn(o_ds_r.at[idx], load_fn(p_ds_r.at[safe_idx], mask=in_b, other=one))
    store_fn(o_bk_r.at[idx], jnp.full((PALLAS_BLOCK_SIZE,), jnp.int16(-1), dtype=jnp.int16))
    for k_s in range(_NUM_ORD_KINDS):
        store_fn(o_ost_r.at[idx, k_s], load_fn(ag_ost_r.at[safe_idx, k_s], mask=in_b, other=i16_0))
        if cfg.has_pickups:
            store_fn(o_pst_r.at[idx, k_s], load_fn(ag_pst_r.at[safe_idx, k_s], mask=in_b, other=i16_0))


def _triton_ageff_flash_slot(
    *,
    ox: jax.Array,
    oy: jax.Array,
    px: jax.Array,
    py: jax.Array,
    cos_y: jax.Array,
    sin_y: jax.Array,
    dist: jax.Array,
    rad: jax.Array,
    falloff: jax.Array,
    hit_flash: jax.Array,
    flash_max_b: jax.Array,
    dt: float,
    acc: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Accumulate flashbang blind, deaf, hearing scale, and suppression (no arccos)."""
    blind_a, fl_deaf_t, fl_deaf_s, fl_hit_any, supp_a = acc
    zero, one, i32_0 = jnp.float32(0.0), jnp.float32(1.0), jnp.int32(0)
    cos_f0 = jnp.float32(math.cos(math.radians(FACING_ANGLES[0])))
    cos_f1 = jnp.float32(math.cos(math.radians(FACING_ANGLES[1])))
    supp_resist = jnp.float32(1.0 - _DEFAULT_SUPPRESSION_RESISTANCE)

    tx, ty = ox - px, oy - py
    fdist = jnp.sqrt(tx * tx + ty * ty)
    cos_a = jnp.clip((tx * cos_y + ty * sin_y) / jnp.maximum(fdist, jnp.float32(1e-6)), jnp.float32(-1.0), one)
    side = jnp.where(
        fdist > jnp.float32(1e-6),
        (cos_a <= cos_f0).astype(jnp.int32) + (cos_a < cos_f1).astype(jnp.int32),
        i32_0,
    )
    side_sec = jnp.where(
        side == i32_0,
        jnp.float32(SIDE_SECONDS[0]),
        jnp.where(side == jnp.int32(1), jnp.float32(SIDE_SECONDS[1]), jnp.float32(SIDE_SECONDS[2])),
    )
    side_sup = jnp.where(
        side == i32_0,
        jnp.float32(FLASH_SIDE_SHARES[0]),
        jnp.where(side == jnp.int32(1), jnp.float32(FLASH_SIDE_SHARES[1]), jnp.float32(FLASH_SIDE_SHARES[2])),
    )
    d_scale = jnp.clip(one - dist / jnp.maximum(jnp.float32(2.0) * rad, jnp.float32(1e-6)), zero, one)
    dur_t = flash_max_b * d_scale * side_sec
    stop_t = flash_max_b * (jnp.float32(_FLASH_HOLD_RATIO) * falloff + jnp.float32(0.5) * d_scale) * side_sec
    b_pair = jnp.where(hit_flash, _triton_round_to_even_nonneg(jnp.minimum(dur_t, stop_t)).astype(jnp.int32), i32_0)

    d_sec = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    d_shr = jnp.ones((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    for max_d, secs, shr in reversed(FLASH_ROWS):
        w_in = dist < jnp.float32(max_d)
        d_sec = jnp.where(w_in, jnp.float32(secs), d_sec)
        d_shr = jnp.where(w_in, jnp.float32(shr), d_shr)
    d_pair = jnp.where(hit_flash, _triton_round_to_even_nonneg(d_sec / jnp.float32(dt)).astype(jnp.int32), i32_0)
    f_supp = jnp.where(hit_flash, jnp.float32(FLASH_RISE) * supp_resist * falloff * side_sup, zero)
    return (
        blind_a + b_pair,
        jnp.maximum(fl_deaf_t, d_pair),
        jnp.minimum(fl_deaf_s, jnp.where(hit_flash & (d_pair > i32_0), d_shr, one)),
        fl_hit_any | hit_flash,
        supp_a + f_supp,
    )


def _triton_ageff_detonations(
    det_refs: tuple[Any, ...],
    bvh_refs: tuple[Any, ...],
    *,
    geom: tuple[jax.Array, ...],
    meta: tuple[jax.Array, ...],
    et_scalars_ref: Any,
    cfg: _AgentEffCfg,
    load_fn: Any,
    store_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate all detonating ordnance slots on victim ``(b, a)``."""
    det_r, ord_pos_r, ord_kd_r, ord_ow_r, ag_pos_r, ag_tm_r, sight_r, sp_z_r, et_rad_r, et_dmg_r, o_ow_dmg_r = det_refs
    px, py, pz, ex, ey, ez, cos_y, sin_y = geom
    idx, b_idx, a_idx, base_a, target_alive, l_det, my_team, my_in_spawn = meta
    zero, one, u8_0, i32_0 = jnp.float32(0.0), jnp.float32(1.0), jnp.uint8(0), jnp.int32(0)
    att_team = et_scalars_ref[_ET_ATT_TEAM].astype(jnp.int32)
    ff_base, ff_spawn, flash_max_b = (
        et_scalars_ref[_ET_FF_SCALE],
        et_scalars_ref[_ET_SPAWN_FF_SCALE],
        et_scalars_ref[_ET_FLASH_MAX_BLIND],
    )
    rad_max, dmg_max = jnp.int32(max(cfg.rad_len - 1, 0)), jnp.int32(max(cfg.dmg_len - 1, 0))

    def det_body(k: jax.Array, st: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        b_dmg, blind_a, fl_deaf_t, fl_deaf_s, any_b_deaf, blast_hit_any, fl_hit_any, supp_a = st
        m_det = target_alive & l_det
        det_k = m_det & (load_fn(det_r.at[b_idx, k], mask=m_det, other=u8_0) != u8_0)
        kd = load_fn(ord_kd_r.at[b_idx, k], mask=det_k, other=jnp.int8(0)).astype(jnp.int32)
        is_l = (
            (kd == jnp.int32(_ORD_FRAG))
            | (kd == jnp.int32(_ORD_INCENDIARY))
            | (kd == jnp.int32(_ORD_C4))
            | (kd == jnp.int32(_ORD_ROCKET))
            | (kd == jnp.int32(_ORD_GL_40MM))
        )
        is_fl, is_aff = kd == jnp.int32(_ORD_FLASH), det_k & (is_l | (kd == jnp.int32(_ORD_FLASH)))
        ok_i = b_idx * jnp.int32(cfg.k_ord) + k
        ox, oy, oz = (load_fn(ord_pos_r.at[ok_i, c], mask=is_aff, other=zero) for c in range(3))
        dist = jnp.sqrt((px - ox) * (px - ox) + (py - oy) * (py - oy) + (pz - oz) * (pz - oz))
        rad, dmg_b = (
            load_fn(et_rad_r.at[jnp.clip(kd, i32_0, rad_max)], mask=is_aff, other=zero),
            load_fn(et_dmg_r.at[jnp.clip(kd, i32_0, dmg_max)], mask=is_aff, other=zero),
        )
        in_rad = is_aff & (dist <= rad)

        ow = load_fn(ord_ow_r.at[b_idx, k], mask=in_rad, other=jnp.int16(-1)).astype(jnp.int32)
        valid_ow, safe_ow = (
            (ow >= i32_0) & (ow < jnp.int32(cfg.num_agents)),
            jnp.clip(ow, i32_0, jnp.int32(cfg.num_agents - 1)),
        )
        is_self = valid_ow & (safe_ow == a_idx)

        if cfg.has_bvh:
            cover_ok = ~jax.lax.cond(
                _any_lane_triton(in_rad),
                lambda: _triton_bvh_segment_blocked(
                    bvh_refs,
                    p0x=ox,
                    p0y=oy,
                    p0z=oz,
                    p1x=ex,
                    p1y=ey,
                    p1z=ez,
                    active_init=in_rad,
                    num_nodes=cfg.num_bvh_nodes,
                    load_fn=load_fn,
                ),
                lambda: jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
            )
        elif cfg.use_sight_cover:
            cover_ok = is_self | (load_fn(sight_r.at[base_a + safe_ow, a_idx], mask=in_rad, other=u8_0) != u8_0)
        else:
            cover_ok = jnp.ones((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

        hit_aff = in_rad & cover_ok
        hit_l, hit_fl = hit_aff & is_l, hit_aff & is_fl
        falloff = jnp.clip(one - dist / jnp.maximum(rad, jnp.float32(1e-6)), zero, one)

        ow_flat = base_a + safe_ow
        ow_tm = load_fn(ag_tm_r.at[ow_flat], mask=hit_l & valid_ow, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
        is_tm = valid_ow & (~is_self) & (ow_tm == my_team) & (my_team != jnp.int32(TEAM_NONE))
        if cfg.has_spawn_zones:
            chk_sp = hit_l & is_tm
            osp_row = b_idx * jnp.int32(2) + jnp.where(ow_tm == att_team, i32_0, jnp.int32(1))
            odx, ody, odz = (
                load_fn(ag_pos_r.at[ow_flat, c], mask=chk_sp, other=zero)
                - load_fn(sp_z_r.at[osp_row, c], mask=chk_sp, other=zero)
                for c in range(3)
            )
            ow_in_sp = (ow_tm != jnp.int32(TEAM_NONE)) & (
                jnp.sqrt(odx * odx + ody * ody + odz * odz) <= load_fn(sp_z_r.at[osp_row, 3], mask=chk_sp, other=zero)
            )
            ff_s = jnp.where(my_in_spawn | ow_in_sp, ff_spawn, ff_base)
        else:
            ff_s = ff_base

        slot_d = jnp.where(hit_l, jnp.where(is_tm, dmg_b * falloff * ff_s, dmg_b * falloff), zero)
        add_ow = hit_l & valid_ow & (slot_d > zero)
        jax.lax.cond(
            _any_lane_triton(add_ow),
            lambda: store_fn(
                o_ow_dmg_r.at[idx, safe_ow],
                load_fn(o_ow_dmg_r.at[idx, safe_ow], mask=add_ow, other=zero) + slot_d,
                mask=add_ow,
            ),
            lambda: None,
        )
        is_conc = (
            (kd == jnp.int32(_ORD_FRAG))
            | (kd == jnp.int32(_ORD_C4))
            | (kd == jnp.int32(_ORD_ROCKET))
            | (kd == jnp.int32(_ORD_GL_40MM))
        )
        supp_a = supp_a + jnp.where(
            hit_l,
            jnp.float32(BLAST_RISE) * jnp.float32(1.0 - _DEFAULT_SUPPRESSION_RESISTANCE),
            zero,
        )
        blind_a, fl_deaf_t, fl_deaf_s, fl_hit_any, supp_a = jax.lax.cond(
            _any_lane_triton(hit_fl),
            lambda: _triton_ageff_flash_slot(
                ox=ox,
                oy=oy,
                px=px,
                py=py,
                cos_y=cos_y,
                sin_y=sin_y,
                dist=dist,
                rad=rad,
                falloff=falloff,
                hit_flash=hit_fl,
                flash_max_b=flash_max_b,
                dt=cfg.dt,
                acc=(blind_a, fl_deaf_t, fl_deaf_s, fl_hit_any, supp_a),
            ),
            lambda: (blind_a, fl_deaf_t, fl_deaf_s, fl_hit_any, supp_a),
        )
        return (
            b_dmg + slot_d,
            blind_a,
            fl_deaf_t,
            fl_deaf_s,
            any_b_deaf | (hit_aff & is_conc),
            blast_hit_any | hit_l,
            fl_hit_any,
            supp_a,
        )

    return jax.lax.fori_loop(
        i32_0,
        jnp.int32(cfg.k_ord),
        det_body,
        (
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
            jnp.ones((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
        ),
    )


def _triton_ageff_unarmed_and_fire(
    uf_refs: tuple[Any, ...],
    *,
    px: jax.Array,
    py: jax.Array,
    pz: jax.Array,
    meta: tuple[jax.Array, ...],
    fire_rad: jax.Array,
    fire_dps: jax.Array,
    cfg: _AgentEffCfg,
    load_fn: Any,
    store_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Compute unarmed 40mm direct-hit damage and fire cloud DoT for victim ``(b, a)``."""
    gl_un_r, any_b_r, bag_r, bspd_r, ord_ow_r, ag_tm_r, o_ow_dmg_r, fir_a_r, fir_p_r = uf_refs
    idx, b_idx, a_idx, base_a, target_alive, l_unarm, l_fir, my_team = meta
    zero, one, u8_0, i32_0 = jnp.float32(0.0), jnp.float32(1.0), jnp.uint8(0), jnp.int32(0)

    def _run_unarmed() -> jax.Array:
        def un_body(k: jax.Array, acc: jax.Array) -> jax.Array:
            m = target_alive & l_unarm
            un = m & (load_fn(gl_un_r.at[b_idx, k], mask=m, other=u8_0) != u8_0)
            bh = un & (load_fn(any_b_r.at[b_idx, k], mask=un, other=u8_0) != u8_0)
            hit_me = bh & (load_fn(bag_r.at[b_idx, k], mask=bh, other=jnp.int32(-1)) == a_idx)
            ow = load_fn(ord_ow_r.at[b_idx, k], mask=hit_me, other=jnp.int16(-1)).astype(jnp.int32)
            v_ow = (ow >= i32_0) & (ow < jnp.int32(cfg.num_agents))
            s_ow = jnp.clip(ow, i32_0, jnp.int32(cfg.num_agents - 1))
            ow_tm = load_fn(ag_tm_r.at[base_a + s_ow], mask=hit_me & v_ow, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
            is_en = (
                hit_me
                & v_ow
                & (s_ow != a_idx)
                & (ow_tm != my_team)
                & (ow_tm != jnp.int32(TEAM_NONE))
                & (my_team != jnp.int32(TEAM_NONE))
            )
            spd = load_fn(bspd_r.at[b_idx, k], mask=is_en, other=zero)
            s1 = jnp.clip(spd, zero, jnp.float32(1000.0)) * jnp.float32(20.0 / 1000.0)
            s2 = jnp.float32(20.0) + jnp.clip(spd - jnp.float32(1000.0), zero, jnp.float32(3000.0)) * jnp.float32(
                180.0 / 3000.0
            )
            sd = jnp.where(is_en, jnp.where(spd <= jnp.float32(1000.0), s1, s2), zero)
            jax.lax.cond(
                _any_lane_triton(is_en),
                lambda: store_fn(
                    o_ow_dmg_r.at[idx, s_ow], load_fn(o_ow_dmg_r.at[idx, s_ow], mask=is_en, other=zero) + sd, mask=is_en
                ),
                lambda: None,
            )
            return acc + sd

        return jax.lax.fori_loop(
            i32_0, jnp.int32(cfg.k_ord), un_body, jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
        )

    def _run_fire() -> jax.Array:
        def f_body(f: jax.Array, acc: jax.Array) -> jax.Array:
            m = target_alive & l_fir
            fa = m & (load_fn(fir_a_r.at[b_idx, f], mask=m, other=u8_0) != u8_0)
            fk = b_idx * jnp.int32(cfg.k_fir) + f
            fx = load_fn(fir_p_r.at[fk, 0], mask=fa, other=zero)
            fy = load_fn(fir_p_r.at[fk, 1], mask=fa, other=zero)
            fz = load_fn(fir_p_r.at[fk, 2], mask=fa, other=zero)
            dist = jnp.sqrt((px - fx) * (px - fx) + (py - fy) * (py - fy) + (pz - fz) * (pz - fz))
            fall = jnp.clip(one - dist / jnp.maximum(fire_rad, jnp.float32(1e-6)), zero, one)
            return acc + jnp.where(fa & (dist <= fire_rad), fire_dps * jnp.float32(cfg.dt) * fall, zero)

        return jax.lax.fori_loop(
            i32_0, jnp.int32(cfg.k_fir), f_body, jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
        )

    dir_dmg = jax.lax.cond(
        _any_lane_triton(l_unarm), _run_unarmed, lambda: jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    )
    fir_dmg = jax.lax.cond(
        _any_lane_triton(l_fir), _run_fire, lambda: jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    )
    return dir_dmg, fir_dmg


def _triton_ageff_perception_store(
    in_p_refs: tuple[Any, Any, Any, Any, Any],
    out_p_refs: tuple[Any, Any, Any, Any, Any],
    *,
    idx: jax.Array,
    safe_idx: jax.Array,
    in_b: jax.Array,
    perc_add: tuple[jax.Array, ...],
    cfg: _AgentEffCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Update and store perception sensory impairment fields."""
    p_bl_r, p_df_r, p_sp_r, p_hl_r, p_ds_r = in_p_refs
    o_bl_r, o_df_r, o_sp_r, o_hl_r, o_ds_r = out_p_refs
    blind_add, fl_deaf_ticks, fl_deaf_scale, any_blast_deaf, blast_hit_any, flash_hit_any, supp_add = perc_add
    zero, one, i16_0, i32_0 = jnp.float32(0.0), jnp.float32(1.0), jnp.int16(0), jnp.int32(0)

    bl_b = load_fn(p_bl_r.at[safe_idx], mask=in_b, other=i16_0).astype(jnp.int32)
    df_b = load_fn(p_df_r.at[safe_idx], mask=in_b, other=i16_0).astype(jnp.int32)
    if cfg.decay_timers:
        bl_b, df_b = jnp.maximum(bl_b - jnp.int32(1), i32_0), jnp.maximum(df_b - jnp.int32(1), i32_0)
    any_fl_d = fl_deaf_ticks > i32_0
    deaf_ev = any_fl_d | any_blast_deaf
    deaf_add = jnp.maximum(fl_deaf_ticks, jnp.where(any_blast_deaf, jnp.int32(round(BLAST_SECONDS / cfg.dt)), i32_0))
    dscale_new = jnp.where(
        any_fl_d,
        jnp.minimum(fl_deaf_scale, jnp.where(any_blast_deaf, jnp.float32(MUFFLED), one)),
        jnp.where(any_blast_deaf, jnp.float32(MUFFLED), jnp.float32(SILENT)),
    )
    old_hold = load_fn(p_hl_r.at[safe_idx], mask=in_b, other=zero)
    blind_sec = blind_add.astype(jnp.float32) * jnp.float32(cfg.dt)
    flash_hold_sec = jnp.clip(
        jnp.maximum(jnp.float32(FLASH_HOLD), blind_sec),
        zero,
        jnp.float32(_FLASH_MAX_SUPPRESSION_HOLD_SECONDS),
    )
    next_hold = jnp.where(blast_hit_any, jnp.maximum(old_hold, jnp.float32(HOLD_SECONDS)), old_hold)
    next_hold = jnp.where(flash_hit_any, jnp.maximum(next_hold, flash_hold_sec), next_hold)
    store_fn(o_bl_r.at[idx], (bl_b + blind_add).astype(jnp.int16))
    store_fn(o_df_r.at[idx], jnp.where(deaf_ev, jnp.maximum(df_b, deaf_add), df_b).astype(jnp.int16))
    store_fn(
        o_sp_r.at[idx],
        jnp.minimum(load_fn(p_sp_r.at[safe_idx], mask=in_b, other=zero) + supp_add, jnp.float32(MAX_LEVEL)),
    )
    store_fn(o_hl_r.at[idx], next_hold)
    store_fn(o_ds_r.at[idx], jnp.where(deaf_ev, dscale_new, load_fn(p_ds_r.at[safe_idx], mask=in_b, other=one)))


def _triton_ageff_stocks_and_finalize(
    fin_refs: tuple[Any, ...],
    out_refs: tuple[Any, ...],
    *,
    idx: jax.Array,
    safe_idx: jax.Array,
    in_b: jax.Array,
    my_team: jax.Array,
    att_team: jax.Array,
    new_alv: jax.Array,
    perc_add: tuple[jax.Array, ...],
    cfg: _AgentEffCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Update ordnance stocks, throw_busy_timer, and perception outputs for active blocks."""
    (
        ag_frag_r,
        ag_ost_r,
        ag_pst_r,
        ag_ubk_r,
        ag_uba_r,
        ag_busy_r,
        ag_threw_r,
        ag_spkd_r,
        ag_stbusy_r,
        p_bl_r,
        p_df_r,
        p_sp_r,
        p_hl_r,
        p_ds_r,
    ) = fin_refs
    o_frag_r, o_ost_r, o_pst_r, o_uba_r, o_busy_r, o_dep_r, o_bl_r, o_df_r, o_sp_r, o_hl_r, o_ds_r = out_refs
    zero, u8_0, i16_0, i32_0 = jnp.float32(0.0), jnp.uint8(0), jnp.int16(0), jnp.int32(0)

    threw = in_b & (load_fn(ag_threw_r.at[safe_idx], mask=in_b, other=u8_0) != u8_0)
    sp_kd = load_fn(ag_spkd_r.at[safe_idx], mask=threw, other=jnp.int8(0)).astype(jnp.int32)
    start_b = load_fn(ag_stbusy_r.at[safe_idx], mask=threw, other=u8_0) != u8_0
    dep_kd = jnp.where(threw, sp_kd, i32_0)
    threw_frag = dep_kd == jnp.int32(_ORD_FRAG)

    frag_st = load_fn(ag_frag_r.at[safe_idx], mask=in_b, other=i16_0).astype(jnp.int32)
    new_frag = jnp.where(threw_frag, jnp.maximum(frag_st - jnp.int32(1), i32_0), frag_st)
    ub_ord = _triton_underbarrel_ordnance_kind(load_fn(ag_ubk_r.at[safe_idx], mask=in_b, other=jnp.int8(0)))
    ub_a = load_fn(ag_uba_r.at[safe_idx], mask=in_b, other=i16_0).astype(jnp.int32)
    used_ub = threw & (ub_ord > i32_0) & (ub_ord == dep_kd) & (ub_a > i32_0)
    new_ub_a = jnp.where(used_ub, jnp.maximum(ub_a - jnp.int32(1), i32_0), ub_a)
    decr_non_ub = threw & (~used_ub)

    rem_for_dep = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32)
    for k_s in range(_NUM_ORD_KINDS):
        k_i = jnp.int32(k_s)
        dec_k = decr_non_ub & (dep_kd == k_i)
        nos_k = jnp.maximum(
            load_fn(ag_ost_r.at[safe_idx, k_s], mask=in_b, other=i16_0).astype(jnp.int32)
            - jnp.where(dec_k, jnp.int32(1), i32_0),
            i32_0,
        )
        if k_s == _ORD_FRAG:
            nos_k = jnp.where(threw_frag, jnp.minimum(nos_k, new_frag), nos_k)
        store_fn(o_ost_r.at[idx, k_s], nos_k.astype(jnp.int16))
        eff_k = nos_k
        if cfg.has_pickups:
            nps_k = jnp.maximum(
                load_fn(ag_pst_r.at[safe_idx, k_s], mask=in_b, other=i16_0).astype(jnp.int32)
                - jnp.where(dec_k, jnp.int32(1), i32_0),
                i32_0,
            )
            if k_s == _ORD_FRAG:
                nps_k = jnp.where(threw_frag, jnp.minimum(nps_k, new_frag), nps_k)
            store_fn(o_pst_r.at[idx, k_s], nps_k.astype(jnp.int16))
            eff_k = jnp.maximum(eff_k, nps_k)
        if k_s == _ORD_FRAG:
            eff_k = jnp.maximum(eff_k, new_frag)
        if k_s != _ORD_NONE:
            eff_k = eff_k + jnp.where((ub_ord > i32_0) & (ub_ord == k_i), jnp.maximum(new_ub_a, i32_0), i32_0)
            rem_for_dep = jnp.where(dep_kd == k_i, eff_k, rem_for_dep)

    has_rel = rem_for_dep > i32_0
    is_rkt_d = dep_kd == jnp.int32(_ORD_ROCKET)
    is_gl_d = (dep_kd == jnp.int32(_ORD_GL_40MM)) | (dep_kd == jnp.int32(_ORD_GL_40MM_SMOKE))
    busy_sec = jnp.where(
        is_rkt_d & (my_team == att_team),
        jnp.float32(_DEFAULT_AT4_BUSY_SECONDS),
        jnp.where(
            is_rkt_d & (my_team != att_team),
            jnp.where(has_rel, jnp.float32(_DEFAULT_RPG_RELOAD_BUSY_SECONDS), jnp.float32(_DEFAULT_RPG_BUSY_SECONDS)),
            jnp.where(
                is_gl_d,
                jnp.where(has_rel, jnp.float32(_DEFAULT_GL_RELOAD_BUSY_SECONDS), jnp.float32(_DEFAULT_GL_BUSY_SECONDS)),
                jnp.float32(_DEFAULT_THROW_BUSY_SECONDS),
            ),
        ),
    )
    raw_dec = load_fn(ag_busy_r.at[safe_idx], mask=in_b, other=zero) - jnp.float32(cfg.dt)
    dec_busy = jnp.where(raw_dec <= jnp.float32(1e-4), zero, raw_dec)
    store_fn(o_frag_r.at[idx], new_frag.astype(jnp.int16))
    store_fn(o_uba_r.at[idx], new_ub_a.astype(jnp.int16))
    store_fn(o_busy_r.at[idx], jnp.where(new_alv, jnp.where(threw & start_b, busy_sec, dec_busy), zero))
    store_fn(o_dep_r.at[idx], dep_kd.astype(jnp.int8))
    _triton_ageff_perception_store(
        (p_bl_r, p_df_r, p_sp_r, p_hl_r, p_ds_r),
        (o_bl_r, o_df_r, o_sp_r, o_hl_r, o_ds_r),
        idx=idx,
        safe_idx=safe_idx,
        in_b=in_b,
        perc_add=perc_add,
        cfg=cfg,
        load_fn=load_fn,
        store_fn=store_fn,
    )


def _triton_ageff_active_block(
    ord_refs: tuple[Any, ...],
    ag_refs: tuple[Any, ...],
    env_refs: tuple[Any, ...],
    out_refs: tuple[Any, ...],
    *,
    idx: jax.Array,
    safe_idx: jax.Array,
    b_idx: jax.Array,
    a_idx: jax.Array,
    in_b: jax.Array,
    lane_flags: tuple[jax.Array, jax.Array, jax.Array],
    cfg: _AgentEffCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Run active per-agent blast, flash, unarmed direct-hit, fire DoT, stocks, and perception."""
    det_r, gl_un_r, any_b_r, bag_r, bspd_r, ord_pos_r, ord_kd_r, ord_ow_r, fir_a_r, fir_p_r = ord_refs
    (
        ag_pos_r,
        ag_yaw_r,
        ag_st_r,
        ag_eh_r,
        ag_ln_r,
        ag_hp_r,
        ag_act_r,
        ag_alv_r,
        ag_tm_r,
        ag_frag_r,
        ag_ost_r,
        ag_pst_r,
        ag_ubk_r,
        ag_uba_r,
        ag_busy_r,
        ag_threw_r,
        ag_spkd_r,
        ag_stbusy_r,
        p_bl_r,
        p_df_r,
        p_sp_r,
        p_hl_r,
        p_ds_r,
        sight_r,
    ) = ag_refs
    *bvh_refs, sp_z_r, et_rad_r, et_dmg_r, et_s_r = env_refs
    (
        o_hp_r,
        o_alv_r,
        o_bdmg_r,
        o_frag_r,
        o_ost_r,
        o_pst_r,
        o_uba_r,
        o_busy_r,
        o_dep_r,
        o_bl_r,
        o_df_r,
        o_sp_r,
        o_hl_r,
        o_ds_r,
        o_bk_r,
        o_ow_dmg_r,
    ) = out_refs
    l_det, l_unarm, l_fir = lane_flags
    zero, u8_0, i32_0 = jnp.float32(0.0), jnp.uint8(0), jnp.int32(0)

    ag_act, ag_alv = (
        load_fn(ag_act_r.at[safe_idx], mask=in_b, other=u8_0) != u8_0,
        load_fn(ag_alv_r.at[safe_idx], mask=in_b, other=u8_0) != u8_0,
    )
    target_alive = in_b & ag_act & ag_alv
    my_team = load_fn(ag_tm_r.at[safe_idx], mask=in_b, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    px, py, pz = (load_fn(ag_pos_r.at[safe_idx, c], mask=in_b, other=zero) for c in range(3))
    yr = load_fn(ag_yaw_r.at[safe_idx], mask=in_b, other=zero) * jnp.float32(math.pi / 180.0)
    cos_y, sin_y = jnp.cos(yr), jnp.sin(yr)
    att_team, base_a = et_s_r[_ET_ATT_TEAM].astype(jnp.int32), b_idx * jnp.int32(cfg.num_agents)

    if cfg.has_bvh:
        m_e = target_alive & l_det
        eh = _triton_eye_height(
            load_fn(ag_st_r.at[safe_idx], mask=m_e, other=jnp.int8(0)),
            load_fn(ag_eh_r.at[safe_idx], mask=m_e, other=zero),
        )
        sy_off = load_fn(ag_ln_r.at[safe_idx, 0], mask=m_e, other=zero)
        ex, ey, ez = (
            px - sin_y * sy_off,
            py + cos_y * sy_off,
            pz + eh + load_fn(ag_ln_r.at[safe_idx, 1], mask=m_e, other=zero),
        )
    else:
        ex, ey, ez = px, py, pz

    if cfg.has_spawn_zones:
        sp_row = b_idx * jnp.int32(2) + jnp.where(my_team == att_team, i32_0, jnp.int32(1))
        sdx, sdy, sdz = (
            px - load_fn(sp_z_r.at[sp_row, 0], mask=in_b & l_det, other=zero),
            py - load_fn(sp_z_r.at[sp_row, 1], mask=in_b & l_det, other=zero),
            pz - load_fn(sp_z_r.at[sp_row, 2], mask=in_b & l_det, other=zero),
        )
        my_in_sp = (my_team != jnp.int32(TEAM_NONE)) & (
            jnp.sqrt(sdx * sdx + sdy * sdy + sdz * sdz) <= load_fn(sp_z_r.at[sp_row, 3], mask=in_b & l_det, other=zero)
        )
    else:
        my_in_sp = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    has_dmg_ev, z_f32 = l_det | l_unarm, jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    jax.lax.cond(
        _any_lane_triton(has_dmg_ev),
        lambda: jax.lax.fori_loop(
            i32_0, jnp.int32(cfg.num_agents), lambda o, _: (store_fn(o_ow_dmg_r.at[idx, o], z_f32), i32_0)[1], i32_0
        ),
        lambda: i32_0,
    )
    det_refs = (
        det_r,
        ord_pos_r,
        ord_kd_r,
        ord_ow_r,
        ag_pos_r,
        ag_tm_r,
        sight_r,
        sp_z_r,
        et_rad_r,
        et_dmg_r,
        o_ow_dmg_r,
    )
    ord_dmg, blind_a, fl_dt, fl_ds, any_bd, bl_any, fl_any, supp_a = jax.lax.cond(
        _any_lane_triton(l_det),
        lambda: _triton_ageff_detonations(
            det_refs,
            tuple(bvh_refs),
            geom=(px, py, pz, ex, ey, ez, cos_y, sin_y),
            meta=(idx, b_idx, a_idx, base_a, target_alive, l_det, my_team, my_in_sp),
            et_scalars_ref=et_s_r,
            cfg=cfg,
            load_fn=load_fn,
            store_fn=store_fn,
        ),
        lambda: (
            z_f32,
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
            jnp.ones((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
            z_f32,
        ),
    )
    dir_dmg, fir_dmg = _triton_ageff_unarmed_and_fire(
        (gl_un_r, any_b_r, bag_r, bspd_r, ord_ow_r, ag_tm_r, o_ow_dmg_r, fir_a_r, fir_p_r),
        px=px,
        py=py,
        pz=pz,
        meta=(idx, b_idx, a_idx, base_a, target_alive, l_unarm, l_fir, my_team),
        fire_rad=et_s_r[_ET_FIRE_RADIUS],
        fire_dps=et_s_r[_ET_FIRE_DPS],
        cfg=cfg,
        load_fn=load_fn,
        store_fn=store_fn,
    )
    tot_dmg = ord_dmg + dir_dmg + fir_dmg
    hp = load_fn(ag_hp_r.at[safe_idx], mask=in_b, other=zero)
    new_hp = jnp.where(
        ag_act & ag_alv, jnp.clip(hp - tot_dmg, zero, jnp.float32(FULL_HEALTH)), jnp.where(ag_act, hp, zero)
    )
    new_alv = ag_alv & (new_hp > zero)
    died = target_alive & (~new_alv)

    def _find_killer() -> jax.Array:
        def kb(o: jax.Array, st: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            bd, bo = st
            c = died & has_dmg_ev & (o != a_idx)
            d_o = load_fn(o_ow_dmg_r.at[idx, o], mask=c, other=zero)
            bt = c & (d_o > bd)
            return jnp.where(bt, d_o, bd), jnp.where(bt, o, bo)

        md, bo = jax.lax.fori_loop(
            i32_0,
            jnp.int32(cfg.num_agents),
            kb,
            (z_f32, jnp.full((PALLAS_BLOCK_SIZE,), jnp.int32(-1), dtype=jnp.int32)),
        )
        return jnp.where(died & (md > zero), bo, jnp.int32(-1))

    bk = jax.lax.cond(
        _any_lane_triton(died & has_dmg_ev),
        _find_killer,
        lambda: jnp.full((PALLAS_BLOCK_SIZE,), jnp.int32(-1), dtype=jnp.int32),
    )
    store_fn(o_hp_r.at[idx], new_hp)
    store_fn(o_alv_r.at[idx], new_alv.astype(jnp.uint8))
    store_fn(o_bdmg_r.at[idx], tot_dmg)
    store_fn(o_bk_r.at[idx], bk.astype(jnp.int16))
    _triton_ageff_stocks_and_finalize(
        (
            ag_frag_r,
            ag_ost_r,
            ag_pst_r,
            ag_ubk_r,
            ag_uba_r,
            ag_busy_r,
            ag_threw_r,
            ag_spkd_r,
            ag_stbusy_r,
            p_bl_r,
            p_df_r,
            p_sp_r,
            p_hl_r,
            p_ds_r,
        ),
        (o_frag_r, o_ost_r, o_pst_r, o_uba_r, o_busy_r, o_dep_r, o_bl_r, o_df_r, o_sp_r, o_hl_r, o_ds_r),
        idx=idx,
        safe_idx=safe_idx,
        in_b=in_b,
        my_team=my_team,
        att_team=att_team,
        new_alv=new_alv,
        perc_add=(blind_a, fl_dt, fl_ds, any_bd, bl_any, fl_any, jnp.minimum(supp_a, jnp.float32(MAX_LEVEL))),
        cfg=cfg,
        load_fn=load_fn,
        store_fn=store_fn,
    )


def _make_agent_effects_kernel(cfg: _AgentEffCfg, *, load_fn: Any, store_fn: Any) -> Any:
    """Build per-agent Pallas-Triton kernel for blast/flash/fire/stocks/perception with block early-out."""
    total_agents = cfg.batch_size * cfg.num_agents

    def kernel(  # noqa: PLR0917
        lane_any_det_ref: Any,
        lane_any_unarm_ref: Any,
        lane_any_fire_ref: Any,
        lane_has_throw_ref: Any,
        det_ref: Any,
        gl_unarm_ref: Any,
        any_body_ref: Any,
        body_ag_ref: Any,
        body_spd_ref: Any,
        ord_pos_ref: Any,
        ord_kind_ref: Any,
        ord_owner_ref: Any,
        fir_active_ref: Any,
        fir_pos_ref: Any,
        ag_pos_ref: Any,
        ag_yaw_ref: Any,
        ag_stance_ref: Any,
        ag_eye_h_ref: Any,
        ag_lean_ref: Any,
        ag_health_ref: Any,
        ag_active_ref: Any,
        ag_alive_ref: Any,
        ag_team_ref: Any,
        ag_frag_stock_ref: Any,
        ag_ord_stock_ref: Any,
        ag_pick_stock_ref: Any,
        ag_ub_kind_ref: Any,
        ag_ub_ammo_ref: Any,
        ag_throw_busy_ref: Any,
        ag_threw_ref: Any,
        ag_spawn_kind_ref: Any,
        ag_start_busy_ref: Any,
        perc_blind_ref: Any,
        perc_deaf_ref: Any,
        perc_supp_ref: Any,
        perc_hold_ref: Any,
        perc_deaf_scale_ref: Any,
        sight_mat_ref: Any,
        bmin_ref: Any,
        bmax_ref: Any,
        miss_next_ref: Any,
        leaf_idx_ref: Any,
        leaf_v0_ref: Any,
        leaf_e1_ref: Any,
        leaf_e2_ref: Any,
        bvh_origin_ref: Any,
        spawn_zones_ref: Any,
        et_radius_ref: Any,
        et_damage_ref: Any,
        et_scalars_ref: Any,
        out_health_ref: Any,
        out_alive_ref: Any,
        out_blast_dmg_ref: Any,
        out_frag_stock_ref: Any,
        out_ord_stock_ref: Any,
        out_pick_stock_ref: Any,
        out_ub_ammo_ref: Any,
        out_throw_busy_ref: Any,
        out_deployed_kind_ref: Any,
        out_blind_ref: Any,
        out_deaf_ref: Any,
        out_supp_ref: Any,
        out_hold_ref: Any,
        out_deaf_scale_ref: Any,
        out_best_killer_ref: Any,
        out_owner_dmg_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_b = idx < jnp.int32(total_agents)
        safe_idx = jnp.minimum(idx, jnp.int32(total_agents - 1))
        b_idx = safe_idx // jnp.int32(cfg.num_agents)
        a_idx = safe_idx - b_idx * jnp.int32(cfg.num_agents)
        u8_0 = jnp.uint8(0)

        l_det = in_b & (load_fn(lane_any_det_ref.at[b_idx], mask=in_b, other=u8_0) != u8_0)
        l_unarm = in_b & (load_fn(lane_any_unarm_ref.at[b_idx], mask=in_b, other=u8_0) != u8_0)
        l_fir = in_b & (load_fn(lane_any_fire_ref.at[b_idx], mask=in_b, other=u8_0) != u8_0)
        l_threw = in_b & (load_fn(lane_has_throw_ref.at[b_idx], mask=in_b, other=u8_0) != u8_0)

        def _idle() -> None:
            _triton_ageff_idle_block(
                (
                    ag_health_ref,
                    ag_active_ref,
                    ag_alive_ref,
                    ag_frag_stock_ref,
                    ag_ord_stock_ref,
                    ag_pick_stock_ref,
                    ag_ub_ammo_ref,
                    ag_throw_busy_ref,
                    perc_blind_ref,
                    perc_deaf_ref,
                    perc_supp_ref,
                    perc_hold_ref,
                    perc_deaf_scale_ref,
                ),
                (
                    out_health_ref,
                    out_alive_ref,
                    out_blast_dmg_ref,
                    out_frag_stock_ref,
                    out_ord_stock_ref,
                    out_pick_stock_ref,
                    out_ub_ammo_ref,
                    out_throw_busy_ref,
                    out_deployed_kind_ref,
                    out_blind_ref,
                    out_deaf_ref,
                    out_supp_ref,
                    out_hold_ref,
                    out_deaf_scale_ref,
                    out_best_killer_ref,
                ),
                idx=idx,
                safe_idx=safe_idx,
                in_b=in_b,
                cfg=cfg,
                load_fn=load_fn,
                store_fn=store_fn,
            )

        def _active() -> None:
            _triton_ageff_active_block(
                (
                    det_ref,
                    gl_unarm_ref,
                    any_body_ref,
                    body_ag_ref,
                    body_spd_ref,
                    ord_pos_ref,
                    ord_kind_ref,
                    ord_owner_ref,
                    fir_active_ref,
                    fir_pos_ref,
                ),
                (
                    ag_pos_ref,
                    ag_yaw_ref,
                    ag_stance_ref,
                    ag_eye_h_ref,
                    ag_lean_ref,
                    ag_health_ref,
                    ag_active_ref,
                    ag_alive_ref,
                    ag_team_ref,
                    ag_frag_stock_ref,
                    ag_ord_stock_ref,
                    ag_pick_stock_ref,
                    ag_ub_kind_ref,
                    ag_ub_ammo_ref,
                    ag_throw_busy_ref,
                    ag_threw_ref,
                    ag_spawn_kind_ref,
                    ag_start_busy_ref,
                    perc_blind_ref,
                    perc_deaf_ref,
                    perc_supp_ref,
                    perc_hold_ref,
                    perc_deaf_scale_ref,
                    sight_mat_ref,
                ),
                (
                    bmin_ref,
                    bmax_ref,
                    miss_next_ref,
                    leaf_idx_ref,
                    leaf_v0_ref,
                    leaf_e1_ref,
                    leaf_e2_ref,
                    bvh_origin_ref,
                    spawn_zones_ref,
                    et_radius_ref,
                    et_damage_ref,
                    et_scalars_ref,
                ),
                (
                    out_health_ref,
                    out_alive_ref,
                    out_blast_dmg_ref,
                    out_frag_stock_ref,
                    out_ord_stock_ref,
                    out_pick_stock_ref,
                    out_ub_ammo_ref,
                    out_throw_busy_ref,
                    out_deployed_kind_ref,
                    out_blind_ref,
                    out_deaf_ref,
                    out_supp_ref,
                    out_hold_ref,
                    out_deaf_scale_ref,
                    out_best_killer_ref,
                    out_owner_dmg_ref,
                ),
                idx=idx,
                safe_idx=safe_idx,
                b_idx=b_idx,
                a_idx=a_idx,
                in_b=in_b,
                lane_flags=(l_det, l_unarm, l_fir),
                cfg=cfg,
                load_fn=load_fn,
                store_fn=store_fn,
            )

        jax.lax.cond(_any_lane_triton(l_det | l_unarm | l_fir | l_threw), _active, _idle)

    return kernel


# ---------------------------------------------------------------------------
# Kernel 5: Owner damage & kill attribution with per-block early-out
# ---------------------------------------------------------------------------


def _make_attribute_kernel(batch_size: int, num_agents: int, *, load_fn: Any, store_fn: Any) -> Any:
    """Build per-agent Pallas-Triton kernel for blast damage/kill attribution."""
    total_agents = batch_size * num_agents

    def kernel(  # noqa: PLR0917
        lane_any_det_ref: Any,
        lane_any_unarm_ref: Any,
        ag_team_ref: Any,
        best_killer_ref: Any,
        owner_dmg_ref: Any,
        out_dmg_dealt_ref: Any,
        out_team_dmg_ref: Any,
        out_kills_ref: Any,
        out_team_kills_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_b = idx < jnp.int32(total_agents)
        safe_idx = jnp.minimum(idx, jnp.int32(total_agents - 1))
        b_idx = safe_idx // jnp.int32(num_agents)
        o_idx = safe_idx - b_idx * jnp.int32(num_agents)
        u8_0, i32_0 = jnp.uint8(0), jnp.int32(0)

        active = in_b & (
            (load_fn(lane_any_det_ref.at[b_idx], mask=in_b, other=u8_0) != u8_0)
            | (load_fn(lane_any_unarm_ref.at[b_idx], mask=in_b, other=u8_0) != u8_0)
        )

        def _idle_block() -> None:
            store_fn(out_dmg_dealt_ref.at[idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32))
            store_fn(out_team_dmg_ref.at[idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32))
            store_fn(out_kills_ref.at[idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32))
            store_fn(out_team_kills_ref.at[idx], jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32))

        def _active_block() -> None:
            my_team = load_fn(ag_team_ref.at[safe_idx], mask=active, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
            base_v = b_idx * jnp.int32(num_agents)
            zero = jnp.float32(0.0)

            def v_body(v: jax.Array, st: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
                d_en, d_tm, k_en, k_tm = st
                cand = active & (v != o_idx) & (my_team != jnp.int32(TEAM_NONE))
                v_flat = base_v + v
                v_team = load_fn(ag_team_ref.at[v_flat], mask=cand, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
                is_same = cand & (v_team == my_team)
                is_enemy = cand & (v_team != my_team) & (v_team != jnp.int32(TEAM_NONE))
                dv = load_fn(owner_dmg_ref.at[v_flat, o_idx], mask=is_same | is_enemy, other=zero)
                bk = load_fn(best_killer_ref.at[v_flat], mask=is_same | is_enemy, other=jnp.int16(-1)).astype(jnp.int32)
                killed = bk == o_idx
                return (
                    d_en + jnp.where(is_enemy, dv, zero),
                    d_tm + jnp.where(is_same, dv, zero),
                    k_en + (is_enemy & killed).astype(jnp.int32),
                    k_tm + (is_same & killed).astype(jnp.int32),
                )

            dmg_en, dmg_tm, kills_en, kills_tm = jax.lax.fori_loop(
                i32_0,
                jnp.int32(num_agents),
                v_body,
                (
                    jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
                    jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
                    jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
                    jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
                ),
            )
            store_fn(out_dmg_dealt_ref.at[idx], dmg_en)
            store_fn(out_team_dmg_ref.at[idx], dmg_tm)
            store_fn(out_kills_ref.at[idx], kills_en)
            store_fn(out_team_kills_ref.at[idx], kills_tm)

        jax.lax.cond(_any_lane_triton(active), _active_block, _idle_block)

    return kernel


# ---------------------------------------------------------------------------
# Host-side buffer prep & top-level orchestrator
# ---------------------------------------------------------------------------


def _pack_et_scalars(et: Any, att_team: jax.Array) -> jax.Array:
    """Pack scalar ``ExplosivesTables`` fields into one ``float32[16]`` buffer."""
    ff_spawn = (
        jnp.float32(_DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE)
        if et.friendly_fire_spawn_scale is None
        else jnp.asarray(et.friendly_fire_spawn_scale, dtype=jnp.float32)
    )
    disp_deg = (
        jnp.float32(_DEFAULT_ROCKET_DISPERSION_DEG)
        if et.rocket_dispersion_deg is None
        else jnp.asarray(et.rocket_dispersion_deg, dtype=jnp.float32)
    )
    if et.gl_arming_ticks is not None:
        gl_arm_val = jnp.asarray(et.gl_arming_ticks, dtype=jnp.float32)
    elif et.gl_arming_distance is not None:
        gl_arm_val = jnp.asarray(et.gl_arming_distance, dtype=jnp.float32)
    else:
        gl_arm_val = jnp.float32(_DEFAULT_GL_ARMING_DISTANCE)
    gl_smk_arm = (
        jnp.float32(_DEFAULT_GL_SMOKE_ARMING_TICKS)
        if et.gl_smoke_arming_ticks is None
        else jnp.asarray(et.gl_smoke_arming_ticks, dtype=jnp.float32)
    )
    return jnp.stack(
        [
            jnp.asarray(et.gravity, dtype=jnp.float32),
            jnp.asarray(et.bounce_restitution, dtype=jnp.float32),
            jnp.asarray(et.ground_friction, dtype=jnp.float32),
            jnp.asarray(et.floor_z, dtype=jnp.float32),
            jnp.asarray(et.fire_radius, dtype=jnp.float32),
            jnp.asarray(et.fire_dps, dtype=jnp.float32),
            jnp.asarray(et.friendly_fire_scale, dtype=jnp.float32),
            ff_spawn,
            jnp.asarray(et.cache_damage_mult, dtype=jnp.float32),
            disp_deg,
            gl_arm_val,
            gl_smk_arm,
            jnp.asarray(et.flash_max_blind_ticks, dtype=jnp.float32),
            jnp.asarray(et.smoke_ttl_ticks, dtype=jnp.float32),
            jnp.asarray(et.fire_ttl_ticks, dtype=jnp.float32),
            jnp.asarray(att_team, dtype=jnp.float32),
        ]
    )


def _prepare_bvh_buffers(sight_bvh: SightBVH | None) -> tuple[bool, int, tuple[jax.Array, ...]]:
    """Normalize optional ``SightBVH`` into flat float32/int32 buffers for Triton kernels."""
    if sight_bvh is not None and int(sight_bvh.bmin.shape[0]) > 0:
        return (
            True,
            int(sight_bvh.bmin.shape[0]),
            (
                sight_bvh.bmin.astype(jnp.float32),
                sight_bvh.bmax.astype(jnp.float32),
                sight_bvh.miss_next.astype(jnp.int32),
                sight_bvh.leaf_idx.astype(jnp.int32),
                sight_bvh.leaf_v0.astype(jnp.float32),
                sight_bvh.leaf_e1.astype(jnp.float32),
                sight_bvh.leaf_e2.astype(jnp.float32),
                sight_bvh.origin.astype(jnp.float32),
            ),
        )
    return (
        False,
        0,
        (
            jnp.zeros((1, 3), dtype=jnp.float32),
            jnp.zeros((1, 3), dtype=jnp.float32),
            jnp.full((1,), -1, dtype=jnp.int32),
            jnp.full((1,), -1, dtype=jnp.int32),
            jnp.zeros((1, 4, 3), dtype=jnp.float32),
            jnp.zeros((1, 4, 3), dtype=jnp.float32),
            jnp.zeros((1, 4, 3), dtype=jnp.float32),
            jnp.zeros((3,), dtype=jnp.float32),
        ),
    )


def _prepare_fallback_grid(
    hull_grid: jax.Array | None,
    hull_sdf_stand: jax.Array | None,
) -> tuple[int, bool, int, int, int, jax.Array]:
    """Flatten optional fallback ``hull_grid`` / ``hull_sdf_stand`` to 2D ``float32``."""
    if hull_grid is not None:
        is_height = bool(jnp.issubdtype(hull_grid.dtype, jnp.floating))
        grid_w, grid_h = int(hull_grid.shape[-2]), int(hull_grid.shape[-1])
        if is_height:
            batched = hull_grid.ndim == 4
            layers = int(hull_grid.shape[1]) if batched else (int(hull_grid.shape[0]) if hull_grid.ndim == 3 else 1)
            g2d = hull_grid.astype(jnp.float32).reshape(-1, grid_h)
            return 1, batched, layers, grid_w, grid_h, g2d
        batched = hull_grid.ndim == 3
        g2d = (hull_grid.astype(jnp.int32) > 0).astype(jnp.float32).reshape(-1, grid_h)
        return 2, batched, 1, grid_w, grid_h, g2d
    if hull_sdf_stand is not None:
        sdf_2d = (hull_sdf_stand[0] if hull_sdf_stand.ndim == 3 else hull_sdf_stand).astype(jnp.float32)
        return 3, False, 1, int(sdf_2d.shape[0]), int(sdf_2d.shape[1]), sdf_2d
    return 0, False, 1, 1, 1, jnp.zeros((1, 1), dtype=jnp.float32)


def _prepare_cache_pos(
    et: Any,
    tables: SimStaticTables,
    stage_idx: jax.Array | None,
    batch_size: int,
) -> tuple[bool, bool, jax.Array]:
    """Resolve optional cache position to ``(has_cache, batched, array)``."""
    cache_pos: jax.Array | None = et.cache_pos
    if cache_pos is None and tables.objective_zones is not None and tables.objective_zones.ndim >= 2:
        zones = tables.objective_zones
        if stage_idx is None:
            cache_pos = zones[..., 0, :3]
        elif zones.ndim == 3:
            safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, int(zones.shape[1]) - 1)
            cache_pos = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage, :3]
        else:
            cache_pos = zones[jnp.clip(stage_idx.astype(jnp.int32), 0, int(zones.shape[0]) - 1), :3]
    if cache_pos is None:
        return False, False, jnp.zeros((3,), dtype=jnp.float32)
    return True, cache_pos.ndim > 1, cache_pos.astype(jnp.float32)


def _prepare_spawn_zones(
    tables: SimStaticTables,
    stage_idx: jax.Array | None,
    batch_size: int,
) -> tuple[bool, jax.Array]:
    """Normalize optional ``tables.spawn_zones`` to ``float32[B * 2, 4]``."""
    spawns = tables.spawn_zones
    if spawns is None or spawns.ndim < 3 or int(spawns.shape[-3]) == 0:
        return False, jnp.zeros((2, 4), dtype=jnp.float32)
    stage_vec = (
        jnp.zeros((batch_size,), dtype=jnp.int32)
        if stage_idx is None
        else jnp.broadcast_to(jnp.asarray(stage_idx, dtype=jnp.int32), (batch_size,))
    )
    safe_stage = jnp.clip(stage_vec, 0, int(spawns.shape[-3]) - 1)
    pair = spawns[jnp.arange(batch_size, dtype=jnp.int32), safe_stage] if spawns.ndim == 4 else spawns[safe_stage]
    if int(pair.shape[-1]) >= 4:
        return True, pair[:, :2, :4].astype(jnp.float32).reshape(batch_size * 2, 4)
    rad = jnp.full((batch_size, 2, 1), DEFAULT_SPAWN_ZONE_RADIUS, dtype=jnp.float32)
    return True, jnp.concatenate([pair[:, :2, :3].astype(jnp.float32), rad], axis=-1).reshape(batch_size * 2, 4)


def _launch_spawn_prep(
    key: jax.Array,
    agents: AgentState,
    world: WorldDynamicState,
    action: Any,
    *,
    et: Any,
    et_scalars: jax.Array,
    config: SimConfig,
    pickups: PickupState | None,
    enforce_all_stocks: bool,
    ord_stock_2d: jax.Array,
    pick_stock_2d: jax.Array,
    triton_ops: tuple[Any, Any, Any, bool],
) -> tuple[jax.Array, ...]:
    """Pre-draw wobble PRNG, pack agent flags, and launch Kernel 1."""
    load_fn, store_fn, cparams, interpret = triton_ops
    batch_size, num_agents = agents.alive.shape
    k_ord = int(world.ordnance_active.shape[1])
    total_slots, total_agents = batch_size * k_ord, batch_size * num_agents
    b_blocks = (batch_size + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    b_pad = b_blocks * PALLAS_BLOCK_SIZE

    k_spawn, k_flight = jax.random.split(key)
    k_sy, k_sp = jax.random.split(k_spawn)
    k_fy, k_fp = jax.random.split(k_flight)
    disp_rad = jnp.deg2rad(jnp.maximum(et_scalars[_ET_ROCKET_DISP_DEG], jnp.float32(0.0)))
    d_yaw_sp = jax.random.uniform(k_sy, (batch_size, num_agents), dtype=jnp.float32, minval=-1.0, maxval=1.0) * disp_rad
    d_pitch_sp = (
        jax.random.uniform(k_sp, (batch_size, num_agents), dtype=jnp.float32, minval=-1.0, maxval=1.0) * disp_rad
    )
    d_yaw_fl = jax.random.uniform(k_fy, (batch_size, k_ord), dtype=jnp.float32, minval=-1.0, maxval=1.0) * disp_rad
    d_pitch_fl = jax.random.uniform(k_fp, (batch_size, k_ord), dtype=jnp.float32, minval=-1.0, maxval=1.0) * disp_rad

    horiz_sq = jnp.sum(jnp.square(agents.vel[..., :2].astype(jnp.float32)), axis=-1)
    prone_crawl = (agents.stance == jnp.int8(STANCE_PRONE)) & (
        (agents.motor.crawl_time >= jnp.float32(CRAWL_LOWER_SECONDS))
        | (agents.motor.weapon_ready_timer > jnp.float32(0.0))
        | (horiz_sq > jnp.float32(1.0))
    )
    cannot_base = (
        (agents.motor.sprint_time > jnp.float32(0.0)) | (agents.motor.slide_ticks > jnp.int16(0)) | agents.on_ladder
    )
    has_hold = action.hold_cook is not None
    hold_b = (
        jnp.asarray(action.hold_cook, dtype=jnp.bool_)
        if has_hold
        else jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
    )
    under_b = (
        jnp.asarray(action.throw_underhand, dtype=jnp.bool_)
        if action.throw_underhand is not None
        else jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
    )
    has_imm = action.immediate_throw is not None
    imm_u8 = (
        jnp.asarray(action.immediate_throw, dtype=jnp.uint8)
        if has_imm
        else jnp.zeros((batch_size, num_agents), dtype=jnp.uint8)
    )
    ag_flags_u8 = (
        agents.active_mask.astype(jnp.uint8) * jnp.uint8(_AF_ACTIVE)
        + agents.alive.astype(jnp.uint8) * jnp.uint8(_AF_ALIVE)
        + cannot_base.astype(jnp.uint8) * jnp.uint8(_AF_CANNOT_THROW_BASE)
        + prone_crawl.astype(jnp.uint8) * jnp.uint8(_AF_PRONE_CRAWLING)
        + agents.cooking_underhand.astype(jnp.uint8) * jnp.uint8(_AF_COOK_UNDERHAND)
        + agents.incendiary_impact_detonate.astype(jnp.uint8) * jnp.uint8(_AF_INCID_IMPACT)
        + hold_b.astype(jnp.uint8) * jnp.uint8(_AF_HOLD_COOK)
        + under_b.astype(jnp.uint8) * jnp.uint8(_AF_REQ_UNDERHAND)
    )
    spawn_cfg = _SpawnCfg(
        batch_size=batch_size,
        num_agents=num_agents,
        k_ord=k_ord,
        fuse_len=int(et.fuse_ticks.shape[0]),
        dt=float(config.dt),
        wobble_period=max(1, round(_ROCKET_WOBBLE_INTERVAL_SECONDS / float(config.dt))),
        has_pickups=pickups is not None,
        enforce_all_stocks=enforce_all_stocks,
        has_hold_cook=has_hold,
        has_imm_throw=has_imm,
        et_incendiary_impact=bool(et.incendiary_impact_detonate),
        et_frag_impact=bool(et.frag_impact_detonate),
    )
    outs = pl.pallas_call(
        _make_spawn_prep_kernel(spawn_cfg, load_fn=load_fn, store_fn=store_fn),
        out_shape=(
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad * k_ord, 3), jnp.float32),
            jax.ShapeDtypeStruct((b_pad * k_ord, 3), jnp.float32),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.int8),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.int16),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.int16),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.int16),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.int16),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad, num_agents), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad, num_agents), jnp.int8),
            jax.ShapeDtypeStruct((b_pad, num_agents), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad, num_agents), jnp.int8),
            jax.ShapeDtypeStruct((b_pad, num_agents), jnp.int16),
            jax.ShapeDtypeStruct((b_pad, num_agents), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad,), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad,), jnp.uint8),
        ),
        grid=(b_blocks,),
        interpret=interpret,
        compiler_params=cparams,
        name="explosives_spawn_prep_pallas",
    )(
        world.ordnance_active.astype(jnp.uint8),
        world.ordnance_pos.astype(jnp.float32).reshape(total_slots, 3),
        world.ordnance_vel.astype(jnp.float32).reshape(total_slots, 3),
        world.ordnance_kind.astype(jnp.int8),
        world.ordnance_fuse.astype(jnp.int16),
        world.ordnance_owner.astype(jnp.int16),
        world.ordnance_impact_detonate.astype(jnp.uint8),
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.vel.astype(jnp.float32).reshape(total_agents, 3),
        agents.yaw.astype(jnp.float32),
        agents.pitch.astype(jnp.float32),
        agents.stance.astype(jnp.int8),
        agents.motor.eye_height.astype(jnp.float32),
        agents.motor.lean_offsets.astype(jnp.float32).reshape(total_agents, 3),
        ag_flags_u8,
        imm_u8,
        agents.frag_stock.astype(jnp.int16),
        ord_stock_2d,
        pick_stock_2d,
        agents.weapon.underbarrel_kind.astype(jnp.int8),
        agents.weapon.underbarrel_ammo.astype(jnp.int16),
        agents.throw_busy_timer.astype(jnp.float32),
        agents.cooking_kind.astype(jnp.int8),
        agents.cooking_hold_ticks.astype(jnp.int16),
        action.throw_kind.astype(jnp.int8),
        action.throw_vel.astype(jnp.float32).reshape(total_agents, 3),
        d_yaw_sp,
        d_pitch_sp,
        d_yaw_fl,
        d_pitch_fl,
        et.fuse_ticks.astype(jnp.int16),
        et_scalars,
    )
    return (
        outs[0][:batch_size],
        outs[1][:total_slots],
        outs[2][:total_slots],
        outs[3][:batch_size],
        outs[5][:batch_size],
        outs[6][:batch_size],
        outs[7][:batch_size],
        outs[8][:batch_size],
        outs[9][:batch_size],
        outs[10][:batch_size],
        outs[11][:batch_size],
        outs[12][:batch_size],
        outs[13][:batch_size],
        outs[14][:batch_size],
        outs[15][:batch_size],
        outs[16][:batch_size],
        outs[17][:batch_size] != jnp.uint8(0),
        outs[18][:batch_size],
        outs[19][:batch_size],
    )


def _launch_ballistics(
    spawn_out: tuple[jax.Array, ...],
    agents: AgentState,
    world: WorldDynamicState,
    *,
    et: Any,
    et_scalars: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    bvh_info: tuple[bool, int, tuple[jax.Array, ...]],
    triton_ops: tuple[Any, Any, Any, Any, bool],
) -> tuple[Any, ...]:
    """Launch Kernel 2 (fused multi-substep ballistics)."""
    load_fn, store_fn, cparams, cparams_bvh, interpret = triton_ops
    has_bvh, num_bvh_nodes, bvh_bufs = bvh_info
    (
        sp_ord_act,
        sp_ord_pos,
        sp_ord_vel,
        sp_ord_kind,
        sp_ord_owner,
        sp_ord_imp,
        just_sp,
        _,
        _,
        prior_ticks,
        stick_u8,
    ) = spawn_out[:11]
    batch_size, num_agents = agents.alive.shape
    k_ord = int(sp_ord_act.shape[1])
    total_slots, total_agents = batch_size * k_ord, batch_size * num_agents
    slot_blocks = (total_slots + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    slots_pad = slot_blocks * PALLAS_BLOCK_SIZE

    grid_mode, grid_batched, grid_layers, grid_w, grid_h, grid_2d = (
        (0, False, 1, 1, 1, jnp.zeros((1, 1), dtype=jnp.float32))
        if has_bvh
        else _prepare_fallback_grid(tables.hull_grid, tables.hull_sdf_stand)
    )
    wall_bounds_f32 = (
        et.wall_bounds.astype(jnp.float32) if et.wall_bounds is not None else jnp.zeros((4,), dtype=jnp.float32)
    )
    if tables.breakable_bounds is not None:
        brk_bounds_b, brk_kind_b, brk_intact_b = active_breakable_blocks(world, tables, batch_size)
        k_brk = int(brk_bounds_b.shape[1])
        brk_batched = tables.breakable_bounds.ndim == 3
        brk_bounds_flat = (
            brk_bounds_b.astype(jnp.float32).reshape(batch_size * k_brk, 6)
            if brk_batched
            else resolve_breakable_tables(tables, 1)[0][0].astype(jnp.float32)
        )
        brk_win_u8 = (brk_intact_b & (brk_kind_b == jnp.int8(BREAKABLE_WINDOW))).astype(jnp.uint8)
        has_brk = True
    else:
        k_brk, brk_batched, has_brk = 1, False, False
        brk_bounds_flat = jnp.zeros((1, 6), dtype=jnp.float32)
        brk_win_u8 = jnp.zeros((batch_size, 1), dtype=jnp.uint8)

    bal_cfg = _BallisticsCfg(
        batch_size=batch_size,
        num_agents=num_agents,
        k_ord=k_ord,
        dt=float(config.dt),
        substeps=int(config.max_bounce_substeps),
        has_bvh=has_bvh,
        num_bvh_nodes=num_bvh_nodes,
        has_wall_bounds=et.wall_bounds is not None,
        grid_mode=grid_mode,
        grid_batched=grid_batched,
        grid_layers=grid_layers,
        grid_w=grid_w,
        grid_h=grid_h,
        et_incendiary_impact=bool(et.incendiary_impact_detonate),
        has_breakables=has_brk,
        breakables_batched=brk_batched,
        k_brk=k_brk,
    )
    outs = pl.pallas_call(
        _make_ballistics_kernel(bal_cfg, load_fn=load_fn, store_fn=store_fn),
        out_shape=(
            jax.ShapeDtypeStruct((slots_pad, 3), jnp.float32),
            jax.ShapeDtypeStruct((slots_pad, 3), jnp.float32),
            jax.ShapeDtypeStruct((slots_pad,), jnp.uint8),
            jax.ShapeDtypeStruct((slots_pad,), jnp.float32),
            jax.ShapeDtypeStruct((slots_pad,), jnp.float32),
            jax.ShapeDtypeStruct((slots_pad,), jnp.uint8),
            jax.ShapeDtypeStruct((slots_pad,), jnp.int32),
            jax.ShapeDtypeStruct((slots_pad,), jnp.float32),
            jax.ShapeDtypeStruct((slots_pad, k_brk), jnp.uint8),
        ),
        grid=(slot_blocks,),
        interpret=interpret,
        compiler_params=cparams_bvh if has_bvh else cparams,
        name="explosives_ballistics_pallas",
    )(
        sp_ord_act.reshape(total_slots),
        sp_ord_pos,
        sp_ord_vel,
        sp_ord_kind.reshape(total_slots),
        sp_ord_owner.reshape(total_slots),
        sp_ord_imp.reshape(total_slots),
        just_sp.reshape(total_slots),
        prior_ticks.reshape(total_slots),
        stick_u8.reshape(total_slots),
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.stance.astype(jnp.int8).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        (agents.active_mask & agents.alive).astype(jnp.uint8).reshape(total_agents),
        *bvh_bufs,
        grid_2d,
        wall_bounds_f32,
        brk_bounds_flat,
        brk_win_u8,
        et_scalars,
    )
    broken_windows = (
        jnp.any(outs[8][:total_slots].reshape(batch_size, k_ord, k_brk) != jnp.uint8(0), axis=1) if has_brk else None
    )
    return (
        outs[0][:total_slots],
        outs[1][:total_slots],
        outs[2][:total_slots].reshape(batch_size, k_ord),
        outs[3][:total_slots].reshape(batch_size, k_ord),
        outs[4][:total_slots].reshape(batch_size, k_ord),
        outs[5][:total_slots].reshape(batch_size, k_ord),
        outs[6][:total_slots].reshape(batch_size, k_ord),
        outs[7][:total_slots].reshape(batch_size, k_ord),
        broken_windows,
    )


def _launch_detonate_world(
    spawn_out: tuple[jax.Array, ...],
    bal_out: tuple[Any, ...],
    agents: AgentState,
    world: WorldDynamicState,
    action: Any,
    *,
    et: Any,
    et_scalars: jax.Array,
    tables: SimStaticTables,
    stage_idx: jax.Array | None,
    triton_ops: tuple[Any, Any, Any, bool],
) -> tuple[WorldDynamicState, jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array, jax.Array, jax.Array]:
    """Launch Kernel 3 (detonation masks, cache damage, clouds, breakable damage)."""
    load_fn, store_fn, cparams, interpret = triton_ops
    batch_size, num_agents = agents.alive.shape
    k_ord, k_smk, k_fir = (
        int(world.ordnance_active.shape[1]),
        int(world.smoke_active.shape[1]),
        int(world.fire_active.shape[1]),
    )
    b_blocks = (batch_size + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    b_pad = b_blocks * PALLAS_BLOCK_SIZE

    has_cache, cache_batched, cache_pos_arr = _prepare_cache_pos(et, tables, stage_idx, batch_size)
    if tables.breakable_bounds is not None:
        brk_bounds_b, _, brk_intact_b = active_breakable_blocks(world, tables, batch_size)
        k_brk = int(brk_bounds_b.shape[1])
        brk_batched = tables.breakable_bounds.ndim == 3
        brk_bounds_flat = (
            brk_bounds_b.astype(jnp.float32).reshape(batch_size * k_brk, 6)
            if brk_batched
            else resolve_breakable_tables(tables, 1)[0][0].astype(jnp.float32)
        )
        brk_intact_u8 = brk_intact_b.astype(jnp.uint8)
        has_brk = True
    else:
        k_brk, brk_batched, has_brk = 1, False, False
        brk_bounds_flat = jnp.zeros((1, 6), dtype=jnp.float32)
        brk_intact_u8 = jnp.zeros((batch_size, 1), dtype=jnp.uint8)

    wdet_cfg = _WorldDetCfg(
        batch_size=batch_size,
        num_agents=num_agents,
        k_ord=k_ord,
        k_smk=k_smk,
        k_fir=k_fir,
        k_brk=k_brk,
        rad_len=int(et.blast_radius.shape[0]),
        dmg_len=int(et.blast_damage.shape[0]),
        use_gl_arming_ticks=et.gl_arming_ticks is not None,
        et_incendiary_impact=bool(et.incendiary_impact_detonate),
        has_cache_pos=has_cache,
        cache_batched=cache_batched,
        has_breakables=has_brk,
        breakables_batched=brk_batched,
    )
    outs = pl.pallas_call(
        _make_detonate_world_kernel(wdet_cfg, load_fn=load_fn, store_fn=store_fn),
        out_shape=(
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.int16),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad, k_ord), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad, k_smk), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad * k_smk, 3), jnp.float32),
            jax.ShapeDtypeStruct((b_pad, k_smk), jnp.int16),
            jax.ShapeDtypeStruct((b_pad, k_fir), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad * k_fir, 3), jnp.float32),
            jax.ShapeDtypeStruct((b_pad, k_fir), jnp.int16),
            jax.ShapeDtypeStruct((b_pad,), jnp.float32),
            jax.ShapeDtypeStruct((b_pad, k_brk), jnp.float32),
            jax.ShapeDtypeStruct((b_pad,), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad,), jnp.uint8),
            jax.ShapeDtypeStruct((b_pad,), jnp.uint8),
        ),
        grid=(b_blocks,),
        interpret=interpret,
        compiler_params=cparams,
        name="explosives_detonate_world_pallas",
    )(
        spawn_out[17],
        spawn_out[0],
        bal_out[0],
        spawn_out[3],
        spawn_out[8],
        spawn_out[4],
        spawn_out[5],
        spawn_out[7],
        bal_out[2],
        bal_out[3],
        bal_out[4],
        (agents.active_mask & agents.alive & action.detonate_c4).astype(jnp.uint8),
        agents.team.astype(jnp.int8),
        world.smoke_active.astype(jnp.uint8),
        world.smoke_pos.astype(jnp.float32).reshape(batch_size * k_smk, 3),
        world.smoke_ttl.astype(jnp.int16),
        world.fire_active.astype(jnp.uint8),
        world.fire_pos.astype(jnp.float32).reshape(batch_size * k_fir, 3),
        world.fire_ttl.astype(jnp.int16),
        cache_pos_arr,
        brk_bounds_flat,
        brk_intact_u8,
        et.blast_radius.astype(jnp.float32),
        et.blast_damage.astype(jnp.float32),
        et_scalars,
    )
    new_world = world._replace(
        ordnance_active=outs[0][:batch_size] != jnp.uint8(0),
        ordnance_pos=bal_out[0].reshape(batch_size, k_ord, 3),
        ordnance_vel=bal_out[1].reshape(batch_size, k_ord, 3),
        ordnance_kind=spawn_out[3],
        ordnance_fuse=outs[1][:batch_size],
        ordnance_owner=spawn_out[4],
        ordnance_impact_detonate=outs[2][:batch_size] != jnp.uint8(0),
        smoke_active=outs[5][:batch_size] != jnp.uint8(0),
        smoke_pos=outs[6][: batch_size * k_smk].reshape(batch_size, k_smk, 3),
        smoke_ttl=outs[7][:batch_size],
        fire_active=outs[8][:batch_size] != jnp.uint8(0),
        fire_pos=outs[9][: batch_size * k_fir].reshape(batch_size, k_fir, 3),
        fire_ttl=outs[10][:batch_size],
    )
    brk_dmg_out: jax.Array | None = None
    if has_brk:
        brk_dmg_out = outs[12][:batch_size]
        broken_windows = bal_out[8]
        if broken_windows is not None:
            glass_shatter = jnp.where(
                broken_windows,
                jnp.maximum(world.breakable_hp.astype(jnp.float32), jnp.float32(DEFAULT_BREAKABLE_WINDOW_HP)),
                jnp.float32(0.0),
            )
            brk_dmg_out = (brk_dmg_out + glass_shatter).astype(jnp.float32)
    return (
        new_world,
        outs[3][:batch_size],
        outs[4][:batch_size],
        outs[11][:batch_size],
        brk_dmg_out,
        outs[13][:batch_size],
        outs[14][:batch_size],
        outs[15][:batch_size],
    )


def _launch_agent_effects_and_attribute(
    spawn_out: tuple[jax.Array, ...],
    bal_out: tuple[jax.Array, ...],
    wdet_out: tuple[Any, ...],
    agents: AgentState,
    perception: PerceptionState,
    *,
    et: Any,
    et_scalars: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    decay_timers: bool,
    stage_idx: jax.Array | None,
    pickups: PickupState | None,
    ord_stock_2d: jax.Array,
    pick_stock_2d: jax.Array,
    bvh_info: tuple[bool, int, tuple[jax.Array, ...]],
    triton_ops: tuple[Any, Any, Any, Any, bool],
) -> tuple[
    AgentState, PerceptionState, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, PickupState | None, jax.Array
]:
    """Launch Kernel 4 (agent effects) and Kernel 5 (owner attribution)."""
    load_fn, store_fn, cparams, cparams_bvh, interpret = triton_ops
    has_bvh, num_bvh_nodes, bvh_bufs = bvh_info
    new_world, det_u8, gl_unarm_u8, _, _, lane_any_det, lane_any_unarm, lane_any_fire = wdet_out
    sp_kind = spawn_out[3]
    is_hand_non_c4 = (
        (sp_kind == jnp.int8(_ORD_FRAG))
        | (sp_kind == jnp.int8(_ORD_SMOKE))
        | (sp_kind == jnp.int8(_ORD_FLASH))
        | (sp_kind == jnp.int8(_ORD_INCENDIARY))
    )
    direct_u8 = ((gl_unarm_u8 != jnp.uint8(0)) | (is_hand_non_c4 & (bal_out[5] != jnp.uint8(0)))).astype(jnp.uint8)
    lane_any_direct = ((lane_any_unarm != jnp.uint8(0)) | jnp.any(direct_u8 != jnp.uint8(0), axis=1)).astype(jnp.uint8)
    batch_size, num_agents = agents.alive.shape
    k_ord, k_fir = int(new_world.ordnance_active.shape[1]), int(new_world.fire_active.shape[1])
    total_agents = batch_size * num_agents
    ag_blocks = (total_agents + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    ag_pad = ag_blocks * PALLAS_BLOCK_SIZE

    has_sp_zones, sp_zones_2d = _prepare_spawn_zones(tables, stage_idx, batch_size)
    use_sight = (not has_bvh) and bool(et.use_sight_cover)
    sight_2d = (
        perception.sight_matrix.astype(jnp.uint8).reshape(total_agents, num_agents)
        if use_sight
        else jnp.zeros((1, 1), dtype=jnp.uint8)
    )
    eff_cfg = _AgentEffCfg(
        batch_size=batch_size,
        num_agents=num_agents,
        k_ord=k_ord,
        k_fir=k_fir,
        rad_len=int(et.blast_radius.shape[0]),
        dmg_len=int(et.blast_damage.shape[0]),
        dt=float(config.dt),
        decay_timers=decay_timers,
        has_bvh=has_bvh,
        num_bvh_nodes=num_bvh_nodes,
        use_sight_cover=use_sight,
        has_spawn_zones=has_sp_zones,
        has_pickups=pickups is not None,
    )
    e_out = pl.pallas_call(
        _make_agent_effects_kernel(eff_cfg, load_fn=load_fn, store_fn=store_fn),
        out_shape=(
            jax.ShapeDtypeStruct((ag_pad,), jnp.float32),
            jax.ShapeDtypeStruct((ag_pad,), jnp.uint8),
            jax.ShapeDtypeStruct((ag_pad,), jnp.float32),
            jax.ShapeDtypeStruct((ag_pad,), jnp.int16),
            jax.ShapeDtypeStruct((ag_pad, _NUM_ORD_KINDS), jnp.int16),
            jax.ShapeDtypeStruct((ag_pad, _NUM_ORD_KINDS), jnp.int16),
            jax.ShapeDtypeStruct((ag_pad,), jnp.int16),
            jax.ShapeDtypeStruct((ag_pad,), jnp.float32),
            jax.ShapeDtypeStruct((ag_pad,), jnp.int8),
            jax.ShapeDtypeStruct((ag_pad,), jnp.int16),
            jax.ShapeDtypeStruct((ag_pad,), jnp.int16),
            jax.ShapeDtypeStruct((ag_pad,), jnp.float32),
            jax.ShapeDtypeStruct((ag_pad,), jnp.float32),
            jax.ShapeDtypeStruct((ag_pad,), jnp.float32),
            jax.ShapeDtypeStruct((ag_pad,), jnp.int16),
            jax.ShapeDtypeStruct((ag_pad, num_agents), jnp.float32),
        ),
        grid=(ag_blocks,),
        interpret=interpret,
        compiler_params=cparams_bvh if has_bvh else cparams,
        name="explosives_agent_effects_pallas",
    )(
        lane_any_det,
        lane_any_direct,
        lane_any_fire,
        spawn_out[18],
        det_u8,
        direct_u8,
        bal_out[5],
        bal_out[6],
        bal_out[7],
        bal_out[0],
        spawn_out[3],
        spawn_out[4],
        new_world.fire_active.astype(jnp.uint8),
        new_world.fire_pos.astype(jnp.float32).reshape(batch_size * k_fir, 3),
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.yaw.astype(jnp.float32).reshape(total_agents),
        agents.stance.astype(jnp.int8).reshape(total_agents),
        agents.motor.eye_height.astype(jnp.float32).reshape(total_agents),
        agents.motor.lean_offsets.astype(jnp.float32).reshape(total_agents, 3),
        agents.health.astype(jnp.float32).reshape(total_agents),
        agents.active_mask.astype(jnp.uint8).reshape(total_agents),
        agents.alive.astype(jnp.uint8).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        agents.frag_stock.astype(jnp.int16).reshape(total_agents),
        ord_stock_2d,
        pick_stock_2d,
        agents.weapon.underbarrel_kind.astype(jnp.int8).reshape(total_agents),
        agents.weapon.underbarrel_ammo.astype(jnp.int16).reshape(total_agents),
        agents.throw_busy_timer.astype(jnp.float32).reshape(total_agents),
        spawn_out[11].reshape(total_agents),
        spawn_out[12].reshape(total_agents),
        spawn_out[13].reshape(total_agents),
        perception.blind_ticks.astype(jnp.int16).reshape(total_agents),
        perception.deaf_ticks.astype(jnp.int16).reshape(total_agents),
        perception.suppression.astype(jnp.float32).reshape(total_agents),
        perception.suppression_hold_timer.astype(jnp.float32).reshape(total_agents),
        perception.deaf_hearing_scale.astype(jnp.float32).reshape(total_agents),
        sight_2d,
        *bvh_bufs,
        sp_zones_2d,
        et.blast_radius.astype(jnp.float32),
        et.blast_damage.astype(jnp.float32),
        et_scalars,
    )
    dmg_dealt_p, team_dmg_p, kills_p, team_kills_p = pl.pallas_call(
        _make_attribute_kernel(batch_size, num_agents, load_fn=load_fn, store_fn=store_fn),
        out_shape=(
            jax.ShapeDtypeStruct((ag_pad,), jnp.float32),
            jax.ShapeDtypeStruct((ag_pad,), jnp.float32),
            jax.ShapeDtypeStruct((ag_pad,), jnp.int32),
            jax.ShapeDtypeStruct((ag_pad,), jnp.int32),
        ),
        grid=(ag_blocks,),
        interpret=interpret,
        compiler_params=cparams,
        name="explosives_attribute_pallas",
    )(
        lane_any_det,
        lane_any_direct,
        agents.team.astype(jnp.int8).reshape(total_agents),
        e_out[14][:total_agents],
        e_out[15][:total_agents],
    )

    new_pickups = (
        pickups._replace(grenade_stock=e_out[5][:total_agents].reshape(batch_size, num_agents, _NUM_ORD_KINDS))
        if pickups is not None
        else None
    )
    new_agents = agents._replace(
        health=e_out[0][:total_agents].reshape(batch_size, num_agents),
        alive=(e_out[1][:total_agents] != jnp.uint8(0)).reshape(batch_size, num_agents),
        weapon=agents.weapon._replace(underbarrel_ammo=e_out[6][:total_agents].reshape(batch_size, num_agents)),
        frag_stock=e_out[3][:total_agents].reshape(batch_size, num_agents),
        ordnance_stock=e_out[4][:total_agents].reshape(batch_size, num_agents, _NUM_ORD_KINDS),
        throw_busy_timer=e_out[7][:total_agents].reshape(batch_size, num_agents),
        cooking_kind=spawn_out[14],
        cooking_hold_ticks=spawn_out[15],
        cooking_underhand=spawn_out[16],
    )
    new_perception = perception._replace(
        blind_ticks=e_out[9][:total_agents].reshape(batch_size, num_agents),
        deaf_ticks=e_out[10][:total_agents].reshape(batch_size, num_agents),
        suppression=e_out[11][:total_agents].reshape(batch_size, num_agents),
        suppression_hold_timer=e_out[12][:total_agents].reshape(batch_size, num_agents),
        deaf_hearing_scale=e_out[13][:total_agents].reshape(batch_size, num_agents),
    )
    return (
        new_agents,
        new_perception,
        e_out[2][:total_agents].reshape(batch_size, num_agents),
        dmg_dealt_p[:total_agents].reshape(batch_size, num_agents),
        team_dmg_p[:total_agents].reshape(batch_size, num_agents),
        kills_p[:total_agents].reshape(batch_size, num_agents),
        team_kills_p[:total_agents].reshape(batch_size, num_agents),
        new_pickups,
        e_out[8][:total_agents].reshape(batch_size, num_agents),
    )


def step_explosives_pallas(  # noqa: PLR0917
    key: jax.Array,
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    action: Any,
    et: Any,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decay_timers: bool = True,
    stage_idx: jax.Array | None = None,
    attacking_team: int | None = None,
    pickups: PickupState | None = None,
    enforce_all_stocks: bool = False,
    interpret: bool = False,
) -> tuple[
    AgentState,
    PerceptionState,
    WorldDynamicState,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array | None,
    PickupState | None,
    jax.Array,
]:
    """Execute ``step_explosives`` via 5 fused Pallas-Triton kernels with per-block early-out."""
    batch_size, num_agents = agents.alive.shape
    total_agents = batch_size * num_agents
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn, store_fn = triton_mod.load, triton_mod.store
    cparams = _compiler_params(interpret=interpret)
    cparams_bvh = _compiler_params(interpret=interpret, num_warps=1)

    att_team = et.attacking_team if attacking_team is None else jnp.asarray(attacking_team, dtype=jnp.int8)
    et_scalars = _pack_et_scalars(et, att_team)
    bvh_info = _prepare_bvh_buffers(tables.sight_bvh)
    ord_stock_2d = agents.ordnance_stock.astype(jnp.int16).reshape(total_agents, _NUM_ORD_KINDS)
    pick_stock_2d = (
        pickups.grenade_stock.astype(jnp.int16).reshape(total_agents, _NUM_ORD_KINDS)
        if pickups is not None
        else jnp.zeros((total_agents, _NUM_ORD_KINDS), dtype=jnp.int16)
    )

    spawn_out = _launch_spawn_prep(
        key,
        agents,
        world,
        action,
        et=et,
        et_scalars=et_scalars,
        config=config,
        pickups=pickups,
        enforce_all_stocks=enforce_all_stocks,
        ord_stock_2d=ord_stock_2d,
        pick_stock_2d=pick_stock_2d,
        triton_ops=(load_fn, store_fn, cparams, interpret),
    )
    bal_out = _launch_ballistics(
        spawn_out,
        agents,
        world,
        et=et,
        et_scalars=et_scalars,
        tables=tables,
        config=config,
        bvh_info=bvh_info,
        triton_ops=(load_fn, store_fn, cparams, cparams_bvh, interpret),
    )
    wdet_out = _launch_detonate_world(
        spawn_out,
        bal_out,
        agents,
        world,
        action,
        et=et,
        et_scalars=et_scalars,
        tables=tables,
        stage_idx=stage_idx,
        triton_ops=(load_fn, store_fn, cparams, interpret),
    )
    ag_out = _launch_agent_effects_and_attribute(
        spawn_out,
        bal_out,
        wdet_out,
        agents,
        perception,
        et=et,
        et_scalars=et_scalars,
        tables=tables,
        config=config,
        decay_timers=decay_timers,
        stage_idx=stage_idx,
        pickups=pickups,
        ord_stock_2d=ord_stock_2d,
        pick_stock_2d=pick_stock_2d,
        bvh_info=bvh_info,
        triton_ops=(load_fn, store_fn, cparams, cparams_bvh, interpret),
    )
    return (
        ag_out[0],
        ag_out[1],
        wdet_out[0],
        ag_out[2],
        wdet_out[3],
        ag_out[3],
        ag_out[4],
        ag_out[5],
        ag_out[6],
        wdet_out[4],
        ag_out[7],
        ag_out[8],
    )


__all__ = [
    "resolve_explosives_use_pallas",
    "step_explosives_pallas",
]
