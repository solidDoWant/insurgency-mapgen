"""Fused Pallas-Triton GPU kernels for ``mapgen.sim.core.ballistics`` with CPU interpret support.

Accelerates ``step_ballistics`` by eliminating ~40+ tiny per-tick XLA launches and
avoiding HBM materialization of ``[B, A, A, 3]``, ``[B, A, A, 4]``, and ``[B, A, A, D]``
intermediate tensors:

- ``ballistics_weapon_lifecycle_pallas``: fuses slot swapping, spare-magazine reload
  completion/start, sights, bipod, weapon-lowering gating, fire cooldown, knife melee
  windup/cooldown, recoil/spread recovery, shot recoil kick, view-kick yaw/pitch wrap,
  and eye/forward/shot-direction vector computation into a single kernel launch.
- ``ballistics_pairwise_select_pallas``: scans ``j in 0..A-1`` in registers with
  per-block early-out for non-firing/non-melee blocks to evaluate all 4 stance body
  cylinders (including lean and crouch-ADS head shifts), select the nearest body hit,
  mark near-miss suppression candidates, and select the nearest unobstructed melee target.
- ``ballistics_shooter_damage_pallas``: computes per-shooter bullet damage (falloff,
  hitgroup, armour, single-ray closed-door/intact-crate attenuation, friendly-fire/spawn
  scaling), knife front/backstab damage, and nearest intact breakable hit.
- ``ballistics_victim_accumulate_pallas``: accumulates per-agent damage taken, health,
  deaths, best killer, enemy/team damage dealt, and suppression from compact ``[B, A]``
  per-shooter hit records without materializing a ``[B, A, A]`` damage matrix.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.doors import (
    active_breakable_blocks,
    active_door_blocks,
    resolve_breakable_tables,
    resolve_door_tables,
)
from mapgen.sim.core.movement import CRAWL_LOWER_SECONDS, MAX_VIEW_PITCH
from mapgen.sim.core.movement_pallas import _any_lane_triton, _compiler_params
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    CLOSED_DOOR_DAMAGE_SCALE,
    INTACT_CRATE_DAMAGE_SCALE,
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_NONE,
    WEAPON_SLOT_KNIFE,
    AgentState,
    SimConfig,
    SimStaticTables,
    WeaponSubState,
    WorldDynamicState,
)
from mapgen.sim.hullfield import STANCE_HEIGHTS
from mapgen.sim.jaxsuppression import MAX_LEVEL, NEAR_MISS_RADIUS

BALLISTICS_PALLAS_BLOCK_SIZE: Final[int] = 64

_GROUP_CHEST: Final[int] = 0
_GROUP_HEAD: Final[int] = 1
_GROUP_LIMB: Final[int] = 2

_RELOAD_NONE: Final[int] = 0
_RELOAD_TACTICAL: Final[int] = 1
_RELOAD_DRY: Final[int] = 2

_DEFAULT_EYE_STAND: Final[float] = 64.0
_DEFAULT_EYE_CROUCH: Final[float] = 44.0
_DEFAULT_EYE_PRONE: Final[float] = 18.0
_BODY_HEIGHT_STAND: Final[float] = float(STANCE_HEIGHTS[0])
_BODY_HEIGHT_CROUCH: Final[float] = float(STANCE_HEIGHTS[1])
_BODY_HEIGHT_PRONE: Final[float] = float(STANCE_HEIGHTS[2])

_CROUCH_ADS_HEAD_Z_LO: Final[float] = 52.0
_CROUCH_ADS_HEAD_Z_HI: Final[float] = 61.0

_ADS_RECOIL_SCALE: Final[float] = 0.45
_CROUCH_RECOIL_SCALE: Final[float] = 0.75
_PRONE_RECOIL_SCALE: Final[float] = 0.40
_BIPOD_RECOIL_SCALE: Final[float] = 0.35
_BIPOD_SPREAD_SCALE: Final[float] = 0.35
_DEFAULT_RECOIL_MAX_SCALE: Final[float] = 2.0
_RECOIL_MOVE_FULL_SPEED: Final[float] = 180.0
_RECOIL_LEAN_DEAD: Final[float] = 0.01
_RECOIL_LEAN_GAIN: Final[float] = 1.0101
_MAX_BALLISTIC_RANGE: Final[float] = 4096.0
_PRONE_FLOOR_BLOCK_PITCH_DEG: Final[float] = -38.0
_PARALLEL_EPS: Final[float] = 1e-6

_KNIFE_WINDUP_SECONDS: Final[float] = 0.19
_KNIFE_COOLDOWN_SECONDS: Final[float] = 0.875
_KNIFE_DRAW_TIME: Final[float] = 1.10
_KNIFE_STAND_REACH_OFFSET: Final[float] = 4.0
_KNIFE_CROUCH_ON_STAND_REACH_OFFSET: Final[float] = 16.0
_KNIFE_PRONE_REACH_OFFSET: Final[float] = 10.0
_KNIFE_HIT_CONE_HALF_DEG: Final[float] = 40.0

_LC1_VALID_ALIVE: Final[int] = 1
_LC1_ON_GROUND: Final[int] = 2
_LC1_ON_LADDER: Final[int] = 4
_LC1_HANDS_BUSY: Final[int] = 8
_LC1_HAS_MELEE: Final[int] = 16
_LC1_BARREL_BLOCKED: Final[int] = 32
_LC1_BIPOD_DEPLOYED: Final[int] = 64
_LC1_ACT_FIRE: Final[int] = 128

_LC2_ACT_RELOAD: Final[int] = 1
_LC2_ACT_SIGHTS: Final[int] = 2
_LC2_IS_VIEW_KICK: Final[int] = 4

_WF_CLOSED_BOLT: Final[int] = 1
_WF_SINGLE_ROUND: Final[int] = 2
_WF_RELOAD_CRAWL: Final[int] = 4
_WF_RELOAD_SPRINT: Final[int] = 8
_WF_RELOAD_JUMP: Final[int] = 16

_LCO_BIPOD: Final[int] = 1
_LCO_TRIGGER: Final[int] = 2
_LCO_FIRED: Final[int] = 4
_LCO_MELEE_STRUCK: Final[int] = 8


@dataclass(frozen=True, slots=True)
class _LifecycleCfg:
    total_agents: int
    padded_total: int
    num_weapons: int
    num_slots: int
    max_mags: int
    has_slot_table: bool
    has_recoil_aim_punch: bool
    enable_sights: bool
    enable_bipod: bool
    enable_weapon_lowering: bool


@dataclass(frozen=True, slots=True)
class _DynamicObstPack:
    num_doors: int
    doors_batched: bool
    door_bounds: jax.Array
    door_blocking: jax.Array
    num_breakables: int
    breakables_batched: bool
    brk_bounds: jax.Array
    brk_kind: jax.Array
    brk_intact: jax.Array


@dataclass(frozen=True, slots=True)
class _PairwiseCfg:
    total_agents: int
    num_agents: int
    padded_total: int
    num_doors: int
    doors_batched: bool
    num_breakables: int
    breakables_batched: bool


@dataclass(frozen=True, slots=True)
class _ShooterDmgCfg:
    total_agents: int
    num_agents: int
    num_weapons: int
    has_agent_armour: bool
    num_doors: int
    doors_batched: bool
    num_breakables: int
    breakables_batched: bool
    attacking_team: int


def supports_pallas_ballistics(tables: SimStaticTables | None) -> bool:
    """Return ``True`` when ``tables`` carries a non-empty ``sight_bvh`` for fused ballistics kernels."""
    return tables is not None and tables.sight_bvh is not None and int(tables.sight_bvh.bmin.shape[0]) > 0


def resolve_ballistics_use_pallas(
    tables: SimStaticTables | None,
    *,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> bool:
    """Resolve Pallas dispatch for ``step_ballistics`` with strict erroring on explicit ``use_pallas=True``."""
    supported = supports_pallas_ballistics(tables)
    if use_pallas is False:
        return False
    if use_pallas is True or pallas_interpret:
        if not supported:
            raise ValueError("use_pallas=True requires SimStaticTables with a non-empty sight_bvh.")
        if not pallas_interpret and not pallas_triton_available():
            raise ValueError(
                "use_pallas=True requested on a backend without Pallas-Triton GPU support "
                "(pass pallas_interpret=True to run in CPU interpret mode)."
            )
        return True
    return supported and (not bool(jax.config.jax_disable_jit)) and pallas_triton_available()


def _prepare_ballistics_obstacles(
    tables: SimStaticTables | None,
    world: WorldDynamicState | None,
    batch_size: int,
) -> _DynamicObstPack:
    """Normalize optional doors and breakables (including kind) into flat GPU-friendly buffers."""
    dummy_bounds = jnp.zeros((1, 6), dtype=jnp.float32)
    dummy_flags = jnp.zeros((batch_size, 1), dtype=jnp.uint8)
    dummy_kind = jnp.zeros((1,), dtype=jnp.int8)

    if tables is not None and world is not None and tables.door_bounds is not None:
        door_bounds_b, door_blocking_b = active_door_blocks(world, tables, batch_size)
        num_doors = int(door_bounds_b.shape[1])
        doors_batched = tables.door_bounds.ndim == 3
        if doors_batched:
            door_bounds_flat = door_bounds_b.astype(jnp.float32).reshape(batch_size * num_doors, 6)
        else:
            raw_b, _ = resolve_door_tables(tables, 1)
            door_bounds_flat = raw_b[0].astype(jnp.float32)
        door_blocking_u8 = door_blocking_b.astype(jnp.uint8)
    else:
        num_doors, doors_batched = 0, False
        door_bounds_flat, door_blocking_u8 = dummy_bounds, dummy_flags

    if tables is not None and world is not None and tables.breakable_bounds is not None:
        brk_bounds_b, brk_kind_b, brk_intact_b = active_breakable_blocks(world, tables, batch_size)
        num_breakables = int(brk_bounds_b.shape[1])
        breakables_batched = tables.breakable_bounds.ndim == 3
        if breakables_batched:
            brk_bounds_flat = brk_bounds_b.astype(jnp.float32).reshape(batch_size * num_breakables, 6)
            brk_kind_flat = brk_kind_b.astype(jnp.int8).reshape(batch_size * num_breakables)
        else:
            raw_k, raw_kind, _ = resolve_breakable_tables(tables, 1)
            brk_bounds_flat, brk_kind_flat = raw_k[0].astype(jnp.float32), raw_kind[0].astype(jnp.int8)
        brk_intact_u8 = brk_intact_b.astype(jnp.uint8)
    else:
        num_breakables, breakables_batched = 0, False
        brk_bounds_flat, brk_kind_flat, brk_intact_u8 = dummy_bounds, dummy_kind, dummy_flags

    return _DynamicObstPack(
        num_doors=num_doors,
        doors_batched=doors_batched,
        door_bounds=door_bounds_flat,
        door_blocking=door_blocking_u8,
        num_breakables=num_breakables,
        breakables_batched=breakables_batched,
        brk_bounds=brk_bounds_flat,
        brk_kind=brk_kind_flat,
        brk_intact=brk_intact_u8,
    )


def _pack_weapon_lifecycle_tables(wt: Any) -> tuple[jax.Array, jax.Array]:
    """Pack per-weapon float32 and int32 lifecycle columns into 2 compact ``[W, *]`` arrays."""
    num_w = int(wt.clip_size.shape[0])

    def _col(arr: jax.Array | None, default: float) -> jax.Array:
        return jnp.full((num_w,), default, dtype=jnp.float32) if arr is None else arr.astype(jnp.float32)

    wpn_f32 = jnp.stack(
        [
            wt.fire_interval.astype(jnp.float32),
            wt.reload_time_tactical.astype(jnp.float32),
            wt.reload_time_dry.astype(jnp.float32),
            wt.draw_time.astype(jnp.float32),
            wt.sights_time.astype(jnp.float32),
            wt.recoil_pitch_per_shot.astype(jnp.float32),
            wt.recoil_yaw_per_shot.astype(jnp.float32),
            wt.recoil_recover_rate.astype(jnp.float32),
            wt.spread_hip.astype(jnp.float32),
            wt.spread_ads.astype(jnp.float32),
            wt.spread_per_shot.astype(jnp.float32),
            wt.spread_recover_rate.astype(jnp.float32),
            _col(wt.recoil_aim_punch, 0.0),
            _col(wt.recoil_base_scale, 1.0),
            _col(wt.recoil_move_scale, 1.0),
            _col(wt.recoil_stand_scale, 1.0),
            _col(wt.recoil_crouch_scale, _CROUCH_RECOIL_SCALE),
            _col(wt.recoil_prone_scale, _PRONE_RECOIL_SCALE),
            _col(wt.recoil_max_scale, _DEFAULT_RECOIL_MAX_SCALE),
            _col(wt.recoil_bipod_scale, _BIPOD_RECOIL_SCALE),
        ],
        axis=-1,
    )

    def _bcol(arr: jax.Array | None, default: bool) -> jax.Array:
        return jnp.full((num_w,), default, dtype=jnp.bool_) if arr is None else arr.astype(jnp.bool_)

    flags = (
        _bcol(wt.closed_bolt, True).astype(jnp.int32) * jnp.int32(_WF_CLOSED_BOLT)
        + _bcol(wt.single_round, False).astype(jnp.int32) * jnp.int32(_WF_SINGLE_ROUND)
        + _bcol(wt.can_reload_crawl, False).astype(jnp.int32) * jnp.int32(_WF_RELOAD_CRAWL)
        + _bcol(wt.can_reload_sprint, True).astype(jnp.int32) * jnp.int32(_WF_RELOAD_SPRINT)
        + _bcol(wt.can_reload_jump, False).astype(jnp.int32) * jnp.int32(_WF_RELOAD_JUMP)
    )
    return wpn_f32, jnp.stack([wt.clip_size.astype(jnp.int32), flags], axis=-1)


def _pack_damage_tables(wt: Any) -> jax.Array:
    """Pack per-weapon damage/penetration/suppression columns into ``float32[W, 9]``."""
    return jnp.stack(
        [
            wt.base_damage.astype(jnp.float32),
            wt.min_damage.astype(jnp.float32),
            wt.falloff_start.astype(jnp.float32),
            wt.falloff_end.astype(jnp.float32),
            wt.hitgroup_mult[:, 0].astype(jnp.float32),
            wt.hitgroup_mult[:, 1].astype(jnp.float32),
            wt.hitgroup_mult[:, 2].astype(jnp.float32),
            wt.penetration_power.astype(jnp.float32),
            wt.suppression_increment.astype(jnp.float32),
        ],
        axis=-1,
    )


def _triton_wrap_yaw(angle: jax.Array) -> jax.Array:
    """Triton-safe ``wrap_yaw`` into ``[-180, 180)`` avoiding C-style ``frem`` ambiguity."""
    shifted = angle + jnp.float32(180.0)
    wrapped = shifted - jnp.floor(shifted / jnp.float32(360.0)) * jnp.float32(360.0) - jnp.float32(180.0)
    return jnp.where(wrapped >= jnp.float32(180.0), wrapped - jnp.float32(360.0), wrapped)


def _triton_view_fwd(yaw_deg: jax.Array, pitch_deg: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return unit forward vector ``(fx, fy, fz)`` from yaw/pitch degrees."""
    deg_to_rad = jnp.float32(0.017453292519943295)
    yr, pr = yaw_deg * deg_to_rad, pitch_deg * deg_to_rad
    cp = jnp.cos(pr)
    return cp * jnp.cos(yr), cp * jnp.sin(yr), jnp.sin(pr)


def _triton_ray_aabb(
    orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    max_dist: jax.Array,
    bounds: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Triton-safe slab-method ray-vs-AABB test matching ``doors.ray_hits_aabb``."""
    ox, oy, oz = orig
    dx, dy, dz = ray_dir
    b0, b1, b2, b3, b4, b5 = bounds
    eps, zero, one = jnp.float32(_PARALLEL_EPS), jnp.float32(0.0), jnp.float32(1.0)
    pos_inf, neg_inf = jnp.float32(jnp.inf), jnp.float32(-jnp.inf)

    def _axis(o: jax.Array, d: jax.Array, lo: jax.Array, hi: jax.Array) -> tuple[jax.Array, jax.Array]:
        has_d = jnp.abs(d) > eps
        safe_d = jnp.where(has_d, d, one)
        t0, t1 = (lo - o) / safe_d, (hi - o) / safe_d
        inside = (o >= lo) & (o <= hi)
        return (
            jnp.where(has_d, jnp.minimum(t0, t1), jnp.where(inside, zero, pos_inf)),
            jnp.where(has_d, jnp.maximum(t0, t1), jnp.where(inside, max_dist, neg_inf)),
        )

    tx_lo, tx_hi = _axis(ox, dx, b0, b3)
    ty_lo, ty_hi = _axis(oy, dy, b1, b4)
    tz_lo, tz_hi = _axis(oz, dz, b2, b5)
    t_enter = jnp.maximum(zero, jnp.maximum(tx_lo, jnp.maximum(ty_lo, tz_lo)))
    t_exit = jnp.minimum(max_dist, jnp.minimum(tx_hi, jnp.minimum(ty_hi, tz_hi)))
    hit = t_enter <= t_exit
    return hit, jnp.where(hit, t_enter, pos_inf)


def _triton_intersect_cyl(
    eye: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    cyl_xy: tuple[jax.Array, jax.Array],
    z_bounds: tuple[jax.Array, jax.Array],
    radius: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Triton-safe vertical cylinder ray intersection matching ``_intersect_vertical_cylinder``."""
    ex, ey, ez = eye
    dx, dy, dz = ray_dir
    cx, cy = cyl_xy
    z_lo, z_hi = z_bounds
    zero, one, pos_inf, neg_inf = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(jnp.inf), jnp.float32(-jnp.inf)

    ox, oy = ex - cx, ey - cy
    a = dx * dx + dy * dy
    b = ox * dx + oy * dy
    c = ox * ox + oy * oy - radius * radius
    has_xy = a > jnp.float32(1e-8)
    a_safe = jnp.where(has_xy, a, one)
    disc = b * b - a * c
    sqrt_disc = jnp.sqrt(jnp.maximum(disc, zero))
    t0 = (zero - b - sqrt_disc) / a_safe
    t1 = (zero - b + sqrt_disc) / a_safe
    in_xy_flat = c <= zero
    txy_lo = jnp.where(has_xy, jnp.maximum(t0, zero), jnp.where(in_xy_flat, zero, pos_inf))
    txy_hi = jnp.where(has_xy, t1, jnp.where(in_xy_flat, pos_inf, neg_inf))
    cyl_ok = jnp.where(has_xy, (disc >= zero) & (t1 >= zero), in_xy_flat)

    has_dz = jnp.abs(dz) > jnp.float32(1e-6)
    safe_dz = jnp.where(has_dz, dz, one)
    tz0, tz1 = (z_lo - ez) / safe_dz, (z_hi - ez) / safe_dz
    in_z_flat = (ez >= z_lo) & (ez <= z_hi)
    tz_lo = jnp.where(has_dz, jnp.minimum(tz0, tz1), jnp.where(in_z_flat, zero, pos_inf))
    tz_hi = jnp.where(has_dz, jnp.maximum(tz0, tz1), jnp.where(in_z_flat, pos_inf, neg_inf))

    t_hit = jnp.maximum(txy_lo, tz_lo)
    t_exit = jnp.minimum(txy_hi, tz_hi)
    hit = cyl_ok & (z_hi > z_lo) & (t_hit <= t_exit) & (t_exit >= zero) & (t_hit <= jnp.float32(_MAX_BALLISTIC_RANGE))
    return hit, jnp.maximum(t_hit, zero)


def _triton_distance_falloff(
    dist: jax.Array,
    base_dmg: jax.Array,
    min_dmg: jax.Array,
    start: jax.Array,
    end: jax.Array,
) -> jax.Array:
    """Piecewise-linear distance damage curve matching ``_distance_falloff``."""
    span = jnp.maximum(end - start, jnp.float32(1e-6))
    t = jnp.clip((dist - start) / span, jnp.float32(0.0), jnp.float32(1.0))
    return base_dmg + (min_dmg - base_dmg) * t


def _triton_engine_health_taken(raw_damage: jax.Array) -> jax.Array:
    """Round bullet/melee damage matching ``_engine_health_taken``."""
    return jnp.floor(jnp.minimum(raw_damage, jnp.float32(FULL_HEALTH)) + jnp.float32(0.5))


def _triton_slot_swap(
    slot_wid_ref: Any,
    *,
    sw_slot: jax.Array,
    cur_slot: jax.Array,
    cur_wid: jax.Array,
    cur_owid: jax.Array,
    cur_clip: jax.Array,
    cur_res: jax.Array,
    cur_oclip: jax.Array,
    cur_ores: jax.Array,
    valid_alive: jax.Array,
    hands_busy: jax.Array,
    has_melee: jax.Array,
    in_bounds: jax.Array,
    cfg: _LifecycleCfg,
    load_fn: Any,
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
]:
    """Resolve active/inactive loadout slot swap in registers."""
    i32_zero = jnp.int32(0)
    blocked_knife_sw = (sw_slot == jnp.int32(WEAPON_SLOT_KNIFE)) & (hands_busy | (~has_melee))
    raw_switch = valid_alive & (sw_slot >= i32_zero) & (sw_slot != cur_slot) & (~blocked_knife_sw)
    to_knife = (sw_slot == jnp.int32(WEAPON_SLOT_KNIFE)) & (~hands_busy) & has_melee
    from_knife = cur_slot == jnp.int32(WEAPON_SLOT_KNIFE)
    to_primary, to_secondary = sw_slot == i32_zero, sw_slot == jnp.int32(1)
    is_01_swap = ((cur_slot == i32_zero) & to_secondary) | ((cur_slot == jnp.int32(1)) & to_primary)
    needs_swap = is_01_swap | ((cur_slot == jnp.int32(1)) & to_knife) | (from_knife & to_secondary)
    has_other_gun = (is_01_swap | (from_knife & to_secondary)) & (cur_owid >= i32_zero)
    has_pri_from_knife = from_knife & to_primary & (cur_wid >= i32_zero)

    if cfg.has_slot_table:
        in_tbl = (sw_slot >= i32_zero) & (sw_slot < jnp.int32(cfg.num_slots))
        safe_sl = jnp.clip(sw_slot, i32_zero, jnp.int32(max(0, cfg.num_slots - 1)))
        tbl_wid = load_fn(slot_wid_ref.at[safe_sl], mask=in_bounds & in_tbl, other=jnp.int32(NO_INDEX))
        has_target_wpn = to_knife | has_other_gun | has_pri_from_knife | ((~to_knife) & in_tbl & (tbl_wid >= i32_zero))
    else:
        tbl_wid = cur_wid
        has_target_wpn = to_knife | has_other_gun | has_pri_from_knife

    wants_switch = raw_switch & has_target_wpn
    new_slot = jnp.where(wants_switch, sw_slot, cur_slot)
    swap_other = wants_switch & (((cur_slot == jnp.int32(1)) & to_knife) | (needs_swap & (cur_owid >= i32_zero)))
    fb_wid = (
        jnp.where(wants_switch & (~to_knife) & (~swap_other) & (~has_pri_from_knife), tbl_wid, cur_wid)
        if cfg.has_slot_table
        else cur_wid
    )
    new_wid = jnp.where(swap_other, cur_owid, fb_wid)
    new_owid = jnp.where(swap_other, cur_wid, cur_owid)
    return (
        wants_switch,
        swap_other,
        new_slot,
        new_wid,
        new_owid,
        jnp.where(swap_other, cur_oclip, cur_clip),
        jnp.where(swap_other, cur_ores, cur_res),
        jnp.where(swap_other, cur_clip, cur_oclip),
        jnp.where(swap_other, cur_res, cur_ores),
        new_wid >= i32_zero,
    )


def _triton_spare_mags_reload(
    refs: tuple[Any, Any, Any, Any],
    *,
    safe_idx: jax.Array,
    idx: jax.Array,
    in_bounds: jax.Array,
    swap_other: jax.Array,
    sw_clip: jax.Array,
    sw_res: jax.Array,
    clip_cap: jax.Array,
    is_closed_bolt: jax.Array,
    is_single_round: jax.Array,
    reload_done: jax.Array,
    cfg: _LifecycleCfg,
    load_fn: Any,
    store_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Scan/swap spare magazines, write updated mag arrays, and return ``(clip_after, res_after, has_spare)``."""
    w_mags_ref, w_omags_ref, out_mags_ref, out_omags_ref = refs
    i32_zero = jnp.int32(0)
    mags_sum = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.int32)
    for m in range(cfg.max_mags):
        m_cur = load_fn(w_mags_ref.at[safe_idx, m], mask=in_bounds, other=jnp.int16(0)).astype(jnp.int32)
        m_oth = load_fn(w_omags_ref.at[safe_idx, m], mask=in_bounds, other=jnp.int16(0)).astype(jnp.int32)
        mags_sum = mags_sum + jnp.where(swap_other, m_oth, m_cur)

    needs_mag_init = (~is_single_round) & (mags_sum == i32_zero) & (sw_res > i32_zero)
    res_pos = jnp.maximum(sw_res, i32_zero)
    valid_clip = clip_cap > i32_zero
    safe_clip = jnp.maximum(clip_cap, jnp.int32(1))

    fullest_idx = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.int32)
    fullest_mag = jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.int32(-32768), dtype=jnp.int32)
    max_eff_mag = jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.int32(-32768), dtype=jnp.int32)
    for m in range(cfg.max_mags):
        m_cur = load_fn(w_mags_ref.at[safe_idx, m], mask=in_bounds, other=jnp.int16(0)).astype(jnp.int32)
        m_oth = load_fn(w_omags_ref.at[safe_idx, m], mask=in_bounds, other=jnp.int16(0)).astype(jnp.int32)
        m_sw = jnp.where(swap_other, m_oth, m_cur)
        packed_m = jnp.where(
            valid_clip, jnp.minimum(jnp.maximum(res_pos - jnp.int32(m) * safe_clip, i32_zero), safe_clip), i32_zero
        )
        eff_m = jnp.where(needs_mag_init, packed_m, m_sw)
        better = eff_m > fullest_mag
        fullest_idx = jnp.where(better, jnp.int32(m), fullest_idx)
        fullest_mag = jnp.where(better, eff_m, fullest_mag)
        max_eff_mag = jnp.maximum(max_eff_mag, eff_m)

    chambered = jnp.where(is_closed_bolt & (sw_clip > i32_zero), jnp.int32(1), i32_zero)
    returned_mag = jnp.maximum(sw_clip - chambered, i32_zero)
    mag_new_res = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.int32)
    pad_i32 = jnp.int32(cfg.padded_total)
    for m in range(cfg.max_mags):
        m_cur = load_fn(w_mags_ref.at[safe_idx, m], mask=in_bounds, other=jnp.int16(0)).astype(jnp.int32)
        m_oth = load_fn(w_omags_ref.at[safe_idx, m], mask=in_bounds, other=jnp.int16(0)).astype(jnp.int32)
        m_sw = jnp.where(swap_other, m_oth, m_cur)
        packed_m = jnp.where(
            valid_clip, jnp.minimum(jnp.maximum(res_pos - jnp.int32(m) * safe_clip, i32_zero), safe_clip), i32_zero
        )
        eff_m = jnp.where(needs_mag_init, packed_m, m_sw)
        swapped_m = jnp.where(fullest_idx == jnp.int32(m), returned_mag, eff_m)
        mag_new_res = mag_new_res + swapped_m
        final_m = jnp.where(reload_done, jnp.where(is_single_round, eff_m, swapped_m), eff_m)
        m_off = jnp.int32(m) * pad_i32 + idx
        store_fn(out_mags_ref.at[m_off], final_m.astype(jnp.int16))
        store_fn(out_omags_ref.at[m_off], jnp.where(swap_other, m_cur, m_oth).astype(jnp.int16))

    transfer = jnp.minimum(jnp.maximum(clip_cap - sw_clip, i32_zero), res_pos)
    clip_after = jnp.where(
        reload_done, jnp.where(is_single_round, sw_clip + transfer, fullest_mag + chambered), sw_clip
    )
    res_after = jnp.where(reload_done, jnp.where(is_single_round, sw_res - transfer, mag_new_res), sw_res)
    has_spare = jnp.where(is_single_round, sw_res > i32_zero, max_eff_mag > i32_zero)
    return clip_after, res_after, has_spare


def _triton_shot_kick_and_rays(
    refs: tuple[Any, Any, Any, Any, Any, Any, Any],
    *,
    safe_idx: jax.Array,
    wid: jax.Array,
    in_bounds: jax.Array,
    fired: jax.Array,
    is_view_kick: jax.Array,
    stance: jax.Array,
    yaw_in: jax.Array,
    pitch_in: jax.Array,
    eye_h_in: jax.Array,
    lean_in: jax.Array,
    lean_shot_y: jax.Array,
    lean_shot_z: jax.Array,
    new_sights: jax.Array,
    bipod_active: jax.Array,
    mid_rec_p: jax.Array,
    mid_rec_y: jax.Array,
    mid_spread: jax.Array,
    def_spread_scale: jax.Array,
    cfg: _LifecycleCfg,
    load_fn: Any,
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
    jax.Array,
    jax.Array,
]:
    """Compute recoil kick, post-kick orientation/weapon state, eye pos, fwd, and shot_dir."""
    pos_ref, vel_ref, yaw_draw_ref, jitter_ref, wpn_f32_ref = refs[:5]
    zero, one = jnp.float32(0.0), jnp.float32(1.0)

    vx = load_fn(vel_ref.at[safe_idx, 0], mask=in_bounds, other=zero)
    vy = load_fn(vel_ref.at[safe_idx, 1], mask=in_bounds, other=zero)
    vz = load_fn(vel_ref.at[safe_idx, 2], mask=in_bounds, other=zero)
    speed = jnp.sqrt(jnp.maximum(vx * vx + vy * vy + vz * vz, zero))
    moving_f = jnp.clip(speed / jnp.float32(_RECOIL_MOVE_FULL_SPEED), zero, one)
    leaning_f = jnp.clip(
        (jnp.abs(lean_in) - jnp.float32(_RECOIL_LEAN_DEAD)) * jnp.float32(_RECOIL_LEAN_GAIN), zero, one
    )

    w_rec_p = load_fn(wpn_f32_ref.at[wid, 5], mask=in_bounds, other=zero)
    w_rec_y = load_fn(wpn_f32_ref.at[wid, 6], mask=in_bounds, other=zero)
    w_spr_shot = load_fn(wpn_f32_ref.at[wid, 10], mask=in_bounds, other=zero)
    r_aim_p = load_fn(wpn_f32_ref.at[wid, 12], mask=in_bounds, other=zero)
    r_base = load_fn(wpn_f32_ref.at[wid, 13], mask=in_bounds, other=one)
    r_move = load_fn(wpn_f32_ref.at[wid, 14], mask=in_bounds, other=one)
    r_stand = load_fn(wpn_f32_ref.at[wid, 15], mask=in_bounds, other=one)
    r_crouch = load_fn(wpn_f32_ref.at[wid, 16], mask=in_bounds, other=jnp.float32(_CROUCH_RECOIL_SCALE))
    r_prone = load_fn(wpn_f32_ref.at[wid, 17], mask=in_bounds, other=jnp.float32(_PRONE_RECOIL_SCALE))
    r_max = load_fn(wpn_f32_ref.at[wid, 18], mask=in_bounds, other=jnp.float32(_DEFAULT_RECOIL_MAX_SCALE))
    r_bipod = load_fn(wpn_f32_ref.at[wid, 19], mask=in_bounds, other=jnp.float32(_BIPOD_RECOIL_SCALE))

    st_scale = jnp.where(
        stance == jnp.int32(STANCE_PRONE), r_prone, jnp.where(stance == jnp.int32(STANCE_CROUCH), r_crouch, r_stand)
    )
    raw_rscale = (
        r_base
        * (one + (r_move - one) * moving_f)
        * st_scale
        * (one + (r_base - one) * leaning_f)
        * (one - jnp.float32(_ADS_RECOIL_SCALE) * new_sights)
        * jnp.where(bipod_active, r_bipod, one)
    )
    rec_scale = jnp.clip(raw_rscale, zero, r_max)
    if cfg.has_recoil_aim_punch:
        p_share = jnp.clip(r_aim_p, zero, one)
        kick_share = jnp.where(is_view_kick, one - p_share, p_share)
    else:
        kick_share = jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), one, dtype=jnp.float32)

    yd = load_fn(yaw_draw_ref.at[safe_idx], mask=in_bounds, other=zero)
    kick_p = jnp.where(fired, w_rec_p * rec_scale * kick_share, zero)
    kick_y = jnp.where(fired, yd * w_rec_y * rec_scale * kick_share, zero)
    kick_s = jnp.where(fired, w_spr_shot * rec_scale, zero)

    eff_yaw = jnp.where(is_view_kick, yaw_in, yaw_in + mid_rec_y)
    eff_pitch = jnp.where(is_view_kick, pitch_in, pitch_in + mid_rec_p)
    fx, fy, fz = _triton_view_fwd(eff_yaw, eff_pitch)

    eff_spr = jnp.maximum(mid_spread, zero)
    spr_rad = jnp.arctan(jnp.where(~is_view_kick, eff_spr * def_spread_scale, eff_spr))
    j0 = load_fn(jitter_ref.at[safe_idx, 0], mask=in_bounds, other=zero)
    j1 = load_fn(jitter_ref.at[safe_idx, 1], mask=in_bounds, other=zero)
    rad_to_deg = jnp.float32(57.29577951308232)
    sdx, sdy, sdz = _triton_view_fwd(eff_yaw + j0 * spr_rad * rad_to_deg, eff_pitch + j1 * spr_rad * rad_to_deg)

    px = load_fn(pos_ref.at[safe_idx, 0], mask=in_bounds, other=zero)
    py = load_fn(pos_ref.at[safe_idx, 1], mask=in_bounds, other=zero)
    pz = load_fn(pos_ref.at[safe_idx, 2], mask=in_bounds, other=zero)
    st_eye = jnp.where(
        stance == jnp.int32(STANCE_PRONE),
        jnp.float32(_DEFAULT_EYE_PRONE),
        jnp.where(
            stance == jnp.int32(STANCE_CROUCH), jnp.float32(_DEFAULT_EYE_CROUCH), jnp.float32(_DEFAULT_EYE_STAND)
        ),
    )
    eye_h = jnp.where(eye_h_in > zero, eye_h_in, st_eye)
    yr = yaw_in * jnp.float32(0.017453292519943295)
    ex, ey, ez = px - jnp.sin(yr) * lean_shot_y, py + jnp.cos(yr) * lean_shot_y, pz + eye_h + lean_shot_z

    new_pitch = jnp.where(
        is_view_kick & fired,
        jnp.clip(pitch_in + kick_p, jnp.float32(-MAX_VIEW_PITCH), jnp.float32(MAX_VIEW_PITCH)),
        pitch_in,
    )
    new_yaw = jnp.where(is_view_kick & fired, _triton_wrap_yaw(yaw_in + kick_y), yaw_in)
    return (
        jnp.where(is_view_kick, zero, mid_rec_p + kick_p),
        jnp.where(is_view_kick, zero, mid_rec_y + kick_y),
        mid_spread + kick_s,
        new_yaw,
        new_pitch,
        ex,
        ey,
        ez,
        fx,
        fy,
        fz,
        sdx,
        sdy,
        sdz,
    )


def _triton_lifecycle_timers(
    *,
    wpn_f32_ref: Any,
    w_f32_ref: Any,
    motor_f32_ref: Any,
    stance_ref: Any,
    stance_from_ref: Any,
    yaw_ref: Any,
    pitch_ref: Any,
    safe_idx: jax.Array,
    wid: jax.Array,
    in_bounds: jax.Array,
    valid_alive: jax.Array,
    on_ground: jax.Array,
    on_ladder: jax.Array,
    hands_busy: jax.Array,
    has_melee: jax.Array,
    barrel_blocked: jax.Array,
    bipod_in: jax.Array,
    act_fire: jax.Array,
    act_reload: jax.Array,
    act_sights: jax.Array,
    wants_switch: jax.Array,
    has_weapon: jax.Array,
    is_knife: jax.Array,
    was_knife: jax.Array,
    cur_rkind: jax.Array,
    sw_clip: jax.Array,
    clip_cap: jax.Array,
    w_flags: jax.Array,
    dt: jax.Array,
    cfg: _LifecycleCfg,
    load_fn: Any,
) -> tuple[jax.Array, ...]:
    """Compute reload gating, sights, bipod, fire/melee triggers, and pre-kick recoil/spread."""
    zero, one, i32_zero = jnp.float32(0.0), jnp.float32(1.0), jnp.int32(0)
    w_fire_int, w_rel_tac, w_rel_dry, w_draw_t, w_sights_t = (
        load_fn(wpn_f32_ref.at[wid, c], mask=in_bounds, other=one) for c in range(5)
    )
    w_rec_rec = load_fn(wpn_f32_ref.at[wid, 7], mask=in_bounds, other=zero)
    w_spr_hip, w_spr_ads = (load_fn(wpn_f32_ref.at[wid, c], mask=in_bounds, other=zero) for c in (8, 9))
    w_spr_rec = load_fn(wpn_f32_ref.at[wid, 11], mask=in_bounds, other=zero)

    fire_cd_in, rel_t_in, rel_e_in, draw_t_in, rec_p_in, rec_y_in, spread_in, sights_in, swing_t_in, melee_cd_in = (
        load_fn(w_f32_ref.at[safe_idx, c], mask=in_bounds, other=zero) for c in range(10)
    )
    stance = load_fn(stance_ref.at[safe_idx], mask=in_bounds, other=jnp.int8(0)).astype(jnp.int32)
    stance_from = load_fn(stance_from_ref.at[safe_idx], mask=in_bounds, other=jnp.int8(0)).astype(jnp.int32)
    sprint_t, crawl_t, wpn_ready_t, stance_t, slide_t = (
        load_fn(motor_f32_ref.at[safe_idx, c], mask=in_bounds, other=zero) for c in (4, 5, 6, 7, 8)
    )

    draw_timer = jnp.where(
        wants_switch,
        jnp.where(is_knife | was_knife, jnp.float32(_KNIFE_DRAW_TIME), w_draw_t),
        jnp.maximum(draw_t_in - dt, zero),
    )
    raw_fire_cd = jnp.where(fire_cd_in > zero, fire_cd_in - dt, zero)
    fire_cd_ticked, melee_cd_ticked = jnp.maximum(raw_fire_cd, zero), jnp.maximum(melee_cd_in - dt, zero)
    is_sprinting = sprint_t > zero
    move_fire_blk = is_sprinting | (slide_t > zero) | on_ladder
    is_crawling = (stance == jnp.int32(STANCE_PRONE)) & (
        (crawl_t >= jnp.float32(CRAWL_LOWER_SECONDS)) | (wpn_ready_t > zero)
    )
    crawl_cancel = is_crawling & ((w_flags & jnp.int32(_WF_RELOAD_CRAWL)) == i32_zero)
    sprint_cancel = is_sprinting & ((w_flags & jnp.int32(_WF_RELOAD_SPRINT)) == i32_zero)
    cancel_reload = wants_switch | sprint_cancel | crawl_cancel | hands_busy | on_ladder
    rel_blk = (
        crawl_cancel
        | sprint_cancel
        | ((~on_ground) & ((w_flags & jnp.int32(_WF_RELOAD_JUMP)) == i32_zero))
        | hands_busy
        | on_ladder
        | is_knife
    )
    reloading_before = (cur_rkind > jnp.int32(_RELOAD_NONE)) & (~cancel_reload)
    timer_ticked = jnp.where(reloading_before, jnp.maximum(rel_t_in - dt, zero), zero)
    reload_done = valid_alive & reloading_before & (timer_ticked <= zero)

    yaw_in = load_fn(yaw_ref.at[safe_idx], mask=in_bounds, other=zero)
    pitch_in = load_fn(pitch_ref.at[safe_idx], mask=in_bounds, other=zero)
    if cfg.enable_weapon_lowering:
        prone_trans = (stance_t > zero) & (
            (stance == jnp.int32(STANCE_PRONE)) | (stance_from == jnp.int32(STANCE_PRONE))
        )
        prone_floor = (stance == jnp.int32(STANCE_PRONE)) & (pitch_in < jnp.float32(_PRONE_FLOOR_BLOCK_PITCH_DEG))
        weapon_lowered = (wpn_ready_t > zero) | prone_trans | prone_floor | barrel_blocked
    else:
        weapon_lowered = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    rec_decay = w_rec_rec * dt
    mid_rec_p = jnp.where(wants_switch, zero, jnp.sign(rec_p_in) * jnp.maximum(jnp.abs(rec_p_in) - rec_decay, zero))
    mid_rec_y = jnp.where(wants_switch, zero, jnp.sign(rec_y_in) * jnp.maximum(jnp.abs(rec_y_in) - rec_decay, zero))

    return (
        stance,
        yaw_in,
        pitch_in,
        draw_timer,
        raw_fire_cd,
        fire_cd_ticked,
        melee_cd_ticked,
        move_fire_blk,
        is_crawling,
        stance_t,
        cancel_reload,
        rel_blk,
        reloading_before,
        timer_ticked,
        reload_done,
        rel_e_in,
        w_fire_int,
        w_rel_tac,
        w_rel_dry,
        w_sights_t,
        sights_in,
        swing_t_in,
        weapon_lowered,
        mid_rec_p,
        mid_rec_y,
        w_spr_hip,
        w_spr_ads,
        w_spr_rec,
        spread_in,
    )


def _triton_finalize_lifecycle(
    *,
    t: tuple[jax.Array, ...],
    valid_alive: jax.Array,
    has_weapon: jax.Array,
    is_knife: jax.Array,
    has_melee: jax.Array,
    wants_switch: jax.Array,
    hands_busy: jax.Array,
    bipod_in: jax.Array,
    act_fire: jax.Array,
    act_reload: jax.Array,
    act_sights: jax.Array,
    cur_rkind: jax.Array,
    sw_clip: jax.Array,
    clip_cap: jax.Array,
    clip_after: jax.Array,
    has_spare: jax.Array,
    is_closed_bolt: jax.Array,
    is_single_round: jax.Array,
    dt: jax.Array,
    cfg: _LifecycleCfg,
) -> tuple[jax.Array, ...]:
    """Finalize reload start, sights, bipod, fire/melee triggers, and pre-kick spread."""
    (
        _,
        _,
        _,
        draw_timer,
        raw_fire_cd,
        fire_cd_ticked,
        melee_cd_ticked,
        move_fire_blk,
        is_crawling,
        stance_t,
        cancel_reload,
        rel_blk,
        reloading_before,
        timer_ticked,
        reload_done,
        rel_e_in,
        w_fire_int,
        w_rel_tac,
        w_rel_dry,
        w_sights_t,
        sights_in,
        swing_t_in,
        weapon_lowered,
        _,
        _,
        w_spr_hip,
        w_spr_ads,
        w_spr_rec,
        spread_in,
    ) = t
    zero, one, i32_zero = jnp.float32(0.0), jnp.float32(1.0), jnp.int32(0)

    max_cap = jnp.where((~is_single_round) & is_closed_bolt, clip_cap + jnp.int32(1), clip_cap)
    start_reload = (
        valid_alive
        & has_weapon
        & (~cancel_reload)
        & (~rel_blk)
        & (cur_rkind == jnp.int32(_RELOAD_NONE))
        & (draw_timer <= zero)
        & has_spare
        & (sw_clip < max_cap)
        & act_reload
        & (~is_knife)
    )
    is_dry = sw_clip <= i32_zero
    kind_after_done = jnp.where(cancel_reload | reload_done, jnp.int32(_RELOAD_NONE), cur_rkind)
    new_rkind = jnp.where(
        start_reload, jnp.where(is_dry, jnp.int32(_RELOAD_DRY), jnp.int32(_RELOAD_TACTICAL)), kind_after_done
    )
    new_rel_t = jnp.where(
        start_reload,
        jnp.where(is_dry, w_rel_dry, w_rel_tac),
        jnp.where(cancel_reload | reload_done, zero, timer_ticked),
    )
    new_rel_e = jnp.where(reloading_before & (~reload_done), rel_e_in + dt, zero)

    if cfg.enable_sights:
        sights_step = dt / jnp.maximum(w_sights_t, dt)
        sights_blk = (
            (new_rel_t > zero)
            | is_crawling
            | (stance_t > zero)
            | move_fire_blk
            | (draw_timer > zero)
            | hands_busy
            | is_knife
        )
        sights_tgt = jnp.where(act_sights & valid_alive & (~wants_switch) & (~sights_blk), one, zero)
        sights_moved = jnp.clip(
            sights_in + jnp.clip(sights_tgt - sights_in, zero - sights_step, sights_step), zero, one
        )
        new_sights = jnp.where(wants_switch | is_knife, zero, sights_moved)
    else:
        new_sights = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.float32)

    bipod_active = (
        bipod_in & (~wants_switch) & (~is_knife)
        if cfg.enable_bipod
        else jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    )
    fired = (
        valid_alive
        & has_weapon
        & (~is_knife)
        & (~wants_switch)
        & (~start_reload)
        & (~hands_busy)
        & (~weapon_lowered)
        & (~move_fire_blk)
        & (cur_rkind == jnp.int32(_RELOAD_NONE))
        & (draw_timer <= zero)
        & (fire_cd_ticked <= zero)
        & (clip_after > i32_zero)
        & act_fire
    )
    new_clip = jnp.where(fired, clip_after - jnp.int32(1), clip_after)
    new_fire_cd = jnp.where(fired, jnp.maximum(raw_fire_cd + w_fire_int, zero), fire_cd_ticked)

    melee_ok = valid_alive & is_knife & has_melee & (~wants_switch) & (~hands_busy) & (~move_fire_blk)
    was_winding = swing_t_in > zero
    windup_rem = swing_t_in - dt
    melee_struck = melee_ok & was_winding & (windup_rem <= zero)
    start_melee = melee_ok & (~was_winding) & (draw_timer <= zero) & (melee_cd_ticked <= zero) & act_fire
    new_swing_t = jnp.where(
        melee_ok & was_winding,
        jnp.where(windup_rem <= zero, zero, windup_rem),
        jnp.where(start_melee, jnp.float32(_KNIFE_WINDUP_SECONDS), zero),
    )
    new_melee_cd = jnp.where(start_melee, jnp.float32(_KNIFE_COOLDOWN_SECONDS), melee_cd_ticked)

    base_spr = w_spr_hip + (w_spr_ads - w_spr_hip) * new_sights
    base_spr = jnp.where(bipod_active, base_spr * jnp.float32(_BIPOD_SPREAD_SCALE), base_spr)
    mid_spread = jnp.where(wants_switch, base_spr, jnp.maximum(spread_in - w_spr_rec * dt, base_spr))
    return (
        new_clip,
        new_fire_cd,
        new_rel_t,
        new_rel_e,
        new_rkind,
        new_sights,
        bipod_active,
        fired,
        melee_struck,
        new_swing_t,
        new_melee_cd,
        mid_spread,
    )


def _make_weapon_lifecycle_kernel(cfg: _LifecycleCfg, *, load_fn: Any, store_fn: Any) -> Any:
    """Create the fused Pallas-Triton kernel for weapon lifecycle, recoil kick, and shot rays."""

    def kernel(  # noqa: PLR0917
        pos_ref: Any,
        vel_ref: Any,
        yaw_ref: Any,
        pitch_ref: Any,
        stance_ref: Any,
        motor_f32_ref: Any,
        stance_from_ref: Any,
        flags1_ref: Any,
        flags2_ref: Any,
        switch_slot_ref: Any,
        w_slot_ref: Any,
        w_wid_ref: Any,
        w_clip_ref: Any,
        w_res_ref: Any,
        w_mags_ref: Any,
        w_f32_ref: Any,
        w_rkind_ref: Any,
        w_owid_ref: Any,
        w_oclip_ref: Any,
        w_ores_ref: Any,
        w_omags_ref: Any,
        yaw_draw_ref: Any,
        jitter_ref: Any,
        wpn_f32_ref: Any,
        wpn_i32_ref: Any,
        slot_wid_ref: Any,
        scalars_ref: Any,
        out_slot_ref: Any,
        out_wid_ref: Any,
        out_safe_wid_ref: Any,
        out_clip_ref: Any,
        out_res_ref: Any,
        out_mags_ref: Any,
        out_fire_cd_ref: Any,
        out_rel_t_ref: Any,
        out_rel_e_ref: Any,
        out_rkind_ref: Any,
        out_owid_ref: Any,
        out_oclip_ref: Any,
        out_ores_ref: Any,
        out_omags_ref: Any,
        out_draw_t_ref: Any,
        out_rec_p_ref: Any,
        out_rec_y_ref: Any,
        out_spread_ref: Any,
        out_sights_ref: Any,
        out_swing_t_ref: Any,
        out_melee_cd_ref: Any,
        out_flags_ref: Any,
        out_yaw_ref: Any,
        out_pitch_ref: Any,
        out_ex_ref: Any,
        out_ey_ref: Any,
        out_ez_ref: Any,
        out_fx_ref: Any,
        out_fy_ref: Any,
        out_fz_ref: Any,
        out_sdx_ref: Any,
        out_sdy_ref: Any,
        out_sdz_ref: Any,
    ) -> None:
        bid = pl.program_id(0)
        idx = bid * jnp.int32(BALLISTICS_PALLAS_BLOCK_SIZE) + jnp.arange(BALLISTICS_PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(cfg.total_agents)
        safe_idx = jnp.where(in_bounds, idx, jnp.int32(0))
        i32_zero, zero = jnp.int32(0), jnp.float32(0.0)

        dt = load_fn(scalars_ref.at[i32_zero])
        def_spread_scale = load_fn(scalars_ref.at[jnp.int32(1)])
        f1 = load_fn(flags1_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)).astype(jnp.int32)
        f2 = load_fn(flags2_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)).astype(jnp.int32)
        valid_alive = in_bounds & ((f1 & jnp.int32(_LC1_VALID_ALIVE)) != i32_zero)
        hands_busy = (f1 & jnp.int32(_LC1_HANDS_BUSY)) != i32_zero
        has_melee = (f1 & jnp.int32(_LC1_HAS_MELEE)) != i32_zero
        act_fire = (f1 & jnp.int32(_LC1_ACT_FIRE)) != i32_zero
        is_view_kick = (f2 & jnp.int32(_LC2_IS_VIEW_KICK)) != i32_zero

        cur_slot = load_fn(w_slot_ref.at[safe_idx], mask=in_bounds, other=jnp.int8(0)).astype(jnp.int32)
        cur_rkind = load_fn(w_rkind_ref.at[safe_idx], mask=in_bounds, other=jnp.int8(0)).astype(jnp.int32)
        wants_sw, swap_oth, new_slot, new_wid, new_owid, sw_clip, sw_res, new_oclip, new_ores, has_wpn = (
            _triton_slot_swap(
                slot_wid_ref,
                sw_slot=load_fn(switch_slot_ref.at[safe_idx], mask=in_bounds, other=jnp.int8(-1)).astype(jnp.int32),
                cur_slot=cur_slot,
                cur_wid=load_fn(w_wid_ref.at[safe_idx], mask=in_bounds, other=i32_zero),
                cur_owid=load_fn(w_owid_ref.at[safe_idx], mask=in_bounds, other=jnp.int32(NO_INDEX)),
                cur_clip=load_fn(w_clip_ref.at[safe_idx], mask=in_bounds, other=jnp.int16(0)).astype(jnp.int32),
                cur_res=load_fn(w_res_ref.at[safe_idx], mask=in_bounds, other=jnp.int16(0)).astype(jnp.int32),
                cur_oclip=load_fn(w_oclip_ref.at[safe_idx], mask=in_bounds, other=jnp.int16(0)).astype(jnp.int32),
                cur_ores=load_fn(w_ores_ref.at[safe_idx], mask=in_bounds, other=jnp.int16(0)).astype(jnp.int32),
                valid_alive=valid_alive,
                hands_busy=hands_busy,
                has_melee=has_melee,
                in_bounds=in_bounds,
                cfg=cfg,
                load_fn=load_fn,
            )
        )
        wid = jnp.clip(new_wid, i32_zero, jnp.int32(cfg.num_weapons - 1))
        is_knife = new_slot == jnp.int32(WEAPON_SLOT_KNIFE)
        clip_cap = load_fn(wpn_i32_ref.at[wid, 0], mask=in_bounds, other=jnp.int32(30))
        w_flags = load_fn(wpn_i32_ref.at[wid, 1], mask=in_bounds, other=i32_zero)
        is_cb = (w_flags & jnp.int32(_WF_CLOSED_BOLT)) != i32_zero
        is_sr = (w_flags & jnp.int32(_WF_SINGLE_ROUND)) != i32_zero

        t = _triton_lifecycle_timers(
            wpn_f32_ref=wpn_f32_ref,
            w_f32_ref=w_f32_ref,
            motor_f32_ref=motor_f32_ref,
            stance_ref=stance_ref,
            stance_from_ref=stance_from_ref,
            yaw_ref=yaw_ref,
            pitch_ref=pitch_ref,
            safe_idx=safe_idx,
            wid=wid,
            in_bounds=in_bounds,
            valid_alive=valid_alive,
            on_ground=(f1 & jnp.int32(_LC1_ON_GROUND)) != i32_zero,
            on_ladder=(f1 & jnp.int32(_LC1_ON_LADDER)) != i32_zero,
            hands_busy=hands_busy,
            has_melee=has_melee,
            barrel_blocked=(f1 & jnp.int32(_LC1_BARREL_BLOCKED)) != i32_zero,
            bipod_in=(f1 & jnp.int32(_LC1_BIPOD_DEPLOYED)) != i32_zero,
            act_fire=act_fire,
            act_reload=(f2 & jnp.int32(_LC2_ACT_RELOAD)) != i32_zero,
            act_sights=(f2 & jnp.int32(_LC2_ACT_SIGHTS)) != i32_zero,
            wants_switch=wants_sw,
            has_weapon=has_wpn,
            is_knife=is_knife,
            was_knife=cur_slot == jnp.int32(WEAPON_SLOT_KNIFE),
            cur_rkind=cur_rkind,
            sw_clip=sw_clip,
            clip_cap=clip_cap,
            w_flags=w_flags,
            dt=dt,
            cfg=cfg,
            load_fn=load_fn,
        )
        clip_after, res_after, has_spare = _triton_spare_mags_reload(
            (w_mags_ref, w_omags_ref, out_mags_ref, out_omags_ref),
            safe_idx=safe_idx,
            idx=idx,
            in_bounds=in_bounds,
            swap_other=swap_oth,
            sw_clip=sw_clip,
            sw_res=sw_res,
            clip_cap=clip_cap,
            is_closed_bolt=is_cb,
            is_single_round=is_sr,
            reload_done=t[14],
            cfg=cfg,
            load_fn=load_fn,
            store_fn=store_fn,
        )
        (
            new_clip,
            new_fire_cd,
            new_rel_t,
            new_rel_e,
            new_rkind,
            new_sights,
            bipod_active,
            fired,
            melee_struck,
            new_swing_t,
            new_melee_cd,
            mid_spread,
        ) = _triton_finalize_lifecycle(
            t=t,
            valid_alive=valid_alive,
            has_weapon=has_wpn,
            is_knife=is_knife,
            has_melee=has_melee,
            wants_switch=wants_sw,
            hands_busy=hands_busy,
            bipod_in=(f1 & jnp.int32(_LC1_BIPOD_DEPLOYED)) != i32_zero,
            act_fire=act_fire,
            act_reload=(f2 & jnp.int32(_LC2_ACT_RELOAD)) != i32_zero,
            act_sights=(f2 & jnp.int32(_LC2_ACT_SIGHTS)) != i32_zero,
            cur_rkind=cur_rkind,
            sw_clip=sw_clip,
            clip_cap=clip_cap,
            clip_after=clip_after,
            has_spare=has_spare,
            is_closed_bolt=is_cb,
            is_single_round=is_sr,
            dt=dt,
            cfg=cfg,
        )
        fin_rp, fin_ry, fin_spr, new_yaw, new_pitch, ex, ey, ez, fx, fy, fz, sdx, sdy, sdz = _triton_shot_kick_and_rays(
            (pos_ref, vel_ref, yaw_draw_ref, jitter_ref, wpn_f32_ref, None, None),
            safe_idx=safe_idx,
            wid=wid,
            in_bounds=in_bounds,
            fired=fired,
            is_view_kick=is_view_kick,
            stance=t[0],
            yaw_in=t[1],
            pitch_in=t[2],
            eye_h_in=load_fn(motor_f32_ref.at[safe_idx, 0], mask=in_bounds, other=zero),
            lean_in=load_fn(motor_f32_ref.at[safe_idx, 1], mask=in_bounds, other=zero),
            lean_shot_y=load_fn(motor_f32_ref.at[safe_idx, 2], mask=in_bounds, other=zero),
            lean_shot_z=load_fn(motor_f32_ref.at[safe_idx, 3], mask=in_bounds, other=zero),
            new_sights=new_sights,
            bipod_active=bipod_active,
            mid_rec_p=t[23],
            mid_rec_y=t[24],
            mid_spread=mid_spread,
            def_spread_scale=def_spread_scale,
            cfg=cfg,
            load_fn=load_fn,
        )
        out_flags = (
            bipod_active.astype(jnp.uint8) * jnp.uint8(_LCO_BIPOD)
            + (valid_alive & act_fire).astype(jnp.uint8) * jnp.uint8(_LCO_TRIGGER)
            + fired.astype(jnp.uint8) * jnp.uint8(_LCO_FIRED)
            + melee_struck.astype(jnp.uint8) * jnp.uint8(_LCO_MELEE_STRUCK)
        )
        out_pairs = (
            (out_slot_ref, new_slot.astype(jnp.int8)),
            (out_wid_ref, new_wid),
            (out_safe_wid_ref, wid),
            (out_clip_ref, new_clip.astype(jnp.int16)),
            (out_res_ref, res_after.astype(jnp.int16)),
            (out_fire_cd_ref, new_fire_cd),
            (out_rel_t_ref, new_rel_t),
            (out_rel_e_ref, new_rel_e),
            (out_rkind_ref, new_rkind.astype(jnp.int8)),
            (out_owid_ref, new_owid),
            (out_oclip_ref, new_oclip.astype(jnp.int16)),
            (out_ores_ref, new_ores.astype(jnp.int16)),
            (out_draw_t_ref, t[3]),
            (out_rec_p_ref, fin_rp),
            (out_rec_y_ref, fin_ry),
            (out_spread_ref, fin_spr),
            (out_sights_ref, new_sights),
            (out_swing_t_ref, new_swing_t),
            (out_melee_cd_ref, new_melee_cd),
            (out_flags_ref, out_flags),
            (out_yaw_ref, new_yaw),
            (out_pitch_ref, new_pitch),
            (out_ex_ref, ex),
            (out_ey_ref, ey),
            (out_ez_ref, ez),
            (out_fx_ref, fx),
            (out_fy_ref, fy),
            (out_fz_ref, fz),
            (out_sdx_ref, sdx),
            (out_sdy_ref, sdy),
            (out_sdz_ref, sdz),
        )
        for ref, val in out_pairs:
            store_fn(ref.at[idx], val)

    return kernel


def ballistics_weapon_lifecycle_pallas(
    agents: AgentState,
    action: Any,
    wt: Any,
    dt: jax.Array,
    config: SimConfig,
    *,
    barrel_wall_blocked: jax.Array,
    will_start_throw: jax.Array | None,
    attacking_team: int,
    yaw_draw: jax.Array,
    jitter_angles: jax.Array,
    interpret: bool = False,
) -> tuple[WeaponSubState, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run fused Pallas-Triton weapon lifecycle, shot kick, and eye/ray computation.

    Returns ``(new_weapon, wid, fired, melee_struck, new_yaw, new_pitch, eyes, fwd, shot_dir)``.
    """
    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    total_agents = batch_size * num_agents
    w, m = agents.weapon, agents.motor
    max_mags, num_weapons = int(w.spare_mags.shape[-1]), int(wt.clip_size.shape[0])

    valid_alive = agents.active_mask & agents.alive
    hands_busy = (
        (agents.throw_busy_timer > jnp.float32(0.0))
        | (agents.cooking_kind > jnp.int8(0))
        | (
            jnp.zeros_like(valid_alive)
            if will_start_throw is None
            else jnp.broadcast_to(jnp.asarray(will_start_throw, dtype=jnp.bool_), valid_alive.shape)
        )
    )
    has_melee = (
        jnp.ones_like(valid_alive, dtype=jnp.bool_)
        if wt.has_melee is None
        else jnp.broadcast_to(jnp.asarray(wt.has_melee, dtype=jnp.bool_), valid_alive.shape)
    )
    flags1 = (
        valid_alive.astype(jnp.uint8) * jnp.uint8(_LC1_VALID_ALIVE)
        + agents.on_ground.astype(jnp.uint8) * jnp.uint8(_LC1_ON_GROUND)
        + agents.on_ladder.astype(jnp.uint8) * jnp.uint8(_LC1_ON_LADDER)
        + hands_busy.astype(jnp.uint8) * jnp.uint8(_LC1_HANDS_BUSY)
        + has_melee.astype(jnp.uint8) * jnp.uint8(_LC1_HAS_MELEE)
        + barrel_wall_blocked.astype(jnp.uint8) * jnp.uint8(_LC1_BARREL_BLOCKED)
        + w.bipod_deployed.astype(jnp.uint8) * jnp.uint8(_LC1_BIPOD_DEPLOYED)
        + action.fire.astype(jnp.uint8) * jnp.uint8(_LC1_ACT_FIRE)
    ).reshape(total_agents)
    flags2 = (
        action.reload.astype(jnp.uint8) * jnp.uint8(_LC2_ACT_RELOAD)
        + action.sights_up.astype(jnp.uint8) * jnp.uint8(_LC2_ACT_SIGHTS)
        + (agents.team == jnp.int8(attacking_team)).astype(jnp.uint8) * jnp.uint8(_LC2_IS_VIEW_KICK)
    ).reshape(total_agents)

    motor_f32 = jnp.stack(
        [
            m.eye_height.astype(jnp.float32),
            m.lean.astype(jnp.float32),
            m.lean_offsets[..., 0].astype(jnp.float32),
            m.lean_offsets[..., 1].astype(jnp.float32),
            m.sprint_time.astype(jnp.float32),
            m.crawl_time.astype(jnp.float32),
            m.weapon_ready_timer.astype(jnp.float32),
            m.stance_timer.astype(jnp.float32),
            m.slide_ticks.astype(jnp.float32),
        ],
        axis=-1,
    ).reshape(total_agents, 9)
    w_f32 = jnp.stack(
        [
            w.fire_cooldown.astype(jnp.float32),
            w.reload_timer.astype(jnp.float32),
            w.reload_elapsed.astype(jnp.float32),
            w.draw_timer.astype(jnp.float32),
            w.recoil_pitch.astype(jnp.float32),
            w.recoil_yaw.astype(jnp.float32),
            w.spread.astype(jnp.float32),
            w.sights_up.astype(jnp.float32),
            w.swing_timer.astype(jnp.float32),
            w.melee_cooldown.astype(jnp.float32),
        ],
        axis=-1,
    ).reshape(total_agents, 10)

    wpn_f32, wpn_i32 = _pack_weapon_lifecycle_tables(wt)
    slot_wid = wt.slot_weapon_id.astype(jnp.int32) if wt.slot_weapon_id is not None else jnp.zeros((1,), jnp.int32)
    def_spr = jnp.float32(1.0) if wt.defender_spread_scale is None else wt.defender_spread_scale.astype(jnp.float32)
    scalars = jnp.stack([dt.astype(jnp.float32), def_spr], axis=0)

    num_blocks = (total_agents + BALLISTICS_PALLAS_BLOCK_SIZE - 1) // BALLISTICS_PALLAS_BLOCK_SIZE
    padded_total = num_blocks * BALLISTICS_PALLAS_BLOCK_SIZE
    cfg = _LifecycleCfg(
        total_agents=total_agents,
        padded_total=padded_total,
        num_weapons=num_weapons,
        num_slots=int(slot_wid.shape[0]),
        max_mags=max_mags,
        has_slot_table=wt.slot_weapon_id is not None,
        has_recoil_aim_punch=wt.recoil_aim_punch is not None,
        enable_sights=bool(config.enable_sights),
        enable_bipod=bool(config.enable_bipod),
        enable_weapon_lowering=bool(config.enable_weapon_lowering),
    )
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    kernel = _make_weapon_lifecycle_kernel(cfg, load_fn=triton_mod.load, store_fn=triton_mod.store)

    f_s = jax.ShapeDtypeStruct((padded_total,), jnp.float32)
    i32_s = jax.ShapeDtypeStruct((padded_total,), jnp.int32)
    i16_s = jax.ShapeDtypeStruct((padded_total,), jnp.int16)
    i8_s = jax.ShapeDtypeStruct((padded_total,), jnp.int8)
    u8_s = jax.ShapeDtypeStruct((padded_total,), jnp.uint8)
    m_s = jax.ShapeDtypeStruct((max_mags * padded_total,), jnp.int16)
    out_shapes = (
        i8_s,
        i32_s,
        i32_s,
        i16_s,
        i16_s,
        m_s,
        f_s,
        f_s,
        f_s,
        i8_s,
        i32_s,
        i16_s,
        i16_s,
        m_s,
        f_s,
        f_s,
        f_s,
        f_s,
        f_s,
        f_s,
        f_s,
        u8_s,
        f_s,
        f_s,
        f_s,
        f_s,
        f_s,
        f_s,
        f_s,
        f_s,
        f_s,
        f_s,
        f_s,
    )
    res = pl.pallas_call(
        kernel,
        out_shape=out_shapes,
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret, num_warps=2),
        name="ballistics_weapon_lifecycle_pallas",
    )(
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.vel.astype(jnp.float32).reshape(total_agents, 3),
        agents.yaw.astype(jnp.float32).reshape(total_agents),
        agents.pitch.astype(jnp.float32).reshape(total_agents),
        agents.stance.astype(jnp.int8).reshape(total_agents),
        motor_f32,
        m.stance_from.astype(jnp.int8).reshape(total_agents),
        flags1,
        flags2,
        action.switch_slot.astype(jnp.int8).reshape(total_agents),
        w.slot.astype(jnp.int8).reshape(total_agents),
        w.weapon_id.astype(jnp.int32).reshape(total_agents),
        w.ammo_in_clip.astype(jnp.int16).reshape(total_agents),
        w.ammo_reserve.astype(jnp.int16).reshape(total_agents),
        w.spare_mags.astype(jnp.int16).reshape(total_agents, max_mags),
        w_f32,
        w.reload_kind.astype(jnp.int8).reshape(total_agents),
        w.other_slot_weapon_id.astype(jnp.int32).reshape(total_agents),
        w.other_slot_clip.astype(jnp.int16).reshape(total_agents),
        w.other_slot_reserve.astype(jnp.int16).reshape(total_agents),
        w.other_slot_spare_mags.astype(jnp.int16).reshape(total_agents, max_mags),
        yaw_draw.astype(jnp.float32).reshape(total_agents),
        jitter_angles.astype(jnp.float32).reshape(total_agents, 2),
        wpn_f32,
        wpn_i32,
        slot_wid,
        scalars,
    )

    def _ba(arr: jax.Array) -> jax.Array:
        return arr[:total_agents].reshape(batch_size, num_agents)

    def _mags(arr: jax.Array) -> jax.Array:
        return jnp.swapaxes(arr.reshape(max_mags, padded_total)[:, :total_agents], 0, 1).reshape(
            batch_size, num_agents, max_mags
        )

    out_flags = _ba(res[21])
    new_weapon = w._replace(
        slot=_ba(res[0]),
        weapon_id=_ba(res[1]),
        ammo_in_clip=_ba(res[3]),
        ammo_reserve=_ba(res[4]),
        spare_mags=_mags(res[5]),
        fire_cooldown=_ba(res[6]),
        reload_timer=_ba(res[7]),
        reload_elapsed=_ba(res[8]),
        reload_kind=_ba(res[9]),
        other_slot_weapon_id=_ba(res[10]),
        other_slot_clip=_ba(res[11]),
        other_slot_reserve=_ba(res[12]),
        other_slot_spare_mags=_mags(res[13]),
        draw_timer=_ba(res[14]),
        recoil_pitch=_ba(res[15]),
        recoil_yaw=_ba(res[16]),
        spread=_ba(res[17]),
        sights_up=_ba(res[18]),
        bipod_deployed=(out_flags & jnp.uint8(_LCO_BIPOD)) != jnp.uint8(0),
        trigger_held=(out_flags & jnp.uint8(_LCO_TRIGGER)) != jnp.uint8(0),
        swing_timer=_ba(res[19]),
        melee_cooldown=_ba(res[20]),
    )
    return (
        new_weapon,
        _ba(res[2]),
        (out_flags & jnp.uint8(_LCO_FIRED)) != jnp.uint8(0),
        (out_flags & jnp.uint8(_LCO_MELEE_STRUCK)) != jnp.uint8(0),
        _ba(res[22]),
        _ba(res[23]),
        jnp.stack([_ba(res[24]), _ba(res[25]), _ba(res[26])], axis=-1),
        jnp.stack([_ba(res[27]), _ba(res[28]), _ba(res[29])], axis=-1),
        jnp.stack([_ba(res[30]), _ba(res[31]), _ba(res[32])], axis=-1),
    )


def _triton_body_hit_j(
    eye: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    tgt_pos: tuple[jax.Array, jax.Array, jax.Array],
    *,
    tstance: jax.Array,
    tyaw: jax.Array,
    tleansz: jax.Array,
    tleanhy: jax.Array,
    tcrouch_ads: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Intersect ray with target ``j``'s 4 stance body cylinders matching ``_intersect_body_cylinders``."""
    tpx, tpy, tpz = tgt_pos
    is_prone, is_crouch, pos_inf = (
        tstance == jnp.int32(STANCE_PRONE),
        tstance == jnp.int32(STANCE_CROUCH),
        jnp.float32(jnp.inf),
    )

    def _sel(st_v: float, cr_v: float, ca_v: float, pr_v: float) -> jax.Array:
        cv = jnp.where(tcrouch_ads, jnp.float32(ca_v), jnp.float32(cr_v))
        return jnp.where(is_prone, jnp.float32(pr_v), jnp.where(is_crouch, cv, jnp.float32(st_v)))

    rad = tyaw * jnp.float32(0.017453292519943295)
    hz_lo = jnp.maximum(tpz, tpz + _sel(65.0, 39.0, _CROUCH_ADS_HEAD_Z_LO, 15.0) + tleansz)
    hz_hi = jnp.maximum(hz_lo + jnp.float32(1.0), tpz + _sel(75.0, 49.0, _CROUCH_ADS_HEAD_Z_HI, 21.0) + tleansz)

    h_hit, h_t = _triton_intersect_cyl(
        eye,
        ray_dir,
        (tpx - jnp.sin(rad) * tleanhy, tpy + jnp.cos(rad) * tleanhy),
        (hz_lo, hz_hi),
        _sel(3.9, 4.0, 4.0, 3.7),
    )
    c_hit, c_t = _triton_intersect_cyl(
        eye,
        ray_dir,
        (tpx, tpy),
        (tpz + _sel(51.0, 27.0, 27.0, 7.0), tpz + _sel(65.0, 39.0, _CROUCH_ADS_HEAD_Z_LO, 15.0)),
        _sel(9.1, 9.8, 9.8, 12.1),
    )
    s_hit, s_t = _triton_intersect_cyl(
        eye,
        ray_dir,
        (tpx, tpy),
        (tpz + _sel(35.0, 13.0, 13.0, 7.0), tpz + _sel(51.0, 27.0, 27.0, 7.0)),
        _sel(9.5, 11.8, 11.8, 0.0),
    )
    l_hit, l_t = _triton_intersect_cyl(
        eye, ray_dir, (tpx, tpy), (tpz, tpz + _sel(35.0, 13.0, 13.0, 7.0)), _sel(7.0, 11.0, 11.0, 26.4)
    )

    ht, ct, st, lt = (
        jnp.where(h_hit, h_t, pos_inf),
        jnp.where(c_hit, c_t, pos_inf),
        jnp.where(s_hit, s_t, pos_inf),
        jnp.where(l_hit, l_t, pos_inf),
    )
    best_t = ht
    best_grp = jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.int32(_GROUP_HEAD), dtype=jnp.int32)
    c_bet = ct < best_t
    best_t, best_grp = jnp.where(c_bet, ct, best_t), jnp.where(c_bet, jnp.int32(_GROUP_CHEST), best_grp)
    s_bet = st < best_t
    best_t, best_grp = jnp.where(s_bet, st, best_t), jnp.where(s_bet, jnp.int32(_GROUP_CHEST), best_grp)
    l_bet = lt < best_t
    best_t, best_grp = jnp.where(l_bet, lt, best_t), jnp.where(l_bet, jnp.int32(_GROUP_LIMB), best_grp)

    body_hit = h_hit | c_hit | s_hit | l_hit
    return body_hit, jnp.where(body_hit, best_t, jnp.float32(0.0)), best_grp


def _triton_melee_obst_blocked(
    refs: tuple[Any, Any, Any, Any],
    *,
    eye: tuple[jax.Array, jax.Array, jax.Array],
    m_dir: tuple[jax.Array, jax.Array, jax.Array],
    dist: jax.Array,
    b_idx: jax.Array,
    cand: jax.Array,
    cfg: _PairwiseCfg,
    load_fn: Any,
) -> jax.Array:
    """Return True where melee segment hits any closed door or intact breakable."""
    door_bounds_ref, door_blk_ref, brk_bounds_ref, brk_intact_ref = refs
    zero = jnp.float32(0.0)
    blocked = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    if cfg.num_doors > 0:

        def d_body(d: jax.Array, blk: jax.Array) -> jax.Array:
            chk = cand & (~blk)
            is_blk = chk & (load_fn(door_blk_ref.at[b_idx, d], mask=chk, other=jnp.uint8(0)) != jnp.uint8(0))
            d_row = (
                b_idx * jnp.int32(cfg.num_doors) + d
                if cfg.doors_batched
                else jnp.broadcast_to(d, (BALLISTICS_PALLAS_BLOCK_SIZE,))
            )
            bnds = tuple(load_fn(door_bounds_ref.at[d_row, c], mask=is_blk, other=zero) for c in range(6))
            hit, _ = _triton_ray_aabb(eye, m_dir, dist, bnds)
            return blk | (is_blk & hit)

        blocked = jax.lax.fori_loop(jnp.int32(0), jnp.int32(cfg.num_doors), d_body, blocked)
    if cfg.num_breakables > 0:

        def k_body(k: jax.Array, blk: jax.Array) -> jax.Array:
            chk = cand & (~blk)
            is_int = chk & (load_fn(brk_intact_ref.at[b_idx, k], mask=chk, other=jnp.uint8(0)) != jnp.uint8(0))
            k_row = (
                b_idx * jnp.int32(cfg.num_breakables) + k
                if cfg.breakables_batched
                else jnp.broadcast_to(k, (BALLISTICS_PALLAS_BLOCK_SIZE,))
            )
            bnds = tuple(load_fn(brk_bounds_ref.at[k_row, c], mask=is_int, other=zero) for c in range(6))
            hit, _ = _triton_ray_aabb(eye, m_dir, dist, bnds)
            return blk | (is_int & hit)

        blocked = jax.lax.fori_loop(jnp.int32(0), jnp.int32(cfg.num_breakables), k_body, blocked)
    return blocked


def _triton_bullet_scan(
    refs: tuple[Any, ...],
    *,
    idx: jax.Array,
    safe_idx: jax.Array,
    a_idx: jax.Array,
    base_b: jax.Array,
    fired: jax.Array,
    cfg: _PairwiseCfg,
    load_fn: Any,
    store_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Scan all targets ``j`` for nearest bullet body hit and write ``pre_near_miss``."""
    (
        pos_ref,
        eyes_ref,
        fwd_ref,
        shot_dir_ref,
        yaw_ref,
        lean_off_ref,
        stance_ref,
        team_ref,
        tgt_alive_ref,
        tgt_cads_ref,
        out_pre_nm_ref,
    ) = refs
    zero = jnp.float32(0.0)
    ex = load_fn(eyes_ref.at[safe_idx, 0], mask=fired, other=zero)
    ey = load_fn(eyes_ref.at[safe_idx, 1], mask=fired, other=zero)
    ez = load_fn(eyes_ref.at[safe_idx, 2], mask=fired, other=zero)
    fx = load_fn(fwd_ref.at[safe_idx, 0], mask=fired, other=zero)
    fy = load_fn(fwd_ref.at[safe_idx, 1], mask=fired, other=zero)
    fz = load_fn(fwd_ref.at[safe_idx, 2], mask=fired, other=zero)
    sdx = load_fn(shot_dir_ref.at[safe_idx, 0], mask=fired, other=zero)
    sdy = load_fn(shot_dir_ref.at[safe_idx, 1], mask=fired, other=zero)
    sdz = load_fn(shot_dir_ref.at[safe_idx, 2], mask=fired, other=zero)
    my_team = load_fn(team_ref.at[safe_idx], mask=fired, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    r_sq, max_r = jnp.float32(NEAR_MISS_RADIUS * NEAR_MISS_RADIUS), jnp.float32(_MAX_BALLISTIC_RANGE)

    init_b = (
        jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
        jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.float32(jnp.inf), dtype=jnp.float32),
        jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
        jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.float32),
    )

    def b_body(j: jax.Array, carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        has_hit, best_j, best_t, best_grp, best_ed = carry
        j_flat = base_b + j
        not_self = j != a_idx
        cand_j = (
            fired
            & not_self
            & (load_fn(tgt_alive_ref.at[j_flat], mask=fired & not_self, other=jnp.uint8(0)) != jnp.uint8(0))
        )
        j_team = load_fn(team_ref.at[j_flat], mask=cand_j, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
        same_team = (my_team == j_team) & (my_team != jnp.int32(TEAM_NONE))

        bhit, bt, bgrp = _triton_body_hit_j(
            (ex, ey, ez),
            (sdx, sdy, sdz),
            (
                load_fn(pos_ref.at[j_flat, 0], mask=cand_j, other=zero),
                load_fn(pos_ref.at[j_flat, 1], mask=cand_j, other=zero),
                load_fn(pos_ref.at[j_flat, 2], mask=cand_j, other=zero),
            ),
            tstance=load_fn(stance_ref.at[j_flat], mask=cand_j, other=jnp.int8(0)).astype(jnp.int32),
            tyaw=load_fn(yaw_ref.at[j_flat], mask=cand_j, other=zero),
            tleansz=load_fn(lean_off_ref.at[j_flat, 1], mask=cand_j, other=zero),
            tleanhy=load_fn(lean_off_ref.at[j_flat, 2], mask=cand_j, other=zero),
            tcrouch_ads=load_fn(tgt_cads_ref.at[j_flat], mask=cand_j, other=jnp.uint8(0)) != jnp.uint8(0),
        )
        elig_j = cand_j & bhit
        ddx = load_fn(eyes_ref.at[j_flat, 0], mask=cand_j, other=zero) - ex
        ddy = load_fn(eyes_ref.at[j_flat, 1], mask=cand_j, other=zero) - ey
        ddz = load_fn(eyes_ref.at[j_flat, 2], mask=cand_j, other=zero) - ez
        eye_d = jnp.sqrt(jnp.maximum(ddx * ddx + ddy * ddy + ddz * ddz, zero))

        better = elig_j & ((~has_hit) | (bt < best_t))
        proj = jnp.clip(ddx * fx + ddy * fy + ddz * fz, zero, max_r)
        rx, ry, rz = ddx - proj * fx, ddy - proj * fy, ddz - proj * fz
        pre_nm = cand_j & (~same_team) & ((rx * rx + ry * ry + rz * rz) <= r_sq)
        store_fn(out_pre_nm_ref.at[j * jnp.int32(cfg.padded_total) + idx], pre_nm.astype(jnp.uint8))
        return (
            has_hit | elig_j,
            jnp.where(better, j, best_j),
            jnp.where(better, bt, best_t),
            jnp.where(better, bgrp, best_grp),
            jnp.where(better, eye_d, best_ed),
        )

    has_hit, best_j, best_t, best_grp, best_ed = jax.lax.fori_loop(
        jnp.int32(0), jnp.int32(cfg.num_agents), b_body, init_b
    )
    safe_t = jnp.where(has_hit, best_t, zero)
    return (
        has_hit.astype(jnp.uint8),
        best_j,
        safe_t,
        best_grp,
        best_ed,
        ex + sdx * safe_t,
        ey + sdy * safe_t,
        ez + sdz * safe_t,
    )


def _triton_melee_scan(
    refs: tuple[Any, ...],
    *,
    safe_idx: jax.Array,
    b_idx: jax.Array,
    a_idx: jax.Array,
    base_b: jax.Array,
    melee_struck: jax.Array,
    cfg: _PairwiseCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Scan all targets ``j`` for nearest unobstructed knife melee target."""
    pos_ref, eyes_ref, yaw_ref, pitch_ref, stance_ref, tgt_alive_ref, melee_range_ref, d_b, d_blk, k_b, k_int = refs
    zero = jnp.float32(0.0)
    ex = load_fn(eyes_ref.at[safe_idx, 0], mask=melee_struck, other=zero)
    ey = load_fn(eyes_ref.at[safe_idx, 1], mask=melee_struck, other=zero)
    ez = load_fn(eyes_ref.at[safe_idx, 2], mask=melee_struck, other=zero)
    my_px = load_fn(pos_ref.at[safe_idx, 0], mask=melee_struck, other=zero)
    my_py = load_fn(pos_ref.at[safe_idx, 1], mask=melee_struck, other=zero)
    my_stance = load_fn(stance_ref.at[safe_idx], mask=melee_struck, other=jnp.int8(0)).astype(jnp.int32)
    base_rng = load_fn(melee_range_ref.at[safe_idx], mask=melee_struck, other=jnp.float32(75.0))
    mfx, mfy, mfz = _triton_view_fwd(
        load_fn(yaw_ref.at[safe_idx], mask=melee_struck, other=zero),
        load_fn(pitch_ref.at[safe_idx], mask=melee_struck, other=zero),
    )
    cos_min = jnp.cos(jnp.float32(_KNIFE_HIT_CONE_HALF_DEG * 0.017453292519943295))
    att_crouch, att_stand = my_stance == jnp.int32(STANCE_CROUCH), my_stance == jnp.int32(STANCE_STAND)
    z_vec = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    b_zero = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    init_m = (
        b_zero,
        jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.int32),
        jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.float32(jnp.inf), dtype=jnp.float32),
        z_vec,
        z_vec,
        z_vec,
        b_zero,
    )

    def m_body(j: jax.Array, carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        has_m, best_j, best_d, bpx, bpy, bpz, best_bs = carry
        j_flat = base_b + j
        not_self = j != a_idx
        cand_j = (
            melee_struck
            & not_self
            & (load_fn(tgt_alive_ref.at[j_flat], mask=melee_struck & not_self, other=jnp.uint8(0)) != jnp.uint8(0))
        )
        tpx = load_fn(pos_ref.at[j_flat, 0], mask=cand_j, other=zero)
        tpy = load_fn(pos_ref.at[j_flat, 1], mask=cand_j, other=zero)
        tpz = load_fn(pos_ref.at[j_flat, 2], mask=cand_j, other=zero)
        tstance = load_fn(stance_ref.at[j_flat], mask=cand_j, other=jnp.int8(0)).astype(jnp.int32)
        tyaw = load_fn(yaw_ref.at[j_flat], mask=cand_j, other=zero)
        body_h = jnp.where(
            tstance == jnp.int32(STANCE_PRONE),
            jnp.float32(_BODY_HEIGHT_PRONE),
            jnp.where(
                tstance == jnp.int32(STANCE_CROUCH), jnp.float32(_BODY_HEIGHT_CROUCH), jnp.float32(_BODY_HEIGHT_STAND)
            ),
        )
        tz = jnp.clip(ez, tpz, tpz + body_h)
        ttx, tty, ttz = tpx - ex, tpy - ey, tz - ez
        dist = jnp.sqrt(jnp.maximum(ttx * ttx + tty * tty + ttz * ttz, zero))
        reach = base_rng + jnp.where(
            att_crouch & (tstance == jnp.int32(STANCE_STAND)),
            jnp.float32(_KNIFE_CROUCH_ON_STAND_REACH_OFFSET),
            jnp.where(att_stand, jnp.float32(_KNIFE_STAND_REACH_OFFSET), jnp.float32(_KNIFE_PRONE_REACH_OFFSET)),
        )
        safe_d = jnp.maximum(dist, jnp.float32(1e-6))
        in_cone = (dist <= jnp.float32(1e-4)) | (((mfx * ttx + mfy * tty + mfz * ttz) / safe_d) >= cos_min)
        pre_ok = cand_j & (dist <= reach) & in_cone
        obst_blk = _triton_melee_obst_blocked(
            (d_b, d_blk, k_b, k_int),
            eye=(ex, ey, ez),
            m_dir=(ttx / safe_d, tty / safe_d, ttz / safe_d),
            dist=dist,
            b_idx=b_idx,
            cand=pre_ok,
            cfg=cfg,
            load_fn=load_fn,
        )
        ok = pre_ok & (~obst_blk)
        better = ok & ((~has_m) | (dist < best_d))
        vy_r = tyaw * jnp.float32(0.017453292519943295)
        is_bs = (jnp.cos(vy_r) * (tpx - my_px) + jnp.sin(vy_r) * (tpy - my_py)) > zero
        return (
            has_m | ok,
            jnp.where(better, j, best_j),
            jnp.where(better, dist, best_d),
            jnp.where(better, tpx, bpx),
            jnp.where(better, tpy, bpy),
            jnp.where(better, tz, bpz),
            jnp.where(better, is_bs, best_bs),
        )

    has_m, best_j, _, bpx, bpy, bpz, best_bs = jax.lax.fori_loop(
        jnp.int32(0), jnp.int32(cfg.num_agents), m_body, init_m
    )
    return has_m.astype(jnp.uint8), best_j, bpx, bpy, bpz, best_bs.astype(jnp.uint8)


def _make_pairwise_select_kernel(cfg: _PairwiseCfg, *, load_fn: Any, store_fn: Any) -> Any:
    """Create the fused Pallas-Triton kernel for pairwise body-cylinder & melee target selection."""

    def kernel(  # noqa: PLR0917
        pos_ref: Any,
        eyes_ref: Any,
        fwd_ref: Any,
        shot_dir_ref: Any,
        yaw_ref: Any,
        pitch_ref: Any,
        lean_off_ref: Any,
        stance_ref: Any,
        team_ref: Any,
        tgt_alive_ref: Any,
        tgt_cads_ref: Any,
        fired_ref: Any,
        melee_struck_ref: Any,
        melee_range_ref: Any,
        door_bounds_ref: Any,
        door_blk_ref: Any,
        brk_bounds_ref: Any,
        brk_intact_ref: Any,
        out_has_hit_ref: Any,
        out_tgt_ref: Any,
        out_dist_ref: Any,
        out_grp_ref: Any,
        out_eye_dist_ref: Any,
        out_ix_ref: Any,
        out_iy_ref: Any,
        out_iz_ref: Any,
        out_has_melee_ref: Any,
        out_melee_tgt_ref: Any,
        out_mx_ref: Any,
        out_my_ref: Any,
        out_mz_ref: Any,
        out_backstab_ref: Any,
        out_pre_nm_ref: Any,
    ) -> None:
        bid = pl.program_id(0)
        idx = bid * jnp.int32(BALLISTICS_PALLAS_BLOCK_SIZE) + jnp.arange(BALLISTICS_PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(cfg.total_agents)
        safe_idx = jnp.where(in_bounds, idx, jnp.int32(0))
        b_idx = safe_idx // jnp.int32(cfg.num_agents)
        a_idx = safe_idx - b_idx * jnp.int32(cfg.num_agents)
        base_b = b_idx * jnp.int32(cfg.num_agents)
        z_vec = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
        i32_zero = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.int32)
        u8_zero = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.uint8)

        fired = in_bounds & (load_fn(fired_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        melee_struck = in_bounds & (
            load_fn(melee_struck_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
        )

        def _no_bullet() -> tuple[jax.Array, ...]:
            def z_body(j: jax.Array, _: jax.Array) -> jax.Array:
                store_fn(out_pre_nm_ref.at[j * jnp.int32(cfg.padded_total) + idx], u8_zero)
                return jnp.int32(0)

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(cfg.num_agents), z_body, jnp.int32(0))
            return (u8_zero, i32_zero, z_vec, i32_zero, z_vec, z_vec, z_vec, z_vec)

        b_refs = (
            pos_ref,
            eyes_ref,
            fwd_ref,
            shot_dir_ref,
            yaw_ref,
            lean_off_ref,
            stance_ref,
            team_ref,
            tgt_alive_ref,
            tgt_cads_ref,
            out_pre_nm_ref,
        )
        b_outs = jax.lax.cond(
            _any_lane_triton(fired),
            lambda: _triton_bullet_scan(
                b_refs,
                idx=idx,
                safe_idx=safe_idx,
                a_idx=a_idx,
                base_b=base_b,
                fired=fired,
                cfg=cfg,
                load_fn=load_fn,
                store_fn=store_fn,
            ),
            _no_bullet,
        )
        m_refs = (
            pos_ref,
            eyes_ref,
            yaw_ref,
            pitch_ref,
            stance_ref,
            tgt_alive_ref,
            melee_range_ref,
            door_bounds_ref,
            door_blk_ref,
            brk_bounds_ref,
            brk_intact_ref,
        )
        m_outs = jax.lax.cond(
            _any_lane_triton(melee_struck),
            lambda: _triton_melee_scan(
                m_refs,
                safe_idx=safe_idx,
                b_idx=b_idx,
                a_idx=a_idx,
                base_b=base_b,
                melee_struck=melee_struck,
                cfg=cfg,
                load_fn=load_fn,
            ),
            lambda: (u8_zero, i32_zero, z_vec, z_vec, z_vec, u8_zero),
        )
        out_refs = (
            out_has_hit_ref,
            out_tgt_ref,
            out_dist_ref,
            out_grp_ref,
            out_eye_dist_ref,
            out_ix_ref,
            out_iy_ref,
            out_iz_ref,
            out_has_melee_ref,
            out_melee_tgt_ref,
            out_mx_ref,
            out_my_ref,
            out_mz_ref,
            out_backstab_ref,
        )
        for ref, val in zip(out_refs, (*b_outs, *m_outs), strict=True):
            store_fn(ref.at[idx], val)

    return kernel


def ballistics_pairwise_select_pallas(
    agents: AgentState,
    *,
    eyes: jax.Array,
    fwd: jax.Array,
    shot_dir: jax.Array,
    fired: jax.Array,
    melee_struck: jax.Array,
    target_crouch_ads: jax.Array,
    melee_range: jax.Array,
    obst: _DynamicObstPack,
    interpret: bool = False,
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
]:
    """Run fused Pallas-Triton pairwise body-cylinder, near-miss, and melee target selection."""
    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    total_agents = batch_size * num_agents
    num_blocks = (total_agents + BALLISTICS_PALLAS_BLOCK_SIZE - 1) // BALLISTICS_PALLAS_BLOCK_SIZE
    padded_total = num_blocks * BALLISTICS_PALLAS_BLOCK_SIZE

    cfg = _PairwiseCfg(
        total_agents=total_agents,
        num_agents=num_agents,
        padded_total=padded_total,
        num_doors=obst.num_doors,
        doors_batched=obst.doors_batched,
        num_breakables=obst.num_breakables,
        breakables_batched=obst.breakables_batched,
    )
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    kernel = _make_pairwise_select_kernel(cfg, load_fn=triton_mod.load, store_fn=triton_mod.store)

    u8_s = jax.ShapeDtypeStruct((padded_total,), jnp.uint8)
    i32_s = jax.ShapeDtypeStruct((padded_total,), jnp.int32)
    f_s = jax.ShapeDtypeStruct((padded_total,), jnp.float32)
    nm_s = jax.ShapeDtypeStruct((num_agents * padded_total,), jnp.uint8)
    res = pl.pallas_call(
        kernel,
        out_shape=(u8_s, i32_s, f_s, i32_s, f_s, f_s, f_s, f_s, u8_s, i32_s, f_s, f_s, f_s, u8_s, nm_s),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret, num_warps=2),
        name="ballistics_pairwise_select_pallas",
    )(
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        eyes.astype(jnp.float32).reshape(total_agents, 3),
        fwd.astype(jnp.float32).reshape(total_agents, 3),
        shot_dir.astype(jnp.float32).reshape(total_agents, 3),
        agents.yaw.astype(jnp.float32).reshape(total_agents),
        agents.pitch.astype(jnp.float32).reshape(total_agents),
        agents.motor.lean_offsets.astype(jnp.float32).reshape(total_agents, 3),
        agents.stance.astype(jnp.int8).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        (agents.active_mask & agents.alive).astype(jnp.uint8).reshape(total_agents),
        target_crouch_ads.astype(jnp.uint8).reshape(total_agents),
        fired.astype(jnp.uint8).reshape(total_agents),
        melee_struck.astype(jnp.uint8).reshape(total_agents),
        melee_range.astype(jnp.float32).reshape(total_agents),
        obst.door_bounds,
        obst.door_blocking,
        obst.brk_bounds,
        obst.brk_intact,
    )

    def _ba(arr: jax.Array) -> jax.Array:
        return arr[:total_agents].reshape(batch_size, num_agents)

    pre_nm = jnp.swapaxes(res[14].reshape(num_agents, padded_total)[:, :total_agents], 0, 1).reshape(
        batch_size, num_agents, num_agents
    ) != jnp.uint8(0)
    return (
        _ba(res[0]) != jnp.uint8(0),
        _ba(res[1]),
        _ba(res[2]),
        _ba(res[3]),
        _ba(res[4]),
        jnp.stack([_ba(res[5]), _ba(res[6]), _ba(res[7])], axis=-1),
        _ba(res[8]) != jnp.uint8(0),
        _ba(res[9]),
        jnp.stack([_ba(res[10]), _ba(res[11]), _ba(res[12])], axis=-1),
        _ba(res[13]) != jnp.uint8(0),
        pre_nm,
    )


def _triton_shooter_obst_effects(
    refs: tuple[Any, Any, Any, Any, Any],
    *,
    eye: tuple[jax.Array, jax.Array, jax.Array],
    sdir: tuple[jax.Array, jax.Array, jax.Array],
    fired: jax.Array,
    bhit: jax.Array,
    bdist: jax.Array,
    b_idx: jax.Array,
    falloff_params: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    cfg: _ShooterDmgCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate single-ray closed-door/crate penetration attenuation and nearest breakable hit."""
    door_bounds_ref, door_blk_ref, brk_bounds_ref, brk_kind_ref, brk_intact_ref = refs
    base_d, min_d, f_start, f_end = falloff_params
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    pen_scale = jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), one, dtype=jnp.float32)

    if cfg.num_doors > 0:

        def d_body(d: jax.Array, crossed: jax.Array) -> jax.Array:
            chk = bhit & (~crossed)
            is_blk = chk & (load_fn(door_blk_ref.at[b_idx, d], mask=chk, other=jnp.uint8(0)) != jnp.uint8(0))
            d_row = (
                b_idx * jnp.int32(cfg.num_doors) + d
                if cfg.doors_batched
                else jnp.broadcast_to(d, (BALLISTICS_PALLAS_BLOCK_SIZE,))
            )
            bnds = tuple(load_fn(door_bounds_ref.at[d_row, c], mask=is_blk, other=zero) for c in range(6))
            hit, _ = _triton_ray_aabb(eye, sdir, bdist, bnds)
            return crossed | (is_blk & hit)

        crossed_door = jax.lax.fori_loop(
            jnp.int32(0), jnp.int32(cfg.num_doors), d_body, jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.bool_)
        )
        pen_scale = jnp.where(crossed_door, jnp.float32(CLOSED_DOOR_DAMAGE_SCALE), pen_scale)

    brk_k_out = jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.int32(NO_INDEX), dtype=jnp.int32)
    brk_dmg_out = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    if cfg.num_breakables > 0:
        max_ray_d = jnp.where(bhit, bdist, jnp.float32(_MAX_BALLISTIC_RANGE))

        def k_body(k: jax.Array, carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
            crossed_c, has_bk, best_k, best_bt = carry
            is_int = (fired | bhit) & (
                load_fn(brk_intact_ref.at[b_idx, k], mask=fired | bhit, other=jnp.uint8(0)) != jnp.uint8(0)
            )
            k_row = (
                b_idx * jnp.int32(cfg.num_breakables) + k
                if cfg.breakables_batched
                else jnp.broadcast_to(k, (BALLISTICS_PALLAS_BLOCK_SIZE,))
            )
            bnds = tuple(load_fn(brk_bounds_ref.at[k_row, c], mask=is_int, other=zero) for c in range(6))
            kind_k = load_fn(brk_kind_ref.at[k_row], mask=is_int, other=jnp.int8(0)).astype(jnp.int32)
            c_hit, _ = _triton_ray_aabb(eye, sdir, bdist, bnds)
            bk_hit, bk_t = _triton_ray_aabb(eye, sdir, max_ray_d, bnds)
            valid_bk = fired & is_int & bk_hit
            better_bk = valid_bk & ((~has_bk) | (bk_t < best_bt))
            return (
                crossed_c | (bhit & is_int & (kind_k == jnp.int32(BREAKABLE_CRATE)) & c_hit),
                has_bk | valid_bk,
                jnp.where(better_bk, k, best_k),
                jnp.where(better_bk, bk_t, best_bt),
            )

        crossed_crate, has_bk, best_k, best_bt = jax.lax.fori_loop(
            jnp.int32(0),
            jnp.int32(cfg.num_breakables),
            k_body,
            (
                jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.bool_),
                jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.bool_),
                brk_k_out,
                jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.float32(jnp.inf), jnp.float32),
            ),
        )
        pen_scale = jnp.where(crossed_crate, pen_scale * jnp.float32(INTACT_CRATE_DAMAGE_SCALE), pen_scale)
        brk_k_out = jnp.where(has_bk, best_k, jnp.int32(NO_INDEX))
        brk_dmg_out = jnp.where(has_bk, _triton_distance_falloff(best_bt, base_d, min_d, f_start, f_end), zero)

    return pen_scale, brk_k_out, brk_dmg_out


def _triton_shooter_dmg_compute(
    refs: tuple[Any, ...],
    *,
    safe_idx: jax.Array,
    b_idx: jax.Array,
    base_b: jax.Array,
    in_bounds: jax.Array,
    fired: jax.Array,
    bhit: jax.Array,
    mhit: jax.Array,
    cfg: _ShooterDmgCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute per-shooter bullet, melee, and breakable damages for active blocks."""
    (
        eyes_ref,
        shot_dir_ref,
        wid_ref,
        team_ref,
        in_spawn_ref,
        btgt_ref,
        bdist_ref,
        bgrp_ref,
        bedist_ref,
        mtgt_ref,
        mbs_ref,
        armour_loss_ref,
        melee_dmg_ref,
        melee_bonus_ref,
        dmg_wpn_ref,
        scalars_ref,
        door_bounds_ref,
        door_blk_ref,
        brk_bounds_ref,
        brk_kind_ref,
        brk_intact_ref,
    ) = refs
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    sc = tuple(load_fn(scalars_ref.at[jnp.int32(i)]) for i in range(8))

    my_team = load_fn(team_ref.at[safe_idx], mask=in_bounds, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    my_spawn = load_fn(in_spawn_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
    wid = load_fn(wid_ref.at[safe_idx], mask=in_bounds, other=jnp.int32(0))
    falloff_p = (
        load_fn(dmg_wpn_ref.at[wid, 0], mask=in_bounds, other=zero),
        load_fn(dmg_wpn_ref.at[wid, 1], mask=in_bounds, other=zero),
        load_fn(dmg_wpn_ref.at[wid, 2], mask=in_bounds, other=zero),
        load_fn(dmg_wpn_ref.at[wid, 3], mask=in_bounds, other=one),
    )
    eye = (
        load_fn(eyes_ref.at[safe_idx, 0], mask=fired | bhit, other=zero),
        load_fn(eyes_ref.at[safe_idx, 1], mask=fired | bhit, other=zero),
        load_fn(eyes_ref.at[safe_idx, 2], mask=fired | bhit, other=zero),
    )
    sdir = (
        load_fn(shot_dir_ref.at[safe_idx, 0], mask=fired | bhit, other=zero),
        load_fn(shot_dir_ref.at[safe_idx, 1], mask=fired | bhit, other=zero),
        load_fn(shot_dir_ref.at[safe_idx, 2], mask=fired | bhit, other=zero),
    )

    btgt = load_fn(btgt_ref.at[safe_idx], mask=bhit, other=jnp.int32(0))
    bdist = load_fn(bdist_ref.at[safe_idx], mask=bhit, other=zero)
    bgrp = load_fn(bgrp_ref.at[safe_idx], mask=bhit, other=jnp.int32(0))
    bedist = load_fn(bedist_ref.at[safe_idx], mask=bhit, other=zero)
    btgt_flat = base_b + btgt
    btgt_team = load_fn(team_ref.at[btgt_flat], mask=bhit, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    btgt_spawn = load_fn(in_spawn_ref.at[btgt_flat], mask=bhit, other=jnp.uint8(0)) != jnp.uint8(0)
    b_same_team = (my_team == btgt_team) & (my_team != jnp.int32(TEAM_NONE))

    hg0 = load_fn(dmg_wpn_ref.at[wid, 4], mask=bhit, other=one)
    hg1 = load_fn(dmg_wpn_ref.at[wid, 5], mask=bhit, other=one)
    hg2 = load_fn(dmg_wpn_ref.at[wid, 6], mask=bhit, other=one)
    pen_pow = load_fn(dmg_wpn_ref.at[wid, 7], mask=bhit, other=zero)
    hg_mult = jnp.where(bgrp == jnp.int32(1), hg1, jnp.where(bgrp == jnp.int32(2), hg2, hg0))
    ahg_mult = jnp.where(bgrp == jnp.int32(1), sc[2], jnp.where(bgrp == jnp.int32(2), sc[3], sc[1]))
    tgt_loss = (
        load_fn(armour_loss_ref.at[btgt_flat], mask=bhit, other=zero)
        if cfg.has_agent_armour
        else jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), sc[0], dtype=jnp.float32)
    )
    arm_fac = jnp.where(tgt_loss > zero, jnp.where(pen_pow > tgt_loss, ahg_mult * sc[4], zero), one)
    pen_scale, brk_k_out, brk_dmg_out = _triton_shooter_obst_effects(
        (door_bounds_ref, door_blk_ref, brk_bounds_ref, brk_kind_ref, brk_intact_ref),
        eye=eye,
        sdir=sdir,
        fired=fired,
        bhit=bhit,
        bdist=bdist,
        b_idx=b_idx,
        falloff_params=falloff_p,
        cfg=cfg,
        load_fn=load_fn,
    )
    raw_b = _triton_distance_falloff(bedist, *falloff_p) * hg_mult * arm_fac * pen_scale
    raw_b = jnp.where(my_team != jnp.int32(cfg.attacking_team), raw_b * sc[7], raw_b)
    scaled_b = jnp.where(b_same_team, raw_b * jnp.where(my_spawn | btgt_spawn, sc[6], sc[5]), raw_b)
    bdmg_out = jnp.where(bhit, _triton_engine_health_taken(scaled_b), zero)
    btgt_out = jnp.where(bhit, btgt, jnp.int32(NO_INDEX))

    mtgt = load_fn(mtgt_ref.at[safe_idx], mask=mhit, other=jnp.int32(0))
    mbs = load_fn(mbs_ref.at[safe_idx], mask=mhit, other=jnp.uint8(0)) != jnp.uint8(0)
    mtgt_flat = base_b + mtgt
    mtgt_team = load_fn(team_ref.at[mtgt_flat], mask=mhit, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    mtgt_spawn = load_fn(in_spawn_ref.at[mtgt_flat], mask=mhit, other=jnp.uint8(0)) != jnp.uint8(0)
    m_same_team = (my_team == mtgt_team) & (my_team != jnp.int32(TEAM_NONE))
    m_front = load_fn(melee_dmg_ref.at[safe_idx], mask=mhit, other=zero)
    raw_m = jnp.where(mbs, m_front + load_fn(melee_bonus_ref.at[safe_idx], mask=mhit, other=zero), m_front)
    scaled_m = jnp.where(m_same_team, raw_m * jnp.where(my_spawn | mtgt_spawn, sc[6], sc[5]), raw_m)
    return (
        btgt_out,
        bdmg_out,
        jnp.where(mhit, mtgt, jnp.int32(NO_INDEX)),
        jnp.where(mhit, _triton_engine_health_taken(scaled_m), zero),
        brk_k_out,
        brk_dmg_out,
    )


def _make_shooter_damage_kernel(cfg: _ShooterDmgCfg, *, load_fn: Any, store_fn: Any) -> Any:
    """Create the fused Pallas-Triton kernel for per-shooter bullet, melee, and breakable damage."""

    def kernel(  # noqa: PLR0917
        eyes_ref: Any,
        shot_dir_ref: Any,
        wid_ref: Any,
        team_ref: Any,
        in_spawn_ref: Any,
        fired_ref: Any,
        bhit_ref: Any,
        btgt_ref: Any,
        bdist_ref: Any,
        bgrp_ref: Any,
        bedist_ref: Any,
        mhit_ref: Any,
        mtgt_ref: Any,
        mbs_ref: Any,
        armour_loss_ref: Any,
        melee_dmg_ref: Any,
        melee_bonus_ref: Any,
        dmg_wpn_ref: Any,
        scalars_ref: Any,
        door_bounds_ref: Any,
        door_blk_ref: Any,
        brk_bounds_ref: Any,
        brk_kind_ref: Any,
        brk_intact_ref: Any,
        out_btgt_ref: Any,
        out_bdmg_ref: Any,
        out_mtgt_ref: Any,
        out_mdmg_ref: Any,
        out_brk_k_ref: Any,
        out_brk_dmg_ref: Any,
    ) -> None:
        bid = pl.program_id(0)
        idx = bid * jnp.int32(BALLISTICS_PALLAS_BLOCK_SIZE) + jnp.arange(BALLISTICS_PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(cfg.total_agents)
        safe_idx = jnp.where(in_bounds, idx, jnp.int32(0))
        b_idx = safe_idx // jnp.int32(cfg.num_agents)
        base_b = b_idx * jnp.int32(cfg.num_agents)
        z_vec = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
        no_idx_vec = jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.int32(NO_INDEX), dtype=jnp.int32)

        fired = in_bounds & (load_fn(fired_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        bhit = in_bounds & (load_fn(bhit_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        mhit = in_bounds & (load_fn(mhit_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))

        refs = (
            eyes_ref,
            shot_dir_ref,
            wid_ref,
            team_ref,
            in_spawn_ref,
            btgt_ref,
            bdist_ref,
            bgrp_ref,
            bedist_ref,
            mtgt_ref,
            mbs_ref,
            armour_loss_ref,
            melee_dmg_ref,
            melee_bonus_ref,
            dmg_wpn_ref,
            scalars_ref,
            door_bounds_ref,
            door_blk_ref,
            brk_bounds_ref,
            brk_kind_ref,
            brk_intact_ref,
        )
        outs = jax.lax.cond(
            _any_lane_triton(fired | bhit | mhit),
            lambda: _triton_shooter_dmg_compute(
                refs,
                safe_idx=safe_idx,
                b_idx=b_idx,
                base_b=base_b,
                in_bounds=in_bounds,
                fired=fired,
                bhit=bhit,
                mhit=mhit,
                cfg=cfg,
                load_fn=load_fn,
            ),
            lambda: (no_idx_vec, z_vec, no_idx_vec, z_vec, no_idx_vec, z_vec),
        )
        for ref, val in zip(
            (out_btgt_ref, out_bdmg_ref, out_mtgt_ref, out_mdmg_ref, out_brk_k_ref, out_brk_dmg_ref), outs, strict=True
        ):
            store_fn(ref.at[idx], val)

    return kernel


def _triton_victim_scan(
    refs: tuple[Any, ...],
    *,
    a_idx: jax.Array,
    base_b: jax.Array,
    in_bounds: jax.Array,
    my_team: jax.Array,
    my_eye: tuple[jax.Array, jax.Array, jax.Array],
    num_agents: int,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Scan all shooters ``i`` in lane ``b`` to accumulate damage taken, best killer, and suppression."""
    (
        team_ref,
        eyes_ref,
        fwd_ref,
        wid_ref,
        dmg_wpn_ref,
        btgt_ref,
        bdmg_ref,
        mtgt_ref,
        mdmg_ref,
        pre_nm_ref,
        nm_los_ref,
    ) = refs
    my_ex, my_ey, my_ez = my_eye
    zero = jnp.float32(0.0)
    r_sq, max_r = jnp.float32(NEAR_MISS_RADIUS * NEAR_MISS_RADIUS), jnp.float32(_MAX_BALLISTIC_RANGE)
    z_vec = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    init_v = (z_vec, z_vec, jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.int32), z_vec)

    def v_body(i: jax.Array, carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        dmg_taken, max_dmg, best_killer, supp_sum = carry
        i_flat = base_b + i
        hit_b = in_bounds & (load_fn(btgt_ref.at[i_flat], mask=in_bounds, other=jnp.int32(NO_INDEX)) == a_idx)
        hit_m = in_bounds & (load_fn(mtgt_ref.at[i_flat], mask=in_bounds, other=jnp.int32(NO_INDEX)) == a_idx)
        dmg_i = jnp.where(hit_b, load_fn(bdmg_ref.at[i_flat], mask=hit_b, other=zero), zero) + jnp.where(
            hit_m, load_fn(mdmg_ref.at[i_flat], mask=hit_m, other=zero), zero
        )
        better_k = dmg_i > max_dmg

        p_nm = in_bounds & (load_fn(pre_nm_ref.at[i_flat, a_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        i_team = load_fn(team_ref.at[i_flat], mask=hit_b | p_nm, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
        same_t = (i != a_idx) & (i_team == my_team) & (i_team != jnp.int32(TEAM_NONE))
        dir_supp = hit_b & (~same_t)
        nm_ok = (
            p_nm
            & (~dir_supp)
            & (load_fn(nm_los_ref.at[i_flat, a_idx], mask=p_nm & (~dir_supp), other=jnp.uint8(0)) != jnp.uint8(0))
        )
        i_wid = load_fn(wid_ref.at[i_flat], mask=dir_supp | nm_ok, other=jnp.int32(0))
        s_inc = load_fn(dmg_wpn_ref.at[i_wid, 8], mask=dir_supp | nm_ok, other=zero)
        ddx = my_ex - load_fn(eyes_ref.at[i_flat, 0], mask=nm_ok, other=zero)
        ddy = my_ey - load_fn(eyes_ref.at[i_flat, 1], mask=nm_ok, other=zero)
        ddz = my_ez - load_fn(eyes_ref.at[i_flat, 2], mask=nm_ok, other=zero)
        i_fx = load_fn(fwd_ref.at[i_flat, 0], mask=nm_ok, other=zero)
        i_fy = load_fn(fwd_ref.at[i_flat, 1], mask=nm_ok, other=zero)
        i_fz = load_fn(fwd_ref.at[i_flat, 2], mask=nm_ok, other=zero)
        proj = jnp.clip(ddx * i_fx + ddy * i_fy + ddz * i_fz, zero, max_r)
        rx, ry, rz = ddx - proj * i_fx, ddy - proj * i_fy, ddz - proj * i_fz
        near_s = s_inc * jnp.maximum(jnp.float32(1.0) - (rx * rx + ry * ry + rz * rz) / r_sq, zero)
        return (
            dmg_taken + dmg_i,
            jnp.where(better_k, dmg_i, max_dmg),
            jnp.where(better_k, i, best_killer),
            supp_sum + jnp.where(dir_supp, s_inc, jnp.where(nm_ok, near_s, zero)),
        )

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(num_agents), v_body, init_v)


def _make_victim_accumulate_kernel(*, total_agents: int, num_agents: int, load_fn: Any, store_fn: Any) -> Any:
    """Create the fused Pallas-Triton kernel for per-agent damage/death/killer/suppression accumulation."""

    def kernel(  # noqa: PLR0917
        health_ref: Any,
        active_ref: Any,
        alive_ref: Any,
        team_ref: Any,
        eyes_ref: Any,
        fwd_ref: Any,
        wid_ref: Any,
        dmg_wpn_ref: Any,
        btgt_ref: Any,
        bdmg_ref: Any,
        mtgt_ref: Any,
        mdmg_ref: Any,
        pre_nm_ref: Any,
        nm_los_ref: Any,
        out_health_ref: Any,
        out_alive_ref: Any,
        out_deaths_ref: Any,
        out_dmg_taken_ref: Any,
        out_dmg_dealt_ref: Any,
        out_team_dmg_ref: Any,
        out_supp_ref: Any,
        out_killer_ref: Any,
        out_has_killer_ref: Any,
    ) -> None:
        bid = pl.program_id(0)
        idx = bid * jnp.int32(BALLISTICS_PALLAS_BLOCK_SIZE) + jnp.arange(BALLISTICS_PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(total_agents)
        safe_idx = jnp.where(in_bounds, idx, jnp.int32(0))
        b_idx = safe_idx // jnp.int32(num_agents)
        a_idx = safe_idx - b_idx * jnp.int32(num_agents)
        base_b = b_idx * jnp.int32(num_agents)
        zero = jnp.float32(0.0)

        cur_hp = load_fn(health_ref.at[safe_idx], mask=in_bounds, other=zero)
        is_active = in_bounds & (load_fn(active_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        is_alive = in_bounds & (load_fn(alive_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        my_team = load_fn(team_ref.at[safe_idx], mask=in_bounds, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
        my_eye = (
            load_fn(eyes_ref.at[safe_idx, 0], mask=in_bounds, other=zero),
            load_fn(eyes_ref.at[safe_idx, 1], mask=in_bounds, other=zero),
            load_fn(eyes_ref.at[safe_idx, 2], mask=in_bounds, other=zero),
        )
        v_refs = (
            team_ref,
            eyes_ref,
            fwd_ref,
            wid_ref,
            dmg_wpn_ref,
            btgt_ref,
            bdmg_ref,
            mtgt_ref,
            mdmg_ref,
            pre_nm_ref,
            nm_los_ref,
        )
        dmg_taken, max_dmg, best_killer, supp_sum = _triton_victim_scan(
            v_refs,
            a_idx=a_idx,
            base_b=base_b,
            in_bounds=in_bounds,
            my_team=my_team,
            my_eye=my_eye,
            num_agents=num_agents,
            load_fn=load_fn,
        )

        new_hp = jnp.where(
            is_active & is_alive,
            jnp.clip(cur_hp - dmg_taken, zero, jnp.float32(FULL_HEALTH)),
            jnp.where(is_active, cur_hp, zero),
        )
        died = is_active & is_alive & (new_hp <= zero)

        my_bt = load_fn(btgt_ref.at[safe_idx], mask=in_bounds, other=jnp.int32(NO_INDEX))
        my_bd = load_fn(bdmg_ref.at[safe_idx], mask=in_bounds, other=zero)
        my_mt = load_fn(mtgt_ref.at[safe_idx], mask=in_bounds, other=jnp.int32(NO_INDEX))
        my_md = load_fn(mdmg_ref.at[safe_idx], mask=in_bounds, other=zero)

        has_bt = in_bounds & (my_bt >= jnp.int32(0))
        bt_row = base_b + jnp.maximum(my_bt, jnp.int32(0))
        bt_team = load_fn(team_ref.at[bt_row], mask=has_bt, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
        bt_same = has_bt & (my_team == bt_team) & (my_team != jnp.int32(TEAM_NONE))
        bt_enemy = has_bt & (my_team != bt_team) & (my_team != jnp.int32(TEAM_NONE)) & (bt_team != jnp.int32(TEAM_NONE))

        has_mt = in_bounds & (my_mt >= jnp.int32(0))
        mt_row = base_b + jnp.maximum(my_mt, jnp.int32(0))
        mt_team = load_fn(team_ref.at[mt_row], mask=has_mt, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
        mt_same = has_mt & (my_team == mt_team) & (my_team != jnp.int32(TEAM_NONE))
        mt_enemy = has_mt & (my_team != mt_team) & (my_team != jnp.int32(TEAM_NONE)) & (mt_team != jnp.int32(TEAM_NONE))

        outs = (
            new_hp,
            (is_alive & (~died)).astype(jnp.uint8),
            died.astype(jnp.int32),
            dmg_taken,
            jnp.where(bt_enemy, my_bd, zero) + jnp.where(mt_enemy, my_md, zero),
            jnp.where(bt_same, my_bd, zero) + jnp.where(mt_same, my_md, zero),
            jnp.minimum(supp_sum, jnp.float32(MAX_LEVEL)),
            best_killer,
            (died & (max_dmg > zero)).astype(jnp.uint8),
        )
        out_refs = (
            out_health_ref,
            out_alive_ref,
            out_deaths_ref,
            out_dmg_taken_ref,
            out_dmg_dealt_ref,
            out_team_dmg_ref,
            out_supp_ref,
            out_killer_ref,
            out_has_killer_ref,
        )
        for ref, val in zip(out_refs, outs, strict=True):
            store_fn(ref.at[idx], val)

    return kernel


def ballistics_resolve_and_accumulate_pallas(
    agents: AgentState,
    wt: Any,
    *,
    wid: jax.Array,
    eyes: jax.Array,
    fwd: jax.Array,
    shot_dir: jax.Array,
    fired: jax.Array,
    bullet_hit: jax.Array,
    nearest_target: jax.Array,
    nearest_dist: jax.Array,
    nearest_group: jax.Array,
    nearest_eye_dist: jax.Array,
    melee_hit: jax.Array,
    melee_target: jax.Array,
    melee_is_backstab: jax.Array,
    pre_near_miss: jax.Array,
    near_miss_los: jax.Array,
    in_spawn: jax.Array,
    obst: _DynamicObstPack,
    attacking_team: int,
    melee_damage: jax.Array,
    melee_behind_bonus: jax.Array,
    default_spawn_ff_scale: float,
    has_breakables_output: bool,
    interpret: bool = False,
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
    jax.Array | None,
]:
    """Resolve per-shooter damages and accumulate per-victim health/deaths/kills/suppression."""
    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    total_agents = batch_size * num_agents
    num_blocks = (total_agents + BALLISTICS_PALLAS_BLOCK_SIZE - 1) // BALLISTICS_PALLAS_BLOCK_SIZE
    padded_total = num_blocks * BALLISTICS_PALLAS_BLOCK_SIZE

    dmg_wpn = _pack_damage_tables(wt)
    spawn_ff = (
        jnp.float32(default_spawn_ff_scale)
        if wt.friendly_fire_spawn_scale is None
        else wt.friendly_fire_spawn_scale.astype(jnp.float32)
    )
    def_dmg = jnp.float32(1.0) if wt.defender_damage_scale is None else wt.defender_damage_scale.astype(jnp.float32)
    scalars = jnp.stack(
        [
            wt.armour_loss.astype(jnp.float32),
            wt.armour_hitgroup_mult[0].astype(jnp.float32),
            wt.armour_hitgroup_mult[1].astype(jnp.float32),
            wt.armour_hitgroup_mult[2].astype(jnp.float32),
            wt.armour_pen_damage_scale.astype(jnp.float32),
            wt.friendly_fire_scale.astype(jnp.float32),
            spawn_ff,
            def_dmg,
        ],
        axis=0,
    )
    armour_arr = (
        wt.agent_armour_loss.astype(jnp.float32).reshape(total_agents)
        if wt.agent_armour_loss is not None
        else jnp.zeros((1,), dtype=jnp.float32)
    )

    s_cfg = _ShooterDmgCfg(
        total_agents=total_agents,
        num_agents=num_agents,
        num_weapons=int(wt.clip_size.shape[0]),
        has_agent_armour=wt.agent_armour_loss is not None,
        num_doors=obst.num_doors,
        doors_batched=obst.doors_batched,
        num_breakables=obst.num_breakables,
        breakables_batched=obst.breakables_batched,
        attacking_team=attacking_team,
    )
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    s_kernel = _make_shooter_damage_kernel(s_cfg, load_fn=triton_mod.load, store_fn=triton_mod.store)
    i32_s = jax.ShapeDtypeStruct((padded_total,), jnp.int32)
    f_s = jax.ShapeDtypeStruct((padded_total,), jnp.float32)
    u8_s = jax.ShapeDtypeStruct((padded_total,), jnp.uint8)

    btgt_p, bdmg_p, mtgt_p, mdmg_p, brk_k_p, brk_dmg_p = pl.pallas_call(
        s_kernel,
        out_shape=(i32_s, f_s, i32_s, f_s, i32_s, f_s),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret, num_warps=2),
        name="ballistics_shooter_damage_pallas",
    )(
        eyes.astype(jnp.float32).reshape(total_agents, 3),
        shot_dir.astype(jnp.float32).reshape(total_agents, 3),
        wid.astype(jnp.int32).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        in_spawn.astype(jnp.uint8).reshape(total_agents),
        fired.astype(jnp.uint8).reshape(total_agents),
        bullet_hit.astype(jnp.uint8).reshape(total_agents),
        nearest_target.astype(jnp.int32).reshape(total_agents),
        nearest_dist.astype(jnp.float32).reshape(total_agents),
        nearest_group.astype(jnp.int32).reshape(total_agents),
        nearest_eye_dist.astype(jnp.float32).reshape(total_agents),
        melee_hit.astype(jnp.uint8).reshape(total_agents),
        melee_target.astype(jnp.int32).reshape(total_agents),
        melee_is_backstab.astype(jnp.uint8).reshape(total_agents),
        armour_arr,
        melee_damage.astype(jnp.float32).reshape(total_agents),
        melee_behind_bonus.astype(jnp.float32).reshape(total_agents),
        dmg_wpn,
        scalars,
        obst.door_bounds,
        obst.door_blocking,
        obst.brk_bounds,
        obst.brk_kind,
        obst.brk_intact,
    )

    v_kernel = _make_victim_accumulate_kernel(
        total_agents=total_agents, num_agents=num_agents, load_fn=triton_mod.load, store_fn=triton_mod.store
    )
    hp_p, alive_p, deaths_p, dtaken_p, ddealt_p, tdmg_p, supp_p, killer_p, hk_p = pl.pallas_call(
        v_kernel,
        out_shape=(f_s, u8_s, i32_s, f_s, f_s, f_s, f_s, i32_s, u8_s),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret, num_warps=2),
        name="ballistics_victim_accumulate_pallas",
    )(
        agents.health.astype(jnp.float32).reshape(total_agents),
        agents.active_mask.astype(jnp.uint8).reshape(total_agents),
        agents.alive.astype(jnp.uint8).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        eyes.astype(jnp.float32).reshape(total_agents, 3),
        fwd.astype(jnp.float32).reshape(total_agents, 3),
        wid.astype(jnp.int32).reshape(total_agents),
        dmg_wpn,
        btgt_p[:total_agents],
        bdmg_p[:total_agents],
        mtgt_p[:total_agents],
        mdmg_p[:total_agents],
        pre_near_miss.astype(jnp.uint8).reshape(total_agents, num_agents),
        near_miss_los.astype(jnp.uint8).reshape(total_agents, num_agents),
    )

    def _ba(arr: jax.Array) -> jax.Array:
        return arr[:total_agents].reshape(batch_size, num_agents)

    best_killer = _ba(killer_p)
    has_killer = _ba(hk_p) != jnp.uint8(0)
    safe_k = jnp.clip(best_killer, 0, max(0, num_agents - 1))
    killer_team = jnp.take_along_axis(agents.team, safe_k, axis=1)
    is_same = (killer_team == agents.team) & (agents.team != TEAM_NONE)
    is_enemy = (killer_team != agents.team) & (killer_team != TEAM_NONE) & (agents.team != TEAM_NONE)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    kills = (
        jnp.zeros((batch_size, num_agents), dtype=jnp.int32)
        .at[b_idx, safe_k]
        .add((has_killer & is_enemy).astype(jnp.int32))
    )
    team_kills = (
        jnp.zeros((batch_size, num_agents), dtype=jnp.int32)
        .at[b_idx, safe_k]
        .add((has_killer & is_same).astype(jnp.int32))
    )

    breakable_damage: jax.Array | None = None
    if has_breakables_output and obst.num_breakables > 0:
        brk_k_ba, brk_dmg_ba = _ba(brk_k_p), _ba(brk_dmg_p)
        safe_bk = jnp.clip(brk_k_ba, 0, obst.num_breakables - 1)
        breakable_damage = (
            jnp.zeros((batch_size, obst.num_breakables), dtype=jnp.float32)
            .at[b_idx, safe_bk]
            .add(jnp.where(brk_k_ba >= jnp.int32(0), brk_dmg_ba, jnp.float32(0.0)))
        )

    return (
        _ba(hp_p),
        _ba(alive_p) != jnp.uint8(0),
        _ba(ddealt_p),
        _ba(dtaken_p),
        _ba(tdmg_p),
        kills,
        team_kills,
        _ba(deaths_p),
        _ba(supp_p),
        breakable_damage,
    )


__all__ = [
    "BALLISTICS_PALLAS_BLOCK_SIZE",
    "_prepare_ballistics_obstacles",
    "ballistics_pairwise_select_pallas",
    "ballistics_resolve_and_accumulate_pallas",
    "ballistics_weapon_lifecycle_pallas",
    "resolve_ballistics_use_pallas",
    "supports_pallas_ballistics",
]
