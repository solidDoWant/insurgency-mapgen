"""Fused Pallas-Triton GPU kernels for ``mapgen.sim.core.ballistics`` with CPU interpret support.

Accelerates the dominant memory-bound pairwise hit-selection, dynamic-obstacle, damage,
and suppression stages of ``step_ballistics`` using 2 fused kernels over flattened
``N = B * A`` agents in blocks of ``BALLISTICS_PALLAS_BLOCK_SIZE = 128``:

- ``ballistics_pairwise_select_pallas``: scans ``j in 0..A-1`` in registers with
  per-block early-out for non-firing/non-melee blocks to evaluate all 4 stance body
  cylinders (including lean and crouch-ADS head shifts), select the nearest body hit,
  mark near-miss suppression candidates (written directly in ``[B, A, A]`` order with
  zero transpose), and select the nearest unobstructed knife melee target.
- ``ballistics_damage_and_accumulate_pallas``: single fused kernel replacing both
  per-shooter damage calculation and per-victim accumulation, with per-shooter early-out
  (skipping non-firing/non-melee shooters in 1 byte load) and per-block early-out for
  bullet/melee/breakable AABB checks, avoiding ``[B, A, A]``, ``[B, A, D]``, and
  ``[B, A, K]`` HBM tensors.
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
    AgentState,
    SimStaticTables,
    WorldDynamicState,
)
from mapgen.sim.hullfield import STANCE_HEIGHTS
from mapgen.sim.jaxsuppression import MAX_LEVEL, NEAR_MISS_RADIUS

BALLISTICS_PALLAS_BLOCK_SIZE: Final[int] = 128

_GROUP_CHEST: Final[int] = 0
_GROUP_HEAD: Final[int] = 1
_GROUP_LIMB: Final[int] = 2

_BODY_HEIGHT_STAND: Final[float] = float(STANCE_HEIGHTS[0])
_BODY_HEIGHT_CROUCH: Final[float] = float(STANCE_HEIGHTS[1])
_BODY_HEIGHT_PRONE: Final[float] = float(STANCE_HEIGHTS[2])
_CROUCH_ADS_HEAD_Z_LO: Final[float] = 52.0
_CROUCH_ADS_HEAD_Z_HI: Final[float] = 61.0

_MAX_BALLISTIC_RANGE: Final[float] = 4096.0
_PARALLEL_EPS: Final[float] = 1e-6

_KNIFE_STAND_REACH_OFFSET: Final[float] = 4.0
_KNIFE_CROUCH_ON_STAND_REACH_OFFSET: Final[float] = 16.0
_KNIFE_PRONE_REACH_OFFSET: Final[float] = 10.0
_KNIFE_HIT_CONE_HALF_DEG: Final[float] = 40.0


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
    num_doors: int
    doors_batched: bool
    num_breakables: int
    breakables_batched: bool


@dataclass(frozen=True, slots=True)
class _AccumCfg:
    total_agents: int
    num_agents: int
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
    is_prone = tstance == jnp.int32(STANCE_PRONE)
    is_crouch = tstance == jnp.int32(STANCE_CROUCH)
    pos_inf = jnp.float32(jnp.inf)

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

    ht = jnp.where(h_hit, h_t, pos_inf)
    ct = jnp.where(c_hit, c_t, pos_inf)
    st = jnp.where(s_hit, s_t, pos_inf)
    lt = jnp.where(l_hit, l_t, pos_inf)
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
    """Scan all targets ``j`` for nearest bullet body hit and write ``pre_near_miss`` directly in ``[N, A]`` order."""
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
    ex, ey, ez = (load_fn(eyes_ref.at[safe_idx, c], mask=fired, other=zero) for c in range(3))
    fx, fy, fz = (load_fn(fwd_ref.at[safe_idx, c], mask=fired, other=zero) for c in range(3))
    sdx, sdy, sdz = (load_fn(shot_dir_ref.at[safe_idx, c], mask=fired, other=zero) for c in range(3))
    my_team = load_fn(team_ref.at[safe_idx], mask=fired, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    r_sq, max_r = jnp.float32(NEAR_MISS_RADIUS * NEAR_MISS_RADIUS), jnp.float32(_MAX_BALLISTIC_RANGE)
    idx_row = idx * jnp.int32(cfg.num_agents)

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
            tuple(load_fn(pos_ref.at[j_flat, c], mask=cand_j, other=zero) for c in range(3)),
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
        store_fn(out_pre_nm_ref.at[idx_row + j], pre_nm.astype(jnp.uint8))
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
    ex, ey, ez = (load_fn(eyes_ref.at[safe_idx, c], mask=melee_struck, other=zero) for c in range(3))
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
        tpx, tpy, tpz = (load_fn(pos_ref.at[j_flat, c], mask=cand_j, other=zero) for c in range(3))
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
            idx_row = idx * jnp.int32(cfg.num_agents)

            def z_body(j: jax.Array, _: jax.Array) -> jax.Array:
                store_fn(out_pre_nm_ref.at[idx_row + j], u8_zero)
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
    nm_s = jax.ShapeDtypeStruct((padded_total * num_agents,), jnp.uint8)
    res = pl.pallas_call(
        kernel,
        out_shape=(u8_s, i32_s, f_s, i32_s, f_s, f_s, f_s, f_s, u8_s, i32_s, f_s, f_s, f_s, u8_s, nm_s),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret, num_warps=4),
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

    pre_nm = res[14][: total_agents * num_agents].reshape(batch_size, num_agents, num_agents) != jnp.uint8(0)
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


def _triton_eval_bullet_dmg(
    refs: tuple[Any, ...],
    *,
    shooter_flat: jax.Array,
    victim_flat: jax.Array,
    b_idx: jax.Array,
    active: jax.Array,
    sc: tuple[jax.Array, ...],
    cfg: _AccumCfg,
    load_fn: Any,
) -> jax.Array:
    """Compute rounded bullet damage from ``shooter_flat`` to ``victim_flat`` (including door/crate attenuation)."""
    (
        eyes_ref,
        shot_dir_ref,
        wid_ref,
        team_ref,
        in_spawn_ref,
        bdist_ref,
        bgrp_ref,
        bedist_ref,
        armour_loss_ref,
        dmg_wpn_ref,
        door_bounds_ref,
        door_blk_ref,
        brk_bounds_ref,
        brk_kind_ref,
        brk_intact_ref,
    ) = refs
    zero, one = jnp.float32(0.0), jnp.float32(1.0)

    s_team = load_fn(team_ref.at[shooter_flat], mask=active, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    v_team = load_fn(team_ref.at[victim_flat], mask=active, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    same_team = (s_team == v_team) & (s_team != jnp.int32(TEAM_NONE))
    s_spawn = load_fn(in_spawn_ref.at[shooter_flat], mask=active, other=jnp.uint8(0)) != jnp.uint8(0)
    v_spawn = load_fn(in_spawn_ref.at[victim_flat], mask=active, other=jnp.uint8(0)) != jnp.uint8(0)

    wid = load_fn(wid_ref.at[shooter_flat], mask=active, other=jnp.int32(0))
    bdist = load_fn(bdist_ref.at[shooter_flat], mask=active, other=zero)
    bgrp = load_fn(bgrp_ref.at[shooter_flat], mask=active, other=jnp.int32(0))
    bedist = load_fn(bedist_ref.at[shooter_flat], mask=active, other=zero)

    base_d, min_d, f_start = (load_fn(dmg_wpn_ref.at[wid, c], mask=active, other=zero) for c in range(3))
    f_end, hg0, hg1, hg2 = (load_fn(dmg_wpn_ref.at[wid, c], mask=active, other=one) for c in (3, 4, 5, 6))
    pen_pow = load_fn(dmg_wpn_ref.at[wid, 7], mask=active, other=zero)

    hg_mult = jnp.where(bgrp == jnp.int32(1), hg1, jnp.where(bgrp == jnp.int32(2), hg2, hg0))
    ahg_mult = jnp.where(bgrp == jnp.int32(1), sc[2], jnp.where(bgrp == jnp.int32(2), sc[3], sc[1]))
    tgt_loss = (
        load_fn(armour_loss_ref.at[victim_flat], mask=active, other=zero)
        if cfg.has_agent_armour
        else jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), sc[0], dtype=jnp.float32)
    )
    arm_fac = jnp.where(tgt_loss > zero, jnp.where(pen_pow > tgt_loss, ahg_mult * sc[4], zero), one)

    pen_scale = jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), one, dtype=jnp.float32)
    if cfg.num_doors > 0 or cfg.num_breakables > 0:
        eye = tuple(load_fn(eyes_ref.at[shooter_flat, c], mask=active, other=zero) for c in range(3))
        sdir = tuple(load_fn(shot_dir_ref.at[shooter_flat, c], mask=active, other=zero) for c in range(3))
        if cfg.num_doors > 0:

            def d_body(d: jax.Array, crossed: jax.Array) -> jax.Array:
                chk = active & (~crossed)
                is_blk = chk & (load_fn(door_blk_ref.at[b_idx, d], mask=chk, other=jnp.uint8(0)) != jnp.uint8(0))
                d_row = (
                    b_idx * jnp.int32(cfg.num_doors) + d
                    if cfg.doors_batched
                    else jnp.broadcast_to(d, (BALLISTICS_PALLAS_BLOCK_SIZE,))
                )
                bnds = tuple(load_fn(door_bounds_ref.at[d_row, c], mask=is_blk, other=zero) for c in range(6))
                hit, _ = _triton_ray_aabb(eye, sdir, bdist, bnds)
                return crossed | (is_blk & hit)

            crossed_d = jax.lax.fori_loop(
                jnp.int32(0), jnp.int32(cfg.num_doors), d_body, jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.bool_)
            )
            pen_scale = jnp.where(crossed_d, jnp.float32(CLOSED_DOOR_DAMAGE_SCALE), pen_scale)
        if cfg.num_breakables > 0:

            def k_body(k: jax.Array, crossed: jax.Array) -> jax.Array:
                chk = active & (~crossed)
                is_int = chk & (load_fn(brk_intact_ref.at[b_idx, k], mask=chk, other=jnp.uint8(0)) != jnp.uint8(0))
                k_row = (
                    b_idx * jnp.int32(cfg.num_breakables) + k
                    if cfg.breakables_batched
                    else jnp.broadcast_to(k, (BALLISTICS_PALLAS_BLOCK_SIZE,))
                )
                kind_k = load_fn(brk_kind_ref.at[k_row], mask=is_int, other=jnp.int8(0)).astype(jnp.int32)
                is_crate = is_int & (kind_k == jnp.int32(BREAKABLE_CRATE))
                bnds = tuple(load_fn(brk_bounds_ref.at[k_row, c], mask=is_crate, other=zero) for c in range(6))
                hit, _ = _triton_ray_aabb(eye, sdir, bdist, bnds)
                return crossed | (is_crate & hit)

            crossed_c = jax.lax.fori_loop(
                jnp.int32(0),
                jnp.int32(cfg.num_breakables),
                k_body,
                jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.bool_),
            )
            pen_scale = jnp.where(crossed_c, pen_scale * jnp.float32(INTACT_CRATE_DAMAGE_SCALE), pen_scale)

    raw_b = _triton_distance_falloff(bedist, base_d, min_d, f_start, f_end) * hg_mult * arm_fac * pen_scale
    raw_b = jnp.where(s_team != jnp.int32(cfg.attacking_team), raw_b * sc[7], raw_b)
    scaled_b = jnp.where(same_team, raw_b * jnp.where(s_spawn | v_spawn, sc[6], sc[5]), raw_b)
    return jnp.where(active, _triton_engine_health_taken(scaled_b), zero)


def _triton_eval_melee_dmg(
    refs: tuple[Any, Any, Any, Any, Any],
    *,
    shooter_flat: jax.Array,
    victim_flat: jax.Array,
    active: jax.Array,
    sc: tuple[jax.Array, ...],
    load_fn: Any,
) -> jax.Array:
    """Compute rounded knife melee damage from ``shooter_flat`` to ``victim_flat``."""
    team_ref, in_spawn_ref, mbs_ref, melee_dmg_ref, melee_bonus_ref = refs
    zero = jnp.float32(0.0)
    s_team = load_fn(team_ref.at[shooter_flat], mask=active, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    v_team = load_fn(team_ref.at[victim_flat], mask=active, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    same_team = (s_team == v_team) & (s_team != jnp.int32(TEAM_NONE))
    s_spawn = load_fn(in_spawn_ref.at[shooter_flat], mask=active, other=jnp.uint8(0)) != jnp.uint8(0)
    v_spawn = load_fn(in_spawn_ref.at[victim_flat], mask=active, other=jnp.uint8(0)) != jnp.uint8(0)
    mbs = load_fn(mbs_ref.at[shooter_flat], mask=active, other=jnp.uint8(0)) != jnp.uint8(0)
    m_front = load_fn(melee_dmg_ref.at[shooter_flat], mask=active, other=zero)
    raw_m = jnp.where(mbs, m_front + load_fn(melee_bonus_ref.at[shooter_flat], mask=active, other=zero), m_front)
    scaled_m = jnp.where(same_team, raw_m * jnp.where(s_spawn | v_spawn, sc[6], sc[5]), raw_m)
    return jnp.where(active, _triton_engine_health_taken(scaled_m), zero)


def _triton_eval_breakable_hit(
    refs: tuple[Any, Any, Any, Any, Any, Any, Any],
    *,
    safe_idx: jax.Array,
    b_idx: jax.Array,
    my_fired: jax.Array,
    my_bhit: jax.Array,
    cfg: _AccumCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Find nearest intact breakable hit by shooter ``safe_idx`` and compute its falloff damage."""
    eyes_ref, shot_dir_ref, wid_ref, bdist_ref, dmg_wpn_ref, brk_bounds_ref, brk_intact_ref = refs
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    no_idx = jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.int32(NO_INDEX), dtype=jnp.int32)
    z_vec = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    if cfg.num_breakables == 0:
        return no_idx, z_vec

    eye = tuple(load_fn(eyes_ref.at[safe_idx, c], mask=my_fired, other=zero) for c in range(3))
    sdir = tuple(load_fn(shot_dir_ref.at[safe_idx, c], mask=my_fired, other=zero) for c in range(3))
    bdist = load_fn(bdist_ref.at[safe_idx], mask=my_fired & my_bhit, other=zero)
    max_ray_d = jnp.where(my_bhit, bdist, jnp.float32(_MAX_BALLISTIC_RANGE))

    def k_body(k: jax.Array, carry: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        has_bk, best_k, best_bt = carry
        is_int = my_fired & (load_fn(brk_intact_ref.at[b_idx, k], mask=my_fired, other=jnp.uint8(0)) != jnp.uint8(0))
        k_row = (
            b_idx * jnp.int32(cfg.num_breakables) + k
            if cfg.breakables_batched
            else jnp.broadcast_to(k, (BALLISTICS_PALLAS_BLOCK_SIZE,))
        )
        bnds = tuple(load_fn(brk_bounds_ref.at[k_row, c], mask=is_int, other=zero) for c in range(6))
        bk_hit, bk_t = _triton_ray_aabb(eye, sdir, max_ray_d, bnds)
        valid_bk = is_int & bk_hit
        better = valid_bk & ((~has_bk) | (bk_t < best_bt))
        return has_bk | valid_bk, jnp.where(better, k, best_k), jnp.where(better, bk_t, best_bt)

    has_bk, best_k, best_bt = jax.lax.fori_loop(
        jnp.int32(0),
        jnp.int32(cfg.num_breakables),
        k_body,
        (
            jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.bool_),
            no_idx,
            jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.float32(jnp.inf), jnp.float32),
        ),
    )
    wid = load_fn(wid_ref.at[safe_idx], mask=has_bk, other=jnp.int32(0))
    base_d = load_fn(dmg_wpn_ref.at[wid, 0], mask=has_bk, other=zero)
    min_d = load_fn(dmg_wpn_ref.at[wid, 1], mask=has_bk, other=zero)
    f_start = load_fn(dmg_wpn_ref.at[wid, 2], mask=has_bk, other=zero)
    f_end = load_fn(dmg_wpn_ref.at[wid, 3], mask=has_bk, other=one)
    return jnp.where(has_bk, best_k, jnp.int32(NO_INDEX)), jnp.where(
        has_bk, _triton_distance_falloff(best_bt, base_d, min_d, f_start, f_end), zero
    )


def _triton_accum_victim_loop(
    b_refs: tuple[Any, ...],
    m_refs: tuple[Any, Any, Any, Any, Any],
    extra_refs: tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any],
    *,
    safe_idx: jax.Array,
    b_idx: jax.Array,
    a_idx: jax.Array,
    base_b: jax.Array,
    in_bounds: jax.Array,
    my_team: jax.Array,
    sc: tuple[jax.Array, ...],
    cfg: _AccumCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Scan shooters ``i in 0..A-1`` with per-shooter early-out to accumulate damage taken, killer, and suppression."""
    fired_ref, bhit_ref, btgt_ref, mhit_ref, mtgt_ref, fwd_ref, pre_nm_ref, nm_los_ref, eyes_ref = extra_refs
    team_ref, wid_ref, dmg_wpn_ref = b_refs[3], b_refs[2], b_refs[9]
    zero = jnp.float32(0.0)
    r_sq, max_r = jnp.float32(NEAR_MISS_RADIUS * NEAR_MISS_RADIUS), jnp.float32(_MAX_BALLISTIC_RANGE)
    z_vec = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    init_v = (z_vec, z_vec, jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.int32), z_vec)

    def v_body(i: jax.Array, carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        dmg_taken, max_dmg, best_killer, supp_sum = carry
        i_flat = base_b + i
        i_fired = in_bounds & (load_fn(fired_ref.at[i_flat], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        i_mhit = in_bounds & (load_fn(mhit_ref.at[i_flat], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))

        def _active_i() -> tuple[jax.Array, ...]:
            i_bhit = i_fired & (load_fn(bhit_ref.at[i_flat], mask=i_fired, other=jnp.uint8(0)) != jnp.uint8(0))
            hit_b = i_bhit & (load_fn(btgt_ref.at[i_flat], mask=i_bhit, other=jnp.int32(NO_INDEX)) == a_idx)
            hit_m = i_mhit & (load_fn(mtgt_ref.at[i_flat], mask=i_mhit, other=jnp.int32(NO_INDEX)) == a_idx)

            bd = jax.lax.cond(
                _any_lane_triton(hit_b),
                lambda: _triton_eval_bullet_dmg(
                    b_refs,
                    shooter_flat=i_flat,
                    victim_flat=safe_idx,
                    b_idx=b_idx,
                    active=hit_b,
                    sc=sc,
                    cfg=cfg,
                    load_fn=load_fn,
                ),
                lambda: z_vec,
            )
            md = jax.lax.cond(
                _any_lane_triton(hit_m),
                lambda: _triton_eval_melee_dmg(
                    m_refs, shooter_flat=i_flat, victim_flat=safe_idx, active=hit_m, sc=sc, load_fn=load_fn
                ),
                lambda: z_vec,
            )
            dmg_i = bd + md
            better_k = dmg_i > max_dmg

            p_nm = i_fired & (load_fn(pre_nm_ref.at[i_flat, a_idx], mask=i_fired, other=jnp.uint8(0)) != jnp.uint8(0))
            need_s = hit_b | p_nm
            i_team = load_fn(team_ref.at[i_flat], mask=need_s, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
            same_t = (i != a_idx) & (i_team == my_team) & (i_team != jnp.int32(TEAM_NONE))
            dir_supp = hit_b & (~same_t)
            nm_ok = (
                p_nm
                & (~dir_supp)
                & (load_fn(nm_los_ref.at[i_flat, a_idx], mask=p_nm & (~dir_supp), other=jnp.uint8(0)) != jnp.uint8(0))
            )
            any_s = dir_supp | nm_ok
            i_wid = load_fn(wid_ref.at[i_flat], mask=any_s, other=jnp.int32(0))
            s_inc = load_fn(dmg_wpn_ref.at[i_wid, 8], mask=any_s, other=zero)

            ddx = load_fn(eyes_ref.at[safe_idx, 0], mask=nm_ok, other=zero) - load_fn(
                eyes_ref.at[i_flat, 0], mask=nm_ok, other=zero
            )
            ddy = load_fn(eyes_ref.at[safe_idx, 1], mask=nm_ok, other=zero) - load_fn(
                eyes_ref.at[i_flat, 1], mask=nm_ok, other=zero
            )
            ddz = load_fn(eyes_ref.at[safe_idx, 2], mask=nm_ok, other=zero) - load_fn(
                eyes_ref.at[i_flat, 2], mask=nm_ok, other=zero
            )
            i_fx, i_fy, i_fz = (load_fn(fwd_ref.at[i_flat, c], mask=nm_ok, other=zero) for c in range(3))
            proj = jnp.clip(ddx * i_fx + ddy * i_fy + ddz * i_fz, zero, max_r)
            rx, ry, rz = ddx - proj * i_fx, ddy - proj * i_fy, ddz - proj * i_fz
            near_s = s_inc * jnp.maximum(jnp.float32(1.0) - (rx * rx + ry * ry + rz * rz) / r_sq, zero)
            return (
                dmg_taken + dmg_i,
                jnp.where(better_k, dmg_i, max_dmg),
                jnp.where(better_k, i, best_killer),
                supp_sum + jnp.where(dir_supp, s_inc, jnp.where(nm_ok, near_s, zero)),
            )

        return jax.lax.cond(_any_lane_triton(i_fired | i_mhit), _active_i, lambda: carry)

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(cfg.num_agents), v_body, init_v)


def _make_damage_and_accumulate_kernel(cfg: _AccumCfg, *, load_fn: Any, store_fn: Any) -> Any:
    """Create the single fused Pallas-Triton kernel for damage resolution and victim/shooter accumulation."""

    def kernel(  # noqa: PLR0917
        health_ref: Any,
        active_ref: Any,
        alive_ref: Any,
        team_ref: Any,
        in_spawn_ref: Any,
        eyes_ref: Any,
        fwd_ref: Any,
        shot_dir_ref: Any,
        wid_ref: Any,
        fired_ref: Any,
        bhit_ref: Any,
        btgt_ref: Any,
        bdist_ref: Any,
        bgrp_ref: Any,
        bedist_ref: Any,
        mhit_ref: Any,
        mtgt_ref: Any,
        mbs_ref: Any,
        pre_nm_ref: Any,
        nm_los_ref: Any,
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
        out_health_ref: Any,
        out_alive_ref: Any,
        out_deaths_ref: Any,
        out_dmg_taken_ref: Any,
        out_dmg_dealt_ref: Any,
        out_team_dmg_ref: Any,
        out_supp_ref: Any,
        out_killer_ref: Any,
        out_has_killer_ref: Any,
        out_brk_k_ref: Any,
        out_brk_dmg_ref: Any,
    ) -> None:
        bid = pl.program_id(0)
        idx = bid * jnp.int32(BALLISTICS_PALLAS_BLOCK_SIZE) + jnp.arange(BALLISTICS_PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(cfg.total_agents)
        safe_idx = jnp.where(in_bounds, idx, jnp.int32(0))
        b_idx = safe_idx // jnp.int32(cfg.num_agents)
        a_idx = safe_idx - b_idx * jnp.int32(cfg.num_agents)
        base_b = b_idx * jnp.int32(cfg.num_agents)
        zero = jnp.float32(0.0)
        z_vec = jnp.zeros((BALLISTICS_PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
        no_idx = jnp.full((BALLISTICS_PALLAS_BLOCK_SIZE,), jnp.int32(NO_INDEX), dtype=jnp.int32)
        sc = tuple(load_fn(scalars_ref.at[jnp.int32(i)]) for i in range(8))

        cur_hp = load_fn(health_ref.at[safe_idx], mask=in_bounds, other=zero)
        is_active = in_bounds & (load_fn(active_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        is_alive = in_bounds & (load_fn(alive_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        my_team = load_fn(team_ref.at[safe_idx], mask=in_bounds, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)

        b_refs = (
            eyes_ref,
            shot_dir_ref,
            wid_ref,
            team_ref,
            in_spawn_ref,
            bdist_ref,
            bgrp_ref,
            bedist_ref,
            armour_loss_ref,
            dmg_wpn_ref,
            door_bounds_ref,
            door_blk_ref,
            brk_bounds_ref,
            brk_kind_ref,
            brk_intact_ref,
        )
        m_refs = (team_ref, in_spawn_ref, mbs_ref, melee_dmg_ref, melee_bonus_ref)
        extra_refs = (fired_ref, bhit_ref, btgt_ref, mhit_ref, mtgt_ref, fwd_ref, pre_nm_ref, nm_los_ref, eyes_ref)

        dmg_taken, max_dmg, best_killer, supp_sum = _triton_accum_victim_loop(
            b_refs,
            m_refs,
            extra_refs,
            safe_idx=safe_idx,
            b_idx=b_idx,
            a_idx=a_idx,
            base_b=base_b,
            in_bounds=in_bounds,
            my_team=my_team,
            sc=sc,
            cfg=cfg,
            load_fn=load_fn,
        )
        new_hp = jnp.where(
            is_active & is_alive,
            jnp.clip(cur_hp - dmg_taken, zero, jnp.float32(FULL_HEALTH)),
            jnp.where(is_active, cur_hp, zero),
        )
        died = is_active & is_alive & (new_hp <= zero)

        # Shooter-side damage_dealt, team_damage, and breakable hit (early-out when block has no firing/melee).
        my_fired = in_bounds & (load_fn(fired_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        my_bhit = my_fired & (load_fn(bhit_ref.at[safe_idx], mask=my_fired, other=jnp.uint8(0)) != jnp.uint8(0))
        my_mhit = in_bounds & (load_fn(mhit_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))

        def _shooter_side() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            bt = load_fn(btgt_ref.at[safe_idx], mask=my_bhit, other=jnp.int32(0))
            mt = load_fn(mtgt_ref.at[safe_idx], mask=my_mhit, other=jnp.int32(0))
            bt_flat, mt_flat = base_b + bt, base_b + mt
            bd = jax.lax.cond(
                _any_lane_triton(my_bhit),
                lambda: _triton_eval_bullet_dmg(
                    b_refs,
                    shooter_flat=safe_idx,
                    victim_flat=bt_flat,
                    b_idx=b_idx,
                    active=my_bhit,
                    sc=sc,
                    cfg=cfg,
                    load_fn=load_fn,
                ),
                lambda: z_vec,
            )
            md = jax.lax.cond(
                _any_lane_triton(my_mhit),
                lambda: _triton_eval_melee_dmg(
                    m_refs, shooter_flat=safe_idx, victim_flat=mt_flat, active=my_mhit, sc=sc, load_fn=load_fn
                ),
                lambda: z_vec,
            )
            bt_team = load_fn(team_ref.at[bt_flat], mask=my_bhit, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
            mt_team = load_fn(team_ref.at[mt_flat], mask=my_mhit, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
            bt_same = my_bhit & (my_team == bt_team) & (my_team != jnp.int32(TEAM_NONE))
            bt_enemy = (
                my_bhit & (my_team != bt_team) & (my_team != jnp.int32(TEAM_NONE)) & (bt_team != jnp.int32(TEAM_NONE))
            )
            mt_same = my_mhit & (my_team == mt_team) & (my_team != jnp.int32(TEAM_NONE))
            mt_enemy = (
                my_mhit & (my_team != mt_team) & (my_team != jnp.int32(TEAM_NONE)) & (mt_team != jnp.int32(TEAM_NONE))
            )
            bk_k, bk_d = _triton_eval_breakable_hit(
                (eyes_ref, shot_dir_ref, wid_ref, bdist_ref, dmg_wpn_ref, brk_bounds_ref, brk_intact_ref),
                safe_idx=safe_idx,
                b_idx=b_idx,
                my_fired=my_fired,
                my_bhit=my_bhit,
                cfg=cfg,
                load_fn=load_fn,
            )
            return (
                jnp.where(bt_enemy, bd, zero) + jnp.where(mt_enemy, md, zero),
                jnp.where(bt_same, bd, zero) + jnp.where(mt_same, md, zero),
                bk_k,
                bk_d,
            )

        dmg_dealt, team_dmg, brk_k, brk_dmg = jax.lax.cond(
            _any_lane_triton(my_fired | my_mhit),
            _shooter_side,
            lambda: (z_vec, z_vec, no_idx, z_vec),
        )

        outs = (
            new_hp,
            (is_alive & (~died)).astype(jnp.uint8),
            died.astype(jnp.int32),
            dmg_taken,
            dmg_dealt,
            team_dmg,
            jnp.minimum(supp_sum, jnp.float32(MAX_LEVEL)),
            best_killer,
            (died & (max_dmg > zero)).astype(jnp.uint8),
            brk_k,
            brk_dmg,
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
            out_brk_k_ref,
            out_brk_dmg_ref,
        )
        for ref, val in zip(out_refs, outs, strict=True):
            store_fn(ref.at[idx], val)

    return kernel


def ballistics_damage_and_accumulate_pallas(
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
    """Run single fused Pallas-Triton kernel for bullet/melee/breakable damage and victim/shooter accumulation."""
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
    cfg = _AccumCfg(
        total_agents=total_agents,
        num_agents=num_agents,
        has_agent_armour=wt.agent_armour_loss is not None,
        num_doors=obst.num_doors,
        doors_batched=obst.doors_batched,
        num_breakables=obst.num_breakables,
        breakables_batched=obst.breakables_batched,
        attacking_team=attacking_team,
    )
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    kernel = _make_damage_and_accumulate_kernel(cfg, load_fn=triton_mod.load, store_fn=triton_mod.store)
    i32_s = jax.ShapeDtypeStruct((padded_total,), jnp.int32)
    f_s = jax.ShapeDtypeStruct((padded_total,), jnp.float32)
    u8_s = jax.ShapeDtypeStruct((padded_total,), jnp.uint8)

    hp_p, alive_p, deaths_p, dtaken_p, ddealt_p, tdmg_p, supp_p, killer_p, hk_p, brk_k_p, brk_dmg_p = pl.pallas_call(
        kernel,
        out_shape=(f_s, u8_s, i32_s, f_s, f_s, f_s, f_s, i32_s, u8_s, i32_s, f_s),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret, num_warps=4),
        name="ballistics_damage_and_accumulate_pallas",
    )(
        agents.health.astype(jnp.float32).reshape(total_agents),
        agents.active_mask.astype(jnp.uint8).reshape(total_agents),
        agents.alive.astype(jnp.uint8).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        in_spawn.astype(jnp.uint8).reshape(total_agents),
        eyes.astype(jnp.float32).reshape(total_agents, 3),
        fwd.astype(jnp.float32).reshape(total_agents, 3),
        shot_dir.astype(jnp.float32).reshape(total_agents, 3),
        wid.astype(jnp.int32).reshape(total_agents),
        fired.astype(jnp.uint8).reshape(total_agents),
        bullet_hit.astype(jnp.uint8).reshape(total_agents),
        nearest_target.astype(jnp.int32).reshape(total_agents),
        nearest_dist.astype(jnp.float32).reshape(total_agents),
        nearest_group.astype(jnp.int32).reshape(total_agents),
        nearest_eye_dist.astype(jnp.float32).reshape(total_agents),
        melee_hit.astype(jnp.uint8).reshape(total_agents),
        melee_target.astype(jnp.int32).reshape(total_agents),
        melee_is_backstab.astype(jnp.uint8).reshape(total_agents),
        pre_near_miss.astype(jnp.uint8).reshape(total_agents, num_agents),
        near_miss_los.astype(jnp.uint8).reshape(total_agents, num_agents),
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
    "ballistics_damage_and_accumulate_pallas",
    "ballistics_pairwise_select_pallas",
    "resolve_ballistics_use_pallas",
    "supports_pallas_ballistics",
]
