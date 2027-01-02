"""Fused Pallas-Triton GPU kernel for single-agent observation assembly (``build_obs_single``).

Replaces ~40 separate tiny ``(B,)`` / ``(B, A)`` XLA kernel launches in ``build_obs_single``
with a single fused Pallas-Triton kernel over ``B`` lanes (``OBS_SINGLE_BLOCK_B = 64`` lanes
per Triton program), keeping all intermediate scalar, top-K enemy, top-K teammate, hearing,
objective/waypoint, weapon, cooking, and optional L1/macro features in registers and writing
each sanitized observation row directly to HBM.

Depends only on leaf ``sim.core`` modules (no import from ``step_obs``) to preserve a strictly
acyclic import DAG, and supports both GPU Triton lowering and CPU ``interpret=True`` testing.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._movement_constants import CRAWL_LOWER_SECONDS, MAX_VIEW_PITCH, wrap_yaw
from mapgen.sim.core.ballistics import (
    _BODY_HEIGHT_CROUCH,
    _BODY_HEIGHT_PRONE,
    _BODY_HEIGHT_STAND,
    _CHEST_AIM_FRAC_CROUCH,
    _CHEST_AIM_FRAC_PRONE,
    _CHEST_AIM_FRAC_STAND,
    _DEFAULT_EYE_CROUCH,
    _DEFAULT_EYE_PRONE,
    _DEFAULT_EYE_STAND,
    PRONE_FLOOR_BLOCK_PITCH_DEG,
)
from mapgen.sim.core.explosives import (
    C4_DETONATE_MAX_RANGE,
    COOK_FUSE_START_SECONDS,
    DEFAULT_THROW_BUSY_SECONDS,
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FRAG,
    ORD_GL_40MM,
    ORD_GL_40MM_SMOKE,
    ORD_INCENDIARY,
    ORD_NONE,
    ORD_ROCKET,
    UNDERBARREL_GP25_HE,
    UNDERBARREL_GP25_SMOKE,
    UNDERBARREL_M203_HE,
    UNDERBARREL_M203_INCID,
    UNDERBARREL_M203_SMOKE,
    UNDERBARREL_RIFLE_GRENADE,
    ExplosivesTables,
    default_explosives_tables,
)
from mapgen.sim.core.movement_pallas import PALLAS_BLOCK_SIZE, _any_lane_triton, _compiler_params
from mapgen.sim.core.objectives import DEFAULT_INITIAL_CACHE_HEALTH, DEFAULT_ZONE_RADIUS
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_NONE,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    SimConfig,
    SimState,
    SimStaticTables,
)
from mapgen.sim.core.step_actions import DEFAULT_GRENADE_CARRY_LIMITS
from mapgen.sim.jaxsuppression import MAX_LEVEL
from mapgen.sim.map import MAX_RANGE

OBS_SINGLE_BLOCK_B: Final[int] = PALLAS_BLOCK_SIZE

# Layout widths (mirrored from step_obs to keep the import DAG strictly acyclic).
_BASE_OBS_DIM: Final[int] = 37
_ENEMY_SET_K: Final[int] = 8
_ENEMY_SLOT_DIM: Final[int] = 14
_ENEMY_SET_DIM: Final[int] = _ENEMY_SET_K * _ENEMY_SLOT_DIM
_OBJECTIVE_OBS_DIM: Final[int] = 8
_HEARING_OBS_DIM: Final[int] = 6
_WEAPON_OBS_DIM: Final[int] = 10
_TEAMMATE_OBS_K: Final[int] = 3
_TEAMMATE_OBS_DIM: Final[int] = 2 + _TEAMMATE_OBS_K * 6
_ENEMY_LIGHT_SPOT_DIM: Final[int] = 10
_COOKING_OBS_DIM: Final[int] = 2
_ORDNANCE_STOCK_OBS_DIM: Final[int] = NUM_ORD_KINDS - 2
_L1_C4_ACTIVE_OBS_DIM: Final[int] = 1
_MACRO_OBS_DIM: Final[int] = 10

_ENEMY_DIST_SCALE: Final[float] = 800.0
_ENEMY_COUNT_TANH_SCALE: Final[float] = 4.0
_FOOTSTEP_HALF_DIST: Final[float] = 500.0
_FOOTSTEP_MAX_DIST: Final[float] = 1500.0
_FOOTSTEP_ATTEN_EXP: Final[float] = math.log(0.5) / math.log(1.0 - _FOOTSTEP_HALF_DIST / _FOOTSTEP_MAX_DIST)
_FOOTSTEP_MIN_SPEED: Final[float] = 10.0
_GUNSHOT_MAX_DIST: Final[float] = 2800.0
_GUNSHOT_SUPPRESSED_SCALE: Final[float] = 0.35
_Z_DISTANCE_WEIGHT: Final[float] = 2.0
_DEG2RAD: Final[float] = math.pi / 180.0
_RAD2DEG: Final[float] = 180.0 / math.pi
_CHEST_HEIGHT_STAND: Final[float] = float(_BODY_HEIGHT_STAND * _CHEST_AIM_FRAC_STAND)
_CHEST_HEIGHT_CROUCH: Final[float] = float(_BODY_HEIGHT_CROUCH * _CHEST_AIM_FRAC_CROUCH)
_CHEST_HEIGHT_PRONE: Final[float] = float(_BODY_HEIGHT_PRONE * _CHEST_AIM_FRAC_PRONE)

# Bit positions for agent_flags_u8[B, A].
_AF_ACTIVE: Final[int] = 1
_AF_ALIVE: Final[int] = 2
_AF_ON_GROUND: Final[int] = 4
_AF_SUPPRESSED: Final[int] = 8
_AF_FIRED: Final[int] = 16
_AF_YAW_KNOWN: Final[int] = 32

# Bit positions for obs_flags_u8[B].
_OF_ON_LADDER: Final[int] = 1
_OF_WALL_BLOCKED: Final[int] = 2
_OF_COOK_UNDERHAND: Final[int] = 4
_OF_INCENDIARY_IMPACT: Final[int] = 8
_OF_HAS_LIGHT: Final[int] = 16
_OF_HAS_LASER: Final[int] = 32
_OF_LIGHT_ON: Final[int] = 64
_OF_LASER_ON: Final[int] = 128


@dataclass(frozen=True, slots=True)
class _ObsSingleCfg:
    batch_size: int
    num_agents: int
    start_agent: int
    num_slice: int
    num_rays: int
    obs_width: int
    l0_only: bool
    enable_sound: bool
    has_aim_noise: bool
    has_weapon_dropout: bool
    dropout_k: int
    num_firearms: int
    total_prop_rows: int
    has_launchers: bool
    fuse_max_idx: int
    fuse_start_ticks: int
    dt: float
    # Objective / nav table metadata.
    has_obj_tables: bool
    zones_batched: bool
    num_stages: int
    zone_cols: int
    has_nav: bool
    area_cap: int
    walk_rows: int
    walk_cols: int
    centers_batched: bool
    walk_batched: bool
    has_walk_target_col: bool
    wtc_batched: bool
    has_obj_area_idx: bool
    obj_area_idx_batched: bool
    obj_area_idx_len: int
    # L1-only metadata.
    has_pickups: bool
    num_ord: int
    has_obj_area_mask: bool
    obj_area_mask_batched: bool
    obj_area_mask_stages: int
    obj_area_mask_areas: int


def resolve_obs_single_use_pallas(
    *,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> bool:
    """Resolve Pallas-Triton dispatch for ``build_obs_single``."""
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


def _store_sanitized(
    out_ref: Any,
    b_idx: jax.Array,
    col: int | jax.Array,
    val: jax.Array,
    *,
    active_i: jax.Array,
    store_fn: Any,
) -> None:
    """Mask by observer active flag, zero non-finite values, and store to ``out_ref[b_idx, col]``."""
    zero = jnp.float32(0.0)
    ok = active_i & jnp.isfinite(val)
    clean = jnp.where(ok, val, zero)
    store_fn(out_ref.at[b_idx, jnp.int32(col)], clean)


def _triton_ego_dir_and_dist(
    dx: jax.Array,
    dy: jax.Array,
    dz: jax.Array,
    *,
    fwd_x: jax.Array,
    fwd_y: jax.Array,
    right_x: jax.Array,
    right_y: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Rotate 3D world offset into ego ``(dir_fwd, dir_right, dir_up, dist, dist_xy)``."""
    zero = jnp.float32(0.0)
    dist_xy_sq = dx * dx + dy * dy
    dist_sq = dist_xy_sq + dz * dz
    dist_xy = jnp.sqrt(jnp.maximum(dist_xy_sq, zero))
    dist = jnp.sqrt(jnp.maximum(dist_sq, zero))
    safe_dist = jnp.maximum(dist, jnp.float32(1e-4))
    has_dir = dist > jnp.float32(1e-4)
    ux = jnp.where(has_dir, dx / safe_dist, zero)
    uy = jnp.where(has_dir, dy / safe_dist, zero)
    uz = jnp.where(has_dir, dz / safe_dist, zero)
    dir_fwd = ux * fwd_x + uy * fwd_y
    dir_right = ux * right_x + uy * right_y
    return dir_fwd, dir_right, uz, dist, dist_xy


def _triton_underbarrel_ord_kind(ub_kind: jax.Array) -> jax.Array:
    """Map ``UNDERBARREL_*`` int32 code to ``ORD_*`` int32 code."""
    is_he = (
        (ub_kind == jnp.int32(UNDERBARREL_M203_HE))
        | (ub_kind == jnp.int32(UNDERBARREL_GP25_HE))
        | (ub_kind == jnp.int32(UNDERBARREL_RIFLE_GRENADE))
    )
    is_smoke = (ub_kind == jnp.int32(UNDERBARREL_M203_SMOKE)) | (ub_kind == jnp.int32(UNDERBARREL_GP25_SMOKE))
    is_incid = ub_kind == jnp.int32(UNDERBARREL_M203_INCID)
    return jnp.where(
        is_he,
        jnp.int32(ORD_GL_40MM),
        jnp.where(
            is_smoke,
            jnp.int32(ORD_GL_40MM_SMOKE),
            jnp.where(is_incid, jnp.int32(ORD_INCENDIARY), jnp.int32(ORD_NONE)),
        ),
    )


def _insert_topk(
    d2_list: list[jax.Array],
    idx_list: list[jax.Array],
    cand_valid: jax.Array,
    cand_d2: jax.Array,
    cand_j: jax.Array,
) -> None:
    """Stable-insert ``(cand_d2, cand_j)`` into ascending ``(d2_list, idx_list)`` in-place."""
    cur_d2 = jnp.where(cand_valid, cand_d2, jnp.float32(jnp.inf))
    cur_j = jnp.where(cand_valid, cand_j, jnp.int32(-1))
    for k in range(len(d2_list)):
        better = (cur_j >= jnp.int32(0)) & (cur_d2 < d2_list[k])
        new_d2 = jnp.where(better, cur_d2, d2_list[k])
        new_j = jnp.where(better, cur_j, idx_list[k])
        cur_d2 = jnp.where(better, d2_list[k], cur_d2)
        cur_j = jnp.where(better, idx_list[k], cur_j)
        d2_list[k] = new_d2
        idx_list[k] = new_j


def _update_hearing_step(
    vel_ref: Any,
    fire_cd_ref: Any,
    slot_ref: Any,
    *,
    j_flat: jax.Array,
    af: jax.Array,
    j_alive: jax.Array,
    hear_j: jax.Array,
    dx: jax.Array,
    dy: jax.Array,
    d2: jax.Array,
    d2_xy: jax.Array,
    fwd_x: jax.Array,
    fwd_y: jax.Array,
    right_x: jax.Array,
    right_y: jax.Array,
    hearing_scale: jax.Array,
    prev: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Update loudest gunshot and footstep accumulators for one candidate enemy agent."""
    shot_int, shot_fwd, shot_right, step_int, step_fwd, step_right = prev
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    dist = jnp.sqrt(jnp.maximum(d2, zero))
    dist_xy = jnp.sqrt(jnp.maximum(d2_xy, zero))
    safe_xy = jnp.maximum(dist_xy, jnp.float32(1e-4))
    has_xy = dist_xy > jnp.float32(1e-4)
    ux = jnp.where(has_xy, dx / safe_xy, zero)
    uy = jnp.where(has_xy, dy / safe_xy, zero)
    dfwd = ux * fwd_x + uy * fwd_y
    dright = ux * right_x + uy * right_y

    j_fire_cd = load_fn(fire_cd_ref.at[j_flat], mask=hear_j, other=zero)
    j_slot = load_fn(slot_ref.at[j_flat], mask=hear_j, other=jnp.int8(0)).astype(jnp.int32)
    j_fired = (af & jnp.int32(_AF_FIRED)) != jnp.int32(0)
    j_suppressed = (af & jnp.int32(_AF_SUPPRESSED)) != jnp.int32(0)
    recent_fire = (j_fire_cd > zero) & (j_slot != jnp.int32(WEAPON_SLOT_KNIFE))
    src_shooting = j_fired | (j_alive & recent_fire)
    shot_max = jnp.where(
        j_suppressed,
        jnp.float32(_GUNSHOT_MAX_DIST * _GUNSHOT_SUPPRESSED_SCALE),
        jnp.float32(_GUNSHOT_MAX_DIST),
    )
    shot_raw = jnp.clip(one - dist / jnp.maximum(shot_max * hearing_scale, one), zero, one)
    cand_shot = jnp.where(hear_j & src_shooting, shot_raw, zero)
    better_shot = cand_shot > shot_int
    shot_int = jnp.where(better_shot, cand_shot, shot_int)
    shot_fwd = jnp.where(better_shot, dfwd, shot_fwd)
    shot_right = jnp.where(better_shot, dright, shot_right)

    j_on_ground = (af & jnp.int32(_AF_ON_GROUND)) != jnp.int32(0)
    step_check = hear_j & j_alive & j_on_ground
    jvx = load_fn(vel_ref.at[j_flat, 0], mask=step_check, other=zero)
    jvy = load_fn(vel_ref.at[j_flat, 1], mask=step_check, other=zero)
    hspeed = jnp.sqrt(jnp.maximum(jvx * jvx + jvy * jvy, zero))
    src_step = step_check & (hspeed > jnp.float32(_FOOTSTEP_MIN_SPEED))
    eff_step_max = jnp.float32(_FOOTSTEP_MAX_DIST) * hearing_scale
    step_lin = jnp.clip(one - dist / jnp.maximum(eff_step_max, one), zero, one)
    step_raw = jnp.where(
        dist < eff_step_max,
        jnp.power(jnp.maximum(step_lin, jnp.float32(1e-6)), jnp.float32(_FOOTSTEP_ATTEN_EXP)),
        zero,
    )
    cand_step = jnp.where(src_step, step_raw, zero)
    better_step = cand_step > step_int
    step_int = jnp.where(better_step, cand_step, step_int)
    step_fwd = jnp.where(better_step, dfwd, step_fwd)
    step_right = jnp.where(better_step, dright, step_right)
    return shot_int, shot_fwd, shot_right, step_int, step_fwd, step_right


def _triton_scan_agents(
    refs: tuple[Any, ...],
    *,
    obs_px: jax.Array,
    obs_py: jax.Array,
    obs_pz: jax.Array,
    obs_team: jax.Array,
    fwd_x: jax.Array,
    fwd_y: jax.Array,
    right_x: jax.Array,
    right_y: jax.Array,
    listener_ok: jax.Array,
    hearing_scale: jax.Array,
    active_i: jax.Array,
    base_b: jax.Array,
    obs_slot: jax.Array,
    agent_idx: jax.Array,
    cfg: _ObsSingleCfg,
    load_fn: Any,
) -> tuple[jax.Array, ...]:
    """Single-pass scan over all ``A`` agents for enemies (top-8), teammates (top-3), and hearing."""
    pos_ref, vel_ref, team_ref, agent_flags_ref, sight_ref, fire_cd_ref, slot_ref = refs
    sight_base = obs_slot * jnp.int32(cfg.num_agents)
    zero = jnp.float32(0.0)
    z_vec = jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.float32)
    inf_vec = jnp.full((OBS_SINGLE_BLOCK_B,), jnp.float32(jnp.inf), dtype=jnp.float32)
    neg1_vec = jnp.full((OBS_SINGLE_BLOCK_B,), jnp.int32(-1), dtype=jnp.int32)
    init_carry: tuple[jax.Array, ...] = (
        z_vec,
        z_vec,
        z_vec,
        z_vec,
        *(inf_vec for _ in range(_ENEMY_SET_K)),
        *(neg1_vec for _ in range(_ENEMY_SET_K)),
        *(inf_vec for _ in range(_TEAMMATE_OBS_K)),
        *(neg1_vec for _ in range(_TEAMMATE_OBS_K)),
        z_vec,
        z_vec,
        z_vec,
        z_vec,
        z_vec,
        z_vec,
    )

    def body(j: jax.Array, carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        vis_enemies, own_total, own_alive, vis_allies = carry[0], carry[1], carry[2], carry[3]
        e_d2 = list(carry[4 : 4 + _ENEMY_SET_K])
        e_idx = list(carry[4 + _ENEMY_SET_K : 4 + 2 * _ENEMY_SET_K])
        t_d2 = list(carry[4 + 2 * _ENEMY_SET_K : 4 + 2 * _ENEMY_SET_K + _TEAMMATE_OBS_K])
        t_idx = list(carry[4 + 2 * _ENEMY_SET_K + _TEAMMATE_OBS_K : 4 + 2 * _ENEMY_SET_K + 2 * _TEAMMATE_OBS_K])
        h_prev = carry[4 + 2 * _ENEMY_SET_K + 2 * _TEAMMATE_OBS_K :]
        hearing_state = (h_prev[0], h_prev[1], h_prev[2], h_prev[3], h_prev[4], h_prev[5])

        j_flat = base_b + j
        af = load_fn(agent_flags_ref.at[j_flat], mask=active_i, other=jnp.uint8(0)).astype(jnp.int32)
        j_active = active_i & ((af & jnp.int32(_AF_ACTIVE)) != jnp.int32(0))
        j_alive = j_active & ((af & jnp.int32(_AF_ALIVE)) != jnp.int32(0))
        j_sight = load_fn(sight_ref.at[sight_base + j], mask=j_active, other=jnp.uint8(0)) != jnp.uint8(0)
        j_team = load_fn(team_ref.at[j_flat], mask=j_active, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)

        obs_has_team = obs_team != jnp.int32(TEAM_NONE)
        is_enemy_active = j_active & obs_has_team & (j_team != jnp.int32(TEAM_NONE)) & (obs_team != j_team)
        is_vis_enemy = is_enemy_active & j_alive & j_sight
        same_team = j_active & obs_has_team & (obs_team == j_team)
        is_vis_ally = same_team & (j != agent_idx) & j_alive & j_sight

        vis_enemies = vis_enemies + is_vis_enemy.astype(jnp.float32)
        own_total = own_total + same_team.astype(jnp.float32)
        own_alive = own_alive + (same_team & j_alive).astype(jnp.float32)
        vis_allies = vis_allies + is_vis_ally.astype(jnp.float32)

        need_pos = (
            is_vis_enemy | is_vis_ally | (is_enemy_active & listener_ok if cfg.enable_sound else jnp.bool_(False))
        )
        dx = load_fn(pos_ref.at[j_flat, 0], mask=need_pos, other=zero) - obs_px
        dy = load_fn(pos_ref.at[j_flat, 1], mask=need_pos, other=zero) - obs_py
        dz = load_fn(pos_ref.at[j_flat, 2], mask=need_pos, other=zero) - obs_pz
        d2_xy = dx * dx + dy * dy
        d2 = d2_xy + dz * dz

        _insert_topk(e_d2, e_idx, is_vis_enemy, d2, j)
        _insert_topk(t_d2, t_idx, is_vis_ally, d2, j)
        if cfg.enable_sound:
            hearing_state = _update_hearing_step(
                vel_ref,
                fire_cd_ref,
                slot_ref,
                j_flat=j_flat,
                af=af,
                j_alive=j_alive,
                hear_j=is_enemy_active & listener_ok,
                dx=dx,
                dy=dy,
                d2=d2,
                d2_xy=d2_xy,
                fwd_x=fwd_x,
                fwd_y=fwd_y,
                right_x=right_x,
                right_y=right_y,
                hearing_scale=hearing_scale,
                prev=hearing_state,
                load_fn=load_fn,
            )

        return (vis_enemies, own_total, own_alive, vis_allies, *e_d2, *e_idx, *t_d2, *t_idx, *hearing_state)

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(cfg.num_agents), body, init_carry)


def _triton_write_one_enemy_slot(
    out_ref: Any,
    refs: tuple[Any, ...],
    *,
    k: int,
    tgt_j: jax.Array,
    first_rocket_idx: jax.Array,
    obs_kin: tuple[jax.Array, ...],
    b_idx: jax.Array,
    safe_b: jax.Array,
    base_b: jax.Array,
    active_i: jax.Array,
    col0: int,
    cfg: _ObsSingleCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Compute and write one enemy slot (14 floats) to ``out_ref[b_idx, col0:col0+14]``."""
    (
        pos_ref,
        yaw_ref,
        stance_ref,
        agent_flags_ref,
        weapon_id_ref,
        slot_ref,
        ord_stock_ref,
        enemy_prop_ref,
        dropout_ref,
    ) = refs
    obs_px, obs_py, obs_eye_z, obs_yaw, obs_pitch, fwd_x, fwd_y, right_x, right_y, yaw_noise, pitch_noise = obs_kin
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    neg_one = zero - one
    present = active_i & (tgt_j >= jnp.int32(0))
    j_flat = base_b + jnp.maximum(tgt_j, jnp.int32(0))

    tgt_stance_i = load_fn(stance_ref.at[j_flat], mask=present, other=jnp.int8(0)).astype(jnp.int32)
    tgt_chest_h = jnp.where(
        tgt_stance_i == jnp.int32(STANCE_PRONE),
        jnp.float32(_CHEST_HEIGHT_PRONE),
        jnp.where(
            tgt_stance_i == jnp.int32(STANCE_CROUCH),
            jnp.float32(_CHEST_HEIGHT_CROUCH),
            jnp.float32(_CHEST_HEIGHT_STAND),
        ),
    )
    dx = load_fn(pos_ref.at[j_flat, 0], mask=present, other=zero) - obs_px
    dy = load_fn(pos_ref.at[j_flat, 1], mask=present, other=zero) - obs_py
    dz = (load_fn(pos_ref.at[j_flat, 2], mask=present, other=zero) + tgt_chest_h) - obs_eye_z
    dir_fwd, dir_right, dir_up, dist, dist_xy = _triton_ego_dir_and_dist(
        dx, dy, dz, fwd_x=fwd_x, fwd_y=fwd_y, right_x=right_x, right_y=right_y
    )
    dist_norm = jnp.tanh(dist / jnp.float32(_ENEMY_DIST_SCALE))
    raw_yaw_err = jnp.arctan2(dy, dx) * jnp.float32(_RAD2DEG) - obs_yaw + (yaw_noise if cfg.has_aim_noise else zero)
    yaw_err_norm = wrap_yaw(raw_yaw_err) / jnp.float32(180.0)
    raw_pitch_err = (
        jnp.arctan2(dz, jnp.maximum(dist_xy, jnp.float32(1e-4))) * jnp.float32(_RAD2DEG)
        - obs_pitch
        + (pitch_noise if cfg.has_aim_noise else zero)
    )
    pitch_err_norm = jnp.clip(raw_pitch_err / jnp.float32(90.0), neg_one, one)
    stance_norm = tgt_stance_i.astype(jnp.float32) / jnp.float32(2.0)

    tgt_yaw_rad = load_fn(yaw_ref.at[j_flat], mask=present, other=zero) * jnp.float32(_DEG2RAD)
    has_xy = dist_xy > jnp.float32(1e-4)
    safe_xy = jnp.maximum(dist_xy, jnp.float32(1e-4))
    facing = jnp.clip(
        jnp.cos(tgt_yaw_rad) * jnp.where(has_xy, (zero - dx) / safe_xy, zero)
        + jnp.sin(tgt_yaw_rad) * jnp.where(has_xy, (zero - dy) / safe_xy, zero),
        neg_one,
        one,
    )
    af_j = load_fn(agent_flags_ref.at[j_flat], mask=present, other=jnp.uint8(0)).astype(jnp.int32)
    facing = jnp.where((af_j & jnp.int32(_AF_YAW_KNOWN)) != jnp.int32(0), facing, zero)

    raw_wid = load_fn(weapon_id_ref.at[j_flat], mask=present, other=jnp.int32(-1))
    resolved_wid = raw_wid
    if cfg.has_launchers:
        r_stock = load_fn(ord_stock_ref.at[j_flat, jnp.int32(ORD_ROCKET)], mask=present, other=jnp.int16(0))
        use_rocket = (
            (raw_wid < jnp.int32(0)) & (r_stock.astype(jnp.int32) > jnp.int32(0)) & (first_rocket_idx >= jnp.int32(0))
        )
        resolved_wid = jnp.where(use_rocket, first_rocket_idx, raw_wid)

    is_knife = load_fn(slot_ref.at[j_flat], mask=present, other=jnp.int8(0)).astype(jnp.int32) == jnp.int32(
        WEAPON_SLOT_KNIFE
    )
    w_known = (((resolved_wid >= jnp.int32(0)) & (resolved_wid < jnp.int32(cfg.total_prop_rows))) | is_knife) & present
    if cfg.has_weapon_dropout and k < cfg.dropout_k:
        blanked = load_fn(dropout_ref.at[safe_b, jnp.int32(k)], mask=present, other=jnp.uint8(0)) != jnp.uint8(0)
        w_known = w_known & (~blanked)

    lookup_wid = jnp.where(
        is_knife,
        jnp.int32(cfg.total_prop_rows),
        jnp.clip(resolved_wid, jnp.int32(0), jnp.int32(max(0, cfg.total_prop_rows - 1))),
    )
    props = tuple(
        jnp.where(w_known, load_fn(enemy_prop_ref.at[lookup_wid, c], mask=w_known, other=zero), zero) for c in range(4)
    )
    slot_vals = (
        present.astype(jnp.float32),
        dir_fwd,
        dir_right,
        dir_up,
        dist_norm,
        yaw_err_norm,
        pitch_err_norm,
        stance_norm,
        facing,
        w_known.astype(jnp.float32),
        *props,
    )
    for c, sv in enumerate(slot_vals):
        _store_sanitized(out_ref, b_idx, col0 + c, jnp.where(present, sv, zero), active_i=active_i, store_fn=store_fn)


def _triton_write_enemy_slots(
    out_ref: Any,
    refs: tuple[Any, ...],
    *,
    e_idx: list[jax.Array],
    obs_kin: tuple[jax.Array, ...],
    b_idx: jax.Array,
    safe_b: jax.Array,
    base_b: jax.Array,
    active_i: jax.Array,
    enemy_start: int,
    cfg: _ObsSingleCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Compute and write all ``_ENEMY_SET_K`` (8) enemy slots (14 floats each) to ``out_ref``."""
    rocket_idx_ref = refs[8]
    zero_b = jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.int32)
    first_rocket_idx = (
        load_fn(rocket_idx_ref.at[zero_b], mask=active_i, other=jnp.int32(-1))
        if cfg.has_launchers
        else jnp.full((OBS_SINGLE_BLOCK_B,), jnp.int32(-1), dtype=jnp.int32)
    )
    slot_refs = (*refs[:8], refs[9])
    for k in range(_ENEMY_SET_K):
        _triton_write_one_enemy_slot(
            out_ref,
            slot_refs,
            k=k,
            tgt_j=e_idx[k],
            first_rocket_idx=first_rocket_idx,
            obs_kin=obs_kin,
            b_idx=b_idx,
            safe_b=safe_b,
            base_b=base_b,
            active_i=active_i,
            col0=enemy_start + k * _ENEMY_SLOT_DIM,
            cfg=cfg,
            load_fn=load_fn,
            store_fn=store_fn,
        )


def _triton_resolve_goal_area(
    centers_ref: Any,
    num_areas_ref: Any,
    obj_area_idx_ref: Any,
    *,
    safe_stage: jax.Array,
    safe_ox: jax.Array,
    safe_oy: jax.Array,
    safe_oz: jax.Array,
    has_obj: jax.Array,
    safe_b: jax.Array,
    cfg: _ObsSingleCfg,
    load_fn: Any,
) -> jax.Array:
    """Resolve ``int32[BLOCK_B]`` nav area index for the active stage objective."""
    zero = jnp.float32(0.0)
    pos_inf = jnp.float32(jnp.inf)
    no_idx = jnp.full((OBS_SINGLE_BLOCK_B,), jnp.int32(NO_INDEX), dtype=jnp.int32)

    def _scan_fallback() -> jax.Array:
        n_areas = load_fn(num_areas_ref.at[safe_b], mask=has_obj, other=jnp.int32(0))
        zw = jnp.float32(_Z_DISTANCE_WEIGHT)
        init = (
            jnp.full((OBS_SINGLE_BLOCK_B,), pos_inf, dtype=jnp.float32),
            no_idx,
            jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.bool_),
        )

        def area_body(a: jax.Array, carry: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, ...]:
            best_d2, best_a, any_v = carry
            a_ok = has_obj & (a < n_areas)
            c_row = (
                safe_b * jnp.int32(cfg.area_cap) + a
                if cfg.centers_batched
                else jnp.full((OBS_SINGLE_BLOCK_B,), a, dtype=jnp.int32)
            )
            cx = load_fn(centers_ref.at[c_row, 0], mask=a_ok, other=zero)
            cy = load_fn(centers_ref.at[c_row, 1], mask=a_ok, other=zero)
            cz = load_fn(centers_ref.at[c_row, 2], mask=a_ok, other=zero)
            dx = safe_ox - cx
            dy = safe_oy - cy
            dz = (safe_oz - cz) * zw
            d2 = dx * dx + dy * dy + dz * dz
            better = a_ok & ((~any_v) | (d2 < best_d2))
            return (
                jnp.where(better, d2, best_d2),
                jnp.where(better, a, best_a),
                any_v | a_ok,
            )

        _, best_a, any_v = jax.lax.fori_loop(jnp.int32(0), jnp.int32(cfg.area_cap), area_body, init)
        return jnp.where(any_v, best_a, no_idx)

    if cfg.has_obj_area_idx:
        o_stage = jnp.clip(safe_stage, jnp.int32(0), jnp.int32(cfg.obj_area_idx_len - 1))
        oa_row = safe_b * jnp.int32(cfg.obj_area_idx_len) + o_stage if cfg.obj_area_idx_batched else o_stage
        pre_goal = load_fn(obj_area_idx_ref.at[oa_row], mask=has_obj, other=jnp.int32(NO_INDEX))
        pre_valid = (pre_goal >= jnp.int32(0)) & (pre_goal < jnp.int32(cfg.area_cap))
        need_fallback = has_obj & (~pre_valid)
        fallback = jax.lax.cond(_any_lane_triton(need_fallback), _scan_fallback, lambda: no_idx)
        return jnp.where(pre_valid, pre_goal, fallback)

    return jax.lax.cond(_any_lane_triton(has_obj), _scan_fallback, lambda: no_idx)


def _triton_load_direct_next(
    walk_next_ref: Any,
    walk_target_col_ref: Any,
    num_areas_ref: Any,
    *,
    cur_area: jax.Array,
    goal_area: jax.Array,
    safe_cur: jax.Array,
    safe_goal: jax.Array,
    cur_valid: jax.Array,
    goal_valid: jax.Array,
    has_obj: jax.Array,
    safe_b: jax.Array,
    cfg: _ObsSingleCfg,
    load_fn: Any,
) -> jax.Array:
    """Load next-hop area index from dense or compact ``walk_next_ref``."""
    w_row = safe_b * jnp.int32(cfg.walk_rows) + safe_cur if cfg.walk_batched else safe_cur
    if not cfg.has_walk_target_col:
        return load_fn(walk_next_ref.at[w_row, safe_goal], mask=has_obj, other=jnp.int32(NO_INDEX))
    wtc_idx = safe_b * jnp.int32(cfg.area_cap) + safe_goal if cfg.wtc_batched else safe_goal
    col = load_fn(walk_target_col_ref.at[wtc_idx], mask=has_obj & goal_valid, other=jnp.int32(NO_INDEX))
    col_ok = (col >= jnp.int32(0)) & (col < jnp.int32(cfg.walk_cols))
    safe_col = jnp.clip(col, jnp.int32(0), jnp.int32(cfg.walk_cols - 1))
    n_areas = load_fn(num_areas_ref.at[safe_b], mask=has_obj, other=jnp.int32(0))
    same_area = cur_valid & goal_valid & (cur_area == goal_area) & (cur_area < n_areas)
    raw_direct = load_fn(
        walk_next_ref.at[w_row, safe_col],
        mask=has_obj & cur_valid & col_ok,
        other=jnp.int32(NO_INDEX),
    )
    return jnp.where(same_area, cur_area, jnp.where(cur_valid & col_ok, raw_direct, jnp.int32(NO_INDEX)))


def _triton_write_obj_and_wp(
    out_ref: Any,
    refs: tuple[Any, ...],
    *,
    obs_px: jax.Array,
    obs_py: jax.Array,
    obs_pz: jax.Array,
    fwd_x: jax.Array,
    fwd_y: jax.Array,
    right_x: jax.Array,
    right_y: jax.Array,
    cur_area: jax.Array,
    held_wp: jax.Array,
    safe_stage: jax.Array,
    b_idx: jax.Array,
    safe_b: jax.Array,
    active_i: jax.Array,
    obj_start: int,
    cfg: _ObsSingleCfg,
    load_fn: Any,
    store_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Write 8 objective/waypoint channels and return ``(has_obj, safe_ox, safe_oy, safe_oz, z_row)``."""
    zones_ref, centers_ref, walk_next_ref, walk_target_col_ref, num_areas_ref, obj_area_idx_ref = refs
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    z_vec = jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.float32)

    if not cfg.has_obj_tables:
        for c in range(_OBJECTIVE_OBS_DIM):
            _store_sanitized(out_ref, b_idx, obj_start + c, z_vec, active_i=active_i, store_fn=store_fn)
        return (
            jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.bool_),
            z_vec,
            z_vec,
            z_vec,
            jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.int32),
        )

    z_row = safe_b * jnp.int32(cfg.num_stages) + safe_stage if cfg.zones_batched else safe_stage
    ox = load_fn(zones_ref.at[z_row, 0], mask=active_i, other=zero)
    oy = load_fn(zones_ref.at[z_row, 1], mask=active_i, other=zero)
    oz = load_fn(zones_ref.at[z_row, 2], mask=active_i, other=zero)
    has_obj = active_i & jnp.isfinite(ox) & jnp.isfinite(oy) & jnp.isfinite(oz)
    safe_ox, safe_oy, safe_oz = jnp.where(has_obj, ox, zero), jnp.where(has_obj, oy, zero), jnp.where(has_obj, oz, zero)
    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))

    ofwd, oright, oup, odist, _ = _triton_ego_dir_and_dist(
        safe_ox - obs_px,
        safe_oy - obs_py,
        safe_oz - obs_pz,
        fwd_x=fwd_x,
        fwd_y=fwd_y,
        right_x=right_x,
        right_y=right_y,
    )
    odist_norm = jnp.clip(odist / range_denom, zero, one)
    for c, ov in enumerate((ofwd, oright, oup, odist_norm)):
        _store_sanitized(
            out_ref, b_idx, obj_start + c, jnp.where(has_obj, ov, zero), active_i=active_i, store_fn=store_fn
        )

    if not cfg.has_nav:
        for c in range(4, 8):
            _store_sanitized(out_ref, b_idx, obj_start + c, z_vec, active_i=active_i, store_fn=store_fn)
        return has_obj, safe_ox, safe_oy, safe_oz, z_row

    goal_area = _triton_resolve_goal_area(
        centers_ref,
        num_areas_ref,
        obj_area_idx_ref,
        safe_stage=safe_stage,
        safe_ox=safe_ox,
        safe_oy=safe_oy,
        safe_oz=safe_oz,
        has_obj=has_obj,
        safe_b=safe_b,
        cfg=cfg,
        load_fn=load_fn,
    )
    goal_limit = cfg.area_cap if cfg.has_walk_target_col else cfg.walk_cols
    cur_valid = (cur_area >= jnp.int32(0)) & (cur_area < jnp.int32(cfg.walk_rows))
    goal_valid = (goal_area >= jnp.int32(0)) & (goal_area < jnp.int32(goal_limit))
    safe_cur = jnp.clip(cur_area, jnp.int32(0), jnp.int32(cfg.walk_rows - 1))
    safe_goal = jnp.clip(goal_area, jnp.int32(0), jnp.int32(goal_limit - 1))

    direct_next = _triton_load_direct_next(
        walk_next_ref,
        walk_target_col_ref,
        num_areas_ref,
        cur_area=cur_area,
        goal_area=goal_area,
        safe_cur=safe_cur,
        safe_goal=safe_goal,
        cur_valid=cur_valid,
        goal_valid=goal_valid,
        has_obj=has_obj,
        safe_b=safe_b,
        cfg=cfg,
        load_fn=load_fn,
    )
    held_valid = (held_wp >= jnp.int32(0)) & (held_wp < jnp.int32(cfg.area_cap))
    raw_next = jnp.where(held_valid, held_wp, direct_next)
    next_valid = (raw_next >= jnp.int32(0)) & (raw_next < jnp.int32(cfg.area_cap))
    safe_next = jnp.clip(raw_next, jnp.int32(0), jnp.int32(cfg.area_cap - 1))
    at_goal = safe_cur == safe_goal

    c_row = safe_b * jnp.int32(cfg.area_cap) + safe_next if cfg.centers_batched else safe_next
    need_c = has_obj & (~at_goal) & next_valid
    wpx = jnp.where(at_goal, safe_ox, load_fn(centers_ref.at[c_row, 0], mask=need_c, other=zero))
    wpy = jnp.where(at_goal, safe_oy, load_fn(centers_ref.at[c_row, 1], mask=need_c, other=zero))
    wpz = jnp.where(at_goal, safe_oz, load_fn(centers_ref.at[c_row, 2], mask=need_c, other=zero))
    has_wp = has_obj & cur_valid & goal_valid & (next_valid | at_goal)

    wfwd, wright, wup, wdist, _ = _triton_ego_dir_and_dist(
        wpx - obs_px,
        wpy - obs_py,
        wpz - obs_pz,
        fwd_x=fwd_x,
        fwd_y=fwd_y,
        right_x=right_x,
        right_y=right_y,
    )
    wdist_norm = jnp.clip(wdist / range_denom, zero, one)
    for c, wv in enumerate((wfwd, wright, wup, wdist_norm)):
        _store_sanitized(
            out_ref, b_idx, obj_start + 4 + c, jnp.where(has_wp, wv, zero), active_i=active_i, store_fn=store_fn
        )
    return has_obj, safe_ox, safe_oy, safe_oz, z_row


def _triton_write_teammates(
    out_ref: Any,
    pos_ref: Any,
    stance_ref: Any,
    *,
    own_total: jax.Array,
    own_alive: jax.Array,
    vis_allies: jax.Array,
    t_idx: list[jax.Array],
    obs_px: jax.Array,
    obs_py: jax.Array,
    obs_pz: jax.Array,
    fwd_x: jax.Array,
    fwd_y: jax.Array,
    right_x: jax.Array,
    right_y: jax.Array,
    b_idx: jax.Array,
    base_b: jax.Array,
    active_i: jax.Array,
    tm_start: int,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Write ``_TEAMMATE_OBS_DIM`` (20) team status + top-3 visible teammate channels."""
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))

    own_alive_frac = jnp.clip(own_alive / jnp.maximum(own_total, one), zero, one)
    vis_allies_norm = jnp.tanh(vis_allies / jnp.float32(_ENEMY_COUNT_TANH_SCALE))
    _store_sanitized(out_ref, b_idx, tm_start + 0, own_alive_frac, active_i=active_i, store_fn=store_fn)
    _store_sanitized(out_ref, b_idx, tm_start + 1, vis_allies_norm, active_i=active_i, store_fn=store_fn)

    for k in range(_TEAMMATE_OBS_K):
        col0 = tm_start + 2 + k * 6
        tgt_j = t_idx[k]
        present = active_i & (tgt_j >= jnp.int32(0))
        j_flat = base_b + jnp.maximum(tgt_j, jnp.int32(0))
        tx = load_fn(pos_ref.at[j_flat, 0], mask=present, other=zero)
        ty = load_fn(pos_ref.at[j_flat, 1], mask=present, other=zero)
        tz = load_fn(pos_ref.at[j_flat, 2], mask=present, other=zero)
        dfwd, dright, dup, dist, _ = _triton_ego_dir_and_dist(
            tx - obs_px,
            ty - obs_py,
            tz - obs_pz,
            fwd_x=fwd_x,
            fwd_y=fwd_y,
            right_x=right_x,
            right_y=right_y,
        )
        dist_norm = jnp.clip(dist / range_denom, zero, one)
        st = load_fn(stance_ref.at[j_flat], mask=present, other=jnp.int8(0)).astype(jnp.float32) / jnp.float32(2.0)
        for c, sv in enumerate((present.astype(jnp.float32), dfwd, dright, dup, dist_norm, st)):
            _store_sanitized(
                out_ref, b_idx, col0 + c, jnp.where(present, sv, zero), active_i=active_i, store_fn=store_fn
            )


def _triton_write_l1_ordnance_and_c4(
    out_ref: Any,
    refs: tuple[Any, ...],
    *,
    obs_px: jax.Array,
    obs_py: jax.Array,
    obs_pz: jax.Array,
    b_idx: jax.Array,
    safe_b: jax.Array,
    obs_flat: jax.Array,
    agent_idx: jax.Array,
    active_i: jax.Array,
    l1_start: int,
    cfg: _ObsSingleCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Write L1 non-frag ordnance stock (7) and active own C4 flag (1)."""
    (
        ord_stock_ref,
        pickup_stock_ref,
        ub_kind_ref,
        ub_ammo_ref,
        ord_active_ref,
        ord_kind_ref,
        ord_owner_ref,
        ord_pos_ref,
    ) = refs
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)

    ub_kind = load_fn(ub_kind_ref.at[obs_flat], mask=active_i, other=jnp.int8(0)).astype(jnp.int32)
    ub_ord = _triton_underbarrel_ord_kind(ub_kind)
    ub_ammo = jnp.maximum(
        load_fn(ub_ammo_ref.at[obs_flat], mask=active_i, other=jnp.int16(0)).astype(jnp.int32),
        jnp.int32(0),
    )
    for idx_k, kind in enumerate(range(2, NUM_ORD_KINDS)):
        base_s = load_fn(ord_stock_ref.at[obs_flat, jnp.int32(kind)], mask=active_i, other=jnp.int16(0)).astype(
            jnp.int32
        )
        if cfg.has_pickups:
            pk_s = load_fn(pickup_stock_ref.at[obs_flat, jnp.int32(kind)], mask=active_i, other=jnp.int16(0)).astype(
                jnp.int32
            )
            base_s = jnp.maximum(base_s, pk_s)
        add_s = jnp.where((ub_ord > jnp.int32(ORD_NONE)) & (ub_ord == jnp.int32(kind)), ub_ammo, jnp.int32(0))
        lim = float(max(DEFAULT_GRENADE_CARRY_LIMITS[kind], 1))
        val = jnp.clip((base_s + add_s).astype(jnp.float32) / jnp.float32(lim), zero, one)
        _store_sanitized(out_ref, b_idx, l1_start + idx_k, val, active_i=active_i, store_fn=store_fn)

    c4_col = l1_start + _ORDNANCE_STOCK_OBS_DIM
    if cfg.num_ord > 0:
        ord_base = safe_b * jnp.int32(cfg.num_ord)
        max_r2 = jnp.float32(C4_DETONATE_MAX_RANGE * C4_DETONATE_MAX_RANGE)

        def c4_body(o: jax.Array, found: jax.Array) -> jax.Array:
            need = active_i & (~found)
            o_row = ord_base + o
            o_act = need & (load_fn(ord_active_ref.at[o_row], mask=need, other=jnp.uint8(0)) != jnp.uint8(0))
            o_kind = load_fn(ord_kind_ref.at[o_row], mask=o_act, other=jnp.int8(0)).astype(jnp.int32)
            o_owner = load_fn(ord_owner_ref.at[o_row], mask=o_act, other=jnp.int16(-1)).astype(jnp.int32)
            is_own = o_act & (o_kind == jnp.int32(ORD_C4)) & (o_owner == agent_idx)
            ox = load_fn(ord_pos_ref.at[o_row, 0], mask=is_own, other=zero)
            oy = load_fn(ord_pos_ref.at[o_row, 1], mask=is_own, other=zero)
            oz = load_fn(ord_pos_ref.at[o_row, 2], mask=is_own, other=zero)
            d2 = (ox - obs_px) * (ox - obs_px) + (oy - obs_py) * (oy - obs_py) + (oz - obs_pz) * (oz - obs_pz)
            return found | (is_own & (d2 <= max_r2))

        has_c4 = jax.lax.fori_loop(
            jnp.int32(0), jnp.int32(cfg.num_ord), c4_body, jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.bool_)
        )
    else:
        has_c4 = jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.bool_)
    _store_sanitized(out_ref, b_idx, c4_col, has_c4.astype(jnp.float32), active_i=active_i, store_fn=store_fn)


def _triton_compute_zone_flags(
    refs: tuple[Any, ...],
    *,
    obs_px: jax.Array,
    obs_py: jax.Array,
    obs_pz: jax.Array,
    cur_area: jax.Array,
    stage_i: jax.Array,
    has_obj: jax.Array,
    safe_ox: jax.Array,
    safe_oy: jax.Array,
    safe_oz: jax.Array,
    z_row: jax.Array,
    safe_b: jax.Array,
    base_b: jax.Array,
    cfg: _ObsSingleCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(in_capture_zone, objective_contested, is_cache)`` boolean vectors."""
    pos_ref, team_ref, area_idx_ref, agent_flags_ref, zones_ref, obj_mask_ref, has_stage_mask_ref = refs
    zero = jnp.float32(0.0)
    b_false = jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.bool_)
    if not cfg.has_obj_tables:
        return b_false, b_false, b_false

    zone_radius = (
        load_fn(zones_ref.at[z_row, 3], mask=has_obj, other=jnp.float32(DEFAULT_ZONE_RADIUS))
        if cfg.zone_cols >= 4
        else jnp.full((OBS_SINGLE_BLOCK_B,), jnp.float32(DEFAULT_ZONE_RADIUS), dtype=jnp.float32)
    )
    is_cache = (
        (load_fn(zones_ref.at[z_row, 4], mask=has_obj, other=zero) > jnp.float32(0.5)) & has_obj
        if cfg.zone_cols >= 5
        else b_false
    )
    if cfg.has_obj_area_mask:
        m_stage = jnp.clip(stage_i, jnp.int32(0), jnp.int32(cfg.obj_area_mask_stages - 1))
        m_row = safe_b * jnp.int32(cfg.obj_area_mask_stages) + m_stage if cfg.obj_area_mask_batched else m_stage
        has_sm = has_obj & (load_fn(has_stage_mask_ref.at[m_row], mask=has_obj, other=jnp.uint8(0)) != jnp.uint8(0))
    else:
        m_row = jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.int32)
        has_sm = b_false

    def _agent_in_zone(ax: jax.Array, ay: jax.Array, az: jax.Array, a_area: jax.Array) -> jax.Array:
        dd = jnp.sqrt(
            jnp.maximum(
                (ax - safe_ox) * (ax - safe_ox) + (ay - safe_oy) * (ay - safe_oy) + (az - safe_oz) * (az - safe_oz),
                zero,
            )
        )
        sphere_in = has_obj & (dd <= zone_radius)
        if not cfg.has_obj_area_mask:
            return sphere_in
        a_ok = (a_area >= jnp.int32(0)) & (a_area < jnp.int32(cfg.obj_area_mask_areas))
        safe_a = jnp.clip(a_area, jnp.int32(0), jnp.int32(cfg.obj_area_mask_areas - 1))
        m_val = load_fn(obj_mask_ref.at[m_row, safe_a], mask=has_sm & a_ok, other=jnp.uint8(0)) != jnp.uint8(0)
        return jnp.where(has_sm, has_obj & a_ok & m_val, sphere_in)

    in_cap = _agent_in_zone(obs_px, obs_py, obs_pz, cur_area)
    need_contest = has_obj & (~is_cache)

    def contest_body(j: jax.Array, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        sec_c, ins_c = carry
        j_flat = base_b + j
        af = load_fn(agent_flags_ref.at[j_flat], mask=need_contest, other=jnp.uint8(0)).astype(jnp.int32)
        j_live = (
            need_contest
            & ((af & jnp.int32(_AF_ACTIVE)) != jnp.int32(0))
            & ((af & jnp.int32(_AF_ALIVE)) != jnp.int32(0))
        )
        j_team = load_fn(team_ref.at[j_flat], mask=j_live, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
        is_s = j_live & (j_team == jnp.int32(TEAM_SECURITY))
        is_i = j_live & (j_team == jnp.int32(TEAM_INSURGENT))
        chk = is_s | is_i
        in_z = _agent_in_zone(
            load_fn(pos_ref.at[j_flat, 0], mask=chk, other=zero),
            load_fn(pos_ref.at[j_flat, 1], mask=chk, other=zero),
            load_fn(pos_ref.at[j_flat, 2], mask=chk, other=zero),
            load_fn(area_idx_ref.at[j_flat], mask=chk, other=jnp.int32(NO_INDEX)),
        )
        return sec_c + (is_s & in_z).astype(jnp.int32), ins_c + (is_i & in_z).astype(jnp.int32)

    sec_in, ins_in = jax.lax.fori_loop(
        jnp.int32(0),
        jnp.int32(cfg.num_agents),
        contest_body,
        (jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.int32), jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.int32)),
    )
    return in_cap, need_contest & (sec_in > jnp.int32(0)) & (ins_in > jnp.int32(0)), is_cache


def _triton_write_l1_and_macro(
    out_ref: Any,
    refs: tuple[Any, ...],
    *,
    obs_px: jax.Array,
    obs_py: jax.Array,
    obs_pz: jax.Array,
    obs_team: jax.Array,
    cur_area: jax.Array,
    stage_i: jax.Array,
    has_obj: jax.Array,
    safe_ox: jax.Array,
    safe_oy: jax.Array,
    safe_oz: jax.Array,
    z_row: jax.Array,
    b_idx: jax.Array,
    safe_b: jax.Array,
    base_b: jax.Array,
    obs_flat: jax.Array,
    agent_idx: jax.Array,
    active_i: jax.Array,
    l1_start: int,
    cfg: _ObsSingleCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Write L1 ordnance stock (7), active own C4 (1), and macro obs (10) channels."""
    _triton_write_l1_ordnance_and_c4(
        out_ref,
        refs[4:12],
        obs_px=obs_px,
        obs_py=obs_py,
        obs_pz=obs_pz,
        b_idx=b_idx,
        safe_b=safe_b,
        obs_flat=obs_flat,
        agent_idx=agent_idx,
        active_i=active_i,
        l1_start=l1_start,
        cfg=cfg,
        load_fn=load_fn,
        store_fn=store_fn,
    )
    cap_prog_ref, cache_hp_ref, counterattack_ref, counter_ticks_ref = refs[12:16]
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    team_code = jnp.where(
        obs_team == jnp.int32(TEAM_SECURITY),
        one,
        jnp.where(obs_team == jnp.int32(TEAM_INSURGENT), zero - one, zero),
    )
    cap_b = load_fn(cap_prog_ref.at[safe_b], mask=active_i, other=zero)
    cache_hp_b = load_fn(cache_hp_ref.at[safe_b], mask=active_i, other=zero)
    ctr_bool = load_fn(counterattack_ref.at[safe_b], mask=active_i, other=jnp.uint8(0)) != jnp.uint8(0)
    clock_sec = load_fn(counter_ticks_ref.at[safe_b], mask=active_i, other=jnp.int32(0)).astype(
        jnp.float32
    ) * jnp.float32(cfg.dt)
    round_time_rem = jnp.where(~ctr_bool, jnp.clip(clock_sec / jnp.float32(900.0), zero, one), zero)
    ctr_time_rem = jnp.where(ctr_bool, jnp.clip(clock_sec / jnp.float32(120.0), zero, one), zero)

    in_cap, contested, is_cache = _triton_compute_zone_flags(
        (*refs[:4], *refs[16:19]),
        obs_px=obs_px,
        obs_py=obs_py,
        obs_pz=obs_pz,
        cur_area=cur_area,
        stage_i=stage_i,
        has_obj=has_obj,
        safe_ox=safe_ox,
        safe_oy=safe_oy,
        safe_oz=safe_oz,
        z_row=z_row,
        safe_b=safe_b,
        base_b=base_b,
        cfg=cfg,
        load_fn=load_fn,
    )
    cache_bc = jnp.where(is_cache, cache_hp_b / jnp.float32(DEFAULT_INITIAL_CACHE_HEALTH), zero)
    macro_start = l1_start + _ORDNANCE_STOCK_OBS_DIM + _L1_C4_ACTIVE_OBS_DIM
    macro_vals = (
        team_code,
        stage_i.astype(jnp.float32),
        cap_b,
        cache_bc,
        ctr_bool.astype(jnp.float32),
        round_time_rem,
        ctr_time_rem,
        in_cap.astype(jnp.float32),
        contested.astype(jnp.float32),
        is_cache.astype(jnp.float32),
    )
    for c, mv in enumerate(macro_vals):
        _store_sanitized(out_ref, b_idx, macro_start + c, mv, active_i=active_i, store_fn=store_fn)


def _triton_load_and_write_base(
    out_ref: Any,
    refs: tuple[Any, ...],
    *,
    obs_kin: tuple[jax.Array, ...],
    obs_meta: tuple[jax.Array, ...],
    vis_enemies: jax.Array,
    b_idx: jax.Array,
    obs_flat: jax.Array,
    active_i: jax.Array,
    cfg: _ObsSingleCfg,
    load_fn: Any,
    store_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Load observer weapon/posture/perception scalars, write BASE_OBS_DIM (37), return ``(raw_wid, clip_wid)``."""
    (
        health_ref,
        stamina_ref,
        stamina_max_ref,
        stance_timer_ref,
        lean_ref,
        crouch_frac_ref,
        crawl_time_ref,
        weapon_ready_timer_ref,
        sprint_time_ref,
        sights_up_ref,
        ammo_in_clip_ref,
        ammo_reserve_ref,
        slot_ref,
        other_slot_wid_ref,
        other_slot_clip_ref,
        reload_kind_ref,
        reload_elapsed_ref,
        draw_timer_ref,
        fire_cd_ref,
        melee_cd_ref,
        weapon_id_ref,
        blind_ticks_ref,
        deaf_ticks_ref,
        suppression_ref,
        frag_stock_ref,
        throw_busy_ref,
        weapon_obs_tbl_ref,
    ) = refs
    vel_fwd, vel_right, vel_up, sin_yaw, cos_yaw, self_pitch_obs, obs_pitch, obs_stance_i = obs_kin
    obs_alive, obs_on_ground, obs_on_ladder, obs_wall_blocked, has_light, has_laser, siderail_on = obs_meta
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)

    obs_ammo_clip = load_fn(ammo_in_clip_ref.at[obs_flat], mask=active_i, other=jnp.int16(0)).astype(jnp.int32)
    obs_slot = load_fn(slot_ref.at[obs_flat], mask=active_i, other=jnp.int8(0)).astype(jnp.int32)
    has_other_slot = load_fn(other_slot_wid_ref.at[obs_flat], mask=active_i, other=jnp.int32(-1)) >= jnp.int32(0)
    other_slot_ammo = jnp.where(
        has_other_slot,
        load_fn(other_slot_clip_ref.at[obs_flat], mask=active_i, other=jnp.int16(0)).astype(jnp.float32)
        / jnp.float32(30.0),
        zero,
    )
    is_reloading = load_fn(reload_kind_ref.at[obs_flat], mask=active_i, other=jnp.int8(0)).astype(
        jnp.int32
    ) > jnp.int32(0)
    reload_el_norm = jnp.where(
        is_reloading,
        jnp.clip(load_fn(reload_elapsed_ref.at[obs_flat], mask=active_i, other=zero) / jnp.float32(10.0), zero, one),
        zero,
    )
    obs_draw_t = load_fn(draw_timer_ref.at[obs_flat], mask=active_i, other=zero)
    active_cd = jnp.where(
        obs_slot == jnp.int32(WEAPON_SLOT_KNIFE),
        load_fn(melee_cd_ref.at[obs_flat], mask=active_i, other=zero),
        load_fn(fire_cd_ref.at[obs_flat], mask=active_i, other=zero),
    )
    weapon_ready_norm = jnp.where(
        is_reloading, zero, jnp.clip(jnp.maximum(obs_draw_t, active_cd) / jnp.float32(3.0), zero, one)
    )
    obs_crawl_t = load_fn(crawl_time_ref.at[obs_flat], mask=active_i, other=zero)
    obs_wready_t = load_fn(weapon_ready_timer_ref.at[obs_flat], mask=active_i, other=zero)
    is_crawling = (obs_stance_i == jnp.int32(STANCE_PRONE)) & (
        (obs_crawl_t >= jnp.float32(CRAWL_LOWER_SECONDS)) | (obs_wready_t > zero)
    )
    prone_floor_blk = (obs_stance_i == jnp.int32(STANCE_PRONE)) & (obs_pitch < jnp.float32(PRONE_FLOOR_BLOCK_PITCH_DEG))
    gun_lowered = (
        (obs_wready_t > zero)
        | (obs_draw_t > zero)
        | obs_wall_blocked
        | obs_on_ladder
        | (load_fn(sprint_time_ref.at[obs_flat], mask=active_i, other=zero) > zero)
        | (~obs_on_ground)
        | is_crawling
        | prone_floor_blk
    )
    obs_raw_wid = load_fn(weapon_id_ref.at[obs_flat], mask=active_i, other=jnp.int32(-1))
    clip_obs_wid = jnp.clip(obs_raw_wid, jnp.int32(0), jnp.int32(max(0, cfg.num_firearms - 1)))
    allow_crawl = load_fn(weapon_obs_tbl_ref.at[clip_obs_wid, 10], mask=active_i, other=zero) > jnp.float32(0.5)
    obs_stam_max = jnp.maximum(load_fn(stamina_max_ref.at[obs_flat], mask=active_i, other=one), one)

    base_vals = (
        vel_fwd,
        vel_right,
        vel_up,
        sin_yaw,
        cos_yaw,
        self_pitch_obs,
        obs_stance_i.astype(jnp.float32) / jnp.float32(2.0),
        load_fn(health_ref.at[obs_flat], mask=active_i, other=zero) / jnp.float32(FULL_HEALTH),
        obs_alive.astype(jnp.float32),
        load_fn(stamina_ref.at[obs_flat], mask=active_i, other=zero) / obs_stam_max,
        obs_on_ground.astype(jnp.float32),
        obs_on_ladder.astype(jnp.float32),
        (load_fn(stance_timer_ref.at[obs_flat], mask=active_i, other=zero) > zero).astype(jnp.float32),
        active_i.astype(jnp.float32),
        load_fn(lean_ref.at[obs_flat], mask=active_i, other=zero),
        load_fn(crouch_frac_ref.at[obs_flat], mask=active_i, other=zero),
        load_fn(sights_up_ref.at[obs_flat], mask=active_i, other=zero),
        obs_ammo_clip.astype(jnp.float32) / jnp.float32(30.0),
        load_fn(ammo_reserve_ref.at[obs_flat], mask=active_i, other=jnp.int16(0)).astype(jnp.float32)
        / jnp.float32(120.0),
        (obs_ammo_clip <= jnp.int32(0)).astype(jnp.float32),
        jnp.clip(obs_slot.astype(jnp.float32) / jnp.float32(WEAPON_SLOT_KNIFE), zero, one),
        has_other_slot.astype(jnp.float32),
        other_slot_ammo,
        is_reloading.astype(jnp.float32),
        reload_el_norm,
        weapon_ready_norm,
        gun_lowered.astype(jnp.float32),
        (is_crawling & (~allow_crawl)).astype(jnp.float32),
        has_light,
        has_laser,
        siderail_on,
        (
            load_fn(blind_ticks_ref.at[obs_flat], mask=active_i, other=jnp.int16(0)).astype(jnp.int32) > jnp.int32(0)
        ).astype(jnp.float32),
        (
            load_fn(deaf_ticks_ref.at[obs_flat], mask=active_i, other=jnp.int16(0)).astype(jnp.int32) > jnp.int32(0)
        ).astype(jnp.float32),
        load_fn(suppression_ref.at[obs_flat], mask=active_i, other=zero) / jnp.float32(MAX_LEVEL),
        jnp.tanh(vis_enemies / jnp.float32(_ENEMY_COUNT_TANH_SCALE)),
        jnp.clip(
            load_fn(frag_stock_ref.at[obs_flat], mask=active_i, other=jnp.int16(0)).astype(jnp.float32)
            / jnp.float32(max(DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG], 1)),
            zero,
            one,
        ),
        jnp.clip(
            load_fn(throw_busy_ref.at[obs_flat], mask=active_i, other=zero) / jnp.float32(DEFAULT_THROW_BUSY_SECONDS),
            zero,
            one,
        ),
    )
    for c, bv in enumerate(base_vals):
        _store_sanitized(out_ref, b_idx, c, bv, active_i=active_i, store_fn=store_fn)
    return obs_raw_wid, clip_obs_wid


def _triton_write_tail_l0(
    out_ref: Any,
    *,
    weapon_obs_tbl_ref: Any,
    cook_kind_ref: Any,
    cook_hold_ref: Any,
    fuse_ticks_ref: Any,
    hearing_vals: tuple[jax.Array, ...],
    obs_raw_wid: jax.Array,
    clip_obs_wid: jax.Array,
    obs_cook_underhand: jax.Array,
    obs_inc_impact: jax.Array,
    b_idx: jax.Array,
    obs_flat: jax.Array,
    active_i: jax.Array,
    offsets: tuple[int, int, int, int],
    cfg: _ObsSingleCfg,
    load_fn: Any,
    store_fn: Any,
) -> None:
    """Write hearing (6), weapon obs (10), reserved light spots (10), and cooking obs (2)."""
    hearing_start, weapon_start, light_start, cook_start = offsets
    shot_int, shot_fwd, shot_right, step_int, step_fwd, step_right = hearing_vals
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    z_vec = jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.float32)

    has_shot, has_step = shot_int > zero, step_int > zero
    h_vals = (
        jnp.where(has_shot, shot_fwd, zero),
        jnp.where(has_shot, shot_right, zero),
        shot_int,
        jnp.where(has_step, step_fwd, zero),
        jnp.where(has_step, step_right, zero),
        step_int,
    )
    for c, hv in enumerate(h_vals):
        _store_sanitized(out_ref, b_idx, hearing_start + c, hv, active_i=active_i, store_fn=store_fn)

    has_weapon = active_i & (obs_raw_wid >= jnp.int32(0)) & (obs_raw_wid < jnp.int32(cfg.num_firearms))
    for c in range(_WEAPON_OBS_DIM):
        wv = load_fn(weapon_obs_tbl_ref.at[clip_obs_wid, c], mask=has_weapon, other=zero)
        _store_sanitized(
            out_ref, b_idx, weapon_start + c, jnp.where(has_weapon, wv, zero), active_i=active_i, store_fn=store_fn
        )

    for c in range(_ENEMY_LIGHT_SPOT_DIM):
        store_fn(out_ref.at[b_idx, jnp.int32(light_start + c)], z_vec)

    ck = load_fn(cook_kind_ref.at[obs_flat], mask=active_i, other=jnp.int8(0)).astype(jnp.int32)
    hold_t = load_fn(cook_hold_ref.at[obs_flat], mask=active_i, other=jnp.int16(0)).astype(jnp.int32)
    safe_ck = jnp.clip(ck, jnp.int32(0), jnp.int32(cfg.fuse_max_idx))
    base_fuse = load_fn(fuse_ticks_ref.at[safe_ck], mask=active_i, other=jnp.int32(0))
    is_holding = (ck > jnp.int32(ORD_NONE)) & (ck < jnp.int32(NUM_ORD_KINDS))
    can_cook = is_holding & (~obs_cook_underhand) & (~((ck == jnp.int32(ORD_INCENDIARY)) & obs_inc_impact))
    cooked = jnp.where(can_cook, jnp.maximum(hold_t - jnp.int32(cfg.fuse_start_ticks), jnp.int32(0)), jnp.int32(0))
    rem_fuse = jnp.where(is_holding, jnp.maximum(base_fuse - cooked, jnp.int32(0)), jnp.int32(0))
    is_cooking = ck > jnp.int32(ORD_NONE)
    rem_frac = jnp.where(
        is_cooking,
        jnp.clip(rem_fuse.astype(jnp.float32) / jnp.maximum(base_fuse.astype(jnp.float32), one), zero, one),
        zero,
    )
    _store_sanitized(
        out_ref, b_idx, cook_start + 0, is_cooking.astype(jnp.float32), active_i=active_i, store_fn=store_fn
    )
    _store_sanitized(out_ref, b_idx, cook_start + 1, rem_frac, active_i=active_i, store_fn=store_fn)


def _obs_offsets(num_rays: int) -> tuple[int, int, int, int, int, int, int, int, int]:
    """Return ``(rays, enemy, obj, hearing, weapon, tm, light, cook, l1)`` column start offsets."""
    rays_start = _BASE_OBS_DIM
    enemy_start = rays_start + num_rays * 3
    obj_start = enemy_start + _ENEMY_SET_DIM
    hearing_start = obj_start + _OBJECTIVE_OBS_DIM
    weapon_start = hearing_start + _HEARING_OBS_DIM
    tm_start = weapon_start + _WEAPON_OBS_DIM
    light_start = tm_start + _TEAMMATE_OBS_DIM
    cook_start = light_start + _ENEMY_LIGHT_SPOT_DIM
    l1_start = cook_start + _COOKING_OBS_DIM
    return rays_start, enemy_start, obj_start, hearing_start, weapon_start, tm_start, light_start, cook_start, l1_start


def _triton_load_obs_kinematics(
    refs: tuple[Any, ...],
    *,
    obs_flat: jax.Array,
    safe_b: jax.Array,
    active_i: jax.Array,
    cfg: _ObsSingleCfg,
    load_fn: Any,
) -> tuple[jax.Array, ...]:
    """Load observer position, velocity, orientation basis, team, stance, and optional aim noise."""
    pos_ref, vel_ref, yaw_ref, pitch_ref, team_ref, stance_ref, yaw_noise_ref, pitch_noise_ref, sp_noise_ref = refs
    zero = jnp.float32(0.0)
    z_vec = jnp.zeros((OBS_SINGLE_BLOCK_B,), dtype=jnp.float32)
    obs_px = load_fn(pos_ref.at[obs_flat, 0], mask=active_i, other=zero)
    obs_py = load_fn(pos_ref.at[obs_flat, 1], mask=active_i, other=zero)
    obs_pz = load_fn(pos_ref.at[obs_flat, 2], mask=active_i, other=zero)
    obs_vx = load_fn(vel_ref.at[obs_flat, 0], mask=active_i, other=zero)
    obs_vy = load_fn(vel_ref.at[obs_flat, 1], mask=active_i, other=zero)
    obs_vz = load_fn(vel_ref.at[obs_flat, 2], mask=active_i, other=zero)
    obs_yaw = load_fn(yaw_ref.at[obs_flat], mask=active_i, other=zero)
    obs_pitch = load_fn(pitch_ref.at[obs_flat], mask=active_i, other=zero)
    obs_team = load_fn(team_ref.at[obs_flat], mask=active_i, other=jnp.int8(TEAM_NONE)).astype(jnp.int32)
    obs_stance_i = load_fn(stance_ref.at[obs_flat], mask=active_i, other=jnp.int8(0)).astype(jnp.int32)
    yaw_rad = obs_yaw * jnp.float32(_DEG2RAD)
    sin_yaw, cos_yaw = jnp.sin(yaw_rad), jnp.cos(yaw_rad)
    fwd_x, fwd_y, right_x, right_y = cos_yaw, sin_yaw, sin_yaw, zero - cos_yaw
    yaw_noise = load_fn(yaw_noise_ref.at[safe_b], mask=active_i, other=zero) if cfg.has_aim_noise else z_vec
    pitch_noise = load_fn(pitch_noise_ref.at[safe_b], mask=active_i, other=zero) if cfg.has_aim_noise else z_vec
    self_pitch_obs = (
        jnp.clip(
            obs_pitch + load_fn(sp_noise_ref.at[safe_b], mask=active_i, other=zero),
            zero - jnp.float32(MAX_VIEW_PITCH),
            jnp.float32(MAX_VIEW_PITCH),
        )
        / jnp.float32(90.0)
        if cfg.has_aim_noise
        else obs_pitch / jnp.float32(90.0)
    )
    return (
        obs_px,
        obs_py,
        obs_pz,
        obs_vx,
        obs_vy,
        obs_vz,
        obs_yaw,
        obs_pitch,
        obs_team,
        obs_stance_i,
        sin_yaw,
        cos_yaw,
        fwd_x,
        fwd_y,
        right_x,
        right_y,
        yaw_noise,
        pitch_noise,
        self_pitch_obs,
    )


def _make_obs_single_kernel(cfg: _ObsSingleCfg, *, load_fn: Any, store_fn: Any) -> Any:
    """Construct the fused Pallas-Triton kernel for ``build_obs_single``."""
    rays_start, enemy_start, obj_start, hearing_start, weapon_start, tm_start, light_start, cook_start, l1_start = (
        _obs_offsets(cfg.num_rays)
    )

    def kernel(  # noqa: PLR0917
        pos_ref: Any,
        vel_ref: Any,
        yaw_ref: Any,
        pitch_ref: Any,
        stance_ref: Any,
        health_ref: Any,
        stamina_ref: Any,
        stamina_max_ref: Any,
        team_ref: Any,
        area_idx_ref: Any,
        held_wp_ref: Any,
        agent_flags_ref: Any,
        sight_ref: Any,
        obs_flags_ref: Any,
        stance_timer_ref: Any,
        lean_ref: Any,
        crouch_frac_ref: Any,
        crawl_time_ref: Any,
        weapon_ready_timer_ref: Any,
        sprint_time_ref: Any,
        sights_up_ref: Any,
        ammo_in_clip_ref: Any,
        ammo_reserve_ref: Any,
        slot_ref: Any,
        other_slot_wid_ref: Any,
        other_slot_clip_ref: Any,
        reload_kind_ref: Any,
        reload_elapsed_ref: Any,
        draw_timer_ref: Any,
        fire_cd_ref: Any,
        melee_cd_ref: Any,
        weapon_id_ref: Any,
        blind_ticks_ref: Any,
        deaf_ticks_ref: Any,
        deaf_scale_ref: Any,
        suppression_ref: Any,
        frag_stock_ref: Any,
        throw_busy_ref: Any,
        cook_kind_ref: Any,
        cook_hold_ref: Any,
        ord_stock_ref: Any,
        ray_ring_ref: Any,
        weapon_obs_tbl_ref: Any,
        enemy_prop_tbl_ref: Any,
        rocket_idx_ref: Any,
        fuse_ticks_ref: Any,
        stage_ref: Any,
        zones_ref: Any,
        centers_ref: Any,
        walk_next_ref: Any,
        walk_target_col_ref: Any,
        num_areas_ref: Any,
        obj_area_idx_ref: Any,
        yaw_noise_ref: Any,
        pitch_noise_ref: Any,
        self_pitch_noise_ref: Any,
        dropout_ref: Any,
        pickup_stock_ref: Any,
        ub_kind_ref: Any,
        ub_ammo_ref: Any,
        ord_active_ref: Any,
        ord_kind_ref: Any,
        ord_owner_ref: Any,
        ord_pos_ref: Any,
        cap_prog_ref: Any,
        cache_hp_ref: Any,
        counterattack_ref: Any,
        counter_ticks_ref: Any,
        obj_mask_ref: Any,
        has_stage_mask_ref: Any,
        eye_height_ref: Any,
        out_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        k_idx = pl.program_id(1)
        agent_idx = jnp.int32(cfg.start_agent) + k_idx
        b_idx = pid * jnp.int32(OBS_SINGLE_BLOCK_B) + jnp.arange(0, OBS_SINGLE_BLOCK_B, dtype=jnp.int32)
        in_bounds = b_idx < jnp.int32(cfg.batch_size)
        safe_b = jnp.minimum(b_idx, jnp.int32(cfg.batch_size - 1))
        base_b = safe_b * jnp.int32(cfg.num_agents)
        obs_flat = base_b + agent_idx
        obs_slot = safe_b * jnp.int32(cfg.num_slice) + k_idx
        out_row = b_idx * jnp.int32(cfg.num_slice) + k_idx
        zero, one, neg_one = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(0.0) - jnp.float32(1.0)
        obs_af = load_fn(agent_flags_ref.at[obs_flat], mask=in_bounds, other=jnp.uint8(0)).astype(jnp.int32)
        active_i = in_bounds & ((obs_af & jnp.int32(_AF_ACTIVE)) != jnp.int32(0))
        obs_alive = (obs_af & jnp.int32(_AF_ALIVE)) != jnp.int32(0)
        obs_on_ground = (obs_af & jnp.int32(_AF_ON_GROUND)) != jnp.int32(0)
        of = load_fn(obs_flags_ref.at[obs_slot], mask=active_i, other=jnp.uint8(0)).astype(jnp.int32)

        (
            obs_px,
            obs_py,
            obs_pz,
            obs_vx,
            obs_vy,
            obs_vz,
            obs_yaw,
            obs_pitch,
            obs_team,
            obs_stance_i,
            sin_yaw,
            cos_yaw,
            fwd_x,
            fwd_y,
            right_x,
            right_y,
            yaw_noise,
            pitch_noise,
            self_pitch_obs,
        ) = _triton_load_obs_kinematics(
            (
                pos_ref,
                vel_ref,
                yaw_ref,
                pitch_ref,
                team_ref,
                stance_ref,
                yaw_noise_ref,
                pitch_noise_ref,
                self_pitch_noise_ref,
            ),
            obs_flat=obs_flat,
            safe_b=obs_slot,
            active_i=active_i,
            cfg=cfg,
            load_fn=load_fn,
        )

        obs_deaf = load_fn(deaf_ticks_ref.at[obs_flat], mask=active_i, other=jnp.int16(0)).astype(jnp.int32)
        obs_deaf_scale = load_fn(deaf_scale_ref.at[obs_flat], mask=active_i, other=one)
        hearing_scale = jnp.where(obs_deaf > jnp.int32(0), jnp.clip(obs_deaf_scale, zero, one), one)
        scan_out = _triton_scan_agents(
            (pos_ref, vel_ref, team_ref, agent_flags_ref, sight_ref, fire_cd_ref, slot_ref),
            obs_px=obs_px,
            obs_py=obs_py,
            obs_pz=obs_pz,
            obs_team=obs_team,
            fwd_x=fwd_x,
            fwd_y=fwd_y,
            right_x=right_x,
            right_y=right_y,
            listener_ok=active_i & obs_alive & (hearing_scale > zero),
            hearing_scale=hearing_scale,
            active_i=active_i,
            base_b=base_b,
            obs_slot=obs_slot,
            agent_idx=agent_idx,
            cfg=cfg,
            load_fn=load_fn,
        )
        vis_enemies, own_total, own_alive, vis_allies = scan_out[0], scan_out[1], scan_out[2], scan_out[3]
        e_idx = list(scan_out[4 + _ENEMY_SET_K : 4 + 2 * _ENEMY_SET_K])
        t_idx = list(scan_out[4 + 2 * _ENEMY_SET_K + _TEAMMATE_OBS_K : 4 + 2 * _ENEMY_SET_K + 2 * _TEAMMATE_OBS_K])
        hearing_vals = scan_out[4 + 2 * _ENEMY_SET_K + 2 * _TEAMMATE_OBS_K :]

        obs_raw_wid, clip_obs_wid = _triton_load_and_write_base(
            out_ref,
            (
                health_ref,
                stamina_ref,
                stamina_max_ref,
                stance_timer_ref,
                lean_ref,
                crouch_frac_ref,
                crawl_time_ref,
                weapon_ready_timer_ref,
                sprint_time_ref,
                sights_up_ref,
                ammo_in_clip_ref,
                ammo_reserve_ref,
                slot_ref,
                other_slot_wid_ref,
                other_slot_clip_ref,
                reload_kind_ref,
                reload_elapsed_ref,
                draw_timer_ref,
                fire_cd_ref,
                melee_cd_ref,
                weapon_id_ref,
                blind_ticks_ref,
                deaf_ticks_ref,
                suppression_ref,
                frag_stock_ref,
                throw_busy_ref,
                weapon_obs_tbl_ref,
            ),
            obs_kin=(
                jnp.clip((obs_vx * fwd_x + obs_vy * fwd_y) / jnp.float32(300.0), neg_one, one),
                jnp.clip((obs_vx * right_x + obs_vy * right_y) / jnp.float32(300.0), neg_one, one),
                jnp.clip(obs_vz / jnp.float32(300.0), zero - jnp.float32(2.0), jnp.float32(2.0)),
                sin_yaw,
                cos_yaw,
                self_pitch_obs,
                obs_pitch,
                obs_stance_i,
            ),
            obs_meta=(
                obs_alive,
                obs_on_ground,
                (of & jnp.int32(_OF_ON_LADDER)) != jnp.int32(0),
                (of & jnp.int32(_OF_WALL_BLOCKED)) != jnp.int32(0),
                ((of & jnp.int32(_OF_HAS_LIGHT)) != jnp.int32(0)).astype(jnp.float32),
                ((of & jnp.int32(_OF_HAS_LASER)) != jnp.int32(0)).astype(jnp.float32),
                (
                    ((of & jnp.int32(_OF_LIGHT_ON)) != jnp.int32(0)) | ((of & jnp.int32(_OF_LASER_ON)) != jnp.int32(0))
                ).astype(jnp.float32),
            ),
            vis_enemies=vis_enemies,
            b_idx=out_row,
            obs_flat=obs_flat,
            active_i=active_i,
            cfg=cfg,
            load_fn=load_fn,
            store_fn=store_fn,
        )

        if cfg.num_rays > 0:

            def ray_body(r: jax.Array, _: None) -> None:
                c0 = r * jnp.int32(3)
                for k_c in range(3):
                    vk = load_fn(ray_ring_ref.at[obs_flat, c0 + jnp.int32(k_c)], mask=active_i, other=zero)
                    _store_sanitized(
                        out_ref,
                        out_row,
                        jnp.int32(rays_start) + c0 + jnp.int32(k_c),
                        vk,
                        active_i=active_i,
                        store_fn=store_fn,
                    )

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(cfg.num_rays), ray_body, None)

        raw_eye_h = load_fn(eye_height_ref.at[obs_flat], mask=active_i, other=zero)
        stance_eye_h = jnp.where(
            obs_stance_i == jnp.int32(STANCE_PRONE),
            jnp.float32(_DEFAULT_EYE_PRONE),
            jnp.where(
                obs_stance_i == jnp.int32(STANCE_CROUCH),
                jnp.float32(_DEFAULT_EYE_CROUCH),
                jnp.float32(_DEFAULT_EYE_STAND),
            ),
        )
        obs_eye_z = obs_pz + jnp.where(raw_eye_h > zero, raw_eye_h, stance_eye_h)

        _triton_write_enemy_slots(
            out_ref,
            (
                pos_ref,
                yaw_ref,
                stance_ref,
                agent_flags_ref,
                weapon_id_ref,
                slot_ref,
                ord_stock_ref,
                enemy_prop_tbl_ref,
                rocket_idx_ref,
                dropout_ref,
            ),
            e_idx=e_idx,
            obs_kin=(
                obs_px,
                obs_py,
                obs_eye_z,
                obs_yaw,
                obs_pitch,
                fwd_x,
                fwd_y,
                right_x,
                right_y,
                yaw_noise,
                pitch_noise,
            ),
            b_idx=out_row,
            safe_b=obs_slot,
            base_b=base_b,
            active_i=active_i,
            enemy_start=enemy_start,
            cfg=cfg,
            load_fn=load_fn,
            store_fn=store_fn,
        )

        cur_area = load_fn(area_idx_ref.at[obs_flat], mask=active_i, other=jnp.int32(NO_INDEX))
        held_wp = load_fn(held_wp_ref.at[obs_flat], mask=active_i, other=jnp.int32(NO_INDEX))
        stage_i = load_fn(stage_ref.at[safe_b], mask=active_i, other=jnp.int32(0))
        safe_stage = jnp.clip(stage_i, jnp.int32(0), jnp.int32(max(0, cfg.num_stages - 1)))
        has_obj, safe_ox, safe_oy, safe_oz, z_row = _triton_write_obj_and_wp(
            out_ref,
            (zones_ref, centers_ref, walk_next_ref, walk_target_col_ref, num_areas_ref, obj_area_idx_ref),
            obs_px=obs_px,
            obs_py=obs_py,
            obs_pz=obs_pz,
            fwd_x=fwd_x,
            fwd_y=fwd_y,
            right_x=right_x,
            right_y=right_y,
            cur_area=cur_area,
            held_wp=held_wp,
            safe_stage=safe_stage,
            b_idx=out_row,
            safe_b=safe_b,
            active_i=active_i,
            obj_start=obj_start,
            cfg=cfg,
            load_fn=load_fn,
            store_fn=store_fn,
        )
        _triton_write_teammates(
            out_ref,
            pos_ref,
            stance_ref,
            own_total=own_total,
            own_alive=own_alive,
            vis_allies=vis_allies,
            t_idx=t_idx,
            obs_px=obs_px,
            obs_py=obs_py,
            obs_pz=obs_pz,
            fwd_x=fwd_x,
            fwd_y=fwd_y,
            right_x=right_x,
            right_y=right_y,
            b_idx=out_row,
            base_b=base_b,
            active_i=active_i,
            tm_start=tm_start,
            load_fn=load_fn,
            store_fn=store_fn,
        )
        _triton_write_tail_l0(
            out_ref,
            weapon_obs_tbl_ref=weapon_obs_tbl_ref,
            cook_kind_ref=cook_kind_ref,
            cook_hold_ref=cook_hold_ref,
            fuse_ticks_ref=fuse_ticks_ref,
            hearing_vals=hearing_vals,
            obs_raw_wid=obs_raw_wid,
            clip_obs_wid=clip_obs_wid,
            obs_cook_underhand=(of & jnp.int32(_OF_COOK_UNDERHAND)) != jnp.int32(0),
            obs_inc_impact=(of & jnp.int32(_OF_INCENDIARY_IMPACT)) != jnp.int32(0),
            b_idx=out_row,
            obs_flat=obs_flat,
            active_i=active_i,
            offsets=(hearing_start, weapon_start, light_start, cook_start),
            cfg=cfg,
            load_fn=load_fn,
            store_fn=store_fn,
        )
        if not cfg.l0_only:
            _triton_write_l1_and_macro(
                out_ref,
                (
                    pos_ref,
                    team_ref,
                    area_idx_ref,
                    agent_flags_ref,
                    ord_stock_ref,
                    pickup_stock_ref,
                    ub_kind_ref,
                    ub_ammo_ref,
                    ord_active_ref,
                    ord_kind_ref,
                    ord_owner_ref,
                    ord_pos_ref,
                    cap_prog_ref,
                    cache_hp_ref,
                    counterattack_ref,
                    counter_ticks_ref,
                    zones_ref,
                    obj_mask_ref,
                    has_stage_mask_ref,
                ),
                obs_px=obs_px,
                obs_py=obs_py,
                obs_pz=obs_pz,
                obs_team=obs_team,
                cur_area=cur_area,
                stage_i=stage_i,
                has_obj=has_obj,
                safe_ox=safe_ox,
                safe_oy=safe_oy,
                safe_oz=safe_oz,
                z_row=z_row,
                b_idx=out_row,
                safe_b=safe_b,
                base_b=base_b,
                obs_flat=obs_flat,
                agent_idx=agent_idx,
                active_i=active_i,
                l1_start=l1_start,
                cfg=cfg,
                load_fn=load_fn,
                store_fn=store_fn,
            )

    return kernel


def _pack_agent_and_obs_flags_slice(
    state: SimState,
    *,
    start_agent: int,
    stop_agent: int,
    fired: jax.Array | None,
    enemy_yaw_known: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack per-agent flags ``uint8[B*A]``, slice sight ``uint8[B*K*A]``, and observer flags ``uint8[B*K]``."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    num_slice = stop_agent - start_agent
    sl = slice(start_agent, stop_agent)
    u8 = jnp.uint8

    af = (
        jnp.where(agents.active_mask, u8(_AF_ACTIVE), u8(0))
        | jnp.where(agents.alive, u8(_AF_ALIVE), u8(0))
        | jnp.where(agents.on_ground, u8(_AF_ON_GROUND), u8(0))
        | jnp.where(agents.weapon.suppressed_weapon, u8(_AF_SUPPRESSED), u8(0))
    )
    if fired is not None:
        af = af | jnp.where(jnp.asarray(fired, dtype=jnp.bool_), u8(_AF_FIRED), u8(0))
    if enemy_yaw_known is not None:
        af = af | jnp.where(jnp.asarray(enemy_yaw_known, dtype=jnp.bool_), u8(_AF_YAW_KNOWN), u8(0))
    else:
        af = af | u8(_AF_YAW_KNOWN)

    sight_flat = state.perception.sight_matrix[:, sl, :].astype(jnp.uint8).reshape(batch_size * num_slice * num_agents)

    of = (
        jnp.where(agents.on_ladder[:, sl], u8(_OF_ON_LADDER), u8(0))
        | jnp.where(agents.motor.wall_blocked[:, sl], u8(_OF_WALL_BLOCKED), u8(0))
        | jnp.where(agents.cooking_underhand[:, sl], u8(_OF_COOK_UNDERHAND), u8(0))
        | jnp.where(agents.incendiary_impact_detonate[:, sl], u8(_OF_INCENDIARY_IMPACT), u8(0))
    )
    if state.gear is not None:
        of = (
            of
            | jnp.where(state.gear.has_light[:, sl], u8(_OF_HAS_LIGHT), u8(0))
            | jnp.where(state.gear.has_laser[:, sl], u8(_OF_HAS_LASER), u8(0))
            | jnp.where(state.gear.light_on[:, sl], u8(_OF_LIGHT_ON), u8(0))
            | jnp.where(state.gear.laser_on[:, sl], u8(_OF_LASER_ON), u8(0))
        )
    return af.reshape(batch_size * num_agents), sight_flat, of.reshape(batch_size * num_slice)


def _prepare_obj_nav_buffers(
    tables: SimStaticTables | None,
    *,
    batch_size: int,
    l0_only: bool,
) -> tuple[dict[str, Any], tuple[jax.Array, ...]]:
    """Normalize optional objective/nav/mask tables into flat 1D/2D Pallas-friendly buffers."""
    d_zones = jnp.zeros((1, 5), dtype=jnp.float32)
    d_centers = jnp.zeros((1, 3), dtype=jnp.float32)
    d_walk = jnp.zeros((1, 1), dtype=jnp.int32)
    d_wtc = jnp.full((1,), NO_INDEX, dtype=jnp.int32)
    d_num_areas = jnp.zeros((batch_size,), dtype=jnp.int32)
    d_oa_idx = jnp.zeros((1,), dtype=jnp.int32)
    d_obj_mask = jnp.zeros((1, 1), dtype=jnp.uint8)
    d_has_sm = jnp.zeros((1,), dtype=jnp.uint8)
    meta: dict[str, Any] = {
        "has_obj_tables": False,
        "zones_batched": False,
        "num_stages": 1,
        "zone_cols": 5,
        "has_nav": False,
        "area_cap": 1,
        "walk_rows": 1,
        "walk_cols": 1,
        "centers_batched": False,
        "walk_batched": False,
        "has_walk_target_col": False,
        "wtc_batched": False,
        "has_obj_area_idx": False,
        "obj_area_idx_batched": False,
        "obj_area_idx_len": 1,
        "has_obj_area_mask": False,
        "obj_area_mask_batched": False,
        "obj_area_mask_stages": 1,
        "obj_area_mask_areas": 1,
    }
    if tables is None or tables.objective_zones is None or int(tables.objective_zones.shape[-2]) == 0:
        return meta, (d_zones, d_centers, d_walk, d_wtc, d_num_areas, d_oa_idx, d_obj_mask, d_has_sm)

    zones = tables.objective_zones.astype(jnp.float32)
    z_batched, n_st, z_cols = zones.ndim == 3, int(zones.shape[-2]), int(zones.shape[-1])
    zones_2d = zones.reshape(batch_size * n_st, z_cols) if z_batched else zones.reshape(n_st, z_cols)
    meta.update(has_obj_tables=True, zones_batched=z_batched, num_stages=n_st, zone_cols=z_cols)

    area_cap = int(tables.area_centers.shape[-2])
    walk_rows = int(tables.walk_next.shape[-2])
    walk_cols = int(tables.walk_next.shape[-1])
    if area_cap > 0 and walk_rows > 0 and walk_cols > 0:
        c, w = tables.area_centers.astype(jnp.float32), tables.walk_next.astype(jnp.int32)
        c_b, w_b = c.ndim == 3, w.ndim == 3
        d_centers = c.reshape(batch_size * area_cap, 3) if c_b else c.reshape(area_cap, 3)
        d_walk = w.reshape(batch_size * walk_rows, walk_cols) if w_b else w.reshape(walk_rows, walk_cols)
        d_num_areas = jnp.broadcast_to(tables.num_areas.astype(jnp.int32), (batch_size,))
        has_wtc = tables.walk_target_col is not None
        wtc_b = False
        if tables.walk_target_col is not None:
            wtc = tables.walk_target_col.astype(jnp.int32)
            wtc_b = wtc.ndim == 2
            d_wtc = wtc.reshape(batch_size * area_cap) if wtc_b else wtc.reshape(area_cap)
        meta.update(
            has_nav=True,
            area_cap=area_cap,
            walk_rows=walk_rows,
            walk_cols=walk_cols,
            centers_batched=c_b,
            walk_batched=w_b,
            has_walk_target_col=has_wtc,
            wtc_batched=wtc_b,
        )
        if tables.objective_area_idx is not None and int(tables.objective_area_idx.shape[-1]) > 0:
            oa = tables.objective_area_idx.astype(jnp.int32)
            oa_b, oa_len = oa.ndim == 2, int(oa.shape[-1])
            d_oa_idx = oa.reshape(batch_size * oa_len) if oa_b else oa.reshape(oa_len)
            meta.update(has_obj_area_idx=True, obj_area_idx_batched=oa_b, obj_area_idx_len=oa_len)

    if (
        (not l0_only)
        and tables.objective_area_mask is not None
        and int(tables.objective_area_mask.shape[-2]) > 0
        and int(tables.objective_area_mask.shape[-1]) > 0
    ):
        mt = tables.objective_area_mask.astype(jnp.bool_)
        m_b, m_st, m_ar = mt.ndim == 3, int(mt.shape[-2]), int(mt.shape[-1])
        has_sm = jnp.any(mt, axis=-1).astype(jnp.uint8)
        d_obj_mask = mt.astype(jnp.uint8).reshape(batch_size * m_st, m_ar) if m_b else mt.astype(jnp.uint8)
        d_has_sm = has_sm.reshape(batch_size * m_st) if m_b else has_sm.reshape(m_st)
        meta.update(
            has_obj_area_mask=True, obj_area_mask_batched=m_b, obj_area_mask_stages=m_st, obj_area_mask_areas=m_ar
        )

    return meta, (zones_2d, d_centers, d_walk, d_wtc, d_num_areas, d_oa_idx, d_obj_mask, d_has_sm)


def _prepare_optional_l1_buffers(
    state: SimState,
    *,
    batch_size: int,
    total_agents: int,
    l0_only: bool,
) -> tuple[bool, int, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Prepare optional pickups and world-ordnance buffers for L1/macro observations."""
    has_pickups = (not l0_only) and (state.pickups is not None)
    pickup_stock_2d = (
        state.pickups.grenade_stock.astype(jnp.int16).reshape(total_agents, NUM_ORD_KINDS)
        if (not l0_only and state.pickups is not None)
        else jnp.zeros((1, NUM_ORD_KINDS), dtype=jnp.int16)
    )
    num_ord = 0 if l0_only else int(state.world.ordnance_active.shape[1])
    if (not l0_only) and num_ord > 0:
        return (
            has_pickups,
            num_ord,
            pickup_stock_2d,
            state.world.ordnance_active.astype(jnp.uint8).reshape(batch_size * num_ord),
            state.world.ordnance_kind.astype(jnp.int8).reshape(batch_size * num_ord),
            state.world.ordnance_owner.astype(jnp.int16).reshape(batch_size * num_ord),
            state.world.ordnance_pos.astype(jnp.float32).reshape(batch_size * num_ord, 3),
        )
    return (
        has_pickups,
        num_ord,
        pickup_stock_2d,
        jnp.zeros((1,), dtype=jnp.uint8),
        jnp.zeros((1,), dtype=jnp.int8),
        jnp.zeros((1,), dtype=jnp.int16),
        jnp.zeros((1, 3), dtype=jnp.float32),
    )


def build_obs_agents_pallas(
    state: SimState,
    config: SimConfig,
    *,
    start_agent: int,
    stop_agent: int,
    obs_width: int,
    l0_only: bool,
    tables: SimStaticTables | None,
    fired: jax.Array | None,
    enemy_yaw_known: jax.Array | None,
    weapon_obs_table: jax.Array,
    enemy_prop_table_with_knife: jax.Array,
    first_rocket_idx: jax.Array | None,
    aim_noise: tuple[jax.Array, jax.Array, jax.Array] | None,
    weapon_dropout: jax.Array | None,
    interpret: bool = False,
) -> jax.Array:
    """Run the 2D-grid fused Pallas-Triton kernel for ``build_obs_agents`` and return ``float32[B, K, obs_width]``."""
    agents, perc = state.agents, state.perception
    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    num_slice = stop_agent - start_agent
    if batch_size == 0 or num_slice == 0:
        return jnp.zeros((batch_size, num_slice, obs_width), dtype=jnp.float32)

    total_agents, num_rays = batch_size * num_agents, int(config.caps.rays)
    et = (
        tables.explosive_tables
        if (tables is not None and isinstance(tables.explosive_tables, ExplosivesTables))
        else default_explosives_tables()
    )
    fuse_ticks = et.fuse_ticks.astype(jnp.int32)
    af_flat, sight_flat, of_flat = _pack_agent_and_obs_flags_slice(
        state,
        start_agent=start_agent,
        stop_agent=stop_agent,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
    )
    obj_meta, (zones_2d, centers_2d, walk_2d, wtc_1d, num_areas_1d, oa_idx_1d, obj_mask_2d, has_sm_1d) = (
        _prepare_obj_nav_buffers(tables, batch_size=batch_size, l0_only=l0_only)
    )
    has_aim_noise = aim_noise is not None
    yaw_n, pitch_n, sp_n = (
        (
            aim_noise[0].astype(jnp.float32).reshape(batch_size * num_slice),
            aim_noise[1].astype(jnp.float32).reshape(batch_size * num_slice),
            aim_noise[2].astype(jnp.float32).reshape(batch_size * num_slice),
        )
        if aim_noise is not None
        else (jnp.zeros((1,), dtype=jnp.float32),) * 3
    )
    has_dropout = weapon_dropout is not None
    dropout_k = int(weapon_dropout.shape[-1]) if weapon_dropout is not None else 0
    dropout_u8 = (
        weapon_dropout.astype(jnp.uint8).reshape(batch_size * num_slice, dropout_k)
        if weapon_dropout is not None
        else jnp.zeros((1, 1), dtype=jnp.uint8)
    )
    ray_2d = (
        perc.ray_ring.astype(jnp.float32).reshape(total_agents, num_rays * 3)
        if num_rays > 0
        else jnp.zeros((1, 1), dtype=jnp.float32)
    )
    has_pickups, num_ord, pickup_stock_2d, ord_act_1d, ord_kind_1d, ord_owner_1d, ord_pos_2d = (
        _prepare_optional_l1_buffers(state, batch_size=batch_size, total_agents=total_agents, l0_only=l0_only)
    )
    rocket_idx_1d = (
        jnp.asarray(first_rocket_idx, dtype=jnp.int32).reshape(1)
        if first_rocket_idx is not None
        else jnp.full((1,), -1, dtype=jnp.int32)
    )
    cfg = _ObsSingleCfg(
        batch_size=batch_size,
        num_agents=num_agents,
        start_agent=start_agent,
        num_slice=num_slice,
        num_rays=num_rays,
        obs_width=obs_width,
        l0_only=l0_only,
        enable_sound=bool(config.enable_sound_perception),
        has_aim_noise=has_aim_noise,
        has_weapon_dropout=has_dropout,
        dropout_k=dropout_k,
        num_firearms=int(weapon_obs_table.shape[0]),
        total_prop_rows=int(enemy_prop_table_with_knife.shape[0]) - 1,
        has_launchers=first_rocket_idx is not None,
        fuse_max_idx=max(int(fuse_ticks.shape[0]) - 1, 0),
        fuse_start_ticks=max(1, round(COOK_FUSE_START_SECONDS / float(config.dt))),
        dt=float(config.dt),
        has_pickups=has_pickups,
        num_ord=num_ord,
        **obj_meta,
    )

    num_blocks = (batch_size + OBS_SINGLE_BLOCK_B - 1) // OBS_SINGLE_BLOCK_B
    padded_b = num_blocks * OBS_SINGLE_BLOCK_B
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    kernel = _make_obs_single_kernel(cfg, load_fn=triton_mod.load, store_fn=triton_mod.store)
    out_spec = jax.ShapeDtypeStruct((padded_b * num_slice, obs_width), jnp.float32)

    out_padded = pl.pallas_call(
        kernel,
        out_shape=out_spec,
        grid=(num_blocks, num_slice),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret),
        name="obs_agents_pallas" if num_slice > 1 else "obs_single_pallas",
    )(
        agents.pos.astype(jnp.float32).reshape(total_agents, 3),
        agents.vel.astype(jnp.float32).reshape(total_agents, 3),
        agents.yaw.astype(jnp.float32).reshape(total_agents),
        agents.pitch.astype(jnp.float32).reshape(total_agents),
        agents.stance.astype(jnp.int8).reshape(total_agents),
        agents.health.astype(jnp.float32).reshape(total_agents),
        agents.stamina.astype(jnp.float32).reshape(total_agents),
        agents.motor.stamina_max.astype(jnp.float32).reshape(total_agents),
        agents.team.astype(jnp.int8).reshape(total_agents),
        agents.area_idx.astype(jnp.int32).reshape(total_agents),
        agents.waypoint_area_idx.astype(jnp.int32).reshape(total_agents),
        af_flat,
        sight_flat,
        of_flat,
        agents.motor.stance_timer.astype(jnp.float32).reshape(total_agents),
        agents.motor.lean.astype(jnp.float32).reshape(total_agents),
        agents.motor.crouch_frac.astype(jnp.float32).reshape(total_agents),
        agents.motor.crawl_time.astype(jnp.float32).reshape(total_agents),
        agents.motor.weapon_ready_timer.astype(jnp.float32).reshape(total_agents),
        agents.motor.sprint_time.astype(jnp.float32).reshape(total_agents),
        agents.weapon.sights_up.astype(jnp.float32).reshape(total_agents),
        agents.weapon.ammo_in_clip.astype(jnp.int16).reshape(total_agents),
        agents.weapon.ammo_reserve.astype(jnp.int16).reshape(total_agents),
        agents.weapon.slot.astype(jnp.int8).reshape(total_agents),
        agents.weapon.other_slot_weapon_id.astype(jnp.int32).reshape(total_agents),
        agents.weapon.other_slot_clip.astype(jnp.int16).reshape(total_agents),
        agents.weapon.reload_kind.astype(jnp.int8).reshape(total_agents),
        agents.weapon.reload_elapsed.astype(jnp.float32).reshape(total_agents),
        agents.weapon.draw_timer.astype(jnp.float32).reshape(total_agents),
        agents.weapon.fire_cooldown.astype(jnp.float32).reshape(total_agents),
        agents.weapon.melee_cooldown.astype(jnp.float32).reshape(total_agents),
        agents.weapon.weapon_id.astype(jnp.int32).reshape(total_agents),
        perc.blind_ticks.astype(jnp.int16).reshape(total_agents),
        perc.deaf_ticks.astype(jnp.int16).reshape(total_agents),
        perc.deaf_hearing_scale.astype(jnp.float32).reshape(total_agents),
        perc.suppression.astype(jnp.float32).reshape(total_agents),
        agents.frag_stock.astype(jnp.int16).reshape(total_agents),
        agents.throw_busy_timer.astype(jnp.float32).reshape(total_agents),
        agents.cooking_kind.astype(jnp.int8).reshape(total_agents),
        agents.cooking_hold_ticks.astype(jnp.int16).reshape(total_agents),
        agents.ordnance_stock.astype(jnp.int16).reshape(total_agents, NUM_ORD_KINDS),
        ray_2d,
        weapon_obs_table.astype(jnp.float32),
        enemy_prop_table_with_knife.astype(jnp.float32),
        rocket_idx_1d,
        fuse_ticks,
        state.objectives.stage.astype(jnp.int32).reshape(batch_size),
        zones_2d,
        centers_2d,
        walk_2d,
        wtc_1d,
        num_areas_1d,
        oa_idx_1d,
        yaw_n,
        pitch_n,
        sp_n,
        dropout_u8,
        pickup_stock_2d,
        agents.weapon.underbarrel_kind.astype(jnp.int8).reshape(total_agents),
        agents.weapon.underbarrel_ammo.astype(jnp.int16).reshape(total_agents),
        ord_act_1d,
        ord_kind_1d,
        ord_owner_1d,
        ord_pos_2d,
        state.objectives.capture_progress.astype(jnp.float32).reshape(batch_size),
        state.objectives.cache_health.astype(jnp.float32).reshape(batch_size),
        state.objectives.counterattack.astype(jnp.uint8).reshape(batch_size),
        state.objectives.counter_ticks.astype(jnp.int32).reshape(batch_size),
        obj_mask_2d,
        has_sm_1d,
        agents.motor.eye_height.astype(jnp.float32).reshape(total_agents),
    )
    return out_padded.reshape(padded_b, num_slice, obs_width)[:batch_size, :, :]


def build_obs_single_pallas(
    state: SimState,
    config: SimConfig,
    *,
    agent_idx: int,
    obs_width: int,
    l0_only: bool,
    tables: SimStaticTables | None,
    fired: jax.Array | None,
    enemy_yaw_known: jax.Array | None,
    weapon_obs_table: jax.Array,
    enemy_prop_table_with_knife: jax.Array,
    first_rocket_idx: jax.Array | None,
    aim_noise: tuple[jax.Array, jax.Array, jax.Array] | None,
    weapon_dropout: jax.Array | None,
    interpret: bool = False,
) -> jax.Array:
    """Run the fused Pallas-Triton kernel for ``build_obs_single`` and return ``float32[B, obs_width]``."""
    return build_obs_agents_pallas(
        state,
        config,
        start_agent=agent_idx,
        stop_agent=agent_idx + 1,
        obs_width=obs_width,
        l0_only=l0_only,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        weapon_obs_table=weapon_obs_table,
        enemy_prop_table_with_knife=enemy_prop_table_with_knife,
        first_rocket_idx=first_rocket_idx,
        aim_noise=None if aim_noise is None else (aim_noise[0][:, None], aim_noise[1][:, None], aim_noise[2][:, None]),
        weapon_dropout=None if weapon_dropout is None else weapon_dropout[:, None, :],
        interpret=interpret,
    )[:, 0, :]


__all__ = [
    "OBS_SINGLE_BLOCK_B",
    "build_obs_agents_pallas",
    "build_obs_single_pallas",
    "resolve_obs_single_use_pallas",
]
