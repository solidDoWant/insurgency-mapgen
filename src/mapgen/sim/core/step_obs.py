"""Flat per-agent observation assembly and masking helpers for the unified JAX core.

Depends on :mod:`mapgen.sim.core.step_waypoints` and :mod:`mapgen.sim.core.step_actions`
in a strictly acyclic DAG and performs no JAX array allocation at import time.
"""

from __future__ import annotations

import math
from typing import Final

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._cuda_obs import (
    build_obs_agents_cuda,
    build_obs_single_cuda,
    supports_cuda_obs,
)
from mapgen.sim.core._movement_constants import CRAWL_LOWER_SECONDS, MAX_VIEW_PITCH, wrap_yaw
from mapgen.sim.core._obs_single_pallas import (
    build_obs_agents_pallas,
    build_obs_single_pallas,
    resolve_obs_single_use_pallas,
)
from mapgen.sim.core.ballistics import (
    KNIFE_COOLDOWN_SECONDS,
    KNIFE_DAMAGE_FRONT,
    KNIFE_REACH_STAND,
    LAUNCHER_CLASS_ROCKET,
    PRONE_FLOOR_BLOCK_PITCH_DEG,
    BallisticsTables,
    LauncherTables,
    agent_eye_heights,
    default_ballistics_tables,
    stance_chest_heights,
)
from mapgen.sim.core.explosives import (
    C4_DETONATE_MAX_RANGE,
    DEFAULT_THROW_BUSY_SECONDS,
    NUM_ORD_KINDS,
    ORD_FRAG,
    ORD_NONE,
    ORD_ROCKET,
    ExplosivesTables,
    agent_ordnance_stock,
    cooking_remaining_fuse_ticks,
    default_explosives_tables,
    has_active_own_c4,
)
from mapgen.sim.core.objectives import DEFAULT_INITIAL_CACHE_HEALTH
from mapgen.sim.core.state import (
    DEFAULT_RAYS,
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_NONE,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
)
from mapgen.sim.core.step_actions import DEFAULT_GRENADE_CARRY_LIMITS
from mapgen.sim.core.step_waypoints import (
    OBJECTIVE_OBS_DIM,
    _build_objective_waypoint_obs,
    _build_objective_waypoint_obs_single,
    _build_objective_waypoint_obs_slice,
    _ego_dir_and_dist,
    _objective_zone_obs_flags,
)
from mapgen.sim.jaxsuppression import MAX_LEVEL
from mapgen.sim.map import MAX_RANGE

# Observation layout version; increment whenever observation channel order, width, or semantics change.
OBS_LAYOUT_VERSION: Final[int] = 8
LEGACY_V7_OBS_LAYOUT_VERSION: Final[int] = 7
LEGACY_V6_OBS_LAYOUT_VERSION: Final[int] = 6
LEGACY_OBS_LAYOUT_VERSION: Final[int] = 5
# Fixed count of non-ray local scalar features emitted per agent before the ray ring.
BASE_OBS_DIM: Final = 37
# Trailing macro/objective/team scalar block appended only for full (L1/L2) observations:
#   0: team_code
#   1: stage_bc
#   2: cap_bc
#   3: cache_bc
#   4: ctr_bc
#   5: round_time_rem_bc
#   6: ctr_time_rem_bc
#   7: in_capture_zone
#   8: objective_contested
#   9: is_cache_ba
MACRO_OBS_DIM: Final = 10
# Sparse binary flag scalar indices protected by a 1.0 std floor during obs normalization:
#   11: on_ladder, 31: blind, 32: deaf.
L0_CONSTANT_FLAG_OBS_INDICES: Final[tuple[int, ...]] = (11, 31, 32)
OBS_FLAG_MIN_STD: Final[float] = 1.0
OBS_RAY_CROUCH_MIN_STD: Final[float] = 0.25
# Flat observation indices for active weapon slot, visible enemy count, normalized frag stock, and throw busy.
OBS_WEAPON_SLOT_IDX: Final = 20
OBS_VIS_ENEMIES_COUNT_IDX: Final = 34
OBS_FRAG_STOCK_IDX: Final = 35
OBS_THROW_BUSY_IDX: Final = 36
# Appended ego-relative tactical and directional hearing feature block widths (placed after the ray ring
# so existing scalar indices and ray-ring start offset remain unchanged).
MAX_VISIBLE_ENEMY_SLOTS: Final[int] = 8
ENEMY_SET_K: Final[int] = MAX_VISIBLE_ENEMY_SLOTS
ENEMY_WEAPON_PROP_DIM: Final[int] = 4
ENEMY_SLOT_DIM: Final[int] = 10 + ENEMY_WEAPON_PROP_DIM
ENEMY_SET_DIM: Final[int] = ENEMY_SET_K * ENEMY_SLOT_DIM
LEGACY_V7_ENEMY_OBS_DIM: Final[int] = 7
ENEMY_OBS_DIM: Final[int] = ENEMY_SET_DIM
ENEMY_DIST_SCALE: Final[float] = 800.0
ENEMY_COUNT_TANH_SCALE: Final[float] = 4.0
ENEMY_WEAPON_RANGE_SCALE: Final[float] = 15000.0
HEARING_OBS_DIM: Final = 6
TACTICAL_OBS_DIM: Final = ENEMY_OBS_DIM + OBJECTIVE_OBS_DIM + HEARING_OBS_DIM
# Normalized scalar stat features for each agent's equipped weapon appended after the tactical block.
WEAPON_OBS_DIM: Final = 10
# Visible teammates & team status block appended after the weapon block:
# [own_team_alive_frac, vis_allies_count_norm] + 3 nearest visible teammates * 6 floats.
TEAMMATE_OBS_K: Final = 3
TEAMMATE_OBS_DIM: Final = 2 + TEAMMATE_OBS_K * 6
# Reserved 2-slot enemy light/laser spot block appended after teammates (before trailing macro block):
# 2 slots * 5 floats: [visible, rel_yaw, rel_pitch, dist_norm, is_laser] (zero-filled until ray-spot trace lands).
ENEMY_LIGHT_SPOT_K: Final = 2
ENEMY_LIGHT_SPOT_STRIDE: Final = 5
ENEMY_LIGHT_SPOT_DIM: Final = ENEMY_LIGHT_SPOT_K * ENEMY_LIGHT_SPOT_STRIDE
# Cooking state block at end of L0 obs: [cooking_active (0/1), cooking_fuse_remaining_frac in [0, 1]].
COOKING_OBS_DIM: Final = 2
# Per-kind non-frag ordnance stock block (L1/L2 only, right after L0 obs and before trailing macro block):
# normalized carried stock for ORD_SMOKE(2)..ORD_GL_40MM_SMOKE(8) in [0, 1].
ORDNANCE_STOCK_OBS_DIM: Final = NUM_ORD_KINDS - 2
# Own active C4 within detonation range (2500u) flag (L1/L2 only, right after ordnance stock before macro block).
L1_C4_ACTIVE_OBS_DIM: Final = 1
# Column names corresponding to the normalized weapon features appended by ``_build_weapon_obs``.
WEAPON_OBS_COLUMNS: Final[tuple[str, ...]] = (
    "base_damage",
    "fire_interval",
    "clip_size",
    "reload_time_tactical",
    "reload_time_dry",
    "spread_hip",
    "spread_ads",
    "recoil_pitch_per_shot",
    "falloff_start",
    "falloff_end",
)
# Directional footstep attenuation curve: half volume at 500u, zero at 1500u, speed-independent above threshold.
FOOTSTEP_HALF_DIST: Final = 500.0
FOOTSTEP_MAX_DIST: Final = 1500.0
FOOTSTEP_ATTEN_EXP: Final = math.log(0.5) / math.log(1.0 - FOOTSTEP_HALF_DIST / FOOTSTEP_MAX_DIST)
FOOTSTEP_MIN_SPEED: Final = 10.0
# Directional gunshot attenuation curve (linear falloff to zero at GUNSHOT_MAX_DIST; shorter when suppressed).
GUNSHOT_MAX_DIST: Final = 2800.0
GUNSHOT_SUPPRESSED_SCALE: Final = 0.35
# Human aim-center & horizon pitch observation noise constants (degrees; speed ref in world units/s).
AIM_OBS_NOISE_MOVE_SPEED_REF: Final[float] = 150.0
AIM_OBS_NOISE_HIP_BASE_DEG: Final[float] = 2.5
AIM_OBS_NOISE_HIP_MOVE_DEG: Final[float] = 1.5
AIM_OBS_NOISE_LASER_BASE_DEG: Final[float] = 0.5
AIM_OBS_NOISE_LASER_MOVE_DEG: Final[float] = 1.2
AIM_OBS_NOISE_ADS_BASE_DEG: Final[float] = 0.15
AIM_OBS_NOISE_ADS_MOVE_DEG: Final[float] = 0.4
AIM_OBS_NOISE_SELF_PITCH_DEG: Final[float] = 1.5
_AIM_OBS_NOISE_KEY_SALT: Final[int] = 94721
_ENEMY_WEAPON_DROPOUT_KEY_SALT: Final[int] = 173891


def enemy_set_obs_start(num_rays: int = DEFAULT_RAYS) -> int:
    """Return the starting channel index of the visible-enemy set block for ``num_rays``."""
    return BASE_OBS_DIM + num_rays * 3


def l0_obs_dim(caps: BucketCaps) -> int:
    """Return the compact Level-0 per-agent observation vector width (excluding L1 utility & macro blocks)."""
    return (
        BASE_OBS_DIM
        + caps.rays * 3
        + TACTICAL_OBS_DIM
        + WEAPON_OBS_DIM
        + TEAMMATE_OBS_DIM
        + ENEMY_LIGHT_SPOT_DIM
        + COOKING_OBS_DIM
    )


def obs_dim(caps: BucketCaps) -> int:
    """Return the full per-agent observation vector width for ``caps`` (L0 + L1 utility + trailing macro block)."""
    return l0_obs_dim(caps) + ORDNANCE_STOCK_OBS_DIM + L1_C4_ACTIVE_OBS_DIM + MACRO_OBS_DIM


def slice_l0_obs(obs: jax.Array, caps: BucketCaps) -> jax.Array:
    """Slice ``[..., l0_obs_dim(caps)]`` from a full observation array, physically excluding macro channels."""
    width = l0_obs_dim(caps)
    if int(obs.shape[-1]) < width:
        raise ValueError(f"Expected observation width >= {width} for L0 slice, got {int(obs.shape[-1])}")
    return obs[..., :width]


def default_core_obs_min_std(width: int, *, num_rays: int = DEFAULT_RAYS) -> tuple[float, ...]:
    """Return the per-channel observation std floor vector for a unified-core observation layout.

    Protects sparse binary flags (``on_ladder``, ``blind``, ``deaf``) and teammate channels with
    ``1.0`` and ray-crouch channels with ``0.25``, while leaving aiming, movement, and weapon
    channels at ``0.0`` for full precision.
    """
    if width < 0:
        raise ValueError(f"width must be >= 0, got {width}")
    if num_rays < 0:
        raise ValueError(f"num_rays must be >= 0, got {num_rays}")
    floor = [0.0] * width
    for idx in L0_CONSTANT_FLAG_OBS_INDICES:
        if idx < width:
            floor[idx] = OBS_FLAG_MIN_STD
    for ray_i in range(num_rays):
        crouch_idx = BASE_OBS_DIM + ray_i * 3 + 2
        if crouch_idx < width:
            floor[crouch_idx] = OBS_RAY_CROUCH_MIN_STD
    teammate_start = BASE_OBS_DIM + num_rays * 3 + TACTICAL_OBS_DIM + WEAPON_OBS_DIM
    for idx in range(
        teammate_start, min(teammate_start + TEAMMATE_OBS_DIM + ENEMY_LIGHT_SPOT_DIM + COOKING_OBS_DIM, width)
    ):
        floor[idx] = OBS_FLAG_MIN_STD
    return tuple(floor)


def _sample_aim_obs_noise_deg(
    state: SimState,
    config: SimConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample deterministic per-tick Gaussian aim-center & horizon pitch noise (degrees).

    Returns ``(yaw_noise_deg, pitch_noise_deg, self_pitch_noise_deg)`` each shaped
    ``float32[B, A]``, derived deterministically from ``(state.rng_key, state.tick)``
    with zero additional state fields.
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape

    vel_xy = agents.vel[..., :2].astype(jnp.float32)
    horiz_speed = jnp.sqrt(jnp.maximum(jnp.sum(vel_xy * vel_xy, axis=-1), jnp.float32(0.0)))
    move_frac = jnp.clip(
        horiz_speed / jnp.float32(AIM_OBS_NOISE_MOVE_SPEED_REF),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )

    if state.gear is not None:
        laser_active = state.gear.has_laser.astype(jnp.bool_) & state.gear.laser_on.astype(jnp.bool_)
    else:
        laser_active = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)

    hip_bare_std = jnp.float32(AIM_OBS_NOISE_HIP_BASE_DEG) + jnp.float32(AIM_OBS_NOISE_HIP_MOVE_DEG) * move_frac
    hip_laser_std = jnp.float32(AIM_OBS_NOISE_LASER_BASE_DEG) + jnp.float32(AIM_OBS_NOISE_LASER_MOVE_DEG) * move_frac
    hip_std = jnp.where(laser_active, hip_laser_std, hip_bare_std)
    ads_std = jnp.float32(AIM_OBS_NOISE_ADS_BASE_DEG) + jnp.float32(AIM_OBS_NOISE_ADS_MOVE_DEG) * move_frac
    sights_blend = jnp.clip(agents.weapon.sights_up.astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0))

    scale = jnp.float32(config.aim_obs_noise_scale)
    aim_std_deg = (hip_std + sights_blend * (ads_std - hip_std)) * scale
    self_pitch_std_deg = jnp.float32(AIM_OBS_NOISE_SELF_PITCH_DEG) * scale

    def _sample_lane(lane_key: jax.Array, lane_tick: jax.Array) -> jax.Array:
        k_obs = jax.random.fold_in(jax.random.fold_in(lane_key, jnp.int32(_AIM_OBS_NOISE_KEY_SALT)), lane_tick)
        return jax.random.normal(k_obs, (num_agents, 3), dtype=jnp.float32)

    z = jax.vmap(_sample_lane)(state.rng_key, state.tick.astype(jnp.int32))
    yaw_noise_deg = z[..., 0] * aim_std_deg
    pitch_noise_deg = z[..., 1] * aim_std_deg
    self_pitch_noise_deg = z[..., 2] * self_pitch_std_deg
    return yaw_noise_deg, pitch_noise_deg, self_pitch_noise_deg


def enemy_weapon_props_for_tables(wt: BallisticsTables) -> jax.Array:
    """Return ``float32[W, ENEMY_WEAPON_PROP_DIM]`` raw normalized theater firearm properties.

    Columns (all smoothly bounded in ``[0, 1)`` via ``tanh`` for modded-theater generalization):
      0: ``tanh((base_damage * pellets) / 100.0)`` (whole-shot damage for multi-pellet shotguns)
      1: ``tanh(falloff_end / 15000.0)``
      2: ``tanh((1.0 / max(fire_interval, 1e-3)) / 10.0)`` (normalized rounds/sec)
      3: ``tanh(clip_size / 30.0)``
    """
    pellets = (
        jnp.ones_like(wt.base_damage, dtype=jnp.float32)
        if wt.pellets is None
        else jnp.maximum(wt.pellets.astype(jnp.float32), jnp.float32(1.0))
    )
    dmg_norm = jnp.tanh((wt.base_damage.astype(jnp.float32) * pellets) / jnp.float32(100.0))
    range_norm = jnp.tanh(wt.falloff_end.astype(jnp.float32) / jnp.float32(ENEMY_WEAPON_RANGE_SCALE))
    rps = jnp.float32(1.0) / jnp.maximum(wt.fire_interval.astype(jnp.float32), jnp.float32(1e-3))
    rof_norm = jnp.tanh(rps / jnp.float32(10.0))
    clip_norm = jnp.tanh(wt.clip_size.astype(jnp.float32) / jnp.float32(30.0))
    return jnp.stack([dmg_norm, range_norm, rof_norm, clip_norm], axis=-1).astype(jnp.float32)


def enemy_launcher_props_for_tables(lt: LauncherTables) -> jax.Array:
    """Return ``float32[L, ENEMY_WEAPON_PROP_DIM]`` raw normalized theater launcher properties.

    Maps rocket and 40mm launcher theater stats onto the exact same 4-channel scale as firearms:
      0: ``tanh(blast_damage / 100.0)``
      1: ``tanh(eff_range / 15000.0)`` where ``eff_range = start_speed^2 / gravity`` for arcing
         40mm/rifle grenades and ``top_speed * 5.0`` (fallback ``blast_radius``) for rockets
      2: ``tanh(rps / 10.0)`` where ``rps = 0`` for single-use launchers else ``1 / reload_time``
      3: ``tanh(clip_rounds / 30.0)``
    """
    dmg_norm = jnp.tanh(lt.blast_damage.astype(jnp.float32) / jnp.float32(100.0))
    gravity = lt.gravity.astype(jnp.float32)
    start_spd = lt.start_speed.astype(jnp.float32)
    top_spd = lt.top_speed.astype(jnp.float32)
    ballistic_range = (start_spd * start_spd) / jnp.maximum(gravity, jnp.float32(1e-3))
    rocket_range = jnp.where(
        top_spd > jnp.float32(0.0),
        top_spd * jnp.float32(5.0),
        lt.blast_radius.astype(jnp.float32),
    )
    eff_range = jnp.where(gravity > jnp.float32(0.0), ballistic_range, rocket_range)
    range_norm = jnp.tanh(eff_range / jnp.float32(ENEMY_WEAPON_RANGE_SCALE))
    reload_t = lt.reload_time.astype(jnp.float32)
    rps = jnp.where(
        lt.single_use.astype(jnp.bool_) | (reload_t <= jnp.float32(0.0)),
        jnp.float32(0.0),
        jnp.float32(1.0) / jnp.maximum(reload_t, jnp.float32(1e-3)),
    )
    rof_norm = jnp.tanh(rps / jnp.float32(10.0))
    clip_norm = jnp.tanh(lt.clip_rounds.astype(jnp.float32) / jnp.float32(30.0))
    return jnp.stack([dmg_norm, range_norm, rof_norm, clip_norm], axis=-1).astype(jnp.float32)


def enemy_knife_props(wt: BallisticsTables | None = None) -> jax.Array:
    """Return ``float32[ENEMY_WEAPON_PROP_DIM]`` normalized theater melee properties for a held knife.

    Matches :func:`enemy_weapon_props_for_tables` scaling:
      0: ``tanh(melee_damage / 100.0)`` (60 -> ``tanh(0.6)``)
      1: ``tanh(stand_reach / 15000.0)`` (79 -> ``tanh(79/15000)``)
      2: ``tanh((1 / KNIFE_COOLDOWN_SECONDS) / 10.0)`` (``tanh((1/0.875)/10)``)
      3: ``0.0`` (no magazine clip)
    """
    dmg = (
        jnp.float32(KNIFE_DAMAGE_FRONT)
        if (wt is None or wt.melee_damage is None)
        else jnp.asarray(wt.melee_damage, dtype=jnp.float32)
    )
    stand_reach = (
        jnp.float32(KNIFE_REACH_STAND)
        if (wt is None or wt.melee_range is None)
        else (jnp.asarray(wt.melee_range, dtype=jnp.float32) + jnp.float32(4.0))
    )
    dmg_norm = jnp.tanh(dmg / jnp.float32(100.0))
    range_norm = jnp.tanh(stand_reach / jnp.float32(ENEMY_WEAPON_RANGE_SCALE))
    rps = jnp.float32(1.0) / jnp.float32(KNIFE_COOLDOWN_SECONDS)
    rof_norm = jnp.tanh(rps / jnp.float32(10.0))
    clip_norm = jnp.zeros_like(dmg_norm, dtype=jnp.float32)
    return jnp.stack(
        [
            dmg_norm,
            jnp.broadcast_to(range_norm, dmg_norm.shape),
            jnp.broadcast_to(rof_norm, dmg_norm.shape),
            clip_norm,
        ],
        axis=-1,
    ).astype(jnp.float32)


def agent_enemy_weapon_props(
    state: SimState,
    tables: SimStaticTables | None,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(weapon_known[B, A], weapon_props[B, A, 4])`` for each agent's active weapon.

    Weapon IDs ``0 .. W-1`` index ballistic firearms in ``BallisticsTables``; IDs ``W .. W+L-1``
    index rocket/40mm launchers in ``BallisticsTables.launcher_tables`` when present. Agents with
    ``weapon_id < 0`` and carried ``ORD_ROCKET`` stock fall back to the theater rocket row; all
    other unknown weapons emit ``weapon_known = False`` and all-zero properties.
    """
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    firearm_table = enemy_weapon_props_for_tables(wt)
    num_firearms = int(firearm_table.shape[0])
    lt = wt.launcher_tables if isinstance(wt.launcher_tables, LauncherTables) else None
    if lt is not None and int(lt.blast_damage.shape[0]) > 0:
        launcher_table = enemy_launcher_props_for_tables(lt)
        prop_table = jnp.concatenate([firearm_table, launcher_table], axis=0)
    else:
        prop_table = firearm_table
    total_rows = int(prop_table.shape[0])

    raw_wid = state.agents.weapon.weapon_id.astype(jnp.int32)
    resolved_wid = raw_wid
    if lt is not None and int(lt.blast_damage.shape[0]) > 0:
        is_rocket_row = lt.ordnance_class.astype(jnp.int32) == jnp.int32(LAUNCHER_CLASS_ROCKET)
        has_rocket_row = jnp.any(is_rocket_row)
        first_rocket_idx = jnp.int32(num_firearms) + jnp.argmax(is_rocket_row).astype(jnp.int32)
        rocket_stock = state.agents.ordnance_stock[..., ORD_ROCKET] > jnp.int16(0)
        use_rocket_fallback = (raw_wid < 0) & rocket_stock & has_rocket_row
        resolved_wid = jnp.where(use_rocket_fallback, first_rocket_idx, raw_wid)

    weapon_known = (resolved_wid >= 0) & (resolved_wid < total_rows)
    wid = jnp.clip(resolved_wid, 0, max(0, total_rows - 1))
    props = jnp.where(weapon_known[..., None], prop_table[wid], jnp.float32(0.0)).astype(jnp.float32)

    is_knife = state.agents.weapon.slot == jnp.int8(WEAPON_SLOT_KNIFE)
    knife_props = enemy_knife_props(wt)
    weapon_known = jnp.where(is_knife, jnp.bool_(True), weapon_known)
    props = jnp.where(is_knife[..., None], knife_props, props).astype(jnp.float32)
    return weapon_known, props


def _sample_enemy_weapon_dropout_mask(
    state: SimState,
    *,
    num_slots: int,
    prob: float,
) -> jax.Array:
    """Sample deterministic per-(B, A, K) boolean weapon-blanking mask from ``(rng_key, tick)``."""
    num_agents = int(state.agents.alive.shape[1])

    def _sample_lane(lane_key: jax.Array, lane_tick: jax.Array) -> jax.Array:
        k_drop = jax.random.fold_in(
            jax.random.fold_in(lane_key, jnp.int32(_ENEMY_WEAPON_DROPOUT_KEY_SALT)),
            lane_tick,
        )
        return jax.random.uniform(k_drop, (num_agents, num_slots), dtype=jnp.float32) < jnp.float32(prob)

    return jax.vmap(_sample_lane)(state.rng_key, state.tick.astype(jnp.int32))


def _enemy_facing_me_cos(
    agents_yaw: jax.Array,
    top_idx: jax.Array,
    rel_diff: jax.Array,
    dist_xy: jax.Array,
    *,
    enemy_yaw_known: jax.Array | None = None,
) -> jax.Array:
    """Return ``dot(enemy_fwd_xy, unit_dir_from_enemy_to_me)`` in ``[-1, 1]`` for selected enemy slots."""
    batch_size, num_agents = agents_yaw.shape
    enemy_yaw_bc = jnp.broadcast_to(agents_yaw[:, None, :].astype(jnp.float32), (batch_size, num_agents, num_agents))
    enemy_yaw_rad = jnp.deg2rad(jnp.take_along_axis(enemy_yaw_bc, top_idx, axis=2))
    has_xy = dist_xy > jnp.float32(1e-4)
    safe_xy = jnp.maximum(dist_xy, jnp.float32(1e-4))
    dir_e2m_x = jnp.where(has_xy, -rel_diff[..., 0] / safe_xy, jnp.float32(0.0))
    dir_e2m_y = jnp.where(has_xy, -rel_diff[..., 1] / safe_xy, jnp.float32(0.0))
    facing = jnp.clip(
        jnp.cos(enemy_yaw_rad) * dir_e2m_x + jnp.sin(enemy_yaw_rad) * dir_e2m_y,
        jnp.float32(-1.0),
        jnp.float32(1.0),
    )
    if enemy_yaw_known is None:
        return facing
    yaw_known_bc = jnp.broadcast_to(enemy_yaw_known[:, None, :].astype(jnp.bool_), (batch_size, num_agents, num_agents))
    return jnp.where(jnp.take_along_axis(yaw_known_bc, top_idx, axis=2), facing, jnp.float32(0.0))


def build_visible_enemy_set_obs(
    state: SimState,
    *,
    enemy_pair: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
    tables: SimStaticTables | None = None,
    yaw_noise_deg: jax.Array | None = None,
    pitch_noise_deg: jax.Array | None = None,
    max_slots: int = ENEMY_SET_K,
    enemy_yaw_known: jax.Array | None = None,
    weapon_unknown_prob: float = 0.0,
) -> jax.Array:
    """Build ``float32[B, A, max_slots, ENEMY_SLOT_DIM]`` features for visible living enemies.

    Strictly gated by ``perception.sight_matrix`` so occluded, heard, or remembered enemies and
    unused slots emit all zeros (``present == 0.0``).

    Slot layout (14 floats, all bounded in ``[-1, 1]``):
      0: ``present`` (0.0 or 1.0)
      1: ``dir_fwd``
      2: ``dir_right``
      3: ``dir_up``
      4: ``dist_norm`` (``tanh(dist / 800.0)``)
      5: ``yaw_err_norm`` (``wrap_yaw(target_yaw - self_yaw + noise) / 180.0``)
      6: ``pitch_err_norm`` (``clip((target_pitch - self_pitch + noise) / 90.0, -1, 1)``)
      7: ``stance_norm`` (``stance / 2.0``)
      8: ``facing_me_cos`` (``dot(enemy_fwd_xy, unit_dir_from_enemy_to_me)``)
      9: ``weapon_known`` (1.0 when weapon stats are populated, 0.0 when unknown/blanked or absent)
      10: ``weapon_damage_norm`` (``tanh((base_damage * pellets) / 100.0)`` or ``tanh(blast_damage / 100.0)``)
      11: ``weapon_range_norm`` (``tanh(falloff_end / 15000.0)`` or ``tanh(eff_range / 15000.0)``)
      12: ``weapon_rof_norm`` (``tanh((1 / fire_interval) / 10.0)``)
      13: ``weapon_clip_norm`` (``tanh(clip_size / 30.0)``)
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    vis_enemy = state.perception.sight_matrix & enemy_pair
    diff_aa = agents.pos[:, None, :, :].astype(jnp.float32) - agents.pos[:, :, None, :].astype(jnp.float32)
    dist_sq_aa = jnp.sum(diff_aa * diff_aa, axis=-1)
    masked_d2 = jnp.where(vis_enemy, dist_sq_aa, jnp.float32(jnp.inf))
    order = jnp.argsort(masked_d2, axis=-1).astype(jnp.int32)

    k_take = min(max_slots, num_agents)
    top_idx = order[..., :k_take]
    present = jnp.take_along_axis(vis_enemy, top_idx, axis=-1)

    pos_bc = jnp.broadcast_to(agents.pos[:, None, :, :].astype(jnp.float32), (batch_size, num_agents, num_agents, 3))
    target_pos = jnp.take_along_axis(pos_bc, top_idx[..., None], axis=2)
    stance_i_bc = jnp.broadcast_to(agents.stance[:, None, :], (batch_size, num_agents, num_agents))
    target_stance_i = jnp.take_along_axis(stance_i_bc, top_idx, axis=2)
    target_stance = target_stance_i.astype(jnp.float32)
    self_eye_z = agents.pos[:, :, 2].astype(jnp.float32) + agent_eye_heights(agents)
    target_chest_z = target_pos[..., 2] + stance_chest_heights(target_stance_i)
    rel_xy = target_pos[..., :2] - agents.pos[:, :, None, :2].astype(jnp.float32)
    rel_z = target_chest_z - self_eye_z[:, :, None]
    rel_diff = jnp.concatenate([rel_xy, rel_z[..., None]], axis=-1)
    dir_fwd, dir_right, dir_up, dist, dist_xy = _ego_dir_and_dist(
        rel_diff,
        fwd_xy[:, :, None, :],
        right_xy[:, :, None, :],
    )

    dist_norm = jnp.tanh(dist / jnp.float32(ENEMY_DIST_SCALE))
    target_yaw_deg = jnp.rad2deg(jnp.arctan2(rel_diff[..., 1], rel_diff[..., 0]))
    raw_yaw_err = target_yaw_deg - agents.yaw[:, :, None].astype(jnp.float32)
    if yaw_noise_deg is not None:
        raw_yaw_err = raw_yaw_err + yaw_noise_deg[:, :, None].astype(jnp.float32)
    yaw_err_norm = wrap_yaw(raw_yaw_err) / jnp.float32(180.0)

    target_pitch_deg = jnp.rad2deg(jnp.arctan2(rel_diff[..., 2], jnp.maximum(dist_xy, jnp.float32(1e-4))))
    raw_pitch_err = target_pitch_deg - agents.pitch[:, :, None].astype(jnp.float32)
    if pitch_noise_deg is not None:
        raw_pitch_err = raw_pitch_err + pitch_noise_deg[:, :, None].astype(jnp.float32)
    pitch_err_norm = jnp.clip(
        raw_pitch_err / jnp.float32(90.0),
        jnp.float32(-1.0),
        jnp.float32(1.0),
    )

    stance_norm = target_stance / jnp.float32(2.0)

    facing_me_cos = _enemy_facing_me_cos(
        agents.yaw,
        top_idx,
        rel_diff,
        dist_xy,
        enemy_yaw_known=enemy_yaw_known,
    )

    weapon_known_ba, weapon_props_ba = agent_enemy_weapon_props(state, tables)
    known_bc = jnp.broadcast_to(weapon_known_ba[:, None, :], (batch_size, num_agents, num_agents))
    weapon_known = jnp.take_along_axis(known_bc, top_idx, axis=2) & present
    props_bc = jnp.broadcast_to(
        weapon_props_ba[:, None, :, :], (batch_size, num_agents, num_agents, ENEMY_WEAPON_PROP_DIM)
    )
    weapon_props = jnp.take_along_axis(props_bc, top_idx[..., None], axis=2)
    if weapon_unknown_prob > 0.0:
        blanked = _sample_enemy_weapon_dropout_mask(state, num_slots=k_take, prob=weapon_unknown_prob)
        weapon_known = weapon_known & (~blanked)
    weapon_props = jnp.where(weapon_known[..., None], weapon_props, jnp.float32(0.0))

    geom_feats = jnp.stack(
        [
            present.astype(jnp.float32),
            dir_fwd,
            dir_right,
            dir_up,
            dist_norm,
            yaw_err_norm,
            pitch_err_norm,
            stance_norm,
            facing_me_cos,
            weapon_known.astype(jnp.float32),
        ],
        axis=-1,
    ).astype(jnp.float32)
    slot_feats = jnp.concatenate([geom_feats, weapon_props], axis=-1).astype(jnp.float32)
    slot_feats = jnp.where(present[..., None], slot_feats, jnp.float32(0.0))
    if k_take < max_slots:
        slot_feats = jnp.pad(slot_feats, [(0, 0), (0, 0), (0, max_slots - k_take), (0, 0)])
    return slot_feats


def _build_visible_enemy_obs(
    state: SimState,
    *,
    enemy_pair: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
    tables: SimStaticTables | None = None,
    yaw_noise_deg: jax.Array | None = None,
    pitch_noise_deg: jax.Array | None = None,
    enemy_yaw_known: jax.Array | None = None,
    weapon_unknown_prob: float = 0.0,
) -> jax.Array:
    """Build flattened ``float32[B, A, ENEMY_SET_DIM]`` padded enemy-set block."""
    batch_size, num_agents = state.agents.alive.shape
    slots = build_visible_enemy_set_obs(
        state,
        enemy_pair=enemy_pair,
        fwd_xy=fwd_xy,
        right_xy=right_xy,
        tables=tables,
        yaw_noise_deg=yaw_noise_deg,
        pitch_noise_deg=pitch_noise_deg,
        max_slots=ENEMY_SET_K,
        enemy_yaw_known=enemy_yaw_known,
        weapon_unknown_prob=weapon_unknown_prob,
    )
    return slots.reshape((batch_size, num_agents, ENEMY_SET_DIM))


def v8_count_tanh_to_legacy_norm(x: jax.Array) -> jax.Array:
    """Convert v8 ``tanh(n / 4.0)`` visible count back to legacy ``clip(n / 16.0, 0.0, 1.0)``."""
    safe = jnp.clip(x.astype(jnp.float32), jnp.float32(-1.0 + 1e-6), jnp.float32(1.0 - 1e-6))
    count = jnp.float32(ENEMY_COUNT_TANH_SCALE) * jnp.arctanh(safe)
    return jnp.clip(count / jnp.float32(16.0), jnp.float32(0.0), jnp.float32(1.0))


def v8_enemy_set_to_v7_nearest(enemy_set_flat: jax.Array) -> jax.Array:
    """Project a v8 flattened ``[..., ENEMY_SET_DIM]`` block to legacy v7 7-float nearest-enemy obs."""
    lead = enemy_set_flat.shape[:-1]
    slots = enemy_set_flat.reshape((*lead, ENEMY_SET_K, ENEMY_SLOT_DIM)).astype(jnp.float32)
    present = slots[..., 0] > jnp.float32(0.5)
    has_any = jnp.any(present, axis=-1, keepdims=True)
    dist_key = jnp.where(present, slots[..., 4], jnp.float32(jnp.inf))
    nearest_i = jnp.argmin(dist_key, axis=-1)[..., None, None]
    nearest = jnp.take_along_axis(slots, nearest_i, axis=-2).squeeze(-2)
    dist_tanh = jnp.clip(nearest[..., 4], jnp.float32(0.0), jnp.float32(1.0 - 1e-6))
    dist_u = jnp.float32(ENEMY_DIST_SCALE) * jnp.arctanh(dist_tanh)
    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))
    v7_dist_norm = jnp.clip(dist_u / range_denom, jnp.float32(0.0), jnp.float32(1.0))
    v7 = jnp.stack(
        [
            nearest[..., 1],
            nearest[..., 2],
            nearest[..., 3],
            v7_dist_norm,
            nearest[..., 5],
            nearest[..., 6],
            nearest[..., 7],
        ],
        axis=-1,
    ).astype(jnp.float32)
    return jnp.where(has_any, v7, jnp.float32(0.0))


def v8_obs_to_v7_obs(obs: jax.Array, *, num_rays: int) -> jax.Array:
    """Convert a v8 observation vector to v7 layout (nearest-enemy 7 floats + ``clip(n/16, 0, 1)`` counts)."""
    e_start = BASE_OBS_DIM + num_rays * 3
    e_end = e_start + ENEMY_SET_DIM
    v7_enemy = v8_enemy_set_to_v7_nearest(obs[..., e_start:e_end])
    v7 = jnp.concatenate([obs[..., :e_start], v7_enemy, obs[..., e_end:]], axis=-1)
    # Legacy v7/v6/v5 encoded slot as binary (slot > 0) -> 0/1; v8 encodes slot/2.0 -> 0.0/0.5/1.0.
    v7 = v7.at[..., OBS_WEAPON_SLOT_IDX].set((v7[..., OBS_WEAPON_SLOT_IDX] > jnp.float32(0.25)).astype(jnp.float32))
    v7 = v7.at[..., OBS_VIS_ENEMIES_COUNT_IDX].set(v8_count_tanh_to_legacy_norm(v7[..., OBS_VIS_ENEMIES_COUNT_IDX]))
    v7_vis_allies_idx = e_start + LEGACY_V7_ENEMY_OBS_DIM + OBJECTIVE_OBS_DIM + HEARING_OBS_DIM + WEAPON_OBS_DIM + 1
    if v7_vis_allies_idx < int(v7.shape[-1]):
        v7 = v7.at[..., v7_vis_allies_idx].set(v8_count_tanh_to_legacy_norm(v7[..., v7_vis_allies_idx]))
    return v7


def _build_hearing_obs(
    state: SimState,
    config: SimConfig,
    *,
    fired: jax.Array | None,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, A, HEARING_OBS_DIM]`` for the loudest enemy gunshot and footstep.

    Layout: ``[shot_fwd, shot_right, shot_intensity, step_fwd, step_right, step_intensity]``.
    Returns all zeros when ``config.enable_sound_perception`` is ``False``, when the listener
    is flash-deafened, or when no enemy sound source is audible.
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    zeros = jnp.zeros((batch_size, num_agents, HEARING_OBS_DIM), dtype=jnp.float32)
    if not config.enable_sound_perception:
        return zeros

    is_enemy_active = (
        (agents.team[:, :, None] != agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
        & agents.active_mask[:, None, :]
    )
    hearing_scale = jnp.where(
        state.perception.deaf_ticks > jnp.int16(0),
        jnp.clip(state.perception.deaf_hearing_scale.astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(1.0),
    )
    listener_ok = agents.active_mask & agents.alive & (hearing_scale > jnp.float32(0.0))

    diff_aa = agents.pos[:, None, :, :].astype(jnp.float32) - agents.pos[:, :, None, :].astype(jnp.float32)
    dx = diff_aa[..., 0]
    dy = diff_aa[..., 1]
    dz = diff_aa[..., 2]
    dist_aa = jnp.sqrt(jnp.maximum(dx * dx + dy * dy + dz * dz, jnp.float32(0.0)))
    dist_xy_aa = jnp.sqrt(jnp.maximum(dx * dx + dy * dy, jnp.float32(0.0)))
    safe_xy = jnp.maximum(dist_xy_aa, jnp.float32(1e-4))
    has_xy = dist_xy_aa > jnp.float32(1e-4)
    ux_aa = jnp.where(has_xy, dx / safe_xy, jnp.float32(0.0))
    uy_aa = jnp.where(has_xy, dy / safe_xy, jnp.float32(0.0))
    dir_fwd_aa = ux_aa * fwd_xy[:, :, None, 0] + uy_aa * fwd_xy[:, :, None, 1]
    dir_right_aa = ux_aa * right_xy[:, :, None, 0] + uy_aa * right_xy[:, :, None, 1]

    # Gunshots: agents that discharged this tick or remain within their post-shot cooldown window.
    recent_fire = (agents.weapon.fire_cooldown.astype(jnp.float32) > jnp.float32(0.0)) & (
        agents.weapon.slot != jnp.int8(WEAPON_SLOT_KNIFE)
    )
    if fired is not None:
        fired_mask = jnp.asarray(fired, dtype=jnp.bool_)
        src_shooting = fired_mask | (agents.alive & recent_fire)
    else:
        src_shooting = agents.alive & recent_fire
    shot_max_per_src = jnp.where(
        agents.weapon.suppressed_weapon,
        jnp.float32(GUNSHOT_MAX_DIST * GUNSHOT_SUPPRESSED_SCALE),
        jnp.float32(GUNSHOT_MAX_DIST),
    )
    shot_raw = jnp.clip(
        jnp.float32(1.0)
        - dist_aa / jnp.maximum(shot_max_per_src[:, None, :] * hearing_scale[:, :, None], jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    shot_valid = is_enemy_active & src_shooting[:, None, :] & listener_ok[:, :, None]
    shot_intensity_aa = jnp.where(shot_valid, shot_raw, jnp.float32(0.0))
    loudest_shot = jnp.argmax(shot_intensity_aa, axis=-1).astype(jnp.int32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    a_idx = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    shot_int = shot_intensity_aa[b_idx, a_idx, loudest_shot]
    has_shot = shot_int > jnp.float32(0.0)
    shot_fwd = jnp.where(has_shot, dir_fwd_aa[b_idx, a_idx, loudest_shot], jnp.float32(0.0))
    shot_right = jnp.where(has_shot, dir_right_aa[b_idx, a_idx, loudest_shot], jnp.float32(0.0))

    # Footsteps: living grounded moving enemies, half volume at 500u and zero at 1500u.
    vel_xy = agents.vel[..., :2].astype(jnp.float32)
    horiz_speed = jnp.sqrt(jnp.maximum(jnp.sum(vel_xy * vel_xy, axis=-1), jnp.float32(0.0)))
    src_stepping = agents.alive & agents.on_ground & (horiz_speed > jnp.float32(FOOTSTEP_MIN_SPEED))
    eff_step_max = jnp.float32(FOOTSTEP_MAX_DIST) * hearing_scale[:, :, None]
    step_lin = jnp.clip(
        jnp.float32(1.0) - dist_aa / jnp.maximum(eff_step_max, jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    step_raw = jnp.where(
        dist_aa < eff_step_max,
        jnp.power(jnp.maximum(step_lin, jnp.float32(1e-6)), jnp.float32(FOOTSTEP_ATTEN_EXP)),
        jnp.float32(0.0),
    )
    step_valid = is_enemy_active & src_stepping[:, None, :] & listener_ok[:, :, None]
    step_intensity_aa = jnp.where(step_valid, step_raw, jnp.float32(0.0))
    loudest_step = jnp.argmax(step_intensity_aa, axis=-1).astype(jnp.int32)
    step_int = step_intensity_aa[b_idx, a_idx, loudest_step]
    has_step = step_int > jnp.float32(0.0)
    step_fwd = jnp.where(has_step, dir_fwd_aa[b_idx, a_idx, loudest_step], jnp.float32(0.0))
    step_right = jnp.where(has_step, dir_right_aa[b_idx, a_idx, loudest_step], jnp.float32(0.0))

    return jnp.stack(
        [shot_fwd, shot_right, shot_int, step_fwd, step_right, step_int],
        axis=-1,
    ).astype(jnp.float32)


def _build_weapon_obs(
    state: SimState,
    tables: SimStaticTables | None,
) -> jax.Array:
    """Build ``float32[B, A, WEAPON_OBS_DIM]`` normalized stat features for each agent's equipped weapon.

    Layout: ``[base_damage/100, fire_interval, clip_size/100, reload_tactical/5, reload_dry/5,
    spread_hip*10, spread_ads*100, recoil_pitch/5, falloff_start/2500, falloff_end/5000]``.
    Agents with ``weapon_id < 0`` emit zeros.
    """
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    num_weapons = int(wt.clip_size.shape[0])
    raw_wid = state.agents.weapon.weapon_id.astype(jnp.int32)
    has_weapon = (raw_wid >= 0) & (raw_wid < num_weapons)
    wid = jnp.clip(raw_wid, 0, max(0, num_weapons - 1))
    feats = jnp.stack(
        [
            wt.base_damage[wid].astype(jnp.float32) / jnp.float32(100.0),
            wt.fire_interval[wid].astype(jnp.float32),
            wt.clip_size[wid].astype(jnp.float32) / jnp.float32(100.0),
            wt.reload_time_tactical[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.reload_time_dry[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.spread_hip[wid].astype(jnp.float32) * jnp.float32(10.0),
            wt.spread_ads[wid].astype(jnp.float32) * jnp.float32(100.0),
            wt.recoil_pitch_per_shot[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.falloff_start[wid].astype(jnp.float32) / jnp.float32(2500.0),
            wt.falloff_end[wid].astype(jnp.float32) / jnp.float32(5000.0),
        ],
        axis=-1,
    ).astype(jnp.float32)
    return jnp.where(has_weapon[..., None], feats, jnp.float32(0.0))


def _build_teammate_obs(
    state: SimState,
    *,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, A, TEAMMATE_OBS_DIM]`` team status and nearest-3 visible teammates.

    Layout: ``[own_team_alive_frac, vis_allies_count_norm]`` followed by ``TEAMMATE_OBS_K``
    slots sorted nearest-first by 3D distance, each with
    ``[present, dir_fwd, dir_right, dir_up, dist_norm, stance_norm]`` (zeros when unfilled).
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape

    same_team = (
        (agents.team[:, :, None] == agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & agents.active_mask[:, None, :]
    )
    own_team_total = jnp.sum(same_team.astype(jnp.float32), axis=-1)
    own_team_alive = jnp.sum((same_team & agents.alive[:, None, :]).astype(jnp.float32), axis=-1)
    own_team_alive_frac = jnp.clip(
        own_team_alive / jnp.maximum(own_team_total, jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )

    not_self = ~jnp.eye(num_agents, dtype=jnp.bool_)[None, :, :]
    ally_pair = same_team & not_self & agents.alive[:, None, :]
    vis_ally = state.perception.sight_matrix & ally_pair
    vis_allies = jnp.sum(vis_ally.astype(jnp.float32), axis=-1)
    vis_allies_count_norm = jnp.tanh(vis_allies / jnp.float32(ENEMY_COUNT_TANH_SCALE))

    diff_aa = agents.pos[:, None, :, :].astype(jnp.float32) - agents.pos[:, :, None, :].astype(jnp.float32)
    dist_sq_aa = jnp.sum(diff_aa * diff_aa, axis=-1)
    masked_d2 = jnp.where(vis_ally, dist_sq_aa, jnp.float32(jnp.inf))
    order = jnp.argsort(masked_d2, axis=-1).astype(jnp.int32)

    k_take = min(TEAMMATE_OBS_K, num_agents)
    top_idx = order[..., :k_take]
    present = jnp.take_along_axis(vis_ally, top_idx, axis=-1)

    pos_bc = jnp.broadcast_to(agents.pos[:, None, :, :].astype(jnp.float32), (batch_size, num_agents, num_agents, 3))
    target_pos = jnp.take_along_axis(pos_bc, top_idx[..., None], axis=2)
    rel_diff = target_pos - agents.pos[:, :, None, :].astype(jnp.float32)
    dir_fwd, dir_right, dir_up, dist, _ = _ego_dir_and_dist(rel_diff, fwd_xy[:, :, None, :], right_xy[:, :, None, :])
    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))
    dist_norm = jnp.clip(dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))

    stance_bc = jnp.broadcast_to(agents.stance[:, None, :].astype(jnp.float32), (batch_size, num_agents, num_agents))
    target_stance = jnp.take_along_axis(stance_bc, top_idx, axis=2)
    stance_norm = target_stance / jnp.float32(2.0)

    slot_feats = jnp.stack(
        [present.astype(jnp.float32), dir_fwd, dir_right, dir_up, dist_norm, stance_norm],
        axis=-1,
    ).astype(jnp.float32)
    slot_feats = jnp.where(present[..., None], slot_feats, jnp.float32(0.0))
    if k_take < TEAMMATE_OBS_K:
        slot_feats = jnp.pad(slot_feats, [(0, 0), (0, 0), (0, TEAMMATE_OBS_K - k_take), (0, 0)])
    slot_flat = slot_feats.reshape((batch_size, num_agents, TEAMMATE_OBS_K * 6))
    return jnp.concatenate(
        [own_team_alive_frac[..., None], vis_allies_count_norm[..., None], slot_flat],
        axis=-1,
    ).astype(jnp.float32)


def _weapon_posture_obs_features(
    state: SimState,
    tables: SimStaticTables | None,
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
]:
    """Return weapon slot, reload, readiness, posture-lowering, and siderail scalar features."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape

    has_other_slot = agents.weapon.other_slot_weapon_id >= jnp.int32(0)
    other_slot_ammo_norm = jnp.where(
        has_other_slot,
        agents.weapon.other_slot_clip.astype(jnp.float32) / jnp.float32(30.0),
        jnp.float32(0.0),
    )
    is_reloading = agents.weapon.reload_kind > jnp.int8(0)
    reload_elapsed_norm = jnp.where(
        is_reloading,
        jnp.clip(
            agents.weapon.reload_elapsed.astype(jnp.float32) / jnp.float32(10.0),
            jnp.float32(0.0),
            jnp.float32(1.0),
        ),
        jnp.float32(0.0),
    )
    active_cd = jnp.where(
        agents.weapon.slot == jnp.int8(WEAPON_SLOT_KNIFE),
        agents.weapon.melee_cooldown.astype(jnp.float32),
        agents.weapon.fire_cooldown.astype(jnp.float32),
    )
    weapon_ready_norm = jnp.where(
        is_reloading,
        jnp.float32(0.0),
        jnp.clip(
            jnp.maximum(agents.weapon.draw_timer.astype(jnp.float32), active_cd) / jnp.float32(3.0),
            jnp.float32(0.0),
            jnp.float32(1.0),
        ),
    )

    is_crawling = (agents.stance == STANCE_PRONE) & (
        (agents.motor.crawl_time >= jnp.float32(CRAWL_LOWER_SECONDS))
        | (agents.motor.weapon_ready_timer > jnp.float32(0.0))
    )
    prone_floor_blocked = (agents.stance == STANCE_PRONE) & (
        agents.pitch.astype(jnp.float32) < jnp.float32(PRONE_FLOOR_BLOCK_PITCH_DEG)
    )
    gun_lowered = (
        (agents.motor.weapon_ready_timer > jnp.float32(0.0))
        | (agents.weapon.draw_timer > jnp.float32(0.0))
        | agents.motor.wall_blocked
        | agents.on_ladder
        | (agents.motor.sprint_time > jnp.float32(0.0))
        | (~agents.on_ground)
        | is_crawling
        | prone_floor_blocked
    )
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    num_weapons = int(wt.clip_size.shape[0])
    wid = jnp.clip(agents.weapon.weapon_id.astype(jnp.int32), 0, max(0, num_weapons - 1))
    allow_crawl = (
        jnp.zeros_like(wid, dtype=jnp.bool_)
        if wt.can_reload_crawl is None
        else wt.can_reload_crawl[wid].astype(jnp.bool_)
    )
    crawl_blocks_reload = is_crawling & (~allow_crawl)

    if state.gear is not None:
        has_light = state.gear.has_light.astype(jnp.float32)
        has_laser = state.gear.has_laser.astype(jnp.float32)
        siderail_on = (state.gear.light_on | state.gear.laser_on).astype(jnp.float32)
    else:
        has_light = jnp.zeros((batch_size, num_agents), dtype=jnp.float32)
        has_laser = jnp.zeros((batch_size, num_agents), dtype=jnp.float32)
        siderail_on = jnp.zeros((batch_size, num_agents), dtype=jnp.float32)

    return (
        has_other_slot,
        other_slot_ammo_norm,
        is_reloading,
        reload_elapsed_norm,
        weapon_ready_norm,
        gun_lowered,
        crawl_blocks_reload,
        has_light,
        has_laser,
        siderail_on,
    )


def _build_macro_obs(
    state: SimState,
    config: SimConfig,
    tables: SimStaticTables | None,
) -> jax.Array:
    """Build ``float32[B, A, MACRO_OBS_DIM]`` trailing team/objective/round channels for L1/L2."""
    agents = state.agents
    obj = state.objectives
    batch_size, num_agents = agents.alive.shape
    team_code = jnp.where(
        agents.team == TEAM_SECURITY,
        jnp.float32(1.0),
        jnp.where(agents.team == TEAM_INSURGENT, jnp.float32(-1.0), jnp.float32(0.0)),
    )
    in_capture_zone, objective_contested, is_cache_ba = _objective_zone_obs_flags(state, tables)
    stage_bc = jnp.broadcast_to(obj.stage.astype(jnp.float32)[:, None], (batch_size, num_agents))
    cap_bc = jnp.broadcast_to(obj.capture_progress[:, None], (batch_size, num_agents))
    cache_bc = jnp.where(
        is_cache_ba,
        jnp.broadcast_to(
            (obj.cache_health / jnp.float32(DEFAULT_INITIAL_CACHE_HEALTH))[:, None],
            (batch_size, num_agents),
        ),
        jnp.float32(0.0),
    )
    ctr_bc = jnp.broadcast_to(obj.counterattack.astype(jnp.float32)[:, None], (batch_size, num_agents))
    clock_sec = obj.counter_ticks.astype(jnp.float32) * jnp.float32(config.dt)
    round_time_rem = jnp.where(
        ~obj.counterattack,
        jnp.clip(clock_sec / jnp.float32(900.0), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    ctr_time_rem = jnp.where(
        obj.counterattack,
        jnp.clip(clock_sec / jnp.float32(120.0), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    round_time_rem_bc = jnp.broadcast_to(round_time_rem[:, None], (batch_size, num_agents))
    ctr_time_rem_bc = jnp.broadcast_to(ctr_time_rem[:, None], (batch_size, num_agents))
    return jnp.stack(
        [
            team_code,
            stage_bc,
            cap_bc,
            cache_bc,
            ctr_bc,
            round_time_rem_bc,
            ctr_time_rem_bc,
            in_capture_zone.astype(jnp.float32),
            objective_contested.astype(jnp.float32),
            is_cache_ba.astype(jnp.float32),
        ],
        axis=-1,
    ).astype(jnp.float32)


def _build_cooking_and_ordnance_obs(
    state: SimState,
    config: SimConfig,
    tables: SimStaticTables | None,
    *,
    l0_only: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Build ``(cooking_obs[B, A, 2], ord_stock_obs[B, A, 7], c4_active_obs[B, A, 1])``."""
    agents = state.agents
    et = (
        tables.explosive_tables
        if (tables is not None and isinstance(tables.explosive_tables, ExplosivesTables))
        else default_explosives_tables()
    )
    fuse_max_idx = max(int(et.fuse_ticks.shape[0]) - 1, 0)
    safe_ck = jnp.clip(agents.cooking_kind.astype(jnp.int32), 0, fuse_max_idx)
    max_cook_fuse = jnp.maximum(et.fuse_ticks[safe_ck].astype(jnp.float32), jnp.float32(1.0))
    rem_cook_fuse = cooking_remaining_fuse_ticks(agents, et, config.dt).astype(jnp.float32)
    is_cooking = agents.cooking_kind > jnp.int8(ORD_NONE)
    cooking_obs = jnp.stack(
        [
            is_cooking.astype(jnp.float32),
            jnp.where(
                is_cooking,
                jnp.clip(rem_cook_fuse / max_cook_fuse, jnp.float32(0.0), jnp.float32(1.0)),
                jnp.float32(0.0),
            ),
        ],
        axis=-1,
    ).astype(jnp.float32)
    if l0_only:
        return cooking_obs, None, None
    ord_stock = agent_ordnance_stock(agents, state.pickups)[..., 2:NUM_ORD_KINDS].astype(jnp.float32)
    ord_limits = jnp.asarray(
        [max(DEFAULT_GRENADE_CARRY_LIMITS[k], 1) for k in range(2, NUM_ORD_KINDS)],
        dtype=jnp.float32,
    )
    ord_stock_obs = jnp.clip(ord_stock / ord_limits[None, None, :], jnp.float32(0.0), jnp.float32(1.0))
    c4_active_obs = has_active_own_c4(agents, state.world, max_range=C4_DETONATE_MAX_RANGE).astype(jnp.float32)[
        ..., None
    ]
    return cooking_obs, ord_stock_obs, c4_active_obs


def build_obs(
    state: SimState,
    config: SimConfig,
    *,
    max_ticks: int | jax.Array,
    tables: SimStaticTables | None = None,
    fired: jax.Array | None = None,
    enemy_yaw_known: jax.Array | None = None,
    l0_only: bool = False,
) -> jax.Array:
    """Build a finite ``float32[B, A, obs_dim]`` (or ``l0_obs_dim`` when ``l0_only=True``) observation array."""
    del max_ticks
    agents = state.agents
    perc = state.perception
    batch_size, num_agents = agents.alive.shape

    yaw_rad = jnp.deg2rad(agents.yaw.astype(jnp.float32))
    sin_yaw = jnp.sin(yaw_rad)
    cos_yaw = jnp.cos(yaw_rad)
    fwd_xy = jnp.stack([cos_yaw, sin_yaw], axis=-1)
    right_xy = jnp.stack([sin_yaw, -cos_yaw], axis=-1)

    vel_xy = agents.vel[..., :2].astype(jnp.float32)
    vel_fwd = jnp.clip(jnp.sum(vel_xy * fwd_xy, axis=-1) / jnp.float32(300.0), jnp.float32(-1.0), jnp.float32(1.0))
    vel_right = jnp.clip(jnp.sum(vel_xy * right_xy, axis=-1) / jnp.float32(300.0), jnp.float32(-1.0), jnp.float32(1.0))
    vel_up = jnp.clip(agents.vel[..., 2].astype(jnp.float32) / jnp.float32(300.0), jnp.float32(-2.0), jnp.float32(2.0))

    stam_denom = jnp.maximum(agents.motor.stamina_max, jnp.float32(1.0))

    enemy_pair = (
        (agents.team[:, :, None] != agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
        & agents.active_mask[:, None, :]
        & agents.alive[:, None, :]
    )
    vis_enemies = jnp.sum((perc.sight_matrix & enemy_pair).astype(jnp.float32), axis=-1)
    vis_enemies_count_norm = jnp.tanh(vis_enemies / jnp.float32(ENEMY_COUNT_TANH_SCALE))

    (
        has_other_slot,
        other_slot_ammo_norm,
        is_reloading,
        reload_elapsed_norm,
        weapon_ready_norm,
        gun_lowered,
        crawl_blocks_reload,
        has_light,
        has_laser,
        siderail_on,
    ) = _weapon_posture_obs_features(state, tables)

    if config.aim_obs_noise_scale > 0.0:
        yaw_noise_deg, pitch_noise_deg, self_pitch_noise_deg = _sample_aim_obs_noise_deg(state, config)
        self_pitch_obs = jnp.clip(
            agents.pitch.astype(jnp.float32) + self_pitch_noise_deg,
            jnp.float32(-MAX_VIEW_PITCH),
            jnp.float32(MAX_VIEW_PITCH),
        ) / jnp.float32(90.0)
    else:
        yaw_noise_deg = None
        pitch_noise_deg = None
        self_pitch_obs = agents.pitch / jnp.float32(90.0)

    scalars = jnp.stack(
        [
            vel_fwd,
            vel_right,
            vel_up,
            sin_yaw,
            cos_yaw,
            self_pitch_obs,
            agents.stance.astype(jnp.float32) / jnp.float32(2.0),
            agents.health / jnp.float32(FULL_HEALTH),
            agents.alive.astype(jnp.float32),
            agents.stamina / stam_denom,
            agents.on_ground.astype(jnp.float32),
            agents.on_ladder.astype(jnp.float32),
            (agents.motor.stance_timer > jnp.float32(0.0)).astype(jnp.float32),
            agents.active_mask.astype(jnp.float32),
            agents.motor.lean,
            agents.motor.crouch_frac,
            agents.weapon.sights_up,
            agents.weapon.ammo_in_clip.astype(jnp.float32) / jnp.float32(30.0),
            agents.weapon.ammo_reserve.astype(jnp.float32) / jnp.float32(120.0),
            (agents.weapon.ammo_in_clip <= jnp.int16(0)).astype(jnp.float32),
            jnp.clip(
                agents.weapon.slot.astype(jnp.float32) / jnp.float32(WEAPON_SLOT_KNIFE),
                jnp.float32(0.0),
                jnp.float32(1.0),
            ),
            has_other_slot.astype(jnp.float32),
            other_slot_ammo_norm,
            is_reloading.astype(jnp.float32),
            reload_elapsed_norm,
            weapon_ready_norm,
            gun_lowered.astype(jnp.float32),
            crawl_blocks_reload.astype(jnp.float32),
            has_light,
            has_laser,
            siderail_on,
            (perc.blind_ticks > 0).astype(jnp.float32),
            (perc.deaf_ticks > 0).astype(jnp.float32),
            perc.suppression / jnp.float32(MAX_LEVEL),
            vis_enemies_count_norm,
            jnp.clip(
                agents.frag_stock.astype(jnp.float32) / jnp.float32(max(DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG], 1)),
                jnp.float32(0.0),
                jnp.float32(1.0),
            ),
            jnp.clip(
                agents.throw_busy_timer.astype(jnp.float32) / jnp.float32(DEFAULT_THROW_BUSY_SECONDS),
                jnp.float32(0.0),
                jnp.float32(1.0),
            ),
        ],
        axis=-1,
    ).astype(jnp.float32)

    parts = [scalars]
    if config.caps.rays > 0:
        rays_flat = perc.ray_ring.reshape(batch_size, num_agents, config.caps.rays * 3).astype(jnp.float32)
        parts.append(rays_flat)

    parts.append(
        _build_visible_enemy_obs(
            state,
            enemy_pair=enemy_pair,
            fwd_xy=fwd_xy,
            right_xy=right_xy,
            tables=tables,
            yaw_noise_deg=yaw_noise_deg,
            pitch_noise_deg=pitch_noise_deg,
            enemy_yaw_known=enemy_yaw_known,
            weapon_unknown_prob=config.enemy_weapon_unknown_prob,
        )
    )
    parts.append(_build_objective_waypoint_obs(state, tables, fwd_xy=fwd_xy, right_xy=right_xy))
    parts.append(_build_hearing_obs(state, config, fired=fired, fwd_xy=fwd_xy, right_xy=right_xy))
    parts.append(_build_weapon_obs(state, tables))
    parts.append(_build_teammate_obs(state, fwd_xy=fwd_xy, right_xy=right_xy))
    parts.append(jnp.zeros((batch_size, num_agents, ENEMY_LIGHT_SPOT_DIM), dtype=jnp.float32))
    cooking_obs, ord_stock_obs, c4_active_obs = _build_cooking_and_ordnance_obs(state, config, tables, l0_only=l0_only)
    parts.append(cooking_obs)
    if not l0_only and ord_stock_obs is not None and c4_active_obs is not None:
        parts.extend((ord_stock_obs, c4_active_obs, _build_macro_obs(state, config, tables)))

    obs = jnp.concatenate(parts, axis=-1)
    obs = jnp.where(agents.active_mask[..., None], obs, jnp.float32(0.0))
    return jnp.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).astype(jnp.float32)


_build_obs = build_obs


def _sample_aim_obs_noise_deg_single(
    state: SimState,
    config: SimConfig,
    *,
    agent_idx: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample deterministic per-tick Gaussian aim-center & horizon pitch noise for one agent.

    Preserves bit-exact parity with ``_sample_aim_obs_noise_deg(state, config)[...][:, agent_idx]``.
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape

    vel_xy = agents.vel[:, agent_idx, :2].astype(jnp.float32)
    horiz_speed = jnp.sqrt(jnp.maximum(jnp.sum(vel_xy * vel_xy, axis=-1), jnp.float32(0.0)))
    move_frac = jnp.clip(
        horiz_speed / jnp.float32(AIM_OBS_NOISE_MOVE_SPEED_REF),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )

    if state.gear is not None:
        laser_active = state.gear.has_laser[:, agent_idx].astype(jnp.bool_) & state.gear.laser_on[:, agent_idx].astype(
            jnp.bool_
        )
    else:
        laser_active = jnp.zeros((batch_size,), dtype=jnp.bool_)

    hip_bare_std = jnp.float32(AIM_OBS_NOISE_HIP_BASE_DEG) + jnp.float32(AIM_OBS_NOISE_HIP_MOVE_DEG) * move_frac
    hip_laser_std = jnp.float32(AIM_OBS_NOISE_LASER_BASE_DEG) + jnp.float32(AIM_OBS_NOISE_LASER_MOVE_DEG) * move_frac
    hip_std = jnp.where(laser_active, hip_laser_std, hip_bare_std)
    ads_std = jnp.float32(AIM_OBS_NOISE_ADS_BASE_DEG) + jnp.float32(AIM_OBS_NOISE_ADS_MOVE_DEG) * move_frac
    sights_blend = jnp.clip(
        agents.weapon.sights_up[:, agent_idx].astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0)
    )

    scale = jnp.float32(config.aim_obs_noise_scale)
    aim_std_deg = (hip_std + sights_blend * (ads_std - hip_std)) * scale
    self_pitch_std_deg = jnp.float32(AIM_OBS_NOISE_SELF_PITCH_DEG) * scale

    def _sample_lane(lane_key: jax.Array, lane_tick: jax.Array) -> jax.Array:
        k_obs = jax.random.fold_in(jax.random.fold_in(lane_key, jnp.int32(_AIM_OBS_NOISE_KEY_SALT)), lane_tick)
        return jax.random.normal(k_obs, (num_agents, 3), dtype=jnp.float32)[agent_idx]

    z = jax.vmap(_sample_lane)(state.rng_key, state.tick.astype(jnp.int32))
    yaw_noise_deg = z[:, 0] * aim_std_deg
    pitch_noise_deg = z[:, 1] * aim_std_deg
    self_pitch_noise_deg = z[:, 2] * self_pitch_std_deg
    return yaw_noise_deg, pitch_noise_deg, self_pitch_noise_deg


def _sample_enemy_weapon_dropout_mask_single(
    state: SimState,
    *,
    agent_idx: int,
    num_slots: int,
    prob: float,
) -> jax.Array:
    """Sample deterministic ``bool[B, K]`` weapon-blanking mask matching full ``[B, A, K][:, agent_idx, :]``."""
    num_agents = int(state.agents.alive.shape[1])

    def _sample_lane(lane_key: jax.Array, lane_tick: jax.Array) -> jax.Array:
        k_drop = jax.random.fold_in(
            jax.random.fold_in(lane_key, jnp.int32(_ENEMY_WEAPON_DROPOUT_KEY_SALT)),
            lane_tick,
        )
        return jax.random.uniform(k_drop, (num_agents, num_slots), dtype=jnp.float32)[agent_idx] < jnp.float32(prob)

    return jax.vmap(_sample_lane)(state.rng_key, state.tick.astype(jnp.int32))


def _build_visible_enemy_obs_single(
    state: SimState,
    *,
    agent_idx: int,
    sight_1a: jax.Array,
    enemy_pair_1a: jax.Array,
    obs_pos: jax.Array,
    dist_sq_a: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
    tables: SimStaticTables | None = None,
    yaw_noise_deg: jax.Array | None = None,
    pitch_noise_deg: jax.Array | None = None,
    enemy_yaw_known: jax.Array | None = None,
    weapon_unknown_prob: float = 0.0,
) -> jax.Array:
    """Build flattened ``float32[B, ENEMY_SET_DIM]`` padded enemy-set block for one observer."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    vis_enemy = sight_1a & enemy_pair_1a
    masked_d2 = jnp.where(vis_enemy, dist_sq_a, jnp.float32(jnp.inf))
    order = jnp.argsort(masked_d2, axis=-1).astype(jnp.int32)

    k_take = min(ENEMY_SET_K, num_agents)
    top_idx = order[:, :k_take]
    present = jnp.take_along_axis(vis_enemy, top_idx, axis=-1)

    target_pos = jnp.take_along_axis(agents.pos.astype(jnp.float32), top_idx[..., None], axis=1)
    target_stance_i = jnp.take_along_axis(agents.stance, top_idx, axis=1)
    target_stance = target_stance_i.astype(jnp.float32)
    self_eye_z = obs_pos[:, 2] + agent_eye_heights(agents)[:, agent_idx]
    target_chest_z = target_pos[..., 2] + stance_chest_heights(target_stance_i)
    rel_xy = target_pos[..., :2] - obs_pos[:, None, :2]
    rel_z = target_chest_z - self_eye_z[:, None]
    rel_diff = jnp.concatenate([rel_xy, rel_z[..., None]], axis=-1)
    dir_fwd, dir_right, dir_up, dist, dist_xy = _ego_dir_and_dist(
        rel_diff,
        fwd_xy[:, None, :],
        right_xy[:, None, :],
    )

    dist_norm = jnp.tanh(dist / jnp.float32(ENEMY_DIST_SCALE))
    target_yaw_deg = jnp.rad2deg(jnp.arctan2(rel_diff[..., 1], rel_diff[..., 0]))
    raw_yaw_err = target_yaw_deg - agents.yaw[:, agent_idx : agent_idx + 1].astype(jnp.float32)
    if yaw_noise_deg is not None:
        raw_yaw_err = raw_yaw_err + yaw_noise_deg[:, None].astype(jnp.float32)
    yaw_err_norm = wrap_yaw(raw_yaw_err) / jnp.float32(180.0)

    target_pitch_deg = jnp.rad2deg(jnp.arctan2(rel_diff[..., 2], jnp.maximum(dist_xy, jnp.float32(1e-4))))
    raw_pitch_err = target_pitch_deg - agents.pitch[:, agent_idx : agent_idx + 1].astype(jnp.float32)
    if pitch_noise_deg is not None:
        raw_pitch_err = raw_pitch_err + pitch_noise_deg[:, None].astype(jnp.float32)
    pitch_err_norm = jnp.clip(
        raw_pitch_err / jnp.float32(90.0),
        jnp.float32(-1.0),
        jnp.float32(1.0),
    )

    stance_norm = target_stance / jnp.float32(2.0)

    enemy_yaw_rad = jnp.deg2rad(jnp.take_along_axis(agents.yaw.astype(jnp.float32), top_idx, axis=1))
    has_xy = dist_xy > jnp.float32(1e-4)
    safe_xy = jnp.maximum(dist_xy, jnp.float32(1e-4))
    dir_e2m_x = jnp.where(has_xy, -rel_diff[..., 0] / safe_xy, jnp.float32(0.0))
    dir_e2m_y = jnp.where(has_xy, -rel_diff[..., 1] / safe_xy, jnp.float32(0.0))
    facing_me_cos = jnp.clip(
        jnp.cos(enemy_yaw_rad) * dir_e2m_x + jnp.sin(enemy_yaw_rad) * dir_e2m_y,
        jnp.float32(-1.0),
        jnp.float32(1.0),
    )
    if enemy_yaw_known is not None:
        facing_me_cos = jnp.where(
            jnp.take_along_axis(enemy_yaw_known.astype(jnp.bool_), top_idx, axis=1),
            facing_me_cos,
            jnp.float32(0.0),
        )

    weapon_known_ba, weapon_props_ba = agent_enemy_weapon_props(state, tables)
    weapon_known = jnp.take_along_axis(weapon_known_ba, top_idx, axis=1) & present
    weapon_props = jnp.take_along_axis(weapon_props_ba, top_idx[..., None], axis=1)
    if weapon_unknown_prob > 0.0:
        blanked = _sample_enemy_weapon_dropout_mask_single(
            state,
            agent_idx=agent_idx,
            num_slots=k_take,
            prob=weapon_unknown_prob,
        )
        weapon_known = weapon_known & (~blanked)
    weapon_props = jnp.where(weapon_known[..., None], weapon_props, jnp.float32(0.0))

    geom_feats = jnp.stack(
        [
            present.astype(jnp.float32),
            dir_fwd,
            dir_right,
            dir_up,
            dist_norm,
            yaw_err_norm,
            pitch_err_norm,
            stance_norm,
            facing_me_cos,
            weapon_known.astype(jnp.float32),
        ],
        axis=-1,
    ).astype(jnp.float32)
    slot_feats = jnp.concatenate([geom_feats, weapon_props], axis=-1).astype(jnp.float32)
    slot_feats = jnp.where(present[..., None], slot_feats, jnp.float32(0.0))
    if k_take < ENEMY_SET_K:
        slot_feats = jnp.pad(slot_feats, [(0, 0), (0, ENEMY_SET_K - k_take), (0, 0)])
    return slot_feats.reshape((batch_size, ENEMY_SET_DIM))


def _build_hearing_obs_single(
    state: SimState,
    config: SimConfig,
    *,
    agent_idx: int,
    diff_a: jax.Array,
    fired: jax.Array | None,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, HEARING_OBS_DIM]`` for the loudest enemy gunshot and footstep for one listener."""
    agents = state.agents
    batch_size = int(agents.alive.shape[0])
    if not config.enable_sound_perception:
        return jnp.zeros((batch_size, HEARING_OBS_DIM), dtype=jnp.float32)

    obs_team = agents.team[:, agent_idx : agent_idx + 1]
    is_enemy_active = (
        (obs_team != agents.team) & (obs_team != TEAM_NONE) & (agents.team != TEAM_NONE) & agents.active_mask
    )
    hearing_scale = jnp.where(
        state.perception.deaf_ticks[:, agent_idx] > jnp.int16(0),
        jnp.clip(
            state.perception.deaf_hearing_scale[:, agent_idx].astype(jnp.float32),
            jnp.float32(0.0),
            jnp.float32(1.0),
        ),
        jnp.float32(1.0),
    )
    listener_ok = agents.active_mask[:, agent_idx] & agents.alive[:, agent_idx] & (hearing_scale > jnp.float32(0.0))

    dx = diff_a[..., 0]
    dy = diff_a[..., 1]
    dz = diff_a[..., 2]
    dist_a = jnp.sqrt(jnp.maximum(dx * dx + dy * dy + dz * dz, jnp.float32(0.0)))
    dist_xy_a = jnp.sqrt(jnp.maximum(dx * dx + dy * dy, jnp.float32(0.0)))
    safe_xy = jnp.maximum(dist_xy_a, jnp.float32(1e-4))
    has_xy = dist_xy_a > jnp.float32(1e-4)
    ux_a = jnp.where(has_xy, dx / safe_xy, jnp.float32(0.0))
    uy_a = jnp.where(has_xy, dy / safe_xy, jnp.float32(0.0))
    dir_fwd_a = ux_a * fwd_xy[:, None, 0] + uy_a * fwd_xy[:, None, 1]
    dir_right_a = ux_a * right_xy[:, None, 0] + uy_a * right_xy[:, None, 1]

    recent_fire = (agents.weapon.fire_cooldown.astype(jnp.float32) > jnp.float32(0.0)) & (
        agents.weapon.slot != jnp.int8(WEAPON_SLOT_KNIFE)
    )
    if fired is not None:
        fired_mask = jnp.asarray(fired, dtype=jnp.bool_)
        src_shooting = fired_mask | (agents.alive & recent_fire)
    else:
        src_shooting = agents.alive & recent_fire
    shot_max_per_src = jnp.where(
        agents.weapon.suppressed_weapon,
        jnp.float32(GUNSHOT_MAX_DIST * GUNSHOT_SUPPRESSED_SCALE),
        jnp.float32(GUNSHOT_MAX_DIST),
    )
    shot_raw = jnp.clip(
        jnp.float32(1.0) - dist_a / jnp.maximum(shot_max_per_src * hearing_scale[:, None], jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    shot_valid = is_enemy_active & src_shooting & listener_ok[:, None]
    shot_intensity_a = jnp.where(shot_valid, shot_raw, jnp.float32(0.0))
    loudest_shot = jnp.argmax(shot_intensity_a, axis=-1).astype(jnp.int32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    shot_int = shot_intensity_a[b_idx, loudest_shot]
    has_shot = shot_int > jnp.float32(0.0)
    shot_fwd = jnp.where(has_shot, dir_fwd_a[b_idx, loudest_shot], jnp.float32(0.0))
    shot_right = jnp.where(has_shot, dir_right_a[b_idx, loudest_shot], jnp.float32(0.0))

    vel_xy = agents.vel[..., :2].astype(jnp.float32)
    horiz_speed = jnp.sqrt(jnp.maximum(jnp.sum(vel_xy * vel_xy, axis=-1), jnp.float32(0.0)))
    src_stepping = agents.alive & agents.on_ground & (horiz_speed > jnp.float32(FOOTSTEP_MIN_SPEED))
    eff_step_max = jnp.float32(FOOTSTEP_MAX_DIST) * hearing_scale[:, None]
    step_lin = jnp.clip(
        jnp.float32(1.0) - dist_a / jnp.maximum(eff_step_max, jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    step_raw = jnp.where(
        dist_a < eff_step_max,
        jnp.power(jnp.maximum(step_lin, jnp.float32(1e-6)), jnp.float32(FOOTSTEP_ATTEN_EXP)),
        jnp.float32(0.0),
    )
    step_valid = is_enemy_active & src_stepping & listener_ok[:, None]
    step_intensity_a = jnp.where(step_valid, step_raw, jnp.float32(0.0))
    loudest_step = jnp.argmax(step_intensity_a, axis=-1).astype(jnp.int32)
    step_int = step_intensity_a[b_idx, loudest_step]
    has_step = step_int > jnp.float32(0.0)
    step_fwd = jnp.where(has_step, dir_fwd_a[b_idx, loudest_step], jnp.float32(0.0))
    step_right = jnp.where(has_step, dir_right_a[b_idx, loudest_step], jnp.float32(0.0))

    return jnp.stack(
        [shot_fwd, shot_right, shot_int, step_fwd, step_right, step_int],
        axis=-1,
    ).astype(jnp.float32)


def _build_weapon_obs_single(
    state: SimState,
    tables: SimStaticTables | None,
    *,
    agent_idx: int,
) -> jax.Array:
    """Build ``float32[B, WEAPON_OBS_DIM]`` normalized stat features for one agent's equipped weapon."""
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    num_weapons = int(wt.clip_size.shape[0])
    raw_wid = state.agents.weapon.weapon_id[:, agent_idx].astype(jnp.int32)
    has_weapon = (raw_wid >= 0) & (raw_wid < num_weapons)
    wid = jnp.clip(raw_wid, 0, max(0, num_weapons - 1))
    feats = jnp.stack(
        [
            wt.base_damage[wid].astype(jnp.float32) / jnp.float32(100.0),
            wt.fire_interval[wid].astype(jnp.float32),
            wt.clip_size[wid].astype(jnp.float32) / jnp.float32(100.0),
            wt.reload_time_tactical[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.reload_time_dry[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.spread_hip[wid].astype(jnp.float32) * jnp.float32(10.0),
            wt.spread_ads[wid].astype(jnp.float32) * jnp.float32(100.0),
            wt.recoil_pitch_per_shot[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.falloff_start[wid].astype(jnp.float32) / jnp.float32(2500.0),
            wt.falloff_end[wid].astype(jnp.float32) / jnp.float32(5000.0),
        ],
        axis=-1,
    ).astype(jnp.float32)
    return jnp.where(has_weapon[..., None], feats, jnp.float32(0.0))


def _build_teammate_obs_single(
    state: SimState,
    *,
    agent_idx: int,
    sight_1a: jax.Array,
    obs_pos: jax.Array,
    dist_sq_a: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, TEAMMATE_OBS_DIM]`` team status and nearest-3 visible teammates for one observer."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape

    obs_team = agents.team[:, agent_idx : agent_idx + 1]
    same_team = (obs_team == agents.team) & (obs_team != TEAM_NONE) & agents.active_mask
    own_team_total = jnp.sum(same_team.astype(jnp.float32), axis=-1)
    own_team_alive = jnp.sum((same_team & agents.alive).astype(jnp.float32), axis=-1)
    own_team_alive_frac = jnp.clip(
        own_team_alive / jnp.maximum(own_team_total, jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )

    not_self = jnp.arange(num_agents, dtype=jnp.int32)[None, :] != jnp.int32(agent_idx)
    ally_pair = same_team & not_self & agents.alive
    vis_ally = sight_1a & ally_pair
    vis_allies = jnp.sum(vis_ally.astype(jnp.float32), axis=-1)
    vis_allies_count_norm = jnp.tanh(vis_allies / jnp.float32(ENEMY_COUNT_TANH_SCALE))

    masked_d2 = jnp.where(vis_ally, dist_sq_a, jnp.float32(jnp.inf))
    order = jnp.argsort(masked_d2, axis=-1).astype(jnp.int32)

    k_take = min(TEAMMATE_OBS_K, num_agents)
    top_idx = order[:, :k_take]
    present = jnp.take_along_axis(vis_ally, top_idx, axis=-1)

    target_pos = jnp.take_along_axis(agents.pos.astype(jnp.float32), top_idx[..., None], axis=1)
    rel_diff = target_pos - obs_pos[:, None, :]
    dir_fwd, dir_right, dir_up, dist, _ = _ego_dir_and_dist(rel_diff, fwd_xy[:, None, :], right_xy[:, None, :])
    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))
    dist_norm = jnp.clip(dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))

    target_stance = jnp.take_along_axis(agents.stance.astype(jnp.float32), top_idx, axis=1)
    stance_norm = target_stance / jnp.float32(2.0)

    slot_feats = jnp.stack(
        [present.astype(jnp.float32), dir_fwd, dir_right, dir_up, dist_norm, stance_norm],
        axis=-1,
    ).astype(jnp.float32)
    slot_feats = jnp.where(present[..., None], slot_feats, jnp.float32(0.0))
    if k_take < TEAMMATE_OBS_K:
        slot_feats = jnp.pad(slot_feats, [(0, 0), (0, TEAMMATE_OBS_K - k_take), (0, 0)])
    slot_flat = slot_feats.reshape((batch_size, TEAMMATE_OBS_K * 6))
    return jnp.concatenate(
        [own_team_alive_frac[..., None], vis_allies_count_norm[..., None], slot_flat],
        axis=-1,
    ).astype(jnp.float32)


def _weapon_posture_obs_features_single(
    state: SimState,
    tables: SimStaticTables | None,
    *,
    agent_idx: int,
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
]:
    """Return weapon slot, reload, readiness, posture-lowering, and siderail scalar features for one agent."""
    agents = state.agents
    batch_size = int(agents.alive.shape[0])

    has_other_slot = agents.weapon.other_slot_weapon_id[:, agent_idx] >= jnp.int32(0)
    other_slot_ammo_norm = jnp.where(
        has_other_slot,
        agents.weapon.other_slot_clip[:, agent_idx].astype(jnp.float32) / jnp.float32(30.0),
        jnp.float32(0.0),
    )
    is_reloading = agents.weapon.reload_kind[:, agent_idx] > jnp.int8(0)
    reload_elapsed_norm = jnp.where(
        is_reloading,
        jnp.clip(
            agents.weapon.reload_elapsed[:, agent_idx].astype(jnp.float32) / jnp.float32(10.0),
            jnp.float32(0.0),
            jnp.float32(1.0),
        ),
        jnp.float32(0.0),
    )
    active_cd = jnp.where(
        agents.weapon.slot[:, agent_idx] == jnp.int8(WEAPON_SLOT_KNIFE),
        agents.weapon.melee_cooldown[:, agent_idx].astype(jnp.float32),
        agents.weapon.fire_cooldown[:, agent_idx].astype(jnp.float32),
    )
    weapon_ready_norm = jnp.where(
        is_reloading,
        jnp.float32(0.0),
        jnp.clip(
            jnp.maximum(agents.weapon.draw_timer[:, agent_idx].astype(jnp.float32), active_cd) / jnp.float32(3.0),
            jnp.float32(0.0),
            jnp.float32(1.0),
        ),
    )

    stance_i = agents.stance[:, agent_idx]
    is_crawling = (stance_i == STANCE_PRONE) & (
        (agents.motor.crawl_time[:, agent_idx] >= jnp.float32(CRAWL_LOWER_SECONDS))
        | (agents.motor.weapon_ready_timer[:, agent_idx] > jnp.float32(0.0))
    )
    prone_floor_blocked = (stance_i == STANCE_PRONE) & (
        agents.pitch[:, agent_idx].astype(jnp.float32) < jnp.float32(PRONE_FLOOR_BLOCK_PITCH_DEG)
    )
    gun_lowered = (
        (agents.motor.weapon_ready_timer[:, agent_idx] > jnp.float32(0.0))
        | (agents.weapon.draw_timer[:, agent_idx] > jnp.float32(0.0))
        | agents.motor.wall_blocked[:, agent_idx]
        | agents.on_ladder[:, agent_idx]
        | (agents.motor.sprint_time[:, agent_idx] > jnp.float32(0.0))
        | (~agents.on_ground[:, agent_idx])
        | is_crawling
        | prone_floor_blocked
    )
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    num_weapons = int(wt.clip_size.shape[0])
    wid = jnp.clip(agents.weapon.weapon_id[:, agent_idx].astype(jnp.int32), 0, max(0, num_weapons - 1))
    allow_crawl = (
        jnp.zeros_like(wid, dtype=jnp.bool_)
        if wt.can_reload_crawl is None
        else wt.can_reload_crawl[wid].astype(jnp.bool_)
    )
    crawl_blocks_reload = is_crawling & (~allow_crawl)

    if state.gear is not None:
        has_light = state.gear.has_light[:, agent_idx].astype(jnp.float32)
        has_laser = state.gear.has_laser[:, agent_idx].astype(jnp.float32)
        siderail_on = (state.gear.light_on[:, agent_idx] | state.gear.laser_on[:, agent_idx]).astype(jnp.float32)
    else:
        has_light = jnp.zeros((batch_size,), dtype=jnp.float32)
        has_laser = jnp.zeros((batch_size,), dtype=jnp.float32)
        siderail_on = jnp.zeros((batch_size,), dtype=jnp.float32)

    return (
        has_other_slot,
        other_slot_ammo_norm,
        is_reloading,
        reload_elapsed_norm,
        weapon_ready_norm,
        gun_lowered,
        crawl_blocks_reload,
        has_light,
        has_laser,
        siderail_on,
    )


def _build_macro_obs_single(
    state: SimState,
    config: SimConfig,
    tables: SimStaticTables | None,
    *,
    agent_idx: int,
) -> jax.Array:
    """Build ``float32[B, MACRO_OBS_DIM]`` trailing team/objective/round channels for one agent."""
    agents = state.agents
    obj = state.objectives
    team_i = agents.team[:, agent_idx]
    team_code = jnp.where(
        team_i == TEAM_SECURITY,
        jnp.float32(1.0),
        jnp.where(team_i == TEAM_INSURGENT, jnp.float32(-1.0), jnp.float32(0.0)),
    )
    in_capture_zone_ba, objective_contested_ba, is_cache_ba = _objective_zone_obs_flags(state, tables)
    in_capture_zone = in_capture_zone_ba[:, agent_idx]
    objective_contested = objective_contested_ba[:, agent_idx]
    is_cache = is_cache_ba[:, agent_idx]
    stage_b = obj.stage.astype(jnp.float32)
    cap_b = obj.capture_progress.astype(jnp.float32)
    cache_b = jnp.where(
        is_cache,
        obj.cache_health / jnp.float32(DEFAULT_INITIAL_CACHE_HEALTH),
        jnp.float32(0.0),
    )
    ctr_b = obj.counterattack.astype(jnp.float32)
    clock_sec = obj.counter_ticks.astype(jnp.float32) * jnp.float32(config.dt)
    round_time_rem = jnp.where(
        ~obj.counterattack,
        jnp.clip(clock_sec / jnp.float32(900.0), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    ctr_time_rem = jnp.where(
        obj.counterattack,
        jnp.clip(clock_sec / jnp.float32(120.0), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    return jnp.stack(
        [
            team_code,
            stage_b,
            cap_b,
            cache_b,
            ctr_b,
            round_time_rem,
            ctr_time_rem,
            in_capture_zone.astype(jnp.float32),
            objective_contested.astype(jnp.float32),
            is_cache.astype(jnp.float32),
        ],
        axis=-1,
    ).astype(jnp.float32)


def _build_cooking_and_ordnance_obs_single(
    state: SimState,
    config: SimConfig,
    tables: SimStaticTables | None,
    *,
    agent_idx: int,
    l0_only: bool,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Build ``(cooking_obs[B, 2], ord_stock_obs[B, 7] | None, c4_active_obs[B, 1] | None)`` for one agent."""
    agents = state.agents
    et = (
        tables.explosive_tables
        if (tables is not None and isinstance(tables.explosive_tables, ExplosivesTables))
        else default_explosives_tables()
    )
    fuse_max_idx = max(int(et.fuse_ticks.shape[0]) - 1, 0)
    ck_i = agents.cooking_kind[:, agent_idx]
    safe_ck = jnp.clip(ck_i.astype(jnp.int32), 0, fuse_max_idx)
    max_cook_fuse = jnp.maximum(et.fuse_ticks[safe_ck].astype(jnp.float32), jnp.float32(1.0))
    rem_cook_fuse = cooking_remaining_fuse_ticks(agents, et, config.dt)[:, agent_idx].astype(jnp.float32)
    is_cooking = ck_i > jnp.int8(ORD_NONE)
    cooking_obs = jnp.stack(
        [
            is_cooking.astype(jnp.float32),
            jnp.where(
                is_cooking,
                jnp.clip(rem_cook_fuse / max_cook_fuse, jnp.float32(0.0), jnp.float32(1.0)),
                jnp.float32(0.0),
            ),
        ],
        axis=-1,
    ).astype(jnp.float32)
    if l0_only:
        return cooking_obs, None, None

    ord_stock = agent_ordnance_stock(agents, state.pickups)[:, agent_idx, 2:NUM_ORD_KINDS].astype(jnp.float32)
    ord_limits = jnp.asarray(
        [max(DEFAULT_GRENADE_CARRY_LIMITS[k], 1) for k in range(2, NUM_ORD_KINDS)],
        dtype=jnp.float32,
    )
    ord_stock_obs = jnp.clip(ord_stock / ord_limits[None, :], jnp.float32(0.0), jnp.float32(1.0))
    c4_active_obs = has_active_own_c4(agents, state.world, max_range=C4_DETONATE_MAX_RANGE)[:, agent_idx].astype(
        jnp.float32
    )[..., None]
    return cooking_obs, ord_stock_obs, c4_active_obs


def _build_pallas_weapon_tables(
    tables: SimStaticTables | None,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Build compact static weapon tables for ``build_obs_single_pallas``.

    Returns ``(weapon_obs_table[W, 11], enemy_prop_table_with_knife[W+L+1, 4], first_rocket_idx)``.
    """
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    allow_crawl = (
        jnp.zeros_like(wt.clip_size, dtype=jnp.float32)
        if wt.can_reload_crawl is None
        else wt.can_reload_crawl.astype(jnp.float32)
    )
    weapon_obs_table = jnp.stack(
        [
            wt.base_damage.astype(jnp.float32) / jnp.float32(100.0),
            wt.fire_interval.astype(jnp.float32),
            wt.clip_size.astype(jnp.float32) / jnp.float32(100.0),
            wt.reload_time_tactical.astype(jnp.float32) / jnp.float32(5.0),
            wt.reload_time_dry.astype(jnp.float32) / jnp.float32(5.0),
            wt.spread_hip.astype(jnp.float32) * jnp.float32(10.0),
            wt.spread_ads.astype(jnp.float32) * jnp.float32(100.0),
            wt.recoil_pitch_per_shot.astype(jnp.float32) / jnp.float32(5.0),
            wt.falloff_start.astype(jnp.float32) / jnp.float32(2500.0),
            wt.falloff_end.astype(jnp.float32) / jnp.float32(5000.0),
            allow_crawl,
        ],
        axis=-1,
    ).astype(jnp.float32)

    firearm_props = enemy_weapon_props_for_tables(wt)
    num_firearms = int(firearm_props.shape[0])
    lt = wt.launcher_tables if isinstance(wt.launcher_tables, LauncherTables) else None
    if lt is not None and int(lt.blast_damage.shape[0]) > 0:
        launcher_props = enemy_launcher_props_for_tables(lt)
        prop_table = jnp.concatenate([firearm_props, launcher_props], axis=0)
        is_rocket_row = lt.ordnance_class.astype(jnp.int32) == jnp.int32(LAUNCHER_CLASS_ROCKET)
        has_rocket_row = jnp.any(is_rocket_row)
        first_rocket_idx: jax.Array | None = jnp.where(
            has_rocket_row,
            jnp.int32(num_firearms) + jnp.argmax(is_rocket_row).astype(jnp.int32),
            jnp.int32(-1),
        )
    else:
        prop_table = firearm_props
        first_rocket_idx = None

    knife_row = enemy_knife_props(wt).reshape(1, ENEMY_WEAPON_PROP_DIM)
    enemy_prop_table_with_knife = jnp.concatenate([prop_table, knife_row], axis=0).astype(jnp.float32)
    return weapon_obs_table, enemy_prop_table_with_knife, first_rocket_idx


def _resolve_obs_use_cuda_ffi(
    state: SimState,
    config: SimConfig,
    *,
    start_agent: int,
    stop_agent: int,
    tables: SimStaticTables | None,
    use_pallas: bool | None,
    pallas_interpret: bool,
) -> bool:
    """Resolve whether observation assembly should dispatch to the fused CUDA FFI kernel."""
    return (
        use_pallas is None
        and not pallas_interpret
        and (not bool(jax.config.jax_disable_jit))
        and cuda_ffi_available()
        and supports_cuda_obs(state, config, start_agent=start_agent, stop_agent=stop_agent, tables=tables)
    )


def _build_obs_single_fused_dispatch(
    state: SimState,
    config: SimConfig,
    *,
    agent_idx: int,
    l0_only: bool,
    tables: SimStaticTables | None,
    fired: jax.Array | None,
    enemy_yaw_known: jax.Array | None,
    use_cuda_ffi: bool,
    pallas_interpret: bool,
) -> jax.Array:
    """Prepare static/RNG buffers and run the fused CUDA FFI or Pallas-Triton kernel for ``build_obs_single``."""
    num_agents = int(state.agents.alive.shape[1])
    weapon_obs_table, enemy_prop_table_with_knife, first_rocket_idx = _build_pallas_weapon_tables(tables)
    aim_noise = (
        _sample_aim_obs_noise_deg_single(state, config, agent_idx=agent_idx)
        if config.aim_obs_noise_scale > 0.0
        else None
    )
    k_take = min(ENEMY_SET_K, num_agents)
    weapon_dropout = (
        _sample_enemy_weapon_dropout_mask_single(
            state,
            agent_idx=agent_idx,
            num_slots=k_take,
            prob=config.enemy_weapon_unknown_prob,
        )
        if config.enemy_weapon_unknown_prob > 0.0 and k_take > 0
        else None
    )
    width = l0_obs_dim(config.caps) if l0_only else obs_dim(config.caps)
    if use_cuda_ffi:
        return build_obs_single_cuda(
            state,
            config,
            agent_idx=agent_idx,
            obs_width=width,
            l0_only=l0_only,
            tables=tables,
            fired=fired,
            enemy_yaw_known=enemy_yaw_known,
            weapon_obs_table=weapon_obs_table,
            enemy_prop_table_with_knife=enemy_prop_table_with_knife,
            first_rocket_idx=first_rocket_idx,
            aim_noise=aim_noise,
            weapon_dropout=weapon_dropout,
        )
    return build_obs_single_pallas(
        state,
        config,
        agent_idx=agent_idx,
        obs_width=width,
        l0_only=l0_only,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        weapon_obs_table=weapon_obs_table,
        enemy_prop_table_with_knife=enemy_prop_table_with_knife,
        first_rocket_idx=first_rocket_idx,
        aim_noise=aim_noise,
        weapon_dropout=weapon_dropout,
        interpret=pallas_interpret,
    )


def build_obs_single(
    state: SimState,
    config: SimConfig,
    *,
    agent_idx: int = 0,
    max_ticks: int | jax.Array,
    tables: SimStaticTables | None = None,
    fired: jax.Array | None = None,
    enemy_yaw_known: jax.Array | None = None,
    l0_only: bool = False,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> jax.Array:
    """Build a finite ``float32[B, obs_dim]`` (or ``l0_obs_dim`` when ``l0_only=True``) observation for one agent.

    Avoids ``[B, A, A]`` pairwise work across all observers by computing only ``[B, A]``
    relations for ``agent_idx``. Bit-exact with ``build_obs(state, config, ...)[:, agent_idx, :]``
    (or ``slice_l0_obs(build_obs(...), config.caps)[:, agent_idx, :]`` when ``l0_only=True``).
    Dispatches to the fused CUDA FFI kernel (or Pallas-Triton fallback) on GPU unless ``use_pallas=False``.
    """
    del max_ticks
    agents = state.agents
    perc = state.perception
    batch_size, num_agents = agents.alive.shape
    if agent_idx < 0 or agent_idx >= num_agents:
        raise ValueError(f"agent_idx must be in [0, {num_agents}), got {agent_idx}")

    use_cuda_ffi = _resolve_obs_use_cuda_ffi(
        state,
        config,
        start_agent=agent_idx,
        stop_agent=agent_idx + 1,
        tables=tables,
        use_pallas=use_pallas,
        pallas_interpret=pallas_interpret,
    )
    if use_cuda_ffi or resolve_obs_single_use_pallas(use_pallas=use_pallas, pallas_interpret=pallas_interpret):
        return _build_obs_single_fused_dispatch(
            state,
            config,
            agent_idx=agent_idx,
            l0_only=l0_only,
            tables=tables,
            fired=fired,
            enemy_yaw_known=enemy_yaw_known,
            use_cuda_ffi=use_cuda_ffi,
            pallas_interpret=pallas_interpret,
        )

    yaw_rad = jnp.deg2rad(agents.yaw[:, agent_idx].astype(jnp.float32))
    sin_yaw = jnp.sin(yaw_rad)
    cos_yaw = jnp.cos(yaw_rad)
    fwd_xy = jnp.stack([cos_yaw, sin_yaw], axis=-1)
    right_xy = jnp.stack([sin_yaw, -cos_yaw], axis=-1)

    vel_xy = agents.vel[:, agent_idx, :2].astype(jnp.float32)
    vel_fwd = jnp.clip(jnp.sum(vel_xy * fwd_xy, axis=-1) / jnp.float32(300.0), jnp.float32(-1.0), jnp.float32(1.0))
    vel_right = jnp.clip(jnp.sum(vel_xy * right_xy, axis=-1) / jnp.float32(300.0), jnp.float32(-1.0), jnp.float32(1.0))
    vel_up = jnp.clip(
        agents.vel[:, agent_idx, 2].astype(jnp.float32) / jnp.float32(300.0), jnp.float32(-2.0), jnp.float32(2.0)
    )

    stam_denom = jnp.maximum(agents.motor.stamina_max[:, agent_idx], jnp.float32(1.0))

    obs_team = agents.team[:, agent_idx : agent_idx + 1]
    enemy_pair_1a = (
        (obs_team != agents.team)
        & (obs_team != TEAM_NONE)
        & (agents.team != TEAM_NONE)
        & agents.active_mask
        & agents.alive
    )
    sight_1a = perc.sight_matrix[:, agent_idx, :]
    vis_enemies = jnp.sum((sight_1a & enemy_pair_1a).astype(jnp.float32), axis=-1)
    vis_enemies_count_norm = jnp.tanh(vis_enemies / jnp.float32(ENEMY_COUNT_TANH_SCALE))

    (
        has_other_slot,
        other_slot_ammo_norm,
        is_reloading,
        reload_elapsed_norm,
        weapon_ready_norm,
        gun_lowered,
        crawl_blocks_reload,
        has_light,
        has_laser,
        siderail_on,
    ) = _weapon_posture_obs_features_single(state, tables, agent_idx=agent_idx)

    if config.aim_obs_noise_scale > 0.0:
        yaw_noise_deg, pitch_noise_deg, self_pitch_noise_deg = _sample_aim_obs_noise_deg_single(
            state, config, agent_idx=agent_idx
        )
        self_pitch_obs = jnp.clip(
            agents.pitch[:, agent_idx].astype(jnp.float32) + self_pitch_noise_deg,
            jnp.float32(-MAX_VIEW_PITCH),
            jnp.float32(MAX_VIEW_PITCH),
        ) / jnp.float32(90.0)
    else:
        yaw_noise_deg = None
        pitch_noise_deg = None
        self_pitch_obs = agents.pitch[:, agent_idx] / jnp.float32(90.0)

    scalars = jnp.stack(
        [
            vel_fwd,
            vel_right,
            vel_up,
            sin_yaw,
            cos_yaw,
            self_pitch_obs,
            agents.stance[:, agent_idx].astype(jnp.float32) / jnp.float32(2.0),
            agents.health[:, agent_idx] / jnp.float32(FULL_HEALTH),
            agents.alive[:, agent_idx].astype(jnp.float32),
            agents.stamina[:, agent_idx] / stam_denom,
            agents.on_ground[:, agent_idx].astype(jnp.float32),
            agents.on_ladder[:, agent_idx].astype(jnp.float32),
            (agents.motor.stance_timer[:, agent_idx] > jnp.float32(0.0)).astype(jnp.float32),
            agents.active_mask[:, agent_idx].astype(jnp.float32),
            agents.motor.lean[:, agent_idx],
            agents.motor.crouch_frac[:, agent_idx],
            agents.weapon.sights_up[:, agent_idx],
            agents.weapon.ammo_in_clip[:, agent_idx].astype(jnp.float32) / jnp.float32(30.0),
            agents.weapon.ammo_reserve[:, agent_idx].astype(jnp.float32) / jnp.float32(120.0),
            (agents.weapon.ammo_in_clip[:, agent_idx] <= jnp.int16(0)).astype(jnp.float32),
            jnp.clip(
                agents.weapon.slot[:, agent_idx].astype(jnp.float32) / jnp.float32(WEAPON_SLOT_KNIFE),
                jnp.float32(0.0),
                jnp.float32(1.0),
            ),
            has_other_slot.astype(jnp.float32),
            other_slot_ammo_norm,
            is_reloading.astype(jnp.float32),
            reload_elapsed_norm,
            weapon_ready_norm,
            gun_lowered.astype(jnp.float32),
            crawl_blocks_reload.astype(jnp.float32),
            has_light,
            has_laser,
            siderail_on,
            (perc.blind_ticks[:, agent_idx] > 0).astype(jnp.float32),
            (perc.deaf_ticks[:, agent_idx] > 0).astype(jnp.float32),
            perc.suppression[:, agent_idx] / jnp.float32(MAX_LEVEL),
            vis_enemies_count_norm,
            jnp.clip(
                agents.frag_stock[:, agent_idx].astype(jnp.float32)
                / jnp.float32(max(DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG], 1)),
                jnp.float32(0.0),
                jnp.float32(1.0),
            ),
            jnp.clip(
                agents.throw_busy_timer[:, agent_idx].astype(jnp.float32) / jnp.float32(DEFAULT_THROW_BUSY_SECONDS),
                jnp.float32(0.0),
                jnp.float32(1.0),
            ),
        ],
        axis=-1,
    ).astype(jnp.float32)

    obs_pos = agents.pos[:, agent_idx, :].astype(jnp.float32)
    diff_a = agents.pos.astype(jnp.float32) - obs_pos[:, None, :]
    dist_sq_a = jnp.sum(diff_a * diff_a, axis=-1)

    parts: list[jax.Array] = [scalars]
    if config.caps.rays > 0:
        parts.append(perc.ray_ring[:, agent_idx, :, :].reshape(batch_size, config.caps.rays * 3).astype(jnp.float32))

    cooking_obs, ord_stock_obs, c4_active_obs = _build_cooking_and_ordnance_obs_single(
        state, config, tables, agent_idx=agent_idx, l0_only=l0_only
    )
    parts.extend(
        (
            _build_visible_enemy_obs_single(
                state,
                agent_idx=agent_idx,
                sight_1a=sight_1a,
                enemy_pair_1a=enemy_pair_1a,
                obs_pos=obs_pos,
                dist_sq_a=dist_sq_a,
                fwd_xy=fwd_xy,
                right_xy=right_xy,
                tables=tables,
                yaw_noise_deg=yaw_noise_deg,
                pitch_noise_deg=pitch_noise_deg,
                enemy_yaw_known=enemy_yaw_known,
                weapon_unknown_prob=config.enemy_weapon_unknown_prob,
            ),
            _build_objective_waypoint_obs_single(state, tables, agent_idx=agent_idx, fwd_xy=fwd_xy, right_xy=right_xy),
            _build_hearing_obs_single(
                state,
                config,
                agent_idx=agent_idx,
                diff_a=diff_a,
                fired=fired,
                fwd_xy=fwd_xy,
                right_xy=right_xy,
            ),
            _build_weapon_obs_single(state, tables, agent_idx=agent_idx),
            _build_teammate_obs_single(
                state,
                agent_idx=agent_idx,
                sight_1a=sight_1a,
                obs_pos=obs_pos,
                dist_sq_a=dist_sq_a,
                fwd_xy=fwd_xy,
                right_xy=right_xy,
            ),
            jnp.zeros((batch_size, ENEMY_LIGHT_SPOT_DIM), dtype=jnp.float32),
            cooking_obs,
        )
    )
    if not l0_only and ord_stock_obs is not None and c4_active_obs is not None:
        parts.extend(
            (ord_stock_obs, c4_active_obs, _build_macro_obs_single(state, config, tables, agent_idx=agent_idx))
        )

    obs = jnp.concatenate(parts, axis=-1)
    obs = jnp.where(agents.active_mask[:, agent_idx : agent_idx + 1], obs, jnp.float32(0.0))
    return jnp.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).astype(jnp.float32)


def _sample_aim_obs_noise_deg_slice(
    state: SimState,
    config: SimConfig,
    *,
    start_agent: int,
    stop_agent: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample deterministic per-tick Gaussian aim-center & horizon pitch noise for agents ``[start_agent:stop_agent]``.

    Preserves bit-exact parity with ``_sample_aim_obs_noise_deg(state, config)[...][:, start_agent:stop_agent]``.
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    num_slice = stop_agent - start_agent
    sl = slice(start_agent, stop_agent)

    vel_xy = agents.vel[:, sl, :2].astype(jnp.float32)
    horiz_speed = jnp.sqrt(jnp.maximum(jnp.sum(vel_xy * vel_xy, axis=-1), jnp.float32(0.0)))
    move_frac = jnp.clip(
        horiz_speed / jnp.float32(AIM_OBS_NOISE_MOVE_SPEED_REF),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )

    if state.gear is not None:
        laser_active = state.gear.has_laser[:, sl].astype(jnp.bool_) & state.gear.laser_on[:, sl].astype(jnp.bool_)
    else:
        laser_active = jnp.zeros((batch_size, num_slice), dtype=jnp.bool_)

    hip_bare_std = jnp.float32(AIM_OBS_NOISE_HIP_BASE_DEG) + jnp.float32(AIM_OBS_NOISE_HIP_MOVE_DEG) * move_frac
    hip_laser_std = jnp.float32(AIM_OBS_NOISE_LASER_BASE_DEG) + jnp.float32(AIM_OBS_NOISE_LASER_MOVE_DEG) * move_frac
    hip_std = jnp.where(laser_active, hip_laser_std, hip_bare_std)
    ads_std = jnp.float32(AIM_OBS_NOISE_ADS_BASE_DEG) + jnp.float32(AIM_OBS_NOISE_ADS_MOVE_DEG) * move_frac
    sights_blend = jnp.clip(agents.weapon.sights_up[:, sl].astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0))

    scale = jnp.float32(config.aim_obs_noise_scale)
    aim_std_deg = (hip_std + sights_blend * (ads_std - hip_std)) * scale
    self_pitch_std_deg = jnp.float32(AIM_OBS_NOISE_SELF_PITCH_DEG) * scale

    def _sample_lane(lane_key: jax.Array, lane_tick: jax.Array) -> jax.Array:
        k_obs = jax.random.fold_in(jax.random.fold_in(lane_key, jnp.int32(_AIM_OBS_NOISE_KEY_SALT)), lane_tick)
        return jax.random.normal(k_obs, (num_agents, 3), dtype=jnp.float32)[start_agent:stop_agent]

    z = jax.vmap(_sample_lane)(state.rng_key, state.tick.astype(jnp.int32))
    yaw_noise_deg = z[..., 0] * aim_std_deg
    pitch_noise_deg = z[..., 1] * aim_std_deg
    self_pitch_noise_deg = z[..., 2] * self_pitch_std_deg
    return yaw_noise_deg, pitch_noise_deg, self_pitch_noise_deg


def _sample_enemy_weapon_dropout_mask_slice(
    state: SimState,
    *,
    start_agent: int,
    stop_agent: int,
    num_slots: int,
    prob: float,
) -> jax.Array:
    """Sample deterministic ``bool[B, K, S]`` weapon-blanking mask matching ``[B, A, S][:, start:stop, :]``."""
    num_agents = int(state.agents.alive.shape[1])

    def _sample_lane(lane_key: jax.Array, lane_tick: jax.Array) -> jax.Array:
        k_drop = jax.random.fold_in(
            jax.random.fold_in(lane_key, jnp.int32(_ENEMY_WEAPON_DROPOUT_KEY_SALT)),
            lane_tick,
        )
        return jax.random.uniform(k_drop, (num_agents, num_slots), dtype=jnp.float32)[
            start_agent:stop_agent
        ] < jnp.float32(prob)

    return jax.vmap(_sample_lane)(state.rng_key, state.tick.astype(jnp.int32))


def _build_visible_enemy_obs_slice(
    state: SimState,
    *,
    start_agent: int,
    stop_agent: int,
    sight_ka: jax.Array,
    enemy_pair_ka: jax.Array,
    obs_pos: jax.Array,
    dist_sq_ka: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
    tables: SimStaticTables | None = None,
    yaw_noise_deg: jax.Array | None = None,
    pitch_noise_deg: jax.Array | None = None,
    enemy_yaw_known: jax.Array | None = None,
    weapon_unknown_prob: float = 0.0,
) -> jax.Array:
    """Build flattened ``float32[B, K, ENEMY_SET_DIM]`` padded enemy-set block for observers ``[start:stop]``."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    num_slice = stop_agent - start_agent
    sl = slice(start_agent, stop_agent)

    vis_enemy = sight_ka & enemy_pair_ka
    masked_d2 = jnp.where(vis_enemy, dist_sq_ka, jnp.float32(jnp.inf))
    order = jnp.argsort(masked_d2, axis=-1).astype(jnp.int32)

    k_take = min(ENEMY_SET_K, num_agents)
    top_idx = order[..., :k_take]
    present = jnp.take_along_axis(vis_enemy, top_idx, axis=-1)

    pos_bc = jnp.broadcast_to(agents.pos[:, None, :, :].astype(jnp.float32), (batch_size, num_slice, num_agents, 3))
    target_pos = jnp.take_along_axis(pos_bc, top_idx[..., None], axis=2)
    stance_i_bc = jnp.broadcast_to(agents.stance[:, None, :], (batch_size, num_slice, num_agents))
    target_stance_i = jnp.take_along_axis(stance_i_bc, top_idx, axis=2)
    self_eye_z = obs_pos[:, :, 2] + agent_eye_heights(agents)[:, sl]
    rel_diff = (
        (target_pos - obs_pos[:, :, None, :])
        .at[..., 2]
        .set((target_pos[..., 2] + stance_chest_heights(target_stance_i)) - self_eye_z[:, :, None])
    )
    dir_fwd, dir_right, dir_up, dist, dist_xy = _ego_dir_and_dist(
        rel_diff,
        fwd_xy[:, :, None, :],
        right_xy[:, :, None, :],
    )

    dist_norm = jnp.tanh(dist / jnp.float32(ENEMY_DIST_SCALE))
    raw_yaw_err = jnp.rad2deg(jnp.arctan2(rel_diff[..., 1], rel_diff[..., 0])) - agents.yaw[:, sl, None].astype(
        jnp.float32
    )
    if yaw_noise_deg is not None:
        raw_yaw_err = raw_yaw_err + yaw_noise_deg[:, :, None].astype(jnp.float32)
    yaw_err_norm = wrap_yaw(raw_yaw_err) / jnp.float32(180.0)

    raw_pitch_err = jnp.rad2deg(jnp.arctan2(rel_diff[..., 2], jnp.maximum(dist_xy, jnp.float32(1e-4)))) - agents.pitch[
        :, sl, None
    ].astype(jnp.float32)
    if pitch_noise_deg is not None:
        raw_pitch_err = raw_pitch_err + pitch_noise_deg[:, :, None].astype(jnp.float32)
    pitch_err_norm = jnp.clip(raw_pitch_err / jnp.float32(90.0), jnp.float32(-1.0), jnp.float32(1.0))

    stance_norm = target_stance_i.astype(jnp.float32) / jnp.float32(2.0)

    enemy_yaw_bc = jnp.broadcast_to(agents.yaw[:, None, :].astype(jnp.float32), (batch_size, num_slice, num_agents))
    enemy_yaw_rad = jnp.deg2rad(jnp.take_along_axis(enemy_yaw_bc, top_idx, axis=2))
    has_xy, safe_xy = dist_xy > jnp.float32(1e-4), jnp.maximum(dist_xy, jnp.float32(1e-4))
    dir_e2m_x = jnp.where(has_xy, -rel_diff[..., 0] / safe_xy, jnp.float32(0.0))
    dir_e2m_y = jnp.where(has_xy, -rel_diff[..., 1] / safe_xy, jnp.float32(0.0))
    facing_me_cos = jnp.clip(
        jnp.cos(enemy_yaw_rad) * dir_e2m_x + jnp.sin(enemy_yaw_rad) * dir_e2m_y,
        jnp.float32(-1.0),
        jnp.float32(1.0),
    )
    if enemy_yaw_known is not None:
        yaw_known_bc = jnp.broadcast_to(
            enemy_yaw_known[:, None, :].astype(jnp.bool_), (batch_size, num_slice, num_agents)
        )
        facing_me_cos = jnp.where(jnp.take_along_axis(yaw_known_bc, top_idx, axis=2), facing_me_cos, jnp.float32(0.0))

    weapon_known_ba, weapon_props_ba = agent_enemy_weapon_props(state, tables)
    known_bc = jnp.broadcast_to(weapon_known_ba[:, None, :], (batch_size, num_slice, num_agents))
    props_bc = jnp.broadcast_to(
        weapon_props_ba[:, None, :, :], (batch_size, num_slice, num_agents, ENEMY_WEAPON_PROP_DIM)
    )
    weapon_known = jnp.take_along_axis(known_bc, top_idx, axis=2) & present
    weapon_props = jnp.take_along_axis(props_bc, top_idx[..., None], axis=2)
    if weapon_unknown_prob > 0.0:
        weapon_known = weapon_known & (
            ~_sample_enemy_weapon_dropout_mask_slice(
                state, start_agent=start_agent, stop_agent=stop_agent, num_slots=k_take, prob=weapon_unknown_prob
            )
        )
    weapon_props = jnp.where(weapon_known[..., None], weapon_props, jnp.float32(0.0))

    geom_feats = jnp.stack(
        [
            present.astype(jnp.float32),
            dir_fwd,
            dir_right,
            dir_up,
            dist_norm,
            yaw_err_norm,
            pitch_err_norm,
            stance_norm,
            facing_me_cos,
            weapon_known.astype(jnp.float32),
        ],
        axis=-1,
    ).astype(jnp.float32)
    slot_feats = jnp.where(
        present[..., None], jnp.concatenate([geom_feats, weapon_props], axis=-1).astype(jnp.float32), jnp.float32(0.0)
    )
    if k_take < ENEMY_SET_K:
        slot_feats = jnp.pad(slot_feats, [(0, 0), (0, 0), (0, ENEMY_SET_K - k_take), (0, 0)])
    return slot_feats.reshape((batch_size, num_slice, ENEMY_SET_DIM))


def _build_hearing_obs_slice(
    state: SimState,
    config: SimConfig,
    *,
    start_agent: int,
    stop_agent: int,
    diff_ka: jax.Array,
    fired: jax.Array | None,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, K, HEARING_OBS_DIM]`` for loudest enemy gunshot and footstep."""
    agents = state.agents
    batch_size = int(agents.alive.shape[0])
    num_slice = stop_agent - start_agent
    sl = slice(start_agent, stop_agent)
    if not config.enable_sound_perception:
        return jnp.zeros((batch_size, num_slice, HEARING_OBS_DIM), dtype=jnp.float32)

    obs_team = agents.team[:, sl]
    is_enemy_active = (
        (obs_team[:, :, None] != agents.team[:, None, :])
        & (obs_team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
        & agents.active_mask[:, None, :]
    )
    hearing_scale = jnp.where(
        state.perception.deaf_ticks[:, sl] > jnp.int16(0),
        jnp.clip(state.perception.deaf_hearing_scale[:, sl].astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(1.0),
    )
    listener_ok = agents.active_mask[:, sl] & agents.alive[:, sl] & (hearing_scale > jnp.float32(0.0))

    dx, dy, dz = diff_ka[..., 0], diff_ka[..., 1], diff_ka[..., 2]
    dist_ka = jnp.sqrt(jnp.maximum(dx * dx + dy * dy + dz * dz, jnp.float32(0.0)))
    dist_xy_ka = jnp.sqrt(jnp.maximum(dx * dx + dy * dy, jnp.float32(0.0)))
    safe_xy, has_xy = jnp.maximum(dist_xy_ka, jnp.float32(1e-4)), dist_xy_ka > jnp.float32(1e-4)
    ux_ka = jnp.where(has_xy, dx / safe_xy, jnp.float32(0.0))
    uy_ka = jnp.where(has_xy, dy / safe_xy, jnp.float32(0.0))
    dir_fwd_ka = ux_ka * fwd_xy[:, :, None, 0] + uy_ka * fwd_xy[:, :, None, 1]
    dir_right_ka = ux_ka * right_xy[:, :, None, 0] + uy_ka * right_xy[:, :, None, 1]

    recent_fire = (agents.weapon.fire_cooldown.astype(jnp.float32) > jnp.float32(0.0)) & (
        agents.weapon.slot != jnp.int8(WEAPON_SLOT_KNIFE)
    )
    if fired is not None:
        fired_mask = jnp.asarray(fired, dtype=jnp.bool_)
        src_shooting = fired_mask | (agents.alive & recent_fire)
    else:
        src_shooting = agents.alive & recent_fire
    shot_max_per_src = jnp.where(
        agents.weapon.suppressed_weapon,
        jnp.float32(GUNSHOT_MAX_DIST * GUNSHOT_SUPPRESSED_SCALE),
        jnp.float32(GUNSHOT_MAX_DIST),
    )
    shot_raw = jnp.clip(
        jnp.float32(1.0)
        - dist_ka / jnp.maximum(shot_max_per_src[:, None, :] * hearing_scale[:, :, None], jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    shot_valid = is_enemy_active & src_shooting[:, None, :] & listener_ok[:, :, None]
    shot_intensity_ka = jnp.where(shot_valid, shot_raw, jnp.float32(0.0))
    loudest_shot = jnp.argmax(shot_intensity_ka, axis=-1).astype(jnp.int32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    k_idx = jnp.arange(num_slice, dtype=jnp.int32)[None, :]
    shot_int = shot_intensity_ka[b_idx, k_idx, loudest_shot]
    has_shot = shot_int > jnp.float32(0.0)
    shot_fwd = jnp.where(has_shot, dir_fwd_ka[b_idx, k_idx, loudest_shot], jnp.float32(0.0))
    shot_right = jnp.where(has_shot, dir_right_ka[b_idx, k_idx, loudest_shot], jnp.float32(0.0))

    vel_xy = agents.vel[..., :2].astype(jnp.float32)
    horiz_speed = jnp.sqrt(jnp.maximum(jnp.sum(vel_xy * vel_xy, axis=-1), jnp.float32(0.0)))
    src_stepping = agents.alive & agents.on_ground & (horiz_speed > jnp.float32(FOOTSTEP_MIN_SPEED))
    eff_step_max = jnp.float32(FOOTSTEP_MAX_DIST) * hearing_scale[:, :, None]
    step_lin = jnp.clip(
        jnp.float32(1.0) - dist_ka / jnp.maximum(eff_step_max, jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    step_raw = jnp.where(
        dist_ka < eff_step_max,
        jnp.power(jnp.maximum(step_lin, jnp.float32(1e-6)), jnp.float32(FOOTSTEP_ATTEN_EXP)),
        jnp.float32(0.0),
    )
    step_valid = is_enemy_active & src_stepping[:, None, :] & listener_ok[:, :, None]
    step_intensity_ka = jnp.where(step_valid, step_raw, jnp.float32(0.0))
    loudest_step = jnp.argmax(step_intensity_ka, axis=-1).astype(jnp.int32)
    step_int = step_intensity_ka[b_idx, k_idx, loudest_step]
    has_step = step_int > jnp.float32(0.0)
    step_fwd = jnp.where(has_step, dir_fwd_ka[b_idx, k_idx, loudest_step], jnp.float32(0.0))
    step_right = jnp.where(has_step, dir_right_ka[b_idx, k_idx, loudest_step], jnp.float32(0.0))

    return jnp.stack(
        [shot_fwd, shot_right, shot_int, step_fwd, step_right, step_int],
        axis=-1,
    ).astype(jnp.float32)


def _build_weapon_obs_slice(
    state: SimState,
    tables: SimStaticTables | None,
    *,
    start_agent: int,
    stop_agent: int,
) -> jax.Array:
    """Build ``float32[B, K, WEAPON_OBS_DIM]`` normalized weapon stat features for agents ``[start:stop]``."""
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    num_weapons = int(wt.clip_size.shape[0])
    raw_wid = state.agents.weapon.weapon_id[:, start_agent:stop_agent].astype(jnp.int32)
    has_weapon = (raw_wid >= 0) & (raw_wid < num_weapons)
    wid = jnp.clip(raw_wid, 0, max(0, num_weapons - 1))
    feats = jnp.stack(
        [
            wt.base_damage[wid].astype(jnp.float32) / jnp.float32(100.0),
            wt.fire_interval[wid].astype(jnp.float32),
            wt.clip_size[wid].astype(jnp.float32) / jnp.float32(100.0),
            wt.reload_time_tactical[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.reload_time_dry[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.spread_hip[wid].astype(jnp.float32) * jnp.float32(10.0),
            wt.spread_ads[wid].astype(jnp.float32) * jnp.float32(100.0),
            wt.recoil_pitch_per_shot[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.falloff_start[wid].astype(jnp.float32) / jnp.float32(2500.0),
            wt.falloff_end[wid].astype(jnp.float32) / jnp.float32(5000.0),
        ],
        axis=-1,
    ).astype(jnp.float32)
    return jnp.where(has_weapon[..., None], feats, jnp.float32(0.0))


def _build_teammate_obs_slice(
    state: SimState,
    *,
    start_agent: int,
    stop_agent: int,
    sight_ka: jax.Array,
    obs_pos: jax.Array,
    dist_sq_ka: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, K, TEAMMATE_OBS_DIM]`` team status and nearest-3 visible teammates."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    num_slice = stop_agent - start_agent
    obs_team = agents.team[:, start_agent:stop_agent]

    same_team = (
        (obs_team[:, :, None] == agents.team[:, None, :])
        & (obs_team[:, :, None] != TEAM_NONE)
        & agents.active_mask[:, None, :]
    )
    own_team_total = jnp.sum(same_team.astype(jnp.float32), axis=-1)
    own_team_alive = jnp.sum((same_team & agents.alive[:, None, :]).astype(jnp.float32), axis=-1)
    own_team_alive_frac = jnp.clip(
        own_team_alive / jnp.maximum(own_team_total, jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )

    obs_indices = jnp.arange(start_agent, stop_agent, dtype=jnp.int32)[:, None]
    all_indices = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    not_self = (obs_indices != all_indices)[None, :, :]
    ally_pair = same_team & not_self & agents.alive[:, None, :]
    vis_ally = sight_ka & ally_pair
    vis_allies = jnp.sum(vis_ally.astype(jnp.float32), axis=-1)
    vis_allies_count_norm = jnp.tanh(vis_allies / jnp.float32(ENEMY_COUNT_TANH_SCALE))

    masked_d2 = jnp.where(vis_ally, dist_sq_ka, jnp.float32(jnp.inf))
    order = jnp.argsort(masked_d2, axis=-1).astype(jnp.int32)

    k_take = min(TEAMMATE_OBS_K, num_agents)
    top_idx = order[..., :k_take]
    present = jnp.take_along_axis(vis_ally, top_idx, axis=-1)

    pos_bc = jnp.broadcast_to(agents.pos[:, None, :, :].astype(jnp.float32), (batch_size, num_slice, num_agents, 3))
    target_pos = jnp.take_along_axis(pos_bc, top_idx[..., None], axis=2)
    rel_diff = target_pos - obs_pos[:, :, None, :]
    dir_fwd, dir_right, dir_up, dist, _ = _ego_dir_and_dist(rel_diff, fwd_xy[:, :, None, :], right_xy[:, :, None, :])
    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))
    dist_norm = jnp.clip(dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))

    stance_bc = jnp.broadcast_to(agents.stance[:, None, :].astype(jnp.float32), (batch_size, num_slice, num_agents))
    target_stance = jnp.take_along_axis(stance_bc, top_idx, axis=2)
    stance_norm = target_stance / jnp.float32(2.0)

    slot_feats = jnp.stack(
        [present.astype(jnp.float32), dir_fwd, dir_right, dir_up, dist_norm, stance_norm],
        axis=-1,
    ).astype(jnp.float32)
    slot_feats = jnp.where(present[..., None], slot_feats, jnp.float32(0.0))
    if k_take < TEAMMATE_OBS_K:
        slot_feats = jnp.pad(slot_feats, [(0, 0), (0, 0), (0, TEAMMATE_OBS_K - k_take), (0, 0)])
    slot_flat = slot_feats.reshape((batch_size, num_slice, TEAMMATE_OBS_K * 6))
    return jnp.concatenate(
        [own_team_alive_frac[..., None], vis_allies_count_norm[..., None], slot_flat],
        axis=-1,
    ).astype(jnp.float32)


def _weapon_posture_obs_features_slice(
    state: SimState,
    tables: SimStaticTables | None,
    *,
    start_agent: int,
    stop_agent: int,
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
]:
    """Return weapon slot, reload, readiness, posture-lowering, and siderail scalar features for ``[start:stop]``."""
    agents = state.agents
    batch_size = int(agents.alive.shape[0])
    num_slice = stop_agent - start_agent
    sl = slice(start_agent, stop_agent)

    has_other_slot = agents.weapon.other_slot_weapon_id[:, sl] >= jnp.int32(0)
    other_slot_ammo_norm = jnp.where(
        has_other_slot,
        agents.weapon.other_slot_clip[:, sl].astype(jnp.float32) / jnp.float32(30.0),
        jnp.float32(0.0),
    )
    is_reloading = agents.weapon.reload_kind[:, sl] > jnp.int8(0)
    reload_elapsed_norm = jnp.where(
        is_reloading,
        jnp.clip(
            agents.weapon.reload_elapsed[:, sl].astype(jnp.float32) / jnp.float32(10.0),
            jnp.float32(0.0),
            jnp.float32(1.0),
        ),
        jnp.float32(0.0),
    )
    active_cd = jnp.where(
        agents.weapon.slot[:, sl] == jnp.int8(WEAPON_SLOT_KNIFE),
        agents.weapon.melee_cooldown[:, sl].astype(jnp.float32),
        agents.weapon.fire_cooldown[:, sl].astype(jnp.float32),
    )
    weapon_ready_norm = jnp.where(
        is_reloading,
        jnp.float32(0.0),
        jnp.clip(
            jnp.maximum(agents.weapon.draw_timer[:, sl].astype(jnp.float32), active_cd) / jnp.float32(3.0),
            jnp.float32(0.0),
            jnp.float32(1.0),
        ),
    )

    stance_k = agents.stance[:, sl]
    is_crawling = (stance_k == STANCE_PRONE) & (
        (agents.motor.crawl_time[:, sl] >= jnp.float32(CRAWL_LOWER_SECONDS))
        | (agents.motor.weapon_ready_timer[:, sl] > jnp.float32(0.0))
    )
    prone_floor_blocked = (stance_k == STANCE_PRONE) & (
        agents.pitch[:, sl].astype(jnp.float32) < jnp.float32(PRONE_FLOOR_BLOCK_PITCH_DEG)
    )
    gun_lowered = (
        (agents.motor.weapon_ready_timer[:, sl] > jnp.float32(0.0))
        | (agents.weapon.draw_timer[:, sl] > jnp.float32(0.0))
        | agents.motor.wall_blocked[:, sl]
        | agents.on_ladder[:, sl]
        | (agents.motor.sprint_time[:, sl] > jnp.float32(0.0))
        | (~agents.on_ground[:, sl])
        | is_crawling
        | prone_floor_blocked
    )
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    num_weapons = int(wt.clip_size.shape[0])
    wid = jnp.clip(agents.weapon.weapon_id[:, sl].astype(jnp.int32), 0, max(0, num_weapons - 1))
    allow_crawl = (
        jnp.zeros_like(wid, dtype=jnp.bool_)
        if wt.can_reload_crawl is None
        else wt.can_reload_crawl[wid].astype(jnp.bool_)
    )
    crawl_blocks_reload = is_crawling & (~allow_crawl)

    if state.gear is not None:
        has_light = state.gear.has_light[:, sl].astype(jnp.float32)
        has_laser = state.gear.has_laser[:, sl].astype(jnp.float32)
        siderail_on = (state.gear.light_on[:, sl] | state.gear.laser_on[:, sl]).astype(jnp.float32)
    else:
        has_light = jnp.zeros((batch_size, num_slice), dtype=jnp.float32)
        has_laser = jnp.zeros((batch_size, num_slice), dtype=jnp.float32)
        siderail_on = jnp.zeros((batch_size, num_slice), dtype=jnp.float32)

    return (
        has_other_slot,
        other_slot_ammo_norm,
        is_reloading,
        reload_elapsed_norm,
        weapon_ready_norm,
        gun_lowered,
        crawl_blocks_reload,
        has_light,
        has_laser,
        siderail_on,
    )


def _build_macro_obs_slice(
    state: SimState,
    config: SimConfig,
    tables: SimStaticTables | None,
    *,
    start_agent: int,
    stop_agent: int,
) -> jax.Array:
    """Build ``float32[B, K, MACRO_OBS_DIM]`` trailing team/objective/round channels for ``[start:stop]``."""
    agents = state.agents
    obj = state.objectives
    batch_size = int(agents.alive.shape[0])
    num_slice = stop_agent - start_agent
    sl = slice(start_agent, stop_agent)
    obs_team = agents.team[:, sl]
    team_code = jnp.where(
        obs_team == TEAM_SECURITY,
        jnp.float32(1.0),
        jnp.where(obs_team == TEAM_INSURGENT, jnp.float32(-1.0), jnp.float32(0.0)),
    )
    in_capture_zone, objective_contested, is_cache_ba = _objective_zone_obs_flags(state, tables)
    in_cap_k = in_capture_zone[:, sl]
    contested_k = objective_contested[:, sl]
    is_cache_k = is_cache_ba[:, sl]
    stage_bc = jnp.broadcast_to(obj.stage.astype(jnp.float32)[:, None], (batch_size, num_slice))
    cap_bc = jnp.broadcast_to(obj.capture_progress[:, None], (batch_size, num_slice))
    cache_bc = jnp.where(
        is_cache_k,
        jnp.broadcast_to(
            (obj.cache_health / jnp.float32(DEFAULT_INITIAL_CACHE_HEALTH))[:, None],
            (batch_size, num_slice),
        ),
        jnp.float32(0.0),
    )
    ctr_bc = jnp.broadcast_to(obj.counterattack.astype(jnp.float32)[:, None], (batch_size, num_slice))
    clock_sec = obj.counter_ticks.astype(jnp.float32) * jnp.float32(config.dt)
    round_time_rem = jnp.where(
        ~obj.counterattack,
        jnp.clip(clock_sec / jnp.float32(900.0), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    ctr_time_rem = jnp.where(
        obj.counterattack,
        jnp.clip(clock_sec / jnp.float32(120.0), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    round_time_rem_bc = jnp.broadcast_to(round_time_rem[:, None], (batch_size, num_slice))
    ctr_time_rem_bc = jnp.broadcast_to(ctr_time_rem[:, None], (batch_size, num_slice))
    return jnp.stack(
        [
            team_code,
            stage_bc,
            cap_bc,
            cache_bc,
            ctr_bc,
            round_time_rem_bc,
            ctr_time_rem_bc,
            in_cap_k.astype(jnp.float32),
            contested_k.astype(jnp.float32),
            is_cache_k.astype(jnp.float32),
        ],
        axis=-1,
    ).astype(jnp.float32)


def _build_cooking_and_ordnance_obs_slice(
    state: SimState,
    config: SimConfig,
    tables: SimStaticTables | None,
    *,
    start_agent: int,
    stop_agent: int,
    l0_only: bool,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Build ``(cooking_obs[B, K, 2], ord_stock_obs[B, K, 7] | None, c4_active_obs[B, K, 1] | None)``."""
    agents = state.agents
    sl = slice(start_agent, stop_agent)
    et = (
        tables.explosive_tables
        if (tables is not None and isinstance(tables.explosive_tables, ExplosivesTables))
        else default_explosives_tables()
    )
    fuse_max_idx = max(int(et.fuse_ticks.shape[0]) - 1, 0)
    ck_k = agents.cooking_kind[:, sl]
    safe_ck = jnp.clip(ck_k.astype(jnp.int32), 0, fuse_max_idx)
    max_cook_fuse = jnp.maximum(et.fuse_ticks[safe_ck].astype(jnp.float32), jnp.float32(1.0))
    rem_cook_fuse = cooking_remaining_fuse_ticks(agents, et, config.dt)[:, sl].astype(jnp.float32)
    is_cooking = ck_k > jnp.int8(ORD_NONE)
    cooking_obs = jnp.stack(
        [
            is_cooking.astype(jnp.float32),
            jnp.where(
                is_cooking,
                jnp.clip(rem_cook_fuse / max_cook_fuse, jnp.float32(0.0), jnp.float32(1.0)),
                jnp.float32(0.0),
            ),
        ],
        axis=-1,
    ).astype(jnp.float32)
    if l0_only:
        return cooking_obs, None, None

    ord_stock = agent_ordnance_stock(agents, state.pickups)[:, sl, 2:NUM_ORD_KINDS].astype(jnp.float32)
    ord_limits = jnp.asarray(
        [max(DEFAULT_GRENADE_CARRY_LIMITS[k], 1) for k in range(2, NUM_ORD_KINDS)],
        dtype=jnp.float32,
    )
    ord_stock_obs = jnp.clip(ord_stock / ord_limits[None, None, :], jnp.float32(0.0), jnp.float32(1.0))
    c4_active_obs = has_active_own_c4(agents, state.world, max_range=C4_DETONATE_MAX_RANGE)[:, sl].astype(jnp.float32)[
        ..., None
    ]
    return cooking_obs, ord_stock_obs, c4_active_obs


def _build_obs_agents_pallas_dispatch(
    state: SimState,
    config: SimConfig,
    *,
    start_agent: int,
    stop_agent: int,
    width: int,
    l0_only: bool,
    tables: SimStaticTables | None,
    fired: jax.Array | None,
    enemy_yaw_known: jax.Array | None,
    use_cuda_ffi: bool = False,
    pallas_interpret: bool = False,
) -> jax.Array:
    """Prepare static/RNG buffers and run the fused CUDA FFI or Pallas-Triton kernel for ``build_obs_agents``."""
    num_agents = int(state.agents.alive.shape[1])
    weapon_obs_table, enemy_prop_table_with_knife, first_rocket_idx = _build_pallas_weapon_tables(tables)
    aim_noise = (
        _sample_aim_obs_noise_deg_slice(state, config, start_agent=start_agent, stop_agent=stop_agent)
        if config.aim_obs_noise_scale > 0.0
        else None
    )
    k_take = min(ENEMY_SET_K, num_agents)
    weapon_dropout = (
        _sample_enemy_weapon_dropout_mask_slice(
            state,
            start_agent=start_agent,
            stop_agent=stop_agent,
            num_slots=k_take,
            prob=config.enemy_weapon_unknown_prob,
        )
        if config.enemy_weapon_unknown_prob > 0.0 and k_take > 0
        else None
    )
    if use_cuda_ffi:
        return build_obs_agents_cuda(
            state,
            config,
            start_agent=start_agent,
            stop_agent=stop_agent,
            obs_width=width,
            l0_only=l0_only,
            tables=tables,
            fired=fired,
            enemy_yaw_known=enemy_yaw_known,
            weapon_obs_table=weapon_obs_table,
            enemy_prop_table_with_knife=enemy_prop_table_with_knife,
            first_rocket_idx=first_rocket_idx,
            aim_noise=aim_noise,
            weapon_dropout=weapon_dropout,
        )
    return build_obs_agents_pallas(
        state,
        config,
        start_agent=start_agent,
        stop_agent=stop_agent,
        obs_width=width,
        l0_only=l0_only,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        weapon_obs_table=weapon_obs_table,
        enemy_prop_table_with_knife=enemy_prop_table_with_knife,
        first_rocket_idx=first_rocket_idx,
        aim_noise=aim_noise,
        weapon_dropout=weapon_dropout,
        interpret=pallas_interpret,
    )


def build_obs_agents(
    state: SimState,
    config: SimConfig,
    *,
    start_agent: int = 0,
    stop_agent: int | None = None,
    max_ticks: int | jax.Array,
    tables: SimStaticTables | None = None,
    fired: jax.Array | None = None,
    enemy_yaw_known: jax.Array | None = None,
    l0_only: bool = False,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> jax.Array:
    """Build ``float32[B, K, obs_dim]`` (or ``l0_obs_dim``) observations for agents ``[start_agent:stop_agent]``.

    Avoids ``[B, A, A]`` pairwise work over non-controlled agents by computing only ``[B, K, A]``
    relations (or dispatching to the fused 2D-grid CUDA FFI / Pallas-Triton kernel on GPU).
    Bit-exact with ``build_obs(state, config, ..., l0_only=l0_only)[:, start_agent:stop_agent, :]``.
    """
    del max_ticks
    agents, perc = state.agents, state.perception
    batch_size, num_agents = agents.alive.shape
    end_agent = num_agents if stop_agent is None else stop_agent
    if start_agent < 0 or end_agent < start_agent or end_agent > num_agents:
        raise ValueError(f"Agent slice [{start_agent}, {end_agent}) out of bounds for num_agents={num_agents}")
    num_slice = end_agent - start_agent
    width = l0_obs_dim(config.caps) if l0_only else obs_dim(config.caps)
    if num_slice == 0:
        return jnp.zeros((batch_size, 0, width), dtype=jnp.float32)

    use_cuda_ffi = _resolve_obs_use_cuda_ffi(
        state,
        config,
        start_agent=start_agent,
        stop_agent=end_agent,
        tables=tables,
        use_pallas=use_pallas,
        pallas_interpret=pallas_interpret,
    )
    if use_cuda_ffi or resolve_obs_single_use_pallas(use_pallas=use_pallas, pallas_interpret=pallas_interpret):
        return _build_obs_agents_pallas_dispatch(
            state,
            config,
            start_agent=start_agent,
            stop_agent=end_agent,
            width=width,
            l0_only=l0_only,
            tables=tables,
            fired=fired,
            enemy_yaw_known=enemy_yaw_known,
            use_cuda_ffi=use_cuda_ffi,
            pallas_interpret=pallas_interpret,
        )

    sl = slice(start_agent, end_agent)
    yaw_rad = jnp.deg2rad(agents.yaw[:, sl].astype(jnp.float32))
    sin_yaw, cos_yaw = jnp.sin(yaw_rad), jnp.cos(yaw_rad)
    fwd_xy, right_xy = jnp.stack([cos_yaw, sin_yaw], axis=-1), jnp.stack([sin_yaw, -cos_yaw], axis=-1)

    vel_xy = agents.vel[:, sl, :2].astype(jnp.float32)
    vel_fwd = jnp.clip(jnp.sum(vel_xy * fwd_xy, axis=-1) / jnp.float32(300.0), jnp.float32(-1.0), jnp.float32(1.0))
    vel_right = jnp.clip(jnp.sum(vel_xy * right_xy, axis=-1) / jnp.float32(300.0), jnp.float32(-1.0), jnp.float32(1.0))
    vel_up = jnp.clip(
        agents.vel[:, sl, 2].astype(jnp.float32) / jnp.float32(300.0), jnp.float32(-2.0), jnp.float32(2.0)
    )
    stam_denom = jnp.maximum(agents.motor.stamina_max[:, sl], jnp.float32(1.0))

    obs_team = agents.team[:, sl]
    enemy_pair_ka = (
        (obs_team[:, :, None] != agents.team[:, None, :])
        & (obs_team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
        & agents.active_mask[:, None, :]
        & agents.alive[:, None, :]
    )
    sight_ka = perc.sight_matrix[:, sl, :]
    vis_enemies_count_norm = jnp.tanh(
        jnp.sum((sight_ka & enemy_pair_ka).astype(jnp.float32), axis=-1) / jnp.float32(ENEMY_COUNT_TANH_SCALE)
    )

    (
        has_other_slot,
        other_slot_ammo_norm,
        is_reloading,
        reload_elapsed_norm,
        weapon_ready_norm,
        gun_lowered,
        crawl_blocks_reload,
        has_light,
        has_laser,
        siderail_on,
    ) = _weapon_posture_obs_features_slice(state, tables, start_agent=start_agent, stop_agent=end_agent)

    if config.aim_obs_noise_scale > 0.0:
        yaw_noise_deg, pitch_noise_deg, self_pitch_noise_deg = _sample_aim_obs_noise_deg_slice(
            state, config, start_agent=start_agent, stop_agent=end_agent
        )
        self_pitch_obs = jnp.clip(
            agents.pitch[:, sl].astype(jnp.float32) + self_pitch_noise_deg,
            jnp.float32(-MAX_VIEW_PITCH),
            jnp.float32(MAX_VIEW_PITCH),
        ) / jnp.float32(90.0)
    else:
        yaw_noise_deg, pitch_noise_deg = None, None
        self_pitch_obs = agents.pitch[:, sl] / jnp.float32(90.0)

    frag_limit = jnp.float32(max(DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG], 1))
    scalars = jnp.stack(
        [
            vel_fwd,
            vel_right,
            vel_up,
            sin_yaw,
            cos_yaw,
            self_pitch_obs,
            agents.stance[:, sl].astype(jnp.float32) / jnp.float32(2.0),
            agents.health[:, sl] / jnp.float32(FULL_HEALTH),
            agents.alive[:, sl].astype(jnp.float32),
            agents.stamina[:, sl] / stam_denom,
            agents.on_ground[:, sl].astype(jnp.float32),
            agents.on_ladder[:, sl].astype(jnp.float32),
            (agents.motor.stance_timer[:, sl] > jnp.float32(0.0)).astype(jnp.float32),
            agents.active_mask[:, sl].astype(jnp.float32),
            agents.motor.lean[:, sl],
            agents.motor.crouch_frac[:, sl],
            agents.weapon.sights_up[:, sl],
            agents.weapon.ammo_in_clip[:, sl].astype(jnp.float32) / jnp.float32(30.0),
            agents.weapon.ammo_reserve[:, sl].astype(jnp.float32) / jnp.float32(120.0),
            (agents.weapon.ammo_in_clip[:, sl] <= jnp.int16(0)).astype(jnp.float32),
            jnp.clip(
                agents.weapon.slot[:, sl].astype(jnp.float32) / jnp.float32(WEAPON_SLOT_KNIFE),
                jnp.float32(0.0),
                jnp.float32(1.0),
            ),
            has_other_slot.astype(jnp.float32),
            other_slot_ammo_norm,
            is_reloading.astype(jnp.float32),
            reload_elapsed_norm,
            weapon_ready_norm,
            gun_lowered.astype(jnp.float32),
            crawl_blocks_reload.astype(jnp.float32),
            has_light,
            has_laser,
            siderail_on,
            (perc.blind_ticks[:, sl] > 0).astype(jnp.float32),
            (perc.deaf_ticks[:, sl] > 0).astype(jnp.float32),
            perc.suppression[:, sl] / jnp.float32(MAX_LEVEL),
            vis_enemies_count_norm,
            jnp.clip(agents.frag_stock[:, sl].astype(jnp.float32) / frag_limit, jnp.float32(0.0), jnp.float32(1.0)),
            jnp.clip(
                agents.throw_busy_timer[:, sl].astype(jnp.float32) / jnp.float32(DEFAULT_THROW_BUSY_SECONDS),
                jnp.float32(0.0),
                jnp.float32(1.0),
            ),
        ],
        axis=-1,
    ).astype(jnp.float32)

    obs_pos = agents.pos[:, sl, :].astype(jnp.float32)
    diff_ka = agents.pos[:, None, :, :].astype(jnp.float32) - obs_pos[:, :, None, :]
    dist_sq_ka = jnp.sum(diff_ka * diff_ka, axis=-1)

    parts = [scalars]
    if config.caps.rays > 0:
        rays_flat = perc.ray_ring[:, sl, :].reshape(batch_size, num_slice, config.caps.rays * 3).astype(jnp.float32)
        parts.append(rays_flat)

    cooking_obs, ord_stock_obs, c4_active_obs = _build_cooking_and_ordnance_obs_slice(
        state, config, tables, start_agent=start_agent, stop_agent=end_agent, l0_only=l0_only
    )
    parts.extend(
        (
            _build_visible_enemy_obs_slice(
                state,
                start_agent=start_agent,
                stop_agent=end_agent,
                sight_ka=sight_ka,
                enemy_pair_ka=enemy_pair_ka,
                obs_pos=obs_pos,
                dist_sq_ka=dist_sq_ka,
                fwd_xy=fwd_xy,
                right_xy=right_xy,
                tables=tables,
                yaw_noise_deg=yaw_noise_deg,
                pitch_noise_deg=pitch_noise_deg,
                enemy_yaw_known=enemy_yaw_known,
                weapon_unknown_prob=config.enemy_weapon_unknown_prob,
            ),
            _build_objective_waypoint_obs_slice(
                state,
                tables,
                start_agent=start_agent,
                stop_agent=end_agent,
                fwd_xy=fwd_xy,
                right_xy=right_xy,
            ),
            _build_hearing_obs_slice(
                state,
                config,
                start_agent=start_agent,
                stop_agent=end_agent,
                diff_ka=diff_ka,
                fired=fired,
                fwd_xy=fwd_xy,
                right_xy=right_xy,
            ),
            _build_weapon_obs_slice(state, tables, start_agent=start_agent, stop_agent=end_agent),
            _build_teammate_obs_slice(
                state,
                start_agent=start_agent,
                stop_agent=end_agent,
                sight_ka=sight_ka,
                obs_pos=obs_pos,
                dist_sq_ka=dist_sq_ka,
                fwd_xy=fwd_xy,
                right_xy=right_xy,
            ),
            jnp.zeros((batch_size, num_slice, ENEMY_LIGHT_SPOT_DIM), dtype=jnp.float32),
            cooking_obs,
        )
    )
    if not l0_only and ord_stock_obs is not None and c4_active_obs is not None:
        parts.extend(
            (
                ord_stock_obs,
                c4_active_obs,
                _build_macro_obs_slice(state, config, tables, start_agent=start_agent, stop_agent=end_agent),
            )
        )

    obs = jnp.concatenate(parts, axis=-1)
    obs = jnp.where(agents.active_mask[:, sl, None], obs, jnp.float32(0.0))
    return jnp.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).astype(jnp.float32)


__all__ = [
    "AIM_OBS_NOISE_ADS_BASE_DEG",
    "AIM_OBS_NOISE_ADS_MOVE_DEG",
    "AIM_OBS_NOISE_HIP_BASE_DEG",
    "AIM_OBS_NOISE_HIP_MOVE_DEG",
    "AIM_OBS_NOISE_LASER_BASE_DEG",
    "AIM_OBS_NOISE_LASER_MOVE_DEG",
    "AIM_OBS_NOISE_MOVE_SPEED_REF",
    "AIM_OBS_NOISE_SELF_PITCH_DEG",
    "BASE_OBS_DIM",
    "COOKING_OBS_DIM",
    "ENEMY_COUNT_TANH_SCALE",
    "ENEMY_DIST_SCALE",
    "ENEMY_LIGHT_SPOT_DIM",
    "ENEMY_LIGHT_SPOT_K",
    "ENEMY_LIGHT_SPOT_STRIDE",
    "ENEMY_OBS_DIM",
    "ENEMY_SET_DIM",
    "ENEMY_SET_K",
    "ENEMY_SLOT_DIM",
    "ENEMY_WEAPON_PROP_DIM",
    "ENEMY_WEAPON_RANGE_SCALE",
    "FOOTSTEP_ATTEN_EXP",
    "FOOTSTEP_HALF_DIST",
    "FOOTSTEP_MAX_DIST",
    "FOOTSTEP_MIN_SPEED",
    "GUNSHOT_MAX_DIST",
    "GUNSHOT_SUPPRESSED_SCALE",
    "HEARING_OBS_DIM",
    "L0_CONSTANT_FLAG_OBS_INDICES",
    "L1_C4_ACTIVE_OBS_DIM",
    "LEGACY_OBS_LAYOUT_VERSION",
    "LEGACY_V6_OBS_LAYOUT_VERSION",
    "LEGACY_V7_ENEMY_OBS_DIM",
    "LEGACY_V7_OBS_LAYOUT_VERSION",
    "MACRO_OBS_DIM",
    "MAX_VISIBLE_ENEMY_SLOTS",
    "OBJECTIVE_OBS_DIM",
    "OBS_FLAG_MIN_STD",
    "OBS_FRAG_STOCK_IDX",
    "OBS_LAYOUT_VERSION",
    "OBS_RAY_CROUCH_MIN_STD",
    "OBS_THROW_BUSY_IDX",
    "OBS_VIS_ENEMIES_COUNT_IDX",
    "OBS_WEAPON_SLOT_IDX",
    "ORDNANCE_STOCK_OBS_DIM",
    "TACTICAL_OBS_DIM",
    "TEAMMATE_OBS_DIM",
    "TEAMMATE_OBS_K",
    "WEAPON_OBS_COLUMNS",
    "WEAPON_OBS_DIM",
    "agent_enemy_weapon_props",
    "build_obs",
    "build_obs_agents",
    "build_obs_single",
    "build_visible_enemy_set_obs",
    "default_core_obs_min_std",
    "enemy_knife_props",
    "enemy_launcher_props_for_tables",
    "enemy_set_obs_start",
    "enemy_weapon_props_for_tables",
    "l0_obs_dim",
    "obs_dim",
    "slice_l0_obs",
    "v8_count_tanh_to_legacy_norm",
    "v8_enemy_set_to_v7_nearest",
    "v8_obs_to_v7_obs",
]
