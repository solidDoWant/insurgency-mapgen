"""Pure-JAX medic, revive, and healing server-plugin extension for the unified core.

Implements the ``bm2_respawn`` (version ``2.7.2``) medic, fatal-wound, wound-class,
ragdoll-to-body delay, cooperative revive, direct healing, thrown medpack pool, and
free-life respawn mechanics as a branchless, 32-bit ``PluginExtensionSpec``.

This module performs no JAX array allocation at import time, uses strictly 32-bit or
narrower numeric dtypes (``float32``, ``int32``, ``int8``, ``bool``), and contains no
``while_loop``, ``lax.cond``, nested ``jax.jit``, or host callbacks.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._movement_constants import PRONE_EYE_HEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.core.doors import (
    active_breakable_blocks,
    active_door_blocks,
    segment_intersects_aabb,
)
from mapgen.sim.core.extensions import (
    DamageEvent,
    DeathEvent,
    HookContext,
    PluginExtensionSpec,
    SettingsMap,
    SettingValue,
    SpawnEvent,
    TickEvent,
)
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_NONE,
    SimState,
    SimStaticTables,
    valid_mask,
)

MEDIC_PLUGIN_NAME: Final[str] = "bm2_respawn"
MEDIC_PLUGIN_VERSION: Final[str] = "2.7.2"
MAX_MEDPACKS: Final[int] = 8

# Wound severity codes stored in MedicExtState.wound_class.
WOUND_MINOR: Final[int] = 0
WOUND_MODERATE: Final[int] = 1
WOUND_CRITICAL: Final[int] = 2

# Width of the feature vector returned by medic_obs_features.
MEDIC_OBS_DIM: Final[int] = 18

# Floating-point tolerance for accumulated countdown timer expiration checks.
_TIMER_EPS: Final[float] = 1e-5
_OBS_DIST_SCALE: Final[float] = 500.0
_DEFAULT_FIRE_RADIUS: Final[float] = 128.0

_BASE_MEDIC_SETTINGS: Final[dict[str, SettingValue]] = {
    "revive_enabled": True,
    "respawn_fatal_chance": 0.10,
    "respawn_fatal_head_chance": 0.375,
    "respawn_fatal_limb_dmg": 180.0,
    "respawn_fatal_head_dmg": 200.0,
    "respawn_fatal_chest_stomach_dmg": 170.0,
    "respawn_fatal_burn_dmg": 80.0,
    "respawn_fatal_explosive_dmg": 220.0,
    "minor_wound_dmg": 100.0,
    "moderate_wound_dmg": 300.0,
    "minor_revive_time": 4.0,
    "moderate_revive_time": 6.0,
    "critical_revive_time": 8.0,
    "non_medic_revive_time": 10.0,
    "medic_minor_revive_hp": 70.0,
    "medic_moderate_revive_hp": 50.0,
    "medic_critical_revive_hp": 35.0,
    "non_medic_revive_hp": 25.0,
    "heal_amount_medpack": 10.0,
    "heal_amount_paddles": 5.0,
    "non_medic_heal_amt": 3.0,
    "medic_heal_self_max": 80.0,
    "medic_heal_other_max": 100.0,
    "non_medic_heal_self_max": 80.0,
    "non_medic_max_heal_other": 80.0,
    "medpack_health_amount": 500.0,
    "medpack_ttl_sec": 360.0,
    "medpack_radius": 120.0,
    "body_delay_sec": 5.0,
    "free_life_respawn_delay": 5.25,
    "spawn_protection_sec": 2.0,
    "initial_free_lives": 1,
    "revives_per_free_life": 3,
    "revive_range": 75.0,
    "revive_credit_range": 65.0,
    "heal_range": 80.0,
    "heal_tick_sec": 0.5,
    "revive_tick_sec": 1.0,
    "medic_fraction": 0.25,
}

MAIN_MEDIC_SETTINGS: Final[Mapping[str, SettingValue]] = MappingProxyType(dict(_BASE_MEDIC_SETTINGS))
TEST_MEDIC_SETTINGS: Final[Mapping[str, SettingValue]] = MappingProxyType(
    {**_BASE_MEDIC_SETTINGS, "heal_amount_paddles": 10.0}
)


class MedicExtState(NamedTuple):
    """Pure-JAX per-lane mutable state for medic, revive, healing, and free lives.

    All leaves carry leading batch axis ``B`` and strictly 32-bit or narrower dtypes.
    """

    is_medic: jax.Array  # bool[B, A]
    has_body: jax.Array  # bool[B, A]
    body_pos: jax.Array  # float32[B, A, 3]
    body_delay: jax.Array  # float32[B, A]
    is_fatal: jax.Array  # bool[B, A]
    wound_class: jax.Array  # int8[B, A]
    medic_revive_rem: jax.Array  # float32[B, A]
    non_medic_revive_rem: jax.Array  # float32[B, A]
    revive_count: jax.Array  # int32[B, A]
    free_lives: jax.Array  # int32[B, A]
    respawn_timer: jax.Array  # float32[B, A]
    invuln_timer: jax.Array  # float32[B, A]
    heal_tick_accum: jax.Array  # float32[B]
    revive_tick_accum: jax.Array  # float32[B]
    medpack_active: jax.Array  # bool[B, M]
    medpack_pos: jax.Array  # float32[B, M, 3]
    medpack_pool: jax.Array  # float32[B, M]
    medpack_ttl: jax.Array  # float32[B, M]


def _get_float(settings: SettingsMap, key: str) -> float:
    return float(settings.get(key, _BASE_MEDIC_SETTINGS[key]))


def _get_int(settings: SettingsMap, key: str) -> int:
    return int(settings.get(key, _BASE_MEDIC_SETTINGS[key]))


def _get_bool(settings: SettingsMap, key: str) -> bool:
    return bool(settings.get(key, _BASE_MEDIC_SETTINGS[key]))


def _empty_medic_state(batch_size: int, num_agents: int, num_medpacks: int = MAX_MEDPACKS) -> MedicExtState:
    """Allocate a zeroed ``MedicExtState`` with strictly 32-bit or narrower dtypes."""
    return MedicExtState(
        is_medic=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        has_body=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        body_pos=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
        body_delay=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        is_fatal=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        wound_class=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        medic_revive_rem=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        non_medic_revive_rem=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        revive_count=jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        free_lives=jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        respawn_timer=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        invuln_timer=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        heal_tick_accum=jnp.zeros((batch_size,), dtype=jnp.float32),
        revive_tick_accum=jnp.zeros((batch_size,), dtype=jnp.float32),
        medpack_active=jnp.zeros((batch_size, num_medpacks), dtype=jnp.bool_),
        medpack_pos=jnp.zeros((batch_size, num_medpacks, 3), dtype=jnp.float32),
        medpack_pool=jnp.zeros((batch_size, num_medpacks), dtype=jnp.float32),
        medpack_ttl=jnp.zeros((batch_size, num_medpacks), dtype=jnp.float32),
    )


def _assign_medics(team: jax.Array, active_mask: jax.Array, medic_fraction: float) -> jax.Array:
    """Assign medic flags branchlessly per team based on ``medic_fraction``."""
    if medic_fraction <= 0.0:
        return jnp.zeros_like(active_mask, dtype=jnp.bool_)
    num_agents = int(team.shape[1])
    valid = active_mask & (team != jnp.int8(TEAM_NONE))
    same_team = (team[:, :, None] == team[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    idx = jnp.arange(num_agents, dtype=jnp.int32)
    earlier = idx[None, :] < idx[:, None]
    rank_in_team = jnp.sum((same_team & earlier[None, :, :]).astype(jnp.int32), axis=-1)
    team_count = jnp.sum(same_team.astype(jnp.int32), axis=-1)
    quota = jnp.maximum(
        jnp.int32(1),
        jnp.ceil(team_count.astype(jnp.float32) * jnp.float32(medic_fraction)).astype(jnp.int32),
    )
    return valid & (rank_in_team < quota)


def _wound_class_from_damage(damage: jax.Array, minor_max: float, moderate_max: float) -> jax.Array:
    """Map damage magnitude to ``WOUND_MINOR`` (0), ``WOUND_MODERATE`` (1), or ``WOUND_CRITICAL`` (2)."""
    return jnp.where(
        damage <= jnp.float32(minor_max),
        jnp.int8(WOUND_MINOR),
        jnp.where(
            damage <= jnp.float32(moderate_max),
            jnp.int8(WOUND_MODERATE),
            jnp.int8(WOUND_CRITICAL),
        ),
    ).astype(jnp.int8)


def _medic_revive_time_for_class(wound_class: jax.Array, settings: SettingsMap) -> jax.Array:
    """Map ``wound_class`` to the medic revive countdown duration in seconds."""
    t_minor = jnp.float32(_get_float(settings, "minor_revive_time"))
    t_mod = jnp.float32(_get_float(settings, "moderate_revive_time"))
    t_crit = jnp.float32(_get_float(settings, "critical_revive_time"))
    return jnp.where(
        wound_class == jnp.int8(WOUND_MINOR),
        t_minor,
        jnp.where(wound_class == jnp.int8(WOUND_MODERATE), t_mod, t_crit),
    ).astype(jnp.float32)


def _medic_revive_hp_for_class(wound_class: jax.Array, settings: SettingsMap) -> jax.Array:
    """Map ``wound_class`` to post-revive health when revived by a medic."""
    hp_minor = jnp.float32(_get_float(settings, "medic_minor_revive_hp"))
    hp_mod = jnp.float32(_get_float(settings, "medic_moderate_revive_hp"))
    hp_crit = jnp.float32(_get_float(settings, "medic_critical_revive_hp"))
    return jnp.where(
        wound_class == jnp.int8(WOUND_MINOR),
        hp_minor,
        jnp.where(wound_class == jnp.int8(WOUND_MODERATE), hp_mod, hp_crit),
    ).astype(jnp.float32)


def _near_active_fire(pos: jax.Array, state: SimState, radius: float = _DEFAULT_FIRE_RADIUS) -> jax.Array:
    """Return ``bool[B, A]`` marking agents positioned within ``radius`` of an active fire slot."""
    world = state.world
    diff = pos[:, :, None, :] - world.fire_pos[:, None, :, :].astype(jnp.float32)
    dist_sq = jnp.sum(diff * diff, axis=-1)
    active = (world.fire_active & (world.fire_ttl > 0))[:, None, :]
    return jnp.any(active & (dist_sq <= jnp.float32(radius * radius)), axis=-1)


def classify_fatal_wound(
    roll: jax.Array,
    bullet_damage: jax.Array,
    blast_damage: jax.Array,
    *,
    is_burn: jax.Array | None = None,
    settings: SettingsMap = MAIN_MEDIC_SETTINGS,
) -> jax.Array:
    """Evaluate fatal-wound thresholds and probabilities for incoming bullet/blast/burn damage.

    Checks head (>=200 dmg, 37.5%), chest/stomach (>=170 dmg, 10%), limb (>=180 dmg, 10%),
    burn (>=80 dmg, 10%), and explosive (>=220 dmg, 10%) thresholds branchlessly using a
    single uniform ``roll`` in ``[0, 1]``.
    """
    r = roll.astype(jnp.float32)
    b_dmg = jnp.maximum(bullet_damage.astype(jnp.float32), jnp.float32(0.0))
    x_dmg = jnp.maximum(blast_damage.astype(jnp.float32), jnp.float32(0.0))
    burn_flag = jnp.zeros_like(b_dmg, dtype=jnp.bool_) if is_burn is None else is_burn.astype(jnp.bool_)

    p_fatal = jnp.float32(_get_float(settings, "respawn_fatal_chance"))
    p_head = jnp.float32(_get_float(settings, "respawn_fatal_head_chance"))
    head_thr = jnp.float32(_get_float(settings, "respawn_fatal_head_dmg"))
    chest_thr = jnp.float32(_get_float(settings, "respawn_fatal_chest_stomach_dmg"))
    limb_thr = jnp.float32(_get_float(settings, "respawn_fatal_limb_dmg"))
    burn_thr = jnp.float32(_get_float(settings, "respawn_fatal_burn_dmg"))
    expl_thr = jnp.float32(_get_float(settings, "respawn_fatal_explosive_dmg"))

    blast_fatal = jnp.where(
        burn_flag,
        (x_dmg >= burn_thr) & (r <= p_fatal),
        (x_dmg >= expl_thr) & (r <= p_fatal),
    )
    bullet_fatal = jnp.where(
        b_dmg >= head_thr,
        r <= p_head,
        jnp.where(
            b_dmg >= chest_thr,
            r <= p_fatal,
            (b_dmg >= limb_thr) & (r <= p_fatal),
        ),
    )
    return (blast_fatal | bullet_fatal).astype(jnp.bool_)


def _nearest_area_for_pos(pos: jax.Array, tables: SimStaticTables) -> jax.Array:
    """Return nearest valid nav area index ``int32[B, A]`` for arbitrary world positions."""
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    area_valid = valid_mask(tables.num_areas, area_cap)
    if centers.ndim == 2:
        diff = pos[:, :, None, :] - centers[None, None, :, :]
        mask = area_valid[None, None, :]
    else:
        diff = pos[:, :, None, :] - centers[:, None, :, :]
        mask = area_valid[:, None, :]
    d2 = jnp.sum(diff * diff, axis=-1)
    masked_d2 = jnp.where(mask, d2, jnp.float32(jnp.inf))
    return jnp.argmin(masked_d2, axis=-1).astype(jnp.int32)


def _pair_sight_to_bodies(
    state: SimState,
    body_pos: jax.Array,
    tables: SimStaticTables,
) -> jax.Array:
    """Return ``bool[B, A_rev, A_body]`` geometric line-of-sight from agent eyes to bodies."""
    batch, num_agents = state.agents.alive.shape
    eye_h = jnp.where(
        state.agents.motor.eye_height > jnp.float32(0.0),
        state.agents.motor.eye_height,
        jnp.float32(STAND_EYE_HEIGHT),
    )
    rev_eyes = jnp.concatenate(
        [state.agents.pos[..., :2], (state.agents.pos[..., 2] + eye_h)[..., None]],
        axis=-1,
    ).astype(jnp.float32)
    body_eyes = jnp.concatenate(
        [body_pos[..., :2], (body_pos[..., 2] + jnp.float32(PRONE_EYE_HEIGHT))[..., None]],
        axis=-1,
    ).astype(jnp.float32)

    if tables.sight_table is None:
        vis = jnp.ones((batch, num_agents, num_agents), dtype=jnp.bool_)
    else:
        table = tables.sight_table
        area_cap = int(tables.area_centers.shape[-2])
        rev_area = jnp.clip(state.agents.area_idx.astype(jnp.int32), 0, area_cap - 1)
        body_area = jnp.clip(_nearest_area_for_pos(body_pos, tables), 0, area_cap - 1)
        if table.ndim == 2:
            vis = table[rev_area[:, :, None], body_area[:, None, :]].astype(jnp.bool_)
        elif table.ndim == 3:
            b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None, None]
            vis = table[b_idx, rev_area[:, :, None], body_area[:, None, :]].astype(jnp.bool_)
        else:
            vis = jnp.ones((batch, num_agents, num_agents), dtype=jnp.bool_)

    p0 = rev_eyes[:, :, None, None, :]
    p1 = body_eyes[:, None, :, None, :]
    blocked = jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_)
    if tables.door_bounds is not None:
        door_bounds, door_blocking = active_door_blocks(state.world, tables, batch)
        hits = segment_intersects_aabb(p0, p1, door_bounds[:, None, None, :, :])
        blocked = blocked | jnp.any(hits & door_blocking[:, None, None, :], axis=-1)
    if tables.breakable_bounds is not None:
        brk_bounds, brk_kind, brk_intact = active_breakable_blocks(state.world, tables, batch)
        opaque_intact = brk_intact & (brk_kind == jnp.int8(BREAKABLE_CRATE))
        hits = segment_intersects_aabb(p0, p1, brk_bounds[:, None, None, :, :])
        blocked = blocked | jnp.any(hits & opaque_intact[:, None, None, :], axis=-1)

    return vis & (~blocked)


def _pair_dist(pos_a: jax.Array, pos_b: jax.Array) -> jax.Array:
    """Compute pairwise 3D Euclidean distance ``float32[B, A, M]``."""
    diff = pos_a[:, :, None, :].astype(jnp.float32) - pos_b[:, None, :, :].astype(jnp.float32)
    return jnp.sqrt(jnp.maximum(jnp.sum(diff * diff, axis=-1), jnp.float32(0.0)))


def _team_spawn_positions(state: SimState, tables: SimStaticTables) -> jax.Array:
    """Compute per-agent default spawn position ``float32[B, A, 3]`` from static map tables."""
    batch = int(state.agents.pos.shape[0])
    spawns = tables.spawn_zones
    if spawns is not None and spawns.ndim == 4:
        att = spawns[:, 0, 0, :3].astype(jnp.float32)
        dfn = spawns[:, 0, 1, :3].astype(jnp.float32)
    elif spawns is not None and spawns.ndim == 3:
        att = jnp.tile(spawns[0, 0, :3].astype(jnp.float32)[None, :], (batch, 1))
        dfn = jnp.tile(spawns[0, 1, :3].astype(jnp.float32)[None, :], (batch, 1))
    else:
        centers = tables.area_centers.astype(jnp.float32)
        area_cap = int(centers.shape[-2])
        last_idx = jnp.clip(tables.num_areas.astype(jnp.int32) - 1, 0, area_cap - 1)
        if centers.ndim == 3:
            b_idx = jnp.arange(batch, dtype=jnp.int32)
            att = centers[:, 0, :]
            dfn = centers[b_idx, last_idx, :]
        else:
            att = jnp.tile(centers[0][None, :], (batch, 1))
            dfn = jnp.tile(centers[last_idx][None, :], (batch, 1))
    first_team = state.agents.team[:, 0:1]
    is_att = state.agents.team == first_team
    return jnp.where(is_att[..., None], att[:, None, :], dfn[:, None, :]).astype(jnp.float32)


def _medic_state_init(key: jax.Array, batch_size: int, ctx: HookContext) -> MedicExtState:
    """Initialize a fresh ``MedicExtState`` sized for ``(batch_size, ctx.config.caps.agents)``."""
    del key
    return _empty_medic_state(batch_size, ctx.config.caps.agents, MAX_MEDPACKS)


def _medic_on_round_start(
    key: jax.Array,
    state: SimState,
    ext_state: MedicExtState,
    ctx: HookContext,
) -> tuple[SimState, MedicExtState]:
    """Reset per-round medic classes, free lives, revive counts, bodies, timers, and medpacks."""
    del key
    del ext_state
    batch_size, num_agents = state.agents.alive.shape
    base = _empty_medic_state(batch_size, num_agents, MAX_MEDPACKS)
    medic_frac = _get_float(ctx.settings, "medic_fraction")
    init_lives = _get_int(ctx.settings, "initial_free_lives")
    is_medic = _assign_medics(state.agents.team, state.agents.active_mask, medic_frac)
    free_lives = jnp.where(
        state.agents.active_mask,
        jnp.int32(max(init_lives, 0)),
        jnp.int32(0),
    ).astype(jnp.int32)
    return state, base._replace(is_medic=is_medic, free_lives=free_lives)


def _medic_on_damage(
    key: jax.Array,
    state: SimState,
    ext_state: MedicExtState,
    event: DamageEvent,
    ctx: HookContext,
) -> tuple[DamageEvent, MedicExtState]:
    """Apply spawn-protection zeroing and mark fatal wounds and wound severity classes."""
    alive_pre = (event.pre_health > jnp.float32(0.0)) & state.agents.active_mask
    protected = alive_pre & (ext_state.invuln_timer > jnp.float32(0.0))

    raw_damage = jnp.maximum(event.damage.astype(jnp.float32), jnp.float32(0.0))
    eff_damage = jnp.where(protected, jnp.float32(0.0), raw_damage)
    remaining_hp = jnp.maximum(event.pre_health.astype(jnp.float32) - eff_damage, jnp.float32(0.0))
    qualifies = alive_pre & (~protected) & (eff_damage > jnp.float32(0.0)) & (eff_damage >= remaining_hp)

    roll = jax.random.uniform(key, event.damage.shape, dtype=jnp.float32)
    is_burn = _near_active_fire(state.agents.pos, state)
    hit_fatal = classify_fatal_wound(
        roll,
        jnp.where(protected, jnp.float32(0.0), event.bullet_damage),
        jnp.where(protected, jnp.float32(0.0), event.blast_damage),
        is_burn=is_burn,
        settings=ctx.settings,
    )
    next_is_fatal = ext_state.is_fatal | (qualifies & hit_fatal)

    hit_wound = _wound_class_from_damage(
        eff_damage,
        _get_float(ctx.settings, "minor_wound_dmg"),
        _get_float(ctx.settings, "moderate_wound_dmg"),
    )
    next_wound = jnp.where(qualifies, jnp.maximum(ext_state.wound_class, hit_wound), ext_state.wound_class).astype(
        jnp.int8
    )

    next_event = event._replace(damage=eff_damage)
    next_ext = ext_state._replace(is_fatal=next_is_fatal, wound_class=next_wound)
    return next_event, next_ext


def _medic_on_death(
    key: jax.Array,
    state: SimState,
    ext_state: MedicExtState,
    event: DeathEvent,
    ctx: HookContext,
) -> tuple[SimState, MedicExtState]:
    """Schedule ragdoll-to-body placement for non-fatal deaths and consume free lives."""
    del key
    died = event.died & state.agents.active_mask
    revive_enabled = _get_bool(ctx.settings, "revive_enabled")
    body_delay_sec = jnp.float32(max(_get_float(ctx.settings, "body_delay_sec"), 0.0))
    respawn_delay_sec = jnp.float32(max(_get_float(ctx.settings, "free_life_respawn_delay"), 0.0))
    non_medic_time = jnp.float32(_get_float(ctx.settings, "non_medic_revive_time"))

    can_leave_body = died & (~ext_state.is_fatal) & jnp.bool_(revive_enabled)
    immediate_body = can_leave_body & (body_delay_sec <= jnp.float32(_TIMER_EPS))
    delayed_body = can_leave_body & (~immediate_body)
    fatal_death = died & (~can_leave_body)

    med_init_rem = _medic_revive_time_for_class(ext_state.wound_class, ctx.settings)
    next_has_body = jnp.where(
        immediate_body,
        jnp.bool_(True),
        jnp.where(delayed_body | fatal_death, jnp.bool_(False), ext_state.has_body),
    )
    next_body_pos = jnp.where(can_leave_body[..., None], state.agents.pos.astype(jnp.float32), ext_state.body_pos)
    next_body_delay = jnp.where(
        delayed_body,
        body_delay_sec,
        jnp.where(immediate_body | fatal_death, jnp.float32(0.0), ext_state.body_delay),
    )
    next_med_rem = jnp.where(
        can_leave_body,
        med_init_rem,
        jnp.where(fatal_death, jnp.float32(0.0), ext_state.medic_revive_rem),
    )
    next_non_med_rem = jnp.where(
        can_leave_body,
        non_medic_time,
        jnp.where(fatal_death, jnp.float32(0.0), ext_state.non_medic_revive_rem),
    )

    use_free_life = died & (ext_state.free_lives > jnp.int32(0))
    next_free_lives = jnp.where(use_free_life, ext_state.free_lives - jnp.int32(1), ext_state.free_lives).astype(
        jnp.int32
    )
    next_respawn_timer = jnp.where(use_free_life, respawn_delay_sec, ext_state.respawn_timer).astype(jnp.float32)
    next_invuln = jnp.where(died, jnp.float32(0.0), ext_state.invuln_timer).astype(jnp.float32)

    next_ext = ext_state._replace(
        has_body=next_has_body,
        body_pos=next_body_pos,
        body_delay=next_body_delay,
        medic_revive_rem=next_med_rem,
        non_medic_revive_rem=next_non_med_rem,
        free_lives=next_free_lives,
        respawn_timer=next_respawn_timer,
        invuln_timer=next_invuln,
    )
    return state, next_ext


def _medic_on_spawn(
    key: jax.Array,
    state: SimState,
    ext_state: MedicExtState,
    event: SpawnEvent,
    ctx: HookContext,
) -> tuple[SimState, MedicExtState]:
    """Clear body, wound, fatal, and respawn timers when an agent spawns or respawns."""
    del key
    del ctx
    sp = event.spawned & state.agents.active_mask
    next_ext = ext_state._replace(
        has_body=jnp.where(sp, jnp.bool_(False), ext_state.has_body),
        body_delay=jnp.where(sp, jnp.float32(0.0), ext_state.body_delay),
        is_fatal=jnp.where(sp, jnp.bool_(False), ext_state.is_fatal),
        wound_class=jnp.where(sp, jnp.int8(WOUND_MINOR), ext_state.wound_class),
        medic_revive_rem=jnp.where(sp, jnp.float32(0.0), ext_state.medic_revive_rem),
        non_medic_revive_rem=jnp.where(sp, jnp.float32(0.0), ext_state.non_medic_revive_rem),
        respawn_timer=jnp.where(sp, jnp.float32(0.0), ext_state.respawn_timer),
    )
    return state, next_ext


def _step_revives(
    state: SimState,
    ext_state: MedicExtState,
    *,
    revive_fire: jax.Array,
    tables: SimStaticTables,
    settings: SettingsMap,
) -> tuple[SimState, MedicExtState]:
    """Execute one 1.0s cooperative revive tick across all lanes."""
    batch_size, num_agents = state.agents.alive.shape
    agents = state.agents
    rev_range = jnp.float32(_get_float(settings, "revive_range"))
    credit_range = jnp.float32(_get_float(settings, "revive_credit_range"))
    non_med_hp = jnp.float32(_get_float(settings, "non_medic_revive_hp"))
    revives_per_life = max(_get_int(settings, "revives_per_free_life"), 1)

    eye_self = jnp.eye(num_agents, dtype=jnp.bool_)[None, :, :]
    same_team = (
        (agents.team[:, :, None] == agents.team[:, None, :])
        & (agents.team[:, :, None] != jnp.int8(TEAM_NONE))
        & (~eye_self)
    )
    live_reviver = agents.active_mask & agents.alive
    revivable_body = agents.active_mask & (~agents.alive) & ext_state.has_body & (~ext_state.is_fatal)

    dists = _pair_dist(agents.pos, ext_state.body_pos)
    candidate_for_nearest = same_team & live_reviver[:, :, None] & revivable_body[:, None, :]
    masked_dists = jnp.where(candidate_for_nearest, dists, jnp.float32(jnp.inf))
    nearest_body_idx = jnp.argmin(masked_dists, axis=-1).astype(jnp.int32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    a_idx = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    nearest_one_hot = jnp.arange(num_agents, dtype=jnp.int32)[None, None, :] == nearest_body_idx[:, :, None]
    nearest_dist = masked_dists[b_idx, a_idx, nearest_body_idx]
    has_nearest = jnp.isfinite(nearest_dist)

    los_to_body = _pair_sight_to_bodies(state, ext_state.body_pos, tables)
    in_rev_range = dists <= rev_range
    targeting = (
        nearest_one_hot
        & has_nearest[:, :, None]
        & candidate_for_nearest
        & in_rev_range
        & los_to_body
        & revive_fire[:, None, None]
    )

    n_med_rev = jnp.sum((targeting & ext_state.is_medic[:, :, None]).astype(jnp.int32), axis=1)
    n_non_rev = jnp.sum((targeting & (~ext_state.is_medic[:, :, None])).astype(jnp.int32), axis=1)

    med_ready = ext_state.medic_revive_rem <= jnp.float32(_TIMER_EPS)
    non_ready = ext_state.non_medic_revive_rem <= jnp.float32(_TIMER_EPS)
    revived_by_med = revive_fire[:, None] & revivable_body & (n_med_rev > 0) & med_ready
    revived_by_non = revive_fire[:, None] & revivable_body & (~revived_by_med) & (n_non_rev > 0) & non_ready
    revived = revived_by_med | revived_by_non

    # Progress persists across interruptions; multiple revivers count down faster.
    dec_med_rem = jnp.maximum(ext_state.medic_revive_rem - n_med_rev.astype(jnp.float32), jnp.float32(0.0))
    dec_non_rem = jnp.maximum(ext_state.non_medic_revive_rem - n_non_rev.astype(jnp.float32), jnp.float32(0.0))
    next_med_rem = jnp.where(
        revived,
        jnp.float32(0.0),
        jnp.where(revive_fire[:, None] & revivable_body, dec_med_rem, ext_state.medic_revive_rem),
    )
    next_non_rem = jnp.where(
        revived,
        jnp.float32(0.0),
        jnp.where(revive_fire[:, None] & revivable_body, dec_non_rem, ext_state.non_medic_revive_rem),
    )

    # Apply revive onto AgentState (prone stance at body position with wound-class HP).
    med_hp = _medic_revive_hp_for_class(ext_state.wound_class, settings)
    revive_hp = jnp.where(revived_by_med, med_hp, non_med_hp)
    zeros_vec = jnp.zeros_like(agents.vel)
    next_motor = agents.motor._replace(
        eye_height=jnp.where(revived, jnp.float32(PRONE_EYE_HEIGHT), agents.motor.eye_height)
    )
    next_agents = agents._replace(
        pos=jnp.where(revived[..., None], ext_state.body_pos, agents.pos),
        vel=jnp.where(revived[..., None], zeros_vec, agents.vel),
        stance=jnp.where(revived, jnp.int8(STANCE_PRONE), agents.stance),
        health=jnp.where(revived, revive_hp, agents.health),
        alive=agents.alive | revived,
        motor=next_motor,
    )

    # Revive credit for active revivers and nearby medics within revive_credit_range (65u).
    nearby_medic_credit = (
        same_team & live_reviver[:, :, None] & ext_state.is_medic[:, :, None] & (dists <= credit_range)
    )
    credit_pair = revived[:, None, :] & (targeting | nearby_medic_credit)
    credits_gained = jnp.sum(credit_pair.astype(jnp.int32), axis=-1)
    old_count = ext_state.revive_count
    new_count = old_count + credits_gained
    earned_lives = (new_count // jnp.int32(revives_per_life)) - (old_count // jnp.int32(revives_per_life))
    next_free_lives = ext_state.free_lives + earned_lives

    next_ext = ext_state._replace(
        has_body=jnp.where(revived, jnp.bool_(False), ext_state.has_body),
        body_delay=jnp.where(revived, jnp.float32(0.0), ext_state.body_delay),
        is_fatal=jnp.where(revived, jnp.bool_(False), ext_state.is_fatal),
        wound_class=jnp.where(revived, jnp.int8(WOUND_MINOR), ext_state.wound_class),
        medic_revive_rem=next_med_rem,
        non_medic_revive_rem=next_non_rem,
        revive_count=new_count,
        free_lives=next_free_lives,
        respawn_timer=jnp.where(revived, jnp.float32(0.0), ext_state.respawn_timer),
    )
    return state._replace(agents=next_agents), next_ext


def _step_direct_healing(
    state: SimState,
    ext_state: MedicExtState,
    *,
    heal_fire: jax.Array,
    settings: SettingsMap,
) -> jax.Array:
    """Compute post-direct-healing HP ``float32[B, A]`` on a 0.5s heal tick."""
    batch_size, num_agents = state.agents.alive.shape
    agents = state.agents
    heal_range = jnp.float32(_get_float(settings, "heal_range"))
    paddle_amt = jnp.float32(_get_float(settings, "heal_amount_paddles"))
    non_med_amt = jnp.float32(_get_float(settings, "non_medic_heal_amt"))
    med_self_cap = jnp.float32(_get_float(settings, "medic_heal_self_max"))
    med_other_cap = jnp.float32(_get_float(settings, "medic_heal_other_max"))
    non_self_cap = jnp.float32(_get_float(settings, "non_medic_heal_self_max"))
    non_other_cap = jnp.float32(_get_float(settings, "non_medic_max_heal_other"))

    live = agents.active_mask & agents.alive
    cur_hp = agents.health.astype(jnp.float32)

    eye_self = jnp.eye(num_agents, dtype=jnp.bool_)[None, :, :]
    same_team = (
        (agents.team[:, :, None] == agents.team[:, None, :])
        & (agents.team[:, :, None] != jnp.int8(TEAM_NONE))
        & (~eye_self)
    )
    dists_aa = _pair_dist(agents.pos, agents.pos)
    other_cap_per_healer = jnp.where(ext_state.is_medic, med_other_cap, non_other_cap)
    self_cap_per_healer = jnp.where(ext_state.is_medic, med_self_cap, non_self_cap)
    heal_amt_per_healer = jnp.where(ext_state.is_medic, paddle_amt, non_med_amt)

    target_injured = cur_hp[:, None, :] < other_cap_per_healer[:, :, None]
    can_heal_other = (
        same_team
        & live[:, :, None]
        & live[:, None, :]
        & target_injured
        & (dists_aa <= heal_range)
        & state.perception.sight_matrix
    )
    masked_heal_dists = jnp.where(can_heal_other, dists_aa, jnp.float32(jnp.inf))
    tgt_idx = jnp.argmin(masked_heal_dists, axis=-1).astype(jnp.int32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    a_idx = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    has_other_tgt = jnp.isfinite(masked_heal_dists[b_idx, a_idx, tgt_idx]) & heal_fire[:, None] & live

    other_one_hot = jnp.arange(num_agents, dtype=jnp.int32)[None, None, :] == tgt_idx[:, :, None]
    other_gain_mat = jnp.where(
        has_other_tgt[:, :, None] & other_one_hot,
        heal_amt_per_healer[:, :, None],
        jnp.float32(0.0),
    )
    other_cap_mat = jnp.where(
        has_other_tgt[:, :, None] & other_one_hot,
        other_cap_per_healer[:, :, None],
        jnp.float32(0.0),
    )
    other_gain = jnp.sum(other_gain_mat, axis=1)
    other_cap = jnp.max(other_cap_mat, axis=1)
    after_other_hp = jnp.where(
        other_gain > jnp.float32(0.0),
        jnp.minimum(jnp.maximum(cur_hp, other_cap), cur_hp + other_gain),
        cur_hp,
    )

    do_self_heal = heal_fire[:, None] & live & (~has_other_tgt) & (after_other_hp < self_cap_per_healer)
    return jnp.where(
        do_self_heal,
        jnp.minimum(self_cap_per_healer, after_other_hp + heal_amt_per_healer),
        after_other_hp,
    )


def _step_medpack_healing(
    state: SimState,
    ext_state: MedicExtState,
    after_direct_hp: jax.Array,
    *,
    heal_fire: jax.Array,
    settings: SettingsMap,
) -> tuple[SimState, MedicExtState]:
    """Apply thrown-medpack floor healing within 120u and drain each medpack pool."""
    agents = state.agents
    live = agents.active_mask & agents.alive
    paddle_amt = jnp.float32(_get_float(settings, "heal_amount_paddles"))
    non_med_amt = jnp.float32(_get_float(settings, "non_medic_heal_amt"))
    med_other_cap = jnp.float32(_get_float(settings, "medic_heal_other_max"))
    non_self_cap = jnp.float32(_get_float(settings, "non_medic_heal_self_max"))
    mp_radius = jnp.float32(_get_float(settings, "medpack_radius"))

    mp_active = ext_state.medpack_active & (ext_state.medpack_pool > jnp.float32(_TIMER_EPS)) & heal_fire[:, None]
    dist_am = _pair_dist(agents.pos, ext_state.medpack_pos)
    in_mp = live[:, :, None] & mp_active[:, None, :] & (dist_am <= mp_radius)
    medic_near_mp = jnp.any(in_mp & ext_state.is_medic[:, :, None], axis=1)

    mp_cap = jnp.where(medic_near_mp[:, None, :], med_other_cap, non_self_cap)
    mp_rate = jnp.where(
        medic_near_mp[:, None, :] | ext_state.is_medic[:, :, None],
        paddle_amt,
        non_med_amt,
    )
    headroom = jnp.maximum(mp_cap - after_direct_hp[:, :, None], jnp.float32(0.0))
    want_gain = jnp.where(in_mp, jnp.minimum(mp_rate, headroom), jnp.float32(0.0))

    total_want = jnp.sum(want_gain, axis=1)
    pool = ext_state.medpack_pool.astype(jnp.float32)
    scale = jnp.where(
        total_want > pool,
        pool / jnp.maximum(total_want, jnp.float32(_TIMER_EPS)),
        jnp.float32(1.0),
    )
    actual_gain_am = want_gain * scale[:, None, :]
    drained = jnp.sum(actual_gain_am, axis=1)
    next_pool = jnp.maximum(pool - drained, jnp.float32(0.0))
    next_mp_active = ext_state.medpack_active & (next_pool > jnp.float32(_TIMER_EPS))
    next_pool = jnp.where(next_mp_active, next_pool, jnp.float32(0.0))

    total_mp_gain = jnp.sum(actual_gain_am, axis=-1)
    final_hp = jnp.clip(after_direct_hp + total_mp_gain, jnp.float32(0.0), jnp.float32(FULL_HEALTH))
    next_agents = agents._replace(health=jnp.where(live, final_hp, agents.health))
    next_ext = ext_state._replace(medpack_active=next_mp_active, medpack_pool=next_pool)
    return state._replace(agents=next_agents), next_ext


def _step_healing(
    state: SimState,
    ext_state: MedicExtState,
    *,
    heal_fire: jax.Array,
    settings: SettingsMap,
) -> tuple[SimState, MedicExtState]:
    """Execute one 0.5s direct healing and thrown-medpack floor healing tick."""
    after_direct_hp = _step_direct_healing(state, ext_state, heal_fire=heal_fire, settings=settings)
    return _step_medpack_healing(state, ext_state, after_direct_hp, heal_fire=heal_fire, settings=settings)


def _medic_on_tick(
    key: jax.Array,
    state: SimState,
    ext_state: MedicExtState,
    event: TickEvent,
    ctx: HookContext,
) -> tuple[SimState, MedicExtState]:
    """Advance body delays, invulnerability, free-life respawns, revives, healing, and medpacks."""
    del key
    dt = jnp.float32(event.dt)
    active_lane = event.active_lane.astype(jnp.bool_)
    lane_2d = active_lane[:, None]
    settings = ctx.settings

    # 1. Invulnerability decay for living agents.
    dec_invuln = jnp.maximum(ext_state.invuln_timer - dt, jnp.float32(0.0))
    next_invuln = jnp.where(
        lane_2d,
        jnp.where(
            state.agents.alive & state.agents.active_mask,
            jnp.where(dec_invuln <= jnp.float32(_TIMER_EPS), jnp.float32(0.0), dec_invuln),
            jnp.float32(0.0),
        ),
        ext_state.invuln_timer,
    )

    # 2. Ragdoll-to-body 5.0s transition delay.
    pending_body = (
        lane_2d
        & state.agents.active_mask
        & (~state.agents.alive)
        & (~ext_state.is_fatal)
        & (~ext_state.has_body)
        & (ext_state.body_delay > jnp.float32(0.0))
    )
    dec_delay = jnp.maximum(ext_state.body_delay - dt, jnp.float32(0.0))
    body_ready = pending_body & (dec_delay <= jnp.float32(_TIMER_EPS))
    next_delay = jnp.where(body_ready, jnp.float32(0.0), jnp.where(pending_body, dec_delay, ext_state.body_delay))
    next_has_body = ext_state.has_body | body_ready

    # 3. Medpack TTL decay.
    mp_tick = lane_2d & ext_state.medpack_active
    dec_ttl = jnp.maximum(ext_state.medpack_ttl - dt, jnp.float32(0.0))
    mp_expired = mp_tick & (dec_ttl <= jnp.float32(_TIMER_EPS))
    next_mp_ttl = jnp.where(mp_expired, jnp.float32(0.0), jnp.where(mp_tick, dec_ttl, ext_state.medpack_ttl))
    next_mp_active = ext_state.medpack_active & (~mp_expired)
    next_mp_pool = jnp.where(mp_expired, jnp.float32(0.0), ext_state.medpack_pool)

    # 4. Revive (1.0s) and heal (0.5s) cadence accumulators.
    rev_period = jnp.float32(max(_get_float(settings, "revive_tick_sec"), _TIMER_EPS))
    heal_period = jnp.float32(max(_get_float(settings, "heal_tick_sec"), _TIMER_EPS))
    rev_raw = jnp.where(active_lane, ext_state.revive_tick_accum + dt, ext_state.revive_tick_accum)
    rev_fire = active_lane & (rev_raw >= rev_period - jnp.float32(_TIMER_EPS))
    next_rev_accum = jnp.where(rev_fire, jnp.maximum(rev_raw - rev_period, jnp.float32(0.0)), rev_raw)

    heal_raw = jnp.where(active_lane, ext_state.heal_tick_accum + dt, ext_state.heal_tick_accum)
    heal_fire = active_lane & (heal_raw >= heal_period - jnp.float32(_TIMER_EPS))
    next_heal_accum = jnp.where(heal_fire, jnp.maximum(heal_raw - heal_period, jnp.float32(0.0)), heal_raw)

    cur_ext = ext_state._replace(
        invuln_timer=next_invuln,
        body_delay=next_delay,
        has_body=next_has_body,
        medpack_ttl=next_mp_ttl,
        medpack_active=next_mp_active,
        medpack_pool=next_mp_pool,
        revive_tick_accum=next_rev_accum,
        heal_tick_accum=next_heal_accum,
    )

    # 5. Direct and thrown-medpack healing on 0.5s tick (before revives so newly
    #    revived players keep their exact wound-class revive HP on that tick).
    cur_state, cur_ext = _step_healing(state, cur_ext, heal_fire=heal_fire, settings=settings)

    # 6. Cooperative revives on 1.0s tick.
    cur_state, cur_ext = _step_revives(cur_state, cur_ext, revive_fire=rev_fire, tables=ctx.tables, settings=settings)

    # 7. Free-life respawn timer countdown (grants 2.0s spawn protection on respawn).
    prot_sec = jnp.float32(max(_get_float(settings, "spawn_protection_sec"), 0.0))
    pending_respawn = (
        lane_2d & cur_state.agents.active_mask & (~cur_state.agents.alive) & (cur_ext.respawn_timer > jnp.float32(0.0))
    )
    dec_rt = jnp.maximum(cur_ext.respawn_timer - dt, jnp.float32(0.0))
    do_respawn = pending_respawn & (dec_rt <= jnp.float32(_TIMER_EPS))
    next_rt = jnp.where(do_respawn, jnp.float32(0.0), jnp.where(pending_respawn, dec_rt, cur_ext.respawn_timer))

    spawn_pos = _team_spawn_positions(cur_state, ctx.tables)
    agents = cur_state.agents
    next_motor = agents.motor._replace(
        eye_height=jnp.where(do_respawn, jnp.float32(STAND_EYE_HEIGHT), agents.motor.eye_height)
    )
    next_agents = agents._replace(
        pos=jnp.where(do_respawn[..., None], spawn_pos, agents.pos),
        vel=jnp.where(do_respawn[..., None], jnp.zeros_like(agents.vel), agents.vel),
        stance=jnp.where(do_respawn, jnp.int8(STANCE_STAND), agents.stance),
        health=jnp.where(do_respawn, jnp.float32(FULL_HEALTH), agents.health),
        alive=agents.alive | do_respawn,
        motor=next_motor,
    )
    cur_ext = cur_ext._replace(
        respawn_timer=next_rt,
        invuln_timer=jnp.where(do_respawn, prot_sec, cur_ext.invuln_timer),
        has_body=jnp.where(do_respawn, jnp.bool_(False), cur_ext.has_body),
        body_delay=jnp.where(do_respawn, jnp.float32(0.0), cur_ext.body_delay),
        is_fatal=jnp.where(do_respawn, jnp.bool_(False), cur_ext.is_fatal),
        wound_class=jnp.where(do_respawn, jnp.int8(WOUND_MINOR), cur_ext.wound_class),
        medic_revive_rem=jnp.where(do_respawn, jnp.float32(0.0), cur_ext.medic_revive_rem),
        non_medic_revive_rem=jnp.where(do_respawn, jnp.float32(0.0), cur_ext.non_medic_revive_rem),
    )
    return cur_state._replace(agents=next_agents), cur_ext


def place_medpack(
    ext_state: MedicExtState,
    pos: jax.Array,
    *,
    lane_mask: jax.Array | None = None,
    pool: float = 500.0,
    ttl: float = 360.0,
) -> MedicExtState:
    """Place a thrown medpack into the first inactive slot of each enabled lane (branchless)."""
    batch_size, num_slots = ext_state.medpack_active.shape
    pos_f32 = pos.astype(jnp.float32)
    if pos_f32.ndim == 1:
        pos_f32 = jnp.broadcast_to(pos_f32[None, :], (batch_size, 3))
    mask = jnp.ones((batch_size,), dtype=jnp.bool_) if lane_mask is None else lane_mask.astype(jnp.bool_)
    has_free = jnp.any(~ext_state.medpack_active, axis=-1)
    slot_idx = jnp.argmin(ext_state.medpack_active.astype(jnp.int32), axis=-1).astype(jnp.int32)
    target = (jnp.arange(num_slots, dtype=jnp.int32)[None, :] == slot_idx[:, None]) & (mask & has_free)[:, None]
    return ext_state._replace(
        medpack_active=ext_state.medpack_active | target,
        medpack_pos=jnp.where(target[..., None], pos_f32[:, None, :], ext_state.medpack_pos),
        medpack_pool=jnp.where(target, jnp.float32(pool), ext_state.medpack_pool),
        medpack_ttl=jnp.where(target, jnp.float32(ttl), ext_state.medpack_ttl),
    )


def medic_obs_features(ext_state: MedicExtState, state: SimState) -> jax.Array:
    """Build finite ``float32[B, A, MEDIC_OBS_DIM]`` medic/revive/medpack observation features.

    Exposes each agent's nearest revivable teammate body (local forward/right unit vector,
    normalized distance, presence), self medic/free-life/wound/invulnerability/respawn state,
    and nearest active floor medpack (local forward/right, distance, presence, pool fraction).
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    yaw_rad = jnp.deg2rad(agents.yaw.astype(jnp.float32))
    cos_y = jnp.cos(yaw_rad)
    sin_y = jnp.sin(yaw_rad)
    fwd_xy = jnp.stack([cos_y, sin_y], axis=-1)
    right_xy = jnp.stack([sin_y, -cos_y], axis=-1)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    a_idx = jnp.arange(num_agents, dtype=jnp.int32)[None, :]

    # Nearest revivable same-team body.
    eye_self = jnp.eye(num_agents, dtype=jnp.bool_)[None, :, :]
    same_team = (
        (agents.team[:, :, None] == agents.team[:, None, :])
        & (agents.team[:, :, None] != jnp.int8(TEAM_NONE))
        & (~eye_self)
    )
    revivable = agents.active_mask & (~agents.alive) & ext_state.has_body & (~ext_state.is_fatal)
    body_diff = ext_state.body_pos[:, None, :, :] - agents.pos[:, :, None, :]
    body_dist = jnp.sqrt(jnp.maximum(jnp.sum(body_diff * body_diff, axis=-1), jnp.float32(0.0)))
    body_valid = same_team & revivable[:, None, :]
    body_idx = jnp.argmin(jnp.where(body_valid, body_dist, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)
    has_downed = jnp.any(body_valid, axis=-1)
    nearest_body_diff = body_diff[b_idx, a_idx, body_idx]
    nearest_body_dist = body_dist[b_idx, a_idx, body_idx]
    b_xy = jnp.sqrt(jnp.maximum(jnp.sum(nearest_body_diff[..., :2] ** 2, axis=-1), jnp.float32(0.0)))
    b_ux = jnp.where(has_downed & (b_xy > jnp.float32(1e-4)), nearest_body_diff[..., 0] / jnp.maximum(b_xy, 1e-4), 0.0)
    b_uy = jnp.where(has_downed & (b_xy > jnp.float32(1e-4)), nearest_body_diff[..., 1] / jnp.maximum(b_xy, 1e-4), 0.0)
    downed_fwd = jnp.where(has_downed, b_ux * fwd_xy[..., 0] + b_uy * fwd_xy[..., 1], jnp.float32(0.0))
    downed_right = jnp.where(has_downed, b_ux * right_xy[..., 0] + b_uy * right_xy[..., 1], jnp.float32(0.0))
    downed_dist_norm = jnp.where(
        has_downed,
        jnp.clip(nearest_body_dist / jnp.float32(_OBS_DIST_SCALE), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )

    # Nearest active medpack.
    mp_diff = ext_state.medpack_pos[:, None, :, :] - agents.pos[:, :, None, :]
    mp_dist = jnp.sqrt(jnp.maximum(jnp.sum(mp_diff * mp_diff, axis=-1), jnp.float32(0.0)))
    mp_valid = (ext_state.medpack_active & (ext_state.medpack_pool > jnp.float32(_TIMER_EPS)))[:, None, :]
    mp_idx = jnp.argmin(jnp.where(mp_valid, mp_dist, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)
    has_mp = jnp.broadcast_to(jnp.any(mp_valid, axis=-1), (batch_size, num_agents))
    nearest_mp_diff = mp_diff[b_idx, a_idx, mp_idx]
    nearest_mp_dist = mp_dist[b_idx, a_idx, mp_idx]
    nearest_mp_pool = ext_state.medpack_pool[b_idx, mp_idx]
    m_xy = jnp.sqrt(jnp.maximum(jnp.sum(nearest_mp_diff[..., :2] ** 2, axis=-1), jnp.float32(0.0)))
    m_ux = jnp.where(has_mp & (m_xy > jnp.float32(1e-4)), nearest_mp_diff[..., 0] / jnp.maximum(m_xy, 1e-4), 0.0)
    m_uy = jnp.where(has_mp & (m_xy > jnp.float32(1e-4)), nearest_mp_diff[..., 1] / jnp.maximum(m_xy, 1e-4), 0.0)
    mp_fwd = jnp.where(has_mp, m_ux * fwd_xy[..., 0] + m_uy * fwd_xy[..., 1], jnp.float32(0.0))
    mp_right = jnp.where(has_mp, m_ux * right_xy[..., 0] + m_uy * right_xy[..., 1], jnp.float32(0.0))
    mp_dist_norm = jnp.where(
        has_mp,
        jnp.clip(nearest_mp_dist / jnp.float32(_OBS_DIST_SCALE), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    mp_pool_norm = jnp.where(
        has_mp,
        jnp.clip(nearest_mp_pool / jnp.float32(_OBS_DIST_SCALE), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )

    feats = jnp.stack(
        [
            downed_fwd,
            downed_right,
            downed_dist_norm,
            has_downed.astype(jnp.float32),
            ext_state.is_medic.astype(jnp.float32),
            jnp.clip(ext_state.free_lives.astype(jnp.float32) / jnp.float32(3.0), jnp.float32(0.0), jnp.float32(1.0)),
            ext_state.has_body.astype(jnp.float32),
            ext_state.is_fatal.astype(jnp.float32),
            ext_state.wound_class.astype(jnp.float32) / jnp.float32(2.0),
            (ext_state.invuln_timer > jnp.float32(0.0)).astype(jnp.float32),
            jnp.clip(ext_state.invuln_timer / jnp.float32(2.0), jnp.float32(0.0), jnp.float32(1.0)),
            jnp.clip(ext_state.respawn_timer / jnp.float32(5.25), jnp.float32(0.0), jnp.float32(1.0)),
            jnp.clip(ext_state.medic_revive_rem / jnp.float32(8.0), jnp.float32(0.0), jnp.float32(1.0)),
            mp_fwd,
            mp_right,
            mp_dist_norm,
            has_mp.astype(jnp.float32),
            mp_pool_norm,
        ],
        axis=-1,
    ).astype(jnp.float32)
    feats = jnp.where(agents.active_mask[..., None], feats, jnp.float32(0.0))
    return jnp.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(jnp.float32)


def make_medic_extension(
    *,
    profile: Literal["main", "test"] = "main",
    settings: Mapping[str, SettingValue] | None = None,
) -> PluginExtensionSpec:
    """Build the ``bm2_respawn`` medic, revive, and healing ``PluginExtensionSpec``."""
    if profile == "main":
        base: dict[str, SettingValue] = dict(MAIN_MEDIC_SETTINGS)
    elif profile == "test":
        base = dict(TEST_MEDIC_SETTINGS)
    else:
        raise ValueError(f"Unsupported profile {profile!r}; expected 'main' or 'test'")
    if settings is not None:
        base.update(settings)
    return PluginExtensionSpec(
        name=MEDIC_PLUGIN_NAME,
        version=MEDIC_PLUGIN_VERSION,
        hooks=("state_init", "on_round_start", "on_damage", "on_death", "on_spawn", "on_tick"),
        default_settings=base,
        state_init=_medic_state_init,
        on_round_start=_medic_on_round_start,
        on_damage=_medic_on_damage,
        on_death=_medic_on_death,
        on_spawn=_medic_on_spawn,
        on_tick=_medic_on_tick,
    )


__all__ = [
    "MAIN_MEDIC_SETTINGS",
    "MAX_MEDPACKS",
    "MEDIC_OBS_DIM",
    "MEDIC_PLUGIN_NAME",
    "MEDIC_PLUGIN_VERSION",
    "TEST_MEDIC_SETTINGS",
    "WOUND_CRITICAL",
    "WOUND_MINOR",
    "WOUND_MODERATE",
    "MedicExtState",
    "classify_fatal_wound",
    "make_medic_extension",
    "medic_obs_features",
    "place_medpack",
]
