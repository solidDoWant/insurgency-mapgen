"""Pure-JAX fire support, fire-spread, damage-mod, and cache-protect plugin extensions.

Implements branchless, strictly 32-bit-or-narrower server-plugin extensions built on
``PluginExtensionSpec``:

- ``make_fire_support_extension`` (``FireSupport``): artillery call-in state, cooldowns,
  delayed multi-shell barrages, white-phosphorus burn zones, and 0.5x friendly fire.
- ``make_burn_extension`` (``gg2_burn``): fire ignition on blast/fire damage, 0.5 flame
  tick damage, 1 s spread within 95 units to non-prone players, and immediate extinguish
  when going prone.
- ``make_damage_mod_extension`` (``gg2_damage``): 2.2x friendly-fire bullet damage
  divisor plus pure helpers for IED exponential falloff, bomber overrides, and one-shot
  weapons.
- ``make_cache_protect_extension`` (``gg2_cache_protect``): zeroes cache damage while a
  counterattack is active.
- ``make_server_profile``: composes all four extensions for ``"main"`` or ``"test"``.

This module performs no JAX array allocation at import time and uses no host callbacks,
dynamic loops, or 64-bit numeric dtypes.
"""

from __future__ import annotations

import math
from typing import Any, Final, Literal, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.extensions import (
    DamageEvent,
    DeathEvent,
    HookContext,
    PluginExtensionSpec,
    ServerProfile,
    SpawnEvent,
    TickEvent,
)
from mapgen.sim.core.state import (
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    SimState,
)

ProfileName = Literal["main", "test"]

EXT_FIRE_SUPPORT: Final = "FireSupport"
EXT_BURN: Final = "gg2_burn"
EXT_DAMAGE: Final = "gg2_damage"
EXT_CACHE_PROTECT: Final = "gg2_cache_protect"

VERSION_FIRE_SUPPORT: Final = "1.4.0"
VERSION_BURN: Final = "1.0.5.1"
VERSION_DAMAGE: Final = "0.2"
VERSION_CACHE_PROTECT: Final = "0.0.1"

# Fixed barrage and white-phosphorus burn-zone capacity per lane.
MAX_BARRAGES: Final = 4

# Fire support call kind indices.
NUM_FIRE_SUPPORT_KINDS: Final = 3
KIND_SECURITY_SMOKE: Final = 0
KIND_INSURGENT_SMOKE: Final = 1
KIND_SECURITY_WP: Final = 2

# Shell kind codes.
SHELL_HE: Final = 0
SHELL_WP: Final = 1

# Surveyed FireSupport shell parameters.
HE_SHELL_DAMAGE: Final = 230.0
HE_SHELL_RADIUS: Final = 1000.0
HE_SHELL_PEN_RADIUS: Final = 200.0
WP_SHELL_DAMAGE: Final = 50.0
WP_SHELL_RADIUS: Final = 300.0
WP_ZONE_RADIUS_START: Final = 200.0
WP_ZONE_RADIUS_END: Final = 280.0
WP_ZONE_DAMAGE: Final = 17.0
WP_ZONE_TICK_INTERVAL: Final = 0.44
WP_ZONE_DURATION: Final = 20.0
SHELL_TEAM_DAMAGE_MULT: Final = 0.5
TARGET_HEIGHT_OFFSET: Final = 20.0
MAX_SHELL_ANGLE: Final = 8.0 * math.pi

# Surveyed FireSupport kind configuration tuples ordered by KIND_*.
_KIND_SHELLS: Final[tuple[int, int, int]] = (27, 8, 6)
_KIND_SPREAD: Final[tuple[float, float, float]] = (400.0, 200.0, 350.0)
_KIND_DELAY: Final[tuple[float, float, float]] = (8.0, 10.0, 8.0)
_KIND_DURATION: Final[tuple[float, float, float]] = (13.33, 20.0, 0.1)
_KIND_JITTER: Final[tuple[float, float, float]] = (0.3, 0.5, 0.0)
_KIND_PLAYER_LIMIT: Final[tuple[int, int, int]] = (12, 0, 6)
_KIND_BOT_LIMIT: Final[tuple[int, int, int]] = (0, 0, 0)
_KIND_PLAYER_WAIT: Final[tuple[float, float, float]] = (0.0, 0.0, 0.0)
_KIND_BOT_WAIT: Final[tuple[float, float, float]] = (120.0, 60.0, 120.0)
_KIND_SHELL_KIND: Final[tuple[int, int, int]] = (SHELL_HE, SHELL_HE, SHELL_WP)

# Surveyed gg2_burn defaults.
BURN_IGNITE_DURATION: Final = 7.0
BURN_FLAME_TICK_DAMAGE: Final = 0.5
BURN_SPREAD_INTERVAL: Final = 1.0
BURN_SPREAD_RADIUS: Final = 95.0

# Surveyed gg2_damage defaults.
TEAM_DAMAGE_DIVISOR: Final = 2.2
IED_FALLOFF_FACTOR: Final = 2.2
IED_FALLOFF_DIST_MAIN: Final = 75.0
IED_FALLOFF_DIST_TEST: Final = 176.0
DEFIB_TEAM_DAMAGE: Final = 34.0
ONE_SHOT_DAMAGE: Final = 1024.0
BOMBER_HEAD_MULT: Final = 500.0
BOMBER_BODY_DAMAGE: Final = 35.0


def _validate_profile(profile: str) -> ProfileName:
    if profile == "main":
        return "main"
    if profile == "test":
        return "test"
    raise ValueError(f"Unknown server profile {profile!r}; expected 'main' or 'test'")


class FireSupportExtState(NamedTuple):
    """Per-lane mutable state for the ``FireSupport`` plugin extension.

    All leaves carry leading batch axis ``B`` and use strictly 32-bit or narrower dtypes.
    """

    clock: jax.Array  # float32[B]  elapsed round seconds
    team_calls: jax.Array  # int32[B, 2]  committed calls per team (0=security, 1=insurgent)
    team_ready_time: jax.Array  # float32[B, 2]  earliest clock time each team may call
    kind_calls: jax.Array  # int32[B, 3]  committed calls per fire-support kind
    player_calls: jax.Array  # int32[B, A]  calls made by each agent this round
    player_ready_time: jax.Array  # float32[B, A]  earliest clock time each agent may call
    barrage_active: jax.Array  # bool[B, MAX_BARRAGES]
    barrage_target: jax.Array  # float32[B, MAX_BARRAGES, 3]
    barrage_shells_left: jax.Array  # int32[B, MAX_BARRAGES]
    barrage_spread: jax.Array  # float32[B, MAX_BARRAGES]
    barrage_interval: jax.Array  # float32[B, MAX_BARRAGES]
    barrage_jitter: jax.Array  # float32[B, MAX_BARRAGES]
    barrage_timer: jax.Array  # float32[B, MAX_BARRAGES]
    barrage_shell_kind: jax.Array  # int8[B, MAX_BARRAGES]
    barrage_caller_team: jax.Array  # int8[B, MAX_BARRAGES]
    barrage_caller_idx: jax.Array  # int32[B, MAX_BARRAGES]
    wp_zone_active: jax.Array  # bool[B, MAX_BARRAGES]
    wp_zone_pos: jax.Array  # float32[B, MAX_BARRAGES, 3]
    wp_zone_age: jax.Array  # float32[B, MAX_BARRAGES]
    wp_zone_tick_accum: jax.Array  # float32[B, MAX_BARRAGES]


class BurnExtState(NamedTuple):
    """Per-lane mutable state for the ``gg2_burn`` fire-spread extension."""

    burn_remaining: jax.Array  # float32[B, A]  remaining ignition duration in seconds
    spread_accum: jax.Array  # float32[B]  accumulator toward the 1 s spread check


def _zero_fire_support_state(batch_size: int, num_agents: int) -> FireSupportExtState:
    return FireSupportExtState(
        clock=jnp.zeros((batch_size,), dtype=jnp.float32),
        team_calls=jnp.zeros((batch_size, 2), dtype=jnp.int32),
        team_ready_time=jnp.zeros((batch_size, 2), dtype=jnp.float32),
        kind_calls=jnp.zeros((batch_size, NUM_FIRE_SUPPORT_KINDS), dtype=jnp.int32),
        player_calls=jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        player_ready_time=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        barrage_active=jnp.zeros((batch_size, MAX_BARRAGES), dtype=jnp.bool_),
        barrage_target=jnp.zeros((batch_size, MAX_BARRAGES, 3), dtype=jnp.float32),
        barrage_shells_left=jnp.zeros((batch_size, MAX_BARRAGES), dtype=jnp.int32),
        barrage_spread=jnp.zeros((batch_size, MAX_BARRAGES), dtype=jnp.float32),
        barrage_interval=jnp.zeros((batch_size, MAX_BARRAGES), dtype=jnp.float32),
        barrage_jitter=jnp.zeros((batch_size, MAX_BARRAGES), dtype=jnp.float32),
        barrage_timer=jnp.zeros((batch_size, MAX_BARRAGES), dtype=jnp.float32),
        barrage_shell_kind=jnp.zeros((batch_size, MAX_BARRAGES), dtype=jnp.int8),
        barrage_caller_team=jnp.zeros((batch_size, MAX_BARRAGES), dtype=jnp.int8),
        barrage_caller_idx=jnp.full((batch_size, MAX_BARRAGES), -1, dtype=jnp.int32),
        wp_zone_active=jnp.zeros((batch_size, MAX_BARRAGES), dtype=jnp.bool_),
        wp_zone_pos=jnp.zeros((batch_size, MAX_BARRAGES, 3), dtype=jnp.float32),
        wp_zone_age=jnp.zeros((batch_size, MAX_BARRAGES), dtype=jnp.float32),
        wp_zone_tick_accum=jnp.zeros((batch_size, MAX_BARRAGES), dtype=jnp.float32),
    )


def fire_support_player_cooldown(calls: jax.Array, kind: jax.Array) -> jax.Array:
    """Compute per-player cooldown duration (seconds) after ``calls`` committed calls.

    Smoke calls use ``60 * calls**0.3``; white phosphorus uses a flat ``60`` seconds.
    """
    calls_f = jnp.maximum(calls.astype(jnp.float32), jnp.float32(1.0))
    smoke_cd = jnp.float32(60.0) * jnp.power(calls_f, jnp.float32(0.3))
    return jnp.where(kind == jnp.int32(KIND_SECURITY_WP), jnp.float32(60.0), smoke_cd)


def _load_kind_params(
    kind_i: jax.Array,
    is_bot_b: jax.Array,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Gather per-kind FireSupport config parameters for batched request validation."""
    shells = jnp.asarray(_KIND_SHELLS, dtype=jnp.int32)[kind_i]
    spread = jnp.asarray(_KIND_SPREAD, dtype=jnp.float32)[kind_i]
    delay = jnp.asarray(_KIND_DELAY, dtype=jnp.float32)[kind_i]
    duration = jnp.asarray(_KIND_DURATION, dtype=jnp.float32)[kind_i]
    jitter = jnp.asarray(_KIND_JITTER, dtype=jnp.float32)[kind_i]
    player_limit_tbl = jnp.asarray(_KIND_PLAYER_LIMIT, dtype=jnp.int32)
    bot_limit_tbl = jnp.asarray(_KIND_BOT_LIMIT, dtype=jnp.int32)
    player_wait_tbl = jnp.asarray(_KIND_PLAYER_WAIT, dtype=jnp.float32)
    bot_wait_tbl = jnp.asarray(_KIND_BOT_WAIT, dtype=jnp.float32)
    limit = jnp.where(is_bot_b, bot_limit_tbl[kind_i], player_limit_tbl[kind_i])
    team_wait = jnp.where(is_bot_b, bot_wait_tbl[kind_i], player_wait_tbl[kind_i])
    shell_kind = jnp.asarray(_KIND_SHELL_KIND, dtype=jnp.int8)[kind_i]
    return shells, spread, delay, duration, jitter, limit, team_wait, shell_kind


def request_fire_support(
    ext_state: FireSupportExtState,
    *,
    caller_idx: jax.Array,
    caller_team: jax.Array,
    is_bot: jax.Array,
    kind: jax.Array,
    target_pos: jax.Array,
    enable_wp: bool = False,
    valid_mask: jax.Array | None = None,
    has_sky: jax.Array | None = None,
) -> tuple[FireSupportExtState, jax.Array]:
    """Branchlessly validate and queue a fire-support barrage request per lane.

    Args:
        ext_state: Current ``FireSupportExtState`` for batch size ``B``.
        caller_idx: ``int32[B]`` agent slot index calling the barrage.
        caller_team: ``int8[B]`` team code (``TEAM_SECURITY`` or ``TEAM_INSURGENT``).
        is_bot: ``bool[B]`` True when the caller is on the bot team.
        kind: ``int32[B]`` call kind index (``KIND_SECURITY_SMOKE``, etc.).
        target_pos: ``float32[B, 3]`` marker detonation position.
        enable_wp: Static flag enabling ``security_wp`` calls (``test`` profile).
        valid_mask: Optional ``bool[B]`` selecting lanes issuing a request.
        has_sky: Optional ``bool[B]`` skybox check result; False refunds team count/wait.

    Returns:
        Updated ``FireSupportExtState`` and ``accepted: bool[B]``.
    """
    b = int(ext_state.clock.shape[0])
    batch_idx = jnp.arange(b, dtype=jnp.int32)
    req_mask = jnp.ones((b,), dtype=jnp.bool_) if valid_mask is None else valid_mask.astype(jnp.bool_)
    sky_ok = jnp.ones((b,), dtype=jnp.bool_) if has_sky is None else has_sky.astype(jnp.bool_)
    kind_i = jnp.clip(kind.astype(jnp.int32), 0, NUM_FIRE_SUPPORT_KINDS - 1)
    caller_i = jnp.clip(caller_idx.astype(jnp.int32), 0, int(ext_state.player_calls.shape[1]) - 1)
    team_slot = jnp.where(caller_team.astype(jnp.int32) == TEAM_INSURGENT, jnp.int32(1), jnp.int32(0))
    shells, spread, delay, duration, jitter, limit, team_wait, shell_kind = _load_kind_params(
        kind_i, is_bot.astype(jnp.bool_)
    )

    kind_enabled = (kind_i != jnp.int32(KIND_SECURITY_WP)) | jnp.bool_(enable_wp)
    cur_kind_calls = ext_state.kind_calls[batch_idx, kind_i]
    limit_ok = (limit == jnp.int32(0)) | (cur_kind_calls < limit)

    cur_team_ready = ext_state.team_ready_time[batch_idx, team_slot]
    team_wait_ok = ext_state.clock >= cur_team_ready

    cur_player_ready = ext_state.player_ready_time[batch_idx, caller_i]
    player_cd_ok = ext_state.clock >= cur_player_ready

    free_slots = ~ext_state.barrage_active
    has_free_slot = jnp.any(free_slots, axis=1)
    slot_idx = jnp.argmax(free_slots, axis=1).astype(jnp.int32)

    pre_ok = req_mask & kind_enabled & limit_ok & team_wait_ok & player_cd_ok & has_free_slot
    accepted = pre_ok & sky_ok

    # Player cooldown starts on request validation; team count and wait only commit on sky hit.
    cur_player_calls = ext_state.player_calls[batch_idx, caller_i]
    next_player_calls_val = cur_player_calls + jnp.int32(1)
    player_cd = fire_support_player_cooldown(next_player_calls_val, kind_i)
    next_player_calls = ext_state.player_calls.at[batch_idx, caller_i].set(
        jnp.where(pre_ok, next_player_calls_val, cur_player_calls)
    )
    next_player_ready = ext_state.player_ready_time.at[batch_idx, caller_i].set(
        jnp.where(pre_ok, ext_state.clock + player_cd, cur_player_ready)
    )

    cur_team_calls = ext_state.team_calls[batch_idx, team_slot]
    next_team_calls = ext_state.team_calls.at[batch_idx, team_slot].set(
        jnp.where(accepted, cur_team_calls + jnp.int32(1), cur_team_calls)
    )
    next_team_ready = ext_state.team_ready_time.at[batch_idx, team_slot].set(
        jnp.where(accepted, ext_state.clock + team_wait, cur_team_ready)
    )
    next_kind_calls = ext_state.kind_calls.at[batch_idx, kind_i].set(
        jnp.where(accepted, cur_kind_calls + jnp.int32(1), cur_kind_calls)
    )

    interval = duration / jnp.maximum((shells - jnp.int32(1)).astype(jnp.float32), jnp.float32(1.0))
    aim_target = target_pos.astype(jnp.float32).at[:, 2].add(jnp.float32(TARGET_HEIGHT_OFFSET))

    next_state = ext_state._replace(
        team_calls=next_team_calls,
        team_ready_time=next_team_ready,
        kind_calls=next_kind_calls,
        player_calls=next_player_calls,
        player_ready_time=next_player_ready,
        barrage_active=ext_state.barrage_active.at[batch_idx, slot_idx].set(
            jnp.where(accepted, True, ext_state.barrage_active[batch_idx, slot_idx])
        ),
        barrage_target=ext_state.barrage_target.at[batch_idx, slot_idx, :].set(
            jnp.where(accepted[:, None], aim_target, ext_state.barrage_target[batch_idx, slot_idx, :])
        ),
        barrage_shells_left=ext_state.barrage_shells_left.at[batch_idx, slot_idx].set(
            jnp.where(accepted, shells, ext_state.barrage_shells_left[batch_idx, slot_idx])
        ),
        barrage_spread=ext_state.barrage_spread.at[batch_idx, slot_idx].set(
            jnp.where(accepted, spread, ext_state.barrage_spread[batch_idx, slot_idx])
        ),
        barrage_interval=ext_state.barrage_interval.at[batch_idx, slot_idx].set(
            jnp.where(accepted, interval, ext_state.barrage_interval[batch_idx, slot_idx])
        ),
        barrage_jitter=ext_state.barrage_jitter.at[batch_idx, slot_idx].set(
            jnp.where(accepted, jitter, ext_state.barrage_jitter[batch_idx, slot_idx])
        ),
        barrage_timer=ext_state.barrage_timer.at[batch_idx, slot_idx].set(
            jnp.where(accepted, delay, ext_state.barrage_timer[batch_idx, slot_idx])
        ),
        barrage_shell_kind=ext_state.barrage_shell_kind.at[batch_idx, slot_idx].set(
            jnp.where(accepted, shell_kind, ext_state.barrage_shell_kind[batch_idx, slot_idx])
        ),
        barrage_caller_team=ext_state.barrage_caller_team.at[batch_idx, slot_idx].set(
            jnp.where(accepted, caller_team.astype(jnp.int8), ext_state.barrage_caller_team[batch_idx, slot_idx])
        ),
        barrage_caller_idx=ext_state.barrage_caller_idx.at[batch_idx, slot_idx].set(
            jnp.where(accepted, caller_i, ext_state.barrage_caller_idx[batch_idx, slot_idx])
        ),
    )
    return next_state, accepted


def _step_wp_zones(
    fs: FireSupportExtState,
    *,
    wp_spawn: jax.Array,
    impact_pos: jax.Array,
    agent_pos: jax.Array,
    team_mult: jax.Array,
    lane_active_k: jax.Array,
    dt_f: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance white-phosphorus burn zones and compute periodic zone damage."""
    cur_wp_active = jnp.where(wp_spawn, True, fs.wp_zone_active)
    cur_wp_pos = jnp.where(wp_spawn[..., None], impact_pos, fs.wp_zone_pos)
    cur_wp_age = jnp.where(wp_spawn, jnp.float32(0.0), fs.wp_zone_age)
    cur_wp_accum = jnp.where(wp_spawn, jnp.float32(0.0), fs.wp_zone_tick_accum)

    adv_wp_age = jnp.where(cur_wp_active & lane_active_k, cur_wp_age + dt_f, cur_wp_age)
    adv_wp_accum = jnp.where(cur_wp_active & lane_active_k, cur_wp_accum + dt_f, cur_wp_accum)
    wp_tick_now = cur_wp_active & lane_active_k & (adv_wp_accum >= jnp.float32(WP_ZONE_TICK_INTERVAL))
    age_frac = jnp.clip(adv_wp_age / jnp.float32(WP_ZONE_DURATION), jnp.float32(0.0), jnp.float32(1.0))
    wp_radius = jnp.float32(WP_ZONE_RADIUS_START) + age_frac * jnp.float32(WP_ZONE_RADIUS_END - WP_ZONE_RADIUS_START)
    wp_diff = agent_pos[:, None, :, :] - cur_wp_pos[:, :, None, :]
    wp_dist = jnp.sqrt(jnp.sum(wp_diff * wp_diff, axis=-1))
    in_wp_zone = wp_dist <= wp_radius[:, :, None]
    wp_slot_dmg = jnp.where(
        wp_tick_now[:, :, None] & in_wp_zone,
        jnp.float32(WP_ZONE_DAMAGE) * team_mult,
        jnp.float32(0.0),
    )
    next_wp_accum = jnp.where(wp_tick_now, adv_wp_accum - jnp.float32(WP_ZONE_TICK_INTERVAL), adv_wp_accum)
    next_wp_active = cur_wp_active & (adv_wp_age < jnp.float32(WP_ZONE_DURATION))
    return jnp.sum(wp_slot_dmg, axis=1), next_wp_active, cur_wp_pos, adv_wp_age, next_wp_accum


def _fire_support_on_tick(
    key: jax.Array,
    state: SimState,
    ext_state: Any,
    event: TickEvent,
    ctx: HookContext,
) -> tuple[SimState, FireSupportExtState]:
    del ctx
    fs: FireSupportExtState = ext_state
    b = int(state.tick.shape[0])
    dt_f = jnp.float32(event.dt)
    lane_active = event.active_lane.astype(jnp.bool_)
    lane_active_k = lane_active[:, None]
    next_clock = jnp.where(lane_active, fs.clock + dt_f, fs.clock)

    k_ang, k_dist, k_jit = jax.random.split(key, 3)
    angles = jax.random.uniform(
        k_ang,
        shape=(b, MAX_BARRAGES),
        dtype=jnp.float32,
        minval=0.0,
        maxval=MAX_SHELL_ANGLE,
    )
    u_dist = jax.random.uniform(k_dist, shape=(b, MAX_BARRAGES), dtype=jnp.float32)
    u_jit = jax.random.uniform(k_jit, shape=(b, MAX_BARRAGES), dtype=jnp.float32, minval=-1.0, maxval=1.0)

    dec_timer = jnp.where(fs.barrage_active & lane_active_k, fs.barrage_timer - dt_f, fs.barrage_timer)
    fire_now = fs.barrage_active & lane_active_k & (dec_timer <= jnp.float32(0.0)) & (fs.barrage_shells_left > 0)

    dist_off = u_dist * fs.barrage_spread
    dx = dist_off * jnp.cos(angles)
    dy = dist_off * jnp.sin(angles)
    impact_pos = fs.barrage_target + jnp.stack([dx, dy, jnp.zeros_like(dx)], axis=-1)

    diff = state.agents.pos[:, None, :, :] - impact_pos[:, :, None, :]
    dist_3d = jnp.sqrt(jnp.sum(diff * diff, axis=-1))
    is_wp = fs.barrage_shell_kind == jnp.int8(SHELL_WP)
    radius = jnp.where(is_wp, jnp.float32(WP_SHELL_RADIUS), jnp.float32(HE_SHELL_RADIUS))[:, :, None]
    base_dmg = jnp.where(is_wp, jnp.float32(WP_SHELL_DAMAGE), jnp.float32(HE_SHELL_DAMAGE))[:, :, None]
    falloff = jnp.clip(jnp.float32(1.0) - dist_3d / radius, jnp.float32(0.0), jnp.float32(1.0))
    same_team = state.agents.team[:, None, :] == fs.barrage_caller_team[:, :, None]
    team_mult = jnp.where(same_team, jnp.float32(SHELL_TEAM_DAMAGE_MULT), jnp.float32(1.0))
    shell_damage = jnp.sum(jnp.where(fire_now[:, :, None], base_dmg * falloff * team_mult, jnp.float32(0.0)), axis=1)

    next_shells_left = jnp.where(fire_now, fs.barrage_shells_left - jnp.int32(1), fs.barrage_shells_left)
    next_barrage_active = fs.barrage_active & (next_shells_left > jnp.int32(0))
    jittered_interval = jnp.maximum(
        fs.barrage_interval * (jnp.float32(1.0) + u_jit * fs.barrage_jitter),
        jnp.float32(0.0),
    )
    next_barrage_timer = jnp.where(fire_now, jittered_interval, dec_timer)

    wp_damage, next_wp_active, cur_wp_pos, adv_wp_age, next_wp_accum = _step_wp_zones(
        fs,
        wp_spawn=fire_now & is_wp,
        impact_pos=impact_pos,
        agent_pos=state.agents.pos,
        team_mult=team_mult,
        lane_active_k=lane_active_k,
        dt_f=dt_f,
    )
    total_dmg = shell_damage + wp_damage
    can_hit = lane_active_k & state.agents.alive & state.agents.active_mask & (total_dmg > jnp.float32(0.0))
    next_hp = jnp.clip(state.agents.health - total_dmg, jnp.float32(0.0), jnp.float32(FULL_HEALTH))
    agents_out = state.agents._replace(
        health=jnp.where(can_hit, next_hp, state.agents.health),
        alive=jnp.where(can_hit, next_hp > jnp.float32(0.0), state.agents.alive),
    )
    next_fs = fs._replace(
        clock=next_clock,
        barrage_active=next_barrage_active,
        barrage_shells_left=next_shells_left,
        barrage_timer=next_barrage_timer,
        wp_zone_active=next_wp_active,
        wp_zone_pos=cur_wp_pos,
        wp_zone_age=adv_wp_age,
        wp_zone_tick_accum=next_wp_accum,
    )
    return state._replace(agents=agents_out), next_fs


def make_fire_support_extension(*, profile: ProfileName = "main") -> PluginExtensionSpec:
    """Create the ``FireSupport`` server-plugin extension spec for ``main`` or ``test``."""
    resolved = _validate_profile(profile)
    enable_wp = resolved == "test"

    def _init(key: jax.Array, batch_size: int, ctx: HookContext) -> FireSupportExtState:
        del key
        return _zero_fire_support_state(batch_size, ctx.config.caps.agents)

    def _on_round_start(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        ctx: HookContext,
    ) -> tuple[SimState, FireSupportExtState]:
        del key, ext_state, ctx
        b, a = state.agents.alive.shape
        return state, _zero_fire_support_state(int(b), int(a))

    return PluginExtensionSpec(
        name=EXT_FIRE_SUPPORT,
        version=VERSION_FIRE_SUPPORT,
        hooks=("state_init", "on_round_start", "on_tick"),
        default_settings={
            "enable_wp": enable_wp,
            "team_damage_mult": SHELL_TEAM_DAMAGE_MULT,
            "he_damage": HE_SHELL_DAMAGE,
            "he_radius": HE_SHELL_RADIUS,
            "wp_damage": WP_SHELL_DAMAGE,
            "wp_radius": WP_SHELL_RADIUS,
        },
        state_init=_init,
        on_round_start=_on_round_start,
        on_tick=_fire_support_on_tick,
    )


def _burn_on_tick(
    key: jax.Array,
    state: SimState,
    ext_state: Any,
    event: TickEvent,
    ctx: HookContext,
) -> tuple[SimState, BurnExtState]:
    del key
    burn: BurnExtState = ext_state
    dt_f = jnp.float32(event.dt)
    lane_active = event.active_lane.astype(jnp.bool_)
    lane_active_a = lane_active[:, None]

    ignite_dur = jnp.float32(float(ctx.settings["ignite_duration"]))
    flame_dmg = jnp.float32(float(ctx.settings["flame_tick_damage"]))
    spread_interval = jnp.float32(float(ctx.settings["spread_interval"]))
    spread_radius = jnp.float32(float(ctx.settings["spread_radius"]))

    is_prone = state.agents.stance == jnp.int8(STANCE_PRONE)
    valid_agent = state.agents.alive & state.agents.active_mask

    # Going prone immediately extinguishes fire.
    after_prone = jnp.where(is_prone | ~valid_agent, jnp.float32(0.0), burn.burn_remaining)
    burning_now = lane_active_a & (after_prone > jnp.float32(0.0))

    # Apply flame DoT while burning.
    next_hp = jnp.clip(state.agents.health - flame_dmg, jnp.float32(0.0), jnp.float32(FULL_HEALTH))
    agents_out = state.agents._replace(
        health=jnp.where(burning_now, next_hp, state.agents.health),
        alive=jnp.where(burning_now, next_hp > jnp.float32(0.0), state.agents.alive),
    )
    dec_remaining = jnp.where(burning_now, jnp.maximum(after_prone - dt_f, jnp.float32(0.0)), after_prone)

    # Every 1.0 s a burning player ignites any non-prone player within 95 units (either team).
    adv_accum = jnp.where(lane_active, burn.spread_accum + dt_f, burn.spread_accum)
    do_spread = lane_active & (adv_accum >= spread_interval)
    next_accum = jnp.where(do_spread, adv_accum - spread_interval, adv_accum)

    pos = state.agents.pos
    a = int(pos.shape[1])
    diff = pos[:, :, None, :] - pos[:, None, :, :]
    dist_sq = jnp.sum(diff * diff, axis=-1)
    not_self = ~jnp.eye(a, dtype=jnp.bool_)[None, :, :]
    within_radius = not_self & (dist_sq <= (spread_radius * spread_radius))
    src_burning = burning_now[:, :, None]
    dst_eligible = (agents_out.alive & agents_out.active_mask & ~is_prone)[:, None, :]
    ignited_by_spread = jnp.any(do_spread[:, None, None] & src_burning & dst_eligible & within_radius, axis=1)

    next_remaining = jnp.where(ignited_by_spread, ignite_dur, dec_remaining)
    next_remaining = jnp.where(agents_out.alive & agents_out.active_mask, next_remaining, jnp.float32(0.0))
    return (
        state._replace(agents=agents_out),
        BurnExtState(burn_remaining=next_remaining, spread_accum=next_accum),
    )


def make_burn_extension() -> PluginExtensionSpec:
    """Create the ``gg2_burn`` fire-spread and prone-extinguish plugin extension."""

    def _init(key: jax.Array, batch_size: int, ctx: HookContext) -> BurnExtState:
        del key
        a = ctx.config.caps.agents
        return BurnExtState(
            burn_remaining=jnp.zeros((batch_size, a), dtype=jnp.float32),
            spread_accum=jnp.zeros((batch_size,), dtype=jnp.float32),
        )

    def _on_round_start(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        ctx: HookContext,
    ) -> tuple[SimState, BurnExtState]:
        del key, ext_state, ctx
        b, a = state.agents.alive.shape
        return state, BurnExtState(
            burn_remaining=jnp.zeros((int(b), int(a)), dtype=jnp.float32),
            spread_accum=jnp.zeros((int(b),), dtype=jnp.float32),
        )

    def _on_damage(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        event: DamageEvent,
        ctx: HookContext,
    ) -> tuple[DamageEvent, BurnExtState]:
        del key
        burn: BurnExtState = ext_state
        ignite_dur = jnp.float32(float(ctx.settings["ignite_duration"]))
        flame_dmg = jnp.float32(float(ctx.settings["flame_tick_damage"]))

        has_fire = (event.blast_damage > jnp.float32(0.0)) & state.agents.alive & state.agents.active_mask
        already_burning = burn.burn_remaining > jnp.float32(0.0)
        next_remaining = jnp.where(has_fire, ignite_dur, burn.burn_remaining)

        clamp_flame = already_burning & has_fire
        non_blast = jnp.maximum(event.damage - event.blast_damage, jnp.float32(0.0))
        next_damage = jnp.where(clamp_flame, non_blast + flame_dmg, event.damage)
        next_blast = jnp.where(clamp_flame, flame_dmg, event.blast_damage)
        return (
            event._replace(damage=next_damage, blast_damage=next_blast),
            BurnExtState(burn_remaining=next_remaining, spread_accum=burn.spread_accum),
        )

    def _on_death(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        event: DeathEvent,
        ctx: HookContext,
    ) -> tuple[SimState, BurnExtState]:
        del key, ctx
        burn: BurnExtState = ext_state
        return state, BurnExtState(
            burn_remaining=jnp.where(event.died, jnp.float32(0.0), burn.burn_remaining),
            spread_accum=burn.spread_accum,
        )

    def _on_spawn(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        event: SpawnEvent,
        ctx: HookContext,
    ) -> tuple[SimState, BurnExtState]:
        del key, ctx
        burn: BurnExtState = ext_state
        return state, BurnExtState(
            burn_remaining=jnp.where(event.spawned, jnp.float32(0.0), burn.burn_remaining),
            spread_accum=burn.spread_accum,
        )

    return PluginExtensionSpec(
        name=EXT_BURN,
        version=VERSION_BURN,
        hooks=("state_init", "on_round_start", "on_tick", "on_damage", "on_death", "on_spawn"),
        default_settings={
            "ignite_duration": BURN_IGNITE_DURATION,
            "flame_tick_damage": BURN_FLAME_TICK_DAMAGE,
            "spread_interval": BURN_SPREAD_INTERVAL,
            "spread_radius": BURN_SPREAD_RADIUS,
        },
        state_init=_init,
        on_round_start=_on_round_start,
        on_tick=_burn_on_tick,
        on_damage=_on_damage,
        on_death=_on_death,
        on_spawn=_on_spawn,
    )


def ied_falloff_damage(
    damage: jax.Array,
    dist: jax.Array,
    *,
    falloff_dist: float = IED_FALLOFF_DIST_MAIN,
    falloff_factor: float = IED_FALLOFF_FACTOR,
) -> jax.Array:
    """Compute exponential IED blast falloff: ``damage / factor**(dist / falloff_dist)``."""
    safe_dist = jnp.maximum(dist.astype(jnp.float32), jnp.float32(0.0))
    exponent = safe_dist / jnp.float32(falloff_dist)
    return damage.astype(jnp.float32) / jnp.power(jnp.float32(falloff_factor), exponent)


def bomber_bullet_damage(
    damage: jax.Array,
    is_headshot: jax.Array,
    *,
    head_mult: float = BOMBER_HEAD_MULT,
    body_damage: float = BOMBER_BODY_DAMAGE,
) -> jax.Array:
    """Apply bomber hitgroup damage override: ``head_mult * damage`` on head, else fixed body damage."""
    dmg_f = damage.astype(jnp.float32)
    return jnp.where(is_headshot.astype(jnp.bool_), dmg_f * jnp.float32(head_mult), jnp.float32(body_damage))


def one_shot_weapon_damage(
    damage: jax.Array,
    is_one_shot: jax.Array,
    *,
    one_shot_damage: float = ONE_SHOT_DAMAGE,
) -> jax.Array:
    """Override damage to ``one_shot_damage`` (default 1024.0) for listed one-shot weapons."""
    return jnp.where(is_one_shot.astype(jnp.bool_), jnp.float32(one_shot_damage), damage.astype(jnp.float32))


def make_damage_mod_extension(
    *,
    profile: ProfileName = "main",
    team_damage_divisor: float = TEAM_DAMAGE_DIVISOR,
    ied_falloff_factor: float = IED_FALLOFF_FACTOR,
    one_shot_damage: float = ONE_SHOT_DAMAGE,
    bomber_head_mult: float = BOMBER_HEAD_MULT,
    bomber_body_damage: float = BOMBER_BODY_DAMAGE,
) -> PluginExtensionSpec:
    """Create the stateless ``gg2_damage`` server-plugin extension spec."""
    resolved = _validate_profile(profile)
    ied_falloff_dist = IED_FALLOFF_DIST_TEST if resolved == "test" else IED_FALLOFF_DIST_MAIN

    def _on_damage(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        event: DamageEvent,
        ctx: HookContext,
    ) -> tuple[DamageEvent, Any]:
        del key
        divisor = jnp.float32(float(ctx.settings["team_damage_divisor"]))
        team = state.agents.team
        sec_ff = jnp.sum(
            jnp.where(team == jnp.int8(TEAM_SECURITY), event.team_damage, jnp.float32(0.0)),
            axis=1,
            keepdims=True,
        )
        ins_ff = jnp.sum(
            jnp.where(team == jnp.int8(TEAM_INSURGENT), event.team_damage, jnp.float32(0.0)),
            axis=1,
            keepdims=True,
        )
        victim_team_ff = jnp.where(team == jnp.int8(TEAM_SECURITY), sec_ff, jnp.float32(0.0)) + jnp.where(
            team == jnp.int8(TEAM_INSURGENT), ins_ff, jnp.float32(0.0)
        )
        ff_bullet = jnp.minimum(event.bullet_damage, victim_team_ff)
        reduction = ff_bullet * (jnp.float32(1.0) - jnp.float32(1.0) / divisor)
        next_damage = jnp.maximum(event.damage - reduction, jnp.float32(0.0))
        next_bullet = jnp.maximum(event.bullet_damage - reduction, jnp.float32(0.0))
        return event._replace(damage=next_damage, bullet_damage=next_bullet), ext_state

    return PluginExtensionSpec(
        name=EXT_DAMAGE,
        version=VERSION_DAMAGE,
        hooks=("on_damage",),
        default_settings={
            "team_damage_divisor": team_damage_divisor,
            "ied_falloff_factor": ied_falloff_factor,
            "ied_falloff_dist": ied_falloff_dist,
            "defib_team_damage": DEFIB_TEAM_DAMAGE,
            "one_shot_damage": one_shot_damage,
            "bomber_head_mult": bomber_head_mult,
            "bomber_body_damage": bomber_body_damage,
        },
        on_damage=_on_damage,
    )


def make_cache_protect_extension() -> PluginExtensionSpec:
    """Create the stateless ``gg2_cache_protect`` extension zeroing cache damage during counterattacks."""

    def _on_damage(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        event: DamageEvent,
        ctx: HookContext,
    ) -> tuple[DamageEvent, Any]:
        del key, ctx
        protected = jnp.where(state.objectives.counterattack, jnp.float32(0.0), event.cache_damage)
        return event._replace(cache_damage=protected), ext_state

    return PluginExtensionSpec(
        name=EXT_CACHE_PROTECT,
        version=VERSION_CACHE_PROTECT,
        hooks=("on_damage",),
        on_damage=_on_damage,
    )


def make_server_profile(profile: ProfileName = "main") -> ServerProfile:
    """Build a ``ServerProfile`` containing FireSupport, burn, damage-mod, and cache-protect extensions."""
    resolved = _validate_profile(profile)
    return ServerProfile(
        name=resolved,
        extensions=(
            make_fire_support_extension(profile=resolved),
            make_burn_extension(),
            make_damage_mod_extension(profile=resolved),
            make_cache_protect_extension(),
        ),
    )


__all__ = [
    "BOMBER_BODY_DAMAGE",
    "BOMBER_HEAD_MULT",
    "BURN_FLAME_TICK_DAMAGE",
    "BURN_IGNITE_DURATION",
    "BURN_SPREAD_INTERVAL",
    "BURN_SPREAD_RADIUS",
    "DEFIB_TEAM_DAMAGE",
    "EXT_BURN",
    "EXT_CACHE_PROTECT",
    "EXT_DAMAGE",
    "EXT_FIRE_SUPPORT",
    "HE_SHELL_DAMAGE",
    "HE_SHELL_PEN_RADIUS",
    "HE_SHELL_RADIUS",
    "IED_FALLOFF_DIST_MAIN",
    "IED_FALLOFF_DIST_TEST",
    "IED_FALLOFF_FACTOR",
    "KIND_INSURGENT_SMOKE",
    "KIND_SECURITY_SMOKE",
    "KIND_SECURITY_WP",
    "MAX_BARRAGES",
    "NUM_FIRE_SUPPORT_KINDS",
    "ONE_SHOT_DAMAGE",
    "SHELL_HE",
    "SHELL_TEAM_DAMAGE_MULT",
    "SHELL_WP",
    "TEAM_DAMAGE_DIVISOR",
    "VERSION_BURN",
    "VERSION_CACHE_PROTECT",
    "VERSION_DAMAGE",
    "VERSION_FIRE_SUPPORT",
    "WP_SHELL_DAMAGE",
    "WP_SHELL_RADIUS",
    "WP_ZONE_DAMAGE",
    "WP_ZONE_DURATION",
    "WP_ZONE_RADIUS_END",
    "WP_ZONE_RADIUS_START",
    "WP_ZONE_TICK_INTERVAL",
    "BurnExtState",
    "FireSupportExtState",
    "ProfileName",
    "bomber_bullet_damage",
    "fire_support_player_cooldown",
    "ied_falloff_damage",
    "make_burn_extension",
    "make_cache_protect_extension",
    "make_damage_mod_extension",
    "make_fire_support_extension",
    "make_server_profile",
    "one_shot_weapon_damage",
    "request_fire_support",
]
