"""Pure-JAX ballistics, recoil, reload, and branchless hit resolution for the GPU core.

Executes fire cycles, tactical/dry reloads, weapon switches, sights-up/bipod spread
and recoil dynamics, pairwise ``(B, A, A)`` hit resolution with distance falloff,
hitgroup and armour multipliers, friendly-fire quarter-damage scaling, and suppression
without ``while_loop``, ``lax.cond``, 64-bit arithmetic, or host synchronization.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim import theater_reads, weapon_slots
from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._cuda_ballistics import cuda_ballistics_step, supports_cuda_ballistics
from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._movement_constants import CRAWL_LOWER_SECONDS, clamp_pitch, wrap_yaw
from mapgen.sim.core.ballistics_pallas import (
    _prepare_ballistics_obstacles,
    ballistics_damage_and_accumulate_pallas,
    ballistics_pairwise_select_pallas,
    resolve_ballistics_use_pallas,
)
from mapgen.sim.core.bvh import bvh_segments_blocked
from mapgen.sim.core.doors import (
    active_breakable_blocks,
    active_door_blocks,
    ray_hits_aabb,
)
from mapgen.sim.core.sight import geometric_los_pairs
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    CLOSED_DOOR_DAMAGE_SCALE,
    INTACT_CRATE_DAMAGE_SCALE,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_NONE,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    AgentState,
    PerceptionState,
    SimConfig,
    SimStaticTables,
    WeaponSubState,
    WorldDynamicState,
    in_team_spawn_area,
    init_spare_mags,
)
from mapgen.sim.guns import BOT_DRAW_RATE
from mapgen.sim.hullfield import CELL, STANCE_HEIGHTS
from mapgen.sim.jaxsuppression import MAX_LEVEL, NEAR_MISS_RADIUS
from mapgen.sim.stamina import DAMAGE_TAKE_FRAC

# Maximum screen roll angle (degrees) at full lean (|lean| == 1.0), turning recoil kick sideways.
LEAN_ROLL_MAX_DEG: Final = 10.0

# Aim hitgroup indices matching CombatAction.aim_group.
GROUP_CHEST: Final = 0
GROUP_HEAD: Final = 1
GROUP_LIMB: Final = 2

# Reload state codes matching WeaponSubState.reload_kind.
RELOAD_NONE: Final = 0
RELOAD_TACTICAL: Final = 1
RELOAD_DRY: Final = 2
RELOAD_LOW_AMMO: Final = 3
RELOAD_ROUND_INSERT: Final = 4
RELOAD_ROUND_FINISH: Final = 5
RELOAD_SECOND_CLIP: Final = 6

# Fire cooldown block (seconds) applied when reload is pressed without spare ammo.
NO_SPARE_RELOAD_BLOCK_SECONDS: Final = 0.5
# Float32 timer completion tolerance so exact multiples of dt (e.g. 0.3s / 0.1s) do not drift by 1 ULP.
_TIMER_EPS: Final = 1e-6

# Default eye heights (world units) when motor.eye_height has not been initialized.
_DEFAULT_EYE_STAND: Final = 64.0
_DEFAULT_EYE_CROUCH: Final = 44.0
_DEFAULT_EYE_PRONE: Final = 18.0

# Player body cylinder geometry fitted to measured per-stance front/side hit-group profiles.
# Each band tuple is (radius, z_lo, z_hi) in world units above target feet.
_BODY_HEIGHT_STAND: Final = float(STANCE_HEIGHTS[0])
_BODY_HEIGHT_CROUCH: Final = float(STANCE_HEIGHTS[1])
_BODY_HEIGHT_PRONE: Final = float(STANCE_HEIGHTS[2])
_CHEST_AIM_FRAC_STAND: Final = 0.60
_CHEST_AIM_FRAC_CROUCH: Final = 0.59
_CHEST_AIM_FRAC_PRONE: Final = 0.525
CROUCH_ADS_HEAD_Z_LO: Final = 52.0
CROUCH_ADS_HEAD_Z_HI: Final = 61.0

_STAND_HEAD: Final = (3.9, 65.0, 75.0)
_STAND_CHEST: Final = (9.1, 51.0, 65.0)
_STAND_STOMACH: Final = (9.5, 35.0, 51.0)
_STAND_LEGS: Final = (7.0, 0.0, 35.0)

_CROUCH_HEAD: Final = (4.0, 39.0, 49.0)
_CROUCH_CHEST: Final = (9.8, 27.0, 39.0)
_CROUCH_STOMACH: Final = (11.8, 13.0, 27.0)
_CROUCH_LEGS: Final = (11.0, 0.0, 13.0)

_CROUCH_ADS_HEAD: Final = (4.0, CROUCH_ADS_HEAD_Z_LO, CROUCH_ADS_HEAD_Z_HI)
_CROUCH_ADS_CHEST: Final = (9.8, 27.0, CROUCH_ADS_HEAD_Z_LO)

_PRONE_HEAD: Final = (3.7, 15.0, 21.0)
_PRONE_CHEST: Final = (12.1, 7.0, 15.0)
_PRONE_STOMACH: Final = (0.0, 7.0, 7.0)
_PRONE_LEGS: Final = (26.4, 0.0, 7.0)

# Engine default friendly-fire damage scales (mp_friendlyfire_damage = 0.25,
# mp_friendlyfire_damage_spawnarea = 0.0).
DEFAULT_FRIENDLY_FIRE_SCALE: Final = 0.25
DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE: Final = 0.0

# Recoil and spread multipliers when aiming down sights, crouching, prone, moving, or resting on a bipod.
_ADS_RECOIL_SCALE: Final = 0.45
_CROUCH_RECOIL_SCALE: Final = 0.75
_PRONE_RECOIL_SCALE: Final = 0.40
_BIPOD_RECOIL_SCALE: Final = 0.35
_BIPOD_SPREAD_SCALE: Final = 0.35
_DEFAULT_RECOIL_AIM_PUNCH: Final = 0.55
_DEFAULT_RECOIL_MOVE_SCALE: Final = 1.6
_DEFAULT_RECOIL_MAX_SCALE: Final = 2.0
_RECOIL_MOVE_FULL_SPEED: Final = 180.0
_RECOIL_LEAN_DEAD: Final = 0.01
_RECOIL_LEAN_GAIN: Final = 1.0101
_MAX_BALLISTIC_RANGE: Final = 4096.0

# Barrel-obstruction weapon-lowering thresholds matching engine measurements.
# Pitch uses negative-down / positive-up convention: prone looking down past -38 deg
# or a forward barrel ray hitting solid geometry within 22 units lowers the weapon.
PRONE_FLOOR_BLOCK_PITCH_DEG: Final = -38.0
BARREL_BLOCK_DISTANCE: Final = 22.0


def _default_theater_melee_entry() -> dict[str, Any]:
    """Select the default combat melee weapon from theater_reads via weapon_slots (not hardcoded to one knife)."""
    weapons = theater_reads.load().get("weapons", {})
    slot_map = weapon_slots.load().get("weapons", {})
    melee_names = sorted(
        name
        for name, entry in weapons.items()
        if isinstance(entry, Mapping)
        and isinstance(entry.get("melee"), Mapping)
        and isinstance(slot_map.get(name), Mapping)
        and slot_map[name].get("slot") == "melee"
    )
    # Prefer combat knives (highest damage/backstab) over utility melee (e.g. defib) when multiple exist.
    if melee_names:
        best = max(
            melee_names,
            key=lambda n: (
                float(weapons[n]["melee"].get("MeleeDamage", {}).get("value", 0.0)),
                float(weapons[n]["melee"].get("MeleeDamageBehindBonus", {}).get("value", 0.0)),
            ),
        )
        return dict(weapons[best]["melee"])
    return {}


def _extract_melee_values(entry: Mapping[str, Any]) -> tuple[float, float, float] | None:
    """Extract ``(damage, behind_bonus, range)`` from a weapon_stats entry, or ``None`` if absent."""
    vals = entry.get("values")
    if not isinstance(vals, Mapping) or "melee/meleedamage" not in vals or "melee/meleerange" not in vals:
        return None
    return (
        float(vals["melee/meleedamage"]),
        float(vals.get("melee/meleedamagebehindbonus", 0.0)),
        float(vals["melee/meleerange"]),
    )


def resolve_theater_melee_stats(
    weapon_stats_doc: Mapping[str, Any] | None = None,
    *,
    melee_weapon_name: str | None = None,
) -> tuple[float, float, float, bool]:
    """Return ``(front_damage, behind_bonus, theater_range, has_melee)`` from a theater's melee slot.

    Pass ``melee_weapon_name=""`` when a kit carries no melee weapon (returns ``has_melee=False``).
    When ``weapon_stats_doc`` has no melee-slot weapons at all, also returns ``has_melee=False``.
    """
    if melee_weapon_name == "":
        return 0.0, 0.0, 0.0, False
    if weapon_stats_doc is None:
        return KNIFE_DAMAGE_FRONT, KNIFE_DAMAGE_BEHIND_BONUS, KNIFE_THEATER_RANGE, True
    weapons = weapon_stats_doc.get("weapons")
    if not isinstance(weapons, Mapping):
        return 0.0, 0.0, 0.0, False
    if melee_weapon_name is not None:
        raw = weapons.get(melee_weapon_name)
        extracted = _extract_melee_values(raw) if isinstance(raw, Mapping) else None
        return (extracted[0], extracted[1], extracted[2], True) if extracted is not None else (0.0, 0.0, 0.0, False)

    slot_map = weapon_slots.load().get("weapons", {})
    candidates: list[tuple[int, float, float, float]] = []
    for name in sorted(weapons):
        entry = weapons[name]
        if not isinstance(entry, Mapping):
            continue
        is_melee = entry.get("type") == "melee" or entry.get("class") == "melee"
        if not is_melee and isinstance(slot_map.get(name), Mapping):
            is_melee = slot_map[name].get("slot") == "melee"
        extracted = _extract_melee_values(entry) if is_melee else None
        if extracted is None:
            continue
        sounds = entry.get("sounds")
        is_knife_sound = int(isinstance(sounds, Mapping) and sounds.get("shot_single") == "weapon_knife.single")
        candidates.append((is_knife_sound, extracted[0], extracted[1], extracted[2]))
    if not candidates:
        return 0.0, 0.0, 0.0, False
    _, dmg, bonus, rng = max(candidates, key=lambda c: (c[0], c[1], c[2]))
    return dmg, bonus, rng, True


# Knife melee parameters: read theater-backed values from the theater's melee slot
# and pair with live-measured timings/cone/stance-reach offsets for values absent from the theater.
_THEATER_KNIFE_MELEE: Final[dict[str, Any]] = _default_theater_melee_entry()
KNIFE_THEATER_RANGE: Final[float] = float(_THEATER_KNIFE_MELEE.get("MeleeRange", {}).get("value", 75.0))
KNIFE_DAMAGE_FRONT: Final[float] = float(_THEATER_KNIFE_MELEE.get("MeleeDamage", {}).get("value", 60.0))
KNIFE_DAMAGE_BEHIND_BONUS: Final[float] = float(
    _THEATER_KNIFE_MELEE.get("MeleeDamageBehindBonus", {}).get("value", 200.0)
)
KNIFE_DAMAGE_BACKSTAB: Final[float] = KNIFE_DAMAGE_FRONT + KNIFE_DAMAGE_BEHIND_BONUS
# Live-measured constants not encoded in theater_reads.json:
KNIFE_WINDUP_SECONDS: Final[float] = 0.19
KNIFE_COOLDOWN_SECONDS: Final[float] = 0.875
_KNIFE_STAND_REACH_OFFSET: Final[float] = 4.0  # +4 u -> 79.0 u standing
_KNIFE_CROUCH_ON_STAND_REACH_OFFSET: Final[float] = 16.0  # +16 u -> 91.0 u crouched attacker vs standing target
_KNIFE_PRONE_REACH_OFFSET: Final[float] = 10.0  # +10 u -> 85.0 u prone (or crouched vs non-standing)
KNIFE_REACH_STAND: Final[float] = KNIFE_THEATER_RANGE + _KNIFE_STAND_REACH_OFFSET  # 79.0 u
KNIFE_REACH_CROUCH_ON_STAND: Final[float] = KNIFE_THEATER_RANGE + _KNIFE_CROUCH_ON_STAND_REACH_OFFSET  # 91.0 u
KNIFE_REACH_PRONE: Final[float] = KNIFE_THEATER_RANGE + _KNIFE_PRONE_REACH_OFFSET  # 85.0 u
KNIFE_REACH_LOW: Final[float] = KNIFE_REACH_PRONE  # backwards-compatible alias
KNIFE_HIT_CONE_HALF_DEG: Final[float] = 40.0
KNIFE_DRAW_TIME: Final[float] = 1.10

# Launcher carry class codes shared by LauncherTables.carry_kind.
LAUNCHER_CARRY_SEPARATE: Final = 0
LAUNCHER_CARRY_UNDERBARREL: Final = 1

# Launcher ordnance class codes shared by LauncherTables.ordnance_class.
LAUNCHER_CLASS_ROCKET: Final = 0
LAUNCHER_CLASS_GL_40MM_HE: Final = 1
LAUNCHER_CLASS_GL_40MM_SMOKE: Final = 2
LAUNCHER_CLASS_GL_40MM_INCID: Final = 3


class LauncherTables(NamedTuple):
    """Read-only per-launcher physical, timing, and host-compatibility tables.

    Launcher rows carry leading axis ``L``. All floating-point arrays use ``float32``
    and integer arrays use ``int32``, ``int16``, or ``int8``.
    """

    carry_kind: jax.Array  # int8[L]  0=separate, 1=underbarrel
    underbarrel_kind: jax.Array  # int8[L]  UNDERBARREL_* code (0 for separate launchers)
    ordnance_class: jax.Array  # int8[L]  0=rocket, 1=40mm_he, 2=40mm_smoke, 3=40mm_incid
    single_use: jax.Array  # bool[L]  True for disposable launchers (AT4, LAW)
    clip_rounds: jax.Array  # int16[L]  rounds loaded per tube/clip
    clips_carried: jax.Array  # int16[L]  spare rounds carried
    start_speed: jax.Array  # float32[L]  launch speed (units/s)
    top_speed: jax.Array  # float32[L]  terminal speed for accelerating rockets (units/s)
    gravity: jax.Array  # float32[L]  gravity acceleration (units/s^2, 0 for rockets)
    arming_distance: jax.Array  # float32[L]  minimum arming distance (units, 0 for rockets)
    arming_delay: jax.Array  # float32[L]  minimum arming delay (seconds, 0 for rockets)
    blast_damage: jax.Array  # float32[L]  detonation damage (0 for smoke)
    blast_radius: jax.Array  # float32[L]  detonation damage radius (units)
    switch_time: jax.Array  # float32[L]  seconds to switch to launcher
    switch_out_time: jax.Array  # float32[L]  seconds to switch away from launcher
    reload_time: jax.Array  # float32[L]  seconds to reload (0 for single-use)
    host_weapon_mask: jax.Array | None = None  # bool[L, W]  True when firearm w can mount underbarrel launcher l


class BallisticsTables(NamedTuple):
    """Read-only per-weapon and combat rule tables for ``step_ballistics``.

    Weapon rows carry leading axis ``W``. All floating-point arrays use ``float32``
    and integer arrays use ``int32`` or ``int16``.
    """

    clip_size: jax.Array  # int16[W]
    fire_interval: jax.Array  # float32[W]  seconds between shots
    reload_time_tactical: jax.Array  # float32[W]  seconds for reload with round chambered
    reload_time_dry: jax.Array  # float32[W]  seconds for reload from empty clip
    draw_time: jax.Array  # float32[W]  seconds to draw after switching slot
    sights_time: jax.Array  # float32[W]  seconds to raise or lower sights
    base_damage: jax.Array  # float32[W]  damage at or closer than falloff_start
    min_damage: jax.Array  # float32[W]  damage at or beyond falloff_end
    falloff_start: jax.Array  # float32[W]  distance where falloff begins (units)
    falloff_end: jax.Array  # float32[W]  distance where falloff finishes (units)
    hitgroup_mult: jax.Array  # float32[W, 3]  multipliers for (chest, head, limb)
    penetration_power: jax.Array  # float32[W]  penetration power against armour
    recoil_pitch_per_shot: jax.Array  # float32[W]  pitch degrees added per shot
    recoil_yaw_per_shot: jax.Array  # float32[W]  max yaw degrees jitter per shot
    recoil_recover_rate: jax.Array  # float32[W]  degrees per second recoil recovery
    spread_hip: jax.Array  # float32[W]  base tan half-angle spread at hip
    spread_ads: jax.Array  # float32[W]  base tan half-angle spread with sights up
    spread_per_shot: jax.Array  # float32[W]  dynamic spread added per shot
    spread_recover_rate: jax.Array  # float32[W]  spread recovery rate per second
    suppression_increment: jax.Array  # float32[W]  suppression added on near-miss/hit
    armour_loss: jax.Array  # float32[]  penetration_power_loss of target armour (0 = none)
    armour_hitgroup_mult: jax.Array  # float32[3]  armour multipliers for (chest, head, limb)
    armour_pen_damage_scale: jax.Array  # float32[]  multiplier when bullet penetrates armour
    friendly_fire_scale: jax.Array  # float32[]  damage multiplier for teammates
    slot_weapon_id: jax.Array | None = None  # int32[S]  optional slot -> weapon_id map
    agent_armour_loss: jax.Array | None = None  # float32[B, A]  optional per-agent armour loss
    defender_damage_scale: jax.Array | None = None  # float32[]  damage multiplier for non-attackers (default 1.0)
    defender_spread_scale: jax.Array | None = None  # float32[]  spread multiplier for non-attackers (default 1.0)
    closed_bolt: jax.Array | None = None  # bool[W]  True when gun keeps a chambered round on tactical reload
    single_round: jax.Array | None = None  # bool[W]  True for shell/round-by-round loaders using loose reserve
    friendly_fire_spawn_scale: jax.Array | None = None  # float32[]  FF damage multiplier inside own spawn area
    is_shotgun: jax.Array | None = None  # bool[W]  True for shotguns / multi-pellet firearms
    can_reload_crawl: jax.Array | None = None  # bool[W]  True when weapon may start reload while crawling
    can_reload_sprint: jax.Array | None = None  # bool[W]  True when weapon may start/continue reload while sprinting
    can_reload_jump: jax.Array | None = None  # bool[W]  True when weapon may start reload while airborne
    recoil_aim_punch: jax.Array | None = None  # float32[W]  share of vertical kick going to aim punch [0, 1]
    recoil_base_scale: jax.Array | None = None  # float32[W]  RecoilBaseFracByWeight at carried weight
    recoil_move_scale: jax.Array | None = None  # float32[W]  RecoilMoveFracByWeight at carried weight
    recoil_stand_scale: jax.Array | None = None  # float32[W]  RecoilStandFracByWeight at carried weight
    recoil_crouch_scale: jax.Array | None = None  # float32[W]  RecoilCrouchFracByWeight at carried weight
    recoil_prone_scale: jax.Array | None = None  # float32[W]  RecoilProneFracByWeight at carried weight
    recoil_max_scale: jax.Array | None = None  # float32[W]  RecoilMaxFracByWeight scale cap
    recoil_bipod_scale: jax.Array | None = None  # float32[W]  RecoilBipodFracByWeight when bipod deployed
    secondary_weapon_ids: jax.Array | None = None  # int32[S_sec]  weapon indices eligible for slot 1 (secondary)
    launcher_tables: Any = None  # optional LauncherTables per-launcher physical and host-compatibility tables
    pellets: jax.Array | None = None  # float32[W]  pellets fired per round (1.0 for single-projectile firearms)
    melee_damage: jax.Array | None = None  # float32[] or float32[B, A]  theater melee front damage
    melee_behind_bonus: jax.Array | None = None  # float32[] or float32[B, A]  theater melee backstab bonus
    melee_range: jax.Array | None = None  # float32[] or float32[B, A]  theater MeleeRange (75 u default)
    has_melee: jax.Array | None = None  # bool[] or bool[B, A]  True when kit/agent carries a melee weapon
    put_away_time: jax.Array | None = None  # float32[W]  seconds to holster loaded weapon (0.0 default)
    first_draw_time: jax.Array | None = None  # float32[W]  seconds for first draw (ACT_VM_READY; defaults to draw_time)
    put_away_empty_time: jax.Array | None = (
        None  # float32[W]  seconds to holster empty weapon (defaults to put_away_time)
    )
    draw_empty_time: jax.Array | None = None  # float32[W]  seconds to draw empty weapon (defaults to draw_time)
    coop_bot_draw_rate: jax.Array | None = None  # float32[]  draw speed multiplier for co-op bot (defender) team
    melee_put_away_time: jax.Array | None = None  # float32[]  seconds to holster melee weapon (from weapon_switch.json)
    melee_draw_time: jax.Array | None = None  # float32[]  seconds to draw melee weapon (from weapon_switch.json)
    reload_fire_gap_tactical: jax.Array | None = None  # float32[W]  post-mag-in fire gap on tactical reload
    reload_fire_gap_dry: jax.Array | None = None  # float32[W]  post-mag-in fire gap on dry reload
    reload_low_ammo_count: jax.Array | None = None  # int16[W]  belt low-ammo reload threshold (-1 if none)
    reload_time_low_ammo: jax.Array | None = None  # float32[W]  seconds until mag/belt-in for low-ammo reload
    reload_fire_gap_low_ammo: jax.Array | None = None  # float32[W]  post-mag-in fire gap for low-ammo reload
    reload_first_round: jax.Array | None = None  # float32[W]  round-by-round start + first insert seconds (0 if none)
    reload_per_round: jax.Array | None = None  # float32[W]  round-by-round per-shell insert seconds (0 if none)
    reload_finish: jax.Array | None = None  # float32[W]  round-by-round closing sequence seconds (0 if none)
    reload_interrupt: jax.Array | None = None  # float32[W]  round-by-round post-insert ready delay seconds (0 if none)
    reload_clip_load: jax.Array | None = None  # int16[W]  speedloader/stripper-clip batch size (0 if none)
    reload_clip_whole: jax.Array | None = None  # bool[W]  True for stripper clip (requires full batch room & reserve)
    reload_clip_next: jax.Array | None = None  # float32[W]  seconds between first and second dry stripper clip
    cocking_time: jax.Array | None = None  # float32[W]  cocking duration added after draw if holstered uncocked


class CombatAction(NamedTuple):
    """Per-agent combat inputs for a single simulator tick."""

    fire: jax.Array  # bool[B, A]
    reload: jax.Array  # bool[B, A]
    switch_slot: jax.Array  # int8[B, A]  <0 or equal to current slot keeps active weapon
    sights_up: jax.Array  # bool[B, A]
    aim_group: jax.Array  # int8[B, A]  0=chest, 1=head, 2=limb


class CombatStepOut(NamedTuple):
    """Outputs produced by ``step_ballistics`` for one tick."""

    agents: AgentState
    damage_dealt: jax.Array  # float32[B, A]  enemy damage dealt
    damage_taken: jax.Array  # float32[B, A]
    team_damage: jax.Array  # float32[B, A]  friendly-fire damage dealt to teammates
    kills: jax.Array  # int32[B, A]  enemy kills
    team_kills: jax.Array  # int32[B, A]  friendly-fire kills on teammates
    deaths: jax.Array  # int32[B, A]
    suppression_added: jax.Array  # float32[B, A]
    fired: jax.Array  # bool[B, A]  True for agents that discharged a round this tick
    breakable_damage: jax.Array | None = None  # optional float32[B, K_br] bullet damage to breakables


def default_ballistics_tables() -> BallisticsTables:
    """Build single-weapon default ``BallisticsTables`` on the active JAX device."""
    return BallisticsTables(
        clip_size=jnp.asarray([30], dtype=jnp.int16),
        fire_interval=jnp.asarray([0.085], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([2.2], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([2.8], dtype=jnp.float32),
        draw_time=jnp.asarray([0.55], dtype=jnp.float32),
        sights_time=jnp.asarray([0.25], dtype=jnp.float32),
        base_damage=jnp.asarray([45.0], dtype=jnp.float32),
        min_damage=jnp.asarray([20.0], dtype=jnp.float32),
        falloff_start=jnp.asarray([500.0], dtype=jnp.float32),
        falloff_end=jnp.asarray([2500.0], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[1.0, 4.0, 0.7]], dtype=jnp.float32),
        penetration_power=jnp.asarray([100.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([1.2], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.5], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([6.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.035], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.004], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.012], dtype=jnp.float32),
        spread_recover_rate=jnp.asarray([0.08], dtype=jnp.float32),
        suppression_increment=jnp.asarray([35.0], dtype=jnp.float32),
        armour_loss=jnp.asarray(0.0, dtype=jnp.float32),
        armour_hitgroup_mult=jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float32),
        armour_pen_damage_scale=jnp.asarray(1.0, dtype=jnp.float32),
        friendly_fire_scale=jnp.asarray(DEFAULT_FRIENDLY_FIRE_SCALE, dtype=jnp.float32),
        closed_bolt=jnp.asarray([True], dtype=jnp.bool_),
        single_round=jnp.asarray([False], dtype=jnp.bool_),
        friendly_fire_spawn_scale=jnp.asarray(DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE, dtype=jnp.float32),
        is_shotgun=jnp.asarray([False], dtype=jnp.bool_),
        can_reload_crawl=jnp.asarray([False], dtype=jnp.bool_),
        can_reload_sprint=jnp.asarray([True], dtype=jnp.bool_),
        can_reload_jump=jnp.asarray([False], dtype=jnp.bool_),
        recoil_aim_punch=jnp.asarray([_DEFAULT_RECOIL_AIM_PUNCH], dtype=jnp.float32),
        recoil_base_scale=jnp.asarray([1.0], dtype=jnp.float32),
        recoil_move_scale=jnp.asarray([_DEFAULT_RECOIL_MOVE_SCALE], dtype=jnp.float32),
        recoil_stand_scale=jnp.asarray([1.0], dtype=jnp.float32),
        recoil_crouch_scale=jnp.asarray([_CROUCH_RECOIL_SCALE], dtype=jnp.float32),
        recoil_prone_scale=jnp.asarray([_PRONE_RECOIL_SCALE], dtype=jnp.float32),
        recoil_max_scale=jnp.asarray([_DEFAULT_RECOIL_MAX_SCALE], dtype=jnp.float32),
        recoil_bipod_scale=jnp.asarray([_BIPOD_RECOIL_SCALE], dtype=jnp.float32),
        pellets=jnp.asarray([1.0], dtype=jnp.float32),
        coop_bot_draw_rate=jnp.asarray(BOT_DRAW_RATE, dtype=jnp.float32),
    )


def _resolve_tables(tables: SimStaticTables) -> BallisticsTables:
    """Return ``BallisticsTables`` from ``tables.weapon_tables`` or defaults."""
    if isinstance(tables.weapon_tables, BallisticsTables):
        return tables.weapon_tables
    return default_ballistics_tables()


def agent_eye_heights(agents: AgentState) -> jax.Array:
    """Return per-agent eye height above feet ``float32[B, A]``."""
    stance_eye = jnp.where(
        agents.stance == STANCE_PRONE,
        jnp.float32(_DEFAULT_EYE_PRONE),
        jnp.where(
            agents.stance == STANCE_CROUCH,
            jnp.float32(_DEFAULT_EYE_CROUCH),
            jnp.float32(_DEFAULT_EYE_STAND),
        ),
    )
    return jnp.where(agents.motor.eye_height > 0.0, agents.motor.eye_height, stance_eye).astype(jnp.float32)


def stance_body_heights(stance: jax.Array) -> jax.Array:
    """Return full body cylinder height above feet for each stance code."""
    return jnp.where(
        stance == STANCE_PRONE,
        jnp.float32(_BODY_HEIGHT_PRONE),
        jnp.where(
            stance == STANCE_CROUCH,
            jnp.float32(_BODY_HEIGHT_CROUCH),
            jnp.float32(_BODY_HEIGHT_STAND),
        ),
    ).astype(jnp.float32)


def stance_chest_heights(stance: jax.Array) -> jax.Array:
    """Return center-of-mass chest aim height above feet for each stance code."""
    return jnp.where(
        stance == STANCE_PRONE,
        jnp.float32(_BODY_HEIGHT_PRONE * _CHEST_AIM_FRAC_PRONE),
        jnp.where(
            stance == STANCE_CROUCH,
            jnp.float32(_BODY_HEIGHT_CROUCH * _CHEST_AIM_FRAC_CROUCH),
            jnp.float32(_BODY_HEIGHT_STAND * _CHEST_AIM_FRAC_STAND),
        ),
    ).astype(jnp.float32)


def _eye_positions(agents: AgentState) -> jax.Array:
    """Compute world-space eye coordinates ``float32[B, A, 3]`` with lean offsets."""
    eye_h = agent_eye_heights(agents)
    rad = jnp.deg2rad(agents.yaw.astype(jnp.float32))
    shot_y = agents.motor.lean_offsets[..., 0].astype(jnp.float32)
    shot_z = agents.motor.lean_offsets[..., 1].astype(jnp.float32)
    eye_x = agents.pos[..., 0] - jnp.sin(rad) * shot_y
    eye_y = agents.pos[..., 1] + jnp.cos(rad) * shot_y
    eye_z = agents.pos[..., 2] + eye_h + shot_z
    return jnp.stack([eye_x, eye_y, eye_z], axis=-1).astype(jnp.float32)


def _view_forward(yaw_deg: jax.Array, pitch_deg: jax.Array) -> jax.Array:
    """Compute forward unit vector from yaw/pitch degrees matching simulator convention."""
    yaw_r = jnp.deg2rad(yaw_deg.astype(jnp.float32))
    pitch_r = jnp.deg2rad(pitch_deg.astype(jnp.float32))
    cos_p = jnp.cos(pitch_r)
    return jnp.stack([cos_p * jnp.cos(yaw_r), cos_p * jnp.sin(yaw_r), jnp.sin(pitch_r)], axis=-1)


def _sample_sdf_bilinear_batched(
    sdf_2d: jax.Array,
    xy: jax.Array,
    origin_xy: jax.Array,
    cell_size: float,
) -> jax.Array:
    """Bilinearly interpolate a 2D clearance SDF at batched world coordinates ``xy[B, A, S, 2]``."""
    w, h = int(sdf_2d.shape[0]), int(sdf_2d.shape[1])
    cs = jnp.float32(cell_size)
    ox = origin_xy[:, None, None, 0]
    oy = origin_xy[:, None, None, 1]
    x = xy[..., 0]
    y = xy[..., 1]
    u = (x - ox) / cs - jnp.float32(0.5)
    v = (y - oy) / cs - jnp.float32(0.5)
    inside = (x >= ox) & (x <= ox + jnp.float32(w * cell_size)) & (y >= oy) & (y <= oy + jnp.float32(h * cell_size))
    i0 = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, w - 1)
    j0 = jnp.clip(jnp.floor(v).astype(jnp.int32), 0, h - 1)
    i1 = jnp.clip(i0 + 1, 0, w - 1)
    j1 = jnp.clip(j0 + 1, 0, h - 1)
    fu = jnp.clip(u - jnp.floor(u), jnp.float32(0.0), jnp.float32(1.0))
    fv = jnp.clip(v - jnp.floor(v), jnp.float32(0.0), jnp.float32(1.0))
    c00 = sdf_2d[i0, j0].astype(jnp.float32)
    c10 = sdf_2d[i1, j0].astype(jnp.float32)
    c01 = sdf_2d[i0, j1].astype(jnp.float32)
    c11 = sdf_2d[i1, j1].astype(jnp.float32)
    val = (
        (jnp.float32(1.0) - fu) * (jnp.float32(1.0) - fv) * c00
        + fu * (jnp.float32(1.0) - fv) * c10
        + (jnp.float32(1.0) - fu) * fv * c01
        + fu * fv * c11
    )
    return jnp.where(inside, val, jnp.float32(-cell_size)).astype(jnp.float32)


def _barrel_wall_blocked_2d(
    agents: AgentState,
    tables: SimStaticTables,
    fwd: jax.Array,
    *,
    origin_xy: jax.Array | None = None,
    cell_size: float = CELL,
) -> jax.Array:
    """2D clearance-SDF / hull-grid fallback for ``_barrel_wall_blocked`` when no 3D BVH is present."""
    batch_size, num_agents = agents.alive.shape
    if tables.hull_sdf_stand is None and tables.hull_grid is None:
        return jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)

    if origin_xy is None:
        orig = jnp.zeros((batch_size, 2), dtype=jnp.float32)
    elif origin_xy.ndim == 1:
        orig = jnp.broadcast_to(origin_xy.astype(jnp.float32)[None, :], (batch_size, 2))
    else:
        orig = origin_xy.astype(jnp.float32)

    dists = jnp.asarray([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=jnp.float32) * jnp.float32(BARREL_BLOCK_DISTANCE)
    sample_xy = agents.pos[..., None, :2].astype(jnp.float32) + (dists[None, None, :, None] * fwd[..., None, :2])

    if tables.hull_sdf_stand is not None:
        sdf_raw = tables.hull_sdf_stand
        sdf_2d = (sdf_raw[0] if sdf_raw.ndim == 3 else sdf_raw).astype(jnp.float32)
        sdf_vals = _sample_sdf_bilinear_batched(sdf_2d, sample_xy, orig, cell_size)
        return jnp.any(sdf_vals <= jnp.float32(0.0), axis=-1)

    hull_grid = tables.hull_grid
    assert hull_grid is not None
    grid_w = int(hull_grid.shape[-2])
    grid_h = int(hull_grid.shape[-1])
    inv_cell = jnp.float32(1.0 / cell_size)
    gx_f = jnp.floor((sample_xy[..., 0] - orig[:, None, None, 0]) * inv_cell).astype(jnp.int32)
    gy_f = jnp.floor((sample_xy[..., 1] - orig[:, None, None, 1]) * inv_cell).astype(jnp.int32)
    inside = (gx_f >= 0) & (gx_f < grid_w) & (gy_f >= 0) & (gy_f < grid_h)
    gx = jnp.clip(gx_f, 0, grid_w - 1)
    gy = jnp.clip(gy_f, 0, grid_h - 1)
    is_height_grid = bool(jnp.issubdtype(hull_grid.dtype, jnp.floating))

    if is_height_grid and hull_grid.ndim >= 3:
        if hull_grid.ndim == 4:
            layers = jax.vmap(lambda g, xi, yi: jnp.moveaxis(g[:, xi, yi], 0, -1))(hull_grid, gx, gy).astype(
                jnp.float32
            )
        else:
            layers = jnp.moveaxis(hull_grid[:, gx, gy], 0, -1).astype(jnp.float32)
        walkable = inside & jnp.any(jnp.isfinite(layers), axis=-1)
        return jnp.any(~walkable, axis=-1)

    if hull_grid.ndim == 3:
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None, None]
        raw = hull_grid[b_idx, gx, gy]
    else:
        raw = hull_grid[gx, gy]
    if is_height_grid:
        walkable = inside & jnp.isfinite(raw.astype(jnp.float32))
    else:
        walkable = inside & (raw.astype(jnp.int32) > 0)
    return jnp.any(~walkable, axis=-1)


def _barrel_wall_blocked(
    agents: AgentState,
    tables: SimStaticTables,
    *,
    origin_xy: jax.Array | None = None,
    cell_size: float = CELL,
    active_mask: jax.Array | None = None,
) -> jax.Array:
    """Return ``bool[B, A]`` when the forward barrel ray hits solid geometry within ``BARREL_BLOCK_DISTANCE``.

    When ``tables.sight_bvh`` is present and non-empty, traces the 3D segment from the
    agent's eye position forward by ``BARREL_BLOCK_DISTANCE`` so firing over waist-high
    cover (e.g. crouched ADS at 53u over a 48u wall) is not blocked by 2D walkability.
    Otherwise falls back to the 2D clearance SDF / hull grid.
    """
    fwd = _view_forward(agents.yaw, agents.pitch)
    if tables.sight_bvh is not None and int(tables.sight_bvh.bmin.shape[0]) > 0:
        eyes = _eye_positions(agents)
        barrel_end = eyes + fwd * jnp.float32(BARREL_BLOCK_DISTANCE)
        active = (agents.alive & agents.active_mask) if active_mask is None else active_mask
        return bvh_segments_blocked(tables.sight_bvh, eyes, barrel_end, active_mask=active)
    return _barrel_wall_blocked_2d(agents, tables, fwd, origin_xy=origin_xy, cell_size=cell_size)


def _distance_falloff(
    dist: jax.Array,
    base_dmg: jax.Array,
    min_dmg: jax.Array,
    start: jax.Array,
    end: jax.Array,
) -> jax.Array:
    """Evaluate piecewise-linear distance damage curve (flat outside endpoints)."""
    span = jnp.maximum(end - start, jnp.float32(1e-6))
    t = jnp.clip((dist - start) / span, jnp.float32(0.0), jnp.float32(1.0))
    return base_dmg + (min_dmg - base_dmg) * t


def _engine_health_taken(raw_damage: jax.Array) -> jax.Array:
    """Round bullet damage as ``CINSPlayer::OnTakeDamage`` does (cap, +0.5, floor)."""
    return jnp.floor(jnp.minimum(raw_damage, jnp.float32(FULL_HEALTH)) + jnp.float32(0.5))


def _reload_gating_masks(
    agents: AgentState,
    wt: BallisticsTables,
    wid: jax.Array,
    *,
    hands_busy: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(extra_cancel_reload, reload_blocked_start, is_crawling)`` masks from posture, hands, and flags."""
    allow_crawl = (
        jnp.zeros_like(wid, dtype=jnp.bool_)
        if wt.can_reload_crawl is None
        else wt.can_reload_crawl[wid].astype(jnp.bool_)
    )
    allow_sprint = (
        jnp.ones_like(wid, dtype=jnp.bool_)
        if wt.can_reload_sprint is None
        else wt.can_reload_sprint[wid].astype(jnp.bool_)
    )
    allow_jump = (
        jnp.zeros_like(wid, dtype=jnp.bool_)
        if wt.can_reload_jump is None
        else wt.can_reload_jump[wid].astype(jnp.bool_)
    )
    is_sprinting = agents.motor.sprint_time > jnp.float32(0.0)
    is_crawling = (agents.stance == STANCE_PRONE) & (
        (agents.motor.crawl_time >= jnp.float32(CRAWL_LOWER_SECONDS))
        | (agents.motor.weapon_ready_timer > jnp.float32(0.0))
    )
    is_airborne = ~agents.on_ground
    on_ladder = agents.on_ladder.astype(jnp.bool_)
    crawl_cancel_reload = is_crawling & (~allow_crawl)
    sprint_cancel_reload = is_sprinting & (~allow_sprint)
    extra_cancel_reload = sprint_cancel_reload | crawl_cancel_reload | hands_busy | on_ladder
    reload_blocked_start = (
        crawl_cancel_reload | sprint_cancel_reload | (is_airborne & (~allow_jump)) | hands_busy | on_ladder
    )
    return extra_cancel_reload, reload_blocked_start, is_crawling


class _ReloadParams(NamedTuple):
    """Gathered per-agent reload timing and capability arrays for ``_step_reload_state``."""

    clip_cap: jax.Array
    is_closed_bolt: jax.Array
    is_single_round: jax.Array
    gap_tac: jax.Array
    gap_dry: jax.Array
    low_ammo_cnt: jax.Array
    time_low: jax.Array
    gap_low: jax.Array
    first_round: jax.Array
    per_round: jax.Array
    finish_t: jax.Array
    interrupt_t: jax.Array
    clip_load: jax.Array
    clip_whole: jax.Array
    clip_next: jax.Array
    uses_by_round: jax.Array


def _gather_reload_params(wt: BallisticsTables, wid: jax.Array) -> _ReloadParams:
    """Gather per-agent reload parameters from ``BallisticsTables`` with branchless defaults."""
    f32_zero = jnp.zeros_like(wid, dtype=jnp.float32)
    b_false = jnp.zeros_like(wid, dtype=jnp.bool_)
    is_single_round = b_false if wt.single_round is None else wt.single_round[wid].astype(jnp.bool_)
    gap_tac = f32_zero if wt.reload_fire_gap_tactical is None else wt.reload_fire_gap_tactical[wid].astype(jnp.float32)
    per_round = f32_zero if wt.reload_per_round is None else wt.reload_per_round[wid].astype(jnp.float32)
    return _ReloadParams(
        clip_cap=wt.clip_size[wid],
        is_closed_bolt=jnp.ones_like(wid, dtype=jnp.bool_)
        if wt.closed_bolt is None
        else wt.closed_bolt[wid].astype(jnp.bool_),
        is_single_round=is_single_round,
        gap_tac=gap_tac,
        gap_dry=f32_zero if wt.reload_fire_gap_dry is None else wt.reload_fire_gap_dry[wid].astype(jnp.float32),
        low_ammo_cnt=jnp.full_like(wid, -1, dtype=jnp.int32)
        if wt.reload_low_ammo_count is None
        else wt.reload_low_ammo_count[wid].astype(jnp.int32),
        time_low=wt.reload_time_tactical[wid].astype(jnp.float32)
        if wt.reload_time_low_ammo is None
        else wt.reload_time_low_ammo[wid].astype(jnp.float32),
        gap_low=gap_tac
        if wt.reload_fire_gap_low_ammo is None
        else wt.reload_fire_gap_low_ammo[wid].astype(jnp.float32),
        first_round=f32_zero if wt.reload_first_round is None else wt.reload_first_round[wid].astype(jnp.float32),
        per_round=per_round,
        finish_t=f32_zero if wt.reload_finish is None else wt.reload_finish[wid].astype(jnp.float32),
        interrupt_t=f32_zero if wt.reload_interrupt is None else wt.reload_interrupt[wid].astype(jnp.float32),
        clip_load=jnp.zeros_like(wid, dtype=jnp.int32)
        if wt.reload_clip_load is None
        else wt.reload_clip_load[wid].astype(jnp.int32),
        clip_whole=b_false if wt.reload_clip_whole is None else wt.reload_clip_whole[wid].astype(jnp.bool_),
        clip_next=f32_zero if wt.reload_clip_next is None else wt.reload_clip_next[wid].astype(jnp.float32),
        uses_by_round=is_single_round & (per_round > jnp.float32(0.0)),
    )


def _resolve_reload_start(
    w: WeaponSubState,
    wt: BallisticsTables,
    wid: jax.Array,
    p: _ReloadParams,
    *,
    effective_mags: jax.Array,
    old_ammo: jax.Array,
    old_reserve: jax.Array,
    clip_cap_i32: jax.Array,
    missing: jax.Array,
    chambered: jax.Array,
    valid_alive: jax.Array,
    has_weapon: jax.Array,
    cancel_reload: jax.Array,
    reload_blocked_start: jax.Array,
    draw_timer: jax.Array,
    reload_req: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate new reload start, no-spare refusal, initial kind, and initial timer."""
    max_capacity = jnp.where(~p.is_single_round & p.is_closed_bolt, clip_cap_i32 + jnp.int32(1), clip_cap_i32)
    has_spare = jnp.where(
        p.is_single_round, w.ammo_reserve > jnp.int16(0), jnp.max(effective_mags, axis=-1) > jnp.int16(0)
    )
    can_start_base = (
        valid_alive
        & has_weapon
        & (~cancel_reload)
        & (~reload_blocked_start)
        & (w.reload_kind == jnp.int8(RELOAD_NONE))
        & (draw_timer <= jnp.float32(0.0))
    )
    start_reload = can_start_base & has_spare & (old_ammo < max_capacity) & reload_req
    no_spare_refused = can_start_base & (~has_spare) & (old_ammo < clip_cap_i32) & reload_req

    is_dry = w.ammo_in_clip <= jnp.int16(0)
    is_low_ammo = (
        (~is_dry) & (~p.is_single_round) & (p.low_ammo_cnt >= jnp.int32(0)) & ((old_ammo - chambered) <= p.low_ammo_cnt)
    )
    use_clip_batch = (
        p.is_single_round
        & (p.clip_load > jnp.int32(0))
        & (~p.clip_whole | ((missing >= p.clip_load) & (old_reserve >= p.clip_load)))
    )
    start_by_round = p.uses_by_round & (~use_clip_batch)
    start_kind = jnp.where(
        start_by_round,
        jnp.int8(RELOAD_ROUND_INSERT),
        jnp.where(
            is_dry,
            jnp.int8(RELOAD_DRY),
            jnp.where(is_low_ammo, jnp.int8(RELOAD_LOW_AMMO), jnp.int8(RELOAD_TACTICAL)),
        ),
    )
    start_timer = jnp.where(
        start_by_round,
        jnp.where(p.first_round > jnp.float32(0.0), p.first_round, p.per_round),
        jnp.where(
            is_dry,
            wt.reload_time_dry[wid].astype(jnp.float32),
            jnp.where(is_low_ammo, p.time_low, wt.reload_time_tactical[wid].astype(jnp.float32)),
        ),
    )
    return start_reload, no_spare_refused, start_kind, start_timer


def _step_reload_state(
    w: WeaponSubState,
    wt: BallisticsTables,
    wid: jax.Array,
    *,
    valid_alive: jax.Array,
    has_weapon: jax.Array,
    wants_switch: jax.Array,
    sprint_cancel_reload: jax.Array,
    reload_blocked_start: jax.Array,
    draw_timer: jax.Array,
    reload_req: jax.Array,
    fire_req: jax.Array,
    aim_req: jax.Array,
    dt: jax.Array,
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
]:
    """Tick reload timers, apply magazine/batch/single-round transitions, and start newly requested reloads.

    Returns ``(clip, reserve, spare_mags, timer, elapsed, kind, start_reload, load_stop, post_fire_block)``.
    """
    p = _gather_reload_params(wt, wid)
    mags_sum = jnp.sum(w.spare_mags.astype(jnp.int32), axis=-1)
    needs_mag_init = ~p.is_single_round & (mags_sum == jnp.int32(0)) & (w.ammo_reserve > jnp.int16(0))
    effective_mags = jnp.where(
        needs_mag_init[..., None],
        init_spare_mags(w.ammo_reserve, p.clip_cap, max_mags=w.spare_mags.shape[-1]),
        w.spare_mags,
    )

    cancel_reload = wants_switch | sprint_cancel_reload
    reloading_before = (w.reload_kind > jnp.int8(RELOAD_NONE)) & (~cancel_reload)
    raw_timer_left = w.reload_timer - dt
    timer_ticked = jnp.where(
        reloading_before & (raw_timer_left > jnp.float32(_TIMER_EPS)),
        raw_timer_left,
        jnp.float32(0.0),
    )
    reload_done = valid_alive & reloading_before & (raw_timer_left <= jnp.float32(_TIMER_EPS))

    is_round_insert = reloading_before & (w.reload_kind == jnp.int8(RELOAD_ROUND_INSERT))
    is_round_finish = reloading_before & (w.reload_kind == jnp.int8(RELOAD_ROUND_FINISH))
    is_second_clip = reloading_before & (w.reload_kind == jnp.int8(RELOAD_SECOND_CLIP))
    is_mag_or_batch = reloading_before & (
        (w.reload_kind == jnp.int8(RELOAD_TACTICAL))
        | (w.reload_kind == jnp.int8(RELOAD_DRY))
        | (w.reload_kind == jnp.int8(RELOAD_LOW_AMMO))
    )
    stop_req = w.load_stop | (is_round_insert & (fire_req | aim_req))

    old_ammo = w.ammo_in_clip.astype(jnp.int32)
    old_reserve = jnp.maximum(w.ammo_reserve.astype(jnp.int32), jnp.int32(0))
    clip_cap_i32 = p.clip_cap.astype(jnp.int32)
    missing = jnp.maximum(clip_cap_i32 - old_ammo, jnp.int32(0))
    chambered = jnp.where(p.is_closed_bolt & (old_ammo > jnp.int32(0)), jnp.int32(1), jnp.int32(0))

    # 1. Magazine-fed completion: swap active magazine with the fullest spare magazine.
    fullest_idx = jnp.argmax(effective_mags, axis=-1).astype(jnp.int32)
    fullest_mag = jnp.take_along_axis(effective_mags, fullest_idx[..., None], axis=-1)[..., 0].astype(jnp.int32)
    slot_idx = jnp.arange(effective_mags.shape[-1], dtype=jnp.int32)
    swapped_mags = jnp.where(
        slot_idx[None, None, :] == fullest_idx[..., None],
        jnp.maximum(old_ammo - chambered, jnp.int32(0))[..., None].astype(jnp.int16),
        effective_mags,
    )

    # 2. Single-round monolithic fallback or speedloader/stripper-clip batch completion.
    batch_transfer = jnp.where(
        p.clip_load > jnp.int32(0),
        jnp.minimum(jnp.minimum(missing, p.clip_load), old_reserve),
        jnp.minimum(missing, old_reserve),
    )
    loose_new_clip = (old_ammo + batch_transfer).astype(jnp.int16)
    loose_new_reserve = (old_reserve - batch_transfer).astype(jnp.int16)

    # 3. Round-by-round single-shell insertion completion.
    round_insert_done = reload_done & is_round_insert
    round_finish_done = reload_done & is_round_finish
    mag_batch_done = reload_done & (is_mag_or_batch | is_second_clip)

    inserted = jnp.where((old_ammo < clip_cap_i32) & (old_reserve > jnp.int32(0)), jnp.int32(1), jnp.int32(0))
    round_new_clip = (old_ammo + inserted).astype(jnp.int16)
    round_new_reserve = (old_reserve - inserted).astype(jnp.int16)
    more_rounds = (
        round_insert_done
        & (round_new_clip.astype(jnp.int32) < clip_cap_i32)
        & (round_new_reserve > jnp.int16(0))
        & (~stop_req)
    )
    finish_rounds = round_insert_done & (~more_rounds)
    more_clips = (
        mag_batch_done
        & p.is_single_round
        & (w.reload_kind == jnp.int8(RELOAD_DRY))
        & (p.clip_load > jnp.int32(0))
        & (p.clip_next > jnp.float32(0.0))
        & ((clip_cap_i32 - loose_new_clip.astype(jnp.int32)) >= p.clip_load)
        & (loose_new_reserve.astype(jnp.int32) >= p.clip_load)
    )

    clip_after = jnp.where(
        round_insert_done,
        round_new_clip,
        jnp.where(
            mag_batch_done,
            jnp.where(p.is_single_round, loose_new_clip, (fullest_mag + chambered).astype(jnp.int16)),
            w.ammo_in_clip,
        ),
    )
    reserve_after = jnp.where(
        round_insert_done,
        round_new_reserve,
        jnp.where(
            mag_batch_done,
            jnp.where(
                p.is_single_round, loose_new_reserve, jnp.sum(swapped_mags.astype(jnp.int32), axis=-1).astype(jnp.int16)
            ),
            w.ammo_reserve,
        ),
    )
    spare_mags_after = jnp.where(
        mag_batch_done[..., None],
        jnp.where(p.is_single_round[..., None], effective_mags, swapped_mags),
        effective_mags,
    )

    kind_after_done = jnp.where(
        cancel_reload | round_finish_done,
        jnp.int8(RELOAD_NONE),
        jnp.where(
            more_rounds,
            jnp.int8(RELOAD_ROUND_INSERT),
            jnp.where(
                finish_rounds,
                jnp.where(p.finish_t > jnp.float32(0.0), jnp.int8(RELOAD_ROUND_FINISH), jnp.int8(RELOAD_NONE)),
                jnp.where(
                    more_clips,
                    jnp.int8(RELOAD_SECOND_CLIP),
                    jnp.where(mag_batch_done, jnp.int8(RELOAD_NONE), w.reload_kind),
                ),
            ),
        ),
    )
    timer_after_done = jnp.where(
        cancel_reload | round_finish_done,
        jnp.float32(0.0),
        jnp.where(
            more_rounds,
            jnp.maximum(raw_timer_left + p.per_round, jnp.float32(0.0)),
            jnp.where(
                finish_rounds,
                jnp.where(
                    p.finish_t > jnp.float32(0.0), jnp.maximum(raw_timer_left + p.finish_t, jnp.float32(0.0)), 0.0
                ),
                jnp.where(
                    more_clips,
                    jnp.maximum(raw_timer_left + p.clip_next, jnp.float32(0.0)),
                    jnp.where(mag_batch_done, jnp.float32(0.0), timer_ticked),
                ),
            ),
        ),
    )

    start_reload, no_spare_refused, start_kind, start_timer = _resolve_reload_start(
        w,
        wt,
        wid,
        p,
        effective_mags=effective_mags,
        old_ammo=old_ammo,
        old_reserve=old_reserve,
        clip_cap_i32=clip_cap_i32,
        missing=missing,
        chambered=chambered,
        valid_alive=valid_alive,
        has_weapon=has_weapon,
        cancel_reload=cancel_reload,
        reload_blocked_start=reload_blocked_start,
        draw_timer=draw_timer,
        reload_req=reload_req,
    )
    new_kind = jnp.where(start_reload, start_kind, kind_after_done)
    new_timer = jnp.where(start_reload, start_timer, timer_after_done)
    new_elapsed = jnp.where(
        reloading_before & (~(round_finish_done | (mag_batch_done & (~more_clips)))),
        w.reload_elapsed + dt,
        jnp.float32(0.0),
    )
    new_load_stop = jnp.where(
        cancel_reload | start_reload | finish_rounds | round_finish_done | (~reloading_before),
        jnp.bool_(False),
        stop_req,
    )

    chosen_gap = jnp.where(
        (w.reload_kind == jnp.int8(RELOAD_DRY)) | (w.reload_kind == jnp.int8(RELOAD_SECOND_CLIP)),
        p.gap_dry,
        jnp.where(w.reload_kind == jnp.int8(RELOAD_LOW_AMMO), p.gap_low, p.gap_tac),
    )
    post_fire_block = jnp.maximum(
        jnp.maximum(
            jnp.where(
                mag_batch_done & (~more_clips) & (chosen_gap > jnp.float32(0.0)),
                jnp.maximum(raw_timer_left + chosen_gap, jnp.float32(0.0)),
                jnp.float32(0.0),
            ),
            jnp.where(
                finish_rounds & (p.interrupt_t > jnp.float32(0.0)),
                jnp.maximum(raw_timer_left + p.interrupt_t, jnp.float32(0.0)),
                jnp.float32(0.0),
            ),
        ),
        jnp.where(no_spare_refused, jnp.float32(NO_SPARE_RELOAD_BLOCK_SECONDS), jnp.float32(0.0)),
    )
    return (
        clip_after,
        reserve_after,
        spare_mags_after,
        new_timer,
        new_elapsed,
        new_kind,
        start_reload,
        new_load_stop,
        post_fire_block,
    )


def _resolve_slot_swap(
    w: WeaponSubState,
    action: CombatAction,
    wt: BallisticsTables,
    valid_alive: jax.Array,
    *,
    hands_busy: jax.Array,
) -> tuple[
    WeaponSubState,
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
    """Resolve active/inactive loadout slot switching (0=primary, 1=secondary, 2=knife).

    Maintains the invariant that ``weapon_id`` holds slot 0 (primary) whenever ``slot`` is 0 or 2 (knife),
    and holds slot 1 (secondary) whenever ``slot`` is 1, with ``other_slot_weapon_id`` holding the
    opposite firearm slot. New switch requests arriving while a weapon draw/deploy timer is active
    (``draw_timer > 0``) are ignored so the current draw commits to completion. Knife orders arriving
    while ``hands_busy`` (grenade throw/cook) are ignored without latching, and kits without a melee
    weapon (``wt.has_melee == False``) cannot switch to knife.
    """
    agent_has_melee = (
        jnp.ones_like(valid_alive, dtype=jnp.bool_)
        if wt.has_melee is None
        else jnp.broadcast_to(jnp.asarray(wt.has_melee, dtype=jnp.bool_), valid_alive.shape)
    )
    blocked_knife_switch = (action.switch_slot == jnp.int8(WEAPON_SLOT_KNIFE)) & (hands_busy | (~agent_has_melee))
    draw_in_progress = w.draw_timer > jnp.float32(0.0)
    raw_switch = (
        valid_alive
        & (action.switch_slot >= jnp.int8(0))
        & (action.switch_slot != w.slot)
        & (~blocked_knife_switch)
        & (~draw_in_progress)
    )
    to_knife = (action.switch_slot == jnp.int8(WEAPON_SLOT_KNIFE)) & (~hands_busy) & agent_has_melee
    from_knife = w.slot == jnp.int8(WEAPON_SLOT_KNIFE)
    to_primary = action.switch_slot == jnp.int8(0)
    to_secondary = action.switch_slot == jnp.int8(1)

    is_01_swap = ((w.slot == jnp.int8(0)) & to_secondary) | ((w.slot == jnp.int8(1)) & to_primary)
    # Transitions that exchange weapon_id <-> other_slot_weapon_id to preserve the invariant:
    #   0 <-> 1, 1 -> 2 (stash secondary in other_slot, restore primary in weapon_id), and 2 -> 1.
    needs_swap = is_01_swap | ((w.slot == jnp.int8(1)) & to_knife) | (from_knife & to_secondary)
    has_other_for_gun = (is_01_swap | (from_knife & to_secondary)) & (w.other_slot_weapon_id >= jnp.int32(0))
    has_primary_from_knife = from_knife & to_primary & (w.weapon_id >= jnp.int32(0))

    if wt.slot_weapon_id is not None:
        num_slots = int(wt.slot_weapon_id.shape[0])
        target_slot_i32 = action.switch_slot.astype(jnp.int32)
        in_table = (target_slot_i32 >= jnp.int32(0)) & (target_slot_i32 < jnp.int32(num_slots))
        safe_slot = jnp.clip(target_slot_i32, 0, max(0, num_slots - 1))
        table_wid = wt.slot_weapon_id[safe_slot]
        has_table_weapon = (~to_knife) & in_table & (table_wid >= jnp.int32(0))
        has_target_weapon = to_knife | has_other_for_gun | has_primary_from_knife | has_table_weapon
    else:
        table_wid = w.weapon_id
        has_target_weapon = to_knife | has_other_for_gun | has_primary_from_knife

    wants_switch = raw_switch & has_target_weapon
    new_slot = jnp.where(wants_switch, action.switch_slot.astype(jnp.int8), w.slot)
    swap_other = wants_switch & (
        ((w.slot == jnp.int8(1)) & to_knife) | (needs_swap & (w.other_slot_weapon_id >= jnp.int32(0)))
    )
    use_table_fallback = (
        wants_switch & (~to_knife) & (~swap_other) & (~has_primary_from_knife)
        if wt.slot_weapon_id is not None
        else jnp.zeros_like(wants_switch)
    )
    fallback_weapon_id = jnp.where(use_table_fallback, table_wid, w.weapon_id)
    new_weapon_id = jnp.where(swap_other, w.other_slot_weapon_id, fallback_weapon_id)
    new_other_weapon_id = jnp.where(swap_other, w.weapon_id, w.other_slot_weapon_id)
    swapped_clip = jnp.where(swap_other, w.other_slot_clip, w.ammo_in_clip)
    swapped_reserve = jnp.where(swap_other, w.other_slot_reserve, w.ammo_reserve)
    swapped_spare_mags = jnp.where(swap_other[..., None], w.other_slot_spare_mags, w.spare_mags)
    new_other_clip = jnp.where(swap_other, w.ammo_in_clip, w.other_slot_clip)
    new_other_reserve = jnp.where(swap_other, w.ammo_reserve, w.other_slot_reserve)
    new_other_spare_mags = jnp.where(swap_other[..., None], w.spare_mags, w.other_slot_spare_mags)
    swapped_racked = jnp.where(
        use_table_fallback,
        jnp.bool_(False),
        jnp.where(swap_other, w.other_slot_racked, w.racked),
    )
    new_other_racked = jnp.where(swap_other, w.racked, w.other_slot_racked)
    num_weapons = int(wt.clip_size.shape[0])
    old_wid_safe = jnp.clip(w.weapon_id, 0, num_weapons - 1)
    old_cocking = (
        jnp.zeros_like(old_wid_safe, dtype=jnp.float32)
        if wt.cocking_time is None
        else wt.cocking_time[old_wid_safe].astype(jnp.float32)
    )
    was_gun = (w.slot != jnp.int8(WEAPON_SLOT_KNIFE)) & (w.weapon_id >= jnp.int32(0))
    old_uncocked_now = w.uncocked | (
        was_gun
        & (w.fire_cooldown > jnp.float32(0.0))
        & (w.ammo_in_clip > jnp.int16(0))
        & (old_cocking > jnp.float32(0.0))
    )
    swapped_uncocked = jnp.where(
        use_table_fallback,
        jnp.bool_(False),
        jnp.where(swap_other, w.other_slot_uncocked, old_uncocked_now),
    )
    new_other_uncocked = jnp.where(swap_other, old_uncocked_now, w.other_slot_uncocked)
    w_swapped = w._replace(
        ammo_in_clip=swapped_clip,
        ammo_reserve=swapped_reserve,
        spare_mags=swapped_spare_mags,
        racked=swapped_racked,
        uncocked=swapped_uncocked,
    )
    return (
        w_swapped,
        wants_switch,
        new_slot,
        new_weapon_id,
        new_other_weapon_id,
        new_other_clip,
        new_other_reserve,
        new_other_spare_mags,
        new_other_racked,
        new_other_uncocked,
        new_weapon_id >= 0,
    )


def _compute_switch_duration(
    agents: AgentState,
    w_before: WeaponSubState,
    w_swapped: WeaponSubState,
    wt: BallisticsTables,
    *,
    old_wid: jax.Array,
    new_wid: jax.Array,
    was_knife: jax.Array,
    is_knife: jax.Array,
    attacking_team: int,
) -> jax.Array:
    """Compute total weapon switch duration ``put_away(old) + draw(new) / draw_rate``.

    Follows ``weapon_switch.py`` fallback rules: missing ``put_away`` -> 0.0 s, missing
    ``first_draw`` -> ``draw``, missing ``*_empty`` -> loaded time. Co-op bot defenders
    scale only ``draw`` / ``first_draw`` / ``draw_empty`` by ``1 / coop_bot_draw_rate``.
    """
    is_coop_bot = (agents.team != jnp.int8(attacking_team)) & (agents.team != jnp.int8(TEAM_NONE))
    bot_rate = (
        jnp.float32(BOT_DRAW_RATE)
        if wt.coop_bot_draw_rate is None
        else jnp.maximum(jnp.asarray(wt.coop_bot_draw_rate, dtype=jnp.float32), jnp.float32(1e-6))
    )
    draw_rate = jnp.where(is_coop_bot, bot_rate, jnp.float32(1.0))

    has_old_gun = (~was_knife) & (w_before.weapon_id >= jnp.int32(0))
    old_empty = w_before.ammo_in_clip <= jnp.int16(0)
    gun_put_away_loaded = (
        jnp.zeros_like(old_wid, dtype=jnp.float32)
        if wt.put_away_time is None
        else wt.put_away_time[old_wid].astype(jnp.float32)
    )
    gun_put_away_empty = (
        gun_put_away_loaded if wt.put_away_empty_time is None else wt.put_away_empty_time[old_wid].astype(jnp.float32)
    )
    gun_put_away = jnp.where(
        has_old_gun,
        jnp.where(old_empty, gun_put_away_empty, gun_put_away_loaded),
        jnp.float32(0.0),
    )

    new_empty = w_swapped.ammo_in_clip <= jnp.int16(0)
    is_first_draw = ~w_swapped.racked
    gun_draw_loaded = wt.draw_time[new_wid].astype(jnp.float32)
    gun_draw_first = gun_draw_loaded if wt.first_draw_time is None else wt.first_draw_time[new_wid].astype(jnp.float32)
    gun_draw_empty = gun_draw_loaded if wt.draw_empty_time is None else wt.draw_empty_time[new_wid].astype(jnp.float32)
    gun_draw = jnp.where(
        new_empty,
        gun_draw_empty,
        jnp.where(is_first_draw, gun_draw_first, gun_draw_loaded),
    )

    new_cocking = (
        jnp.zeros_like(new_wid, dtype=jnp.float32)
        if wt.cocking_time is None
        else wt.cocking_time[new_wid].astype(jnp.float32)
    )
    extra_cocking = jnp.where(
        (~is_knife) & w_swapped.uncocked & (new_cocking > jnp.float32(0.0)),
        new_cocking,
        jnp.float32(0.0),
    )

    if wt.melee_draw_time is not None or wt.melee_put_away_time is not None:
        melee_put_away = (
            jnp.float32(0.0)
            if wt.melee_put_away_time is None
            else jnp.asarray(wt.melee_put_away_time, dtype=jnp.float32)
        )
        melee_draw = (
            jnp.float32(KNIFE_DRAW_TIME)
            if wt.melee_draw_time is None
            else jnp.asarray(wt.melee_draw_time, dtype=jnp.float32)
        )
        old_put_away = jnp.where(was_knife, melee_put_away, gun_put_away)
        new_draw = jnp.where(is_knife, melee_draw, gun_draw)
        return (old_put_away + new_draw / draw_rate + extra_cocking).astype(jnp.float32)

    gun_switch = gun_put_away + gun_draw / draw_rate
    base_switch = jnp.where(is_knife | was_knife, jnp.float32(KNIFE_DRAW_TIME) / draw_rate, gun_switch)
    return (base_switch + extra_cocking).astype(jnp.float32)


def _step_melee_swing(
    w: WeaponSubState,
    action: CombatAction,
    *,
    valid_alive: jax.Array,
    is_knife: jax.Array,
    has_melee: jax.Array,
    wants_switch: jax.Array,
    hands_busy: jax.Array,
    movement_fire_blocked: jax.Array,
    draw_timer: jax.Array,
    melee_cd_ticked: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Advance knife windup (0.19s) and swing trigger; prone bots can strike and air swings still cool down."""
    melee_active_ok = valid_alive & is_knife & has_melee & (~wants_switch) & (~hands_busy) & (~movement_fire_blocked)
    was_winding = w.swing_timer > jnp.float32(0.0)
    windup_rem = w.swing_timer - dt
    melee_struck = melee_active_ok & was_winding & (windup_rem <= jnp.float32(0.0))
    can_start_melee = (
        melee_active_ok & (~was_winding) & (draw_timer <= jnp.float32(0.0)) & (melee_cd_ticked <= jnp.float32(0.0))
    )
    start_melee = can_start_melee & action.fire
    new_swing_timer = jnp.where(
        melee_active_ok & was_winding,
        jnp.where(windup_rem <= jnp.float32(0.0), jnp.float32(0.0), windup_rem),
        jnp.where(start_melee, jnp.float32(KNIFE_WINDUP_SECONDS), jnp.float32(0.0)),
    ).astype(jnp.float32)
    return start_melee, melee_struck, new_swing_timer


def _next_uncocked_state(
    w_swapped: WeaponSubState,
    wt: BallisticsTables,
    wid: jax.Array,
    *,
    valid_alive: jax.Array,
    is_knife: jax.Array,
    hands_busy: jax.Array,
    on_ladder: jax.Array,
    draw_timer: jax.Array,
    new_fire_cd: jax.Array,
    fired: jax.Array,
    new_clip: jax.Array,
) -> jax.Array:
    """Track whether the active bolt/pump gun still needs cocking after a shot or holster."""
    active_cocking = (
        jnp.zeros_like(wid, dtype=jnp.float32) if wt.cocking_time is None else wt.cocking_time[wid].astype(jnp.float32)
    )
    holstered_now = is_knife | hands_busy | on_ladder.astype(jnp.bool_)
    stay_uncocked = w_swapped.uncocked & (
        holstered_now | (draw_timer > jnp.float32(0.0)) | (new_fire_cd > jnp.float32(0.0))
    )
    shot_leaves_uncocked = fired & (new_clip > jnp.int16(0)) & (active_cocking > jnp.float32(0.0))
    return valid_alive & (stay_uncocked | shot_leaves_uncocked)


def _decay_recoil_and_spread(
    w: WeaponSubState,
    wt: BallisticsTables,
    wid: jax.Array,
    *,
    wants_switch: jax.Array,
    new_sights: jax.Array,
    bipod_active: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Decay recoil pitch/yaw and dynamic spread toward the active weapon's base spread."""
    recoil_decay = wt.recoil_recover_rate[wid] * dt
    rec_pitch = jnp.where(
        wants_switch,
        jnp.float32(0.0),
        jnp.sign(w.recoil_pitch) * jnp.maximum(jnp.abs(w.recoil_pitch) - recoil_decay, jnp.float32(0.0)),
    )
    rec_yaw = jnp.where(
        wants_switch,
        jnp.float32(0.0),
        jnp.sign(w.recoil_yaw) * jnp.maximum(jnp.abs(w.recoil_yaw) - recoil_decay, jnp.float32(0.0)),
    )
    spread_hip = wt.spread_hip[wid]
    base_spread = spread_hip + (wt.spread_ads[wid] - spread_hip) * new_sights
    base_spread = jnp.where(bipod_active, base_spread * jnp.float32(_BIPOD_SPREAD_SCALE), base_spread)
    spread_decayed = jnp.maximum(w.spread - wt.spread_recover_rate[wid] * dt, base_spread)
    return rec_pitch, rec_yaw, jnp.where(wants_switch, base_spread, spread_decayed)


def _update_weapon_lifecycle(
    agents: AgentState,
    action: CombatAction,
    wt: BallisticsTables,
    dt: jax.Array,
    config: SimConfig,
    *,
    tables: SimStaticTables,
    attacking_team: int = TEAM_SECURITY,
    origin_xy: jax.Array | None = None,
    cell_size: float = CELL,
    will_start_throw: jax.Array | None = None,
) -> tuple[WeaponSubState, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance switch, draw, reload, sights, knife swing, and recoil/spread recovery timers.

    Returns ``(updated_weapon, wid_safe, fired_mask, wants_switch, melee_struck)``.
    """
    w = agents.weapon
    valid_alive = agents.active_mask & agents.alive
    num_weapons = int(wt.clip_size.shape[0])
    hands_busy = (
        (agents.throw_busy_timer > jnp.float32(0.0))
        | (agents.cooking_kind > jnp.int8(0))
        | (
            jnp.zeros_like(valid_alive)
            if will_start_throw is None
            else jnp.broadcast_to(jnp.asarray(will_start_throw, dtype=jnp.bool_), valid_alive.shape)
        )
    )
    agent_has_melee = (
        jnp.ones_like(valid_alive, dtype=jnp.bool_)
        if wt.has_melee is None
        else jnp.broadcast_to(jnp.asarray(wt.has_melee, dtype=jnp.bool_), valid_alive.shape)
    )

    (
        w_swapped,
        wants_switch,
        new_slot,
        new_weapon_id,
        new_other_weapon_id,
        new_other_clip,
        new_other_reserve,
        new_other_spare_mags,
        new_other_racked,
        new_other_uncocked,
        has_weapon,
    ) = _resolve_slot_swap(w, action, wt, valid_alive, hands_busy=hands_busy)
    wid = jnp.clip(new_weapon_id, 0, num_weapons - 1)
    is_knife = new_slot == jnp.int8(WEAPON_SLOT_KNIFE)
    switch_draw_time = _compute_switch_duration(
        agents,
        w,
        w_swapped,
        wt,
        old_wid=jnp.clip(w.weapon_id, 0, num_weapons - 1),
        new_wid=wid,
        was_knife=w.slot == jnp.int8(WEAPON_SLOT_KNIFE),
        is_knife=is_knife,
        attacking_team=attacking_team,
    )
    new_racked = jnp.where(wants_switch & (~is_knife), jnp.bool_(True), w_swapped.racked)

    raw_draw_timer = jnp.where(w.draw_timer > jnp.float32(0.0), w.draw_timer - dt, jnp.float32(0.0))
    draw_timer_ticked = jnp.where(raw_draw_timer > jnp.float32(_TIMER_EPS), raw_draw_timer, jnp.float32(0.0))
    draw_timer = jnp.where(wants_switch, switch_draw_time, draw_timer_ticked)
    raw_fire_cd = jnp.where(w.fire_cooldown > jnp.float32(0.0), w.fire_cooldown - dt, jnp.float32(0.0))
    fire_cd_ticked = jnp.where(raw_fire_cd > jnp.float32(_TIMER_EPS), raw_fire_cd, jnp.float32(0.0))
    melee_cd_ticked = jnp.maximum(w.melee_cooldown - dt, jnp.float32(0.0))
    movement_fire_blocked = (
        (agents.motor.sprint_time > jnp.float32(0.0))
        | (agents.motor.slide_ticks > jnp.int16(0))
        | agents.on_ladder.astype(jnp.bool_)
    )

    extra_cancel_reload, reload_blocked_start, is_crawling = _reload_gating_masks(
        agents, wt, wid, hands_busy=hands_busy
    )
    (
        clip_after,
        reserve_after,
        spare_mags_after,
        new_reload_timer,
        new_reload_elapsed,
        new_reload_kind,
        start_reload,
        new_load_stop,
        post_reload_fire_block,
    ) = _step_reload_state(
        w_swapped,
        wt,
        wid,
        valid_alive=valid_alive,
        has_weapon=has_weapon,
        wants_switch=wants_switch,
        sprint_cancel_reload=extra_cancel_reload,
        reload_blocked_start=reload_blocked_start | is_knife,
        draw_timer=draw_timer,
        reload_req=action.reload & (~is_knife),
        fire_req=action.fire & (~is_knife),
        aim_req=action.sights_up & (~is_knife),
        dt=dt,
    )
    fire_cd_ready = jnp.maximum(fire_cd_ticked, post_reload_fire_block)

    if config.enable_sights:
        sights_step = dt / jnp.maximum(wt.sights_time[wid], dt)
        sights_blocked = (
            (new_reload_timer > jnp.float32(0.0))
            | is_crawling
            | (agents.motor.stance_timer > jnp.float32(0.0))
            | movement_fire_blocked
            | (draw_timer > jnp.float32(0.0))
            | hands_busy
            | is_knife
        )
        sights_target = jnp.where(
            action.sights_up & valid_alive & ~wants_switch & ~sights_blocked,
            jnp.float32(1.0),
            jnp.float32(0.0),
        )
        sights_moved = jnp.clip(
            w.sights_up + jnp.clip(sights_target - w.sights_up, -sights_step, sights_step), 0.0, 1.0
        )
        new_sights = jnp.where(wants_switch | is_knife, jnp.float32(0.0), sights_moved)
    else:
        new_sights = jnp.zeros_like(w.sights_up)

    bipod_active = (
        w.bipod_deployed & ~wants_switch & ~is_knife if config.enable_bipod else jnp.zeros_like(w.bipod_deployed)
    )

    if config.enable_weapon_lowering:
        prone_transition_lowering = (agents.motor.stance_timer > jnp.float32(0.0)) & (
            (agents.stance == STANCE_PRONE) | (agents.motor.stance_from == STANCE_PRONE)
        )
        prone_floor_blocked = (agents.stance == STANCE_PRONE) & (
            agents.pitch.astype(jnp.float32) < jnp.float32(PRONE_FLOOR_BLOCK_PITCH_DEG)
        )
        other_lowering = (
            (agents.motor.weapon_ready_timer > jnp.float32(0.0)) | prone_transition_lowering | prone_floor_blocked
        )
        pre_barrel_fire = (
            valid_alive
            & has_weapon
            & ~is_knife
            & ~wants_switch
            & ~start_reload
            & ~hands_busy
            & ~movement_fire_blocked
            & ~other_lowering
            & (w.reload_kind == RELOAD_NONE)
            & (draw_timer <= jnp.float32(0.0))
            & (fire_cd_ready <= jnp.float32(0.0))
            & (clip_after > 0)
            & action.fire
        )
        barrel_wall_blocked = _barrel_wall_blocked(
            agents,
            tables,
            origin_xy=origin_xy,
            cell_size=cell_size,
            active_mask=pre_barrel_fire,
        )
        weapon_lowered = other_lowering | barrel_wall_blocked
    else:
        weapon_lowered = jnp.zeros_like(valid_alive)
    can_fire = (
        valid_alive
        & has_weapon
        & ~is_knife
        & ~wants_switch
        & ~start_reload
        & ~hands_busy
        & ~weapon_lowered
        & ~movement_fire_blocked
        & (w.reload_kind == RELOAD_NONE)
        & (draw_timer <= jnp.float32(0.0))
        & (fire_cd_ready <= jnp.float32(0.0))
        & (clip_after > 0)
    )
    fired = can_fire & action.fire
    new_clip = jnp.where(fired, (clip_after.astype(jnp.int32) - 1).astype(jnp.int16), clip_after)

    start_melee, melee_struck, new_swing_timer = _step_melee_swing(
        w,
        action,
        valid_alive=valid_alive,
        is_knife=is_knife,
        has_melee=agent_has_melee,
        wants_switch=wants_switch,
        hands_busy=hands_busy,
        movement_fire_blocked=movement_fire_blocked,
        draw_timer=draw_timer,
        melee_cd_ticked=melee_cd_ticked,
        dt=dt,
    )

    new_fire_cd = jnp.where(
        fired,
        jnp.maximum(raw_fire_cd + wt.fire_interval[wid], jnp.float32(0.0)),
        fire_cd_ready,
    )
    new_uncocked = _next_uncocked_state(
        w_swapped,
        wt,
        wid,
        valid_alive=valid_alive,
        is_knife=is_knife,
        hands_busy=hands_busy,
        on_ladder=agents.on_ladder,
        draw_timer=draw_timer,
        new_fire_cd=new_fire_cd,
        fired=fired,
        new_clip=new_clip,
    )
    new_melee_cd = jnp.where(
        start_melee,
        jnp.float32(KNIFE_COOLDOWN_SECONDS),
        melee_cd_ticked,
    )

    rec_pitch, rec_yaw, new_spread = _decay_recoil_and_spread(
        w,
        wt,
        wid,
        wants_switch=wants_switch,
        new_sights=new_sights,
        bipod_active=bipod_active,
        dt=dt,
    )

    updated_weapon = w._replace(
        slot=new_slot,
        weapon_id=new_weapon_id,
        ammo_in_clip=new_clip,
        ammo_reserve=reserve_after,
        spare_mags=spare_mags_after,
        fire_cooldown=new_fire_cd,
        reload_timer=new_reload_timer,
        reload_elapsed=new_reload_elapsed,
        reload_kind=new_reload_kind,
        other_slot_weapon_id=new_other_weapon_id,
        other_slot_clip=new_other_clip,
        other_slot_reserve=new_other_reserve,
        other_slot_spare_mags=new_other_spare_mags,
        draw_timer=draw_timer,
        recoil_pitch=rec_pitch,
        recoil_yaw=rec_yaw,
        spread=new_spread,
        sights_up=new_sights,
        bipod_deployed=bipod_active,
        trigger_held=valid_alive & action.fire,
        load_stop=new_load_stop,
        racked=new_racked,
        other_slot_racked=new_other_racked,
        uncocked=new_uncocked,
        other_slot_uncocked=new_other_uncocked,
        swing_timer=new_swing_timer,
        melee_cooldown=new_melee_cd,
    )
    return updated_weapon, wid, fired, wants_switch, melee_struck


def _compute_damage_matrix(
    agents: AgentState,
    wt: BallisticsTables,
    *,
    wid: jax.Array,
    dist: jax.Array,
    group_idx: jax.Array,
    hit_mask: jax.Array,
    same_team: jax.Array,
    either_in_spawn: jax.Array | None = None,
    attacking_team: int = TEAM_SECURITY,
    pen_scale: jax.Array | None = None,
) -> jax.Array:
    """Compute rounded ``(B, A, A)`` bullet damage matrix with falloff, armour, and friendly fire."""
    raw_dist_dmg = _distance_falloff(
        dist,
        wt.base_damage[wid][:, :, None],
        wt.min_damage[wid][:, :, None],
        wt.falloff_start[wid][:, :, None],
        wt.falloff_end[wid][:, :, None],
    )
    hg_mult = jnp.take_along_axis(wt.hitgroup_mult[wid], group_idx, axis=-1)
    target_loss = wt.agent_armour_loss[:, None, :] if wt.agent_armour_loss is not None else wt.armour_loss
    pen_power = wt.penetration_power[wid][:, :, None]
    armour_hg = wt.armour_hitgroup_mult[group_idx]
    armour_factor = jnp.where(
        target_loss > jnp.float32(0.0),
        jnp.where(pen_power > target_loss, armour_hg * wt.armour_pen_damage_scale, jnp.float32(0.0)),
        jnp.float32(1.0),
    )
    raw_dmg = raw_dist_dmg * hg_mult * armour_factor
    if pen_scale is not None:
        raw_dmg = raw_dmg * pen_scale
    if wt.defender_damage_scale is not None:
        is_defender = (agents.team != jnp.int8(attacking_team))[:, :, None]
        raw_dmg = jnp.where(is_defender, raw_dmg * wt.defender_damage_scale.astype(jnp.float32), raw_dmg)
    spawn_ff_scale = (
        jnp.float32(DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE)
        if wt.friendly_fire_spawn_scale is None
        else wt.friendly_fire_spawn_scale.astype(jnp.float32)
    )
    ff_scale = (
        wt.friendly_fire_scale
        if either_in_spawn is None
        else jnp.where(either_in_spawn, spawn_ff_scale, wt.friendly_fire_scale)
    )
    scaled_dmg = jnp.where(same_team, raw_dmg * ff_scale, raw_dmg)
    return jnp.where(hit_mask, _engine_health_taken(scaled_dmg), jnp.float32(0.0))


def _effective_spread_rad(
    weapon: WeaponSubState,
    wt: BallisticsTables,
    team: jax.Array,
    attacking_team: int,
) -> jax.Array:
    """Compute per-agent shot spread angle (radians), scaling non-attackers when configured."""
    eff_spread = jnp.maximum(weapon.spread, jnp.float32(0.0))
    if wt.defender_spread_scale is not None:
        is_defender = team != jnp.int8(attacking_team)
        eff_spread = jnp.where(is_defender, eff_spread * wt.defender_spread_scale.astype(jnp.float32), eff_spread)
    return jnp.arctan(eff_spread)


def _intersect_vertical_cylinder(
    eyes: jax.Array,
    shot_dir: jax.Array,
    cyl_xy: jax.Array,
    *,
    z_lo: jax.Array,
    z_hi: jax.Array,
    radius: float | jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Intersect pairwise rays ``(B, A, 3)`` against vertical cylinders ``cyl_xy[B, A, 2]``."""
    r = jnp.asarray(radius, dtype=jnp.float32)
    ox = eyes[:, :, None, 0] - cyl_xy[:, None, :, 0]
    oy = eyes[:, :, None, 1] - cyl_xy[:, None, :, 1]
    oz = eyes[:, :, None, 2]
    dx = shot_dir[:, :, None, 0]
    dy = shot_dir[:, :, None, 1]
    dz = shot_dir[:, :, None, 2]

    a = dx * dx + dy * dy
    b = ox * dx + oy * dy
    c = ox * ox + oy * oy - r * r
    has_xy = a > jnp.float32(1e-8)
    a_safe = jnp.where(has_xy, a, jnp.float32(1.0))
    disc = b * b - a * c
    sqrt_disc = jnp.sqrt(jnp.maximum(disc, jnp.float32(0.0)))
    t0 = (-b - sqrt_disc) / a_safe
    t1 = (-b + sqrt_disc) / a_safe
    in_xy_flat = c <= jnp.float32(0.0)
    txy_lo = jnp.where(
        has_xy,
        jnp.maximum(t0, jnp.float32(0.0)),
        jnp.where(in_xy_flat, jnp.float32(0.0), jnp.float32(jnp.inf)),
    )
    txy_hi = jnp.where(
        has_xy,
        t1,
        jnp.where(in_xy_flat, jnp.float32(jnp.inf), jnp.float32(-jnp.inf)),
    )
    cyl_ok = jnp.where(has_xy, (disc >= jnp.float32(0.0)) & (t1 >= jnp.float32(0.0)), in_xy_flat)

    has_dz = jnp.abs(dz) > jnp.float32(1e-6)
    safe_dz = jnp.where(has_dz, dz, jnp.float32(1.0))
    tz0 = (z_lo - oz) / safe_dz
    tz1 = (z_hi - oz) / safe_dz
    in_z_flat = (oz >= z_lo) & (oz <= z_hi)
    tz_lo = jnp.where(
        has_dz,
        jnp.minimum(tz0, tz1),
        jnp.where(in_z_flat, jnp.float32(0.0), jnp.float32(jnp.inf)),
    )
    tz_hi = jnp.where(
        has_dz,
        jnp.maximum(tz0, tz1),
        jnp.where(in_z_flat, jnp.float32(jnp.inf), jnp.float32(-jnp.inf)),
    )

    t_hit = jnp.maximum(txy_lo, tz_lo)
    t_exit = jnp.minimum(txy_hi, tz_hi)
    hit = (
        cyl_ok
        & (z_hi > z_lo)
        & (t_hit <= t_exit)
        & (t_exit >= jnp.float32(0.0))
        & (t_hit <= jnp.float32(_MAX_BALLISTIC_RANGE))
    )
    return hit, jnp.maximum(t_hit, jnp.float32(0.0))


def _select_band_params(
    target_stance: jax.Array,
    crouch_ads: jax.Array,
    *,
    stand: tuple[float, float, float],
    crouch: tuple[float, float, float],
    crouch_ads_band: tuple[float, float, float],
    prone: tuple[float, float, float],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Select per-target ``(radius, z_lo, z_hi)`` arrays with shape ``(B, 1, A)``."""
    is_prone = (target_stance == STANCE_PRONE)[:, None, :]
    is_crouch = (target_stance == STANCE_CROUCH)[:, None, :]

    def _pick(idx: int) -> jax.Array:
        crouch_val = jnp.where(crouch_ads, jnp.float32(crouch_ads_band[idx]), jnp.float32(crouch[idx]))
        return jnp.where(
            is_prone,
            jnp.float32(prone[idx]),
            jnp.where(is_crouch, crouch_val, jnp.float32(stand[idx])),
        ).astype(jnp.float32)

    return _pick(0), _pick(1), _pick(2)


def _intersect_body_cylinders(
    eyes: jax.Array,
    shot_dir: jax.Array,
    target_pos: jax.Array,
    target_stance: jax.Array,
    *,
    target_yaw: jax.Array | None = None,
    target_lean_offsets: jax.Array | None = None,
    target_crouch_ads: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Intersect pairwise rays ``(B, A, 3)`` against per-stance head, chest, stomach, and leg cylinders.

    Returns ``(body_hit[B, A, A], hit_dist[B, A, A], hit_group[B, A, A])``. Head hits map
    to ``GROUP_HEAD``, chest and stomach hits to ``GROUP_CHEST``, and leg hits to
    ``GROUP_LIMB``. When ``target_lean_offsets`` is non-zero, the head cylinder shifts
    laterally by ``lean_offsets[..., 2]`` along the target's left axis and vertically by
    ``lean_offsets[..., 1]``. When ``target_crouch_ads`` is true, the head band shifts up
    to ``[CROUCH_ADS_HEAD_Z_LO, CROUCH_ADS_HEAD_Z_HI]`` and the chest stretches up to meet it.
    """
    feet_z = target_pos[:, None, :, 2]
    crouch_ads = (
        jnp.zeros((int(target_stance.shape[0]), 1, int(target_stance.shape[1])), dtype=jnp.bool_)
        if target_crouch_ads is None
        else target_crouch_ads[:, None, :].astype(jnp.bool_)
    )

    head_r, head_band_lo, head_band_hi = _select_band_params(
        target_stance,
        crouch_ads,
        stand=_STAND_HEAD,
        crouch=_CROUCH_HEAD,
        crouch_ads_band=_CROUCH_ADS_HEAD,
        prone=_PRONE_HEAD,
    )
    chest_r, chest_lo, chest_hi = _select_band_params(
        target_stance,
        crouch_ads,
        stand=_STAND_CHEST,
        crouch=_CROUCH_CHEST,
        crouch_ads_band=_CROUCH_ADS_CHEST,
        prone=_PRONE_CHEST,
    )
    stomach_r, stomach_lo, stomach_hi = _select_band_params(
        target_stance,
        crouch_ads,
        stand=_STAND_STOMACH,
        crouch=_CROUCH_STOMACH,
        crouch_ads_band=_CROUCH_STOMACH,
        prone=_PRONE_STOMACH,
    )
    legs_r, legs_lo, legs_hi = _select_band_params(
        target_stance,
        crouch_ads,
        stand=_STAND_LEGS,
        crouch=_CROUCH_LEGS,
        crouch_ads_band=_CROUCH_LEGS,
        prone=_PRONE_LEGS,
    )

    if target_yaw is not None and target_lean_offsets is not None:
        rad = jnp.deg2rad(target_yaw.astype(jnp.float32))
        head_y = target_lean_offsets[..., 2].astype(jnp.float32)
        shot_z = target_lean_offsets[..., 1].astype(jnp.float32)[:, None, :]
        head_xy = jnp.stack(
            [target_pos[..., 0] - jnp.sin(rad) * head_y, target_pos[..., 1] + jnp.cos(rad) * head_y],
            axis=-1,
        )
        head_z_lo = jnp.maximum(feet_z, feet_z + head_band_lo + shot_z)
        head_z_hi = jnp.maximum(head_z_lo + jnp.float32(1.0), feet_z + head_band_hi + shot_z)
    else:
        head_xy = target_pos[..., :2]
        head_z_lo = feet_z + head_band_lo
        head_z_hi = feet_z + head_band_hi

    head_hit, head_t = _intersect_vertical_cylinder(
        eyes,
        shot_dir,
        head_xy,
        z_lo=head_z_lo,
        z_hi=head_z_hi,
        radius=head_r,
    )
    chest_hit, chest_t = _intersect_vertical_cylinder(
        eyes,
        shot_dir,
        target_pos[..., :2],
        z_lo=feet_z + chest_lo,
        z_hi=feet_z + chest_hi,
        radius=chest_r,
    )
    stomach_hit, stomach_t = _intersect_vertical_cylinder(
        eyes,
        shot_dir,
        target_pos[..., :2],
        z_lo=feet_z + stomach_lo,
        z_hi=feet_z + stomach_hi,
        radius=stomach_r,
    )
    legs_hit, legs_t = _intersect_vertical_cylinder(
        eyes,
        shot_dir,
        target_pos[..., :2],
        z_lo=feet_z + legs_lo,
        z_hi=feet_z + legs_hi,
        radius=legs_r,
    )

    inf = jnp.float32(jnp.inf)
    t_stack = jnp.stack(
        [
            jnp.where(head_hit, head_t, inf),
            jnp.where(chest_hit, chest_t, inf),
            jnp.where(stomach_hit, stomach_t, inf),
            jnp.where(legs_hit, legs_t, inf),
        ],
        axis=-1,
    )
    body_hit = head_hit | chest_hit | stomach_hit | legs_hit
    best_band = jnp.argmin(t_stack, axis=-1).astype(jnp.int32)
    t_min = jnp.min(t_stack, axis=-1)
    t_safe = jnp.where(body_hit, t_min, jnp.float32(0.0))
    hit_group = jnp.where(
        best_band == jnp.int32(0),
        jnp.int32(GROUP_HEAD),
        jnp.where(best_band == jnp.int32(3), jnp.int32(GROUP_LIMB), jnp.int32(GROUP_CHEST)),
    )
    return body_hit, t_safe, hit_group


def _resolve_dynamic_obstacle_effects(
    eyes: jax.Array,
    shot_dir: jax.Array,
    hit_dist: jax.Array,
    eligible: jax.Array,
    *,
    fired: jax.Array,
    wid: jax.Array,
    wt: BallisticsTables,
    world: WorldDynamicState | None,
    tables: SimStaticTables,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Compute bullet penetration attenuation and breakable HP damage from dynamic obstacles."""
    if world is None or (tables.door_bounds is None and tables.breakable_bounds is None):
        return None, None

    batch_size = int(fired.shape[0])
    pen_scale: jax.Array | None = None
    breakable_damage: jax.Array | None = None

    if tables.door_bounds is not None:
        door_bounds, door_blocking = active_door_blocks(world, tables, batch_size)
        door_hit, _ = ray_hits_aabb(
            eyes[:, :, None, None, :],
            shot_dir[:, :, None, None, :],
            hit_dist[:, :, :, None],
            door_bounds[:, None, None, :, :],
        )
        crosses_closed = jnp.any(door_hit & door_blocking[:, None, None, :], axis=-1)
        pen_scale = jnp.where(
            crosses_closed,
            jnp.float32(CLOSED_DOOR_DAMAGE_SCALE),
            jnp.float32(1.0),
        )

    if tables.breakable_bounds is not None:
        brk_bounds, brk_kind, brk_intact = active_breakable_blocks(world, tables, batch_size)
        # Intact opaque crates attenuate bullets; glass windows let shots through cleanly.
        crate_intact = brk_intact & (brk_kind == jnp.int8(BREAKABLE_CRATE))
        crate_hit, _ = ray_hits_aabb(
            eyes[:, :, None, None, :],
            shot_dir[:, :, None, None, :],
            hit_dist[:, :, :, None],
            brk_bounds[:, None, None, :, :],
        )
        crosses_crate = jnp.any(crate_hit & crate_intact[:, None, None, :], axis=-1)
        crate_scale = jnp.where(
            crosses_crate,
            jnp.float32(INTACT_CRATE_DAMAGE_SCALE),
            jnp.float32(1.0),
        )
        pen_scale = crate_scale if pen_scale is None else (pen_scale * crate_scale)

        # Fired shots damage the nearest intact breakable along the ray even with no enemy behind it.
        has_agent_hit = jnp.any(eligible, axis=-1)
        agent_hit_dist = jnp.min(jnp.where(eligible, hit_dist, jnp.float32(_MAX_BALLISTIC_RANGE)), axis=-1)
        max_ray_dist = jnp.where(has_agent_hit, agent_hit_dist, jnp.float32(_MAX_BALLISTIC_RANGE))
        brk_hit, brk_t = ray_hits_aabb(
            eyes[:, :, None, :],
            shot_dir[:, :, None, :],
            max_ray_dist[:, :, None],
            brk_bounds[:, None, :, :],
        )
        valid_brk_hit = fired[:, :, None] & brk_intact[:, None, :] & brk_hit
        best_k = jnp.argmin(jnp.where(valid_brk_hit, brk_t, jnp.float32(jnp.inf)), axis=-1)
        any_brk_hit = jnp.any(valid_brk_hit, axis=-1)
        k_idx = jnp.arange(int(brk_bounds.shape[1]), dtype=jnp.int32)[None, None, :]
        nearest_mask = any_brk_hit[:, :, None] & (k_idx == best_k[:, :, None])
        raw_brk_dmg = _distance_falloff(
            jnp.where(valid_brk_hit, brk_t, jnp.float32(0.0)),
            wt.base_damage[wid][:, :, None],
            wt.min_damage[wid][:, :, None],
            wt.falloff_start[wid][:, :, None],
            wt.falloff_end[wid][:, :, None],
        )
        breakable_damage = jnp.sum(jnp.where(nearest_mask, raw_brk_dmg, jnp.float32(0.0)), axis=1).astype(jnp.float32)

    return pen_scale, breakable_damage


def _weapon_curve_or_default(table_arr: jax.Array | None, wid: jax.Array, default: float) -> jax.Array:
    """Gather a per-weapon float32 recoil curve value or fill with ``default`` when absent."""
    if table_arr is None:
        return jnp.full_like(wid, default, dtype=jnp.float32)
    return table_arr[wid].astype(jnp.float32)


def _compute_shot_kick_pack(
    k_yaw: jax.Array,
    agents: AgentState,
    weapon: WeaponSubState,
    *,
    wt: BallisticsTables,
    wid: jax.Array,
    fired: jax.Array,
    is_view_kick: jax.Array,
) -> jax.Array:
    """Compute per-agent ``(pitch_kick, yaw_kick, spread_kick)`` in ``float32[B, A, 3]``.

    Applies the theater ``Recoil*FracByWeight`` curves (base, movement speed, stance, lean,
    sights, bipod, capped by ``recoil_max_scale``) and splits vertical/lateral kick by
    ``recoil_aim_punch``: view-kick agents receive ``(1 - aim_punch)`` while stock-bot
    defenders accumulate ``aim_punch``.
    """
    base_scale = _weapon_curve_or_default(wt.recoil_base_scale, wid, 1.0)
    move_scale = _weapon_curve_or_default(wt.recoil_move_scale, wid, 1.0)
    stand_scale = _weapon_curve_or_default(wt.recoil_stand_scale, wid, 1.0)
    crouch_scale = _weapon_curve_or_default(wt.recoil_crouch_scale, wid, _CROUCH_RECOIL_SCALE)
    prone_scale = _weapon_curve_or_default(wt.recoil_prone_scale, wid, _PRONE_RECOIL_SCALE)
    max_scale = _weapon_curve_or_default(wt.recoil_max_scale, wid, _DEFAULT_RECOIL_MAX_SCALE)
    bipod_scale = _weapon_curve_or_default(wt.recoil_bipod_scale, wid, _BIPOD_RECOIL_SCALE)

    speed = jnp.linalg.norm(agents.vel.astype(jnp.float32), axis=-1)
    moving = jnp.clip(speed / jnp.float32(_RECOIL_MOVE_FULL_SPEED), jnp.float32(0.0), jnp.float32(1.0))
    leaning = jnp.clip(
        (jnp.abs(agents.motor.lean.astype(jnp.float32)) - jnp.float32(_RECOIL_LEAN_DEAD))
        * jnp.float32(_RECOIL_LEAN_GAIN),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    stance_scale = jnp.where(
        agents.stance == STANCE_PRONE,
        prone_scale,
        jnp.where(agents.stance == STANCE_CROUCH, crouch_scale, stand_scale),
    )
    sights_factor = jnp.float32(1.0) - jnp.float32(_ADS_RECOIL_SCALE) * weapon.sights_up
    bipod_factor = jnp.where(weapon.bipod_deployed, bipod_scale, jnp.float32(1.0))
    raw_scale = (
        base_scale
        * (jnp.float32(1.0) + (move_scale - jnp.float32(1.0)) * moving)
        * stance_scale
        * (jnp.float32(1.0) + (base_scale - jnp.float32(1.0)) * leaning)
        * sights_factor
        * bipod_factor
    )
    recoil_scale = jnp.clip(raw_scale, jnp.float32(0.0), max_scale)

    if wt.recoil_aim_punch is None:
        kick_share = jnp.ones_like(wid, dtype=jnp.float32)
    else:
        punch_share = jnp.clip(wt.recoil_aim_punch[wid].astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
        kick_share = jnp.where(is_view_kick, jnp.float32(1.0) - punch_share, punch_share)

    yaw_draw = jax.random.uniform(k_yaw, agents.alive.shape, dtype=jnp.float32, minval=-1.0, maxval=1.0)
    raw_pitch_kick = jnp.where(fired, wt.recoil_pitch_per_shot[wid] * recoil_scale * kick_share, jnp.float32(0.0))
    raw_yaw_kick = jnp.where(
        fired, yaw_draw * wt.recoil_yaw_per_shot[wid] * recoil_scale * kick_share, jnp.float32(0.0)
    )
    roll_rad = jnp.radians(agents.motor.lean.astype(jnp.float32) * jnp.float32(LEAN_ROLL_MAX_DEG))
    cos_r = jnp.cos(roll_rad)
    sin_r = jnp.sin(roll_rad)
    rot_pitch_kick = raw_pitch_kick * cos_r + raw_yaw_kick * sin_r
    rot_yaw_kick = raw_yaw_kick * cos_r - raw_pitch_kick * sin_r
    return jnp.stack(
        [
            rot_pitch_kick,
            rot_yaw_kick,
            jnp.where(fired, wt.spread_per_shot[wid] * recoil_scale, jnp.float32(0.0)),
        ],
        axis=-1,
    )


def _attribute_bullet_damage_and_kills(
    dmg_matrix: jax.Array,
    *,
    died: jax.Array,
    same_team: jax.Array,
    enemy_pair: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Split pairwise bullet damage and lethal hits into enemy-only vs friendly-fire tallies."""
    agent_idx = jnp.arange(int(dmg_matrix.shape[1]), dtype=jnp.int32)
    damage_dealt = jnp.sum(jnp.where(enemy_pair, dmg_matrix, jnp.float32(0.0)), axis=2)
    damage_taken = jnp.sum(dmg_matrix, axis=1)
    team_damage = jnp.sum(jnp.where(same_team, dmg_matrix, jnp.float32(0.0)), axis=2)
    best_killer = jnp.argmax(dmg_matrix, axis=1)
    has_killer = died & (jnp.max(dmg_matrix, axis=1) > jnp.float32(0.0))
    killer_mask = has_killer[:, None, :] & (agent_idx[None, :, None] == best_killer[:, None, :])
    kills = jnp.sum((killer_mask & enemy_pair).astype(jnp.int32), axis=2)
    team_kills = jnp.sum((killer_mask & same_team).astype(jnp.int32), axis=2)
    return damage_dealt, damage_taken, team_damage, kills, team_kills


def _resolve_hit_visibility(
    eyes: jax.Array,
    shot_dir: jax.Array,
    hit_dist: jax.Array,
    pre_eligible: jax.Array,
    pre_near_miss: jax.Array,
    *,
    agents: AgentState,
    tables: SimStaticTables | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Gate bullet hits by 3D impact-point BVH trace (1 ray per shooter) or eye-LOS fallback."""
    batch_size, num_agents = agents.alive.shape
    agent_idx = jnp.arange(num_agents, dtype=jnp.int32)
    bvh = None if tables is None else tables.sight_bvh
    if tables is not None and bvh is not None and int(bvh.bmin.shape[0]) > 0:
        has_body_hit = jnp.any(pre_eligible, axis=-1)
        nearest_target = jnp.argmin(jnp.where(pre_eligible, hit_dist, jnp.float32(jnp.inf)), axis=-1)
        nearest_dist = jnp.take_along_axis(hit_dist, nearest_target[:, :, None], axis=-1)[..., 0]
        impact_pos = eyes + shot_dir * jnp.where(has_body_hit, nearest_dist, jnp.float32(0.0))[..., None]
        impact_blocked = bvh_segments_blocked(bvh, eyes, impact_pos, active_mask=has_body_hit)
        eligible = pre_eligible & (~impact_blocked[:, :, None])
        hit_mask = (has_body_hit & (~impact_blocked))[:, :, None] & (
            agent_idx[None, None, :] == nearest_target[:, :, None]
        )
        near_miss_los = geometric_los_pairs(agents, tables, cand_mask=pre_near_miss)
        return eligible, hit_mask, near_miss_los

    geom_los = (
        geometric_los_pairs(agents, tables, cand_mask=pre_eligible | pre_near_miss)
        if tables is not None
        else jnp.ones((batch_size, num_agents, num_agents), dtype=jnp.bool_)
    )
    eligible = pre_eligible & geom_los
    best_target = jnp.argmin(jnp.where(eligible, hit_dist, jnp.float32(jnp.inf)), axis=-1)
    hit_mask = jnp.any(eligible, axis=-1)[:, :, None] & (agent_idx[None, None, :] == best_target[:, :, None])
    return eligible, hit_mask, geom_los


def _melee_blocked_by_dynamic_obstacles(
    eyes: jax.Array,
    to_target: jax.Array,
    dist: jax.Array,
    *,
    world: WorldDynamicState | None,
    tables: SimStaticTables | None,
) -> jax.Array:
    """Return ``bool[B, A, A]`` mask of melee segments blocked by closed doors or intact breakables."""
    batch_size = int(eyes.shape[0])
    blocked = jnp.zeros(dist.shape, dtype=jnp.bool_)
    if tables is None or world is None:
        return blocked
    melee_dir = to_target / jnp.maximum(dist, jnp.float32(1e-6))[..., None]
    if tables.door_bounds is not None:
        door_bounds, door_blocking = active_door_blocks(world, tables, batch_size)
        door_hit, _ = ray_hits_aabb(
            eyes[:, :, None, None, :],
            melee_dir[:, :, :, None, :],
            dist[:, :, :, None],
            door_bounds[:, None, None, :, :],
        )
        blocked = blocked | jnp.any(door_hit & door_blocking[:, None, None, :], axis=-1)
    if tables.breakable_bounds is not None:
        brk_bounds, _, brk_intact = active_breakable_blocks(world, tables, batch_size)
        brk_hit, _ = ray_hits_aabb(
            eyes[:, :, None, None, :],
            melee_dir[:, :, :, None, :],
            dist[:, :, :, None],
            brk_bounds[:, None, None, :, :],
        )
        blocked = blocked | jnp.any(brk_hit & brk_intact[:, None, None, :], axis=-1)
    return blocked


def _resolve_melee_damage_matrix(
    agents: AgentState,
    wt: BallisticsTables,
    *,
    melee_struck: jax.Array,
    eyes: jax.Array,
    not_self: jax.Array,
    target_alive: jax.Array,
    same_team: jax.Array,
    either_in_spawn: jax.Array,
    world: WorldDynamicState | None = None,
    tables: SimStaticTables | None = None,
) -> jax.Array:
    """Compute rounded ``(B, A, A)`` knife melee damage matrix.

    Uses theater-backed front/backstab damage (60 / 260 by default), live-measured reach
    (79 u standing, 91 u crouched-on-standing, 85 u prone / crouched-on-low), 40 deg
    half-angle view cone, closed-door / intact-breakable / BVH blocking, armor/hitgroup
    immunity, and standard friendly-fire scaling (0.25x -> 15 front / 65 behind).
    """
    batch_size, num_agents = agents.alive.shape
    agent_idx = jnp.arange(num_agents, dtype=jnp.int32)
    fwd = _view_forward(agents.yaw, agents.pitch)

    # Nearest vertical point on each target's body cylinder [feet_z, feet_z + body_h] to attacker eye_z.
    target_feet_z = agents.pos[:, None, :, 2].astype(jnp.float32)
    target_top_z = target_feet_z + stance_body_heights(agents.stance)[:, None, :]
    target_z = jnp.clip(eyes[:, :, None, 2], target_feet_z, target_top_z)
    target_pt = jnp.stack(
        [
            jnp.broadcast_to(agents.pos[:, None, :, 0].astype(jnp.float32), (batch_size, num_agents, num_agents)),
            jnp.broadcast_to(agents.pos[:, None, :, 1].astype(jnp.float32), (batch_size, num_agents, num_agents)),
            target_z,
        ],
        axis=-1,
    )
    to_target = target_pt - eyes[:, :, None, :]
    dist = jnp.linalg.norm(to_target, axis=-1)

    base_melee_range = (
        jnp.float32(KNIFE_THEATER_RANGE)
        if wt.melee_range is None
        else jnp.broadcast_to(jnp.asarray(wt.melee_range, dtype=jnp.float32), (batch_size, num_agents))[:, :, None]
    )
    attacker_crouch = (agents.stance == STANCE_CROUCH)[:, :, None]
    target_stand = (agents.stance == STANCE_STAND)[:, None, :]
    attacker_stand = (agents.stance == STANCE_STAND)[:, :, None]
    reach = base_melee_range + jnp.where(
        attacker_crouch & target_stand,
        jnp.float32(_KNIFE_CROUCH_ON_STAND_REACH_OFFSET),
        jnp.where(
            attacker_stand,
            jnp.float32(_KNIFE_STAND_REACH_OFFSET),
            jnp.float32(_KNIFE_PRONE_REACH_OFFSET),
        ),
    )
    in_reach = dist <= reach

    cos_min = jnp.cos(jnp.deg2rad(jnp.float32(KNIFE_HIT_CONE_HALF_DEG)))
    cos_ang = jnp.sum(fwd[:, :, None, :] * to_target, axis=-1) / jnp.maximum(dist, jnp.float32(1e-6))
    in_cone = (dist <= jnp.float32(1e-4)) | (cos_ang >= cos_min)

    pre_melee = (
        melee_struck[:, :, None]
        & not_self
        & target_alive
        & in_reach
        & in_cone
        & (~_melee_blocked_by_dynamic_obstacles(eyes, to_target, dist, world=world, tables=tables))
    )

    bvh = None if tables is None else tables.sight_bvh
    if tables is not None and bvh is not None and int(bvh.bmin.shape[0]) > 0:
        has_cand = jnp.any(pre_melee, axis=-1)
        nearest_t = jnp.argmin(jnp.where(pre_melee, dist, jnp.float32(jnp.inf)), axis=-1)
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
        a_idx = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
        nearest_pt = target_pt[b_idx, a_idx, nearest_t]
        blocked = bvh_segments_blocked(bvh, eyes, nearest_pt, active_mask=has_cand)
        melee_hit = (has_cand & (~blocked))[:, :, None] & (agent_idx[None, None, :] == nearest_t[:, :, None])
    else:
        melee_los = (
            geometric_los_pairs(agents, tables, cand_mask=pre_melee)
            if tables is not None
            else jnp.ones((batch_size, num_agents, num_agents), dtype=jnp.bool_)
        )
        elig_melee = pre_melee & melee_los
        nearest_t = jnp.argmin(jnp.where(elig_melee, dist, jnp.float32(jnp.inf)), axis=-1)
        melee_hit = jnp.any(elig_melee, axis=-1)[:, :, None] & (agent_idx[None, None, :] == nearest_t[:, :, None])

    # Backstab: victim facing away -> dot(victim_fwd_xy, attacker_to_victim_xy) > 0 (within 90 deg of away).
    victim_yaw_r = jnp.deg2rad(agents.yaw.astype(jnp.float32))
    victim_fwd_x = jnp.cos(victim_yaw_r)[:, None, :]
    victim_fwd_y = jnp.sin(victim_yaw_r)[:, None, :]
    a2v_x = agents.pos[:, None, :, 0].astype(jnp.float32) - agents.pos[:, :, None, 0].astype(jnp.float32)
    a2v_y = agents.pos[:, None, :, 1].astype(jnp.float32) - agents.pos[:, :, None, 1].astype(jnp.float32)
    is_backstab = (victim_fwd_x * a2v_x + victim_fwd_y * a2v_y) > jnp.float32(0.0)

    front_dmg = (
        jnp.float32(KNIFE_DAMAGE_FRONT)
        if wt.melee_damage is None
        else jnp.broadcast_to(jnp.asarray(wt.melee_damage, dtype=jnp.float32), (batch_size, num_agents))[:, :, None]
    )
    behind_bonus = (
        jnp.float32(KNIFE_DAMAGE_BEHIND_BONUS)
        if wt.melee_behind_bonus is None
        else jnp.broadcast_to(jnp.asarray(wt.melee_behind_bonus, dtype=jnp.float32), (batch_size, num_agents))[
            :, :, None
        ]
    )
    raw_melee_dmg = jnp.where(is_backstab, front_dmg + behind_bonus, front_dmg)
    spawn_ff_scale = (
        jnp.float32(DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE)
        if wt.friendly_fire_spawn_scale is None
        else wt.friendly_fire_spawn_scale.astype(jnp.float32)
    )
    ff_scale = jnp.where(either_in_spawn, spawn_ff_scale, wt.friendly_fire_scale)
    scaled_melee_dmg = jnp.where(same_team, raw_melee_dmg * ff_scale, raw_melee_dmg)
    return jnp.where(melee_hit, _engine_health_taken(scaled_melee_dmg), jnp.float32(0.0))


def _resolve_pairwise_hits(
    key: jax.Array,
    agents: AgentState,
    weapon: WeaponSubState,
    perception: PerceptionState,
    *,
    action: CombatAction,
    wt: BallisticsTables,
    wid: jax.Array,
    fired: jax.Array,
    melee_struck: jax.Array | None = None,
    world: WorldDynamicState | None = None,
    tables: SimStaticTables | None = None,
    attacking_team: int = TEAM_SECURITY,
    stage_idx: jax.Array | None = None,
    enable_sights: bool = True,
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
    jax.Array | None,
]:
    """Resolve hits, damage, kills, deaths, suppression, shot recoil kicks, and breakable damage."""
    del action, perception
    batch_size, num_agents = agents.alive.shape
    k_yaw, k_shot = jax.random.split(key)
    is_view_kick = agents.team == jnp.int8(attacking_team)
    kick_pack = _compute_shot_kick_pack(
        k_yaw,
        agents,
        weapon,
        wt=wt,
        wid=wid,
        fired=fired,
        is_view_kick=is_view_kick,
    )

    eff_yaw = jnp.where(is_view_kick, agents.yaw, agents.yaw + weapon.recoil_yaw)
    eff_pitch = jnp.where(is_view_kick, agents.pitch, agents.pitch + weapon.recoil_pitch)
    fwd = _view_forward(eff_yaw, eff_pitch)
    jitter_angles = jax.random.normal(k_shot, (batch_size, num_agents, 2), dtype=jnp.float32)
    spread_rad = _effective_spread_rad(weapon, wt, agents.team, attacking_team)
    shot_dir = _view_forward(
        eff_yaw + jnp.rad2deg(jitter_angles[..., 0] * spread_rad),
        eff_pitch + jnp.rad2deg(jitter_angles[..., 1] * spread_rad),
    )

    eyes = _eye_positions(agents)
    delta = eyes[:, None, :, :] - eyes[:, :, None, :]
    dist = jnp.linalg.norm(delta, axis=-1)

    target_crouch_ads = (
        (agents.stance == STANCE_CROUCH) & (weapon.sights_up > jnp.float32(0.0)) & jnp.bool_(enable_sights)
    )

    body_hit, hit_dist, hit_group = _intersect_body_cylinders(
        eyes,
        shot_dir,
        agents.pos,
        agents.stance,
        target_yaw=agents.yaw,
        target_lean_offsets=agents.motor.lean_offsets,
        target_crouch_ads=target_crouch_ads,
    )

    agent_idx = jnp.arange(num_agents, dtype=jnp.int32)
    not_self = agent_idx[None, :, None] != agent_idx[None, None, :]
    target_alive = (agents.active_mask & agents.alive)[:, None, :]
    same_team = not_self & (agents.team[:, :, None] == agents.team[:, None, :]) & (agents.team[:, :, None] != TEAM_NONE)

    pre_eligible = fired[:, :, None] & not_self & target_alive & body_hit
    proj = jnp.clip(jnp.sum(delta * fwd[:, :, None, :], axis=-1), jnp.float32(0.0), jnp.float32(_MAX_BALLISTIC_RANGE))
    perp_sq = jnp.sum(jnp.square(delta - proj[..., None] * fwd[:, :, None, :]), axis=-1)
    r_sq = jnp.float32(NEAR_MISS_RADIUS * NEAR_MISS_RADIUS)
    pre_near_miss = fired[:, :, None] & not_self & ~same_team & target_alive & (perp_sq <= r_sq)

    eligible, hit_mask, near_miss_los = _resolve_hit_visibility(
        eyes,
        shot_dir,
        hit_dist,
        pre_eligible,
        pre_near_miss,
        agents=agents,
        tables=tables,
    )
    enemy_pair = (
        not_self
        & (agents.team[:, :, None] != agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
    )

    pen_scale, breakable_damage = (
        (None, None)
        if tables is None
        else _resolve_dynamic_obstacle_effects(
            eyes,
            shot_dir,
            hit_dist,
            eligible,
            fired=fired,
            wid=wid,
            wt=wt,
            world=world,
            tables=tables,
        )
    )

    in_spawn = in_team_spawn_area(
        agents,
        tables,
        stage_idx=stage_idx,
        attacking_team=attacking_team,
    )
    either_in_spawn = in_spawn[:, :, None] | in_spawn[:, None, :]

    dmg_matrix = _compute_damage_matrix(
        agents,
        wt,
        wid=wid,
        dist=dist,
        group_idx=hit_group,
        hit_mask=hit_mask,
        same_team=same_team,
        either_in_spawn=either_in_spawn,
        attacking_team=attacking_team,
        pen_scale=pen_scale,
    )
    if melee_struck is not None:
        dmg_matrix = dmg_matrix + _resolve_melee_damage_matrix(
            agents,
            wt,
            melee_struck=melee_struck,
            eyes=eyes,
            not_self=not_self,
            target_alive=target_alive,
            same_team=same_team,
            either_in_spawn=either_in_spawn,
            world=world,
            tables=tables,
        )
    damage_taken = jnp.sum(dmg_matrix, axis=1)
    new_health = jnp.where(
        agents.active_mask & agents.alive,
        jnp.clip(agents.health - damage_taken, jnp.float32(0.0), jnp.float32(FULL_HEALTH)),
        jnp.where(agents.active_mask, agents.health, jnp.float32(0.0)),
    )
    died = agents.active_mask & agents.alive & (new_health <= jnp.float32(0.0))
    new_alive = agents.alive & ~died
    deaths = died.astype(jnp.int32)
    damage_dealt, damage_taken, team_damage, kills, team_kills = _attribute_bullet_damage_and_kills(
        dmg_matrix,
        died=died,
        same_team=same_team,
        enemy_pair=enemy_pair,
    )

    supp_inc = wt.suppression_increment[wid][:, :, None]
    near_supp = supp_inc * jnp.maximum(jnp.float32(1.0) - perp_sq / r_sq, jnp.float32(0.0))
    supp_matrix = jnp.where(
        hit_mask & ~same_team,
        supp_inc,
        jnp.where(pre_near_miss & near_miss_los, near_supp, jnp.float32(0.0)),
    )
    suppression_added = jnp.minimum(jnp.sum(supp_matrix, axis=1), jnp.float32(MAX_LEVEL))

    return (
        new_health,
        new_alive,
        damage_dealt,
        damage_taken,
        team_damage,
        kills,
        team_kills,
        deaths,
        suppression_added,
        kick_pack,
        breakable_damage,
    )


def _resolve_pairwise_hits_pallas(
    key: jax.Array,
    agents: AgentState,
    weapon: WeaponSubState,
    *,
    wt: BallisticsTables,
    wid: jax.Array,
    fired: jax.Array,
    melee_struck: jax.Array,
    world: WorldDynamicState | None,
    tables: SimStaticTables,
    attacking_team: int,
    stage_idx: jax.Array | None,
    enable_sights: bool,
    use_pallas: bool | None,
    pallas_interpret: bool,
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
    jax.Array | None,
]:
    """Fused 2-kernel Pallas-Triton GPU execution path for ``_resolve_pairwise_hits``."""
    batch_size, num_agents = agents.alive.shape
    k_yaw, k_shot = jax.random.split(key)
    is_view_kick = agents.team == jnp.int8(attacking_team)
    kick_pack = _compute_shot_kick_pack(
        k_yaw,
        agents,
        weapon,
        wt=wt,
        wid=wid,
        fired=fired,
        is_view_kick=is_view_kick,
    )
    eff_yaw = jnp.where(is_view_kick, agents.yaw, agents.yaw + weapon.recoil_yaw)
    eff_pitch = jnp.where(is_view_kick, agents.pitch, agents.pitch + weapon.recoil_pitch)
    fwd = _view_forward(eff_yaw, eff_pitch)
    jitter_angles = jax.random.normal(k_shot, (batch_size, num_agents, 2), dtype=jnp.float32)
    spread_rad = _effective_spread_rad(weapon, wt, agents.team, attacking_team)
    shot_dir = _view_forward(
        eff_yaw + jnp.rad2deg(jitter_angles[..., 0] * spread_rad),
        eff_pitch + jnp.rad2deg(jitter_angles[..., 1] * spread_rad),
    )
    eyes = _eye_positions(agents)

    obst = _prepare_ballistics_obstacles(tables, world, batch_size)
    target_crouch_ads = (
        (agents.stance == STANCE_CROUCH) & (weapon.sights_up > jnp.float32(0.0)) & jnp.bool_(enable_sights)
    )
    melee_range = (
        jnp.full((batch_size, num_agents), KNIFE_THEATER_RANGE, dtype=jnp.float32)
        if wt.melee_range is None
        else jnp.broadcast_to(jnp.asarray(wt.melee_range, dtype=jnp.float32), (batch_size, num_agents))
    )
    melee_damage = (
        jnp.full((batch_size, num_agents), KNIFE_DAMAGE_FRONT, dtype=jnp.float32)
        if wt.melee_damage is None
        else jnp.broadcast_to(jnp.asarray(wt.melee_damage, dtype=jnp.float32), (batch_size, num_agents))
    )
    melee_behind_bonus = (
        jnp.full((batch_size, num_agents), KNIFE_DAMAGE_BEHIND_BONUS, dtype=jnp.float32)
        if wt.melee_behind_bonus is None
        else jnp.broadcast_to(jnp.asarray(wt.melee_behind_bonus, dtype=jnp.float32), (batch_size, num_agents))
    )

    (
        has_body_hit,
        nearest_target,
        nearest_dist,
        nearest_group,
        nearest_eye_dist,
        impact_pos,
        has_melee_cand,
        melee_target,
        melee_pt,
        melee_is_backstab,
        pre_near_miss,
    ) = ballistics_pairwise_select_pallas(
        agents,
        eyes=eyes,
        fwd=fwd,
        shot_dir=shot_dir,
        fired=fired,
        melee_struck=melee_struck,
        target_crouch_ads=target_crouch_ads,
        melee_range=melee_range,
        obst=obst,
        interpret=pallas_interpret,
    )

    # fired and melee_struck are strictly mutually exclusive per agent -> merge bullet & melee BVH trace into 1 call.
    bvh = tables.sight_bvh
    assert bvh is not None
    has_any_hit = has_body_hit | has_melee_cand
    ray_end = jnp.where(has_body_hit[..., None], impact_pos, melee_pt)
    hit_blocked = bvh_segments_blocked(
        bvh,
        eyes,
        ray_end,
        active_mask=has_any_hit,
        use_pallas=use_pallas,
        interpret=pallas_interpret,
    )
    near_miss_los = geometric_los_pairs(agents, tables, cand_mask=pre_near_miss)
    in_spawn = in_team_spawn_area(
        agents,
        tables,
        stage_idx=stage_idx,
        attacking_team=attacking_team,
    )

    (
        new_health,
        new_alive,
        dmg_dealt,
        dmg_taken,
        team_dmg,
        kills,
        team_kills,
        deaths,
        supp_added,
        brk_dmg,
    ) = ballistics_damage_and_accumulate_pallas(
        agents,
        wt,
        wid=wid,
        eyes=eyes,
        fwd=fwd,
        shot_dir=shot_dir,
        fired=fired,
        bullet_hit=has_body_hit & (~hit_blocked),
        nearest_target=nearest_target,
        nearest_dist=nearest_dist,
        nearest_group=nearest_group,
        nearest_eye_dist=nearest_eye_dist,
        melee_hit=has_melee_cand & (~hit_blocked),
        melee_target=melee_target,
        melee_is_backstab=melee_is_backstab,
        pre_near_miss=pre_near_miss,
        near_miss_los=near_miss_los,
        in_spawn=in_spawn,
        obst=obst,
        attacking_team=attacking_team,
        melee_damage=melee_damage,
        melee_behind_bonus=melee_behind_bonus,
        default_spawn_ff_scale=DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE,
        has_breakables_output=(world is not None and tables.breakable_bounds is not None),
        interpret=pallas_interpret,
    )
    return (
        new_health,
        new_alive,
        dmg_dealt,
        dmg_taken,
        team_dmg,
        kills,
        team_kills,
        deaths,
        supp_added,
        kick_pack,
        brk_dmg,
    )


def _resolve_use_cuda_ffi(
    use_pallas: bool | None,
    pallas_interpret: bool,
    tables: SimStaticTables,
    num_agents: int,
) -> bool:
    """Resolve whether ``step_ballistics`` should dispatch to the fused CUDA FFI kernel."""
    return (
        use_pallas is None
        and not pallas_interpret
        and (not bool(jax.config.jax_disable_jit))
        and cuda_ffi_available()
        and supports_cuda_ballistics(tables, num_agents)
    )


def step_ballistics(  # noqa: PLR0917
    key: jax.Array,
    agents: AgentState,
    perception: PerceptionState,
    action: CombatAction,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    world: WorldDynamicState | None = None,
    attacking_team: int = TEAM_SECURITY,
    stage_idx: jax.Array | None = None,
    origin_xy: jax.Array | None = None,
    cell_size: float = CELL,
    will_start_throw: jax.Array | None = None,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> CombatStepOut:
    """Advance weapon states and resolve one tick of pairwise ballistics combat.

    Pure JAX, branchless over agents and batch lanes, with strictly 32-bit or narrower
    numeric dtypes. Automatically dispatches to the fused native CUDA C++ FFI kernel
    (or Pallas-Triton fallback) when ``tables.sight_bvh`` is present on GPU backends.
    """
    wt = _resolve_tables(tables)
    if int(agents.alive.size) > 0 and _resolve_use_cuda_ffi(
        use_pallas, pallas_interpret, tables, int(agents.alive.shape[1])
    ):
        return cuda_ballistics_step(
            key,
            agents,
            action,
            tables,
            config,
            wt=wt,
            world=world,
            attacking_team=attacking_team,
            stage_idx=stage_idx,
            will_start_throw=will_start_throw,
        )

    dt = jnp.asarray(config.dt, dtype=jnp.float32)

    weapon_mid, wid, fired, _, melee_struck = _update_weapon_lifecycle(
        agents,
        action,
        wt,
        dt,
        config,
        tables=tables,
        attacking_team=attacking_team,
        origin_xy=origin_xy,
        cell_size=cell_size,
        will_start_throw=will_start_throw,
    )
    if int(agents.alive.size) > 0 and resolve_ballistics_use_pallas(
        tables, use_pallas=use_pallas, pallas_interpret=pallas_interpret
    ):
        (
            new_health,
            new_alive,
            dmg_dealt,
            dmg_taken,
            team_dmg,
            kills,
            team_kills,
            deaths,
            supp_added,
            kick_pack,
            brk_dmg,
        ) = _resolve_pairwise_hits_pallas(
            key,
            agents,
            weapon_mid,
            wt=wt,
            wid=wid,
            fired=fired,
            melee_struck=melee_struck,
            world=world,
            tables=tables,
            attacking_team=attacking_team,
            stage_idx=stage_idx,
            enable_sights=config.enable_sights,
            use_pallas=use_pallas,
            pallas_interpret=pallas_interpret,
        )
    else:
        (
            new_health,
            new_alive,
            dmg_dealt,
            dmg_taken,
            team_dmg,
            kills,
            team_kills,
            deaths,
            supp_added,
            kick_pack,
            brk_dmg,
        ) = _resolve_pairwise_hits(
            key,
            agents,
            weapon_mid,
            perception,
            action=action,
            wt=wt,
            wid=wid,
            fired=fired,
            melee_struck=melee_struck,
            world=world,
            tables=tables,
            attacking_team=attacking_team,
            stage_idx=stage_idx,
            enable_sights=config.enable_sights,
        )

    is_view_kick = agents.team == jnp.int8(attacking_team)
    new_pitch = jnp.where(
        is_view_kick & fired,
        clamp_pitch(agents.pitch + kick_pack[..., 0]),
        agents.pitch,
    )
    new_yaw = jnp.where(
        is_view_kick & fired,
        wrap_yaw(agents.yaw + kick_pack[..., 1]),
        agents.yaw,
    )
    new_weapon = weapon_mid._replace(
        recoil_pitch=jnp.where(is_view_kick, jnp.float32(0.0), weapon_mid.recoil_pitch + kick_pack[..., 0]),
        recoil_yaw=jnp.where(is_view_kick, jnp.float32(0.0), weapon_mid.recoil_yaw + kick_pack[..., 1]),
        spread=weapon_mid.spread + kick_pack[..., 2],
    )
    stamina_loss = jnp.where(
        agents.active_mask & agents.alive,
        jnp.maximum(dmg_taken, jnp.float32(0.0)) * jnp.float32(DAMAGE_TAKE_FRAC),
        jnp.float32(0.0),
    )
    new_stamina = jnp.where(
        jnp.bool_(config.enable_stamina),
        jnp.maximum(agents.stamina - stamina_loss, jnp.float32(0.0)),
        agents.stamina,
    ).astype(jnp.float32)
    new_agents = agents._replace(
        yaw=new_yaw,
        pitch=new_pitch,
        health=new_health,
        alive=new_alive,
        stamina=new_stamina,
        weapon=new_weapon,
    )
    return CombatStepOut(
        agents=new_agents,
        damage_dealt=dmg_dealt,
        damage_taken=dmg_taken,
        team_damage=team_dmg,
        kills=kills,
        team_kills=team_kills,
        deaths=deaths,
        suppression_added=supp_added,
        fired=fired,
        breakable_damage=brk_dmg,
    )


__all__ = [
    "BARREL_BLOCK_DISTANCE",
    "CROUCH_ADS_HEAD_Z_HI",
    "CROUCH_ADS_HEAD_Z_LO",
    "DEFAULT_FRIENDLY_FIRE_SCALE",
    "DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE",
    "GROUP_CHEST",
    "GROUP_HEAD",
    "GROUP_LIMB",
    "KNIFE_COOLDOWN_SECONDS",
    "KNIFE_DAMAGE_BACKSTAB",
    "KNIFE_DAMAGE_BEHIND_BONUS",
    "KNIFE_DAMAGE_FRONT",
    "KNIFE_DRAW_TIME",
    "KNIFE_HIT_CONE_HALF_DEG",
    "KNIFE_REACH_CROUCH_ON_STAND",
    "KNIFE_REACH_LOW",
    "KNIFE_REACH_PRONE",
    "KNIFE_REACH_STAND",
    "KNIFE_THEATER_RANGE",
    "KNIFE_WINDUP_SECONDS",
    "NO_SPARE_RELOAD_BLOCK_SECONDS",
    "PRONE_FLOOR_BLOCK_PITCH_DEG",
    "RELOAD_DRY",
    "RELOAD_LOW_AMMO",
    "RELOAD_NONE",
    "RELOAD_ROUND_FINISH",
    "RELOAD_ROUND_INSERT",
    "RELOAD_SECOND_CLIP",
    "RELOAD_TACTICAL",
    "BallisticsTables",
    "CombatAction",
    "CombatStepOut",
    "agent_eye_heights",
    "default_ballistics_tables",
    "resolve_theater_melee_stats",
    "stance_body_heights",
    "stance_chest_heights",
    "step_ballistics",
]
