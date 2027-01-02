"""Unified typed PyTree state and power-of-two bucketing for the GPU simulator core.

All dynamic simulator arrays carry a leading batch axis ``B`` (parallel rounds) and
fixed power-of-two bucketed capacities so compiled XLA programs are shared across maps
without per-map recompilation or host round-trips. Static read-only map tables live in
``SimStaticTables`` and are never placed inside ``SimState`` or donated.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import FULL_HEALTH, TICK
from mapgen.sim.core.bvh import SightBVH
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH

# Minimum bucket capacities to limit XLA executable proliferation across maps.
MIN_AREA_CAP: Final = 64
MIN_EDGE_CAP: Final = 256
MIN_DOOR_CAP: Final = 16
MIN_BREAKABLE_CAP: Final = 16
MIN_AGENT_CAP: Final = 2
MIN_ORDNANCE_CAP: Final = 8
MIN_SMOKE_CAP: Final = 4
MIN_FIRE_CAP: Final = 4
MIN_RAY_CAP: Final = 16
MIN_PICKUP_CAP: Final = 4

# Default fixed pool sizes for dynamic world entities and rays.
DEFAULT_AGENTS: Final = 16
DEFAULT_ORDNANCE: Final = 16
DEFAULT_SMOKE: Final = 8
DEFAULT_FIRE: Final = 8
DEFAULT_RAYS: Final = 32
DEFAULT_PICKUPS: Final = 4

# Maximum distinct vertical floor layers stored per (x, y) grid cell.
MAX_FLOOR_LAYERS: Final[int] = 4
# Fixed capacity for per-agent spare magazines (covers tactical carrier loadouts).
MAX_SPARE_MAGS: Final = 12

# Ground pickup item kind codes shared by PickupState.item_kind.
PICKUP_NONE: Final = 0
PICKUP_FIREARM: Final = 1
PICKUP_GRENADE: Final = 2

# Underbarrel launcher attachment kind codes shared by WeaponSubState and PickupState.
UNDERBARREL_NONE: Final = 0
UNDERBARREL_M203_HE: Final = 1
UNDERBARREL_M203_SMOKE: Final = 2
UNDERBARREL_M203_INCID: Final = 3
UNDERBARREL_GP25_HE: Final = 4
UNDERBARREL_GP25_SMOKE: Final = 5
UNDERBARREL_RIFLE_GRENADE: Final = 6
NUM_UNDERBARREL_KINDS: Final = 7

# Breakable kind codes shared by SimStaticTables.breakable_kind.
BREAKABLE_WINDOW: Final = 0
BREAKABLE_CRATE: Final = 1

# Default reach distance (world units) for opening a closed door.
DOOR_INTERACT_RANGE: Final = 96.0
# Default bullet damage multiplier when a shot crosses a closed door.
CLOSED_DOOR_DAMAGE_SCALE: Final = 0.5
# Default bullet damage multiplier when a shot crosses an intact opaque crate.
INTACT_CRATE_DAMAGE_SCALE: Final = 0.5
# Default starting hit points for intact breakable windows and crates.
DEFAULT_BREAKABLE_WINDOW_HP: Final = 20.0
DEFAULT_BREAKABLE_CRATE_HP: Final = 100.0

# Default reach distance (world units) for picking up a ground item.
PICKUP_RANGE: Final = 64.0
# Default radius (world units) of a team's active spawn area when spawn_zones omits a 4th radius column.
DEFAULT_SPAWN_ZONE_RADIUS: Final = 160.0
# Minimum horizontal separation (world units) between per-agent spawn slots (2 * body_radius + 8).
SPAWN_SLOT_MIN_SPACING: Final[float] = 2.0 * float(HULL_HALF_WIDTH) + 8.0
# Vertical search band (world units) when snapping spawn positions to walkable floor_z storeys.
SPAWN_FLOOR_MAX_ABOVE_Z: Final[float] = 16.0
SPAWN_FLOOR_MAX_BELOW_Z: Final[float] = 64.0
# Default width of per-agent ordnance stock vector matching ordnance kind codes.
DEFAULT_ORD_STOCK_KINDS: Final = 9
# Default starting frag grenade stock per agent matching standard kit loadout.
DEFAULT_FRAG_STOCK: Final = 1

# Stance codes shared by AgentState.stance and MotorSubState.stance_from.
STANCE_STAND: Final = 0
STANCE_CROUCH: Final = 1
STANCE_PRONE: Final = 2

# Loadout weapon slot codes shared by WeaponSubState.slot and CombatAction.switch_slot.
WEAPON_SLOT_PRIMARY: Final = 0
WEAPON_SLOT_SECONDARY: Final = 1
WEAPON_SLOT_KNIFE: Final = 2

# Team codes matching engine team indices.
TEAM_NONE: Final = 0
TEAM_SECURITY: Final = 2
TEAM_INSURGENT: Final = 3

# Round outcome codes in ObjectiveState.outcome.
OUTCOME_ONGOING: Final = 0
OUTCOME_ATTACK_WIN: Final = 1
OUTCOME_DEFEND_WIN: Final = 2
OUTCOME_TIMEOUT: Final = 3

# Sentinel for unset integer slot/entity/area indices.
NO_INDEX: Final = -1


def _next_power_of_two(value: int) -> int:
    """Return the smallest power of two >= max(1, value)."""
    if value < 0:
        raise ValueError(f"capacity count must be non-negative, got {value}")
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


@dataclass(frozen=True, slots=True)
class BucketCaps:
    """Static power-of-two padded capacities defining simulator array shapes."""

    areas: int = MIN_AREA_CAP
    edges: int = MIN_EDGE_CAP
    doors: int = MIN_DOOR_CAP
    breakables: int = MIN_BREAKABLE_CAP
    agents: int = DEFAULT_AGENTS
    ordnance: int = DEFAULT_ORDNANCE
    smoke: int = DEFAULT_SMOKE
    fire: int = DEFAULT_FIRE
    rays: int = DEFAULT_RAYS
    pickups: int = DEFAULT_PICKUPS

    def __post_init__(self) -> None:
        positive_fields = (
            ("areas", self.areas),
            ("edges", self.edges),
            ("doors", self.doors),
            ("breakables", self.breakables),
            ("agents", self.agents),
            ("ordnance", self.ordnance),
            ("smoke", self.smoke),
            ("fire", self.fire),
        )
        for name, value in positive_fields:
            if value < 1:
                raise ValueError(f"BucketCaps.{name} must be >= 1, got {value}")
        if self.rays < 0:
            raise ValueError(f"BucketCaps.rays must be >= 0, got {self.rays}")
        if self.pickups < 0:
            raise ValueError(f"BucketCaps.pickups must be >= 0, got {self.pickups}")

    def feature_mask_dims(self) -> tuple[tuple[str, int], ...]:
        """Return axis name and padded capacity pairs for observation masking."""
        return (
            ("areas", self.areas),
            ("edges", self.edges),
            ("doors", self.doors),
            ("breakables", self.breakables),
            ("rays", self.rays),
        )


def bucket_caps_for(
    *,
    areas: int,
    edges: int,
    doors: int = 0,
    breakables: int = 0,
    agents: int = DEFAULT_AGENTS,
    ordnance: int = DEFAULT_ORDNANCE,
    smoke: int = DEFAULT_SMOKE,
    fire: int = DEFAULT_FIRE,
    rays: int = DEFAULT_RAYS,
    pickups: int = DEFAULT_PICKUPS,
) -> BucketCaps:
    """Compute power-of-two padded bucket capacities with floor minimums."""
    if rays < 0:
        raise ValueError(f"rays must be >= 0, got {rays}")
    if pickups < 0:
        raise ValueError(f"pickups must be >= 0, got {pickups}")
    ray_cap = 0 if rays == 0 else max(MIN_RAY_CAP, _next_power_of_two(rays))
    pickup_cap = 0 if pickups == 0 else max(MIN_PICKUP_CAP, _next_power_of_two(pickups))
    return BucketCaps(
        areas=max(MIN_AREA_CAP, _next_power_of_two(areas)),
        edges=max(MIN_EDGE_CAP, _next_power_of_two(edges)),
        doors=max(MIN_DOOR_CAP, _next_power_of_two(doors)),
        breakables=max(MIN_BREAKABLE_CAP, _next_power_of_two(breakables)),
        agents=max(MIN_AGENT_CAP, _next_power_of_two(agents)),
        ordnance=max(MIN_ORDNANCE_CAP, _next_power_of_two(ordnance)),
        smoke=max(MIN_SMOKE_CAP, _next_power_of_two(smoke)),
        fire=max(MIN_FIRE_CAP, _next_power_of_two(fire)),
        rays=ray_cap,
        pickups=pickup_cap,
    )


@overload
def pad_to_cap(
    arr: np.ndarray[Any, Any],
    cap: int,
    *,
    axis: int = 0,
    fill_value: float | int | bool = 0,
) -> np.ndarray[Any, Any]: ...


@overload
def pad_to_cap(
    arr: jax.Array,
    cap: int,
    *,
    axis: int = 0,
    fill_value: float | int | bool = 0,
) -> jax.Array: ...


def pad_to_cap(
    arr: np.ndarray[Any, Any] | jax.Array,
    cap: int,
    *,
    axis: int = 0,
    fill_value: float | int | bool = 0,
) -> np.ndarray[Any, Any] | jax.Array:
    """Pad ``arr`` along ``axis`` up to length ``cap`` with ``fill_value``.

    Works on NumPy arrays (host-side map bucketing) and JAX arrays (device-side ops).
    Returns ``arr`` unchanged when ``arr.shape[axis] == cap``.
    """
    if cap < 0:
        raise ValueError(f"cap must be >= 0, got {cap}")
    if arr.ndim == 0:
        raise ValueError("pad_to_cap requires an array with at least one dimension")
    norm_axis = axis if axis >= 0 else arr.ndim + axis
    if norm_axis < 0 or norm_axis >= arr.ndim:
        raise ValueError(f"axis {axis} out of bounds for array with {arr.ndim} dimensions")
    length = int(arr.shape[norm_axis])
    if length > cap:
        raise ValueError(f"array length {length} along axis {axis} exceeds cap {cap}")
    if length == cap:
        return arr
    pad_width = [(0, 0)] * arr.ndim
    pad_width[norm_axis] = (0, cap - length)
    if isinstance(arr, np.ndarray):
        return np.pad(arr, pad_width, mode="constant", constant_values=fill_value)
    return jnp.pad(arr, pad_width, mode="constant", constant_values=fill_value)


@overload
def valid_mask(
    count: int | np.integer[Any] | np.ndarray[Any, Any],
    cap: int,
) -> np.ndarray[Any, np.dtype[np.bool_]]: ...


@overload
def valid_mask(count: jax.Array, cap: int) -> jax.Array: ...


def valid_mask(
    count: int | np.integer[Any] | np.ndarray[Any, Any] | jax.Array,
    cap: int,
) -> np.ndarray[Any, np.dtype[np.bool_]] | jax.Array:
    """Build a boolean mask marking indices ``[0, count)`` valid within length ``cap``.

    Supports Python ints, NumPy scalars/arrays, and scalar or batched JAX arrays.
    """
    if cap < 0:
        raise ValueError(f"cap must be >= 0, got {cap}")
    if isinstance(count, jax.Array):
        idx = jnp.arange(cap, dtype=jnp.int32)
        return idx < count.astype(jnp.int32)[..., None] if count.ndim > 0 else idx < count.astype(jnp.int32)
    if isinstance(count, np.ndarray):
        idx_np = np.arange(cap, dtype=np.int32)
        return idx_np < count.astype(np.int32)[..., None] if count.ndim > 0 else idx_np < count.astype(np.int32)
    return np.arange(cap, dtype=np.int32) < int(count)


class MotorSubState(NamedTuple):
    """Per-agent kinematic, posture, jump, aim-lag, and weapon-lowering state.

    All leaves carry leading axes ``[B, A]``.
    """

    lean: jax.Array  # float32[B, A]  -1 full left to +1 full right
    lean_offsets: jax.Array  # float32[B, A, 3]  shot (y, z) and head (y) offsets in units
    eye_height: jax.Array  # float32[B, A]  current eye height above feet
    crouch_frac: jax.Array  # float32[B, A]  0 standing to 1 crouched
    stance_from: jax.Array  # int8[B, A]  previous stance during transition
    stance_timer: jax.Array  # float32[B, A]  seconds left in stance transition
    prone_cooldown: jax.Array  # float32[B, A]  seconds before leaving prone or rising
    prone_yaw: jax.Array  # float32[B, A]  body yaw anchor while prone (deg)
    crawl_time: jax.Array  # float32[B, A]  continuous crawl duration (s)
    sprint_time: jax.Array  # float32[B, A]  seconds since sprint was ordered
    slide_ticks: jax.Array  # int16[B, A]  ticks remaining in active slide
    stamina_max: jax.Array  # float32[B, A]  weight-dependent full stamina bar
    jump_cooldown: jax.Array  # float32[B, A]  seconds until next jump is allowed
    jump_held: jax.Array  # bool[B, A]  jump input held on previous tick
    airborne_jump: jax.Array  # bool[B, A]  in air as a result of a jump
    fall_start_z: jax.Array  # float32[B, A]  z where current fall began, NaN on ground
    viewpunch: jax.Array  # float32[B, A, 2]  yaw/pitch punch degrees off view
    reaction_timer: jax.Array  # float32[B, A]  seconds left in reaction delay
    turn_rate_scale: jax.Array  # float32[B, A]  per-agent turn rate multiplier
    aim_error: jax.Array  # float32[B, A, 2]  drawn yaw/pitch aim error (deg)
    heading: jax.Array  # float32[B, A, 2]  last movement direction unit vector
    weapon_ready_timer: jax.Array  # float32[B, A]  seconds until weapon raises
    wall_blocked: jax.Array  # bool[B, A]  weapon blocked by near wall at last sweep
    wall_check_timer: jax.Array  # float32[B, A]  seconds until next wall-block sweep


class WeaponSubState(NamedTuple):
    """Per-agent active weapon, ammo, reload, recoil, and optic/bipod state.

    All leaves carry leading axes ``[B, A]``.
    """

    slot: jax.Array  # int8[B, A]  active loadout slot index
    weapon_id: jax.Array  # int32[B, A]  index into weapon table (-1 for none)
    pending_weapon_id: jax.Array  # int32[B, A]  queued replacement on respawn (-1 for none)
    ammo_in_clip: jax.Array  # int16[B, A]  rounds in active gun including chambered
    ammo_reserve: jax.Array  # int16[B, A]  total spare rounds for active gun
    spare_mags: jax.Array  # int16[B, A, MAX_SPARE_MAGS]  rounds held in each spare magazine
    ammo_estimate: jax.Array  # float32[B, A]  agent's noisy belief of clip count
    fire_cooldown: jax.Array  # float32[B, A]  seconds until gun can fire again
    reload_timer: jax.Array  # float32[B, A]  seconds left in active reload phase
    reload_elapsed: jax.Array  # float32[B, A]  seconds elapsed in active reload phase
    reload_kind: jax.Array  # int8[B, A]  reload state code (0 = none)
    other_slot_weapon_id: jax.Array  # int32[B, A]  inactive loadout slot weapon_id (-1 for none)
    other_slot_clip: jax.Array  # int16[B, A]  rounds in inactive slot clip
    other_slot_reserve: jax.Array  # int16[B, A]  spare rounds for inactive slot
    other_slot_spare_mags: jax.Array  # int16[B, A, MAX_SPARE_MAGS]  rounds held in each inactive slot spare magazine
    draw_timer: jax.Array  # float32[B, A]  seconds until draw/redraw completes
    recoil_pitch: jax.Array  # float32[B, A]  accumulated recoil pitch (deg)
    recoil_yaw: jax.Array  # float32[B, A]  accumulated recoil yaw (deg)
    spread: jax.Array  # float32[B, A]  current dynamic spread (tan half-angle)
    sights_up: jax.Array  # float32[B, A]  0 at hip to 1 fully aimed
    bipod_deployed: jax.Array  # bool[B, A]  bipod currently resting on surface
    bipod_yaw: jax.Array  # float32[B, A]  anchor yaw while bipod is deployed (deg)
    bipod_timer: jax.Array  # float32[B, A]  seconds until ready after bipod move
    fire_mode: jax.Array  # int8[B, A]  0=auto, 1=semi, 2=burst
    mode_changing: jax.Array  # bool[B, A]  fire-mode switch still blocking fire
    suppressed_weapon: jax.Array  # bool[B, A]  suppressor attached to active gun
    burst_queue: jax.Array  # int8[B, A]  rounds remaining in current burst
    burst_count: jax.Array  # int16[B, A]  rounds fired so far in current burst
    trigger_held: jax.Array  # bool[B, A]  trigger held at end of previous tick
    load_stop: jax.Array  # bool[B, A]  fire press requested stopping round load
    racked: jax.Array  # bool[B, A]  gun racked since spawn or resupply
    other_slot_racked: jax.Array  # bool[B, A]  inactive loadout slot drawn/racked since spawn or pickup
    uncocked: jax.Array  # bool[B, A]  bolt or pump needs cycling after draw
    other_slot_uncocked: jax.Array  # bool[B, A]  inactive loadout slot bolt or pump needs cycling after draw
    swing_timer: jax.Array  # float32[B, A]  seconds until active melee swing lands
    melee_cooldown: jax.Array  # float32[B, A]  seconds until next melee swing (separate from gun fire_cooldown)
    underbarrel_kind: jax.Array  # int8[B, A]  underbarrel launcher attached to primary rifle (0 = none)
    underbarrel_ammo: jax.Array  # int16[B, A]  rounds loaded/attached in primary rifle's underbarrel launcher


class AgentState(NamedTuple):
    """Per-agent dynamic state across all parallel lanes."""

    pos: jax.Array  # float32[B, A, 3]  feet position in world units
    vel: jax.Array  # float32[B, A, 3]  velocity in world units per second
    yaw: jax.Array  # float32[B, A]  view yaw (deg)
    pitch: jax.Array  # float32[B, A]  view pitch (deg)
    stance: jax.Array  # int8[B, A]  0=stand, 1=crouch, 2=prone
    health: jax.Array  # float32[B, A]  [0, 100]
    alive: jax.Array  # bool[B, A]
    stamina: jax.Array  # float32[B, A]
    on_ground: jax.Array  # bool[B, A]
    on_ladder: jax.Array  # bool[B, A]
    area_idx: jax.Array  # int32[B, A]  current nav area (-1 if unset)
    team: jax.Array  # int8[B, A]  0=none, 2=security, 3=insurgent
    active_mask: jax.Array  # bool[B, A]  False for padded/unused agent slots
    motor: MotorSubState
    weapon: WeaponSubState
    frag_stock: jax.Array  # int16[B, A]  remaining frag grenades carried
    throw_busy_timer: jax.Array  # float32[B, A]  seconds remaining while hands are busy throwing
    life_age: jax.Array  # float32[B, A]  seconds lived in current life
    resupply_cooldown: jax.Array  # float32[B, A]  seconds until next resupply is allowed
    resupply_count: jax.Array  # int16[B, A]  resupplies used in current life
    left_resupply_zone: jax.Array  # bool[B, A]  True once agent has left own resupply zone this life
    waypoint_area_idx: jax.Array  # int32[B, A]  held nav waypoint area (-1 if unset)
    waypoint_anchor_pos: jax.Array  # float32[B, A, 3]  progress anchor position for stuck-waypoint recovery
    waypoint_stuck_ticks: jax.Array  # int32[B, A]  consecutive ticks without waypoint XY progress
    ordnance_stock: jax.Array  # int16[B, A, 9]  per-kind carried ordnance stock (ORD_NONE..ORD_GL_40MM_SMOKE)
    cooking_kind: jax.Array  # int8[B, A]  currently held/cooked grenade kind (0 = ORD_NONE)
    cooking_hold_ticks: jax.Array  # int16[B, A]  ticks since throw button down (<=0 during 1.2s equip phase)
    cooking_underhand: jax.Array  # bool[B, A]  locked on first tick of hold (True=underhand lob, False=overhand)
    incendiary_impact_detonate: jax.Array  # bool[B, A]  True if carried incendiary bursts on impact (Molotov vs AN-M14)


class PerceptionState(NamedTuple):
    """Per-agent visibility, sight memory, local ray ring, and sensory impairments."""

    sight_matrix: jax.Array  # bool[B, A, A]  current tick eye-line with obscurants
    held_look_ok: jax.Array  # bool[B, A, A]  persisted obscurant draw
    held_look_ttl: jax.Array  # int16[B, A, A]  ticks until obscurant redraw
    last_seen_pos: jax.Array  # float32[B, A, A, 3]  last spotted enemy position
    last_seen_tick: jax.Array  # int32[B, A, A]  tick of last sighting (-1 if never)
    ray_ring: jax.Array  # float32[B, A, R_rays, 3]  (dist, floor, low) local rays
    blind_ticks: jax.Array  # int16[B, A]  remaining flash blindness ticks
    deaf_ticks: jax.Array  # int16[B, A]  remaining concussion deafness ticks
    suppression: jax.Array  # float32[B, A]  accumulated incoming suppression
    suppression_hold_timer: jax.Array  # float32[B, A]  seconds left before suppression decays
    deaf_hearing_scale: jax.Array  # float32[B, A]  hearing range multiplier while deafened


class WorldDynamicState(NamedTuple):
    """Fixed-capacity pools for projectiles, smoke, fire, doors, and breakables."""

    ordnance_active: jax.Array  # bool[B, K_ord]
    ordnance_pos: jax.Array  # float32[B, K_ord, 3]
    ordnance_vel: jax.Array  # float32[B, K_ord, 3]
    ordnance_kind: jax.Array  # int8[B, K_ord]
    ordnance_fuse: jax.Array  # int16[B, K_ord]
    ordnance_owner: jax.Array  # int16[B, K_ord]
    ordnance_impact_detonate: jax.Array  # bool[B, K_ord]  True if projectile bursts on impact (e.g. Molotov)
    smoke_active: jax.Array  # bool[B, K_smk]
    smoke_pos: jax.Array  # float32[B, K_smk, 3]
    smoke_ttl: jax.Array  # int16[B, K_smk]
    fire_active: jax.Array  # bool[B, K_fir]
    fire_pos: jax.Array  # float32[B, K_fir, 3]
    fire_ttl: jax.Array  # int16[B, K_fir]
    door_open: jax.Array  # bool[B, D_cap]
    breakable_hp: jax.Array  # float32[B, BR_cap]


class ObjectiveState(NamedTuple):
    """Round objective progression, counterattack clock, waves, and outcome."""

    stage: jax.Array  # int16[B]
    capture_progress: jax.Array  # float32[B]
    cache_health: jax.Array  # float32[B]
    counterattack: jax.Array  # bool[B]
    counter_ticks: jax.Array  # int32[B]
    waves_left: jax.Array  # int16[B, 2]
    outcome: jax.Array  # int8[B]  0=ongoing, 1=attack_win, 2=defend_win, 3=timeout


class PickupState(NamedTuple):
    """Fixed-capacity ground pickup items, per-agent ordnance stock, and pickup orders.

    All leaves carry leading batch axis ``B`` and use strictly 32-bit or narrower dtypes.
    """

    item_pos: jax.Array  # float32[B, K_pick, 3]  ground item position in world units
    item_kind: jax.Array  # int8[B, K_pick]  0=none, 1=firearm, 2=grenade
    item_ordnance_kind: jax.Array  # int8[B, K_pick]  ORD_* code for grenade items (0 otherwise)
    item_active: jax.Array  # bool[B, K_pick]  True while item lies on the ground
    grenade_stock: jax.Array  # int16[B, A, K_ord_kinds]  carried stock per ordnance kind
    order_active: jax.Array  # bool[B]  True when lane has a pickup order
    order_item_idx: jax.Array  # int32[B]  target slot in item_* (-1 if unset)
    order_pos: jax.Array  # float32[B, 3]  ordered pickup target position
    order_item_kind: jax.Array  # int8[B]  ordered item kind code
    order_ordnance_kind: jax.Array  # int8[B]  ordered ordnance kind code
    order_completed: jax.Array  # bool[B]  True once the ordered pickup succeeded
    order_announced: jax.Array  # bool[B]  True once pickup_ordered was emitted
    item_weapon_id: jax.Array  # int32[B, K_pick]  weapon table index for firearm items (-1 if unset)
    item_underbarrel_kind: jax.Array  # int8[B, K_pick]  attached underbarrel kind for firearm items (0 = none)
    item_underbarrel_ammo: jax.Array  # int16[B, K_pick]  rounds in attached underbarrel for firearm items
    item_impact_detonate: jax.Array  # bool[B, K_pick]  True for impact-detonating ground grenades (e.g. Molotov)


class GearToggleState(NamedTuple):
    """Per-agent weapon light, laser, and night-vision equipped and active state.

    All leaves carry leading axes ``[B, A]`` with dtype ``bool``.
    """

    light_on: jax.Array  # bool[B, A]  weapon flashlight active
    laser_on: jax.Array  # bool[B, A]  weapon laser active
    nvg_on: jax.Array  # bool[B, A]  night-vision goggles active
    has_light: jax.Array  # bool[B, A]  agent has a weapon flashlight equipped
    has_laser: jax.Array  # bool[B, A]  agent has a weapon laser equipped
    has_nvg: jax.Array  # bool[B, A]  agent has night-vision goggles equipped


class SimState(NamedTuple):
    """Complete mutable GPU simulator state across ``B`` parallel lanes."""

    tick: jax.Array  # int32[B]
    episode_return: jax.Array  # float32[B, A]
    rng_key: jax.Array  # PRNG key array with leading axis B
    agents: AgentState
    perception: PerceptionState
    world: WorldDynamicState
    objectives: ObjectiveState
    controlled_mask: jax.Array | None = None  # optional bool[B, A] per-episode control mask
    pickups: PickupState | None = None  # optional ground pickup items and orders
    gear: GearToggleState | None = None  # optional per-agent light, laser, and NVG toggles
    ext_state: Any = None  # optional ExtensionState PyTree when server-plugin extensions are enabled
    scripted_viewer_mask: jax.Array | None = None  # optional bool[B, A] True for scripted bots (foliage & push)


class SimStaticTables(NamedTuple):
    """Read-only bucketed map geometry, spatial fields, and lookup tables.

    Passed separately from ``SimState`` as static environment parameters and never
    donated across JIT boundaries.
    """

    # Bucketed nav arrays.
    area_centers: jax.Array  # float32[..., N_areas, 3]
    area_rects: jax.Array  # float32[..., N_areas, 4]
    area_heights: jax.Array  # float32[..., N_areas, 2]
    edge_src: jax.Array  # int32[..., N_edges]
    edge_dst: jax.Array  # int32[..., N_edges]
    edge_flags: jax.Array  # int16[..., N_edges]
    walk_next: jax.Array  # int32[..., N_areas, N_areas] or int32[..., N_areas, K_targets]
    walk_dist: jax.Array  # float32[..., N_areas, N_areas] or float32[..., N_areas, K_targets]
    # Valid counts inside padded buckets.
    num_areas: jax.Array  # int32[...]
    num_edges: jax.Array  # int32[...]
    num_doors: jax.Array  # int32[...]
    num_breakables: jax.Array  # int32[...]
    # Optional spatial hull and sight grids.
    # hull_grid supports float32 [W, H], multi-floor [L, W, H], batched [B, L, W, H], or bool/int masks.
    hull_grid: jax.Array | None = None
    # Per-layer free vertical clearance matching hull_grid ([L, W, H] or [B, L, W, H]), NaN where unused.
    hull_free: jax.Array | None = None
    hull_sdf_stand: jax.Array | None = None
    hull_sdf_crouch: jax.Array | None = None
    sight_grid: jax.Array | None = None
    # Pairwise area visibility: dense bool[..., N, N], bit-packed MSB-first uint8[..., N, ceil(N/8)],
    # or coarse 4D/5D bool[..., N, N, G, G].
    sight_table: jax.Array | None = None
    # Optional weapon, explosive, and kit tables (may be nested NamedTuple PyTrees).
    weapon_tables: Any = None
    explosive_tables: Any = None
    kit_table: Any = None
    # Optional objective, spawn, and resupply zones.
    objective_zones: jax.Array | None = None
    spawn_zones: jax.Array | None = None
    resupply_zones: jax.Array | None = None
    # Optional dynamic door and breakable geometry tables.
    # Each bounds row stores axis-aligned ``[x_min, y_min, z_min, x_max, y_max, z_max]``.
    door_bounds: jax.Array | None = None  # float32[D, 6] or [B, D, 6]
    door_valid: jax.Array | None = None  # bool[D] or [B, D]
    door_player_openable: jax.Array | None = None  # bool[D] or [B, D]
    breakable_bounds: jax.Array | None = None  # float32[K, 6] or [B, K, 6]
    breakable_kind: jax.Array | None = None  # int8[K] or [B, K]  0=window, 1=crate
    breakable_valid: jax.Array | None = None  # bool[K] or [B, K]
    # Optional static 3D collision-mesh BVH for exact eye-to-eye line-of-sight checks.
    sight_bvh: SightBVH | None = None
    # Optional per-agent non-overlapping floor-snapped spawn slots: float32[S, 2, K, 3] or [B, S, 2, K, 3].
    spawn_points: jax.Array | None = None
    # Optional precomputed reachable nav area index per stage objective: int32[S] or [B, S].
    objective_area_idx: jax.Array | None = None
    # Optional per-stage nav-area capture-zone membership mask: bool[S, N_areas] or [B, S, N_areas].
    objective_area_mask: jax.Array | None = None
    # Optional per-area eye light level from BSP lighting: float32[N_areas] or [B, N_areas] (300.0 = full light).
    area_light: jax.Array | None = None
    # Optional precomputed bit-packed multi-floor ray grid: int32[W, H, L_pad] (power-of-2 L_pad),
    # packing (floor_i16, free_i16) at 0.25u fixed-point into one coalesced cache-line load per cell.
    hull_ray_packed: jax.Array | None = None
    # Optional uniform 2D spatial grid of K nearest nav area indices per cell: int32[G, G, K] or
    # [B, G, G, K], paired with area_grid_meta float32[3] or [B, 3] = (min_x, min_y, inv_cell_size).
    area_grid: jax.Array | None = None
    area_grid_meta: jax.Array | None = None
    # Optional traced float32 scalar overriding DenseRewardShaping.nav_progress_scale so
    # multi-pass schedules (e.g. 0.0010 -> 0.0005 -> 0.0) reuse one XLA executable.
    nav_progress_scale: jax.Array | None = None
    # Optional static plant foliage spheres for sight occlusion: float32[F, 4] or [B, F, 4]
    # storing (x, y, z, radius) in map-local coordinates; rows with radius <= 0 are inert padding.
    foliage_spheres: jax.Array | None = None
    # Optional compact-walk-table target column mapping for sparse large maps (N_areas > max_all_pairs_areas).
    # When None, walk_next and walk_dist are dense [..., N_areas, N_areas].
    # When present, walk_next and walk_dist are compact [..., N_areas, K_targets]:
    # - walk_target_col: int32[N_areas] or [B, N_areas] mapping dst area -> col in [0, K_targets) or -1.
    # - walk_target_areas: int32[K_targets] or [B, K_targets] mapping col -> dst area or -1 for padding.
    walk_target_col: jax.Array | None = None
    walk_target_areas: jax.Array | None = None


@dataclass(frozen=True, slots=True)
class SimConfig:
    """Compile-time static configuration for the unified simulator core."""

    dt: float = TICK
    max_move_substeps: int = 2
    max_bounce_substeps: int = 4
    caps: BucketCaps = BucketCaps()
    enable_lean: bool = True
    enable_slide: bool = True
    enable_prone: bool = True
    enable_jump: bool = True
    enable_stamina: bool = True
    enable_bipod: bool = True
    enable_sights: bool = True
    enable_weapon_lowering: bool = True
    enable_doors: bool = True
    enable_pickups: bool = True
    enable_objectives: bool = True
    enable_explosives: bool = True
    enable_rays: bool = True
    enable_sound_perception: bool = True
    enable_gear_toggles: bool = False
    is_night_map: bool = False
    enable_low_light: bool = True
    enable_glare: bool = False
    aim_obs_noise_scale: float = 0.0
    enemy_weapon_unknown_prob: float = 0.0
    ray_refresh_stride: int = 1
    npc_ray_refresh_stride: int = 1

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError(f"SimConfig.dt must be > 0, got {self.dt}")
        if self.max_move_substeps < 1:
            raise ValueError(f"SimConfig.max_move_substeps must be >= 1, got {self.max_move_substeps}")
        if self.max_bounce_substeps < 1:
            raise ValueError(f"SimConfig.max_bounce_substeps must be >= 1, got {self.max_bounce_substeps}")
        if not math.isfinite(self.aim_obs_noise_scale) or self.aim_obs_noise_scale < 0.0:
            raise ValueError(f"SimConfig.aim_obs_noise_scale must be finite and >= 0, got {self.aim_obs_noise_scale}")
        if not math.isfinite(self.enemy_weapon_unknown_prob) or not (0.0 <= self.enemy_weapon_unknown_prob <= 1.0):
            raise ValueError(
                f"SimConfig.enemy_weapon_unknown_prob must be in [0.0, 1.0], got {self.enemy_weapon_unknown_prob}"
            )
        if self.ray_refresh_stride < 1 or (self.ray_refresh_stride & (self.ray_refresh_stride - 1)) != 0:
            raise ValueError(
                f"SimConfig.ray_refresh_stride must be a positive power of 2, got {self.ray_refresh_stride}"
            )
        if self.npc_ray_refresh_stride < 1 or (self.npc_ray_refresh_stride & (self.npc_ray_refresh_stride - 1)) != 0:
            raise ValueError(
                f"SimConfig.npc_ray_refresh_stride must be a positive power of 2, got {self.npc_ray_refresh_stride}"
            )


def init_empty_state(key: jax.Array, batch_size: int, caps: BucketCaps) -> SimState:
    """Allocate a default-initialized ``SimState`` with leading axis ``batch_size``.

    Every numeric leaf uses strictly ``float32``, ``int32``, ``int16``, ``int8``, or
    ``bool`` so runtime simulation avoids 64-bit arithmetic even if x64 mode is enabled.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    b = batch_size
    a = caps.agents
    r = caps.rays
    k_ord = caps.ordnance
    k_smk = caps.smoke
    k_fir = caps.fire
    d_cap = caps.doors
    br_cap = caps.breakables

    rng_keys = jax.random.split(key, b)

    motor = MotorSubState(
        lean=jnp.zeros((b, a), dtype=jnp.float32),
        lean_offsets=jnp.zeros((b, a, 3), dtype=jnp.float32),
        eye_height=jnp.zeros((b, a), dtype=jnp.float32),
        crouch_frac=jnp.zeros((b, a), dtype=jnp.float32),
        stance_from=jnp.full((b, a), STANCE_STAND, dtype=jnp.int8),
        stance_timer=jnp.zeros((b, a), dtype=jnp.float32),
        prone_cooldown=jnp.zeros((b, a), dtype=jnp.float32),
        prone_yaw=jnp.zeros((b, a), dtype=jnp.float32),
        crawl_time=jnp.zeros((b, a), dtype=jnp.float32),
        sprint_time=jnp.zeros((b, a), dtype=jnp.float32),
        slide_ticks=jnp.zeros((b, a), dtype=jnp.int16),
        stamina_max=jnp.zeros((b, a), dtype=jnp.float32),
        jump_cooldown=jnp.zeros((b, a), dtype=jnp.float32),
        jump_held=jnp.zeros((b, a), dtype=jnp.bool_),
        airborne_jump=jnp.zeros((b, a), dtype=jnp.bool_),
        fall_start_z=jnp.full((b, a), jnp.nan, dtype=jnp.float32),
        viewpunch=jnp.zeros((b, a, 2), dtype=jnp.float32),
        reaction_timer=jnp.zeros((b, a), dtype=jnp.float32),
        turn_rate_scale=jnp.ones((b, a), dtype=jnp.float32),
        aim_error=jnp.zeros((b, a, 2), dtype=jnp.float32),
        heading=jnp.zeros((b, a, 2), dtype=jnp.float32),
        weapon_ready_timer=jnp.zeros((b, a), dtype=jnp.float32),
        wall_blocked=jnp.zeros((b, a), dtype=jnp.bool_),
        wall_check_timer=jnp.zeros((b, a), dtype=jnp.float32),
    )

    weapon = WeaponSubState(
        slot=jnp.zeros((b, a), dtype=jnp.int8),
        weapon_id=jnp.full((b, a), NO_INDEX, dtype=jnp.int32),
        pending_weapon_id=jnp.full((b, a), NO_INDEX, dtype=jnp.int32),
        ammo_in_clip=jnp.zeros((b, a), dtype=jnp.int16),
        ammo_reserve=jnp.zeros((b, a), dtype=jnp.int16),
        spare_mags=jnp.zeros((b, a, MAX_SPARE_MAGS), dtype=jnp.int16),
        ammo_estimate=jnp.zeros((b, a), dtype=jnp.float32),
        fire_cooldown=jnp.zeros((b, a), dtype=jnp.float32),
        reload_timer=jnp.zeros((b, a), dtype=jnp.float32),
        reload_elapsed=jnp.zeros((b, a), dtype=jnp.float32),
        reload_kind=jnp.zeros((b, a), dtype=jnp.int8),
        other_slot_weapon_id=jnp.full((b, a), NO_INDEX, dtype=jnp.int32),
        other_slot_clip=jnp.zeros((b, a), dtype=jnp.int16),
        other_slot_reserve=jnp.zeros((b, a), dtype=jnp.int16),
        other_slot_spare_mags=jnp.zeros((b, a, MAX_SPARE_MAGS), dtype=jnp.int16),
        draw_timer=jnp.zeros((b, a), dtype=jnp.float32),
        recoil_pitch=jnp.zeros((b, a), dtype=jnp.float32),
        recoil_yaw=jnp.zeros((b, a), dtype=jnp.float32),
        spread=jnp.zeros((b, a), dtype=jnp.float32),
        sights_up=jnp.zeros((b, a), dtype=jnp.float32),
        bipod_deployed=jnp.zeros((b, a), dtype=jnp.bool_),
        bipod_yaw=jnp.zeros((b, a), dtype=jnp.float32),
        bipod_timer=jnp.zeros((b, a), dtype=jnp.float32),
        fire_mode=jnp.zeros((b, a), dtype=jnp.int8),
        mode_changing=jnp.zeros((b, a), dtype=jnp.bool_),
        suppressed_weapon=jnp.zeros((b, a), dtype=jnp.bool_),
        burst_queue=jnp.zeros((b, a), dtype=jnp.int8),
        burst_count=jnp.zeros((b, a), dtype=jnp.int16),
        trigger_held=jnp.zeros((b, a), dtype=jnp.bool_),
        load_stop=jnp.zeros((b, a), dtype=jnp.bool_),
        racked=jnp.zeros((b, a), dtype=jnp.bool_),
        other_slot_racked=jnp.zeros((b, a), dtype=jnp.bool_),
        uncocked=jnp.zeros((b, a), dtype=jnp.bool_),
        other_slot_uncocked=jnp.zeros((b, a), dtype=jnp.bool_),
        swing_timer=jnp.zeros((b, a), dtype=jnp.float32),
        melee_cooldown=jnp.zeros((b, a), dtype=jnp.float32),
        underbarrel_kind=jnp.full((b, a), UNDERBARREL_NONE, dtype=jnp.int8),
        underbarrel_ammo=jnp.zeros((b, a), dtype=jnp.int16),
    )

    agents = AgentState(
        pos=jnp.zeros((b, a, 3), dtype=jnp.float32),
        vel=jnp.zeros((b, a, 3), dtype=jnp.float32),
        yaw=jnp.zeros((b, a), dtype=jnp.float32),
        pitch=jnp.zeros((b, a), dtype=jnp.float32),
        stance=jnp.full((b, a), STANCE_STAND, dtype=jnp.int8),
        health=jnp.full((b, a), FULL_HEALTH, dtype=jnp.float32),
        alive=jnp.zeros((b, a), dtype=jnp.bool_),
        stamina=jnp.zeros((b, a), dtype=jnp.float32),
        on_ground=jnp.ones((b, a), dtype=jnp.bool_),
        on_ladder=jnp.zeros((b, a), dtype=jnp.bool_),
        area_idx=jnp.full((b, a), NO_INDEX, dtype=jnp.int32),
        team=jnp.full((b, a), TEAM_NONE, dtype=jnp.int8),
        active_mask=jnp.zeros((b, a), dtype=jnp.bool_),
        motor=motor,
        weapon=weapon,
        frag_stock=jnp.full((b, a), DEFAULT_FRAG_STOCK, dtype=jnp.int16),
        throw_busy_timer=jnp.zeros((b, a), dtype=jnp.float32),
        life_age=jnp.zeros((b, a), dtype=jnp.float32),
        resupply_cooldown=jnp.zeros((b, a), dtype=jnp.float32),
        resupply_count=jnp.zeros((b, a), dtype=jnp.int16),
        left_resupply_zone=jnp.zeros((b, a), dtype=jnp.bool_),
        waypoint_area_idx=jnp.full((b, a), NO_INDEX, dtype=jnp.int32),
        waypoint_anchor_pos=jnp.zeros((b, a, 3), dtype=jnp.float32),
        waypoint_stuck_ticks=jnp.zeros((b, a), dtype=jnp.int32),
        ordnance_stock=jnp.zeros((b, a, 9), dtype=jnp.int16).at[:, :, 1].set(jnp.int16(DEFAULT_FRAG_STOCK)),
        cooking_kind=jnp.zeros((b, a), dtype=jnp.int8),
        cooking_hold_ticks=jnp.zeros((b, a), dtype=jnp.int16),
        cooking_underhand=jnp.zeros((b, a), dtype=jnp.bool_),
        incendiary_impact_detonate=jnp.zeros((b, a), dtype=jnp.bool_),
    )

    perception = PerceptionState(
        sight_matrix=jnp.zeros((b, a, a), dtype=jnp.bool_),
        held_look_ok=jnp.zeros((b, a, a), dtype=jnp.bool_),
        held_look_ttl=jnp.zeros((b, a, a), dtype=jnp.int16),
        last_seen_pos=jnp.zeros((b, a, a, 3), dtype=jnp.float32),
        last_seen_tick=jnp.full((b, a, a), NO_INDEX, dtype=jnp.int32),
        ray_ring=jnp.zeros((b, a, r, 3), dtype=jnp.float32),
        blind_ticks=jnp.zeros((b, a), dtype=jnp.int16),
        deaf_ticks=jnp.zeros((b, a), dtype=jnp.int16),
        suppression=jnp.zeros((b, a), dtype=jnp.float32),
        suppression_hold_timer=jnp.zeros((b, a), dtype=jnp.float32),
        deaf_hearing_scale=jnp.zeros((b, a), dtype=jnp.float32),
    )

    world = WorldDynamicState(
        ordnance_active=jnp.zeros((b, k_ord), dtype=jnp.bool_),
        ordnance_pos=jnp.zeros((b, k_ord, 3), dtype=jnp.float32),
        ordnance_vel=jnp.zeros((b, k_ord, 3), dtype=jnp.float32),
        ordnance_kind=jnp.zeros((b, k_ord), dtype=jnp.int8),
        ordnance_fuse=jnp.zeros((b, k_ord), dtype=jnp.int16),
        ordnance_owner=jnp.full((b, k_ord), NO_INDEX, dtype=jnp.int16),
        ordnance_impact_detonate=jnp.zeros((b, k_ord), dtype=jnp.bool_),
        smoke_active=jnp.zeros((b, k_smk), dtype=jnp.bool_),
        smoke_pos=jnp.zeros((b, k_smk, 3), dtype=jnp.float32),
        smoke_ttl=jnp.zeros((b, k_smk), dtype=jnp.int16),
        fire_active=jnp.zeros((b, k_fir), dtype=jnp.bool_),
        fire_pos=jnp.zeros((b, k_fir, 3), dtype=jnp.float32),
        fire_ttl=jnp.zeros((b, k_fir), dtype=jnp.int16),
        door_open=jnp.zeros((b, d_cap), dtype=jnp.bool_),
        breakable_hp=jnp.zeros((b, br_cap), dtype=jnp.float32),
    )

    objectives = ObjectiveState(
        stage=jnp.zeros((b,), dtype=jnp.int16),
        capture_progress=jnp.zeros((b,), dtype=jnp.float32),
        cache_health=jnp.zeros((b,), dtype=jnp.float32),
        counterattack=jnp.zeros((b,), dtype=jnp.bool_),
        counter_ticks=jnp.zeros((b,), dtype=jnp.int32),
        waves_left=jnp.zeros((b, 2), dtype=jnp.int16),
        outcome=jnp.full((b,), OUTCOME_ONGOING, dtype=jnp.int8),
    )

    return SimState(
        tick=jnp.zeros((b,), dtype=jnp.int32),
        episode_return=jnp.zeros((b, a), dtype=jnp.float32),
        rng_key=rng_keys,
        agents=agents,
        perception=perception,
        world=world,
        objectives=objectives,
        scripted_viewer_mask=jnp.zeros((b, a), dtype=jnp.bool_),
    )


def init_pickup_state(
    batch_size: int,
    caps: BucketCaps,
    *,
    num_ord_kinds: int = DEFAULT_ORD_STOCK_KINDS,
) -> PickupState:
    """Allocate an empty ``PickupState`` with leading axis ``batch_size``."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_ord_kinds < 1:
        raise ValueError(f"num_ord_kinds must be >= 1, got {num_ord_kinds}")
    b = batch_size
    k_pick = caps.pickups
    a = caps.agents
    return PickupState(
        item_pos=jnp.zeros((b, k_pick, 3), dtype=jnp.float32),
        item_kind=jnp.full((b, k_pick), PICKUP_NONE, dtype=jnp.int8),
        item_ordnance_kind=jnp.zeros((b, k_pick), dtype=jnp.int8),
        item_active=jnp.zeros((b, k_pick), dtype=jnp.bool_),
        grenade_stock=jnp.zeros((b, a, num_ord_kinds), dtype=jnp.int16),
        order_active=jnp.zeros((b,), dtype=jnp.bool_),
        order_item_idx=jnp.full((b,), NO_INDEX, dtype=jnp.int32),
        order_pos=jnp.zeros((b, 3), dtype=jnp.float32),
        order_item_kind=jnp.full((b,), PICKUP_NONE, dtype=jnp.int8),
        order_ordnance_kind=jnp.zeros((b,), dtype=jnp.int8),
        order_completed=jnp.zeros((b,), dtype=jnp.bool_),
        order_announced=jnp.zeros((b,), dtype=jnp.bool_),
        item_weapon_id=jnp.full((b, k_pick), NO_INDEX, dtype=jnp.int32),
        item_underbarrel_kind=jnp.full((b, k_pick), UNDERBARREL_NONE, dtype=jnp.int8),
        item_underbarrel_ammo=jnp.zeros((b, k_pick), dtype=jnp.int16),
        item_impact_detonate=jnp.zeros((b, k_pick), dtype=jnp.bool_),
    )


def init_gear_state(
    batch_size: int,
    caps: BucketCaps,
    *,
    has_light: jax.Array | bool | None = None,
    has_laser: jax.Array | bool | None = None,
    has_nvg: jax.Array | bool | None = None,
) -> GearToggleState:
    """Allocate a default-off ``GearToggleState`` with leading axis ``batch_size``.

    Ownership flags default to ``True`` for every agent unless explicitly passed
    as a scalar bool or a broadcastable boolean array.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    shape = (batch_size, caps.agents)

    def _resolve_has(val: jax.Array | bool | None) -> jax.Array:
        if val is None:
            return jnp.ones(shape, dtype=jnp.bool_)
        return jnp.broadcast_to(jnp.asarray(val, dtype=jnp.bool_), shape)

    return GearToggleState(
        light_on=jnp.zeros(shape, dtype=jnp.bool_),
        laser_on=jnp.zeros(shape, dtype=jnp.bool_),
        nvg_on=jnp.zeros(shape, dtype=jnp.bool_),
        has_light=_resolve_has(has_light),
        has_laser=_resolve_has(has_laser),
        has_nvg=_resolve_has(has_nvg),
    )


def init_spare_mags(
    reserve: jax.Array,
    clip_size: jax.Array,
    *,
    max_mags: int = MAX_SPARE_MAGS,
) -> jax.Array:
    """Pack ``reserve`` rounds into ``int16[..., max_mags]`` spare magazines of size ``clip_size``.

    Full magazines fill the lowest slot indices first, followed by any partial remainder
    and trailing zeros. Pure JAX, branchless, and strictly 32-bit or narrower.
    """
    if max_mags < 1:
        raise ValueError(f"max_mags must be >= 1, got {max_mags}")
    res_i32 = jnp.maximum(jnp.asarray(reserve, dtype=jnp.int32), jnp.int32(0))
    clip_i32 = jnp.asarray(clip_size, dtype=jnp.int32)
    valid_clip = clip_i32 > jnp.int32(0)
    safe_clip = jnp.maximum(clip_i32, jnp.int32(1))
    slot_idx = jnp.arange(max_mags, dtype=jnp.int32)
    rem = jnp.maximum(res_i32[..., None] - slot_idx * safe_clip[..., None], jnp.int32(0))
    packed = jnp.minimum(rem, safe_clip[..., None])
    return jnp.where(valid_clip[..., None], packed, jnp.int32(0)).astype(jnp.int16)


def in_team_spawn_area(
    agents: AgentState,
    tables: SimStaticTables | None,
    *,
    stage_idx: jax.Array | None = None,
    attacking_team: int | jax.Array = TEAM_SECURITY,
    default_radius: float = DEFAULT_SPAWN_ZONE_RADIUS,
) -> jax.Array:
    """Return ``bool[B, A]`` marking agents currently inside their own team's active spawn area."""
    batch_size, num_agents = agents.alive.shape
    if tables is None or tables.spawn_zones is None:
        return jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
    spawns = tables.spawn_zones
    if spawns.ndim < 3 or int(spawns.shape[-3]) == 0:
        return jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)

    num_stages = int(spawns.shape[-3])
    stage_vec = (
        jnp.zeros((batch_size,), dtype=jnp.int32)
        if stage_idx is None
        else jnp.broadcast_to(jnp.asarray(stage_idx, dtype=jnp.int32), (batch_size,))
    )
    safe_stage = jnp.clip(stage_vec, 0, num_stages - 1)
    if spawns.ndim == 4:
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)
        pair = spawns[b_idx, safe_stage]
    else:
        pair = spawns[safe_stage]

    att_center = pair[:, 0, :3].astype(jnp.float32)
    def_center = pair[:, 1, :3].astype(jnp.float32)
    if int(pair.shape[-1]) >= 4:
        att_radius = pair[:, 0, 3].astype(jnp.float32)
        def_radius = pair[:, 1, 3].astype(jnp.float32)
    else:
        att_radius = jnp.full((batch_size,), default_radius, dtype=jnp.float32)
        def_radius = jnp.full((batch_size,), default_radius, dtype=jnp.float32)

    att_code = jnp.asarray(attacking_team, dtype=jnp.int8)
    is_att = agents.team == att_code
    has_team = agents.team != jnp.int8(TEAM_NONE)
    own_center = jnp.where(is_att[..., None], att_center[:, None, :], def_center[:, None, :])
    own_radius = jnp.where(is_att, att_radius[:, None], def_radius[:, None])
    dist = jnp.linalg.norm(agents.pos.astype(jnp.float32) - own_center, axis=-1)
    return (has_team & (dist <= own_radius)).astype(jnp.bool_)


def spawn_slot_grid_offsets(num_slots: int, spacing: float = SPAWN_SLOT_MIN_SPACING) -> jax.Array:
    """Return ``float32[num_slots, 2]`` deterministic non-overlapping XY offsets around ``(0, 0)``.

    Slot 0 sits at ``(0, 0)``; subsequent slots spiral outward on a square lattice with step
    ``spacing`` so every pair of slots is separated horizontally by at least ``spacing`` units.
    """
    count = max(1, int(num_slots))
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    ring = 1
    while len(pts) < count:
        ring_pts: list[tuple[int, int]] = []
        for ix in range(-ring, ring + 1):
            for iy in range(-ring, ring + 1):
                if max(abs(ix), abs(iy)) == ring:
                    ring_pts.append((ix, iy))
        ring_pts.sort(key=lambda p: (p[0] * p[0] + p[1] * p[1], abs(p[0]), p[0], p[1]))
        for ix, iy in ring_pts:
            pts.append((float(ix) * spacing, float(iy) * spacing))
            if len(pts) >= count:
                break
        ring += 1
    return jnp.asarray(pts[:count], dtype=jnp.float32)


def select_stage_spawn_slots(
    tables: SimStaticTables,
    stage_idx: jax.Array,
    is_attacker: jax.Array,
) -> jax.Array | None:
    """Return per-agent ``float32[B, A, 3]`` spawn slot positions from ``tables.spawn_points``.

    Returns ``None`` when ``tables.spawn_points`` is absent or empty. Each agent on a team
    receives a distinct team-local slot index (wrapping with a non-overlapping lattice shift
    if team size exceeds the stored slot count).
    """
    sp = tables.spawn_points
    if sp is None or sp.ndim not in (4, 5) or int(sp.shape[-4]) == 0 or int(sp.shape[-2]) == 0:
        return None
    batch_size, num_agents = is_attacker.shape
    num_stages = int(sp.shape[-4])
    num_slots = int(sp.shape[-2])
    safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, num_stages - 1)
    if sp.ndim == 5:
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)
        stage_sp = sp[b_idx, safe_stage]
    else:
        stage_sp = sp[safe_stage]

    att_mask = is_attacker.astype(jnp.bool_)
    att_rank = jnp.cumsum(att_mask.astype(jnp.int32), axis=1) - jnp.int32(1)
    def_rank = jnp.cumsum((~att_mask).astype(jnp.int32), axis=1) - jnp.int32(1)
    rank = jnp.maximum(jnp.where(att_mask, att_rank, def_rank), jnp.int32(0))
    slot_idx = rank % jnp.int32(num_slots)
    wrap_idx = rank // jnp.int32(num_slots)

    b_grid = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    team_axis = jnp.where(att_mask, jnp.int32(0), jnp.int32(1))
    picked = stage_sp[b_grid, team_axis, slot_idx, :3].astype(jnp.float32)

    max_wraps = max(1, (num_agents + num_slots - 1) // num_slots)
    if max_wraps > 1:
        wrap_offsets = spawn_slot_grid_offsets(max_wraps)
        safe_wrap = jnp.clip(wrap_idx, 0, max_wraps - 1)
        xy_shift = wrap_offsets[safe_wrap]
        picked = jnp.concatenate([picked[..., :2] + xy_shift, picked[..., 2:3]], axis=-1).astype(jnp.float32)
    return picked


def snap_pos_to_floor_z(
    pos: jax.Array,
    tables: SimStaticTables,
    *,
    cell_size: float = CELL,
) -> jax.Array:
    """Snap ``pos[..., 2]`` onto the closest matching walkable storey in ``tables.hull_grid``.

    Supports 2D ``[W, H]``, 3D ``[L, W, H]``, and batched 4D ``[B, L, W, H]`` float height
    grids. Never snaps upward onto a roof (``> z + SPAWN_FLOOR_MAX_ABOVE_Z``) or downward
    into a distant storey / void (``< z - SPAWN_FLOOR_MAX_BELOW_Z``). Leaves ``pos``
    unchanged when ``tables.hull_grid`` is absent or non-floating.
    """
    hull_grid = tables.hull_grid
    if hull_grid is None or hull_grid.ndim not in (2, 3, 4) or not bool(jnp.issubdtype(hull_grid.dtype, jnp.floating)):
        return pos.astype(jnp.float32)
    if hull_grid.size == 0 or cell_size <= 0.0:
        return pos.astype(jnp.float32)

    grid_w = int(hull_grid.shape[-2])
    grid_h = int(hull_grid.shape[-1])
    inv_cell = jnp.float32(1.0 / cell_size)
    pos_f = pos.astype(jnp.float32)
    gx_f = jnp.floor(pos_f[..., 0] * inv_cell).astype(jnp.int32)
    gy_f = jnp.floor(pos_f[..., 1] * inv_cell).astype(jnp.int32)
    inside = (gx_f >= 0) & (gx_f < grid_w) & (gy_f >= 0) & (gy_f < grid_h)
    gx = jnp.clip(gx_f, 0, grid_w - 1)
    gy = jnp.clip(gy_f, 0, grid_h - 1)

    raw_z = pos_f[..., 2]
    lo_z = raw_z - jnp.float32(SPAWN_FLOOR_MAX_BELOW_Z)
    hi_z = raw_z + jnp.float32(SPAWN_FLOOR_MAX_ABOVE_Z)

    if hull_grid.ndim == 2:
        fz = hull_grid[gx, gy].astype(jnp.float32)
        ok = inside & jnp.isfinite(fz) & (fz >= lo_z) & (fz <= hi_z)
        snapped_z = jnp.where(ok, fz, raw_z)
    else:
        if hull_grid.ndim == 4:
            layers = jax.vmap(lambda g, xi, yi: jnp.moveaxis(g[:, xi, yi], 0, -1))(hull_grid, gx, gy).astype(
                jnp.float32
            )
        else:
            layers = jnp.moveaxis(hull_grid[:, gx, gy], 0, -1).astype(jnp.float32)
        in_band = inside[..., None] & jnp.isfinite(layers) & (layers >= lo_z[..., None]) & (layers <= hi_z[..., None])
        dist = jnp.where(in_band, jnp.abs(layers - raw_z[..., None]), jnp.float32(jnp.inf))
        best_idx = jnp.argmin(dist, axis=-1)
        best_z = jnp.take_along_axis(layers, best_idx[..., None], axis=-1)[..., 0]
        has_match = jnp.any(in_band, axis=-1)
        snapped_z = jnp.where(has_match, best_z, raw_z)

    return jnp.concatenate([pos_f[..., :2], snapped_z[..., None]], axis=-1).astype(jnp.float32)


def _broadcast_walk_b_idx(b_idx: jax.Array | None, batch_size: int, ndim: int) -> jax.Array:
    """Return a batch index array broadcastable to an ``ndim``-D lookup shape."""
    if b_idx is not None:
        return b_idx.astype(jnp.int32)
    shape = (batch_size,) + (1,) * max(0, ndim - 1)
    return jnp.arange(batch_size, dtype=jnp.int32).reshape(shape)


def _num_areas_for_lookup(tables: SimStaticTables, out_ndim: int) -> jax.Array:
    """Return ``tables.num_areas`` reshaped to broadcast against an ``out_ndim``-D lookup."""
    na = tables.num_areas.astype(jnp.int32)
    if na.ndim == 0 or out_ndim <= na.ndim:
        return na
    return na.reshape(na.shape + (1,) * (out_ndim - na.ndim))


def lookup_walk_dist(
    tables: SimStaticTables,
    src: jax.Array,
    dst: jax.Array,
    *,
    b_idx: jax.Array | None = None,
) -> jax.Array:
    """Look up ``walk_dist[src, dst]`` supporting both dense ``[..., N, N]`` and compact ``[..., N, K]`` tables."""
    wd = tables.walk_dist
    walk_rows = int(wd.shape[-2])
    walk_cols = int(wd.shape[-1])
    src_i = src.astype(jnp.int32)
    dst_i = dst.astype(jnp.int32)
    out_shape = jnp.broadcast_shapes(src_i.shape, dst_i.shape)
    if walk_rows <= 0 or walk_cols <= 0:
        return jnp.full(out_shape, jnp.float32(jnp.inf), dtype=jnp.float32)

    src_valid = (src_i >= 0) & (src_i < walk_rows)
    safe_src = jnp.clip(src_i, 0, walk_rows - 1)
    wtc = tables.walk_target_col
    if wtc is None:
        dst_valid = (dst_i >= 0) & (dst_i < walk_cols)
        safe_col = jnp.clip(dst_i, 0, walk_cols - 1)
        if wd.ndim == 3:
            b = _broadcast_walk_b_idx(b_idx, int(wd.shape[0]), len(out_shape))
            raw = wd[b, safe_src, safe_col].astype(jnp.float32)
        else:
            raw = wd[safe_src, safe_col].astype(jnp.float32)
        return jnp.where(src_valid & dst_valid, raw, jnp.float32(jnp.inf))

    area_cap = int(wtc.shape[-1])
    if area_cap <= 0:
        return jnp.full(out_shape, jnp.float32(jnp.inf), dtype=jnp.float32)
    dst_in_range = (dst_i >= 0) & (dst_i < area_cap)
    safe_dst = jnp.clip(dst_i, 0, area_cap - 1)
    if wtc.ndim == 2:
        b_wtc = _broadcast_walk_b_idx(b_idx, int(wtc.shape[0]), len(out_shape))
        col = wtc[b_wtc, safe_dst].astype(jnp.int32)
    else:
        col = wtc[safe_dst].astype(jnp.int32)
    col_valid = dst_in_range & (col >= 0) & (col < walk_cols)
    safe_col = jnp.clip(col, 0, walk_cols - 1)
    if wd.ndim == 3:
        b_wd = _broadcast_walk_b_idx(b_idx, int(wd.shape[0]), len(out_shape))
        raw = wd[b_wd, safe_src, safe_col].astype(jnp.float32)
    else:
        raw = wd[safe_src, safe_col].astype(jnp.float32)
    na = _num_areas_for_lookup(tables, len(out_shape))
    same = src_valid & dst_in_range & (src_i == dst_i) & (src_i < na)
    return jnp.where(same, jnp.float32(0.0), jnp.where(src_valid & col_valid, raw, jnp.float32(jnp.inf)))


def lookup_walk_next(
    tables: SimStaticTables,
    src: jax.Array,
    dst: jax.Array,
    *,
    b_idx: jax.Array | None = None,
) -> jax.Array:
    """Look up ``walk_next[src, dst]`` supporting both dense ``[..., N, N]`` and compact ``[..., N, K]`` tables."""
    wn = tables.walk_next
    walk_rows = int(wn.shape[-2])
    walk_cols = int(wn.shape[-1])
    src_i = src.astype(jnp.int32)
    dst_i = dst.astype(jnp.int32)
    out_shape = jnp.broadcast_shapes(src_i.shape, dst_i.shape)
    if walk_rows <= 0 or walk_cols <= 0:
        return jnp.full(out_shape, jnp.int32(NO_INDEX), dtype=jnp.int32)

    src_valid = (src_i >= 0) & (src_i < walk_rows)
    safe_src = jnp.clip(src_i, 0, walk_rows - 1)
    wtc = tables.walk_target_col
    if wtc is None:
        dst_valid = (dst_i >= 0) & (dst_i < walk_cols)
        safe_col = jnp.clip(dst_i, 0, walk_cols - 1)
        if wn.ndim == 3:
            b = _broadcast_walk_b_idx(b_idx, int(wn.shape[0]), len(out_shape))
            raw = wn[b, safe_src, safe_col].astype(jnp.int32)
        else:
            raw = wn[safe_src, safe_col].astype(jnp.int32)
        return jnp.where(src_valid & dst_valid, raw, jnp.int32(NO_INDEX))

    area_cap = int(wtc.shape[-1])
    if area_cap <= 0:
        return jnp.full(out_shape, jnp.int32(NO_INDEX), dtype=jnp.int32)
    dst_in_range = (dst_i >= 0) & (dst_i < area_cap)
    safe_dst = jnp.clip(dst_i, 0, area_cap - 1)
    if wtc.ndim == 2:
        b_wtc = _broadcast_walk_b_idx(b_idx, int(wtc.shape[0]), len(out_shape))
        col = wtc[b_wtc, safe_dst].astype(jnp.int32)
    else:
        col = wtc[safe_dst].astype(jnp.int32)
    col_valid = dst_in_range & (col >= 0) & (col < walk_cols)
    safe_col = jnp.clip(col, 0, walk_cols - 1)
    if wn.ndim == 3:
        b_wn = _broadcast_walk_b_idx(b_idx, int(wn.shape[0]), len(out_shape))
        raw = wn[b_wn, safe_src, safe_col].astype(jnp.int32)
    else:
        raw = wn[safe_src, safe_col].astype(jnp.int32)
    na = _num_areas_for_lookup(tables, len(out_shape))
    same = src_valid & dst_in_range & (src_i == dst_i) & (src_i < na)
    return jnp.where(same, src_i, jnp.where(src_valid & col_valid, raw, jnp.int32(NO_INDEX)))


def is_packed_sight_table(sight_table: jax.Array | None) -> bool:
    """Return True when ``sight_table`` is a bit-packed MSB-first ``uint8[..., N, ceil(N/8)]`` matrix."""
    return sight_table is not None and sight_table.ndim in (2, 3) and sight_table.dtype == jnp.uint8


def lookup_sight_table(
    sight_table: jax.Array,
    src: jax.Array,
    dst: jax.Array,
    *,
    area_cap: int,
    b_idx: jax.Array | None = None,
) -> jax.Array:
    """Look up boolean visibility ``sight_table[src, dst]`` for dense ``bool`` or bit-packed ``uint8`` tables."""
    src_i = src.astype(jnp.int32)
    dst_i = dst.astype(jnp.int32)
    out_shape = jnp.broadcast_shapes(src_i.shape, dst_i.shape)
    if area_cap <= 0:
        return jnp.zeros(out_shape, dtype=jnp.bool_)
    safe_src = jnp.clip(src_i, 0, area_cap - 1)
    safe_dst = jnp.clip(dst_i, 0, area_cap - 1)
    if is_packed_sight_table(sight_table):
        row_bytes = int(sight_table.shape[-1])
        byte_col = jnp.clip(safe_dst >> jnp.int32(3), 0, max(row_bytes - 1, 0))
        bit_mask = jnp.uint8(0x80) >> (safe_dst & jnp.int32(7)).astype(jnp.uint8)
        if sight_table.ndim == 3:
            b = _broadcast_walk_b_idx(b_idx, int(sight_table.shape[0]), len(out_shape))
            byte_val = sight_table[b, safe_src, byte_col]
        else:
            byte_val = sight_table[safe_src, byte_col]
        return (byte_val & bit_mask) != jnp.uint8(0)
    if sight_table.ndim == 3:
        b = _broadcast_walk_b_idx(b_idx, int(sight_table.shape[0]), len(out_shape))
        return sight_table[b, safe_src, safe_dst].astype(jnp.bool_)
    return sight_table[safe_src, safe_dst].astype(jnp.bool_)


def state_nbytes(state: object) -> int:
    """Return total byte footprint across all array or ShapeDtypeStruct leaves in a PyTree."""
    total = 0
    for leaf in jax.tree_util.tree_leaves(state):
        nbytes = getattr(leaf, "nbytes", None)
        if nbytes is not None:
            total += int(nbytes)
            continue
        size = getattr(leaf, "size", None)
        dtype = getattr(leaf, "dtype", None)
        if size is not None and dtype is not None:
            total += int(size) * int(dtype.itemsize)
    return total
