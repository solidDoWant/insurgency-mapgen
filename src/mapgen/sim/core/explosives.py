"""Pure-JAX fixed-capacity explosives, smoke, fire, and flash updates (zero while_loop).

Spawns thrown and launched ordnance into fixed-capacity pools using branchless
prefix-sum slot assignment, integrates ballistic trajectories with a statically unrolled
bounce loop, and resolves masked dense ``(B, K_ord, A)`` blasts, flashbang blinding and
deafening, cache destruction damage, and smoke/fire cloud TTL decay plus fire DoT.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from functools import cache, lru_cache
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim import theater_reads
from mapgen.sim.constants import FULL_HEALTH, TICK
from mapgen.sim.core._cuda_explosives import cuda_explosives_supports_shapes, step_explosives_cuda
from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._movement_constants import CRAWL_LOWER_SECONDS, MAX_STEP_UP
from mapgen.sim.core.ballistics import _eye_positions
from mapgen.sim.core.bvh import SightBVH, bvh_raycast_first_hit_with_normal, bvh_segments_blocked
from mapgen.sim.core.doors import active_breakable_blocks, point_to_aabb_dist_sq, ray_hits_aabb
from mapgen.sim.core.explosives_pallas import resolve_explosives_use_pallas, step_explosives_pallas
from mapgen.sim.core.state import (
    BREAKABLE_WINDOW,
    DEFAULT_BREAKABLE_WINDOW_HP,
    STANCE_PRONE,
    TEAM_NONE,
    TEAM_SECURITY,
    UNDERBARREL_GP25_HE,
    UNDERBARREL_GP25_SMOKE,
    UNDERBARREL_M203_HE,
    UNDERBARREL_M203_INCID,
    UNDERBARREL_M203_SMOKE,
    UNDERBARREL_NONE,
    UNDERBARREL_RIFLE_GRENADE,
    AgentState,
    PerceptionState,
    PickupState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
    in_team_spawn_area,
)
from mapgen.sim.deafness import BLAST_SECONDS, FLASH_ROWS, MUFFLED, SILENT
from mapgen.sim.flash import FACING_ANGLES, FLASH_HOLD, FLASH_RADIUS, FLASH_SECONDS, SIDE_SECONDS
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH, STANCE_HEIGHTS
from mapgen.sim.jaxsuppression import BLAST_RISE, FLASH_RISE, FLASH_SIDE_SHARES, HOLD_SECONDS, MAX_LEVEL
from mapgen.sim.stamina import DAMAGE_TAKE_FRAC

# Ordnance kind codes shared by OrdnanceAction.throw_kind and WorldDynamicState.ordnance_kind.
ORD_NONE: Final = 0
ORD_FRAG: Final = 1
ORD_SMOKE: Final = 2
ORD_FLASH: Final = 3
ORD_INCENDIARY: Final = 4
ORD_C4: Final = 5
ORD_ROCKET: Final = 6
ORD_GL_40MM: Final = 7
ORD_GL_40MM_SMOKE: Final = 8
NUM_ORD_KINDS: Final = 9
# Level-1 10-way utility head extension: index 9 triggers remote C4 detonation directly from L1.
ORD_DETONATE_C4: Final = 9
NUM_L1_UTILITY_CHOICES: Final = 10
C4_DETONATE_MAX_RANGE: Final = 2500.0

# Minimum travel distance (world units) before launched 40mm HE rounds arm:
# measured dud at ~430 u and explosion at 537 u; 40mm smoke requires no arming distance.
DEFAULT_GL_ARMING_DISTANCE: Final = 480.0
DEFAULT_GL_ARMING_TICKS: Final = 2
DEFAULT_GL_SMOKE_ARMING_TICKS: Final = 0
# Stock-theater 40mm launcher ballistics (measured: 3000 u/s launch, 675 gravity, 92 drag).
DEFAULT_GL_LAUNCH_SPEED: Final = 3000.0
DEFAULT_GL_GRAVITY: Final = 675.0
DEFAULT_GL_DRAG: Final = 92.0
# Stock-theater rocket ballistics: 200 u/s start, +25,600 u/s^2 accel up to 3500 u/s (AT4) / 2600 u/s (RPG-7),
# with ±1 deg wobble every ~0.25s.
DEFAULT_ROCKET_START_SPEED: Final = 200.0
DEFAULT_ROCKET_MAX_SPEED: Final = 3500.0
DEFAULT_RPG_MAX_SPEED: Final = 2600.0
DEFAULT_ROCKET_ACCEL: Final = 25600.0
DEFAULT_ROCKET_DISPERSION_DEG: Final = 1.0
ROCKET_WOBBLE_INTERVAL_SECONDS: Final = 0.25
# Direct-hit speed-to-damage curve on enemies (0.02/u up to 1000 u/s -> 20; 0.06/u above -> 32 at 1200, 140 at 3000).
_DIRECT_HIT_SPEEDS: Final[tuple[float, ...]] = (0.0, 1000.0, 4000.0)
_DIRECT_HIT_DAMAGES: Final[tuple[float, ...]] = (0.0, 20.0, 200.0)
# Hand-grenade reflected speed retention on player-body rebounds (CBaseGrenade::VPhysicsUpdate).
GRENADE_TEAMMATE_REBOUND_SPEED_SCALE: Final = 0.4
GRENADE_ENEMY_REBOUND_SPEED_SCALE: Final = 0.06
# Speed retention when a grenade or impact round breaks through an intact glass pane (VPhysicsCollision).
GRENADE_GLASS_SPEED_SCALE: Final = 0.5
# Upper cap (seconds) on flashbang suppression hold matching RadiusFlash / IncrementSuppression.
FLASH_MAX_SUPPRESSION_HOLD_SECONDS: Final = 12.0

# Minimum vertical speed after a bounce before a grenade settles onto the floor.
_SETTLE_SPEED: Final = 15.0
# Surface-normal standoff and ray backoff for 3D BVH ordnance impacts: keeps projectiles
# strictly on the air side of hit triangles while settling stably without substep vibration.
_BVH_SURFACE_OFFSET: Final = 0.25
_BVH_RAY_BACKOFF: Final = 0.05
# Default Source Insurgency grenade gravity (0.85 * 800 units/s^2) and bounce damping.
DEFAULT_GRAVITY: Final = 680.0
DEFAULT_RESTITUTION: Final = 0.45
DEFAULT_FRICTION: Final = 0.65
DEFAULT_FRIENDLY_FIRE_SCALE: Final = 0.25
DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE: Final = 0.0
# Measured order-to-rifle-ready busy durations (seconds):
# hand grenades/C4 (2.90 s), AT4 (4.40 s), RPG-7 (4.20 s last / 7.00 s with reload),
# M203 40mm HE/Smoke (2.30 s last / 5.20 s with reload).
DEFAULT_THROW_BUSY_SECONDS: Final = 2.90
DEFAULT_AT4_BUSY_SECONDS: Final = 4.40
DEFAULT_RPG_BUSY_SECONDS: Final = 4.20
DEFAULT_RPG_RELOAD_BUSY_SECONDS: Final = 7.00
DEFAULT_GL_BUSY_SECONDS: Final = 2.30
DEFAULT_GL_RELOAD_BUSY_SECONDS: Final = 5.20
# Engine overhand throw speeds (world units/s): standing/crouch 1000, prone 620.
DEFAULT_THROW_SPEED: Final = 1000.0
PRONE_THROW_SPEED: Final = 620.0
# C4 toss speeds (world units/s): standing/crouch 400, prone 350.
DEFAULT_C4_THROW_SPEED: Final = 400.0
PRONE_C4_THROW_SPEED: Final = 350.0
# Measured Insurgency (2014) hold-to-cook & underhand lob parameters (at 10 Hz from order):
# - Equip phase: 0.0 s -> 1.20 s (12 ticks) is order -> throw button down (equipping/raising, pin NOT pulled).
#   `cooking_hold_ticks` starts at `1 - equip_ticks` (-11) on order and reaches 0 at tick 12 (button down).
# - Overhand: pin pulled / fuse starts in hand at 26 ticks (12 + 14); earliest release at 30 ticks (12 + 18);
#   M84/AN-M14 (1.8 s fuse) detonates in hand at 44 ticks (12 + 32); M18 (3.5 s fuse) at 61 ticks (12 + 49);
#   M67/F1 (4.0 s fuse) at 66 ticks (12 + 54).
# - Underhand: earliest release at 28 ticks (12 + 16; 34 ticks / 12 + 22 for Molotov); NO cooking in hand
#   (fuse starts only at release); velocity = 425 u/s along view + 250 u/s upward (+z).
#   C4 underhand = 250 u/s along view + 100 u/s upward (+z). C4 and launchers are NOT shifted by equip ticks.
COOK_EQUIP_SECONDS: Final = 1.2
COOK_FUSE_START_SECONDS: Final = 1.4
OVERHAND_EARLIEST_RELEASE_SECONDS: Final = 1.8
UNDERHAND_EARLIEST_RELEASE_SECONDS: Final = 1.56
MOLOTOV_UNDERHAND_EARLIEST_RELEASE_SECONDS: Final = 2.2
UNDERHAND_THROW_SPEED: Final = 425.0
UNDERHAND_UP_VEL: Final = 250.0
UNDERHAND_C4_THROW_SPEED: Final = 250.0
UNDERHAND_C4_UP_VEL: Final = 100.0
# Player suppression resistance from the live server theater.
DEFAULT_SUPPRESSION_RESISTANCE: Final = 0.15
# Measured kit shares JSON path shared by kit_frag_table loaders.
_KIT_SHARES_PATH: Final = Path(__file__).resolve().parents[1] / "kit_shares.json"
# Flash hold-to-duration ratio matching CINSPlayer::Blind timer vs client flash fade.
_FLASH_HOLD_RATIO: Final = FLASH_HOLD / FLASH_SECONDS


class KitFragTable(NamedTuple):
    """Read-only per-team and per-class starting frag probability and stock table.

    Built on the host from ``src/mapgen/sim/kit_shares.json`` via
    ``default_kit_frag_table`` or ``kit_frag_table_for_classes``.
    """

    attacker_frag_prob: jax.Array  # float32[]  overall attacker M67 probability
    defender_class_weights: jax.Array  # float32[K_def]  normalized stock-bot spawn shares
    defender_class_frag_stock: jax.Array  # int16[K_def]  starting frag stock per stock-bot class
    agent_frag_prob: jax.Array | None = None  # optional float32[A] per-agent override (<0 uses team default)


@lru_cache(maxsize=1)
def _load_kit_frag_shares() -> tuple[float, dict[str, float], tuple[str, ...], tuple[float, ...], tuple[int, ...]]:
    """Read starting frag probabilities and stock-bot frag counts from ``kit_shares.json``."""
    doc = json.loads(_KIT_SHARES_PATH.read_text(encoding="utf-8"))
    expl = doc["explosive"]
    overall_att_prob = float(expl["all"].get("weapon_m67", 0.0)) / 100.0
    att_class_probs: dict[str, float] = {}
    for cls_name, counts in expl.items():
        if cls_name == "all" or not isinstance(counts, dict):
            continue
        att_class_probs[str(cls_name)] = float(counts.get("weapon_m67", 0.0)) / 100.0

    stock_bots = doc["stock_bots"]
    def_names: list[str] = []
    def_shares: list[float] = []
    def_stocks: list[int] = []
    for bot_name in sorted(stock_bots):
        entry = stock_bots[bot_name]
        def_names.append(str(bot_name))
        def_shares.append(max(0.0, float(entry.get("share", 0.0))))
        bot_expl = entry.get("explosives", {})
        frag_count = int(bot_expl.get("weapon_f1", 0)) + int(bot_expl.get("weapon_m67", 0))
        def_stocks.append(max(0, frag_count))
    total_share = sum(def_shares)
    norm_shares = tuple(s / total_share for s in def_shares) if total_share > 0.0 else (1.0,) * len(def_shares)
    return overall_att_prob, att_class_probs, tuple(def_names), norm_shares, tuple(def_stocks)


def default_kit_frag_table() -> KitFragTable:
    """Build the default ``KitFragTable`` from ``kit_shares.json``."""
    overall_att_prob, _, _, norm_shares, def_stocks = _load_kit_frag_shares()
    return KitFragTable(
        attacker_frag_prob=jnp.asarray(overall_att_prob, dtype=jnp.float32),
        defender_class_weights=jnp.asarray(norm_shares, dtype=jnp.float32),
        defender_class_frag_stock=jnp.asarray(def_stocks, dtype=jnp.int16),
    )


def kit_frag_table_for_classes(agent_classes: Sequence[str | None]) -> KitFragTable:
    """Build a ``KitFragTable`` with per-agent starting frag probabilities for named classes.

    Recognizes attacker template names under ``explosive`` and defender stock-bot names
    under ``stock_bots`` in ``kit_shares.json``. Entries of ``None`` fall back to the
    agent's team distribution.
    """
    overall_att_prob, att_class_probs, def_names, norm_shares, def_stocks = _load_kit_frag_shares()
    def_stock_map = dict(zip(def_names, def_stocks, strict=True))
    probs: list[float] = []
    for cls_name in agent_classes:
        if cls_name is None:
            probs.append(-1.0)
        elif cls_name in att_class_probs:
            probs.append(att_class_probs[cls_name])
        elif cls_name in def_stock_map:
            probs.append(1.0 if def_stock_map[cls_name] > 0 else 0.0)
        else:
            raise ValueError(f"unknown kit class template {cls_name!r}")
    return KitFragTable(
        attacker_frag_prob=jnp.asarray(overall_att_prob, dtype=jnp.float32),
        defender_class_weights=jnp.asarray(norm_shares, dtype=jnp.float32),
        defender_class_frag_stock=jnp.asarray(def_stocks, dtype=jnp.int16),
        agent_frag_prob=jnp.asarray(probs, dtype=jnp.float32),
    )


def sample_kit_frag_stock(
    key: jax.Array,
    team: jax.Array,
    tables: SimStaticTables,
    *,
    attacking_team: int = TEAM_SECURITY,
    attacker_frag_stock_max: int = 0,
) -> jax.Array:
    """Draw pure-JAX ``int16[B, A]`` starting frag stock from ``tables.kit_table`` or ``kit_shares.json``.

    When ``attacker_frag_stock_max > 0``, attackers draw a uniform integer in
    ``[0, attacker_frag_stock_max]`` per slot (with Support slot 6 capped at
    ``min(1, attacker_frag_stock_max)``). When ``0`` (default), uses ``kit_shares.json``.
    """
    kt = tables.kit_table if isinstance(tables.kit_table, KitFragTable) else default_kit_frag_table()
    shape = team.shape
    k_att, k_def = jax.random.split(key)

    u_att = jax.random.uniform(k_att, shape, dtype=jnp.float32)
    if attacker_frag_stock_max > 0:
        slot_idx = jnp.arange(shape[-1], dtype=jnp.int32)[None, :]
        slot_cap = jnp.where(
            slot_idx == jnp.int32(6),
            jnp.int32(min(1, attacker_frag_stock_max)),
            jnp.int32(attacker_frag_stock_max),
        )
        att_stock = jnp.minimum(
            jnp.floor(u_att * (slot_cap + jnp.int32(1)).astype(jnp.float32)).astype(jnp.int16),
            slot_cap.astype(jnp.int16),
        )
    else:
        att_stock = (u_att < kt.attacker_frag_prob.astype(jnp.float32)).astype(jnp.int16)

    u_def = jax.random.uniform(k_def, shape, dtype=jnp.float32)
    cdf = jnp.cumsum(kt.defender_class_weights.astype(jnp.float32))
    num_def = int(kt.defender_class_frag_stock.shape[0])
    cls_idx = jnp.clip(jnp.sum(u_def[..., None] >= cdf[None, None, :], axis=-1), 0, max(num_def - 1, 0))
    def_stock = kt.defender_class_frag_stock[cls_idx].astype(jnp.int16)

    att_code = jnp.int8(attacking_team)
    is_att = team == att_code
    is_def = (team != att_code) & (team != jnp.int8(TEAM_NONE))
    stock = jnp.where(is_att, att_stock, jnp.where(is_def, def_stock, jnp.int16(0)))

    if kt.agent_frag_prob is not None:
        per_agent = kt.agent_frag_prob.astype(jnp.float32)
        if per_agent.ndim == 1:
            per_agent = per_agent[None, :]
        has_override = per_agent >= jnp.float32(0.0)
        if attacker_frag_stock_max > 0:
            has_override = has_override & (~is_att)
        override_stock = (u_att < per_agent).astype(jnp.int16)
        stock = jnp.where(has_override, override_stock, stock)
    return stock.astype(jnp.int16)


# Stock Insurgency 8-bot fireteam ordnance kits (ORD_NONE..ORD_GL_40MM_SMOKE), strictly legal per
# src/mapgen/sim/class_limits.json (fireteam_alpha order: recon, specialist, rifleman, breacher,
# demolitions, designated_marksman, support, sniper). ORD_FRAG is overwritten by sample_kit_frag_stock.
_SQUAD_ATT_ORDNANCE_KITS: Final[tuple[tuple[int, ...], ...]] = (
    (0, 0, 1, 1, 1, 0, 0, 0, 0),  # Slot 0 Recon: M67 frag, M18 smoke, M84 flash, AN-M14
    (0, 0, 1, 1, 1, 0, 0, 0, 0),  # Slot 1 Specialist: M67 frag, M18 smoke, M84 flash, AN-M14 (NO C4)
    (0, 0, 1, 1, 0, 0, 0, 0, 0),  # Slot 2 Rifleman: M67 frag, M18 smoke, M84 flash (NO C4/AT4/M203)
    (0, 0, 1, 1, 1, 1, 0, 0, 0),  # Slot 3 Breacher: M67 frag, M18 smoke, M84 flash, AN-M14, C4
    (0, 0, 0, 0, 1, 1, 0, 0, 0),  # Slot 4 Demolitions: M67 frag, AN-M14, C4 + random {AT4, M203 HE, M203 Smoke}
    (0, 0, 1, 0, 1, 0, 0, 0, 0),  # Slot 5 Designated Marksman: M67 frag, M18 smoke, AN-M14 (NO M84/M203)
    (0, 0, 1, 0, 1, 0, 0, 0, 0),  # Slot 6 Support: M67 frag, M18 smoke, AN-M14 (NO M84)
    (0, 0, 1, 0, 1, 0, 0, 0, 0),  # Slot 7 Sniper: M67 frag, M18 smoke, AN-M14 (NO AT4)
)
_SQUAD_DEF_ORDNANCE_KITS: Final[tuple[tuple[int, ...], ...]] = (
    (0, 0, 1, 0, 0, 0, 0, 0, 0),  # Slot 0 Specialist/Fighter: F1 frag, M18 smoke
    (0, 0, 0, 0, 1, 0, 0, 0, 0),  # Slot 1 Fighter: F1 frag, Molotov
    (0, 0, 0, 0, 0, 0, 1, 0, 0),  # Slot 2 RPG Bomber: F1 frag, RPG-7
    (0, 0, 1, 0, 0, 0, 0, 0, 0),  # Slot 3 Machinegunner: F1 frag, M18 smoke
    (0, 0, 0, 0, 2, 0, 0, 0, 0),  # Slot 4 Sapper: F1 frag, Molotov
    (0, 0, 2, 0, 0, 0, 0, 0, 0),  # Slot 5 Fighter: F1 frag, M18 smoke
    (0, 0, 0, 0, 0, 0, 1, 0, 0),  # Slot 6 RPG Specialist: F1 frag, RPG-7
    (0, 0, 0, 0, 1, 0, 0, 0, 0),  # Slot 7 Sharpshooter: F1 frag, Molotov
)
_DEMOLITIONS_SLOT: Final[int] = 4
DEFAULT_UNDERBARREL_AMMO: Final[int] = 2

# Theater incendiary weapon assigned to each fireteam slot (None when slot carries 0 incendiary).
_SQUAD_ATT_INCENDIARY_ITEMS: Final[tuple[str | None, ...]] = (
    "weapon_anm14",  # Slot 0 Recon
    "weapon_anm14",  # Slot 1 Specialist
    None,  # Slot 2 Rifleman
    "weapon_anm14",  # Slot 3 Breacher
    "weapon_anm14",  # Slot 4 Demolitions
    "weapon_anm14",  # Slot 5 Designated Marksman
    "weapon_anm14",  # Slot 6 Support
    "weapon_anm14",  # Slot 7 Sniper
)
_SQUAD_DEF_INCENDIARY_ITEMS: Final[tuple[str | None, ...]] = (
    None,  # Slot 0 Specialist/Fighter
    "weapon_molotov",  # Slot 1 Fighter
    None,  # Slot 2 RPG Bomber
    None,  # Slot 3 Machinegunner
    "weapon_molotov",  # Slot 4 Sapper
    None,  # Slot 5 Fighter
    None,  # Slot 6 RPG Specialist
    "weapon_molotov",  # Slot 7 Sharpshooter
)


def _impact_detonate_from_items(items: Mapping[str, Any], weapon_name: str | None) -> bool:
    """Return True if theater weapon ``weapon_name`` sets ``ImpactDetonation`` in ``items``."""
    weapons = items.get("weapons")
    explosives = items.get("explosives")
    row = weapons.get(weapon_name) if (weapon_name is not None and isinstance(weapons, Mapping)) else None
    entity = row.get("entity") if isinstance(row, Mapping) else None
    cells = explosives.get(entity) if (isinstance(entity, str) and isinstance(explosives, Mapping)) else None
    cell = cells.get("ImpactDetonation") if isinstance(cells, Mapping) else None
    return isinstance(cell, Mapping) and float(cell.get("value", 0.0)) != 0.0


@cache
def _cached_default_impact_detonate(weapon_name: str | None) -> bool:
    return _impact_detonate_from_items(theater_reads.load_items(), weapon_name)


def theater_item_impact_detonate(
    weapon_name: str | None,
    *,
    items: Mapping[str, Any] | None = None,
) -> bool:
    """Return True if theater weapon ``weapon_name`` sets ``ImpactDetonation`` (derived from theater, not classname)."""
    if items is not None:
        return _impact_detonate_from_items(items, weapon_name)
    return _cached_default_impact_detonate(weapon_name)


def squad_incendiary_impact_detonate(
    team: jax.Array,
    *,
    attacking_team: int = TEAM_SECURITY,
    half: int | None = None,
) -> jax.Array:
    """Return ``bool[B, A]`` per-agent impact-detonation flag derived from each slot's theater incendiary item."""
    a = int(team.shape[1])
    eff_half = a // 2 if half is None else half
    idx = jnp.arange(a, dtype=jnp.int32)
    team_slot = jnp.where(idx < eff_half, idx, idx - eff_half) % jnp.int32(len(_SQUAD_ATT_INCENDIARY_ITEMS))
    att_flags = jnp.asarray([theater_item_impact_detonate(w) for w in _SQUAD_ATT_INCENDIARY_ITEMS], dtype=jnp.bool_)[
        team_slot
    ]
    def_flags = jnp.asarray([theater_item_impact_detonate(w) for w in _SQUAD_DEF_INCENDIARY_ITEMS], dtype=jnp.bool_)[
        team_slot
    ]
    is_att = team == jnp.int8(attacking_team)
    return jnp.where(is_att, att_flags[None, :], def_flags[None, :]).astype(jnp.bool_)


def squad_ordnance_kits(
    key: jax.Array | None,
    frag_stock: jax.Array,
    team: jax.Array,
    tables: SimStaticTables,
    *,
    attacking_team: int = TEAM_SECURITY,
    half: int | None = None,
    existing_ub_kind: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build class-legal ``(ordnance_stock[B, A, 9], underbarrel_kind[B, A], underbarrel_ammo[B, A])``.

    Matches ``src/mapgen/sim/class_limits.json`` fireteam slots for attackers and defenders.
    Demolitions (slot 4) draws per-lane among ``{AT4 rocket, M203 HE, M203 Smoke}`` when ``key``
    is provided; when ``existing_ub_kind`` is provided (respawn/resupply), preserves the agent's
    launcher variant (AT4 rocket if ``underbarrel_kind == 0``, otherwise M203 HE/Smoke refill).
    """
    b, a = frag_stock.shape
    eff_half = a // 2 if half is None else half
    idx = jnp.arange(a, dtype=jnp.int32)
    team_slot = jnp.where(idx < eff_half, idx, idx - eff_half) % jnp.int32(len(_SQUAD_ATT_ORDNANCE_KITS))

    att_kits = jnp.asarray(_SQUAD_ATT_ORDNANCE_KITS, dtype=jnp.int16)[team_slot]
    def_kits = jnp.asarray(_SQUAD_DEF_ORDNANCE_KITS, dtype=jnp.int16)[team_slot]
    is_att = team == jnp.int8(attacking_team)
    ord_stock = (
        jnp.where(is_att[..., None], att_kits[None, :, :], def_kits[None, :, :]).at[:, :, ORD_FRAG].set(frag_stock)
    )

    is_demo = is_att & (team_slot[None, :] == jnp.int32(_DEMOLITIONS_SLOT))
    if existing_ub_kind is not None:
        ub_kind = existing_ub_kind.astype(jnp.int8)
        ord_stock = ord_stock.at[:, :, ORD_ROCKET].set(
            jnp.where(is_demo & (ub_kind == jnp.int8(UNDERBARREL_NONE)), jnp.int16(1), ord_stock[:, :, ORD_ROCKET])
        )
    else:
        # Demolitions (slot 4): draw per-lane among {0: AT4 rocket, 1: M203 HE, 2: M203 Smoke}.
        demo_choice = (
            jax.random.randint(key, (b,), 0, 3, dtype=jnp.int32) if key is not None else jnp.ones((b,), dtype=jnp.int32)
        )
        ord_stock = ord_stock.at[:, :, ORD_ROCKET].set(
            jnp.where(is_demo & (demo_choice[:, None] == jnp.int32(0)), jnp.int16(1), ord_stock[:, :, ORD_ROCKET])
        )
        ub_kind = jnp.where(
            is_demo & (demo_choice[:, None] == jnp.int32(1)),
            jnp.int8(UNDERBARREL_M203_HE),
            jnp.where(
                is_demo & (demo_choice[:, None] == jnp.int32(2)),
                jnp.int8(UNDERBARREL_M203_SMOKE),
                jnp.int8(UNDERBARREL_NONE),
            ),
        )
    ub_ammo = jnp.where(ub_kind > jnp.int8(UNDERBARREL_NONE), jnp.int16(DEFAULT_UNDERBARREL_AMMO), jnp.int16(0))

    # On tiny test squads (half < 4, no Breacher/Demolitions slot) with cache stages, give attackers C4.
    if eff_half < 4 and tables.objective_zones is not None:
        has_cache_stage = jnp.any(tables.objective_zones[..., 4] > jnp.float32(0.5))
        ord_stock = ord_stock.at[:, :, ORD_C4].set(
            jnp.where(
                has_cache_stage & is_att,
                jnp.maximum(ord_stock[:, :, ORD_C4], jnp.int16(1)),
                ord_stock[:, :, ORD_C4],
            )
        )
    return ord_stock.astype(jnp.int16), ub_kind.astype(jnp.int8), ub_ammo.astype(jnp.int16)


class ExplosivesTables(NamedTuple):
    """Read-only ordnance physics, damage, cloud, and cache parameters.

    All float leaves use ``float32`` and integer leaves use ``int16`` or ``int8``.
    """

    fuse_ticks: jax.Array  # int16[NUM_ORD_KINDS]  fuse ticks by kind (C4 uses manual trigger)
    blast_radius: jax.Array  # float32[NUM_ORD_KINDS]  effect radius in world units by kind
    blast_damage: jax.Array  # float32[NUM_ORD_KINDS]  center damage by kind
    smoke_ttl_ticks: jax.Array  # int16[]  lifetime of spawned smoke cloud in ticks
    fire_ttl_ticks: jax.Array  # int16[]  lifetime of spawned fire patch in ticks
    fire_radius: jax.Array  # float32[]  damage radius of active fire patch
    fire_dps: jax.Array  # float32[]  damage per second at fire center
    gravity: jax.Array  # float32[]  downward acceleration (units/s^2)
    floor_z: jax.Array  # float32[]  flat ground elevation fallback
    bounce_restitution: jax.Array  # float32[]  vertical velocity restitution on bounce
    ground_friction: jax.Array  # float32[]  horizontal velocity retention on floor bounce
    friendly_fire_scale: jax.Array  # float32[]  damage factor for owner's teammates
    flash_max_blind_ticks: jax.Array  # int16[]  max blind duration ticks at center
    flash_max_deaf_ticks: jax.Array  # int16[]  max deaf duration ticks at center
    attacking_team: jax.Array  # int8[]  team allowed to damage the defending cache
    cache_damage_mult: jax.Array  # float32[]  multiplier applied to cache blast damage
    use_sight_cover: bool = False  # if True, mask blasts by perception.sight_matrix[owner, target]
    cache_pos: jax.Array | None = None  # float32[3] or float32[B, 3] active cache position
    wall_bounds: jax.Array | None = None  # float32[4] optional (x_min, x_max, y_min, y_max)
    friendly_fire_spawn_scale: jax.Array | None = None  # float32[]  FF scale when thrower/victim in own spawn
    gl_arming_ticks: jax.Array | int | None = None  # int16[]  minimum flight ticks before ORD_GL_40MM arms
    incendiary_impact_detonate: bool = True  # if True, ORD_INCENDIARY detonates on floor/wall impact (no air fuse)
    rocket_dispersion_deg: jax.Array | float | None = None  # float32[]  ±deg yaw/pitch wobble for ORD_ROCKET
    gl_smoke_arming_ticks: jax.Array | int | None = None  # int16[]  minimum flight ticks before ORD_GL_40MM_SMOKE arms
    gl_arming_distance: jax.Array | float | None = None  # float32[]  min travel distance (u) before ORD_GL_40MM arms
    frag_impact_detonate: bool = False  # if True, newly spawned ORD_FRAG detonates on surface/body impact (e.g. M26A2)


class OrdnanceAction(NamedTuple):
    """Per-agent ordnance inputs for a single simulator tick."""

    # int8[B, A]  0=none, 1=frag, 2=smoke, 3=flash, 4=incendiary, 5=c4, 6=rocket, 7=gl_40mm, 8=gl_40mm_smoke
    throw_kind: jax.Array
    throw_vel: jax.Array  # float32[B, A, 3]  initial velocity vector in world units/s
    detonate_c4: jax.Array  # bool[B, A]  manual remote trigger for owned C4 charges
    hold_cook: jax.Array | None = None  # optional bool[B, A]  True=hold/cook cookable grenade; None=immediate throw
    throw_underhand: jax.Array | None = None  # optional bool[B, A]  True=underhand lob, False/None=overhand throw
    immediate_throw: jax.Array | None = None  # optional bool[B, A]  True=bypass hold-to-cook for mixed-batch NPC slots


def make_ordnance_action(
    throw_kind: jax.Array,
    throw_vel: jax.Array,
    detonate_c4: jax.Array,
    *,
    hold_cook: jax.Array | None = None,
    throw_underhand: jax.Array | None = None,
    immediate_throw: jax.Array | None = None,
) -> OrdnanceAction:
    """Build an :class:`OrdnanceAction` with all optional bool leaves materialized as ``bool[B, A]`` arrays."""
    tk = jnp.asarray(throw_kind, dtype=jnp.int8)
    hc = (tk > jnp.int8(ORD_NONE)) if hold_cook is None else jnp.asarray(hold_cook, dtype=jnp.bool_)
    tu = (
        jnp.zeros_like(tk, dtype=jnp.bool_)
        if throw_underhand is None
        else jnp.asarray(throw_underhand, dtype=jnp.bool_)
    )
    imm = (
        jnp.ones_like(tk, dtype=jnp.bool_) if immediate_throw is None else jnp.asarray(immediate_throw, dtype=jnp.bool_)
    )
    return OrdnanceAction(
        throw_kind=tk,
        throw_vel=jnp.asarray(throw_vel, dtype=jnp.float32),
        detonate_c4=jnp.asarray(detonate_c4, dtype=jnp.bool_),
        hold_cook=hc,
        throw_underhand=tu,
        immediate_throw=imm,
    )


class ExplosivesStepOut(NamedTuple):
    """Outputs produced by ``step_explosives`` for one tick."""

    agents: AgentState
    perception: PerceptionState
    world: WorldDynamicState
    blast_damage: jax.Array  # float32[B, A]  combined blast and fire DoT taken this tick
    cache_damage: jax.Array  # float32[B]  damage dealt to the active cache this tick
    damage_dealt: jax.Array  # float32[B, A]  blast damage dealt to enemies by ordnance owner
    team_damage: jax.Array  # float32[B, A]  friendly-fire blast damage dealt to teammates
    kills: jax.Array  # int32[B, A]  enemy blast kills by ordnance owner
    team_kills: jax.Array  # int32[B, A]  friendly-fire blast kills on teammates
    breakable_damage: jax.Array | None = None  # optional float32[B, K_br] blast damage to breakables
    pickups: PickupState | None = None  # updated PickupState after ordnance stock decrement
    deployed_kind: jax.Array | None = None  # int8[B, A] ordnance kind spawned by each agent this tick (0=none)


def underbarrel_ordnance_kind(ub_kind: jax.Array) -> jax.Array:
    """Map ``UNDERBARREL_*`` code tensor to the corresponding ``ORD_*`` code (or ``ORD_NONE``)."""
    uk = ub_kind.astype(jnp.int8)
    is_he = (
        (uk == jnp.int8(UNDERBARREL_M203_HE))
        | (uk == jnp.int8(UNDERBARREL_GP25_HE))
        | (uk == jnp.int8(UNDERBARREL_RIFLE_GRENADE))
    )
    is_smoke = (uk == jnp.int8(UNDERBARREL_M203_SMOKE)) | (uk == jnp.int8(UNDERBARREL_GP25_SMOKE))
    is_incid = uk == jnp.int8(UNDERBARREL_M203_INCID)
    return jnp.where(
        is_he,
        jnp.int8(ORD_GL_40MM),
        jnp.where(
            is_smoke,
            jnp.int8(ORD_GL_40MM_SMOKE),
            jnp.where(is_incid, jnp.int8(ORD_INCENDIARY), jnp.int8(ORD_NONE)),
        ),
    ).astype(jnp.int8)


def agent_ordnance_stock(
    agents: AgentState,
    pickups: PickupState | None = None,
    *,
    agent_slice: tuple[int, int] | None = None,
) -> jax.Array:
    """Return per-agent carried stock ``int16[B, K, NUM_ORD_KINDS]`` across agent stock, frags, pickups, and UGLs."""
    if agent_slice is not None:
        s0, s1 = agent_slice
        base = agents.ordnance_stock[:, s0:s1, :].astype(jnp.int16)
        if pickups is not None:
            base = jnp.maximum(base, pickups.grenade_stock[:, s0:s1, :].astype(jnp.int16))
        frag_stock = agents.frag_stock[:, s0:s1].astype(jnp.int16)
        ub_ord = underbarrel_ordnance_kind(agents.weapon.underbarrel_kind[:, s0:s1])
        ub_ammo = jnp.maximum(agents.weapon.underbarrel_ammo[:, s0:s1].astype(jnp.int16), jnp.int16(0))
    else:
        base = agents.ordnance_stock.astype(jnp.int16)
        if pickups is not None:
            base = jnp.maximum(base, pickups.grenade_stock.astype(jnp.int16))
        frag_stock = agents.frag_stock.astype(jnp.int16)
        ub_ord = underbarrel_ordnance_kind(agents.weapon.underbarrel_kind)
        ub_ammo = jnp.maximum(agents.weapon.underbarrel_ammo.astype(jnp.int16), jnp.int16(0))
    stock = base.at[..., ORD_FRAG].set(jnp.maximum(base[..., ORD_FRAG], frag_stock))
    ub_oh = jax.nn.one_hot(ub_ord.astype(jnp.int32), NUM_ORD_KINDS, dtype=jnp.int16)
    ub_add = jnp.where((ub_ord > jnp.int8(ORD_NONE))[..., None], ub_oh * ub_ammo[..., None], jnp.int16(0))
    return (stock + ub_add).at[..., ORD_NONE].set(jnp.int16(0)).astype(jnp.int16)


def is_cookable_ordnance_kind(kind: jax.Array) -> jax.Array:
    """Return ``bool[...]`` True for hand grenades that support hold-to-cook (frag, smoke, flash, incendiary)."""
    k = kind.astype(jnp.int8)
    return (k >= jnp.int8(ORD_FRAG)) & (k <= jnp.int8(ORD_INCENDIARY))


def latch_ordered_utility_kind(ordered_utility_kind: jax.Array, cooking_kind: jax.Array) -> jax.Array:
    """Preserve an in-progress cookable grenade order while L0 holds/cooks across L1 stride updates."""
    ck = jnp.asarray(cooking_kind, dtype=jnp.int8)
    is_cooking = (ck > jnp.int8(ORD_NONE)) & (ck < jnp.int8(NUM_ORD_KINDS))
    return jnp.where(is_cooking, ck, jnp.asarray(ordered_utility_kind, dtype=jnp.int8)).astype(jnp.int8)


def has_active_own_c4(
    agents: AgentState,
    world: WorldDynamicState,
    *,
    max_range: float | None = None,
    agent_slice: tuple[int, int] | None = None,
) -> jax.Array:
    """Return ``bool[B, K]`` marking agents with an active own C4 in ``world`` (optionally within ``max_range``)."""
    if agent_slice is not None:
        s0, s1 = agent_slice
        agent_ids = jnp.arange(s0, s1, dtype=jnp.int32)[None, :, None]
        agent_pos = agents.pos[:, s0:s1, None, :].astype(jnp.float32)
    else:
        num_agents = int(agents.alive.shape[1])
        agent_ids = jnp.arange(num_agents, dtype=jnp.int32)[None, :, None]
        agent_pos = agents.pos[:, :, None, :].astype(jnp.float32)
    is_own_c4 = (
        world.ordnance_active[:, None, :]
        & (world.ordnance_kind[:, None, :] == jnp.int8(ORD_C4))
        & (world.ordnance_owner[:, None, :].astype(jnp.int32) == agent_ids)
    )
    if max_range is not None:
        diff = world.ordnance_pos[:, None, :, :].astype(jnp.float32) - agent_pos
        dist_sq = jnp.sum(diff * diff, axis=-1)
        is_own_c4 = is_own_c4 & (dist_sq <= jnp.float32(max_range * max_range))
    return jnp.any(is_own_c4, axis=-1).astype(jnp.bool_)


def ordnance_action_mask(
    agents: AgentState,
    pickups: PickupState | None = None,
    world: WorldDynamicState | None = None,
    *,
    agent_slice: tuple[int, int] | None = None,
) -> jax.Array:
    """Return ``bool[B, K, NUM_ORD_KINDS]`` valid 9-way ordnance choices per agent.

    ``0 = ORD_NONE`` is always allowed. Each ``k in 1..8`` is allowed iff the agent carries
    positive stock of ``k`` (and ``ORD_C4`` additionally requires no active own C4 currently
    deployed in ``world``). Sprinting and busy-hands are intentionally excluded from the mask.
    """
    stock = agent_ordnance_stock(agents, pickups, agent_slice=agent_slice)
    mask = (stock > jnp.int16(0)).at[..., ORD_NONE].set(jnp.bool_(True))
    if world is not None:
        own_c4 = has_active_own_c4(agents, world, agent_slice=agent_slice)
        mask = mask.at[..., ORD_C4].set(mask[..., ORD_C4] & (~own_c4))
    return mask.astype(jnp.bool_)


def l1_utility_action_mask(
    agents: AgentState,
    pickups: PickupState | None = None,
    world: WorldDynamicState | None = None,
    *,
    detonate_range: float = C4_DETONATE_MAX_RANGE,
    agent_slice: tuple[int, int] | None = None,
) -> jax.Array:
    """Return ``bool[B, K, NUM_L1_UTILITY_CHOICES]`` valid 10-way L1 utility choices per agent.

    Indices ``0..8`` match :func:`ordnance_action_mask`. Index ``9 = ORD_DETONATE_C4`` is
    enabled ONLY when the agent has an active own C4 in ``world`` within ``detonate_range``.
    """
    base_mask = ordnance_action_mask(agents, pickups, world, agent_slice=agent_slice)
    if world is None:
        if agent_slice is not None:
            s0, s1 = agent_slice
            can_det = jnp.zeros((int(agents.alive.shape[0]), s1 - s0), dtype=jnp.bool_)
        else:
            can_det = jnp.zeros(agents.alive.shape, dtype=jnp.bool_)
    else:
        can_det = has_active_own_c4(agents, world, max_range=detonate_range, agent_slice=agent_slice)
    return jnp.concatenate([base_mask, can_det[..., None]], axis=-1).astype(jnp.bool_)


def default_explosives_tables() -> ExplosivesTables:
    """Build default ``ExplosivesTables`` aligned with stock-theater grenade/rocket/40mm values."""
    return ExplosivesTables(
        fuse_ticks=jnp.asarray([0, 40, 35, 18, 18, 0, 100, 100, 100], dtype=jnp.int16),
        blast_radius=jnp.asarray(
            [0.0, 750.0, 0.0, float(FLASH_RADIUS), 240.0, 420.0, 1000.0, 600.0, 0.0],
            dtype=jnp.float32,
        ),
        blast_damage=jnp.asarray([0.0, 160.0, 0.0, 0.0, 100.0, 260.0, 230.0, 170.0, 0.0], dtype=jnp.float32),
        smoke_ttl_ticks=jnp.asarray(250, dtype=jnp.int16),
        fire_ttl_ticks=jnp.asarray(180, dtype=jnp.int16),
        fire_radius=jnp.asarray(160.0, dtype=jnp.float32),
        fire_dps=jnp.asarray(30.0, dtype=jnp.float32),
        gravity=jnp.asarray(DEFAULT_GRAVITY, dtype=jnp.float32),
        floor_z=jnp.asarray(0.0, dtype=jnp.float32),
        bounce_restitution=jnp.asarray(DEFAULT_RESTITUTION, dtype=jnp.float32),
        ground_friction=jnp.asarray(DEFAULT_FRICTION, dtype=jnp.float32),
        friendly_fire_scale=jnp.asarray(DEFAULT_FRIENDLY_FIRE_SCALE, dtype=jnp.float32),
        flash_max_blind_ticks=jnp.asarray(round(FLASH_SECONDS / TICK), dtype=jnp.int16),
        flash_max_deaf_ticks=jnp.asarray(round(FLASH_ROWS[0][1] / TICK), dtype=jnp.int16),
        attacking_team=jnp.asarray(TEAM_SECURITY, dtype=jnp.int8),
        cache_damage_mult=jnp.asarray(1.0, dtype=jnp.float32),
        use_sight_cover=False,
        friendly_fire_spawn_scale=jnp.asarray(DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE, dtype=jnp.float32),
        gl_arming_ticks=jnp.asarray(DEFAULT_GL_ARMING_TICKS, dtype=jnp.int16),
        incendiary_impact_detonate=True,
        rocket_dispersion_deg=jnp.asarray(DEFAULT_ROCKET_DISPERSION_DEG, dtype=jnp.float32),
        gl_smoke_arming_ticks=jnp.asarray(DEFAULT_GL_SMOKE_ARMING_TICKS, dtype=jnp.int16),
    )


def _resolve_tables(tables: SimStaticTables) -> ExplosivesTables:
    """Return ``ExplosivesTables`` from ``tables.explosive_tables`` or defaults."""
    if isinstance(tables.explosive_tables, ExplosivesTables):
        return tables.explosive_tables
    return default_explosives_tables()


def _assign_free_slots(free_mask: jax.Array, want_mask: jax.Array) -> jax.Array:
    """Match wanting sources ``[B, S]`` one-to-one with free pool slots ``[B, K]``.

    Returns boolean assignment matrix ``[B, K, S]`` using branchless prefix sums
    (no ``while_loop``). Excess requests beyond free capacity remain unmatched.
    """
    slot_rank = jnp.cumsum(free_mask.astype(jnp.int32), axis=1) - 1  # [B, K]
    req_rank = jnp.cumsum(want_mask.astype(jnp.int32), axis=1) - 1  # [B, S]
    return free_mask[:, :, None] & want_mask[:, None, :] & (slot_rank[:, :, None] == req_rank[:, None, :])


def view_throw_velocity(
    yaw_deg: jax.Array,
    pitch_deg: jax.Array,
    stance: jax.Array | None = None,
    *,
    speed: float = DEFAULT_THROW_SPEED,
    prone_speed: float = PRONE_THROW_SPEED,
    thrower_vel: jax.Array | None = None,
    underhand: jax.Array | None = None,
    underhand_speed: float = UNDERHAND_THROW_SPEED,
    underhand_up_vel: float = UNDERHAND_UP_VEL,
) -> jax.Array:
    """Compute 3D grenade launch velocity ``float32[..., 3]`` along view plus optional thrower velocity.

    When ``underhand`` is True, applies the measured Insurgency underhand lob velocity:
    ``underhand_speed`` along the view direction plus ``underhand_up_vel`` along ``+z``.
    """
    yaw_r = jnp.deg2rad(yaw_deg.astype(jnp.float32))
    pitch_r = jnp.deg2rad(pitch_deg.astype(jnp.float32))
    cos_p = jnp.cos(pitch_r)
    view_dir = jnp.stack([cos_p * jnp.cos(yaw_r), cos_p * jnp.sin(yaw_r), jnp.sin(pitch_r)], axis=-1)
    if stance is None:
        launch_speed = jnp.float32(speed)
    else:
        launch_speed = jnp.where(
            stance == jnp.int8(STANCE_PRONE),
            jnp.float32(prone_speed),
            jnp.float32(speed),
        )[..., None]
    overhand_vel = (view_dir * launch_speed).astype(jnp.float32)
    if underhand is not None:
        u_mask = jnp.asarray(underhand, dtype=jnp.bool_)
        up_vec = jnp.asarray([0.0, 0.0, underhand_up_vel], dtype=jnp.float32)
        underhand_vel = (view_dir * jnp.float32(underhand_speed) + up_vec).astype(jnp.float32)
        vel = jnp.where(u_mask[..., None], underhand_vel, overhand_vel).astype(jnp.float32)
    else:
        vel = overhand_vel
    if thrower_vel is not None:
        vel = (vel + thrower_vel.astype(jnp.float32)).astype(jnp.float32)
    return vel


def cooking_remaining_fuse_ticks(
    agents: AgentState,
    et: ExplosivesTables,
    dt: float,
    *,
    hold_ticks: jax.Array | None = None,
) -> jax.Array:
    """Return ``int16[B, A]`` remaining fuse ticks for currently held grenades.

    Overhand cookable grenades (M67/F1, M18, M84, AN-M14) start counting down their fuse
    ``COOK_FUSE_START_SECONDS`` (1.4 s) after press. Underhand throws and Insurgent Molotovs
    never cook in hand and retain their full ``et.fuse_ticks`` until release.
    """
    fuse_max_idx = max(int(et.fuse_ticks.shape[0]) - 1, 0)
    safe_ck = jnp.clip(agents.cooking_kind.astype(jnp.int32), 0, fuse_max_idx)
    base_fuse = et.fuse_ticks[safe_ck].astype(jnp.int16)
    is_holding = (agents.cooking_kind > jnp.int8(ORD_NONE)) & (agents.cooking_kind < jnp.int8(NUM_ORD_KINDS))
    is_molotov = (agents.cooking_kind == jnp.int8(ORD_INCENDIARY)) & agents.incendiary_impact_detonate
    can_cook = is_holding & (~agents.cooking_underhand) & (~is_molotov)
    fuse_start_ticks = jnp.int16(max(1, round(COOK_FUSE_START_SECONDS / float(dt))))
    h_ticks = agents.cooking_hold_ticks.astype(jnp.int16) if hold_ticks is None else hold_ticks.astype(jnp.int16)
    cooked = jnp.where(can_cook, jnp.maximum(h_ticks - fuse_start_ticks, jnp.int16(0)), jnp.int16(0))
    return jnp.where(is_holding, jnp.maximum(base_fuse - cooked, jnp.int16(0)), jnp.int16(0)).astype(jnp.int16)


def _apply_rocket_wobble(
    key: jax.Array,
    vel: jax.Array,
    apply_mask: jax.Array,
    et: ExplosivesTables,
) -> jax.Array:
    """Apply independent ±disp_deg yaw and pitch turns to rocket velocities while preserving speed."""
    disp_deg = (
        jnp.float32(DEFAULT_ROCKET_DISPERSION_DEG)
        if et.rocket_dispersion_deg is None
        else jnp.asarray(et.rocket_dispersion_deg, dtype=jnp.float32)
    )
    speed = jnp.linalg.norm(vel, axis=-1)
    safe_speed = jnp.maximum(speed, jnp.float32(1e-6))
    horiz = jnp.linalg.norm(vel[..., :2], axis=-1)
    yaw = jnp.arctan2(vel[..., 1], vel[..., 0])
    pitch = jnp.arctan2(vel[..., 2], jnp.maximum(horiz, jnp.float32(1e-6)))

    disp_rad = jnp.deg2rad(jnp.maximum(disp_deg, jnp.float32(0.0)))
    k_yaw, k_pitch = jax.random.split(key)
    d_yaw = jax.random.uniform(k_yaw, speed.shape, dtype=jnp.float32, minval=-1.0, maxval=1.0) * disp_rad
    d_pitch = jax.random.uniform(k_pitch, speed.shape, dtype=jnp.float32, minval=-1.0, maxval=1.0) * disp_rad

    new_yaw = yaw + d_yaw
    max_pitch = jnp.float32(0.5 * math.pi - 1e-4)
    new_pitch = jnp.clip(pitch + d_pitch, -max_pitch, max_pitch)
    cos_p = jnp.cos(new_pitch)
    new_dir = jnp.stack([cos_p * jnp.cos(new_yaw), cos_p * jnp.sin(new_yaw), jnp.sin(new_pitch)], axis=-1)
    perturbed_vel = (new_dir * safe_speed[..., None]).astype(jnp.float32)

    mask = apply_mask & (disp_deg > jnp.float32(0.0)) & (speed > jnp.float32(1e-6))
    return jnp.where(mask[..., None], perturbed_vel, vel).astype(jnp.float32)


def _is_prone_crawling(agents: AgentState) -> jax.Array:
    """Return ``bool[B, A]`` when an agent is prone and crawling (moving or crawl-lowered)."""
    horiz_speed_sq = jnp.sum(jnp.square(agents.vel[..., :2].astype(jnp.float32)), axis=-1)
    return (agents.stance == jnp.int8(STANCE_PRONE)) & (
        (agents.motor.crawl_time >= jnp.float32(CRAWL_LOWER_SECONDS))
        | (agents.motor.weapon_ready_timer > jnp.float32(0.0))
        | (horiz_speed_sq > jnp.float32(1.0))
    )


def _resolve_cook_and_throw_state(
    world: WorldDynamicState,
    agents: AgentState,
    action: OrdnanceAction,
    et: ExplosivesTables,
    *,
    dt: float,
    pickups: PickupState | None,
    enforce_all_stocks: bool,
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
    """Compute per-agent hold-to-cook transitions and spawn masks for ``_spawn_ordnance``."""
    if pickups is None and not enforce_all_stocks:
        is_frag = action.throw_kind == jnp.int8(ORD_FRAG)
        has_stock = (~is_frag) | (agents.frag_stock > jnp.int16(0))
    else:
        valid_ord = ordnance_action_mask(agents, pickups, world)
        safe_kind = jnp.clip(action.throw_kind.astype(jnp.int32), 0, NUM_ORD_KINDS - 1)
        has_stock = jnp.take_along_axis(valid_ord, safe_kind[..., None], axis=-1)[..., 0]
    not_busy = agents.throw_busy_timer <= jnp.float32(0.0)
    cannot_throw = (
        (agents.motor.sprint_time > jnp.float32(0.0))
        | (agents.motor.slide_ticks > jnp.int16(0))
        | agents.on_ladder
        | (
            _is_prone_crawling(agents)
            & ((action.throw_kind == jnp.int8(ORD_GL_40MM)) | (action.throw_kind == jnp.int8(ORD_GL_40MM_SMOKE)))
        )
    )
    alive_now = agents.active_mask & agents.alive
    was_cooking = (
        agents.active_mask
        & (agents.cooking_kind > jnp.int8(ORD_NONE))
        & (agents.cooking_kind < jnp.int8(NUM_ORD_KINDS))
    )
    req_valid = (
        (action.throw_kind > jnp.int8(ORD_NONE))
        & (action.throw_kind < jnp.int8(NUM_ORD_KINDS))
        & has_stock
        & not_busy
        & (~cannot_throw)
    )
    fuse_max_idx = max(int(et.fuse_ticks.shape[0]) - 1, 0)
    req_underhand = (
        jnp.zeros_like(alive_now, dtype=jnp.bool_)
        if action.throw_underhand is None
        else jnp.asarray(action.throw_underhand, dtype=jnp.bool_)
    )

    next_hold_ticks = (agents.cooking_hold_ticks.astype(jnp.int16) + jnp.int16(1)).astype(jnp.int16)
    cur_rem_fuse = cooking_remaining_fuse_ticks(agents, et, dt)
    next_rem_fuse = cooking_remaining_fuse_ticks(agents, et, dt, hold_ticks=next_hold_ticks)
    is_molotov = (agents.cooking_kind == jnp.int8(ORD_INCENDIARY)) & agents.incendiary_impact_detonate
    can_cook_in_hand = (~agents.cooking_underhand) & (~is_molotov)
    # Only drop a live grenade on death if the pin has actually been pulled (after the 1.2s equip + 0.2s pull phase).
    drop_on_death = (
        (~alive_now)
        & was_cooking
        & can_cook_in_hand
        & (agents.cooking_hold_ticks.astype(jnp.int16) >= jnp.int16(max(1, round(COOK_FUSE_START_SECONDS / float(dt)))))
    )
    min_release_ticks = jnp.where(
        agents.cooking_underhand,
        jnp.where(
            is_molotov,
            jnp.int16(max(1, round(MOLOTOV_UNDERHAND_EARLIEST_RELEASE_SECONDS / float(dt)))),
            jnp.int16(max(1, round(UNDERHAND_EARLIEST_RELEASE_SECONDS / float(dt)))),
        ),
        jnp.int16(max(1, round(OVERHAND_EARLIEST_RELEASE_SECONDS / float(dt)))),
    )
    can_release_now = next_hold_ticks >= min_release_ticks

    spawn_kind_per_agent = jnp.where(was_cooking, agents.cooking_kind, action.throw_kind).astype(jnp.int8)
    default_fuse = et.fuse_ticks[jnp.clip(spawn_kind_per_agent.astype(jnp.int32), 0, fuse_max_idx)].astype(jnp.int16)
    eff_underhand = jnp.where(was_cooking, agents.cooking_underhand, req_underhand)
    # Immediate overhand cookable throws (not impact-detonating or underhand) match earliest release (0.4 s cooked).
    imm_default_fuse = jnp.where(
        is_cookable_ordnance_kind(spawn_kind_per_agent)
        & (~eff_underhand)
        & (~((spawn_kind_per_agent == jnp.int8(ORD_INCENDIARY)) & agents.incendiary_impact_detonate)),
        jnp.maximum(
            default_fuse
            - jnp.int16(max(0, round((OVERHAND_EARLIEST_RELEASE_SECONDS - COOK_FUSE_START_SECONDS) / float(dt)))),
            jnp.int16(1),
        ),
        default_fuse,
    ).astype(jnp.int16)

    if action.hold_cook is None:
        release_cook, want_immediate = alive_now & was_cooking, alive_now & (~was_cooking) & req_valid
        want_throw, detonate_in_hand, drop_zero_vel = (
            want_immediate | release_cook | drop_on_death,
            jnp.zeros_like(alive_now, dtype=jnp.bool_),
            drop_on_death,
        )
        spawn_fuse_per_agent = jnp.where(was_cooking, cur_rem_fuse, imm_default_fuse).astype(jnp.int16)
        new_cooking_kind = jnp.where(was_cooking, jnp.int8(ORD_NONE), agents.cooking_kind).astype(jnp.int8)
        new_cooking_hold = jnp.where(was_cooking, jnp.int16(0), agents.cooking_hold_ticks).astype(jnp.int16)
        new_cooking_underhand = jnp.where(was_cooking, jnp.bool_(False), agents.cooking_underhand)
    else:
        hold = jnp.asarray(action.hold_cook, dtype=jnp.bool_)
        is_imm_slot = (
            jnp.zeros_like(alive_now, dtype=jnp.bool_)
            if action.immediate_throw is None
            else jnp.asarray(action.immediate_throw, dtype=jnp.bool_)
        )
        req_cookable = is_cookable_ordnance_kind(action.throw_kind) & (~is_imm_slot)
        start_cook = alive_now & (~was_cooking) & hold & req_cookable & req_valid
        detonate_in_hand = alive_now & was_cooking & can_cook_in_hand & (next_rem_fuse <= jnp.int16(0))
        release_cook = alive_now & was_cooking & (~detonate_in_hand) & (~hold) & can_release_now
        still_cooking = alive_now & was_cooking & (~detonate_in_hand) & (~release_cook)
        want_immediate = alive_now & (~was_cooking) & (is_imm_slot | hold) & (~req_cookable) & req_valid
        want_throw = want_immediate | release_cook | detonate_in_hand | drop_on_death
        drop_zero_vel = detonate_in_hand | drop_on_death
        spawn_fuse_per_agent = jnp.where(
            detonate_in_hand,
            jnp.int16(0),
            jnp.where(release_cook, next_rem_fuse, jnp.where(drop_on_death, cur_rem_fuse, imm_default_fuse)),
        ).astype(jnp.int16)
        new_cooking_kind = jnp.where(
            start_cook,
            action.throw_kind.astype(jnp.int8),
            jnp.where(still_cooking, agents.cooking_kind, jnp.int8(ORD_NONE)),
        ).astype(jnp.int8)
        new_cooking_hold = jnp.where(
            start_cook,
            jnp.int16(1 - max(0, round(COOK_EQUIP_SECONDS / float(dt)))),
            jnp.where(still_cooking, next_hold_ticks, jnp.int16(0)),
        ).astype(jnp.int16)
        new_cooking_underhand = jnp.where(
            start_cook, req_underhand, jnp.where(still_cooking, agents.cooking_underhand, jnp.bool_(False))
        )
    start_busy_mask = want_immediate | release_cook
    return (
        want_throw,
        detonate_in_hand,
        drop_on_death,
        drop_zero_vel,
        spawn_kind_per_agent,
        spawn_fuse_per_agent,
        start_busy_mask,
        eff_underhand,
        new_cooking_kind,
        new_cooking_hold,
        new_cooking_underhand,
    )


def _spawn_ordnance(
    key: jax.Array,
    world: WorldDynamicState,
    agents: AgentState,
    action: OrdnanceAction,
    et: ExplosivesTables,
    *,
    dt: float,
    pickups: PickupState | None = None,
    enforce_all_stocks: bool = False,
) -> tuple[WorldDynamicState, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance hold-to-cook state and insert thrown/dropped/launched ordnance into free pool slots.

    Returns ``(updated_world, agent_threw[B, A], slot_filled[B, K_ord], slot_force_detonate[B, K_ord],
    spawn_kind_per_agent[B, A], start_busy_mask[B, A], new_cooking_kind[B, A], new_cooking_hold[B, A],
    new_cooking_underhand[B, A])``.
    """
    (
        want_throw,
        detonate_in_hand,
        drop_on_death,
        drop_zero_vel,
        spawn_kind_per_agent,
        spawn_fuse_per_agent,
        start_busy_mask,
        eff_underhand,
        new_cooking_kind,
        new_cooking_hold,
        new_cooking_underhand,
    ) = _resolve_cook_and_throw_state(
        world,
        agents,
        action,
        et,
        dt=dt,
        pickups=pickups,
        enforce_all_stocks=enforce_all_stocks,
    )

    free_mask = ~world.ordnance_active
    assign = _assign_free_slots(free_mask, want_throw)  # [B, K_ord, A]
    slot_filled = jnp.any(assign, axis=2)  # [B, K_ord]
    agent_threw = jnp.any(assign, axis=1)  # [B, A]
    src_agent = jnp.argmax(assign.astype(jnp.int32), axis=2)  # [B, K_ord]

    # When throw_vel is zero (unspecified), derive per-kind launch velocity from view direction at release.
    hand_vel = view_throw_velocity(
        agents.yaw,
        agents.pitch,
        agents.stance,
        thrower_vel=agents.vel,
        underhand=eff_underhand,
        underhand_speed=UNDERHAND_THROW_SPEED,
        underhand_up_vel=UNDERHAND_UP_VEL,
    )
    c4_vel = view_throw_velocity(
        agents.yaw,
        agents.pitch,
        agents.stance,
        speed=DEFAULT_C4_THROW_SPEED,
        prone_speed=PRONE_C4_THROW_SPEED,
        thrower_vel=agents.vel,
        underhand=eff_underhand,
        underhand_speed=UNDERHAND_C4_THROW_SPEED,
        underhand_up_vel=UNDERHAND_C4_UP_VEL,
    )
    gl_vel = view_throw_velocity(agents.yaw, agents.pitch, speed=DEFAULT_GL_LAUNCH_SPEED)
    rocket_vel = view_throw_velocity(agents.yaw, agents.pitch, speed=DEFAULT_ROCKET_START_SPEED)
    is_gl_kind = (spawn_kind_per_agent == jnp.int8(ORD_GL_40MM)) | (spawn_kind_per_agent == jnp.int8(ORD_GL_40MM_SMOKE))
    is_rocket_kind = spawn_kind_per_agent == jnp.int8(ORD_ROCKET)
    is_c4_kind = spawn_kind_per_agent == jnp.int8(ORD_C4)
    default_vel = jnp.where(
        is_gl_kind[..., None],
        gl_vel,
        jnp.where(
            is_rocket_kind[..., None],
            rocket_vel,
            jnp.where(is_c4_kind[..., None], c4_vel, hand_vel),
        ),
    )
    vel_sq = jnp.sum(action.throw_vel * action.throw_vel, axis=-1)
    resolved_vel = jnp.where((vel_sq > jnp.float32(1e-6))[..., None], action.throw_vel, default_vel)
    resolved_vel = _apply_rocket_wobble(key, resolved_vel, is_rocket_kind, et)
    resolved_vel = jnp.where(drop_zero_vel[..., None], jnp.zeros_like(resolved_vel), resolved_vel)

    b_idx = jnp.arange(agents.alive.shape[0], dtype=jnp.int32)[:, None]
    eye_pos = _eye_positions(agents)
    drop_pos = agents.pos + jnp.asarray([0.0, 0.0, 16.0], dtype=jnp.float32)
    origin_per_agent = jnp.where(drop_on_death[..., None], drop_pos, eye_pos)
    spawn_pos = origin_per_agent[b_idx, src_agent]
    spawn_vel = resolved_vel[b_idx, src_agent]
    spawn_kind = spawn_kind_per_agent[b_idx, src_agent].astype(jnp.int8)
    spawn_fuse = spawn_fuse_per_agent[b_idx, src_agent].astype(jnp.int16)
    spawn_owner = src_agent.astype(jnp.int16)
    spawn_impact_detonate = (spawn_kind == jnp.int8(ORD_INCENDIARY)) & agents.incendiary_impact_detonate[
        b_idx, src_agent
    ]
    if et.frag_impact_detonate:
        spawn_impact_detonate = spawn_impact_detonate | (spawn_kind == jnp.int8(ORD_FRAG))
    slot_force_detonate = slot_filled & detonate_in_hand[b_idx, src_agent]

    new_world = world._replace(
        ordnance_active=world.ordnance_active | slot_filled,
        ordnance_pos=jnp.where(slot_filled[..., None], spawn_pos, world.ordnance_pos),
        ordnance_vel=jnp.where(slot_filled[..., None], spawn_vel, world.ordnance_vel),
        ordnance_kind=jnp.where(slot_filled, spawn_kind, world.ordnance_kind),
        ordnance_fuse=jnp.where(slot_filled, spawn_fuse, world.ordnance_fuse),
        ordnance_owner=jnp.where(slot_filled, spawn_owner, world.ordnance_owner),
        ordnance_impact_detonate=jnp.where(slot_filled, spawn_impact_detonate, world.ordnance_impact_detonate),
    )
    return (
        new_world,
        agent_threw,
        slot_filled,
        slot_force_detonate,
        spawn_kind_per_agent,
        start_busy_mask,
        new_cooking_kind,
        new_cooking_hold,
        new_cooking_underhand,
    )


def _sample_local_floor_z(
    pos_xy: jax.Array,
    hull_grid: jax.Array | None,
    fallback_z: jax.Array,
    *,
    cur_z: jax.Array | None = None,
) -> jax.Array:
    """Sample local floor elevation at projectile XY positions from ``hull_grid``.

    Uses ``CELL`` spacing with origin ``(0, 0)`` when ``hull_grid`` is a floating-point
    height grid:
    - 2D ``[W, H]``: single floor layer.
    - 3D ``[L, W, H]``: multi-floor layers; selects the highest finite floor
      ``<= cur_z + MAX_STEP_UP`` (or the lowest finite floor when ``cur_z`` is ``None``).
    - 4D ``[B, L, W, H]``: batched multi-floor layers.

    Falls back to ``fallback_z`` for out-of-bounds coordinates, non-finite cells, or
    mask/absent grids.
    """
    fallback = fallback_z.astype(jnp.float32)
    if hull_grid is None or not bool(jnp.issubdtype(hull_grid.dtype, jnp.floating)):
        return jnp.broadcast_to(fallback, pos_xy.shape[:-1])

    grid_w = int(hull_grid.shape[-2])
    grid_h = int(hull_grid.shape[-1])
    inv_cell = jnp.float32(1.0 / CELL)
    gx_f = jnp.floor(pos_xy[..., 0].astype(jnp.float32) * inv_cell).astype(jnp.int32)
    gy_f = jnp.floor(pos_xy[..., 1].astype(jnp.float32) * inv_cell).astype(jnp.int32)
    inside = (gx_f >= 0) & (gx_f < grid_w) & (gy_f >= 0) & (gy_f < grid_h)
    gx = jnp.clip(gx_f, 0, grid_w - 1)
    gy = jnp.clip(gy_f, 0, grid_h - 1)

    if hull_grid.ndim >= 3:
        if hull_grid.ndim == 4:
            layers = jax.vmap(lambda g, xi, yi: jnp.moveaxis(g[:, xi, yi], 0, -1))(hull_grid, gx, gy).astype(
                jnp.float32
            )
        else:
            layers = jnp.moveaxis(hull_grid[:, gx, gy], 0, -1).astype(jnp.float32)
        valid_layer = inside[..., None] & jnp.isfinite(layers)
        if cur_z is None:
            picked = jnp.min(jnp.where(valid_layer, layers, jnp.float32(jnp.inf)), axis=-1)
        else:
            limit_z = (cur_z.astype(jnp.float32) + jnp.float32(MAX_STEP_UP))[..., None]
            reachable = valid_layer & (layers <= limit_z)
            picked = jnp.max(jnp.where(reachable, layers, jnp.float32(-jnp.inf)), axis=-1)
        return jnp.where(jnp.isfinite(picked), picked, fallback).astype(jnp.float32)

    raw = hull_grid[gx, gy].astype(jnp.float32)
    valid = inside & jnp.isfinite(raw)
    return jnp.where(valid, raw, fallback).astype(jnp.float32)


def _is_walkable_cell(
    pos_xy: jax.Array,
    hull_grid: jax.Array | None,
    hull_sdf_stand: jax.Array | None,
) -> jax.Array:
    """Return ``bool[B, K_ord]`` marking whether XY positions fall in walkable interior cells."""
    inv_cell = jnp.float32(1.0 / CELL)
    if hull_grid is not None:
        grid_w = int(hull_grid.shape[-2])
        grid_h = int(hull_grid.shape[-1])
        gx_f = jnp.floor(pos_xy[..., 0].astype(jnp.float32) * inv_cell).astype(jnp.int32)
        gy_f = jnp.floor(pos_xy[..., 1].astype(jnp.float32) * inv_cell).astype(jnp.int32)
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
            return inside & jnp.any(jnp.isfinite(layers), axis=-1)
        if hull_grid.ndim == 3:
            b_idx = jnp.arange(pos_xy.shape[0], dtype=jnp.int32)[:, None]
            raw = hull_grid[b_idx, gx, gy]
        else:
            raw = hull_grid[gx, gy]
        if is_height_grid:
            return inside & jnp.isfinite(raw.astype(jnp.float32))
        return inside & (raw.astype(jnp.int32) > 0)

    if hull_sdf_stand is not None:
        sdf_2d = (hull_sdf_stand[0] if hull_sdf_stand.ndim == 3 else hull_sdf_stand).astype(jnp.float32)
        grid_w = int(sdf_2d.shape[-2])
        grid_h = int(sdf_2d.shape[-1])
        gx_f = jnp.floor(pos_xy[..., 0].astype(jnp.float32) * inv_cell).astype(jnp.int32)
        gy_f = jnp.floor(pos_xy[..., 1].astype(jnp.float32) * inv_cell).astype(jnp.int32)
        inside = (gx_f >= 0) & (gx_f < grid_w) & (gy_f >= 0) & (gy_f < grid_h)
        vals = sdf_2d[jnp.clip(gx_f, 0, grid_w - 1), jnp.clip(gy_f, 0, grid_h - 1)]
        return inside & (vals > jnp.float32(0.0))

    return jnp.ones(pos_xy.shape[:-1], dtype=jnp.bool_)


def _collide_interior_grid(
    pos: jax.Array,
    pos_next: jax.Array,
    vel_step: jax.Array,
    *,
    active: jax.Array,
    stick_on_hit: jax.Array,
    restitution: jax.Array,
    hull_grid: jax.Array | None,
    hull_sdf_stand: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Bounce or stick horizontal ordnance travel against non-walkable interior grid cells."""
    ok_full = _is_walkable_cell(pos_next[..., :2], hull_grid, hull_sdf_stand)
    hit_grid_wall = active & (~ok_full)
    ok_x = _is_walkable_cell(jnp.stack([pos_next[..., 0], pos[..., 1]], axis=-1), hull_grid, hull_sdf_stand)
    ok_y = _is_walkable_cell(jnp.stack([pos[..., 0], pos_next[..., 1]], axis=-1), hull_grid, hull_sdf_stand)
    hit_grid_x = hit_grid_wall & ((~ok_x) | (ok_x & ok_y))
    hit_grid_y = hit_grid_wall & ((~ok_y) | (ok_x & ok_y))

    gx_pos = jnp.where(hit_grid_x, pos[..., 0], pos_next[..., 0])
    gy_pos = jnp.where(hit_grid_y, pos[..., 1], pos_next[..., 1])
    out_pos = jnp.stack([gx_pos, gy_pos, pos_next[..., 2]], axis=-1)

    gvx = jnp.where(
        hit_grid_wall & stick_on_hit,
        jnp.float32(0.0),
        jnp.where(hit_grid_x, -vel_step[..., 0] * restitution, vel_step[..., 0]),
    )
    gvy = jnp.where(
        hit_grid_wall & stick_on_hit,
        jnp.float32(0.0),
        jnp.where(hit_grid_y, -vel_step[..., 1] * restitution, vel_step[..., 1]),
    )
    gvz = jnp.where(hit_grid_wall & stick_on_hit, jnp.float32(0.0), vel_step[..., 2])
    return out_pos, jnp.stack([gvx, gvy, gvz], axis=-1), hit_grid_wall


def _collide_agent_bodies(
    pos: jax.Array,
    pos_next: jax.Array,
    vel_step: jax.Array,
    *,
    box_min: jax.Array,
    box_max: jax.Array,
    valid_target: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Check projectile segments ``pos -> pos_next`` against agent AABBs.

    Returns ``(out_pos, body_hit, hit_agent_idx, hit_speed, hit_normal)``.
    """
    p0 = pos[:, :, None, :]
    seg = (pos_next - pos)[:, :, None, :]
    is_par = jnp.abs(seg) < jnp.float32(1e-6)
    seg_safe = jnp.where(is_par, jnp.float32(1.0), seg)
    t0 = (box_min[:, None, :, :] - p0) / seg_safe
    t1 = (box_max[:, None, :, :] - p0) / seg_safe
    in_slab = (p0 >= box_min[:, None, :, :]) & (p0 <= box_max[:, None, :, :])
    t_lo = jnp.where(
        is_par,
        jnp.where(in_slab, jnp.float32(-jnp.inf), jnp.float32(jnp.inf)),
        jnp.minimum(t0, t1),
    )
    t_hi = jnp.where(
        is_par,
        jnp.where(in_slab, jnp.float32(jnp.inf), jnp.float32(-jnp.inf)),
        jnp.maximum(t0, t1),
    )
    t_enter = jnp.max(t_lo, axis=-1)  # [B, K_ord, A]
    t_exit = jnp.min(t_hi, axis=-1)  # [B, K_ord, A]
    hit_mask = valid_target & (t_enter <= t_exit) & (t_enter >= jnp.float32(0.0)) & (t_enter <= jnp.float32(1.0))
    t_cand = jnp.where(hit_mask, jnp.maximum(t_enter, jnp.float32(0.0)), jnp.float32(jnp.inf))
    min_t = jnp.min(t_cand, axis=-1)  # [B, K_ord]
    hit_agent = jnp.argmin(t_cand, axis=-1).astype(jnp.int32)  # [B, K_ord]
    body_hit = jnp.isfinite(min_t)
    hit_pos = pos + (pos_next - pos) * jnp.where(body_hit, min_t, jnp.float32(1.0))[..., None]
    out_pos = jnp.where(body_hit[..., None], hit_pos, pos_next)
    hit_speed = jnp.linalg.norm(vel_step, axis=-1)

    b_idx = jnp.arange(pos.shape[0], dtype=jnp.int32)[:, None]
    k_idx = jnp.arange(pos.shape[1], dtype=jnp.int32)[None, :]
    hit_t_lo = t_lo[b_idx, k_idx, hit_agent]  # [B, K_ord, 3]
    entry_axis = jnp.argmax(hit_t_lo, axis=-1)  # [B, K_ord]
    axis_oh = jax.nn.one_hot(entry_axis, 3, dtype=jnp.float32)
    seg_k = pos_next - pos
    raw_normal = axis_oh * jnp.where(seg_k >= jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0))
    vel_dot_raw = jnp.sum(vel_step * raw_normal, axis=-1)
    hit_normal = jnp.where((vel_dot_raw > jnp.float32(0.0))[..., None], -raw_normal, raw_normal).astype(jnp.float32)
    return out_pos, body_hit, hit_agent, hit_speed, hit_normal


def _step_projectile_velocity(
    vel: jax.Array,
    *,
    still_flying: jax.Array,
    is_rocket: jax.Array,
    is_gl: jax.Array,
    et: ExplosivesTables,
    sub_dt: jax.Array,
    rocket_max_speed: jax.Array | float = DEFAULT_ROCKET_MAX_SPEED,
) -> jax.Array:
    """Advance projectile velocity for one substep (rocket accel, 40mm gravity+drag, grenade gravity)."""
    r_speed = jnp.linalg.norm(vel, axis=-1)
    r_new_speed = jnp.minimum(
        r_speed + jnp.float32(DEFAULT_ROCKET_ACCEL) * sub_dt,
        jnp.asarray(rocket_max_speed, dtype=jnp.float32),
    )
    r_scale = jnp.where(
        r_speed > jnp.float32(1e-6),
        r_new_speed / jnp.maximum(r_speed, jnp.float32(1e-6)),
        jnp.float32(1.0),
    )
    vel_rocket = vel * r_scale[..., None]

    grav = jnp.where(is_gl, jnp.float32(DEFAULT_GL_GRAVITY), et.gravity)
    vz_new = jnp.where(still_flying & ~is_rocket, vel[..., 2] - grav * sub_dt, vel[..., 2])
    vel_step = jnp.where(
        (still_flying & is_rocket)[..., None],
        vel_rocket,
        jnp.stack([vel[..., 0], vel[..., 1], vz_new], axis=-1),
    )
    gl_speed = jnp.linalg.norm(vel_step, axis=-1)
    gl_new_speed = jnp.maximum(gl_speed - jnp.float32(DEFAULT_GL_DRAG) * sub_dt, jnp.float32(0.0))
    gl_scale = jnp.where(
        gl_speed > jnp.float32(1e-6),
        gl_new_speed / jnp.maximum(gl_speed, jnp.float32(1e-6)),
        jnp.float32(0.0),
    )
    return jnp.where((still_flying & is_gl)[..., None], vel_step * gl_scale[..., None], vel_step)


def _collide_wall_bounds(
    pos_out: jax.Array,
    vel_out: jax.Array,
    *,
    env_active: jax.Array,
    stick_mask: jax.Array,
    et: ExplosivesTables,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Resolve optional axis-aligned ``et.wall_bounds`` collisions for one substep."""
    if et.wall_bounds is None:
        return pos_out, vel_out, jnp.zeros(env_active.shape, dtype=jnp.bool_)

    x_min, x_max, y_min, y_max = et.wall_bounds[0], et.wall_bounds[1], et.wall_bounds[2], et.wall_bounds[3]
    hit_x_lo = env_active & (pos_out[..., 0] < x_min)
    hit_x_hi = env_active & (pos_out[..., 0] > x_max)
    hit_y_lo = env_active & (pos_out[..., 1] < y_min)
    hit_y_hi = env_active & (pos_out[..., 1] > y_max)
    hit_x = hit_x_lo | hit_x_hi
    hit_y = hit_y_lo | hit_y_hi
    bounds_hit = hit_x | hit_y

    x_new = jnp.where(hit_x_lo, x_min, jnp.where(hit_x_hi, x_max, pos_out[..., 0]))
    y_new = jnp.where(hit_y_lo, y_min, jnp.where(hit_y_hi, y_max, pos_out[..., 1]))
    pos_clamped = jnp.stack([x_new, y_new, pos_out[..., 2]], axis=-1)

    vx_new = jnp.where(
        bounds_hit & stick_mask,
        jnp.float32(0.0),
        jnp.where(hit_x, -vel_out[..., 0] * et.bounce_restitution, vel_out[..., 0]),
    )
    vy_new = jnp.where(
        bounds_hit & stick_mask,
        jnp.float32(0.0),
        jnp.where(hit_y, -vel_out[..., 1] * et.bounce_restitution, vel_out[..., 1]),
    )
    vz_new_wall = jnp.where(bounds_hit & stick_mask, jnp.float32(0.0), vel_out[..., 2])
    return pos_clamped, jnp.stack([vx_new, vy_new, vz_new_wall], axis=-1), bounds_hit


def _collide_bvh(
    pos: jax.Array,
    pos_next: jax.Array,
    vel_step: jax.Array,
    *,
    env_active: jax.Array,
    stop_on_impact: jax.Array,
    et: ExplosivesTables,
    sight_bvh: SightBVH,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Resolve 3D triangle-mesh BVH segment collisions and normal-based bounces for one substep."""
    seg_vec = pos_next - pos
    seg_len = jnp.linalg.norm(seg_vec, axis=-1)
    seg_dir = seg_vec / jnp.maximum(seg_len, jnp.float32(1e-6))[..., None]
    bvh_hit_raw, hit_dist, hit_normal = bvh_raycast_first_hit_with_normal(
        sight_bvh,
        pos,
        seg_dir,
        seg_len,
        active_mask=env_active & (seg_len > jnp.float32(1e-6)),
    )
    bvh_hit = env_active & bvh_hit_raw & (hit_dist <= seg_len)

    # Orient triangle normal against incoming velocity so the projectile stays strictly on the air side.
    vel_dot_raw = jnp.sum(vel_step * hit_normal, axis=-1)
    n = jnp.where((vel_dot_raw > jnp.float32(0.0))[..., None], -hit_normal, hit_normal)
    hit_pos = (
        pos
        + seg_dir * jnp.maximum(hit_dist - jnp.float32(_BVH_RAY_BACKOFF), jnp.float32(0.0))[..., None]
        + n * jnp.float32(_BVH_SURFACE_OFFSET)
    )

    v_dot_n = jnp.sum(vel_step * n, axis=-1)
    v_n = v_dot_n[..., None] * n
    v_t = vel_step - v_n
    is_floor = n[..., 2] > jnp.float32(0.5)

    v_n_speed = jnp.abs(v_dot_n) * et.bounce_restitution
    v_n_floor = jnp.where(
        (v_n_speed < jnp.float32(_SETTLE_SPEED))[..., None],
        jnp.float32(0.0),
        n * v_n_speed[..., None],
    )
    vel_floor = v_t * et.ground_friction + v_n_floor
    vel_wall = v_t - v_n * et.bounce_restitution
    vel_bounce = jnp.where(is_floor[..., None], vel_floor, vel_wall)
    vel_hit = jnp.where(stop_on_impact[..., None], jnp.float32(0.0), vel_bounce)

    pos_out = jnp.where(bvh_hit[..., None], hit_pos, pos_next)
    vel_out = jnp.where(bvh_hit[..., None], vel_hit, vel_step)
    return pos_out, vel_out, bvh_hit


def _collide_floor_and_bounds(
    pos: jax.Array,
    pos_next: jax.Array,
    vel_step: jax.Array,
    *,
    env_active: jax.Array,
    stick_mask: jax.Array,
    et: ExplosivesTables,
    hull_grid: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Resolve floor and optional axis-aligned wall-bounds collisions for one substep."""
    local_floor = _sample_local_floor_z(pos_next[..., :2], hull_grid, et.floor_z, cur_z=pos[..., 2])
    below_floor = env_active & (pos_next[..., 2] < local_floor)
    z_reflected = local_floor + (local_floor - pos_next[..., 2]) * et.bounce_restitution
    z_clamped = jnp.maximum(jnp.where(stick_mask, local_floor, z_reflected), local_floor)
    pos_out = pos_next.at[..., 2].set(jnp.where(below_floor, z_clamped, pos_next[..., 2]))

    vx_floor = jnp.where(stick_mask, jnp.float32(0.0), vel_step[..., 0] * et.ground_friction)
    vy_floor = jnp.where(stick_mask, jnp.float32(0.0), vel_step[..., 1] * et.ground_friction)
    vz_bounce = jnp.abs(vel_step[..., 2]) * et.bounce_restitution
    vz_floor = jnp.where(
        stick_mask | (vz_bounce < jnp.float32(_SETTLE_SPEED)),
        jnp.float32(0.0),
        vz_bounce,
    )
    vel_out = jnp.where(
        below_floor[..., None],
        jnp.stack([vx_floor, vy_floor, vz_floor], axis=-1),
        vel_step,
    )
    pos_out, vel_out, bounds_hit = _collide_wall_bounds(
        pos_out,
        vel_out,
        env_active=env_active,
        stick_mask=stick_mask,
        et=et,
    )
    return pos_out, vel_out, below_floor | bounds_hit


def _rocket_max_speeds_and_prior_dist(
    world: WorldDynamicState,
    agents: AgentState,
    et: ExplosivesTables,
    *,
    is_rocket: jax.Array,
    is_gl: jax.Array,
    prior_ticks: jax.Array,
    dt: float,
    attacking_team: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(rocket_max_speed, prior_dist_traveled)`` per ordnance slot."""
    batch_size, num_agents = agents.alive.shape
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    owner_i32 = world.ordnance_owner.astype(jnp.int32)
    valid_owner = (owner_i32 >= 0) & (owner_i32 < num_agents)
    safe_owner = jnp.clip(owner_i32, 0, num_agents - 1)
    att_code = et.attacking_team if attacking_team is None else attacking_team
    is_rpg = is_rocket & valid_owner & (agents.team[b_idx, safe_owner] != att_code)
    rocket_max_speed = jnp.where(
        is_rpg,
        jnp.float32(DEFAULT_RPG_MAX_SPEED),
        jnp.float32(DEFAULT_ROCKET_MAX_SPEED),
    )
    prior_t = prior_ticks.astype(jnp.float32) * jnp.float32(dt)
    start_speed = jnp.linalg.norm(world.ordnance_vel, axis=-1)
    prior_avg_speed = jnp.where(is_gl, start_speed + jnp.float32(0.5 * DEFAULT_GL_DRAG) * prior_t, start_speed)
    dist_traveled = jnp.where(prior_ticks > jnp.int16(0), prior_avg_speed * prior_t, jnp.float32(0.0))
    return rocket_max_speed, dist_traveled


def _collide_environment(
    pos: jax.Array,
    pos_next: jax.Array,
    vel_step: jax.Array,
    *,
    env_active: jax.Array,
    stick_mask: jax.Array,
    stop_on_impact: jax.Array,
    et: ExplosivesTables,
    hull_grid: jax.Array | None,
    hull_sdf_stand: jax.Array | None,
    sight_bvh: SightBVH | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Resolve 3D BVH or fallback grid/floor/wall-bounds collisions for one substep."""
    if sight_bvh is not None and int(sight_bvh.bmin.shape[0]) > 0:
        pos_out, vel_out, bvh_hit = _collide_bvh(
            pos,
            pos_next,
            vel_step,
            env_active=env_active,
            stop_on_impact=stop_on_impact,
            et=et,
            sight_bvh=sight_bvh,
        )
        pos_out, vel_out, bounds_hit = _collide_wall_bounds(
            pos_out,
            vel_out,
            env_active=env_active,
            stick_mask=stick_mask,
            et=et,
        )
        return pos_out, vel_out, bvh_hit | bounds_hit

    env_hit = jnp.zeros(env_active.shape, dtype=jnp.bool_)
    if (hull_grid is not None) or (hull_sdf_stand is not None):
        pos_next, vel_step, grid_hit = _collide_interior_grid(
            pos,
            pos_next,
            vel_step,
            active=env_active,
            stick_on_hit=stick_mask,
            restitution=et.bounce_restitution,
            hull_grid=hull_grid,
            hull_sdf_stand=hull_sdf_stand,
        )
        env_hit = env_hit | grid_hit
    pos_out, vel_out, floor_or_bounds_hit = _collide_floor_and_bounds(
        pos,
        pos_next,
        vel_step,
        env_active=env_active,
        stick_mask=stick_mask,
        et=et,
        hull_grid=hull_grid,
    )
    return pos_out, vel_out, env_hit | floor_or_bounds_hit


def _collide_glass_windows(
    pos: jax.Array,
    pos_next: jax.Array,
    vel_step: jax.Array,
    *,
    still_flying: jax.Array,
    is_rocket: jax.Array,
    is_molotov: jax.Array,
    brk_bounds: jax.Array | None,
    brk_window_intact: jax.Array | None,
    broken_windows: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Resolve projectile travel through intact breakable glass windows for one substep.

    Rockets shatter glass and continue live at full speed; hand grenades, impact frags, and
    40mm rounds shatter glass without detonating and retain ``GRENADE_GLASS_SPEED_SCALE`` (0.5)
    of their speed; Molotovs shatter and detonate at the intact pane.
    """
    if brk_bounds is None or brk_window_intact is None or broken_windows is None:
        return pos_next, vel_step, jnp.zeros(still_flying.shape, dtype=jnp.bool_), broken_windows

    avail = brk_window_intact & (~broken_windows)
    seg = pos_next - pos
    win_hit_raw, win_t_raw = ray_hits_aabb(
        pos[:, :, None, :],
        seg[:, :, None, :],
        jnp.float32(1.0),
        brk_bounds[:, None, :, :],
    )
    win_hit_mat = still_flying[:, :, None] & avail[:, None, :] & win_hit_raw
    hit_win = jnp.any(win_hit_mat, axis=-1)  # [B, K_ord]
    next_broken = broken_windows | jnp.any(win_hit_mat, axis=1)  # [B, K_br]
    min_t = jnp.min(jnp.where(win_hit_mat, win_t_raw, jnp.float32(jnp.inf)), axis=-1)
    t_win = jnp.where(hit_win, jnp.clip(min_t, jnp.float32(0.0), jnp.float32(1.0)), jnp.float32(1.0))

    molotov_glass_hit = hit_win & is_molotov
    slow_through_glass = hit_win & (~is_rocket) & (~is_molotov)
    glass_scale = jnp.float32(GRENADE_GLASS_SPEED_SCALE)
    pos_mol = pos + seg * t_win[..., None]
    pos_slow = pos + seg * (t_win + (jnp.float32(1.0) - t_win) * glass_scale)[..., None]
    out_pos = jnp.where(
        molotov_glass_hit[..., None], pos_mol, jnp.where(slow_through_glass[..., None], pos_slow, pos_next)
    )
    out_vel = jnp.where(
        molotov_glass_hit[..., None],
        jnp.float32(0.0),
        jnp.where(slow_through_glass[..., None], vel_step * glass_scale, vel_step),
    )
    return out_pos, out_vel, molotov_glass_hit, next_broken


def _apply_body_rebound(
    pos_next: jax.Array,
    vel_step: jax.Array,
    *,
    body_hit: jax.Array,
    hit_agent: jax.Array,
    body_normal: jax.Array,
    stop_on_impact: jax.Array,
    valid_owner: jax.Array,
    owner_team: jax.Array,
    agents: AgentState,
) -> tuple[jax.Array, jax.Array]:
    """Stop impact-detonating projectiles on body hits and rebound timed grenades by team."""
    batch_size, num_agents = agents.alive.shape
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    rebound_body = body_hit & (~stop_on_impact)
    safe_hit_agent = jnp.clip(hit_agent, 0, num_agents - 1)
    hit_agent_team = agents.team[b_idx, safe_hit_agent]
    is_teammate_hit = valid_owner & (owner_team == hit_agent_team) & (hit_agent_team != jnp.int8(TEAM_NONE))
    rebound_scale = jnp.where(
        is_teammate_hit,
        jnp.float32(GRENADE_TEAMMATE_REBOUND_SPEED_SCALE),
        jnp.float32(GRENADE_ENEMY_REBOUND_SPEED_SCALE),
    )
    v_dot_bn = jnp.sum(vel_step * body_normal, axis=-1)
    vel_rebound = (vel_step - jnp.float32(2.0) * v_dot_bn[..., None] * body_normal) * rebound_scale[..., None]
    out_pos = jnp.where(
        rebound_body[..., None],
        pos_next + body_normal * jnp.float32(_BVH_SURFACE_OFFSET),
        pos_next,
    )
    out_vel = jnp.where(
        (body_hit & stop_on_impact)[..., None],
        jnp.float32(0.0),
        jnp.where(rebound_body[..., None], vel_rebound, vel_step),
    )
    return out_pos, out_vel


def _agent_body_bounds(
    agents: AgentState,
    world: WorldDynamicState,
    just_spawned: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute agent AABBs, valid body-target mask, and ordnance owner team metadata."""
    batch_size, num_agents = agents.alive.shape
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    owner_i32 = world.ordnance_owner.astype(jnp.int32)
    valid_owner = (owner_i32 >= 0) & (owner_i32 < num_agents)
    safe_owner = jnp.clip(owner_i32, 0, num_agents - 1)
    owner_team = jnp.where(valid_owner, agents.team[b_idx, safe_owner], jnp.int8(TEAM_NONE))
    agent_h = jnp.asarray(STANCE_HEIGHTS, dtype=jnp.float32)[jnp.clip(agents.stance.astype(jnp.int32), 0, 2)]
    half_xy = jnp.asarray([HULL_HALF_WIDTH, HULL_HALF_WIDTH, 0.0], dtype=jnp.float32)
    box_min = agents.pos - half_xy
    box_max = agents.pos + half_xy + jnp.stack([jnp.zeros_like(agent_h), jnp.zeros_like(agent_h), agent_h], axis=-1)
    exclude_thrower = just_spawned[:, :, None] & (owner_i32[:, :, None] == jnp.arange(num_agents, dtype=jnp.int32))
    base_body_target = (agents.active_mask & agents.alive)[:, None, :] & (~exclude_thrower)
    return box_min, box_max, base_body_target, valid_owner, owner_team


def _advance_ballistics(
    world: WorldDynamicState,
    et: ExplosivesTables,
    dt: float,
    substeps: int,
    *,
    agents: AgentState,
    just_spawned: jax.Array,
    prior_ticks: jax.Array,
    stick_on_impact: jax.Array | None = None,
    hull_grid: jax.Array | None = None,
    hull_sdf_stand: jax.Array | None = None,
    sight_bvh: SightBVH | None = None,
    attacking_team: jax.Array | None = None,
    brk_bounds: jax.Array | None = None,
    brk_window_intact: jax.Array | None = None,
) -> tuple[WorldDynamicState, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Integrate active ordnance with statically unrolled bounce substeps.

    Returns ``(updated_world, any_impact, impact_flight_ticks, impact_dist, any_body_hit,
    body_hit_agent, body_hit_speed, broken_windows)``.
    """
    sub_dt = jnp.asarray(dt / float(substeps), dtype=jnp.float32)
    active = world.ordnance_active
    is_rocket = world.ordnance_kind == ORD_ROCKET
    is_c4 = world.ordnance_kind == ORD_C4
    is_gl = (world.ordnance_kind == ORD_GL_40MM) | (world.ordnance_kind == ORD_GL_40MM_SMOKE)
    is_molotov = _is_impact_incendiary(world, et)
    is_hand_grenade = (
        (world.ordnance_kind == ORD_FRAG)
        | (world.ordnance_kind == ORD_SMOKE)
        | (world.ordnance_kind == ORD_FLASH)
        | (world.ordnance_kind == ORD_INCENDIARY)
        | is_c4
    )
    body_collidable = is_rocket | is_gl | is_hand_grenade
    stick_mask = (is_c4 | is_rocket) if stick_on_impact is None else stick_on_impact
    stop_on_impact = stick_mask | is_gl
    pos, vel = world.ordnance_pos, world.ordnance_vel
    any_impact, any_body_hit = jnp.zeros_like(active), jnp.zeros_like(active)
    impact_flight_ticks = prior_ticks.astype(jnp.float32) + jnp.float32(1.0)
    body_hit_agent = jnp.zeros(active.shape, dtype=jnp.int32)
    body_hit_speed = jnp.zeros(active.shape, dtype=jnp.float32)
    broken_windows: jax.Array | None = None if brk_window_intact is None else jnp.zeros_like(brk_window_intact)

    box_min, box_max, base_body_target, valid_owner, owner_team = _agent_body_bounds(agents, world, just_spawned)
    rocket_max_speed, dist_traveled = _rocket_max_speeds_and_prior_dist(
        world,
        agents,
        et,
        is_rocket=is_rocket,
        is_gl=is_gl,
        prior_ticks=prior_ticks,
        dt=dt,
        attacking_team=attacking_team,
    )
    impact_dist = jnp.zeros_like(dist_traveled)

    # Static Python unroll of bounded bounce substeps (zero while_loop in jaxpr).
    for substep_i in range(substeps):
        still_flying = active & (~(any_impact & stop_on_impact))
        vel_step = _step_projectile_velocity(
            vel,
            still_flying=still_flying,
            is_rocket=is_rocket,
            is_gl=is_gl,
            et=et,
            sub_dt=sub_dt,
            rocket_max_speed=rocket_max_speed,
        )
        pos_next = jnp.where(still_flying[..., None], pos + vel_step * sub_dt, pos)

        # Breakable glass window penetration (zero overhead when tables.breakable_bounds is None).
        pos_next, vel_step, molotov_glass_hit, broken_windows = _collide_glass_windows(
            pos,
            pos_next,
            vel_step,
            still_flying=still_flying,
            is_rocket=is_rocket,
            is_molotov=is_molotov,
            brk_bounds=brk_bounds,
            brk_window_intact=brk_window_intact,
            broken_windows=broken_windows,
        )

        # Body collision check for rockets, 40mm rounds, and hand grenades against alive agents.
        pos_next, body_hit, hit_agent, hit_speed, body_normal = _collide_agent_bodies(
            pos,
            pos_next,
            vel_step,
            box_min=box_min,
            box_max=box_max,
            valid_target=(still_flying & (~molotov_glass_hit) & body_collidable)[:, :, None] & base_body_target,
        )
        pos_next, vel_step = _apply_body_rebound(
            pos_next,
            vel_step,
            body_hit=body_hit,
            hit_agent=hit_agent,
            body_normal=body_normal,
            stop_on_impact=stop_on_impact,
            valid_owner=valid_owner,
            owner_team=owner_team,
            agents=agents,
        )
        env_active = still_flying & (~molotov_glass_hit) & (~body_hit)

        # 3D BVH collision when a BSP mesh BVH is present; otherwise fallback to hull_grid/hull_sdf_stand.
        pos_next, vel_next, env_hit = _collide_environment(
            pos,
            pos_next,
            vel_step,
            env_active=env_active,
            stick_mask=stick_mask,
            stop_on_impact=stop_on_impact,
            et=et,
            hull_grid=hull_grid,
            hull_sdf_stand=hull_sdf_stand,
            sight_bvh=sight_bvh,
        )

        step_dist = jnp.where(still_flying, jnp.linalg.norm(pos_next - pos, axis=-1), jnp.float32(0.0))
        dist_traveled = dist_traveled + step_dist
        new_impact = still_flying & (molotov_glass_hit | body_hit | env_hit)
        substep_ticks = prior_ticks.astype(jnp.float32) + jnp.float32((substep_i + 1) / float(substeps))
        impact_flight_ticks = jnp.where((~any_impact) & new_impact, substep_ticks, impact_flight_ticks)
        impact_dist = jnp.where((~any_impact) & new_impact, dist_traveled, impact_dist)
        first_body = (~any_body_hit) & body_hit
        body_hit_agent = jnp.where(first_body, hit_agent, body_hit_agent)
        body_hit_speed = jnp.where(first_body, hit_speed, body_hit_speed)
        any_body_hit = any_body_hit | body_hit
        any_impact = any_impact | new_impact
        pos = pos_next
        vel = jnp.where(still_flying[..., None], vel_next, vel)

    impact_dist = jnp.where(any_impact, impact_dist, dist_traveled)
    return (
        world._replace(ordnance_pos=pos, ordnance_vel=vel),
        any_impact,
        impact_flight_ticks,
        impact_dist,
        any_body_hit,
        body_hit_agent,
        body_hit_speed,
        broken_windows,
    )


def _spawn_clouds(
    active: jax.Array,
    pos: jax.Array,
    ttl: jax.Array,
    *,
    spawn_mask: jax.Array,
    spawn_pos: jax.Array,
    new_ttl: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Decay TTL on existing clouds and insert newly spawned clouds into free slots."""
    decayed_ttl = jnp.where(active, jnp.maximum(ttl - jnp.int16(1), jnp.int16(0)), jnp.int16(0))
    still_active = active & (decayed_ttl > 0)

    assign = _assign_free_slots(~still_active, spawn_mask)  # [B, K_cloud, K_ord]
    filled = jnp.any(assign, axis=2)  # [B, K_cloud]
    src_ord = jnp.argmax(assign.astype(jnp.int32), axis=2)  # [B, K_cloud]
    b_idx = jnp.arange(active.shape[0], dtype=jnp.int32)[:, None]

    out_active = still_active | filled
    out_pos = jnp.where(filled[..., None], spawn_pos[b_idx, src_ord], pos)
    out_ttl = jnp.where(filled, new_ttl, decayed_ttl)
    return out_active, out_pos, out_ttl


def _facing_side(angle_deg: jax.Array) -> jax.Array:
    """Classify horizontal angle off view into 0=front, 1=side, 2=behind."""
    off = jnp.abs(angle_deg)
    return (off >= jnp.float32(FACING_ANGLES[0])).astype(jnp.int32) + (off > jnp.float32(FACING_ANGLES[1])).astype(
        jnp.int32
    )


def _resolve_flash_effects(
    agents: AgentState,
    world: WorldDynamicState,
    *,
    hit_flash: jax.Array,
    falloff: jax.Array,
    dist: jax.Array,
    radius: jax.Array,
    et: ExplosivesTables,
    dt: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute flashbang blind ticks, deaf ticks, deaf hearing scale, and suppression."""
    to_ord_xy = world.ordnance_pos[:, :, None, :2] - agents.pos[:, None, :, :2]
    flat_dist = jnp.linalg.norm(to_ord_xy, axis=-1)
    yaw_rad = jnp.deg2rad(agents.yaw[:, None, :])
    cos_angle = (to_ord_xy[..., 0] * jnp.cos(yaw_rad) + to_ord_xy[..., 1] * jnp.sin(yaw_rad)) / jnp.maximum(
        flat_dist,
        jnp.float32(1e-6),
    )
    angle_deg = jnp.where(
        flat_dist > jnp.float32(1e-6),
        jnp.rad2deg(jnp.arccos(jnp.clip(cos_angle, jnp.float32(-1.0), jnp.float32(1.0)))),
        jnp.float32(0.0),
    )
    side = _facing_side(angle_deg)
    side_secs = jnp.asarray(SIDE_SECONDS, dtype=jnp.float32)[side]
    side_supp = jnp.asarray(FLASH_SIDE_SHARES, dtype=jnp.float32)[side]
    dist_scale = jnp.clip(
        jnp.float32(1.0) - dist / jnp.maximum(jnp.float32(2.0) * radius[:, :, None], jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    base_blind = et.flash_max_blind_ticks.astype(jnp.float32)
    dur_ticks = base_blind * dist_scale * side_secs
    stop_ticks = base_blind * (jnp.float32(_FLASH_HOLD_RATIO) * falloff + jnp.float32(0.5) * dist_scale) * side_secs
    blind_pair = jnp.where(
        hit_flash,
        jnp.round(jnp.minimum(dur_ticks, stop_ticks)).astype(jnp.int16),
        jnp.int16(0),
    )

    # Piecewise flash deafness duration and hearing range multiplier from FLASH_ROWS.
    deaf_sec = jnp.zeros_like(dist, dtype=jnp.float32)
    deaf_share = jnp.ones_like(dist, dtype=jnp.float32)
    for max_dist, seconds, share in reversed(FLASH_ROWS):
        within = dist < jnp.float32(max_dist)
        deaf_sec = jnp.where(within, jnp.float32(seconds), deaf_sec)
        deaf_share = jnp.where(within, jnp.float32(share), deaf_share)
    deaf_pair = jnp.where(
        hit_flash,
        jnp.round(deaf_sec / jnp.float32(dt)).astype(jnp.int16),
        jnp.int16(0),
    )
    active_deaf = hit_flash & (deaf_pair > jnp.int16(0))
    flash_deaf_ticks = jnp.max(deaf_pair, axis=1).astype(jnp.int16)
    flash_deaf_scale = jnp.min(jnp.where(active_deaf, deaf_share, jnp.float32(1.0)), axis=1).astype(jnp.float32)

    supp_resist = jnp.float32(1.0 - DEFAULT_SUPPRESSION_RESISTANCE)
    flash_supp = jnp.where(hit_flash, jnp.float32(FLASH_RISE) * supp_resist * falloff * side_supp, jnp.float32(0.0))
    return jnp.sum(blind_pair, axis=1, dtype=jnp.int16), flash_deaf_ticks, flash_deaf_scale, flash_supp


def _resolve_cache_damage(
    world: WorldDynamicState,
    *,
    detonating: jax.Array,
    is_lethal_kind: jax.Array,
    from_attacker: jax.Array,
    radius: jax.Array,
    damage: jax.Array,
    et: ExplosivesTables,
    tables: SimStaticTables,
    stage_idx: jax.Array | None = None,
) -> jax.Array:
    """Compute cache destruction damage dealt by attackers' detonating lethal ordnance."""
    batch_size = world.ordnance_active.shape[0]
    cache_pos: jax.Array | None = et.cache_pos
    if cache_pos is None and tables.objective_zones is not None and tables.objective_zones.ndim >= 2:
        zones = tables.objective_zones
        if stage_idx is None:
            cache_pos = zones[..., 0, :3]
        elif zones.ndim == 3:
            num_stages = int(zones.shape[1])
            safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, num_stages - 1)
            b_idx = jnp.arange(batch_size, dtype=jnp.int32)
            cache_pos = zones[b_idx, safe_stage, :3]
        else:
            num_stages = int(zones.shape[0])
            safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, num_stages - 1)
            cache_pos = zones[safe_stage, :3]
    if cache_pos is None:
        return jnp.zeros((batch_size,), dtype=jnp.float32)

    cp = cache_pos[None, None, :] if cache_pos.ndim == 1 else cache_pos[:, None, :]
    cache_dist = jnp.linalg.norm(world.ordnance_pos - cp, axis=-1)
    cache_falloff = jnp.clip(
        jnp.float32(1.0) - cache_dist / jnp.maximum(radius, jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    cache_hit = detonating & is_lethal_kind & from_attacker & (cache_dist <= radius)
    return jnp.sum(jnp.where(cache_hit, damage * cache_falloff * et.cache_damage_mult, jnp.float32(0.0)), axis=1)


def _detonation_cover_clear(
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    *,
    detonating: jax.Array,
    is_affecting_kind: jax.Array,
    in_radius: jax.Array,
    target_alive: jax.Array,
    is_self: jax.Array,
    safe_owner: jax.Array,
    et: ExplosivesTables,
    tables: SimStaticTables,
) -> jax.Array:
    """Return ``bool[B, K_ord, A]`` line-of-sight clearance from detonation origin to each victim."""
    batch_size, num_agents = agents.alive.shape
    k_ord = int(world.ordnance_active.shape[1])
    if tables.sight_bvh is not None and int(tables.sight_bvh.bmin.shape[0]) > 0:
        victim_eyes = _eye_positions(agents)
        p0 = jnp.broadcast_to(world.ordnance_pos[:, :, None, :], (batch_size, k_ord, num_agents, 3))
        p1 = jnp.broadcast_to(victim_eyes[:, None, :, :], (batch_size, k_ord, num_agents, 3))
        need_cover_trace = detonating[:, :, None] & is_affecting_kind[:, :, None] & in_radius & target_alive
        bvh = tables.sight_bvh
        return jax.lax.cond(
            jnp.any(need_cover_trace),
            lambda: ~bvh_segments_blocked(bvh, p0, p1, active_mask=need_cover_trace),
            lambda: jnp.ones((batch_size, k_ord, num_agents), dtype=jnp.bool_),
        )
    if et.use_sight_cover:
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
        agent_idx = jnp.arange(num_agents, dtype=jnp.int32)
        owner_sees = perception.sight_matrix[b_idx[:, :, None], safe_owner[:, :, None], agent_idx[None, None, :]]
        return is_self | owner_sees
    return jnp.ones((batch_size, k_ord, num_agents), dtype=jnp.bool_)


def _resolve_detonations(
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    detonating: jax.Array,
    *,
    et: ExplosivesTables,
    tables: SimStaticTables,
    dt: float,
    stage_idx: jax.Array | None = None,
    attacking_team: jax.Array | None = None,
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
]:
    """Evaluate dense masked ``(B, K_ord, A)`` blasts, flashes, suppression, deafness, and cache damage."""
    batch_size, num_agents = agents.alive.shape
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    rad_idx = jnp.clip(world.ordnance_kind.astype(jnp.int32), 0, max(int(et.blast_radius.shape[0]) - 1, 0))
    dmg_idx = jnp.clip(world.ordnance_kind.astype(jnp.int32), 0, max(int(et.blast_damage.shape[0]) - 1, 0))
    radius = et.blast_radius[rad_idx]
    damage = et.blast_damage[dmg_idx]

    owner_i32 = world.ordnance_owner.astype(jnp.int32)
    valid_owner = (owner_i32 >= 0) & (owner_i32 < num_agents)
    safe_owner = jnp.clip(owner_i32, 0, num_agents - 1)
    owner_team = jnp.where(valid_owner, agents.team[b_idx, safe_owner], jnp.int8(TEAM_NONE))

    delta = agents.pos[:, None, :, :] - world.ordnance_pos[:, :, None, :]
    dist = jnp.linalg.norm(delta, axis=-1)
    in_radius = dist <= radius[:, :, None]

    agent_idx = jnp.arange(num_agents, dtype=jnp.int32)
    is_self = valid_owner[:, :, None] & (safe_owner[:, :, None] == agent_idx[None, None, :])
    target_alive = (agents.active_mask & agents.alive)[:, None, :]
    is_lethal_kind = (
        (world.ordnance_kind == ORD_FRAG)
        | (world.ordnance_kind == ORD_INCENDIARY)
        | (world.ordnance_kind == ORD_C4)
        | (world.ordnance_kind == ORD_ROCKET)
        | (world.ordnance_kind == ORD_GL_40MM)
    )
    cover_clear = _detonation_cover_clear(
        agents,
        perception,
        world,
        detonating=detonating,
        is_affecting_kind=is_lethal_kind | (world.ordnance_kind == ORD_FLASH),
        in_radius=in_radius,
        target_alive=target_alive,
        is_self=is_self,
        safe_owner=safe_owner,
        et=et,
        tables=tables,
    )

    hit_lethal = detonating[:, :, None] & is_lethal_kind[:, :, None] & in_radius & cover_clear & target_alive

    att_team = et.attacking_team if attacking_team is None else attacking_team
    in_spawn = in_team_spawn_area(
        agents,
        tables,
        stage_idx=stage_idx,
        attacking_team=att_team,
    )
    owner_in_spawn = valid_owner & in_spawn[b_idx, safe_owner]
    either_in_spawn = owner_in_spawn[:, :, None] | in_spawn[:, None, :]
    spawn_ff_scale = (
        jnp.float32(DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE)
        if et.friendly_fire_spawn_scale is None
        else et.friendly_fire_spawn_scale.astype(jnp.float32)
    )
    ff_scale = jnp.where(either_in_spawn, spawn_ff_scale, et.friendly_fire_scale)

    falloff = jnp.clip(
        jnp.float32(1.0) - dist / jnp.maximum(radius[:, :, None], jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    raw_dmg = damage[:, :, None] * falloff
    is_teammate = (
        valid_owner[:, :, None]
        & ~is_self
        & (owner_team[:, :, None] == agents.team[:, None, :])
        & (agents.team[:, None, :] != TEAM_NONE)
    )
    scaled_dmg = jnp.where(is_teammate, raw_dmg * ff_scale, raw_dmg)
    blast_dmg_pair = jnp.where(hit_lethal, scaled_dmg, jnp.float32(0.0))
    ord_blast_dmg = jnp.sum(blast_dmg_pair, axis=1)
    owner_dmg_aa = jnp.einsum(
        "bka,bko->boa",
        blast_dmg_pair,
        (valid_owner[:, :, None] & (safe_owner[:, :, None] == agent_idx[None, None, :])).astype(jnp.float32),
    ).astype(jnp.float32)

    # Concussive blasts (frag, C4, rocket, 40mm HE; excluding incendiaries) deafen affected agents for BLAST_SECONDS.
    hit_blast_deaf = (
        detonating[:, :, None]
        & (
            (world.ordnance_kind == ORD_FRAG)
            | (world.ordnance_kind == ORD_C4)
            | (world.ordnance_kind == ORD_ROCKET)
            | (world.ordnance_kind == ORD_GL_40MM)
        )[:, :, None]
        & in_radius
        & cover_clear
        & target_alive
    )
    any_blast_deaf = jnp.any(hit_blast_deaf, axis=1)
    blast_deaf_ticks = jnp.int16(round(BLAST_SECONDS / dt))

    hit_flash = (
        detonating[:, :, None] & (world.ordnance_kind == ORD_FLASH)[:, :, None] & in_radius & cover_clear & target_alive
    )
    flash_hit_any = jnp.any(hit_flash, axis=1)
    blind_add, flash_deaf_ticks, flash_deaf_scale, flash_supp = _resolve_flash_effects(
        agents,
        world,
        hit_flash=hit_flash,
        falloff=falloff,
        dist=dist,
        radius=radius,
        et=et,
        dt=dt,
    )
    any_flash_deaf = flash_deaf_ticks > jnp.int16(0)
    deaf_event = any_flash_deaf | any_blast_deaf
    deaf_add = jnp.maximum(
        flash_deaf_ticks,
        jnp.where(any_blast_deaf, blast_deaf_ticks, jnp.int16(0)),
    ).astype(jnp.int16)
    blast_scale = jnp.where(any_blast_deaf, jnp.float32(MUFFLED), jnp.float32(1.0))
    deaf_scale = jnp.where(
        any_flash_deaf,
        jnp.minimum(flash_deaf_scale, blast_scale),
        jnp.where(any_blast_deaf, jnp.float32(MUFFLED), jnp.float32(SILENT)),
    ).astype(jnp.float32)

    supp_resist = jnp.float32(1.0 - DEFAULT_SUPPRESSION_RESISTANCE)
    blast_supp = jnp.where(hit_lethal, jnp.float32(BLAST_RISE) * supp_resist, jnp.float32(0.0))
    blast_hit_any = jnp.any(hit_lethal, axis=1)
    supp_add = jnp.minimum(jnp.sum(blast_supp + flash_supp, axis=1), jnp.float32(MAX_LEVEL))
    cache_dmg = _resolve_cache_damage(
        world,
        detonating=detonating,
        is_lethal_kind=is_lethal_kind,
        from_attacker=valid_owner & (owner_team == att_team),
        radius=radius,
        damage=damage,
        et=et,
        tables=tables,
        stage_idx=stage_idx,
    )
    return (
        ord_blast_dmg,
        owner_dmg_aa,
        blind_add,
        deaf_add,
        deaf_scale,
        deaf_event,
        supp_add,
        blast_hit_any,
        flash_hit_any,
        cache_dmg,
    )


def _resolve_breakable_blast_damage(
    world: WorldDynamicState,
    detonating: jax.Array,
    *,
    et: ExplosivesTables,
    tables: SimStaticTables,
) -> jax.Array | None:
    """Compute blast damage dealt by detonating lethal ordnance to intact breakables."""
    if tables.breakable_bounds is None:
        return None
    batch_size = int(world.ordnance_active.shape[0])
    brk_bounds, _, brk_intact = active_breakable_blocks(world, tables, batch_size)
    rad_idx = jnp.clip(world.ordnance_kind.astype(jnp.int32), 0, max(int(et.blast_radius.shape[0]) - 1, 0))
    dmg_idx = jnp.clip(world.ordnance_kind.astype(jnp.int32), 0, max(int(et.blast_damage.shape[0]) - 1, 0))
    radius = et.blast_radius[rad_idx]
    damage = et.blast_damage[dmg_idx]
    is_lethal_kind = (
        (world.ordnance_kind == ORD_FRAG)
        | (world.ordnance_kind == ORD_INCENDIARY)
        | (world.ordnance_kind == ORD_C4)
        | (world.ordnance_kind == ORD_ROCKET)
        | (world.ordnance_kind == ORD_GL_40MM)
    )
    dist_sq = point_to_aabb_dist_sq(world.ordnance_pos[:, :, None, :], brk_bounds[:, None, :, :])
    dist = jnp.sqrt(jnp.maximum(dist_sq, jnp.float32(0.0)))
    rad_bc = radius[:, :, None]
    in_radius = dist <= rad_bc
    falloff = jnp.clip(
        jnp.float32(1.0) - dist / jnp.maximum(rad_bc, jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    hit = detonating[:, :, None] & is_lethal_kind[:, :, None] & brk_intact[:, None, :] & in_radius
    return jnp.sum(jnp.where(hit, damage[:, :, None] * falloff, jnp.float32(0.0)), axis=1).astype(jnp.float32)


def _compute_fire_dot(
    agents: AgentState,
    world: WorldDynamicState,
    et: ExplosivesTables,
    dt: float,
) -> jax.Array:
    """Compute fire damage-over-time for living agents standing inside active fire clouds."""
    delta = agents.pos[:, None, :, :] - world.fire_pos[:, :, None, :]  # [B, K_fir, A, 3]
    dist = jnp.linalg.norm(delta, axis=-1)  # [B, K_fir, A]
    target_alive = (agents.active_mask & agents.alive)[:, None, :]
    in_fire = world.fire_active[:, :, None] & target_alive & (dist <= et.fire_radius)
    falloff = jnp.clip(
        jnp.float32(1.0) - dist / jnp.maximum(et.fire_radius, jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    tick_dmg = et.fire_dps * jnp.float32(dt) * falloff
    return jnp.sum(jnp.where(in_fire, tick_dmg, jnp.float32(0.0)), axis=1)


def _attribute_blast_damage_and_kills(
    owner_dmg_aa: jax.Array,
    agents: AgentState,
    died: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Split per-owner blast damage and lethal blasts into enemy-only vs friendly-fire tallies."""
    num_agents = int(agents.alive.shape[1])
    agent_idx = jnp.arange(num_agents, dtype=jnp.int32)
    not_self_aa = agent_idx[None, :, None] != agent_idx[None, None, :]
    same_team_aa = (
        not_self_aa & (agents.team[:, :, None] == agents.team[:, None, :]) & (agents.team[:, :, None] != TEAM_NONE)
    )
    enemy_pair_aa = (
        not_self_aa
        & (agents.team[:, :, None] != agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
    )
    non_self_dmg_aa = jnp.where(not_self_aa, owner_dmg_aa, jnp.float32(0.0))
    blast_damage_dealt = jnp.sum(jnp.where(enemy_pair_aa, owner_dmg_aa, jnp.float32(0.0)), axis=2)
    blast_team_damage = jnp.sum(jnp.where(same_team_aa, owner_dmg_aa, jnp.float32(0.0)), axis=2)
    best_killer = jnp.argmax(non_self_dmg_aa, axis=1)
    has_killer = died & (jnp.max(non_self_dmg_aa, axis=1) > jnp.float32(0.0))
    killer_mask = has_killer[:, None, :] & (agent_idx[None, :, None] == best_killer[:, None, :])
    blast_kills = jnp.sum((killer_mask & enemy_pair_aa).astype(jnp.int32), axis=2)
    blast_team_kills = jnp.sum((killer_mask & same_team_aa).astype(jnp.int32), axis=2)
    return blast_damage_dealt, blast_team_damage, blast_kills, blast_team_kills


def _resolve_unarmed_direct_hits(
    agents: AgentState,
    world: WorldDynamicState,
    *,
    unarmed_body_hit: jax.Array,
    body_hit_agent: jax.Array,
    body_hit_speed: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute speed-scaled impact damage on enemies hit by unarmed 40mm rounds (0 on teammates)."""
    batch_size, num_agents = agents.alive.shape
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    owner_i32 = world.ordnance_owner.astype(jnp.int32)
    valid_owner = (owner_i32 >= 0) & (owner_i32 < num_agents)
    safe_owner = jnp.clip(owner_i32, 0, num_agents - 1)
    owner_team = jnp.where(valid_owner, agents.team[b_idx, safe_owner], jnp.int8(TEAM_NONE))

    safe_target = jnp.clip(body_hit_agent, 0, num_agents - 1)
    target_team = agents.team[b_idx, safe_target]
    target_alive = agents.active_mask[b_idx, safe_target] & agents.alive[b_idx, safe_target]
    is_enemy = (
        valid_owner
        & target_alive
        & (safe_owner != safe_target)
        & (owner_team != target_team)
        & (owner_team != TEAM_NONE)
        & (target_team != TEAM_NONE)
    )
    raw_dmg = jnp.interp(
        body_hit_speed,
        jnp.asarray(_DIRECT_HIT_SPEEDS, dtype=jnp.float32),
        jnp.asarray(_DIRECT_HIT_DAMAGES, dtype=jnp.float32),
    ).astype(jnp.float32)
    slot_dmg = jnp.where(unarmed_body_hit & is_enemy, raw_dmg, jnp.float32(0.0))

    agent_idx = jnp.arange(num_agents, dtype=jnp.int32)
    target_oh = (safe_target[:, :, None] == agent_idx[None, None, :]).astype(jnp.float32)
    owner_oh = (valid_owner[:, :, None] & (safe_owner[:, :, None] == agent_idx[None, None, :])).astype(jnp.float32)
    direct_dmg = jnp.einsum("bk,bka->ba", slot_dmg, target_oh).astype(jnp.float32)
    direct_owner_dmg_aa = jnp.einsum("bk,bko,bka->boa", slot_dmg, owner_oh, target_oh).astype(jnp.float32)
    return direct_dmg, direct_owner_dmg_aa


def _is_impact_incendiary(
    world: WorldDynamicState,
    et: ExplosivesTables,
) -> jax.Array:
    """Return ``bool[B, K_ord]`` True for impact-detonating incendiary projectiles (e.g. Molotov)."""
    is_incendiary = world.ordnance_kind == ORD_INCENDIARY
    if not et.incendiary_impact_detonate:
        return jnp.zeros_like(is_incendiary)
    return is_incendiary & world.ordnance_impact_detonate


def _is_impact_frag(world: WorldDynamicState) -> jax.Array:
    """Return ``bool[B, K_ord]`` True for impact-detonating frag grenades (e.g. M26A2)."""
    return (world.ordnance_kind == ORD_FRAG) & world.ordnance_impact_detonate


def _compute_fuse_and_arming(
    world: WorldDynamicState,
    et: ExplosivesTables,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ticked fuses, prior flight ticks, and impact-sticking masks for active ordnance."""
    is_c4 = world.ordnance_kind == ORD_C4
    is_rocket = world.ordnance_kind == ORD_ROCKET
    is_molotov = _is_impact_incendiary(world, et)
    is_impact_frag = _is_impact_frag(world)
    is_gl_he = world.ordnance_kind == ORD_GL_40MM
    is_gl_smoke = world.ordnance_kind == ORD_GL_40MM_SMOKE
    no_air_fuse = is_c4 | is_molotov
    fuse_ticked = jnp.where(
        world.ordnance_active & ~no_air_fuse,
        jnp.maximum(world.ordnance_fuse - jnp.int16(1), jnp.int16(0)),
        world.ordnance_fuse,
    )
    fuse_max_idx = max(int(et.fuse_ticks.shape[0]) - 1, 0)
    initial_fuse = et.fuse_ticks[jnp.clip(world.ordnance_kind.astype(jnp.int32), 0, fuse_max_idx)]
    prior_ticks = jnp.maximum(initial_fuse - world.ordnance_fuse, jnp.int16(0)).astype(jnp.int16)
    stick_on_impact = is_c4 | is_rocket | is_gl_he | is_gl_smoke | is_molotov | is_impact_frag
    return fuse_ticked, prior_ticks, stick_on_impact


def _compute_detonation_masks(
    agents: AgentState,
    world: WorldDynamicState,
    action: OrdnanceAction,
    *,
    fuse_ticked: jax.Array,
    impact_flight_ticks: jax.Array,
    impact_dist: jax.Array,
    any_impact: jax.Array,
    et: ExplosivesTables,
    force_detonate: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(detonating, deactivating, gl_unarmed_impact)`` masks for all active ordnance slots."""
    batch_size, num_agents = agents.alive.shape
    active = world.ordnance_active
    is_c4 = world.ordnance_kind == ORD_C4
    is_rocket = world.ordnance_kind == ORD_ROCKET
    is_molotov = _is_impact_incendiary(world, et)
    is_impact_frag = _is_impact_frag(world)
    is_gl_he = world.ordnance_kind == ORD_GL_40MM
    is_gl_smoke = world.ordnance_kind == ORD_GL_40MM_SMOKE

    if et.gl_arming_ticks is not None:
        gl_arming_ticks = jnp.asarray(et.gl_arming_ticks, dtype=jnp.float32)
        gl_he_armed = impact_flight_ticks >= (gl_arming_ticks - jnp.float32(1e-4))
    else:
        gl_arming_dist = (
            jnp.float32(DEFAULT_GL_ARMING_DISTANCE)
            if et.gl_arming_distance is None
            else jnp.asarray(et.gl_arming_distance, dtype=jnp.float32)
        )
        gl_he_armed = impact_dist >= (gl_arming_dist - jnp.float32(1e-3))
    gl_smoke_arming_ticks = (
        jnp.float32(DEFAULT_GL_SMOKE_ARMING_TICKS)
        if et.gl_smoke_arming_ticks is None
        else jnp.asarray(et.gl_smoke_arming_ticks, dtype=jnp.float32)
    )
    gl_smoke_armed = impact_flight_ticks >= (gl_smoke_arming_ticks - jnp.float32(1e-4))

    no_air_fuse = is_c4 | is_molotov
    fuse_det = active & ~no_air_fuse & ~is_rocket & ~is_gl_he & ~is_gl_smoke & (fuse_ticked <= 0)
    incendiary_impact_det = active & is_molotov & any_impact
    impact_frag_det = active & is_impact_frag & any_impact
    rocket_det = active & is_rocket & (any_impact | (fuse_ticked <= 0))
    gl_he_det = active & is_gl_he & gl_he_armed & (any_impact | (fuse_ticked <= 0))
    gl_he_dud = active & is_gl_he & (~gl_he_armed) & (any_impact | (fuse_ticked <= 0))
    gl_smoke_det = active & is_gl_smoke & gl_smoke_armed & (any_impact | (fuse_ticked <= 0))
    gl_smoke_dud = active & is_gl_smoke & (~gl_smoke_armed) & (any_impact | (fuse_ticked <= 0))

    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    owner_i32 = world.ordnance_owner.astype(jnp.int32)
    valid_owner = (owner_i32 >= 0) & (owner_i32 < num_agents)
    safe_owner = jnp.clip(owner_i32, 0, num_agents - 1)
    can_trigger = agents.active_mask & agents.alive & action.detonate_c4
    c4_det = active & is_c4 & valid_owner & can_trigger[b_idx, safe_owner]

    detonating = fuse_det | incendiary_impact_det | impact_frag_det | rocket_det | gl_he_det | gl_smoke_det | c4_det
    if force_detonate is not None:
        detonating = detonating | (active & force_detonate)
    gl_unarmed_dud = gl_he_dud | gl_smoke_dud
    return detonating, detonating | gl_unarmed_dud, gl_unarmed_dud & any_impact


def _consume_ordnance_stocks(
    agents: AgentState,
    pickups: PickupState | None,
    *,
    agent_threw: jax.Array,
    throw_kind: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, PickupState | None]:
    """Decrement carried frag, per-kind ordnance, underbarrel, and pickup stocks for newly deployed items."""
    deployed_kind = jnp.where(agent_threw, throw_kind.astype(jnp.int8), jnp.int8(ORD_NONE))
    threw_frag = deployed_kind == jnp.int8(ORD_FRAG)
    new_frag_stock = jnp.where(
        threw_frag,
        jnp.maximum(agents.frag_stock - jnp.int16(1), jnp.int16(0)),
        agents.frag_stock,
    ).astype(jnp.int16)
    ub_ord = underbarrel_ordnance_kind(agents.weapon.underbarrel_kind)
    used_ub = (
        agent_threw
        & (ub_ord > jnp.int8(ORD_NONE))
        & (ub_ord == deployed_kind)
        & (agents.weapon.underbarrel_ammo > jnp.int16(0))
    )
    new_ub_ammo = jnp.where(
        used_ub,
        jnp.maximum(agents.weapon.underbarrel_ammo - jnp.int16(1), jnp.int16(0)),
        agents.weapon.underbarrel_ammo,
    ).astype(jnp.int16)
    safe_dep = jnp.clip(deployed_kind.astype(jnp.int32), 0, NUM_ORD_KINDS - 1)
    decr_oh = jax.nn.one_hot(safe_dep, NUM_ORD_KINDS, dtype=jnp.int16)
    decr_mask = (agent_threw & (~used_ub))[..., None]
    decr_delta = jnp.where(decr_mask, decr_oh, jnp.int16(0))
    new_ord_stock = jnp.maximum(agents.ordnance_stock.astype(jnp.int16) - decr_delta, jnp.int16(0)).astype(jnp.int16)
    new_ord_stock = new_ord_stock.at[..., ORD_FRAG].set(
        jnp.where(threw_frag, jnp.minimum(new_ord_stock[..., ORD_FRAG], new_frag_stock), new_ord_stock[..., ORD_FRAG])
    )
    new_pickups: PickupState | None = pickups
    if pickups is not None:
        next_gstock = jnp.maximum(pickups.grenade_stock.astype(jnp.int16) - decr_delta, jnp.int16(0)).astype(jnp.int16)
        next_gstock = next_gstock.at[..., ORD_FRAG].set(
            jnp.where(threw_frag, jnp.minimum(next_gstock[..., ORD_FRAG], new_frag_stock), next_gstock[..., ORD_FRAG])
        )
        new_pickups = pickups._replace(grenade_stock=next_gstock)
    return deployed_kind, new_frag_stock, new_ord_stock, new_ub_ammo, new_pickups


def _ordnance_busy_seconds(
    deployed_kind: jax.Array,
    agent_team: jax.Array,
    attacking_team: jax.Array,
    remaining_stock: jax.Array,
) -> jax.Array:
    """Return per-agent hands-busy duration (seconds) for the ordnance kind deployed this tick."""
    is_rocket = deployed_kind == jnp.int8(ORD_ROCKET)
    is_at4 = is_rocket & (agent_team == attacking_team)
    is_rpg = is_rocket & (agent_team != attacking_team)
    is_gl = (deployed_kind == jnp.int8(ORD_GL_40MM)) | (deployed_kind == jnp.int8(ORD_GL_40MM_SMOKE))
    safe_kind = jnp.clip(deployed_kind.astype(jnp.int32), 0, NUM_ORD_KINDS - 1)
    rem_for_kind = jnp.take_along_axis(remaining_stock, safe_kind[..., None], axis=-1)[..., 0]
    has_reload = rem_for_kind > jnp.int16(0)
    rpg_busy = jnp.where(
        has_reload,
        jnp.float32(DEFAULT_RPG_RELOAD_BUSY_SECONDS),
        jnp.float32(DEFAULT_RPG_BUSY_SECONDS),
    )
    gl_busy = jnp.where(
        has_reload,
        jnp.float32(DEFAULT_GL_RELOAD_BUSY_SECONDS),
        jnp.float32(DEFAULT_GL_BUSY_SECONDS),
    )
    return jnp.where(
        is_at4,
        jnp.float32(DEFAULT_AT4_BUSY_SECONDS),
        jnp.where(
            is_rpg,
            rpg_busy,
            jnp.where(is_gl, gl_busy, jnp.float32(DEFAULT_THROW_BUSY_SECONDS)),
        ),
    ).astype(jnp.float32)


def _advance_ballistics_maybe_short_circuit(
    world_spawned: WorldDynamicState,
    et: ExplosivesTables,
    dt: float,
    substeps: int,
    *,
    agents: AgentState,
    just_spawned: jax.Array,
    prior_ticks: jax.Array,
    stick_on_impact: jax.Array,
    tables: SimStaticTables,
    att_team: jax.Array,
) -> tuple[WorldDynamicState, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Run ``_advance_ballistics``, short-circuiting via ``lax.cond`` on BVH maps when no projectile is active."""
    batch_size = int(world_spawned.ordnance_active.shape[0])
    brk_bounds: jax.Array | None = None
    brk_window_intact: jax.Array | None = None
    if tables.breakable_bounds is not None:
        brk_bounds, brk_kind, brk_intact = active_breakable_blocks(world_spawned, tables, batch_size)
        brk_window_intact = brk_intact & (brk_kind == jnp.int8(BREAKABLE_WINDOW))

    def _run() -> tuple[
        WorldDynamicState, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None
    ]:
        return _advance_ballistics(
            world_spawned,
            et,
            dt,
            substeps,
            agents=agents,
            just_spawned=just_spawned,
            prior_ticks=prior_ticks,
            stick_on_impact=stick_on_impact,
            hull_grid=tables.hull_grid,
            hull_sdf_stand=tables.hull_sdf_stand,
            sight_bvh=tables.sight_bvh,
            attacking_team=att_team,
            brk_bounds=brk_bounds,
            brk_window_intact=brk_window_intact,
        )

    has_bvh = tables.sight_bvh is not None and int(tables.sight_bvh.bmin.shape[0]) > 0
    if not has_bvh:
        return _run()

    def _skip() -> tuple[
        WorldDynamicState, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None
    ]:
        ord_shape = world_spawned.ordnance_active.shape
        return (
            world_spawned,
            jnp.zeros(ord_shape, dtype=jnp.bool_),
            prior_ticks.astype(jnp.float32) + jnp.float32(1.0),
            jnp.zeros(ord_shape, dtype=jnp.float32),
            jnp.zeros(ord_shape, dtype=jnp.bool_),
            jnp.zeros(ord_shape, dtype=jnp.int32),
            jnp.zeros(ord_shape, dtype=jnp.float32),
            None if brk_window_intact is None else jnp.zeros_like(brk_window_intact),
        )

    return jax.lax.cond(jnp.any(world_spawned.ordnance_active), _run, _skip)


def _update_perception_effects(
    perception: PerceptionState,
    *,
    blind_add: jax.Array,
    deaf_add: jax.Array,
    deaf_scale: jax.Array,
    deaf_event: jax.Array,
    supp_add: jax.Array,
    blast_hit_any: jax.Array,
    flash_hit_any: jax.Array,
    dt: float,
    decay_timers: bool,
) -> PerceptionState:
    """Apply flash/blast blindness, deafness, suppression, and hold-timer updates."""
    if decay_timers:
        blind_base = jnp.maximum(perception.blind_ticks - jnp.int16(1), jnp.int16(0))
        deaf_base = jnp.maximum(perception.deaf_ticks - jnp.int16(1), jnp.int16(0))
    else:
        blind_base = perception.blind_ticks
        deaf_base = perception.deaf_ticks
    next_deaf_ticks = jnp.where(deaf_event, jnp.maximum(deaf_base, deaf_add), deaf_base).astype(jnp.int16)
    next_deaf_scale = jnp.where(deaf_event, deaf_scale, perception.deaf_hearing_scale).astype(jnp.float32)
    blind_sec = blind_add.astype(jnp.float32) * jnp.float32(dt)
    flash_hold_sec = jnp.clip(
        jnp.maximum(jnp.float32(FLASH_HOLD), blind_sec),
        jnp.float32(0.0),
        jnp.float32(FLASH_MAX_SUPPRESSION_HOLD_SECONDS),
    )
    next_hold = jnp.where(
        blast_hit_any,
        jnp.maximum(perception.suppression_hold_timer, jnp.float32(HOLD_SECONDS)),
        perception.suppression_hold_timer,
    )
    next_hold = jnp.where(flash_hit_any, jnp.maximum(next_hold, flash_hold_sec), next_hold).astype(jnp.float32)
    return perception._replace(
        blind_ticks=(blind_base + blind_add).astype(jnp.int16),
        deaf_ticks=next_deaf_ticks,
        suppression=jnp.minimum(perception.suppression + supp_add, jnp.float32(MAX_LEVEL)),
        suppression_hold_timer=next_hold,
        deaf_hearing_scale=next_deaf_scale,
    )


def _apply_damage_stamina_drop(
    agents: AgentState,
    damage: jax.Array,
    *,
    enable_stamina: bool,
) -> jax.Array:
    """Return stamina after deducting ``DAMAGE_TAKE_FRAC * damage`` for active alive agents."""
    if not enable_stamina:
        return agents.stamina
    loss = jnp.where(
        agents.active_mask & agents.alive,
        jnp.maximum(damage, jnp.float32(0.0)) * jnp.float32(DAMAGE_TAKE_FRAC),
        jnp.float32(0.0),
    )
    return jnp.maximum(agents.stamina - loss, jnp.float32(0.0)).astype(jnp.float32)


def _run_fused_explosives_step(  # noqa: PLR0917
    key: jax.Array,
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    action: OrdnanceAction,
    et: ExplosivesTables,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    use_cuda_ffi: bool,
    decay_timers: bool,
    stage_idx: jax.Array | None,
    attacking_team: int | None,
    pickups: PickupState | None,
    enforce_all_stocks: bool,
    pallas_interpret: bool,
) -> ExplosivesStepOut:
    fused_out = (
        step_explosives_cuda(
            key,
            agents,
            perception,
            world,
            action,
            et,
            tables,
            config,
            decay_timers=decay_timers,
            stage_idx=stage_idx,
            attacking_team=attacking_team,
            pickups=pickups,
            enforce_all_stocks=enforce_all_stocks,
        )
        if use_cuda_ffi
        else step_explosives_pallas(
            key,
            agents,
            perception,
            world,
            action,
            et,
            tables,
            config,
            decay_timers=decay_timers,
            stage_idx=stage_idx,
            attacking_team=attacking_team,
            pickups=pickups,
            enforce_all_stocks=enforce_all_stocks,
            interpret=pallas_interpret,
        )
    )
    (
        new_agents,
        new_perception,
        new_world,
        total_blast_dmg,
        cache_dmg,
        blast_damage_dealt,
        blast_team_damage,
        blast_kills,
        blast_team_kills,
        brk_blast_dmg,
        new_pickups,
        deployed_kind,
    ) = fused_out
    new_stamina = _apply_damage_stamina_drop(
        agents._replace(stamina=new_agents.stamina),
        total_blast_dmg,
        enable_stamina=config.enable_stamina,
    )
    return ExplosivesStepOut(
        agents=new_agents._replace(stamina=new_stamina),
        perception=new_perception,
        world=new_world,
        blast_damage=total_blast_dmg,
        cache_damage=cache_dmg,
        damage_dealt=blast_damage_dealt,
        team_damage=blast_team_damage,
        kills=blast_kills,
        team_kills=blast_team_kills,
        breakable_damage=brk_blast_dmg,
        pickups=new_pickups,
        deployed_kind=deployed_kind,
    )


def step_explosives(  # noqa: PLR0917
    key: jax.Array,
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    action: OrdnanceAction,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decay_timers: bool = True,
    stage_idx: jax.Array | None = None,
    attacking_team: int | None = None,
    pickups: PickupState | None = None,
    enforce_all_stocks: bool = False,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> ExplosivesStepOut:
    """Advance ordnance pools, clouds, blasts, flashes, and fire DoT for one tick.

    Dispatches to fused Pallas-Triton GPU kernels with per-block early-out automatically
    on GPU backends (or when ``use_pallas=True`` / ``pallas_interpret=True``), and falls
    back to the pure-JAX reference implementation on CPU or when ``use_pallas=False``.
    """
    batch_size, num_agents = agents.alive.shape
    if not config.enable_explosives:
        return ExplosivesStepOut(
            agents=agents,
            perception=perception,
            world=world,
            blast_damage=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            cache_damage=jnp.zeros((batch_size,), dtype=jnp.float32),
            damage_dealt=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            team_damage=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            kills=jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
            team_kills=jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
            pickups=pickups,
            deployed_kind=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        )

    et = _resolve_tables(tables)
    k_brk_eff = int(tables.breakable_bounds.shape[-2]) if tables.breakable_bounds is not None else 0
    use_cuda_ffi = (
        use_pallas is None
        and not pallas_interpret
        and (not bool(jax.config.jax_disable_jit))
        and cuda_ffi_available()
        and cuda_explosives_supports_shapes(num_agents, int(world.ordnance_active.shape[1]), k_brk_eff)
    )
    if use_cuda_ffi or resolve_explosives_use_pallas(use_pallas=use_pallas, pallas_interpret=pallas_interpret):
        return _run_fused_explosives_step(
            key,
            agents,
            perception,
            world,
            action,
            et,
            tables,
            config,
            use_cuda_ffi=use_cuda_ffi,
            decay_timers=decay_timers,
            stage_idx=stage_idx,
            attacking_team=attacking_team,
            pickups=pickups,
            enforce_all_stocks=enforce_all_stocks,
            pallas_interpret=pallas_interpret,
        )

    substeps = config.max_bounce_substeps
    k_spawn, k_flight = jax.random.split(key)

    # 1. Advance hold-to-cook state and spawn thrown/dropped/launched ordnance into free pool slots.
    (
        world_spawned,
        agent_threw,
        just_spawned,
        slot_force_detonate,
        spawn_kind_per_agent,
        start_busy_mask,
        new_cooking_kind,
        new_cooking_hold,
        new_cooking_underhand,
    ) = _spawn_ordnance(
        k_spawn, world, agents, action, et, dt=config.dt, pickups=pickups, enforce_all_stocks=enforce_all_stocks
    )

    # 2. Precompute fuse countdown, prior flight ticks, impact-sticking mask, and periodic rocket wobble.
    fuse_ticked, prior_ticks, stick_on_impact = _compute_fuse_and_arming(world_spawned, et)
    wobble_period = max(1, round(ROCKET_WOBBLE_INTERVAL_SECONDS / float(config.dt)))
    rocket_wobble_mask = (
        world_spawned.ordnance_active
        & (world_spawned.ordnance_kind == ORD_ROCKET)
        & (~just_spawned)
        & (prior_ticks > jnp.int16(0))
        & ((prior_ticks % jnp.int16(wobble_period)) == jnp.int16(0))
    )
    world_spawned = world_spawned._replace(
        ordnance_vel=_apply_rocket_wobble(k_flight, world_spawned.ordnance_vel, rocket_wobble_mask, et)
    )

    # 3. Bounded static-unroll ballistic integration, glass penetration, body collision, and bounce damping.
    att_team = et.attacking_team if attacking_team is None else jnp.asarray(attacking_team, dtype=jnp.int8)
    (
        world_moved,
        any_impact,
        impact_flight_ticks,
        impact_dist,
        any_body_hit,
        body_hit_agent,
        body_hit_speed,
        broken_windows,
    ) = _advance_ballistics_maybe_short_circuit(
        world_spawned,
        et,
        config.dt,
        substeps,
        agents=agents,
        just_spawned=just_spawned,
        prior_ticks=prior_ticks,
        stick_on_impact=stick_on_impact,
        tables=tables,
        att_team=att_team,
    )

    # 4. Fuse, impact, arming-distance, and manual C4 detonation resolution.
    detonating, deactivating, gl_unarmed_impact = _compute_detonation_masks(
        agents,
        world_moved,
        action,
        fuse_ticked=fuse_ticked,
        impact_flight_ticks=impact_flight_ticks,
        impact_dist=impact_dist,
        any_impact=any_impact,
        et=et,
        force_detonate=slot_force_detonate,
    )

    # 5. Dense masked (B, K_ord, A) blast, direct-hit, flash, suppression, cache, and breakable damage.
    (
        ord_blast_dmg,
        owner_dmg_aa,
        blind_add,
        deaf_add,
        deaf_scale,
        deaf_event,
        supp_add,
        blast_hit_any,
        flash_hit_any,
        cache_dmg,
    ) = _resolve_detonations(
        agents,
        perception,
        world_moved,
        detonating,
        et=et,
        tables=tables,
        dt=config.dt,
        stage_idx=stage_idx,
        attacking_team=att_team,
    )
    is_hand_grenade_non_c4 = (
        (world_moved.ordnance_kind == ORD_FRAG)
        | (world_moved.ordnance_kind == ORD_SMOKE)
        | (world_moved.ordnance_kind == ORD_FLASH)
        | (world_moved.ordnance_kind == ORD_INCENDIARY)
    )
    direct_dmg, direct_owner_dmg_aa = _resolve_unarmed_direct_hits(
        agents,
        world_moved,
        unarmed_body_hit=(gl_unarmed_impact | is_hand_grenade_non_c4) & any_body_hit,
        body_hit_agent=body_hit_agent,
        body_hit_speed=body_hit_speed,
    )
    ord_blast_dmg = ord_blast_dmg + direct_dmg
    owner_dmg_aa = owner_dmg_aa + direct_owner_dmg_aa
    brk_blast_dmg = _resolve_breakable_blast_damage(
        world_moved,
        detonating,
        et=et,
        tables=tables,
    )
    if brk_blast_dmg is not None and broken_windows is not None:
        glass_shatter_dmg = jnp.where(
            broken_windows,
            jnp.maximum(world_moved.breakable_hp.astype(jnp.float32), jnp.float32(DEFAULT_BREAKABLE_WINDOW_HP)),
            jnp.float32(0.0),
        )
        brk_blast_dmg = (brk_blast_dmg + glass_shatter_dmg).astype(jnp.float32)

    # 6. Decay existing smoke/fire clouds and spawn new ones from detonations.
    smoke_active, smoke_pos, smoke_ttl = _spawn_clouds(
        world_moved.smoke_active,
        world_moved.smoke_pos,
        world_moved.smoke_ttl,
        spawn_mask=detonating
        & ((world_moved.ordnance_kind == ORD_SMOKE) | (world_moved.ordnance_kind == ORD_GL_40MM_SMOKE)),
        spawn_pos=world_moved.ordnance_pos,
        new_ttl=et.smoke_ttl_ticks,
    )
    fire_active, fire_pos, fire_ttl = _spawn_clouds(
        world_moved.fire_active,
        world_moved.fire_pos,
        world_moved.fire_ttl,
        spawn_mask=detonating & (world_moved.ordnance_kind == ORD_INCENDIARY),
        spawn_pos=world_moved.ordnance_pos,
        new_ttl=et.fire_ttl_ticks,
    )

    new_world = world_moved._replace(
        ordnance_active=world_moved.ordnance_active & ~deactivating,
        ordnance_fuse=jnp.where(deactivating, jnp.int16(0), fuse_ticked),
        ordnance_impact_detonate=world_moved.ordnance_impact_detonate & ~deactivating,
        smoke_active=smoke_active,
        smoke_pos=smoke_pos,
        smoke_ttl=smoke_ttl,
        fire_active=fire_active,
        fire_pos=fire_pos,
        fire_ttl=fire_ttl,
    )

    # 6. Fire DoT on agents standing inside active fire clouds.
    fire_dmg = _compute_fire_dot(agents, new_world, et, config.dt)
    total_blast_dmg = ord_blast_dmg + fire_dmg

    new_health = jnp.where(
        agents.active_mask & agents.alive,
        jnp.clip(agents.health - total_blast_dmg, jnp.float32(0.0), jnp.float32(FULL_HEALTH)),
        jnp.where(agents.active_mask, agents.health, jnp.float32(0.0)),
    )
    new_alive = agents.alive & (new_health > jnp.float32(0.0))
    died = agents.active_mask & agents.alive & (~new_alive)
    blast_damage_dealt, blast_team_damage, blast_kills, blast_team_kills = _attribute_blast_damage_and_kills(
        owner_dmg_aa,
        agents,
        died,
    )
    deployed_kind, new_frag_stock, new_ord_stock, new_ub_ammo, new_pickups = _consume_ordnance_stocks(
        agents,
        pickups,
        agent_threw=agent_threw,
        throw_kind=spawn_kind_per_agent,
    )
    post_agents_stock = agent_ordnance_stock(
        agents._replace(
            frag_stock=new_frag_stock,
            ordnance_stock=new_ord_stock,
            weapon=agents.weapon._replace(underbarrel_ammo=new_ub_ammo),
        ),
        new_pickups,
    )
    throw_busy_sec = _ordnance_busy_seconds(deployed_kind, agents.team, att_team, post_agents_stock)
    raw_decayed_busy = agents.throw_busy_timer - jnp.float32(config.dt)
    decayed_busy = jnp.where(raw_decayed_busy <= jnp.float32(1e-4), jnp.float32(0.0), raw_decayed_busy)
    new_throw_busy = jnp.where(
        new_alive,
        jnp.where(agent_threw & start_busy_mask, throw_busy_sec, decayed_busy),
        jnp.float32(0.0),
    ).astype(jnp.float32)
    new_stamina = _apply_damage_stamina_drop(
        agents,
        total_blast_dmg,
        enable_stamina=config.enable_stamina,
    )
    new_agents = agents._replace(
        health=new_health,
        alive=new_alive,
        stamina=new_stamina,
        weapon=agents.weapon._replace(underbarrel_ammo=new_ub_ammo),
        frag_stock=new_frag_stock,
        ordnance_stock=new_ord_stock,
        throw_busy_timer=new_throw_busy,
        cooking_kind=new_cooking_kind,
        cooking_hold_ticks=new_cooking_hold,
        cooking_underhand=new_cooking_underhand,
    )

    # Decay existing flash timers when running standalone, and apply new flash/blast hits.
    new_perception = _update_perception_effects(
        perception,
        blind_add=blind_add,
        deaf_add=deaf_add,
        deaf_scale=deaf_scale,
        deaf_event=deaf_event,
        supp_add=supp_add,
        blast_hit_any=blast_hit_any,
        flash_hit_any=flash_hit_any,
        dt=config.dt,
        decay_timers=decay_timers,
    )

    return ExplosivesStepOut(
        agents=new_agents,
        perception=new_perception,
        world=new_world,
        blast_damage=total_blast_dmg,
        cache_damage=cache_dmg,
        damage_dealt=blast_damage_dealt,
        team_damage=blast_team_damage,
        kills=blast_kills,
        team_kills=blast_team_kills,
        breakable_damage=brk_blast_dmg,
        pickups=new_pickups,
        deployed_kind=deployed_kind,
    )


__all__ = [
    "C4_DETONATE_MAX_RANGE",
    "COOK_EQUIP_SECONDS",
    "COOK_FUSE_START_SECONDS",
    "DEFAULT_AT4_BUSY_SECONDS",
    "DEFAULT_C4_THROW_SPEED",
    "DEFAULT_FRICTION",
    "DEFAULT_GL_ARMING_DISTANCE",
    "DEFAULT_GL_ARMING_TICKS",
    "DEFAULT_GL_BUSY_SECONDS",
    "DEFAULT_GL_DRAG",
    "DEFAULT_GL_GRAVITY",
    "DEFAULT_GL_LAUNCH_SPEED",
    "DEFAULT_GL_RELOAD_BUSY_SECONDS",
    "DEFAULT_GL_SMOKE_ARMING_TICKS",
    "DEFAULT_GRAVITY",
    "DEFAULT_RESTITUTION",
    "DEFAULT_ROCKET_ACCEL",
    "DEFAULT_ROCKET_DISPERSION_DEG",
    "DEFAULT_ROCKET_MAX_SPEED",
    "DEFAULT_ROCKET_START_SPEED",
    "DEFAULT_RPG_BUSY_SECONDS",
    "DEFAULT_RPG_MAX_SPEED",
    "DEFAULT_RPG_RELOAD_BUSY_SECONDS",
    "DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE",
    "DEFAULT_SUPPRESSION_RESISTANCE",
    "DEFAULT_THROW_BUSY_SECONDS",
    "DEFAULT_THROW_SPEED",
    "FLASH_MAX_SUPPRESSION_HOLD_SECONDS",
    "GRENADE_ENEMY_REBOUND_SPEED_SCALE",
    "GRENADE_GLASS_SPEED_SCALE",
    "GRENADE_TEAMMATE_REBOUND_SPEED_SCALE",
    "MOLOTOV_UNDERHAND_EARLIEST_RELEASE_SECONDS",
    "NUM_L1_UTILITY_CHOICES",
    "NUM_ORD_KINDS",
    "ORD_C4",
    "ORD_DETONATE_C4",
    "ORD_FLASH",
    "ORD_FRAG",
    "ORD_GL_40MM",
    "ORD_GL_40MM_SMOKE",
    "ORD_INCENDIARY",
    "ORD_NONE",
    "ORD_ROCKET",
    "ORD_SMOKE",
    "OVERHAND_EARLIEST_RELEASE_SECONDS",
    "PRONE_C4_THROW_SPEED",
    "PRONE_THROW_SPEED",
    "ROCKET_WOBBLE_INTERVAL_SECONDS",
    "UNDERHAND_C4_THROW_SPEED",
    "UNDERHAND_C4_UP_VEL",
    "UNDERHAND_EARLIEST_RELEASE_SECONDS",
    "UNDERHAND_THROW_SPEED",
    "UNDERHAND_UP_VEL",
    "ExplosivesStepOut",
    "ExplosivesTables",
    "KitFragTable",
    "OrdnanceAction",
    "agent_ordnance_stock",
    "cooking_remaining_fuse_ticks",
    "default_explosives_tables",
    "default_kit_frag_table",
    "has_active_own_c4",
    "is_cookable_ordnance_kind",
    "kit_frag_table_for_classes",
    "l1_utility_action_mask",
    "latch_ordered_utility_kind",
    "make_ordnance_action",
    "ordnance_action_mask",
    "sample_kit_frag_stock",
    "squad_incendiary_impact_detonate",
    "step_explosives",
    "theater_item_impact_detonate",
    "underbarrel_ordnance_kind",
    "view_throw_velocity",
]
