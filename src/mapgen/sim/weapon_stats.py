"""The weapon stat table of the server's theater, and the stat vector a network reads for a configured weapon.

`table` reads a theater (``mapgen.build.theater``: the weapons, ammo, weapon upgrades and gear, with the
``#base`` files and the ``import`` chains merged as the engine does) into a document of numbers and names only.
It holds no other theater text, so it may be committed (principle 1). ``python -m mapgen.sim.weapon_stats
<theater path> [<out>]`` rewrites `TABLE_FILE` and the weapon slots (`mapgen.sim.weapon_slots.SLOTS_FILE`) from a
theater path (the server's TUG theater; see ``docs/design/game-mechanics.md``, "Weapon stat vector"). With ``<out>`` the
slots go next to it, as ``<out>_slots.json``. The same theater gives byte-identical output.

`vector` is the one path from a table to a network input. It describes the gun the simulator plays, built by the
simulator's own code: the `mapgen.sim.guns.Gun` row of `mapgen.sim.kits.kit_guns` (a stand-in's reload and rack times
filled in field by field), the reload, draw, holster and bolt rates of its upgrades through
`mapgen.sim.guns.with_rates`, and the recoil and spread through `mapgen.sim.level0recoil.table_of` of `fitted_values`.
`configure` is the one place that applies upgrades to a gun: the magazine, ammo, optic, spread, recoil, rates, weight
and abilities (silencer, flashlight, laser) of all of them. ``attach_weapon`` names the underbarrel weapon
(`Configured.underbarrel`). The free-aim and sway keys of an upgrade act only in a player's own client and are not
played. An upgrade with none of the played keys is a no-op. A value is in the vector only when the simulator uses it.
The mechanic-descriptor blocks (`DESCRIPTOR_BLOCKS`) hold a place in the layout and stay 0 until the simulator plays
their mechanic. Burst fire is played: ``cycling_burst`` is a flag, and the rounds of a burst and its delay are
continuous values.

Each value has a fixed scale to about [-1, 1]: one-hots and flags are -1 or 1, damage is health / 100 * 2 - 1,
and every other value is affine on its own range (``linear``) or on the range of log(1 + x) (``log1p``). The
ranges are `SCALES`, written by hand with room for weapons that do not exist yet. They are not fitted to any
table: a new weapon leaves every other weapon's inputs as they were. A value outside its range is an error that
names the weapon and the value (`check_ranges`, run by `load` and by regeneration); nothing is clipped.

The theater holds no reload or rack times. Until they are measured for every weapon, a weapon takes the ones it
lacks from the stand-in of `mapgen.sim.kits.STAND_INS`, or else from the measured weapon of its class
(`INTERIM_STAND_INS`, the one interim table here).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from itertools import combinations
from pathlib import Path
from typing import Any, Final

import jax
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.build import theater as theater_files
from mapgen.sim import (
    bullet_damage,
    items,
    kit_values,
    kits,
    level0recoil,
    theater_reads,
    theater_values,
    weapon_slots,
    weapon_timings,
)
from mapgen.sim.aimed_zoom import DEFAULT_FOV, aimed_fov
from mapgen.sim.bullet_damage import FULL_HEALTH, health_lost, health_lost_cells
from mapgen.sim.guns import (
    BIPOD_TIMES,
    GUNS,
    MEASURED,
    MELEE_CLASS,
    TABLE_FILE,
    TABLE_SHA256,
    Gun,
    magazine_of,
    max_range,
    measured_magazine,
    shot_db,
    table_row,
    tracer_rounds,
    with_rates,
    with_reloads,
)

SCHEMA_VERSION: Final = 4
FADE_FILE: Final = "night_vision.json"  # written beside the table
# The key of the weapon slots (`mapgen.sim.weapon_slots`) in the table in memory; they are written to their own file.
SLOTS_KEY: Final = "slots"
# The version of `LAYOUT` and `ARMOUR_LAYOUT`: a change of the names or their order raises it.
LAYOUT_VERSION: Final = 7

# The weapon classes: the table holds only weapons of these classes (grenades, explosives, the healthkit and
# the defibrillator are not weapons the simulator plays), and the class one-hot names each.
CLASSES: Final = (
    "rifle_automatic_fire",
    "rifle_controlled_fire",
    "smg",
    "lmg",
    "sniper_rifle",
    "shotgun",
    "pistol",
    "launcher",
    MELEE_CLASS,
)
# The keys kept for a melee weapon only: a firearm's ``melee`` block (a bayonet) is not played.
_MELEE_KEYS: Final = (
    "melee/meleerange",
    "melee/meleedamage",
    "melee/meleedamagebehindbonus",
    "melee/meleeweaponidletime",
)
# Chest damage is sampled at these distances (units) against each armour class; head damage at HEAD_RANGES
# without armour, because armour does not cover the head.
DAMAGE_RANGES: Final = (10, 500, 1000, 2000, 4000, 8000)
HEAD_RANGES: Final = (10, 4000)
# The armour class and the gear item that stands for it (``None``: no armour).
ARMOUR_ITEMS: Final[tuple[tuple[str, str | None], ...]] = (
    ("none", None),
    ("light", "sec_light_armor"),
    ("heavy", "sec_heavy_armor"),
)
# The hit groups the damage samples and the armour vector read.
HIT_GROUPS: Final = ("chest", "stomach", "head")
# The hit groups whose ammo and player factors the table keeps: every group a round can land in, as the simulator's
# hit model (`mapgen.sim.jaxmotor.HitModel`) reads them.
BULLET_HIT_GROUPS: Final = bullet_damage.HIT_GROUPS
# The carried weights at which the `Recoil*FracByWeight` curves are sampled: the simulator reads them at the
# weight of the kit (`mapgen.sim.kit_values.weapon_kit_weight`), and the stock kits weigh about 200 to 640.
RECOIL_WEIGHTS: Final = (200, 400, 640)

# Interim: a weapon that `mapgen.sim.kits.STAND_INS` does not name takes the reload, rack and (for a weapon with
# no ``rounds_per_minute``) fire-cycle values it lacks from this measured weapon of its class (rows of
# `mapgen.sim.guns.MEASURED`). A measurement of every drawable weapon replaces this table.
INTERIM_STAND_INS: Final[Mapping[str, str]] = {
    "rifle_automatic_fire": "weapon_m4a1",
    "rifle_controlled_fire": "weapon_m4a1",
    "smg": "weapon_ump45",
    "lmg": "weapon_m249",
    "sniper_rifle": "weapon_m40a1",
    "shotgun": "weapon_m590",
    "pistol": "weapon_ump45",
    "launcher": "weapon_m4a1",
}
INTERIM_DEFAULT: Final = "weapon_m4a1"
_UNDERBARREL: Final = weapon_timings.load_underbarrel()
# Interim: the stand-in of a weapon whose class stand-in loads the other way (a magazine-fed shotgun, a
# round-by-round rifle), by ``ballistics/singlereload``.
INTERIM_BY_FEED: Final[Mapping[bool, str]] = {False: "weapon_m4a1", True: "weapon_m590"}

# The theater keys that scale a weapon's model sequences: a sequence plays `rate` times as fast.
RATE_KEYS: Final = ("draw_speed", "holster_speed", "reload_speed", "bolt_speed")

# The keys kept from each section. A key ending in "/" keeps every key under it.
_WEAPON_KEYS: Final = (
    "rounds_per_minute",
    # The time from a bolt or pump gun's shot to its cocking step.
    "fire_cycle",
    # The seconds from a press of the trigger to the shot.
    "trigger_delay",
    "bursts",
    "burst_delay",
    "closed_bolt",
    "ballistics/singlereload",
    # At most this many rounds in the magazine: the gun has a reload sequence of its own for them.
    "ballistics/lowammocount",
    # The gun holds two clips: a stripper clip fills half of it.
    "dual_magazines",
    # A magazine reload throws the old magazine away.
    "ammo_clip/lose_rounds_reload",
    "ammo_clip/clip_max_rounds",
    "ammo_clip/clip_default",
    # The weapon's own magazine size, which wins over that of its ammunition (`mapgen.sim.guns.magazine_of`).
    "ammo_clip/magsize_override",
    "ballistics/spread",
    "fov/fov_plr_ironsight",
    "recoil/recoil_vertical_range",
    "recoil/recoil_lateral_range",
    "recoil/recoil_aim_punch",
    *level0recoil.NUMBER_DEFAULTS,
    *level0recoil.CURVES_BY_WEIGHT,
    # The playback rates of the weapon's model sequences (`mapgen.sim.weapon_timings`).
    *RATE_KEYS,
)
_AMMO_KEYS: Final = (
    "bulletcount",
    # The rounds of a magazine, and the most spare magazines (or loose rounds) that a player carries.
    "magsize",
    "carry",
    "suppressionincrement",
    "damage/",
    "penetrationpower/",
    "penetrationdamage/",
    *(f"damagehitgroups/hitgroup_{g}" for g in BULLET_HIT_GROUPS),
)
# The ammunition flag of magazine-fed guns.
MAGAZINE_FLAG: Final = "AMMO_USE_MAGAZINES"
NIGHT_VISION_ENTITY: Final = "nvg"
# The sounds of one shot that others hear: unsilenced, and with a silencer.
SHOT_SOUNDS: Final = ("shot_single", "shot_silent")
_GEAR_KEYS: Final = (
    "penetration_power_loss",
    # The played counts come from `mapgen.sim.weapon_slots`, by the slot of the weapon.
    "extra_ammo/primary",
    "extra_ammo/secondary",
    *(f"damagehitgroups/hitgroup_{g}" for g in HIT_GROUPS),
)
# The vest of a played gun's owner (`gun`), whose ``extra_ammo`` adds to its spares: the vest of the live server's
# security kits. The level-0 episode equips no gear on its shooter.
KIT_GEAR: Final = kits.SECURITY_VEST
_PLAYER_KEYS: Final = tuple(f"damage/damagehitgroups/hitgroup_{g}" for g in BULLET_HIT_GROUPS)
# What each fitted upgrade multiplies, with 1 when it does not set the key: `Configured.rates`. The engine reads
# ``recoil_lateral_frac`` for the vertical kick and ``recoil_vertical_frac`` for the lateral one
# (`CINSWeapon::CreateRecoil`), so the keys are named here by what they do.
VERTICAL_KICK_KEY: Final = "recoil/recoil_lateral_frac"
LATERAL_KICK_KEY: Final = "recoil/recoil_vertical_frac"
SPREAD_KEY: Final = "spread_frac"
_RATE_KEYS: Final = (
    *RATE_KEYS,
    "draw_speed_next_weapon",
    "holster_speed_prev_weapon",
    SPREAD_KEY,
    VERTICAL_KICK_KEY,
    LATERAL_KICK_KEY,
)
_UPGRADE_KEYS: Final = ("magsize_override", "optics_fov_override/fov_wpn_scope", "weight", "length", *_RATE_KEYS)
# What an upgrade's ``weapon_mods`` block sets on one weapon: any key of the weapon itself
# (`CINSWeapon::ApplyWeaponUpgradeMods` reads the block over the weapon's own definition).
# The ``weapon_abilities`` of an upgrade that the simulator knows.
SILENCER, FLASHLIGHT, LASER = "silencer", "flashlight", "lasersights"
_UPGRADE_NAMES: Final = ("ammo_type_override", "attach_weapon", "upgrade_slot", "lock_slot")

# The recoil values of `mapgen.sim.level0recoil.RecoilTable` in the vector, by vector name and field. Over the
# TUG firearms, ``recoil_punch_additive_max``, ``recoil_rest_max_shots`` and the base, move, stand and max
# ``Recoil*FracByWeight`` curves have one value (or nearly, `CONSTANT_SPREAD`), so they have no slot.
_RECOIL_RANGES: Final = (("vertical", "vertical"), ("lateral", "lateral"), ("aim_punch", "aim_punch"))
_RECOIL_NUMBERS: Final = (
    ("recoil_additive_factor", "additive_factor"),
    ("recoil_rest_rate", "rest_rate"),
    ("recoil_rest_per_shot", "rest_add"),
    ("recoil_rest_delay", "rest_delay"),
    ("recoil_reset_time", "reset_time"),
)
_RECOIL_CURVES: Final = (("crouch", "crouch"),)

# The fixed scale of every continuous value of the vector: its kind and the range that maps to [-1, 1], in layout
# order. Hand-made, with room for weapons that do not exist yet; the figures in the comments are the reason for the
# room, not a source. A change of a range changes every model's input (`fingerprint`).
SCALES: Final[Mapping[str, tuple[str, float, float]]] = {
    # Seconds between rounds: any machine gun is above 0 (1,500 rounds a minute is 0.04), a slow bolt takes 2 to 3.
    "fire_cycle": ("log1p", 0.0, 4.0),
    # Rounds: up to the largest belt or drum a soldier carries.
    "magazine": ("log1p", 0.0, 250.0),
    # Magazines besides the one in the gun.
    "spare_magazines": ("log1p", 0.0, 50.0),
    # Seconds; a long tube loaded round by round takes 12 today, a belt-fed gun about 10.
    "reload_empty": ("log1p", 0.0, 30.0),
    "reload_tactical": ("log1p", 0.0, 30.0),
    # The tactical reload with at most ``low_ammo`` rounds in the magazine (a belt gun has one of its own for the last
    # rounds; 0 and the tactical time for any other gun), and the three reloads with the bipod down (0: no bipod).
    "low_ammo": ("log1p", 0.0, 250.0),
    "reload_low_ammo": ("log1p", 0.0, 30.0),
    "reload_empty_bipod": ("log1p", 0.0, 30.0),
    "reload_tactical_bipod": ("log1p", 0.0, 30.0),
    "reload_low_ammo_bipod": ("log1p", 0.0, 30.0),
    # Degrees of the cone; a wide shotgun is 5.
    "spread": ("log1p", 0.0, 15.0),
    # The kick of one shot in degrees. Vertical climbs; a lateral or aim-punch value may pull to either side.
    "recoil_vertical_lo": ("linear", -5.0, 30.0),
    "recoil_vertical_hi": ("linear", -5.0, 30.0),
    "recoil_lateral_lo": ("linear", -15.0, 15.0),
    "recoil_lateral_hi": ("linear", -15.0, 15.0),
    "recoil_aim_punch_lo": ("linear", 0.0, 12.0),
    "recoil_aim_punch_hi": ("linear", 0.0, 12.0),
    "recoil_additive_factor": ("linear", 0.0, 2.0),
    "recoil_rest_rate": ("linear", 0.0, 60.0),
    "recoil_rest_per_shot": ("linear", 0.0, 8.0),
    "recoil_rest_delay": ("linear", 0.0, 1.0),
    "recoil_reset_time": ("linear", 0.0, 5.0),
    # The share of the kick left in a crouch.
    "recoil_crouch_at_200": ("linear", 0.0, 1.5),
    "recoil_crouch_at_400": ("linear", 0.0, 1.5),
    "recoil_crouch_at_640": ("linear", 0.0, 1.5),
    # Magnification through the sights; 1 is none, the strongest scope of the game is about 11.
    "aimed_zoom": ("log1p", 1.0, 32.0),
    "rack": ("log1p", 0.0, 15.0),
    # The rounds of a burst and the seconds after its last round (0 for a weapon with no burst mode).
    "cycling_burst_count": ("linear", 0.0, 10.0),
    "cycling_burst_delay": ("linear", 0.0, 2.0),
    # A melee weapon's reach in units and the health one swing takes (0 for a firearm; a player has 100).
    "melee_range": ("linear", 0.0, 200.0),
    "melee_damage": ("linear", 0.0, 500.0),
}
# Every continuous value of the vector and its scale kind; the order is the layout order.
CONTINUOUS: Final[tuple[tuple[str, str], ...]] = tuple((name, kind) for name, (kind, _, _) in SCALES.items())
# The values a melee weapon has. Its other continuous values are 0 in the vector and stay out of their ranges.
_MELEE_VALUES: Final = ("fire_cycle", "melee_range", "melee_damage")
# The columns of the stat vector that only a melee weapon fills. A bot with one in hand reads them.
MELEE_COLUMNS: Final = ("class_melee", "melee_range", "melee_damage")
_FLAGS: Final = ("fire_semi", "fire_full", "chamber", "drop_partial")
# The mechanic descriptors: in the layout, 0 until the simulator plays the mechanic.
DESCRIPTOR_BLOCKS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("projectile", ("travels", "muzzle_speed", "gravity", "pellets")),
    (
        "payload",
        (
            "blast",
            "detonate_damage",
            "detonate_radius",
            "detonate_penetration_radius",
            "arming_distance",
            "dud",
            "impact_damage",
            "smoke",
            "incendiary",
            "flash",
        ),
    ),
    (
        "carriage",
        ("underbarrel", "switch_to", "switch_back", "ammo_shared", "one_shot", "reloadable", "rounds_carried"),
    ),
    (
        "cycling",
        ("automatic", "semi", "burst", "bolt", "pump", "round_by_round", "closed_bolt"),
    ),
    # What the upgrades of the gun can do besides its numbers.
    ("ability", ("silencer", "flashlight", "laser")),
)
# The TUG gear sets no ``penetration_power_loss``, so it has no slot; the damage samples still read it.
ARMOUR_LAYOUT: Final = ("armour_chest", "armour_stomach", "armour_head")


def _damage_names() -> Iterator[str]:
    for armour, _ in ARMOUR_ITEMS:
        for distance in DAMAGE_RANGES:
            yield f"damage_chest_{armour}_{distance}"
    for distance in HEAD_RANGES:
        yield f"damage_head_{distance}"


LAYOUT: Final[tuple[str, ...]] = (
    *(f"class_{c}" for c in CLASSES),
    *_damage_names(),
    *(name for name, _ in CONTINUOUS),
    *_FLAGS,
    *(f"{block}_{name}" for block, names in DESCRIPTOR_BLOCKS for name in names),
)


class WeaponStatsError(ValueError):
    """A weapon, upgrade or table that the vector cannot be computed for."""


# --- reading a theater ------------------------------------------------------------------------------------


def _numbers(text: str) -> float | list[float] | None:
    parts = text.split()
    if not 1 <= len(parts) <= 4:
        return None
    try:
        got = [float(p) for p in parts]
    except ValueError:
        return None
    if not all(math.isfinite(g) for g in got):
        return None
    return got[0] if len(got) == 1 else got


def _flat(node: theater_files.Node, prefix: str = "") -> dict[str, float | list[float]]:
    """Every number under `node` by its lower-case key path; the first of two same-named keys wins."""
    out: dict[str, float | list[float]] = {}
    for child in node.children:
        key = f"{prefix}{child.name.lower()}"
        if child.value is None:
            for k, v in _flat(child, f"{key}/").items():
                out.setdefault(k, v)
        else:
            got = _numbers(child.value)
            if got is not None:
                out.setdefault(key, got)
    return out


def _keep(values: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {
        k: v for k, v in values.items() if any(k == key or (key.endswith("/") and k.startswith(key)) for key in keys)
    }


def _name(node: theater_files.Node, path: str) -> str | None:
    found: theater_files.Node | None = node
    for part in path.split("/"):
        found = found.child(part) if found is not None else None
    if found is None or found.value is None:
        return None
    return found.value.strip().lower() or None


def _names(node: theater_files.Node, block: str) -> list[str]:
    """The sorted, lower-case values of the keys of a block (``allowed_weapons``, ``excluded_upgrades``)."""
    found = node.child(block)
    if found is None:
        return []
    return sorted({c.value.strip().lower() for c in found.children if c.value and c.value.strip()})


def _fire_modes(definition: theater_files.Node) -> list[str]:
    ballistics = definition.child("ballistics")
    block = ballistics.child("firemodes") if ballistics is not None else None
    if block is None:
        return []
    if block.value is not None:
        words = block.value.replace(",", " ").split()
    else:
        words = [c.value for c in block.children if c.value]
    return sorted({w.strip().lower() for w in words if w.strip()})


def _section(
    theater: theater_files.Theater, name: str, whole: frozenset[str] = frozenset()
) -> list[theater_files.Node]:
    block = theater.root.child(name)
    if block is None or block.value is not None:
        return []
    return theater_files.resolve_imports(block, whole)


def _abilities(node: theater_files.Node) -> list[str]:
    return sorted({word for word in (_name(node, "weapon_abilities") or "").replace(",", " ").split() if word})


def _mods(definition: theater_files.Node) -> dict[str, dict[str, Any]]:
    """The ``weapon_mods`` of an upgrade: for each weapon, the values and abilities it sets."""
    block = definition.child("weapon_mods")
    out = {}
    for weapon in block.children if block is not None else ():
        if weapon.value is None:
            values, abilities = _keep(_flat(weapon), _WEAPON_KEYS), _abilities(weapon)
            sounds = _sounds(weapon)
            if values or abilities or sounds:
                out[weapon.name.lower()] = {"abilities": abilities, "values": values, "sounds": sounds}
    return out


def _act_suffix(definition: theater_files.Node) -> str | None:
    """What the upgrade adds to the activity names of the gun's sequences (``ActSuffix`` of its view model parts; the
    parts of one upgrade that set it agree)."""
    parts = definition.child("viewmodel_attachments")
    found = [_name(part, "actsuffix") for part in (parts.children if parts is not None else ()) if part.value is None]
    return next((suffix.upper() for suffix in found if suffix), None)


def _upgrade(definition: theater_files.Node) -> dict[str, Any]:
    scopes: dict[str, float] = {}
    override = definition.child("optics_fov_override")
    if override is not None:
        for child in override.children:
            if child.value is None:
                scope = child.leaf("fov_wpn_scope")
                got = _numbers(scope) if scope is not None else None
                if isinstance(got, float):
                    scopes[child.name.lower()] = got
    return {
        **{key: _name(definition, key) for key in _UPGRADE_NAMES},
        "allowed_weapons": _names(definition, "allowed_weapons"),
        "excluded_upgrades": _names(definition, "excluded_upgrades"),
        "abilities": _abilities(definition),
        "mods": _mods(definition),
        "scope_by_weapon": scopes,
        "act_suffix": _act_suffix(definition),
        "values": _keep(_flat(definition), _UPGRADE_KEYS),
    }


def _magazine_fed(ammo: theater_files.Node) -> bool:
    """Whether the ammunition has the flag ``AMMO_USE_MAGAZINES``. A ``flags_clear`` takes the flag away from a
    definition that imports it."""
    named = {
        key: any(MAGAZINE_FLAG in (c.value or "") for c in ammo.children if c.name.lower() == key)
        for key in ("flags", "flags_clear")
    }
    return named["flags"] and not named["flags_clear"]


def _night_vision_fade(theater: theater_files.Theater, names: list[str]) -> dict[str, list[float]]:
    """For each pair of goggles the seconds that the wearer's screen stays black after they go on, and the seconds that
    it then takes to clear (``settings/fade_in_hold`` and ``fade_in_time``, with the client's defaults)."""
    out: dict[str, list[float]] = {}

    def walk(node: theater_files.Node) -> None:
        if node.name.lower() in names:
            settings = node.child("settings")
            read = [None if settings is None else settings.leaf(k) for k in ("fade_in_hold", "fade_in_time")]
            out[node.name.lower()] = [float(d if v is None else v) for v, d in zip(read, (0.5, 1.0), strict=True)]
        for child in node.children:
            walk(child)

    block = theater.root.child("player_gear")
    if block is not None:
        walk(block)
        for item in _section(theater, "player_gear"):
            walk(item)
    return dict(sorted(out.items()))


def _night_vision(theater: theater_files.Theater) -> list[str]:
    """The gear items whose ``entity`` is the night vision goggles, those of a conditional block (``?nightmap``) too."""
    found: set[str] = set()

    def walk(node: theater_files.Node) -> None:
        if (node.leaf("entity") or "").lower() == NIGHT_VISION_ENTITY:
            found.add(node.name.lower())
        for child in node.children:
            walk(child)

    block = theater.root.child("player_gear")
    if block is not None:
        walk(block)
        for item in _section(theater, "player_gear"):
            walk(item)
    return sorted(found)


def _sounds(definition: theater_files.Node) -> dict[str, str]:
    """The names of the shot sounds that a weapon, or a ``weapon_mods`` block of it, sets."""
    block = definition.child("sounds")
    if block is None:
        return {}
    named = {key: block.leaf(key) for key in SHOT_SOUNDS}
    return {key: name.lower() for key, name in named.items() if name}


def table(theater: theater_files.Theater) -> dict[str, Any]:
    """The stat table of `theater`: numbers and names only, see the module docstring."""
    weapons = {}
    for d in _section(theater, "weapons"):
        weapon_class = _name(d, "weapon_class")
        if weapon_class not in CLASSES:
            continue
        values = _keep(_flat(d), _MELEE_KEYS if weapon_class == MELEE_CLASS else _WEAPON_KEYS)
        # A melee definition that lacks a swing value cannot be played.
        if weapon_class == MELEE_CLASS and len(values) < len(_MELEE_KEYS):
            continue
        weapons[d.name.lower()] = {
            "class": weapon_class,
            "type": _name(d, "weapon_type"),
            "ammo": _name(d, "ammo_clip/ammo_type"),
            "fire_modes": _fire_modes(d),
            "values": values,
            "sounds": _sounds(d),
        }
    upgrades = {d.name.lower(): _upgrade(d) for d in _section(theater, "weapon_upgrades")}
    used = {w["ammo"] for w in weapons.values()} | {u["ammo_type_override"] for u in upgrades.values()}
    ammo = {
        d.name.lower(): _keep(_flat(d), _AMMO_KEYS) | ({"magazine_fed": 1.0} if _magazine_fed(d) else {})
        for d in _section(theater, "ammo", theater_files.AMMO_CURVES)
        if d.name.lower() in used
    }
    gear = {d.name.lower(): _keep(_flat(d), _GEAR_KEYS) for d in _section(theater, "player_gear")}
    player_block = theater.root.child(theater_files.PLAYER_SECTION)
    player = _keep(_flat(player_block), _PLAYER_KEYS) if player_block is not None else {}
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "layout": {"version": LAYOUT_VERSION, "weapon": list(LAYOUT), "armour": list(ARMOUR_LAYOUT)},
        "theater": {"file": theater.entry, "merged_sha256": theater.merged_sha256()},
        "weapons": weapons,
        "ammo": ammo,
        "gear": {k: v for k, v in gear.items() if v},
        "night_vision": _night_vision(theater),
        "upgrades": upgrades,
        "player": player,
        SLOTS_KEY: weapon_slots.of_theater(theater),
    }
    check_ranges(doc)
    return doc


def check_timings(doc: Mapping[str, Any]) -> None:
    """Raise `WeaponStatsError` when a gun that fires bullets has no time of its own for a reload, a rack, a draw, a
    holster or (with no ``rounds_per_minute``) a shot. No gun borrows another's: the times come from the gun's own view
    model (`mapgen.sim.weapon_timings`) or from a measurement of it."""
    lacking = []
    for weapon, entry in sorted(doc["weapons"].items()):
        if entry["class"] == MELEE_CLASS or entry["type"] != "ballistic":
            continue
        played = row(doc, weapon)
        reload = (
            ("first_round", "per_round", "finish", "interrupt")
            if played.round_by_round
            else ("tactical", "empty", "reload_fire_gap", "empty_fire_gap")
        )
        missing = [name for name in ("cycle", "rack", "draw", "holster", *reload) if getattr(played, name) is None]
        if missing:
            lacking.append(f"{weapon} ({', '.join(missing)})")
    if lacking:
        raise WeaponStatsError(
            f"no times for {'; '.join(lacking)}: run `python -m mapgen.sim.weapon_timings` with the game's files "
            "and the gun's view model, or measure the gun"
        )


def table_json(theater: theater_files.Theater) -> bytes:
    return _stats_json(table(theater))


def _stats_json(doc: Mapping[str, Any]) -> bytes:
    """The bytes of `TABLE_FILE`: `doc` without the slots, which have their own file."""
    return dumps({k: v for k, v in doc.items() if k != SLOTS_KEY})


def _slots_file(table_file: Path) -> Path:
    """Where the weapon slots of the table at `table_file` are written and read."""
    return (
        weapon_slots.SLOTS_FILE if table_file == TABLE_FILE else table_file.with_name(f"{table_file.stem}_slots.json")
    )


# The table files whose values `load` has found inside `SCALES`.
_CHECKED: set[str] = set()


def load(path: Path = TABLE_FILE) -> dict[str, Any]:
    """The table at `path`, with the weapon slots of the same theater under `SLOTS_KEY`. Raises `WeaponStatsError`
    when its schema or its layout is not this module's, or when the slots were read from another theater."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise WeaponStatsError(f"{path} has schema {doc.get('schema_version')}, not {SCHEMA_VERSION}")
    layout = {"version": LAYOUT_VERSION, "weapon": list(LAYOUT), "armour": list(ARMOUR_LAYOUT)}
    if doc.get("layout") != layout:
        raise WeaponStatsError(f"{path} was written for another vector layout; regenerate it")
    slots_file = _slots_file(path)
    slots = weapon_slots.load(slots_file)
    if slots["theater"] != doc["theater"]:
        raise WeaponStatsError(f"{path} and {slots_file} hold different theaters; regenerate them")
    loaded = {**doc, SLOTS_KEY: slots}
    # `load` is called often; each pair of files is checked once.
    key = hashlib.sha256(path.read_bytes() + slots_file.read_bytes()).hexdigest()
    if key not in _CHECKED:
        # The first call may come while a step is traced; the table is constant, so compute it as plain numbers.
        with jax.ensure_compile_time_eval():
            check_ranges(loaded, pairs=False)
        _CHECKED.add(key)
    return loaded


def fingerprint() -> str:
    """The sha256 of what the vector means: the layout version, the layouts and the fixed scales (`SCALES`). No
    table, weapon or measurement is part of it, so a new or changed weapon leaves a trained model valid."""
    return hashlib.sha256(
        dumps(
            {
                "version": LAYOUT_VERSION,
                "layout": list(LAYOUT),
                "armour": list(ARMOUR_LAYOUT),
                "scales": {name: list(scale) for name, scale in SCALES.items()},
            }
        )
    ).hexdigest()


# --- the configured weapon --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Configured:
    """A weapon with its upgrades applied: what the vector reads besides the `Gun`."""

    weapon: str
    upgrades: tuple[str, ...]
    weapon_class: str | None
    weapon_type: str | None
    ammo: str | None
    magazine: int | None  # the ``magsize_override`` of the upgrades; None keeps the weapon's own
    scope_fov: float
    underbarrel: str | None
    # The product over the upgrades of each key of `_RATE_KEYS`.
    rates: Mapping[str, float]
    weight: float  # what the upgrades add to the weight the player carries
    length: float  # what the upgrades add to the length of the gun, in units
    abilities: frozenset[str]
    mods: Mapping[str, Any]  # the weapon values that the upgrades replace (``weapon_mods``)
    sounds: Mapping[str, str]  # the names of its shot sounds (`SHOT_SOUNDS`)

    @property
    def silenced(self) -> bool:
        return SILENCER in self.abilities


def _check_legal(doc: Mapping[str, Any], weapon: str, upgrades: Sequence[str]) -> None:
    slots: dict[str, str] = {}
    for name in upgrades:
        upgrade = doc["upgrades"].get(name)
        if upgrade is None:
            raise WeaponStatsError(f"the table has no upgrade {name!r}")
        if weapon not in upgrade["allowed_weapons"]:
            raise WeaponStatsError(f"{name} does not fit {weapon}")
        slot = upgrade["upgrade_slot"]
        if slot is not None:
            if slot in slots:
                raise WeaponStatsError(f"{name} and {slots[slot]} take the same slot {slot}")
            slots[slot] = name
    for name in upgrades:
        upgrade = doc["upgrades"][name]
        for other in upgrades:
            if other != name and other in upgrade["excluded_upgrades"]:
                raise WeaponStatsError(f"{name} excludes {other}")
        locked = upgrade["lock_slot"]
        if locked is not None and locked in slots and slots[locked] != name:
            raise WeaponStatsError(f"{name} locks the slot {locked} of {slots[locked]}")


def configure(doc: Mapping[str, Any], weapon: str, upgrades: Sequence[str] = ()) -> Configured:
    """`weapon` of the table with `upgrades` applied in order. Raises `WeaponStatsError` for an unknown weapon
    or upgrade (the table holds only the firearms of `CLASSES`), an upgrade whose ``allowed_weapons`` leaves the weapon
    out (an empty list fits no weapon), two upgrades in one ``upgrade_slot``, and an upgrade in a slot another
    one locks (``lock_slot``) or names in its ``excluded_upgrades``. The engine multiplies the rates and fractions of
    all fitted upgrades, whatever their slot, so a weapon skin with a ``reload_speed`` loads faster too."""
    row = doc["weapons"].get(weapon)
    if row is None:
        raise WeaponStatsError(f"the table has no firearm {weapon!r}")
    if len(set(upgrades)) != len(upgrades):
        raise WeaponStatsError(f"{weapon}: an upgrade is named twice in {list(upgrades)}")
    _check_legal(doc, weapon, upgrades)
    ammo = row["ammo"]
    magazine: int | None = None
    scope, underbarrel, weight, length = 0.0, None, 0.0, 0.0
    rates = dict.fromkeys(_RATE_KEYS, 1.0)
    abilities: set[str] = set()
    mods: dict[str, Any] = {}
    sounds = dict(row.get("sounds", {}))
    for name in upgrades:
        upgrade = doc["upgrades"][name]
        own = upgrade["values"]
        ammo = upgrade["ammo_type_override"] or ammo
        if "magsize_override" in own:
            magazine = int(own["magsize_override"])
        for key in _RATE_KEYS:
            rates[key] *= float(own.get(key, 1.0))
        weight += float(own.get("weight", 0.0))
        length += float(own.get("length", 0.0))
        mod = upgrade["mods"].get(weapon, {"abilities": (), "values": {}})
        mods.update(mod["values"])
        sounds.update(mod.get("sounds", {}))
        abilities |= {*upgrade["abilities"], *mod["abilities"]}
        scope = float(upgrade["scope_by_weapon"].get(weapon, own.get("optics_fov_override/fov_wpn_scope", scope)))
        underbarrel = upgrade["attach_weapon"] or underbarrel
    return Configured(
        weapon=weapon,
        upgrades=tuple(upgrades),
        weapon_class=row["class"],
        weapon_type=row["type"],
        ammo=ammo,
        magazine=magazine,
        scope_fov=scope,
        underbarrel=underbarrel,
        rates=rates,
        weight=weight,
        length=length,
        abilities=frozenset(abilities),
        mods=mods,
        sounds=sounds,
    )


# The weapon keys that a fraction of the fitted upgrades multiplies.
_FITTED: Final[Mapping[str, str]] = {
    "ballistics/spread": SPREAD_KEY,
    "recoil/recoil_vertical_range": VERTICAL_KICK_KEY,
    "recoil/recoil_lateral_range": LATERAL_KICK_KEY,
}


def fitted_values(doc: Mapping[str, Any], configured: Configured) -> dict[str, Any]:
    """The theater values of the configured weapon with the spread and recoil fractions of its upgrades applied. Every
    reader of a drawn gun's spread or recoil takes them from here."""
    values = {**doc["weapons"][configured.weapon]["values"], **configured.mods}
    for key, fraction in _FITTED.items():
        rate = configured.rates[fraction]
        if key in values and rate != 1.0:
            got = values[key]
            values[key] = [float(x) * rate for x in got] if isinstance(got, list) else float(got) * rate
    return values


def single_reload(doc: Mapping[str, Any], weapon: str) -> bool:
    """The weapon loads round by round (``ballistics/singlereload``), not by magazine."""
    return bool(doc["weapons"][weapon]["values"].get("ballistics/singlereload", 0.0))


def stand_in(doc: Mapping[str, Any], weapon: str) -> str:
    """The measured weapon that `weapon` takes the reload and rack times it lacks from: its
    `mapgen.sim.kits.STAND_INS` entry, else the interim one of its class (`INTERIM_STAND_INS`), else, when that
    one loads the other way, the interim one of its feed (`INTERIM_BY_FEED`)."""
    if weapon in kits.STAND_INS:
        return kits.STAND_INS[weapon]
    feed = single_reload(doc, weapon)
    source = INTERIM_STAND_INS.get(doc["weapons"][weapon]["class"] or "", INTERIM_DEFAULT)
    return source if MEASURED[source].round_by_round == feed else INTERIM_BY_FEED[feed]


def _count(values: Mapping[str, Any], key: str) -> int | None:
    got = values.get(key)
    return int(got) if isinstance(got, float | int) else None


def row(doc: Mapping[str, Any], weapon: str) -> Gun:
    """The row of `weapon` in `mapgen.sim.guns.GUNS` (`mapgen.sim.guns.table_row`), with a
    `WeaponStatsError` for a feed mismatch."""
    try:
        return table_row(doc, weapon)
    except ValueError as error:
        raise WeaponStatsError(str(error)) from error


@cache
def _timed_stand_ins() -> Mapping[str, Gun]:
    """The rows of `MEASURED`, which fill in what another weapon lacks. A stand-in gives the times that it plays itself:
    its table row's, which come from its models. Built once: every gun reads them, and no caller writes them."""
    return {
        name: replace(row_, **{column: getattr(GUNS[name], column) for column in weapon_timings.COLUMNS})
        for name, row_ in MEASURED.items()
    }


def gun(doc: Mapping[str, Any], configured: Configured, *, kit_gear: bool = True) -> Gun:
    """The `Gun` the simulator plays for the configured weapon: its `row`, with the reloads and rack time it lacks
    filled in from `stand_in` by `mapgen.sim.kits.kit_guns`, then the upgrades' magazine, rates
    (`mapgen.sim.guns.with_rates`) and choke. Without `kit_gear` it has the ammunition of a player with no vest."""
    weapon = configured.weapon
    if configured.weapon_class == MELEE_CLASS:
        return row(doc, weapon)
    if configured.mods:
        own = doc["weapons"][weapon]
        doc = {**doc, "weapons": {**doc["weapons"], weapon: {**own, "values": {**own["values"], **configured.mods}}}}
    source = stand_in(doc, weapon)
    sources = {weapon: source} if source != weapon else {}
    base = row(doc, weapon)
    if base.cycle is None:
        # Interim, as the reloads: a pump or bolt weapon's time between shots is measured, not in the theater.
        source_rpm = float(doc["weapons"].get(source, {}).get("values", {}).get("rounds_per_minute", 0.0))
        base = (
            replace(base, cycle=60.0 / source_rpm, cycle_measured=False)
            if source_rpm > 0
            else replace(base, cycle=MEASURED[source].cycle, cycle_measured=True)
        )
    (played,) = kits.kit_guns([weapon], {**_timed_stand_ins(), weapon: base}, sources=sources)
    if configured.ammo != doc["weapons"][weapon]["ammo"]:
        # An ammunition upgrade brings the magazine and the carry limit of its own ammunition.
        ammo = doc["ammo"].get(str(configured.ammo).lower(), {})
        fed = magazine_of(
            ammo,
            played.magazine,
            measured_magazine(weapon, _count(doc["weapons"][weapon]["values"], "ammo_clip/magsize_override")),
        )
        played = replace(played, magazine=fed, carry=_count(ammo, "carry"))
    if configured.magazine is not None:
        played = replace(played, magazine=configured.magazine)
    if configured.upgrades:
        fitted = [doc["upgrades"][name] for name in configured.upgrades]
        suffix_of = {str(upgrade["upgrade_slot"]): str(upgrade["act_suffix"] or "") for upgrade in fitted}
        played = with_reloads(
            played,
            weapon,
            doc["weapons"][weapon]["values"],
            upgrades=configured.upgrades,
            suffixes=[s for s in (suffix_of.get("underbarrel"), suffix_of.get("magazine")) if s],
            abilities=configured.abilities,
        )
    rates = configured.rates
    played = with_rates(
        played,
        reload=rates["reload_speed"],
        draw=rates["draw_speed"],
        holster=rates["holster_speed"],
        bolt=rates["bolt_speed"],
        fire_cycle=float(doc["weapons"][weapon]["values"].get("fire_cycle", 0.0)),
        next_draw=rates["draw_speed_next_weapon"],
        previous_holster=rates["holster_speed_prev_weapon"],
    )
    played = replace(
        played,
        silenced=configured.silenced,
        shot_db=shot_db(configured.sounds, silenced=configured.silenced),
        tracer=tracer_rounds(configured.ammo),
        flashlight=FLASHLIGHT in configured.abilities,
        laser=LASER in configured.abilities,
        length=configured.length,
        # A choke narrows both angles of the spread.
        spread=played.spread * rates[SPREAD_KEY],
    )
    return kits.with_vest(played, weapon, KIT_GEAR, doc[SLOTS_KEY]) if kit_gear else played


def _reloads(played: Gun) -> tuple[float, float]:
    """The (empty, tactical) reload seconds: a magazine weapon's two reloads, or the time a round-by-round
    weapon takes to load its whole tube or clip, from the press to the end of the reload: from an empty gun, and from
    an empty tube with a round in the chamber (`mapgen.sim.guns.Gun`)."""
    if played.clip_load:
        # By the clip: as many as a dry gun takes, and one into a gun with rounds.
        return float(played.empty or 0.0) + played.clip_next, float(played.tactical or 0.0)
    if played.round_by_round:
        first, step = played.first_round or 0.0, played.per_round or 0.0
        loads = first + step * max((played.magazine or 0) - 1, 0) + (played.finish or 0.0)
        return loads + (played.chamber_time or 0.0), loads - (step if played.start_loads else 0.0)
    return float(played.empty or 0.0), float(played.tactical or 0.0)


def _other_reloads(played: Gun) -> dict[str, float]:
    """The values of the vector for a low magazine and for a deployed bipod."""
    low = played.low_ammo >= 0
    _, tactical = _reloads(played)
    out = {
        "low_ammo": float(max(played.low_ammo, 0)),
        "reload_low_ammo": float(played.near_empty or 0.0) if low else tactical,
        **dict.fromkeys(("reload_empty_bipod", "reload_tactical_bipod", "reload_low_ammo_bipod"), 0.0),
    }
    if played.bipod_times:
        times = dict(zip(BIPOD_TIMES, played.bipod_times, strict=True))
        down = replace(played, **times)
        empty, tactical = _reloads(down)
        out |= {"reload_empty_bipod": empty, "reload_tactical_bipod": tactical}
        out["reload_low_ammo_bipod"] = times["near_empty"] if low else tactical
    return out


def _kit_values(values: Mapping[str, Any]) -> dict[str, Any]:
    """A weapon's table values in the shape of the kit values that `mapgen.sim.level0recoil` reads."""
    return {key: {"value": value} for key, value in values.items()}


def bot_recoil(weapon: str) -> level0recoil.RecoilTable:
    """The recoil of a weapon in the hands of one of the game's own bots, with the stance curves of an unloaded player.
    They deploy no bipod."""
    values = load()["weapons"][weapon]["values"]
    return level0recoil.table_of(weapon, {"weapons": {weapon: _kit_values(values)}}, weight=0.0)


def _recoil(values: Mapping[str, Any], weapon: str) -> dict[str, float]:
    """The recoil and spread values of a weapon, through `mapgen.sim.level0recoil`."""
    items = ((k, tuple(v) if isinstance(v, list) else v) for k, v in values.items())
    return dict(_cached_recoil(tuple(sorted(items)), weapon))


@cache
def _cached_recoil(items: tuple[tuple[str, Any], ...], weapon: str) -> Mapping[str, float]:
    """`_recoil` of one set of values: most upgrades leave them alone, and each new one costs many small arrays."""
    return _kit_recoil(_kit_values({k: list(v) if isinstance(v, tuple) else v for k, v in items}), weapon)


def _kit_recoil(kit: Mapping[str, Any], weapon: str) -> dict[str, float]:
    """The recoil and spread values of a weapon from its kit values (the shape `mapgen.sim.level0recoil` reads)."""
    kit = dict(kit)
    recoil = level0recoil.table_of(weapon, {"weapons": {weapon: kit}})
    out = {"spread": float(recoil.spread)}
    for name, field in _RECOIL_RANGES:
        low, high = (float(x) for x in np.asarray(getattr(recoil, field)))
        out[f"recoil_{name}_lo"], out[f"recoil_{name}_hi"] = low, high
    for name, field in _RECOIL_NUMBERS:
        out[name] = float(getattr(recoil, field))
    for weight in RECOIL_WEIGHTS:
        factors = level0recoil.weight_factors(kit, weight)
        for curve, field in _RECOIL_CURVES:
            out[f"recoil_{curve}_at_{weight}"] = float(getattr(factors, field))
    return out


def raw_values(doc: Mapping[str, Any], configured: Configured) -> dict[str, float]:
    """The continuous values of the configured weapon before scaling, by `CONTINUOUS` name."""
    values = fitted_values(doc, configured)
    played = gun(doc, configured)
    if configured.weapon_class == MELEE_CLASS:
        swing = _gun_values(played)
        return {name: swing.get(name, 0.0) if name in _MELEE_VALUES else 0.0 for name, _ in CONTINUOUS}
    recoil = _recoil(values, configured.weapon)
    if configured.scope_fov > 0:
        aimed = configured.scope_fov
    elif "fov/fov_plr_ironsight" in values:
        aimed = aimed_fov(DEFAULT_FOV, float(values["fov/fov_plr_ironsight"]))
    else:
        aimed = DEFAULT_FOV
    if not 0.0 < aimed < 180.0:
        raise WeaponStatsError(f"{configured.weapon}: the aimed FOV {aimed} is outside 0 to 180 degrees")
    out = {
        **_gun_values(played),
        **recoil,
        "aimed_zoom": math.tan(math.radians(DEFAULT_FOV) / 2) / math.tan(math.radians(aimed) / 2),
    }
    return {name: out[name] for name, _ in CONTINUOUS}


def _gun_values(played: Gun) -> dict[str, float]:
    """The continuous values of `CONTINUOUS` that the `Gun` sets, before scaling."""
    empty, tactical = _reloads(played)
    return {
        "fire_cycle": float(played.cycle or 0.0),
        "magazine": float(played.magazine or 0),
        # A round-by-round weapon's spares are loose rounds, not magazines: 0 until the simulator plays them.
        "spare_magazines": 0.0 if played.round_by_round else float(played.spares or 0),
        "reload_empty": empty,
        "reload_tactical": tactical,
        **_other_reloads(played),
        "rack": float(played.rack or 0.0),
        "cycling_burst_count": float(played.burst_rounds),
        "cycling_burst_delay": float(played.burst_delay),
        "melee_range": float(played.melee_range or 0.0),
        "melee_damage": float(played.melee_damage or 0.0),
    }


# The upgrade keys that change no value of the vector: the weight, the length, and what a sling does to the other gun.
_NOT_IN_VECTOR: Final = frozenset(
    {"weight", "length", "holster_speed", "draw_speed_next_weapon", "holster_speed_prev_weapon"}
)


def _changes_stats(upgrade: Mapping[str, Any]) -> bool:
    """The upgrade changes a continuous value or a damage sample of the vector."""
    return bool(
        set(upgrade["values"]) - _NOT_IN_VECTOR
        or any(mod["values"] for mod in upgrade["mods"].values())
        or upgrade["ammo_type_override"]
        or upgrade["scope_by_weapon"]
    )


def configurations(doc: Mapping[str, Any], *, pairs: bool = True) -> Iterator[Configured]:
    """Every weapon of the table bare, with each upgrade that fits it, changes a stat and is played, and with
    each legal pair of those, in name order."""
    for weapon in sorted(doc["weapons"]):
        yield configure(doc, weapon)
        fitting = [
            name
            for name, upgrade in sorted(doc["upgrades"].items())
            if weapon in upgrade["allowed_weapons"] and _changes_stats(upgrade)
        ]
        for count in (1, 2) if pairs else (1,):
            for chosen in combinations(fitting, count):
                try:
                    yield configure(doc, weapon, chosen)
                except WeaponStatsError:
                    if count == 1:
                        raise
                    continue


def check_ranges(doc: Mapping[str, Any], *, pairs: bool = True) -> None:
    """Raises `WeaponStatsError`, naming the weapon, its upgrades and the value, when a value of a configured weapon
    of the table is outside its range of `SCALES`. Without `pairs`, only bare weapons and single upgrades are read;
    a pair outside a range still raises when its vector is built."""
    for configured in configurations(doc, pairs=pairs):
        item = " + ".join((configured.weapon, *configured.upgrades))
        for name, value in raw_values(doc, configured).items():
            if configured.weapon_class != MELEE_CLASS or name in _MELEE_VALUES:
                _scaled(name, value, item)


def scaled_bounds(name: str) -> tuple[str, float, float]:
    """The kind of the value `name` and the ends of its range as the scale is affine on them (log(1 + x) applied
    for ``log1p``)."""
    kind, lo, hi = SCALES[name]
    return (kind, math.log1p(lo), math.log1p(hi)) if kind == "log1p" else (kind, lo, hi)


def _scaled(name: str, value: float, item: str) -> float:
    """`value` of `item` on the fixed scale `name`. Raises `WeaponStatsError` outside the range."""
    _, low, high = SCALES[name]
    # The theater's numbers and the timings are decimals: an end of a range is inside it.
    if not low - 1e-6 <= value <= high + 1e-6:
        raise WeaponStatsError(f"{item}: {name} is {value:g}, outside the range {low:g} to {high:g} of the input scale")
    kind, lo, hi = scaled_bounds(name)
    x = math.log1p(max(value, 0.0)) if kind == "log1p" else value
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def _flag(on: bool) -> float:
    return 1.0 if on else -1.0


def _damage(doc: Mapping[str, Any], ammo: str | None, group: str, distance: float, gear: str | None) -> float:
    cells = doc["ammo"].get(ammo) if ammo is not None else None
    if not cells or not any(k.startswith("damage/") for k in cells):
        return 0.0
    item = None if gear is None else doc["gear"].get(gear, {})
    try:
        return float(health_lost_cells(cells, doc["player"], group, distance, item))
    except ValueError:
        return 0.0


def vector(doc: Mapping[str, Any], weapon: str, upgrades: Sequence[str] = ()) -> np.ndarray:
    """The stat vector of `weapon` with `upgrades`, in `LAYOUT` order, as float32."""
    configured = configure(doc, weapon, upgrades)
    row = doc["weapons"][weapon]
    played = gun(doc, configured)
    raw = raw_values(doc, configured)
    out: dict[str, float] = {f"class_{c}": _flag(configured.weapon_class == c) for c in CLASSES}
    # A round past the weapon's `maxrange` does no damage.
    reach = max_range(weapon) or math.inf
    for armour, item in ARMOUR_ITEMS:
        for distance in DAMAGE_RANGES:
            lost = _damage(doc, configured.ammo, "chest", distance, item) if distance <= reach else 0.0
            out[f"damage_chest_{armour}_{distance}"] = min(lost, FULL_HEALTH) / FULL_HEALTH * 2 - 1
    for distance in HEAD_RANGES:
        lost = _damage(doc, configured.ammo, "head", distance, None) if distance <= reach else 0.0
        out[f"damage_head_{distance}"] = min(lost, FULL_HEALTH) / FULL_HEALTH * 2 - 1
    for name, value in raw.items():
        if configured.weapon_class != MELEE_CLASS or name in _MELEE_VALUES:
            out[name] = _scaled(name, value, " + ".join((weapon, *upgrades)))
    modes = set(row["fire_modes"])
    out["projectile_pellets"] = pellet_descriptor(pellets_of(doc, configured.ammo))
    out["fire_semi"] = _flag("semi" in modes)
    out["fire_full"] = _flag("full" in modes)
    out["chamber"] = _flag(played.chamber is True)
    out["drop_partial"] = _flag(played.drop_partial)
    out["cycling_burst"] = _flag("burst" in modes)
    out.update(_ability_columns(played))
    return np.asarray([out.get(name, 0.0) for name in LAYOUT], dtype=np.float32)


def _ability_columns(played: Gun) -> dict[str, float]:
    """The ability columns of a gun: 1 for an accessory that is on it, 0 for one that is not, so that a bare gun reads
    as it did before the simulator played them."""
    return {
        "ability_silencer": float(played.silenced),
        "ability_flashlight": float(played.flashlight),
        "ability_laser": float(played.laser),
    }


def gun_vector(doc: Mapping[str, Any], weapon: str, played: Gun, kit: Mapping[str, Any]) -> np.ndarray:
    """The stat vector of `weapon` (bare) as a simulator that plays another gun model for it sees it: the gun
    values (`_gun_values`, ``chamber``, ``drop_partial``) from `played`, and the recoil and spread from `kit`, the
    kit values it reads them from. The other values are `vector`'s."""
    out = dict(zip(LAYOUT, (float(x) for x in vector(doc, weapon)), strict=True))
    for name, value in {**_gun_values(played), **_kit_recoil(kit, weapon)}.items():
        out[name] = _scaled(name, value, weapon)
    out["chamber"] = _flag(played.chamber is True)
    out["drop_partial"] = _flag(played.drop_partial)
    return np.asarray([out[name] for name in LAYOUT], dtype=np.float32)


def armour_vector(doc: Mapping[str, Any], item: str | None) -> np.ndarray:
    """The armour values a player reads off a target wearing `item` (``None``: no armour), in `ARMOUR_LAYOUT`
    order: the chest, stomach and head factors, 0 to 1 as -1 to 1."""
    gear = {} if item is None else doc["gear"].get(item)
    if gear is None:
        raise WeaponStatsError(f"the table has no armour item {item!r}")
    factors = [float(gear.get(f"damagehitgroups/hitgroup_{g}", 1.0)) for g in HIT_GROUPS]
    return np.asarray([min(max(f, 0.0), 1.0) * 2 - 1 for f in factors], dtype=np.float32)


# The version of `KIT_LAYOUT`: a change of the blocks or their order raises it.
KIT_LAYOUT_VERSION: Final = 2
# The kit block that level 1 and level 2 read for a kit in their view: a known flag, the host weapon's vector, a
# flag for no underbarrel and the underbarrel weapon's vector, then a flag for no secondary and the secondary
# weapon's vector. A kit nobody saw is all 0 with the known flag at -1.
KIT_LAYOUT: Final[tuple[str, ...]] = (
    "kit_known",
    *(f"host_{name}" for name in LAYOUT),
    "underbarrel_none",
    *(f"underbarrel_{name}" for name in LAYOUT),
    "secondary_none",
    *(f"secondary_{name}" for name in LAYOUT),
)
KIT_WIDTH: Final = len(KIT_LAYOUT)


def kit_block(host: np.ndarray, under: np.ndarray | None, secondary: np.ndarray | None = None) -> np.ndarray:
    """A kit block from the host's vector, the underbarrel's (``None``: no underbarrel) and the secondary's
    (``None``: no secondary, the none row: the flag at 1 and the vector 0)."""
    side = np.zeros(len(LAYOUT), np.float32) if secondary is None else secondary.astype(np.float32)
    tail = np.concatenate([np.asarray([_flag(secondary is None)], np.float32), side])
    flags = np.asarray([1.0, _flag(under is None)], np.float32)
    if under is None:
        under = np.zeros(len(LAYOUT), np.float32)
    else:
        under = under.copy()
        under[LAYOUT.index("carriage_underbarrel")] = 1.0
    return np.concatenate([flags[:1], host, flags[1:], under, tail]).astype(np.float32)


def kit_vector(
    doc: Mapping[str, Any], weapon: str, upgrades: Sequence[str] = (), secondary: str | None = None
) -> np.ndarray:
    """The kit block of `weapon` with `upgrades`, in `KIT_LAYOUT` order, as float32. An upgrade that attaches an
    underbarrel (``attach_weapon``) fills the underbarrel part with that weapon's vector (with its reload under
    `weapon`), its ``carriage_underbarrel`` value set to 1; without one, the underbarrel part is 0 and
    ``underbarrel_none`` is 1.

    The secondary part is `vector` of `secondary`, or the none row (``secondary_none`` 1, the vector 0) for
    ``None``."""
    configured = configure(doc, weapon, upgrades)
    under = None if configured.underbarrel is None else _underbarrel_vector(doc, weapon, configured.underbarrel)
    return kit_block(vector(doc, weapon, upgrades), under, None if secondary is None else vector(doc, secondary))


def _underbarrel_vector(doc: Mapping[str, Any], host: str, launcher: str) -> np.ndarray:
    """`vector` of `launcher`, with the reload it has under `host` where the timing table holds one
    (`mapgen.sim.weapon_timings`) in place of the stand-in's."""
    out = vector(doc, launcher)
    seconds = _UNDERBARREL.get(launcher, {}).get(host, {}).get("empty")
    if seconds is not None:
        for name in ("reload_empty", "reload_tactical", "reload_low_ammo"):
            out[LAYOUT.index(name)] = _scaled(name, seconds, f"{launcher} under {host}")
    return out


def unknown_kit() -> np.ndarray:
    """The kit block of a kit not seen: all 0, with ``kit_known`` at -1."""
    out = np.zeros(KIT_WIDTH, np.float32)
    out[0] = -1.0
    return out


# The columns of `LAYOUT` that `played_vector` fills from what the simulator plays, by the switch that plays them.
# The engagement model plays the fire cycle, the magazine, the spare magazines, the reloads, the chambered round
# and whether a reload drops the old magazine for every gun; the bullet-damage switch plays the unarmoured damage
# curve (no armour is worn), the spread cone and the pellets. Recoil, the aimed zoom, the fire modes,
# the class, the armoured damage, the rack (no racking) and the mechanic descriptors are not played.
PLAYED_ALWAYS: Final = (
    "fire_cycle",
    "magazine",
    "spare_magazines",
    "reload_empty",
    "reload_tactical",
    "low_ammo",
    "reload_low_ammo",
    "reload_empty_bipod",
    "reload_tactical_bipod",
    "reload_low_ammo_bipod",
    "chamber",
    "drop_partial",
    "ability_silencer",
    "ability_flashlight",
    "ability_laser",
)
PLAYED_DAMAGE: Final = (*(f"damage_chest_none_{d}" for d in DAMAGE_RANGES), *(f"damage_head_{d}" for d in HEAD_RANGES))
PLAYED_SPREAD: Final = ("spread", "projectile_pellets")
# Pellets of one round, as the ammo's ``bulletcount`` reads (1 when the ammo sets none). The column holds
# log1p(pellets - 1) / log1p(MAX_PELLETS - 1), so a single bullet reads 0 as before the simulator played pellets.
MAX_PELLETS: Final = 64


def pellets_of(doc: Mapping[str, Any], ammo: str | None) -> int:
    """The pellets one round of `ammo` fires: its ``bulletcount``, 1 when the ammo sets none. Raises
    WeaponStatsError for a count outside 1 to `MAX_PELLETS`."""
    count = float(doc["ammo"].get(ammo, {}).get("bulletcount", 1)) if ammo is not None else 1.0
    if count != int(count) or not 1 <= count <= MAX_PELLETS:
        raise WeaponStatsError(f"the ammo {ammo!r} fires {count} pellets; 1 to {MAX_PELLETS} are supported")
    return int(count)


def pellet_descriptor(pellets: int) -> float:
    """The `projectile_pellets` column of a round of `pellets` pellets."""
    return math.log1p(pellets - 1) / math.log1p(MAX_PELLETS - 1)


def played_columns(*, bullet_damage: bool) -> tuple[str, ...]:
    """The `LAYOUT` names that `played_vector` fills, in layout order; `bullet_damage`: every round is a bullet."""
    chosen = set(PLAYED_ALWAYS)
    if bullet_damage:
        chosen.update(PLAYED_DAMAGE, PLAYED_SPREAD)
    return tuple(name for name in LAYOUT if name in chosen)


def played_vector(
    doc: Mapping[str, Any],
    weapon: str,
    played: Gun,
    *,
    bullet_damage: bool,
    theater: str = "tug",
) -> np.ndarray:
    """The stat vector of the gun the simulator plays for `weapon`, in `LAYOUT` order, as float32: the
    `played_columns` from `played` (its `mapgen.sim.kits.kit_guns` row), scaled as `vector` scales them, the damage
    (of one pellet) from the hit model (`mapgen.sim.bullet_damage.health_lost` of `theater`; nothing past the weapon's
    `maxrange`), and every other column 0. A round-by-round gun's spares are loose rounds, not magazines, so its
    ``spare_magazines`` stays 0."""
    if weapon not in doc["weapons"]:
        raise WeaponStatsError(f"the table has no weapon {weapon!r}")
    empty, tactical = _reloads(played)
    raw = {
        "fire_cycle": float(played.cycle or 0.0),
        "magazine": float(played.magazine or 0),
        "reload_empty": empty,
        "reload_tactical": tactical,
        **_other_reloads(played),
    }
    if not played.round_by_round:
        raw["spare_magazines"] = float(played.spares or 0)
    if bullet_damage:
        raw["spread"] = math.degrees(played.spread)
    out = {name: _scaled(name, value, weapon) for name, value in raw.items()}
    out["chamber"] = _flag(played.chamber is True)
    out["drop_partial"] = _flag(played.drop_partial)
    out.update(_ability_columns(played))
    if bullet_damage:
        out["projectile_pellets"] = pellet_descriptor(played.pellets)
        values = theater_values.load()
        reach = max_range(weapon) or math.inf
        for distance in DAMAGE_RANGES:
            lost = health_lost(values, weapon, "chest", distance, theater) if distance <= reach else 0
            out[f"damage_chest_none_{distance}"] = min(lost, FULL_HEALTH) / FULL_HEALTH * 2 - 1
        for distance in HEAD_RANGES:
            lost = health_lost(values, weapon, "head", distance, theater) if distance <= reach else 0
            out[f"damage_head_{distance}"] = min(lost, FULL_HEALTH) / FULL_HEALTH * 2 - 1
    return np.asarray([out.get(name, 0.0) for name in LAYOUT], dtype=np.float32)


def played_kit_vectors(
    doc: Mapping[str, Any],
    weapons: Sequence[str],
    guns: Sequence[Gun],
    *,
    bullet_damage: bool,
    theater: str = "tug",
    secondaries: Sequence[str | None] | None = None,
) -> np.ndarray:
    """len(weapons) x `KIT_WIDTH`: the kit block of each weapon with the gun the simulator plays for it (`guns`,
    one per weapon) and no underbarrel, the host part from `played_vector`. The secondary part is the table's
    `vector` of each weapon's secondary (`secondaries`, one per weapon; ``None`` or no list: the none row). The
    simulator plays no secondary, so it is not cut to the played columns."""
    if len(weapons) != len(guns):
        raise WeaponStatsError("need one played gun per weapon")
    if secondaries is not None and len(secondaries) != len(weapons):
        raise WeaponStatsError("need one secondary per weapon")
    sides = [None] * len(weapons) if secondaries is None else list(secondaries)
    blocks = [
        kit_block(
            played_vector(doc, weapon, gun, bullet_damage=bullet_damage, theater=theater),
            None,
            None if side is None else vector(doc, side),
        )
        for weapon, gun, side in zip(weapons, guns, sides, strict=True)
    ]
    return np.stack(blocks) if blocks else np.zeros((0, KIT_WIDTH), np.float32)


def kit_fingerprint() -> str:
    """The sha256 of `KIT_LAYOUT` and `fingerprint`: what a network reading kit blocks depends on."""
    return hashlib.sha256(
        dumps({"kit_layout": list(KIT_LAYOUT), "kit_layout_version": KIT_LAYOUT_VERSION, "table": fingerprint()})
    ).hexdigest()


# The kit-value keys that the stat table holds for a weapon: its rows replace them in the kit document. Other keys
# of a kit row (``ballistics/maxrange``, the recoil curves of the sights, the lean and low stamina) stay as the stock
# report gave them, because the table does not read them.
_KIT_TABLE_KEYS: Final = (
    "ammo_clip/ammo_type",
    "ammo_clip/clip_max_rounds",
    "ballistics/spread",
    "rounds_per_minute",
    "recoil/recoil_vertical_range",
    "recoil/recoil_lateral_range",
    "recoil/recoil_aim_punch",
    *level0recoil.NUMBER_DEFAULTS,
)
_KIT_TABLE_PREFIXES: Final = level0recoil.CURVES_BY_WEIGHT


def _plain(value: Any) -> Any:
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return int(value) if isinstance(value, float) and value.is_integer() else value


def kit_values_from_table(kit: Mapping[str, Any], doc: Mapping[str, Any]) -> dict[str, Any]:
    """The kit document `kit` (`mapgen.sim.kit_values`) with the rows of every firearm that the stat table holds
    rebuilt from the table: the keys of `_KIT_TABLE_KEYS` take the table's value (and the table's ammo type), a
    key the table leaves unset is dropped, and each entry names the TUG theater file. Other rows and keys are
    untouched. The item weights are those of the checkpoint theater (`mapgen.sim.theater_reads`): each weapon and
    gear item of a buy order, and each upgrade that has a weight."""
    theater_file = doc["theater"]["file"]
    out = {**kit, "weapons": dict(kit["weapons"]), "weapon_table_sha256": TABLE_SHA256}
    for weapon in sorted(out["weapons"]):
        row = doc["weapons"].get(weapon)
        if row is None:
            continue
        kept = {
            k: v
            for k, v in out["weapons"][weapon].items()
            if k not in _KIT_TABLE_KEYS and not k.startswith(_KIT_TABLE_PREFIXES)
        }
        held = {"ammo_clip/ammo_type": row["ammo"], **row["values"]}
        for key, value in held.items():
            if key in _KIT_TABLE_KEYS or key.startswith(_KIT_TABLE_PREFIXES):
                kept[key] = {"file": theater_file, "key": f"theater/weapons/{weapon}/{key}", "value": _plain(value)}
        out["weapons"][weapon] = {k: kept[k] for k in sorted(kept)}
    if "classes" in kit:
        out["item_weights"] = _checkpoint_weights(kit)
    return out


def _checkpoint_weights(kit: Mapping[str, Any]) -> dict[str, Any]:
    reads = theater_reads.load()
    cells = dict(reads["upgrade_weights"])
    for entry in (e for c in kit["classes"].values() for e in c["buy_order"]):
        name = entry["name"]
        if entry["kind"] == "gear":
            cell = reads["gear_weights"].get(name)
        else:
            cell = reads["weapons"].get(name, {}).get("weapon_weight") if entry["kind"] == "weapon" else None
        if cell is not None:
            cells[name] = cell
    out = {}
    for name in sorted(cells):
        file, _, key = str(cells[name]["source"]).partition(":")
        out[name] = {"file": file, "key": key, "value": _plain(cells[name]["value"])}
    return out


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["--kit-values"]:
        # Rebuild the firearm rows of the kit document from the committed table.
        loaded = kit_values.load()
        kit_values.VALUES_FILE.write_bytes(kit_values.to_bytes(kit_values_from_table(loaded, load())))
        return 0
    if len(args) not in (1, 2):
        print(
            "usage: python -m mapgen.sim.weapon_stats <theater path> [<out>] | --kit-values",
            file=sys.stderr,
        )
        return 2
    out = Path(args[1]) if len(args) == 2 else TABLE_FILE
    try:
        theater = theater_files.load_path(Path(args[0]))
        doc = table(theater)
    except WeaponStatsError as error:
        print(error, file=sys.stderr)
        return 1
    # The table that is played; a table written to another path is only read.
    # `mapgen.sim.items` checks this itself, after it has read the timings that need the new table.
    if out == TABLE_FILE and not os.environ.get(items.MAKING):
        check_timings(doc)
    out.write_bytes(_stats_json(doc))
    _slots_file(out).write_bytes(dumps(doc[SLOTS_KEY]))
    # A file of its own: `mapgen.sim.items` and the kit values pin the bytes of the table.
    fade = _night_vision_fade(theater, doc["night_vision"])
    out.with_name(FADE_FILE).write_bytes(dumps({"theater": doc["theater"], "fade": fade}))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "ARMOUR_ITEMS",
    "ARMOUR_LAYOUT",
    "CLASSES",
    "CONTINUOUS",
    "DAMAGE_RANGES",
    "DESCRIPTOR_BLOCKS",
    "FLASHLIGHT",
    "HEAD_RANGES",
    "HIT_GROUPS",
    "INTERIM_BY_FEED",
    "INTERIM_STAND_INS",
    "KIT_GEAR",
    "KIT_LAYOUT",
    "KIT_LAYOUT_VERSION",
    "KIT_WIDTH",
    "LASER",
    "LATERAL_KICK_KEY",
    "LAYOUT",
    "LAYOUT_VERSION",
    "MAX_PELLETS",
    "MELEE_COLUMNS",
    "PLAYED_ALWAYS",
    "PLAYED_DAMAGE",
    "PLAYED_SPREAD",
    "RECOIL_WEIGHTS",
    "SCALES",
    "SCHEMA_VERSION",
    "SILENCER",
    "SLOTS_KEY",
    "SPREAD_KEY",
    "TABLE_FILE",
    "VERTICAL_KICK_KEY",
    "Configured",
    "WeaponStatsError",
    "armour_vector",
    "check_ranges",
    "configurations",
    "configure",
    "fingerprint",
    "fitted_values",
    "gun",
    "gun_vector",
    "kit_fingerprint",
    "kit_values_from_table",
    "kit_vector",
    "load",
    "pellet_descriptor",
    "pellets_of",
    "played_columns",
    "played_kit_vectors",
    "played_vector",
    "raw_values",
    "row",
    "scaled_bounds",
    "single_reload",
    "stand_in",
    "table",
    "table_json",
    "unknown_kit",
    "vector",
]
