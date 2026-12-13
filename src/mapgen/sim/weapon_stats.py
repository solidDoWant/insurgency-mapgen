"""The weapon stat table of the server's theater, and the stat vector a network reads for a configured weapon.

`table` reads a theater (``mapgen.build.theater``: the weapons, ammo, weapon upgrades and gear, with the
``#base`` files and the ``import`` chains merged as the engine does) into a document of numbers and names only.
It holds no other theater text, so it may be committed (principle 1). ``python -m mapgen.sim.weapon_stats
<theater path> [<out>]`` rewrites `TABLE_FILE` from a theater path (the server's TUG theater; see
``docs/design/game-mechanics.md``, "Weapon stat vector"). The same theater gives byte-identical output.

`vector` is the one path from a table to a network input. It reads the weapon as configured: the weapon, then
its upgrades in order (``ammo_type_override``, ``magsize_override``, the optic's ``fov_wpn_scope``,
``reload_speed``; ``attach_weapon`` names the underbarrel weapon, `Configured.underbarrel`), then the ammo.
A value is in the vector only when the simulator uses it. The mechanic-descriptor blocks (`DESCRIPTOR_BLOCKS`)
hold a place in the layout and stay 0 until the simulator plays their mechanic.

Each value has a fixed scale to about [-1, 1]: one-hots and flags are -1 or 1, damage is health / 100 * 2 - 1,
and every other value is affine on its own range (``linear``) or on the range of log(1 + x) (``log1p``). The
ranges come from every weapon of the table, bare and with each upgrade it allows, when the table is
regenerated (`scales`); they are written into the table and never fitted at run time.

The theater holds no reload or rack times. Until they are measured for every weapon, a weapon takes them from
a measured weapon of its class (`INTERIM_STAND_INS`), divided by the upgrades' ``reload_speed``.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.build import theater as theater_files
from mapgen.sim.aimed_zoom import DEFAULT_FOV, aimed_fov
from mapgen.sim.bullet_damage import FULL_HEALTH, health_lost_cells
from mapgen.sim.guns import GUNS, Gun

SCHEMA_VERSION: Final = 1
TABLE_FILE: Final = Path(__file__).with_name("weapon_stats.json")

# The weapon classes of the class one-hot; any other class takes the "other" slot.
CLASSES: Final = (
    "rifle_automatic_fire",
    "rifle_controlled_fire",
    "smg",
    "lmg",
    "sniper_rifle",
    "shotgun",
    "pistol",
    "launcher",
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

# Interim: the reload, chamber and rack values of a weapon whose own are not measured come from this measured
# weapon of its class (rows of `mapgen.sim.guns.GUNS`, the same weapons `mapgen.sim.kits.STAND_INS` picks).
# A measurement of every drawable weapon replaces this table.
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

# The keys kept from each section. A key ending in "/" keeps every key under it.
_WEAPON_KEYS: Final = (
    "rounds_per_minute",
    "weapon_weight",
    "ammo_clip/clip_max_rounds",
    "ammo_clip/clip_default",
    "ballistics/spread",
    "ballistics/bulletcount",
    "fov/fov_plr_ironsight",
    "recoil/recoil_vertical_range",
    "recoil/recoil_lateral_range",
    "recoil/recoil_aim_punch",
    "recoil/recoil_punch_additive_factor",
    "recoil/recoil_punch_additive_max",
    "recoil/recoil_rest_rate",
    "recoil/recoil_additional_rest_per_shot",
    "recoil/recoil_rest_max_shots",
    "recoil/recoil_rest_delay",
    "recoil/recoil_shot_reset_time",
    "recoil/recoilbasefracbyweight/",
    "recoil/recoilmovefracbyweight/",
    "recoil/recoilstandfracbyweight/",
    "recoil/recoilcrouchfracbyweight/",
    "recoil/recoilmaxfracbyweight/",
)
_AMMO_KEYS: Final = ("damage/", "penetrationpower/", "penetrationdamage/", "damagehitgroups/")
_GEAR_KEYS: Final = ("penetration_power_loss", "damagehitgroups/")
_PLAYER_KEYS: Final = ("damage/damagehitgroups/",)
_UPGRADE_KEYS: Final = ("magsize_override", "reload_speed", "optics_fov_override/fov_wpn_scope")
_UPGRADE_NAMES: Final = ("ammo_type_override", "attach_weapon")

# The recoil values the simulator reads (`mapgen.sim.level0recoil.table_of`), with the engine's default.
_RECOIL_NUMBERS: Final = (
    ("recoil_rest_rate", "recoil/recoil_rest_rate", 3.0),
    ("recoil_rest_delay", "recoil/recoil_rest_delay", 0.0),
    ("recoil_additive_factor", "recoil/recoil_punch_additive_factor", 1.0),
    ("recoil_additive_max", "recoil/recoil_punch_additive_max", 0.0),
    ("recoil_rest_per_shot", "recoil/recoil_additional_rest_per_shot", 0.0),
    ("recoil_rest_max_shots", "recoil/recoil_rest_max_shots", -1.0),
    ("recoil_reset_time", "recoil/recoil_shot_reset_time", 0.2),
)
_RECOIL_CURVES: Final = ("base", "move", "stand", "crouch", "max")

# Every continuous value of the vector and its scale kind; the order is the layout order.
CONTINUOUS: Final[tuple[tuple[str, str], ...]] = (
    ("fire_cycle", "log1p"),
    ("magazine", "log1p"),
    ("spare_magazines", "log1p"),
    ("reload_empty", "log1p"),
    ("reload_tactical", "log1p"),
    ("spread", "log1p"),
    ("recoil_vertical", "linear"),
    ("recoil_lateral_span", "linear"),
    ("recoil_aim_punch", "linear"),
    *((name, "linear") for name, _, _ in _RECOIL_NUMBERS),
    *((f"recoil_{curve}_at_weight", "linear") for curve in _RECOIL_CURVES),
    ("aimed_zoom", "log1p"),
    ("rack", "log1p"),
    ("weight", "linear"),
    ("pellets", "log1p"),
)
_FLAGS_AFTER_FIRE: Final = ("fire_semi", "fire_full")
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
        ("automatic", "semi", "burst", "burst_count", "burst_delay", "bolt", "pump", "round_by_round", "closed_bolt"),
    ),
)
ARMOUR_LAYOUT: Final = ("armour_chest", "armour_stomach", "armour_head", "armour_penetration_loss")


def _damage_names() -> Iterator[str]:
    for armour, _ in ARMOUR_ITEMS:
        for distance in DAMAGE_RANGES:
            yield f"damage_chest_{armour}_{distance}"
    for distance in HEAD_RANGES:
        yield f"damage_head_{distance}"


LAYOUT: Final[tuple[str, ...]] = (
    *(f"class_{c}" for c in CLASSES),
    "class_other",
    *_damage_names(),
    *(name for name, _ in CONTINUOUS),
    *_FLAGS_AFTER_FIRE,
    "travels",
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


def _upgrade(definition: theater_files.Node) -> dict[str, Any] | None:
    values = _keep(_flat(definition), _UPGRADE_KEYS)
    names = {key: _name(definition, key) for key in _UPGRADE_NAMES}
    if not values and not any(names.values()):
        return None
    allowed = definition.child("allowed_weapons")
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
        **names,
        "allowed_weapons": sorted(
            {c.value.strip().lower() for c in allowed.children if c.value} if allowed is not None else set()
        ),
        "scope_by_weapon": scopes,
        "values": values,
    }


def table(theater: theater_files.Theater) -> dict[str, Any]:
    """The stat table of `theater`: numbers and names only, see the module docstring."""
    weapons = {}
    for d in _section(theater, "weapons"):
        weapons[d.name.lower()] = {
            "class": _name(d, "weapon_class"),
            "type": _name(d, "weapon_type"),
            "ammo": _name(d, "ammo_clip/ammo_type"),
            "fire_modes": _fire_modes(d),
            "values": _keep(_flat(d), _WEAPON_KEYS),
        }
    ammo = {d.name.lower(): _keep(_flat(d), _AMMO_KEYS) for d in _section(theater, "ammo", theater_files.AMMO_CURVES)}
    gear = {d.name.lower(): _keep(_flat(d), _GEAR_KEYS) for d in _section(theater, "player_gear")}
    upgrades = {}
    for d in _section(theater, "weapon_upgrades"):
        got = _upgrade(d)
        if got is not None:
            upgrades[d.name.lower()] = got
    player_block = theater.root.child(theater_files.PLAYER_SECTION)
    player = _keep(_flat(player_block), _PLAYER_KEYS) if player_block is not None else {}
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "theater": {"file": theater.entry, "merged_sha256": theater.merged_sha256()},
        "weapons": weapons,
        "ammo": ammo,
        "gear": {k: v for k, v in gear.items() if v},
        "upgrades": upgrades,
        "player": player,
    }
    doc["scales"] = scales(doc)
    return doc


def table_json(theater: theater_files.Theater) -> bytes:
    return dumps(table(theater))


def load(path: Path = TABLE_FILE) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise WeaponStatsError(f"{path} has schema {doc.get('schema_version')}, not {SCHEMA_VERSION}")
    return dict(doc)


# --- the configured weapon --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Configured:
    """A weapon with its upgrades applied: what the vector reads."""

    weapon: str
    weapon_class: str | None
    weapon_type: str | None
    ammo: str | None
    magazine: float
    reload_speed: float
    scope_fov: float
    underbarrel: str | None


def configure(doc: Mapping[str, Any], weapon: str, upgrades: Sequence[str] = ()) -> Configured:
    """`weapon` of the table with `upgrades` applied in order. Raises `WeaponStatsError` for an unknown weapon or
    upgrade, or an upgrade whose ``allowed_weapons`` leaves the weapon out."""
    row = doc["weapons"].get(weapon)
    if row is None:
        raise WeaponStatsError(f"the table has no weapon {weapon!r}")
    values = row["values"]
    ammo = row["ammo"]
    magazine = float(values.get("ammo_clip/clip_max_rounds", 0.0))
    speed, scope, underbarrel = 1.0, 0.0, None
    for name in upgrades:
        upgrade = doc["upgrades"].get(name)
        if upgrade is None:
            raise WeaponStatsError(f"the table has no upgrade {name!r} that changes a weapon's stats")
        if upgrade["allowed_weapons"] and weapon not in upgrade["allowed_weapons"]:
            raise WeaponStatsError(f"{name} does not fit {weapon}")
        own = upgrade["values"]
        ammo = upgrade["ammo_type_override"] or ammo
        magazine = float(own.get("magsize_override", magazine))
        speed *= float(own.get("reload_speed", 1.0))
        scope = float(upgrade["scope_by_weapon"].get(weapon, own.get("optics_fov_override/fov_wpn_scope", scope)))
        underbarrel = upgrade["attach_weapon"] or underbarrel
    if speed <= 0:
        raise WeaponStatsError(f"{weapon}: the upgrades give a reload speed of {speed}")
    return Configured(weapon, row["class"], row["type"], ammo, magazine, speed, scope, underbarrel)


def _stand_in(configured: Configured) -> Gun:
    own = GUNS.get(configured.weapon)
    if own is not None and not own.missing() and own.rack is not None:
        return own
    return GUNS[INTERIM_STAND_INS.get(configured.weapon_class or "", INTERIM_DEFAULT)]


def _reloads(gun: Gun, magazine: float) -> tuple[float, float]:
    """The (empty, tactical) reload seconds of a stand-in row for a weapon of `magazine` rounds."""
    if gun.round_by_round:
        loads = (gun.first_round or 0.0) + (gun.per_round or 0.0) * max(magazine - 1.0, 0.0)
        return loads + (gun.chamber_time or 0.0), loads
    return float(gun.empty or 0.0), float(gun.tactical or gun.empty or 0.0)


def _curve(values: Mapping[str, Any], prefix: str, x: float) -> float:
    points = sorted((float(k[len(prefix) :]), float(v)) for k, v in values.items() if k.startswith(prefix))
    if not points:
        return 1.0
    return float(np.interp(x, [p[0] for p in points], [p[1] for p in points]))


def _pair(values: Mapping[str, Any], key: str) -> tuple[float, float]:
    got = values.get(key, [0.0, 0.0])
    if isinstance(got, float | int):
        return float(got), float(got)
    return float(got[0]), float(got[-1])


def _damage(doc: Mapping[str, Any], ammo: str | None, group: str, distance: float, gear: str | None) -> float:
    cells = doc["ammo"].get(ammo) if ammo is not None else None
    if not cells or not any(k.startswith("damage/") for k in cells):
        return 0.0
    item = None if gear is None else doc["gear"].get(gear, {})
    try:
        return float(health_lost_cells(cells, doc["player"], group, distance, item))
    except ValueError:
        return 0.0


def raw_values(doc: Mapping[str, Any], configured: Configured) -> dict[str, float]:
    """The continuous values of the configured weapon before scaling, by `CONTINUOUS` name."""
    values = doc["weapons"][configured.weapon]["values"]
    stand_in = _stand_in(configured)
    rpm = float(values.get("rounds_per_minute", 0.0))
    cycle = 60.0 / rpm if rpm > 0 else float(stand_in.cycle or 0.0)
    empty, tactical = _reloads(stand_in, configured.magazine)
    spread = _pair(values, "ballistics/spread")
    vertical, lateral, punch = (
        _pair(values, f"recoil/recoil_{k}") for k in ("vertical_range", "lateral_range", "aim_punch")
    )
    weight = float(values.get("weapon_weight", 0.0))
    if configured.scope_fov > 0:
        aimed = configured.scope_fov
    elif "fov/fov_plr_ironsight" in values:
        aimed = aimed_fov(DEFAULT_FOV, float(values["fov/fov_plr_ironsight"]))
    else:
        aimed = DEFAULT_FOV
    if not 0.0 < aimed < 180.0:
        raise WeaponStatsError(f"{configured.weapon}: the aimed FOV {aimed} is outside 0 to 180 degrees")
    out = {
        "fire_cycle": cycle,
        "magazine": configured.magazine,
        "spare_magazines": float(values.get("ammo_clip/clip_default", 0.0)),
        "reload_empty": empty / configured.reload_speed,
        "reload_tactical": tactical / configured.reload_speed,
        "spread": max(spread),
        "recoil_vertical": (vertical[0] + vertical[1]) / 2,
        "recoil_lateral_span": abs(lateral[1] - lateral[0]),
        "recoil_aim_punch": (punch[0] + punch[1]) / 2,
        **{name: float(values.get(key, default)) for name, key, default in _RECOIL_NUMBERS},
        **{
            f"recoil_{curve}_at_weight": _curve(values, f"recoil/recoil{curve}fracbyweight/", weight)
            for curve in _RECOIL_CURVES
        },
        "aimed_zoom": math.tan(math.radians(DEFAULT_FOV) / 2) / math.tan(math.radians(aimed) / 2),
        "rack": float(stand_in.rack or 0.0),
        "weight": weight,
        "pellets": float(values.get("ballistics/bulletcount", 1.0)),
    }
    return out


def _configurations(doc: Mapping[str, Any]) -> Iterator[Configured]:
    """Every weapon of the table bare and with each single upgrade that fits it, in name order."""
    for weapon in sorted(doc["weapons"]):
        yield configure(doc, weapon)
        for name in sorted(doc["upgrades"]):
            allowed = doc["upgrades"][name]["allowed_weapons"]
            if weapon in allowed:
                yield configure(doc, weapon, [name])


def scales(doc: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The scale of each continuous value: its kind and the range over `_configurations`, and the range of the
    armour penetration loss over the gear."""
    seen: dict[str, list[float]] = {name: [] for name, _ in CONTINUOUS}
    for configured in _configurations(doc):
        for name, value in raw_values(doc, configured).items():
            seen[name].append(value)
    out = {
        name: {"kind": kind, "lo": min(seen[name], default=0.0), "hi": max(seen[name], default=0.0)}
        for name, kind in CONTINUOUS
    }
    losses = [float(g.get("penetration_power_loss", 0.0)) for g in doc["gear"].values()] or [0.0]
    out["armour_penetration_loss"] = {"kind": "log1p", "lo": min(0.0, *losses), "hi": max(losses)}
    return out


def _scaled(scale: Mapping[str, Any], value: float) -> float:
    lo, hi, x = float(scale["lo"]), float(scale["hi"]), value
    if scale["kind"] == "log1p":
        lo, hi, x = (math.log1p(max(v, 0.0)) for v in (lo, hi, x))
    if hi <= lo:
        return 0.0
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def _flag(on: bool) -> float:
    return 1.0 if on else -1.0


def vector(doc: Mapping[str, Any], weapon: str, upgrades: Sequence[str] = ()) -> np.ndarray:
    """The stat vector of `weapon` with `upgrades`, in `LAYOUT` order, as float32."""
    configured = configure(doc, weapon, upgrades)
    row = doc["weapons"][weapon]
    raw = raw_values(doc, configured)
    out: dict[str, float] = {f"class_{c}": _flag(configured.weapon_class == c) for c in CLASSES}
    out["class_other"] = _flag(configured.weapon_class not in CLASSES)
    for armour, item in ARMOUR_ITEMS:
        for distance in DAMAGE_RANGES:
            lost = _damage(doc, configured.ammo, "chest", distance, item)
            out[f"damage_chest_{armour}_{distance}"] = min(lost, FULL_HEALTH) / FULL_HEALTH * 2 - 1
    for distance in HEAD_RANGES:
        lost = _damage(doc, configured.ammo, "head", distance, None)
        out[f"damage_head_{distance}"] = min(lost, FULL_HEALTH) / FULL_HEALTH * 2 - 1
    for name, value in raw.items():
        out[name] = _scaled(doc["scales"][name], value)
    modes = set(row["fire_modes"])
    out["fire_semi"] = _flag("semi" in modes)
    out["fire_full"] = _flag("full" in modes)
    out["travels"] = _flag(configured.weapon_type == "projectile")
    return np.asarray([out.get(name, 0.0) for name in LAYOUT], dtype=np.float32)


def armour_vector(doc: Mapping[str, Any], item: str | None) -> np.ndarray:
    """The armour values a player reads off a target wearing `item` (``None``: no armour), in `ARMOUR_LAYOUT`
    order: the chest, stomach and head factors (0 to 1 as -1 to 1) and the penetration loss."""
    gear = {} if item is None else doc["gear"].get(item)
    if gear is None:
        raise WeaponStatsError(f"the table has no armour item {item!r}")
    factors = [float(gear.get(f"damagehitgroups/hitgroup_{g}", 1.0)) for g in ("chest", "stomach", "head")]
    loss = float(gear.get("penetration_power_loss", 0.0))
    values = [min(max(f, 0.0), 1.0) * 2 - 1 for f in factors]
    values.append(_scaled(doc["scales"]["armour_penetration_loss"], loss))
    return np.asarray(values, dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (1, 2):
        print("usage: python -m mapgen.sim.weapon_stats <theater path> [<out>]", file=sys.stderr)
        return 2
    out = Path(args[1]) if len(args) == 2 else TABLE_FILE
    out.write_bytes(table_json(theater_files.load_path(Path(args[0]))))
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
    "HEAD_RANGES",
    "INTERIM_STAND_INS",
    "LAYOUT",
    "SCHEMA_VERSION",
    "TABLE_FILE",
    "Configured",
    "WeaponStatsError",
    "armour_vector",
    "configure",
    "load",
    "raw_values",
    "scales",
    "table",
    "table_json",
    "vector",
]
