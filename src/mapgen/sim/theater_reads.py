"""Weapon and player values that the theater holds and the simulator reads: weight, bipod, sights, optics, melee, range
cut-off, tracer ammunition and hold-breath ("focus") rules.

``python -m mapgen.sim.theater_reads <theater path> [<out>]`` reads a theater (``mapgen.build.theater``, with the
``#base`` and ``import`` chains merged as the engine does) and rewrites `READS_FILE`. The file holds numbers,
definition names and key paths only, never theater text (principle 1). Each value records the theater file name
(its name only) and the key path it was read at. The output is sorted, so the same theater gives the same bytes.
"""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path
from typing import Any, Final

from mapgen.analyze.output import dumps
from mapgen.build import theater as theater_files
from mapgen.build.theater import Node

SCHEMA_VERSION: Final = 5
READS_FILE: Final = Path(__file__).with_name("theater_reads.json")
# The thrown and launched items. A file of their own: `READS_FILE` is a source of the gun and recoil models.
ITEMS_FILE: Final = Path(__file__).with_name("theater_items.json")
ITEMS_SCHEMA_VERSION: Final = 3
# How a person's gun points: free aim, sway and what holding the breath does to them. A file of their own, as the items.
HANDLING_FILE: Final = Path(__file__).with_name("theater_handling.json")
HANDLING_SCHEMA_VERSION: Final = 1

_BIPOD_KEYS: Final = ("bipod_length", "bipod_height", "bipod_yaw_limit", "bipod_pitch_min", "bipod_pitch_max")
_WEAPON_SCALARS: Final = ("weapon_weight", "fire_cycle", "rounds_per_minute")
_SIGHTS_KEYS: Final = ("in_time", "out_time")
_MELEE_KEYS: Final = ("MeleeRange", "MeleeDamage", "MeleeDamageBehindBonus", "MeleeWeaponIdleTime")
_BIPOD_SWAY_KEYS: Final = (
    "sway_radius_bipod_frac",
    "sway_speed_bipod_frac",
    "sway_radius_stand_frac",
    "sway_radius_ironsight_frac",
    "sway_speed_ironsight_frac",
)
_FOV_KEYS: Final = ("fov_wpn_scope", "fov_wpn_ironsight", "fov_wpn_focus")
_OPTIC_KEYS: Final = ("optic_paralax_distance", "optic_reticle_size")
_TRACER_KEYS: Final = ("tracer_frequency", "tracer_lowammo")
# The one kind of ammunition whose rounds the client draws as a line.
_TRACER_TYPE: Final = "whiz_with_line"
_THROW_KEYS: Final = (
    "GrenadeThrowSpeed",
    "GrenadeThrowSpeedProne",
    "GrenadeRollSpeed",
    "GrenadeRollSpeedProne",
    "GrenadeRollUpSpeed",
    "GrenadeRollUpSpeedProne",
)
_WEAPON_NAMES: Final = ("weapon_class", "weapon_type", "import", "weapon_slot")
_EXPLOSIVE_KEYS: Final = (
    "DetonateDamage",
    "DetonateDamageRadius",
    "DetonatePenetrationRadius",
    "DetonateFlashDuration",
    "FlashDelay",
    "FuseTime",
    "ArmDelay",
    "Health",
    "ReactExplosions",
    "ImpactDetonation",
    "Cookable",
    "Gravity",
    "Elasticity",
    "RocketStartSpeed",
    "RocketAcceleration",
    "RocketTopSpeed",
    "RocketWobble",
    "RocketWobbleFrequency",
    "AreaDamageTime",
    "AreaDamageFrequency",
    "AreaDamageMinRadius",
    "AreaDamageMaxRadius",
    "AreaDamageGrowSpeed",
    "AreaDamageAmount",
)
_CURVES: Final = (
    ("player_settings", "weight"),
    ("player_settings", "speed", "AccelerationByWeight"),
    ("player_settings", "speed", "DecelerationByWeight"),
    ("player_settings", "speed", "FrictionByWeight"),
    ("player_settings", "focus", "FocusTimeStamina"),
    ("player_settings", "focus", "FocusCooldownStamina"),
    ("player_settings", "focus", "FocusEffectivenessStamina"),
)


def _number(text: str | None) -> float | None:
    try:
        return None if text is None else float(text)
    except ValueError:
        return None


def _cell(node: Node | None) -> dict[str, Any] | None:
    """One value with its source, or None when the key is missing or not a number."""
    if node is None or node.value is None:
        return None
    value = _number(node.value)
    if value is None:
        return None
    return {"value": value, "source": f"{node.file}:{'/'.join(node.path[1:])}"}


def _pick(block: Node | None, names: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if block is None:
        return out
    for name in names:
        cell = _cell(block.child(name))
        if cell is not None:
            out[name] = cell
    return out


def _abilities(definition: Node) -> list[str]:
    return [a.strip() for a in (definition.leaf("weapon_abilities") or "").split(",")]


def _weapon(definition: Node) -> dict[str, Any]:
    row: dict[str, Any] = _pick(definition, _WEAPON_SCALARS)
    cutoff = _cell((definition.child("ballistics") or Node("", None, [], "", ())).child("maxrange"))
    if cutoff is not None:
        row["maxrange"] = cutoff
    if "bipod" in _abilities(definition):
        row["built_in_bipod"] = True
    if "ironsight" in _abilities(definition):
        # Seconds to raise and to lower the sights, and what they leave of a round's kick.
        sights: dict[str, Any] = _pick(definition.child("ironsights"), _SIGHTS_KEYS)
        sights.update(_pick(definition.child("recoil"), ("recoil_ironsight_frac",)))
        sights["recoil_by_weight"] = _curve(_walk(definition, ("recoil", "RecoilIronSightFracByWeight")))
        row["sights"] = sights
    melee = _pick(definition.child("melee"), _MELEE_KEYS)
    if melee:
        row["melee"] = melee
    return row


def _curve(node: Node | None) -> list[dict[str, Any]]:
    points = []
    for child in node.children if node is not None else []:
        x, y = _number(child.name), _number(child.value)
        if x is not None and y is not None:
            points.append({"x": x, "y": y, "source": f"{child.file}:{'/'.join(child.path[1:])}"})
    return sorted(points, key=lambda p: p["x"])


def _walk(root: Node, path: tuple[str, ...]) -> Node | None:
    node: Node | None = root
    for part in path:
        node = node.child(part) if node is not None else None
    return node


def document(theater: theater_files.Theater) -> dict[str, Any]:
    root = theater.root
    weapons = {
        d.name: _weapon(d) for d in theater_files.resolve_imports(root.child("weapons") or Node("", None, [], "", ()))
    }
    weapons = {name: row for name, row in weapons.items() if row}
    base = {
        d.name: d
        for d in theater_files.resolve_imports(root.child("weapons") or Node("", None, [], "", ()), include_base=True)
    }
    template = base.get("weapon_base")
    upgrades = theater_files.resolve_imports(
        root.child("weapon_upgrades") or Node("", None, [], "", ()), include_base=True
    )
    optics: dict[str, Any] = {}
    upgrade_weights: dict[str, Any] = {}
    bipods: dict[str, Any] = {}
    for up in upgrades:
        weight = _cell(up.child("weight"))
        if weight is not None and weight["value"] != 0:
            upgrade_weights[up.name] = weight
        fov = up.child("optics_fov_override")
        if up.leaf("upgrade_slot") == "optics" and fov is not None:
            allowed = up.child("allowed_weapons")
            row: dict[str, Any] = {
                "fov": _pick(fov, _FOV_KEYS),
                "allowed": sorted(c.value or "" for c in (allowed.children if allowed else [])),
            }
            row.update(_pick(up.child("optics"), _OPTIC_KEYS))
            row["fov_overrides"] = sorted(c.name for c in fov.children if c.value is None)
            optics[up.name] = row
        if up.leaf("weapon_abilities") == "bipod" and up.child("allowed_weapons") is not None:
            allowed = up.child("allowed_weapons")
            assert allowed is not None
            bipods[up.name] = {"allowed": sorted(c.value or "" for c in allowed.children)}
    rounds = theater_files.resolve_imports(root.child("ammo") or Node("", None, [], "", ()), theater_files.AMMO_CURVES)
    tracers = {
        d.name.lower(): _pick(d, _TRACER_KEYS) for d in rounds if (d.leaf("tracer_type") or "").lower() == _TRACER_TYPE
    }
    worn = theater_files.resolve_imports(root.child("player_gear") or Node("", None, [], "", ()))

    def gear(key: str) -> dict[str, Any]:
        return dict(sorted((d.name, cell) for d in worn if (cell := _cell(d.child(key))) is not None))

    return {
        "schema_version": SCHEMA_VERSION,
        "gear_weights": gear("gear_weight"),
        # What each worn item multiplies blast damage by. An item without the key is not here; its factor is 1.
        "gear_blast_factors": gear("explosive_damage_frac"),
        "upgrade_weights": dict(sorted(upgrade_weights.items())),
        "theater": Path(theater.entry).name,
        "theater_sha256": theater.merged_sha256(),
        "weapons": dict(sorted(weapons.items())),
        "bipod": {
            "template": _pick(template, _BIPOD_KEYS) if template else {},
            "sway": _pick(_walk(template, ("sway",)) if template else None, _BIPOD_SWAY_KEYS),
            "recoil_by_weight": _curve(_walk(template, ("recoil", "RecoilBipodFracByWeight")) if template else None),
            "upgrades": dict(sorted(bipods.items())),
        },
        "optics": dict(sorted(optics.items())),
        # The ammunition that draws a line: which rounds of the gun do, by the count in it.
        "tracers": dict(sorted(tracers.items())),
        "player": {
            "min_weight": _cell(_walk(root, ("player_settings", "weight", "min_weight"))),
            "max_weight": _cell(_walk(root, ("player_settings", "weight", "max_weight"))),
            "curves": {"/".join(p[1:]): _curve(_walk(root, p)) for p in _CURVES[1:]},
        },
    }


def items(theater: theater_files.Theater) -> dict[str, Any]:
    """What a player throws or fires from the explosive slot or an under-barrel tube: each such weapon with the class
    and the base it names and its throw speeds, and each explosive definition with its values."""
    root = theater.root
    empty = Node("", None, [], "", ())
    weapons: dict[str, Any] = {}
    for definition in theater_files.resolve_imports(root.child("weapons") or empty):
        block = definition.child("explosives")
        entity = block.leaf("entity") if block is not None else None
        if entity is None:
            continue
        row: dict[str, Any] = {name: definition.leaf(name) for name in _WEAPON_NAMES if definition.leaf(name)}
        row["entity"] = entity
        row["throw"] = _pick(block, _THROW_KEYS)
        weapons[definition.name] = row
    explosives: dict[str, Any] = {}
    for definition in theater_files.resolve_imports(root.child("explosives") or empty):
        row = _pick(definition, _EXPLOSIVE_KEYS)
        # What a player loses to its touch, by its speed.
        row["ImpactDamage"] = _curve(definition.child("ImpactDamage"))
        if definition.leaf("entity_class"):
            row["entity_class"] = definition.leaf("entity_class")
        explosives[definition.name] = row
    return {
        "schema_version": ITEMS_SCHEMA_VERSION,
        "theater": Path(theater.entry).name,
        "theater_sha256": theater.merged_sha256(),
        "weapons": dict(sorted(weapons.items())),
        "explosives": dict(sorted(explosives.items())),
    }


_FREE_AIM_KEYS: Final = (
    "freeaim_distance",
    "freeaim_distance_ads",
    "freeaim_screenratio",
    "freeaim_ads",
    "freeaim_frac",
)
_SWAY_KEYS: Final = (
    "sway_speed",
    "sway_radius_stand_frac",
    "sway_radius_crouch_frac",
    "sway_radius_prone_frac",
    "sway_radius_lean_frac",
    "sway_radius_bipod_frac",
    "sway_radius_ironsight_frac",
    "sway_speed_ironsight_frac",
    "sway_speed_bipod_frac",
    "sway_amount_focus_frac",
    "sway_speed_focus_frac",
    "sway_amount_focus_penalty",
    "sway_speed_focus_penalty",
    "sway_screen_ads_ratio",
    "sway_viewmodel_ratio",
    "sway_viewmodel_ads_ratio",
    "sway_radius_interp_speed",
)
_SWAY_CURVES: Final = (
    "SwayRadiusByStamina",
    "SwaySpeedByStamina",
    "SwayRadiusFracBySpeed",
    "SwaySpeedFracBySpeed",
    "SwayRadiusBySuppression",
    "SwaySpeedBySuppression",
)


def _values(block: Node | None, names: tuple[str, ...]) -> dict[str, float]:
    return {name: cell["value"] for name, cell in _pick(block, names).items()}


def handling(theater: theater_files.Theater) -> dict[str, Any]:
    """How the gun of a person points beside the view: each weapon's free aim and sway with its base's values, and what
    each upgrade multiplies them by. Values only: every key stands at `weapons/<weapon or its base>/<block>/<key>`."""
    root = theater.root
    empty = Node("", None, [], "", ())
    weapons: dict[str, Any] = {}
    for definition in theater_files.resolve_imports(root.child("weapons") or empty):
        sway = definition.child("sway")
        style = sway.leaf("sway_style") if sway is not None else None
        weapons[definition.name] = {
            "free_aim": _values(definition.child("freeaim"), _FREE_AIM_KEYS),
            "fov": _values(definition.child("fov"), ("fov_wpn_default",)),
            "recoil": _values(definition.child("recoil"), ("recoil_freeaim_frac", "recoil_focus_frac")),
            "sway_noise": (style or "").strip() == "noise",
            "sway": _values(sway, _SWAY_KEYS),
            "curves": {
                name: [[p["x"], p["y"]] for p in _curve(_walk(definition, ("sway", name)))] for name in _SWAY_CURVES
            },
        }
    upgrades: dict[str, Any] = {}
    for up in theater_files.resolve_imports(root.child("weapon_upgrades") or empty):
        row: dict[str, float] = _values(up.child("freeaim"), ("freeaim_distance_frac",))
        row.update(_values(up.child("sway"), ("sway_radius_frac", "sway_speed_frac")))
        if row:
            upgrades[up.name] = row
    return {
        "schema_version": HANDLING_SCHEMA_VERSION,
        "theater": Path(theater.entry).name,
        "theater_sha256": theater.merged_sha256(),
        "weapons": dict(sorted(weapons.items())),
        "upgrades": dict(sorted(upgrades.items())),
    }


@cache
def load_handling() -> dict[str, Any]:
    """The committed `HANDLING_FILE`, read once. Every caller gets the same one, so none may change it."""
    return json.loads(HANDLING_FILE.read_text())


@cache
def load_items() -> dict[str, Any]:
    """The committed `ITEMS_FILE`, read once. Every caller gets the same one, so none may change it."""
    return json.loads(ITEMS_FILE.read_text())


@cache
def load() -> dict[str, Any]:
    """The committed document, read from its file once: the stats and the weight of each gun and kit ask for it. Every
    caller gets the same one, so none may change it."""
    return json.loads(READS_FILE.read_text())


def main(argv: list[str]) -> int:
    documents = ((READS_FILE, document), (ITEMS_FILE, items), (HANDLING_FILE, handling))
    if not 1 <= len(argv) <= 1 + len(documents):
        print(
            "usage: python -m mapgen.sim.theater_reads <theater path> [<out> [<items out> [<handling out>]]]",
            file=sys.stderr,
        )
        return 2
    theater = theater_files.load_path(Path(argv[0]))
    # With paths of its own the committed files stay, and only the documents that have a path are written.
    paths = [Path(p) for p in argv[1:]] or [file for file, _ in documents]
    for path, (_, make) in zip(paths, documents, strict=False):
        path.write_bytes(dumps(make(theater)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
