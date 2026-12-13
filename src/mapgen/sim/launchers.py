"""The launcher table: per-weapon numbers for every rocket and grenade launcher of the server's theater.

`document` reads a merged theater (`mapgen.build.theater`) and writes one row for each weapon that fires a
projectile: the rockets (``weapon_class`` ``launcher``, explosive slot), the underbarrel grenade launchers
(primary slot) and the standalone grenade launchers. Each row holds:

- ``carry``: ``separate`` (a weapon of its own) or ``underbarrel`` with the upgrades that attach it and the
  rifles those upgrades allow;
- ``rounds``: rounds in the clip, rounds the clip starts with, whether the weapon is used up, and the rounds
  carried (the ammo definition's ``carry``);
- ``projectile``: the speeds and acceleration of the round, from its explosive definition;
- ``blast``: damage, radius and penetration radius (the numbers `mapgen.sim.explosives` reads for the blast
  table), the impact damage curve and the area-damage keys of a burning round;
- ``arming``: the theater's arming delay and, when the round has a start speed, the distance it flies in it;
- ``aim``: the weapon's ``sway`` and ``freeaim`` numbers, from which the spread by stance and speed follows.

Every number names its theater file and key path. A value the theaters do not hold is listed in the row's
``gaps`` with the reason and the operator issue that asks for it (`OPS_ISSUE`); the table never guesses it.
The document holds numbers, names and key paths, never theater text (principle 1). The same theater gives the
same bytes.

``python -m mapgen.sim.launchers <entry theater> [<base dir> ...]`` rewrites `TABLE_FILE`; the entry's own
directory and each base directory are searched for the ``#base`` files.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from mapgen.analyze.output import dumps
from mapgen.build.theater import Node, Reader, Theater, load, resolve_imports

SCHEMA_VERSION: Final = 1
TABLE_FILE: Final = Path(__file__).with_name("launcher_table.json")
OPS_ISSUE: Final = 3114
ROW_SECTIONS: Final = ("carry", "rounds", "projectile", "blast", "arming", "aim", "gaps")
PROJECTILE_KEYS: Final = (
    "rocketstartspeed",
    "rockettopspeed",
    "rocketacceleration",
    "rocketwobble",
    "rocketwobblefrequency",
    "fusetime",
    "impactdetonation",
)
BLAST_KEYS: Final = (
    "detonatedamage",
    "detonatedamageradius",
    "detonatepenetrationradius",
    "areadamagetime",
    "areadamagefrequency",
    "areadamageminradius",
    "areadamagemaxradius",
    "areadamagegrowspeed",
    "areadamageamount",
)
ROUND_KEYS: Final = ("clip_max_rounds", "clip_default")
# The sway and freeaim values that say how far the aim wanders; the view model offsets are left out.
AIM_BLOCKS: Final = ("sway", "freeaim")
GAPS: Final = {
    "switch_time": "the theater holds no time to switch to or from the launcher",
    "gravity": "the theater holds no gravity of a round in flight",
    "inside_arming_distance": "the theater does not say what a round does that hits before it is armed",
    "reload_time": "the theater holds no reload time of a launcher",
    "spread_angle": "the theater holds the sway values but not the spread angle they give",
}


class LauncherTableError(ValueError):
    """A theater or a table document that this module cannot read."""


def _number(text: str | None) -> float | int | None:
    if text is None:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return int(value) if value.is_integer() else value


def _cell(node: Node, value: float | int | str) -> dict[str, object]:
    return {"file": node.file, "key": "/".join(node.path), "value": value}


def _numbers(block: Node | None, only: tuple[str, ...] | None = None) -> dict[str, object]:
    """The numeric leaves of `block` (all, or those named in `only`, lower case) and the numeric blocks in it."""
    found: dict[str, object] = {}
    if block is None:
        return found
    for child in block.children:
        name = child.name.lower()
        if child.value is not None:
            number = _number(child.value)
            if number is not None and (only is None or name in only):
                found[name] = _cell(child, number)
        elif only is None:
            nested = _numbers(child)
            if nested:
                found[name] = dict(sorted(nested.items()))
    return dict(sorted(found.items()))


def _curve(node: Node | None) -> dict[str, object]:
    return _numbers(node)


def _definitions(theater: Theater, section: str) -> dict[str, Node]:
    node = theater.root.child(section)
    if node is None:
        return {}
    return {d.name.lower(): d for d in resolve_imports(node, include_base=True)}


def _is_launcher(weapon: Node) -> bool:
    explosives = weapon.child("explosives")
    if explosives is None or not explosives.leaf("entity"):
        return False
    return weapon.leaf("weapon_class") == "launcher" or weapon.leaf("weapon_type") == "projectile"


def _upgrades_for(weapon: str, upgrades: Mapping[str, Node]) -> list[Node]:
    """The upgrades that put `weapon` on a rifle: they attach it, or take its name as their print name."""
    found = []
    for upgrade in upgrades.values():
        if upgrade.leaf("upgrade_slot") != "underbarrel":
            continue
        if (upgrade.leaf("attach_weapon") or "").lower() == weapon or (upgrade.leaf("print_name") or "").lower() == (
            f"#{weapon}"
        ):
            found.append(upgrade)
    return found


def _hosts(upgrades: list[Node]) -> list[str]:
    hosts: set[str] = set()
    for upgrade in upgrades:
        allowed = upgrade.child("allowed_weapons")
        for entry in allowed.children if allowed is not None else []:
            if entry.value:
                hosts.add(entry.value.strip().lower())
    return sorted(hosts)


def _row(
    weapon: Node, explosives: Mapping[str, Node], ammo: Mapping[str, Node], upgrades: Mapping[str, Node]
) -> dict[str, object]:
    clip = weapon.child("ammo_clip")
    entity_name = (weapon.child("explosives") or weapon).leaf("entity") or ""
    entity = explosives.get(entity_name.lower())
    attached = _upgrades_for(weapon.name.lower(), upgrades)
    carry: dict[str, object] = {
        "kind": "underbarrel" if weapon.leaf("weapon_slot") == "primary" or attached else "separate",
        "slot": weapon.leaf("weapon_slot"),
        "upgrades": sorted(u.name.lower() for u in attached),
        "hosts": _hosts(attached),
    }
    rounds = _numbers(clip, ROUND_KEYS)
    ammo_type = (clip.leaf("ammo_type") if clip is not None else None) or ""
    carried = ammo.get(ammo_type.lower())
    carry_node = carried.child("carry") if carried is not None else None
    if carry_node is not None and (n := _number(carry_node.value)) is not None:
        rounds["carry"] = _cell(carry_node, n)
    single = weapon.child("single_use")
    rounds["used_up"] = bool(single is not None and single.value not in (None, "", "0"))
    projectile = _numbers(entity, PROJECTILE_KEYS)
    arming: dict[str, object] = {}
    delay = entity.child("armdelay") if entity is not None else None
    delay_value = _number(delay.value) if delay is not None else None
    if delay is not None and delay_value is not None:
        arming["delay"] = _cell(delay, delay_value)
        speed = projectile.get("rocketstartspeed")
        if isinstance(speed, dict):
            arming["distance"] = {
                "value": delay_value * speed["value"],
                "from": ["arming/delay", "projectile/rocketstartspeed"],
            }
    gaps = {name: {"reason": reason, "ops_issue": OPS_ISSUE} for name, reason in GAPS.items()}
    if entity is not None and entity.child("armdelay") is None:
        gaps["arming_delay"] = {"reason": "the explosive sets no arming delay", "ops_issue": OPS_ISSUE}
    blast = _numbers(entity, BLAST_KEYS)
    impact = entity.child("impactdamage") if entity is not None else None
    if impact is not None:
        blast["impact_damage_by_speed"] = _curve(impact)
    aim: dict[str, object] = {}
    for name in AIM_BLOCKS:
        block = weapon.child(name)
        if block is not None:
            aim[name] = _numbers(block)
    return {
        "carry": carry,
        "rounds": dict(sorted(rounds.items())),
        "entity": entity_name.lower(),
        "entity_class": entity.leaf("entity_class") if entity is not None else None,
        "projectile": projectile,
        "blast": dict(sorted(blast.items())),
        "arming": arming,
        "aim": aim,
        "gaps": dict(sorted(gaps.items())),
    }


def document(theater: Theater) -> dict[str, Any]:
    """The launcher table of a merged theater."""
    weapons = _definitions(theater, "weapons")
    explosives = _definitions(theater, "explosives")
    ammo = _definitions(theater, "ammo")
    upgrades = _definitions(theater, "weapon_upgrades")
    rows = {
        name: _row(weapon, explosives, ammo, upgrades)
        for name, weapon in sorted(weapons.items())
        if _is_launcher(weapon)
    }
    if not rows:
        raise LauncherTableError("the theater defines no launcher")
    return {
        "schema_version": SCHEMA_VERSION,
        "theater": {"entry": theater.entry, "merged_sha256": theater.merged_sha256()},
        "method": (
            "Every number is read from the merged theater at the file and key beside it. The arming distance is "
            "the arming delay times the start speed. A value the theater does not hold is a gap that names its "
            "operator issue."
        ),
        "launchers": rows,
    }


def load_table(path: Path = TABLE_FILE) -> dict[str, Any]:
    """The launchers of a table file by weapon name; raises `LauncherTableError` for a file that does not fit."""
    loaded = json.loads(path.read_text(encoding="ascii"))
    if not isinstance(loaded, dict) or loaded.get("schema_version") != SCHEMA_VERSION:
        raise LauncherTableError(f"{path} is not a launcher table of schema {SCHEMA_VERSION}")
    rows = loaded.get("launchers")
    if not isinstance(rows, dict) or not rows:
        raise LauncherTableError(f"{path} holds no launchers")
    for name, row in rows.items():
        if not isinstance(row, dict) or set(row) - {"entity", "entity_class", *ROW_SECTIONS}:
            raise LauncherTableError(f"{name}: not a launcher row")
        if not all(section in row for section in ROW_SECTIONS):
            raise LauncherTableError(f"{name}: a row needs {', '.join(ROW_SECTIONS)}")
        for gap, entry in row["gaps"].items():
            if not isinstance(entry, dict) or not isinstance(entry.get("ops_issue"), int):
                raise LauncherTableError(f"{name}: gap {gap} names no operator issue")
    return rows


def theater_reader(directories: list[Path]) -> Reader:
    def read(name: str) -> bytes | None:
        for directory in directories:
            path = (directory / name).resolve()
            if path.is_relative_to(directory.resolve()) and path.is_file():
                return path.read_bytes()
        return None

    return read


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: python -m mapgen.sim.launchers <entry theater> [<base dir> ...]", file=sys.stderr)
        return 2
    entry = Path(args[0])
    theater = load(theater_reader([entry.parent, *(Path(a) for a in args[1:])]), entry.name)
    TABLE_FILE.write_bytes(dumps(document(theater)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
