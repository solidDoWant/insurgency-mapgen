"""The stock class kits as numbers, each with the theater file and key it was read from.

The class, buy-order and weight data come from the stock theater. The rows of the firearms that the weapon stat
table (TUG theater) holds are then rebuilt from that table (`mapgen.sim.weapon_stats.kit_values_from_table`), and
``weapon_table_sha256`` records the sha256 of the table they were built from.

`document` reads one report of ``mapgen theater-records`` (the stock theater, schema 2) and keeps, for each
stock class template that is not a VIP one: its team, and each ``buy_order`` entry as a kind (``weapon``,
``weapon_upgrade`` or ``gear``), a definition name, the theater file and the key path. For the primary of
each class it keeps the numbers the loadout needs (`WEAPON_KEYS`), and for each explosive the ammunition's
``carry`` (the explosive count). For each weapon and gear item of a buy order it keeps the weight that the
game adds to the carrier when the item is equipped (``weapon_weight``, ``gear_weight``), so `kit_weight` gives a
class's carried weight. The document holds numbers, definition names and key paths only, never
theater text (principle 1), and is sorted, so the same report gives the same bytes.

``python -m mapgen.sim.kit_values <report>`` rewrites `VALUES_FILE` from a report and the committed table.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from mapgen.analyze.output import dumps

SCHEMA_VERSION: Final = 2
VALUES_FILE: Final = Path(__file__).with_name("kit_values.json")
FULL_REPORT_SCHEMA: Final = 2
# The weapons of a buy order that are not the primary.
MELEE: Final = frozenset({"weapon_kabar", "weapon_gurkha"})
PISTOLS: Final = frozenset({"weapon_m9", "weapon_makarov", "weapon_m1911", "weapon_m45", "weapon_model10"})
EXPLOSIVES: Final = frozenset(
    {
        "weapon_m67",
        "weapon_f1",
        "weapon_m18",
        "weapon_m84",
        "weapon_molotov",
        "weapon_anm14",
        "weapon_c4_clicker",
        "weapon_c4_ied",
        "weapon_rpg7",
    }
)
WEAPON_KEYS: Final = (
    "ammo_clip/ammo_type",
    "ammo_clip/clip_max_rounds",
    "ballistics/maxrange",
    "ballistics/spread",
    "rounds_per_minute",
)
RECOIL_PREFIX: Final = "recoil/"
# The key of each buy-order kind that holds the weight the game adds when the item is equipped. Weapon upgrades also
# have a weight key, but the theater report does not read it, so an upgrade counts as weightless.
WEIGHT_KEYS: Final = {"weapon": "weapon_weight", "gear": "gear_weight"}


class KitValuesError(ValueError):
    """A theater report or kit document that this module cannot read."""


def _is_vip(name: str) -> bool:
    return name.startswith("template_vip_")


def _records(report: Mapping[str, object], section: str) -> dict[str, Mapping[str, object]]:
    records = report.get("records")
    rows = records.get(section) if isinstance(records, Mapping) else None
    if not isinstance(rows, list):
        raise KitValuesError(f"theater report: no records.{section}")
    return {str(r["name"]): r for r in rows if isinstance(r, Mapping) and isinstance(r.get("name"), str)}


def _entry(row: Mapping[str, object]) -> dict[str, object]:
    return {"file": row["file"], "key": row["key"], "value": row["value"]}


def _values(record: Mapping[str, object], keep: str | None = None) -> dict[str, object]:
    """The numeric or name values of a record that the loadout reads, each with its file and key."""
    values = record.get("values")
    if not isinstance(values, Mapping):
        return {}
    out: dict[str, object] = {}
    for key, entry in values.items():
        wanted = key in WEAPON_KEYS or str(key).startswith(RECOIL_PREFIX)
        if wanted and isinstance(entry, Mapping):
            out[str(key)] = _entry(entry)
    return out


def _split(entries: list[dict[str, object]]) -> dict[str, object]:
    """Name the primary, secondary and explosives among the ``weapon`` entries of a buy order."""
    weapons = [str(e["name"]) for e in entries if e["kind"] == "weapon"]
    primaries = [w for w in weapons if w not in MELEE | PISTOLS | EXPLOSIVES]
    if len(primaries) != 1:
        raise KitValuesError(f"a buy order must hold one primary, found {primaries}")
    secondaries = [w for w in weapons if w in PISTOLS]
    return {
        "primary": primaries[0],
        "secondary": secondaries[0] if secondaries else None,
        "explosives": [w for w in weapons if w in EXPLOSIVES],
    }


def _values_of(record: Mapping[str, object] | None) -> Mapping[str, object]:
    values = record.get("values") if record is not None else None
    return values if isinstance(values, Mapping) else {}


def document(report: Mapping[str, object]) -> dict[str, object]:
    """The kit document of a stock theater report of schema 2 or later."""
    version = report.get("schema_version")
    if not isinstance(version, int) or version < FULL_REPORT_SCHEMA:
        raise KitValuesError("the kits need a theater report of schema 2 or later")
    theater = report.get("theater")
    sha = theater.get("sha256") if isinstance(theater, Mapping) else None
    templates = _records(report, "player_templates")
    weapons = _records(report, "weapons")
    ammo = _records(report, "ammo")
    classes: dict[str, object] = {}
    used_weapons: dict[str, object] = {}
    used_ammo: dict[str, object] = {}
    sections = {"weapon": weapons, "gear": _records(report, "player_gear")}
    item_weights: dict[str, object] = {}
    for name in sorted(templates):
        if _is_vip(name):
            continue
        template = templates[name]
        lists = template.get("lists")
        buy = lists.get("buy_order", []) if isinstance(lists, Mapping) else []
        entries: list[dict[str, object]] = []
        for row in buy:
            kind, _, definition = str(row["value"]).partition(":")
            entries.append({"kind": kind, "name": definition, "file": row["file"], "key": row["key"]})
        for entry in entries:
            weight_key = WEIGHT_KEYS.get(str(entry["kind"]))
            if weight_key is None:
                continue
            weight = _values_of(sections[str(entry["kind"])].get(str(entry["name"]))).get(weight_key)
            if isinstance(weight, Mapping):
                item_weights[str(entry["name"])] = _entry(weight)
        team = template["values"]["team"]  # ty: ignore[not-subscriptable]
        parts = _split(entries)
        classes[name] = {
            "team": team["value"],
            "team_file": team["file"],
            "team_key": team["key"],
            **parts,
            "buy_order": entries,
        }
        for weapon in [parts["primary"], *parts["explosives"]]:  # ty: ignore[not-iterable]
            record = weapons.get(str(weapon))
            if record is None:
                raise KitValuesError(f"the theater has no weapon {weapon}")
            row = _values(record)
            used_weapons[str(weapon)] = row
            ammo_type = row.get("ammo_clip/ammo_type")
            if isinstance(ammo_type, dict) and weapon in parts["explosives"]:  # ty: ignore[unsupported-operator]
                carry = _values_of(ammo.get(str(ammo_type["value"]))).get("carry")
                if isinstance(carry, Mapping):
                    used_ammo[str(ammo_type["value"])] = {"carry": _entry(carry)}
    return {
        "schema_version": SCHEMA_VERSION,
        "theater_sha256": sha,
        "classes": classes,
        "weapons": {k: used_weapons[k] for k in sorted(used_weapons)},
        "ammo": {k: used_ammo[k] for k in sorted(used_ammo)},
        "item_weights": {k: item_weights[k] for k in sorted(item_weights)},
    }


def kit_weight(values: Mapping[str, object], template: str) -> float:
    """The weight a player of a class template carries: the sum of the weights of the weapons and gear of its buy
    order (an item with no weight counts as 0). Raises KitValuesError for a class the document does not hold."""
    classes = values.get("classes")
    kit = classes.get(template) if isinstance(classes, Mapping) else None
    if not isinstance(kit, Mapping):
        raise KitValuesError(f"no kit for {template!r}")
    weights = values.get("item_weights")
    weights = weights if isinstance(weights, Mapping) else {}
    total = 0.0
    for entry in kit["buy_order"]:
        weight = weights.get(entry["name"]) if entry["kind"] in WEIGHT_KEYS else None
        total += float(weight["value"]) if isinstance(weight, Mapping) else 0.0
    return total


def weapon_kit_weight(values: Mapping[str, object], weapon: str) -> float:
    """The carried weight of the first stock class, by name, whose primary is `weapon`. Raises KitValuesError when
    no class carries it."""
    classes = values.get("classes")
    names = sorted(classes) if isinstance(classes, Mapping) else []
    for name in names:
        if classes[name]["primary"] == weapon:  # ty: ignore[not-subscriptable]
            return kit_weight(values, name)
    raise KitValuesError(f"no stock class carries {weapon!r}")


def to_bytes(values: Mapping[str, object]) -> bytes:
    return dumps(dict(values))


def load(path: Path = VALUES_FILE) -> dict[str, object]:
    loaded = json.loads(path.read_text(encoding="ascii"))
    if not isinstance(loaded, dict) or loaded.get("schema_version") != SCHEMA_VERSION:
        raise KitValuesError(f"{path} is not a kit document of schema {SCHEMA_VERSION}")
    return loaded


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m mapgen.sim.kit_values <stock theater report>", file=sys.stderr)
        return 2
    report = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    from mapgen.sim import weapon_stats  # noqa: PLC0415  (weapon_stats reads this module)

    rebuilt = weapon_stats.kit_values_from_table(document(report), weapon_stats.load())
    VALUES_FILE.write_bytes(to_bytes(rebuilt))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "VALUES_FILE",
    "WEAPON_KEYS",
    "WEIGHT_KEYS",
    "KitValuesError",
    "document",
    "kit_weight",
    "load",
    "to_bytes",
    "weapon_kit_weight",
]
