"""The classes, squad slots, item access and item costs of the theater that the live server loads.

``mapgen.sim.weapon_stats`` holds what an item does; this module holds who may carry it and what it costs. The two read
the same item definitions, so `load` refuses a document whose items do not match the committed stat table.

The document (`CLASSES_FILE`) holds numbers, names and key paths only. Each value has its ``file`` and ``key``:

* ``squads``: for each team, each squad's slots as class names;
* ``classes``: for each class of a squad slot, its ``team``, its ``allowed_items`` and its default ``buy_order``
  (``kind:item``), and ``undefined``: the names of its buy order that the theater does not define (the game skips
  them);
* ``items``: for each weapon, weapon upgrade and gear item, its ``cost`` (0 where unset), the ``teams`` that may buy it
  (an item with no ``team_access`` is sold to both) and ``restricted``: only a class that lists it among its
  ``allowed_items`` may buy it;
* ``carry``: for each weapon of the explosive slot whose ammunition has one, the most that a player carries.

`mapgen.sim.kit_draw` draws legal kits from it. ``python -m mapgen.sim.live_classes <theater file>`` writes the file.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from mapgen.analyze.output import dumps
from mapgen.build import theater as theater_files

SCHEMA_VERSION: Final = 1
CLASSES_FILE: Final = Path(__file__).with_name("live_classes.json")
TEAMS: Final = ("security", "insurgents")
# How the theater spells each team, in a class template and in the ``team_access`` of an item.
_TEAM_WORDS: Final = {"security": "security", "insurgent": "insurgents", "insurgents": "insurgents"}
# Each kind of item: the section that defines it and the key of its cost.
KINDS: Final = {
    "weapon": ("weapons", "weapon_cost"),
    "weapon_upgrade": ("weapon_upgrades", "upgrade_cost"),
    "gear": ("player_gear", "gear_cost"),
}


class LiveClassesError(ValueError):
    """A theater or a document that this module cannot read."""


def _key(node: theater_files.Node) -> str:
    return "/".join(node.path)


def _value(node: theater_files.Node, value: object) -> dict[str, object]:
    return {"value": value, "file": node.file, "key": _key(node)}


def _teams(text: str, what: str) -> list[str]:
    words = [w.strip().lower() for w in text.split(",") if w.strip()]
    unknown = [w for w in words if w not in _TEAM_WORDS]
    if unknown:
        raise LiveClassesError(f"{what} names the team {unknown[0]!r}")
    return [t for t in TEAMS if t in {_TEAM_WORDS[w] for w in words}]


def _number(node: theater_files.Node) -> int:
    try:
        number = float(node.value or "")
    except ValueError as error:
        raise LiveClassesError(f"{_key(node)} is not a number") from error
    if number != int(number) or number < 0:
        raise LiveClassesError(f"{_key(node)} is {number}, not a whole number of 0 or more")
    return int(number)


def _leaf(node: theater_files.Node, name: str) -> theater_files.Node | None:
    found = node.child(name)
    return found if found is not None and found.value is not None else None


def _block(node: theater_files.Node | None, name: str) -> theater_files.Node:
    found = node.child(name) if node is not None else None
    if found is None or found.value is not None:
        raise LiveClassesError(f"the theater has no {name} block")
    return found


def _item(definition: theater_files.Node, cost_key: str) -> dict[str, object]:
    cost, access = _leaf(definition, cost_key), _leaf(definition, "team_access")
    restricted = _leaf(definition, "class_restricted")
    return {
        "cost": None if cost is None else _value(cost, _number(cost)),
        "teams": None if access is None else _value(access, _teams(access.value or "", definition.name)),
        "restricted": None if restricted is None else _value(restricted, _number(restricted) != 0),
    }


def _entries(template: theater_files.Node, block: str) -> list[theater_files.Node]:
    found = template.child(block)
    return [c for c in found.children if c.value is not None] if found is not None else []


def _carry(theater: theater_files.Theater) -> dict[str, Any]:
    ammo = {a.name.lower(): a for a in theater_files.resolve_imports(_block(theater.root, "ammo"))}
    out = {}
    for weapon in theater_files.resolve_imports(_block(theater.root, "weapons")):
        slot, clip = _leaf(weapon, "weapon_slot"), weapon.child("ammo_clip")
        kind = _leaf(clip, "ammo_type") if clip is not None else None
        if slot is None or (slot.value or "").lower() != "explosive" or kind is None:
            continue
        rounds = ammo.get((kind.value or "").lower())
        carry = _leaf(rounds, "carry") if rounds is not None else None
        if carry is not None:
            out[weapon.name.lower()] = _value(carry, _number(carry))
    return out


def document(theater: theater_files.Theater) -> dict[str, Any]:
    """The document of a loaded theater."""
    items: dict[str, dict[str, Any]] = {}
    for kind, (section, cost_key) in KINDS.items():
        definitions = theater_files.resolve_imports(_block(theater.root, section))
        items[kind] = {d.name.lower(): _item(d, cost_key) for d in definitions}
    squads: dict[str, Any] = {}
    teams = _block(theater.root, "teams")
    for team in TEAMS:
        blocks = [s for s in _block(_block(teams, team), "squads").children if s.value is None]
        squads[team] = [
            [_value(slot, slot.value.lower()) for slot in squad.children if slot.value is not None] for squad in blocks
        ]
    named = {str(slot["value"]) for team in TEAMS for squad in squads[team] for slot in squad}
    templates = {t.name.lower(): t for t in theater_files.resolve_imports(_block(theater.root, "player_templates"))}
    missing = sorted(named - set(templates))
    if missing:
        raise LiveClassesError(f"a squad slot names the class {missing[0]}, which the theater does not define")
    classes: dict[str, Any] = {}
    for name in sorted(named):
        template = templates[name]
        side = _leaf(template, "team")
        lists: dict[str, list[dict[str, object]]] = {"allowed_items": [], "buy_order": []}
        undefined = []
        for block, rows in lists.items():
            for entry in _entries(template, block):
                kind, item = entry.name.lower(), (entry.value or "").strip().lower()
                if kind not in KINDS:
                    raise LiveClassesError(f"{_key(entry)}: unknown kind of item")
                if item in items[kind]:
                    rows.append(_value(entry, f"{kind}:{item}"))
                elif block == "buy_order":
                    undefined.append(f"{kind}:{item}")
        classes[name] = {
            "team": None if side is None else _value(side, _teams(side.value or "", name)),
            **lists,
            "undefined": undefined,
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "theater": {"file": theater.entry, "merged_sha256": theater.merged_sha256()},
        "squads": squads,
        "classes": classes,
        "items": items,
        "carry": _carry(theater),
    }


def load(path: Path = CLASSES_FILE) -> dict[str, Any]:
    """The document at `path`. Raises `LiveClassesError` when its schema is not this module's."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
        raise LiveClassesError(f"{path} is not a live classes document of schema {SCHEMA_VERSION}")
    return doc


# --- the rules ----------------------------------------------------------------------------------------------


def _item_row(doc: Mapping[str, Any], kind: str, name: str) -> Mapping[str, Any]:
    row = doc["items"].get(kind, {}).get(name)
    if row is None:
        raise LiveClassesError(f"the theater has no {kind} {name!r}")
    found: Mapping[str, Any] = row
    return found


def cost(doc: Mapping[str, Any], kind: str, name: str) -> int:
    """The supply points of an item; 0 where the theater sets none."""
    value = _item_row(doc, kind, name)["cost"]
    return 0 if value is None else int(value["value"])


def names(doc: Mapping[str, Any]) -> list[str]:
    """The classes of both teams, in the order of the class numbers of the simulator."""
    return sorted(doc["classes"])


def slots(doc: Mapping[str, Any], team: str) -> list[str]:
    """The class of each squad slot of `team`, squad by squad."""
    return [str(slot["value"]) for squad in doc["squads"][team] for slot in squad]


def may_buy(doc: Mapping[str, Any], team: str, template: str, kind: str, name: str) -> bool:
    """Whether a player of `team` in the class `template` may buy the item: the team has access to it, and it is not
    restricted or the class lists it."""
    row = _item_row(doc, kind, name)
    if row["teams"] is not None and team not in row["teams"]["value"]:
        return False
    if row["restricted"] is None or not row["restricted"]["value"]:
        return True
    return any(entry["value"] == f"{kind}:{name}" for entry in doc["classes"][template]["allowed_items"])


def main(argv: Sequence[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m mapgen.sim.live_classes <theater file>", file=sys.stderr)
        return 2
    CLASSES_FILE.write_bytes(dumps(document(theater_files.load_path(Path(args[0])))))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["CLASSES_FILE", "KINDS", "TEAMS", "LiveClassesError", "cost", "document", "load", "may_buy", "slots"]
