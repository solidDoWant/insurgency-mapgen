"""The weapon slots of a theater: what each weapon takes, what each gear item adds, and which kits fit.

Everything comes from the theater that is loaded. `document` reads a report of ``mapgen theater-records``
(`mapgen.build.theater.report`): the ``weapon_slot`` and the position limits of each weapon, and the ``gear_slot``,
``weapon_slots`` and ``extra_ammo`` of each gear item. No rule here looks at a weapon's class: a theater may put
pistols in the primary slot and rifles in the secondary slot.

The rules are a static read of ``server_srv.so`` (sha256
5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483):

- ``CPlayerInventory::GetWeaponSlotCapacity`` (0x2aec70): a slot holds `BASE_CAPACITY` weapons plus the
  ``weapon_slots`` number of every worn gear item. Two items that change the same slot both count, and the sum has no
  lower limit, so a slot with a capacity of 0 or less holds nothing.
- ``CPlayerInventory::PurchaseWeapon`` (0x2b1010): a weapon goes to a position in its slot. The position must be below
  the capacity and, where the theater sets them (0 or more), not below ``weapon_min_subslot`` and not above
  ``weapon_max_subslot``.
- ``CPlayerWeaponPurchase::GiveWeapon`` (0x2afc90): the extra ammunition of a weapon comes from the item in the vest
  slot only, for the weapon's slot: the count for its position if the item has one, else the count for the slot.

``python -m mapgen.sim.weapon_stats <theater>`` writes `SLOTS_FILE`, from the same theater as the stat table.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import networkx as nx

from mapgen.build import theater as theater_files
from mapgen.build.theater import WEAPON_SLOTS

SCHEMA_VERSION: Final = 1
SLOTS_FILE: Final = Path(__file__).with_name("weapon_slots.json")
# The first report schema that names the slot of a weapon and of a gear item.
REPORT_SCHEMA: Final = 7
# The weapons a slot holds with no gear: a constant in the engine, which no theater key changes.
BASE_CAPACITY: Final = 1
# The one gear slot whose item adds ammunition.
VEST_SLOT: Final = "vest"
# The ``weapon_type`` of a gun that fires bullets. The gun list of a bot holds these; grenades, rockets and melee
# weapons have their own state.
GUN_TYPE: Final = "ballistic"
# The length of a bot's gun list: the most guns that the best gear of the theaters we load lets a player carry (one
# primary and two secondaries, two primaries and one secondary, or three secondaries). A theater that allows more
# is refused, because the list has a fixed length in the compiled simulator.
MAX_GUNS: Final = 3
# The place of the melee weapon in a bot's gun list, after its guns, and the length of the list with it.
MELEE_PLACE: Final = MAX_GUNS
LIST_PLACES: Final = MAX_GUNS + 1
# The slot of a player's knife. Each player has one, and no gear changes that.
MELEE_SLOT: Final = "melee"
# A theater is untrusted input: a larger change of a capacity than this is refused.
MAX_CHANGE: Final = 64


class WeaponSlotsError(ValueError):
    """A theater, weapon or gear item that the slot rules cannot be applied to."""


# --- reading a theater ------------------------------------------------------------------------------------


def _numbers(values: Mapping[str, Any], prefix: str) -> dict[str, int]:
    """The whole numbers of a record under `prefix`, by the rest of their key."""
    return {k.removeprefix(prefix): int(v["value"]) for k, v in sorted(values.items()) if k.startswith(prefix)}


def _slot(name: str, what: str) -> str:
    if name not in WEAPON_SLOTS:
        raise WeaponSlotsError(f"{what} names the weapon slot {name!r}; the engine has {', '.join(WEAPON_SLOTS)}")
    return name


def _gear(name: str, values: Mapping[str, Any]) -> dict[str, Any] | None:
    """The row of a gear item, or ``None`` for one that changes no slot and has no place on the player."""
    changes = _numbers(values, "weapon_slots/")
    ammo = _numbers(values, "extra_ammo/")
    for key in (*changes, *ammo):
        slot, _, position = key.partition("/")
        _slot(slot, name)
        if position and not position.isdecimal():
            raise WeaponSlotsError(f"{name}: the extra_ammo position {position!r} is not a number")
    for slot, change in changes.items():
        if abs(change) > MAX_CHANGE:
            raise WeaponSlotsError(f"{name} changes the {slot} slot by {change}; the limit is {MAX_CHANGE}")
    if "gear_slot" not in values:
        if changes or ammo:
            raise WeaponSlotsError(f"{name} changes the weapon slots but has no gear_slot")
        return None
    return {"gear_slot": str(values["gear_slot"]["value"]), "weapon_slots": changes, "extra_ammo": ammo}


def document(report: Mapping[str, Any]) -> dict[str, Any]:
    """The slots document of a theater report (schema 7 or later). A weapon with no ``weapon_slot`` is left out.
    Raises `WeaponSlotsError` for a slot the engine does not have, and for a theater that lets a player carry more
    than `MAX_GUNS` guns."""
    version = report.get("schema_version")
    if not isinstance(version, int) or version < REPORT_SCHEMA:
        raise WeaponSlotsError(f"the weapon slots need a theater report of schema {REPORT_SCHEMA} or later")
    weapons: dict[str, Any] = {}
    for record in report["records"]["weapons"]:
        name, values = record["name"], record["values"]
        if "weapon_slot" not in values:
            continue
        weapons[name] = {
            "slot": _slot(str(values["weapon_slot"]["value"]), name),
            # -1: the theater sets no limit, as in the engine.
            "min_position": int(values["weapon_min_subslot"]["value"]) if "weapon_min_subslot" in values else -1,
            "max_position": int(values["weapon_max_subslot"]["value"]) if "weapon_max_subslot" in values else -1,
            "gun": "weapon_type" in values and values["weapon_type"]["value"] == GUN_TYPE,
        }
    rows = {r["name"]: _gear(r["name"], r["values"]) for r in report["records"]["player_gear"]}
    theater = report["theater"]
    doc = {
        "schema_version": SCHEMA_VERSION,
        "theater": {"file": theater["file"], "merged_sha256": theater["merged_sha256"]},
        "weapons": weapons,
        "gear": {name: row for name, row in rows.items() if row is not None},
    }
    count, worn = most_guns(doc)
    if count > MAX_GUNS:
        raise WeaponSlotsError(
            f"{theater['file']} lets a player carry {count} guns (gear: {', '.join(worn) or 'none'}); "
            f"a gun list holds {MAX_GUNS}. Raise MAX_GUNS in mapgen.sim.weapon_slots."
        )
    return doc


def of_theater(theater: theater_files.Theater) -> dict[str, Any]:
    """The slots document of a loaded theater."""
    return document(theater_files.report(theater))


def load(path: Path = SLOTS_FILE) -> dict[str, Any]:
    """The document at `path`. Raises `WeaponSlotsError` when its schema is not this module's."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
        raise WeaponSlotsError(f"{path} is not a weapon slots document of schema {SCHEMA_VERSION}")
    return doc


# --- the rules --------------------------------------------------------------------------------------------


def _row(doc: Mapping[str, Any], section: str, name: str) -> Mapping[str, Any]:
    row = doc[section].get(name)
    if row is None:
        raise WeaponSlotsError(f"{doc['theater']['file']} has no {section} item {name!r} with a slot")
    return dict(row)


def slot_of(doc: Mapping[str, Any], weapon: str) -> str:
    """The slot that the theater puts `weapon` in."""
    return str(_row(doc, "weapons", weapon)["slot"])


def capacities(doc: Mapping[str, Any], gear: Sequence[str] = ()) -> dict[str, int]:
    """The capacity of each weapon slot for a player who wears `gear`. It can be 0 or negative."""
    out = dict.fromkeys(WEAPON_SLOTS, BASE_CAPACITY)
    for name in gear:
        for slot, change in _row(doc, "gear", name)["weapon_slots"].items():
            out[slot] += change
    return out


def _allowed(row: Mapping[str, Any], position: int) -> bool:
    low, high = int(row["min_position"]), int(row["max_position"])
    return (low < 0 or position >= low) and (high < 0 or position <= high)


def _fit(rows: Sequence[Mapping[str, Any]], capacity: int) -> int:
    """How many weapons of one slot find a position of their own: the largest matching of weapons to positions."""
    graph: nx.Graph[tuple[str, int]] = nx.Graph()
    weapons = [("weapon", i) for i in range(len(rows))]
    graph.add_nodes_from(weapons)
    for weapon, row in zip(weapons, rows, strict=True):
        graph.add_edges_from((weapon, ("position", p)) for p in range(capacity) if _allowed(row, p))
    return len(nx.bipartite.maximum_matching(graph, weapons)) // 2


def kit_problems(doc: Mapping[str, Any], weapons: Sequence[str], gear: Sequence[str] = ()) -> list[str]:
    """Why a player cannot carry `weapons` while wearing `gear`, one line each; an empty list for a legal kit.

    It checks the slots only: one gear item in each gear slot, and for the weapons of each slot a position below the
    capacity and inside their position limits. The class rules and the budget are not slot rules. No slot has to hold
    a weapon, so a kit with an empty primary slot is legal."""
    found = []
    worn = Counter(str(_row(doc, "gear", name)["gear_slot"]) for name in gear)
    for gear_slot, count in sorted(worn.items()):
        if count > 1:
            found.append(f"{count} gear items take the gear slot {gear_slot}")
    room = capacities(doc, gear)
    for slot in WEAPON_SLOTS:
        rows = [row for row in (_row(doc, "weapons", w) for w in weapons) if row["slot"] == slot]
        fit = _fit(rows, room[slot])
        if fit < len(rows):
            found.append(
                f"{len(rows)} weapons take the {slot} slot, which has a place for {fit} (capacity {room[slot]})"
            )
    return found


def extra_ammo(doc: Mapping[str, Any], gear: Sequence[str], weapon: str, position: int = 0) -> int:
    """The extra ammunition count that the worn `gear` gives `weapon` at `position` in its slot: a count of
    magazines, or of tubes for a weapon with loose rounds."""
    slot = slot_of(doc, weapon)
    for name in gear:
        row = _row(doc, "gear", name)
        if row["gear_slot"] == VEST_SLOT:
            ammo = row["extra_ammo"]
            return int(ammo.get(f"{slot}/{position}", ammo.get(slot, 0)))
    return 0


def most_guns(doc: Mapping[str, Any]) -> tuple[int, tuple[str, ...]]:
    """The most guns a player can carry in the theater, and the gear that allows it.

    It takes the best choice of one item for each gear slot over the whole theater, without the class rules, so no
    class can carry more. A position counts when some gun may take it."""
    guns: dict[str, list[Mapping[str, Any]]] = {}
    for row in doc["weapons"].values():
        if row["gun"]:
            guns.setdefault(row["slot"], []).append(row)
    slots = [s for s in WEAPON_SLOTS if s in guns]
    choices: dict[str, dict[tuple[int, ...], tuple[str, ...]]] = {}
    for name in sorted(doc["gear"]):
        row = doc["gear"][name]
        change = tuple(int(row["weapon_slots"].get(s, 0)) for s in slots)
        if any(change):
            choices.setdefault(row["gear_slot"], {(0,) * len(slots): ()}).setdefault(change, (name,))
    # Every total that a choice of gear reaches, with the first gear that reaches it.
    reached: dict[tuple[int, ...], tuple[str, ...]] = {(BASE_CAPACITY,) * len(slots): ()}
    for gear_slot in sorted(choices):
        step: dict[tuple[int, ...], tuple[str, ...]] = {}
        for total, worn in reached.items():
            for change, name_of in choices[gear_slot].items():
                step.setdefault(tuple(t + c for t, c in zip(total, change, strict=True)), worn + name_of)
        reached = step

    def carried(total: tuple[int, ...]) -> int:
        return sum(
            any(_allowed(row, p) for row in guns[slot])
            for slot, capacity in zip(slots, total, strict=True)
            for p in range(capacity)
        )

    best = max(reached, key=carried)
    return carried(best), reached[best]


__all__ = [
    "BASE_CAPACITY",
    "LIST_PLACES",
    "MAX_GUNS",
    "MELEE_PLACE",
    "MELEE_SLOT",
    "SLOTS_FILE",
    "WEAPON_SLOTS",
    "WeaponSlotsError",
    "capacities",
    "document",
    "extra_ammo",
    "kit_problems",
    "load",
    "most_guns",
    "of_theater",
    "slot_of",
]
