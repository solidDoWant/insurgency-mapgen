"""The theater the server loads, read into typed weapon, ammo, explosive, upgrade and class records.

Every value in a record carries the file it came from and its key path in that file, so a number can be
checked in the game files without the files ever entering git (principle 1): the report holds numbers, the
names of definitions and key paths only.

Input is either the stock theater in the game's ``insurgency_misc_dir.vpk`` (``scripts/theaters/``) or a
theater path, a file or a directory, for a server's own theater. The files are untrusted: ``#base`` depth,
the number of files, each file's size, the number of keys and the ``import`` depth are bounded, and a
``#base`` name never leaves the theater directory. srctools parses VPK and KeyValues (escapes off: the
engine reads theater strings raw); this module only walks the parsed tree.

How the game merges, implemented here. The source is the reverse-engineering of the engine's
``KeyValues::LoadFromBuffer`` and ``RecursiveMergeKeyValues`` in the shipped ``server.so`` that the owner's
tug2 server repository records (``theaters/README.md`` and ``tools/theater-build/build.py``), checked there
against the live server's item tables:

- ``"#base" "<file>"`` at the top level of a file loads ``<file>`` with its own ``#base`` chain, and after
  the including file is parsed each base is merged into it, in the order listed.
- The merge walks the base's children. A child whose name matches the *first* child of the same name on
  the derived side (names compare case-insensitively) is merged into it recursively; a child with no match
  is appended after the derived side's own children. A value is never overwritten: the derived side wins.
- Within a section, a definition with ``"import" "<name>"`` has the definition it names (resolved the same
  way, recursively) merged into it by the same rule, its own keys winning.
- Ammo is the exception for its curves (``AMMO_CURVES``: distance or penetration value to damage or power).
  ``CAmmoDef::LoadBaseKeyValues`` in server_srv.so (sha256
  5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483) merges nothing: it loads the imported
  definition first (the call at 0x1b6d2a) and then reads the definition's own keys over it
  (``Ammo_t::InitFromKV``, at 0x1b6d51). A curve that a definition sets replaces the imported curve whole,
  so its points never mix with the imported ones; the stock damage run measured the definition's own curve.
- A definition with ``IsBase`` set (not ``"0"`` or empty) is a template: the game gives it no id, so it gets
  no record here.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from srctools import Keyvalues
from srctools.keyvalues import KeyValError
from srctools.vpk import VPK

from mapgen.analyze.output import dumps

SCHEMA_VERSION: Final = 7
VPK_NAME: Final = "insurgency_misc_dir.vpk"
THEATER_DIR: Final = "scripts/theaters/"
MAX_BASE_DEPTH: Final = 8
MAX_FILES: Final = 64
MAX_FILE_BYTES: Final = 4 * 1024 * 1024
MAX_KEYS: Final = 2_000_000
MAX_IMPORT_DEPTH: Final = 32

Reader = Callable[[str], bytes | None]


class TheaterError(ValueError):
    """The theater is missing, too large, nested too deep or does not parse."""


@dataclass
class Node:
    """One key of the merged theater: a value or a block, with the file and key path it was written at."""

    name: str
    value: str | None
    children: list[Node]
    file: str
    path: tuple[str, ...]

    def copy(self) -> Node:
        return Node(self.name, self.value, [c.copy() for c in self.children], self.file, self.path)

    def child(self, name: str) -> Node | None:
        lower = name.lower()
        return next((c for c in self.children if c.name.lower() == lower), None)

    def leaf(self, name: str) -> str | None:
        found = self.child(name)
        return found.value if found is not None else None


def merge(this: Node, base: Node) -> None:
    """Merge ``base`` into ``this`` as the engine does: first same-named match, else append; ``this`` wins."""
    if this.value is not None:
        return
    for b in base.children:
        lower = b.name.lower()
        match = next((d for d in this.children if d.name.lower() == lower), None)
        if match is None:
            this.children.append(b.copy())
        elif match.value is None and b.value is None:
            merge(match, b)


def _to_node(block: Keyvalues, file: str, path: tuple[str, ...], count: list[int]) -> Node:
    count[0] += 1
    if count[0] > MAX_KEYS:
        raise TheaterError(f"the theater has more than {MAX_KEYS} keys")
    here = (*path, block.name.lower()) if path or block.name else path
    if not block.has_children():
        return Node(block.real_name or "", block.value, [], file, here)
    return Node(block.real_name or "", None, [_to_node(c, file, here, count) for c in block], file, here)


@dataclass
class Theater:
    """The merged theater block, the files read and the entry file's bytes."""

    root: Node
    files: dict[str, str]
    entry: str
    entry_sha256: str

    def merged_sha256(self) -> str:
        """The sha256 of the merged tree in canonical form (compact JSON of names, values and order)."""

        def canon(node: Node) -> object:
            return [node.name, node.value if node.value is not None else [canon(c) for c in node.children]]

        text = json.dumps(canon(self.root), separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(text.encode("ascii")).hexdigest()


def _clean_name(name: str) -> str:
    """A ``#base`` name confined to the theater directory, or a ``TheaterError``."""
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or ".." in parts or ":" in name:
        raise TheaterError(f"#base name {name!r} leaves the theater directory")
    return "/".join(parts)


def load(read: Reader, entry: str) -> Theater:
    """The theater ``entry`` with its ``#base`` files merged in as the engine does (see the module docstring)."""
    files: dict[str, str] = {}
    count = [0]
    loaded = [0]

    def one(name: str, depth: int) -> Node:
        if depth > MAX_BASE_DEPTH:
            raise TheaterError(f"#base nests deeper than {MAX_BASE_DEPTH} files at {name}")
        loaded[0] += 1
        if loaded[0] > MAX_FILES:
            raise TheaterError(f"the theater includes more than {MAX_FILES} files")
        data = read(name)
        if data is None:
            raise TheaterError(f"theater file {name} not found")
        if len(data) > MAX_FILE_BYTES:
            raise TheaterError(f"theater file {name} is larger than {MAX_FILE_BYTES} bytes")
        files[name] = hashlib.sha256(data).hexdigest()
        try:
            parsed = Keyvalues.parse(data.decode("latin-1"), filename=name, allow_escapes=False)
        except KeyValError as error:
            raise TheaterError(f"theater file {name} does not parse: {error}") from error
        bases = [c.value for c in parsed if not c.has_children() and c.name.lower() == "#base"]
        blocks = [c for c in parsed if c.has_children() and c.name.lower() == "theater"]
        if len(blocks) != 1:
            raise TheaterError(f"theater file {name} has {len(blocks)} theater blocks, not one")
        root = _to_node(blocks[0], name, (), count)
        for base in bases:
            merge(root, one(_clean_name(base), depth + 1))
        return root

    clean = _clean_name(entry)
    root = one(clean, 0)
    return Theater(root, files, clean, files[clean])


def vpk_reader(archive: Path) -> tuple[Reader, list[str]]:
    """A reader of ``scripts/theaters/<name>`` inside the archive, and the names of the ``default*.theater`` files."""
    entries = {
        e.filename.replace("\\", "/").lower(): e
        for e in VPK(archive).fileinfos()
        if e.filename.lower().endswith(".theater")
    }

    def read(name: str) -> bytes | None:
        entry = entries.get(name.lower())
        if entry is None:
            entry = entries.get(THEATER_DIR + name.lower())
        if entry is None or entry.size > MAX_FILE_BYTES:
            return None if entry is None else b"\0" * (MAX_FILE_BYTES + 1)
        return entry.read()

    defaults = sorted(
        n for n in entries if n.startswith(THEATER_DIR + "default") and n.count("/") == THEATER_DIR.count("/")
    )
    return read, defaults


def directory_reader(directory: Path) -> Reader:
    """A reader of the files under ``directory``; a name that resolves outside it reads as missing."""
    top = directory.resolve()

    def read(name: str) -> bytes | None:
        path = (top / name).resolve()
        if not path.is_relative_to(top) or not path.is_file():
            return None
        if path.stat().st_size > MAX_FILE_BYTES:
            return b"\0" * (MAX_FILE_BYTES + 1)
        return path.read_bytes()

    return read


def load_path(path: Path, mode: str | None = None) -> Theater:
    """The theater at ``path``: a ``.vpk`` (its stock ``default.theater``), a theater file, or a directory
    holding ``default.theater``. With ``mode`` a vpk or a directory gives ``default_<mode>.theater`` instead:
    the theater a round of that mode loads. The squads are defined there, not in ``default.theater``."""
    if mode is not None and not re.fullmatch(r"[a-z0-9_]+", mode):
        raise TheaterError(f"{mode!r} is not a game mode name")
    if path.is_dir():
        return load(directory_reader(path), "default.theater" if mode is None else f"default_{mode}.theater")
    if path.suffix.lower() == ".vpk":
        read, defaults = vpk_reader(path)
        if not defaults:
            raise TheaterError(f"{path.name} holds no scripts/theaters/default*.theater")
        chosen = THEATER_DIR + ("default.theater" if mode is None else f"default_{mode}.theater")
        if mode is not None and chosen not in defaults:
            raise TheaterError(f"{path.name} holds no {chosen}")
        return load(read, chosen if chosen in defaults else defaults[0])
    if mode is not None:
        raise TheaterError("a mode needs a vpk or a directory, not a theater file")
    return load(directory_reader(path.parent), path.name)


# --- records -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Sourced:
    """A value with the file it came from and its key path in that file."""

    value: float | str | list[float]
    file: str
    key: str


@dataclass
class Record:
    """One definition: the values the theater holds for the record's fields, and the fields it doesn't hold."""

    name: str
    values: dict[str, Sourced] = field(default_factory=dict)
    lists: dict[str, list[Sourced]] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)


# The weapon slots of the engine in its own order (the token table that ``StringToWeaponSlot`` reads, at 0xb10180 in
# the library named in the module docstring). A gear item can change the capacity of each and add ammunition to it.
WEAPON_SLOTS: Final = ("primary", "secondary", "melee", "explosive")
# Fields per section: a field is a key path inside the definition. A field ending in "/*" takes every value
# in that block (a curve such as damage by distance, or the recoil block), keyed by the value's own name.
# Lists are repeated keys whose values are names of other definitions.
WEAPON_FIELDS: Final = (
    "rounds_per_minute",
    "weapon_slot",
    "weapon_min_subslot",
    "weapon_max_subslot",
    "weapon_type",
    "weapon_weight",
    "weapon_cost",
    "class_restricted",
    "ammo_clip/ammo_type",
    "ammo_clip/clip_max",
    "ammo_clip/clip_max_rounds",
    "ammo_clip/clip_default",
    "ballistics/spread",
    "ballistics/spread_frac_lean",
    "ballistics/spread_frac_jump",
    "ballistics/spread_frac_bipod",
    "ballistics/spray_frac_stand",
    "ballistics/spray_frac_crouch",
    "ballistics/spray_frac_prone",
    "ballistics/spray_frac_ironsight",
    "ballistics/spray_frac_lean",
    "ballistics/spray_frac_bipod",
    "ballistics/spreadstandfracbyspeed/*",
    "ballistics/spreadcrouchfracbyspeed/*",
    "ballistics/spreadpronefracbyspeed/*",
    "ballistics/spreadironsightfracbyspeed/*",
    "ballistics/sprayfracbyrecoilshots/*",
    "ballistics/sprayfracbyrecoilpercent/*",
    "ballistics/bulletcount",
    "ballistics/maxrange",
    "ballistics/firemodes/*",
    "recoil/*",
    "recoil/recoilbasefracbyweight/*",
    "recoil/recoilironsightfracbyweight/*",
    "recoil/recoilbipodfracbyweight/*",
    "recoil/recoilleanfracbyweight/*",
    "recoil/recoilmovefracbyweight/*",
    "recoil/recoilstandfracbyweight/*",
    "recoil/recoilcrouchfracbyweight/*",
    "recoil/recoilpronefracbyweight/*",
    "recoil/recoillowstaminafracbyweight/*",
    "recoil/recoilmaxfracbyweight/*",
    "sway/*",
    "optics/*",
    "optics_fov_override/*",
    "fov/*",
    "explosives/*",
)
AMMO_FIELDS: Final = (
    "carry",
    "bulletcount",
    "magsize",
    "suppressionincrement",
    "damage/*",
    "penetrationpower/*",
    "penetrationdamage/*",
    "damagehitgroups/*",
)
EXPLOSIVE_FIELDS: Final = (
    "entity_class",
    "detonatedamage",
    "detonatedamageradius",
    "detonatepenetrationradius",
    "fusetime",
    "cookable",
    "rocketstartspeed",
    "areadamagetime",
    "areadamagefrequency",
    "areadamageminradius",
    "areadamagemaxradius",
    "areadamagegrowspeed",
    "areadamageamount",
)
UPGRADE_FIELDS: Final = (
    "upgrade_slot",
    "upgrade_cost",
    "ammo_type_override",
    "magsize_override",
    "recoil/*",
    "sway/*",
    "optics/*",
    "optics_fov_override/*",
    "allowed_weapons/*",
)
TEMPLATE_FIELDS: Final = ("team", "buy_order/*", "allowed_items/*")
# Gear items (``theater/player_gear``): the armour's hit group factors scale the damage the wearer takes, and
# its penetration loss adds to a bullet's penetration value, which the ammo's penetration damage curve reads.
# ``weapon_slots`` adds to the capacity of a weapon slot; ``extra_ammo`` is one count for a slot, or a block with a
# count for a position in the slot.
GEAR_FIELDS: Final = (
    "gear_slot",
    "weapon_slots/*",
    "extra_ammo/*",
    *(f"extra_ammo/{slot}/*" for slot in WEAPON_SLOTS),
    "gear_weight",
    "gear_cost",
    "explosive_damage_frac",
    "penetration_power_loss",
    "penetration_power_required",
    "damagehitgroups/*",
)
# The player block (``theater/player_settings``) is one definition, not a section of them.
PLAYER_SECTION: Final = "player_settings"
PLAYER_FIELDS: Final = (
    "health",
    "speed/*",
    "stamina/*",
    "stamina/staminamaxbyweight/*",
    "turning/*",
    "suppression/*",
    "damage/damagehitgroups/*",
    "damage/default_penetration_power",
    "damage/max_penetration_distance",
    "damage/bulletpenetrationpower/*",
)
# A flashlight, laser or night-vision item keeps whatever numbers its definition holds (the bare "*": every
# number written directly in the definition), plus the weapons an attachment fits.
LIGHT_ITEM_FIELDS: Final = ("*", "allowed_weapons/*")
LIGHT_ITEM_SECTIONS: Final = ("weapon_upgrades", "gear")
LIGHT_ITEM_KINDS: Final = (
    ("flashlight", "flashlight"),
    ("laser", "laser"),
    ("nightvision", "night_vision"),
    ("nvg", "night_vision"),
)
# The ammo blocks that a definition takes whole, not merged with the ones it imports (module docstring).
AMMO_CURVES: Final = frozenset({"damage", "penetrationpower", "penetrationdamage"})
# Keys that steer the merge and say nothing about the item.
STRUCTURAL_KEYS: Final = frozenset({"isbase", "import"})
SECTIONS: Final = (
    ("weapons", WEAPON_FIELDS),
    ("ammo", AMMO_FIELDS),
    ("explosives", EXPLOSIVE_FIELDS),
    ("weapon_upgrades", UPGRADE_FIELDS),
    ("player_templates", TEMPLATE_FIELDS),
    ("player_gear", GEAR_FIELDS),
)
NAME_FIELDS: Final = frozenset(
    {
        "ammo_clip/ammo_type",
        "ammo_type_override",
        "entity_class",
        "team",
        "explosives/*",
        "ballistics/firemodes/*",
        "weapon_slot",
        "weapon_type",
        "gear_slot",
    }
)
NAME_LISTS: Final = frozenset({"allowed_weapons/*", "buy_order/*", "allowed_items/*"})


def _is_base(node: Node) -> bool:
    flag = node.leaf("isbase")
    return flag is not None and flag not in ("0", "")


def resolve_imports(section: Node, whole: frozenset[str] = frozenset(), include_base: bool = False) -> list[Node]:
    """The section's definitions, each with its ``import`` chain merged in; ``IsBase`` ones left out unless
    ``include_base``.

    A block named in ``whole`` (lower case) that a definition sets is not merged: the imported one is left out.
    """
    definitions: dict[str, Node] = {}
    for d in section.children:
        if d.value is None:
            definitions.setdefault(d.name.lower(), d)
    done: dict[str, Node] = {}

    def get(key: str, seen: frozenset[str]) -> Node:
        if key in done:
            return done[key]
        if len(seen) > MAX_IMPORT_DEPTH:
            raise TheaterError(f"import nests deeper than {MAX_IMPORT_DEPTH} definitions at {key}")
        node = definitions[key].copy()
        target = (node.leaf("import") or "").lower()
        if target and target in definitions and target not in seen and target != key:
            base = get(target, seen | {key})
            own = {c.name.lower() for c in node.children if c.value is None and c.name.lower() in whole}
            if own:
                kept = [c for c in base.children if c.name.lower() not in own]
                base = Node(base.name, base.value, kept, base.file, base.path)
            merge(node, base)
        done[key] = node
        return node

    out: list[Node] = []
    seen_names: set[str] = set()
    for d in section.children:
        key = d.name.lower()
        if d.value is not None or key in seen_names or (_is_base(d) and not include_base):
            continue
        seen_names.add(key)
        out.append(get(key, frozenset()))
    return out


def _number(text: str) -> float | None:
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _vector(text: str) -> list[float] | None:
    """Two to four numbers separated by spaces (a value such as ``spread``), or ``None``."""
    parts = text.split()
    if not 2 <= len(parts) <= 4:
        return None
    numbers = [_number(p) for p in parts]
    if any(n is None for n in numbers):
        return None
    return [int(n) if n.is_integer() else n for n in numbers if n is not None]


def _sourced(node: Node, as_name: bool) -> Sourced | None:
    if node.value is None:
        return None
    number = _number(node.value)
    vector = _vector(node.value) if number is None else None
    if number is not None:
        value: float | str | list[float] = int(number) if number.is_integer() else number
    elif vector is not None:
        value = vector
    elif as_name:
        value = node.value.strip().lower()
    else:
        return None  # the report holds numbers and names only, never other theater text
    return Sourced(value, node.file, "/".join(node.path))


def _walk(node: Node, parts: list[str]) -> Node | None:
    for part in parts:
        found = node.child(part)
        if found is None:
            return None
        node = found
    return node


def _direct_numbers(record: Record, block: Node) -> None:
    """Every number written directly in ``block``, except the keys that only steer the merge."""
    for c in block.children:
        got = _sourced(c, False)
        if got is not None and c.name.lower() not in STRUCTURAL_KEYS:
            record.values.setdefault(c.name.lower(), got)


def _record(definition: Node, fields: tuple[str, ...]) -> Record:
    record = Record(definition.name.lower())
    for name in fields:
        parts = name.split("/")
        if parts[-1] != "*":
            found = _walk(definition, parts)
            got = _sourced(found, name in NAME_FIELDS) if found is not None else None
            if got is None:
                record.missing.append(name)
            else:
                record.values[name] = got
            continue
        block = _walk(definition, parts[:-1])
        if block is None or block.value is not None:
            record.missing.append(name)
            continue
        prefix = "/".join(parts[:-1])
        if not prefix:
            _direct_numbers(record, block)
            continue
        if name in NAME_LISTS:
            items: list[Sourced] = []
            for c in block.children:
                got = _sourced(c, True)
                if got is not None:
                    items.append(Sourced(f"{c.name.lower()}:{got.value}", got.file, got.key))
            record.lists[prefix] = items
            continue
        for c in block.children:
            got = _sourced(c, name in NAME_FIELDS)
            if got is not None:
                record.values.setdefault(f"{prefix}/{c.name.lower()}", got)
    return record


def player_record(theater: Theater) -> Record | None:
    """The player block's record, or ``None`` when the theater has no player block."""
    block = theater.root.child(PLAYER_SECTION)
    if block is None or block.value is not None:
        return None
    return _record(block, PLAYER_FIELDS)


def records(theater: Theater) -> dict[str, list[Record]]:
    """The records of each section, in theater order."""
    out: dict[str, list[Record]] = {}
    for section_name, fields in SECTIONS:
        section = theater.root.child(section_name)
        whole = AMMO_CURVES if section_name == "ammo" else frozenset()
        definitions = resolve_imports(section, whole) if section is not None and section.value is None else []
        out[section_name] = [_record(d, fields) for d in definitions]
    return out


@dataclass
class LightItem:
    """A flashlight, laser or night-vision item: its kind, the section it is defined in and its record."""

    kind: str
    section: str
    record: Record


def light_items(theater: Theater) -> list[LightItem]:
    """The flashlight, laser and night-vision definitions of the theater, found by name, in theater order."""
    out: list[LightItem] = []
    for section_name in LIGHT_ITEM_SECTIONS:
        section = theater.root.child(section_name)
        if section is None or section.value is not None:
            continue
        for definition in resolve_imports(section):
            lower = definition.name.lower()
            kind = next((k for needle, k in LIGHT_ITEM_KINDS if needle in lower), None)
            if kind is not None:
                out.append(LightItem(kind, section_name, _record(definition, LIGHT_ITEM_FIELDS)))
    return out


SQUAD_TEAMS: Final = ("security", "insurgents")


def squads(theater: Theater) -> dict[str, list[list[Sourced]]]:
    """The squad blocks of each team (``teams/<team>/squads``): for each squad in order, the class template
    of each slot in order, with its file and key. A team without a squads block gets an empty list."""
    out: dict[str, list[list[Sourced]]] = {}
    for team in SQUAD_TEAMS:
        block = _walk(theater.root, ["teams", team, "squads"])
        rows: list[list[Sourced]] = []
        if block is not None and block.value is None:
            for squad in block.children:
                if squad.value is not None:
                    continue
                slots = [_sourced(slot, True) for slot in squad.children]
                rows.append([s for s in slots if s is not None])
        out[team] = rows
    return out


def _source_json(item: Sourced) -> dict[str, object]:
    return {"value": item.value, "file": item.file, "key": item.key}


def _iter_records(rows: list[Record]) -> Iterator[dict[str, object]]:
    for row in rows:
        yield {
            "name": row.name,
            "values": {k: _source_json(v) for k, v in sorted(row.values.items())},
            "lists": {k: [_source_json(v) for v in items] for k, items in sorted(row.lists.items())},
            "missing": sorted(row.missing),
        }


def report(theater: Theater) -> dict[str, object]:
    """The report document: the theater's hashes and files, and the records of each section."""
    sections = records(theater)
    player = player_record(theater)
    return {
        "schema_version": SCHEMA_VERSION,
        "theater": {
            "file": theater.entry,
            "sha256": theater.entry_sha256,
            "merged_sha256": theater.merged_sha256(),
            "files": [{"file": f, "sha256": h} for f, h in sorted(theater.files.items())],
        },
        "fields": {name: list(fields) for name, fields in SECTIONS},
        "records": {name: list(_iter_records(rows)) for name, rows in sections.items()},
        "player_fields": list(PLAYER_FIELDS),
        "player": next(_iter_records([player])) if player is not None else None,
        "squads": {
            team: [[_source_json(slot) for slot in squad] for squad in rows] for team, rows in squads(theater).items()
        },
        "light_item_fields": list(LIGHT_ITEM_FIELDS),
        "light_items": [
            {"kind": item.kind, "section": item.section, **row}
            for item in light_items(theater)
            for row in _iter_records([item.record])
        ],
    }


def report_json(theater: Theater) -> str:
    return dumps(report(theater)).decode("ascii")
