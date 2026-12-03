"""The stock weapon upgrades that change magazines or reloads, read from the game's theater.

The corpus has no theater files, so the builder image reads the stock theater at measure time: the archive
``insurgency_misc_dir.vpk`` holds ``scripts/theaters/default*.theater`` (KeyValues, with ``#base`` includes).
The files are untrusted input: ``#base`` depth, the number of files and each file's size are bounded. VPK and
KeyValues parsing is srctools'; this module only walks the parsed tree.

Theater layout this reader relies on (names compare in lower case):

- ``weapons`` holds one block per weapon class. Its ``allowed_weapon_upgrades`` (or ``upgrades``) block lists
  the upgrade names that weapon may use, as values.
- ``weapon_upgrades`` holds one block per upgrade, with its fields. A field counts when its name contains
  ``mag``, ``clip``, ``ammo`` or ``reload``.
- ``player_templates`` holds one block per kit. Its ``buy_order`` or ``weapons`` block lists weapon classes
  and its ``weapon_upgrades`` or ``upgrades`` block lists upgrade names. A template whose name contains
  ``bot`` is a bot kit.

The output is derived data for the operator: never commit it, or any theater file (principle 1).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final

from srctools import Keyvalues
from srctools.keyvalues import KeyValError
from srctools.vpk import VPK

from mapgen.analyze.output import dumps

SCHEMA_VERSION: Final = 1
VPK_NAME: Final = "insurgency_misc_dir.vpk"
THEATER_DIR: Final = "scripts/theaters/"
MAX_BASE_DEPTH: Final = 8
MAX_FILES: Final = 64
MAX_FILE_BYTES: Final = 4 * 1024 * 1024
FIELD_WORDS: Final = ("mag", "clip", "ammo", "reload")
WEAPON_UPGRADE_BLOCKS: Final = ("allowed_weapon_upgrades", "upgrades")
TEMPLATE_WEAPON_BLOCKS: Final = ("buy_order", "weapons")
TEMPLATE_UPGRADE_BLOCKS: Final = ("weapon_upgrades", "upgrades")

Tree = dict[str, Any]
Reader = Callable[[str], bytes | None]


class TheaterError(ValueError):
    """The theater is missing, too large, nested too deep or does not parse."""


def _to_tree(block: Keyvalues) -> Tree:
    """A block as nested dicts with lower-case keys; a repeated block merges, a repeated value keeps the last."""
    tree: Tree = {}
    for child in block:
        key = child.name.lower()
        if child.has_children():
            existing = tree.get(key)
            sub = _to_tree(child)
            tree[key] = _merge(existing, sub) if isinstance(existing, dict) else sub
        else:
            tree[key] = child.value
    return tree


def _merge(base: Tree, over: Tree) -> Tree:
    merged = dict(base)
    for key, value in over.items():
        old = merged.get(key)
        merged[key] = _merge(old, value) if isinstance(old, dict) and isinstance(value, dict) else value
    return merged


def load_theater(read: Reader, name: str) -> Tree:
    """The theater ``name`` with its ``#base`` files merged under it (the including file wins)."""
    seen = [0]

    def load(file: str, depth: int) -> Tree:
        if depth > MAX_BASE_DEPTH:
            raise TheaterError(f"#base nests deeper than {MAX_BASE_DEPTH} files at {file}")
        seen[0] += 1
        if seen[0] > MAX_FILES:
            raise TheaterError(f"the theater includes more than {MAX_FILES} files")
        data = read(file)
        if data is None:
            raise TheaterError(f"theater file {file} not found")
        if len(data) > MAX_FILE_BYTES:
            raise TheaterError(f"theater file {file} is larger than {MAX_FILE_BYTES} bytes")
        try:
            root = Keyvalues.parse(data.decode("utf-8", errors="replace"), filename=file)
        except KeyValError as error:
            raise TheaterError(f"theater file {file} does not parse: {error}") from error
        own = _to_tree(root)
        body = own.get("theater")
        if not isinstance(body, dict):
            raise TheaterError(f"theater file {file} has no theater block")
        result: Tree = {}
        for child in root.find_all("theater", "#base"):
            result = _merge(result, load(child.value.replace("\\", "/").lstrip("/"), depth + 1))
        for child in root:  # a "#base" outside the theater block, the usual place in stock files
            if child.name.lower() == "#base" and not child.has_children():
                result = _merge(result, load(child.value.replace("\\", "/").lstrip("/"), depth + 1))
        body = {k: v for k, v in body.items() if k != "#base"}
        return _merge(result, body)

    return load(name, 0)


def _values(block: object) -> list[str]:
    if not isinstance(block, dict):
        return []
    return [v.strip().lower() for v in block.values() if isinstance(v, str) and v.strip()]


def _first_block(tree: Mapping[str, Any], names: tuple[str, ...]) -> list[str]:
    return sorted({v for name in names for v in _values(tree.get(name))})


def upgrade_report(theater: Tree) -> dict[str, Any]:
    """The weapons of the stock kits, their allowed upgrades with the magazine and reload fields, and bot use."""
    definitions = theater.get("weapon_upgrades")
    definitions = definitions if isinstance(definitions, dict) else {}
    templates = theater.get("player_templates")
    templates = templates if isinstance(templates, dict) else {}
    kit_weapons: set[str] = set()
    bot_upgrades: set[str] = set()
    for name, template in templates.items():
        if not isinstance(template, dict):
            continue
        kit_weapons.update(_first_block(template, TEMPLATE_WEAPON_BLOCKS))
        if "bot" in name:
            bot_upgrades.update(_first_block(template, TEMPLATE_UPGRADE_BLOCKS))
    weapons = theater.get("weapons")
    weapons = weapons if isinstance(weapons, dict) else {}
    out = []
    for weapon in sorted(kit_weapons):
        block = weapons.get(weapon)
        allowed = _first_block(block, WEAPON_UPGRADE_BLOCKS) if isinstance(block, dict) else []
        upgrades = []
        for upgrade in allowed:
            definition = definitions.get(upgrade)
            fields = (
                {
                    k: v
                    for k, v in sorted(definition.items())
                    if isinstance(v, str) and any(word in k for word in FIELD_WORDS)
                }
                if isinstance(definition, dict)
                else {}
            )
            if fields:
                upgrades.append({"name": upgrade, "fields": fields, "used_by_bots": upgrade in bot_upgrades})
        out.append({"weapon": weapon, "upgrades": upgrades})
    return {"schema_version": SCHEMA_VERSION, "weapons": out, "bot_upgrades": sorted(bot_upgrades)}


def report_json(theater: Tree) -> str:
    return dumps(upgrade_report(theater)).decode("ascii")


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


def read_stock_upgrades(archive: Path) -> str:
    """The report JSON for the stock theater in the archive (``default.theater`` when present)."""
    read, defaults = vpk_reader(archive)
    if not defaults:
        raise TheaterError(f"{archive.name} holds no scripts/theaters/default*.theater")
    chosen = THEATER_DIR + "default.theater"
    return report_json(load_theater(read, chosen if chosen in defaults else defaults[0]))
