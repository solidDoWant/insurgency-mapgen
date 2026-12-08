"""The Security squad slot whose class can carry each weapon, read from the theater the server loads.

A squad slot gives a player its class: ``teams/security/squads`` holds one block per squad, in order, and
each block lists its slots in order as ``"<role>" "<class template>"``. The squad and the slot a player
joins with ``joinsquad <squad> <slot>`` are these positions, counted from 0. A class template in
``player_templates`` lists the weapons the class may buy as ``"weapon" "<classname>"`` values of its
``allowed_items`` block. The tug2 checkpoint theater (``theaters/src/theater_tug_nvg_default_checkpoint.theater``)
shows this layout.

The measurement puppet joins the slot of each weapon before it buys the weapon, so it buys with a class
that can carry it. A weapon that no Security class can carry has no slot. The theater is untrusted input
and is read with :mod:`mapgen.build.theater`; this module only walks the merged tree.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from mapgen.build.theater import Node, Theater, directory_reader, load, resolve_imports, vpk_reader

# The theater a checkpoint round loads: the stock layout names a mode's theater default_<mode>.theater.
CHECKPOINT_THEATER: Final = "default_checkpoint.theater"


def _block(node: Node | None, name: str) -> Node | None:
    found = node.child(name) if node is not None else None
    return found if found is not None and found.value is None else None


def security_slots(theater: Theater) -> list[tuple[int, int, str]]:
    """Every Security squad slot as ``(squad, slot, class template)``, in the order the theater lists them."""
    squads = _block(_block(_block(theater.root, "teams"), "security"), "squads")
    if squads is None:
        return []
    slots: list[tuple[int, int, str]] = []
    blocks = [squad for squad in squads.children if squad.value is None]
    for number, squad in enumerate(blocks):
        entries = [entry for entry in squad.children if entry.value is not None]
        slots.extend((number, slot, entry.value or "") for slot, entry in enumerate(entries))
    return slots


def allowed_weapons(theater: Theater) -> dict[str, frozenset[str]]:
    """The weapon classnames that each class template may buy, by template name in lower case."""
    templates = _block(theater.root, "player_templates")
    if templates is None:
        return {}
    allowed: dict[str, frozenset[str]] = {}
    for template in resolve_imports(templates):
        items = _block(template, "allowed_items")
        names = (
            item.value.lower()
            for item in (items.children if items is not None else [])
            if item.value is not None and item.name.lower() == "weapon"
        )
        allowed[template.name.lower()] = frozenset(names)
    return allowed


def weapon_slots(theater: Theater, weapons: list[str]) -> dict[str, tuple[int, int]]:
    """For each of ``weapons``, the first Security squad slot whose class can carry it.

    Slots are tried in squad order, then slot order. A weapon that no Security class can carry is left out.
    """
    allowed = allowed_weapons(theater)
    slots = security_slots(theater)
    chosen: dict[str, tuple[int, int]] = {}
    for weapon in sorted(weapons):
        for squad, slot, template in slots:
            if weapon.lower() in allowed.get(template.lower(), frozenset()):
                chosen[weapon] = (squad, slot)
                break
    return chosen


def read_theater(archive: Path, theater: str | None = None) -> Theater | None:
    """The checkpoint theater in the game archive ``archive``; ``None`` when the server has no such archive.
    With ``theater`` it reads that theater instead: the file ``scripts/theaters/<theater>.theater`` next to
    the archive (a loose file the operator installed), or inside the archive. Raises ``TheaterError`` when
    the theater is missing or does not parse."""
    if not archive.is_file():
        return None
    vpk_read, _ = vpk_reader(archive)
    if theater is None:
        return load(vpk_read, CHECKPOINT_THEATER)
    loose = directory_reader(archive.parent / "scripts" / "theaters")

    def read(name: str) -> bytes | None:
        found = loose(name)
        return vpk_read(name) if found is None else found

    return load(read, f"{theater}.theater")


def read_weapon_slots(
    archive: Path, weapons: list[str], theater: str | None = None
) -> dict[str, tuple[int, int]] | None:
    """:func:`weapon_slots` of :func:`read_theater`; ``None`` when the server has no archive."""
    found = read_theater(archive, theater)
    return None if found is None else weapon_slots(found, weapons)
