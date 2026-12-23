"""What a kit's thrown items do, from the theater entries of the items (`theater_reads.load_items`), not from their
names. The kit table checks each frag it hands out (`frag`), and the explosives hook holds the values of all of them
(`frag_names`, `values`), so a new or renamed item needs no change here.

A grenade with `ImpactDetonation` and no `FuseTime` goes off at its first contact (static read of the server library:
with no fuse no timer starts (`CBaseGrenade::UsesGrenadeTimer`), and the first touch of anything but a trigger sets it
off (`ImpactGrenadeTouch`, `HandleGrenadeImpact`)). A player who is touched takes the impact damage and the grenade is
a dud (`CGrenadeThrownBase::ResolveFlyCollisionCustom`: `MakeDud` replaces the think that would set it off).

Not modelled, and so an error where the kit table is built: a grenade with both a fuse and `ImpactDetonation`, or with
neither; an `ArmDelay` above 0; a `Cookable` or a `Gravity` other than the frag's; and throw speeds other than those
the throw tables fly (`throw_speeds`)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

from mapgen.sim import theater_reads

# The base of the grenades that are thrown as the throw tables fly them. A heavy grenade has another.
GRENADE_BASE: Final = "weapon_grenade_base"
FRAG_CLASS: Final = "grenade_frag"
# The gravity factor of an explosive whose theater sets none.
DEFAULT_GRAVITY_FACTOR: Final = 0.85


class ThrownError(ValueError):
    """A thrown item that the simulator has no rule for."""


class Values(NamedTuple):
    damage: float
    radius: float
    penetration: float
    fuse: float  # seconds; 0 with no timer
    contact: bool  # whether it goes off at its first contact


def grenade_source(key: str, speed: float) -> tuple[str, str]:
    """The theater file and the key path at which a grenade of `GRENADE_BASE` has `speed` for `key`."""
    for _, row in sorted(theater_reads.load_items()["weapons"].items()):
        if row.get("import") == GRENADE_BASE and _number(row["throw"], key, -1.0) == speed:
            file, _, path = str(row["throw"][key]["source"]).partition(":")
            return file, path
    raise ThrownError(f"no grenade has {key} {speed:g}")


def _number(cells: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    return float(cells[key]["value"]) if key in cells else default


# The base of the heavy grenade, thrown as a bundle and not by the tables of `GRENADE_BASE`.
HEAVY_BASE: Final = "weapon_grenade_base_heavy"


def kind_of(name: str) -> str | None:
    """The simulator's kind (`explosive_use.ALL_KINDS`) of the theater's weapon `name`, from its class, its base and
    what it throws; None for one that is no thrown item or launcher of a kit's explosive place."""
    items = theater_reads.load_items()
    row = items["weapons"].get(name)
    if row is None or row.get("weapon_slot") != "explosive" or row["entity"] not in items["explosives"]:
        return None
    cells, group = items["explosives"][row["entity"]], row.get("weapon_class")
    base, entity_class = row.get("import"), cells.get("entity_class")
    if group == FRAG_CLASS:
        return {GRENADE_BASE: "frag", HEAVY_BASE: "bundle"}.get(base or "")
    if group == "grenade_incendiary" and _number(cells, "AreaDamageTime") > 0.0:
        return "fire" if _number(cells, "ImpactDetonation") != 0.0 else "incendiary"
    if group == "launcher" and entity_class == "rocket":
        return "launcher"
    if group == "other_explosive" and entity_class == "remote" and _number(cells, "DetonateDamage") > 0.0:
        return "c4"
    return {"grenade_smoke": "smoke", "grenade_flash": "flash"}.get(group or "")


def kinds() -> dict[str, str]:
    """`kind_of` of every weapon of the theater that has a kind, in name order."""
    found = ((name, kind_of(name)) for name in sorted(theater_reads.load_items()["weapons"]))
    return {name: kind for name, kind in found if kind is not None}


def launchers() -> tuple[str, ...]:
    """The weapons of a kit's explosive place that fire their rounds instead of being thrown, in name order."""
    weapons = theater_reads.load_items()["weapons"]
    return tuple(
        name
        for name, row in sorted(weapons.items())
        if row.get("weapon_slot") == "explosive" and row.get("weapon_type") == "projectile"
    )


def _plain(cells: Mapping[str, Any]) -> dict[str, Any]:
    return {key: cell["value"] if isinstance(cell, Mapping) else cell for key, cell in cells.items()}


def like(name: str, definition: str) -> None:
    """A thrown item of a kind other than frag and launcher plays the explosive definition of its kind
    (`explosive_use.DEFAULT_DEFINITIONS`), not its own. So an item whose explosive values or throw speeds differ from
    those is an error that names it and what differs."""
    row, cells = _explosive(name)
    items = theater_reads.load_items()
    mine, theirs = _plain(cells), _plain(items["explosives"][definition])
    differ = sorted(key for key in {*mine, *theirs} if mine.get(key) != theirs.get(key))
    speeds = [_plain(w["throw"]) for w in items["weapons"].values() if w["entity"] == definition]
    if speeds and _plain(row["throw"]) not in speeds:
        differ.append("throw speeds")
    if differ:
        raise ThrownError(f"{name}: not modelled: it would play {definition}, but differs in {', '.join(differ)}")


def frag_names() -> tuple[str, ...]:
    """The theater's hand frags, in name order."""
    weapons = theater_reads.load_items()["weapons"]
    return tuple(
        name
        for name, row in sorted(weapons.items())
        if row.get("weapon_class") == FRAG_CLASS and row.get("import") == GRENADE_BASE
    )


def _explosive(name: str) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """The weapon row of `name` and the row of the explosive it throws."""
    items = theater_reads.load_items()
    row = items["weapons"].get(name)
    if row is None or row["entity"] not in items["explosives"]:
        raise ThrownError(f"{name}: the theater gives no explosive for it")
    return row, items["explosives"][row["entity"]]


def values(name: str) -> Values:
    """The numbers of the frag `name`, as the theater gives them; `frag` checks that they can be played."""
    cells = _explosive(name)[1]
    return Values(
        _number(cells, "DetonateDamage"),
        _number(cells, "DetonateDamageRadius"),
        _number(cells, "DetonatePenetrationRadius"),
        _number(cells, "FuseTime"),
        _number(cells, "ImpactDetonation") != 0.0,
    )


def throw_speeds() -> dict[str, float]:
    """The throw speeds that the throw tables fly: for each key, what most grenades of `GRENADE_BASE` have."""
    weapons = theater_reads.load_items()["weapons"]
    found: dict[str, Counter[float]] = {}
    for _, row in sorted(weapons.items()):
        if row.get("import") == GRENADE_BASE:
            for key, cell in row["throw"].items():
                found.setdefault(key, Counter())[float(cell["value"])] += 1
    return {key: counts.most_common(1)[0][0] for key, counts in found.items()}


def frag(name: str) -> Values:
    """`values` of the frag `name`; an item that the simulator cannot play is an error that names it."""
    row, cells = _explosive(name)
    found = values(name)

    def refuse(why: str) -> ThrownError:
        return ThrownError(f"{name}: not modelled: {why}")

    if found.damage <= 0.0 or found.radius <= 0.0:
        raise refuse("no blast damage or radius")
    if found.contact and found.fuse > 0.0:
        raise refuse("ImpactDetonation together with a FuseTime")
    if not found.contact and found.fuse <= 0.0:
        raise refuse("neither a FuseTime nor ImpactDetonation")
    if _number(cells, "ArmDelay") > 0.0:
        raise refuse("an ArmDelay on a thrown grenade")
    if _number(cells, "Cookable", 1.0) == 0.0:
        raise refuse("Cookable 0 on a frag")
    if _number(cells, "Gravity", DEFAULT_GRAVITY_FACTOR) != DEFAULT_GRAVITY_FACTOR:
        raise refuse("a Gravity of its own")
    for key, speed in throw_speeds().items():
        if _number(row["throw"], key, -1.0) != speed:
            raise refuse(f"its {key} is not the {speed:g} that the throw tables fly")
    return found
