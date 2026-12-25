"""What a kit's thrown items do, from the theater entries of the items (`theater_reads.load_items`), not from their
names. The kit table checks each thrown item it hands out (`check`), and the explosives hook holds the values of all of
them (`thrown_names`, `values`), so a new, renamed or changed item needs no change here. Where no kit is drawn, a kind
plays its usual item (`default_definitions`).

A grenade with `ImpactDetonation` and no `FuseTime` goes off at its first contact (static read of the server library:
with no fuse no timer starts (`CBaseGrenade::UsesGrenadeTimer`), and the first touch of anything but a trigger sets it
off (`ImpactGrenadeTouch`, `HandleGrenadeImpact`)), a player too; only glass does not
(`CBaseGrenade::VPhysicsCollision`).

Not modelled, and so an error where the kit table is built (`check`): a combination of properties that no kind has a
rule for, an `ArmDelay` above 0, a `Gravity` other than the usual one, and throw speeds other than those the throw
tables fly (`throw_speeds`, `charge_speeds`, `BUNDLE_THROW_SPEED`)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any, Final, NamedTuple

from mapgen.sim import theater_reads

# The base of the grenades that are thrown as the throw tables fly them. A heavy grenade has another.
GRENADE_BASE: Final = "weapon_grenade_base"
FRAG_CLASS: Final = "grenade_frag"
# The gravity factor of an explosive whose theater sets none.
DEFAULT_GRAVITY_FACTOR: Final = 0.85
# The elasticity of one whose theater sets none (static read of `explosiveDefinition_t::Clear`).
DEFAULT_ELASTICITY: Final = 0.4
# The thrown kinds (`explosive_use.ALL_KINDS` without the launcher).
THROWN_KINDS: Final = ("frag", "smoke", "flash", "c4", "bundle", "fire", "incendiary")
# The bundle (`weapon_geballteladung`) imports a base that no theater file defines, so its throw speeds stay at what the
# engine sets before it reads a weapon: 750 standing and prone (static read of `weaponDefinition_t::InitFromKV`,
# 0x2d519a). Its own files do not set the key. Not measured.
BUNDLE_THROW_SPEED: Final = 750.0
# The theater keys of a burning area, in the order of `Values.area`.
AREA_KEYS: Final = (
    "AreaDamageTime",
    "AreaDamageFrequency",
    "AreaDamageMinRadius",
    "AreaDamageMaxRadius",
    "AreaDamageGrowSpeed",
    "AreaDamageAmount",
)


class ThrownError(ValueError):
    """A thrown item that the simulator has no rule for."""


class Touch(NamedTuple):
    """What an explosive does to a player that it touches in flight, and how it leaves them."""

    elasticity: float  # the share of its speed that it keeps off a teammate
    impact: tuple[tuple[float, float], ...]  # `ImpactDamage`: speeds, rising, and the health that each takes


class Values(NamedTuple):
    damage: float
    radius: float
    penetration: float
    fuse: float  # seconds; 0 with no timer
    contact: bool  # whether it goes off at its first contact
    flash_seconds: float  # `DetonateFlashDuration`; 0 for no flash
    # The burning area: its seconds, the seconds between two hits, its first and full radius, the seconds it grows in
    # and the damage of a hit. All 0 for no fire.
    area: tuple[float, float, float, float, float, float]
    touch: Touch
    flash_delay: float = 0.0  # `FlashDelay`: seconds from the bang to the blindness
    # The damage of blasts that sets it off where it lies (`Health`); infinite where blasts do nothing to it.
    holds: float = math.inf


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


def thrown_names() -> tuple[str, ...]:
    """The theater's thrown items, in name order: the rows of the items' values."""
    return tuple(name for name, kind in kinds().items() if kind in THROWN_KINDS)


def usual_items() -> dict[str, str]:
    """For each thrown kind of the theater, the item that it plays where no kit says which one is thrown: the first, by
    name, of the values that most items of the kind have."""
    found: dict[str, list[str]] = {}
    for name, kind in kinds().items():
        if kind in THROWN_KINDS:
            found.setdefault(kind, []).append(name)
    result = {}
    for kind, names in found.items():
        common = Counter(values(name) for name in names).most_common(1)[0][0]
        result[kind] = next(n for n in names if values(n) == common)
    return result


def default_definitions() -> dict[str, str]:
    """The explosive definition of each of `usual_items`."""
    return {kind: str(_explosive(name)[0]["entity"]) for kind, name in usual_items().items()}


def _explosive(name: str) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """The weapon row of `name` and the row of the explosive it throws."""
    items = theater_reads.load_items()
    row = items["weapons"].get(name)
    if row is None or row["entity"] not in items["explosives"]:
        raise ThrownError(f"{name}: the theater gives no explosive for it")
    return row, items["explosives"][row["entity"]]


def touch_of(entity: str) -> Touch:
    """The `Touch` of the explosive definition `entity` of the theater."""
    cells = theater_reads.load_items()["explosives"][entity]
    curve = tuple((float(p["x"]), float(p["y"])) for p in cells.get("ImpactDamage", ()))
    return Touch(_number(cells, "Elasticity", DEFAULT_ELASTICITY), curve)


def holds_of(entity: str) -> float:
    """How much damage of blasts sets the explosive definition `entity` off where it lies: its `Health` (1 without the
    key, static read of `explosiveDefinition_t`), infinite without `ReactExplosions`."""
    cells = theater_reads.load_items()["explosives"][entity]
    return _number(cells, "Health", 1.0) if _number(cells, "ReactExplosions") != 0.0 else math.inf


def values(name: str) -> Values:
    """The numbers of the thrown item `name`, as the theater gives them; `check` says whether they can be played."""
    row, cells = _explosive(name)
    area = [_number(cells, key) for key in AREA_KEYS]
    return Values(
        _number(cells, "DetonateDamage"),
        _number(cells, "DetonateDamageRadius"),
        _number(cells, "DetonatePenetrationRadius"),
        _number(cells, "FuseTime"),
        _number(cells, "ImpactDetonation") != 0.0,
        _number(cells, "DetonateFlashDuration"),
        (area[0], area[1], area[2], area[3], area[4], area[5]),
        touch_of(row["entity"]),
        _number(cells, "FlashDelay"),
        holds_of(row["entity"]),
    )


def throw_speeds() -> dict[str, float]:
    """The throw speeds that the throw tables fly: for each key, what most grenades of `GRENADE_BASE` have."""
    weapons = theater_reads.load_items()["weapons"]
    return _common(row["throw"] for _, row in sorted(weapons.items()) if row.get("import") == GRENADE_BASE)


def charge_speeds() -> dict[str, float]:
    """The throw speeds of a charge that the throw tables fly: what most charges have."""
    weapons = theater_reads.load_items()["weapons"]
    return _common(weapons[name]["throw"] for name, kind in kinds().items() if kind == "c4")


def _common(throws: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    found: dict[str, Counter[float]] = {}
    for throw in throws:
        for key, cell in throw.items():
            found.setdefault(key, Counter())[float(cell["value"])] += 1
    return {key: counts.most_common(1)[0][0] for key, counts in found.items()}


def _speeds_flown(kind: str) -> tuple[dict[str, float], bool]:
    """The speeds the tables fly for `kind`, and whether an item must name each of them."""
    aimed = ("GrenadeThrowSpeed", "GrenadeThrowSpeedProne")
    if kind == "c4":
        return {key: speed for key, speed in charge_speeds().items() if key in aimed}, True
    if kind == "bundle":
        return dict.fromkeys(aimed, BUNDLE_THROW_SPEED), False
    return throw_speeds(), True


def check(name: str) -> Values:
    """`values` of the thrown item `name`; an item that the simulator cannot play is an error that names it."""
    row, cells = _explosive(name)
    found = values(name)
    kind = kind_of(name)

    def refuse(why: str) -> ThrownError:
        return ThrownError(f"{name}: not modelled: {why}")

    if kind is None or kind not in THROWN_KINDS:
        raise refuse("no kind of thrown item")
    if kind in ("frag", "bundle", "c4") and (found.damage <= 0.0 or found.radius <= 0.0):
        raise refuse("no blast damage or radius")
    if found.contact and found.fuse > 0.0:
        raise refuse("ImpactDetonation together with a FuseTime")
    if not found.contact and found.fuse <= 0.0:
        raise refuse("neither a FuseTime nor ImpactDetonation")
    if found.contact and kind not in ("frag", "fire"):
        raise refuse(f"ImpactDetonation on a {kind}")
    if kind == "flash" and (found.radius <= 0.0 or found.flash_seconds <= 0.0):
        raise refuse("no flash radius or duration")
    if kind in ("fire", "incendiary") and min(found.area) <= 0.0:
        raise refuse("a burning area with a value missing")
    if _number(cells, "ArmDelay") > 0.0:
        raise refuse("an ArmDelay on a thrown grenade")
    cookable = _number(cells, "Cookable", 1.0) != 0.0
    if kind != "c4" and cookable == (kind == "fire"):
        raise refuse(f"Cookable {int(cookable)} on a {kind}")
    if _number(cells, "Gravity", DEFAULT_GRAVITY_FACTOR) != DEFAULT_GRAVITY_FACTOR:
        raise refuse("a Gravity of its own")
    speeds, needed = _speeds_flown(kind)
    for key, speed in speeds.items():
        if _number(row["throw"], key, -1.0 if needed else speed) != speed:
            raise refuse(f"its {key} is not the {speed:g} that the throw tables fly")
    return found
