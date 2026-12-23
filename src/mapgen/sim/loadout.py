"""Class kits and the seeded loadout sampler.

A kit is the default ``buy_order`` of a stock class template, read as numbers from `mapgen.sim.kit_values`
(each value keeps its theater file and key). `sample` gives each agent of a team one class, uniformly among the
team's stock classes (the VIP templates are not stock classes), and that class's kit. A primary whose reloads
are not measured plays with a stand-in's (`mapgen.sim.kits.STAND_INS`, listed in `report_block`).

`Loadout.view` is the kit as an agent observes it (`mapgen.sim.policy.LoadoutView`). `fixed` is the kit of a
played round with one fixed weapon per agent (`mapgen.sim.kits`): that primary and nothing else, because
those rounds carry only the gun.

Each agent draws from its own generator, `SeedSequence([*round_seed state, team, index])`, so an agent's
loadout does not depend on how many agents or rounds run beside it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Final

import numpy as np

from mapgen.sim import kit_values
from mapgen.sim.guns import GUNS
from mapgen.sim.kits import kit_guns
from mapgen.sim.policy import LoadoutView

TEAMS: Final = ("security", "insurgents")
# The engagement class of each kit primary. A category, not a number.
ENGAGEMENT_CLASS: Final[Mapping[str, str]] = {
    "weapon_akm": "rifle",
    "weapon_aks74u": "smg",
    "weapon_fal": "rifle",
    "weapon_m14": "marksman",
    "weapon_m16a4": "rifle",
    "weapon_m1a1": "rifle",
    "weapon_m249": "machine_gun",
    "weapon_m40a1": "sniper",
    "weapon_m4a1": "rifle",
    "weapon_m590": "shotgun",
    "weapon_mk18": "rifle",
    "weapon_mosin": "sniper",
    "weapon_mp40": "smg",
    "weapon_mp5": "smg",
    "weapon_rpk": "machine_gun",
    "weapon_sks": "marksman",
    "weapon_sterling": "smg",
    "weapon_toz": "shotgun",
    "weapon_ump45": "smg",
}

# The engagement class of the other guns, from the theater's class of the weapon. A pistol, a launcher and an empty hand
# have none.
_THEATER_CLASS: Final[Mapping[str, str]] = {
    "rifle_automatic_fire": "rifle",
    "rifle_controlled_fire": "rifle",
    "smg": "smg",
    "sniper_rifle": "sniper",
    "shotgun": "shotgun",
    "lmg": "machine_gun",
}


@cache
def engagement_class(weapon: str) -> str | None:
    """The engagement class of any gun of the theater; None for a weapon with none. Kept, since an environment with
    drawn kits asks for each of thousands of rows, and each answer reads the theater's tables from their files."""
    from mapgen.sim import kit_draw, weapon_stats  # noqa: PLC0415

    if weapon in ENGAGEMENT_CLASS:
        return ENGAGEMENT_CLASS[weapon]
    if weapon in kit_draw.LAUNCHERS or weapon not in weapon_stats.load()["weapons"]:
        return None
    if weapon in kit_draw.MARKSMAN:
        return "marksman"
    return _THEATER_CLASS.get(str(weapon_stats.load()["weapons"][weapon]["class"]))


@dataclass(frozen=True)
class Value:
    """One theater value with the file and key path it was read from."""

    value: object
    file: str
    key: str


@dataclass(frozen=True)
class Loadout:
    """What one agent carries. Numbers keep their source (`Value`); a value the theater leaves unset is `None`."""

    template: str
    team: str
    primary: str
    engagement_class: str
    rate_of_fire: float | None  # rounds per second
    effective_range: Value | None  # ballistics/maxrange
    spread: Value | None
    recoil: tuple[tuple[str, Value], ...]
    magazine: int | None
    optic: str
    secondary: str
    explosives: tuple[str, ...]
    explosive_count: int
    armour: str

    def view(self) -> LoadoutView:
        """The kit as the agent observes it: the numbers without their source."""
        return LoadoutView(
            primary=self.primary,
            engagement_class=self.engagement_class,
            rate_of_fire=self.rate_of_fire,
            recoil=tuple((k.removeprefix("recoil/"), _numbers(v)) for k, v in self.recoil),
            spread=_numbers(self.spread),
            effective_range=None if self.effective_range is None else float(_scalar(self.effective_range)),
            magazine=self.magazine,
            optic=self.optic,
            secondary=self.secondary,
            explosives=self.explosives,
            explosive_count=self.explosive_count,
            armour=self.armour,
        )


def _scalar(value: Value) -> float:
    if isinstance(value.value, bool) or not isinstance(value.value, int | float):
        raise ValueError(f"{value.file} {value.key}: expected a number")
    return float(value.value)


def _numbers(value: Value | None) -> tuple[float, ...]:
    """A theater value as its numbers in order: one for a number, every item for a list."""
    if value is None:
        return ()
    items = value.value if isinstance(value.value, list | tuple) else [value.value]
    return tuple(_scalar(Value(item, value.file, value.key)) for item in items)


def _value(entry: object) -> Value | None:
    if not isinstance(entry, Mapping):
        return None
    return Value(entry["value"], str(entry["file"]), str(entry["key"]))


def _classes(doc: Mapping[str, object]) -> Mapping[str, Mapping[str, object]]:
    classes = doc["classes"]
    assert isinstance(classes, Mapping)
    return classes


def stock_classes(team: str, doc: Mapping[str, object] | None = None) -> list[str]:
    """The team's stock classes, sorted, without the VIP ones."""
    doc = kit_values.load() if doc is None else doc
    return sorted(n for n, c in _classes(doc).items() if c["team"] == team)


def played_classes(team: str, doc: Mapping[str, object] | None = None) -> list[str]:
    """The team's stock classes whose primary a played round can fire: its gun, with any stand-in's reloads,
    has every number the engagement model needs (`mapgen.sim.guns.Gun.missing`). A class whose primary is not
    measured yet is left out until it is."""
    doc = kit_values.load() if doc is None else doc
    return [c for c in stock_classes(team, doc) if not kit_guns([kit(c, doc).primary])[0].missing()]


def kit(template: str, doc: Mapping[str, object] | None = None) -> Loadout:
    """The default kit of one class template."""
    doc = kit_values.load() if doc is None else doc
    cls = _classes(doc)[template]
    primary = str(cls["primary"])
    weapons = doc["weapons"]
    ammo = doc["ammo"]
    assert isinstance(weapons, Mapping)
    assert isinstance(ammo, Mapping)
    row = weapons[primary]
    cycle = GUNS[primary].cycle
    explosives = tuple(str(e) for e in cls["explosives"])  # ty: ignore[not-iterable]
    count = 0
    for name in explosives:
        kind = weapons[name].get("ammo_clip/ammo_type") if name in weapons else None
        carry = _value(ammo.get(str(kind["value"]), {}).get("carry")) if kind else None
        count += int(carry.value) if carry is not None and isinstance(carry.value, int | float) else 0
    buy = cls["buy_order"]
    upgrades = [str(e["name"]) for e in buy if e["kind"] == "weapon_upgrade"]  # ty: ignore[not-iterable]
    gear = [str(e["name"]) for e in buy if e["kind"] == "gear"]  # ty: ignore[not-iterable]
    magazine = GUNS[primary].magazine
    return Loadout(
        template=template,
        team=str(cls["team"]),
        primary=primary,
        engagement_class=ENGAGEMENT_CLASS[primary],
        rate_of_fire=None if cycle is None else 1 / cycle,
        effective_range=_value(row.get("ballistics/maxrange")),
        spread=_value(row.get("ballistics/spread")),
        recoil=tuple((k, v) for k in sorted(row) if k.startswith("recoil/") and (v := _value(row[k])) is not None),
        magazine=magazine,
        optic=next((u for u in upgrades if u.startswith("optic_")), "none"),
        secondary=str(cls["secondary"]) if cls["secondary"] else "none",
        explosives=explosives,
        explosive_count=count,
        armour=next((g for g in gear if "armor" in g), "none"),
    )


def fixed(weapon: str, doc: Mapping[str, object] | None = None) -> LoadoutView:
    """The observed kit of an agent that plays one fixed weapon: its numbers from the theater values (unset
    where the values file has no row for it), no optic, secondary, explosives or armour."""
    doc = kit_values.load() if doc is None else doc
    weapons = doc["weapons"]
    assert isinstance(weapons, Mapping)
    row = weapons.get(weapon, {})
    cycle = GUNS[weapon].cycle
    return Loadout(
        template="none",
        team="none",
        primary=weapon,
        engagement_class=ENGAGEMENT_CLASS[weapon],
        rate_of_fire=None if cycle is None else 1 / cycle,
        effective_range=_value(row.get("ballistics/maxrange")),
        spread=_value(row.get("ballistics/spread")),
        recoil=tuple((k, v) for k in sorted(row) if k.startswith("recoil/") and (v := _value(row[k])) is not None),
        magazine=GUNS[weapon].magazine,
        optic="none",
        secondary="none",
        explosives=(),
        explosive_count=0,
        armour="none",
    ).view()


def sample(
    round_seed: np.random.SeedSequence | int,
    team: str,
    count: int,
    doc: Mapping[str, object] | None = None,
    *,
    classes: Sequence[str] | None = None,
) -> list[Loadout]:
    """The loadouts of agents 0 to `count` - 1 of `team` in one round, each class drawn uniformly from
    `classes` (the team's stock classes by default).

    Agent `i` takes the generator seeded from the round's seed, the team and `i`, so the same round gives
    the same loadouts however many agents or rounds run with it."""
    if team not in TEAMS:
        raise ValueError(f"unknown team {team!r}")
    doc = kit_values.load() if doc is None else doc
    seq = round_seed if isinstance(round_seed, np.random.SeedSequence) else np.random.SeedSequence(round_seed)
    state = [int(x) for x in seq.generate_state(2)]
    classes = stock_classes(team, doc) if classes is None else sorted(classes)
    if not classes:
        raise ValueError(f"no classes to sample for {team!r}")
    out = []
    for i in range(count):
        rng = np.random.default_rng(np.random.SeedSequence([*state, TEAMS.index(team), i]))
        out.append(kit(classes[int(rng.integers(len(classes)))], doc))
    return out


__all__ = [
    "ENGAGEMENT_CLASS",
    "Loadout",
    "Value",
    "engagement_class",
    "fixed",
    "kit",
    "played_classes",
    "sample",
    "stock_classes",
]
