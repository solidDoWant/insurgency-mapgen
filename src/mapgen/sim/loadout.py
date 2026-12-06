"""Class kits and the seeded loadout sampler.

A kit is the default ``buy_order`` of a stock class template, read as numbers from `mapgen.sim.kit_values`
(each value keeps its theater file and key). `sample` gives each agent of a team one class, uniformly among the
team's stock classes (the VIP templates are not stock classes), and that class's kit. A primary whose reloads
are not measured plays with a stand-in's (`mapgen.sim.kits.STAND_INS`, listed in `report_block`).

Each agent draws from its own generator, `SeedSequence([*round_seed state, team, index])`, so an agent's
loadout does not depend on how many agents or rounds run beside it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np

from mapgen.sim import kit_values
from mapgen.sim.guns import GUNS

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
    "weapon_toz": "shotgun",
    "weapon_ump45": "smg",
}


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
    explosives = tuple(str(e) for e in cls["explosives"])  # type: ignore[attr-defined]
    count = 0
    for name in explosives:
        kind = weapons[name].get("ammo_clip/ammo_type") if name in weapons else None
        carry = _value(ammo.get(str(kind["value"]), {}).get("carry")) if kind else None
        count += int(carry.value) if carry is not None and isinstance(carry.value, int | float) else 0
    buy = cls["buy_order"]
    upgrades = [str(e["name"]) for e in buy if e["kind"] == "weapon_upgrade"]  # type: ignore[attr-defined]
    gear = [str(e["name"]) for e in buy if e["kind"] == "gear"]  # type: ignore[attr-defined]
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


def sample(
    round_seed: np.random.SeedSequence | int,
    team: str,
    count: int,
    doc: Mapping[str, object] | None = None,
) -> list[Loadout]:
    """The loadouts of agents 0 to `count` - 1 of `team` in one round.

    Agent `i` takes the generator seeded from the round's seed, the team and `i`, so the same round gives
    the same loadouts however many agents or rounds run with it."""
    if team not in TEAMS:
        raise ValueError(f"unknown team {team!r}")
    doc = kit_values.load() if doc is None else doc
    seq = round_seed if isinstance(round_seed, np.random.SeedSequence) else np.random.SeedSequence(round_seed)
    state = [int(x) for x in seq.generate_state(2)]
    classes = stock_classes(team, doc)
    out = []
    for i in range(count):
        rng = np.random.default_rng(np.random.SeedSequence([*state, TEAMS.index(team), i]))
        out.append(kit(classes[int(rng.integers(len(classes)))], doc))
    return out


__all__ = ["ENGAGEMENT_CLASS", "Loadout", "Value", "kit", "sample", "stock_classes"]
