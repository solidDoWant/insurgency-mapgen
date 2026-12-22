"""Seeded draws of legal kits for our own bots, and the fixed kits of the server's bots.

A kit is legal for a class when each item is one that the class may buy (`mapgen.sim.live_classes.may_buy`), the
weapons fit the slots of the worn gear (`mapgen.sim.weapon_slots`), each upgrade fits its gun
(`mapgen.sim.weapon_stats.configure`) and the whole kit costs no more than the round's supply points. `problems` says
why a kit is not legal.

Both sides of a match draw from one pool: every kit that is legal for a class of either team. `team_access` decides
what a class may buy, and does not limit the side that plays it. The draw of one kit has these steps:

1. The class: first the class list of one team (`DrawSettings.roster_share`), then evenly one of its free squad slots.
   The two lists have 12 and 48 slots, so an even draw over all slots together would give the first list 20 %.
2. The kind of draw: with `DrawSettings.measured_share` the measured shares of human players (`SHARES_FILE`), else an
   even choice of what is legal, one place at a time.
3. The items, each one only when the points left pay for it: the accessory and the armour, the guns, the vest, the
   launcher and the grenades, then the upgrades. With few points a kit has no primary, and later nothing at all.

The measured shares are those of Security classes. A class without a row takes the row of all classes. A share that
the measurement withheld goes evenly to the choices without a row. The upgrades of a second gun are not
measured and take the shares of the primary's.

A place for explosives holds one purchase, so a kit has as many grenades of a kind as it fills places with it, up to
the ``carry`` of its ammunition. That fits the measured counts (2 or 3 of ``m18``, never more than one ``m18_us``).

``class_tools`` of a kit are the melee weapon, the health kit and the defibrillator of its class. The simulator plays
none of them except the melee weapon, so no draw chooses them.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.sim import live_classes, weapon_slots, weapon_stats

SHARES_FILE: Final = Path(__file__).with_name("kit_shares.json")
TEAMS: Final = live_classes.TEAMS
# The server's own modes go from 2 supply points (the start of survival) to 200 (its maximum).
BUDGET_RANGE: Final = (2, 200)
# The fixed budgets of an exam: the lowest, what the server gives one of its bots, and what checkpoint gives a player.
EXAM_BUDGETS: Final = (2, 35, 120)
NONE: Final = "none"
_ALL: Final = "all"
# What the theater calls the class of each weapon, as the measured types. The sniper rifles and the marksman rifles are
# one type, and the theater has no class for the second kind.
MARKSMAN: Final = frozenset(
    f"weapon_{n}" for n in ("m107", "m14", "sr25", "svd", "dragunovsvu", "sks", "mini14", "sandstorm_m110")
)
_TYPES: Final = {
    "rifle_automatic_fire": "rifle",
    "rifle_controlled_fire": "rifle",
    "sniper_rifle": "marksman",
    "lmg": "lmg",
    "smg": "smg",
    "shotgun": "shotgun",
    "pistol": "pistol",
}
LAUNCHERS: Final = ("weapon_rpg7", "weapon_at4", "weapon_law", "weapon_m79", "weapon_m79_smoke", "weapon_m79_napalm")
# What no bot can use yet, because levels 1 and 2 have no rule for it: the bundled charge, the M79 and the launchers
# under a gun. The draw leaves them out, so no bot pays supply points for a thing that it cannot use. A name goes when
# its rule is built. The measured kits of the server's bots keep them: they pay nothing.
NOT_PLAYED: Final = frozenset(
    (
        *(f"weapon_{n}" for n in ("geballteladung", "m79", "m79_smoke", "m79_napalm")),
        *(f"underbarrel_{gun}_{shell}" for gun in ("gp25", "m203", "ugl") for shell in ("he", "smoke")),
        "underbarrel_m203_incid",
        "underbarrel_rifle_grenade",
    )
)
_TOOLS: Final = ("weapon_healthkit", "weapon_defib")
_ACCESSORY: Final = "accessory"
_ARMOUR: Final = "armor"


class KitDrawError(ValueError):
    """A kit or a setting that the draw cannot use."""


@dataclass(frozen=True)
class DrawnGun:
    """A gun of a kit: the weapon and its theater upgrades, in the order in which they were bought."""

    weapon: str
    upgrades: tuple[str, ...] = ()


@dataclass(frozen=True)
class DrawnKit:
    """What one bot takes into a life. `guns` follows the slots: every primary, then every secondary."""

    template: str
    team: str  # whose class list has the class, not the side that plays the kit
    guns: tuple[DrawnGun, ...] = ()
    explosives: tuple[tuple[str, int], ...] = ()  # name and count, sorted by name
    gear: tuple[str, ...] = ()
    class_tools: tuple[str, ...] = ()
    cost: int = 0
    measured: bool = False

    def weapons(self) -> list[str]:
        """Every weapon with a place in a slot; an explosive as often as it fills a place."""
        return [
            *(g.weapon for g in self.guns),
            *(name for name, count in self.explosives for _ in range(count)),
            *self.class_tools,
        ]


@dataclass(frozen=True)
class DrawSettings:
    """The named settings of the draw. `budgets` is the range of a round's supply points for each side, in the order of
    `TEAMS`; both sides take the same point of their range, so equal ranges give equal budgets."""

    budgets: tuple[tuple[int, int], tuple[int, int]] = (BUDGET_RANGE, BUDGET_RANGE)
    measured_share: float = 0.5
    # The part of the kits that takes a class of the first team's list.
    roster_share: float = 0.5

    def __post_init__(self) -> None:
        for low, high in self.budgets:
            if not 0 <= low <= high:
                raise KitDrawError(f"a budget range of {low} to {high}")
        for name in ("measured_share", "roster_share"):
            if not 0 <= getattr(self, name) <= 1:
                raise KitDrawError(f"{name} must be from 0 to 1")


def load_shares(path: Path = SHARES_FILE) -> dict[str, Any]:
    """The measured shares, in per cent of the spawns."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema_version") != 1:
        raise KitDrawError(f"{path} is not a kit shares document of schema 1")
    return doc


@dataclass(frozen=True)
class Pool:
    """The documents that the rules read. `Pool.live()` is the theater of the live server."""

    classes: Mapping[str, Any]
    slots: Mapping[str, Any]
    stats: Mapping[str, Any]
    carry: Mapping[str, int]
    shares: Mapping[str, Any]

    @staticmethod
    def live() -> Pool:
        classes = live_classes.load()
        return Pool(
            classes=classes,
            slots=weapon_slots.load(),
            stats=weapon_stats.load(),
            carry={k: int(v["value"]) for k, v in classes["carry"].items()},
            shares=load_shares(),
        )

    def __post_init__(self) -> None:
        for name in ("weapon", "gear"):
            section = "weapons" if name == "weapon" else name
            missing = set(self.slots[section]) - set(self.classes["items"][name])
            if missing:
                raise KitDrawError(f"the class document has no {name} {min(missing)!r}: the theaters differ")

    @cached_property
    def _legal(self) -> dict[tuple[str, str], _Legal]:
        return {}

    def legal(self, team: str, template: str) -> _Legal:
        """What a drawn kit of the class may hold, by place: what the class may buy, without `NOT_PLAYED`."""
        key = (team, template)
        if key not in self._legal:
            self._legal[key] = _legal_items(self, team, template)
        return self._legal[key]

    def cost(self, kind: str, name: str) -> int:
        return live_classes.cost(self.classes, kind, name)

    def type_of(self, weapon: str) -> str:
        """The measured type of a gun."""
        if weapon in MARKSMAN:
            return "marksman"
        return _TYPES[str(self.stats["weapons"][weapon]["class"])]


@dataclass(frozen=True)
class _Legal:
    guns: Mapping[str, tuple[str, ...]]  # by weapon slot
    launchers: tuple[str, ...]
    grenades: tuple[str, ...]
    gear: Mapping[str, tuple[str, ...]]  # by gear slot
    upgrades: Mapping[str, Mapping[str, tuple[str, ...]]]  # by gun, then by upgrade slot
    tools: tuple[str, ...]


def _legal_items(pool: Pool, team: str, template: str) -> _Legal:
    doc = pool.classes

    def may(kind: str, name: str) -> bool:
        return name not in NOT_PLAYED and live_classes.may_buy(doc, team, template, kind, name)

    guns: dict[str, list[str]] = {"primary": [], "secondary": []}
    explosives = []
    for name, row in sorted(pool.slots["weapons"].items()):
        if not may("weapon", name):
            continue
        if row["gun"] and row["slot"] in guns and name in pool.stats["weapons"]:
            guns[row["slot"]].append(name)
        elif row["slot"] == "explosive" and name not in _TOOLS:
            explosives.append(name)
    gear: dict[str, list[str]] = {}
    for name, row in sorted(pool.slots["gear"].items()):
        if may("gear", name):
            gear.setdefault(str(row["gear_slot"]), []).append(name)
    fits: dict[str, dict[str, list[str]]] = {n: {} for names in guns.values() for n in names}
    for name, row in sorted(pool.stats["upgrades"].items()):
        if row["upgrade_slot"] is not None and may("weapon_upgrade", name):
            for gun in row["allowed_weapons"]:
                if gun in fits:
                    fits[gun].setdefault(str(row["upgrade_slot"]), []).append(name)
    bought = [str(e["value"]).partition(":")[2] for e in doc["classes"][template]["buy_order"]]
    tools = [n for n in bought if n in pool.slots["weapons"] and _is_tool(pool, n) and may("weapon", n)]
    return _Legal(
        guns={k: tuple(v) for k, v in guns.items()},
        launchers=tuple(n for n in explosives if n in LAUNCHERS),
        grenades=tuple(n for n in explosives if n not in LAUNCHERS),
        gear={k: tuple(v) for k, v in gear.items()},
        upgrades={g: {k: tuple(v) for k, v in sorted(by.items())} for g, by in fits.items()},
        tools=_one_per_place(pool, tools),
    )


def _is_tool(pool: Pool, name: str) -> bool:
    return name in _TOOLS or pool.slots["weapons"][name]["slot"] == "melee"


def _one_per_place(pool: Pool, tools: Sequence[str]) -> tuple[str, ...]:
    """The tools in their order, without one that finds its slot full."""
    kept: list[str] = []
    for name in tools:
        if not weapon_slots.kit_problems(pool.slots, [*kept, name]):
            kept.append(name)
    return tuple(kept)


# --- the rules ----------------------------------------------------------------------------------------------


def _ways_to_hold(pool: Pool, legal: _Legal, names: Collection[str]) -> list[tuple[int, tuple[str, ...], str]]:
    """The ways a class holds one explosive of `names`: the points, the gear it needs for that, and the explosive. It
    needs a gear item only when its tools fill the place."""
    tools = [t for t in legal.tools if pool.slots["weapons"][t]["slot"] == "explosive"]
    worn = [(), *((g,) for items in legal.gear.values() for g in items)]
    ways = []
    for name in (*legal.launchers, *legal.grenades):
        if name not in names:
            continue
        fits = [g for g in worn if not weapon_slots.kit_problems(pool.slots, [*tools, name], g)]
        for gear in fits[:1] if () in fits else fits:
            ways.append((pool.cost("weapon", name) + sum(pool.cost("gear", g) for g in gear), gear, name))
    return ways


def holding_cost(pool: Pool, team: str, template: str, names: Collection[str]) -> int | None:
    """The fewest points for which a class holds an explosive of `names`; None when it never does."""
    return min((cost for cost, _, _ in _ways_to_hold(pool, pool.legal(team, template), names)), default=None)


def kit_cost(pool: Pool, kit: DrawnKit) -> int:
    """The supply points of a whole kit: each weapon, each upgrade of each gun and each gear item."""
    return (
        sum(pool.cost("weapon", w) for w in kit.weapons())
        + sum(pool.cost("weapon_upgrade", u) for g in kit.guns for u in g.upgrades)
        + sum(pool.cost("gear", g) for g in kit.gear)
    )


def problems(pool: Pool, kit: DrawnKit, budget: int) -> list[str]:
    """Why the class of `kit` cannot take it into a round with `budget` supply points; empty for a legal kit."""
    found = []
    if kit.template not in live_classes.slots(pool.classes, kit.team):
        found.append(f"{kit.team} has no squad slot for {kit.template}")
    items = [
        *(("weapon", w) for w in dict.fromkeys(kit.weapons())),
        *(("weapon_upgrade", u) for g in kit.guns for u in g.upgrades),
        *(("gear", g) for g in kit.gear),
    ]
    for kind, name in items:
        if not live_classes.may_buy(pool.classes, kit.team, kit.template, kind, name):
            found.append(f"{kit.template} may not buy {name}")
    found += weapon_slots.kit_problems(pool.slots, kit.weapons(), kit.gear)
    for gun, count in Counter(g.weapon for g in kit.guns).items():
        if count > 1:
            found.append(f"{count} guns of the kind {gun}")
    for gun in kit.guns:
        try:
            weapon_stats.configure(pool.stats, gun.weapon, gun.upgrades)
        except weapon_stats.WeaponStatsError as error:
            found.append(str(error))
    for name, count in kit.explosives:
        if count > most_of(pool, name):
            found.append(f"{count} of {name}, which has a limit of {most_of(pool, name)}")
    cost = kit_cost(pool, kit)
    if cost > budget:
        found.append(f"the kit costs {cost} supply points of {budget}")
    return found


def most_expensive(pool: Pool) -> int:
    """No legal kit costs more than this: the dearest item in every place of the best gear."""
    items = pool.classes["items"]

    def dearest(kind: str, names: Sequence[str]) -> int:
        return max((pool.cost(kind, n) for n in names), default=0)

    upgrades: dict[str, list[str]] = {}
    for name, row in pool.stats["upgrades"].items():
        upgrades.setdefault(str(row["upgrade_slot"]), []).append(name)
    gun = dearest("weapon", [n for n, r in pool.slots["weapons"].items() if r["gun"]]) + sum(
        dearest("weapon_upgrade", names) for names in upgrades.values()
    )
    explosives = [n for n, r in pool.slots["weapons"].items() if r["slot"] == "explosive"]
    places = max(weapon_slots.capacities(pool.slots, [g])["explosive"] for g in pool.slots["gear"])
    worn: dict[str, list[str]] = {}
    for name, row in pool.slots["gear"].items():
        if name in items["gear"]:
            worn.setdefault(str(row["gear_slot"]), []).append(name)
    gear = sum(dearest("gear", names) for names in worn.values())
    return weapon_slots.MAX_GUNS * gun + places * dearest("weapon", explosives) + gear


def most_of(pool: Pool, explosive: str) -> int:
    """The most of one explosive that a player carries: the ``carry`` of its ammunition, and one launcher."""
    return 1 if explosive in LAUNCHERS else max(pool.carry.get(explosive, 0), 1)


# --- the draw -----------------------------------------------------------------------------------------------


def _weights(options: Sequence[str], shares: Mapping[str, float] | None, *, rest: bool = True) -> np.ndarray:
    """The weight of each option: even without `shares`, else its share. With `rest`, the options without a share divide
    what the shares leave of 100. Even when every weight would be 0."""
    even = np.ones(len(options))
    if shares is None:
        return even
    missing = [o for o in options if o not in shares]
    left = max(0.0, 100.0 - sum(shares.values())) / len(missing) if missing and rest else 0.0
    out = np.asarray([shares.get(o, left) for o in options], float)
    return out if out.sum() > 0 else even


class _Cart:
    """One kit while it is drawn: the points left and what was bought."""

    def __init__(
        self, pool: Pool, who: tuple[str, str], budget: int, rng: np.random.Generator, *, measured: bool
    ) -> None:
        team, template = who
        self.pool, self.rng, self.measured, self.template = pool, rng, measured, template
        self.legal = pool.legal(team, template)
        self.left = budget
        self.gear: list[str] = []
        self.guns: list[DrawnGun] = []
        self.explosives: list[str] = []

    def shares(self, table: str) -> Mapping[str, float]:
        rows = self.pool.shares[table]
        row: Mapping[str, float] = rows.get(self.template, rows[_ALL])
        return row

    def pick(self, options: Sequence[str], weights: np.ndarray) -> str:
        return str(options[int(self.rng.choice(len(options), p=weights / weights.sum()))])

    def affordable(self, kind: str, names: Sequence[str]) -> list[str]:
        return [n for n in names if self.pool.cost(kind, n) <= self.left]

    def capacity(self, slot: str) -> int:
        return weapon_slots.capacities(self.pool.slots, self.gear)[slot]

    def fits(self, weapon: str, position: int) -> bool:
        row = self.pool.slots["weapons"][weapon]
        low, high = int(row["min_position"]), int(row["max_position"])
        return (low < 0 or position >= low) and (high < 0 or position <= high)

    def wear(self, slot: str) -> None:
        """One gear item, or none. The measured half wears what almost every player does: the vest and the sling of the
        class's buy order, and the heavy armour of the class."""
        options = self.affordable("gear", self.legal.gear.get(slot, ()))
        if not options or set(self.gear) & set(self.legal.gear[slot]):
            return
        if self.measured:
            if slot == _ARMOUR:
                kinds = self.pool.shares["armour"]
                named = {n: kinds["heavy" if "heavy" in n else "light"] for n in options}
                choice = self.pick(options, _weights(options, named))
            else:
                order = self.pool.classes["classes"][self.template]["buy_order"]
                bought = [n for n in options if any(e["value"] == f"gear:{n}" for e in order)]
                choice = bought[0] if bought else NONE
        else:
            choice = self.pick([NONE, *options], np.ones(len(options) + 1))
        if choice != NONE:
            self.gear.append(choice)
            self.left -= self.pool.cost("gear", choice)

    def arm(self, slot: str) -> None:
        """The guns of one slot, place by place."""
        for position in range(self.capacity(slot)):
            held = {g.weapon for g in self.guns}
            names = [n for n in self.legal.guns[slot] if n not in held and self.fits(n, position)]
            options = self.affordable("weapon", names)
            choice = self._gun(slot, position, options) if options else NONE
            if choice != NONE:
                self.guns.append(DrawnGun(choice))
                self.left -= self.pool.cost("weapon", choice)

    def _gun(self, slot: str, position: int, options: Sequence[str]) -> str:
        if not self.measured:
            return self.pick([NONE, *options], np.ones(len(options) + 1))
        types: dict[str, list[str]] = {}
        for name in options:
            types.setdefault(self.pool.type_of(name), []).append(name)
        shares = self.pool.shares
        if slot == "primary":
            if position > 0:
                return NONE
            # With no points for a measured type, its share goes to the types that are left.
            kinds = [NONE, *sorted(types)]
            kind = self.pick(kinds, _weights(kinds, self.shares("primary_type")))
            named = dict(shares["primary_weapon"])
            withheld = shares["primary_weapon_withheld"]
            each = withheld["share"] / len(withheld["weapons"])
            named |= dict.fromkeys(withheld["weapons"], each)
        else:
            # The share of spawns that hold a gun here at all, then of those that hold a second one.
            chance = 100 - shares["no_secondary"] if position == 0 else shares["second_secondary"]
            if self.rng.random() * 100 >= chance:
                return NONE
            # These shares count every type that a player held, so they add up to more than 100. A withheld type takes
            # its share of all classes.
            kinds = sorted(types)
            kind = self.pick(kinds, _weights(kinds, shares["secondary_type"][_ALL] | self.shares("secondary_type")))
            each = shares["secondary_weapon_withheld"]["share"] / shares["secondary_weapon_withheld"]["cells"]
            named = dict.fromkeys(options, each) | shares["secondary_weapon"]
        if kind == NONE:
            return NONE
        return self.pick(types[kind], _weights(types[kind], named, rest=False))

    def _place(self, name: str) -> bool:
        """Buys one explosive when it finds a place, its limit allows one more and the points pay for it."""
        if self.explosives.count(name) >= most_of(self.pool, name) or self.pool.cost("weapon", name) > self.left:
            return False
        tools = [t for t in self.legal.tools if self.pool.slots["weapons"][t]["slot"] == "explosive"]
        if weapon_slots.kit_problems(self.pool.slots, [*tools, *self.explosives, name], self.gear):
            return False
        self.explosives.append(name)
        self.left -= self.pool.cost("weapon", name)
        return True

    def explosive_of(self, names: Collection[str]) -> None:
        """One launcher or grenade of `names`, bought before anything else, with the gear that gives it a place."""
        ways = [w for w in _ways_to_hold(self.pool, self.legal, names) if w[0] <= self.left]
        if not ways:
            raise KitDrawError(f"{self.template} can hold none of {sorted(names)} for {self.left} points")
        cost, gear, name = ways[int(self.rng.integers(len(ways)))]
        self.gear += gear
        self.explosives.append(name)
        self.left -= cost

    def throwables(self) -> None:
        """The launcher and the grenades."""
        grenades, launchers = self.legal.grenades, self.legal.launchers
        if not self.measured:
            for _ in range(self.capacity("explosive")):
                options = [NONE, *launchers, *grenades]
                choice = self.pick(options, np.ones(len(options)))
                if choice != NONE:
                    self._place(choice)
            return
        named = self.pool.shares["launcher"]
        options = [NONE, *(n for n in launchers if n in named)]
        launcher = self.pick(options, _weights(options, {NONE: 100 - sum(named.values())} | named))
        if launcher != NONE:
            self._place(launcher)
        kinds = self.pool.shares["explosive_kinds"]
        wanted = int(self.pick(sorted(kinds), np.asarray([kinds[k] for k in sorted(kinds)])))
        shares = self.shares("explosive")
        options = [n for n in grenades if n in shares]
        counts = self.pool.shares["explosive_count"]
        bought = []
        # One of each kind first, then the usual count of each: the places are few.
        for _ in range(min(wanted, len(options))):
            choice = self.pick(options, np.asarray([shares[o] for o in options]))
            options.remove(choice)
            if self._place(choice):
                bought.append(choice)
        for choice in bought:
            for _ in range(int(self.rng.choice(counts.get(choice, [1]))) - 1):
                self._place(choice)

    def upgrade(self) -> None:
        """The upgrades of every gun, one upgrade slot at a time in a drawn order."""
        for i, gun in enumerate(self.guns):
            slots = self.legal.upgrades[gun.weapon]
            for slot in self.rng.permutation(sorted(slots)):
                options = [NONE, *self.affordable("weapon_upgrade", slots[slot])]
                shares = self.pool.shares["upgrades"].get(slot) if self.measured else None
                choice = self.pick(options, _weights(options, shares))
                if choice == NONE:
                    continue
                wanted = (*self.guns[i].upgrades, choice)
                try:
                    weapon_stats.configure(self.pool.stats, gun.weapon, wanted)
                except weapon_stats.WeaponStatsError:
                    continue  # another upgrade of this gun locks the slot or excludes it
                self.guns[i] = DrawnGun(gun.weapon, wanted)
                self.left -= self.pool.cost("weapon_upgrade", choice)


def draw_kit(
    pool: Pool,
    team: str,
    template: str,
    budget: int,
    rng: np.random.Generator,
    *,
    measured: bool,
    needs: Collection[str] = (),
) -> DrawnKit:
    """One legal kit of a class for `budget` supply points. With `needs` it holds at least one explosive of those."""
    cart = _Cart(pool, (team, template), budget, rng, measured=measured)
    if needs:
        cart.explosive_of(needs)
    cart.wear(_ACCESSORY)
    cart.wear(_ARMOUR)
    cart.arm("primary")
    cart.arm("secondary")
    cart.wear(weapon_slots.VEST_SLOT)
    cart.throwables()
    cart.upgrade()
    return DrawnKit(
        template=template,
        team=team,
        guns=tuple(cart.guns),
        explosives=tuple(sorted(Counter(cart.explosives).items())),
        gear=tuple(sorted(cart.gear)),
        class_tools=cart.legal.tools,
        cost=budget - cart.left,
        measured=measured,
    )


def draw_classes(
    pool: Pool, count: int, rng: np.random.Generator, settings: DrawSettings | None = None
) -> list[tuple[str, str]]:
    """The class list (a team of `TEAMS`) and the class of each of `count` players of one side. A squad slot goes to one
    player, and a full list gives no more."""
    settings = settings or DrawSettings()
    free = {team: live_classes.slots(pool.classes, team) for team in TEAMS}
    if count > sum(map(len, free.values())):
        raise KitDrawError(f"{count} players for {sum(map(len, free.values()))} squad slots")
    out = []
    for _ in range(count):
        first = rng.random() < settings.roster_share
        roster = TEAMS[0] if first else TEAMS[1]
        if not free[roster]:
            roster = TEAMS[1] if first else TEAMS[0]
        out.append((roster, free[roster].pop(int(rng.integers(len(free[roster]))))))
    return out


def draw_team(
    pool: Pool, budget: int, count: int, rng: np.random.Generator, settings: DrawSettings | None = None
) -> list[DrawnKit]:
    """The kits of `count` players of one side."""
    settings = settings or DrawSettings()
    return [
        draw_kit(pool, team, template, budget, rng, measured=bool(rng.random() < settings.measured_share))
        for team, template in draw_classes(pool, count, rng, settings)
    ]


def draw_budgets(rng: np.random.Generator, settings: DrawSettings | None = None) -> tuple[int, int]:
    """The supply points of one round for each side, in the order of `TEAMS`."""
    settings = settings or DrawSettings()
    at = rng.random()
    first, second = (low + int(at * (high - low + 1)) for low, high in settings.budgets)
    return first, second


def draw_round(
    pool: Pool,
    seed: int,
    round_index: int,
    counts: tuple[int, int],
    settings: DrawSettings | None = None,
    *,
    budget: int | None = None,
) -> tuple[tuple[int, int], tuple[list[DrawnKit], list[DrawnKit]]]:
    """The budgets and the kits of both sides in one round. The same seed and round give the same kits, whatever else is
    drawn. `budget` fixes the points of both sides, as an exam does."""
    settings = settings or DrawSettings()
    round_rng, *sides = (np.random.default_rng(s) for s in np.random.SeedSequence([seed, round_index]).spawn(3))
    budgets = draw_budgets(round_rng, settings) if budget is None else (budget, budget)
    first, second = (draw_team(pool, b, n, rng, settings) for b, n, rng in zip(budgets, counts, sides, strict=True))
    return budgets, (first, second)


# --- the server's bots --------------------------------------------------------------------------------------


def stock_kit(pool: Pool, template: str) -> DrawnKit:
    """The kit of a bot of the server, as measured in its rounds. It passes no class rule and no budget: the server
    gives it to the bot. The vest and the melee weapon, which the rounds do not record, come from the class's
    buy order."""
    row = pool.shares["stock_bots"].get(template)
    if row is None:
        raise KitDrawError(f"no measured kit for the class {template!r}")
    order = [str(e["value"]).partition(":")[2] for e in pool.classes["classes"][template]["buy_order"]]
    vests = [n for n in order if pool.slots["gear"].get(n, {}).get("gear_slot") == weapon_slots.VEST_SLOT]
    tools = [n for n in order if n in pool.slots["weapons"] and _is_tool(pool, n)]
    kit = DrawnKit(
        template=template,
        team=TEAMS[1],
        guns=tuple(DrawnGun(weapon, tuple(upgrades)) for weapon, upgrades in row["guns"]),
        explosives=tuple(sorted(row["explosives"].items())),
        gear=tuple(sorted([*([row["armour"]] if row["armour"] else []), *vests])),
        class_tools=tuple(tools),
        measured=True,
    )
    return replace(kit, cost=kit_cost(pool, kit))


def stock_classes(pool: Pool) -> list[str]:
    """The classes of the server's bots, sorted."""
    return sorted(pool.shares["stock_bots"])


__all__ = [
    "BUDGET_RANGE",
    "EXAM_BUDGETS",
    "NOT_PLAYED",
    "DrawSettings",
    "DrawnGun",
    "DrawnKit",
    "KitDrawError",
    "Pool",
    "draw_budgets",
    "draw_classes",
    "draw_kit",
    "draw_round",
    "draw_team",
    "holding_cost",
    "kit_cost",
    "load_shares",
    "most_expensive",
    "most_of",
    "problems",
    "stock_classes",
    "stock_kit",
]
