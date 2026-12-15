"""The class mix and the kit as choices that cannot break the game's limits.

Level 2 picks, for each squad of a team, the class template of each slot. A squad holds only the
templates its slots list, as many of each as it has slots for (`SquadLimits`, from the limits document of
`mapgen.sim.class_limits`). Level 1 picks the items of its kit. The items must cost no more than the supply
budget (`kit_cost`, `fit_kit`). An item the document holds no cost for counts 0: the theater leaves its cost
unset.

`clamp_mix` and `fit_kit` turn any request into a legal one, so a learned or scripted choice goes through
the same gate. `scripted_mix` and `scripted_kit` are the scripted levels: the theater's own roster and the
class's default buy order, which are legal by construction.

`KitState` holds a requested kit change until the agent respawns or resupplies, as the game does.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

# A kit item: (kind, name), the kind being ``weapon``, ``weapon_upgrade`` or ``gear``.
Item = tuple[str, str]
COST_SECTION: Final = {"weapon": "weapon_cost", "weapon_upgrade": "upgrade_cost", "gear": "gear_cost"}
BUDGET_KEYS: Final = {"player": "mp_supply_token_base", "bot": "sm_supply_bot_tokens"}


@dataclass(frozen=True)
class SquadLimits:
    """The class templates of each squad slot of one team, squad by squad."""

    squads: tuple[tuple[str, ...], ...]

    @classmethod
    def from_document(cls, doc: Mapping[str, object], team: str) -> SquadLimits:
        squads = doc["squads"]
        assert isinstance(squads, Mapping)
        return cls(tuple(tuple(str(slot["value"]) for slot in squad) for squad in squads[team]))


def valid_mix(limits: SquadLimits, mix: Sequence[Sequence[str]]) -> bool:
    """True when `mix` has one entry per squad and each squad holds no more of a template than it has slots."""
    if len(mix) != len(limits.squads):
        return False
    for chosen, slots in zip(mix, limits.squads, strict=True):
        allowed = Counter(slots)
        if any(count > allowed.get(name, 0) for name, count in Counter(chosen).items()):
            return False
    return True


def clamp_mix(limits: SquadLimits, wanted: Sequence[Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    """The legal mix closest to `wanted`: in each squad, in order, keep a template while a slot of it is free.

    A squad missing from `wanted` is empty. The slots left over are filled from the squad's own roster, in
    slot order, so a squad stays at full strength."""
    out = []
    for n, slots in enumerate(limits.squads):
        free = Counter(slots)
        kept: list[str] = []
        for name in wanted[n] if n < len(wanted) else ():
            if free[name] > 0 and len(kept) < len(slots):
                free[name] -= 1
                kept.append(name)
        for name in slots:
            if free[name] > 0:
                free[name] -= 1
                kept.append(name)
        out.append(tuple(kept))
    return tuple(out)


def scripted_mix(limits: SquadLimits) -> tuple[tuple[str, ...], ...]:
    """The scripted level 2: each squad as the theater lists it."""
    return limits.squads


def item_cost(doc: Mapping[str, object], item: Item) -> int:
    kind, name = item
    costs = doc["costs"]
    assert isinstance(costs, Mapping)
    entry = costs[COST_SECTION[kind]].get(name)
    return int(entry["value"]) if entry is not None else 0


def kit_cost(doc: Mapping[str, object], items: Sequence[Item]) -> int:
    return sum(item_cost(doc, item) for item in items)


def budget(doc: Mapping[str, object], who: str = "bot") -> int:
    """The supply points of a player or a bot (`BUDGET_KEYS`; a bot gets the plugin value, not the engine's)."""
    table = doc["supply_budget"]
    assert isinstance(table, Mapping)
    return int(table[BUDGET_KEYS[who]]["value"])


def fit_kit(doc: Mapping[str, object], wanted: Sequence[Item], who: str = "bot") -> tuple[Item, ...]:
    """The legal kit closest to `wanted`: its items in order while the running cost stays within the budget.

    An item that does not fit is skipped, and a cheaper one after it may still fit."""
    left = budget(doc, who)
    kept = []
    for item in wanted:
        cost = item_cost(doc, item)
        if cost <= left:
            left -= cost
            kept.append(item)
    return tuple(kept)


def scripted_kit(doc: Mapping[str, object], buy_order: Sequence[Item], who: str = "bot") -> tuple[Item, ...]:
    """The scripted level 1: the class's default buy order, kept inside the budget."""
    return fit_kit(doc, buy_order, who)


class KitState:
    """An agent's kit, with a requested change held until the next respawn or resupply."""

    def __init__(self, kit: Sequence[Item]) -> None:
        self.kit: tuple[Item, ...] = tuple(kit)
        self.pending: tuple[Item, ...] | None = None

    def request(self, kit: Sequence[Item]) -> None:
        self.pending = tuple(kit)

    def respawn(self) -> None:
        self._apply()

    def resupply(self) -> None:
        self._apply()

    def _apply(self) -> None:
        if self.pending is not None:
            self.kit, self.pending = self.pending, None


__all__ = [
    "KitState",
    "SquadLimits",
    "budget",
    "clamp_mix",
    "fit_kit",
    "item_cost",
    "kit_cost",
    "scripted_kit",
    "scripted_mix",
    "valid_mix",
]
