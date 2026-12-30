"""The loadout that a match gives each squad slot of the Security puppets.

The request names items by their theater names: gear (a definition of ``player_gear``), weapons, and
explosives with the number the puppet carries (both definitions of ``weapons``; an explosive has
``weapon_slot`` ``explosive``). Gear can give one more explosive in a place of its own
(``extra_ammo``/``explosive``), so the number bought can be smaller than the number carried;
:func:`buy_places` chooses the places.
The worker writes them into :data:`LOADOUT_FILE`, and the ``mapgen_puppet`` plugin buys them for the
puppet in that slot with the commands of a player, so the game checks class, slot and supply. A slot
that the request does not name keeps the default of its class. A named slot gets exactly the listed items.

The plugin reads what each puppet carries after every spawn and logs it::

    mapgen_puppet loadout uid=U slot=S items=NAME:GOT/WANTED,... carried=CLASSNAME:COUNT,...
    mapgen_puppet loadout_refused uid=U slot=S item=NAME wanted=N got=M
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Mapping
from typing import Final

import pydantic

from mapgen.build import theater as th
from mapgen.build.models import LoadoutRefusal, SlotLoadout

SLOTS: Final = 8
NAME: Final = re.compile(r"[a-z0-9_]{1,63}")
# A player has 7 gear places.
MAX_GEAR: Final = 7
MAX_NAMES: Final = 8
MAX_COUNT: Final = 8
# The explosive places a buy can name; the game refuses a place that the gear does not give.
PLACES: Final = 8
# The place of a buy that leaves the choice to the game.
ANY_PLACE: Final = -1

# Relative to the server's game folder.
LOADOUT_FILE: Final = "addons/sourcemod/data/mapgen_loadout.txt"


class SlotLoadoutOptions(pydantic.BaseModel):
    """One slot of the ``puppet_loadout`` of a request."""

    model_config = pydantic.ConfigDict(extra="forbid", strict=True)

    gear: list[str] = pydantic.Field(default_factory=list, max_length=MAX_GEAR)
    weapons: list[str] = pydantic.Field(default_factory=list, max_length=MAX_NAMES)
    explosives: dict[str, int] = pydantic.Field(default_factory=dict, max_length=MAX_NAMES)

    @pydantic.model_validator(mode="after")
    def _valid_items(self) -> SlotLoadoutOptions:
        names = [*self.gear, *self.weapons, *self.explosives]
        if not names:
            raise ValueError("a slot of puppet_loadout names at least one item; leave the slot out for its default")
        for name in names:
            if NAME.fullmatch(name) is None:
                raise ValueError(f"item {name!r} is not a theater name (1 to 63 of a-z, 0-9 and _)")
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            raise ValueError(f"item named twice in one slot: {', '.join(twice)}")
        for name, count in self.explosives.items():
            if not 1 <= count <= MAX_COUNT:
                raise ValueError(f"explosive {name!r}: the count must be 1 to {MAX_COUNT}, got {count}")
        return self


def check_slots(loadout: Mapping[str, SlotLoadoutOptions] | None) -> None:
    """Raise ``ValueError`` when a key of ``loadout`` is not a squad slot, or it names none."""
    if loadout is None:
        return
    slots = [str(slot) for slot in range(SLOTS)]
    unknown = sorted(set(loadout) - set(slots))
    if unknown or not loadout:
        raise ValueError(
            f'the keys of puppet_loadout are squad slots, "0" to "{SLOTS - 1}", at least one; got {unknown}'
        )


def loadout_input(loadout: Mapping[str, SlotLoadoutOptions] | None) -> dict[str, SlotLoadout] | None:
    """The request's loadout as the workflow carries it."""
    if loadout is None:
        return None
    return {
        slot: SlotLoadout(list(items.gear), list(items.weapons), dict(items.explosives))
        for slot, items in sorted(loadout.items())
    }


def _definitions(theater: th.Theater, section_name: str) -> dict[str, th.Node]:
    section = theater.root.child(section_name)
    definitions = [] if section is None else th.resolve_imports(section)
    return {definition.name.lower(): definition for definition in definitions}


def _extra_explosives(gear: Iterable[th.Node]) -> list[int]:
    """The explosives that ``gear`` adds in each explosive place: one number for all places, or one by place."""
    extra = [0] * PLACES
    for definition in gear:
        ammo = definition.child("extra_ammo")
        node = None if ammo is None else ammo.child("explosive")
        if node is None:
            continue
        if node.value is not None:
            extra = [one + int(node.value) for one in extra]
            continue
        for child in node.children:
            if child.value is not None and 0 <= int(child.name) < PLACES:
                extra[int(child.name)] += int(child.value)
    return extra


def buy_places(items: SlotLoadout, theater: th.Theater) -> dict[str, list[int] | None]:
    """For each explosive of ``items``, the places to buy it into so that the puppet carries its count.

    The fewest buys win, then the lowest places. ``None`` when no choice of places gives the count.
    """
    gear = _definitions(theater, "player_gear")
    extra = _extra_explosives(gear[name] for name in items.gear if name in gear)
    free = list(range(PLACES))
    chosen: dict[str, list[int] | None] = {}
    for name, count in items.explosives.items():
        options = (
            list(places)
            for buys in range(1, min(count, len(free)) + 1)
            for places in itertools.combinations(free, buys)
            if sum(1 + extra[place] for place in places) == count
        )
        places = next(options, None)
        chosen[name] = places
        free = [place for place in free if places is None or place not in places]
    return chosen


def file_text(loadout: Mapping[str, SlotLoadout], theater: th.Theater | None = None) -> str:
    """:data:`LOADOUT_FILE`: one ``slot kind name count places`` line for each item, in the order of the buys.

    ``count`` is what the puppet then carries and ``places`` the place of each buy, :data:`ANY_PLACE` for
    the game's choice. Without a ``theater`` each explosive is bought ``count`` times into any place. Gear
    comes first, because a vest or a carrier gives the places that explosives take.
    """
    lines = []
    for slot, items in sorted(loadout.items()):
        lines += [f"{slot} gear {name} 1 {ANY_PLACE}" for name in items.gear]
        lines += [f"{slot} weapon {name} 1 {ANY_PLACE}" for name in items.weapons]
        chosen = {} if theater is None else buy_places(items, theater)
        for name, count in items.explosives.items():
            places = chosen.get(name) or [ANY_PLACE] * count
            lines.append(f"{slot} weapon {name} {count} {','.join(map(str, places))}")
    return "".join(line + "\n" for line in lines)


def check_theater(loadout: Mapping[str, SlotLoadout], theater: th.Theater) -> list[str]:
    """One message for each item of ``loadout`` that ``theater`` does not define as what it is listed as, and
    for each explosive whose count no choice of places gives with the slot's gear.

    Whether the class of a slot may buy an item, and whether the supply is enough, the game decides.
    """
    weapons, gear = _definitions(theater, "weapons"), _definitions(theater, "player_gear")
    errors = []
    for slot, items in sorted(loadout.items()):
        at = f"puppet_loadout slot {slot}"
        errors += [f"{at}: {name!r} is not gear of the server's theater" for name in items.gear if name not in gear]
        for name, listed in [(n, "weapons") for n in items.weapons] + [(n, "explosives") for n in items.explosives]:
            definition = weapons.get(name)
            if definition is None:
                errors.append(f"{at}: {name!r} is not a weapon of the server's theater")
                continue
            explosive = (definition.leaf("weapon_slot") or "").lower() == "explosive"
            if explosive != (listed == "explosives"):
                right = "explosives" if explosive else "weapons"
                errors.append(f"{at}: {name!r} belongs in {right!r}, not in {listed!r}")
        errors += [
            f"{at}: the gear of the slot cannot give exactly {items.explosives[name]} of {name!r}"
            for name, places in buy_places(items, theater).items()
            if places is None
        ]
    return errors


_STAMP = r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: "
_SPAWN = re.compile(_STAMP + r"mapgen_puppet loadout uid=\d{1,10} slot=\d{1,2} items=")
_REFUSED = re.compile(
    _STAMP + r"mapgen_puppet loadout_refused uid=\d{1,10} slot=(?P<slot>\d{1,2}) item=(?P<item>[a-z0-9_]{1,63}) "
    r"wanted=(?P<wanted>\d{1,3}) got=(?P<got>\d{1,3})\s*$"
)


def read_loadout(lines: Iterable[str]) -> tuple[int, list[LoadoutRefusal]]:
    """The spawns whose kit the plugin read, and each different shortfall it logged, sorted."""
    spawns = 0
    refused = set()
    for line in lines:
        if _SPAWN.match(line):
            spawns += 1
        elif m := _REFUSED.match(line):
            refused.add((int(m["slot"]), m["item"], int(m["wanted"]), int(m["got"])))
    return spawns, [LoadoutRefusal(*one) for one in sorted(refused)]
