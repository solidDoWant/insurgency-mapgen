"""The loadout that a match gives each squad slot of the Security puppets.

The request names items by their theater names: gear (a definition of ``player_gear``), weapons, and
explosives with the number the puppet carries (both definitions of ``weapons``; an explosive has
``weapon_slot`` ``explosive``). Each buy of an explosive takes an explosive place: the first buy of a kind the
place after the kinds the puppet holds, a further buy of that kind the place after all buys made. This is
measured on the game's spawn readings, not read in its code. Gear can give one
more explosive in one place (``extra_ammo``/``explosive``), so the number bought can be smaller than the
number carried, and the order of the buys counts; :func:`buy_order` chooses both.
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
# The explosive places the plan looks at; the game refuses a buy without a free place.
PLACES: Final = 8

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


def buy_order(items: SlotLoadout, theater: th.Theater) -> list[tuple[str, int]] | None:
    """The explosives of ``items`` in the order to buy them, each with its number of buys, so that the puppet
    carries exactly the count of each. ``None`` when no order gives the counts.

    The order of the buys decides which kind takes the place with one more explosive (see the module
    docstring). So a kind bought after two buys of another kind can still take the second place.
    """
    gear = _definitions(theater, "player_gear")
    extra = _extra_explosives(gear[name] for name in items.gear if name in gear)
    for order in itertools.permutations(sorted(items.explosives)):
        buys = 0
        plan = []
        for kinds, name in enumerate(order):
            count, held, first = items.explosives[name], 0, buys
            while held < count and buys < PLACES:
                held += 1 + extra[kinds if buys == first else buys]
                buys += 1
            if held != count:
                break
            plan.append((name, buys - first))
        else:
            return plan
    return None


def file_text(loadout: Mapping[str, SlotLoadout], theater: th.Theater | None = None) -> str:
    """:data:`LOADOUT_FILE`: one ``slot kind name count buys`` line for each item, in the order of the buys.

    ``count`` is what the puppet then carries and ``buys`` how often the plugin buys the item. Without a
    ``theater`` each explosive is bought ``count`` times. Gear comes first, because a vest or a carrier
    gives the places that explosives take.
    """
    lines = []
    for slot, items in sorted(loadout.items()):
        lines += [f"{slot} gear {name} 1 1" for name in items.gear]
        lines += [f"{slot} weapon {name} 1 1" for name in items.weapons]
        order = None if theater is None else buy_order(items, theater)
        if order is None:
            order = sorted(items.explosives.items())
        lines += [f"{slot} weapon {name} {items.explosives[name]} {buys}" for name, buys in order]
    return "".join(line + "\n" for line in lines)


def check_theater(loadout: Mapping[str, SlotLoadout], theater: th.Theater) -> list[str]:
    """One message for each item of ``loadout`` that ``theater`` does not define as what it is listed as, and
    for each slot whose gear cannot give the counts of its explosives.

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
        if buy_order(items, theater) is None:
            wanted = ", ".join(f"{count} of {name!r}" for name, count in sorted(items.explosives.items()))
            errors.append(f"{at}: the gear of the slot cannot give exactly {wanted}")
    return errors


_STAMP = r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: "
_SPAWN = re.compile(_STAMP + r"mapgen_puppet loadout uid=\d{1,10} slot=\d{1,2} items=")
_CARRIED = re.compile(
    _STAMP + r"mapgen_puppet loadout uid=\d{1,10} slot=(?P<slot>\d{1,2}) items=(?P<items>[a-z0-9_:/,]+) "
)
_ITEM = re.compile(r"(?P<item>[a-z0-9_]{1,63}):(?P<got>\d{1,3})/(?P<wanted>\d{1,3})")
_REFUSED = re.compile(
    _STAMP + r"mapgen_puppet loadout_refused uid=\d{1,10} slot=(?P<slot>\d{1,2}) item=(?P<item>[a-z0-9_]{1,63}) "
    r"wanted=(?P<wanted>\d{1,3}) got=(?P<got>\d{1,3})\s*$"
)


def read_loadout(lines: Iterable[str]) -> tuple[int, list[LoadoutRefusal], list[str]]:
    """The spawns whose kit the plugin read, each different shortfall it logged, and one message for each
    different item that a spawn reading shows in a greater number than asked; both lists sorted.

    The plugin reads a kit only after its last buy, and logs no line of its own for such an item.
    """
    spawns = 0
    refused = set()
    over = set()
    for line in lines:
        if _SPAWN.match(line):
            spawns += 1
            if kit := _CARRIED.match(line):
                over |= {
                    (int(kit["slot"]), one["item"], int(one["wanted"]), int(one["got"]))
                    for one in _ITEM.finditer(kit["items"])
                    if int(one["got"]) > int(one["wanted"])
                }
        elif m := _REFUSED.match(line):
            refused.add((int(m["slot"]), m["item"], int(m["wanted"]), int(m["got"])))
    messages = [
        f"puppet_loadout slot {slot}: carried {got} of {item!r}, asked {wanted}"
        for slot, item, wanted, got in sorted(over)
    ]
    return spawns, [LoadoutRefusal(*one) for one in sorted(refused)], messages
