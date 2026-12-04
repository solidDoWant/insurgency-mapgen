"""Friendly kills and friendly hits of one round, by cause, read from the game log.

A friendly kill is a ``killed`` line whose killer and victim are on the same team (not a suicide). A
friendly hit is a puppet's ``mapgen_puppet bullet_hit`` line whose victim is on the shooter's team; the
shooter's team comes from the round's ``mapgen_telemetry`` lines, so a hit by a shooter with no such line
is left out. The cause comes from the weapon name:

- ``explosive``: a cache blast, a grenade or a rocket;
- ``weapon``: a gun. The log does not say whether a teammate stood in the shooter's line of fire at the
  shot, so its line-of-fire state is always ``unknown``;
- ``other``: any other name, listed by name so that a new cause shows up.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from mapgen.build.models import FriendlyCause, FriendlyCount, FriendlyFire
from mapgen.build.telemetry import parse_round

_STAMP = r"^L \d\d/\d\d/\d{4} - \d\d:\d\d:\d\d: "
_KILLED = re.compile(
    _STAMP + r'"[^"<]*<(?P<killer>-?\d{1,10})><[^>]*><(?P<killer_team>[^>]*)>" killed '
    r'"[^"<]*<(?P<victim>-?\d{1,10})><[^>]*><(?P<victim_team>[^>]*)>" with "(?P<weapon>[^"]*)"'
)
_HIT = re.compile(
    _STAMP + r"mapgen_puppet bullet_hit uid=(?P<uid>\d{1,10}) weapon=(?P<weapon>\S{1,64}) "
    r"victim=(?P<victim>\d{1,10}) victim_team=(?P<team>\d{1,3}) "
)
# Names in a ``killed`` line carry the entity index in angle brackets, for example ``obj_weapon_cache<-1>``.
_INDEX = re.compile(r"<-?\d+>$")
_EXPLOSIVE = ("obj_weapon_cache", "grenade", "rpg", "rocket", "at4", "c4", "molotov", "explosive")
# The firearms of the game, without the ``weapon_`` prefix.
GUNS = frozenset(
    {
        "ak74",
        "akm",
        "aks74u",
        "bizon",
        "c96",
        "colt",
        "fal",
        "fnfal",
        "g36c",
        "galil",
        "garand",
        "glock",
        "k98",
        "l85a2",
        "m14",
        "m16a4",
        "m1911",
        "m1a1",
        "m249",
        "m4a1",
        "m40a1",
        "m45",
        "m590",
        "m9",
        "makarov",
        "mini14",
        "mk18",
        "mk46",
        "mosin",
        "mp40",
        "mp5",
        "mp5k",
        "rpk",
        "sks",
        "svd",
        "toz",
        "ump45",
        "uzi",
        "vz61",
        "m500",
        "revolver",
        "sterling",
        "enfield",
        "webley",
        "model10",
        "p2a1",
        "ppsh41",
        "m1928",
        "thompson",
        "m1014",
        "spas12",
        "saiga",
        "sv98",
        "aug",
        "fnp",
        "ak47",
        "mg42",
    }
)
_EMPTY_TEAMS = frozenset({"", "unassigned", "spectator", "#team_spectator", "#team_unassigned"})


def weapon_name(raw: str) -> str:
    """The weapon without the entity index and the ``weapon_`` prefix, in lower case."""
    return _INDEX.sub("", raw).strip().lower().removeprefix("weapon_")


def cause_of(raw: str) -> FriendlyCause:
    name = weapon_name(raw)
    if any(word in name for word in _EXPLOSIVE):
        return "explosive"
    return "weapon" if name in GUNS else "other"


class _Tally:
    def __init__(self) -> None:
        self.total = 0
        self.weapon = 0
        self.explosive = 0
        self.other: dict[str, int] = {}

    def add(self, raw: str) -> None:
        self.total += 1
        cause = cause_of(raw)
        if cause == "weapon":
            self.weapon += 1
        elif cause == "explosive":
            self.explosive += 1
        else:
            name = weapon_name(raw) or "unknown"
            self.other[name] = self.other.get(name, 0) + 1

    def count(self) -> FriendlyCount:
        return FriendlyCount(
            total=self.total,
            weapon=self.weapon,
            weapon_line_of_fire={"unknown": self.weapon} if self.weapon else {},
            explosive=self.explosive,
            other=sum(self.other.values()),
            other_weapons=dict(sorted(self.other.items())),
        )


def friendly_fire(lines: Iterable[str]) -> FriendlyFire:
    """The friendly kills and hits among one round's log lines (without the director's puppet leader)."""
    lines = list(lines)
    team_of: dict[int, int] = {}
    telemetry = parse_round(lines)
    for sample in telemetry.samples:
        team_of[sample.uid] = sample.team
    for event in (*telemetry.fires, *telemetry.deaths):
        team_of[event.uid] = event.team
    kills = _Tally()
    hits = _Tally()
    for line in lines:
        if (m := _KILLED.match(line)) is not None:
            team = m["killer_team"].lower()
            if team not in _EMPTY_TEAMS and team == m["victim_team"].lower() and m["killer"] != m["victim"]:
                kills.add(m["weapon"])
        elif (h := _HIT.match(line)) is not None:
            shooter = int(h["uid"])
            if team_of.get(shooter) == int(h["team"]) and shooter != int(h["victim"]):
                hits.add(h["weapon"])
    return FriendlyFire(kills=kills.count(), hits=hits.count())
