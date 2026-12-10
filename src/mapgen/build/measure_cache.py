"""The ``cache`` lines of an engine measurement run: a weapon cache's health and the damage it takes.

A ``cache`` line is one try in which the puppet, on the ``team`` that the line names (``attacker``,
Security), damaged a fresh weapon cache (``obj_weapon_cache``) of the fixture map with one ``weapon`` and
one ``cause`` of damage (``blast`` for a frag or a launcher round, ``fire`` for a molotov's or an
incendiary's fire). Only the defending side has caches and only the attackers' explosives and fire damage
them; bullets do none, so a line of another team or cause stops the read. ``distance`` is the distance in
units from the cache to the point of the blast or the centre of the fire. ``health`` is the cache's health at
the start of the try, ``lost`` the health it lost in the ``seconds`` that the plugin watched it (a fire
burns over time, so its loss is the sum over the watch).

``rows`` gives one row for each team, cause, weapon and distance, with the tries, the median ``lost``,
``destroyed`` (``yes`` when the cache lost all its health in every try, ``no`` when in none, ``mixed``
otherwise) and the longest ``seconds``. ``health`` gives the median health of a fresh cache over every
try, or null without a line. The rows are sorted, so the same lines give the same bytes. The reader works
on already parsed ``key=value`` fields; ``mapgen.build.measure`` parses the lines and calls it for the
``cache`` kind.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field

KIND = "cache"
# The puppet's side: Security attacks the caches, which belong to the defending side.
TEAMS = ("attacker",)
CAUSES = ("blast", "fire")
MAX_DISTANCE = 32768.0
MAX_SECONDS = 600.0
MAX_HEALTH = 100000.0
FIELDS = frozenset({"map", "uid", "team", "weapon", "cause", "distance", "seconds", "health", "lost"})


class CacheError(ValueError):
    """A cache line that is not valid."""


def _number(fields: Mapping[str, str], key: str, low: float, high: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise CacheError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise CacheError(f"{key} must be from {low} to {high}: {fields[key]!r}")
    return value


def _positive(fields: Mapping[str, str], key: str, high: float) -> float:
    value = _number(fields, key, 0.0, high)
    if value <= 0.0:
        raise CacheError(f"{key} must be above 0: {fields[key]!r}")
    return value


def _one_of(fields: Mapping[str, str], key: str, allowed: tuple[str, ...]) -> str:
    if fields[key] not in allowed:
        raise CacheError(f"{key} must be one of {list(allowed)}: {fields[key]!r}")
    return fields[key]


@dataclass(frozen=True)
class _Try:
    seconds: float
    health: float
    lost: float


@dataclass
class Cache:
    """The cache lines read so far, by team, cause, weapon and distance."""

    tries: dict[tuple[str, str, str, float], list[_Try]] = field(default_factory=dict)

    def add(self, fields: Mapping[str, str]) -> None:
        weapon = fields["weapon"]
        if not weapon:
            raise CacheError("weapon is empty")
        key = (
            _one_of(fields, "team", TEAMS),
            _one_of(fields, "cause", CAUSES),
            weapon,
            _number(fields, "distance", 0.0, MAX_DISTANCE),
        )
        health = _positive(fields, "health", MAX_HEALTH)
        tried = _Try(_positive(fields, "seconds", MAX_SECONDS), health, _number(fields, "lost", 0.0, health))
        self.tries.setdefault(key, []).append(tried)

    def health(self) -> dict[str, object] | None:
        healths = [t.health for tries in self.tries.values() for t in tries]
        return {"value": statistics.median(healths), "tries": len(healths)} if healths else None

    def rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for (team, cause, weapon, distance), tries in sorted(self.tries.items()):
            destroyed = [t.lost >= t.health for t in tries]
            rows.append(
                {
                    "team": team,
                    "cause": cause,
                    "weapon": weapon,
                    "distance": distance,
                    "tries": len(tries),
                    "lost": statistics.median(t.lost for t in tries),
                    "destroyed": "yes" if all(destroyed) else "no" if not any(destroyed) else "mixed",
                    "seconds": max(t.seconds for t in tries),
                }
            )
        return rows
