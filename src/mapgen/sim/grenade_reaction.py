"""How long people take to move off a grenade that lies on the ground near them, from human traces.

The level-0 grenade stage moves its target off a live grenade after this time (`REACTION_SECONDS`), so a throw
that cooks well lands its blast on a target that has not moved, and one that lies too long misses.

A trace holds the throw (origin, view) and the blast point, not the landing. The landing is the earliest the arc
can reach the blast point, ignoring bounces and rolls, so the measured time is an upper bound. An observer is a
person of the other team who was alive, within `NEAR` units of the blast point at the landing and not already
moving away from it. The reaction is the time from the landing to the first sample whose speed away from the blast
point is at least `AWAY_SPEED`. An observer who does not move off before the blast, or dies first, is unanswered.
A trace has no map, so an observer behind a wall counts: the sight of the grenade is not tested.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, Final

import numpy as np

from mapgen.sim.explosives import throw_speed
from mapgen.sim.movement import RUN_SPEED
from mapgen_trace.v2 import HumanTrace, Life

SCHEMA: Final = "grenade-reaction"
SCHEMA_VERSION: Final = 1
# Horizontal distance (units) inside which a person is near the grenade.
NEAR: Final = 700.0
# A person moves off when the speed away from the grenade is at least this share of the run speed.
AWAY_SPEED: Final = 0.5 * RUN_SPEED
# A person already moving away faster than this at the landing is not reacting to it.
ALREADY_AWAY: Final = 0.25 * RUN_SPEED
# The grenade must lie at least this long (seconds), or there is no time to react.
MIN_LIE: Final = 0.5
# The reaction time in the level-0 grenade stage: the median of `measure` over 752 human rounds (630 answered, 1757 not;
# a person who never moves off is left out, so it is the answered median).
REACTION_SECONDS: Final = 1.02


def _life_at(player_lives: tuple[Life, ...], t: float) -> Life | None:
    return next((life for life in player_lives if life.start <= t <= life.end and life.samples), None)


def _landing(
    throw_t: float, origin: tuple[float, float, float], aim: tuple[float, float], blast: tuple[float, float, float]
) -> float:
    """The earliest time the arc of a throw reaches the blast point's distance."""
    up = math.radians(-aim[1])
    flat = math.hypot(blast[0] - origin[0], blast[1] - origin[1])
    return throw_t + flat / max(throw_speed().value * math.cos(up), 1e-6)


def _reaction(life: Life, rate: float, landing: float, blast: tuple[float, float, float], end: float) -> float | None:
    """Seconds from `landing` to the first step away from `blast`, or None when none before `end`."""
    first = max(math.ceil((landing - life.start) * rate), 0)
    for index in range(first, len(life.samples)):
        t = life.start + index / rate
        if t > min(end, life.end):
            break
        s = life.samples[index]
        dx, dy = s.x - blast[0], s.y - blast[1]
        norm = math.hypot(dx, dy)
        if norm == 0.0:
            continue
        away = (s.vx * dx + s.vy * dy) / norm
        if index == first and away >= ALREADY_AWAY:
            return None
        if away >= AWAY_SPEED:
            return t - landing
    return math.nan


def _blast_throw(blast: Any, throws: dict[tuple[str, str], list[Any]]) -> Any:
    """The throw that made `blast` (the thrower's latest of that item before it), or None."""
    if blast.type != "detonate" or not blast.player or not blast.weapon or blast.pos is None:
        return None
    if not blast.weapon.startswith("grenade_"):
        return None
    before = [e for e in throws.get((blast.player, blast.weapon.removeprefix("grenade_")), []) if e.t <= blast.t]
    return before[-1] if before else None


def _near_at(life: Life, rate: float, t: float, blast: tuple[float, float, float]) -> bool:
    near = life.samples[min(max(round((t - life.start) * rate), 0), len(life.samples) - 1)]
    return math.hypot(near.x - blast[0], near.y - blast[1]) <= NEAR


def _trace_reactions(trace: HumanTrace) -> tuple[list[float], int]:
    team = {p.id: p.team for p in trace.players}
    people = [p for p in trace.players if not p.bot]
    throws: dict[tuple[str, str], list[Any]] = {}
    for event in trace.events:
        if event.type == "throw" and event.player and event.weapon and event.origin and event.dir and not event.dropped:
            throws.setdefault((event.player, event.weapon.removeprefix("weapon_")), []).append(event)
    reacted: list[float] = []
    unanswered = 0
    for blast in trace.events:
        throw = _blast_throw(blast, throws)
        if throw is None or blast.player not in team or blast.pos is None:
            continue
        landing = _landing(throw.t, throw.origin, throw.dir, blast.pos)
        if blast.t - landing < MIN_LIE:
            continue
        for person in people:
            life = None if person.team == team[blast.player] else _life_at(person.lives, landing)
            if life is None or not _near_at(life, trace.rate_hz, landing, blast.pos):
                continue
            seconds = _reaction(life, trace.rate_hz, landing, blast.pos, blast.t)
            if seconds is None:
                continue
            if math.isnan(seconds):
                unanswered += 1
            else:
                reacted.append(seconds)
    return reacted, unanswered


def measure(traces: Iterable[HumanTrace]) -> dict[str, Any]:
    """The reaction times of every person near a grenade on the ground; the same traces give the same numbers."""
    seconds: list[float] = []
    unanswered = 0
    rounds: set[str] = set()
    for trace in traces:
        if trace.round in rounds:
            continue
        rounds.add(trace.round)
        got, missed = _trace_reactions(trace)
        seconds.extend(got)
        unanswered += missed
    seconds.sort()
    stats = (
        {"n": len(seconds), **{f"p{q}": round(float(np.percentile(seconds, q)), 4) for q in (25, 50, 75)}}
        if seconds
        else {"n": 0}
    )
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "rounds": len(rounds),
        "reaction_seconds": stats,
        "unanswered": unanswered,
        "method": {"near": NEAR, "away_speed": AWAY_SPEED, "already_away": ALREADY_AWAY, "min_lie": MIN_LIE},
    }
