"""How long Insurgent bots take to react after they first see a Security puppet.

The input is the round's position samples, ``weapon_fire`` and ``death`` lines (``mapgen.build.telemetry``) and the
map's collision mesh. Security bots (team ``SECURITY``) are the puppets; the director's leader is already left out
of the telemetry. An Insurgent bot (team ``INSURGENTS``) *sees* a puppet at a sample when a ray between the two eyes
(``EYE_HEIGHT`` above the logged positions, the height the simulator uses) crosses nothing in the mesh. The
puppet's position is its latest sample at or before the bot's, at most ``MAX_PUPPET_AGE`` seconds old, and not after
the puppet's death.

After its first sight the bot *reacts* at the earliest of: a sample whose view direction is at least
``TURN_DEGREES`` closer to the puppet than at the sight sample (needs logged eye angles); a sample at least
``MOVE_DISTANCE`` units from its position at the sight sample; a ``weapon_fire`` line of the bot. The reaction time
is that moment minus the sight time. A bot that does not react is censored: it is observed until the earliest of its
last sample, its death and the death of the puppet it saw, and has no reaction time.
"""

from __future__ import annotations

import bisect
import math
import statistics
from collections.abc import Sequence
from typing import Any, Final

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.build.telemetry import PlayerEvent, Sample
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.spawnsafety import EYE_HEIGHT

SCHEMA_VERSION: Final = 1
SECURITY: Final = 2
INSURGENTS: Final = 3
TURN_DEGREES: Final = 20.0
MOVE_DISTANCE: Final = 64.0
MAX_PUPPET_AGE: Final = 2.0
# A bot is slow when it reacts after more than this, or is censored after being observed for more than this.
SLOW_SECONDS: Final = 2.0


def _bearing(source: Sample, target: Sample) -> float:
    return math.degrees(math.atan2(target.y - source.y, target.x - source.x))


def _off_axis(bot: Sample, puppet: Sample) -> float | None:
    if bot.yaw is None:
        return None
    return abs((bot.yaw - _bearing(bot, puppet) + 180.0) % 360.0 - 180.0)


def _death_times(deaths: Sequence[PlayerEvent]) -> dict[int, float]:
    first: dict[int, float] = {}
    for death in sorted(deaths, key=lambda d: d.t):
        first.setdefault(death.uid, death.t)
    return first


def _puppets_at(
    t: float, puppets: dict[int, list[Sample]], times: dict[int, list[float]], died: dict[int, float]
) -> list[Sample]:
    found = []
    for uid in sorted(puppets):
        index = bisect.bisect_right(times[uid], t) - 1
        if index < 0 or t - times[uid][index] > MAX_PUPPET_AGE or died.get(uid, math.inf) <= t:
            continue
        found.append(puppets[uid][index])
    return found


def _first_sight(
    rows: list[Sample],
    puppets: dict[int, list[Sample]],
    times: dict[int, list[float]],
    died: dict[int, float],
    mesh: CollisionMesh,
) -> tuple[int, Sample] | None:
    """The index of the bot's first sample that sees a puppet, and the puppet's sample then."""
    pairs: list[tuple[int, Sample]] = []
    for index, row in enumerate(rows):
        pairs.extend((index, puppet) for puppet in _puppets_at(row.t, puppets, times, died))
    if not pairs:
        return None
    segments = np.empty((len(pairs), 2, 3), dtype=np.float64)
    for k, (index, puppet) in enumerate(pairs):
        row = rows[index]
        segments[k, 0] = (row.x, row.y, row.z + EYE_HEIGHT)
        segments[k, 1] = (puppet.x, puppet.y, puppet.z + EYE_HEIGHT)
    clear = mesh.visible_many(segments)
    for k, (index, puppet) in enumerate(pairs):
        if clear[k]:
            return index, puppet
    return None


def _reaction(
    rows: list[Sample],
    sight: int,
    puppet: Sample,
    puppet_rows: list[Sample],
    fires: list[float],
) -> tuple[float, str] | None:
    seen = rows[sight]
    start_off = _off_axis(seen, puppet)
    best: tuple[float, str] | None = None
    times = [p.t for p in puppet_rows]
    for row in rows[sight + 1 :]:
        if best is not None and row.t >= best[0]:
            break
        if math.dist((row.x, row.y, row.z), (seen.x, seen.y, seen.z)) >= MOVE_DISTANCE:
            best = (row.t, "move")
            break
        if start_off is not None and row.yaw is not None:
            at = bisect.bisect_right(times, row.t) - 1
            if at >= 0 and (now := _off_axis(row, puppet_rows[at])) is not None and start_off - now >= TURN_DEGREES:
                best = (row.t, "turn")
                break
    shot = next((t for t in fires if t > seen.t), None)
    if shot is not None and (best is None or shot < best[0]):
        best = (shot, "fire")
    return best


def measure(
    samples: Sequence[Sample],
    fires: Sequence[PlayerEvent],
    deaths: Sequence[PlayerEvent],
    mesh: CollisionMesh,
) -> dict[str, Any]:
    """The reaction of each Insurgent bot that saw a puppet in one round, and the round's summary."""
    by_bot: dict[int, list[Sample]] = {}
    puppets: dict[int, list[Sample]] = {}
    for sample in samples:
        if sample.team == INSURGENTS:
            by_bot.setdefault(sample.uid, []).append(sample)
        elif sample.team == SECURITY:
            puppets.setdefault(sample.uid, []).append(sample)
    for rows in (*by_bot.values(), *puppets.values()):
        rows.sort(key=lambda s: s.t)
    times = {uid: [s.t for s in rows] for uid, rows in puppets.items()}
    died = _death_times(deaths)
    fire_times: dict[int, list[float]] = {}
    for fire in sorted(fires, key=lambda f: f.t):
        fire_times.setdefault(fire.uid, []).append(fire.t)
    bots = []
    for uid, rows in sorted(by_bot.items()):
        found = _first_sight(rows, puppets, times, died, mesh)
        if found is None:
            continue
        index, puppet = found
        sight_t = rows[index].t
        reaction = _reaction(rows, index, puppet, puppets[puppet.uid], fire_times.get(uid, []))
        end = min(rows[-1].t, died.get(uid, math.inf), died.get(puppet.uid, math.inf))
        # A reaction after the bot or the puppet is gone is not counted.
        if reaction is not None and reaction[0] > end:
            reaction = None
        bots.append(
            {
                "bot": uid,
                "puppet": puppet.uid,
                "sight_time": round(sight_t, 2),
                "reaction": reaction[1] if reaction else None,
                "reaction_seconds": round(reaction[0] - sight_t, 2) if reaction else None,
                "censored": reaction is None,
                "observed_seconds": round(max(end - sight_t, 0.0), 2),
            }
        )
    return {"schema_version": SCHEMA_VERSION, "bots": bots, "summary": summarise(bots)}


def summarise(bots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Median, spread and the slow share of bots' reaction times; censored bots count only in ``censored``
    and, when observed for more than ``SLOW_SECONDS``, among the slow."""
    times = sorted(b["reaction_seconds"] for b in bots if b["reaction_seconds"] is not None)
    slow = [
        b
        for b in bots
        if (b["reaction_seconds"] if b["reaction_seconds"] is not None else b["observed_seconds"]) > SLOW_SECONDS
    ]
    if len(times) >= 2:
        quartiles = statistics.quantiles(times, n=4, method="inclusive")
        spread: dict[str, float] | None = {"p25": quartiles[0], "p75": quartiles[2], "min": times[0], "max": times[-1]}
    else:
        spread = {"p25": times[0], "p75": times[0], "min": times[0], "max": times[0]} if times else None
    return {
        "slow_seconds": SLOW_SECONDS,
        "bots": len(bots),
        "censored": sum(1 for b in bots if b["censored"]),
        "median_seconds": statistics.median(times) if times else None,
        "spread_seconds": spread,
        "slow_share": round(len(slow) / len(bots), 4) if bots else None,
    }


def combine(rounds: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The document for several rounds of one map: each round's result and a summary over all their bots."""
    everyone = [b for r in rounds for b in r["bots"]]
    return {"schema_version": SCHEMA_VERSION, "rounds": list(rounds), "summary": summarise(everyone)}


def measure_json(rounds: Sequence[dict[str, Any]]) -> str:
    return dumps(combine(rounds)).decode("utf-8")
