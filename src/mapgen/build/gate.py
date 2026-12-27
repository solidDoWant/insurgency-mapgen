"""The stuck-rate gate: a build's bot rounds against the shipped-nav baseline.

Rates are pooled over all of a build's rounds: total stuck count divided by the sum of
``bots x minutes`` of every round. The count is stuck episodes (``mapgen.build.stuck``) when the
build's rounds and every baseline carry ``stuck_episodes``; otherwise it is stuck log lines on
both sides, because lines and episodes are not comparable. A round that ended early counts its actual minutes. A
summary with fewer than three rounds is refused, because single rounds swing a lot.

A build also fails when its rounds logged no kills at all: the bots did not fight.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# The limit is twice the baseline median, but never below this many stuck events per bot-minute.
LIMIT_FLOOR = 0.2
LIMIT_FACTOR = 2.0
# The Insurgent count the stored baselines were played with. A build that is compared with them asks for it.
BASELINE_INSURGENT_BOTS = 4
# Fewer rounds are never compared: single rounds swing too much.
MIN_ROUNDS = 3


class GateError(ValueError):
    """The build and its baselines cannot be compared."""


@dataclass(frozen=True)
class Rounds:
    """The part of a build summary the gate reads."""

    timescale: int
    stuck_events: int
    bot_minutes: float
    # ``None`` when any round has no episode count.
    stuck_episodes: int | None = None


@dataclass(frozen=True)
class GateResult:
    rate: float
    baseline_median: float
    limit: float
    passed: bool
    kills: int


def rounds_of(summary: Mapping[str, Any]) -> Rounds:
    """Pool the rounds of a ``summary.json`` document."""
    raw = summary.get("rounds")
    scale = summary.get("timescale")
    if not isinstance(raw, list) or not raw or not isinstance(scale, int):
        raise GateError("the summary has no rounds or no time scale")
    if len(raw) < MIN_ROUNDS:
        raise GateError(
            f"the summary has {len(raw)} round(s), but the gate needs at least {MIN_ROUNDS}: "
            f"rerun with --rounds {MIN_ROUNDS}"
        )
    stuck = 0
    episodes: int | None = 0
    bot_minutes = 0.0
    for round_ in raw:
        stuck += int(round_["stuck_events"])
        value = round_.get("stuck_episodes")
        episodes = None if episodes is None or value is None else episodes + int(value)
        bot_minutes += float(round_["bots"]) * float(round_["minutes"])
    if bot_minutes <= 0:
        raise GateError("the rounds have no bot-minutes")
    return Rounds(timescale=scale, stuck_events=stuck, bot_minutes=bot_minutes, stuck_episodes=episodes)


def pooled_rate(rounds: Rounds, episodes: bool = False) -> float:
    count = rounds.stuck_episodes if episodes else rounds.stuck_events
    assert count is not None
    return count / rounds.bot_minutes


def baseline_rate(baseline: Mapping[str, Any], episodes: bool = False) -> float:
    """A baseline entry's pooled rate: total stuck events (or episodes) / (bots x total game minutes)."""
    return int(baseline["stuck_episodes" if episodes else "stuck_events"]) / (
        int(baseline["bots"]) * float(baseline["game_minutes"])
    )


def limit_for(median: float) -> float:
    return max(LIMIT_FACTOR * median, LIMIT_FLOOR)


def check(summary: Mapping[str, Any], baselines: Sequence[Mapping[str, Any]]) -> GateResult:
    """Compare a build's pooled stuck rate with the limit from the baselines.

    Raises :class:`GateError` when the build has fewer than three rounds or a baseline ran at
    another time scale.
    """
    build = rounds_of(summary)
    if not baselines:
        raise GateError("no baselines")
    for baseline in baselines:
        if baseline["timescale"] != build.timescale:
            raise GateError(
                f"time scale {build.timescale} cannot be compared with a baseline at time scale "
                f"{baseline['timescale']}: rerun at the baseline's time scale"
            )
    # Episodes only when both sides were counted that way; the old line count stands until the
    # baselines are recomputed.
    episodes = build.stuck_episodes is not None and all("stuck_episodes" in b for b in baselines)
    median = statistics.median(baseline_rate(b, episodes) for b in baselines)
    limit = limit_for(median)
    rate = pooled_rate(build, episodes)
    kills = sum(int(r["kills"]) for r in summary["rounds"])
    return GateResult(rate=rate, baseline_median=median, limit=limit, passed=rate <= limit and kills > 0, kills=kills)
