"""Exam results by range: how far the target (or the goal) was when the episode began.

The buckets follow the engine's aim-range lane, which measures 250 to 3000 units. `close` is under 300 units,
`mid` is 300 up to 1000 and `long` is 1000 up to 3000. An episode farther than the last edge belongs to no bucket.
The exams report, for each bucket, `hit_rate_<bucket>`, `hit_rate_in_sight_<bucket>`,
`time_to_first_hit_<bucket>`, `reach_rate_<bucket>` and
`episodes_<bucket>`, next to the terrain keys. A bucket with no episode has a count of 0 and its rates are None
(not measured), never 0.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt

CLOSE_MAX: Final = 300.0
MID_MAX: Final = 1000.0
LONG_MAX: Final = 3000.0
# (name, lower edge, upper edge): an episode is in the bucket when lower <= distance < upper.
RANGE_BUCKETS: Final = (("close", 0.0, CLOSE_MAX), ("mid", CLOSE_MAX, MID_MAX), ("long", MID_MAX, LONG_MAX))
RANGE_NAMES: Final = tuple(name for name, _, _ in RANGE_BUCKETS)


@dataclass(frozen=True)
class RangeEpisode:
    """One exam episode: the distance at its start (units), the hits and the counted steps it had, the seconds to
    its first hit (None when it had none), and whether it reached its goal."""

    distance: float
    hits: int = 0
    counted: int = 0
    first_hit: float | None = None
    reached: bool = False
    seen: int = 0  # the counted steps with the target in sight
    seen_hits: int | None = None  # the hits among those steps (all of `hits` when None)


def bucket_of(distance: float) -> str | None:
    """The range bucket of a distance in units, or None beyond the last edge (or below 0)."""
    for name, low, high in RANGE_BUCKETS:
        if low <= distance < high:
            return name
    return None


def summarise(
    episodes: Iterable[RangeEpisode], episode_seconds: float, *, hits: bool = True, reach: bool = False
) -> dict[str, float | None]:
    """The keys of every bucket. The hit rate is the hits over the counted steps of its episodes; the time to
    first hit is the mean over its episodes, with `episode_seconds` for an episode with no hit; the reach rate is
    the share that reached the goal. `hits` and `reach` choose which of these an exam reports."""
    chosen: dict[str, list[RangeEpisode]] = {name: [] for name in RANGE_NAMES}
    for e in episodes:
        name = bucket_of(e.distance)
        if name is not None:
            chosen[name].append(e)
    out: dict[str, float | None] = {}
    for name in RANGE_NAMES:
        group = chosen[name]
        out[f"episodes_{name}"] = float(len(group))
        if hits:
            counted = sum(e.counted for e in group)
            out[f"hit_rate_{name}"] = round(sum(e.hits for e in group) / counted, 4) if counted else None
            seen = sum(e.seen for e in group)
            out[f"hit_rate_in_sight_{name}"] = (
                round(sum(e.hits if e.seen_hits is None else e.seen_hits for e in group) / seen, 4) if seen else None
            )
            out[f"time_to_first_hit_{name}"] = (
                round(sum(episode_seconds if e.first_hit is None else e.first_hit for e in group) / len(group), 4)
                if group
                else None
            )
        if reach:
            out[f"reach_rate_{name}"] = round(sum(e.reached for e in group) / len(group), 4) if group else None
    return dict(sorted(out.items()))


def fire_asked(info: Any) -> npt.NDArray[np.bool_]:
    """The counted steps (of a `level0env.StepInfo`) in which a hit counts: all of them, and with orders only those
    whose order says fire. If a hit against an order to hold fire counted, a bot that ignores the order would beat one
    that obeys it."""
    counted = np.asarray(info.counted, np.bool_)
    ordered = getattr(info, "order_fire", None)
    return counted if ordered is None else counted & np.asarray(ordered, np.bool_)


def from_rollout(played: Any, dt: float, fell: Any = None) -> list[RangeEpisode]:
    """The episodes of a played batch (`level0env.Rollout`): the bot to target distance at the first step, the
    hits over the counted steps, the time of the first counted hit and whether the goal was reached. With orders, the
    first hit and the hits in sight are of the steps that ask for fire (`fire_asked`). An episode
    flagged in `fell` (the batch's bool array: its drawn range bucket was not held, so its start is a shorter
    or longer distance than the bucket it was drawn for) is left out: it is no sample of any bucket."""
    obs = played.observations
    start = np.linalg.norm(np.asarray(obs.target_position)[0] - np.asarray(obs.position)[0], axis=-1)
    counted = np.asarray(played.info.counted)
    hit = np.asarray(played.info.hit) & counted
    asked = fire_asked(played.info)
    asked_hit = hit & asked
    seen = asked & np.asarray(played.info.in_sight)
    seen_hit = hit & seen
    reached = np.asarray(played.info.reached).any(axis=0)
    return [
        RangeEpisode(
            float(start[i]),
            int(hit[:, i].sum()),
            int(counted[:, i].sum()),
            float(asked_hit[:, i].argmax() * dt) if asked_hit[:, i].any() else None,
            bool(reached[i]),
            int(seen[:, i].sum()),
            int(seen_hit[:, i].sum()),
        )
        for i in range(start.shape[0])
        if fell is None or not bool(np.asarray(fell)[i])
    ]


__all__ = ["RANGE_BUCKETS", "RANGE_NAMES", "RangeEpisode", "bucket_of", "fire_asked", "from_rollout", "summarise"]
