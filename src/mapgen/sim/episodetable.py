"""The table of an exam's episodes, and the scores and errors an exam reports from it.

A table holds each number once per episode and says which episodes belong to each group (a target kind, a range). The
learner and its scripted reference play the same episodes, so the error of their difference comes from the difference
in each episode (`paired_errors`): it leaves out how much the episodes differ from each other. The pass rule reads it
(`mapgen.sim.curriculum.ExamRule`).

An episode in which the bot did not get there (no arrival, no reload that ended) counts with the whole episode's length
in a time. So a time covers the same episodes for both bots, and a bot cannot improve it by failing the slow ones.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import numpy as np

from mapgen.sim import bullet_damage
from mapgen.sim.ranges import RANGE_BUCKETS

# Each number's value per episode (NaN: the episode does not count for it), and each group's episodes.
Table = tuple[dict[str, np.ndarray], dict[str, np.ndarray]]
# Where `with_table` keeps the table between the games and the comparison. No exam's JSON has it.
TABLE: Final = "table"
# Where `with_better` keeps the tables of the exam keys whose bar another bot sets. No exam's JSON has it either.
BARS: Final = "bars"


def first_time(happened: np.ndarray, dt: float, limit: np.ndarray) -> np.ndarray:
    """The seconds to the first step in which something happened, the whole episode when it never did."""
    return np.where(happened.any(axis=0), (np.argmax(happened, axis=0) + 1) * dt, limit)


def _reload_times(info: Any, live: np.ndarray, dt: float, limit: np.ndarray) -> np.ndarray:
    """The seconds from the first step in which the order asks for a reload to the end of that reload (to the end of
    the episode when it never ends), NaN for an episode without such an order."""
    asked = np.asarray(info.reload_asked, bool) & live
    running = np.asarray(info.reload_running, bool)
    since = np.maximum.accumulate(asked, axis=0)
    begun = np.maximum.accumulate(running & since, axis=0)
    ended = begun & ~running
    begins = np.argmax(asked, axis=0) * dt
    return np.where(asked.any(axis=0), first_time(ended, dt, limit) - begins, np.nan)


def outcomes(played: Any, dt: float) -> dict[str, np.ndarray]:
    """What came of each episode of `played` (`level0env.Rollout`): `reached` (1 or 0), `time_to_goal`, the health the
    bot removed from its target and, where the target fires back, the health it lost to it, the seconds an ordered
    reload took, and the return. Without a health model a hit removes the whole health."""
    info = played.info
    reached = np.asarray(info.reached, bool)
    steps, batch = reached.shape
    lengths = np.full(batch, steps) if played.lengths is None else np.asarray(played.lengths)
    live = np.arange(steps)[:, None] < lengths
    limit = lengths * dt
    full = bullet_damage.FULL_HEALTH
    removed = (np.asarray(info.hit, bool) & live).any(axis=0) * full if info.damage is None else None
    out = {
        "reach_rate": (reached & live).any(axis=0).astype(float),
        "time_to_goal": first_time(reached & live, dt, limit),
        "health_removed": np.asarray(info.damage, float).sum(axis=0) if removed is None else removed.astype(float),
        "return": np.asarray(played.rewards, float).sum(axis=0),
    }
    if info.taken is not None:
        out["health_lost"] = np.asarray(info.taken, float).sum(axis=0)
    if info.reload_asked is not None and info.reload_running is not None:
        out["reload_seconds"] = _reload_times(info, live, dt, limit)
    return out


def by_range(played: Any) -> dict[str, np.ndarray]:
    """The episodes of each range bucket, by the distance to the target at the start."""
    seen = played.observations
    far = np.linalg.norm(np.asarray(seen.target_position)[0] - np.asarray(seen.position)[0], axis=-1)
    return {name: (far >= low) & (far < high) for name, low, high in RANGE_BUCKETS}


def joined(parts: Mapping[str, Table]) -> Table:
    """One table of the episodes of `parts`. Each part is a group of its own, unless its table already says which of
    its episodes belong to the group of that name."""
    tables = list(parts.values())
    sizes = [len(next(iter(numbers.values()))) for numbers, _ in tables]
    which = np.repeat(np.arange(len(tables)), sizes)
    numbers = {name: np.concatenate([table[0][name] for table in tables]) for name in tables[0][0]}
    named = dict.fromkeys(name for _, groups in tables for name in groups)
    groups = {
        name: np.concatenate([table[1].get(name, np.zeros(n, bool)) for table, n in zip(tables, sizes, strict=True)])
        for name in named
    }
    return numbers, {name: which == i for i, name in enumerate(parts)} | groups


def _named(table: Table) -> dict[str, tuple[str, np.ndarray]]:
    """The number and the episodes behind every exam key of `table`."""
    numbers, groups = table
    keys = {name: (name, np.ones(value.shape, bool)) for name, value in numbers.items()}
    return keys | {f"{name}_{group}": (name, mask) for name in numbers for group, mask in groups.items()}


def scores(table: Table) -> dict[str, float]:
    """Each number's mean over the episodes that count for it, with `episodes` and `episodes_<group>`."""
    numbers, groups = table
    out = {"episodes": float(len(next(iter(numbers.values()))))}
    out |= {f"episodes_{group}": float(mask.sum()) for group, mask in groups.items()}
    for key, (name, mask) in _named(table).items():
        counted = numbers[name][mask & ~np.isnan(numbers[name])]
        if counted.size:
            out[key] = round(float(counted.mean()), 4)
    return dict(sorted(out.items()))


def paired_errors(learner: Table, reference: Table) -> dict[str, float]:
    """The standard error of the learner's mean minus the reference's, from the difference in each episode."""
    out = {}
    for key, (name, mask) in _named(learner).items():
        gap = (learner[0][name] - reference[0][name])[mask]
        gap = gap[~np.isnan(gap)]
        if gap.size > 1:
            out[key] = float(gap.std(ddof=1) / np.sqrt(gap.size))
    return dict(sorted(out.items()))


def entry(learner: Table, reference: Table, again: Mapping[str, float]) -> dict[str, Any]:
    """One split of an exam's JSON. `again`: the learner's scores with another seed (the exam's own spread)."""
    policy = scores(learner)
    return {
        "policy": policy,
        "scripted": scores(reference),
        "se": paired_errors(learner, reference),
        "spread": {k: round(abs(v - again[k]), 4) for k, v in policy.items() if k in again},
    }


def with_table(result: dict[str, Any], table: Table) -> dict[str, Any]:
    """One bot's exam numbers with those of its table, and the table itself under `TABLE` for `split_entry`."""
    numbers = {name: value for name, value in scores(table).items() if name != "episodes" and name not in result}
    ordered = table[0].get("reload_seconds")
    if ordered is not None:
        numbers["episodes_reload"] = float((~np.isnan(ordered)).sum())
    return {**result, **numbers, TABLE: table}


def with_better(reference: dict[str, Any], other: dict[str, Any], number: str) -> dict[str, Any]:
    """The `with_table` result `reference`, where `other` sets the bar for `number` (higher is better) over all
    episodes and in each group in which its mean is higher. Groups overlap, so each of these exam keys keeps the
    table of the bot that sets its bar (`BARS`), and the error of a difference is paired with that bot's episodes."""
    keys = [key for key, (name, _) in _named(reference[TABLE]).items() if name == number]
    raised = {k: other[k] for k in keys if k in other and other[k] > reference.get(k, -np.inf)}
    return {**reference, **raised, BARS: dict.fromkeys(raised, other[TABLE])}


def split_entry(learner: dict[str, Any], reference: dict[str, Any], again: dict[str, Any]) -> dict[str, Any]:
    """One split of an exam's JSON from the `with_table` results of the learner, the reference and the learner with
    another seed (the exam's own spread)."""
    policy, scripted = ({k: v for k, v in side.items() if k not in {TABLE, BARS}} for side in (learner, reference))
    bars = {key: paired_errors(learner[TABLE], table) for key, table in reference.get(BARS, {}).items()}
    return {
        "policy": policy,
        "scripted": scripted,
        "se": paired_errors(learner[TABLE], reference[TABLE]) | {k: se[k] for k, se in bars.items() if k in se},
        "spread": {k: round(abs(v - again[k]), 4) for k, v in policy.items() if k in again},
    }


__all__ = [
    "BARS",
    "TABLE",
    "Table",
    "by_range",
    "entry",
    "first_time",
    "joined",
    "outcomes",
    "paired_errors",
    "scores",
    "split_entry",
    "with_better",
    "with_table",
]
