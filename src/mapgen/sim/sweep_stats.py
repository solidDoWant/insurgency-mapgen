"""The PPO training statistics of one trial, as one value each.

A trial's seed runs log `entropy`, `kl`, `clip_fraction` and `grad_norm` at every logged PPO step in
`metrics.jsonl`. Each series becomes two numbers per seed: the last value (where training ended) and the
worst value over the trial (the lowest entropy; the highest kl, clip fraction and gradient norm), which shows
a collapse or an unstable update that the last value hides. Across seeds, `last` is the mean of the seeds' last
values and `worst` the worst of their worst values. The numbers are for reading; the winner is picked from the
exam rank alone.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Iterable
from pathlib import Path
from typing import Final

# The recorded statistics and the direction that is worse.
PPO_STATS: Final[dict[str, str]] = {"entropy": "min", "kl": "max", "clip_fraction": "max", "grad_norm": "max"}
METRICS_NAME: Final = "metrics.jsonl"


def _series(folder: Path, stage: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {name: [] for name in PPO_STATS}
    try:
        lines = (folder / METRICS_NAME).read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a line cut short by a run that is still writing
        if not isinstance(row, dict) or row.get("stage", stage) != stage:
            continue
        for name in PPO_STATS:
            value = row.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                out[name].append(float(value))
    return out


def trial_stats(folders: Iterable[Path], stage: str) -> dict[str, dict[str, float]]:
    """`{stat: {"last": x, "worst": y}}` over the seed folders of a trial; a stat with no values is left out."""
    per_seed = [_series(folder, stage) for folder in folders]
    out: dict[str, dict[str, float]] = {}
    for name, direction in PPO_STATS.items():
        runs = [s[name] for s in per_seed if s[name]]
        if not runs:
            continue
        pick = min if direction == "min" else max
        out[name] = {
            "last": round(statistics.fmean(r[-1] for r in runs), 6),
            "worst": round(pick(pick(r) for r in runs), 6),
        }
    return out
