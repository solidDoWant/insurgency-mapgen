"""The overfitting report of an exam: the training maps' scores next to the held-out maps', per terrain kind.

A policy that does well on the maps it trained on and worse on maps it never saw has learnt the maps, not the
terrain. Each terrain kind's gap is `training - holdout` for the reach rate (positive means overfit) and
`holdout - training` for the fall rate (positive means overfit), so a positive number is always the bad direction.
"""

from typing import Any, Final

from mapgen.sim.movementexam import TERRAIN_KINDS

# Metric name and the sign that makes a positive gap mean overfitting.
_METRICS: Final = {"reach_rate": 1.0, "fall_rate": -1.0}


def overfit_gaps(training: dict[str, Any], holdout: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    """For `all` and each terrain kind: the training and held-out reach rate and the gaps of the reach and fall rates.

    `training` and `holdout` are the exam's policy scores of the two splits. A value is None when a split played no
    episode of that kind."""
    out: dict[str, dict[str, float | None]] = {}
    for kind in ("", *TERRAIN_KINDS):
        row: dict[str, float | None] = {}
        for metric, sign in _METRICS.items():
            key = f"{metric}_{kind}" if kind else metric
            a, b = training.get(key), holdout.get(key)
            row[f"{metric}_training"] = None if a is None else float(a)
            row[f"{metric}_holdout"] = None if b is None else float(b)
            row[f"{metric}_gap"] = None if a is None or b is None else round(sign * (float(a) - float(b)), 4)
        out[kind or "all"] = row
    return out
