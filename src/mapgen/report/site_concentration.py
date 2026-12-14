"""The damage-concentration charts of a level-1 stage: for each ratio of alive counts, the share of a side's damage
that went into enemies who died, by training step, for the learner's side and the opponents' side. The trainer
writes the shares into the PPO rows of `metrics.jsonl` (`concentration_<side>_<ratio>`) only when the stage has
bullet damage on; a stage without them shows nothing. The source of the numbers is `mapgen.sim.level1concentration`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from mapgen.report.site_charts import Series, line_chart

RATIO_TITLES: Final = {
    "outnumbered": "when outnumbered",
    "even": "at even numbers",
    "outnumbering": "when outnumbering the enemy",
}
SIDES: Final = (("learner", "ours"), ("opponent", "theirs"))


def concentration_charts(rows: Sequence[dict[str, Any]]) -> str:
    """One chart per ratio (two lines: the learner's damage and the opponents'), or "" when no row holds a share."""
    charts: list[str] = []
    for ratio, title in RATIO_TITLES.items():
        series = []
        for side, cls in SIDES:
            key = f"concentration_{side}_{ratio}"
            points = tuple(
                sorted(
                    (float(r["step"]), float(r[key]))
                    for r in rows
                    if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)
                )
            )
            series.append(Series(cls, points))
        if any(s.points for s in series):
            charts.append(
                line_chart(f"Share of damage into enemies who died, {title}", series, [], better=None, floor_zero=True)
            )
    if not charts:
        return ""
    return (
        '<p class="muted">The share of the damage a side dealt that went into enemies who died '
        "(damage before the death counts). A share near 1 means focus fire; a low share means damage spread over "
        "survivors. Information only: no rule or reward reads it.</p>"
        f'<div class="charts spaced">{"".join(charts)}</div>'
    )
