"""Level-1 run folders as the dashboard reads them.

The level-1 trainer writes `metrics.jsonl` rows tagged with a `phase` (`bc`, `warm_check` or `ppo`), whose `step`
counts that phase's own epochs or updates, so two rows can share a step. The dashboard wants one step axis and a
stage on every row. `level1_rows` puts the warm start first (its epochs keep their numbers) and the PPO updates
after it (update `u` is step `warm_end + u + 1`, the number of updates done once it is written), and tags each row
with the stage the run trains. The original numbers stay in `phase_step`.
"""

from __future__ import annotations

from typing import Any, Final

from mapgen.sim.curriculum import LEVEL1_1V1

LEVEL1_CURRICULUM: Final = "level1"
_WARM_PHASES: Final = frozenset({"bc", "warm_check"})


def is_level1(config: dict[str, Any]) -> bool:
    return config.get("curriculum") == LEVEL1_CURRICULUM


def level1_rows(rows: list[dict[str, Any]], stage: str = LEVEL1_1V1.name) -> list[dict[str, Any]]:
    """`rows` (of one level-1 `metrics.jsonl`) on one step axis, each with a `stage`."""
    warm_end = max((r["step"] for r in rows if r.get("phase") in _WARM_PHASES), default=0)
    mapped: list[dict[str, Any]] = []
    for row in rows:
        step = row["step"] + warm_end + 1 if row.get("phase") == "ppo" else row["step"]
        mapped.append({**row, "step": step, "phase_step": row["step"], "stage": row.get("stage", stage)})
    return sorted(mapped, key=lambda r: r["step"])
