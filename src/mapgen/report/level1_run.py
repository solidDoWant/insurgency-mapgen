"""Level-1 run folders as the dashboard reads them.

The level-1 trainer writes `metrics.jsonl` rows tagged with a `phase` (`ppo`), whose `step` counts the PPO updates.
The dashboard wants a stage on every row. `level1_rows` puts the PPO updates on one step axis (update `u` is step
`u + 1`, the number of updates done once it is written) and tags each row with the stage the run trains. The original
numbers stay in `phase_step`.
"""

from __future__ import annotations

from typing import Any, Final

from mapgen.sim.curriculum import LEVEL1_1V1

LEVEL1_CURRICULUM: Final = "level1"


def is_level1(config: dict[str, Any]) -> bool:
    return config.get("curriculum") == LEVEL1_CURRICULUM


def level1_rows(rows: list[dict[str, Any]], stage: str = LEVEL1_1V1.name) -> list[dict[str, Any]]:
    """`rows` (of one level-1 `metrics.jsonl`) on one step axis, each with a `stage`."""
    mapped: list[dict[str, Any]] = []
    for row in rows:
        step = row["step"] + 1 if row.get("phase") in {"ppo", "critic"} else row["step"]
        mapped.append({**row, "step": step, "phase_step": row["step"], "stage": row.get("stage", stage)})
    return sorted(mapped, key=lambda r: r["step"])
