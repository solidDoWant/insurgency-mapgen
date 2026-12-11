"""A made-up sweep folder for the sweep dashboard tests: `status.json` and a run folder for each seed of a trial.

The seed runs are copies of the synthetic run with the hold-out hit rate scaled by the trial, so trials differ.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

RUN = Path(__file__).parents[1] / "fixtures" / "synthetic_run"
STAGE = "level0-movement-aim"
STATES = ("done", "done", "pruned", "done", "failed", "done", "done", "running")


def trial(number: int, status: str, scores: list[float], seeds: tuple[int, ...]) -> dict[str, Any]:
    finished = status in ("done", "pruned")
    return {
        "number": number,
        "settings": {
            "hidden": (32, 64, 128)[number % 3],
            "ppo_learning_rate": 1.0e-4 * 3.0 ** (number % 5),
            "target_kl": 0.01 * (1 + number % 4),
        },
        "seeds": list(seeds),
        "status": status,
        "reason": "behind the other trials at checkpoint 2" if status == "pruned" else None,
        "score": (sorted(scores)[len(scores) // 2] if scores else None) if finished or scores else None,
        "seed_scores": scores,
        "seed_spread": [min(scores), max(scores)] if scores else None,
        "seconds": 60.0 + number,
        "ppo_stats": {}
        if status == "failed"
        else {
            "entropy": {"last": 1.5 - 0.01 * number, "worst": 1.25 - 0.01 * number},
            "kl": {"last": 0.01 + 0.001 * number, "worst": 0.02 + 0.001 * number},
            "clip_fraction": {"last": 0.1, "worst": 0.2 + 0.01 * number},
            "grad_norm": {"last": 0.3, "worst": 0.5 + 0.1 * number},
        },
        "run": f"trials/trial-{number:04d}",
    }


def make_sweep(
    folder: Path,
    states: tuple[str, ...] = STATES,
    seeds: tuple[int, ...] = (1, 2),
    scores: list[float] | None = None,
) -> Path:
    """Write the sweep folder; `scores` is the median score of each trial (default: rising with the number)."""
    rows = []
    for n, state in enumerate(states):
        median = scores[n] if scores is not None else 0.3 + 0.04 * n
        seed_scores = [median - 0.02, median, median + 0.02][: len(seeds)] if state != "running" else []
        rows.append(trial(n, state, seed_scores if state != "failed" else [], seeds))
        for seed in seeds:
            run = folder / f"trials/trial-{n:04d}/seed-{seed}"
            shutil.copytree(RUN, run)
            exams = json.loads((run / "exams.json").read_text())
            for exam in exams["exams"]:
                policy = exam["holdout"]["policy"]
                if "hit_rate" in policy:
                    policy["hit_rate"] = round(policy["hit_rate"] * (1 + n / 10), 4)
                if "path_error" in policy:
                    policy["path_error"] = round(policy["path_error"] * (1 - n / 30), 4)
            (run / "exams.json").write_text(json.dumps(exams, indent=1, sort_keys=True))
    done = [r for r in rows if r["status"] == "done"]
    best = max(done, key=lambda r: (r["score"], -r["number"]))["number"] if done else None
    status = {
        "schema": "sweep_status",
        "schema_version": 1,
        "stage": STAGE,
        "trials_planned": len(states) + 4,
        "seeds": list(seeds),
        "stopped_because": None,
        "trials": rows,
        "best": best,
        "elapsed_seconds": 3725.0,
        "remaining_seconds": 1800.0,
        "gpu": {"state": "busy", "memory_used_mb": 9000.0, "memory_total_mb": 24000.0, "utilisation": 80.0},
        "importance": {"ppo_learning_rate": 0.62, "hidden": 0.25, "target_kl": 0.13},
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "status.json").write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    return folder
