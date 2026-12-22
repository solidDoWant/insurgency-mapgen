"""The exam of the grenade sub-stage of level 0: throws of each geometry on the hold-out maps.

A policy throws one grenade at each episode of `mapgen.sim.grenadeenv`, for each thrown kind (`grenadeenv.ENTITIES`)
and each geometry (open, over cover). The exam reports, for each pair of them, the share of throws that succeed
(`grenadeenv.throw`), the mean distance of the blast to the target (units), the mean seconds the grenade
lay on the ground before it went off and the mean return. The seconds on the ground gate nothing: a target that has the
time runs off, which the landing error already counts. The stage passes when all of these hold:

- for every kind and geometry, the success rate is no more than `SUCCESS_MARGIN` below the scripted benchmark's;
- for every kind and geometry, the landing error is at most `ERROR_MARGIN` units above the benchmark's;
- for every kind and geometry, the return beats the warm start's (not the curriculum's return rule);
- the level 0 behind the order rules passes every throw, reload and draw-time check of `mapgen.sim.grenadeconflicts`
  (the draw time is an interim stand-in until the weapon's is measured).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import grenadeconflicts, grenadeenv
from mapgen.sim.curriculum import THROW_ERROR_MARGIN, THROW_KINDS, THROW_SUCCESS_MARGIN
from mapgen.sim.episodetable import Table, joined
from mapgen.sim.grenadeenv import GEOMETRIES, GRENADES, SUCCESS_RADII, Policy
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0exam import ExamError
from mapgen.sim.level0hook import Level0, scripted_level0
from mapgen.sim.level0order import DRAW_SECONDS
from mapgen.sim.settings import EXAM_LIGHT

SCHEMA_NAME: Final = "grenade_exam"
SCHEMA_VERSION: Final = 6
RESULTS_NAME: Final = "grenade_exam.json"
EXAM_SEED: Final = 20263
DEFAULT_BATCH: Final = 64
SUCCESS_MARGIN: Final = THROW_SUCCESS_MARGIN
ERROR_MARGIN: Final = THROW_ERROR_MARGIN


def kind_table(policy: Policy, config: Level0Config, seed: int, kind: str) -> Table:
    """The numbers of each of `config.batch` throws of one thrown kind and geometry
    (`mapgen.sim.curriculum.THROW_KINDS`). The same `seed` gives every policy the same throws."""
    grenade, geometry = kind.split("_")
    geometries = np.full(config.batch, GEOMETRIES.index(geometry), np.int64)
    grenades = np.full(config.batch, GRENADES.index(grenade), np.int64)
    episode = grenadeenv.reset(seed, config, geometries, grenades)
    outcome = grenadeenv.throw(episode, policy(episode, seed), config)
    numbers = {"success": outcome.success, "error": outcome.error, "dwell": outcome.dwell, "return": outcome.reward}
    return {name: np.asarray(value, np.float64) for name, value in numbers.items()}, {}


def exam_table(policy: Policy, config: Level0Config, seed: int) -> Table:
    """The throws of every kind in one table, each kind a group of it."""
    return joined({kind: kind_table(policy, config, seed, kind) for kind in THROW_KINDS})


def kind_scores(policy: Policy, config: Level0Config, seed: int, kind: str) -> dict[str, float]:
    """The means of `kind_table`."""
    return {name: float(np.mean(value)) for name, value in kind_table(policy, config, seed, kind)[0].items()}


def _scores(policy: Policy, config: Level0Config, seed: int) -> dict[str, dict[str, float]]:
    return {k: kind_scores(policy, config, seed, k) for k in THROW_KINDS}


def _rules(results: dict[str, Any]) -> dict[str, Any]:
    policy, bench, warm = results["policy"], results["benchmark"], results["warm_start"]
    near = {
        g: bool(
            policy[g]["success"] >= bench[g]["success"] - SUCCESS_MARGIN
            and policy[g]["error"] <= bench[g]["error"] + ERROR_MARGIN
        )
        for g in THROW_KINDS
    }
    beats = {g: bool(policy[g]["return"] > warm[g]["return"]) for g in THROW_KINDS}
    conflicts = {name: bool(r["passed"]) for name, r in results["conflicts"].items()}
    return {"near_benchmark": near, "beats_warm_start": beats, "conflict_checks": conflicts}


def run(
    policy: Policy,
    *,
    benchmark: Policy,
    warm_start: Policy,
    training: Level0Config | None = None,
    batch: int = DEFAULT_BATCH,
    seed: int = EXAM_SEED,
    level0: Level0 = scripted_level0,
) -> dict[str, Any]:
    """Throw `policy` at every geometry of the hold-out maps against the frozen `benchmark` and the warm start, and
    play `level0` (the scripted one by default) through the throw, reload and draw-time checks."""
    if batch < 1:
        raise ExamError("batch must be at least 1")
    config = replace(training or Level0Config(), batch=batch, holdout=True, low_light_strength=EXAM_LIGHT)
    results = {
        "policy": _scores(policy, config, seed),
        "benchmark": _scores(benchmark, config, seed),
        "warm_start": _scores(warm_start, config, seed),
        "conflicts": grenadeconflicts.check(level0),
    }
    rules = _rules(results)
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "stage": "level0-5-grenades",
        "seed": seed,
        "batch": batch,
        "kinds": list(THROW_KINDS),
        "rules": {
            "success_margin": SUCCESS_MARGIN,
            "error_margin_units": ERROR_MARGIN,
            "success_radius_units": dict(zip(GRENADES, SUCCESS_RADII, strict=True)),
            "draw_seconds_interim": DRAW_SECONDS,
        },
        "results": results,
        **rules,
        "passed": all(all(v.values()) for v in rules.values()),
    }


def write(report: dict[str, Any], run_dir: Path) -> Path:
    """Write the exam results into the run folder."""
    path = run_dir / RESULTS_NAME
    path.write_bytes(dumps(report))
    return path


__all__ = ["RESULTS_NAME", "SCHEMA_NAME", "SCHEMA_VERSION", "exam_table", "kind_scores", "kind_table", "run", "write"]
