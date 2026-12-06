"""The exam of the grenade sub-stage of level 0: throws of each geometry on the hold-out maps.

A policy throws one frag at each episode of `mapgen.sim.grenadeenv` (open, over cover, around cover) and the exam
reports, for each geometry, the share of throws that go off within `SUCCESS_RADIUS` of the target, the mean
distance of the blast to the target (units), the mean seconds the grenade lay on the ground before it went off
and the mean return. The stage passes when all of these hold:

- for every geometry, the success rate is no more than `SUCCESS_MARGIN` below the scripted benchmark's;
- for every geometry, the landing error is at most `ERROR_MARGIN` units above the benchmark's;
- for every geometry, the seconds on the ground are at most `DWELL_MARGIN` above the benchmark's;
- for every geometry, the return beats the warm start's.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import grenadeenv
from mapgen.sim.curriculum import THROW_DWELL_MARGIN, THROW_ERROR_MARGIN, THROW_SUCCESS_MARGIN
from mapgen.sim.grenadeenv import GEOMETRIES, SUCCESS_RADIUS, Policy
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0exam import ExamError

SCHEMA_NAME: Final = "grenade_exam"
SCHEMA_VERSION: Final = 1
RESULTS_NAME: Final = "grenade_exam.json"
EXAM_SEED: Final = 20263
DEFAULT_BATCH: Final = 64
SUCCESS_MARGIN: Final = THROW_SUCCESS_MARGIN
ERROR_MARGIN: Final = THROW_ERROR_MARGIN
DWELL_MARGIN: Final = THROW_DWELL_MARGIN


def geometry_scores(policy: Policy, config: Level0Config, seed: int, geometry: str) -> dict[str, float]:
    """The scores of `config.batch` throws of one geometry."""
    k_reset, k_policy = jax.random.split(jax.random.key(seed))
    kinds = jnp.full(config.batch, GEOMETRIES.index(geometry), jnp.int32)
    episode = grenadeenv.reset(k_reset, config, kinds)
    outcome = grenadeenv.throw(episode, policy(episode, k_policy))
    return {
        "success": float(np.mean(np.asarray(outcome.success))),
        "error": float(np.mean(np.asarray(outcome.error))),
        "dwell": float(np.mean(np.asarray(outcome.dwell))),
        "return": float(np.mean(np.asarray(outcome.reward))),
    }


def _scores(policy: Policy, config: Level0Config, seed: int) -> dict[str, dict[str, float]]:
    return {g: geometry_scores(policy, config, seed, g) for g in GEOMETRIES}


def _rules(results: dict[str, Any]) -> dict[str, Any]:
    policy, bench, warm = results["policy"], results["benchmark"], results["warm_start"]
    near = {
        g: bool(
            policy[g]["success"] >= bench[g]["success"] - SUCCESS_MARGIN
            and policy[g]["error"] <= bench[g]["error"] + ERROR_MARGIN
            and policy[g]["dwell"] <= bench[g]["dwell"] + DWELL_MARGIN
        )
        for g in GEOMETRIES
    }
    beats = {g: bool(policy[g]["return"] > warm[g]["return"]) for g in GEOMETRIES}
    return {"near_benchmark": near, "beats_warm_start": beats}


def run(
    policy: Policy,
    *,
    benchmark: Policy,
    warm_start: Policy,
    training: Level0Config | None = None,
    batch: int = DEFAULT_BATCH,
    seed: int = EXAM_SEED,
) -> dict[str, Any]:
    """Throw `policy` at every geometry of the hold-out maps against the frozen `benchmark` and the warm start."""
    if batch < 1:
        raise ExamError("batch must be at least 1")
    config = replace(training or Level0Config(), batch=batch, holdout=True)
    results = {
        "policy": _scores(policy, config, seed),
        "benchmark": _scores(benchmark, config, seed),
        "warm_start": _scores(warm_start, config, seed),
    }
    rules = _rules(results)
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "stage": "level0-5-grenades",
        "seed": seed,
        "batch": batch,
        "geometries": list(GEOMETRIES),
        "rules": {
            "success_margin": SUCCESS_MARGIN,
            "error_margin_units": ERROR_MARGIN,
            "dwell_margin_seconds": DWELL_MARGIN,
            "success_radius_units": SUCCESS_RADIUS,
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


__all__ = ["RESULTS_NAME", "SCHEMA_NAME", "SCHEMA_VERSION", "geometry_scores", "run", "write"]
