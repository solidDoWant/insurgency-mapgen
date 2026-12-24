"""The level-0 exam: fixed scripted benchmarks that say whether the stage shows learning.

Any policy with the environment's signature (`policy(obs, key) -> action`) can sit the exam: the
scripted controller, the warm-start checkpoint or a trained checkpoint. The exam plays the hold-out
micro-maps only (or, when the training configuration has region sources, regions of the held-out stock
maps that span some height, with targets above and below the bot), with the feature switches of the
stage's training (`Level0Config.stage`), at four skill settings: low, mid and high pin every knob to
the worst end, the middle and the best end of its training range, and mixed samples the whole range per
agent. Each setting is scored on the hit rate (on moving targets, counting only the steps after the
agent's reaction time) and the mean path-following error.

The stage shows learning when, at every setting, the policy beats the warm-start checkpoint and is at
least as good as the frozen scripted benchmark on both measures; its results are monotone (higher
skill does at least as well as lower skill, from low to mid to high); and the inference benchmark of
`mapgen.sim.inferbench` found p99 per tick under the budget. Every seed and map is fixed, so the
same policy gives the same bytes. The progress card line is written in plain words for the dashboard.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax

from mapgen.analyze.output import dumps
from mapgen.sim import habits, level0env
from mapgen.sim.inferbench import DEFAULT_BUDGET_MS
from mapgen.sim.level0env import MIN_SIGHT_SHARE, Level0Config, Policy, rollout, scores
from mapgen.sim.settings import EXAM_LIGHT

SCHEMA_NAME: Final = "level0_exam"
SCHEMA_VERSION: Final = 2
RESULTS_NAME: Final = "level0_exam.json"
# Skill settings in order from the lowest to the highest skill, then the mixed one.
ORDERED_SETTINGS: Final = ("low", "mid", "high")
SETTINGS: Final = (*ORDERED_SETTINGS, "mixed")
EXAM_SEED: Final = 20260
DEFAULT_BATCH: Final = 64
# On regions of the held-out stock maps, each region spans at least this much height, and the target
# stands above or below the bot when the region allows it.
EXAM_HEIGHT_SPAN: Final = 64.0


class ExamError(ValueError):
    """An exam that cannot run as asked."""


# How far each fixed setting is from the worst end of every knob to its best end.
SKILL_OF: Final = {"low": 0.0, "mid": 0.5, "high": 1.0}


def pinned(name: str, setting: str, low: float, high: float) -> tuple[float, float]:
    """The range of the knob `name` at a fixed skill `setting`: its one value (`mapgen.sim.habits.at`). Lower is
    better for every knob of `level0env.KNOBS`."""
    if name in level0env.KNOBS:
        value = {"low": high, "mid": (low + high) / 2.0, "high": low}[setting]
    else:
        value = habits.at(name, SKILL_OF[setting], low, high)
    return value, value


def exam_config(training: Level0Config, setting: str, batch: int = DEFAULT_BATCH) -> Level0Config:
    """The configuration of one skill setting: the training configuration on the hold-out maps.

    A low skill takes the worst value of each knob's range, a high skill the best (`pinned`).
    """
    if setting not in SETTINGS:
        raise ExamError(f"setting must be one of {list(SETTINGS)}, not {setting!r}")
    ranges, skills = dict(training.knob_ranges), dict(training.skill_ranges)
    if setting != "mixed":
        ranges, skills = (
            {name: pinned(name, setting, lo, hi) for name, (lo, hi) in given.items()} for given in (ranges, skills)
        )
    config = replace(
        training,
        holdout=True,
        draw_server_values=False,
        batch=batch,
        knob_ranges=ranges,
        skill_ranges=skills,
        min_sight_share=MIN_SIGHT_SHARE,
        low_light_strength=EXAM_LIGHT,
        # A graded exam plays one gun in each episode.
        switch_share=0.0,
    )
    if config.region_sources is not None:
        config = replace(config, vertical_targets=True, min_height_span=max(config.min_height_span, EXAM_HEIGHT_SPAN))
    return config


def _play(policy: Policy, config: Level0Config, seed: int) -> dict[str, float]:
    return scores(rollout(jax.random.key(seed), config, policy), config.dt)


def _scores(policy: Policy, training: Level0Config, batch: int, seed: int) -> dict[str, dict[str, float]]:
    return {s: _play(policy, exam_config(training, s, batch), seed) for s in SETTINGS}


def _monotone(results: dict[str, dict[str, float]]) -> bool:
    hits = [results[s]["hit_rate"] for s in ORDERED_SETTINGS]
    errors = [results[s]["path_error"] for s in ORDERED_SETTINGS]
    return all(a <= b for a, b in itertools.pairwise(hits)) and all(a >= b for a, b in itertools.pairwise(errors))


def _beats(policy: dict[str, float], other: dict[str, float], *, strictly: bool) -> bool:
    if strictly:
        return policy["hit_rate"] > other["hit_rate"] and policy["path_error"] < other["path_error"]
    return policy["hit_rate"] >= other["hit_rate"] and policy["path_error"] <= other["path_error"]


def _percent(value: float) -> int:
    return round(100.0 * value)


def card_lines(report: dict[str, Any]) -> list[str]:
    """The progress card lines for the exam: plain words, one for aim and one for movement."""
    mixed = report["results"]["policy"]["mixed"]
    before = report["results"]["warm_start"]["mixed"]
    verdict = "passed" if report["passed"] else "not passed"
    return [
        f"aim: hits {_percent(mixed['hit_rate'])}% of moving targets at human reaction times, "
        f"was {_percent(before['hit_rate'])}%",
        f"movement: stays {mixed['path_error']:.0f} units from the route, was {before['path_error']:.0f} units",
        f"exam {verdict}",
    ]


def run(
    policy: Policy,
    *,
    benchmark: Policy,
    warm_start: Policy,
    inference_p99_ms: float,
    training: Level0Config | None = None,
    batch: int = DEFAULT_BATCH,
    seed: int = EXAM_SEED,
    budget_ms: float = DEFAULT_BUDGET_MS,
) -> dict[str, Any]:
    """Sit `policy` at every skill setting against the frozen `benchmark` and the `warm_start` policy.

    `inference_p99_ms` is p99 per tick from the inference benchmark of the checkpoint under test.
    """
    if batch < 1:
        raise ExamError("batch must be at least 1")
    if not math.isfinite(inference_p99_ms) or inference_p99_ms < 0.0:
        raise ExamError("inference_p99_ms must be a finite time of at least 0")
    training = training or Level0Config()
    results = {
        "policy": _scores(policy, training, batch, seed),
        "benchmark": _scores(benchmark, training, batch, seed),
        "warm_start": _scores(warm_start, training, batch, seed),
    }
    beats_warm_start = {s: _beats(results["policy"][s], results["warm_start"][s], strictly=True) for s in SETTINGS}
    meets_benchmark = {s: _beats(results["policy"][s], results["benchmark"][s], strictly=False) for s in SETTINGS}
    monotone = _monotone(results["policy"])
    within_budget = inference_p99_ms < budget_ms
    maps = sorted(m.name for m in exam_config(training, "mixed", batch).maps())
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "stage": training.stage.name,
        "seed": seed,
        "batch": batch,
        "maps": maps,
        "settings": list(SETTINGS),
        "results": results,
        "beats_warm_start": beats_warm_start,
        "meets_benchmark": meets_benchmark,
        "monotone": monotone,
        "inference": {"p99_ms": inference_p99_ms, "budget_ms": budget_ms, "within_budget": within_budget},
        "passed": all(beats_warm_start.values()) and all(meets_benchmark.values()) and monotone and within_budget,
    }


def report_bytes(report: dict[str, Any]) -> bytes:
    return dumps(report)


def write(report: dict[str, Any], run_dir: Path) -> Path:
    """Write the exam results into the run folder."""
    path = run_dir / RESULTS_NAME
    path.write_bytes(report_bytes(report))
    return path


__all__ = [
    "ORDERED_SETTINGS",
    "RESULTS_NAME",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "SETTINGS",
    "ExamError",
    "card_lines",
    "exam_config",
    "pinned",
    "report_bytes",
    "run",
    "write",
]
