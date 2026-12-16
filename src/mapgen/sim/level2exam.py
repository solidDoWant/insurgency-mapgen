"""The level-2 exam: fixed scripted benchmarks that say whether the team commander shows learning.

Any commander policy (`mapgen.sim.level2env.CommanderPolicy`) can sit the exam: the scripted commander, an
initialized policy or a trained one. The exam plays the given hold-out maps, with the feature switches of
the stage's training, against the fixed defender benchmark: the scripted layered defenders at mid skill.
Every cell of the exam is a set of rounds with pinned inputs (`mapgen.sim.level2env.Episode`), the same for
the policy under test and for the scripted benchmark commander:

- **Cross cells.** Commander tier (weak, mid, strong: each knob at its worst end, its middle and its best end
  of the training range) crossed with the attackers' skill (low, mid, high: every bot at that skill; mixed:
  each bot at a random level).
- **Sweep cells.** At the strong tier and mid skill, each numeric server setting at the low end, the centre and
  the high end of its range, and each switch on and off.

A cell is scored on objective success: the share of the map's objectives the attackers take, averaged over
the rounds (and the share of rounds the attackers win). A stage with no objective is scored on the lives
ratio instead: the enemy lives the attackers took divided by the own lives they lost.
Nothing here names a tactic. How the commander plays is reported on the dashboard as information, and no
pass depends on it.

The stage shows learning when all of these hold (`pass_rules` lists them with the numbers):

- the mean objective success over the cross cells beats the scripted benchmark's by `BENCHMARK_MARGIN`;
- no cross cell falls more than `CELL_SLACK` under the benchmark's;
- the results are monotone: higher bot skill and a stronger commander tier do at least as well, each within
  `MONOTONE_SLACK` (rounds are few, so a tie that noise breaks is not a failure);
- at each end of each setting's range and with each switch either way, the success stays at least
  `SWEEP_FLOOR` of the success at the centre (no collapse);
- the inference benchmark of `mapgen.sim.inferbench` found p99 per tick under the budget.

Every seed and map is fixed, so the same commander gives the same bytes.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim.examcache import ScriptedReference, context_digest
from mapgen.sim.inferbench import DEFAULT_BUDGET_MS
from mapgen.sim.level2deaths import DeathLog
from mapgen.sim.level2env import (
    KNOB_NAMES,
    KNOB_RANGES,
    LEVEL2_STAGES,
    CommanderKnobs,
    CommanderPolicy,
    Episode,
    Level2Config,
    Level2Env,
    scripted_commander,
)
from mapgen.sim.map import SimMap
from mapgen.sim.settings import SETTING_RANGES, SETTING_SWITCHES, GameSettings

SCHEMA_NAME: Final = "level2_exam"
SCHEMA_VERSION: Final = 1
RESULTS_NAME: Final = "level2_exam.json"
EXAM_SEED: Final = 20262
DEFAULT_ROUNDS: Final = 8
DEFAULT_SECONDS: Final = 240.0
TIERS: Final = ("weak", "mid", "strong")
SKILLS: Final = ("low", "mid", "high")
CROSS_SKILLS: Final = (*SKILLS, "mixed")
# The skill of the fixed defender benchmark.
DEFENDER_SKILL: Final = 0.5
SKILL_LEVEL: Final = {"low": 0.0, "mid": 0.5, "high": 1.0}
# The knobs where a higher value is the stronger commander; every other knob is better lower.
_HIGHER_IS_STRONGER: Final = ("history", "adapts", "max_groups", "sync", "routes_considered")
_WHOLE: Final = ("max_groups", "routes_considered", "adapts", "sync")
# The numeric settings the exam sweeps, and the switches.
SWEEP_NUMERIC: Final = (
    "capture_time",
    "counterattack_delay",
    "counterattack_duration",
    "wave_count_attackers",
    "wave_count_defenders",
)
BENCHMARK_MARGIN: Final = 0.05
CELL_SLACK: Final = 0.15
MONOTONE_SLACK: Final = 0.1
SWEEP_FLOOR: Final = 0.5


class ExamError(ValueError):
    """An exam that cannot run as asked."""


def tier_knobs(tier: str, ranges: Mapping[str, tuple[float, float]] = KNOB_RANGES) -> CommanderKnobs:
    """The commander knobs of a tier: each at its worst end, its middle or its best end of the range."""
    if tier not in TIERS:
        raise ExamError(f"tier must be one of {list(TIERS)}, not {tier!r}")
    values: dict[str, float] = {}
    for name in KNOB_NAMES:
        low, high = ranges[name]
        strong, weak = (high, low) if name in _HIGHER_IS_STRONGER else (low, high)
        value = {"weak": weak, "mid": (low + high) / 2.0, "strong": strong}[tier]
        values[name] = float(round(value)) if name in _WHOLE else value
    return CommanderKnobs(**values)


def _skills(skill: str, config: Level2Config, seed: int) -> tuple[float, ...]:
    if skill == "mixed":
        rng = np.random.default_rng(np.random.SeedSequence([seed, 5]))
        levels = [float(v) for v in rng.choice([0.0, 0.5, 1.0], size=config.attackers)]
    else:
        levels = [SKILL_LEVEL[skill]] * config.attackers
    return (*levels, *([DEFENDER_SKILL] * config.defenders))


def centre_settings(base: GameSettings) -> GameSettings:
    """`base` with every modelled numeric setting at the centre of its range and the switches off."""
    kinds = {f: type(getattr(base, f)) for f in SETTING_RANGES}
    values: dict[str, Any] = {n: kinds[n](r.centre) for n, r in SETTING_RANGES.items()}
    values |= {n: False for n in SETTING_SWITCHES if n != "counterattack_disable"}
    return replace(base, **values)


def cells(config: Level2Config) -> dict[str, tuple[str, str, GameSettings]]:
    """Every cell of the exam, by name in a fixed order: its commander tier, bot skill and server settings."""
    centre = centre_settings(config.settings)
    out: dict[str, tuple[str, str, GameSettings]] = {}
    for tier, skill in itertools.product(TIERS, CROSS_SKILLS):
        out[f"cross/{tier}/{skill}"] = (tier, skill, centre)
    for name in SWEEP_NUMERIC:
        r = SETTING_RANGES[name]
        kind = type(getattr(centre, name))
        for end, value in (("low", r.low), ("centre", r.centre), ("high", r.high)):
            out[f"sweep/{name}/{end}"] = ("strong", "mid", replace(centre, **{name: kind(value)}))
    for name in SETTING_SWITCHES:
        for state in (False, True):
            out[f"sweep/{name}/{'on' if state else 'off'}"] = ("strong", "mid", replace(centre, **{name: state}))  # type: ignore[arg-type]
    return out


def _episode(config: Level2Config, tier: str, skill: str, settings: GameSettings, seed: int) -> Episode:
    return Episode(f"{skill}_attackers", _skills(skill, config, seed), settings, tier_knobs(tier, config.knob_ranges))


def play_cell(
    sim_map: SimMap,
    config: Level2Config,
    commander: CommanderPolicy,
    cell: tuple[str, str, GameSettings],
    seed: int,
    *,
    deaths: DeathLog | None = None,
) -> dict[str, float]:
    """One cell on one map: the objective success and the win rate over the rounds. With `deaths`, the cell's
    own deaths, sighting events and objective times go into that log."""
    tier, skill, settings = cell
    env = Level2Env(sim_map, config, seed, episode=_episode(config, tier, skill, settings, seed))
    limit = math.inf if config.time_limit is None else config.time_limit
    taken = lost = 0.0
    rounds = deaths.start_cell(config.rounds) if deaths is not None else []
    while not env.done and env.time < limit - 1e-6:
        before = np.asarray(env.batch.state["stages_done"]).copy()
        env.step(commander)
        credit = env.member_credit()
        if deaths is not None:
            deaths.observe(env, rounds, credit.lost, before)
        taken += float(np.sum(credit.kills[:, : config.attackers]))
        lost += float(np.sum(credit.lost[:, : config.attackers]))
    if env._objectives == 0:
        # A stage with no objective is scored on the lives ratio: enemy lives taken per own life lost.
        ratio = taken / max(lost, 1.0)
        return {"objective_success": 0.0, "win_rate": 0.0, "lives_ratio": ratio, "measure": ratio}
    done = np.asarray(env.batch.state["stages_done"], np.float64)
    success = float(np.mean(done / env._objectives))
    return {
        "objective_success": success,
        "win_rate": float(np.mean(done >= env._objectives)),
        "lives_ratio": taken / max(lost, 1.0),
        "measure": success,
    }


def _results(
    commander_for: Any, maps: Mapping[str, SimMap], config: Level2Config, seed: int, deaths: DeathLog | None = None
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name, cell in cells(config).items():
        per_map = [play_cell(maps[m], config, commander_for(maps[m]), cell, seed, deaths=deaths) for m in sorted(maps)]
        out[name] = {
            k: float(np.mean([p[k] for p in per_map]))
            for k in ("objective_success", "win_rate", "lives_ratio", "measure")
        }
    return out


def _success(results: dict[str, dict[str, float]], name: str) -> float:
    """The cell's measure: the objective success, or the lives ratio on a stage with no objective."""
    cell = results[name]
    return cell["measure"] if "measure" in cell else cell["objective_success"]


def pass_rules(
    policy: dict[str, dict[str, float]],
    benchmark: dict[str, dict[str, float]],
    inference_p99_ms: float,
    budget_ms: float,
) -> dict[str, bool]:
    """Each numeric pass rule of the exam and whether it holds."""
    cross = [n for n in policy if n.startswith("cross/")]
    mean_policy = float(np.mean([_success(policy, n) for n in cross]))
    mean_bench = float(np.mean([_success(benchmark, n) for n in cross]))
    no_cell_worse = all(_success(policy, n) >= _success(benchmark, n) - CELL_SLACK for n in cross)
    by_skill = all(
        _success(policy, f"cross/{t}/{a}") <= _success(policy, f"cross/{t}/{b}") + MONOTONE_SLACK
        for t in TIERS
        for a, b in itertools.pairwise(SKILLS)
    )
    by_tier = all(
        _success(policy, f"cross/{a}/{s}") <= _success(policy, f"cross/{b}/{s}") + MONOTONE_SLACK
        for s in CROSS_SKILLS
        for a, b in itertools.pairwise(TIERS)
    )
    # Each sweep is judged against its own centre; a switch is judged against the stage's usual state, the
    # best of its two.
    no_collapse = True
    for n in policy:
        if not n.startswith("sweep/"):
            continue
        group = n.rsplit("/", 1)[0]
        ends = [_success(policy, m) for m in policy if m.startswith(group + "/")]
        reference = _success(policy, group + "/centre") if group + "/centre" in policy else max(ends)
        no_collapse &= _success(policy, n) >= SWEEP_FLOOR * reference
    return {
        "beats_benchmark": mean_policy >= mean_bench + BENCHMARK_MARGIN - 1e-9,
        "no_cell_worse_than_benchmark": no_cell_worse,
        "monotone_in_skill": by_skill,
        "monotone_in_commander_tier": by_tier,
        "no_collapse_across_settings": no_collapse,
        "within_inference_budget": inference_p99_ms < budget_ms,
    }


def _percent(value: float) -> int:
    return round(100.0 * value)


def card_lines(report: dict[str, Any]) -> list[str]:
    """The progress card lines for the exam, in plain words."""
    mean = mean_cross(report["results"]["policy"])
    before = mean_cross(report["results"]["benchmark"])
    verdict = "passed" if report["passed"] else "not passed"
    return [
        f"objectives: takes {_percent(mean)}% of the objectives against fixed defenders, "
        f"the scripted commander {_percent(before)}%",
        f"exam {verdict}",
    ]


def mean_cross(results: dict[str, dict[str, float]]) -> float:
    return float(np.mean([_success(results, n) for n in results if n.startswith("cross/")]))


def run(
    policy: CommanderPolicy | None,
    *,
    policy_for: Callable[[SimMap], CommanderPolicy] | None = None,
    maps: Mapping[str, SimMap],
    inference_p99_ms: float,
    stage_index: int = 2,
    rounds: int = DEFAULT_ROUNDS,
    seconds: float = DEFAULT_SECONDS,
    seed: int = EXAM_SEED,
    budget_ms: float = DEFAULT_BUDGET_MS,
    config: Level2Config | None = None,
    benchmark: Callable[[SimMap], CommanderPolicy] | None = None,
    reference: ScriptedReference | None = None,
) -> dict[str, Any]:
    """Sit `policy` on every cell of the hold-out `maps` and compare it with the benchmark commander.

    The benchmark builds its commander for each map; by default it is the scripted commander, giving orders in
    the config's encoding (`Level2Config.contract`).

    A policy that reads map tables (a learned commander) is given as `policy_for`, which builds it for each map.

    With a `reference`, the default scripted benchmark's results are kept on it, keyed by the maps, rounds,
    seconds, seed and config, so a later exam of the same setup plays no benchmark cell.

    `inference_p99_ms` is p99 per tick from the inference benchmark of the checkpoint under test.
    """
    if not maps:
        raise ExamError("the exam needs at least one hold-out map")
    if (policy is None) == (policy_for is None):
        raise ExamError("give the exam a policy or a policy_for, not both and not neither")
    build = policy_for if policy_for is not None else (lambda _m: policy)
    if not math.isfinite(inference_p99_ms) or inference_p99_ms < 0.0:
        raise ExamError("inference_p99_ms must be a finite time of at least 0")
    config = replace(config or Level2Config(stage=LEVEL2_STAGES[stage_index]), rounds=rounds, time_limit=seconds)
    default_benchmark = benchmark is None
    if benchmark is None:
        benchmark = functools.partial(scripted_commander, contract=config.contract)
    # The diagnostic needs the sighting events, so it runs only under the level contract.
    deaths = DeathLog() if config.contract else None

    def play_benchmark() -> dict[str, Any]:
        return _results(functools.cache(benchmark), maps, config, seed)

    key = context_digest(sorted(maps), rounds, seconds, seed, config) if default_benchmark else None
    scored = play_benchmark() if reference is None or key is None else reference.get(key, play_benchmark)
    results = {"policy": _results(build, maps, config, seed, deaths), "benchmark": scored}
    rules = pass_rules(results["policy"], results["benchmark"], inference_p99_ms, budget_ms)
    report: dict[str, Any] = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "stage": config.stage.name,
        "seed": seed,
        "rounds": rounds,
        "seconds": seconds,
        "maps": sorted(maps),
        "cells": {n: {"tier": t, "skill": s} for n, (t, s, _g) in cells(config).items()},
        "results": results,
        "rules": rules,
        "inference": {
            "p99_ms": inference_p99_ms,
            "budget_ms": budget_ms,
            "within_budget": rules["within_inference_budget"],
        },
        "passed": all(rules.values()),
    }
    if deaths is not None:
        report["deaths"] = deaths.classify()
    return report


def report_bytes(report: dict[str, Any]) -> bytes:
    return dumps(report)


def write(report: dict[str, Any], run_dir: Path) -> Path:
    """Write the exam results into the run folder (`exams/` is the dashboard's input)."""
    path = run_dir / "exams" / RESULTS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(report_bytes(report))
    return path


__all__ = [
    "RESULTS_NAME",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "ExamError",
    "card_lines",
    "cells",
    "mean_cross",
    "pass_rules",
    "report_bytes",
    "run",
    "tier_knobs",
    "write",
]


DEFEND_SCHEMA_NAME: Final = "level2_defend_exam"
DEFEND_RESULTS_NAME: Final = "level2_defend_exam.json"
# The defenders pass when the objectives the attackers take fall to this share of the scripted defenders'.
DEFEND_MARGIN: Final = 0.9


def play_defend_cell(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level2Config,
    defenders: CommanderPolicy,
    attackers: CommanderPolicy,
    cell: tuple[str, str, GameSettings],
    seed: int,
) -> float:
    """One cell on one map: the share of the objectives the scripted attackers take against `defenders`."""
    tier, skill, settings = cell
    config = replace(config, learner="defend", opponent_commanded=True)
    env = Level2Env(sim_map, config, seed, episode=_episode(config, tier, skill, settings, seed))
    limit = math.inf if config.time_limit is None else config.time_limit
    while not env.done and env.time < limit - 1e-6:
        env.step(defenders, attackers)
    if env._objectives == 0:
        raise ExamError(f"stage {config.stage.name!r} has no objective on map {sim_map.map_name!r} to score")
    return float(np.mean(np.asarray(env.batch.state["stages_done"], np.float64) / env._objectives))


def run_defend(
    policy_for: Callable[[SimMap], CommanderPolicy],
    benchmark_for: Callable[[SimMap], CommanderPolicy],
    attackers_for: Callable[[SimMap], CommanderPolicy],
    *,
    maps: Mapping[str, SimMap],
    stage_index: int = 2,
    rounds: int = DEFAULT_ROUNDS,
    seconds: float = DEFAULT_SECONDS,
    seed: int = EXAM_SEED,
    config: Level2Config | None = None,
) -> dict[str, Any]:
    """The defend exam: the objectives the scripted attackers take per round against the policy's defenders
    and against the scripted defenders, on the cross cells of the hold-out maps. Lower is better."""
    if not maps:
        raise ExamError("the exam needs at least one hold-out map")
    config = replace(config or Level2Config(stage=LEVEL2_STAGES[stage_index]), rounds=rounds, time_limit=seconds)
    cross = {n: c for n, c in cells(config).items() if n.startswith("cross/")}
    results: dict[str, dict[str, float]] = {"policy": {}, "benchmark": {}}
    for name, cell in cross.items():
        for who, build in (("policy", policy_for), ("benchmark", benchmark_for)):
            taken = [
                play_defend_cell(maps[m], config, build(maps[m]), attackers_for(maps[m]), cell, seed)
                for m in sorted(maps)
            ]
            results[who][name] = float(np.mean(taken))
    policy = float(np.mean(list(results["policy"].values())))
    benchmark = float(np.mean(list(results["benchmark"].values())))
    passed = policy <= DEFEND_MARGIN * benchmark + 1e-9
    return {
        "schema": DEFEND_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "stage": config.stage.name,
        "seed": seed,
        "rounds": rounds,
        "seconds": seconds,
        "maps": sorted(maps),
        "results": results,
        "mean": {"policy": policy, "benchmark": benchmark},
        "rules": {"defends_better_than_benchmark": passed},
        "passed": passed,
    }


def write_defend(report: dict[str, Any], run_dir: Path) -> Path:
    path = run_dir / "exams" / DEFEND_RESULTS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(report_bytes(report))
    return path
