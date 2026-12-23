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
- it beats the scripted benchmark's by the same margin against the game's stock bots with our servers' settings (the
  same cell with the game's own settings is reported, and is no rule);
- no cross cell falls more than `CELL_SLACK` under the benchmark's;
- the results are monotone: higher bot skill and a stronger commander tier do at least as well, each within
  `MONOTONE_SLACK` (rounds are few, so a tie that noise breaks is not a failure);
- at each end of each setting's range and with each switch either way, the success stays at least
  `SWEEP_FLOOR` of the success at the centre (no collapse);
- the inference benchmark of `mapgen.sim.inferbench` found p99 per tick under the budget.

In the stage where the commander chooses kits, the `kits/` cells play its own kits, and the `drawn/` cells play the same
rounds with drawn kits. The report gives the difference at each number of supply points (`kits`), and how long the team
played a cache stage with no explosive that destroys a cache. No rule reads them.

Every seed and map is fixed, so the same commander gives the same bytes.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import math
import multiprocessing
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Any, Final, cast

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import sprinklers, startup
from mapgen.sim.cacheattack import CACHE_KINDS
from mapgen.sim.examcache import ScriptedReference, context_digest
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.inferbench import DEFAULT_BUDGET_MS
from mapgen.sim.jaxbatch import IGNORED_GOALS
from mapgen.sim.jaxstock import SettingsChoice
from mapgen.sim.kit_draw import EXAM_BUDGETS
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
from mapgen.sim.sight import require_walls
from mapgen.workerpool import worker_pool

SCHEMA_NAME: Final = "level2_exam"
SCHEMA_VERSION: Final = 2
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
)
# The cells with other kits: one for each budget of `kit_draw.EXAM_BUDGETS`. No pass rule reads them. Every other cell
# plays the budget that checkpoint gives a player.
KITS_PREFIX: Final = "kits/"
# The same cells for a commander that chooses kits, with drawn kits in place of its own.
DRAWN_PREFIX: Final = "drawn/"
EXAM_BUDGET: Final = max(EXAM_BUDGETS)
BENCHMARK_MARGIN: Final = 0.05
CELL_SLACK: Final = 0.15
MONOTONE_SLACK: Final = 0.1
SWEEP_FLOOR: Final = 0.5


# The cells against the stock bots: this and the set of their settings.
STOCK_CELL: Final = "stock/"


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
            out[f"sweep/{name}/{'on' if state else 'off'}"] = ("strong", "mid", replace(centre, **{name: state}))
    # The stock bots with our servers' settings, and beside it with the game's own.
    out |= {f"{STOCK_CELL}{settings}": ("mid", "mid", centre) for settings in ("server", "default")}
    if config.drawn_kits:
        out |= {f"{KITS_PREFIX}{points}": ("strong", "mid", centre) for points in EXAM_BUDGETS}
    if config.choose_kits:
        out |= {f"{DRAWN_PREFIX}{points}": ("strong", "mid", centre) for points in EXAM_BUDGETS}
    return out


def cell_config(config: Level2Config, name: str) -> Level2Config:
    """The environment of a cell: `config`, with drawn kits at the cell's supply points, and with the stock bots as the
    defenders in the cells named after them. Those bots keep the kits that the server gives them."""
    if config.drawn_kits:
        points = int(name.rpartition("/")[2]) if name.startswith((KITS_PREFIX, DRAWN_PREFIX)) else EXAM_BUDGET
        config = replace(config, kit_budget=points)
    if name.startswith(DRAWN_PREFIX):
        config = replace(config, choose_kits=False)
    if not name.startswith(STOCK_CELL):
        return config
    settings = cast(SettingsChoice, name.removeprefix(STOCK_CELL))
    return replace(config, learner="attack", opponent_commanded=False, stock_defenders=True, stock_settings=settings)


def _episode(config: Level2Config, tier: str, skill: str, settings: GameSettings, seed: int) -> Episode:
    return Episode(f"{skill}_attackers", _skills(skill, config, seed), settings, tier_knobs(tier, config.knob_ranges))


class _CacheKits:
    """How long the attackers played a stage with a cache while no living bot of theirs wore a kit with an explosive
    that destroys one. The kit counts, not what is left of it: a resupply fills it."""

    def __init__(self, env: Level2Env) -> None:
        self.env, self.seconds, self.without = env, 0, 0
        on = [i in CACHE_KINDS and kind in env.explosives.kinds() for i, kind in enumerate(ALL_KINDS)]
        self.kinds = np.flatnonzero(on)

    def look(self) -> None:
        env, state = self.env, self.env.batch.state
        if env.kits is None:
            return
        stage = np.clip(np.asarray(state["stage"]), 0, len(env._is_cache) - 1)
        plays = env._is_cache[stage] & ~np.asarray(state["round_over"])
        p = slice(None, env.config.attackers)
        carried = (
            np.asarray(state["kit_explosives"])[:, p]
            if env.config.choose_kits  # a chosen kit is no row of the table
            else env.kits.explosives[np.asarray(state["kit_row"])[:, p]]
        )
        worn = carried[..., self.kinds].sum(-1) > 0
        has = (worn & np.asarray(state["alive"])[:, p]).any(1)
        self.seconds += int(plays.sum())
        self.without += int((plays & ~has).sum())

    def result(self) -> dict[str, float]:
        """The two counts; nothing with fixed kits."""
        if self.env.kits is None:
            return {}
        return {"cache_seconds": float(self.seconds), "cache_seconds_without_explosive": float(self.without)}


def _scripted_defenders(env: Level2Env) -> CommanderPolicy:
    from mapgen.sim.level2stage import scripted_of  # noqa: PLC0415 - the stage imports this module

    policy: CommanderPolicy = scripted_of("defend", env.sim_map, env.tables)
    return policy


@dataclass(frozen=True)
class _Benchmark:
    """The scripted attack commander with the map tables of an environment that plays `config`: without them it has no
    way to throw at a weapon cache. A module-level object, so that the exam's workers can build it."""

    config: Level2Config

    def __call__(self, sim: SimMap) -> CommanderPolicy:
        env = Level2Env(sim, replace(self.config, lower=None), 0)
        return scripted_commander(env.sim_map, tables=env.tables)


def benchmark_commander(config: Level2Config) -> Callable[[SimMap], CommanderPolicy]:
    """What builds the exam's benchmark commander for a map."""
    return _Benchmark(config) if config.stage.features.objectives == "cache" else scripted_commander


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
    require_walls(sim_map)
    # Over learned lower levels the defenders play those too, led by the scripted defenders' commander.
    led = config.learned_below and not config.stock_defenders
    config = replace(config, opponent_commanded=led)
    env = Level2Env(sim_map, config, seed, episode=_episode(config, tier, skill, settings, seed))
    limit = math.inf if config.time_limit is None else config.time_limit
    defenders = _scripted_defenders(env) if led else None
    taken = lost = 0.0
    cache = _CacheKits(env)
    rounds = deaths.start_cell(config.rounds) if deaths is not None else []
    while not env.done and env.time < limit - 1e-6:
        before = np.asarray(env.batch.state["stages_done"]).copy()
        env.step(commander, defenders)
        cache.look()
        credit = env.member_credit()
        if deaths is not None:
            deaths.observe(env, rounds, credit.lost, before)
        taken += float(np.sum(credit.kills[:, : config.attackers]))
        lost += float(np.sum(credit.lost[:, : config.attackers]))
    # Expected 0: the defenders of an exam choose places that they can walk to.
    ignored = float(env.ignored_goals["defend"])
    if env._objectives == 0:
        # A stage with no objective is scored on the lives ratio: enemy lives taken per own life lost.
        ratio = taken / max(lost, 1.0)
        return {
            "objective_success": 0.0,
            "win_rate": 0.0,
            "lives_ratio": ratio,
            "measure": ratio,
            IGNORED_GOALS: ignored,
            **cache.result(),
        }
    done = np.asarray(env.batch.state["stages_done"], np.float64)
    success = float(np.mean(done / env._objectives))
    return {
        "objective_success": success,
        "win_rate": float(np.mean(done >= env._objectives)),
        "lives_ratio": taken / max(lost, 1.0),
        "measure": success,
        IGNORED_GOALS: ignored,
        **cache.result(),
    }


# What each worker holds, set once when it starts (and in this process for a serial run). Spawned workers
# receive it by pickle, so the commander builders must pickle: module-level functions, partials of them, or
# objects of module-level classes.
_WORKER: dict[str, Any] = {}


def _start_worker(context: dict[str, Any]) -> None:
    _WORKER.clear()
    _WORKER.update(context, built={})


def _commander(who: str, sim_name: str, cache: bool) -> CommanderPolicy:
    sim = _WORKER["maps"][sim_name]
    if not cache:
        return _WORKER["builders"][who](sim)
    built: dict[tuple[str, str], CommanderPolicy] = _WORKER["built"]
    if (who, sim_name) not in built:
        built[who, sim_name] = _WORKER["builders"][who](sim)
    return built[who, sim_name]


def _play_cell_job(who: str, cell: str, sim_name: str) -> tuple[dict[str, float], DeathLog | None]:
    w = _WORKER
    # The log reads the cells of the pass rules only.
    own = DeathLog() if w["deaths"] and who == "policy" and not cell.startswith((KITS_PREFIX, DRAWN_PREFIX)) else None
    commander = _commander(who, sim_name, who == "benchmark")
    config = cell_config(w["config"], cell)
    return play_cell(w["maps"][sim_name], config, commander, w["cells"][cell], w["seed"], deaths=own), own


def _play_defend_job(who: str, cell: str, sim_name: str) -> float:
    w = _WORKER
    attackers = w["builders"]["attackers"](w["maps"][sim_name])
    return play_defend_cell(
        w["maps"][sim_name],
        cell_config(w["config"], cell),
        _commander(who, sim_name, False),
        attackers,
        w["cells"][cell],
        w["seed"],
    )


class _Jobs:
    """Plays jobs for one exam, in this process or in spawned workers, and returns each batch in job order.

    `context` is what the jobs read from `_WORKER`. With `workers` of 2 or more one pool serves every batch of
    the exam, so the processes start (and warm up) once. The workers are pinned to the CPU: a worker that
    imported JAX on a GPU host would take GPU memory and compete with this process. The order of the results never
    depends on which job finishes first. A progress line goes to stderr every 30 seconds."""

    def __init__(self, context: dict[str, Any], workers: int) -> None:
        self._context, self._workers = context, workers
        self._stack = contextlib.ExitStack()
        self._executor: ProcessPoolExecutor | None = None

    def __enter__(self) -> _Jobs:
        if self._workers <= 1:
            _start_worker(self._context)
            self._stack.callback(_WORKER.clear)
            return self
        # Spawned workers take the environment as it is when they start, before they import JAX.
        previous = os.environ.get("JAX_PLATFORMS")
        os.environ["JAX_PLATFORMS"] = "cpu"
        self._stack.callback(_restore_platforms, previous)
        self._executor = self._stack.enter_context(
            worker_pool(
                ProcessPoolExecutor,
                max_workers=self._workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=sprinklers.shared(_start_worker),
                initargs=(self._context,),
            )
        )
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._stack.__exit__(kind, error, trace)

    def play(self, job: Callable[..., Any], arguments: Sequence[tuple[Any, ...]], what: str) -> list[Any]:
        """The result of `job(*args)` for each of `arguments`, in that order."""
        ticker = startup.Ticker(what)
        results: list[Any] = []
        if self._executor is None:
            for i, args in enumerate(arguments):
                ticker(i, len(arguments))
                results.append(job(*args))
            return results
        futures = [self._executor.submit(job, *args) for args in arguments]
        for i, future in enumerate(futures):
            results.append(future.result())
            ticker(i + 1, len(arguments))
        return results


def _restore_platforms(previous: str | None) -> None:
    if previous is None:
        os.environ.pop("JAX_PLATFORMS", None)
    else:
        os.environ["JAX_PLATFORMS"] = previous


def _exam_context(
    maps: Mapping[str, SimMap],
    config: Level2Config,
    seed: int,
    builders: dict[str, Callable[[SimMap], CommanderPolicy]],
    cells_: Mapping[str, tuple[str, str, GameSettings]],
    *,
    deaths: bool,
) -> dict[str, Any]:
    return {
        "maps": dict(maps), "config": config, "seed": seed, "cells": dict(cells_), "builders": builders,
        "deaths": deaths,
    }  # fmt: skip


def _results(
    who: str, jobs: _Jobs, maps: Mapping[str, SimMap], config: Level2Config, deaths: DeathLog | None = None
) -> dict[str, dict[str, float]]:
    table = {n: c for n, c in cells(config).items() if who == "policy" or not n.startswith(DRAWN_PREFIX)}
    order = sorted(maps)
    played = jobs.play(_play_cell_job, [(who, name, m) for name in table for m in order], f"{who} exam cells played")
    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(table):
        per_map = []
        for result, own in played[i * len(order) : (i + 1) * len(order)]:
            per_map.append(result)
            if deaths is not None and own is not None:
                deaths.extend(own)
        out[name] = {k: float(np.mean([p[k] for p in per_map])) for k in per_map[0]}
    # The scripted commander chooses no kit, so its cells with drawn kits are those it has.
    return {n: out[n.replace(DRAWN_PREFIX, KITS_PREFIX)] for n in cells(config)} if config.choose_kits else out


def kit_effect(results: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float]]:
    """For each number of supply points: the measure with the commander's own kits and with drawn ones, the difference,
    and the share of the time in cache stages that its team had no explosive for a cache."""
    out = {}
    for name in results:
        if name.startswith(DRAWN_PREFIX):
            points = name.removeprefix(DRAWN_PREFIX)
            own, drawn = results[KITS_PREFIX + points], results[name]
            out[points] = {
                "chosen": own["measure"],
                "drawn": drawn["measure"],
                "gain": own["measure"] - drawn["measure"],
                **{
                    f"no_cache_explosive_{who}": cell["cache_seconds_without_explosive"]
                    / max(cell["cache_seconds"], 1.0)
                    for who, cell in (("chosen", own), ("drawn", drawn))
                },
            }
    return out


def _given(policy: Any, _sim: SimMap) -> CommanderPolicy:
    """The one policy of a call that gives a policy, not a builder (it pickles only when the policy does)."""
    return policy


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
        "beats_benchmark_against_stock_bots": _success(policy, f"{STOCK_CELL}server")
        >= _success(benchmark, f"{STOCK_CELL}server") + BENCHMARK_MARGIN - 1e-9,
        "no_cell_worse_than_benchmark": no_cell_worse,
        "monotone_in_skill": by_skill,
        "monotone_in_commander_tier": by_tier,
        "no_collapse_across_settings": no_collapse,
        "within_inference_budget": inference_p99_ms < budget_ms,
    }


def _percent(value: float) -> int:
    return round(100.0 * value)


def _stock_lines(report: dict[str, Any]) -> list[str]:
    policy, benchmark = (report["results"][who] for who in ("policy", "benchmark"))
    return [
        f"stock bots with {words}: takes {_percent(_success(policy, STOCK_CELL + name))}%, "
        f"the scripted commander {_percent(_success(benchmark, STOCK_CELL + name))}%"
        for name, words in (("server", "our servers' settings"), ("default", "the game's settings"))
    ]


def card_lines(report: dict[str, Any]) -> list[str]:
    """The progress card lines for the exam, in plain words."""
    mean = mean_cross(report["results"]["policy"])
    before = mean_cross(report["results"]["benchmark"])
    verdict = "passed" if report["passed"] else "not passed"
    return [
        f"objectives: takes {_percent(mean)}% of the objectives against fixed defenders, "
        f"the scripted commander {_percent(before)}%",
        *_stock_lines(report),
        *(
            f"kits at {points} supply points: takes {_percent(k['chosen'])}% with its own, "
            f"{_percent(k['drawn'])}% with drawn ones; "
            f"{_percent(k['no_cache_explosive_chosen'])}% of its time at caches with nothing to destroy one"
            for points, k in report.get("kits", {}).items()
        ),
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
    workers: int = 1,
) -> dict[str, Any]:
    """Sit `policy` on every cell of the hold-out `maps` and compare it with the benchmark commander.

    The benchmark builds its commander for each map; by default it is the scripted commander, giving orders of
    the level contract.

    A policy that reads map tables (a learned commander) is given as `policy_for`, which builds it for each map.

    With a `reference`, the default scripted benchmark's results are kept on it, keyed by the maps, rounds,
    seconds, seed and config, so a later exam of the same setup plays no benchmark cell.

    `inference_p99_ms` is p99 per tick from the inference benchmark of the checkpoint under test.
    """
    if not maps:
        raise ExamError("the exam needs at least one hold-out map")
    if (policy is None) == (policy_for is None):
        raise ExamError("give the exam a policy or a policy_for, not both and not neither")
    build = policy_for if policy_for is not None else functools.partial(_given, policy)
    if not math.isfinite(inference_p99_ms) or inference_p99_ms < 0.0:
        raise ExamError("inference_p99_ms must be a finite time of at least 0")
    config = replace(
        config or Level2Config(stage=LEVEL2_STAGES[stage_index], drawn_kits=True), rounds=rounds, time_limit=seconds
    )
    default_benchmark = benchmark is None
    if benchmark is None:
        benchmark = benchmark_commander(config)
    deaths = DeathLog()

    context = _exam_context(maps, config, seed, {"policy": build, "benchmark": benchmark}, cells(config), deaths=True)
    key = context_digest(sorted(maps), rounds, seconds, seed, config) if default_benchmark else None
    with _Jobs(context, workers) as jobs:

        def play_benchmark() -> dict[str, Any]:
            return _results("benchmark", jobs, maps, config)

        scored = play_benchmark() if reference is None or key is None else reference.get(key, play_benchmark)
        results = {"policy": _results("policy", jobs, maps, config, deaths), "benchmark": scored}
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
    report["deaths"] = deaths.classify()
    if config.choose_kits:
        report["kits"] = kit_effect(results["policy"])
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
    "kit_effect",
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
    require_walls(sim_map)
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
    workers: int = 1,
) -> dict[str, Any]:
    """The defend exam: the objectives the scripted attackers take per round against the policy's defenders
    and against the scripted defenders, on the cross cells of the hold-out maps. Lower is better."""
    if not maps:
        raise ExamError("the exam needs at least one hold-out map")
    config = replace(
        config or Level2Config(stage=LEVEL2_STAGES[stage_index], drawn_kits=True), rounds=rounds, time_limit=seconds
    )
    # The stock bots are defenders, so this exam has no cell against them.
    cross = {n: c for n, c in cells(config).items() if n.startswith(("cross/", KITS_PREFIX, DRAWN_PREFIX))}
    results: dict[str, dict[str, float]] = {"policy": {}, "benchmark": {}}
    order = sorted(maps)
    keys = [(name, who) for name in cross for who in ("policy", "benchmark")]
    context = _exam_context(
        maps,
        config,
        seed,
        {"policy": policy_for, "benchmark": benchmark_for, "attackers": attackers_for},
        cross,
        deaths=False,
    )
    with _Jobs(context, workers) as jobs:
        played = jobs.play(
            _play_defend_job, [(who, name, m) for name, who in keys for m in order], "defend exam cells played"
        )
    for i, (name, who) in enumerate(keys):
        results[who][name] = float(np.mean(played[i * len(order) : (i + 1) * len(order)]))
    policy, benchmark = (
        float(np.mean([v for n, v in results[who].items() if n.startswith("cross/")]))
        for who in ("policy", "benchmark")
    )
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
