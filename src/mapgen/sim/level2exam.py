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

- at the mid tier and mid skill, the measure is at least `ATTACK_FACTOR` times the scripted benchmark's, and the lower
  end of the interval of the difference is above 0 (`gain_interval`: the same rounds of both, resampled together), so a
  commander that does as well as the benchmark does not pass, nor does one whose lead can be chance;
- the same against the game's stock bots with our servers' settings (the same cell with the game's own settings is
  reported, and is no rule);
- no cross cell falls more than `CELL_SLACK` under the benchmark's;
- the results are monotone: higher bot skill and a stronger commander tier do at least as well, each within
  `MONOTONE_SLACK` (rounds are few, so a tie that noise breaks is not a failure);
- at each end of each setting's range and with each switch either way, the success stays at least
  `SWEEP_FLOOR` of the success at the centre (no collapse);
- the inference benchmark of `mapgen.sim.inferbench` found p99 per tick under the budget.

In the stage where the commander chooses kits, the `kits/` cells play its own kits, and the `drawn/` cells play the same
rounds with drawn kits. The report gives the difference at each number of supply points (`kits`), and how long the team
played a cache stage with no explosive that destroys a cache. No rule reads them.

The defend exam (`run_defend`) has the same rule the other way round: at the mid tier and mid skill the scripted
attackers take at most `DEFEND_FACTOR` times the objectives that they take against the scripted defenders, and the upper
end of the interval of the difference is below 0.

The run of a stage plays both exams once for each team size of the defenders (`level2_exam_defenders`), and the stage
passes only when every one of them passes (`at_defender_counts`).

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

import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import sprinklers, startup
from mapgen.sim.cacheattack import CACHE_KINDS
from mapgen.sim.constants import TICK
from mapgen.sim.examcache import ScriptedReference, context_digest
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.inferbench import DEFAULT_BUDGET_MS
from mapgen.sim.jaxbatch import IGNORED_GOALS
from mapgen.sim.jaxstock import SettingsChoice
from mapgen.sim.kit_draw import EXAM_BUDGETS
from mapgen.sim.level2commanders import SECOND_TICKS, Either, Look, prepare_whole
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
from mapgen.sim.sidebyside import Playing, play_alone, play_wholes_side_by_side
from mapgen.sim.sight import require_walls
from mapgen.workerpool import worker_pool

SCHEMA_NAME: Final = "level2_exam"
SCHEMA_VERSION: Final = 4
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
    "counterattack_delay_finale",
    "counterattack_duration_finale",
    "counterattack_wave_finale",
    "counterattack_capture_speedup",
    "lobby_size",
)
# The cells with other kits: one for each budget of `kit_draw.EXAM_BUDGETS`. No pass rule reads them. Every other cell
# plays the budget that checkpoint gives a player.
KITS_PREFIX: Final = "kits/"
# The same cells for a commander that chooses kits, with drawn kits in place of its own.
DRAWN_PREFIX: Final = "drawn/"
EXAM_BUDGET: Final = max(EXAM_BUDGETS)
# The learning rule of the design: the policy's measure is at least this many times the scripted commander's.
ATTACK_FACTOR: Final = 1.10
# The interval of the difference: how many times the rounds are drawn again, and its ends in percent.
RESAMPLES: Final = 2000
INTERVAL: Final = (2.5, 97.5)
_RESAMPLE_STREAM: Final = 9
CELL_SLACK: Final = 0.15
MONOTONE_SLACK: Final = 0.1
SWEEP_FLOOR: Final = 0.5


# The cells against the stock bots: this and the set of their settings.
STOCK_CELL: Final = "stock/"
# The cells of the learning rule (the mid tier at mid skill, against each defender benchmark), which play more rounds.
MID_CELL: Final = "cross/mid/mid"
STOCK_RULE_CELL: Final = f"{STOCK_CELL}server"
RULE_CELLS: Final = (MID_CELL, STOCK_RULE_CELL)
# How far apart the seeds of the repeats of a rule cell are.
REPEAT_STEP: Final = 1000
# The key of a cell's rounds: for each map a pair for each round, whose sums give the measure (`_measure`).
ROUNDS_KEY: Final = "rounds"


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
    """`base`, the owner's server, with every modelled numeric setting at the centre of its range."""
    kinds = {f: type(getattr(base, f)) for f in SETTING_RANGES}
    values: dict[str, Any] = {n: kinds[n](r.centre) for n, r in SETTING_RANGES.items()}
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


@dataclass(frozen=True)
class _Seen:
    """What the exam wants to know of the attackers at the end of each second (`level2commanders.Look`).

    ``cache`` and ``armed``: whether the round plays a stage with a cache, and whether a living attacker wears a kit
    with an explosive that destroys one. The kit counts, not what is left of it: a resupply fills it. ``sent``: the last
    tick of the second in which each attacker sent a sighting that was not lost, -1 for none."""

    team: int
    attackers: int
    chosen: bool | None  # whether the bots' kits are chosen ones; None with fixed kits, which are not counted
    sightings: bool

    def __call__(
        self, given: Mapping[str, Any], own: Mapping[str, Any], core: Mapping[str, Any], began: Any
    ) -> dict[str, Any]:
        out = {}
        if self.chosen is not None:
            stage = jnp.clip(core["stage"], 0, given["is_cache"].shape[0] - 1)
            mine = slice(None, self.attackers)
            # A chosen kit is no row of the table.
            carried = core["kit_explosives"][mine] if self.chosen else given["explosives"][core["kit_row"][mine]]
            worn = (carried * given["kinds"]).sum(-1) > 0
            out["cache"] = given["is_cache"][stage] & ~core["round_over"]
            out["armed"] = (worn & core["alive"][mine]).any()
        if self.sightings:
            ring = own[f"report.{self.team}.event_tick"]
            ticks = began + 1 + jnp.arange(SECOND_TICKS)
            there = ring[ticks % ring.shape[0]] == ticks[:, None]
            out["sent"] = jnp.where(there, ticks[:, None], -1).max(axis=0).astype(jnp.int32)
        return out


def _look(env: Level2Env, *, sightings: bool = False) -> Look:
    on = [i in CACHE_KINDS and kind in env.explosives.kinds() for i, kind in enumerate(ALL_KINDS)]
    given: dict[str, Any] = {"is_cache": env._is_cache, "kinds": np.asarray(on, np.int32)}
    chosen = None if env.kits is None else env.config.choose_kits
    if env.kits is not None and not chosen:
        given["explosives"] = np.asarray(env.kits.explosives)
    return Look(_Seen(env.attack_team, env.config.attackers, chosen, sightings), given)


def _cache_seconds(looks: Mapping[str, Any]) -> dict[str, float]:
    """How long the attackers played a stage with a cache, and how long of it while none of them had an explosive that
    destroys one; nothing with fixed kits."""
    if "cache" not in looks:
        return {}
    plays, armed = np.asarray(looks["cache"]), np.asarray(looks["armed"])
    return {"cache_seconds": float(plays.sum()), "cache_seconds_without_explosive": float((plays & ~armed).sum())}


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


def _measure(rounds: np.ndarray[Any, Any]) -> float:
    """The measure of a cell on one map from its rounds (R x 2): the sum of the first column for one of the second."""
    total = rounds.sum(axis=0)
    return float(total[0] / max(total[1], 1.0))


def gain_interval(policy: Mapping[str, Any], benchmark: Mapping[str, Any]) -> tuple[float, float]:
    """The bootstrap interval of the policy's measure less the benchmark's in one cell. Both play the same rounds, so a
    draw takes the same rounds of both, map by map, and the measure is the mean over the maps, as the cell's is."""
    ours, theirs = policy[ROUNDS_KEY], benchmark[ROUNDS_KEY]
    if {m: len(r) for m, r in ours.items()} != {m: len(r) for m, r in theirs.items()}:
        raise ExamError("the policy and the benchmark did not play the same rounds")
    rng = np.random.default_rng(np.random.SeedSequence([EXAM_SEED, _RESAMPLE_STREAM]))
    gains = np.zeros(RESAMPLES)
    for name in sorted(ours):
        drawn = rng.integers(0, len(ours[name]), (RESAMPLES, len(ours[name])))
        for sign, rounds in ((1.0, ours[name]), (-1.0, theirs[name])):
            total = np.asarray(rounds, np.float64)[drawn].sum(axis=1)
            gains += sign * total[:, 0] / np.maximum(total[:, 1], 1.0) / len(ours)
    low, high = np.percentile(gains, INTERVAL)
    return float(low), float(high)


def beats(policy: Mapping[str, Any], benchmark: Mapping[str, Any]) -> bool:
    """The learning rule in one cell: `ATTACK_FACTOR` times the benchmark, and a lead that is no chance."""
    enough = policy["measure"] >= ATTACK_FACTOR * benchmark["measure"] - 1e-9
    return bool(enough and gain_interval(policy, benchmark)[0] > 0.0)


def _joined(parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The repeats of one cell on one map as one cell with all their rounds."""
    rounds = [r for p in parts for r in p[ROUNDS_KEY]]
    whole = {k: float(np.mean([p[k] for p in parts])) for k in parts[0] if k != ROUNDS_KEY}
    whole["measure"] = _measure(np.asarray(rounds, np.float64))
    if all(p.get("lives_ratio") == p["measure"] for p in parts):  # a stage with no objective: the ratio is the measure
        whole["lives_ratio"] = whole["measure"]
    return {**whole, ROUNDS_KEY: rounds}


def play_cell(
    sim_map: SimMap,
    config: Level2Config,
    commander: CommanderPolicy,
    cell: tuple[str, str, GameSettings],
    seed: int,
    *,
    deaths: DeathLog | None = None,
) -> dict[str, Any]:
    """One cell on one map: the objective success and the win rate over the rounds, and what each round gave
    (`ROUNDS_KEY`). With `deaths`, the cell's own deaths, sighting events and objective times go into that log."""
    return play_alone(playing_cell(sim_map, config, commander, cell, seed, deaths=deaths))


def playing_cell(
    sim_map: SimMap,
    config: Level2Config,
    commander: CommanderPolicy,
    cell: tuple[str, str, GameSettings],
    seed: int,
    *,
    deaths: DeathLog | None = None,
) -> Playing[dict[str, Any]]:
    """`play_cell` as a play that can go side by side with those of other cells."""
    tier, skill, settings = cell
    require_walls(sim_map)
    # Over learned lower levels the defenders play those too, led by the scripted defenders' commander.
    led = config.learned_below and not config.stock_defenders
    config = replace(config, opponent_commanded=led)
    env = Level2Env(sim_map, config, seed, episode=_episode(config, tier, skill, settings, seed))
    first = env.batch.tick
    look = _look(env, sightings=True)  # also where no log takes them: the cells are one program
    whole = prepare_whole(env, commander, _scripted_defenders(env) if led else None, look=look)
    played = yield whole
    whole.read_back()
    seconds = int(np.asarray(played.seconds).max())
    own = {n: np.asarray(played.brought[n])[:, :seconds] for n in ("member_kills", "member_lost", "objectives")}
    kills, died = (own[n][..., : config.attackers] for n in ("member_kills", "member_lost"))
    taken, lost = (np.asarray(x, np.float64).sum(axis=(1, 2)) for x in (kills, died))
    if deaths is not None:
        ends = np.minimum(first + SECOND_TICKS * np.arange(1, seconds + 1), env.batch.tick) * TICK
        sent = np.asarray(played.looks["sent"])[:, :seconds]
        delay = env.episode.knobs.report_delay
        deaths.add_play(deaths.start_cell(config.rounds), ends.tolist(), delay, died, own["objectives"], sent)
    cache = _cache_seconds(played.looks)
    # Expected 0: the defenders of an exam choose places that they can walk to.
    ignored = float(env.ignored_goals["defend"])
    lives = np.stack([taken, lost], axis=1)
    ratio = _measure(lives)
    if env._objectives == 0:
        # A stage with no objective is scored on the lives ratio: enemy lives taken per own life lost.
        return {
            "objective_success": 0.0,
            "win_rate": 0.0,
            "lives_ratio": ratio,
            "measure": ratio,
            ROUNDS_KEY: lives.tolist(),
            IGNORED_GOALS: ignored,
            **cache,
        }
    done = np.asarray(env.batch.state["stages_done"], np.float64)
    success = float(np.mean(done / env._objectives))
    return {
        "objective_success": success,
        "win_rate": float(np.mean(done >= env._objectives)),
        "lives_ratio": ratio,
        "measure": success,
        ROUNDS_KEY: np.stack([done / env._objectives, np.ones_like(done)], axis=1).tolist(),
        IGNORED_GOALS: ignored,
        **cache,
    }


# What each worker holds, set once when it starts (and in this process for a serial run). Spawned workers
# receive it by pickle, so the commander builders must pickle: module-level functions, partials of them, or
# objects of module-level classes.
_WORKER: dict[str, Any] = {}


def _start_worker(context: dict[str, Any]) -> None:
    _WORKER.clear()
    _WORKER.update(context, built={})


def in_one_program(benchmark: Any, policy: Any, who: str) -> CommanderPolicy:
    """The one of them that `who` names, as a program that holds both (`Either`), so that the cells of the policy and of
    the benchmark compile it once. The benchmark chooses no kit."""
    orders = tuple(getattr(commander, "orders", commander) for commander in (benchmark, policy))
    if policy is benchmark or not all(hasattr(commander, "compiled") for commander in orders):
        return cast("CommanderPolicy", policy if who == "policy" else benchmark)
    both = Either(orders, ("benchmark", "policy").index(who))
    if orders[1] is policy:
        return both
    return cast("CommanderPolicy", replace(policy, orders=both, choosing=who == "policy"))


def _commander(who: str, sim_name: str) -> CommanderPolicy:
    """The policy or the benchmark on a map, in one program."""
    return in_one_program(_built("benchmark", sim_name, True), _built("policy", sim_name, False), who)


def _built(who: str, sim_name: str, cache: bool) -> CommanderPolicy:
    sim = _WORKER["maps"][sim_name]
    if not cache:
        return _WORKER["builders"][who](sim)
    built: dict[tuple[str, str], CommanderPolicy] = _WORKER["built"]
    if (who, sim_name) not in built:
        built[who, sim_name] = _WORKER["builders"][who](sim)
    return built[who, sim_name]


def _cell_of(who: str, cell: str, sim_name: str, repeat: int) -> tuple[Any, ...]:
    """The arguments of `play_cell`, and the log of its deaths."""
    w = _WORKER
    # The log reads the cells of the pass rules only.
    own = DeathLog() if w["deaths"] and who == "policy" and not cell.startswith((KITS_PREFIX, DRAWN_PREFIX)) else None
    commander, config = _commander(who, sim_name), cell_config(w["config"], cell)
    return (w["maps"][sim_name], config, commander, w["cells"][cell], w["seed"] + repeat * REPEAT_STEP), own


def _play_cell_job(who: str, cell: str, sim_name: str, repeat: int = 0) -> tuple[dict[str, Any], DeathLog | None]:
    given, own = _cell_of(who, cell, sim_name, repeat)
    return play_cell(*given, deaths=own), own


def _playing_cell_job(
    who: str, cell: str, sim_name: str, repeat: int = 0
) -> Playing[tuple[dict[str, Any], DeathLog | None]]:
    given, own = _cell_of(who, cell, sim_name, repeat)
    result = yield from playing_cell(*given, deaths=own)
    return result, own


def _defend_cell_of(who: str, cell: str, sim_name: str, repeat: int) -> tuple[Any, ...]:
    w = _WORKER
    sim = w["maps"][sim_name]
    config, attackers = cell_config(w["config"], cell), w["builders"]["attackers"](sim)
    return sim, config, _commander(who, sim_name), attackers, w["cells"][cell], w["seed"] + repeat * REPEAT_STEP


def _play_defend_job(who: str, cell: str, sim_name: str, repeat: int = 0) -> dict[str, Any]:
    return play_defend_cell(*_defend_cell_of(who, cell, sim_name, repeat))


def _playing_defend_job(who: str, cell: str, sim_name: str, repeat: int = 0) -> Playing[dict[str, Any]]:
    return (yield from playing_defend_cell(*_defend_cell_of(who, cell, sim_name, repeat)))


# The form of each job that plays side by side with others.
_SIDE_BY_SIDE: Final[dict[Callable[..., Any], Callable[..., Playing[Any]]]] = {
    _play_cell_job: _playing_cell_job,
    _play_defend_job: _playing_defend_job,
}


class _Jobs:
    """Plays jobs for one exam, in this process or in spawned workers, and returns each batch in job order.

    `context` is what the jobs read from `_WORKER`. With `workers` of 2 or more one pool serves every batch of
    the exam, so the processes start (and warm up) once. The workers are pinned to the CPU: a worker that
    imported JAX on a GPU host would take GPU memory and compete with this process. The order of the results never
    depends on which job finishes first. Without workers, up to `group` cells of a map play in one loop on the device
    of this process (`mapgen.sim.sidebyside`). A progress line goes to stderr every 30 seconds."""

    def __init__(self, context: dict[str, Any], workers: int, group: int = 1) -> None:
        self._context, self._workers, self._group = context, workers, group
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
        if self._executor is None and self._group > 1:
            results = [None] * len(arguments)
            # A job is (who, cell, map, repeat): cells of one map can share a loop.
            order = sorted(range(len(arguments)), key=lambda i: arguments[i][2])
            for at in range(0, len(order), self._group):
                ticker(at, len(order))
                members = order[at : at + self._group]
                plays = [_SIDE_BY_SIDE[job](*arguments[i]) for i in members]
                for i, result in zip(members, play_wholes_side_by_side(plays, self._group), strict=True):
                    results[i] = result
            return results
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


def _repeats(cell: str, rounds: int, rule_rounds: int | None) -> int:
    """How often a cell of `rounds` rounds is played: a rule cell until it has `rule_rounds`, another one once."""
    return max(1, math.ceil((rule_rounds or 0) / rounds)) if cell in RULE_CELLS else 1


def _over_maps(parts: Mapping[str, Sequence[Mapping[str, Any]]], *, rounds: bool) -> dict[str, Any]:
    """A cell from its repeats on each map: each number is the mean over the maps, and with `rounds` (a rule cell) what
    each round gave stays beside it."""
    per_map = {m: _joined(p) for m, p in parts.items()}
    keys = [k for k in next(iter(per_map.values())) if k != ROUNDS_KEY]
    return {
        **{k: float(np.mean([p[k] for p in per_map.values()])) for k in keys},
        **({ROUNDS_KEY: {m: p[ROUNDS_KEY] for m, p in per_map.items()}} if rounds else {}),
    }


def _results(  # noqa: PLR0917
    who: str,
    jobs: _Jobs,
    maps: Mapping[str, SimMap],
    config: Level2Config,
    rule_rounds: int | None = None,
    deaths: DeathLog | None = None,
) -> dict[str, dict[str, Any]]:
    table = {n: c for n, c in cells(config).items() if who == "policy" or not n.startswith(DRAWN_PREFIX)}
    order = sorted(maps)
    asked = [(who, n, m, k) for n in table for m in order for k in range(_repeats(n, config.rounds, rule_rounds))]
    parts: dict[str, dict[str, list[dict[str, Any]]]] = {n: {m: [] for m in order} for n in table}
    for (_, name, sim_name, _k), (result, own) in zip(
        asked, jobs.play(_play_cell_job, asked, f"{who} exam cells played"), strict=True
    ):
        parts[name][sim_name].append(result)
        if deaths is not None and own is not None:
            deaths.extend(own)
    out = {name: _over_maps(p, rounds=name in RULE_CELLS) for name, p in parts.items()}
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


def _success(results: Mapping[str, Mapping[str, Any]], name: str) -> float:
    """The cell's measure: the objective success, or the lives ratio on a stage with no objective."""
    cell = results[name]
    return float(cell["measure"] if "measure" in cell else cell["objective_success"])


def pass_rules(
    policy: Mapping[str, Mapping[str, Any]],
    benchmark: Mapping[str, Mapping[str, Any]],
    inference_p99_ms: float,
    budget_ms: float,
) -> dict[str, bool]:
    """Each numeric pass rule of the exam and whether it holds."""
    cross = [n for n in policy if n.startswith("cross/")]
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
        "beats_benchmark": beats(policy[MID_CELL], benchmark[MID_CELL]),
        "beats_benchmark_against_stock_bots": beats(policy[STOCK_RULE_CELL], benchmark[STOCK_RULE_CELL]),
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
    """The progress card lines for the exam, in plain words; of an exam at several counts of defenders, the lines of
    each."""
    if "defenders" in report:
        return [f"{n} defenders, {line}" for n, r in report["defenders"].items() for line in card_lines(r)]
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


def mean_cross(results: Mapping[str, Mapping[str, Any]]) -> float:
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
    rule_rounds: int | None = None,
    group: int = 1,
) -> dict[str, Any]:
    """Sit `policy` on every cell of the hold-out `maps` and compare it with the benchmark commander.

    The benchmark builds its commander for each map; by default it is the scripted commander, giving orders of
    the level contract.

    A policy that reads map tables (a learned commander) is given as `policy_for`, which builds it for each map.

    With a `reference`, the default scripted benchmark's results are kept on it, keyed by the maps, rounds,
    seconds, seed and config, so a later exam of the same setup plays no benchmark cell.

    `rule_rounds` is the fewest rounds on each map in the cells of the learning rule (`RULE_CELLS`), whose interval
    needs more of them than the other cells: they are played again with other seeds until they have so many.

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
    key = context_digest(sorted(maps), rounds, rule_rounds, seconds, seed, config) if default_benchmark else None
    with _Jobs(context, workers, group) as jobs:

        def play_benchmark() -> dict[str, Any]:
            return _results("benchmark", jobs, maps, config, rule_rounds)

        scored = play_benchmark() if reference is None or key is None else reference.get(key, play_benchmark)
        results = {"policy": _results("policy", jobs, maps, config, rule_rounds, deaths), "benchmark": scored}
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
        "gain": {
            n: gain_interval(results["policy"][n], results["benchmark"][n])
            for n in RULE_CELLS
            if n in results["policy"]
        },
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


def at_defender_counts(counts: Sequence[int], play: Callable[[int], dict[str, Any]]) -> dict[str, Any]:
    """An exam (`run` or `run_defend`) at each of `counts` defenders, as `play` plays it at one of them: the report of
    each by its count under `defenders`, each rule once for each count, and a pass only when every count passes."""
    if not counts:
        raise ExamError("the exam needs at least one count of defenders")
    reports = {str(n): play(n) for n in counts}
    first = next(iter(reports.values()))
    return {
        **{key: first[key] for key in ("schema", "schema_version", "stage", "seed", "rounds", "seconds", "maps")},
        "defenders": reports,
        "rules": {f"{rule}_at_{n}_defenders": held for n, r in reports.items() for rule, held in r["rules"].items()},
        "passed": all(r["passed"] for r in reports.values()),
    }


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
    "beats",
    "card_lines",
    "cells",
    "gain_interval",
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
# The defenders pass when the objectives the attackers take fall to this share of the scripted defenders', by more than
# chance.
DEFEND_FACTOR: Final = 0.9


def holds(policy: Mapping[str, Any], benchmark: Mapping[str, Any]) -> bool:
    """The learning rule of the defenders in one cell (a lower measure is better)."""
    enough = policy["measure"] <= DEFEND_FACTOR * benchmark["measure"] + 1e-9
    return bool(enough and gain_interval(policy, benchmark)[1] < 0.0)


def play_defend_cell(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level2Config,
    defenders: CommanderPolicy,
    attackers: CommanderPolicy,
    cell: tuple[str, str, GameSettings],
    seed: int,
) -> dict[str, Any]:
    """One cell on one map: the share of the objectives the scripted attackers take against `defenders` (`measure`),
    and the share of each round (`ROUNDS_KEY`)."""
    return play_alone(playing_defend_cell(sim_map, config, defenders, attackers, cell, seed))


def playing_defend_cell(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level2Config,
    defenders: CommanderPolicy,
    attackers: CommanderPolicy,
    cell: tuple[str, str, GameSettings],
    seed: int,
) -> Playing[dict[str, Any]]:
    """`play_defend_cell` as a play that can go side by side with those of other cells."""
    tier, skill, settings = cell
    config = replace(config, learner="defend", opponent_commanded=True)
    require_walls(sim_map)
    env = Level2Env(sim_map, config, seed, episode=_episode(config, tier, skill, settings, seed))
    whole = prepare_whole(env, defenders, attackers)
    yield whole
    whole.read_back()
    if env._objectives == 0:
        raise ExamError(f"stage {config.stage.name!r} has no objective on map {sim_map.map_name!r} to score")
    done = np.asarray(env.batch.state["stages_done"], np.float64) / env._objectives
    return {"measure": float(np.mean(done)), ROUNDS_KEY: np.stack([done, np.ones_like(done)], axis=1).tolist()}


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
    rule_rounds: int | None = None,
    group: int = 1,
) -> dict[str, Any]:
    """The defend exam: the objectives the scripted attackers take per round against the policy's defenders
    and against the scripted defenders, on the cross cells of the hold-out maps. Lower is better. `rule_rounds` as in
    `run`."""
    if not maps:
        raise ExamError("the exam needs at least one hold-out map")
    config = replace(
        config or Level2Config(stage=LEVEL2_STAGES[stage_index], drawn_kits=True), rounds=rounds, time_limit=seconds
    )
    # The stock bots are defenders, so this exam has no cell against them.
    cross = {n: c for n, c in cells(config).items() if n.startswith(("cross/", KITS_PREFIX, DRAWN_PREFIX))}
    order = sorted(maps)
    context = _exam_context(
        maps,
        config,
        seed,
        {"policy": policy_for, "benchmark": benchmark_for, "attackers": attackers_for},
        cross,
        deaths=False,
    )
    with _Jobs(context, workers, group) as jobs:
        asked = [
            (who, name, m, k)
            for name in cross
            for who in ("policy", "benchmark")
            for m in order
            for k in range(_repeats(name, rounds, rule_rounds))
        ]
        played = jobs.play(_play_defend_job, asked, "defend exam cells played")
    parts: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        who: {n: {m: [] for m in order} for n in cross} for who in ("policy", "benchmark")
    }
    for (who, name, sim_name, _k), result in zip(asked, played, strict=True):
        parts[who][name][sim_name].append(result)
    results = {
        who: {n: _over_maps(p, rounds=n in RULE_CELLS) for n, p in by_cell.items()} for who, by_cell in parts.items()
    }
    policy, benchmark = (results[who][MID_CELL] for who in ("policy", "benchmark"))
    passed = holds(policy, benchmark)
    return {
        "schema": DEFEND_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "stage": config.stage.name,
        "seed": seed,
        "rounds": rounds,
        "seconds": seconds,
        "maps": sorted(maps),
        "results": results,
        "mean": {who: mean_cross(cells_) for who, cells_ in results.items()},
        "gain": {MID_CELL: gain_interval(policy, benchmark)},
        "rules": {"defends_better_than_benchmark": passed},
        "passed": passed,
    }


def write_defend(report: dict[str, Any], run_dir: Path) -> Path:
    path = run_dir / "exams" / DEFEND_RESULTS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(report_bytes(report))
    return path


# The scores of a stage's declaration (`mapgen.sim.level2stage.LEVEL2`): how far each measure is past the bar of its
# learning rule, and the share of all rules of the exams that hold.
ATTACK_LEAD: Final = "attack_lead"
STOCK_LEAD: Final = "attack_lead_stock"
DEFEND_LEAD: Final = "defend_lead"
RULES_HELD: Final = "exam_rules_held"


def stage_scores(report: Mapping[str, Any], defend: Mapping[str, Any] | None = None) -> dict[str, dict[str, float]]:
    """What the declaration of the stage reads of its exams: of the `policy` and of the `scripted` commander."""
    results = report["results"]
    out: dict[str, dict[str, float]] = {}
    for who, name in (("policy", "policy"), ("scripted", "benchmark")):
        cell = results[name][MID_CELL]
        out[who] = {k: round(float(cell[k]), 6) for k in ("objective_success", "win_rate", "lives_ratio")}
    leads = {
        key: results["policy"][cell]["measure"] - ATTACK_FACTOR * results["benchmark"][cell]["measure"]
        for key, cell in ((ATTACK_LEAD, MID_CELL), (STOCK_LEAD, STOCK_RULE_CELL))
    }
    held = dict(report["rules"])
    if defend is not None:
        ours, theirs = (defend["results"][who][MID_CELL]["measure"] for who in ("policy", "benchmark"))
        leads[DEFEND_LEAD] = DEFEND_FACTOR * theirs - ours
        held |= defend["rules"]
    out["policy"] |= {k: round(v, 6) for k, v in leads.items()}
    out["policy"][RULES_HELD] = float(np.mean([bool(v) for v in held.values()]))
    return out


def scores_over_counts(
    report: Mapping[str, Any], defend: Mapping[str, Any] | None = None
) -> dict[str, dict[str, float]]:
    """`stage_scores` of exams at several counts of defenders (`at_defender_counts`). A lead is the worst of the
    counts', as each must hold; the share of rules that hold is over those of all counts; the other numbers are the
    means over the counts."""
    each = [stage_scores(r, None if defend is None else defend["defenders"][n]) for n, r in report["defenders"].items()]
    out: dict[str, dict[str, float]] = {}
    for who in each[0]:
        out[who] = {}
        for key in each[0][who]:
            values = [scores[who][key] for scores in each]
            worst = min(values) if key in (ATTACK_LEAD, STOCK_LEAD, DEFEND_LEAD) else float(np.mean(values))
            out[who][key] = round(worst, 6)
    return out
