"""The level-1 exam: win rate against the frozen scripted benchmark, and Elo against frozen past checkpoints.

A level-1 policy is built for each episode from the region's environment and the goal it is given
(`PolicyFactory`): the scripted benchmark, the warm start and a checkpoint under test all sit the exam the same
way. The benchmark is the scripted level-1 policy (`mapgen.sim.level1policy`) at mid skill; it only moves to the
goal's area, so the exam adds no tactic. The exam plays hold-out regions only, with the feature switches of the
stage's training.

A setup is one pair of goals on one area X, one for each seat (the learner's first), with the region, the starts,
the kits and the seed: take X against hold X, move to X against hold X, and leave X against take X, each with the
learner on either seat. Every setup is played twice with the two policies swapping seats and goals (a policy keeps
its own bots' skill), and the
pair counts as two games: a lopsided setup gives each policy the same advantage once, so it cancels, and a policy
that plays like its opponent scores exactly half. A goal is done by an
outcome of the round (`goal_done`). A side wins when its goal is done and the other's is not; both or neither
done is a draw, worth half a win. Damage is not in the cores yet, so the exchange ratio counts kills taken over
kills lost.

The pass rules (`pass_rules` lists them with the numbers; none depends on a named skill or manoeuvre):

1. at every skill setting, the win rate is at least `MIN_WIN_RATE` and the lower end of its 95% Wilson interval
   is over 0.5;
2. at every skill setting, the win rate is `WARM_START_MARGIN` over the warm start's;
3. the Elo is `ELO_OVER_WARM_START` over the warm start's and at most `ELO_UNDER_BEST_EARLIER` under the best
   earlier checkpoint's;
4. from low to mid to high skill the win rate falls by at most `MONOTONE_SLACK`;
5. at every skill setting the exchange ratio is at least the benchmark's own;
6. at every server-settings sweep point that was played (a listed setting with no range yet, or off in the
   stage, is reported under `not_swept`, never as a pass), the win rate is at least `SWEEP_FLOOR` and at most
   `SWEEP_DROP` under the win rate at the centre of the ranges;
7. the inference benchmark found p99 per tick under the budget;
8. with the contract switch on, the two rules of the "progress under fire" cell (`mapgen.sim.level1progress`):
   urgency 1 makes more progress than urgency 0, and urgency 1 does not refuse the goal;
9. with the contract switch on, the three rules of the route-choice cell (`mapgen.sim.level1route`): the bot takes a
   drop that costs no health, walks round a drop that costs health unless its order names the drop, and takes the
   drop when ordered;
10. in a stage with a weapon cache, the three rules of the cache cell (`mapgen.sim.level1cacheexam`): the policy
   destroys an unguarded and a guarded cache at least as often as the benchmark, and keeps its own at least as often.

Every seed is fixed, so the same policies give the same bytes.
"""

from __future__ import annotations

import itertools
import math
import multiprocessing
import random
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple

import jax
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import sprinklers, startup
from mapgen.sim.curriculum import LEVEL1_1V1, LEVEL1_MIN_WIN_RATE
from mapgen.sim.elo import BENCHMARK_NAME, EloPool, MatchResult
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.hullfield import HullField
from mapgen.sim.inferbench import DEFAULT_BUDGET_MS
from mapgen.sim.jaxbatch import own_programs
from mapgen.sim.kit_draw import EXAM_BUDGETS
from mapgen.sim.kit_table import KIT_ROWS
from mapgen.sim.level1blast import NOT_MEASURED, BlastTally
from mapgen.sim.level1cache import area_rounds, attacks_cache, cache_round, cache_sites, is_cache_stage, with_sites
from mapgen.sim.level1charges import CACHE_SHARE, is_charge_stage
from mapgen.sim.level1concentration import NOT_APPLICABLE, Concentration
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    OPPONENT_TEAM,
    Level0Plug,
    Level1Config,
    Level1Env,
    Level1EnvError,
    Level1Episode,
    draw_knobs,
    knobs_at,
)
from mapgen.sim.level1film import Film, film
from mapgen.sim.level1learn import goals_of, score_of, sides_of
from mapgen.sim.level1observations import Counts, Recorder, count_round, observations
from mapgen.sim.level1order import URGENCY_STREAM, GoalOrder
from mapgen.sim.level1policy import Either, IdleLevel1Policy, Level1Policy, ScriptedLevel1Policy
from mapgen.sim.map import SimMap
from mapgen.sim.settings import SETTING_RANGES, GameSettings, Level0Knobs
from mapgen.sim.sight import require_walls
from mapgen.workerpool import worker_pool

SCHEMA_NAME: Final = "level1_exam"
SCHEMA_VERSION: Final = 11
RESULTS_NAME: Final = "level1_exam.json"
EXAM_SEED: Final = 20261
INITIAL_POLICY_NAME: Final = "initial_policy"
CHECKPOINT_NAME: Final = "checkpoint"
SKILLS: Final = ("low", "mid", "high")
SETTINGS_SKILLS: Final = (*SKILLS, "mixed")
# The goals of the learner and of the other side; each pair is played with the learner on either side.
GOAL_PAIRS: Final = (("take", "hold"), ("move", "hold"), ("leave", "take"))
GOALS: Final = tuple(itertools.chain.from_iterable((p, p[::-1]) for p in GOAL_PAIRS))
# The random stream that decides which games are about a weapon cache, and where it stands.
CACHE_STREAM: Final = 0x0CAC
# The random stream that decides which of the other games have a supply place.
SUPPLY_STREAM: Final = 0x5099
DEFAULT_EPISODES: Final = 2000
DEFAULT_ELO_GAMES: Final = 200
DEFAULT_SECONDS: Final = 20.0
MIN_WIN_RATE: Final = LEVEL1_MIN_WIN_RATE
WARM_START_MARGIN: Final = 0.05
ELO_OVER_WARM_START: Final = 100.0
ELO_UNDER_BEST_EARLIER: Final = 25.0
MONOTONE_SLACK: Final = 0.02
SWEEP_FLOOR: Final = 0.5
SWEEP_DROP: Final = 0.10
WILSON_Z: Final = 1.96
# The report key of the "progress under fire" cell, present only with the contract switch on.
PROGRESS_KEY: Final = "progress_under_fire"
# The report key of the route-choice cell (`mapgen.sim.level1route`), present only with the contract switch on.
ROUTE_KEY: Final = "route_choice"
# The report key of the charge cell (`mapgen.sim.level1chargeexam`), present only in the stage with charges.
CHARGE_KEY: Final = "charges"
# The report key of the utility orders (`mapgen.sim.level1utility`), present only with the contract switch on.
UTILITY_KEY: Final = "utility_orders"
PICKUP_KEY: Final = "repeated_pickups"
# The report key of the games with other kits, present only with drawn kits: one cell for each budget of
# `kit_draw.EXAM_BUDGETS` and one against the server's own bots. No pass rule reads them.
KITS_KEY: Final = "kits"
STOCK_KEY: Final = "stock_bots"
# The supply points of every other game of the exam: what checkpoint gives a player.
EXAM_BUDGET: Final = max(EXAM_BUDGETS)
# The report key of the attack on a weapon cache (`mapgen.sim.level1cacheexam`), present only in a stage with one.
CACHE_KEY: Final = "weapon_cache"
# How far each skill setting is from the worst to the best end of the training range of every knob (`knobs_at`).
_SHARE: Final = {"low": 0.0, "mid": 0.5, "high": 1.0}


class ExamError(ValueError):
    """An exam that cannot run as asked."""


@dataclass(frozen=True)
class Task:
    """One goal on one area: `kind` is `move`, `take`, `hold` or `leave`.

    The rest is the order the bots get with the contract switch on (`mapgen.sim.level1order`): the urgency, a number
    in [0, 1] or `"sample"` (drawn per task, uniform on [0, 1], from the task's own stream, so level 1 learns the whole
    range that level 2 uses); a route (empty: the shortest nav path to the area); a watch point; and a utility order.
    The urgency is level 1's alone: it never reaches level 0."""

    kind: str
    area: int
    urgency: float | Literal["sample"] = "sample"
    route: tuple[int, ...] = ()
    watch: tuple[float, float, float] | None = None
    utility_kind: str | None = None
    utility_area: int = -1
    # The goal is the weapon cache in `area` (`mapgen.sim.level1cache`): `take` is to destroy it, `hold` to keep it.
    cache: bool = False
    # The area lies in the zone where the first side gets new kits (`mapgen.sim.level1supply`).
    supply: bool = False
    # Off: the bots that `hold` the cache stand still and do nothing, unless they are the learner's.
    guarded: bool = True


def task_order(task: Task, seed: int, side: int) -> GoalOrder:
    """The order of `task` for the side `side` (0 or 1) of the game of `seed`: a sampled urgency is drawn from the
    stream of that seed and side alone, so it is the same each time and moves no other draw."""
    urgency = task.urgency
    if urgency == "sample":
        urgency = float(np.random.default_rng(np.random.SeedSequence([seed, URGENCY_STREAM, side])).uniform(0.0, 1.0))
    return GoalOrder(task.kind, task.area, float(urgency), task.route, task.watch, task.utility_kind, task.utility_area)


def give_orders(env: Level1Env, tasks: tuple[Task, Task], seed: int) -> None:
    """With the contract switch on, give each team the order of its task (the first task to the learners' team);
    without it, nothing."""
    if env.config.contract:
        env.set_order(task_order(tasks[0], seed, 0), LEARNER_TEAM)
        env.set_order(task_order(tasks[1], seed, 1), OPPONENT_TEAM)


PolicyFactory = Callable[[Level1Env, Task], Level1Policy]
# The explosive tables of a region's map, for a stage with explosives on; None gives no tables.
TablesFor = Callable[[SimMap], ExplosiveTables | None]


def _no_tables(_map: SimMap) -> ExplosiveTables | None:
    return None


def scripted_benchmark(env: Level1Env, task: Task) -> Level1Policy:
    """The frozen benchmark: the scripted policy moves to the goal's area, whatever the goal. It attacks a cache with
    its explosives (`mapgen.sim.cacheattack`)."""
    return ScriptedLevel1Policy(env, task.area, attacks_cache=attacks_cache(task))


@dataclass(frozen=True)
class InOneProgram:
    """The factory of one of two policies as a program that holds both (`level1policy.Either`)."""

    benchmark: PolicyFactory
    policy: PolicyFactory
    which: int  # 0: the benchmark plays, 1: the policy

    @property
    def player(self) -> PolicyFactory:
        return (self.benchmark, self.policy)[self.which]

    def __call__(self, env: Level1Env, task: Task) -> Level1Policy:
        return Either((self.benchmark(env, task), self.policy(env, task)), self.which)


class Players(NamedTuple):
    policy: PolicyFactory
    benchmark: PolicyFactory
    holder: PolicyFactory  # the scripted player, against whom the policy plays in the cells that name no benchmark


def in_one_program(policy: PolicyFactory, benchmark: PolicyFactory = scripted_benchmark) -> Players:
    """The players of a cell, each as a program that holds the policy and the benchmark: so who plays, and in which
    seat, compiles nothing again. Players that are in one program already stay it."""
    benchmark = benchmark.player if isinstance(benchmark, InOneProgram) else benchmark
    base, learned = (policy.benchmark, policy.policy) if isinstance(policy, InOneProgram) else (benchmark, policy)
    first = learned if learned is base else InOneProgram(base, learned, 1)

    def seated(player: PolicyFactory) -> PolicyFactory:
        return first if player is learned else InOneProgram(player, learned, 0)

    return Players(first, seated(benchmark), seated(scripted_benchmark))


def wilson_lower(wins: float, games: int, z: float = WILSON_Z) -> float:
    """The lower end of the Wilson score interval of a win rate of `wins` points in `games` games."""
    if games < 1:
        return 0.0
    p = wins / games
    denominator = 1.0 + z * z / games
    centre = p + z * z / (2.0 * games)
    spread = z * math.sqrt(p * (1.0 - p) / games + z * z / (4.0 * games * games))
    return (centre - spread) / denominator


def skill_knobs(skill: str, count: int, seed: int) -> tuple[Level0Knobs, ...]:
    """The knobs of `count` bots at a skill setting: every knob at its worst end, its middle or its best end of
    the training range; `mixed` draws each knob of each bot."""
    if skill != "mixed":
        return (knobs_at(_SHARE[skill]),) * count
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    return draw_knobs(rng, seed, count)


# The server settings level 1 sees (the design's list): the exam field, the `GameSettings` field that holds it and
# whether it applies only when the stage has respawns. A setting is swept when `SETTING_RANGES` has a range for
# its field and the stage turns on what it needs; otherwise the report lists it as not swept, with the reason.
LISTED_SETTINGS: Final[dict[str, tuple[str, bool]]] = {
    # The factor on the damage to a teammate. `mp_friendlyfire_explosives` is not it: that variable only lets
    # teammates set off each other's explosives by shooting them.
    "friendly_fire_damage": ("friendly_fire_damage", False),
    "respawn_delay": ("respawn_delay", True),
    "resupply_delay": ("resupply_delay", True),
    "resupply_penalty": ("resupply_penalty", True),
}


def sweep_plan(config: Level1Config) -> tuple[tuple[str, ...], dict[str, str]]:
    """The settings to sweep for the stage of `config` (fields of `GameSettings`), and the reason each other
    listed setting is not swept."""
    swept: list[str] = []
    skipped: dict[str, str] = {}
    for name, (field, respawn_only) in LISTED_SETTINGS.items():
        if field not in SETTING_RANGES:
            skipped[name] = "no range yet"
        elif respawn_only and not config.stage.features.respawns:
            skipped[name] = "off in this stage"
        else:
            swept.append(field)
    return tuple(swept), skipped


def centre_settings(base: GameSettings, names: Sequence[str] = ()) -> GameSettings:
    """`base` with the settings `names` at the centre of their ranges."""
    kinds = {n: type(getattr(base, n)) for n in names}
    return replace(base, **{n: kinds[n](SETTING_RANGES[n].centre) for n in names})


def sweep_points(base: GameSettings, names: Sequence[str]) -> dict[str, GameSettings]:
    """Each setting of `names` at the low end, the centre and the high end; the rest at the centre."""
    centre = centre_settings(base, names)
    out: dict[str, GameSettings] = {}
    for name in names:
        r = SETTING_RANGES[name]
        kind = type(getattr(centre, name))
        for end, value in (("low", r.low), ("centre", r.centre), ("high", r.high)):
            out[f"{name}/{end}"] = replace(centre, **{name: kind(value)})
    return out


def outcome_entries(env: Level1Env) -> list[tuple[str | int, str]]:
    """What the log of a play has to hold for its `Outcome`."""
    entries: list[tuple[str | int, str]] = [("core", "alive"), ("core", "area_index")]
    if env._cache_health is not None:
        entries.append((env.batch.hooks.index(env._cache_health), "left"))
    return entries


class Outcome:
    """What the rounds of one group did, from the log of the play."""

    def __init__(self, env: Level1Env, tasks: tuple[Task, Task], played: Film) -> None:
        self.env, self.tasks, self.film = env, tasks, played

    def scores(
        self, tasks: tuple[Task, Task] | None = None
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """The learner's score of each round (1, 0.5, 0), and its kills and deaths. `tasks` scores the same rounds
        with other goals on the two teams (the first team's goal first); the default is the goals of the game."""
        batch, frames = self.env.batch, self.film.frames
        mine = batch.team == LEARNER_TEAM
        each = sides_of({n: x[1:] for n, x in frames.items()}, batch.geometry.ids, self.env._stage_cache()[1] >= 0)
        end = jax.tree.map(lambda x: x[-1], each)
        played = np.ones(len(each.alive), bool)
        score = np.asarray(score_of(goals_of(tasks or self.tasks), each, end, played, batch.team), np.float64)
        deaths = np.asarray(self.env.death_counts)
        return score, deaths[:, ~mine].sum(axis=1).astype(np.float64), deaths[:, mine].sum(axis=1).astype(np.float64)


def play_group(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level1Config,
    learner: PolicyFactory,
    other: PolicyFactory,
    tasks: tuple[Task, Task],
    episode: Level1Episode,
    seed: int,
    tables: ExplosiveTables | None = None,
    observed: Counts | None = None,
    swapped: bool = False,
    concentrated: Concentration | None = None,
    blasts: BlastTally | None = None,
    level0: LiveLevel0 | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """One group of rounds: the learner's score, kills and deaths of each round. With `observed`, the rounds
    are also counted into it for the exam observations; with `concentrated`, their damage is added to it. Both
    only read the rounds. A `level0` plays both teams through the motor.

    `tasks` are the goals of the first and the second seat. The learner sits in the first seat; with `swapped` the
    two policies change seats, so the learner has the second seat's goal and team."""
    outcome = _simulate(
        sim_map,
        config,
        learner,
        other,
        tasks,
        episode,
        seed,
        tables,
        observed,
        swapped,
        concentrated=concentrated,
        blasts=blasts,
        level0=level0,
    )
    score, kills, deaths = outcome.scores()
    if swapped:
        return 1.0 - score, deaths, kills
    return score, kills, deaths


def play_setup(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level1Config,
    policy: PolicyFactory,
    tasks: tuple[Task, Task],
    episode: Level1Episode,
    seed: int,
    tables: ExplosiveTables | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """One simulated group of `policy` on both seats, scored twice: the first seat's score of each round with
    `tasks` as the goals, and with the goals on the other teams. The teams keep their seats and moves; only the
    goals change sides.

    Scoring one round under both goal orders is valid only because the scripted benchmark ignores `task.kind`
    and reads only `task.area`. On a weapon cache it reads the goal (one side attacks), so that setup is simulated once
    per goal order."""
    if tasks[0].cache:
        first, second = (
            _simulate(sim_map, config, policy, policy, goals, episode, seed, tables, None, False)
            for goals in (tasks, (tasks[1], tasks[0]))
        )
        return first.scores()[0], second.scores()[0]
    outcome = _simulate(sim_map, config, policy, policy, tasks, episode, seed, tables, None, False)
    return outcome.scores(tasks)[0], outcome.scores((tasks[1], tasks[0]))[0]


class LiveLevel0(NamedTuple):
    """A level 0 that plays both seats through the motor (`mapgen.sim.level0hook.Level0Hook`) in the exam's
    rounds: the plug, the hull field of each region, the size of the ray ring and the `path` and `sha256` of the
    pinned level-0 checkpoint it plays (None for the scripted level 0). Without one the learners walk the batch's
    way, and the exam reports the observations that need level 0's output as not measured."""

    plug: Level0Plug
    hull_field_for: Callable[[SimMap], HullField | None]
    rays: int = 0
    checkpoint: Mapping[str, str] | None = None


def live_arguments(level0: LiveLevel0 | None, sim_map: SimMap) -> dict[str, Any]:
    """The `Level1Env` keyword arguments that play the learners through `level0` on `sim_map`; none without one.
    Every training and exam world is built with these, so a map whose walls would not decide sight is refused here
    (`mapgen.sim.sight.require_walls`)."""
    if level0 is None:
        require_walls(sim_map)
        return {}
    field = level0.hull_field_for(sim_map)
    require_walls(sim_map, field)
    return {"level0": level0.plug, "hull_field": field, "rays": level0.rays}


def opponent_policy(env: Level1Env, task: Task, other: PolicyFactory) -> Level1Policy:
    """The policy of the learner's opponent: `other`, or one that does nothing where the task leaves the cache
    unguarded."""
    return other(env, task) if task.guarded else IdleLevel1Policy(env)


def _simulate(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level1Config,
    learner: PolicyFactory,
    other: PolicyFactory,
    tasks: tuple[Task, Task],
    episode: Level1Episode,
    seed: int,
    tables: ExplosiveTables | None,
    observed: Counts | None,
    swapped: bool,
    play_seed: int | None = None,
    concentrated: Concentration | None = None,
    blasts: BlastTally | None = None,
    level0: LiveLevel0 | None = None,
) -> Outcome:
    """Play the rounds of one group and return what happened, ready to be scored. With `play_seed` the starts stay
    those of `seed` and the rest of the randomness of the rounds comes from `play_seed` (`Level1Env`)."""
    config = replace(config, opponents="goals")
    if swapped and config.stock_team is not None:
        # The server's kits stay with the other policy when the two change seats.
        config = replace(config, stock_team=LEARNER_TEAM if config.stock_team == OPPONENT_TEAM else OPPONENT_TEAM)
    round_map, config = cache_round(sim_map, config, tasks)
    env = Level1Env(
        round_map,
        config,
        seed,
        episode=episode,
        explosive_tables=tables,
        play_seed=play_seed,
        # Also where nobody counts it: the plays of the exam are one program.
        record_blast_damage=config.live_grenades,
        **live_arguments(level0, sim_map),
    )
    give_orders(env, tasks, seed)
    if swapped:
        own, enemy = opponent_policy(env, tasks[0], other), learner(env, tasks[1])
    else:
        own, enemy = learner(env, tasks[0]), opponent_policy(env, tasks[1], other)
    seat = OPPONENT_TEAM if swapped else LEARNER_TEAM
    mine = tasks[1] if swapped else tasks[0]
    recorder = None
    if observed is not None:
        recorder = Recorder(env, seat, mine.kind, mine.area)
    entries = outcome_entries(env)
    if recorder is not None:
        entries += recorder.entries
    if concentrated is not None:
        entries += [("core", n) for n in ("health", "respawns")]
    played = film(env, (own, enemy), entries, blasts=seat)
    if concentrated is not None:
        concentrated.add(played, env.batch.team, seat)
    if blasts is not None:
        blasts.add(played.blasts)
    if observed is not None and recorder is not None:
        for recording in recorder.recordings(played):
            count_round(observed, recording)
    return Outcome(env, tasks, played)


def group_inputs(  # noqa: PLR0917
    regions: Sequence[SimMap],
    config: Level1Config,
    group: int,
    seed: int,
    cache_share: float = 0.0,
    supply_share: float = 0.0,
    *,
    unguarded_share: float = 0.0,
) -> tuple[SimMap, tuple[Task, Task], int]:
    """The region, the goals of the two teams and the seed of the game `group`. With the chance `cache_share` the goal
    is a weapon cache in a place that an attacker can throw at (`cache_sites`), if the region has one; the draws of the
    other games stay the same. The first team attacks it: training plays each game with the learner on either side.
    With the chance `supply_share` a game with another goal has a supply place in the goal's area instead: the first
    team must move there and the other one keeps it out (`mapgen.sim.level1supply`).

    In a stage with a cache every game is about one, in the regions that have a place for it. With the chance
    `unguarded_share` nobody defends it (`Task.guarded`). In the stage with charges a goal that is no cache is to take
    an area with the order to use the charge there."""
    if is_cache_stage(config):
        cache_share, regions = 1.0, with_sites(regions)
        if not regions:
            raise ExamError("the stage plays a weapon cache, and no region has a place that one can be thrown at from")
    charges = is_charge_stage(config.stage)
    if charges:
        cache_share, supply_share = CACHE_SHARE, 0.0
    sim_map = regions[group % len(regions)]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3, group]))
    area = int(rng.choice(sorted(a.id for a in sim_map.areas)))
    first, second = GOALS[group % len(GOALS)]
    urgency: float | Literal["sample"] = "sample" if config.task_urgency is None else config.task_urgency
    tasks = (Task(first, area, urgency), Task(second, area, urgency))
    game_seed = int(rng.integers(2**31 - 1))
    draw = np.random.default_rng(np.random.SeedSequence([seed, CACHE_STREAM, group]))
    if draw.uniform() < cache_share and (sites := cache_sites(sim_map)):
        site = int(draw.choice(sites))
        guarded = draw.uniform() >= unguarded_share
        tasks = (Task("take", site, urgency, cache=True), Task("hold", site, urgency, cache=True, guarded=guarded))
    elif charges:
        tasks = (Task("take", area, urgency, utility_kind="c4", utility_area=area), Task("hold", area, urgency))
    elif np.random.default_rng(np.random.SeedSequence([seed, SUPPLY_STREAM, group])).uniform() < supply_share:
        tasks = (Task("move", area, urgency, supply=True), Task("hold", area, urgency, supply=True))
    return sim_map, tasks, game_seed


@dataclass(frozen=True)
class PlayPool:
    """How `play_cell` spreads its groups over spawned worker processes: `workers` of them, each rebuilding the
    learner with `learner_maker()` and playing against `other` (a module-level function, so that it pickles). The
    tables and the hull fields go to the workers with each group; the observation tallies (`observed`,
    `concentrated`, `blasts`) are not collected there, so `play_cell` plays a call that asks for them in this
    process, as does a call with a level 0 that has no pinned checkpoint to load again."""

    workers: int
    learner_maker: Callable[[], PolicyFactory]
    other: PolicyFactory


# What each worker holds, set once when it starts.
_WORKER: dict[str, Any] = {}


def _start_play_worker(  # noqa: PLR0917
    regions: Sequence[SimMap],
    config: Level1Config,
    pool: PlayPool,
    skill: str,
    settings: GameSettings,
    seed: int,
    checkpoint: Mapping[str, str] | None,
) -> None:
    _WORKER.update(
        regions=regions, config=config, learner=pool.learner_maker(), other=pool.other, skill=skill,
        settings=settings, seed=seed, checkpoint=checkpoint,
    )  # fmt: skip


def _play_group_in_worker(
    group: int, tables: ExplosiveTables | None, fields: Mapping[int, HullField | None] | None
) -> list[tuple[float, float, float]]:
    w = _WORKER
    level0 = None
    if w["checkpoint"] is not None:
        from mapgen.sim.level1pin import played_level0  # noqa: PLC0415 - only a pinned level 0 needs it

        by_map = {id(w["regions"][i]): f for i, f in (fields or {}).items()}
        level0 = played_level0(w["checkpoint"])._replace(hull_field_for=lambda sim: by_map.get(id(sim)))
    return _play_seats(
        group, w["regions"], w["config"], w["learner"], w["other"], w["skill"], w["settings"], w["seed"],
        lambda _sim: tables, {} if level0 is None else {"level0": level0},
    )  # fmt: skip


def _play_seats(  # noqa: PLR0917
    group: int,
    regions: Sequence[SimMap],
    config: Level1Config,
    learner: PolicyFactory,
    other: PolicyFactory,
    skill: str,
    settings: GameSettings,
    seed: int,
    tables_for: TablesFor,
    extra: Mapping[str, Any],
) -> list[tuple[float, float, float]]:
    """The score, kills and deaths of one group of rounds, once for each seating, in the order they are played."""
    sim_map, tasks, group_seed = group_inputs(regions, config, group, seed)
    learners, opponents = config.team_sizes()
    seats = []
    for swapped in (False, True):
        # The knobs are those of the seats in order; the skill setting is the learner's, whichever seat it has.
        mine, theirs = (
            skill_knobs(skill, opponents if swapped else learners, group_seed),
            skill_knobs("mid", learners if swapped else opponents, group_seed + 1),
        )
        knobs = (*theirs, *mine) if swapped else (*mine, *theirs)
        score, k, d = play_group(
            sim_map,
            config,
            learner,
            other,
            tasks,
            Level1Episode(knobs, settings),
            group_seed,
            tables_for(sim_map),
            swapped=swapped,
            **extra,
        )
        seats.append((float(score.sum()), float(k.sum()), float(d.sum())))
    return seats


def play_cell(
    regions: Sequence[SimMap],
    config: Level1Config,
    learner: PolicyFactory,
    other: PolicyFactory,
    *,
    skill: str,
    settings: GameSettings,
    games: int,
    seed: int,
    tables_for: TablesFor = _no_tables,
    observed: Counts | None = None,
    concentrated: Concentration | None = None,
    blasts: BlastTally | None = None,
    level0: LiveLevel0 | None = None,
    pool: PlayPool | None = None,
) -> dict[str, float]:
    """At least `games` games of `learner` against `other` at a skill setting: win points, games, kills and deaths.
    Each setup is played as a pair, once with each seating, so the games come in twos of `rounds` rounds.
    `observed` collects the exam observations of the learner's rounds, `concentrated` their damage.

    With a `pool` of two or more workers the groups are played in worker processes and added up in group order, the
    order of the serial loop, so the result is the same bytes; `learner` and `other` are then not called here (the
    pool names them again for the workers)."""
    rounds = config.rounds
    points = kills = deaths = 0.0
    groups = math.ceil(games / (2 * rounds))
    ticker = startup.Ticker("games played")
    results: Iterator[list[tuple[float, float, float]]]
    serial_reason = None
    if observed or concentrated or blasts:
        serial_reason = "the call collects exam tallies"
    elif level0 is not None and level0.checkpoint is None:
        serial_reason = "its level 0 has no pinned checkpoint for a worker to load"
    if pool is not None and pool.workers > 1 and groups > 1 and serial_reason is not None:
        print(
            f"mapgen: {groups} groups play in this process, not in {pool.workers} workers: {serial_reason}",
            file=sys.stderr,
            flush=True,
        )
    if pool is not None and pool.workers > 1 and groups > 1 and serial_reason is None:
        results = _pooled_groups(regions, config, pool, skill, settings, seed, tables_for, level0, groups)
    else:
        extra: dict[str, Any] = {}
        if observed is not None:
            extra["observed"] = observed
        if concentrated is not None:
            extra["concentrated"] = concentrated
        if blasts is not None:
            extra["blasts"] = blasts
        if level0 is not None:
            extra["level0"] = level0
        results = (
            _play_seats(g, regions, config, learner, other, skill, settings, seed, tables_for, extra)
            for g in range(groups)
        )
    played = 0
    for group, seats in enumerate(results):
        ticker(group * 2 * rounds, groups * 2 * rounds)
        for score, k, d in seats:
            points += score
            kills += k
            deaths += d
            played += rounds
    return {
        "games": float(played),
        "points": points,
        "win_rate": points / played,
        "wilson_lower": wilson_lower(points, played),
        "kills": kills,
        "deaths": deaths,
        "exchange_ratio": kills / max(deaths, 1.0),
    }


def stage_exam(
    regions: Sequence[SimMap],
    config: Level1Config,
    learner: PolicyFactory,
    *,
    games: int,
    seed: int = EXAM_SEED,
    skill: str = "mid",
    tables_for: TablesFor = _no_tables,
) -> dict[str, Any]:
    """The numbers that the pass rules of a stage's declaration read: `learner` against the scripted benchmark, and the
    benchmark against itself on the same setups. `skill` is the learner's skill setting; its opponent stays at mid."""
    learner, scripted, _ = in_one_program(learner)
    cells = {
        who: play_cell(
            regions,
            config,
            policy,
            scripted,
            skill=level,
            settings=config.settings,
            games=games,
            seed=seed,
            tables_for=tables_for,
        )
        for who, policy, level in (("policy", learner, skill), ("scripted", scripted, "mid"))
    }
    return {"holdout": cells}


def kit_cells(
    regions: Sequence[SimMap],
    config: Level1Config,
    policy: PolicyFactory,
    benchmark: PolicyFactory,
    *,
    settings: GameSettings,
    games: int,
    seed: int,
    tables_for: TablesFor = _no_tables,
    level0: LiveLevel0 | None = None,
) -> dict[str, dict[str, float]]:
    """The policy against the benchmark at mid skill, once for each exam budget (its supply points as the key), and
    once against a side with the kits of the server's own bots (`STOCK_KEY`). The seed is the same in every cell, so
    only the kits differ."""
    variants = {str(points): replace(config, kit_budget=points) for points in EXAM_BUDGETS}
    variants[STOCK_KEY] = replace(config, kit_budget=EXAM_BUDGET, stock_team=OPPONENT_TEAM)
    return {
        name: play_cell(
            regions,
            played,
            policy,
            benchmark,
            skill="mid",
            settings=settings,
            games=games,
            seed=seed,
            tables_for=tables_for,
            level0=level0,
        )
        for name, played in variants.items()
    }


def _pooled_groups(  # noqa: PLR0917
    regions: Sequence[SimMap],
    config: Level1Config,
    pool: PlayPool,
    skill: str,
    settings: GameSettings,
    seed: int,
    tables_for: TablesFor,
    level0: LiveLevel0 | None,
    groups: int,
) -> Iterator[list[tuple[float, float, float]]]:
    """The seats of each group, in group order, played by `pool.workers` spawned processes (closed when the
    iterator ends or is dropped)."""
    checkpoint = None if level0 is None else level0.checkpoint
    index = {id(sim): i for i, sim in enumerate(regions)}
    jobs = []
    for group in range(groups):
        sim_map = group_inputs(regions, config, group, seed)[0]
        field = None if level0 is None else {index[id(sim_map)]: level0.hull_field_for(sim_map)}
        jobs.append((group, tables_for(sim_map), field))
    context = multiprocessing.get_context("spawn")
    with worker_pool(
        ProcessPoolExecutor,
        max_workers=min(pool.workers, groups),
        mp_context=context,
        initializer=sprinklers.shared(_start_play_worker),
        initargs=(regions, config, pool, skill, settings, seed, checkpoint),
    ) as executor:
        futures = [executor.submit(_play_group_in_worker, *job) for job in jobs]
        for future in futures:
            yield future.result()


def _setup_group(  # noqa: PLR0917
    benchmark: PolicyFactory,
    sim_map: SimMap,
    config: Level1Config,
    settings: GameSettings,
    seed: int,
    group: int,
    tables: ExplosiveTables | None,
) -> tuple[str, dict[str, float]]:
    """One simulated group of a region's setup, scored under both goal orders: the pair's name and what each goal
    and the draws gained, in rounds."""
    learners, opponents = config.team_sizes()
    sim_map, tasks, group_seed = group_inputs([sim_map], config, group, seed)
    first, second = tasks[0].kind, tasks[1].kind
    pair = next(f"{a} vs {b}" for a, b in GOAL_PAIRS if {first, second} == {a, b})
    gained = {first: 0.0, second: 0.0, "draw": 0.0}
    knobs = (*skill_knobs("mid", learners, group_seed), *skill_knobs("mid", opponents, group_seed + 1))
    # One simulated group, scored under both goal orders: the teams keep their seats and the goals change
    # sides, so a team's own advantage shows apart from the goal's.
    scores = play_setup(sim_map, config, benchmark, tasks, Level1Episode(knobs, settings), group_seed, tables)
    for goals, score in zip((tasks, (tasks[1], tasks[0])), scores, strict=True):
        # `score` is the first seat's: a win counts for the goal that seat has in this order.
        gained[goals[0].kind] += float((score == 1.0).sum())
        gained[goals[1].kind] += float((score == 0.0).sum())
        gained["draw"] += float((score == 0.5).sum())
    return pair, gained


def _setup_group_in_worker(region: int, group: int) -> tuple[str, dict[str, float]]:
    w = _WORKER
    return _setup_group(
        w["factories"][BENCHMARK_NAME], w["regions"][region], w["config"], w["settings"], w["seed"], group,
        w["tables"][region],
    )  # fmt: skip


def setup_balance(
    benchmark: PolicyFactory,
    regions: Sequence[SimMap],
    config: Level1Config,
    *,
    settings: GameSettings,
    games: int,
    seed: int,
    tables_for: TablesFor = _no_tables,
    workers: int = 1,
    makers: Mapping[str, Callable[[], PolicyFactory]] | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """How lopsided each setup is: the scripted benchmark on both sides, per region and goal pair.

    The result maps region name to the pair's name (`take vs hold`) to the share of rounds each goal's side won
    (by goal name) and the share nobody won (`draw`), with the rounds played. Each pair is played with the goals on
    either team, at least `games` rounds in all. Nothing is filtered: a lopsided setup is only shown.

    With `workers` of two or more and a picklable `makers` entry for the benchmark, the groups play in the worker
    processes of the Elo games; the counts are whole rounds, so the result is the same bytes as one process.
    """
    rounds = config.rounds
    groups = len(GOALS) * max(1, math.ceil(games / (rounds * len(GOALS))))
    ordered = sorted(with_sites(regions) if is_cache_stage(config) else regions, key=lambda m: m.map_name)
    total = groups * len(ordered)
    ticker = startup.Ticker("setup balance groups played")
    results: Iterator[tuple[str, dict[str, float]]]
    if workers > 1 and makers is not None and BENCHMARK_NAME in makers and total > 1:
        results = _pooled_setup_groups(ordered, config, settings, seed, tables_for, groups, workers, makers)
    else:
        results = (
            _setup_group(benchmark, region, config, settings, seed, group, tables_for(region))
            for region in ordered
            for group in range(groups)
        )
    balance: dict[str, dict[str, dict[str, float]]] = {}
    played = 0
    for region in ordered:
        counts: dict[str, dict[str, float]] = {f"{a} vs {b}": {a: 0.0, b: 0.0, "draw": 0.0} for a, b in GOAL_PAIRS}
        for _group in range(groups):
            ticker(played, total)
            played += 1
            pair, gained = next(results)
            for kind, count in gained.items():
                counts[pair][kind] += count
        balance[region.map_name] = {
            pair: {**{k: v / sum(cell.values()) for k, v in cell.items()}, "rounds": sum(cell.values()) / 2}
            for pair, cell in counts.items()
            if sum(cell.values())  # a stage with a cache plays only `take vs hold`
        }
    return balance


def _pooled_setup_groups(  # noqa: PLR0917
    ordered: Sequence[SimMap],
    config: Level1Config,
    settings: GameSettings,
    seed: int,
    tables_for: TablesFor,
    groups: int,
    workers: int,
    makers: Mapping[str, Callable[[], PolicyFactory]],
) -> Iterator[tuple[str, dict[str, float]]]:
    """`_setup_group` of every group of every region, in region and group order, played by spawned workers."""
    with _elo_executor(ordered, config, settings, seed, tables_for, workers, groups * len(ordered), makers) as pool:
        futures = [
            pool.submit(_setup_group_in_worker, region, group)
            for region in range(len(ordered))
            for group in range(groups)
        ]
        for future in futures:
            yield future.result()


class MadeFactory:
    """A policy factory that builds its policy from `maker()` on first use, so a pickled one carries only `maker`
    (a module-level function or a `functools.partial` of one): the opponent of a pooled Elo pair."""

    def __init__(self, maker: Callable[[], PolicyFactory]) -> None:
        self._maker = maker
        self._factory: PolicyFactory | None = None

    def __call__(self, env: Level1Env, task: Task) -> Level1Policy:
        if self._factory is None:
            self._factory = self._maker()
        return self._factory(env, task)


def _start_elo_worker(  # noqa: PLR0917
    regions: Sequence[SimMap],
    config: Level1Config,
    settings: GameSettings,
    makers: Mapping[str, Callable[[], PolicyFactory]],
    tables: Sequence[ExplosiveTables | None],
    seed: int,
) -> None:
    factories: dict[str, PolicyFactory] = {n: MadeFactory(m) for n, m in makers.items()}
    if (benchmark := factories.get(BENCHMARK_NAME)) and (checkpoint := factories.get(CHECKPOINT_NAME)):
        factories = {n: in_one_program(f, benchmark).policy for n, f in factories.items()}
        factories[BENCHMARK_NAME] = in_one_program(checkpoint, benchmark).benchmark
    _WORKER.update(
        regions=regions, config=config, settings=settings, factories=factories,
        tables=tables, seed=seed,
    )  # fmt: skip


def _play_elo_group(pair: tuple[str, str], seed: int, group: int) -> list[tuple[float, float, float]]:
    w = _WORKER
    by_map = {id(sim): w["tables"][i] for i, sim in enumerate(w["regions"])}
    return _play_seats(
        group, w["regions"], w["config"], w["factories"][pair[0]], w["factories"][pair[1]], "mid", w["settings"],
        seed, lambda sim: by_map[id(sim)], {},
    )  # fmt: skip


def _elo_executor(  # noqa: PLR0917
    regions: Sequence[SimMap],
    config: Level1Config,
    settings: GameSettings,
    seed: int,
    tables_for: TablesFor,
    workers: int,
    tasks: int,
    makers: Mapping[str, Callable[[], PolicyFactory]],
) -> Any:
    """Spawned workers that each hold the regions, the config, the policy makers and the tables of every region,
    sent once when the worker starts (not with each task)."""
    tables = [tables_for(sim) for sim in regions]
    return worker_pool(
        ProcessPoolExecutor,
        max_workers=min(workers, tasks),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=sprinklers.shared(_start_elo_worker),
        initargs=(regions, config, settings, makers, tables, seed),
    )


def _pooled_pairs(  # noqa: PLR0917
    pairs: Sequence[tuple[str, str]],
    seeds: Mapping[tuple[str, str], int],
    regions: Sequence[SimMap],
    config: Level1Config,
    settings: GameSettings,
    tables_for: TablesFor,
    games: int,
    workers: int,
    makers: Mapping[str, Callable[[], PolicyFactory]],
) -> Iterator[tuple[str, str, float]]:
    """`(a, b, win rate of a)` of each pair in order, every group of every pair played by one set of spawned
    workers (`games` groups per pair, each with both seatings: the points are added up in group order, as in
    `play_cell`)."""
    ticker = startup.Ticker("elo games played")
    total = len(pairs) * games
    with _elo_executor(regions, config, settings, 0, tables_for, workers, total, makers) as executor:
        futures = [[executor.submit(_play_elo_group, pair, seeds[pair], g) for g in range(games)] for pair in pairs]
        finished = 0
        for pair, row in zip(pairs, futures, strict=True):
            points = 0.0
            for future in row:
                seats = future.result()
                finished += 1
                ticker(2 * finished, 2 * total)
                points += sum(score for score, _, _ in seats)
            yield pair[0], pair[1], points / (2 * games)


def elo_ratings(
    pool: Mapping[str, PolicyFactory],
    regions: Sequence[SimMap],
    config: Level1Config,
    *,
    games: int,
    settings: GameSettings,
    seed: int,
    tables_for: TablesFor = _no_tables,
    workers: int = 1,
    makers: Mapping[str, Callable[[], PolicyFactory]] | None = None,
) -> dict[str, float]:
    """The Bradley-Terry ratings of the pool, with the scripted benchmark fixed at 1000; every pair plays `games`.

    Each pair plays its games in one `play_cell` call: group `g` is the `g`-th region and goal pair, with both
    seatings. With `workers` of two or more and a picklable `makers` entry for every name of the pool, the groups
    of a pair play in the worker processes of `play_cell` (the same bytes as one process). Each pair prints a
    progress line, and `play_cell` prints one while its groups play."""
    elo = EloPool(seed)
    for name in pool:
        if name != BENCHMARK_NAME:
            elo.add(name)
    one_game = replace(config, rounds=1)
    pairs = list(itertools.combinations(sorted(elo.players), 2))
    seeds = {(a, b): random.Random(f"{seed}:{a}:{b}").randrange(2**31) for a, b in pairs}
    started = time.monotonic()

    def record(done: int, a: str, b: str, win_rate: float) -> None:
        elo.record(MatchResult(a, b, games, win_rate * games))
        spent = time.monotonic() - started
        left = spent / done * (len(pairs) - done)
        print(
            f"mapgen: elo pair {done} of {len(pairs)}: {a} vs {b}, score {win_rate:.3f}, "
            f"{spent:.0f} s so far, about {left:.0f} s left",
            file=sys.stderr,
            flush=True,
        )

    if workers > 1 and makers is not None and games > 1:
        # One set of worker processes plays every pair, so JAX compiles once per worker, not once per pair.
        for done, (a, b, win_rate) in enumerate(
            _pooled_pairs(pairs, seeds, regions, one_game, settings, tables_for, games, workers, makers), 1
        ):
            record(done, a, b, win_rate)
        return elo.ratings()
    for done, (a, b) in enumerate(pairs, 1):
        cell = play_cell(
            regions,
            one_game,
            pool[a],
            pool[b],
            skill="mid",
            settings=settings,
            games=2 * games,
            seed=seeds[(a, b)],
            tables_for=tables_for,
        )
        record(done, a, b, cell["win_rate"])
    return elo.ratings()


def order_cells(
    policy: PolicyFactory,
    regions: Sequence[SimMap],
    config: Level1Config,
    *,
    settings: GameSettings,
    games: int,
    seed: int,
    benchmark: PolicyFactory,
    tables_for: TablesFor,
) -> dict[str, Any]:
    """The cells of a stage with the contract switch on, by their report keys. No pass rule reads the last two."""
    from mapgen.sim.level1pickup import repeated_pickups  # noqa: PLC0415 (it imports this module)
    from mapgen.sim.level1progress import progress_under_fire  # noqa: PLC0415 (it imports this module)
    from mapgen.sim.level1route import route_choice  # noqa: PLC0415 (it imports this module)
    from mapgen.sim.level1utility import utility_orders  # noqa: PLC0415 (it imports this module)

    # The goals of these cells are areas, in every stage.
    config = area_rounds(config)
    same: dict[str, Any] = {"settings": settings, "games": games, "seed": seed}
    with own_programs():  # its teams have other sizes
        progress = progress_under_fire(policy, regions, config, benchmark=benchmark, tables_for=tables_for, **same)
    with own_programs():
        route = route_choice(policy, config, **same)
    return {
        PROGRESS_KEY: progress,
        ROUTE_KEY: route,
        UTILITY_KEY: utility_orders(policy, regions, config, tables_for=tables_for, **same),
        PICKUP_KEY: repeated_pickups(policy, regions, config, tables_for=tables_for, **same),
    }


def pass_rules(report: Mapping[str, Any], budget_ms: float) -> dict[str, bool]:
    """Each numeric pass rule and whether it holds, from the cells of `report`."""
    policy, warm, bench = (report["cells"][k] for k in ("policy", INITIAL_POLICY_NAME, "benchmark"))
    elo = report["elo"]
    earlier = [v for k, v in elo.items() if k not in (CHECKPOINT_NAME, INITIAL_POLICY_NAME, BENCHMARK_NAME)]
    rate = {s: policy[s]["win_rate"] for s in SETTINGS_SKILLS}
    sweep = report["sweeps"]
    centre = sweep.get("centre_rate", rate["mid"])
    return {
        "beats_benchmark_at_every_skill": all(
            policy[s]["win_rate"] >= MIN_WIN_RATE - 1e-9 and policy[s]["wilson_lower"] > 0.5 for s in SETTINGS_SKILLS
        ),
        "beats_warm_start_at_every_skill": all(
            policy[s]["win_rate"] >= warm[s]["win_rate"] + WARM_START_MARGIN - 1e-9 for s in SETTINGS_SKILLS
        ),
        "elo_over_warm_start": elo[CHECKPOINT_NAME] >= elo[INITIAL_POLICY_NAME] + ELO_OVER_WARM_START - 1e-9
        and (not earlier or elo[CHECKPOINT_NAME] >= max(earlier) - ELO_UNDER_BEST_EARLIER - 1e-9),
        "monotone_in_skill": all(rate[b] >= rate[a] - MONOTONE_SLACK - 1e-9 for a, b in itertools.pairwise(SKILLS)),
        "exchange_ratio_at_least_benchmark": all(
            policy[s]["exchange_ratio"] >= bench[s]["exchange_ratio"] - 1e-9 for s in SETTINGS_SKILLS
        ),
        "sweeps_stay_sensible": all(
            v["win_rate"] >= SWEEP_FLOOR - 1e-9 and v["win_rate"] >= centre - SWEEP_DROP - 1e-9
            for k, v in sweep["points"].items()
        ),
        "within_inference_budget": report["inference"]["p99_ms"] < budget_ms,
        # In a stage with a weapon cache: the rules of its cell (`mapgen.sim.level1cacheexam`).
        **report.get(CACHE_KEY, {}).get("rules", {}),
        # In the stage with charges: the rules of its cell (`mapgen.sim.level1chargeexam`).
        **report.get(CHARGE_KEY, {}).get("rules", {}),
        # With the contract switch: the rules of the "progress under fire" cell (`mapgen.sim.level1progress`).
        **report.get(PROGRESS_KEY, {}).get("rules", {}),
        # With the contract switch: the rules of the route-choice cell (`mapgen.sim.level1route`).
        **report.get(ROUTE_KEY, {}).get("rules", {}),
    }


def card_lines(report: Mapping[str, Any]) -> list[str]:
    """The progress card lines of the exam, in plain words."""
    cells = report["cells"]
    mid = round(100 * cells["policy"]["mid"]["win_rate"])
    warm = round(100 * cells[INITIAL_POLICY_NAME]["mid"]["win_rate"])
    rating = round(report["elo"][CHECKPOINT_NAME])
    verdict = "passed" if report["passed"] else "not passed"
    return [
        f"level 1: wins {mid}% of games against the scripted benchmark at mid skill, the warm start {warm}%",
        f"Elo {rating} against the frozen pool",
        f"exam {verdict}",
    ]


def run(
    policy: PolicyFactory,
    *,
    warm_start: PolicyFactory,
    regions: Sequence[SimMap],
    inference_p99_ms: float,
    earlier: Mapping[str, PolicyFactory] | None = None,
    benchmark: PolicyFactory = scripted_benchmark,
    config: Level1Config | None = None,
    episodes: int = DEFAULT_EPISODES,
    elo_games: int = DEFAULT_ELO_GAMES,
    seed: int = EXAM_SEED,
    budget_ms: float = DEFAULT_BUDGET_MS,
    tables_for: TablesFor = _no_tables,
    intent_limits: Mapping[str, Mapping[str, float]] | None = None,
    previous_observations: Mapping[str, Any] | None = None,
    level0: LiveLevel0 | None = None,
    elo_workers: int = 1,
    elo_makers: Mapping[str, Callable[[], PolicyFactory]] | None = None,
) -> dict[str, Any]:
    """Sit `policy` on the exam in the hold-out `regions` (maps of regions) against the benchmark.

    `intent_limits` are the limits of the intent error by skill setting (`path_error`, `aim_error`): the scripted
    benchmark's value of the pinned level-0 checkpoint's exam (`mapgen.sim.level2pin.intent_limits`); a setting or
    a measure with no limit cannot raise the alert. `previous_observations` are the `observations` of the earlier
    checkpoint's report: the alert of the intent error reads both, and no pass rule does.

    `level0` plays the policy's seat through a level 0 (`LiveLevel0`) in the games of the cells and sweep points
    (not in the Elo games or the setup balance), and only the games where the policy has that seat are recorded.

    `warm_start` and `earlier` (the last checkpoints of the stage, by name) are the frozen pool the Elo is fitted
    against, with the benchmark. `inference_p99_ms` is p99 per tick from the inference benchmark of the checkpoint.
    """
    if not regions:
        raise ExamError("the exam needs at least one hold-out region")
    if episodes < 1 or elo_games < 1:
        raise ExamError("episodes and elo_games must each be at least 1")
    if not math.isfinite(inference_p99_ms) or inference_p99_ms < 0.0:
        raise ExamError("inference_p99_ms must be a finite time of at least 0")
    earlier = dict(earlier or {})
    reserved = {CHECKPOINT_NAME, INITIAL_POLICY_NAME, BENCHMARK_NAME}
    if reserved & earlier.keys():
        raise ExamError(f"earlier checkpoints cannot be named {sorted(reserved)}")
    config = config or Level1Config(stage=LEVEL1_1V1.stage, episode_seconds=DEFAULT_SECONDS)
    warm_start = in_one_program(warm_start, benchmark).policy
    earlier = {name: in_one_program(past, benchmark).policy for name, past in earlier.items()}
    policy, benchmark, _ = in_one_program(policy, benchmark)
    if config.drawn_kits:
        config = replace(config, kit_budget=EXAM_BUDGET, kit_rows=KIT_ROWS)
    swept, not_swept = sweep_plan(config)
    centre = centre_settings(config.settings, swept)
    counted = {s: Counts() for s in SETTINGS_SKILLS}
    damage = {s: Concentration() for s in SETTINGS_SKILLS} if config.combat else {}
    blasted = {s: BlastTally() for s in SETTINGS_SKILLS}
    try:
        who = {"policy": policy, INITIAL_POLICY_NAME: warm_start, "benchmark": benchmark}
        cells = {
            name: {
                s: play_cell(
                    regions,
                    config,
                    factory,
                    benchmark,
                    skill=s,
                    settings=centre,
                    games=episodes,
                    seed=seed,
                    tables_for=tables_for,
                    observed=counted[s] if name == "policy" else None,
                    concentrated=damage.get(s) if name == "policy" else None,
                    blasts=blasted[s] if name == "policy" and config.live_grenades else None,
                    level0=level0,
                )
                for s in SETTINGS_SKILLS
            }
            for name, factory in who.items()
        }
        points = {
            name: play_cell(
                regions,
                config,
                policy,
                benchmark,
                skill="mid",
                settings=s,
                games=episodes,
                seed=seed,
                tables_for=tables_for,
                level0=level0,
            )
            for name, s in sweep_points(config.settings, swept).items()
        }
        pool: dict[str, PolicyFactory] = {
            BENCHMARK_NAME: benchmark,
            INITIAL_POLICY_NAME: warm_start,
            **earlier,
            CHECKPOINT_NAME: policy,
        }
        with own_programs():  # only these games have one round
            ratings = elo_ratings(
                pool,
                regions,
                config,
                games=elo_games,
                settings=centre,
                seed=seed,
                tables_for=tables_for,
                workers=elo_workers,
                makers=elo_makers,
            )
        balance = setup_balance(
            benchmark,
            regions,
            config,
            settings=centre,
            games=elo_games,
            seed=seed,
            tables_for=tables_for,
            workers=elo_workers,
            makers=elo_makers,
        )
        kits = None
        if config.drawn_kits:
            kits = kit_cells(
                regions,
                config,
                policy,
                benchmark,
                settings=centre,
                games=episodes,
                seed=seed,
                tables_for=tables_for,
                level0=level0,
            )
        cache = None
        if is_cache_stage(config):
            from mapgen.sim.level1cacheexam import cache_attack  # noqa: PLC0415 (it imports this module)

            with own_programs():
                cache = cache_attack(
                    policy,
                    regions,
                    config,
                    settings=centre,
                    games=episodes,
                    seed=seed,
                    benchmark=benchmark,
                    tables_for=tables_for,
                    level0=level0,
                )
        ordered: dict[str, Any] = {}
        if config.contract:
            ordered = order_cells(
                policy,
                regions,
                config,
                settings=centre,
                games=episodes,
                seed=seed,
                benchmark=benchmark,
                tables_for=tables_for,
            )
        charge = None
        if is_charge_stage(config.stage):
            from mapgen.sim.level1chargeexam import charge_orders  # noqa: PLC0415 (it imports this module)

            charge = charge_orders(
                policy,
                regions,
                config,
                settings=centre,
                games=episodes,
                seed=seed,
                benchmark=benchmark,
                tables_for=tables_for,
                level0=level0,
            )
    except Level1EnvError as error:
        raise ExamError(str(error)) from error
    report: dict[str, Any] = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "stage": config.stage.name,
        "seed": seed,
        "episodes": episodes,
        "elo_games": elo_games,
        "seconds": config.episode_seconds,
        "regions": sorted(m.map_name for m in regions),
        "cells": cells,
        # Information only: no pass rule reads them.
        "observations": {
            s: {
                **observations(
                    counted[s],
                    (intent_limits or {}).get(s),
                    ((previous_observations or {}).get(s) or {}).get("intent_error"),
                ),
                "blast_damage": blasted[s].report() if config.live_grenades else {"not_measured": NOT_MEASURED},
            }
            for s in SETTINGS_SKILLS
        },
        "setup_balance": balance,
        "damage_concentration": {s: damage[s].report() if damage else NOT_APPLICABLE for s in SETTINGS_SKILLS},
        "sweeps": {
            "points": points,
            "not_swept": dict(sorted(not_swept.items())),
            **({"centre_rate": points[f"{swept[0]}/centre"]["win_rate"]} if swept else {}),
        },
        # Damage is not in the cores yet: kills stand in for it in the exchange ratio.
        "exchange_ratio_counts": "kills",
        "elo": {k: round(v, 3) for k, v in sorted(ratings.items())},
        "inference": {"p99_ms": inference_p99_ms, "budget_ms": budget_ms},
        **({KITS_KEY: kits} if kits is not None else {}),
        **({CACHE_KEY: cache} if cache is not None else {}),
        **({CHARGE_KEY: charge} if charge is not None else {}),
        **ordered,
    }
    report["rules"] = pass_rules(report, budget_ms)
    report["passed"] = all(report["rules"].values())
    return report


def report_bytes(report: Mapping[str, Any]) -> bytes:
    return dumps(report)


def write(report: Mapping[str, Any], run_dir: Path) -> Path:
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
    "LiveLevel0",
    "PolicyFactory",
    "Task",
    "card_lines",
    "live_arguments",
    "pass_rules",
    "report_bytes",
    "run",
    "scripted_benchmark",
    "setup_balance",
    "skill_knobs",
    "sweep_plan",
    "sweep_points",
    "wilson_lower",
    "write",
]
