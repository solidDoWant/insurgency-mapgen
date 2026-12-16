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
   drop when ordered.

Every seed is fixed, so the same policies give the same bytes.
"""

from __future__ import annotations

import itertools
import math
import multiprocessing
import random
import sys
import time
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, cast

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import startup
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.elo import BENCHMARK_NAME, EloPool, MatchResult
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.hullfield import HullField
from mapgen.sim.inferbench import DEFAULT_BUDGET_MS
from mapgen.sim.level1blast import NOT_MEASURED, BlastTally
from mapgen.sim.level1concentration import NOT_APPLICABLE, Concentration
from mapgen.sim.level1env import (
    KNOB_NAMES,
    KNOB_RANGES,
    LEARNER_TEAM,
    OPPONENT_TEAM,
    Action,
    Level0Plug,
    Level1Config,
    Level1Env,
    Level1EnvError,
    Level1Episode,
    Observation,
)
from mapgen.sim.level1games import step_games
from mapgen.sim.level1observations import Counts, Recorder, count_round, observations
from mapgen.sim.level1order import URGENCY_STREAM, GoalOrder
from mapgen.sim.level1policy import Level1Policy, ScriptedLevel1Policy
from mapgen.sim.map import SimMap
from mapgen.sim.settings import SETTING_RANGES, GameSettings, Level0Knobs
from mapgen.workerpool import worker_pool

SCHEMA_NAME: Final = "level1_exam"
SCHEMA_VERSION: Final = 8
RESULTS_NAME: Final = "level1_exam.json"
EXAM_SEED: Final = 20261
WARM_START_NAME: Final = "warm_start"
CHECKPOINT_NAME: Final = "checkpoint"
SKILLS: Final = ("low", "mid", "high")
SETTINGS_SKILLS: Final = (*SKILLS, "mixed")
# The goals of the learner and of the other side; each pair is played with the learner on either side.
GOAL_PAIRS: Final = (("take", "hold"), ("move", "hold"), ("leave", "take"))
GOALS: Final = tuple(itertools.chain.from_iterable((p, p[::-1]) for p in GOAL_PAIRS))
DEFAULT_EPISODES: Final = 2000
DEFAULT_ELO_GAMES: Final = 200
DEFAULT_SECONDS: Final = 20.0
MIN_WIN_RATE: Final = 0.55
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
# The report key of the utility orders (`mapgen.sim.level1utility`), present only with the contract switch on.
UTILITY_KEY: Final = "utility_orders"
# The knob ends that are the worst and the best of the training range.
_WORST: Final = {"reaction_time": 1, "aim_spread": 1, "tracking_lag": 1, "turn_rate": 0}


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
    """The frozen benchmark: the scripted policy moves to the goal's area, whatever the goal."""
    return ScriptedLevel1Policy(env, task.area)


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
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    out = []
    for _ in range(count):
        values: dict[str, float] = {}
        for name in KNOB_NAMES:
            low, high = KNOB_RANGES[name]
            if skill == "mixed":
                values[name] = float(rng.uniform(low, high))
            else:
                worst, best = (high, low) if _WORST[name] else (low, high)
                values[name] = {"low": worst, "mid": (low + high) / 2.0, "high": best}[skill]
        out.append(Level0Knobs(**values))
    return tuple(out)


# The server settings level 1 sees (the design's list): the exam field, the `GameSettings` field that holds it and
# whether it applies only when the stage has respawns. A setting is swept when `SETTING_RANGES` has a range for
# its field and the stage turns on what it needs; otherwise the report lists it as not swept, with the reason.
LISTED_SETTINGS: Final[dict[str, tuple[str, bool]]] = {
    "friendly_fire_explosives": ("friendly_fire_explosives", False),
    "bot_damage": ("bot_damage", False),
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


def goal_done(
    kind: str, area: int, ids: np.ndarray[Any, Any], alive: np.ndarray[Any, Any], mine: np.ndarray[Any, Any]
) -> np.ndarray[Any, Any]:
    """Whether each round's goal of `kind` on `area` is done now for the side `mine` (a mask of the agents).

    `ids` and `alive` are R x A. Move to: a bot of the side is alive in the area. Take: one is alive in it and no
    enemy is. Leave: one is alive and not in it. (Hold needs the whole episode: see `Outcome`.)"""
    inside = (ids == area) & alive
    own_in = (inside & mine).any(axis=1)
    enemy_in = (inside & ~mine).any(axis=1)
    if kind == "move":
        return np.asarray(own_in)
    if kind == "take":
        return np.asarray(own_in & ~enemy_in)
    if kind == "leave":
        return np.asarray((alive & ~inside & mine).any(axis=1))
    raise ExamError(f"unknown goal {kind!r}")


class Outcome:
    """What the rounds of one group did: tracks whether either side ever took the area, then scores the goals."""

    def __init__(self, env: Level1Env, learner: Task, other: Task) -> None:
        self.env, self.tasks = env, (learner, other)
        self.took = np.zeros((2, env.config.rounds), np.bool_)

    def watch(self) -> None:
        batch = self.env.batch
        mine = batch.team == LEARNER_TEAM
        ids, alive = np.asarray(batch.area_ids), np.asarray(batch.state["alive"])
        area = self.tasks[0].area
        for side, mask in enumerate((mine, ~mine)):
            self.took[side] |= goal_done("take", area, ids, alive, mask)

    def scores(
        self, tasks: tuple[Task, Task] | None = None
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """The learner's score of each round (1, 0.5, 0), and its kills and deaths. `tasks` scores the same rounds
        with other goals on the two teams (the first team's goal first); the default is the goals of the game."""
        batch = self.env.batch
        mine = batch.team == LEARNER_TEAM
        ids, alive = np.asarray(batch.area_ids), np.asarray(batch.state["alive"])
        done = []
        for side, (task, mask) in enumerate(zip(tasks or self.tasks, (mine, ~mine), strict=True)):
            if task.kind == "hold":
                done.append(~self.took[1 - side] & (alive & mask).any(axis=1))
            else:
                done.append(goal_done(task.kind, task.area, ids, alive, mask))
        mine_done, other_done = done
        score = np.where(mine_done & ~other_done, 1.0, np.where(other_done & ~mine_done, 0.0, 0.5))
        deaths = self.env.death_counts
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
    only read the rounds. A `level0` plays the learners' team through the motor.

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
    and reads only `task.area`. If the benchmark ever reads the goal, simulate the setup once per goal order."""
    outcome = _simulate(sim_map, config, policy, policy, tasks, episode, seed, tables, None, False)
    return outcome.scores(tasks)[0], outcome.scores((tasks[1], tasks[0]))[0]


class LiveLevel0(NamedTuple):
    """A level 0 that plays the learners' seat through the motor (`mapgen.sim.level0hook.Level0Hook`) in the exam's
    rounds: the plug, the hull field of each region, the size of the ray ring and the `path` and `sha256` of the
    pinned level-0 checkpoint it plays (None for the scripted level 0). Without one the learners walk the batch's
    way, and the exam reports the observations that need level 0's output as not measured."""

    plug: Level0Plug
    hull_field_for: Callable[[SimMap], HullField | None]
    rays: int = 0
    checkpoint: Mapping[str, str] | None = None


def live_arguments(level0: LiveLevel0 | None, sim_map: SimMap) -> dict[str, Any]:
    """The `Level1Env` keyword arguments that play the learners through `level0` on `sim_map`; none without one."""
    if level0 is None:
        return {}
    return {"level0": level0.plug, "hull_field": level0.hull_field_for(sim_map), "rays": level0.rays}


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
    game = GameSpec(
        sim_map, config, learner, other, tasks, episode, seed, tables, observed, swapped, play_seed, concentrated,
        blasts, level0,
    )  # fmt: skip
    live = _LiveGame(game)
    while not live.env.done:
        a, b = live.decide()
        live.env.step(a, b)
        live.after()
    live.finish()
    return live.outcome


class GameSpec(NamedTuple):
    """The arguments of `play_group`, for one group of rounds in one seating."""

    sim_map: SimMap
    config: Level1Config
    learner: PolicyFactory
    other: PolicyFactory
    tasks: tuple[Task, Task]
    episode: Level1Episode
    seed: int
    tables: ExplosiveTables | None = None
    observed: Counts | None = None
    swapped: bool = False
    play_seed: int | None = None
    concentrated: Concentration | None = None
    blasts: BlastTally | None = None
    level0: LiveLevel0 | None = None


class _LiveGame:
    """One game being played: its env, the two policies and the trackers that watch it. The serial loop of
    `_simulate` and the lockstep loop of `play_groups` both drive it through `decide` and `after`, so the two read
    and record the same things in the same order."""

    def __init__(self, game: GameSpec) -> None:
        self.game = game
        swapped, tasks = game.swapped, game.tasks
        config = replace(game.config, opponents="goals")
        env = Level1Env(
            game.sim_map,
            config,
            game.seed,
            episode=game.episode,
            explosive_tables=game.tables,
            play_seed=game.play_seed,
            record_blast_damage=game.blasts is not None,
            **live_arguments(game.level0, game.sim_map),
        )
        self.env = env
        give_orders(env, tasks, game.seed)
        first, second = (game.other, game.learner) if swapped else (game.learner, game.other)
        self.own, self.enemy = first(env, tasks[0]), second(env, tasks[1])
        self.outcome = Outcome(env, *tasks)
        team = OPPONENT_TEAM if swapped else LEARNER_TEAM
        if game.blasts is not None:
            env.blast_watch = game.blasts.watch(env, team)
        mine = tasks[1] if swapped else tasks[0]
        self.recorder = None
        # The level 0 plays the first seat only, so a swapped game has no level-0 output of the policy to record.
        if game.observed is not None and not (game.level0 is not None and swapped):
            self.recorder = Recorder(env, team, mine.kind, mine.area)
        self.watch = None if game.concentrated is None else game.concentrated.watch(env, team)

    def prepare(self, deferred: list[tuple[_LiveGame, int, Observation]]) -> None:
        """Build both seats's observations and take their actions, in the order of the serial loop. A seat whose
        policy can decide for many games at once (`batch_key`) is not called here: its observation goes to
        `deferred` and `act_together` fills the action. The damage watch reads the state they act on."""
        self.actions: list[Action | None] = [None, None]
        for seat, (policy, team) in enumerate(((self.own, LEARNER_TEAM), (self.enemy, OPPONENT_TEAM))):
            obs = self.env.observation() if seat == 0 else self.env.observation(team)
            if hasattr(policy, "act_many"):
                deferred.append((self, seat, obs))
            else:
                self.actions[seat] = policy(obs)
        if self.watch is not None:
            self.watch.before()

    def decide(self) -> tuple[Action, Action]:
        """Both seats' actions for the next step, one policy call each: the serial reference."""
        a: Action = self.own(self.env.observation())
        b: Action = self.enemy(self.env.observation(OPPONENT_TEAM))
        if self.watch is not None:
            self.watch.before()
        return a, b

    def after(self) -> None:
        if self.watch is not None:
            self.watch.after()
        self.outcome.watch()
        if self.recorder is not None:
            self.recorder.step()

    def finish(self) -> None:
        if self.watch is not None:
            self.watch.finish()
        if self.game.observed is not None and self.recorder is not None:
            for recording in self.recorder.recordings():
                count_round(self.game.observed, recording)


def act_together(deferred: Sequence[tuple[_LiveGame, int, Observation]]) -> None:
    """Fill the actions of the deferred seats: the seats that share a network and its parameters (`batch_key`) are
    decided in one call over their observations."""
    by_key: dict[Hashable, list[tuple[_LiveGame, int, Observation]]] = {}
    for item in deferred:
        policy: Any = item[0].own if item[1] == 0 else item[0].enemy
        by_key.setdefault(policy.batch_key(), []).append(item)
    for items in by_key.values():
        first: Any = items[0][0].own if items[0][1] == 0 else items[0][0].enemy
        actions = first.act_many([obs for _, _, obs in items])
        for (game, seat, _), action in zip(items, actions, strict=True):
            game.actions[seat] = action


def play_groups(
    games: Sequence[GameSpec],
    finished: Callable[[], None] | None = None,
) -> list[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    """The games of `play_group`, played in lockstep: at each step every game that is not done builds its
    observations, calls its two policies, and the device ticks of all of them run together (`step_games`). The
    result of each game is what `play_group` gives for it, byte for byte. Games on one region step together;
    games on other regions are stepped as separate sets, so the device calls keep their shapes. A learned policy
    (one with `act_many`) is called once over the observations of all the games where it sits; any other policy is
    called once per game and seat. `finished` is called once as each game ends."""
    live = [_LiveGame(game) for game in games]
    sets: dict[int, list[_LiveGame]] = {}
    for item in live:
        sets.setdefault(id(item.game.sim_map), []).append(item)
    for members in sets.values():
        while True:
            running = [m for m in members if not m.env.done]
            if not running:
                break
            deferred: list[tuple[_LiveGame, int, Observation]] = []
            for m in running:
                m.prepare(deferred)
            act_together(deferred)
            step_games(
                [m.env for m in running],
                [cast(Action, m.actions[0]) for m in running],
                [cast(Action, m.actions[1]) for m in running],
                [LEARNER_TEAM] * len(running),
            )
            for m in running:
                m.after()
                if m.env.done and finished is not None:
                    finished()
    results = []
    for item in live:
        item.finish()
        score, kills, deaths = item.outcome.scores()
        results.append((1.0 - score, deaths, kills) if item.game.swapped else (score, kills, deaths))
    return results


def group_inputs(
    regions: Sequence[SimMap], config: Level1Config, group: int, seed: int
) -> tuple[SimMap, tuple[Task, Task], int]:
    sim_map = regions[group % len(regions)]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3, group]))
    area = int(rng.choice(sorted(a.id for a in sim_map.areas)))
    first, second = GOALS[group % len(GOALS)]
    urgency: float | Literal["sample"] = "sample" if config.task_urgency is None else config.task_urgency
    tasks = (Task(first, area, urgency), Task(second, area, urgency))
    return sim_map, tasks, int(rng.integers(2**31 - 1))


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


# The most groups (two games each) that play in lockstep at once, which bounds the memory of the live envs. On two
# real maps 8 groups of one region (16 live envs) passed the 4 GB cap of a local run; 3 groups stayed near 1.3 GB.
LOCKSTEP_GROUPS: Final = 3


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


def _play_groups_in_worker(
    groups: Sequence[int],
    tables: Mapping[int, ExplosiveTables | None],
    fields: Mapping[int, HullField | None] | None,
) -> list[list[tuple[float, float, float]]]:
    """`groups` played in lockstep; `tables` and `fields` are by region index."""
    w = _WORKER
    by_index = {id(sim): i for i, sim in enumerate(w["regions"])}
    level0 = None
    if w["checkpoint"] is not None:
        from mapgen.sim.level1pin import played_level0  # noqa: PLC0415 - only a pinned level 0 needs it

        by_map = {id(w["regions"][i]): f for i, f in (fields or {}).items()}
        level0 = played_level0(w["checkpoint"])._replace(hull_field_for=lambda sim: by_map.get(id(sim)))
    return _play_seats_together(
        groups, w["regions"], w["config"], w["learner"], w["other"], w["skill"], w["settings"], w["seed"],
        lambda sim: tables.get(by_index[id(sim)]), {} if level0 is None else {"level0": level0},
    )  # fmt: skip


def _seat_games(  # noqa: PLR0917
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
) -> list[GameSpec]:
    """The two games of one group, one for each seating, in the order they are played."""
    sim_map, tasks, group_seed = group_inputs(regions, config, group, seed)
    learners, opponents = config.team_sizes()
    games = []
    for swapped in (False, True):
        # The knobs are those of the seats in order; the skill setting is the learner's, whichever seat it has.
        mine, theirs = (
            skill_knobs(skill, opponents if swapped else learners, group_seed),
            skill_knobs("mid", learners if swapped else opponents, group_seed + 1),
        )
        knobs = (*theirs, *mine) if swapped else (*mine, *theirs)
        games.append(
            GameSpec(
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
        )
    return games


def _totals(
    scored: Sequence[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]],
) -> list[tuple[float, float, float]]:
    return [(float(score.sum()), float(k.sum()), float(d.sum())) for score, k, d in scored]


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
    """The score, kills and deaths of one group of rounds, once for each seating, in the order they are played.
    Each game is played alone (`play_group`); this is the reference that the lockstep path matches."""
    games = _seat_games(group, regions, config, learner, other, skill, settings, seed, tables_for, extra)
    return _totals([play_group(*game[:7], *game[7:10], concentrated=game.concentrated, blasts=game.blasts,
                               level0=game.level0) for game in games])  # fmt: skip


def _chunks(groups: int, size: int, regions: int) -> list[list[int]]:
    """The groups split into chunks of at most `size` that each share one region (`group_inputs` gives group `g` the
    region `g % regions`), so every device call of a chunk's lockstep carries all of its games."""
    chunks: list[list[int]] = []
    for first in range(min(regions, groups)):
        same = list(range(first, groups, regions))
        chunks.extend(same[start : start + size] for start in range(0, len(same), size))
    return chunks


def _play_seats_each(  # noqa: PLR0917
    groups: Sequence[int],
    regions: Sequence[SimMap],
    config: Level1Config,
    learner: PolicyFactory,
    other: PolicyFactory,
    skill: str,
    settings: GameSettings,
    seed: int,
    tables_for: TablesFor,
    extra: Mapping[str, Any],
    finished: Callable[[], None] | None = None,
) -> list[list[tuple[float, float, float]]]:
    out = []
    for g in groups:
        out.append(_play_seats(g, regions, config, learner, other, skill, settings, seed, tables_for, extra))
        for _ in out[-1]:
            if finished is not None:
                finished()
    return out


def _play_seats_together(  # noqa: PLR0917
    groups: Sequence[int],
    regions: Sequence[SimMap],
    config: Level1Config,
    learner: PolicyFactory,
    other: PolicyFactory,
    skill: str,
    settings: GameSettings,
    seed: int,
    tables_for: TablesFor,
    extra: Mapping[str, Any],
    finished: Callable[[], None] | None = None,
) -> list[list[tuple[float, float, float]]]:
    """`_play_seats` for each of `groups`, with all their games played in lockstep (`play_groups`); `finished`
    is called as each game ends."""
    games = [
        game
        for group in groups
        for game in _seat_games(group, regions, config, learner, other, skill, settings, seed, tables_for, extra)
    ]
    totals = _totals(play_groups(games, finished))
    return [totals[2 * i : 2 * i + 2] for i in range(len(groups))]


def _serial_reason(
    observed: Counts | None, concentrated: Concentration | None, blasts: BlastTally | None, level0: LiveLevel0 | None
) -> str | None:
    """Why a call must play in this process, or None when worker processes may play it."""
    if observed or concentrated or blasts:
        return "the call collects exam tallies"
    if level0 is not None and level0.checkpoint is None:
        return "its level 0 has no pinned checkpoint for a worker to load"
    return None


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
    lockstep: bool = True,
    lockstep_groups: int = LOCKSTEP_GROUPS,
) -> dict[str, float]:
    """At least `games` games of `learner` against `other` at a skill setting: win points, games, kills and deaths.
    Each setup is played as a pair, once with each seating, so the games come in twos of `rounds` rounds.
    `observed` collects the exam observations of the learner's rounds, `concentrated` their damage.

    With a `pool` of two or more workers the groups are played in worker processes and added up in group order, the
    order of the serial loop, so the result is the same bytes; `learner` and `other` are then not called here (the
    pool names them again for the workers).

    The games of up to `lockstep_groups` groups play in lockstep (`play_groups`), in this process or in each
    worker, which gives the same bytes as playing each alone; `lockstep=False` plays them one at a time."""
    rounds = config.rounds
    points = kills = deaths = 0.0
    groups = math.ceil(games / (2 * rounds))
    ticker = startup.Ticker("games played")
    total_rounds = groups * 2 * rounds
    finished_games = 0

    def game_finished() -> None:
        nonlocal finished_games
        finished_games += 1
        ticker(finished_games * rounds, total_rounds)

    results: Iterator[tuple[int, list[tuple[float, float, float]]]]
    serial_reason = _serial_reason(observed, concentrated, blasts, level0)
    if pool is not None and pool.workers > 1 and groups > 1 and serial_reason is not None:
        print(
            f"mapgen: {groups} groups play in this process, not in {pool.workers} workers: {serial_reason}",
            file=sys.stderr,
            flush=True,
        )
    pooled = pool is not None and pool.workers > 1 and groups > 1 and serial_reason is None
    if pool is not None and pooled:
        results = _pooled_groups(
            regions, config, pool, skill, settings, seed, tables_for, level0, groups, lockstep_groups
        )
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
        play = _play_seats_together if lockstep else _play_seats_each
        results = (
            item
            for chunk in _chunks(groups, lockstep_groups, len(regions) if lockstep else 1)
            for item in zip(
                chunk,
                play(chunk, regions, config, learner, other, skill, settings, seed, tables_for, extra, game_finished),
                strict=True,
            )
        )
    by_group: dict[int, list[tuple[float, float, float]]] = {}
    for group, seats in results:
        by_group[group] = seats
        if pooled:
            # A worker's chunk of groups arrives whole, so the progress moves by chunk.
            finished_games += len(seats)
            ticker(finished_games * rounds, total_rounds)
    played = 0
    # The sums run in group order, whatever order the chunks were played in.
    for seats in (by_group[g] for g in range(groups)):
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
    lockstep_groups: int,
) -> Iterator[tuple[int, list[tuple[float, float, float]]]]:
    """The seats of each group, by group number, played by `pool.workers` spawned processes (closed when the
    iterator ends or is dropped)."""
    checkpoint = None if level0 is None else level0.checkpoint
    index = {id(sim): i for i, sim in enumerate(regions)}
    jobs = []
    chunks = _chunks(groups, min(lockstep_groups, math.ceil(groups / pool.workers)), len(regions))
    for chunk in chunks:
        maps = [group_inputs(regions, config, group, seed)[0] for group in chunk]
        tables = {index[id(sim_map)]: tables_for(sim_map) for sim_map in maps}
        field = None if level0 is None else {index[id(m)]: level0.hull_field_for(m) for m in maps}
        jobs.append((chunk, tables, field))
    context = multiprocessing.get_context("spawn")
    with worker_pool(
        ProcessPoolExecutor,
        max_workers=min(pool.workers, groups),
        mp_context=context,
        initializer=_start_play_worker,
        initargs=(regions, config, pool, skill, settings, seed, checkpoint),
    ) as executor:
        futures = [executor.submit(_play_groups_in_worker, *job) for job in jobs]
        for chunk, future in zip(chunks, futures, strict=True):
            yield from zip(chunk, future.result(), strict=True)


def setup_balance(
    benchmark: PolicyFactory,
    regions: Sequence[SimMap],
    config: Level1Config,
    *,
    settings: GameSettings,
    games: int,
    seed: int,
    tables_for: TablesFor = _no_tables,
) -> dict[str, dict[str, dict[str, float]]]:
    """How lopsided each setup is: the scripted benchmark on both sides, per region and goal pair.

    The result maps region name to the pair's name (`take vs hold`) to the share of rounds each goal's side won
    (by goal name) and the share nobody won (`draw`), with the rounds played. Each pair is played with the goals on
    either team, at least `games` rounds in all. Nothing is filtered: a lopsided setup is only shown.
    """
    rounds = config.rounds
    groups = len(GOALS) * max(1, math.ceil(games / (rounds * len(GOALS))))
    learners, opponents = config.team_sizes()
    balance: dict[str, dict[str, dict[str, float]]] = {}
    ticker = startup.Ticker("setup balance groups played")
    played = 0
    for region in sorted(regions, key=lambda m: m.map_name):
        counts: dict[str, dict[str, float]] = {f"{a} vs {b}": {a: 0.0, b: 0.0, "draw": 0.0} for a, b in GOAL_PAIRS}
        for group in range(groups):
            ticker(played, groups * len(regions))
            played += 1
            sim_map, tasks, group_seed = group_inputs([region], config, group, seed)
            first, second = tasks[0].kind, tasks[1].kind
            cell = counts[next(k for k in counts if {first, second} == set(k.split(" vs ")))]
            knobs = (*skill_knobs("mid", learners, group_seed), *skill_knobs("mid", opponents, group_seed + 1))
            # One simulated group, scored under both goal orders: the teams keep their seats and the goals change
            # sides, so a team's own advantage shows apart from the goal's.
            scores = play_setup(
                sim_map, config, benchmark, tasks, Level1Episode(knobs, settings), group_seed, tables_for(sim_map)
            )
            for goals, score in zip((tasks, (tasks[1], tasks[0])), scores, strict=True):
                # `score` is the first seat's: a win counts for the goal that seat has in this order.
                cell[goals[0].kind] += float((score == 1.0).sum())
                cell[goals[1].kind] += float((score == 0.0).sum())
                cell["draw"] += float((score == 0.5).sum())
        balance[region.map_name] = {
            pair: {**{k: v / sum(cell.values()) for k, v in cell.items()}, "rounds": sum(cell.values()) / 2}
            for pair, cell in counts.items()
        }
    return balance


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


def _start_elo_worker(
    regions: Sequence[SimMap],
    config: Level1Config,
    settings: GameSettings,
    makers: Mapping[str, Callable[[], PolicyFactory]],
) -> None:
    _WORKER.update(
        regions=regions, config=config, settings=settings, factories={n: MadeFactory(m) for n, m in makers.items()}
    )


def _play_elo_group(
    pair: tuple[str, str], seed: int, group: int, tables: ExplosiveTables | None
) -> list[tuple[float, float, float]]:
    w = _WORKER
    return _play_seats(
        group, w["regions"], w["config"], w["factories"][pair[0]], w["factories"][pair[1]], "mid", w["settings"],
        seed, lambda _sim: tables, {},
    )  # fmt: skip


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
    context = multiprocessing.get_context("spawn")
    with worker_pool(
        ProcessPoolExecutor,
        max_workers=min(workers, total),
        mp_context=context,
        initializer=_start_elo_worker,
        initargs=(regions, config, settings, makers),
    ) as executor:
        futures = []
        for pair in pairs:
            row = []
            for group in range(games):
                sim_map = group_inputs(regions, config, group, seeds[pair])[0]
                row.append(executor.submit(_play_elo_group, pair, seeds[pair], group, tables_for(sim_map)))
            futures.append(row)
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


def pass_rules(report: Mapping[str, Any], budget_ms: float) -> dict[str, bool]:
    """Each numeric pass rule and whether it holds, from the cells of `report`."""
    policy, warm, bench = (report["cells"][k] for k in ("policy", "warm_start", "benchmark"))
    elo = report["elo"]
    earlier = [v for k, v in elo.items() if k not in (CHECKPOINT_NAME, WARM_START_NAME, BENCHMARK_NAME)]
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
        "elo_over_warm_start": elo[CHECKPOINT_NAME] >= elo[WARM_START_NAME] + ELO_OVER_WARM_START - 1e-9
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
        # With the contract switch: the rules of the "progress under fire" cell (`mapgen.sim.level1progress`).
        **report.get(PROGRESS_KEY, {}).get("rules", {}),
        # With the contract switch: the rules of the route-choice cell (`mapgen.sim.level1route`).
        **report.get(ROUTE_KEY, {}).get("rules", {}),
    }


def card_lines(report: Mapping[str, Any]) -> list[str]:
    """The progress card lines of the exam, in plain words."""
    cells = report["cells"]
    mid = round(100 * cells["policy"]["mid"]["win_rate"])
    warm = round(100 * cells["warm_start"]["mid"]["win_rate"])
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
    reserved = {CHECKPOINT_NAME, WARM_START_NAME, BENCHMARK_NAME}
    if reserved & earlier.keys():
        raise ExamError(f"earlier checkpoints cannot be named {sorted(reserved)}")
    config = config or Level1Config(stage=LEVEL1_1V1.stage, episode_seconds=DEFAULT_SECONDS)
    swept, not_swept = sweep_plan(config)
    centre = centre_settings(config.settings, swept)
    counted = {s: Counts() for s in SETTINGS_SKILLS}
    damage = {s: Concentration() for s in SETTINGS_SKILLS} if config.bullet_damage else {}
    blasted = {s: BlastTally() for s in SETTINGS_SKILLS}
    try:
        who = {"policy": policy, "warm_start": warm_start, "benchmark": benchmark}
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
            WARM_START_NAME: warm_start,
            **earlier,
            CHECKPOINT_NAME: policy,
        }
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
            benchmark, regions, config, settings=centre, games=elo_games, seed=seed, tables_for=tables_for
        )
        progress = route = utility = None
        if config.contract:
            from mapgen.sim.level1progress import progress_under_fire  # noqa: PLC0415 (it imports this module)

            progress = progress_under_fire(
                policy,
                regions,
                config,
                settings=centre,
                games=episodes,
                seed=seed,
                benchmark=benchmark,
                tables_for=tables_for,
            )
            from mapgen.sim.level1route import route_choice  # noqa: PLC0415 (it imports this module)

            route = route_choice(policy, config, settings=centre, games=episodes, seed=seed)
            from mapgen.sim.level1utility import utility_orders  # noqa: PLC0415 (it imports this module)

            utility = utility_orders(
                policy, regions, config, settings=centre, games=episodes, seed=seed, tables_for=tables_for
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
        **({PROGRESS_KEY: progress} if progress is not None else {}),
        **({ROUTE_KEY: route} if route is not None else {}),
        # With the contract switch, information only: no pass rule reads it (`mapgen.sim.level1utility`).
        **({UTILITY_KEY: utility} if utility is not None else {}),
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
    "goal_done",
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
