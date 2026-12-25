"""The team exam of level 1: win rate, trades and hang-back of a policy under one reward-share mode.

It compares the reward-share modes of `mapgen.sim.level1trainer.Rewards.share_mode` (`none`, `local`, `team`). The
exam trains nothing: it plays a policy (scripted, or a checkpoint's factory) against the frozen scripted benchmark,
seat-swapped as the level-1 exam is (each setup is played twice with the two policies swapping seats and goals, so a
setup's own advantage cancels), and measures the policy's team. The share mode is a label that says how the policy
was trained; the exam checks it and writes it into the report.

Three measures, each from a per-step recording of the rounds (`TeamRound`):

- `win_rate`: the policy's score over its rounds (a win is 1, a draw 0.5), as the level-1 exam scores them.
- `trade_share`: of the deaths of the team's players to an enemy, the share after which the enemy that killed them
  died to a player of the team within `window_seconds` (the death step included). A death with no enemy killer
  (a blast of a teammate, a fall) is left out.
- `hang_back_share`: of the bot-seconds in which a bot is alive, not in contact itself and a teammate is in contact,
  the share in which the bot is farther from the enemies in contact than every teammate in contact is. A bot is in
  contact when it sees an enemy or an enemy sees it.

The same inputs give the same bytes.
"""

from __future__ import annotations

import functools
import math
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, wait
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, TextIO

import jax
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import fingerprint, level1exam, sprinklers
from mapgen.sim.explosives import ExplosiveTables, build_tables
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1cache import cache_round
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    OPPONENT_TEAM,
    Level1Config,
    Level1Env,
    Level1Episode,
)
from mapgen.sim.level1exam import ExamError, Outcome, PolicyFactory, TablesFor, Task, outcome_entries
from mapgen.sim.level1film import Film, film
from mapgen.sim.level1trainer import Rewards
from mapgen.sim.map import SimMap
from mapgen.sim.policy import DECISION_STEP
from mapgen.sim.settings import GameSettings
from mapgen.sim.sight import require_walls

SCHEMA_NAME: Final = "level1_team_exam"
SCHEMA_VERSION: Final = 1
RESULTS_NAME: Final = "level1_team_exam.json"
# The starting value of the trade window of the design (`docs/design/level-1-curriculum.md`, Rewards).
DEFAULT_WINDOW_SECONDS: Final = 5.0
DEFAULT_GAMES: Final = 192
DEFAULT_REGIONS: Final = 8
# How often a pooled run says it is alive while no game finishes (the workers start and compile first).
HEARTBEAT_SECONDS: Final = 20.0


@dataclass
class TeamRound:
    """One round, step by step (T steps, A agents), for the team `mine`.

    `alive` (T x A), `positions` (T x A x 3), `sight[t, a, b]` (a sees enemy b) and `killer[t, a]` (the agent that
    killed `a` in step t, -1 for none) are the world's own state."""

    step_seconds: float
    mine: np.ndarray[Any, Any]
    alive: np.ndarray[Any, Any]
    positions: np.ndarray[Any, Any]
    sight: np.ndarray[Any, Any]
    killer: np.ndarray[Any, Any]


@dataclass
class TeamCounts:
    """The sums over rounds; `team_measures` turns them into the report."""

    rounds: int = 0
    points: float = 0.0
    deaths: int = 0  # the team's deaths to an enemy
    traded: int = 0
    hang_seconds: float = 0.0
    exposed_seconds: float = 0.0  # bot-seconds that could hang back


def trades(rnd: TeamRound, window_seconds: float) -> tuple[int, int]:
    """The team's deaths to an enemy in this round, and how many of them were traded: the killer died to a player of
    the team in the same step or within `window_seconds` after it."""
    window = max(round(window_seconds / rnd.step_seconds), 0)
    died = rnd.killer >= 0  # a death by an enemy's hand, also when a respawn followed in the step
    deaths = traded = 0
    for t, victim in zip(*np.nonzero(died & rnd.mine[None, :]), strict=True):
        killer = int(rnd.killer[t, victim])
        if killer < 0 or rnd.mine[killer]:
            continue
        deaths += 1
        for u in range(int(t), min(int(t) + window, len(died) - 1) + 1):
            by = int(rnd.killer[u, killer])
            if died[u, killer] and by >= 0 and rnd.mine[by]:
                traded += 1
                break
    return deaths, traded


def hang_back(rnd: TeamRound) -> tuple[float, float]:
    """The seconds a team bot hangs back, and the seconds it could (alive, not in contact, a teammate in contact).
    Hanging back is being farther from the enemies in contact than every teammate in contact."""
    contact = (rnd.sight.any(axis=2) | rnd.sight.any(axis=1)) & rnd.alive  # T x A
    mine = rnd.mine
    behind = 0
    eligible = 0
    for t in range(len(rnd.alive)):
        near = contact[t] & mine
        if not near.any():
            continue
        # The enemies in contact with the team's players.
        foes = np.flatnonzero(
            (rnd.sight[t][mine].any(axis=0) | rnd.sight[t][:, mine].any(axis=1)) & ~mine & rnd.alive[t]
        )
        if not foes.size:
            continue
        gap = np.linalg.norm(rnd.positions[t][:, None, :] - rnd.positions[t][None, foes, :], axis=-1).min(axis=1)
        for a in np.flatnonzero(rnd.alive[t] & mine & ~contact[t]):
            others = near.copy()
            others[a] = False
            if not others.any():
                continue
            eligible += 1
            if gap[a] > gap[others].max():
                behind += 1
    return behind * rnd.step_seconds, eligible * rnd.step_seconds


# One round's contribution to `TeamCounts`: points, deaths, traded, hang-back seconds, exposed seconds. A worker
# process sends these, so the parent adds them in the serial order and the float sums come out the same.
RoundScore = tuple[float, int, int, float, float]


def score_round(rnd: TeamRound, points: float, window_seconds: float) -> RoundScore:
    """The contribution of one round and its score."""
    deaths, traded = trades(rnd, window_seconds)
    hung, eligible = hang_back(rnd)
    return points, deaths, traded, hung, eligible


def add_scored(counts: TeamCounts, scored: RoundScore) -> None:
    """Add one scored round to `counts`."""
    points, deaths, traded, hung, eligible = scored
    counts.rounds += 1
    counts.points += points
    counts.deaths += deaths
    counts.traded += traded
    counts.hang_seconds += hung
    counts.exposed_seconds += eligible


def add_round(counts: TeamCounts, rnd: TeamRound, points: float, window_seconds: float) -> None:
    """Add one round and its score to `counts`."""
    add_scored(counts, score_round(rnd, points, window_seconds))


def team_measures(counts: TeamCounts) -> dict[str, Any]:
    """The report of the counts; a rate with nothing to divide is None."""
    return {
        "rounds": counts.rounds,
        "points": counts.points,
        "win_rate": counts.points / counts.rounds if counts.rounds else None,
        "deaths": counts.deaths,
        "traded": counts.traded,
        "trade_share": counts.traded / counts.deaths if counts.deaths else None,
        "hang_back_seconds": counts.hang_seconds,
        "hang_back_eligible_seconds": counts.exposed_seconds,
        "hang_back_share": counts.hang_seconds / counts.exposed_seconds if counts.exposed_seconds else None,
    }


class TeamRecorder:
    """The rounds of a play of `env`, from its log (`mapgen.sim.level1film`): `entries` names what the log has to hold
    and `rounds` reads it."""

    def __init__(self, env: Level1Env) -> None:
        self.env = env
        # The sight the environment gives the policies: smoke, blinding and hidden players are in it.
        self.entries: tuple[tuple[str | int, str], ...] = (
            ("core", "alive"),
            ("core", "positions"),
            (env.batch.hooks.index(env._memory), "last_tick"),
            ("memory", "step.killers"),
        )

    def rounds(self, film: Film, team: int) -> list[TeamRound]:
        """The rounds seen from the team `team`."""
        frames, teams = film.frames, np.asarray(self.env.batch.team)
        alive, positions = frames["alive"], frames["positions"].astype(np.float64)
        visible = frames["last_tick"] == film.ticks[:, None, None, None]
        sight = visible & (teams[:, None] != teams) & alive[..., :, None] & alive[..., None, :]
        killers = frames["step.killers"].copy()
        killers[0] = -1  # the frame before the first decision
        return [
            TeamRound(DECISION_STEP, teams == team, alive[:, r], positions[:, r], sight[:, r], killers[:, r])
            for r in range(alive.shape[1])
        ]


def play_team_game(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level1Config,
    learner: PolicyFactory,
    other: PolicyFactory,
    tasks: tuple[Task, Task],
    episode: Level1Episode,
    seed: int,
    tables: ExplosiveTables | None,
    *,
    swapped: bool,
    window_seconds: float,
) -> tuple[list[RoundScore], list[RoundScore]]:
    """Play one group of rounds as `level1exam.play_group` does and return the scored rounds of the learner's team
    and of the other team. With `swapped` the learner has the second seat's goal and team."""
    config = replace(config, opponents="goals")
    require_walls(sim_map)
    env = Level1Env(*cache_round(sim_map, config, tasks), seed, episode=episode, explosive_tables=tables)
    first, second = (other, learner) if swapped else (learner, other)
    own, enemy = first(env, tasks[0]), second(env, tasks[1])
    team = OPPONENT_TEAM if swapped else LEARNER_TEAM
    recorder = TeamRecorder(env)
    played = film(env, (own, enemy), (*recorder.entries, *outcome_entries(env)))
    score = Outcome(env, tasks, played).scores()[0]
    if swapped:
        score = 1.0 - score
    mine = [
        score_round(rnd, float(points), window_seconds)
        for rnd, points in zip(recorder.rounds(played, team), score, strict=True)
    ]
    other_team = LEARNER_TEAM if swapped else OPPONENT_TEAM
    theirs = [
        score_round(rnd, 1.0 - float(points), window_seconds)
        for rnd, points in zip(recorder.rounds(played, other_team), score, strict=True)
    ]
    return mine, theirs


@dataclass
class Shipped:
    """What a worker process needs once, sent when the pool starts: the regions and, for a stage with explosives,
    the mesh of each (the tables are built in the worker, on first use), the config, and the checkpoint's weights
    and network (`params` None plays the scripted policy)."""

    regions: list[SimMap]
    meshes: list[Any]
    config: Level1Config
    params: Any
    net: AreaNet | None
    explosives: bool
    # What the progress and start-up lines of the run call themselves.
    label: str = "team exam"


_worker: dict[str, Any] = {}


def _init_worker(shipped: Shipped) -> None:
    from mapgen.sim.level1run import _NO_MESH  # noqa: PLC0415
    from mapgen.sim.level1trainer import policy_factory  # noqa: PLC0415

    started = time.monotonic()
    tables: dict[int, ExplosiveTables] = {}

    def tables_for(sim: SimMap) -> ExplosiveTables | None:
        if not shipped.explosives:
            return None
        if id(sim) not in tables:
            mesh = shipped.meshes[[id(r) for r in shipped.regions].index(id(sim))]
            built = time.monotonic()
            tables[id(sim)] = build_tables(sim, mesh or _NO_MESH)
            print(
                f"{shipped.label}: worker built explosive tables in {time.monotonic() - built:.1f} s",
                file=sys.stderr,
                flush=True,
            )
        return tables[id(sim)]

    _worker["shipped"] = shipped
    _worker["tables_for"] = tables_for
    print(f"{shipped.label}: worker ready after {time.monotonic() - started:.1f} s", file=sys.stderr, flush=True)
    _worker["policy"] = (
        level1exam.scripted_benchmark if shipped.params is None else policy_factory(shipped.params, shipped.net)
    )


def _play_task(
    job: tuple[int, bool, Level1Episode, int, tuple[Task, Task], float],
) -> tuple[list[RoundScore], list[RoundScore]]:
    index, swapped, episode, group_seed, tasks, window_seconds = job
    shipped: Shipped = _worker["shipped"]
    sim_map = shipped.regions[index]
    return play_team_game(
        sim_map,
        shipped.config,
        _worker["policy"],
        level1exam.scripted_benchmark,
        tasks,
        episode,
        group_seed,
        _worker["tables_for"](sim_map),
        swapped=swapped,
        window_seconds=window_seconds,
    )


Game = tuple[list[RoundScore], list[RoundScore]]


class _DirectExecutor:
    """In-process executor compatible with the subset of ``ProcessPoolExecutor`` used by team exams and rollouts."""

    def __init__(self, shipped: Shipped) -> None:
        self._previous = dict(_worker)
        _worker.clear()
        sprinklers.shared(functools.partial(_init_worker, shipped))()

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        future: Future[Any] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        del wait, cancel_futures
        _worker.clear()
        _worker.update(self._previous)

    def __enter__(self) -> _DirectExecutor:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()


def start_pool(workers: int, shipped: Shipped) -> _DirectExecutor:
    """Start an in-process executor initialized with ``shipped`` (replaces legacy spawn process pools)."""
    del workers
    return _DirectExecutor(shipped)


def _play_pooled(
    jobs: Sequence[tuple[int, bool, Level1Episode, int, tuple[Task, Task], float]],
    workers: int,
    shipped: Shipped,
    progress: Progress,
) -> list[Game | None]:
    """Run ``jobs`` directly in-process in job order using the shared ``shipped`` worker state."""
    with start_pool(min(workers, len(jobs)), shipped) as pool:
        played = collect([pool.submit(_play_task, job) for job in jobs], progress)
    return played


def collect(futures: Sequence[Future[Any]], progress: Progress) -> list[Any]:
    """The results of `futures`, in their order. Each finished game is counted in `progress`, and a heartbeat line says
    the run is alive while none finishes (the workers start and compile first)."""
    played: list[Any] = [None] * len(futures)
    numbers = {future: number for number, future in enumerate(futures)}
    waiting = set(futures)
    while waiting:
        finished, waiting = wait(waiting, timeout=HEARTBEAT_SECONDS, return_when=FIRST_COMPLETED)
        if not finished:
            print(
                f"{progress.label}: still working, {progress.finished}/{progress.total} games done",
                file=sys.stderr,
                flush=True,
            )
        for future in sorted(finished, key=numbers.__getitem__):
            played[numbers[future]] = future.result()
            progress.done()
    return played


def _check_workers(workers: int, shipped: Shipped | None) -> None:
    if workers < 1:
        raise ExamError(f"workers must be at least 1, not {workers}")
    if workers > 1 and shipped is None:
        raise ExamError("a pool of workers needs `shipped`, what each worker is started with")


class Progress:
    """Prints `games k/N` and the time left, from the pace so far, to standard error after each game. As a context
    manager it also, with `beat`, prints a line every `interval` seconds while no game finishes (a serial run
    plays one game for minutes), and a last line where a run that ends early stopped."""

    def __init__(
        self,
        total: int,
        label: str = "team exam",
        *,
        beat: bool = False,
        interval: float = HEARTBEAT_SECONDS,
        out: TextIO | None = None,
    ) -> None:
        self.total, self.finished, self.start, self.label = total, 0, time.monotonic(), label
        self.beat, self.interval, self.out = beat, interval, out
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _print(self, line: str) -> None:
        print(line, file=self.out or sys.stderr, flush=True)

    def done(self) -> None:
        self.finished += 1
        elapsed = time.monotonic() - self.start
        left = elapsed / self.finished * (self.total - self.finished)
        self._print(f"{self.label}: games {self.finished}/{self.total}, about {left:.0f} s left")

    def __enter__(self) -> Progress:
        if self.beat:
            self._thread = threading.Thread(target=self._beat, name="progress", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self.finished < self.total:
            elapsed = time.monotonic() - self.start
            self._print(f"{self.label}: stopped at {self.finished}/{self.total} games after {elapsed:.0f} s")

    def _beat(self) -> None:
        seen = self.finished
        while not self._stop.wait(self.interval):
            if self.finished == seen:
                elapsed = time.monotonic() - self.start
                self._print(
                    f"{self.label}: still working, {self.finished}/{self.total} games done, {elapsed:.0f} s elapsed"
                )
            seen = self.finished


def run(
    regions: Sequence[SimMap],
    config: Level1Config,
    policy: PolicyFactory,
    *,
    share_mode: str,
    games: int,
    skill: str = "mid",
    settings: GameSettings | None = None,
    seed: int = level1exam.EXAM_SEED,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    tables_for: TablesFor = level1exam._no_tables,
    benchmark: PolicyFactory = level1exam.scripted_benchmark,
    workers: int = 1,
    shipped: Shipped | None = None,
    games_out: list[Game] | None = None,
) -> dict[str, Any]:
    """The team exam of `policy` trained under `share_mode`: at least `games` games against the benchmark, seat-swapped
    (a setup is two games of `rounds` rounds), at a skill setting of the policy's bots.

    With `workers` above 1 the games are played by that many `spawn` processes, each started with `shipped` (the
    regions, config and weights, which `policy`, `tables_for` and the scripted benchmark are made from). The games
    and seeds are the serial ones, and their rounds are added in the serial order, so the report is the same bytes.
    Progress (`games k/N` and the time left) goes to standard error. With `games_out`, the scored rounds of each game
    (the policy's team, the benchmark's) are appended to it in game order."""
    _check_workers(workers, shipped)
    Rewards(share_mode=share_mode)  # refuses an unknown mode
    if min(config.team_sizes()) < 2:
        raise ExamError("the team exam needs a team of two or more on each side")
    if not window_seconds >= 0.0:
        raise ExamError(f"window_seconds must be 0 or more, got {window_seconds}")
    settings = settings or config.settings
    counts, baseline = TeamCounts(), TeamCounts()
    learners, opponents = config.team_sizes()
    jobs: list[tuple[int, bool, Level1Episode, int, tuple[Task, Task], float]] = []
    for group in range(math.ceil(games / (2 * config.rounds))):
        sim_map, tasks, group_seed = level1exam.group_inputs(regions, config, group, seed)
        region = next(i for i, r in enumerate(regions) if r is sim_map)
        for swapped in (False, True):
            mine = level1exam.skill_knobs(skill, opponents if swapped else learners, group_seed)
            theirs = level1exam.skill_knobs("mid", learners if swapped else opponents, group_seed + 1)
            knobs = (*theirs, *mine) if swapped else (*mine, *theirs)
            episode = Level1Episode(knobs, settings)
            jobs.append((region, swapped, episode, group_seed, tasks, window_seconds))
    pooled = workers > 1 and shipped is not None
    progress = Progress(len(jobs), beat=not pooled)
    played: list[Game | None]
    with progress:
        if pooled:
            played = _play_pooled(jobs, workers, shipped, progress)
        else:
            played = [None] * len(jobs)
            for number, (index, swapped, episode, group_seed, tasks, window) in enumerate(jobs):
                played[number] = play_team_game(
                    regions[index],
                    config,
                    policy,
                    benchmark,
                    tasks,
                    episode,
                    group_seed,
                    tables_for(regions[index]),
                    swapped=swapped,
                    window_seconds=window,
                )
                progress.done()
    ordered = [game for game in played if game is not None]
    if games_out is not None:
        games_out.extend(ordered)
    for mine_rounds, their_rounds in ordered:
        for scored in mine_rounds:
            add_scored(counts, scored)
        for scored in their_rounds:
            add_scored(baseline, scored)
    return {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "share_mode": share_mode,
        "skill": skill,
        "window_seconds": window_seconds,
        "seed": seed,
        "measures": team_measures(counts),
        # The benchmark team of the same games, as a baseline for the policy's trades and hang-back.
        "benchmark_measures": team_measures(baseline),
    }


def measure_run(
    run_dir: Path,
    *,
    checkpoint: str | None = None,
    games: int = DEFAULT_GAMES,
    region_count: int = DEFAULT_REGIONS,
    holdout: bool = True,
    skill: str = "mid",
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    workers: int = 1,
) -> dict[str, Any]:
    """The team exam of a checkpoint of the level-1 run folder `run_dir` (the last `level1-N` when `checkpoint` is
    None), labelled with the `rewards.share_mode` of the run's `config.yaml`. The regions are the first
    `region_count` that the config names; the default is the hold-out regions, as the level-1 exam plays."""
    from mapgen.sim.level0tables import region_world  # noqa: PLC0415
    from mapgen.sim.level1run import (  # noqa: PLC0415
        explosive_tables_for,
        explosives_enabled,
        settings_of,
        training_regions,
        training_sources,
    )
    from mapgen.sim.level1trainer import CHECKPOINT_DIR, CHECKPOINT_SUFFIX, load_params, policy_factory  # noqa: PLC0415
    from mapgen.sim.regions import sample_regions  # noqa: PLC0415
    from mapgen.sim.trainer import read_config  # noqa: PLC0415

    if games < 1:
        raise ExamError(f"games must be at least 1, not {games}")
    folder = run_dir / CHECKPOINT_DIR
    if checkpoint is None:
        found = sorted(folder.glob(f"level1-*{CHECKPOINT_SUFFIX}"))
        if not found:
            raise ExamError(f"{folder} holds no level1-N checkpoint")
        checkpoint = found[-1].name.removesuffix(CHECKPOINT_SUFFIX)
    path = folder / f"{checkpoint}{CHECKPOINT_SUFFIX}"
    if not path.is_file():
        raise ExamError(f"no checkpoint {path}")
    settings = read_config(run_dir / "config.yaml")
    level1, trainer = settings_of(settings.level1)
    if holdout:
        sources = training_sources(settings)
        drawn = sample_regions(sources, settings.region_count, trainer.seed, holdout=True)
        regions = [(region_world(r, sources[r.map_name]), sources[r.map_name]) for r in drawn]
    else:
        regions = training_regions(settings, trainer.seed)
    if not regions or region_count < 1:
        raise ExamError("the run gives no region, or region_count is below 1")
    regions = regions[:region_count]
    net = AreaNet(urgency=level1.urgency, guns=level1.sees_guns, critic_width=level1.critic_width())
    params = load_params(path)
    try:
        stored = fingerprint.read_sidecar(path)
    except (OSError, ValueError, KeyError, TypeError) as problem:
        raise ExamError(f"checkpoint {path} has an unreadable fingerprint file: {problem}") from problem
    if stored is None:
        raise ExamError(
            f"checkpoint {path} has no {fingerprint.sidecar_path(path).name}, so its layout cannot be confirmed; "
            "retrain level 1"
        )
    confirm_fingerprint(path, stored, level1, params)
    report = run(
        [sim for sim, _ in regions],
        level1,
        policy_factory(params, net),
        share_mode=trainer.rewards.share_mode,
        games=games,
        skill=skill,
        window_seconds=window_seconds,
        tables_for=explosive_tables_for(level1, regions),
        workers=workers,
        shipped=Shipped(
            [sim for sim, _ in regions],
            [source.mesh for _, source in regions],
            level1,
            jax.tree.map(np.asarray, params),
            net,
            explosives_enabled(level1),
        ),
    )
    report["checkpoint"] = checkpoint
    return report


def confirm_fingerprint(path: Path, stored: Mapping[str, Any], level1: Level1Config, params: Any) -> None:
    """Raise `ExamError` when the checkpoint at `path`, whose fingerprint file holds `stored`, cannot be played by
    the current code: its layout differs, or the level-0 checkpoint it was trained over has a fingerprint other than
    the one it recorded (the level-0 file the fingerprint file names, read now; a checkpoint with no record was
    trained over the scripted level 0)."""
    from mapgen.sim.level1trainer import checkpoint_level0  # noqa: PLC0415

    trained_over = checkpoint_level0(path)
    below = fingerprint.read_sidecar(Path(trained_over["path"])) if trained_over["source"] == "checkpoint" else None
    verdict = fingerprint.compare(stored, fingerprint.level1_fingerprint(level1, below, params))
    if verdict.action == "retrain":
        raise ExamError(
            f"checkpoint {path} cannot be used: its layout field `{verdict.fields[0]}` differs from the current "
            "code; retrain level 1"
        )
    if "level0" in verdict.fields:
        raise ExamError(
            f"checkpoint {path} cannot be used: the level-0 checkpoint it was trained over has another "
            "fingerprint than the one recorded; retrain level 1"
        )


def write(report: dict[str, Any], run_dir: Path) -> Path:
    """Write the report as `exams/level1_team_exam.json` in the run folder."""
    path = run_dir / "exams" / RESULTS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dumps(report))
    return path
