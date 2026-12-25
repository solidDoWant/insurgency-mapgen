"""Calibrating the simulator against engine telemetry.

`calibrate` fits a small set of engagement and policy parameters to engine
rounds using pure-JAX Sep-CMA-ES / CMA-ES (or legacy scipy
`differential_evolution`, fixed seed) on some of the maps,
holds the other maps out, and reports for every map the earth mover's distance
(EMD: scipy's `wasserstein_distance`, and POT's network simplex for the 2D grids) between the
engine's and the simulator's distributions, then the rank agreement on the
held-out maps (Kendall tau-b from scipy; Kaplan-Meier medians from scipy's
`ecdf` on censored data).

Engine data limits, and how the simulator is made comparable: the engine logs
one position for each living player every `SAMPLE_SECONDS`, no spawn event and
no kill position in the samples. So the simulator is sampled the same way, and for both sides
- occupancy is the count of samples in each 64-unit cell;
- a *life* is a run of samples of one player; its length is the sample count
  times `SAMPLE_SECONDS` (known to plus or minus one sample; the server log's
  wall-clock `killed` times are not tied to game time, so they do not end a life);
- a *kill location* is the victim's position in a `killed` line of the round's
  server log (engine) or at the kill (simulator);
- the time of an objective is the time since the previous capture (or the round
  start), and an objective not taken when the round ends is censored at the
  round end.
Simulated agents on a nav graph never get stuck, so the stuck-episode entry of
the EMDs is `null`; the engine's count is reported beside it.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import re
import resource
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import ot
from scipy.optimize import differential_evolution
from scipy.spatial.distance import cdist
from scipy.stats import CensoredData, ecdf, kendalltau, wasserstein_distance

from mapgen.analyze.output import dumps
from mapgen.atomic import write_bytes_atomic
from mapgen.build.models import GameRound, RoundResult
from mapgen.build.playtest import ROUND_LOGS, game_rounds, round_file, without_leader
from mapgen.build.rules import ROUND_SERVER, ServerRules, rule_mismatches, rule_values, sent_rules
from mapgen.build.stuck import count_stuck_episodes
from mapgen.build.suspect import suspect_reasons
from mapgen.build.telemetry import parse_round
from mapgen.geometry.collision import CollisionMesh
from mapgen.memory import device_free_bytes, device_usage, memory_budget, peak_bytes, resident_bytes
from mapgen.model.botlog import BotLogError, parse_log, read_log
from mapgen.sim import kits
from mapgen.sim.aot import Program, compile_all
from mapgen.sim.calibration_inputs import inputs_block, summary_inputs
from mapgen.sim.constants import TICK
from mapgen.sim.gpu_calibrate import (
    BoundSpec,
    CMAState,
    SepCMAState,
    cma_ask,
    cma_tell,
    init_cma,
    init_sep_cma,
    minimize_batched,
    sep_cma_ask,
    sep_cma_tell,
)
from mapgen.sim.jaxbatch import (
    clear_loop_cache,
    hold_map_tables,
    keep_loop,
    loop_bytes,
    loop_shape,
    lower_together,
    next_power_of_two,
    planned_bytes,
)
from mapgen.sim.jaxcache import cache_summary, count_cache_events
from mapgen.sim.jaxplay import KillLog, Played, SampleLog, kills_of, play_together, prepare, ray_map
from mapgen.sim.jaxstock import EXPECTED_RANGES, FIT_PARAMETERS, FitInputs, fit_inputs, stock_policies
from mapgen.sim.map import SimMap
from mapgen.sim.sanity import FLAGS, RoundFlags, compared_stages, flags_block
from mapgen.sim.settings import EngagementParams
from mapgen_trace.record import SAMPLE_SECONDS, RoundRecord
from mapgen_trace.record import objectives as _objectives

SCHEMA_NAME: Final = "sim-calibration"
SCHEMA_VERSION: Final = 9
CELL: Final = 64.0
# The fit measures occupancy and kills on coarser cells: the exact transport cost grows with the cells squared.
FIT_CELL: Final = 256.0
MIB: Final = 1024 * 1024
SIM_ROUNDS: Final = 200
# Rounds the report phase plays in one batch. A batch's memory grows with its rounds, so the report plays a
# map in batches of this size. The rounds and seeds do not depend on it.
REPORT_CHUNK: Final = 25
FIT_ROUNDS: Final = 20
# The fit plays a map's candidates in batched loops sized from the free memory (`mapgen.memory`). Before a
# map's first batch, a candidate is taken to need what XLA plans for the map's loop with one candidate
# (`candidate_bytes`), which counts the map's shared tables once more than a batch needs. The loss of a
# candidate does not depend on the batch size.
# Without that number (a fixed chunk), a map not played yet is taken to need this much for each candidate
# when the fit decides whether to release the map before it.
FIT_CANDIDATE_FLOOR: Final = 16 * 1024 * 1024
# The threads one map uses while the fit scores it: the Python thread that prepares its batches, reads back the
# records and measures the EMDs, and the XLA work it waits on.
FIT_MAP_THREADS: Final = 2
# Generations and population multiplier of the fit: with 6 parameters, 4 generations keep it near 60 evaluations.
FIT_ITERATIONS: Final = 4
FIT_POPULATION: Final = 2
# The fewest candidates of a generation that SciPy's search takes.
SMALLEST_POPULATION: Final = 5
# A warm start searches near the previous optimum: a smaller population (`generation_size`: 5 with 3 parameters)
# and fewer generations. The candidates are the previous optimum and points drawn around it with a standard
# deviation of this share of each bound's range. A local population keeps the previous loss as its floor
# (differential evolution never drops its best member), which a local optimizer would not do on a noisy loss.
WARM_ITERATIONS: Final = 2
WARM_POPULATION: Final = 1
WARM_SPREAD: Final = 0.1
OptimizerName = Literal["sep_cmaes", "cmaes", "de"]
OPTIMIZERS: Final[tuple[OptimizerName, ...]] = ("sep_cmaes", "cmaes", "de")
DEFAULT_OPTIMIZER: Final[OptimizerName] = "sep_cmaes"
HELD_OUT: Final = 4
SPLIT_SEED: Final = 1
FIT_SEED: Final = 1
SPREAD_FLOOR: Final = 1e-3
# The floor of each distribution's spread is this percentile of its known spreads over the fit maps.
SPREAD_FLOOR_PERCENTILE: Final = 25.0
MAX_ROUNDS: Final = 1000
MAX_SAMPLES: Final = 2_000_000
MAX_SIDE: Final = 32
DISTRIBUTIONS: Final = ("occupancy", "kills", "lifetimes", "objective_times", "objective_counts")
ATTACK, DEFEND = 2, 3

# The fitted parameters and their bounds (name, low, high), in vector order: the correction on the engagement
# model's kill rate and the stock defenders' numbers.
PARAMETERS: Final = FIT_PARAMETERS
# The defender policy the simulated rounds play: the model of the game's stock bots, which defend in the engine.
DEFENDER_POLICY: Final = "stock"
# Margin on the measured memory per candidate when sizing the next batch. XLA's plan overstates what a batch
# really takes (several times on large maps), so the measurement replaces it; the margin covers a later batch
# that grows past the first one.
MEASURED_SAFETY = 1.3
# Margin on a map's measured memory per candidate when the fit decides how many maps play at once. It is the
# batch margin: the measure is a high-water growth of the process's peak, which already counts the map's shared
# tables once, and 1.3 covers a later population that grows past it. A smaller margin risks a memory stop in a
# long fit, a larger one puts back the one-map-at-a-time plan the plan estimates gave.
CONCURRENCY_SAFETY: Final = MEASURED_SAFETY

# One loss evaluation's time (simulated rounds and EMDs) on one map, with the scripted defenders and with
# the stock defenders, and the full-fit estimate that follows; docs/dev/sim-calibrate.md says how they were measured.
FIT_COST: Final = {
    "measured_on": "ministry_coop, 20 rounds, 6 against 6, JAX on the VM's CPU, after the compile",
    "scripted_defenders_seconds_per_map": 4.5,
    "stock_defenders_seconds_per_map": 11.2,
    "full_fit_estimate_hours": 1.7,
}


# Maps the calibration leaves out whole, with the reason. buhriz_coop's engine rounds measure the puppets, not
# the simulator's model of play: the puppets die or get stuck, so the rounds stay at stage 0. Fitting them would
# pull the parameters toward that failure. Put the map back once the puppets play it.
LEFT_OUT_MAPS: Final[Mapping[str, str]] = {"buhriz_coop": "its puppets die or get stuck before the first objective"}

_POS_TIME = re.compile(r"^L \d\d/\d\d/\d{4} - (\d\d):(\d\d):(\d\d): mapgen_telemetry pos .* t=([\d.]+)\s*$")


def without_left_out_maps(maps: Sequence[MapInput]) -> list[MapInput]:
    """The maps the calibration uses: those not in `LEFT_OUT_MAPS`. Each map left out gets a log line."""
    kept = []
    for m in maps:
        if m.name in LEFT_OUT_MAPS:
            progress(f"skipping the baseline of {m.name}: {LEFT_OUT_MAPS[m.name]}")
        else:
            kept.append(m)
    return kept


def stage_cut(captures: Sequence[float], stages: int, compared: int) -> float | None:
    """The game second the first stage left out starts, or None when it is compared or never started."""
    times = sorted(captures)
    if compared >= stages or len(times) < compared:
        return None
    return times[compared - 1]


def game_clock(text: str, until: float | None = None) -> Callable[[float], float] | None:
    """Game seconds of a log second (seconds since midnight, as the log parser gives them), interpolated from the
    telemetry position lines up to log second `until`; None when the log has none."""
    stamps = []
    for line in text.splitlines():
        match = _POS_TIME.match(line)
        if match is not None:
            wall = int(match[1]) * 3600 + int(match[2]) * 60 + int(match[3])
            if until is None or wall <= until:
                stamps.append((wall, float(match[4])))
    if not stamps:
        return None
    stamps.sort()
    walls = np.array([w for w, _ in stamps], dtype=np.float64)
    games = np.array([g for _, g in stamps], dtype=np.float64)
    return lambda second: float(np.interp(second, walls, games))


# The simulator plays the round-server profile: no counterattack, no reinforcement waves, fixed bot counts.
SIM_ROUND_SECONDS: Final = 15 * 60


def simulator_rules(bots_per_team: int, round_seconds: int = SIM_ROUND_SECONDS) -> ServerRules:
    return sent_rules(bots_per_team=bots_per_team, round_minutes=round_seconds // 60, director=False, wave_seconds=0)


# The rules that must match; the bot count and round time follow the engine runs and are not compared.
COMPARED_RULES: Final = (
    "counterattack_disabled",
    "reinforcement_waves",
    "bots_scale_with_players",
)


def played_rules_block() -> dict[str, object]:
    """The profile and the compared rule values the simulator plays."""
    return {"profile": ROUND_SERVER, **{n: simulator_rules(1).rules[n].value for n in COMPARED_RULES}}


def run_rule_mismatches(summary: object, played: ServerRules) -> list[str]:
    """What differs between the rules a baseline summary records and the rules the simulator plays.

    A summary without a rules block is from before the rules were recorded: it has no mismatch to report."""
    recorded = rule_values(summary)
    if recorded is None:
        return []
    return [m for m in rule_mismatches(recorded, played) if m.split(":")[0] in ("profile", *COMPARED_RULES)]


class CalibrationError(ValueError):
    """The engine data is missing or malformed."""


@dataclass(frozen=True)
class EngineRun:
    """A baseline or puppet run of a map: its rounds."""

    name: str
    rounds: tuple[RoundRecord, ...]
    # False for a summary written before baselines recorded their server rules.
    rules_recorded: bool = True
    # Why the run's summary flags it as suspect (a stacked baseline); empty for a normal run.
    suspect_reasons: tuple[str, ...] = ()
    # The team that won each round (`security`, `insurgent`), `None` for a round with no Round_Win line.
    winners: tuple[str | None, ...] = ()
    # What the run's summary records of how it was made (`mapgen.sim.calibration_inputs.summary_inputs`).
    inputs: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class MapInput:
    name: str
    sim_map: SimMap
    mesh: CollisionMesh | None
    runs: tuple[EngineRun, ...]
    attackers: int
    defenders: int


# -- progress ------------------------------------------------------------------------

_STARTED = time.monotonic()


def progress(message: str) -> None:
    """One progress line on stderr, with the seconds since the module was loaded. The report never holds it."""
    print(f"[{time.monotonic() - _STARTED:8.1f}s] calibrate: {message}", file=sys.stderr, flush=True)


@contextmanager
def phase(message: str) -> Generator[None]:
    """Run a block and report the time it took."""
    began = time.monotonic()
    yield
    progress(f"{message} took {time.monotonic() - began:.1f}s")


class TermTally:
    """The terms of the loss summed by distribution since the last reset, for the fit's progress lines."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sums: dict[str, float] = dict.fromkeys(DISTRIBUTIONS, 0.0)

    def add(self, key: str, term: float) -> None:
        with self._lock:
            self._sums[key] += term

    def take(self) -> dict[str, float]:
        """The sums so far, then start again from zero."""
        with self._lock:
            sums, self._sums = self._sums, dict.fromkeys(DISTRIBUTIONS, 0.0)
        return sums


TERM_TALLY: Final = TermTally()


class FitLog:
    """Progress lines of the fit: one for each evaluation and one for each generation."""

    def __init__(self) -> None:
        self.evaluations = 0
        self.generations = 0

    def evaluated(self, loss: float, began: float) -> None:
        self.evaluations += 1
        progress(f"fit evaluation {self.evaluations}: loss {loss:.4f} in {time.monotonic() - began:.1f}s")
        if self.evaluations == 1:
            progress(cache_summary())

    def shares(self) -> None:
        """One line with each distribution's share of the loss of the population just scored."""
        sums = TERM_TALLY.take()
        total = sum(sums.values())
        if total > 0:
            progress("fit loss shares: " + ", ".join(f"{k} {v / total:.1%}" for k, v in sums.items()))

    def generation(self, intermediate_result: Any) -> None:
        self.generations += 1
        progress(f"fit generation {self.generations}: best loss {float(intermediate_result.fun):.4f}")


_DEVICE_LOGGED = False


def log_device() -> None:
    """Name the JAX device, once for each process."""
    global _DEVICE_LOGGED  # noqa: PLW0603
    if _DEVICE_LOGGED:
        return
    _DEVICE_LOGGED = True
    import jax  # noqa: PLC0415

    progress(f"JAX backend {jax.default_backend()}, devices {[str(d) for d in jax.devices()]}")
    count_cache_events()


# -- engine side ---------------------------------------------------------------------


def _finite(value: object, where: str, high: float = 1_000_000.0) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or abs(value) > high:
        raise CalibrationError(f"{where}: {value!r} is not a usable number")
    return float(value)


def engine_round(
    samples: Sequence[tuple[int, float, float, float]],
    captures: Sequence[float],
    end: float,
    stages: int,
    *,
    kills: Sequence[tuple[float, float]] = (),
    stuck_episodes: int | None = None,
) -> RoundRecord:
    """A round from the engine's samples `(uid, x, y, t)`, its capture times, its length in seconds and kills."""
    by_uid: dict[int, list[tuple[float, float, float]]] = {}
    for uid, x, y, t in samples:
        by_uid.setdefault(uid, []).append((t, x, y))
    lives = []
    for uid in sorted(by_uid):
        rows = sorted(by_uid[uid])
        first, last = rows[0], rows[-1]
        lives.append(last[0] - first[0] + SAMPLE_SECONDS)
    durations, censored = _objectives(captures, end, stages)
    return RoundRecord(
        tuple((x, y) for _, x, y, _ in sorted(samples, key=lambda s: (s[3], s[0]))),
        tuple(lives),
        tuple(kills),
        durations,
        censored,
        stuck_episodes,
    )


def _read_samples(path: Path) -> tuple[list[tuple[int, float, float, float]], dict[int, int]]:
    samples: list[tuple[int, float, float, float]] = []
    teams: dict[int, int] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise CalibrationError(f"{path}: {error}") from error
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        if len(samples) >= MAX_SAMPLES:
            raise CalibrationError(f"{path}: more than {MAX_SAMPLES} samples")
        try:
            row = json.loads(line)
        except ValueError as error:
            raise CalibrationError(f"{path}:{number}: not JSON") from error
        if not isinstance(row, dict):
            raise CalibrationError(f"{path}:{number}: not an object")
        where = f"{path}:{number}"
        uid = int(_finite(row.get("uid"), where + " uid", 1e9))
        teams.setdefault(uid, int(_finite(row.get("team"), where + " team", 1000)))
        samples.append(
            (
                uid,
                _finite(row.get("x"), where + " x"),
                _finite(row.get("y"), where + " y"),
                _finite(row.get("t"), where + " t", 1e7),
            )
        )
    return samples, teams


def read_kills(path: Path, until: float | None = None) -> list[tuple[float, float]]:
    """The victim positions of the `killed` lines of a round's server log, read with the shared log parser.

    A log can hold several rounds while the round's telemetry covers only the first, so only the kills up to the
    first round end count; with `until`, only those up to that game second."""
    try:
        document = read_log(path, {})
    except BotLogError as error:
        raise CalibrationError(str(error)) from error
    return _kills(document, path.read_text(encoding="utf-8", errors="replace"), until)


def _kills(document: dict[str, Any], text: str, until: float | None) -> list[tuple[float, float]]:
    """The victim positions of the kills of a parsed log `document` (of log `text`) up to its first round end."""
    ends = [r["second"] for r in document["rounds"]]
    last = min(ends) if ends else None
    kills = [k for k in document["kills"] if last is None or k["second"] <= last]
    if until is not None:
        clock = game_clock(text, last)
        kills = [k for k in kills if clock is None or clock(k["second"]) <= until]
    return [(float(k["victim_position"][0]), float(k["victim_position"][1])) for k in kills]


def read_winner(path: Path) -> str | None:
    """The team of the last `Round_Win` line of a round's server log; `None` without one or without the file."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return next((r["winner"] for r in reversed(parse_log(text, {})["rounds"])), None)


def round_winner(directory: Path, index: int, entry: dict[str, Any]) -> str | None:
    """The winner of round `index` (1-based): the summary's own value, or for a baseline stored before summaries
    recorded it, the round's server log."""
    if "winner" in entry:
        winner = entry["winner"]
        return winner if isinstance(winner, str) else None
    return read_winner(directory / round_file(ROUND_LOGS, index))


def _stored_suspect(
    summary: dict[str, Any], rounds: Sequence[dict[str, Any]], winners: Sequence[str | None]
) -> tuple[str, ...]:
    """Why the baseline is suspect. A summary whose rounds lack `winner` gets its flag recomputed with the winners
    read from the logs, and the reasons found add to the recorded ones; any other summary keeps its recorded flag."""
    reasons = summary.get("suspect_reasons") if summary.get("suspect") is True else None
    flagged = tuple(str(r) for r in reasons) if isinstance(reasons, list) else ()
    if summary.get("suspect") is True and not flagged:
        flagged = ("flagged suspect",)
    if all("winner" in r for r in rounds):
        return flagged
    minutes = summary.get("round_minutes")
    results = [
        RoundResult(
            minutes=float(r.get("minutes") or 0),
            end_reason=str(r.get("end_reason", "")),
            kills=0,
            stuck_events=0,
            bots=0,
            security_kills=int(r.get("security_kills") or 0),
            security_deaths=int(r.get("security_deaths") or 0),
            winner=w,
            stages_reached=r.get("stages_reached") if isinstance(r.get("stages_reached"), int) else None,
        )
        for r, w in zip(rounds, winners, strict=True)
    ]
    found = suspect_reasons(results, minutes if isinstance(minutes, int) else 0)
    return flagged + tuple(r for r in found if r not in flagged)


def first_game_round(entry: dict[str, Any]) -> dict[str, Any] | None:
    """The first played game round of a summary round, or ``None`` for a summary written before game rounds were
    listed.

    The fit uses it only when the round's server log shows no game round boundaries (`complete_game_rounds`). An
    open game round that another one follows was restarted before anything ended it, as the game does once at map
    start, so it is skipped."""
    game_rounds = entry.get("game_rounds")
    if not isinstance(game_rounds, list) or not all(isinstance(g, dict) for g in game_rounds):
        return None
    last = len(game_rounds) - 1
    return next((g for i, g in enumerate(game_rounds) if i == last or g.get("ended") != "open"), None)


def complete_game_rounds(log: Path, timescale: object) -> list[tuple[GameRound, list[str]]] | None:
    """Each complete game round of a round's server log, in log order, with its log lines; ``None`` when the log
    shows no game round boundaries (no log, no timescale or no telemetry lines).

    One engine round holds every game round played until its time limit, and the simulator plays one game round,
    so each game round that ended on a `Round_Win` line is a sample of its own. The game round open at map load
    (restarted before anything was played) and the last one, cut off by the time limit, are left out."""
    if not isinstance(timescale, int) or isinstance(timescale, bool) or timescale < 1:
        return None
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    telemetry = parse_round(lines)
    if not telemetry.game_rounds:
        return None
    games = game_rounds(lines, timescale, telemetry)
    return [
        (game, lines[span.start : span.end])
        for game, span in zip(games, telemetry.game_rounds, strict=True)
        if game.ended == "round_win"
    ]


def _game_round_record(
    where: str, game: GameRound, lines: Sequence[str], stages: int, compared: int
) -> RoundRecord | None:
    """A round record of one game round from its server log lines; ``None`` for a game round with no samples."""
    samples = [
        (
            s.uid,
            _finite(s.x, where + " sample x"),
            _finite(s.y, where + " sample y"),
            _finite(s.t, where + " sample t", 1e7),
        )
        for s in parse_round(lines).samples
    ]
    if not samples:
        return None
    captures = [_finite(c.t, where + " capture", 1e7) for c in game.captures]
    end = max(_finite(game.minutes, where + " minutes", 1e5) * 60.0, max(s[3] for s in samples) + SAMPLE_SECONDS)
    cut = stage_cut(captures, stages, compared)
    if cut is not None:
        samples = [row for row in samples if row[3] <= cut] or samples
        end = cut
    text = "\n".join(lines)
    kills = _kills(parse_log(text, {}), text, cut)
    return engine_round(
        samples, captures, end, compared, kills=kills, stuck_episodes=count_stuck_episodes(without_leader(lines))
    )


def load_run(directory: Path, stages: int) -> EngineRun:
    """A run folder: `summary.json` and one `telemetry-N.jsonl` for each round of the summary."""
    try:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CalibrationError(f"{directory}: summary.json unreadable: {error}") from error
    mismatches = run_rule_mismatches(summary, simulator_rules(1))
    if mismatches:
        raise CalibrationError(
            f"{directory}: the baseline was not played under the simulator's rules ({'; '.join(mismatches)}); "
            "the simulator is not fitted to it"
        )
    rounds = summary.get("rounds") if isinstance(summary, dict) else None
    # A run folder sits in its map's folder (`<root>/<map>/<run>/`).
    compared = compared_stages(directory.parent.name, stages)
    if not isinstance(rounds, list) or not 0 < len(rounds) <= MAX_ROUNDS:
        raise CalibrationError(f"{directory}: summary.json has no usable rounds list")
    records: list[RoundRecord] = []
    for index, entry in enumerate(rounds, 1):
        if not isinstance(entry, dict):
            raise CalibrationError(f"{directory}: round {index} is not an object")
        samples, _ = _read_samples(directory / f"telemetry-{index}.jsonl")
        if not samples:
            raise CalibrationError(f"{directory}: telemetry-{index}.jsonl has no samples")
        log = directory / round_file(ROUND_LOGS, index)
        complete = complete_game_rounds(log, entry.get("timescale"))
        if complete is not None:
            where = f"{directory} round {index}"
            records.extend(r for g, lines in complete if (r := _game_round_record(where, g, lines, stages, compared)))
            continue
        game = first_game_round(entry)
        captures = [
            _finite(c.get("t"), f"{directory} round {index} capture", 1e7)
            for c in (game or entry).get("captures") or []
            if isinstance(c, dict)
        ]
        minutes = (game or entry).get("minutes")
        end = _finite(minutes, f"{directory} round {index} minutes", 1e5) * 60.0 if minutes is not None else 0.0
        if game is not None:
            # The samples of a later game round restart their clock: only the first game round is compared.
            samples = [row for row in samples if row[3] <= end] or samples
        end = max(end, max(s[3] for s in samples) + SAMPLE_SECONDS)
        cut = stage_cut(captures, stages, compared)
        if cut is not None:
            samples = [row for row in samples if row[3] <= cut] or samples
            end = cut
        stuck = entry.get("stuck_episodes")
        kills = read_kills(directory / round_file(ROUND_LOGS, index), cut)
        records.append(
            engine_round(
                samples, captures, end, compared, kills=kills, stuck_episodes=stuck if isinstance(stuck, int) else None
            )
        )
    winners = tuple(round_winner(directory, i, e) for i, e in enumerate(rounds, 1))
    flagged = _stored_suspect(summary, rounds, winners)
    return EngineRun(
        directory.name, tuple(records), rule_values(summary) is not None, flagged, winners, summary_inputs(summary)
    )


def _bot_count(value: object) -> int | None:
    """A team size from a summary: a whole number of at least 1, or ``None`` when absent or unusable."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return min(value, MAX_SIDE)


def side_counts(directory: Path) -> tuple[int, int]:
    """The attackers and defenders of a run.

    The engine summary lists the bots it added to each team (`security_bots` attack, `insurgent_bots` defend), so
    that is the truth. The telemetry only holds the players it sampled at its first tick, which misses players
    that were not yet placed, so it is the fallback for a summary that does not list the teams."""
    try:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        summary = None
    rounds = summary.get("rounds") if isinstance(summary, dict) else None
    entry = rounds[0] if isinstance(rounds, list) and rounds and isinstance(rounds[0], dict) else {}
    attackers, defenders = _bot_count(entry.get("security_bots")), _bot_count(entry.get("insurgent_bots"))
    if attackers is not None and defenders is not None:
        return attackers, defenders
    samples, teams = _read_samples(directory / "telemetry-1.jsonl")
    first = min(s[3] for s in samples)
    present = {s[0] for s in samples if s[3] == first}
    attackers_seen = sum(1 for u in present if teams[u] == ATTACK)
    return max(1, min(attackers_seen, MAX_SIDE)), max(1, min(len(present) - attackers_seen, MAX_SIDE))


def load_engine_runs(root: Path, name: str, stages: int) -> tuple[tuple[EngineRun, ...], int, int]:
    """The runs of a map: every folder `<root>/<name>/<run>/`, in name order, and the two team sizes."""
    folders = (
        sorted(p for p in (root / name).iterdir() if (p / "summary.json").is_file()) if (root / name).is_dir() else []
    )
    if not folders:
        raise CalibrationError(f"{root / name}: no run folder with a summary.json")
    runs = tuple(load_run(folder, stages) for folder in folders)
    attackers, defenders = side_counts(folders[0])
    return runs, attackers, defenders


# -- simulator side ------------------------------------------------------------------


def sampled_records(played: Played, samples: SampleLog, kills: KillLog) -> list[RoundRecord]:
    """The `RoundRecord` of each played round, from the probes' samples and kill log."""
    own, killed = played.own(samples), played.own(kills)
    stages = len(played.rules.stages)
    compared = compared_stages(played.rules.sim_map.map_name, stages)
    out = []
    for r in range(played.batch.alive.shape[0]):
        cells: list[tuple[float, float]] = []
        lives: list[float] = []
        count = np.zeros(own["alive"].shape[2], dtype=np.int64)
        cut = stage_cut(played.stages_done(r), stages, compared)
        kept = own["live"][r] & (own["stage"][r] < compared)
        for s in np.flatnonzero(kept):
            for a, alive in enumerate(own["alive"][r, s]):
                if alive:
                    count[a] += 1
                    cells.append((float(own["xy"][r, s, a, 0]), float(own["xy"][r, s, a, 1])))
                elif count[a]:
                    lives.append(float(count[a]) * SAMPLE_SECONDS)
                    count[a] = 0
        lives.extend(float(c) * SAMPLE_SECONDS for c in count if c)
        ended = played.ended(r) if cut is None else min(played.ended(r), cut)
        durations, censored = _objectives(played.stages_done(r), ended, compared)
        victims = kills_of(killed, r)
        if cut is not None:
            victims = [v for v, tick in zip(victims, killed["tick"][r], strict=False) if tick * TICK <= cut]
        out.append(RoundRecord(tuple(cells), tuple(lives), tuple(victims), durations, censored))
    return out


def unpack(vector: Sequence[float] | npt.NDArray[np.float64]) -> FitInputs:
    """The engagement and policy inputs of a parameter vector in `PARAMETERS` order; any other length is refused."""
    if len(vector) != len(PARAMETERS):
        names = ", ".join(name for name, _, _ in PARAMETERS)
        raise CalibrationError(
            f"a fitted parameter vector has {len(PARAMETERS)} values ({names}), not {len(vector)}: "
            "run the calibration again"
        )
    return fit_inputs([float(v) for v in vector])


def simulate(
    item: MapInput,
    vector: Sequence[float] | npt.NDArray[np.float64],
    *,
    rounds: int,
    seed: int,
    first_round: int = 0,
    flags: list[RoundFlags] | None = None,
) -> list[RoundRecord]:
    """Play `rounds` simulated rounds of the map with the parameter vector, sampled like the engine: the
    scripted attackers against the stock defenders. The vector reaches the compiled loop as traced inputs,
    so every vector reuses one compile. The rounds are numbered from `first_round`.
    When `flags` is given, the rounds' sanity flags are appended to it."""
    return simulate_many(item, [vector], rounds=rounds, seed=seed, first_round=first_round, flags=flags)[0]


def simulate_many(
    item: MapInput,
    vectors: Sequence[Sequence[float] | npt.NDArray[np.float64]],
    *,
    rounds: int,
    seed: int,
    first_round: int = 0,
    flags: list[RoundFlags] | None = None,
) -> list[list[RoundRecord]]:
    """`simulate` for each parameter vector, played as one batched loop over the vectors: the same rounds
    and seed for each, so each vector's records are those `simulate` gives it alone. When `flags` is given,
    each vector's sanity flags are appended to it, in vector order. A compile of the loop logs a progress line
    before and after it."""
    return _play_records(_prepare_many(item, vectors, rounds=rounds, seed=seed, first_round=first_round), flags)


def _play_records(prepared: Sequence[Played], flags: list[RoundFlags] | None = None) -> list[list[RoundRecord]]:
    """Play prepared batches as one batched loop and give each its sampled records."""
    out = []
    for played in play_together(prepared):
        if flags is not None:
            flags.append(played.flags())
        samples, kills = played.probes
        out.append(sampled_records(played, samples, kills))
    return out


def loop_counts(prepared: Sequence[Played]) -> str:
    """`passes P, exact chunks E (R%)` for the batches just played: the passes of the batched loop and the
    chunks of them played again on the exact movement path (the largest over the batches, which share a loop)."""
    passes = max((p.batch.loop_passes for p in prepared), default=0)
    exact = max((p.batch.exact_chunks for p in prepared), default=0)
    ratio = f"{100 * exact / passes:.1f}%" if passes else "n/a"
    return f"loop passes {passes}, exact chunks {exact} ({ratio})"


def candidate_bytes(
    item: MapInput,
    vectors: Sequence[Sequence[float] | npt.NDArray[np.float64]],
    *,
    rounds: int,
    seed: int,
) -> int:
    """The device memory XLA plans for the batched loop `simulate_many` plays the vectors with on the map
    (`jaxbatch.loop_bytes`). The loop is compiled and kept, not played."""
    began = time.monotonic()
    planned = loop_bytes([p.batch for p in _prepare_many(item, vectors, rounds=rounds, seed=seed)])
    progress(f"estimate of {item.name}: {planned // MIB} MiB in {time.monotonic() - began:.1f}s")
    return planned


def candidate_estimate(
    item: MapInput,
    vectors: Sequence[Sequence[float] | npt.NDArray[np.float64]],
    *,
    rounds: int,
    seed: int,
) -> int:
    """The memory for each candidate of a population of `len(vectors)` on the map, before anything is measured.
    XLA's plan for one candidate holds the map's shared tables once, so n times it overstates a population.
    The plans for one and two candidates give the shared part and the cost of each added candidate: the
    population is `plan(1) + (n - 1) * (plan(2) - plan(1))`, and the estimate is that divided by n, rounded up.
    A population of one, or a plan that does not grow with the second candidate, gives the plan for one."""
    one = candidate_bytes(item, list(vectors[:1]), rounds=rounds, seed=seed)
    if len(vectors) < 2:
        return one
    step = candidate_bytes(item, list(vectors[:2]), rounds=rounds, seed=seed) - one
    if step <= 0:
        progress(
            f"estimate of {item.name}: the plan does not grow with a second candidate, using {one // MIB} MiB each"
        )
        return one
    return math.ceil((one + (len(vectors) - 1) * step) / len(vectors))


def _prepare_many(
    item: MapInput,
    vectors: Sequence[Sequence[float] | npt.NDArray[np.float64]],
    *,
    rounds: int,
    seed: int,
    first_round: int = 0,
    bucket: Callable[[int], int] | None = None,
) -> list[Played]:
    """The batches `simulate_many` plays, one for each vector, prepared and not played. `bucket` pads the map's
    axes and tables to bucket lengths (`JaxBatch`)."""
    began = time.monotonic()
    sim = ray_map(item.sim_map, item.mesh)
    prepared = []
    for vector in vectors:
        inputs = unpack(vector)
        prepared.append(
            prepare(
                sim,
                lambda agents, inputs=inputs: stock_policies(
                    sim, attackers=ATTACK, defenders=DEFEND, attack=inputs.attack, defend=inputs.defend
                ),
                attackers=item.attackers,
                defenders=item.defenders,
                seed=seed,
                rounds=rounds,
                first_round=first_round,
                engagement=inputs.engagement,
                probes=(SampleLog(SAMPLE_SECONDS), KillLog()),
                reactions={ATTACK: inputs.attacker_reaction, DEFEND: inputs.defender_reaction},
                rate_scales={DEFEND: inputs.defender_rate_scale},
                bucket=bucket,
            )
        )
    for p in prepared:
        p.batch.compile_log = progress
    progress(f"prepared {len(prepared)} candidates of {item.name} in {time.monotonic() - began:.1f}s")
    return prepared


# -- distributions and ranking -------------------------------------------------------


@dataclass(frozen=True)
class Distributions:
    occupancy: dict[tuple[int, int], int]
    kills: dict[tuple[int, int], int]
    lifetimes: tuple[float, ...]
    objective_times: tuple[float, ...]
    # The objectives each round reached, one value per round.
    objective_counts: tuple[float, ...] = ()


def distributions(records: Sequence[RoundRecord], cell: float = CELL) -> Distributions:
    occupancy: Counter[tuple[int, int]] = Counter()
    kills: Counter[tuple[int, int]] = Counter()
    lifetimes: list[float] = []
    objectives: list[float] = []
    counts: list[float] = []
    for record in records:
        counts.append(float(len(record.objective_seconds)))
        occupancy.update((math.floor(x / cell), math.floor(y / cell)) for x, y in record.cells)
        lifetimes.extend(record.lives)
        kills.update((math.floor(x / cell), math.floor(y / cell)) for x, y in record.kills)
        objectives.extend(record.objective_seconds)
    return Distributions(
        dict(sorted(occupancy.items())),
        dict(sorted(kills.items())),
        tuple(sorted(lifetimes)),
        tuple(sorted(objectives)),
        tuple(sorted(counts)),
    )


def reduce_chunk(records: Sequence[RoundRecord]) -> tuple[Distributions, list[RoundRecord]]:
    """A chunk of rounds reduced to its distributions and to records that keep only the objective times, which
    is all the ranking metrics read. The chunk can be freed after this."""
    return distributions(records), [replace(r, cells=(), lives=(), kills=()) for r in records]


def merge_distributions(parts: Sequence[Distributions]) -> Distributions:
    """The distributions of the records the parts were made from, pooled: the same as `distributions` over all
    of them at once, so a long run can be reduced a chunk at a time."""
    occupancy: Counter[tuple[int, int]] = Counter()
    kills: Counter[tuple[int, int]] = Counter()
    for part in parts:
        occupancy.update(part.occupancy)
        kills.update(part.kills)
    return Distributions(
        dict(sorted(occupancy.items())),
        dict(sorted(kills.items())),
        tuple(sorted(v for part in parts for v in part.lifetimes)),
        tuple(sorted(v for part in parts for v in part.objective_times)),
        tuple(sorted(v for part in parts for v in part.objective_counts)),
    )


EMD_MAX_ITERATIONS: Final = 10**9


def _emd_1d(a: Sequence[float], b: Sequence[float]) -> float | None:
    if not a and not b:
        return 0.0
    return float(wasserstein_distance(a, b)) if a and b else None


def _emd_2d(
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    wa: npt.NDArray[np.float64] | None = None,
    wb: npt.NDArray[np.float64] | None = None,
) -> float | None:
    if not len(a) and not len(b):
        return 0.0
    if not len(a) or not len(b):
        return None
    wa = np.ones(len(a)) if wa is None else wa
    wb = np.ones(len(b)) if wb is None else wb
    # The exact transport cost (network simplex) on the Euclidean distances of the cell centers: the value
    # scipy's `wasserstein_distance_nd` gives, without its linear program over every pair of cells.
    return float(ot.emd2(wa / wa.sum(), wb / wb.sum(), cdist(a, b), numItermax=EMD_MAX_ITERATIONS))


def emd_job_bytes(cells_a: int, cells_b: int) -> int:
    """The memory of one 2D EMD: the cost matrix and the flow matrix of the solver, 8 bytes a pair each, and a
    copy made while the matrix is built."""
    return 3 * 8 * cells_a * cells_b


@dataclass(frozen=True)
class EmdJob:
    """One EMD to solve: its planned memory in bytes (0 for the 1D ones) and the call that gives it."""

    bytes: int
    run: Callable[[], float | None]


def emd_jobs(a: Distributions, b: Distributions, cell: float = CELL) -> dict[str, EmdJob]:
    """The four EMDs of two sets of distributions, by name in the report's order. Distances are in Hammer
    units or seconds; a job gives `None` when only one side has data."""

    def points(d: dict[tuple[int, int], int]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        keys = np.array(list(d), dtype=np.float64).reshape(-1, 2)
        return (keys + 0.5) * cell, np.array(list(d.values()), dtype=np.float64)

    def grid(left: dict[tuple[int, int], int], right: dict[tuple[int, int], int]) -> EmdJob:
        def run() -> float | None:
            (pa, wa), (pb, wb) = points(left), points(right)
            return _emd_2d(pa, pb, wa, wb)

        return EmdJob(emd_job_bytes(len(left), len(right)), run)

    return {
        "occupancy": grid(a.occupancy, b.occupancy),
        "kills": grid(a.kills, b.kills),
        "lifetimes": EmdJob(0, lambda: _emd_1d(a.lifetimes, b.lifetimes)),
        "objective_times": EmdJob(0, lambda: _emd_1d(a.objective_times, b.objective_times)),
        "objective_counts": EmdJob(0, lambda: _emd_1d(a.objective_counts, b.objective_counts)),
    }


def emd(a: Distributions, b: Distributions, cell: float = CELL) -> dict[str, float | None]:
    """The EMD of each distribution; `None` when only one side has data."""
    return {name: job.run() for name, job in emd_jobs(a, b, cell).items()}


@dataclass(frozen=True)
class MapDistances:
    """What one map's distance step needs: the engine and simulated distributions on report cells, and on fit
    cells for a fit map."""

    engine: Distributions
    simulated: Distributions
    fit_engine: Distributions | None = None
    fit_simulated: Distributions | None = None


def measure_distances(
    maps: dict[str, MapDistances], *, budget: int, cores: int
) -> tuple[dict[str, dict[str, float | None]], dict[str, dict[str, float | None]]]:
    """The distances of every map: the report-cell EMDs, and the fit-cell EMDs of the fit maps, each by map name.
    The jobs of all maps and metrics share one pool of `emd_concurrency` threads, largest first, and the results
    are read in the maps' order, so the output does not depend on which job finishes first. Each map's
    distributions are removed from `maps` once its jobs are read."""
    jobs: dict[tuple[str, str], dict[str, EmdJob]] = {}
    for name, m in sorted(maps.items()):
        jobs[(name, "report")] = emd_jobs(m.engine, m.simulated, CELL)
        if m.fit_engine is not None and m.fit_simulated is not None:
            jobs[(name, "fit")] = emd_jobs(m.fit_engine, m.fit_simulated, FIT_CELL)
    planned = [job.bytes for named in jobs.values() for job in named.values()]
    workers = choose_fit_concurrency(cores=cores, map_threads=1, budget=budget, population_bytes=planned)
    progress(f"report: solving {len(planned)} distances, {workers} at once")
    report: dict[str, dict[str, float | None]] = {}
    fit: dict[str, dict[str, float | None]] = {}
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="emd") as pool:
        futures = {
            key: {name: pool.submit(job.run) for name, job in sorted(named.items(), key=lambda kv: -kv[1].bytes)}
            for key, named in jobs.items()
        }
        for name in sorted(maps):
            for kind, target in (("report", report), ("fit", fit)):
                done = futures.pop((name, kind), None)
                if done is not None:
                    target[name] = {metric: done[metric].result() for metric in DISTRIBUTIONS}
                jobs.pop((name, kind), None)
            del maps[name]
            progress(f"report: {name} distances done at {time.monotonic() - started:.1f} s, peak RSS {_peak_mib()} MiB")
    return report, fit


def km_median(records: Sequence[RoundRecord]) -> float | None:
    """The Kaplan-Meier median seconds per objective; an objective not taken is censored at the round end."""
    taken = [d for r in records for d in r.objective_seconds]
    censored = [r.censored_seconds for r in records if r.censored_seconds is not None]
    if not taken:
        return None
    sample = cast("CensoredData[np.float64]", CensoredData(uncensored=taken, right=censored))
    survival = ecdf(sample).sf
    for t, p in zip(survival.quantiles, survival.probabilities, strict=True):
        if p <= 0.5:
            return float(t)
    return None


def objectives_per_round(records: Sequence[RoundRecord]) -> float:
    return sum(len(r.objective_seconds) for r in records) / len(records)


def ranking_metrics(records: Sequence[RoundRecord]) -> dict[str, float | None]:
    return {"objectives_per_round": objectives_per_round(records), "seconds_per_objective": km_median(records)}


def tau(a: Sequence[float | None], b: Sequence[float | None]) -> float | None:
    """Kendall tau-b; a median that never reaches one half counts as the longest time."""
    if len(a) < 2:
        return None
    result = float(
        kendalltau(
            [math.inf if v is None else v for v in a], [math.inf if v is None else v for v in b], variant="b"
        ).statistic
    )
    return None if math.isnan(result) else result


# -- the fit and the report ----------------------------------------------------------


def split(names: Sequence[str], seed: int, held_out: int) -> tuple[list[str], list[str]]:
    """The names to fit on and the names held out. With the default seed and count the held-out names are the
    pinned maps among `names` (`regions.CALIBRATION_HELD_OUT_MAPS`), so a new map never moves them; with no
    pinned map among them, or with another seed or count, the seed picks them."""
    if seed == SPLIT_SEED and held_out == HELD_OUT:
        from mapgen.sim.regions import CALIBRATION_HELD_OUT_MAPS  # noqa: PLC0415 - regions imports this module's helpers lazily

        pinned = sorted(n for n in names if n in CALIBRATION_HELD_OUT_MAPS)
        fit = sorted(n for n in names if n not in CALIBRATION_HELD_OUT_MAPS)
        if pinned and fit:
            return fit, pinned
    order = list(np.random.default_rng(seed).permutation(sorted(names)))
    count = min(held_out, max(len(order) - 1, 0))
    return sorted(str(n) for n in order[count:]), sorted(str(n) for n in order[:count])


def _pooled(item: MapInput) -> list[RoundRecord]:
    return [r for run in item.runs for r in run.rounds]


def _spread(item: MapInput) -> dict[str, float | None]:
    if len(item.runs) < 2:
        return dict.fromkeys(DISTRIBUTIONS)
    return emd(distributions(item.runs[0].rounds, FIT_CELL), distributions(item.runs[1].rounds, FIT_CELL), FIT_CELL)


def require_two_runs(fit_maps: Sequence[MapInput]) -> None:
    """Stop when a fit map has fewer than two usable runs: its spread is unknown, and a floor in its place
    would let the map dominate the loss."""
    short = [
        f"{m.name} ({len(m.runs)} usable run{'' if len(m.runs) == 1 else 's'})" for m in fit_maps if len(m.runs) < 2
    ]
    if short:
        raise CalibrationError(
            f"the fit needs at least two usable runs on every fit map; short of runs: {', '.join(short)}"
        )


def spread_floors(fit_maps: Sequence[MapInput], spreads: Mapping[str, Mapping[str, float | None]]) -> dict[str, float]:
    """The floor of each distribution: the 25th percentile (linear method) of its known spreads over the fit maps."""
    floors: dict[str, float] = {}
    for key in DISTRIBUTIONS:
        known = [v for m in fit_maps if (v := spreads[m.name][key]) is not None]
        if not known:
            raise CalibrationError(f"no fit map has a known engine spread for the distribution {key}")
        floors[key] = float(np.percentile(np.asarray(known, dtype=np.float64), SPREAD_FLOOR_PERCENTILE))
    return floors


def fit_spreads(
    by_name: Mapping[str, MapInput], fit_names: Sequence[str]
) -> tuple[dict[str, dict[str, float | None]], dict[str, float]]:
    """The engine spread of every map and the floors from the fit maps' spreads; stops first when a fit map has
    fewer than two usable runs."""
    require_two_runs([by_name[n] for n in fit_names])
    spreads = {n: _spread(by_name[n]) for n in sorted(by_name)}
    return spreads, spread_floors([by_name[n] for n in fit_names], spreads)


def _divisor(spread: float | None, floor: float) -> float:
    """What a term divides by: the spread, or the floor of its distribution when that is higher. `SPREAD_FLOOR`
    only keeps the divisor off zero when a whole distribution has no spread."""
    return max(spread or 0.0, floor, SPREAD_FLOOR)


def loss_rows(
    fit_maps: Sequence[MapInput],
    spreads: Mapping[str, Mapping[str, float | None]],
    floors: Mapping[str, float],
    emds: Mapping[str, Mapping[str, float | None]],
) -> list[dict[str, object]]:
    """The terms of a loss: one row per fit map and distribution (map name, then `DISTRIBUTIONS` order) with the
    engine spread, the floor, the divisor used, the EMD, the term and its share of the total (0 when the total is)."""
    rows: list[dict[str, object]] = []
    for m in sorted(fit_maps, key=lambda m: m.name):
        for key in DISTRIBUTIONS:
            spread = spreads[m.name][key]
            used = _divisor(spread, floors[key])
            e = emds[m.name][key]
            rows.append(
                {
                    "map": m.name,
                    "distribution": key,
                    "engine_spread": spread,
                    "floor": floors[key],
                    "spread_used": used,
                    "emd": e,
                    "term": None if e is None else e / used,
                }
            )
    total = sum(float(r["term"]) for r in rows if isinstance(r["term"], float))
    for r in rows:
        r["share"] = None if r["term"] is None else (float(r["term"]) / total if total > 0 else 0.0)  # ty: ignore[invalid-argument-type]
    return rows


def _peak_mib() -> int:
    """The peak resident memory of the process so far, in MiB (Linux reports KiB)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def _play_report_map(
    item: MapInput, fitted: Sequence[float], rounds: int, seed: int, report_chunk: int, *, fit_cells: bool = False
) -> tuple[list[RoundFlags], list[Distributions], list[RoundRecord], list[Distributions]]:
    """Play the report rounds of a map in chunks. Each chunk is reduced to its distributions and to the
    objective times the ranking needs, then freed: the sampled positions of every round of a map would not fit
    in memory. With `fit_cells`, each chunk is also reduced on `FIT_CELL` cells (the fourth value)."""
    played_flags: list[RoundFlags] = []
    sim_parts: list[Distributions] = []
    sim_records: list[RoundRecord] = []
    fit_parts: list[Distributions] = []
    progress(f"report: playing {item.name} ({rounds} rounds in chunks of {report_chunk})")
    for first in range(0, rounds, report_chunk):
        count = min(report_chunk, rounds - first)
        chunk_records = simulate(item, fitted, rounds=count, seed=seed, first_round=first, flags=played_flags)
        part, slim = reduce_chunk(chunk_records)
        sim_parts.append(part)
        sim_records += slim
        if fit_cells:
            fit_parts.append(distributions(chunk_records, FIT_CELL))
        del chunk_records
        progress(f"report: {item.name} rounds {first + 1}-{first + count} of {rounds} done, peak RSS {_peak_mib()} MiB")
    return played_flags, sim_parts, sim_records, fit_parts


def _suspect_rounds(block: dict[str, Any]) -> dict[str, list[int]]:
    """The flagged round ids of each flag that makes a run suspect."""
    return {k: v["round_ids"] for k, v in block.items() if k in FLAGS and v["share"] > block["suspect_share"]}


def fit_loss(
    fit_maps: Sequence[MapInput],
    spreads: Mapping[str, Mapping[str, float | None]],
    floors: Mapping[str, float] | None = None,
    *,
    rounds: int,
    seed: int,
    log: FitLog | None = None,
    chunk: int | None = None,
    budget: Callable[[], int] | None = None,
    compile_ahead: bool = True,
    concurrency: int | None = None,
    grouped: bool = False,
    programs: list[dict[str, object]] | None = None,
    on_terms: Callable[[dict[str, npt.NDArray[np.float64]]], None] | None = None,
) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
    """The fit's loss over a population: a (parameters, candidates) array gives one loss per candidate, the
    sum over the fit maps of each EMD on `FIT_CELL` cells divided by that map's engine spread (`spreads`), or by
    the floor of its distribution (`floors`, from `spread_floors`) when the spread is lower. Without `floors`, every
    floor is `SPREAD_FLOOR`.

    Each map plays the population in batched loops. Without `chunk`, a batch (`batch_size`: the population or a
    power of two, never above the map's previous batch) holds as many candidates as
    `budget()` bytes (`fit_budget` when not given) hold at the map's per-candidate estimate. Before the map's
    first batch it is the memory XLA plans for the map's loop with one candidate (`candidate_bytes`); after each
    batch it is 1.3 times the growth of the peak memory (the device's on a GPU, else the process's resident memory)
    divided by its candidates (`next_estimate`;
    the plan no longer holds it down). The budget is read again before each
    batch. Each batch logs a progress line with the budget, the estimate, its size and the peak memory of the
    process. Once a map's population is scored, its compiled loops (which hold its
    device buffers) are released when the budget is less than the next map's estimate for the whole population,
    so a short memory holds one map at a time and not the sum over the maps; the persistent compile cache makes
    the next compile of the map a disk read. With room for both, the loops are kept, because compiling a map
    again each generation costs time. A line after each map says whether it was released and gives the memory
    in use. With `log`, each candidate gets a progress line with the time of the
    whole population.

    With `compile_ahead`, the first call compiles the loops before any map plays, in parallel threads sized
    from the budget (`mapgen.sim.aot.compile_all`): first each map's loop for one candidate, which gives its
    estimate, then each map's loop for its first batch. The maps then run the compiled loops. A batch of
    another size compiles its loop when it runs, as without `compile_ahead`. The losses are the same either
    way.

    Several maps are scored at the same time, in threads: the concurrency from the cores, the fit maps and the
    budget read before the population (`choose_fit_concurrency`), or `concurrency` when given (1 scores the
    maps one after the other).
    Each thread sizes its map's batches from its share of the budget (the budget divided by the threads), and
    the maps' loops are released, when the budget cannot hold the maps that start the next population, after
    all of them are scored. Each map adds its own terms, and the terms are summed in the fit maps' order, so
    the losses are the same at any concurrency. A line gives the concurrency and the numbers that set it, and
    each map logs a line when it starts and when it is scored.

    With `grouped` (off by default), the fit maps are grouped by their team sizes instead, and each group plays
    the whole population on all its maps in batched loops of maps padded to bucket shapes (`score_grouped`).
    The memory budget, `chunk`, `compile_ahead` and `concurrency` are then not used. Each candidate gets the
    same rounds and terms as without `grouped`. `programs`, when given, gets one entry for each loop played
    (`score_grouped`).

    `on_terms`, when given, gets each map's terms (one per candidate) by map name after every population;
    they add up to the losses."""
    if chunk is not None and chunk < 1:
        raise CalibrationError(f"the fit chunk must be at least one candidate, not {chunk}")
    if concurrency is not None and concurrency < 1:
        raise CalibrationError(f"the fit must score at least one map at a time, not {concurrency}")
    read_budget = fit_budget if budget is None else budget
    floor_of = dict.fromkeys(DISTRIBUTIONS, SPREAD_FLOOR) if floors is None else dict(floors)
    engine = {m.name: distributions(_pooled(m), FIT_CELL) for m in fit_maps}
    estimates: dict[str, int] = {}
    # Each map's last measured memory per candidate (without a margin), once one of its batches grew the peak.
    measured_each: dict[str, int] = {}
    # Holds a value once the loops were compiled ahead, or when they are not to be.
    ahead_done: list[bool] = [] if compile_ahead else [True]

    def estimate_of(m: MapInput, vectors: npt.NDArray[np.float64]) -> int:
        if m.name not in estimates:
            estimates[m.name] = max(candidate_estimate(m, list(vectors), rounds=rounds, seed=seed), 1)
        return estimates[m.name]

    def score(m: MapInput, vectors: npt.NDArray[np.float64], share: int) -> npt.NDArray[np.float64]:
        each = estimates.get(m.name, FIT_CANDIDATE_FLOOR) if chunk is not None else estimate_of(m, vectors)
        terms, measured, grown = _score_map(
            m,
            vectors,
            engine[m.name],
            spreads[m.name],
            floor_of,
            budget=lambda: read_budget() // share,
            estimate=each,
            chunk=chunk,
            rounds=rounds,
            seed=seed,
        )
        if chunk is None:
            estimates[m.name] = measured
        if grown is not None:
            measured_each[m.name] = grown
        return terms

    def scored(m: MapInput, vectors: npt.NDArray[np.float64], share: int) -> npt.NDArray[np.float64]:
        terms = score(m, vectors, share)
        progress(f"fit: {m.name} scored, {_memory_in_use()} in use")
        return terms

    def population_bytes(m: MapInput, vectors: npt.NDArray[np.float64]) -> int:
        each = estimates.get(m.name, FIT_CANDIDATE_FLOOR) if chunk is not None else estimate_of(m, vectors)
        return each * len(vectors)

    def release_all() -> None:
        clear_loop_cache()
        jax.clear_caches()

    def serially(vectors: npt.NDArray[np.float64]) -> list[npt.NDArray[np.float64]]:
        parts = []
        for i, m in enumerate(fit_maps):
            parts.append(score(m, vectors, 1))
            following = fit_maps[(i + 1) % len(fit_maps)]
            release = following is not m and read_budget() < population_bytes(following, vectors)
            if release:
                release_all()
            progress(f"fit: {m.name} scored, {'released' if release else 'kept'}, {_memory_in_use()} in use")
        return parts

    def together(vectors: npt.NDArray[np.float64], workers: int) -> list[npt.NDArray[np.float64]]:
        parts = _in_threads(fit_maps, workers, lambda m: scored(m, vectors, workers))
        # The maps that start the next population play together: their loops stay only if the budget holds them.
        release = read_budget() < sum(population_bytes(m, vectors) for m in fit_maps[:workers])
        if release:
            release_all()
        progress(f"fit: the maps were scored, {'released' if release else 'kept'}, {_memory_in_use()} in use")
        return parts

    def loss(population: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        began = time.monotonic()
        vectors = np.asarray(population, dtype=np.float64).reshape(len(PARAMETERS), -1).T
        if grouped:
            return finish(
                score_grouped(
                    fit_maps,
                    vectors,
                    engine,
                    spreads,
                    floor_of,
                    rounds=rounds,
                    seed=seed,
                    programs=programs,
                    budget=read_budget,
                ),
                began,
            )
        _compile_fit_ahead(
            ahead_done,
            fit_maps,
            vectors,
            rounds=rounds,
            seed=seed,
            chunk=chunk,
            budget=read_budget,
            estimate=estimate_of,
        )
        workers = _fit_workers(
            concurrency,
            len(fit_maps),
            lambda: (
                read_budget(),
                [
                    _map_need(m.name, population_bytes(m, vectors), measured_each.get(m.name), len(vectors))
                    for m in fit_maps
                ],
            ),
        )
        return finish(serially(vectors) if workers == 1 else together(vectors, workers), began)

    def finish(parts: Sequence[npt.NDArray[np.float64]], began: float) -> npt.NDArray[np.float64]:
        return _fit_totals(fit_maps, parts, began, log=log, on_terms=on_terms)

    return loss


def _fit_totals(
    fit_maps: Sequence[MapInput],
    parts: Sequence[npt.NDArray[np.float64]],
    began: float,
    *,
    log: FitLog | None,
    on_terms: Callable[[dict[str, npt.NDArray[np.float64]]], None] | None,
) -> npt.NDArray[np.float64]:
    """Each candidate's loss from the maps' terms (`parts`, in the fit maps' order), passed to `on_terms` and
    logged."""
    # The maps' terms are added in the fit maps' order, so the loss does not depend on the order maps finish in.
    totals = sum(parts, np.zeros(len(parts[0]), dtype=np.float64))
    if on_terms is not None:
        on_terms({m.name: part for m, part in zip(fit_maps, parts, strict=True)})
    if log is not None:
        log.shares()
        for total in totals:
            log.evaluated(float(total), began)
    return totals


def _map_terms(
    played: Sequence[Sequence[RoundRecord]],
    engine: Distributions,
    spreads: Mapping[str, float | None],
    floors: Mapping[str, float],
) -> npt.NDArray[np.float64]:
    """One map's term of each candidate's loss from the records each candidate played on it."""
    terms = np.zeros(len(played), dtype=np.float64)
    for k, records in enumerate(played):
        for key, value in emd(engine, distributions(records, FIT_CELL), FIT_CELL).items():
            if value is not None:
                term = value / _divisor(spreads[key], floors[key])
                terms[k] += term
                TERM_TALLY.add(key, term)
    return terms


def team_groups(fit_maps: Sequence[MapInput]) -> list[tuple[tuple[int, int], list[MapInput]]]:
    """The fit maps grouped by their team sizes (attackers, defenders): the groups in the order of their first
    map, the maps of each group in the fit maps' order."""
    groups: dict[tuple[int, int], list[MapInput]] = {}
    for m in fit_maps:
        groups.setdefault((m.attackers, m.defenders), []).append(m)
    return list(groups.items())


def play_grouped(
    fit_maps: Sequence[MapInput],
    vectors: Sequence[Sequence[float] | npt.NDArray[np.float64]],
    *,
    rounds: int,
    seed: int,
    programs: list[dict[str, object]] | None = None,
    budget: Callable[[], int] | None = None,
) -> dict[str, list[list[RoundRecord]]]:
    """The records each vector plays on each fit map, with the maps of each team-size group (`team_groups`)
    played together. Every map's batches are padded to the next power of two on each axis (`next_power_of_two`),
    and the batches of all maps whose padded inputs have the same shapes and trace (`loop_shape`) play their
    vectors as one batched loop (`play_together`). Maps whose axes fall in other buckets, or that differ in what
    the loop is compiled for (the stage count sets the length of the sample buffer; a map with climb edges has a
    second walk table), play in a loop of their own. Each vector gets the records `simulate_many` gives it.

    Each loop is sized on its own, and the loops play one after another, so a loop's candidates are as many as
    `budget()` bytes (`fit_budget` when not given) hold at its own plan (`grouped_chunk`): XLA's plans for the
    loop with 2 and 4 candidates on the padded shapes (`grouped_plan`) give its memory for any count. A population
    larger than the chunk plays in several loops of that size, the last one filled up with the population's first
    candidates (the loop it reuses is the one of the full batches).

    `programs`, when given, gets one entry for each loop, in play order: the team sizes, its maps, its batches,
    the candidates, rounds and agents of each batch, each map's areas and edges and their padded lengths, the
    memory XLA planned for it, and the seconds the loop took to play, with its compile."""
    read_budget = fit_budget if budget is None else budget
    out: dict[str, list[list[RoundRecord]]] = {m.name: [] for m in fit_maps}
    for teams, group in team_groups(fit_maps):
        classes: dict[Any, list[MapInput]] = {}
        for m in group:
            shape = _prepare_many(m, list(vectors[:1]), rounds=rounds, seed=seed, bucket=next_power_of_two)[0]
            classes.setdefault(loop_shape(shape.batch), []).append(m)
        for members in classes.values():
            two, four = (
                (grouped_plan(members, vectors, n, rounds=rounds, seed=seed) for n in (2, 4))
                if len(vectors) > 1
                else (0, 0)
            )
            previous: int | None = None
            first = 0
            while first < len(vectors):
                free = read_budget()
                size = grouped_chunk(free, two, four, len(vectors), previous)
                previous = size
                part = list(vectors[first : first + size])
                padded = part + list(vectors[: size - len(part)])
                prepared = {
                    m.name: _prepare_many(m, padded, rounds=rounds, seed=seed, bucket=next_power_of_two)
                    for m in members
                }
                batches = [p for m in members for p in prepared[m.name]]
                planned = loop_bytes([p.batch for p in batches])
                began = time.monotonic()
                played = _play_records(batches)
                seconds = time.monotonic() - began
                for i, m in enumerate(members):
                    out[m.name].extend(played[i * size : i * size + len(part)])
                progress(
                    f"fit: grouped loop of {len(members)} maps ({', '.join(m.name for m in members)}), "
                    f"{teams[0]} against {teams[1]}, candidates {first + 1}-{first + len(part)} of {len(vectors)} "
                    f"(chunk of {size}, {rounds} rounds; budget {free // MIB} MiB, {two // MIB} and {four // MIB} MiB "
                    f"planned for 2 and 4 candidates, {planned // MIB} MiB planned), played in {seconds:.1f}s, "
                    f"{loop_counts(batches)}, peak RSS {_peak_mib()} MiB"
                )
                if programs is not None:
                    programs.append(
                        _program_entry(
                            teams,
                            members=members,
                            prepared=prepared,
                            batches=len(batches),
                            candidates=size,
                            rounds=rounds,
                            planned=planned,
                            seconds=seconds,
                        )
                    )
                first += len(part)
    return out


def grouped_plan(
    members: Sequence[MapInput],
    vectors: Sequence[Sequence[float] | npt.NDArray[np.float64]],
    candidates: int,
    *,
    rounds: int,
    seed: int,
) -> int:
    """The device memory XLA plans for the grouped loop that plays `candidates` vectors on each of `members`,
    on the padded shapes the loop plays (`next_power_of_two`): the population's first vectors, taken again from
    the start when it has fewer. With two candidates or more, it is the stacked program the loop plays."""
    picked = [vectors[k % len(vectors)] for k in range(candidates)]
    batches = [
        p.batch for m in members for p in _prepare_many(m, picked, rounds=rounds, seed=seed, bucket=next_power_of_two)
    ]
    return loop_bytes(batches)


def grouped_chunk(free: int, two: int, four: int, population: int, previous: int | None = None) -> int:
    """The candidates of a grouped loop's next chunk: the whole population or the largest power of two below it
    whose memory fits in `free` bytes, at least one, and never above the loop's previous chunk. `two` and `four`
    are XLA's plans for the loop with 2 and 4 candidates; the loop with n candidates takes
    `two + (n - 2) * (four - two) / 2`. A plan for one candidate would be a different program (a single batch
    is not stacked), so it does not give the cost of each added candidate."""
    step = max(four - two, 0) / 2
    sizes = [population] + [1 << k for k in range(population.bit_length() - 1, -1, -1) if 1 << k < population]
    size = next((n for n in sizes if two + (n - 2) * step <= free), 1)
    return size if previous is None else min(size, previous)


def _program_entry(
    teams: tuple[int, int],
    *,
    members: Sequence[MapInput],
    prepared: Mapping[str, Sequence[Played]],
    batches: int,
    candidates: int,
    rounds: int,
    planned: int,
    seconds: float,
) -> dict[str, object]:
    shapes = {}
    for m in members:
        batch = prepared[m.name][0].batch
        areas, edges = len(m.sim_map.areas), len(batch.geometry.seconds)
        shapes[m.name] = {"areas": [areas, batch.size(areas)], "edges": [edges, batch.size(edges)]}
    return {
        "teams": {"attackers": teams[0], "defenders": teams[1]},
        "maps": [m.name for m in members],
        "batches": batches,
        "candidates": candidates,
        "rounds": rounds,
        "agents": len(prepared[members[0].name][0].batch.agents),
        "shapes": shapes,
        "planned_bytes": planned,
        "seconds": round(seconds, 3),
    }


def score_grouped(
    fit_maps: Sequence[MapInput],
    vectors: npt.NDArray[np.float64],
    engine: Mapping[str, Distributions],
    spreads: Mapping[str, Mapping[str, float | None]],
    floors: Mapping[str, float],
    *,
    rounds: int,
    seed: int,
    programs: list[dict[str, object]] | None = None,
    budget: Callable[[], int] | None = None,
) -> list[npt.NDArray[np.float64]]:
    """Each fit map's term of each candidate's loss, in the fit maps' order, from the rounds `play_grouped` plays."""
    played = play_grouped(fit_maps, list(vectors), rounds=rounds, seed=seed, programs=programs, budget=budget)
    return [_map_terms(played[m.name], engine[m.name], spreads[m.name], floors) for m in fit_maps]


def _in_threads(
    fit_maps: Sequence[MapInput], workers: int, score: Callable[[MapInput], npt.NDArray[np.float64]]
) -> list[npt.NDArray[np.float64]]:
    """`score` of each map, `workers` maps at a time in threads, in the maps' order. The shared tables of as many
    maps as play at once are held meanwhile."""
    hold_map_tables(workers)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fit-map") as pool:
            return list(pool.map(score, fit_maps))
    finally:
        hold_map_tables(1)


@dataclass(frozen=True)
class _MapNeed:
    """One fit map's memory for a population: what its estimate gives (`estimated`) and what concurrency is
    planned from (`planned`: the measured figure with its margin when `measured`, else the estimate)."""

    name: str
    estimated: int
    planned: int
    measured: bool


def _map_need(name: str, estimated: int, measured: int | None, candidates: int) -> _MapNeed:
    """A map's memory for a population of `candidates`: planned from its measured memory per candidate times
    `CONCURRENCY_SAFETY` when it has one, else from its estimate."""
    if measured is None:
        return _MapNeed(name, estimated, math.ceil(estimated * CONCURRENCY_SAFETY), False)
    return _MapNeed(name, estimated, math.ceil(measured * CONCURRENCY_SAFETY) * candidates, True)


def _need_label(need: _MapNeed) -> str:
    """`estimate/measured` in MiB for the population, `-` for a map without a measure."""
    measured = f"{need.planned // MIB}" if need.measured else "-"
    return f"{need.estimated // MIB}/{measured}"


def _fit_workers(concurrency: int | None, maps: int, measure: Callable[[], tuple[int, list[_MapNeed]]]) -> int:
    """The maps the fit scores at once: `concurrency` when given (at most the maps), one for one map, else
    `choose_fit_concurrency` of the budget and the maps' planned memory that `measure()` gives (read only
    then). Logs it with the numbers that set it: for each map the estimate and the measured figure."""
    if concurrency is not None or maps == 1:
        workers = min(concurrency or 1, maps)
        progress(f"fit: scoring {workers} of {maps} maps at once ({'forced' if concurrency else 'one fit map'})")
        return workers
    free, needs = measure()
    cores = len(os.sched_getaffinity(0))
    workers = choose_fit_concurrency(
        cores=cores, map_threads=FIT_MAP_THREADS, budget=free, population_bytes=[n.planned for n in needs]
    )
    largest = [_need_label(n) for n in sorted(needs, key=lambda n: (-n.planned, n.name))]
    progress(
        f"fit: scoring {workers} of {maps} maps at once (chosen; {cores} cores, {FIT_MAP_THREADS} threads per map, "
        f"budget {free // MIB} MiB, populations as estimate/measured, largest first "
        f"[{', '.join(largest)}] MiB)"
    )
    return workers


def _rows_of(vectors: npt.NDArray[np.float64]) -> list[npt.NDArray[np.float64]]:
    """The rows of a candidates x parameters array."""
    return [cast("npt.NDArray[np.float64]", row) for row in vectors]


def _score_map(
    m: MapInput,
    vectors: npt.NDArray[np.float64],
    engine: Distributions,
    spreads: Mapping[str, float | None],
    floors: Mapping[str, float],
    *,
    budget: Callable[[], int],
    estimate: int,
    chunk: int | None,
    rounds: int,
    seed: int,
) -> tuple[npt.NDArray[np.float64], int, int | None]:
    """The map's term of each candidate's loss (`fit_loss`), the per-candidate estimate after its batches, and
    the last measured memory per candidate (None when no batch grew the peak). Without `chunk`, each batch holds
    the candidates `budget()` holds at the estimate."""
    progress(f"fit: {m.name} started")
    terms = np.zeros(len(vectors), dtype=np.float64)
    first = 0
    grown: int | None = None
    previous: int | None = None
    while first < len(vectors):
        free = budget()
        size = min(chunk, len(vectors)) if chunk is not None else batch_size(free, estimate, len(vectors), previous)
        previous = size
        batch = _rows_of(vectors[first : first + size])
        # A short last batch is filled up to the batch size with the population's first candidates, so it
        # reuses the loop the full batches compiled; their records are dropped. Copies of its own last
        # candidate would not do: a batch whose candidates are all equal compiles a loop of its own.
        padded = batch + _rows_of(vectors[: size - len(batch)])
        prepared = _prepare_many(m, padded, rounds=rounds, seed=seed)
        planned = 0 if chunk is not None else loop_bytes([p.batch for p in prepared])
        before = _memory_now_and_peak()[0]
        played = _play_records(prepared)[: len(batch)]
        terms[first : first + len(batch)] = _map_terms(played, engine, spreads, floors)
        measured = max(_memory_now_and_peak()[1] - before, 0) // len(padded)
        used = estimate
        if chunk is None and measured > 0:
            grown = measured
        if chunk is None:
            estimate = next_estimate(estimate, measured)
        progress(
            f"fit: {m.name} candidates {first + 1}-{first + len(batch)} of {len(vectors)} done "
            f"(chunk of {len(padded)}, {rounds} rounds each; budget {free // MIB} MiB, "
            f"{used // MIB} MiB per candidate estimated, {planned // len(padded) // MIB} MiB planned, "
            f"{measured // MIB} MiB measured, {estimate // MIB} MiB for the next batch), "
            f"{loop_counts(prepared)}, peak RSS {_peak_mib()} MiB"
        )
        first += len(batch)
    return terms, estimate, grown


def _memory_now_and_peak() -> tuple[int, int]:
    """The memory a batch's growth is measured on, now and its peak so far: the device's on a GPU (the loop's
    buffers live there, and the process's resident memory does not count them), else the process's."""
    usage = device_usage()
    return usage if usage is not None else (resident_bytes(), peak_bytes())


def batch_size(free: int, estimate: int, population: int, previous: int | None = None) -> int:
    """The candidates of the next batch: what `free` bytes hold at `estimate` each, snapped down to the whole
    population or a power of two, and never above the previous batch of the map. Each batch size is a new array
    shape, so XLA compiles a new loop for it; a few fixed sizes keep the compiled loop in use as the estimate moves."""
    fits = max(1, free // max(estimate, 1))
    size = population if fits >= population else 1 << (fits.bit_length() - 1)
    return size if previous is None else min(size, previous)


def next_estimate(estimate: int, measured: int) -> int:
    """The per-candidate estimate for the next batch: the measured growth of the peak memory per
    candidate times `MEASURED_SAFETY`, whatever the plan said. The peak is a high-water mark, so a batch that
    stays under an earlier peak measures nothing (0) and leaves the estimate as it was."""
    if measured <= 0:
        return estimate
    return max(math.ceil(measured * MEASURED_SAFETY), 1)


def _compile_loops(
    jobs: Sequence[tuple[MapInput, list[npt.NDArray[np.float64]]]], *, rounds: int, seed: int, budget: Callable[[], int]
) -> None:
    """Compile, in parallel, the loop each map plays its vectors with, unless it is kept already, and keep it."""
    programs, keys = [], []
    for m, batch in jobs:
        batches = [p.batch for p in _prepare_many(m, batch, rounds=rounds, seed=seed)]
        began = time.monotonic()
        lowered = lower_together(batches)
        progress(
            f"{'lowered' if lowered is not None else 'kept already:'} the loop of {len(batch)} candidates of {m.name} "
            f"in {time.monotonic() - began:.1f}s"
        )
        if lowered is not None:
            keys.append(lowered[0])
            programs.append(Program(m.name, lowered[1]))
    for key, loop in zip(keys, compile_all(programs, budget=budget, log=progress, planned=planned_bytes), strict=True):
        keep_loop(key, loop)


def _compile_fit_ahead(
    done: list[bool],
    fit_maps: Sequence[MapInput],
    vectors: npt.NDArray[np.float64],
    *,
    rounds: int,
    seed: int,
    chunk: int | None,
    budget: Callable[[], int],
    estimate: Callable[[MapInput, npt.NDArray[np.float64]], int],
) -> None:
    """Unless `done` holds a value, compile the fit's loops before any map plays and mark `done`: without a
    `chunk`, each map's loop for one candidate (whose plan `estimate` reads), then each map's loop for the first
    batch `fit_loss` gives it, from the same budget and estimate."""
    if done:
        return
    done.append(True)
    if chunk is None:
        _compile_loops([(m, _rows_of(vectors[:1])) for m in fit_maps], rounds=rounds, seed=seed, budget=budget)
    jobs = []
    for m in fit_maps:
        size = chunk if chunk is not None else max(1, budget() // estimate(m, vectors))
        jobs.append((m, _rows_of(vectors[: min(size, len(vectors))])))
    _compile_loops(jobs, rounds=rounds, seed=seed, budget=budget)


def choose_fit_concurrency(*, cores: int, map_threads: int, budget: int, population_bytes: Sequence[int]) -> int:
    """How many fit maps are scored at once: the fewest of `cores // map_threads`, the maps (one population
    estimate in bytes each in `population_bytes`), and the most maps whose estimates `budget` holds, counted from
    the largest map down; and at least one."""
    held, total = 0, 0
    for need in sorted(population_bytes, reverse=True):
        total += need
        if total > budget:
            break
        held += 1
    return max(1, min(cores // max(map_threads, 1), len(population_bytes), held))


def _memory_in_use() -> str:
    """The device memory in use on a GPU, else the resident memory of the process."""
    stats = jax.devices()[0].memory_stats()
    if stats and "bytes_in_use" in stats:
        return f"device {int(stats['bytes_in_use']) // MIB} MiB"
    return f"resident {resident_bytes() // MIB} MiB"


def fit_budget() -> int:
    """The memory the fit's next batch may use: `memory_budget` with the JAX device's free memory."""
    return memory_budget(device_free=device_free_bytes())


def _warm_vector(report: object, what: str = "warm-start report") -> tuple[list[float], str]:
    """The fitted parameters of a previous report, in `PARAMETERS` order, and its identity (the sha256 of its
    `inputs`). A report that is not a calibration, whose parameter list differs from `PARAMETERS`, or whose
    value is missing, not finite or outside its bounds is refused."""
    fit = report.get("fit") if isinstance(report, dict) else None
    listed = fit.get("parameters") if isinstance(fit, dict) else None
    if not isinstance(listed, list):
        raise CalibrationError(f"the {what} has no fit parameters")
    names = [p.get("name") if isinstance(p, dict) else None for p in listed]
    if names != [n for n, _, _ in PARAMETERS]:
        raise CalibrationError(
            f"the parameter list changed since the {what}, so it cannot be used; "
            f"the file has {names}, the simulator fits {[n for n, _, _ in PARAMETERS]}. Run a global fit"
        )
    vector = []
    for entry, (name, low, high) in zip(listed, PARAMETERS, strict=True):
        value = entry.get("fitted")
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            raise CalibrationError(f"the {what} has no finite value for {name}")
        if not low <= value <= high:
            raise CalibrationError(f"the {what} value of {name} ({value}) is outside its bounds {low} to {high}")
        vector.append(float(value))
    identity = hashlib.sha256(dumps({"inputs": cast(dict[str, Any], report).get("inputs")})).hexdigest()
    return vector, identity


def neutral_vector() -> list[float]:
    """The parameters of a report with no fit, in `PARAMETERS` order.

    The correction and `defender_rate_scale` are 1.0. The rest are what the simulator uses when nothing is
    fitted: `defender_reaction` is the shared `EngagementParams.reaction_time`.
    """
    given = {
        "engagement_correction": 1.0,
        "defender_rate_scale": 1.0,
        "defender_reaction": EngagementParams().reaction_time,
    }
    return [float(given[name]) for name, _, _ in PARAMETERS]


def parameter_entries(vector: Sequence[float]) -> list[dict[str, object]]:
    """The report's entry of each parameter: its bounds and value, and for a parameter with an expected range
    (`EXPECTED_RANGES`), that range and whether the value is outside it."""
    entries: list[dict[str, object]] = []
    for (name, low, high), value in zip(PARAMETERS, vector, strict=True):
        entry: dict[str, object] = {"name": name, "low": low, "high": high, "fitted": value}
        if name in EXPECTED_RANGES:
            expected_low, expected_high = EXPECTED_RANGES[name]
            entry["expected"] = [expected_low, expected_high]
            entry["outside_expected"] = not expected_low <= value <= expected_high
        entries.append(entry)
    return entries


def _neutral_fit(timing: dict[str, float] | None) -> tuple[list[float], dict[str, object]]:
    """The neutral parameters and a `fit` block that says they are not a fit, for a run that skips the fit."""
    vector = neutral_vector()
    progress("fit: skipped, using the neutral parameters")
    if timing is not None:
        timing["fit_seconds"] = 0.0
    block: dict[str, object] = {
        "parameters": parameter_entries(vector),
        "loss": None,
        "iterations": 0,
        "rounds_per_evaluation": 0,
        "cell": FIT_CELL,
        "max_iterations": 0,
        "population": 0,
        "search": {"kind": "neutral", "source_inputs_sha256": None, "evaluations": 0},
    }
    return vector, block


FIT_SCHEMA_NAME: Final = "sim-calibration-fit"
FIT_SCHEMA_VERSION: Final = 1


def read_fit(document: object) -> dict[str, Any]:
    """Check a fit file (parsed JSON) written as soon as a fit ends: its schema name and version and its
    parameter list must match the current simulator. Returns the document."""
    schema = document.get("schema") if isinstance(document, dict) else None
    if not isinstance(schema, dict) or schema.get("name") != FIT_SCHEMA_NAME:
        raise CalibrationError(f"the fit file is not a {FIT_SCHEMA_NAME} file")
    if schema.get("version") != FIT_SCHEMA_VERSION:
        raise CalibrationError(
            f"the fit file has schema version {schema.get('version')}; "
            f"this simulator reads version {FIT_SCHEMA_VERSION}"
        )
    _warm_vector(document, "fit file")
    return cast(dict[str, Any], document)


def write_fit(document: dict[str, object], path: Path) -> None:
    """Write a fit file atomically: a temporary file in the same folder, then a rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(path, dumps(document))


def fit_path(report: Path) -> Path:
    """Where the fit of the report at `report` goes: beside it, `<stem>.fit.json`."""
    return report.with_name(f"{report.stem}.fit.json")


def generation_size(population: int) -> int:
    """How many candidates a generation of the fit has: `population` for each parameter, and at least what SciPy takes.
    SciPy adds the missing ones to a global search itself, but refuses a smaller start population."""
    return max(population * len(PARAMETERS), SMALLEST_POPULATION)


def warm_population(start: Sequence[float], size: int, seed: int) -> npt.NDArray[np.float64]:
    """`size` candidates for differential evolution: `start` first, then points drawn around it inside the bounds."""
    rng = np.random.default_rng(seed)
    low = np.array([lo for _, lo, _ in PARAMETERS])
    high = np.array([hi for _, _, hi in PARAMETERS])
    around = np.asarray(start, dtype=np.float64) + rng.normal(0.0, WARM_SPREAD, (size - 1, len(start))) * (high - low)
    return np.vstack([np.asarray(start, dtype=np.float64), np.clip(around, low, high)])


def _saved_fit(fit_from: dict[str, Any], timing: dict[str, float] | None) -> tuple[list[float], dict[str, object]]:
    """The fitted parameters and the `fit` block of a fit file, for a run that skips the fit."""
    fitted, _ = _warm_vector(read_fit(fit_from), "fit file")
    progress("fit: skipped, using the fit file")
    if timing is not None:
        timing["fit_seconds"] = 0.0
    return fitted, fit_from["fit"]


def _check_neutral(neutral: bool, fit_from: object, warm_start: object) -> None:
    """Refuse the neutral parameters together with a fit file or a warm start: each says where the values come from."""
    if neutral and (fit_from is not None or warm_start is not None):
        raise CalibrationError("neutral cannot be combined with a fit file or a warm start")


def _validate_fit_options(neutral: bool, fit_from: object, warm_start: object, optimizer: str) -> OptimizerName:
    """Validate mutually exclusive fit options and the requested optimizer name."""
    _check_neutral(neutral, fit_from, warm_start)
    return _check_optimizer(optimizer)


def _skipped_fit(
    neutral: bool, fit_from: dict[str, Any] | None, timing: dict[str, float] | None, floors: dict[str, float]
) -> tuple[list[float], dict[str, object]]:
    """The parameters and `fit` block of a run that skips the fit: the neutral ones, or those of a fit file."""
    fitted, block = _neutral_fit(timing) if neutral else _saved_fit(cast(dict[str, Any], fit_from), timing)
    return fitted, {**block, "spread_floors": floors, "spread_floor_percentile": SPREAD_FLOOR_PERCENTILE}


def _check_optimizer(optimizer: str) -> OptimizerName:
    """Validate that ``optimizer`` is one of the supported calibration optimizers."""
    if optimizer not in OPTIMIZERS:
        allowed = ", ".join(OPTIMIZERS)
        raise CalibrationError(f"unknown optimizer {optimizer!r}; expected one of {allowed}")
    return optimizer


def parameter_bounds() -> BoundSpec:
    """Box bounds of ``PARAMETERS`` as a JAX ``BoundSpec``."""
    return BoundSpec.from_arrays(
        jnp.asarray([lo for _, lo, _ in PARAMETERS], dtype=jnp.float32),
        jnp.asarray([hi for _, _, hi in PARAMETERS], dtype=jnp.float32),
    )


def minimize_calibration_loss(
    loss_fn: Callable[[jax.Array], jax.Array],
    *,
    seed: int = FIT_SEED,
    generations: int = FIT_ITERATIONS,
    popsize: int | None = None,
    sigma0: float = 0.3,
    donate_state: bool = True,
) -> CMAState:
    """Run ``minimize_batched`` over ``PARAMETERS`` bounds for a pure-JAX single-candidate loss."""
    bounds = parameter_bounds()
    return minimize_batched(
        loss_fn,
        bounds.low,
        bounds.high,
        key=jax.random.key(seed),
        generations=generations,
        popsize=popsize,
        sigma0=sigma0,
        donate_state=donate_state,
    )


def _run_cmaes_search(
    loss_fn: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    *,
    optimizer: Literal["sep_cmaes", "cmaes"],
    start: list[float] | None,
    seed: int,
    max_iterations: int,
    population: int,
    fit_log: FitLog,
) -> tuple[list[float], float, int]:
    """Run batched ask/tell Sep-CMA-ES or full-covariance CMA-ES over a ``(D, B) -> (B,)`` loss."""
    bounds = parameter_bounds()
    low_np = np.array([lo for _, lo, _ in PARAMETERS], dtype=np.float64)
    high_np = np.array([hi for _, _, hi in PARAMETERS], dtype=np.float64)
    lam = generation_size(population)
    sigma0 = WARM_SPREAD if start is not None else 0.3
    state: SepCMAState | CMAState
    if optimizer == "sep_cmaes":
        state = init_sep_cma(bounds.low, bounds.high, popsize=lam, sigma0=sigma0)
    else:
        state = init_cma(bounds.low, bounds.high, popsize=lam, sigma0=sigma0)
    start_np: npt.NDArray[np.float64] | None = None
    if start is not None:
        start_np = np.clip(np.asarray(start, dtype=np.float64), low_np, high_np)
        start_arr = jnp.asarray(start_np, dtype=bounds.low.dtype)
        state = state._replace(mean=bounds.to_unit(start_arr), best_x=jnp.clip(start_arr, bounds.low, bounds.high))
    key = jax.random.key(seed)
    generations = max(1, max_iterations)
    best_vec: list[float] | None = None
    best_val = math.inf
    for gen in range(generations):
        key, k_ask = jax.random.split(key)
        if isinstance(state, SepCMAState):
            candidates = sep_cma_ask(k_ask, state, bounds.low, bounds.high, popsize=lam)
        else:
            candidates = cma_ask(k_ask, state, bounds.low, bounds.high, popsize=lam)
        cand_np = np.asarray(candidates, dtype=np.float64).copy()
        if gen == 0 and start_np is not None:
            candidates = candidates.at[0].set(jnp.asarray(start_np, dtype=bounds.low.dtype))
            cand_np[0] = start_np
        losses_np = np.asarray(loss_fn(cand_np.T), dtype=np.float64).reshape(-1)
        finite = np.isfinite(losses_np)
        if np.any(finite):
            masked = np.where(finite, losses_np, np.inf)
            best_idx = int(np.argmin(masked))
            cand_loss = float(masked[best_idx])
            if cand_loss < best_val:
                best_val = cand_loss
                best_vec = [float(v) for v in cand_np[best_idx]]
        losses_jax = jnp.asarray(losses_np, dtype=bounds.low.dtype)
        if isinstance(state, SepCMAState):
            state = sep_cma_tell(state, candidates, losses_jax, bounds.low, bounds.high)
        else:
            state = cma_tell(state, candidates, losses_jax, bounds.low, bounds.high)
        logged_loss = best_val if best_vec is not None else float(state.best_loss)
        fit_log.generation(SimpleNamespace(fun=logged_loss))
    if best_vec is None:
        return (
            [float(v) for v in np.asarray(state.best_x, dtype=np.float64)],
            float(state.best_loss),
            int(state.generation),
        )
    return best_vec, best_val, int(state.generation)


def _search(
    fit_maps: list[MapInput],
    spreads: dict[str, dict[str, float | None]],
    floors: dict[str, float],
    *,
    start: list[float] | None,
    source: str | None,
    seed: int,
    fit_rounds: int,
    max_iterations: int,
    population: int,
    fit_chunk: int | None,
    fit_concurrency: int | None,
    grouped: bool,
    timing: dict[str, float] | None,
    optimizer: OptimizerName = DEFAULT_OPTIMIZER,
) -> tuple[list[float], dict[str, object]]:
    """Run the configured calibration optimizer and return fitted parameters with the report's ``fit`` block."""
    chosen = _check_optimizer(optimizer)
    fit_log = FitLog()
    loss_fn = fit_loss(
        fit_maps,
        spreads,
        floors,
        rounds=fit_rounds,
        seed=seed,
        log=fit_log,
        chunk=fit_chunk,
        concurrency=fit_concurrency,
        grouped=grouped,
    )
    began = time.perf_counter()
    if chosen == "de":
        result = differential_evolution(
            # scipy's stubs type only the one-candidate loss.
            cast(Any, loss_fn),
            [(lo, hi) for _, lo, hi in PARAMETERS],
            seed=seed,
            maxiter=max_iterations,
            popsize=population,
            init="latinhypercube" if start is None else warm_population(start, generation_size(population), seed),
            polish=False,
            callback=fit_log.generation,
            # The loss gets the whole population of a generation at once and plays it in batched loops of chunks.
            vectorized=True,
            updating="deferred",
        )
        fitted = [float(v) for v in result.x]
        best_loss = float(result.fun)
        iterations = int(result.nit)
    else:
        fitted, best_loss, iterations = _run_cmaes_search(
            loss_fn,
            optimizer=chosen,
            start=start,
            seed=seed,
            max_iterations=max_iterations,
            population=population,
            fit_log=fit_log,
        )
    if timing is not None:
        timing["fit_seconds"] = time.perf_counter() - began
    fit_block = {
        "parameters": parameter_entries(fitted),
        "loss": best_loss,
        "iterations": iterations,
        "rounds_per_evaluation": fit_rounds,
        "cell": FIT_CELL,
        "spread_floors": floors,
        "spread_floor_percentile": SPREAD_FLOOR_PERCENTILE,
        "max_iterations": max_iterations,
        "population": population,
        "search": {
            "kind": "global" if start is None else "warm",
            "optimizer": chosen,
            "source_inputs_sha256": source,
            "evaluations": fit_log.evaluations,
        },
    }
    return fitted, fit_block


def calibrate(
    maps: Sequence[MapInput],
    *,
    seed: int = FIT_SEED,
    split_seed: int = SPLIT_SEED,
    held_out: int = HELD_OUT,
    rounds: int = SIM_ROUNDS,
    fit_rounds: int = FIT_ROUNDS,
    max_iterations: int | None = None,
    population: int | None = None,
    warm_start: object | None = None,
    confirmation: dict[str, object] | None = None,
    report_chunk: int = REPORT_CHUNK,
    fit_chunk: int | None = None,
    fit_concurrency: int | None = None,
    timing: dict[str, float] | None = None,
    grouped_fit: bool = False,
    fit_from: dict[str, Any] | None = None,
    neutral: bool = False,
    optimizer: OptimizerName = DEFAULT_OPTIMIZER,
    on_fit: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Fit on the fit maps, then report every map and the ranking agreement on the held-out maps.

    `optimizer` selects the search strategy: `sep_cmaes` (default), `cmaes`, or legacy `de`
    (`scipy.optimize.differential_evolution`).

    `fit_chunk` fixes the candidates the fit plays in one batched loop on a map; without it the free memory
    sizes each batch (`fit_loss`). `fit_concurrency` fixes how many fit maps are scored at once (1: one after
    the other); without it `fit_loss` chooses. `grouped_fit` plays the fit maps of each team-size group together
    (`fit_loss`, `grouped`; off by default). None of them changes the report.

    `timing`, when given, gets the fit's wall time in seconds (`fit_seconds`). It is kept out of the report,
    so the same inputs and seed still give the same bytes (`write_timing` writes it beside the report).

    `warm_start` is a previous report (parsed JSON): the search then starts from its fitted parameters and runs a
    short local search (`WARM_ITERATIONS` generations of `WARM_POPULATION` times 10 candidates unless
    `max_iterations` and `population` say otherwise). Without it, the full global search runs
    (`FIT_ITERATIONS`, `FIT_POPULATION`). The report's `fit.search` says which ran.

    `on_fit`, when given, gets the fit document (`read_fit` reads it back) as soon as the fit ends, before the
    report starts. `fit_from` is such a document: the fit is skipped and the report uses its fitted parameters.
    `neutral` skips the fit too and uses `neutral_vector`; the `fit` block says `search.kind` is `neutral`.
    It cannot be combined with `fit_from` or `warm_start`.

    `confirmation` (from `mapgen.sim.confirm.calibration_input`) is carried into the report unchanged: the
    engine's disagreements with simulated strategies are read next to the fit and do not change it.
    """
    chosen_optimizer = _validate_fit_options(neutral, fit_from, warm_start, optimizer)
    log_device()
    start, source = _warm_vector(warm_start) if warm_start is not None else (None, None)
    if max_iterations is None:
        max_iterations = FIT_ITERATIONS if start is None else WARM_ITERATIONS
    if population is None:
        population = FIT_POPULATION if start is None else WARM_POPULATION
    inputs = inputs_block({m.name: {r.name: r.inputs for r in m.runs} for m in maps}, played_rules_block())
    suspect_baselines = {
        m.name: {r.name: list(r.suspect_reasons) for r in m.runs if r.suspect_reasons}
        for m in sorted(maps, key=lambda m: m.name)
    }
    suspect_baselines = {n: runs for n, runs in suspect_baselines.items() if runs}
    # A suspect baseline says little about the map, so the fit and the report leave it out; a map with no
    # other run is left out whole.
    kept = [replace(m, runs=tuple(r for r in m.runs if not r.suspect_reasons)) for m in without_left_out_maps(maps)]
    maps = [m for m in kept if m.runs]
    by_name = {m.name: m for m in maps}
    if len(by_name) != len(maps) or len(maps) < 2:
        raise CalibrationError("calibration needs at least two maps with different names")
    progress(f"baselines loaded: {len(maps)} maps")
    fit_names, held_names = split(sorted(by_name), split_seed, held_out)
    spreads, floors = fit_spreads(by_name, fit_names)
    if neutral or fit_from is not None:
        fitted, fit_block = _skipped_fit(neutral, fit_from, timing, floors)
    else:
        fitted, fit_block = _search(
            [by_name[n] for n in fit_names],
            spreads,
            floors,
            start=start,
            source=source,
            seed=seed,
            fit_rounds=fit_rounds,
            max_iterations=max_iterations,
            population=population,
            fit_chunk=fit_chunk,
            fit_concurrency=fit_concurrency,
            timing=timing,
            grouped=grouped_fit,
            optimizer=chosen_optimizer,
        )
        if on_fit is not None:
            on_fit(
                {
                    "schema": {"name": FIT_SCHEMA_NAME, "version": FIT_SCHEMA_VERSION},
                    "inputs": inputs,
                    "seed": seed,
                    "split": {"seed": split_seed, "fit": fit_names, "held_out": held_names},
                    "fit": fit_block,
                }
            )
    progress("report: simulating each map")
    per_map: dict[str, dict[str, object]] = {}
    sim_metrics: dict[str, dict[str, float | None]] = {}
    sanity: dict[str, dict[str, Any]] = {}
    to_measure: dict[str, MapDistances] = {}
    for n in sorted(by_name):
        item = by_name[n]
        played_flags, sim_parts, sim_records, fit_parts = _play_report_map(
            item, fitted, rounds, seed, report_chunk, fit_cells=n in fit_names
        )
        progress(f"report: {n} measuring the distances to the engine rounds")
        sanity[n] = flags_block(RoundFlags.join(played_flags))
        sim_metrics[n] = ranking_metrics(sim_records)
        pooled = _pooled(item)
        to_measure[n] = MapDistances(
            distributions(pooled),
            merge_distributions(sim_parts),
            distributions(pooled, FIT_CELL) if n in fit_names else None,
            merge_distributions(fit_parts) if n in fit_names else None,
        )
        stuck = [r.stuck_episodes for r in pooled if r.stuck_episodes is not None]
        per_map[n] = {
            "role": "held_out" if n in held_names else "fit",
            "emd": {},
            "engine_spread": {**spreads[n], "stuck_episodes": None},
            "engine_stuck_episodes_per_round": sum(stuck) / len(stuck) if stuck else None,
            "engine_rounds": len(pooled),
            "simulated_rounds": rounds,
            "engine": ranking_metrics(pooled),
            "engine_runs": [ranking_metrics(run.rounds) for run in item.runs[:2]],
            "simulator": sim_metrics[n],
            "sanity": sanity[n],
        }
        del sim_parts, sim_records, pooled
    map_emds, fit_emds = measure_distances(to_measure, budget=fit_budget(), cores=os.cpu_count() or 1)
    for n, entry in per_map.items():
        entry["emd"] = {**map_emds[n], "stuck_episodes": None}
    progress("report: ranking agreement")
    suspect_maps = {n: sanity[n] for n in sorted(sanity) if sanity[n]["suspect"]}
    suspect = bool(suspect_maps)
    agreement: dict[str, object] = {}
    for metric in ("objectives_per_round", "seconds_per_objective"):
        engine = [ranking_metrics(_pooled(by_name[n]))[metric] for n in held_names]
        pairs = [[ranking_metrics(r.rounds)[metric] for r in by_name[n].runs[:2]] for n in held_names]
        agreement[metric] = {
            "simulator_vs_engine": tau([sim_metrics[n][metric] for n in held_names], engine),
            "engine_vs_engine": tau([p[0] for p in pairs], [p[1] for p in pairs])
            if all(len(p) == 2 for p in pairs)
            else None,
        }
    extra: dict[str, object] = {} if confirmation is None else {"confirmation": confirmation}
    return {
        **extra,
        "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
        "inputs": inputs,
        "defender_policy": DEFENDER_POLICY,
        "kits": kits.report_block(),
        "fit_cost": dict(FIT_COST),
        "suspect": suspect,
        "suspect_baselines": suspect_baselines,
        "suspect_maps": {n: _suspect_rounds(b) for n, b in suspect_maps.items()},
        "seed": seed,
        "split": {"seed": split_seed, "fit": fit_names, "held_out": held_names},
        "fit": fit_block,
        "loss_terms": loss_rows([by_name[n] for n in fit_names], spreads, floors, fit_emds),
        "report_cell": CELL,
        "sample_seconds": SAMPLE_SECONDS,
        "team_sizes": "from the players present at the first telemetry sample of the first run of each map",
        "rules": {
            "profile": ROUND_SERVER,
            "compared": list(COMPARED_RULES),
            "played": {n: simulator_rules(1).rules[n].value for n in COMPARED_RULES},
            "runs_without_recorded_rules": sorted(
                f"{n}/{run.name}" for n in sorted(by_name) for run in by_name[n].runs if not run.rules_recorded
            ),
        },
        "maps": per_map,
        "rank_agreement": agreement,
        "notes": [
            "Puppets are the attackers and stock bots the defenders: the simulated defenders play the stock-defender"
            " model, fitted to the bots.",
            "Simulated agents never get stuck, so the stuck-episode EMD is null.",
        ],
    }


NOISE_SCHEMA_NAME: Final = "fit-noise"
NOISE_SCHEMA_VERSION: Final = 1


def default_vector() -> list[float]:
    """The middle of every parameter's range: the candidate to measure when no report gives one."""
    return [(lo + hi) / 2 for _, lo, hi in PARAMETERS]


def _std(values: Sequence[float]) -> float:
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1)) if len(values) > 1 else 0.0


def measure_fit_noise(
    maps: Sequence[MapInput],
    *,
    rounds: Sequence[int],
    repeats: int,
    seed: int = FIT_SEED,
    split_seed: int = SPLIT_SEED,
    held_out: int = HELD_OUT,
    warm_start: object | None = None,
    fit_chunk: int | None = None,
    fit_concurrency: int | None = None,
    seconds: dict[int, float] | None = None,
) -> dict[str, object]:
    """Score one fixed candidate `repeats` times with the seeds `seed`, `seed + 1`, ... at each value of
    `rounds` (simulated rounds per fit evaluation) on the fit maps, to show how noisy the fit's loss is.

    The candidate is the fitted vector of the report `warm_start`, else `default_vector()`. The maps are
    filtered and split as `calibrate` does. Per value the document gives every loss, their mean
    and standard deviation (n - 1), and the same per fit map. `seconds`, when given, gets the wall time of each
    value; it stays out of the document, so the same inputs give the same bytes."""
    if repeats < 1 or not rounds or any(r < 1 for r in rounds):
        raise CalibrationError("the noise measurement needs at least one repeat and rounds of at least 1")
    kept = [replace(m, runs=tuple(r for r in m.runs if not r.suspect_reasons)) for m in without_left_out_maps(maps)]
    by_name = {m.name: m for m in kept if m.runs}
    if len(by_name) != len(kept) or len(by_name) < 2:
        raise CalibrationError("the noise measurement needs at least two maps with different names")
    fit_names, _ = split(sorted(by_name), split_seed, held_out)
    spreads, floors = fit_spreads(by_name, fit_names)
    candidate = default_vector() if warm_start is None else _warm_vector(warm_start)[0]
    column = np.asarray(candidate, dtype=np.float64).reshape(-1, 1)
    values: list[dict[str, object]] = []
    for count in rounds:
        began = time.perf_counter()
        losses: list[float] = []
        terms: dict[str, list[float]] = {n: [] for n in fit_names}
        for k in range(repeats):
            seen: dict[str, npt.NDArray[np.float64]] = {}
            loss = fit_loss(
                [by_name[n] for n in fit_names],
                spreads,
                floors,
                rounds=count,
                seed=seed + k,
                chunk=fit_chunk,
                concurrency=fit_concurrency,
                on_terms=seen.update,
            )
            losses.append(float(loss(column)[0]))
            for n in fit_names:
                terms[n].append(float(seen[n][0]))
        elapsed = time.perf_counter() - began
        if seconds is not None:
            seconds[count] = elapsed
        progress(
            f"noise: {count} rounds, {repeats} seeds: mean loss {np.mean(losses):.4f},"
            f" standard deviation {_std(losses):.4f}, {elapsed:.1f} s"
        )
        values.append(
            {
                "fit_rounds": count,
                "losses": losses,
                "mean_loss": float(np.mean(losses)),
                "loss_std": _std(losses),
                "per_map": {
                    n: {"mean": float(np.mean(terms[n])), "std": _std(terms[n]), "terms": terms[n]} for n in fit_names
                },
            }
        )
    return {
        "schema": {"name": NOISE_SCHEMA_NAME, "version": NOISE_SCHEMA_VERSION},
        "seed": seed,
        "repeats": repeats,
        "split": {"seed": split_seed, "fit": fit_names},
        "candidate": candidate,
        "values": values,
    }


def write_report(document: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dumps(document))


TIMING_SCHEMA_NAME: Final = "sim-calibration-timing"
TIMING_SCHEMA_VERSION: Final = 1


def timing_path(report: Path) -> Path:
    """Where the wall times of the report at `report` go: beside it, `<stem>.timing.json`."""
    return report.with_name(f"{report.stem}.timing.json")


def write_timing(timing: dict[str, float], report: Path) -> Path:
    """Write the wall times of a calibration beside its report; they differ from run to run."""
    path = timing_path(report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        dumps(
            {"schema": {"name": TIMING_SCHEMA_NAME, "version": TIMING_SCHEMA_VERSION}, **dict(sorted(timing.items()))}
        )
    )
    return path


def load_inputs(
    engine_dir: Path,
    corpus_dir: Path,
    cache_dir: Path | None = None,
    build: Callable[[Path], SimMap] | None = None,
) -> list[MapInput]:
    """Every map folder of `engine_dir` with its simulator map from `<corpus_dir>/<name>/<name>.bsp`.

    The map, with its ray visibility, comes from the simulator cache when the cache holds one built from the
    same BSP and `.nav`; otherwise it is built (by `build`) and written to the cache. The same holds for the
    map's walk tables (`SimMap.load_walks`)."""
    from mapgen.sim.map import SimMapError, build_sim_map, cached_sim_map, sim_cache_dir  # noqa: PLC0415
    from mapgen.sim.walks import WalkError  # noqa: PLC0415

    names = sorted(p.name for p in engine_dir.iterdir() if p.is_dir()) if engine_dir.is_dir() else []
    if not names:
        raise CalibrationError(f"{engine_dir}: no map folders")
    log_device()
    cache = sim_cache_dir() if cache_dir is None else cache_dir
    builder = build_sim_map if build is None else build
    inputs = []
    for name in names:
        began = time.monotonic()
        try:
            sim, cached = cached_sim_map(corpus_dir / name / f"{name}.bsp", cache, builder)
            mesh = sim.collision_mesh()
        except (SimMapError, OSError) as error:
            raise CalibrationError(f"{name}: {error}") from error
        progress(
            f"simulator map {name} {'read from the cache' if cached else 'built'} in {time.monotonic() - began:.1f}s"
        )
        began = time.monotonic()
        try:
            walks_cached = sim.load_walks(cache)
        except (WalkError, OSError) as error:
            raise CalibrationError(f"{name}: walk tables: {error}") from error
        progress(
            f"walk tables {name}: {'read from cache' if walks_cached else 'built'} in {time.monotonic() - began:.1f}s"
        )
        runs, attackers, defenders = load_engine_runs(engine_dir, name, len(sim.stages))
        inputs.append(MapInput(name, sim, mesh, runs, attackers, defenders))
    return inputs
