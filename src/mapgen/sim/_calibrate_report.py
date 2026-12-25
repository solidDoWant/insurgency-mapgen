"""Constants, telemetry loading, distributions, spreads, fit I/O, and report helpers for `mapgen.sim.calibrate`."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Literal, cast

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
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
from mapgen.model.botlog import BotLogError, parse_log, read_log
from mapgen.sim.calibration_inputs import summary_inputs
from mapgen.sim.gpu_calibrate import BoundSpec
from mapgen.sim.jaxcache import cache_summary
from mapgen.sim.jaxstock import EXPECTED_RANGES, FIT_PARAMETERS
from mapgen.sim.map import SimMap
from mapgen.sim.sanity import compared_stages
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


@dataclass(frozen=True)
class MapDistances:
    """What one map's distance step needs: the engine and simulated distributions on report cells, and on fit
    cells for a fit map."""

    engine: Distributions
    simulated: Distributions
    fit_engine: Distributions | None = None
    fit_simulated: Distributions | None = None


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


NOISE_SCHEMA_NAME: Final = "fit-noise"
NOISE_SCHEMA_VERSION: Final = 1


def default_vector() -> list[float]:
    """The middle of every parameter's range: the candidate to measure when no report gives one."""
    return [(lo + hi) / 2 for _, lo, hi in PARAMETERS]


def _std(values: Sequence[float]) -> float:
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1)) if len(values) > 1 else 0.0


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
