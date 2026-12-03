"""Calibrating the simulator against engine telemetry.

`calibrate` fits a small set of engagement and policy parameters to engine
rounds with scipy `differential_evolution` (fixed seed) on some of the maps,
holds the other maps out, and reports for every map the earth mover's distance
(EMD, scipy's `wasserstein_distance` and `wasserstein_distance_nd`) between the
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

import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.optimize import differential_evolution
from scipy.stats import CensoredData, ecdf, kendalltau, wasserstein_distance, wasserstein_distance_nd

from mapgen.analyze.output import dumps
from mapgen.build.playtest import ROUND_LOGS, round_file
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.botlog import BotLogError, read_log
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import TICK, AgentSpec, Batch
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.engagement import Engagement
from mapgen.sim.map import SimMap
from mapgen.sim.scripted import ScriptedAttackerFactory, ScriptedDefenderFactory, ScriptedParams
from mapgen.sim.settings import ROUND_SERVER, EngagementParams

SCHEMA_NAME: Final = "sim-calibration"
SCHEMA_VERSION: Final = 1
SAMPLE_SECONDS: Final = 5.0
CELL: Final = 64.0
# The fit measures occupancy and kills on coarser cells: the exact transport cost grows with the cells squared.
FIT_CELL: Final = 256.0
SIM_ROUNDS: Final = 200
FIT_ROUNDS: Final = 20
# Generations and population multiplier of the fit, kept low so a fit on 9 maps stays near two hours.
FIT_ITERATIONS: Final = 8
FIT_POPULATION: Final = 2
HELD_OUT: Final = 4
SPLIT_SEED: Final = 1
FIT_SEED: Final = 1
SPREAD_FLOOR: Final = 1e-3
MAX_ROUNDS: Final = 1000
MAX_SAMPLES: Final = 2_000_000
MAX_SIDE: Final = 32
DISTRIBUTIONS: Final = ("occupancy", "kills", "lifetimes", "objective_times")
ATTACK, DEFEND = 2, 3

# The fitted parameters and their bounds (low, high), in vector order.
PARAMETERS: Final = (
    ("rate_scale", 0.3, 3.0),  # multiplies every weapon's base kill rate
    ("half_scale", 0.5, 2.0),  # multiplies every weapon's half-damage distance
    ("reaction", 0.1, 1.0),  # seconds, in the engagement model and in the attackers' policy
    ("spread", 0.0, 1.0),  # attackers' route spread
    ("aggression", 0.0, 1.0),  # chance an engaged attacker keeps walking
    ("hold_radius", 200.0, 1200.0),  # defenders' hold radius
)


class CalibrationError(ValueError):
    """The engine data is missing or malformed."""


@dataclass(frozen=True)
class RoundRecord:
    """One round, whichever side it came from, reduced to what the distributions need."""

    cells: tuple[tuple[float, float], ...]  # a sampled player position for each sample
    lives: tuple[float, ...]  # seconds of each life, in whole samples
    kills: tuple[tuple[float, float], ...]  # victim positions
    objective_seconds: tuple[float, ...]  # durations of the objectives taken
    censored_seconds: float | None  # time from the last capture to the end, when objectives remain
    stuck_episodes: int | None = None


@dataclass(frozen=True)
class EngineRun:
    """A baseline or puppet run of a map: its rounds."""

    name: str
    rounds: tuple[RoundRecord, ...]


@dataclass(frozen=True)
class MapInput:
    name: str
    sim_map: SimMap
    mesh: CollisionMesh | None
    runs: tuple[EngineRun, ...]
    attackers: int
    defenders: int


# -- engine side ---------------------------------------------------------------------


def _finite(value: object, where: str, high: float = 1_000_000.0) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or abs(value) > high:
        raise CalibrationError(f"{where}: {value!r} is not a usable number")
    return float(value)


def _objectives(captures: Sequence[float], end: float, stages: int) -> tuple[tuple[float, ...], float | None]:
    times = sorted(captures)[:stages]
    previous = 0.0
    durations = []
    for t in times:
        durations.append(max(t - previous, 0.0))
        previous = t
    return tuple(durations), (max(end - previous, 0.0) if len(times) < stages else None)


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


def read_kills(path: Path) -> list[tuple[float, float]]:
    """The victim positions of the `killed` lines of a round's server log, read with the shared log parser.

    A log can hold several rounds while the round's telemetry covers only the first, so only the kills up to the
    first round end count."""
    try:
        document = read_log(path, {})
    except BotLogError as error:
        raise CalibrationError(str(error)) from error
    ends = [r["second"] for r in document["rounds"]]
    last = min(ends) if ends else None
    return [
        (float(k["victim_position"][0]), float(k["victim_position"][1]))
        for k in document["kills"]
        if last is None or k["second"] <= last
    ]


def load_run(directory: Path, stages: int) -> EngineRun:
    """A run folder: `summary.json` and one `telemetry-N.jsonl` for each round of the summary."""
    try:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CalibrationError(f"{directory}: summary.json unreadable: {error}") from error
    rounds = summary.get("rounds") if isinstance(summary, dict) else None
    if not isinstance(rounds, list) or not 0 < len(rounds) <= MAX_ROUNDS:
        raise CalibrationError(f"{directory}: summary.json has no usable rounds list")
    records = []
    for index, entry in enumerate(rounds, 1):
        if not isinstance(entry, dict):
            raise CalibrationError(f"{directory}: round {index} is not an object")
        samples, _ = _read_samples(directory / f"telemetry-{index}.jsonl")
        if not samples:
            raise CalibrationError(f"{directory}: telemetry-{index}.jsonl has no samples")
        captures = [
            _finite(c.get("t"), f"{directory} round {index} capture", 1e7)
            for c in entry.get("captures") or []
            if isinstance(c, dict)
        ]
        minutes = entry.get("minutes")
        end = _finite(minutes, f"{directory} round {index} minutes", 1e5) * 60.0 if minutes is not None else 0.0
        end = max(end, max(s[3] for s in samples) + SAMPLE_SECONDS)
        stuck = entry.get("stuck_episodes")
        kills = read_kills(directory / round_file(ROUND_LOGS, index))
        records.append(
            engine_round(
                samples, captures, end, stages, kills=kills, stuck_episodes=stuck if isinstance(stuck, int) else None
            )
        )
    return EngineRun(directory.name, tuple(records))


def side_counts(directory: Path) -> tuple[int, int]:
    """The attackers and defenders of the first round: distinct players of each team at the first sample time."""
    samples, teams = _read_samples(directory / "telemetry-1.jsonl")
    first = min(s[3] for s in samples)
    present = {s[0] for s in samples if s[3] == first}
    attackers = sum(1 for u in present if teams[u] == ATTACK)
    return max(1, min(attackers, MAX_SIDE)), max(1, min(len(present) - attackers, MAX_SIDE))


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


@dataclass
class Recorder:
    """A tick hook (put it last) that samples the batch like the engine does and builds `RoundRecord`s."""

    rules: CheckpointRules
    cells: list[list[tuple[float, float]]] = field(default_factory=list)
    lives: list[list[float]] = field(default_factory=list)
    kills: list[list[tuple[float, float]]] = field(default_factory=list)
    engagement: Engagement | None = None
    _count: npt.NDArray[np.int64] | None = None
    _last: npt.NDArray[np.float64] | None = None
    _seen: list[int] = field(default_factory=list)

    def __call__(self, batch: Batch, sight: object) -> None:
        rounds, agents = batch.alive.shape
        if self._count is None:
            self._count = np.zeros((rounds, agents), dtype=np.int64)
            self._last = np.zeros((rounds, agents, 2))
            self.cells = [[] for _ in range(rounds)]
            self.lives = [[] for _ in range(rounds)]
            self.kills = [[] for _ in range(rounds)]
            self._seen = [0] * rounds
        assert self._last is not None
        if self.engagement is not None:
            for r in range(rounds):
                for kill in self.engagement.kills[r][self._seen[r] :]:
                    x, y = batch.positions[r, kill.victim, :2]
                    self.kills[r].append((float(x), float(y)))
                self._seen[r] = len(self.engagement.kills[r])
        if batch.tick % round(SAMPLE_SECONDS / TICK):
            return
        for r in range(rounds):
            if batch.round_over[r]:
                continue
            for a in range(agents):
                if batch.alive[r, a]:
                    self._count[r, a] += 1
                    self._last[r, a] = batch.positions[r, a, :2]
                    self.cells[r].append((float(self._last[r, a, 0]), float(self._last[r, a, 1])))
                elif self._count[r, a]:
                    self._close(r, a)

    def _close(self, r: int, a: int) -> None:
        assert self._count is not None
        assert self._last is not None
        self.lives[r].append(float(self._count[r, a]) * SAMPLE_SECONDS)
        self._count[r, a] = 0

    def records(self, batch: Batch) -> list[RoundRecord]:
        assert self._count is not None
        out = []
        stages = len(self.rules.stages)
        for r in range(batch.alive.shape[0]):
            for a in range(batch.alive.shape[1]):
                if self._count[r, a]:
                    self._close(r, a)
            end = float(batch.ended_at[r]) if not np.isnan(batch.ended_at[r]) else batch.time_limit
            done = [float(t) for t in self.rules.stage_done[r] if not np.isnan(t)]
            durations, censored = _objectives(done, end, stages)
            out.append(
                RoundRecord(tuple(self.cells[r]), tuple(self.lives[r]), tuple(self.kills[r]), durations, censored)
            )
        return out


def unpack(vector: Sequence[float] | npt.NDArray[np.float64]) -> tuple[EngagementParams, ScriptedParams]:
    """The engagement and policy parameters for a parameter vector in `PARAMETERS` order."""
    rate, half, reaction, spread, aggression, hold = (float(v) for v in vector)
    base = EngagementParams()
    engagement = EngagementParams(
        base_rate=tuple((w, v * rate) for w, v in base.base_rate),
        half_distance=tuple((w, v * half) for w, v in base.half_distance),
        reaction_time=reaction,
    )
    scripted = ScriptedParams(spread=spread, aggression=aggression, reaction=reaction, hold_radius=hold)
    return engagement, scripted


def simulate(
    item: MapInput, vector: Sequence[float] | npt.NDArray[np.float64], *, rounds: int, seed: int
) -> list[RoundRecord]:
    """Play `rounds` simulated rounds of the map with the parameter vector, sampled like the engine."""
    sim = item.sim_map
    stage = sim.stages[0]
    if stage.attacker_spawn is None or stage.defender_spawn is None:
        raise CalibrationError(f"{item.name}: the first stage has no spawn zones")
    a_areas, d_areas = stage.attacker_spawn.nav_areas, stage.defender_spawn.nav_areas
    agents = [AgentSpec(ATTACK, ((a_areas[i % len(a_areas)],),)) for i in range(item.attackers)] + [
        AgentSpec(DEFEND, ((d_areas[i % len(d_areas)],),)) for i in range(item.defenders)
    ]
    engagement_params, scripted = unpack(vector)
    rules = CheckpointRules(sim)
    driver = PolicyDriver(
        sim, {ATTACK: ScriptedAttackerFactory(scripted), DEFEND: ScriptedDefenderFactory(scripted)}, rules
    )
    engagement = Engagement(["rifle"] * len(agents), engagement_params)
    recorder = Recorder(rules, engagement=engagement)
    batch = Batch(
        sim,
        agents,
        seed=seed,
        rounds=rounds,
        time_limit=ROUND_SERVER.round_time,
        hooks=(driver, engagement, rules, recorder),
        ends_on_arrival=False,
        mesh=item.mesh,
    )
    batch.run()
    return recorder.records(batch)


# -- distributions and ranking -------------------------------------------------------


@dataclass(frozen=True)
class Distributions:
    occupancy: dict[tuple[int, int], int]
    kills: dict[tuple[int, int], int]
    lifetimes: tuple[float, ...]
    objective_times: tuple[float, ...]


def distributions(records: Sequence[RoundRecord], cell: float = CELL) -> Distributions:
    occupancy: Counter[tuple[int, int]] = Counter()
    kills: Counter[tuple[int, int]] = Counter()
    lifetimes: list[float] = []
    objectives: list[float] = []
    for record in records:
        occupancy.update((math.floor(x / cell), math.floor(y / cell)) for x, y in record.cells)
        lifetimes.extend(record.lives)
        kills.update((math.floor(x / cell), math.floor(y / cell)) for x, y in record.kills)
        objectives.extend(record.objective_seconds)
    return Distributions(
        dict(sorted(occupancy.items())),
        dict(sorted(kills.items())),
        tuple(sorted(lifetimes)),
        tuple(sorted(objectives)),
    )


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
    return float(wasserstein_distance_nd(a, b, wa, wb))


def emd(a: Distributions, b: Distributions, cell: float = CELL) -> dict[str, float | None]:
    """The EMD of each distribution; `None` when only one side has data. Distances are in Hammer units or seconds."""

    def points(d: dict[tuple[int, int], int]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        keys = np.array(list(d), dtype=np.float64).reshape(-1, 2)
        return (keys + 0.5) * cell, np.array(list(d.values()), dtype=np.float64)

    (pa, wa), (pb, wb) = points(a.occupancy), points(b.occupancy)
    (ka, kwa), (kb, kwb) = points(a.kills), points(b.kills)
    return {
        "occupancy": _emd_2d(pa, pb, wa, wb),
        "kills": _emd_2d(ka, kb, kwa, kwb),
        "lifetimes": _emd_1d(a.lifetimes, b.lifetimes),
        "objective_times": _emd_1d(a.objective_times, b.objective_times),
    }


def km_median(records: Sequence[RoundRecord]) -> float | None:
    """The Kaplan-Meier median seconds per objective; an objective not taken is censored at the round end."""
    taken = [d for r in records for d in r.objective_seconds]
    censored = [r.censored_seconds for r in records if r.censored_seconds is not None]
    if not taken:
        return None
    survival = ecdf(CensoredData(uncensored=taken, right=censored)).sf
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
    """The names to fit on and the names held out, picked once by the seed."""
    order = list(np.random.default_rng(seed).permutation(sorted(names)))
    count = min(held_out, max(len(order) - 1, 0))
    return sorted(str(n) for n in order[count:]), sorted(str(n) for n in order[:count])


def _pooled(item: MapInput) -> list[RoundRecord]:
    return [r for run in item.runs for r in run.rounds]


def _spread(item: MapInput) -> dict[str, float | None]:
    if len(item.runs) < 2:
        return dict.fromkeys(DISTRIBUTIONS)
    return emd(distributions(item.runs[0].rounds), distributions(item.runs[1].rounds))


def calibrate(
    maps: Sequence[MapInput],
    *,
    seed: int = FIT_SEED,
    split_seed: int = SPLIT_SEED,
    held_out: int = HELD_OUT,
    rounds: int = SIM_ROUNDS,
    fit_rounds: int = FIT_ROUNDS,
    max_iterations: int = FIT_ITERATIONS,
    population: int = FIT_POPULATION,
    confirmation: dict[str, object] | None = None,
) -> dict[str, object]:
    """Fit on the fit maps, then report every map and the ranking agreement on the held-out maps.

    `confirmation` (from `mapgen.sim.confirm.calibration_input`) is carried into the report unchanged: the
    engine's disagreements with simulated strategies are read next to the fit and do not change it.
    """
    by_name = {m.name: m for m in maps}
    if len(by_name) != len(maps) or len(maps) < 2:
        raise CalibrationError("calibration needs at least two maps with different names")
    fit_names, held_names = split(sorted(by_name), split_seed, held_out)
    spreads = {n: _spread(by_name[n]) for n in sorted(by_name)}
    engine_pooled = {n: distributions(_pooled(by_name[n]), FIT_CELL) for n in fit_names}

    def loss(vector: npt.NDArray[np.float64]) -> float:
        total = 0.0
        for n in fit_names:
            sim = distributions(simulate(by_name[n], vector, rounds=fit_rounds, seed=seed), FIT_CELL)
            for key, value in emd(engine_pooled[n], sim, FIT_CELL).items():
                if value is not None:
                    total += value / max(spreads[n][key] or 0.0, SPREAD_FLOOR)
        return total

    result = differential_evolution(
        loss,
        [(lo, hi) for _, lo, hi in PARAMETERS],
        seed=seed,
        maxiter=max_iterations,
        popsize=population,
        polish=False,
        updating="immediate",
    )
    fitted = [float(v) for v in result.x]
    per_map: dict[str, object] = {}
    sim_metrics: dict[str, dict[str, float | None]] = {}
    for n in sorted(by_name):
        item = by_name[n]
        sim_records = simulate(item, fitted, rounds=rounds, seed=seed)
        sim_metrics[n] = ranking_metrics(sim_records)
        pooled = _pooled(item)
        stuck = [r.stuck_episodes for r in pooled if r.stuck_episodes is not None]
        per_map[n] = {
            "role": "held_out" if n in held_names else "fit",
            "emd": {**emd(distributions(pooled), distributions(sim_records)), "stuck_episodes": None},
            "engine_spread": {**spreads[n], "stuck_episodes": None},
            "engine_stuck_episodes_per_round": sum(stuck) / len(stuck) if stuck else None,
            "engine_rounds": len(pooled),
            "simulated_rounds": rounds,
            "engine": ranking_metrics(pooled),
            "engine_runs": [ranking_metrics(run.rounds) for run in item.runs[:2]],
            "simulator": sim_metrics[n],
        }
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
        "seed": seed,
        "split": {"seed": split_seed, "fit": fit_names, "held_out": held_names},
        "fit": {
            "parameters": [
                {"name": n, "low": lo, "high": hi, "fitted": v}
                for (n, lo, hi), v in zip(PARAMETERS, fitted, strict=True)
            ],
            "loss": float(result.fun),
            "iterations": int(result.nit),
            "rounds_per_evaluation": fit_rounds,
            "cell": FIT_CELL,
            "max_iterations": max_iterations,
            "population": population,
        },
        "report_cell": CELL,
        "sample_seconds": SAMPLE_SECONDS,
        "team_sizes": "from the players present at the first telemetry sample of the first run of each map",
        "maps": per_map,
        "rank_agreement": agreement,
        "notes": [
            "Puppets are the attackers and stock bots the defenders: the scripted defenders are fitted to bots.",
            "Simulated agents never get stuck, so the stuck-episode EMD is null.",
        ],
    }


def write_report(document: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dumps(document))


def load_inputs(engine_dir: Path, corpus_dir: Path) -> list[MapInput]:
    """Every map folder of `engine_dir` with its simulator map, built from `<corpus_dir>/<name>/<name>.bsp`."""
    from mapgen.sim.map import SimMapError, build_sim_map  # noqa: PLC0415

    names = sorted(p.name for p in engine_dir.iterdir() if p.is_dir()) if engine_dir.is_dir() else []
    if not names:
        raise CalibrationError(f"{engine_dir}: no map folders")
    inputs = []
    for name in names:
        try:
            sim = build_sim_map(corpus_dir / name / f"{name}.bsp")
            mesh = sim.collision_mesh()
            sim = sim.with_ray_visibility(mesh)
        except (SimMapError, OSError) as error:
            raise CalibrationError(f"{name}: {error}") from error
        runs, attackers, defenders = load_engine_runs(engine_dir, name, len(sim.stages))
        inputs.append(MapInput(name, sim, mesh, runs, attackers, defenders))
    return inputs
