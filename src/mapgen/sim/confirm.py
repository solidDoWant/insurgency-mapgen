"""Engine confirmation: replay a map's top strategies in the engine and compare with the simulator.

`plan` takes the best attacker strategies of an archive (`mapgen sim evolve`) and writes, for each, the
genome the puppets replay (the `puppet_strategy` build option, which runs the same level-1 and level-2 code
as the simulator) and the folder name the operator returns its engine run in.

`report` reads those run folders (the layout `mapgen sim calibrate` reads: `summary.json`, one
`telemetry-N.jsonl` and one server log per round), plays the same strategy in the simulator, and compares per
strategy: the win rate, the seconds per objective, and where the kills are. A strategy whose engine result and
simulator result differ by more than a tolerance is marked a disagreement. A disagreement is a simulator error;
`mapgen sim calibrate --confirmation` carries the report into its output so the error is read with the fit.

Both documents carry a schema version and are written through the shared writer, so the same input gives the
same bytes.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from mapgen.analyze.output import dumps
from mapgen.sim.calibrate import (
    ATTACK,
    DEFEND,
    CalibrationError,
    Recorder,
    RoundRecord,
    distributions,
    emd,
    km_median,
    load_run,
    side_counts,
)
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import AgentSpec, Batch
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.engagement import Engagement
from mapgen.sim.evolve import EvolveError, EvolveMap, decode, default_vector, genome_vector, names
from mapgen.sim.layered import LayeredAttackerFactory, LayeredDefenderFactory
from mapgen.sim.settings import ROUND_SERVER

PLAN_SCHEMA: Final = "sim-confirmation-plan"
REPORT_SCHEMA: Final = "sim-confirmation"
SCHEMA_VERSION: Final = 1
DEFAULT_COUNT: Final = 3
MAX_COUNT: Final = 16
SIM_ROUNDS: Final = 100
SIM_SEED: Final = 1
# A strategy disagrees when the win rates differ by more than this (a fraction of rounds) ...
WIN_RATE_TOLERANCE: Final = 0.25
# ... or the seconds per objective differ by more than this share of the engine's ...
TIME_TOLERANCE: Final = 0.5
# ... or the kill positions are farther apart than this (units, earth mover's distance on 256-unit cells).
KILL_TOLERANCE: Final = 512.0
KILL_CELL: Final = 256.0


class ConfirmError(ValueError):
    """The archive, plan or engine runs cannot be confirmed."""


def run_name(rank: int) -> str:
    """The folder the engine run of the strategy with this rank (from 1) is returned in."""
    return f"strategy-{rank}"


def plan(archive: object, map_name: str, count: int = DEFAULT_COUNT) -> dict[str, Any]:
    """The `count` best attacker strategies of an archive document, best first, ready to replay."""
    if not 1 <= count <= MAX_COUNT:
        raise ConfirmError(f"the strategy count must be 1 to {MAX_COUNT}")
    cells = archive.get("cells") if isinstance(archive, dict) else None
    entries = cells.get("attackers") if isinstance(cells, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ConfirmError("the archive has no attacker strategies")
    try:
        ranked = sorted(entries, key=lambda e: (-float(e["fitness"]), str(e["cell"])))[:count]
        strategies = []
        for rank, entry in enumerate(ranked, 1):
            genome_vector(ATTACK, entry["genome"])  # the genome must be one the puppets can replay
            strategies.append(
                {
                    "rank": rank,
                    "run": run_name(rank),
                    "cell": str(entry["cell"]),
                    "simulator_fitness": float(entry["fitness"]),
                    "genome": {n: float(entry["genome"][n]) for n in names(ATTACK)},
                }
            )
    except (KeyError, TypeError, ValueError, EvolveError) as error:
        raise ConfirmError(f"the archive is malformed: {error}") from error
    return {
        "schema": {"name": PLAN_SCHEMA, "version": SCHEMA_VERSION},
        "map": map_name,
        "strategies": strategies,
    }


def write_plan(document: dict[str, Any], out_dir: Path) -> list[Path]:
    """`plan.json`, and one `<run>.genome.json` per strategy: the file `--puppet-strategy` takes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "plan.json"]
    paths[0].write_bytes(dumps(document))
    for strategy in document["strategies"]:
        path = out_dir / f"{strategy['run']}.genome.json"
        path.write_bytes(dumps(strategy["genome"]))
        paths.append(path)
    return paths


def read_genome(path: Path) -> dict[str, float]:
    """A genome file, as `--puppet-strategy` reads it; checked against the parameters and their bounds."""
    try:
        genome = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(genome, dict):
            raise ValueError("it is not a JSON object")
        genome_vector(ATTACK, genome)
    except (OSError, ValueError, EvolveError) as error:
        raise ConfirmError(f"{path}: {error}") from error
    return {str(k): float(v) for k, v in genome.items()}


# -- the comparison ------------------------------------------------------------------


@dataclass(frozen=True)
class Result:
    """What one side's rounds of a strategy say."""

    win_rate: float
    seconds_per_objective: float | None
    kills: tuple[tuple[float, float], ...]
    rounds: int


def summarise(records: Sequence[RoundRecord]) -> Result:
    """A round is won when every objective was taken (none is left censored)."""
    won = sum(1 for r in records if r.censored_seconds is None)
    return Result(
        won / len(records),
        km_median(records),
        tuple(k for r in records for k in r.kills),
        len(records),
    )


def simulate(
    item: EvolveMap, genome: Mapping[str, float], attackers: int, defenders: int, *, rounds: int, seed: int
) -> list[RoundRecord]:
    """The strategy's attackers against the default defenders, played in the simulator with the same code."""
    stage = item.sim_map.stages[0]
    if stage.attacker_spawn is None or stage.defender_spawn is None:
        raise ConfirmError(f"{item.name}: the first stage has no spawn zones")
    a_areas, d_areas = stage.attacker_spawn.nav_areas, stage.defender_spawn.nav_areas
    agents = [AgentSpec(ATTACK, ((a_areas[i % len(a_areas)],),)) for i in range(attackers)] + [
        AgentSpec(DEFEND, ((d_areas[i % len(d_areas)],),)) for i in range(defenders)
    ]
    a_params, a_skills = decode(ATTACK, genome_vector(ATTACK, genome))
    d_params, d_skills = decode(DEFEND, default_vector(DEFEND))
    rules = CheckpointRules(item.sim_map)
    driver = PolicyDriver(
        item.sim_map,
        {ATTACK: LayeredAttackerFactory(a_params, a_skills), DEFEND: LayeredDefenderFactory(d_params, d_skills)},
        rules,
    )
    engagement = Engagement(["rifle"] * len(agents))
    recorder = Recorder(rules, engagement=engagement)
    batch = Batch(
        item.sim_map,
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


def _relative(engine: float | None, sim: float | None) -> float | None:
    if engine is None or sim is None:
        return None
    return abs(engine - sim) / max(engine, 1e-9)


def compare(engine: Result, sim: Result) -> dict[str, object]:
    """The metric differences of one strategy and the list of metrics that disagree."""
    win_gap = abs(engine.win_rate - sim.win_rate)
    time_gap = _relative(engine.seconds_per_objective, sim.seconds_per_objective)
    kill_gap = None
    if engine.kills and sim.kills:
        kill_gap = emd(
            distributions([_kills_only(engine.kills)], KILL_CELL), distributions([_kills_only(sim.kills)], KILL_CELL)
        )["kills"]
    disagreements = []
    if win_gap > WIN_RATE_TOLERANCE:
        disagreements.append("win_rate")
    if (engine.seconds_per_objective is None) != (sim.seconds_per_objective is None) or (
        time_gap is not None and time_gap > TIME_TOLERANCE
    ):
        disagreements.append("seconds_per_objective")
    if (not engine.kills) != (not sim.kills) or (kill_gap is not None and kill_gap > KILL_TOLERANCE):
        disagreements.append("kill_locations")
    return {
        "win_rate_gap": win_gap,
        "seconds_per_objective_relative_gap": time_gap,
        "kill_location_emd": kill_gap,
        "disagreements": disagreements,
        "agrees": not disagreements,
    }


def _kills_only(kills: Sequence[tuple[float, float]]) -> RoundRecord:
    return RoundRecord((), (), tuple(kills), (), None)


def _side(result: Result) -> dict[str, object]:
    return {
        "rounds": result.rounds,
        "win_rate": result.win_rate,
        "seconds_per_objective": result.seconds_per_objective,
        "kills": len(result.kills),
        "kill_positions": [[x, y] for x, y in sorted(result.kills)],
    }


def report(
    plan_document: object,
    item: EvolveMap,
    engine_dir: Path,
    *,
    rounds: int = SIM_ROUNDS,
    seed: int = SIM_SEED,
) -> dict[str, Any]:
    """Compare each planned strategy's engine run in `<engine_dir>/<run>/` with its simulated rounds on `item`."""
    strategies = plan_document.get("strategies") if isinstance(plan_document, dict) else None
    if not isinstance(strategies, list) or not strategies:
        raise ConfirmError("the plan has no strategies")
    out = []
    for entry in strategies:
        try:
            run, genome = str(entry["run"]), entry["genome"]
            folder = engine_dir / run
            engine = load_run(folder, len(item.sim_map.stages))
            attackers, defenders = side_counts(folder)
            sim_records = simulate(item, genome, attackers, defenders, rounds=rounds, seed=seed)
        except (KeyError, TypeError, CalibrationError, EvolveError, OSError) as error:
            raise ConfirmError(
                f"strategy {entry.get('run') if isinstance(entry, dict) else entry!r}: {error}"
            ) from error
        engine_result, sim_result = summarise(engine.rounds), summarise(sim_records)
        out.append(
            {
                "rank": entry["rank"],
                "run": run,
                "cell": entry["cell"],
                "genome": genome,
                "engine": _side(engine_result),
                "simulator": _side(sim_result),
                **compare(engine_result, sim_result),
            }
        )
    return {
        "schema": {"name": REPORT_SCHEMA, "version": SCHEMA_VERSION},
        "map": item.name,
        "seed": seed,
        "tolerances": {
            "win_rate": WIN_RATE_TOLERANCE,
            "seconds_per_objective_relative": TIME_TOLERANCE,
            "kill_location_emd": KILL_TOLERANCE,
            "kill_cell": KILL_CELL,
        },
        "strategies": out,
        "disagreements": [s["run"] for s in out if not s["agrees"]],
    }


def read_report(path: Path) -> dict[str, Any]:
    """A confirmation report as `mapgen sim calibrate --confirmation` reads it."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ConfirmError(f"{path}: unreadable: {error}") from error
    schema = document.get("schema") if isinstance(document, dict) else None
    if not isinstance(schema, dict) or schema.get("name") != REPORT_SCHEMA or schema.get("version") != SCHEMA_VERSION:
        raise ConfirmError(f"{path}: not a {REPORT_SCHEMA} version {SCHEMA_VERSION} report")
    return document  # type: ignore[no-any-return]


def calibration_input(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The confirmation data a calibration report carries: each disagreeing strategy, by map, for the next fit."""
    maps = []
    for document in sorted(reports, key=lambda d: str(d["map"])):
        strategies = document["strategies"]
        maps.append(
            {
                "map": document["map"],
                "strategies": len(strategies),
                "disagreements": [
                    {
                        "run": s["run"],
                        "cell": s["cell"],
                        "metrics": s["disagreements"],
                        "engine": {k: s["engine"][k] for k in ("win_rate", "seconds_per_objective")},
                        "simulator": {k: s["simulator"][k] for k in ("win_rate", "seconds_per_objective")},
                    }
                    for s in strategies
                    if not s["agrees"]
                ],
            }
        )
    return {"reports": len(reports), "maps": maps}
