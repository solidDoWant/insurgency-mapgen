"""The simulator screen: score a compiled map in the simulator and compare it with the stock maps' ranges.

A revision's map is played for `rounds` simulated rounds (scripted policies, 6 against 6, the round-server
settings) with the calibrated parameters, and five values are taken from the rounds:

- `objectives_per_round` and `seconds_per_objective` (the Kaplan-Meier median, an objective not taken is
  censored at the round end), the two ranking metrics of the calibration;
- `first_objective_share`, the share of rounds in which the first objective is taken;
- `hold_share`, the share of the defenders' alive time spent within `NEAR` units of the active objective;
- `routes_used`, how many of the first stage's routes at least `ROUTE_SHARE` of the rounds use. It is only
  taken for a first stage with at least 2 routes.

The thresholds file holds, for every value, the lowest and highest value over the stock maps, played
the same way. A revision fails when a value lies outside its range, or when it has no value (a median that never
reaches one half) for a metric that has a range. The file records the sha256 of the parameter vector it was made
with, so thresholds from other parameters are recognised as stale.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim.calibrate import ATTACK, DEFEND, RoundRecord, _objectives, ranking_metrics, unpack
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import AgentSpec, Batch
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.engagement import Engagement
from mapgen.sim.map import SimMap, SimMapError, build_sim_map
from mapgen.sim.parallel import play_split
from mapgen.sim.scripted import BatchAttackers, ScriptedAttackerFactory, ScriptedDefenderFactory, stage_routes
from mapgen.sim.settings import ROUND_SERVER

THRESHOLDS_SCHEMA: Final = {"name": "sim-thresholds", "version": 1}
VERDICT_SCHEMA: Final = {"name": "sim-verdict", "version": 1}
# Changes whenever the simulator's rules or this screen's metrics change in a way that moves the values.
SIM_VERSION: Final = "1"
SIDE: Final = 6
NEAR: Final = 800.0
ROUTE_SHARE: Final = 0.15
SCREEN_ROUNDS: Final = 200
SCREEN_SEED: Final = 1
METRICS: Final = (
    "objectives_per_round",
    "seconds_per_objective",
    "first_objective_share",
    "hold_share",
    "routes_used",
)


class ScreenError(ValueError):
    """The thresholds are missing or malformed, or the map cannot be played."""


def parameters_sha256(vector: Sequence[float]) -> str:
    return hashlib.sha256(json.dumps([float(v) for v in vector]).encode("utf-8")).hexdigest()


class _Alive:
    """A tick hook: per round, the defenders' alive ticks and those within `NEAR` of the active objective."""

    def __init__(self, sim: SimMap, rules: CheckpointRules, rounds: int) -> None:
        self.sim = sim
        self.rules = rules
        self.alive = [0] * rounds
        self.near = [0] * rounds

    def __call__(self, batch: Batch, sight: object) -> None:
        for r in range(batch.alive.shape[0]):
            if batch.round_over[r]:
                continue
            objective = self.sim.stages[int(self.rules.stage[r])].objective
            if objective is None:
                continue
            target = np.array(objective.position)
            for a in range(SIDE, 2 * SIDE):
                if batch.alive[r, a]:
                    self.alive[r] += 1
                    self.near[r] += int(np.linalg.norm(batch.positions[r, a] - target) <= NEAR)


def _play(
    sim: SimMap, vector: Sequence[float], mesh: Any, seed: int, rounds: tuple[int, int]
) -> list[dict[str, object]]:
    """`rounds` is (first round, count) of the seed; each round is reduced to what the metrics need."""
    first, count = rounds
    stage = sim.stages[0]
    if stage.attacker_spawn is None or stage.defender_spawn is None:
        raise ScreenError("the first stage has no spawn zones")
    a_areas, d_areas = stage.attacker_spawn.nav_areas, stage.defender_spawn.nav_areas
    agents = [AgentSpec(ATTACK, ((a_areas[i % len(a_areas)],),)) for i in range(SIDE)] + [
        AgentSpec(DEFEND, ((d_areas[i % len(d_areas)],),)) for i in range(SIDE)
    ]
    engagement_params, scripted = unpack(vector)
    rules = CheckpointRules(sim)
    driver = PolicyDriver(
        sim, {ATTACK: ScriptedAttackerFactory(scripted), DEFEND: ScriptedDefenderFactory(scripted)}, rules
    )
    tally = _Alive(sim, rules, count)
    batch = Batch(
        sim,
        agents,
        seed=seed,
        rounds=count,
        first_round=first,
        time_limit=ROUND_SERVER.round_time,
        hooks=(driver, Engagement(["rifle"] * (2 * SIDE), engagement_params), rules, tally),
        ends_on_arrival=False,
        mesh=mesh,
    )
    batch.run()
    attackers = driver.team_policies[ATTACK]
    routes = len(stage_routes(sim, 0))
    out: list[dict[str, object]] = []
    for r in range(count):
        chosen: list[int] = []
        if routes >= 2 and isinstance(attackers, BatchAttackers):
            chosen = sorted({c for a in range(SIDE) if (c := attackers.route_choice(r, a, 0)) is not None})
        end = float(batch.ended_at[r]) if not np.isnan(batch.ended_at[r]) else batch.time_limit
        out.append(
            {
                "done": [float(t) for t in rules.stage_done[r] if not np.isnan(t)],
                "end": end,
                "first_done": bool(not np.isnan(rules.stage_done[r, 0])),
                "alive": tally.alive[r],
                "near": tally.near[r],
                "routes_chosen": chosen,
            }
        )
    return out


def play_metrics(
    sim: SimMap,
    vector: Sequence[float],
    *,
    rounds: int = SCREEN_ROUNDS,
    seed: int = SCREEN_SEED,
    processes: int | None = None,
) -> dict[str, float | None]:
    """The screen's values for the map. `sim` needs its ray visibility; the collision mesh comes from its BSP."""
    mesh = sim.collision_mesh()

    def job(first: int, count: int) -> list[dict[str, object]]:
        return [{"rounds": _play(sim, vector, mesh, seed, (first, count))}]

    played: list[Any] = play_split(job, rounds=rounds, processes=processes)[0]["rounds"]  # type: ignore[assignment]
    stages = len(sim.stages)
    records = []
    for item in played:
        durations, censored = _objectives(item["done"], item["end"], stages)
        records.append(RoundRecord((), (), (), durations, censored))
    values = ranking_metrics(records)
    routes = len(stage_routes(sim, 0))
    used: float | None = None
    if routes >= 2:
        per_route = [sum(1 for item in played if k in item["routes_chosen"]) for k in range(routes)]
        used = float(sum(1 for n in per_route if n >= ROUTE_SHARE * rounds))
    alive = sum(item["alive"] for item in played)
    return {
        "objectives_per_round": values["objectives_per_round"],
        "seconds_per_objective": values["seconds_per_objective"],
        "first_objective_share": sum(1 for item in played if item["first_done"]) / rounds,
        "hold_share": sum(item["near"] for item in played) / alive if alive else 0.0,
        "routes_used": used,
    }


def load_sim_map(bsp: Path) -> SimMap:
    """The simulator map of the compiled map at `bsp`, with ray visibility."""
    try:
        sim = build_sim_map(bsp)
        return sim.with_ray_visibility(sim.collision_mesh())
    except (SimMapError, OSError, ValueError, KeyError) as error:
        raise ScreenError(f"{bsp.name}: {error}") from error


def thresholds_document(
    stock: Mapping[str, Mapping[str, float | None]], vector: Sequence[float], *, rounds: int, seed: int
) -> dict[str, Any]:
    """The lowest and highest value of every metric over the stock maps (the maps with a value for it)."""
    ranges: dict[str, dict[str, float]] = {}
    for metric in METRICS:
        values = [float(v) for m in stock.values() if (v := m.get(metric)) is not None]
        if values:
            ranges[metric] = {"low": min(values), "high": max(values)}
    return {
        "schema": THRESHOLDS_SCHEMA,
        "simulator_version": SIM_VERSION,
        "parameters": [float(v) for v in vector],
        "parameters_sha256": parameters_sha256(vector),
        "rounds": rounds,
        "seed": seed,
        "maps": sorted(stock),
        "stock": {name: dict(stock[name]) for name in sorted(stock)},
        "ranges": ranges,
    }


def thresholds_from_corpus(
    bsps: Sequence[Path], vector: Sequence[float], *, rounds: int = SCREEN_ROUNDS, seed: int = SCREEN_SEED
) -> dict[str, Any]:
    stock = {bsp.stem: play_metrics(load_sim_map(bsp), vector, rounds=rounds, seed=seed) for bsp in bsps}
    return thresholds_document(stock, vector, rounds=rounds, seed=seed)


def read_thresholds(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ScreenError(f"{path}: {error}") from error
    if (
        not isinstance(data, dict)
        or data.get("schema") != THRESHOLDS_SCHEMA
        or not isinstance(data.get("ranges"), dict)
    ):
        raise ScreenError(f"{path} is not a {THRESHOLDS_SCHEMA['name']} version {THRESHOLDS_SCHEMA['version']} file")
    if data.get("simulator_version") != SIM_VERSION:
        raise ScreenError(f"{path} was made for simulator version {data.get('simulator_version')}, not {SIM_VERSION}")
    if data.get("parameters_sha256") != parameters_sha256(data.get("parameters", [])):
        raise ScreenError(f"{path}: the parameters do not match their hash")
    return data


def judge(values: Mapping[str, float | None], thresholds: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The metrics outside their range. A metric the map has no value for counts, when the map could have one."""
    problems = []
    for metric in METRICS:
        bounds = thresholds["ranges"].get(metric)
        value = values.get(metric)
        if bounds is None or (value is None and metric == "routes_used"):
            continue
        if value is None or not bounds["low"] <= value <= bounds["high"]:
            problems.append({"metric": metric, "value": value, "low": bounds["low"], "high": bounds["high"]})
    return problems


@dataclass(frozen=True)
class SimScreen:
    """Plays compiled maps and judges them against one thresholds file."""

    thresholds: Mapping[str, Any]
    processes: int | None = None

    @property
    def thresholds_sha256(self) -> str:
        return hashlib.sha256(dumps(dict(self.thresholds))).hexdigest()

    def verdict(self, bsp: Path) -> dict[str, Any]:
        values = play_metrics(
            load_sim_map(bsp),
            self.thresholds["parameters"],
            rounds=int(self.thresholds["rounds"]),
            seed=int(self.thresholds["seed"]),
            processes=self.processes,
        )
        problems = judge(values, self.thresholds)
        return {
            "schema": VERDICT_SCHEMA,
            "simulator_version": SIM_VERSION,
            "thresholds_sha256": self.thresholds_sha256,
            "passed": not problems,
            "values": values,
            "violations": problems,
        }
