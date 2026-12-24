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
from mapgen.sim.calibrate import ATTACK, DEFEND, CalibrationError, ranking_metrics, unpack
from mapgen.sim.jaxplay import DefenderTally, JaxPlayError, play, ray_map
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.jaxstock import FitInputs
from mapgen.sim.map import SimMap, SimMapError, build_sim_map
from mapgen.sim.parallel import play_split
from mapgen.sim.routes import DEFAULT_PARAMS, stage_routes
from mapgen.sim.sanity import FLAGS, RoundFlags, flags_block
from mapgen.sim.spawnpoints import blocks_of_bsp, hurts_of_bsp, points_of_bsp, with_points
from mapgen_trace.record import RoundRecord
from mapgen_trace.record import objectives as _objectives

THRESHOLDS_SCHEMA: Final = {"name": "sim-thresholds", "version": 1}
VERDICT_SCHEMA: Final = {"name": "sim-verdict", "version": 1}
# Changes whenever the simulator's rules or this screen's metrics change in a way that moves the values.
SIM_VERSION: Final = "2"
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


def fit_vector(vector: Sequence[float]) -> FitInputs:
    """The inputs of a fitted parameter vector; a vector of another length (an older calibration) is refused."""
    try:
        return unpack(vector)
    except CalibrationError as error:
        raise ScreenError(str(error)) from error


def parameters_sha256(vector: Sequence[float]) -> str:
    return hashlib.sha256(json.dumps([float(v) for v in vector]).encode("utf-8")).hexdigest()


def _play(
    sim: SimMap, vector: Sequence[float], mesh: Any, seed: int, rounds: tuple[int, int]
) -> list[dict[str, object]]:
    """`rounds` is (first round, count) of the seed; each round is reduced to what the metrics need."""
    first, count = rounds
    inputs = fit_vector(vector)
    ray = ray_map(sim, mesh)
    tally = DefenderTally(ray, SIDE, NEAR)
    try:
        # The fitted attackers against the scripted defenders at their own settings; the fitted defender
        # reaction and kill-rate multiplier still apply in the engagement model.
        played = play(
            ray,
            lambda agents: scripted_policies(
                ray, attackers=ATTACK, defenders=DEFEND, attack=inputs.attack, defend=DEFAULT_PARAMS
            ),
            attackers=SIDE,
            defenders=SIDE,
            seed=seed,
            rounds=count,
            first_round=first,
            engagement=inputs.engagement,
            probes=(tally,),
            reactions={ATTACK: inputs.attacker_reaction, DEFEND: inputs.defender_reaction},
            rate_scales={DEFEND: inputs.defender_rate_scale},
        )
    except JaxPlayError as error:
        raise ScreenError(str(error)) from error
    tallied = played.own(tally)
    routes = len(stage_routes(sim, 0))
    # The attack policy keeps the route of each (stage, group); the first stage's row says which were chosen.
    group_routes = played.team_state(ATTACK).group_route[:, 0, :]
    flags = played.flags()
    out: list[dict[str, object]] = []
    for r in range(count):
        chosen = sorted({int(c) for c in group_routes[r] if c >= 0}) if routes >= 2 else []
        done = played.stages_done(r)
        out.append(
            {
                "done": done,
                "end": played.ended(r),
                "first_done": played.rounds[r]["stages_done"][0] is not None,
                "alive": int(tallied["alive"][r]),
                "near": int(tallied["near"][r]),
                "routes_chosen": chosen,
                "flags": [bool(f) for f in flags.flags[r]],
                "idle_ticks": int(flags.idle_agent_ticks[r]),
                "agent_ticks": int(flags.agent_ticks[r]),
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
    """The screen's values for the map (see `play_screen`, which also returns the sanity block)."""
    return play_screen(sim, vector, rounds=rounds, seed=seed, processes=processes)[0]


def play_screen(
    sim: SimMap,
    vector: Sequence[float],
    *,
    rounds: int = SCREEN_ROUNDS,
    seed: int = SCREEN_SEED,
    processes: int | None = None,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """The screen's values for the map and the sanity block of its rounds.

    `sim` needs its ray visibility; the collision mesh comes from its BSP."""
    fit_vector(vector)
    mesh = sim.collision_mesh() if sim.ray_visibility is None else None

    def job(first: int, count: int) -> list[dict[str, object]]:
        return [{"rounds": _play(sim, vector, mesh, seed, (first, count))}]

    played: list[Any] = play_split(job, rounds=rounds, processes=1)[0]["rounds"]  # ty: ignore[invalid-assignment]
    found = RoundFlags(
        np.array([item["flags"] for item in played], dtype=bool).reshape(len(played), len(FLAGS)),
        np.array([item["idle_ticks"] for item in played], dtype=np.int64),
        np.array([item["agent_ticks"] for item in played], dtype=np.int64),
    )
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
    metrics = {
        "objectives_per_round": values["objectives_per_round"],
        "seconds_per_objective": values["seconds_per_objective"],
        "first_objective_share": sum(1 for item in played if item["first_done"]) / rounds,
        "hold_share": sum(item["near"] for item in played) / alive if alive else 0.0,
        "routes_used": used,
    }
    return metrics, flags_block(found)


def _where(sanity: Mapping[str, Any]) -> str:
    """The flags over the suspect share and their round ids, as text."""
    return "; ".join(
        f"{name} in rounds {block['round_ids']}"
        for name, block in sanity.items()
        if name in FLAGS and block["share"] > sanity["suspect_share"]
    )


def load_sim_map(bsp: Path) -> SimMap:
    """The simulator map of the compiled map at `bsp`, with ray visibility."""
    try:
        sim = with_points(build_sim_map(bsp), points_of_bsp(bsp), blocks_of_bsp(bsp), hurts_of_bsp(bsp))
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
    stock: dict[str, Mapping[str, float | None]] = {}
    for bsp in bsps:
        values, sanity = play_screen(load_sim_map(bsp), vector, rounds=rounds, seed=seed)
        if sanity["suspect"]:
            raise ScreenError(
                f"{bsp.name}: the simulated rounds are suspect, so no thresholds come from it: {_where(sanity)}"
            )
        stock[bsp.stem] = values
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
    try:
        fit_vector(data["parameters"])
    except ScreenError as error:
        raise ScreenError(f"{path}: {error}") from error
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
        values, sanity = play_screen(
            load_sim_map(bsp),
            self.thresholds["parameters"],
            rounds=int(self.thresholds["rounds"]),
            seed=int(self.thresholds["seed"]),
            processes=self.processes,
        )
        suspect = bool(sanity["suspect"])
        # A suspect run gives no verdict: the map neither passes nor fails on it.
        problems = [] if suspect else judge(values, self.thresholds)
        return {
            "schema": VERDICT_SCHEMA,
            "simulator_version": SIM_VERSION,
            "thresholds_sha256": self.thresholds_sha256,
            "passed": None if suspect else not problems,
            "suspect": suspect,
            "values": values,
            "violations": problems,
            "sanity": sanity,
        }
