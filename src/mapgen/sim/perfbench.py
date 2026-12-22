"""Fixed-size speed benchmarks of each sim path, and the table and report they print.

Each benchmark builds its inputs and plays its fixed workload once to compile (the setup, not timed), then plays
it `REPETITIONS` times and reports the median rate with its unit. The workloads are sized so that the repetitions
together take seconds. The numbers differ from machine to machine; `mapgen.sim.perfgate` decides what a run may
merge. The benchmarks use the fixture map of this repository (`tests/fixtures`), so they run in a checkout.
"""

from __future__ import annotations

import functools
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import jax
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim.perfgate import Verdict, median

SCHEMA_NAME: Final = "sim_perf_bench"
SCHEMA_VERSION: Final = 1
REPETITIONS: Final = 3
FIXTURE_BSP: Final = Path(__file__).parents[3] / "tests" / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
L0_BATCH: Final = 8
L0_SECONDS: Final = 1.0
ROUND_SECONDS: Final = 3.0
GAME_SECONDS: Final = 6.0


class PerfBenchError(ValueError):
    """The benchmarks cannot run as asked."""


@dataclass(frozen=True)
class Bench:
    name: str
    unit: str
    # Builds the inputs, plays the workload once to compile, and returns the timed workload: a call that plays it
    # once and returns the units of work done.
    prepare: Callable[[Path], Callable[[], float]]


@functools.cache
def _source(bsp: Path) -> Any:
    from mapgen.sim.level0tables import map_world  # noqa: PLC0415
    from mapgen.sim.screen import load_sim_map  # noqa: PLC0415

    if not bsp.exists():
        raise PerfBenchError(f"the fixture map {bsp} is missing; run the benchmarks from a checkout")
    sim = load_sim_map(bsp)
    return map_world(sim, sim.collision_mesh(player_clip=True))


def _region_map(bsp: Path) -> Any:
    from mapgen.sim.regionmap import region_sim_map  # noqa: PLC0415
    from mapgen.sim.regions import Region  # noqa: PLC0415

    source = _source(bsp)
    ids = tuple(a.id for a in source.areas)
    n = len(ids)
    region = Region("fixture", ids[0], ids, np.zeros((n, 3), np.float32), ((),) * n, np.eye(n, dtype=np.bool_))
    return replace(region_sim_map(source, region), hull_field=source.hull_field)


def _tables(bsp: Path) -> Any:
    from mapgen.geometry.collision import CollisionMesh  # noqa: PLC0415
    from mapgen.sim import explosives  # noqa: PLC0415

    return explosives.build_tables(_source(bsp), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _level0_config() -> Any:
    from mapgen.sim.level0env import Level0Config  # noqa: PLC0415

    return Level0Config(batch=L0_BATCH, episode_seconds=L0_SECONDS, map_seeds=2)


def _prepare_level0_env(_bsp: Path) -> Callable[[], float]:
    from mapgen.sim.level0env import rollout, scripted_policy  # noqa: PLC0415

    config = _level0_config()

    def play() -> float:
        rollout(jax.random.key(1), config, scripted_policy).rewards.block_until_ready()
        return float(config.batch * config.steps)

    play()
    return play


def _level1_env(bsp: Path) -> Any:
    from mapgen.sim.curriculum import LEVEL1  # noqa: PLC0415
    from mapgen.sim.level1env import Level1Config, Level1Env  # noqa: PLC0415

    config = Level1Config(stage=LEVEL1[0].stage, learners=2, opponents_count=2, rounds=2, episode_seconds=ROUND_SECONDS)
    return Level1Env(_region_map(bsp), config, 3, explosive_tables=_tables(bsp))


def _prepare_level1_round(bsp: Path) -> Callable[[], float]:
    # An env plays its rounds once: each repetition gets a fresh one, built here and not timed, plus one to warm up.
    envs = [_level1_env(bsp) for _ in range(REPETITIONS + 1)]

    def play() -> float:
        env = envs.pop()
        env.play(None, seconds=ROUND_SECONDS)
        return float(env.time)

    play()
    return play


def _level2_env(bsp: Path) -> Any:
    from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env  # noqa: PLC0415

    return Level2Env(_source(bsp), Level2Config(stage=LEVEL2_STAGES[1], attackers=3, defenders=3, rounds=2), 1)


def _prepare_level2_game(bsp: Path) -> Callable[[], float]:
    from mapgen.sim.level2env import scripted_commander  # noqa: PLC0415

    envs = [_level2_env(bsp) for _ in range(REPETITIONS + 1)]

    def play() -> float:
        env = envs.pop()
        env.play(scripted_commander(env.sim_map), seconds=GAME_SECONDS)
        return float(env.time)

    play()
    return play


def _prepare_level0_exam(_bsp: Path) -> Callable[[], float]:
    """One cell of the level-0 exam: the scripted policy at the mixed setting, played as the exam plays it."""
    from mapgen.sim import level0exam  # noqa: PLC0415
    from mapgen.sim.level0env import rollout, scores, scripted_policy  # noqa: PLC0415

    config = level0exam.exam_config(_level0_config(), "mixed", L0_BATCH)

    def play() -> float:
        scores(rollout(jax.random.key(level0exam.EXAM_SEED), config, scripted_policy), config.dt)
        return 1.0

    play()
    return play


def _level1_cell(regions: list[Any], config: Any, tables: Any) -> float:
    """Play one cell of the level-1 exam (the scripted policy against itself, one seat swap) and return its games."""
    from mapgen.sim import level1exam  # noqa: PLC0415

    cell = level1exam.play_cell(
        regions,
        config,
        level1exam.scripted_benchmark,
        level1exam.scripted_benchmark,
        skill="mid",
        settings=level1exam.centre_settings(config.settings),
        games=2 * config.rounds,
        seed=level1exam.EXAM_SEED,
        tables_for=lambda _m: tables,
    )
    return float(cell["games"])


def _prepare_level1_exam(bsp: Path) -> Callable[[], float]:
    from mapgen.sim.curriculum import LEVEL1_1V1  # noqa: PLC0415
    from mapgen.sim.level1env import Level1Config  # noqa: PLC0415

    config = Level1Config(stage=LEVEL1_1V1.stage, rounds=1, episode_seconds=ROUND_SECONDS)
    regions, tables = [_source(bsp)], _tables(bsp)

    def play() -> float:
        return _level1_cell(regions, config, tables)

    play()
    return play


def _prepare_warm_check(bsp: Path) -> Callable[[], float]:
    """The warm-start gate's games: a level-1 cell on a region map, as the trainer plays it. The scripted policy
    stands in for the warm start, which plays the same games with a network of the same shape."""
    from mapgen.sim.curriculum import LEVEL1  # noqa: PLC0415
    from mapgen.sim.level1env import Level1Config  # noqa: PLC0415

    config = Level1Config(stage=LEVEL1[0].stage, learners=2, opponents_count=2, rounds=1, episode_seconds=ROUND_SECONDS)
    regions, tables = [_region_map(bsp)], _tables(bsp)

    def play() -> float:
        return _level1_cell(regions, config, tables)

    play()
    return play


def _prepare_level2_exam(bsp: Path) -> Callable[[], float]:
    """One cell of the level-2 exam: the scripted commander on the first cross cell."""
    from mapgen.sim import level2exam  # noqa: PLC0415
    from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, scripted_commander  # noqa: PLC0415

    config = replace(Level2Config(stage=LEVEL2_STAGES[1], attackers=3, defenders=3), rounds=1, time_limit=GAME_SECONDS)
    cell = next(iter(level2exam.cells(config).values()))
    sim = _source(bsp)
    commander = scripted_commander(sim)

    def play() -> float:
        level2exam.play_cell(sim, config, commander, cell, level2exam.EXAM_SEED)
        return 1.0

    play()
    return play


BENCHES: Final = (
    Bench("level0_env", "env steps/s", _prepare_level0_env),
    Bench("level1_round", "game seconds/s", _prepare_level1_round),
    Bench("level2_game", "game seconds/s", _prepare_level2_game),
    Bench("warm_check", "games/s", _prepare_warm_check),
    Bench("level0_exam", "cells/s", _prepare_level0_exam),
    Bench("level1_exam", "games/s", _prepare_level1_exam),
    Bench("level2_exam", "cells/s", _prepare_level2_exam),
)


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def measure(bench: Bench, bsp: Path = FIXTURE_BSP, repetitions: int = REPETITIONS) -> dict[str, Any]:
    """Prepare `bench`, play it `repetitions` times and report each rate and their median."""
    _progress(f"perf: {bench.name}: building and compiling")
    play = bench.prepare(bsp)
    rates = []
    for index in range(repetitions):
        started = time.perf_counter()
        work = play()
        rates.append(work / (time.perf_counter() - started))
        _progress(f"perf: {bench.name}: repetition {index + 1} of {repetitions}: {rates[-1]:.4g} {bench.unit}")
    return {"name": bench.name, "unit": bench.unit, "rates": rates, "rate": median(rates)}


def run_all(names: Sequence[str] = (), bsp: Path = FIXTURE_BSP) -> list[dict[str, Any]]:
    known = {b.name: b for b in BENCHES}
    unknown = sorted(set(names) - known.keys())
    if unknown:
        raise PerfBenchError(f"unknown benchmark {unknown}; the benchmarks are {sorted(known)}")
    results = []
    for bench in BENCHES:
        if names and bench.name not in names:
            continue
        results.append(measure(bench, bsp))
        _progress(f"perf: {bench.name}: median {results[-1]['rate']:.4g} {bench.unit}")
    return results


def report(results: Sequence[dict[str, Any]], verdicts: Sequence[Verdict] = ()) -> dict[str, Any]:
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "repetitions": REPETITIONS,
        "benchmarks": list(results),
        "failures": [f for v in verdicts for f in v.failures],
    }


def report_bytes(document: dict[str, Any]) -> bytes:
    return dumps(document)


def table(results: Sequence[dict[str, Any]], verdicts: Sequence[Verdict] = ()) -> str:
    """A text table of the median rates, with the budget and master's rate when the gate had them."""
    by_name = {v.name: v for v in verdicts}
    lines = [f"{'benchmark':<14} {'median rate':>14}  {'unit':<16} {'budget':>10} {'master':>12}  status"]
    for r in results:
        v = by_name.get(r["name"])
        budget = "-" if v is None or v.budget is None else f"{v.budget:.4g}"
        master = "-" if v is None or v.master is None else f"{v.master:.4g}"
        status = "" if v is None else ("ok" if v.passed else "FAIL")
        lines.append(f"{r['name']:<14} {r['rate']:>14.4g}  {r['unit']:<16} {budget:>10} {master:>12}  {status}")
    return "\n".join(lines)
