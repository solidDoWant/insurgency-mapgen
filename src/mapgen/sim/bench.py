"""Speed benchmark of the NumPy simulator and its JAX port on the same scenario.

Both backends play the `mapgen.sim.workload` scenario with the same settings, in
batches of one size. The report is JSON through the shared writer. It holds timings,
so unlike the analyzers it differs from run to run; the `summary` block (objectives
per round, seconds per objective) is the part to compare across backends. For JAX,
the compile of each batch size is done once before the timed batches. With `policies`, the JAX
backends play the batch `mapgen sim play` plays (the scripted attackers and defenders, engagement
and the checkpoint rules) instead of the objective walk.

With the explosive tables of the map (`mapgen.sim.explosives`), the report also gives the speed cost of
explosives (`explosive_cost`): the JAX core plays the objective scenario with only the checkpoint rules, and
again with every explosive kind switched on and a fixed set of explosive commands.
"""

from __future__ import annotations

import importlib.metadata
import math
import os
import platform
import sys
import time
from collections.abc import Sequence
from typing import Any, Final

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import KINDS, ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.sanity import RoundFlags, flags_block
from mapgen.sim.workload import RoundResults, Scenario, Summary, WorkloadError, play_numpy, summarize

SCHEMA_NAME: Final = "sim_bench"
SCHEMA_VERSION: Final = 6
BACKENDS: Final = ("numpy", "jax", "gpu", "jax-gpu")
GPU_BACKENDS: Final = ("gpu", "jax-gpu")
POLICIES: Final = ("none", "scripted")
DEFAULT_SWEEP: Final = (1, 4, 16, 64, 256, 1024)
GPU_SWEEP: Final = (256, 1024, 4096, 16384)
# A sweep run plays at most this many batches, so small batch sizes do not take most of the run.
SWEEP_MAX_BATCHES: Final = 16
PROGRESS_SECONDS: Final = 5.0
# In the explosives run, each agent holds this many of each kind and uses one of each, in turn, every
# `EXPLOSIVE_EVERY` game seconds from the first.
EXPLOSIVE_COUNT: Final = 2
EXPLOSIVE_EVERY: Final = 10.0


def default_sweep(backend: str) -> tuple[int, ...]:
    """The batch sizes `--sweep-batch` times when it has no list."""
    return GPU_SWEEP if backend in GPU_BACKENDS else DEFAULT_SWEEP


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _device(backend: str) -> str:
    if backend == "numpy":
        return "cpu"
    import jax  # noqa: PLC0415

    device = jax.devices()[0]
    if backend in GPU_BACKENDS and device.platform not in ("gpu", "cuda"):
        raise WorkloadError(f"backend gpu needs a CUDA device, but JAX found {device.platform}")
    return f"{device.platform}:{device.device_kind}"


def _versions() -> dict[str, str]:
    result = {"python": platform.python_version()}
    for name in ("numpy", "jax", "jaxlib"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "none"
    return result


def _threads() -> int:
    return len(os.sched_getaffinity(0))


def _merge(parts: Sequence[RoundResults]) -> RoundResults:

    return RoundResults(
        np.concatenate([p.outcome for p in parts]),
        np.concatenate([p.ended_at for p in parts]),
        np.concatenate([p.stage_done for p in parts]),
        RoundFlags.join([p.flags for p in parts if p.flags is not None]) if all(p.flags for p in parts) else None,
    )


def summary_block(summary: Summary) -> dict[str, Any]:
    nan_safe = None if math.isnan(summary.seconds_per_objective) else summary.seconds_per_objective
    return {"objectives_per_round": summary.objectives_per_round, "seconds_per_objective": nan_safe}


def live_ticks(results: RoundResults) -> tuple[int, int]:
    """The ticks in which a round had not yet ended, summed over rounds, and the longest round's ticks.

    The second number is the tick count of the batch loop when the rounds run to the end.
    """
    ticks = np.rint(np.nan_to_num(results.ended_at, nan=0.0) / TICK).astype(np.int64)
    return int(ticks.sum()), int(ticks.max(initial=0))


def measure(
    scenario: Scenario, backend: str, *, seed: int, rounds: int, batch_size: int, policies: str = "none"
) -> tuple[dict[str, Any], Summary]:
    """Time `rounds` rounds (rounded up to whole batches) in batches of `batch_size`."""
    if backend not in BACKENDS:
        raise WorkloadError(f"backend {backend!r} is not one of {list(BACKENDS)}")
    if policies not in POLICIES:
        raise WorkloadError(f"policies {policies!r} is not one of {list(POLICIES)}")
    if policies != "none" and backend == "numpy":
        raise WorkloadError("the policies run on the JAX backends only")
    if rounds < 1 or batch_size < 1:
        raise WorkloadError("rounds and batch size must be at least 1")
    batches = math.ceil(rounds / batch_size)
    if policies != "none":
        _device(backend)
        from mapgen.sim.play import play_rounds  # noqa: PLC0415

        _progress(f"compiling for batch {batch_size} with the {policies} policies...")
        play_rounds(scenario, seed=seed, rounds=batch_size, first_round=0)  # compile outside the timed part

        def play(first: int) -> RoundResults:
            return play_rounds(scenario, seed=seed, rounds=batch_size, first_round=first)
    elif backend != "numpy":
        _device(backend)  # the gpu backend fails here, before any timing, when JAX has no CUDA device
        from mapgen.sim.jaxcore import JaxSimulator  # noqa: PLC0415

        _progress(f"compiling for batch {batch_size}...")
        simulator = JaxSimulator(scenario)
        simulator.play(seed=seed, rounds=batch_size)  # compile outside the timed part

        def play(first: int) -> RoundResults:
            return simulator.play(seed=seed, rounds=batch_size, first_round=first)
    else:

        def play(first: int) -> RoundResults:
            return play_numpy(scenario, seed=seed, rounds=batch_size, first_round=first)

    start = time.perf_counter()
    parts = []
    last_report = start
    for i in range(batches):
        parts.append(play(i * batch_size))
        now = time.perf_counter()
        if i + 1 == batches or now - last_report >= PROGRESS_SECONDS:
            last_report = now
            done = (i + 1) * batch_size
            rate = done / (now - start) * 60.0
            eta = (batches - i - 1) * batch_size / rate * 60.0
            _progress(
                f"batch {batch_size}: {done}/{batches * batch_size} rounds, {rate:.0f} rounds/min, ETA {eta:.0f} s"
            )
    seconds = time.perf_counter() - start
    played = batches * batch_size
    merged = _merge(parts)
    summary = summarize(merged)
    live = sum(live_ticks(part)[0] for part in parts)
    loop = sum(live_ticks(part)[1] for part in parts)
    agents = len(scenario.teams)
    record = {
        "batch_size": batch_size,
        "rounds": played,
        "seconds": seconds,
        "rounds_per_minute": played / seconds * 60.0,
        "summary": summary_block(summary),
        "flags": None if merged.flags is None else flags_block(merged.flags),
        "live_round_ticks": live,
        "loop_ticks": loop,
        "agent_updates_per_second": live * agents / seconds,
    }
    return record, summary


def explosive_commands(scenario: Scenario, rounds: int) -> list[ExplosiveCommand]:
    """The fixed commands of the explosives run: in every round, agent a uses kind k, in turn, at the first
    objective's first area, at second `EXPLOSIVE_EVERY * (k * EXPLOSIVE_COUNT + n + 1)` for its n-th use."""
    stage = scenario.sim_map.stages[0]
    target = stage.objective_areas[0] if stage.objective_areas else scenario.spawns[0]
    commands = []
    for r in range(rounds):
        for a in range(len(scenario.teams)):
            for k, kind in enumerate(KINDS):
                for n in range(EXPLOSIVE_COUNT):
                    tick = round(EXPLOSIVE_EVERY * (k * EXPLOSIVE_COUNT + n + 1) / TICK)
                    commands.append(ExplosiveCommand(r, tick, a, kind, target))
    return commands


def explosive_cost(
    scenario: Scenario, tables: ExplosiveTables, *, seed: int, rounds: int, batch_size: int
) -> dict[str, Any]:
    """Rounds per minute of the JAX core without and with explosives, and the share of speed they cost."""
    from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules  # noqa: PLC0415
    from mapgen.sim.jaxexplosives import JaxExplosives  # noqa: PLC0415
    from mapgen.sim.launcher_flight import INTERIM_LAUNCHER_SPREAD  # noqa: PLC0415

    sim = scenario.sim_map
    agents = [AgentSpec(t, ((s,),)) for t, s in zip(scenario.teams, scenario.spawns, strict=True)]
    batches = math.ceil(rounds / batch_size)
    on = ExplosiveFeatures(frag=True, smoke=True, launcher=True)
    counts = [dict.fromkeys(KINDS, EXPLOSIVE_COUNT)] * len(agents)
    commands = explosive_commands(scenario, batch_size)

    def play(first: int, explosives: bool) -> None:
        hooks: list[Any] = [JaxCheckpointRules(sim, scenario.settings)]
        if explosives:
            hooks.insert(
                0, JaxExplosives(tables, counts, commands, features=on, launcher_spread=INTERIM_LAUNCHER_SPREAD)
            )
        batch = JaxBatch(
            sim, agents, seed=seed, rounds=batch_size, time_limit=scenario.time_limit, hooks=hooks,
            ends_on_arrival=False, first_round=first,
        )  # fmt: skip
        batch.run()

    rates = {}
    for explosives in (False, True):
        play(0, explosives)  # compile outside the timed part
        start = time.perf_counter()
        for i in range(batches):
            play(i * batch_size, explosives)
        rates[explosives] = batches * batch_size / (time.perf_counter() - start) * 60.0
    return {
        "rounds": batches * batch_size,
        "batch_size": batch_size,
        "rounds_per_minute_without": rates[False],
        "rounds_per_minute_with": rates[True],
        "speed_cost": 1.0 - rates[True] / rates[False],
    }


def benchmark(
    scenario: Scenario,
    backend: str,
    *,
    seed: int,
    rounds: int,
    batch_size: int,
    sweep: Sequence[int] = (),
    policies: str = "none",
    explosive_tables: ExplosiveTables | None = None,
) -> dict[str, Any]:
    """The benchmark document: one run at `batch_size`, and one per size of `sweep`; with `explosive_tables`,
    also the speed cost of explosives (`explosive_cost`), else `explosives` is null."""
    main, summary = measure(scenario, backend, seed=seed, rounds=rounds, batch_size=batch_size, policies=policies)
    sizes = sorted(set(sweep))
    runs = [
        measure(
            scenario,
            backend,
            seed=seed,
            rounds=max(size, min(rounds, size * SWEEP_MAX_BATCHES)),
            batch_size=size,
            policies=policies,
        )[0]
        for size in sizes
    ]
    return {
        "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
        "backend": backend,
        "policies": policies,
        "device": _device(backend),
        "threads": _threads(),
        "versions": _versions(),
        "map": scenario.sim_map.map_name,
        "seed": seed,
        "agents": {"attackers": int(scenario.attackers.sum()), "defenders": int((~scenario.attackers).sum())},
        "time_limit": scenario.time_limit,
        "batch_size": main["batch_size"],
        "rounds": main["rounds"],
        "seconds": main["seconds"],
        "rounds_per_minute": main["rounds_per_minute"],
        "summary": summary_block(summary),
        "flags": main["flags"],
        "live_round_ticks": main["live_round_ticks"],
        "loop_ticks": main["loop_ticks"],
        "agent_updates_per_second": main["agent_updates_per_second"],
        "sweep": runs,
        "explosives": None
        if explosive_tables is None
        else explosive_cost(scenario, explosive_tables, seed=seed, rounds=rounds, batch_size=batch_size),
    }


def benchmark_bytes(*args: Any, **kwargs: Any) -> bytes:
    return dumps(benchmark(*args, **kwargs))
