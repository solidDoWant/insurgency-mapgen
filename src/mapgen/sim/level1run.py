"""`mapgen sim train` for a config with `curriculum: level1`: the level-1 trainer in a run folder.

The `level1:` mapping of the config sets fields of `Level1Config` (the environment) and `Level1TrainConfig` (the
trainer, with `rewards` and `league` as nested mappings); an unknown key is an error. The regions are the training
maps (not the held-out ones) of `corpus` or `region_files`, as at level 0, and each map's explosive tables are built
from the collision mesh of the same source. The run folder gets what `level1trainer.train` writes, plus `config.yaml`,
`train.pid`, the heartbeat files, `timing.jsonl` memory lines and `peak_memory.json`: the device's and the process's
memory counters, read after each iteration's PPO update, so the peak covers the warm start, the rollouts, the pool
and the update. A run folder with `resume.msgpack` continues from it; SIGTERM stops after the running iteration,
with the state saved.
"""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.memory import device_memory_stats, process_memory_bytes
from mapgen.sim.explosives import ExplosiveTables, build_tables
from mapgen.sim.heartbeat import FINISHED, Heartbeat
from mapgen.sim.league import LeagueConfig
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1trainer import RESUME_FILE, Level1TrainConfig, Level1TrainError, Rewards, TrainResult, train
from mapgen.sim.map import SimMap
from mapgen.sim.regions import STOCK_MAPS, held_out_maps, shared_sources
from mapgen.sim.trainer import TIMING_NAME, TrainConfig, TrainerError, prepare_run, read_config

PID_NAME: Final = "train.pid"
PEAK_MEMORY_FILE: Final = "peak_memory.json"
PEAK_MEMORY_SCHEMA: Final = "level1_peak_memory"
PEAK_MEMORY_VERSION: Final = 1
STOPPED: Final = "stopped"

# The environment fields a config may set; the rest of `Level1Config` stays at the stage's default.
ENVIRONMENT_KEYS: Final = frozenset(
    {
        "learners",
        "opponents_count",
        "rounds",
        "episode_seconds",
        "opponents",
        "combat",
        "weapon_spread",
        "area_rows",
        "bullet_damage",
        "urgency",
    }
)
_NO_MESH: Final = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
_NESTED: Final = {"rewards": Rewards, "league": LeagueConfig}


def _build(cls: type[Any], values: Mapping[str, Any], allowed: frozenset[str] | None = None) -> Any:
    names = {f.name for f in dataclasses.fields(cls)} if allowed is None else allowed
    unknown = sorted(set(values) - names)
    if unknown:
        raise TrainerError(f"level1: unknown keys for {cls.__name__}: {', '.join(unknown)}")
    try:
        return cls(**values)
    except (TypeError, ValueError) as error:
        raise TrainerError(f"level1: {error}") from error


def settings_of(level1: Mapping[str, Any]) -> tuple[Level1Config, Level1TrainConfig]:
    """The environment and the trainer settings that the `level1:` mapping of a config names."""
    environment = {k: v for k, v in level1.items() if k in ENVIRONMENT_KEYS}
    rest = {k: v for k, v in level1.items() if k not in ENVIRONMENT_KEYS}
    for name, cls in _NESTED.items():
        if name in rest:
            if not isinstance(rest[name], Mapping):
                raise TrainerError(f"level1: {name} must be a mapping")
            rest[name] = _build(cls, rest[name])
    return _build(Level1Config, environment), _build(Level1TrainConfig, rest)


def training_sources(config: TrainConfig) -> dict[str, Any]:
    """The training maps of the config's `corpus` or `region_files`, by name (never the held-out maps)."""
    if config.corpus is not None:
        sources = shared_sources(Path(config.corpus), config.region_maps or STOCK_MAPS)
    elif config.region_files is not None:
        sources = shared_sources(Path(config.region_files), exported=True)
    else:
        raise TrainerError("a level-1 run needs corpus or region_files")
    held = held_out_maps()
    training = {name: sources[name] for name in sorted(sources) if name not in held}
    if not training:
        raise TrainerError("every map of the run is held out: a level-1 run needs at least one training map")
    return training


class _MemoryLog:
    """Reads the device and process memory after each update; the last reading is the run's peak."""

    def __init__(self, run_dir: Path, every: int) -> None:
        self.run_dir, self.every = run_dir, every

    def __call__(self, iteration: int) -> None:
        device, process = device_memory_stats(), process_memory_bytes()
        document = {
            "schema": PEAK_MEMORY_SCHEMA,
            "schema_version": PEAK_MEMORY_VERSION,
            "iteration": iteration,
            "device": device,
            "process": process,
        }
        (self.run_dir / PEAK_MEMORY_FILE).write_bytes(dumps(document))
        if self.every and (iteration + 1) % self.every == 0:
            line = {"phase": "memory", "part": "iteration", "step": iteration, "time": round(time.time(), 3)}
            with (self.run_dir / TIMING_NAME).open("a", encoding="utf-8") as out:
                out.write(json.dumps({**line, **process, **device}, sort_keys=True) + "\n")


def train_level1(run_dir: Path, *, config: Path | None = None, stop: threading.Event | None = None) -> TrainResult:
    """Run the level-1 trainer of `run_dir/config.yaml` (a given file is copied there); SIGTERM stops it."""
    prepare_run(run_dir, config)
    settings = read_config(run_dir / "config.yaml")
    if settings.curriculum != "level1":
        raise TrainerError("the config does not name curriculum: level1")
    try:
        level1, trainer_config = settings_of(settings.level1)
        sources = training_sources(settings)
        tables: dict[str, ExplosiveTables] = {}

        def tables_for(sim: SimMap) -> ExplosiveTables:
            key = str(sim.nav_sha256)
            if key not in tables:
                mesh = next(s.mesh for s in sources.values() if s.sim is sim)
                tables[key] = build_tables(sim, mesh or _NO_MESH)
            return tables[key]

        stop = stop if stop is not None else threading.Event()
        (run_dir / PID_NAME).write_text(f"{os.getpid()}\n", encoding="utf-8")
        print(f"mapgen: level-1 run, process {os.getpid()} (stop it with kill {os.getpid()})", file=sys.stderr)
        beat = Heartbeat(run_dir)

        def stop_requested(*_: object) -> None:
            stop.set()
            beat.stopping()

        previous = signal.signal(signal.SIGTERM, stop_requested)
        try:
            with beat:
                result = train(
                    [s.sim for s in sources.values()],
                    level1,
                    trainer_config,
                    run_dir,
                    tables_for=tables_for,
                    resume=(run_dir / RESUME_FILE).is_file(),
                    stop=stop,
                    after_update=_MemoryLog(run_dir, settings.memory_every),
                )
                beat.stop_reason(STOPPED if result.stopped else FINISHED)
                return result
        finally:
            signal.signal(signal.SIGTERM, previous)
    except Level1TrainError as error:
        raise TrainerError(str(error)) from error


__all__ = ["PEAK_MEMORY_FILE", "PID_NAME", "settings_of", "train_level1", "training_sources"]
