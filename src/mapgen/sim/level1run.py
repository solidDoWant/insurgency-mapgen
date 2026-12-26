"""`mapgen sim train` for a config with `curriculum: level1`: the level-1 trainer in a run folder.

The `level1:` mapping of the config sets fields of `Level1Config` (the environment) and `Level1TrainConfig` (the
trainer, with `rewards` and `league` as nested mappings); an unknown key is an error. The perception settings
(`position_noise`, `health_noise`, `team_skills`) are nested mappings too (`mapgen.sim.perceptionsettings`). The
regions are sampled from the training maps (not the held-out ones) of `corpus` or `region_files` as the level-1
environment does, with `region_count` and `region_cache` as at level 0. A stage with explosives on gets each
region's explosive tables, built from the collision mesh of its map; otherwise none are built. A pinned level-0
checkpoint (the `level0` key, `mapgen.sim.level1pin`) plays both teams through the motor on each region's
hull field; `scripted` keeps the batch's own walk. The run folder gets what `level1trainer.train` writes, plus
`config.yaml`,
`train.pid`, the heartbeat files, `timing.jsonl` memory lines and `peak_memory.json`: the device's and the process's
memory counters, read after each iteration's PPO update, so the peak covers the rollouts, the pool
and the update.

`level1.stages` trains a chain of stages in one run (`stage_mappings`): a list with the `stage` of each entry, in the
order of `curriculum.LEVEL1`, and any other key of `level1:` that this stage has otherwise. Each stage gets its own run
folder, named after it, inside the run's, and starts from the last checkpoint of the one before it
(`mapgen.sim.level1handover`). `level1.start_from` names the checkpoint (or the finished run folder) that one stage
starts from; a stage that is not the first of the curriculum needs it, or the word `untrained`.

A run folder with `resume.msgpack` continues from it; SIGTERM stops after the running iteration,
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
from dataclasses import replace
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from ruamel.yaml import YAML

from mapgen.analyze.output import dumps
from mapgen.atomic import write_bytes_atomic
from mapgen.geometry.collision import CollisionMesh
from mapgen.memory import device_memory_stats, process_memory_bytes
from mapgen.sim import foliage, level1handover, setuptiming, sprinklers, startup
from mapgen.sim.breakage import attached
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosives import ExplosiveTables, build_tables
from mapgen.sim.features import CurriculumStage
from mapgen.sim.heartbeat import FINISHED, Heartbeat
from mapgen.sim.hullfield import HullField
from mapgen.sim.jaxbatch import clear_loop_cache
from mapgen.sim.league import LeagueConfig
from mapgen.sim.level0tables import region_hull_field, region_world
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1exam import LiveLevel0, TablesFor, _no_tables
from mapgen.sim.level1pin import (
    Level0PinError,
    PinnedLevel0,
    parse_level0,
    pin_level0,
    pinned_plug,
    record_level0,
    refuse_untrained_launcher,
)
from mapgen.sim.level1team import Shipped
from mapgen.sim.level1trainer import (
    RESUME_FILE,
    Level1InputError,
    Level1TrainConfig,
    Level1TrainError,
    Rewards,
    TrainResult,
    default_net,
    train,
)
from mapgen.sim.map import SimMap
from mapgen.sim.perceptionsettings import PERCEPTION_KEYS, read_perception
from mapgen.sim.regions import STOCK_MAPS, Region, RegionSource, sample_regions, shared_sources
from mapgen.sim.removedkeys import reject_removed_keys
from mapgen.sim.settings import SettingsError
from mapgen.sim.trainer import (
    TIMING_NAME,
    TrainConfig,
    TrainerError,
    prepare_run,
    read_config,
    read_yaml_mapping,
    release_compiled_memory,
)

PID_NAME: Final = "train.pid"
PEAK_MEMORY_FILE: Final = "peak_memory.json"
PEAK_MEMORY_SCHEMA: Final = "level1_peak_memory"
PEAK_MEMORY_VERSION: Final = 1
STOPPED: Final = "stopped"
STAGES_FILE: Final = "stages.json"
STAGES_SCHEMA: Final = 1
LEVEL0_KEY: Final = "level0"
WORKERS_KEY: Final = "workers"
STAGE_KEY: Final = "stage"
STAGES_KEY: Final = "stages"
START_KEY: Final = "start_from"
# The value of `start_from` for a stage that starts from a new network, though it is not the first of the curriculum.
UNTRAINED: Final = "untrained"
# The keys that every stage of a chain shares.
_CHAIN_WIDE: Final = frozenset({LEVEL0_KEY, WORKERS_KEY, STAGES_KEY, START_KEY})
# The keys of the behaviour-cloning warm start, which no longer exists: a run starts from the initialized policy.
REMOVED_KEYS: Final = frozenset(
    {
        "bc_groups",
        "bc_epochs",
        "bc_learning_rate",
        "bc_max_epochs",
        "warm_games",
        "warm_workers",
        "warm_target",
        "warm_band",
    }
)
WARM_START_REMOVED: Final = "the warm start was removed; training starts from the initialized policy"
# The bullet-damage switch: with combat, every round hits by hit group and takes health.
BULLET_DAMAGE_REMOVED: Final = "bullet damage is always on with combat; the kill-chance engagement was removed"


def _write_stage_state(run_dir: Path, stage: str, state: str, step: int) -> None:
    """`stages.json` for the run's one stage, which the site and the live page read: `training` while it runs (the
    site shows `paused` when the heartbeat stops), then `passed` when the run finished or `failed` when it
    raised."""
    document = {"schema": STAGES_SCHEMA, "current": stage, "step": step, "stages": {stage: {"state": state}}}
    write_bytes_atomic(run_dir / STAGES_FILE, dumps(document))


def _recorded_step(run_dir: Path) -> int:
    """The step `stages.json` of an earlier run holds, or 0 when it has none."""
    try:
        step = json.loads((run_dir / STAGES_FILE).read_text(encoding="utf-8")).get("step", 0)
    except (OSError, ValueError, AttributeError):
        return 0
    return step if isinstance(step, int) else 0


def _begin(run_dir: Path, stage: str, beat: Heartbeat, resuming: bool) -> None:
    """Mark the stage as setting up. A resumed run keeps the step its stopped run reached, and `stages.json` already
    holds it."""
    if resuming:
        beat.set_phase(stage, "setup", _recorded_step(run_dir))
    else:
        _write_stage_state(run_dir, stage, "training", 0)
        beat.set_phase(stage, "setup", 0)


# The environment fields a config may set; the rest of `Level1Config` stays at the stage's default.
ENVIRONMENT_KEYS: Final = frozenset(
    {
        "learners",
        "opponents_count",
        "rounds",
        "episode_seconds",
        "opponents",
        "combat",
        "area_rows",
        "urgency",
        "heads",
        "level0_state",
        "live_grenades",
        "charge_hold",
        "fire_rows",
        "footsteps",
        "sights",
        "kit_stats",
        "armour_classes",
        "drawn_kits",
        "kit_budget",
        "armour_misread",
        "weapon_misread",
        "scripted_fire",
        "scripted_launcher",
        "team_counts",
        "team_critic",
        "respawn_lives",
        "jumping",
        "contract",
        "task_urgency",
        "player_slots",
        *PERCEPTION_KEYS,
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


def _stage_named(name: object) -> CurriculumStage:
    """The level-1 stage of the curriculum called `name`; an unknown name is an error."""
    stages = {d.stage.name: d.stage for d in LEVEL1}
    if not isinstance(name, str) or name not in stages:
        raise TrainerError(f"level1: unknown stage {name!r}; the level-1 stages are {', '.join(sorted(stages))}")
    return stages[name]


def _check_lit(config: Level1Config) -> None:
    """Refuse a lit flashlight of a bot that the stage does not have."""
    glare = config.position_noise.glare if config.position_noise else None
    bots = sum(config.team_sizes())
    if glare is not None and not all(type(a) is int and 0 <= a < bots for a in glare.lit):
        raise TrainerError(
            f"level1: position_noise.glare.lit must hold bot numbers from 0 to {bots - 1}, not {list(glare.lit)}"
        )


def stage_mappings(level1: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The `level1:` mapping of each stage of the run: the mapping itself, or, with `stages`, one for each entry with
    the entry's keys over the shared ones (`rewards` and `league` key by key)."""
    entries = level1.get(STAGES_KEY)
    if entries is None:
        return [dict(level1)]
    if STAGE_KEY in level1:
        raise TrainerError("level1: name the stages either with stage or with stages, not both")
    if not isinstance(entries, list) or not entries or not all(isinstance(e, Mapping) for e in entries):
        raise TrainerError("level1: stages must be a list of mappings, one for each stage")
    shared = {k: v for k, v in level1.items() if k != STAGES_KEY}
    out = []
    for entry in entries:
        if STAGE_KEY not in entry:
            raise TrainerError("level1: each entry of stages must name its stage")
        if wide := sorted(set(entry) & _CHAIN_WIDE):
            raise TrainerError(f"level1: {', '.join(wide)} is for the whole chain, not for one of its stages")
        nested = {
            k: {**shared[k], **entry[k]}
            for k in _NESTED
            if isinstance(shared.get(k), Mapping) and isinstance(entry.get(k), Mapping)
        }
        out.append({**shared, **entry, **nested})
    return out


def check_level1(level1: Mapping[str, Any]) -> None:
    """Refuse a `level1:` mapping that no run can train: an unknown key or value, or a chain whose stages cannot follow
    each other."""
    configs = [settings_of(m)[0] for m in stage_mappings(level1)]
    if STAGES_KEY in level1:
        try:
            level1handover.check_chain(configs)
        except level1handover.HandoverError as error:
            raise TrainerError(f"level1: {error}") from error


def _start_from(level1: Mapping[str, Any], stage: str) -> Path | None:
    """The checkpoint or run folder that `stage` starts from (None: a new network)."""
    named = level1.get(START_KEY)
    if named is None:
        if stage in level1handover.STAGE_NAMES[1:]:
            raise TrainerError(
                f"level1: the stage {stage} continues an earlier one: name its checkpoint in {START_KEY}, or write "
                f"{START_KEY}: {UNTRAINED} for a new network"
            )
        return None
    if not isinstance(named, str) or not named:
        raise TrainerError(f"level1: {START_KEY} must be the path of a checkpoint or of a run folder, not {named!r}")
    return None if named == UNTRAINED else Path(named)


def settings_of(level1: Mapping[str, Any]) -> tuple[Level1Config, Level1TrainConfig]:
    """The environment and the trainer settings that the `level1:` mapping of a config names. Its `level0` key is the
    pinned level-0 checkpoint (`mapgen.sim.level1pin`), checked by `train_level1`."""
    reject_removed_keys(level1, REMOVED_KEYS, WARM_START_REMOVED, TrainerError, "level1")
    reject_removed_keys(level1, {"bullet_damage"}, BULLET_DAMAGE_REMOVED, TrainerError, "level1")
    parse_level0(level1.get(LEVEL0_KEY))
    environment = {k: v for k, v in level1.items() if k in ENVIRONMENT_KEYS}
    try:
        environment.update(read_perception(environment))
    except SettingsError as error:
        raise TrainerError(f"level1: {error}") from error
    if STAGE_KEY in level1:
        environment["stage"] = _stage_named(level1[STAGE_KEY])
    rest = {
        k: v
        for k, v in level1.items()
        if k not in ENVIRONMENT_KEYS and k not in (LEVEL0_KEY, STAGE_KEY, WORKERS_KEY, START_KEY)
    }
    for name, cls in _NESTED.items():
        if name in rest:
            if not isinstance(rest[name], Mapping):
                raise TrainerError(f"level1: {name} must be a mapping")
            rest[name] = _build(cls, rest[name])
    # A combat run plays drawn kits: a policy that trained with the few fixed kits would meet guns it has never held.
    if environment.get("combat", Level1Config.combat):
        environment.setdefault("drawn_kits", True)
    config = _build(Level1Config, environment)
    _check_lit(config)
    if config.combat and not config.kit_stats:
        raise TrainerError(
            "level1: a combat run trains across weapons, so the network must read its kit: turn on kit_stats "
            "(Level1Config.kit_stats), or turn combat off"
        )
    return config, _build(Level1TrainConfig, rest)


def _shipped(level1: Level1Config, regions: list[tuple[SimMap, RegionSource]]) -> Shipped:
    """What each worker process of a pooled run starts with."""
    return Shipped(
        [sim for sim, _ in regions],
        [source.mesh for _, source in regions],
        level1,
        None,
        default_net(level1),
        explosives_enabled(level1),
        label="level-1 training",
    )


def _pool_of(
    values: Mapping[str, Any], level1: Level1Config, regions: list[tuple[SimMap, RegionSource]]
) -> tuple[int, Shipped | None]:
    workers = workers_of(values)
    return workers, None if workers == 1 else _shipped(level1, regions)


def workers_of(level1: Mapping[str, Any]) -> int:
    """The number of processes that play the league games (the `workers` key of `level1:`; 1 plays in this process)."""
    workers = level1.get(WORKERS_KEY, 1)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise TrainerError(f"level1: workers must be a whole number of at least 1, not {workers!r}")
    return workers


def training_sources(config: TrainConfig) -> dict[str, RegionSource]:
    """The maps of the config's `corpus` or `region_files`, by name (the regions are sampled from them)."""
    folder = config.corpus or config.region_files
    if folder is None:
        raise TrainerError("a level-1 run needs corpus or region_files")
    exported = config.corpus is None
    # With the `jumping` switch of `level1:` the links that only a jump passes are open.
    jumps = config.level1.get("jumping") is True
    sources = shared_sources(Path(folder), config.region_maps or STOCK_MAPS, exported=exported, jumps=jumps)
    sprinklers.learn(Path(folder), list(sources))
    return _planted(attached(sources, Path(folder), exported=exported), Path(folder), exported=exported)


def _planted(sources: dict[str, RegionSource], folder: Path, *, exported: bool) -> dict[str, RegionSource]:
    """`sources` of `folder`, with their plants and view brushes (`mapgen.sim.foliage`)."""
    meshes = {name: source.mesh for name, source in sources.items()}
    if exported:
        foliage.attach_exported(meshes, folder)
    else:
        foliage.attach_compiled(meshes, {name: folder / name / f"{name}.bsp" for name in meshes}, folder)
    return sources


def training_regions(config: TrainConfig, seed: int) -> list[tuple[SimMap, RegionSource]]:
    """The regions to train on, as the level-1 environment plays them (`level1_envs`): `region_count` regions of
    the training maps (never the held-out ones), sampled with `seed` and kept in `region_cache` when it is set. Each
    comes with the source of its map, which holds the collision mesh."""
    return [(sim, source) for _, sim, source in _sampled_regions(config, seed)]


def _sampled_regions(config: TrainConfig, seed: int) -> list[tuple[Region, SimMap, RegionSource]]:
    """`training_regions`, each with the region it was cut from."""
    sources = training_sources(config)
    regions = sample_regions(
        sources,
        config.region_count,
        seed,
        holdout=False,
        cache=None if config.region_cache is None else Path(config.region_cache),
    )
    if not regions:
        raise TrainerError("the maps of the run give no training region")
    return [(r, region_world(r, sources[r.map_name]), sources[r.map_name]) for r in regions]


def live_level0(plugged: LiveLevel0 | None, regions: list[tuple[Region, SimMap, RegionSource]]) -> LiveLevel0 | None:
    """`plugged` with the hull field of each region map (`region_hull_field`, as `level1_envs` gives it), built
    when first asked; None for the scripted level 0 (the batch's own walk)."""
    if plugged is None:
        return None
    cut = {id(sim): (region, source) for region, sim, source in regions}
    built: dict[int, HullField | None] = {}

    def hull_field_for(sim: SimMap) -> HullField | None:
        if id(sim) not in built:
            with startup.step("hull_field", cut[id(sim)][0].name):
                built[id(sim)] = region_hull_field(*cut[id(sim)])
        return built[id(sim)]

    return plugged._replace(hull_field_for=hull_field_for)


def explosives_enabled(level1: Level1Config) -> bool:
    """Whether the stage has an explosive or a flash on, so its games need the explosive tables."""
    features = level1.stage.features
    return any(replace(features.explosives, flash=features.flash).enabled())


def explosive_tables_for(level1: Level1Config, regions: list[tuple[SimMap, RegionSource]]) -> TablesFor:
    """The tables of each region map, built when first asked. The throw ray cast is costly, so a stage with explosives
    off gets none and builds none."""
    if not explosives_enabled(level1):
        return _no_tables
    meshes = {id(sim): source.mesh for sim, source in regions}
    tables: dict[int, ExplosiveTables] = {}

    def tables_for(sim: SimMap) -> ExplosiveTables:
        if id(sim) not in tables:
            with startup.step("explosive_tables", sim.map_name):
                tables[id(sim)] = build_tables(sim, meshes[id(sim)] or _NO_MESH)
        return tables[id(sim)]

    return tables_for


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


def _check_level0(
    run_dir: Path, level1: Mapping[str, Any], config: Level1Config, cache_share: float
) -> LiveLevel0 | None:
    """Pin the level-0 checkpoint of the config and record it in `run.json`, before anything plays. Returns the
    level 0 that plays it (`pinned_plug`), or None for the scripted level 0."""
    try:
        pinned = pin_level0(parse_level0(level1.get(LEVEL0_KEY)))
        refuse_untrained_launcher(pinned, config, cache_share)
    except Level0PinError as error:
        if error.record is not None:
            record_level0(run_dir, PinnedLevel0(error.record))
        raise
    record_level0(run_dir, pinned)
    return pinned_plug(pinned)


def train_level1(
    run_dir: Path,
    *,
    config: Path | None = None,
    stop: threading.Event | None = None,
    sim_backend: Literal["core", "legacy"] | None = None,
) -> TrainResult:
    """Run the level-1 trainer of `run_dir/config.yaml` (a given file is copied there); SIGTERM stops it. Each startup
    step prints its seconds on stderr (`mapgen.sim.startup`) and goes to `timing.jsonl`."""
    prepare_run(run_dir, config)
    settings = read_config(run_dir / "config.yaml")
    backend = settings.sim_backend if sim_backend is None else sim_backend
    if backend == "core":
        from mapgen.sim.core.train_runner import (  # noqa: PLC0415
            core_config_from_train_config,
            train_level1_core,
        )

        core_cfg = core_config_from_train_config(settings, level="level1")
        core_result = train_level1_core(None, run_dir, core_cfg)
        metrics = [core_result.final_metrics] if core_result.final_metrics else []
        return TrainResult(params=None, initial=None, episodes=[], metrics=metrics, stopped=False)
    if STAGES_KEY in settings.level1:
        return _train_chain(run_dir, stop)
    with setuptiming.written_to(run_dir / TIMING_NAME, phase="setup", stage="level1", step=0):
        return _train_level1(run_dir, stop)


def _announce(run_dir: Path) -> None:
    (run_dir / PID_NAME).write_text(f"{os.getpid()}\n", encoding="utf-8")
    print(f"mapgen: level-1 run, process {os.getpid()} (stop it with kill {os.getpid()})", file=sys.stderr)


def _train_chain(run_dir: Path, stop: threading.Event | None) -> TrainResult:
    """Train the stages of `run_dir/config.yaml` one after the other, each in its own run folder. A stage that has
    finished is not played again, so a stopped run goes on where it stopped."""
    document = read_yaml_mapping(run_dir / "config.yaml")
    mappings = stage_mappings(document["level1"])
    names = [str(m[STAGE_KEY]) for m in mappings]
    stop = stop if stop is not None else threading.Event()
    states = dict.fromkeys(names, "not_started")

    def mark(name: str, state: str, step: int) -> None:
        states[name] = state
        stages = {n: {"state": s} for n, s in states.items()}
        written = {"schema": STAGES_SCHEMA, "current": name, "step": step, "stages": stages}
        write_bytes_atomic(run_dir / STAGES_FILE, dumps(written))

    _announce(run_dir)
    result: TrainResult | None = None
    with Heartbeat(run_dir) as beat:
        for i, (name, mapping) in enumerate(zip(names, mappings, strict=True)):
            folder = run_dir / name
            if i > 0:
                mapping[START_KEY] = str(run_dir / names[i - 1])
            if (folder / level1handover.SUMMARY_FILE).is_file() and i < len(names) - 1:
                mark(name, "passed", i)
                continue
            if result is not None:
                # The next stage has programs of its own: those of the one before it would only take memory.
                clear_loop_cache()
                release_compiled_memory()
            mark(name, "training", i)
            beat.set_phase(name, "training", i)
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "config.yaml").open("w", encoding="utf-8") as out:
                YAML(typ="safe").dump({**document, "level1": mapping}, out)
            try:
                result = train_level1(folder, stop=stop)
            except TrainerError:
                mark(name, "failed", i)
                raise
            if result.stopped:
                beat.stop_reason(STOPPED)
                return result
            mark(name, "passed", i + 1)
        beat.stop_reason(FINISHED)
    assert result is not None
    return result


def _train_level1(run_dir: Path, stop: threading.Event | None) -> TrainResult:
    settings = read_config(run_dir / "config.yaml")
    if settings.curriculum != "level1":
        raise TrainerError("the config does not name curriculum: level1")
    try:
        level1, trainer_config = settings_of(settings.level1)
        start_from = _start_from(settings.level1, level1.stage.name)
        with startup.step("pin_level0"):
            plugged = _check_level0(run_dir, settings.level1, level1, trainer_config.cache_share)
        with startup.step("regions", f"{settings.region_count} regions"):
            sampled = _sampled_regions(settings, trainer_config.seed)
        regions = [(sim, source) for _, sim, source in sampled]
        tables_for = explosive_tables_for(level1, regions)
        workers, shipped = _pool_of(settings.level1, level1, regions)

        stop = stop if stop is not None else threading.Event()
        _announce(run_dir)
        beat = Heartbeat(run_dir)
        stage = level1.stage.name

        def stop_requested(*_: object) -> None:
            stop.set()
            beat.stopping()

        previous = signal.signal(signal.SIGTERM, stop_requested)
        try:
            with beat:
                resuming = (run_dir / RESUME_FILE).is_file()
                _begin(run_dir, stage, beat, resuming)

                def training(done: int) -> None:
                    _write_stage_state(run_dir, stage, "training", done)
                    beat.set_phase(stage, "training", done)

                def updated(iteration: int) -> None:
                    memory(iteration)
                    beat.update(phase="ppo", step=iteration + 1)
                    _write_stage_state(run_dir, stage, "training", iteration + 1)
                    beat.set_phase(stage, "training", iteration + 1)

                memory = _MemoryLog(run_dir, settings.memory_every)
                try:
                    result = train(
                        [sim for sim, _ in regions],
                        level1,
                        trainer_config,
                        run_dir,
                        tables_for=tables_for,
                        level0=live_level0(plugged, sampled),
                        workers=workers,
                        shipped=shipped,
                        start_from=start_from,
                        resume=resuming,
                        stop=stop,
                        after_update=updated,
                        on_training=training,
                    )
                    beat.stop_reason(STOPPED if result.stopped else FINISHED)
                    if not result.stopped:
                        _write_stage_state(run_dir, stage, "passed", trainer_config.iterations)
                    return result
                except Level1InputError:
                    raise
                except Level1TrainError:
                    _write_stage_state(run_dir, stage, "failed", 0)
                    raise
        finally:
            signal.signal(signal.SIGTERM, previous)
    except Level1TrainError as error:
        raise TrainerError(str(error)) from error


__all__ = [
    "PEAK_MEMORY_FILE",
    "PID_NAME",
    "check_level1",
    "explosive_tables_for",
    "live_level0",
    "settings_of",
    "stage_mappings",
    "train_level1",
    "training_regions",
    "training_sources",
]
