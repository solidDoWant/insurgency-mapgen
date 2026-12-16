"""`mapgen sim train` for a config that names a curriculum: the level-0 sub-stages in order, in one run folder.

The stage environments that exist are looked up by stage name: movement (`mapgen.sim.movementstage`), aim
(`mapgen.sim.aimstage`), move-and-shoot (`mapgen.sim.shootstage`), positional (`mapgen.sim.positionalstage`) and
grenades (`mapgen.sim.grenadestage`). The run
stops before the first stage with no environment and says so; the same command continues from there once the
environment exists. Every environment gets the whole config, so its `corpus` (or region files) reaches all of them.
The stage caps come from the config: movement takes `ppo_iterations` steps at most, aim takes
`aim_iterations`, grenades take `grenade_iterations` and move-and-shoot takes `shoot_iterations`.
"""

from __future__ import annotations

import os
import signal
import sys
from dataclasses import replace
from pathlib import Path

from mapgen.sim import level2pin
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.curriculum import (
    CURRICULUM,
    LEVEL0_AIM,
    LEVEL0_GRENADES,
    LEVEL0_MOVE_AND_SHOOT,
    LEVEL0_MOVEMENT,
    LEVEL0_POSITIONAL,
    StageDeclaration,
    movement_stage,
)
from mapgen.sim.curriculum_trainer import CurriculumRun, CurriculumTrainer, StageEnvironment
from mapgen.sim.grenadestage import GrenadeEnvironment
from mapgen.sim.heartbeat import FINISHED, Heartbeat
from mapgen.sim.level2stage import LEVEL2, Level2Environment
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.shootstage import MoveAndShootEnvironment
from mapgen.sim.trainer import STAGE_CLONING, TrainConfig, TrainerError, prepare_run, read_config, write_run_info

PID_NAME = "train.pid"


def stages_for(config: TrainConfig) -> tuple[StageDeclaration, ...]:
    """The curriculum with the step caps of the config."""
    if config.curriculum == "level2":
        return tuple(replace(s, step_cap=config.level2_iterations) for s in LEVEL2)
    caps = {
        LEVEL0_MOVEMENT.name: config.steps,
        LEVEL0_AIM.name: config.aim_iterations,
        LEVEL0_GRENADES.name: config.grenade_iterations,
        LEVEL0_MOVE_AND_SHOOT.name: config.shoot_iterations,
        LEVEL0_POSITIONAL.name: config.positional_iterations,
    }
    cloning = {LEVEL0_POSITIONAL.name, LEVEL0_GRENADES.name}
    return tuple(
        replace(
            s, step_cap=caps.get(s.name, s.step_cap), collapse_after=STAGE_CLONING.steps if s.name in cloning else 0
        )
        for s in (
            movement_stage(True) if s.name == LEVEL0_MOVEMENT.name and config.ladder_training else s for s in CURRICULUM
        )
    )


def shared_region_cache(run_dir: Path) -> Path:
    """The default folder of saved regions: `regions/` beside the run folders, so runs build each set once."""
    return run_dir.resolve().parent / "regions"


def environments(config: TrainConfig, run_dir: Path) -> dict[str, StageEnvironment]:
    """The stage environments that exist, by stage name."""
    if config.curriculum == "level2":
        return {s.name: Level2Environment(config, run_dir, i) for i, s in enumerate(LEVEL2)}
    if config.region_cache is None:  # one folder under the runs' parent folder, shared by every run there
        config = config.model_copy(update={"region_cache": str(shared_region_cache(run_dir))})
    return {
        LEVEL0_MOVEMENT.name: MovementEnvironment(config, run_dir),
        LEVEL0_AIM.name: AimEnvironment(config),
        LEVEL0_GRENADES.name: GrenadeEnvironment(config),
        LEVEL0_MOVE_AND_SHOOT.name: MoveAndShootEnvironment(config),
        LEVEL0_POSITIONAL.name: PositionalEnvironment(config),
    }


def train_curriculum(
    run_dir: Path, *, config: Path | None = None, stop_after_checkpoints: int | None = None
) -> CurriculumRun:
    """Run the curriculum of `run_dir/config.yaml` (a given file is copied there); SIGTERM stops at a checkpoint."""
    prepare_run(run_dir, config)
    settings = read_config(run_dir / "config.yaml")
    if settings.curriculum is None:
        raise TrainerError("the config does not name a curriculum")
    if settings.curriculum == "level2":
        # The lower levels are checked before anything plays; both records go to `run.json`.
        try:
            records = level2pin.pin_lower_levels(level2pin.parse_lower_levels(settings.level2))
        except level2pin.Level2PinError as error:
            # A refused checkpoint is recorded before the run stops, so the dashboard can show it as stale.
            level2pin.record_lower_levels(run_dir, error.records)
            raise
        level2pin.record_lower_levels(run_dir, records)
        if any(r["source"] != "scripted" for r in records.values()):
            raise level2pin.Level2PinError(
                "the lower-level checkpoints passed their checks, but the level-2 environment plays the scripted "
                "skills and motor only: no function reads a lower-level network there yet"
            )
    trainer = CurriculumTrainer(
        run_dir,
        environments(settings, run_dir),
        stages=stages_for(settings),
        checkpoint_every=settings.checkpoint_every,
        continue_after_cap=settings.continue_after_cap,
        advance_on_fail=settings.advance_on_fail,
        run_to_cap=settings.run_to_cap,
        stop_on_collapse=settings.stop_on_collapse,
        stop_after_checkpoints=stop_after_checkpoints,
        log_every=settings.log_every if settings.curriculum == "level0" else None,
        free_exam_programs=settings.free_exam_programs if settings.curriculum == "level0" else False,
        memory_every=settings.memory_every if settings.curriculum == "level0" else 0,
        rehearsal_share=settings.rehearsal_share if settings.curriculum == "level0" else 0.0,
        force_pass=settings.force_pass,
        fire_rate_alert_share=settings.fire_rate_alert_share,
    )
    if settings.curriculum == "level0":
        write_run_info(run_dir)
    # The PID is written to the run folder so that the run can be stopped by PID (never by a command-line pattern).
    (run_dir / PID_NAME).write_text(f"{os.getpid()}\n", encoding="utf-8")
    print(f"mapgen: curriculum run, process {os.getpid()} (stop it with kill {os.getpid()})", file=sys.stderr)
    beat = Heartbeat(run_dir)

    def stop_requested(*_: object) -> None:
        trainer.stop.set()
        beat.stopping()

    # SIGINT is set explicitly: a run started as a background job of a non-interactive shell inherits SIG_IGN for it.
    previous = signal.signal(signal.SIGTERM, stop_requested)
    previous_int = signal.signal(signal.SIGINT, stop_requested)
    try:
        with beat:
            trainer.heartbeat = beat
            result = trainer.run()
            beat.stop_reason(FINISHED if result.stopped is None else result.stopped)
            return result
    finally:
        signal.signal(signal.SIGTERM, previous)
        signal.signal(signal.SIGINT, previous_int)
