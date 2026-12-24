"""The stages of the run configurations in `trainer/`, small enough to trace on the fixture map: short rounds, few
episodes, one update. Every rule and every switch is the one of the file."""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.geometry.collision import load_collision_mesh
from mapgen.sim import curriculum_run, explosives, level2exam, level2stage
from mapgen.sim.level1env import FIRE, Level1Env
from mapgen.sim.level1run import settings_of, stage_mappings
from mapgen.sim.regions import REGION_HELD_OUT_MAPS, RegionSource
from mapgen.sim.trainer import TrainConfig, read_config
from tests.sim.support import load_world
from tests.sim.test_final_configs import BSP, MESH, TRAINER

HELD_OUT = min(REGION_HELD_OUT_MAPS)
LEVEL0 = read_config(TRAINER / "config.yaml").model_copy(
    update={
        "rollout_episodes": 8,
        "exam_episodes": 8,
        "corpus": "fixture",
        "region_count": 2,
        "region_maps": ("fixture_checkpoint", HELD_OUT),
    }
)
STAGES0 = [s.name for s in curriculum_run.stages_for(LEVEL0) if s.name.startswith("level0")]
STAGES1 = {m["stage"]: m for m in stage_mappings(read_config(TRAINER / "level1.yaml").level1)}


@functools.cache
def _sources() -> dict[str, RegionSource]:
    """The fixture map, once to train on and once under the name of a held-out map, for the exams."""
    sim, mesh = load_world(BSP), load_collision_mesh(BSP)
    return {n: RegionSource(dataclasses.replace(sim, map_name=n), mesh) for n in ("fixture_checkpoint", HELD_OUT)}


def level0_stages(run_dir: Path, patch: pytest.MonkeyPatch, **update: Any) -> dict[str, Any]:
    """The stages of `trainer/config.yaml` on regions of the fixture map, by name."""
    patch.setattr("mapgen.sim.trainer.shared_sources", lambda *_, **__: dict(_sources()))
    return curriculum_run.environments(LEVEL0.model_copy(update=update), run_dir)


def level1_stage(name: str, patch: pytest.MonkeyPatch) -> tuple[Any, ...]:
    """The world, the two configurations and the tables of a stage of `trainer/level1.yaml`, for a round of 1 s with
    at most two players a side."""
    read = Level1Env._fire_reading

    def fires(env: Level1Env, *args: Any) -> Any:
        # A traced program returns zeros, and 0 is no kind of fire: every real state starts with one.
        state = env.batch.state
        if "fire_kind" in state:
            state["fire_kind"] = np.maximum(np.asarray(state["fire_kind"]), FIRE)
        return read(env, *args)

    patch.setattr(Level1Env, "_fire_reading", fires)
    level1, config = settings_of(STAGES1[name])
    small = dataclasses.replace(level1, learners=2, opponents_count=2, rounds=1, episode_seconds=1.0)
    one = dataclasses.replace(config, iterations=1, episodes_per_iteration=2, ppo_epochs=1)
    sim = load_world(BSP)
    tables = explosives.build_tables(sim, MESH)
    return sim, small, one, lambda _: tables


def level2_stage(name: str, run_dir: Path, patch: pytest.MonkeyPatch) -> Any:
    """A stage of `trainer/level2.yaml` on the fixture map, for rounds of 2 s."""
    patch.setattr(level2exam, "SWEEP_NUMERIC", ("capture_time",))
    patch.setattr(level2exam, "SETTING_SWITCHES", ("counterattack_always",))
    patch.setenv("MAPGEN_WARM_WORKERS", "1")
    config: TrainConfig = read_config(TRAINER / "level2.yaml").model_copy(
        update={
            "level2_train_maps": ("a.bsp",),
            "level2_holdout_maps": ("b.bsp",),
            "level2_seconds": 2.0,
            "level2_exam_seconds": 2.0,
            "level2_rounds": 1,
            "level2_exam_rounds": 1,
            "level2_exam_rule_rounds": 0,
            "rollout_episodes": 2,
            "ppo_epochs": 1,
        }
    )
    env: Any = curriculum_run.environments(config, run_dir)[name]
    sim = load_world(BSP)
    if env.stage.features.objectives == "cache":  # the fixture map has capture zones only
        caches = [
            s
            if s.objective is None
            else dataclasses.replace(s, objective=dataclasses.replace(s.objective, kind="cache"))
            for s in sim.stages
        ]
        sim = dataclasses.replace(sim, stages=tuple(caches))
    patch.setattr(level2stage, "_load", lambda paths, *_, **__: {Path(p).stem: sim for p in paths})
    return env
