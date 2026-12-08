"""The movement stage in the curriculum trainer: a CPU smoke run on flat micro-maps, and one on stock regions."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.curriculum_trainer import CurriculumTrainer
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.regions import STOCK_MAPS, held_out_maps
from mapgen.sim.trainer import TrainConfig

SMOKE = TrainConfig(
    hidden=16, bc_steps=4, bc_episodes=4, bc_batch=32, rollout_episodes=4, exam_episodes=8, episode_seconds=2.0
)
STAGE = replace(LEVEL0_MOVEMENT, step_cap=6)


def _run(folder: Path, config: TrainConfig) -> dict[str, bytes]:
    env = MovementEnvironment(config, folder)
    run = CurriculumTrainer(folder, {STAGE.name: env}, stages=(STAGE,), checkpoint_every=3).run()
    assert run.step == 6
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()} | {
        f"checkpoints/{p.name}": p.read_bytes() for p in sorted((folder / "checkpoints").iterdir())
    }


def test_the_smoke_run_on_flat_micro_maps_gives_the_same_bytes_for_a_seed(tmp_path: Path) -> None:
    first = _run(tmp_path / "a", SMOKE)
    assert _run(tmp_path / "b", SMOKE) == first
    assert "step-00000006.msgpack" in "".join(first)
    assert "reach_rate_flat" in first["exams.json"].decode()
    holdout = json.loads(first["exams.json"])["exams"][-1]["holdout"]["policy"]
    assert holdout["reach_radius"] == 48.0
    assert holdout["closest_distance_flat"] <= holdout["final_distance_flat"]
    assert holdout["final_distance_flat"] <= holdout["final_distance_p90_flat"]


def test_a_different_seed_gives_other_bytes(tmp_path: Path) -> None:
    assert _run(tmp_path / "a", SMOKE) != _run(tmp_path / "b", SMOKE.model_copy(update={"seed": 2}))


@pytest.mark.corpus
def test_the_smoke_run_on_stock_regions_runs_and_gives_every_terrain_exam(corpus_dir: Path, tmp_path: Path) -> None:
    held = sorted(held_out_maps())[0]
    trained = sorted(set(STOCK_MAPS) - held_out_maps())[0]
    config = SMOKE.model_copy(
        update={"corpus": str(corpus_dir), "region_maps": (held, trained), "region_count": 16, "exam_episodes": 32}
    )
    files = _run(tmp_path / "a", config)
    assert "reach_rate_stairs" in files["exams.json"].decode()
    assert (tmp_path / "a" / "stages.json").exists()


def test_examining_a_saved_checkpoint_gives_the_exam_the_trainer_recorded(tmp_path: Path) -> None:
    env = MovementEnvironment(SMOKE, tmp_path)
    CurriculumTrainer(tmp_path, {STAGE.name: env}, stages=(STAGE,), checkpoint_every=3).run()
    recorded = json.loads((tmp_path / "exams.json").read_text())["exams"][-1]
    again = env.examine((tmp_path / "checkpoints" / "step-00000006.msgpack").read_bytes())
    assert again["holdout"] == recorded["holdout"]
