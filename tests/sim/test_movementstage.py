"""The movement stage in the curriculum trainer: a CPU smoke run on flat micro-maps, and one on stock regions."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.curriculum_trainer import CurriculumTrainer
from mapgen.sim.level0env import REACH_RADIUS
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.regions import STOCK_MAPS, held_out_maps
from mapgen.sim.trainer import TrainConfig

SMOKE = TrainConfig(hidden=16, rollout_episodes=4, exam_episodes=8, episode_seconds=2.0)
STAGE = replace(LEVEL0_MOVEMENT, step_cap=6)

# The tests share one module fixture: keep them on one worker under `--dist loadgroup`.
pytestmark = pytest.mark.xdist_group("movementstage")


def _train(folder: Path, config: TrainConfig) -> tuple[MovementEnvironment, dict[str, bytes]]:
    env = MovementEnvironment(config, folder)
    run = CurriculumTrainer(folder, {STAGE.name: env}, stages=(STAGE,), checkpoint_every=3).run()
    assert run.step == 6
    # timing.jsonl holds wall times and memory use, which differ between runs.
    return env, {
        p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file() and p.name != "timing.jsonl"
    } | {f"checkpoints/{p.name}": p.read_bytes() for p in sorted((folder / "checkpoints").iterdir())}


def _run(folder: Path, config: TrainConfig) -> dict[str, bytes]:
    return _train(folder, config)[1]


class SmokeRuns:
    """Three smoke runs the tests below compare: two with the default seed and one with another."""

    def __init__(self, base: Path) -> None:
        self.folder = base / "a"
        self.env, self.first = _train(self.folder, SMOKE)
        self.again = _run(base / "b", SMOKE)
        self.other_seed = _run(base / "c", SMOKE.model_copy(update={"seed": 2}))


@pytest.fixture(scope="module")
def smoke_runs(tmp_path_factory: pytest.TempPathFactory) -> SmokeRuns:
    return SmokeRuns(tmp_path_factory.mktemp("smoke"))


def test_the_smoke_run_on_flat_micro_maps_gives_the_same_bytes_for_a_seed(smoke_runs: SmokeRuns) -> None:
    first = smoke_runs.first
    assert smoke_runs.again == first
    assert "step-00000006.msgpack" in "".join(first)
    assert "reach_rate_flat" in first["exams.json"].decode()
    holdout = json.loads(first["exams.json"])["exams"][-1]["holdout"]["policy"]
    assert holdout["reach_radius"] == REACH_RADIUS
    assert holdout["closest_distance_flat"] <= holdout["final_distance_flat"]
    assert holdout["final_distance_flat"] <= holdout["final_distance_p90_flat"]


def test_a_different_seed_gives_other_bytes(smoke_runs: SmokeRuns) -> None:
    assert smoke_runs.first != smoke_runs.other_seed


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


def test_examining_a_saved_checkpoint_gives_the_exam_the_trainer_recorded(smoke_runs: SmokeRuns) -> None:
    folder = smoke_runs.folder
    recorded = json.loads((folder / "exams.json").read_text())["exams"][-1]
    again = smoke_runs.env.examine((folder / "checkpoints" / "step-00000006.msgpack").read_bytes())
    assert again["holdout"] == recorded["holdout"]
