"""`mapgen sim train` on a config that names the level-0 curriculum: a CPU smoke run on micro-maps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.cli import main
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT, LEVEL0_MOVEMENT
from mapgen.sim.curriculum_run import train_curriculum
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.trainer import read_config

REPO = Path(__file__).resolve().parents[2]
CONFIG = """\
curriculum: level0
continue_after_cap: true
hidden: 16
bc_steps: 4
bc_episodes: 4
bc_batch: 32
ppo_iterations: 2
aim_iterations: 4
shoot_iterations: 4
rollout_episodes: 4
exam_episodes: 8
episode_seconds: 2.0
checkpoint_every: 3
"""


def _folder(path: Path) -> Path:
    path.mkdir()
    (path / "source.yaml").write_text(CONFIG, encoding="utf-8")
    return path


def _files(folder: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(folder)): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name not in {"source.yaml", "train.pid"}
    }


def test_the_curriculum_runs_movement_aim_and_move_and_shoot_and_writes_the_run_folder(tmp_path: Path) -> None:
    folder = _folder(tmp_path / "run")
    run = train_curriculum(folder, config=folder / "source.yaml")
    assert [r.name for r in run.results] == [LEVEL0_MOVEMENT.name, LEVEL0_AIM.name, LEVEL0_MOVE_AND_SHOOT.name]
    assert run.stopped is not None
    assert "has no environment yet" in run.stopped
    stages = json.loads((folder / "stages.json").read_text())["stages"]
    assert stages[LEVEL0_MOVEMENT.name]["checkpoints"] == [3, 6]
    assert stages[LEVEL0_AIM.name]["checkpoints"] == [9, 10]
    assert stages[LEVEL0_MOVE_AND_SHOOT.name]["checkpoints"] == [13, 14]
    exams = json.loads((folder / "exams.json").read_text())["exams"]
    assert [e["stage"] for e in exams] == [LEVEL0_MOVEMENT.name] * 2 + [LEVEL0_AIM.name] * 2 + [
        LEVEL0_MOVE_AND_SHOOT.name
    ] * 2
    assert (folder / "curriculum.json").exists()
    for step in (3, 6, 9, 10, 13, 14):
        assert (folder / "checkpoints" / f"step-{step:08d}.msgpack").exists()
        assert (folder / "replays" / f"step-{step:08d}.json").exists()
        assert (folder / "replays" / f"step-{step:08d}.episode-0.light.json").exists()


def test_two_runs_give_the_same_bytes(tmp_path: Path) -> None:
    first, second = _folder(tmp_path / "a"), _folder(tmp_path / "b")
    train_curriculum(first, config=first / "source.yaml")
    train_curriculum(second, config=second / "source.yaml")
    assert _files(first) == _files(second)


def test_a_run_stopped_after_the_first_checkpoint_resumes_to_the_same_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole, split = _folder(tmp_path / "whole"), _folder(tmp_path / "split")
    train_curriculum(whole, config=whole / "source.yaml")
    stopped = train_curriculum(split, config=split / "source.yaml", stop_after_checkpoints=1)
    assert stopped.stopped is not None
    assert "stopped at a checkpoint" in stopped.stopped
    assert stopped.step == 3
    starts: list[bytes | None] = []
    original = MovementEnvironment.start

    def start(self: MovementEnvironment, checkpoint: bytes | None) -> object:
        starts.append(checkpoint)
        return original(self, checkpoint)

    monkeypatch.setattr(MovementEnvironment, "start", start)
    train_curriculum(split, config=split / "source.yaml")
    assert starts == [(split / "checkpoints" / "step-00000003.msgpack").read_bytes()]
    assert _files(split) == _files(whole)


def test_the_command_runs_the_curriculum_config(tmp_path: Path) -> None:
    folder = _folder(tmp_path / "run")
    assert main(["sim", "train", "--config", str(folder / "source.yaml"), "--run-dir", str(folder)]) == 0
    assert (folder / "stages.json").exists()


@pytest.mark.parametrize("name", ["gpu-smoke.yaml", "config.yaml"])
def test_the_shipped_configs_name_the_level0_curriculum(name: str) -> None:
    config = read_config(REPO / "trainer" / name)
    assert config.curriculum == "level0"


def test_the_gpu_smoke_config_gives_two_checkpoints_to_each_stage() -> None:
    config = read_config(REPO / "trainer" / "gpu-smoke.yaml")
    assert config.steps // config.checkpoint_every >= 2
    assert config.aim_iterations // config.checkpoint_every >= 2
    assert config.shoot_iterations // config.checkpoint_every >= 2
    assert config.continue_after_cap
