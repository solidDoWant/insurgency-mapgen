"""The trainer's run folder: its files, resuming, and reading it without anything else."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mapgen.report.dashboard import dashboard_html
from mapgen.sim import exam_replays, trainer

CONFIG = """seed: 3
hidden: 8
bc_steps: 10
bc_episodes: 4
bc_batch: 32
ppo_iterations: 10
rollout_episodes: 4
ppo_epochs: 2
episode_seconds: 1.0
checkpoint_every: 10
log_every: 5
exam_episodes: 4
"""


def _run_dir(base: Path, name: str) -> Path:
    folder = base / name
    folder.mkdir()
    (folder / "config.yaml").write_text(CONFIG, encoding="utf-8")
    return folder


def _files(folder: Path, *, machine: bool = True) -> dict[str, bytes]:
    """Every file of the folder; `machine=False` leaves out the wall clock and the device."""
    skip = set() if machine else {"timing.jsonl", "run.json"}
    return {
        str(p.relative_to(folder)): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name not in skip
    }


def test_run_writes_every_item_and_nothing_outside_the_folder(tmp_path: Path) -> None:
    outer = tmp_path / "outer"
    outer.mkdir()
    folder = _run_dir(outer, "run")
    assert trainer.train(folder) == 20
    assert list(outer.iterdir()) == [folder]
    names = set(_files(folder))
    assert names == {
        "config.yaml",
        "metrics.jsonl",
        "timing.jsonl",
        "run.json",
        "exams.json",
        "checkpoints/step-00000000.msgpack",
        "checkpoints/step-00000010.msgpack",
        "checkpoints/step-00000020.msgpack",
        "replays/step-00000000.json",
        "replays/step-00000010.json",
        "replays/step-00000020.json",
        *(f"replays/step-{step:08d}.episode-{k}.light.json" for step in (0, 10, 20) for k in range(4)),
    }
    steps = [json.loads(line)["step"] for line in (folder / "metrics.jsonl").read_text().splitlines()]
    assert steps == [5, 10, 15, 20]


def test_training_improves_the_exam_over_the_start(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    longer = CONFIG.replace("ppo_iterations: 10", "ppo_iterations: 30").replace(
        "rollout_episodes: 4", "rollout_episodes: 16"
    )
    (folder / "config.yaml").write_text(longer, encoding="utf-8")
    trainer.train(folder)
    exams = json.loads((folder / "exams.json").read_text())["exams"]
    assert [e["step"] for e in exams] == [0, 10, 20, 30, 40]
    warm, last = exams[1], exams[-1]
    assert warm["phase"] == "bc"
    assert last["phase"] == "ppo"
    assert last["training"]["policy"]["return"] > warm["training"]["policy"]["return"]
    assert last["improved_over_warm_start"] is True
    assert warm["improved_over_warm_start"] is None


def test_ppo_steps_log_the_training_curve(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    trainer.train(folder)
    lines = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    assert set(lines[0]) == {"step", "stage", "phase", "bc_loss", "grad_norm", "learning_rate"}
    assert set(lines[-1]) == {
        "step",
        "stage",
        "phase",
        "return",
        "policy_loss",
        "value_loss",
        "entropy",
        "kl",
        "clip_fraction",
        "explained_variance",
        "grad_norm",
        "learning_rate",
        "episode_length",
        "episodes",
        "env_steps",
    }
    assert lines[-1]["episodes"] == 10 * 4
    assert lines[-1]["env_steps"] == 10 * 4 * 10


def test_a_stopped_and_resumed_run_equals_an_uninterrupted_one(tmp_path: Path) -> None:
    whole = _run_dir(tmp_path, "whole")
    split = _run_dir(tmp_path, "split")
    trainer.train(whole)
    stopped = trainer.Trainer(split)
    assert stopped.run(stop_after_steps=7) == 7  # off the checkpoint schedule
    assert trainer.Trainer(split).run(stop_after_steps=3) == 10  # continues from step 7, not from the start
    assert trainer.Trainer(split).run(stop_after_steps=3) == 13  # a stop inside the PPO part
    assert trainer.train(split) == 20
    resumed = _files(split)
    assert resumed.pop("checkpoints/step-00000007.msgpack")  # the stops' own checkpoints stay
    assert resumed.pop("checkpoints/step-00000013.msgpack")
    assert {k: v for k, v in resumed.items() if k not in ("timing.jsonl", "run.json")} == _files(whole, machine=False)


def test_the_folder_alone_is_enough_to_read_the_run(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    trainer.train(folder)
    moved = tmp_path / "elsewhere" / "copy"
    shutil.copytree(folder, moved)
    shutil.rmtree(folder)
    exams = json.loads((moved / "exams.json").read_text())
    assert exams["schema"] == "trainer_exams"
    replay = json.loads((moved / "replays" / "step-00000020.json").read_text())
    assert np.asarray(replay["bot"]).shape == (4, 10, 3)  # exam episodes, steps of 0.1 s in 1 s, xyz
    assert [json.loads(line)["step"] for line in (moved / "metrics.jsonl").read_text().splitlines()][-1] == 20
    assert trainer.read_config(moved / "config.yaml").steps == 20
    assert set(exams["exams"][-1]["training"]) == {"policy", "scripted"}


def test_the_exam_replays_of_a_run_draw_as_videos(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    trainer.train(folder)
    videos = exam_replays.render_run(folder)
    assert [v.name for v in videos] == ["step-00000000.gif", "step-00000010.gif", "step-00000020.gif"]
    assert all(v.stat().st_size > 0 for v in videos)


def test_two_runs_give_the_same_bytes(tmp_path: Path) -> None:
    first = _run_dir(tmp_path, "a")
    second = _run_dir(tmp_path, "b")
    trainer.train(first)
    trainer.train(second)
    assert _files(first, machine=False) == _files(second, machine=False)


def test_a_config_with_an_unknown_key_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("stepz: 3\n", encoding="utf-8")
    with pytest.raises(trainer.TrainerError):
        trainer.read_config(path)


def test_a_given_config_that_differs_from_the_runs_is_refused(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    other = tmp_path / "other.yaml"
    other.write_text("steps: 5\n", encoding="utf-8")
    with pytest.raises(trainer.TrainerError):
        trainer.train(folder, config=other)


REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["config.yaml", "smoke.yaml"])
def test_the_shipped_configurations_are_valid(name: str) -> None:
    config = trainer.read_config(REPO / "trainer" / name)
    assert config.bc_steps >= 1
    assert config.ppo_iterations >= 1


def test_run_sh_starts_the_trainer_with_the_given_configuration(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_uv = bin_dir / "uv"
    fake_uv.write_text('#!/bin/sh\necho "$@"\n', encoding="utf-8")
    fake_uv.chmod(0o755)
    config = REPO / "trainer" / "config.yaml"
    result = subprocess.run(
        ["bash", str(REPO / "trainer" / "run.sh"), str(config)],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.split() == ["run", "mapgen", "sim", "train", "--config", str(config)]


def test_the_dashboard_lists_the_exams_of_a_trainer_run(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    trainer.train(folder)
    page = dashboard_html(folder)
    assert "No exam results yet." not in page
    for step in (0, 10, 20):
        assert f"step-{step:08d}" in page
    assert "training policy return" in page
    assert "holdout scripted return" in page
