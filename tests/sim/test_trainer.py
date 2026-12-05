"""The trainer's run folder: its files, resuming, and reading it without anything else."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from mapgen.sim import trainer

CONFIG = """seed: 3
steps: 20
batch_size: 32
hidden: 8
checkpoint_every: 10
log_every: 5
"""


def _run_dir(base: Path, name: str) -> Path:
    folder = base / name
    folder.mkdir()
    (folder / "config.yaml").write_text(CONFIG, encoding="utf-8")
    return folder


def _files(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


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
        "exams.json",
        "checkpoints/step-00000000.msgpack",
        "checkpoints/step-00000010.msgpack",
        "checkpoints/step-00000020.msgpack",
        "replays/step-00000000.json",
        "replays/step-00000010.json",
        "replays/step-00000020.json",
    }
    steps = [json.loads(line)["step"] for line in (folder / "metrics.jsonl").read_text().splitlines()]
    assert steps == [5, 10, 15, 20]


def test_training_improves_the_exam_over_the_start(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    (folder / "config.yaml").write_text(CONFIG.replace("steps: 20", "steps: 200"), encoding="utf-8")
    trainer.train(folder)
    exams = json.loads((folder / "exams.json").read_text())["exams"]
    assert exams[0]["step"] == 0
    assert exams[-1]["network"]["final_distance"] < exams[0]["network"]["final_distance"]
    assert exams[-1]["improved_over_start"] is True
    assert exams[-1]["network"]["reach_rate"] > exams[0]["network"]["reach_rate"]


def test_a_stopped_and_resumed_run_equals_an_uninterrupted_one(tmp_path: Path) -> None:
    whole = _run_dir(tmp_path, "whole")
    split = _run_dir(tmp_path, "split")
    trainer.train(whole)
    stopped = trainer.Trainer(split)
    assert stopped.run(stop_after_steps=7) == 7  # off the checkpoint schedule
    assert trainer.Trainer(split).run(stop_after_steps=3) == 10  # continues from step 7, not from the start
    assert trainer.train(split) == 20
    resumed = _files(split)
    assert resumed.pop("checkpoints/step-00000007.msgpack")  # the stops' own checkpoints stay
    assert resumed == _files(whole)


def test_the_folder_alone_is_enough_to_read_the_run(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    trainer.train(folder)
    moved = tmp_path / "elsewhere" / "copy"
    shutil.copytree(folder, moved)
    shutil.rmtree(folder)
    exams = json.loads((moved / "exams.json").read_text())
    assert exams["schema"] == "trainer_exams"
    replay = json.loads((moved / "replays" / "step-00000020.json").read_text())
    assert np.asarray(replay["positions"]).shape == (trainer.EXAM_TARGETS, trainer.EPISODE_STEPS + 1, 2)
    assert [json.loads(line)["step"] for line in (moved / "metrics.jsonl").read_text().splitlines()][-1] == 20
    assert trainer.read_config(moved / "config.yaml").steps == 20


def test_two_runs_give_the_same_bytes(tmp_path: Path) -> None:
    first = _run_dir(tmp_path, "a")
    second = _run_dir(tmp_path, "b")
    trainer.train(first)
    trainer.train(second)
    assert _files(first) == _files(second)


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
