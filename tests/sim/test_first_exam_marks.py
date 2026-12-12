"""The first exam of a run logs the time and memory of its one-time parts; later exams log nothing of the kind."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mapgen.sim import trainer

pytestmark = pytest.mark.xdist_group("heavy-sim-files")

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

PARTS = ["first_exam_maps", "first_exam_tables", "first_exam_reset", "first_exam_step", "first_exam_rollout"]


def test_only_the_first_exam_logs_its_marks_with_memory(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(CONFIG, encoding="utf-8")
    assert trainer.train(tmp_path) == 20
    exams = json.loads((tmp_path / "exams.json").read_text(encoding="utf-8"))
    assert len(exams["exams"] if isinstance(exams, dict) else exams) >= 2
    lines = [json.loads(x) for x in (tmp_path / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    marks = [x for x in lines if x.get("phase") == "first_exam"]
    assert [x["part"] for x in marks] == PARTS
    assert all(x["seconds"] >= 0 and x["rss_bytes"] > 0 for x in marks)


def test_the_probe_compiles_the_reset_of_the_split_the_first_rollout_plays(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(CONFIG, encoding="utf-8")
    trainer.train(tmp_path)
    lines = [json.loads(x) for x in (tmp_path / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    reset = next(x for x in lines if x.get("part") == "first_exam_reset")
    plain = trainer.Trainer(tmp_path)._env(4)
    training = trainer.first_exam_program(replace(plain, holdout=False))
    holdout = trainer.first_exam_program(replace(plain, holdout=True))
    assert training != holdout
    assert reset["program"] == training
