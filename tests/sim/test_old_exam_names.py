"""Readers of `exams.json` that load a run written before a metric was renamed see the current metric name."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mapgen.sim.curriculum_trainer import EXAMS_NAME, CurriculumTrainer
from tests.sim.test_curriculum_trainer import EVERY, Synthetic, _stage
from tests.sim.test_sweep_driver import STAGE, _driver


def _write_exams(folder: Path, stage: str, name: str) -> None:
    exams = {
        "exams": [{"stage": stage, "step": 2, "policy": {name: 1.5}, "metrics": [{"key": name}]}],
        "retention": [],
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / EXAMS_NAME).write_text(json.dumps(exams), encoding="utf-8")


def _expected(stage: str) -> list[dict[str, Any]]:
    return [
        {"stage": stage, "step": 2, "policy": {"bad_reload_seconds": 1.5}, "metrics": [{"key": "bad_reload_seconds"}]}
    ]


def test_sweep_scoring_reads_an_old_metric_name_as_the_current_one(tmp_path: Path) -> None:
    _write_exams(tmp_path / "old", STAGE, "reload_at_a_good_time")
    _write_exams(tmp_path / "new", STAGE, "bad_reload_seconds")
    driver = _driver(tmp_path / "sweep")
    assert driver._exams(tmp_path / "old") == driver._exams(tmp_path / "new") == _expected(STAGE)


def test_a_resumed_run_reads_an_old_metric_name_as_the_current_one(tmp_path: Path) -> None:
    stages = (_stage("one", cap=6),)
    CurriculumTrainer(tmp_path, {"one": Synthetic([0.5, 0.6])}, stages=stages, checkpoint_every=EVERY).run()
    _write_exams(tmp_path, "one", "reload_at_a_good_time")
    trainer = CurriculumTrainer(tmp_path, {"one": Synthetic([0.5, 0.6])}, stages=stages, checkpoint_every=EVERY)
    trainer._resume()
    assert trainer.exams == _expected("one")
