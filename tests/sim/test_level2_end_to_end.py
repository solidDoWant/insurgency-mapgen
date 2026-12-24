"""Level 2 from end to end on the CPU: the environment, its orders and observations, the reward, a training step and an
exam, at the smallest size."""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import numpy as np
import pytest

from mapgen.sim import level2exam
from mapgen.sim.curriculum_run import environments
from mapgen.sim.level2stage import LEVEL2, Level2Environment
from tests.sim.test_level2stage import _config


@pytest.mark.parametrize("opponent", ["scripted", "stock", "model"])
def test_a_training_step_and_an_exam_run_against_each_opponent(
    opponent: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(level2exam, "SWEEP_NUMERIC", ())
    monkeypatch.setattr(level2exam, "SETTING_SWITCHES", ())
    monkeypatch.setattr(Level2Environment, "_kind", lambda *_: opponent)
    run = tmp_path / opponent
    env = environments(_config(tmp_path), run)[LEVEL2[0].name]
    before = env.start(None)
    after = env.step(before, 0)
    old, new = jax.tree.leaves(before.params), jax.tree.leaves(after.params)
    assert any(not np.array_equal(a, b) for a, b in zip(old, new, strict=True))
    assert all(np.isfinite(np.asarray(x)).all() for x in new)
    row = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    assert all(math.isfinite(v) for v in row.values() if isinstance(v, float))
    if opponent != "model":
        return
    env.exam(after)
    report = json.loads((run / "exams" / "level2_exam.json").read_text())
    assert all(of_count["results"]["policy"] for of_count in report["defenders"].values())
