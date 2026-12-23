"""One training iteration and the exam of level 2 over learned lower levels, as `mapgen sim train` runs them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import level2env
from mapgen.sim.curriculum_run import environments
from mapgen.sim.level1pin import Level0Spec
from mapgen.sim.level2stage import LEVEL2, Level2Environment
from mapgen.sim.trainer import TrainerError
from tests.sim.lower_levels import level0_checkpoint, level1_checkpoint
from tests.sim.test_level2stage import _config, _small_exams  # noqa: F401 - the fixture keeps the exam small


def _named(spec: Level0Spec) -> dict[str, str]:
    return {"path": str(spec.path), "sha256": str(spec.sha256)}


@pytest.fixture(scope="module")
def lower(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("lower")
    level0 = level0_checkpoint(root)
    return {"level1": _named(level1_checkpoint(root, level0=level0)), "level0": _named(level0)}


def test_a_level_2_run_trains_and_takes_its_exam_over_learned_levels(
    tmp_path: Path, lower: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[tuple[bool, bool]] = []
    real = level2env.Level2Env._level1

    def watch(self: Any, *args: Any, **kwargs: Any) -> Any:
        built.append((self.config.opponent_commanded, self.config.stock_defenders))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(level2env.Level2Env, "_level1", watch)
    stage = environments(_config(tmp_path, level2={**lower, "choose_kits": False}), tmp_path / "run")[LEVEL2[0].name]
    assert isinstance(stage, Level2Environment)
    begin = stage.start(None)
    before = stage.save(begin)
    after = stage.step(begin, 0)
    assert stage.save(after) != before
    trained = len(built)
    assert trained > 0  # the rollouts played the learned level 1
    report = stage.exam(after)
    assert all(np.isfinite(v) for v in report.values() if isinstance(v, float))
    assert len(built) > trained  # and so did the exam
    # Both sides play the lower levels, unless the defenders are the stock bots.
    assert all(commanded or stock for commanded, stock in built[trained:])


def test_a_run_over_learned_levels_that_asks_for_chosen_kits_stops_at_the_start(
    tmp_path: Path, lower: dict[str, Any]
) -> None:
    with pytest.raises(TrainerError, match="choose_kits: false"):
        environments(_config(tmp_path, level2=lower), tmp_path / "run")
