"""The resumable sweep driver on a tiny fake stage (CPU, seconds, no wall-clock assertions)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim.curriculum import ExamRule, StageDeclaration, StageMetric
from mapgen.sim.features import CurriculumStage
from mapgen.sim.sweep import SweepError
from mapgen.sim.sweep_driver import (
    PAUSE_NAME,
    STATUS_NAME,
    SweepConfig,
    SweepDriver,
    choose_parallel,
    in_window,
    pause,
)

STAGE = "tiny"
BASE = {"checkpoint_every": 2, "log_every": 1}
NO_GPU = {"state": "unknown", "memory_used_mb": None, "memory_total_mb": None, "utilisation": None}


@dataclass
class Tiny:
    """A stage whose score depends on the seed, the learning rate and the steps; `hook` runs at each step."""

    seed: int
    rate: float
    hook: Any = None

    def start(self, checkpoint: bytes | None) -> Any:
        if checkpoint is None:
            return {"hash": f"seed-{self.seed}", "steps": 0}
        return json.loads(checkpoint)

    def step(self, state: Any, step: int) -> Any:
        if self.hook is not None:
            self.hook(step)
        digest = hashlib.sha256(f"{state['hash']}:{step}".encode()).hexdigest()
        return {"hash": digest, "steps": state["steps"] + 1}

    def save(self, state: Any) -> bytes:
        return json.dumps(state, sort_keys=True).encode()

    def exam(self, state: Any) -> dict[str, Any]:
        noise = int(state["hash"][:4], 16) / 65535 * 0.1
        split = {
            "policy": {"score": min(1.0, state["steps"] * self.rate * 5 + noise)},
            "scripted": {"score": 0.5},
            "spread": {"score": 0.0},
        }
        return {"training": split, "holdout": split}


def _declaration() -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage(STAGE),
        0,
        (StageMetric("score", "Score", "higher"),),
        (ExamRule("score", "value", 0.5),),
        ("position",),
        plateau_window=3,
        step_cap=8,
    )


def _driver(folder: Path, hook: Any = None, **extra: Any) -> SweepDriver:
    config = SweepConfig(stage=STAGE, base=BASE, trials=6, startup_trials=3, **extra)
    return SweepDriver(
        folder,
        config,
        make_environments=lambda settings, _d: {STAGE: Tiny(settings.seed, settings.learning_rate, hook)},
        declaration=_declaration(),
        gpu=lambda: dict(NO_GPU),
        poll_seconds=0.01,
    )


def _table(folder: Path) -> list[tuple[int, str, Any, Any]]:
    status = json.loads((folder / STATUS_NAME).read_text())
    return [(t["number"], t["status"], t["settings"], t["score"]) for t in status["trials"]]


def test_a_sweep_runs_every_trial_once_and_writes_the_status(tmp_path: Path) -> None:
    assert _driver(tmp_path / "s").run() is True
    status = json.loads((tmp_path / "s" / STATUS_NAME).read_text())
    assert status["schema_version"] == 1
    assert status["stage"] == STAGE
    assert [t["number"] for t in status["trials"]] == list(range(6))
    assert {t["status"] for t in status["trials"]} <= {"done", "pruned"}
    assert status["gpu"]["state"] == "unknown"
    assert status["best"] is not None
    first = status["trials"][0]
    assert first["run"] == "trials/trial-0000"
    assert first["seeds"] == [1, 2, 3]
    assert (tmp_path / "s" / first["run"] / "seed-1" / "exams.json").exists()


def test_the_same_seed_gives_the_same_study(tmp_path: Path) -> None:
    _driver(tmp_path / "a").run()
    _driver(tmp_path / "b").run()
    assert _table(tmp_path / "a") == _table(tmp_path / "b")
    _driver(tmp_path / "c", sampler_seed=9).run()
    assert [t[2] for t in _table(tmp_path / "c")] != [t[2] for t in _table(tmp_path / "a")]


def test_a_sweep_stopped_mid_trial_resumes_to_the_result_of_an_unstopped_sweep(tmp_path: Path) -> None:
    _driver(tmp_path / "whole").run()
    stopper: list[SweepDriver] = []
    calls = {"n": 0}

    def hook(step: int) -> None:
        calls["n"] += 1
        if calls["n"] == 9:  # inside the second trial
            stopper[0].stop.set()

    first = _driver(tmp_path / "split", hook)
    stopper.append(first)
    assert first.run() is False
    midway = json.loads((tmp_path / "split" / STATUS_NAME).read_text())
    assert [t["status"] for t in midway["trials"]].count("running") >= 1
    assert len(midway["trials"]) < 6
    assert _driver(tmp_path / "split").run() is True
    assert _table(tmp_path / "split") == _table(tmp_path / "whole")
    numbers = [t[0] for t in _table(tmp_path / "split")]
    assert numbers == sorted(set(numbers)) == list(range(6))
    folders = sorted(p.name for p in (tmp_path / "split" / "trials").iterdir())
    assert folders == [f"trial-{n:04d}" for n in range(6)]


def test_a_pause_stops_trials_at_a_checkpoint_and_starts_none(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    calls = {"n": 0}

    def hook(step: int) -> None:
        calls["n"] += 1
        if calls["n"] == 3:
            pause(folder)

    driver = _driver(folder, hook)
    assert driver.run() is False
    assert driver.stopped_because == "pause file"
    table = _table(folder)
    assert [row[1] for row in table] == ["running"]
    steps = calls["n"]
    # Nothing started afterwards, and a paused sweep that runs again stays paused.
    again = _driver(folder)
    assert again.run() is False
    assert len(_table(folder)) == 1
    assert (folder / PAUSE_NAME).exists()
    assert steps >= 3
    (folder / PAUSE_NAME).unlink()
    assert _driver(folder).run() is True
    assert len(_table(folder)) == 6


def test_a_start_with_other_settings_is_refused(tmp_path: Path) -> None:
    _driver(tmp_path / "s").run()
    with pytest.raises(SweepError, match="differs"):
        _driver(tmp_path / "s", seeds=(4, 5, 6))


def test_trials_run_at_once_and_still_finish(tmp_path: Path) -> None:
    assert _driver(tmp_path / "s", parallel=2).run() is True
    assert len(_table(tmp_path / "s")) == 6
    assert all(row[1] in ("done", "pruned") for row in _table(tmp_path / "s"))


def test_the_largest_parallel_count_under_the_slowdown_limit_is_chosen() -> None:
    assert choose_parallel({1: 10.0, 2: 12.0, 3: 14.9, 4: 15.0}) == 3
    assert choose_parallel({1: 10.0, 2: 15.1}) == 1
    assert choose_parallel({2: 10.0}) == 1


def test_the_time_window_may_span_midnight() -> None:
    window = ("18:00", "23:00")
    assert in_window(window, datetime(2026, 1, 1, 18, 0))
    assert not in_window(window, datetime(2026, 1, 1, 23, 0))
    assert not in_window(window, datetime(2026, 1, 1, 17, 59))
    overnight = ("22:00", "06:00")
    assert in_window(overnight, datetime(2026, 1, 1, 3, 0))
    assert not in_window(overnight, datetime(2026, 1, 1, 12, 0))
    assert not in_window(None, datetime(2026, 1, 1, 12, 0))
