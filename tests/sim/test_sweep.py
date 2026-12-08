"""The sweep space file and the trial runner, on a tiny fake stage (CPU, seconds)."""

from __future__ import annotations

import hashlib
import json
import os
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from optuna.distributions import CategoricalDistribution

from mapgen.sim.curriculum import CURRICULUM, ExamRule, StageDeclaration, StageMetric
from mapgen.sim.features import CurriculumStage
from mapgen.sim.sweep import (
    SweepError,
    distributions,
    load_space,
    run_trial,
    settings_for,
    trial_config,
)
from mapgen.sim.trainer import TrainConfig

STAGE = "tiny"
BASE = {"checkpoint_every": 2, "log_every": 1}


@dataclass
class Tiny:
    """A stage whose state is a hash chain of its seed and the steps; its score climbs with the steps."""

    seed: int
    kill_at: int | None = None
    killed: bool = False

    def start(self, checkpoint: bytes | None) -> Any:
        if checkpoint is None:
            return {"hash": f"seed-{self.seed}", "steps": 0}
        return json.loads(checkpoint)

    def step(self, state: Any, step: int) -> Any:
        if self.kill_at == step and not self.killed:
            self.killed = True
            os.kill(os.getpid(), signal.SIGTERM)
        digest = hashlib.sha256(f"{state['hash']}:{step}".encode()).hexdigest()
        return {"hash": digest, "steps": state["steps"] + 1}

    def save(self, state: Any) -> bytes:
        return json.dumps(state, sort_keys=True).encode()

    def exam(self, state: Any) -> dict[str, Any]:
        split = {
            "policy": {"score": min(1.0, state["steps"] / 10)},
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
        step_cap=12,
    )


def _run(folder: Path, seed: int, **extra: Any) -> Any:
    kill = extra.pop("kill_at", None)
    return run_trial(
        folder,
        stage=STAGE,
        base=BASE,
        values={"entropy_coef": 0.01},
        seed=seed,
        space=load_space(),
        make_environments=lambda config, _dir: {STAGE: Tiny(config.seed, kill)},
        declaration=_declaration(),
        **extra,
    )


def _snapshot(folder: Path) -> dict[str, bytes]:
    skipped = {"run.json", "timing.jsonl"}
    return {
        str(p.relative_to(folder)): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name not in skipped
    }


def test_a_trial_gives_the_same_bytes_for_the_same_seed(tmp_path: Path) -> None:
    _run(tmp_path / "a", 3)
    _run(tmp_path / "b", 3)
    assert _snapshot(tmp_path / "a") == _snapshot(tmp_path / "b")
    _run(tmp_path / "c", 4)
    assert _snapshot(tmp_path / "c") != _snapshot(tmp_path / "a")


def test_a_trial_stopped_by_sigterm_resumes_to_the_bytes_of_an_unstopped_trial(tmp_path: Path) -> None:
    whole = _run(tmp_path / "whole", 5)
    first = _run(tmp_path / "split", 5, kill_at=5)
    assert first.stopped is not None
    assert "stopped" in first.stopped
    assert not (tmp_path / "split" / "checkpoints" / "step-00000012.msgpack").exists()
    finished = _run(tmp_path / "split", 5)
    assert finished.step == whole.step
    assert _snapshot(tmp_path / "split") == _snapshot(tmp_path / "whole")


def test_a_trial_runs_only_its_stage_from_the_given_checkpoint(tmp_path: Path) -> None:
    start = tmp_path / "step-00000040.msgpack"
    start.write_bytes(json.dumps({"hash": "given", "steps": 4}).encode())
    result = _run(tmp_path / "t", 1, checkpoint=start)
    stages = json.loads((tmp_path / "t" / "stages.json").read_text())
    assert list(stages["stages"]) == [STAGE]
    assert stages["stages"][STAGE]["starts_from_checkpoint"] == 40
    assert result.step > 40


def test_a_trial_keeps_its_config_and_refuses_a_different_one(tmp_path: Path) -> None:
    _run(tmp_path / "t", 1, stop_after_checkpoints=1)
    config = json.loads((tmp_path / "t" / "config.yaml").read_text())
    assert config["entropy_coef"] == 0.01
    assert config["seed"] == 1
    with pytest.raises(Exception, match="differs"):
        _run(tmp_path / "t", 2)


def test_every_range_is_inside_the_legal_values_of_its_setting() -> None:
    space = load_space()
    assert space
    for name, setting in space.items():
        if setting.target == "config":
            for value in setting.extremes():
                TrainConfig.model_validate({name: value})  # raises when the value is illegal
        elif setting.target == "stage":
            assert all(v >= 1 for v in setting.extremes())
        else:
            assert setting.low is not None, name
            assert setting.low > 0, name
        if setting.kind != "choice":
            assert setting.low is not None
            assert setting.high is not None
            assert setting.low <= setting.high
            if setting.log:
                assert setting.low > 0


def test_settings_name_real_stages_and_fields() -> None:
    names = {s.name for s in CURRICULUM}
    for setting in load_space().values():
        assert set(setting.stages or ()) <= names
        if setting.target == "config":
            assert setting.key in TrainConfig.model_fields
        if setting.target == "stage":
            assert setting.key in StageDeclaration.__dataclass_fields__


def test_reward_weights_keep_outcomes_only_and_the_goal_above_a_hit() -> None:
    rewards = {s.key: s for s in load_space().values() if s.target == "reward"}
    assert set(rewards) <= {"goal", "time", "fall", "path_error", "hit"}
    assert {"goal", "time"} <= set(rewards)
    assert rewards["goal"].low is not None
    assert rewards["hit"].high is not None
    assert rewards["goal"].low >= rewards["hit"].high


def test_exam_and_physics_settings_are_not_in_the_space() -> None:
    space = load_space()
    forbidden = {"exam_seed", "episode_seconds", "reach_radius", "region_maps", "corpus"}
    assert not forbidden & {s.key for s in space.values()}


def test_distributions_cover_the_settings_of_a_stage() -> None:
    movement = distributions(load_space(), "level0-1-movement")
    aim = distributions(load_space(), "level0-2-aim")
    assert "bc_steps" in movement
    assert "bc_steps" not in aim
    assert isinstance(movement["hidden"], CategoricalDistribution)
    assert set(settings_for(load_space(), "level0-2-aim")) == set(aim)


def test_a_value_outside_its_range_or_for_another_stage_is_refused() -> None:
    space = load_space()
    top = space["gamma"].high
    assert top is not None
    trial_config({}, space, "level0-2-aim", {"gamma": top}, 1)
    with pytest.raises(SweepError):
        trial_config({}, space, "level0-2-aim", {"gamma": top + 0.001}, 1)
    with pytest.raises(SweepError):
        trial_config({}, space, "level0-2-aim", {"bc_steps": 1000}, 1)
