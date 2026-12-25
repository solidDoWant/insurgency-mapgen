"""The sweep space file and the trial runner, on a tiny fake stage (CPU, seconds)."""

from __future__ import annotations

import hashlib
import json
import os
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import pytest
from optuna.distributions import CategoricalDistribution

from mapgen.sim import level0env, trainer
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
from mapgen.sim.trainer import TrainConfig, Trainer, TrainerError, stage_reward_weights, strip_human_limits

pytestmark = pytest.mark.slow_bench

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
    config = json.loads(strip_human_limits((tmp_path / "t" / "config.yaml").read_text()))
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
                TrainConfig.model_validate({setting.key: value})  # raises when the value is illegal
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
    assert set(rewards) <= {"goal", "time", "fall", "hit"}
    assert {"goal", "time"} <= set(rewards)
    assert rewards["goal"].low is not None
    assert rewards["hit"].high is not None
    assert rewards["goal"].low >= rewards["hit"].high
    # The move-and-shoot stage pays both, a hit several times over, and its goal weight is the config's.
    walking = settings_for(load_space(), "level0-3-move-and-shoot")
    hit = next(s for s in walking.values() if s.target == "reward" and s.key == "hit")
    assert hit.high is not None
    config = TrainConfig(reward_hit=hit.high)
    weights = stage_reward_weights(config, "level0-3-move-and-shoot")
    assert weights["goal"] > weights["hit"]


def test_exam_and_physics_settings_are_not_in_the_space() -> None:
    space = load_space()
    forbidden = {"exam_seed", "episode_seconds", "reach_radius", "region_maps", "corpus"}
    assert not forbidden & {s.key for s in space.values()}


def test_distributions_cover_the_settings_of_a_stage() -> None:
    movement = distributions(load_space(), "level0-1-movement")
    aim = distributions(load_space(), "level0-2-aim")
    assert "reward_hit" in aim
    assert "reward_hit" not in movement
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
        trial_config({}, space, "level0-1-movement", {"reward_hit": 1.0}, 1)


def _movement_trainer(folder: Path, **weights: Any) -> Any:
    config = TrainConfig(hidden=8, rollout_episodes=4, episode_seconds=1.0, stage="movement", **weights)
    folder.mkdir()
    return Trainer(folder, config)


def _scripted_return(trainer: Any) -> float:
    played = level0env.rollout(jax.random.key(0), trainer.env, level0env.scripted_policy)
    return float(played.rewards.sum())


def test_the_stage_reward_uses_the_configured_weights(tmp_path: Path) -> None:
    default = _movement_trainer(tmp_path / "a")
    heavy = _movement_trainer(tmp_path / "b", reward_time=0.9, reward_fall=4.0, reward_goal=9.0)
    assert dict(default.env.reward_weights) == {"path_error": 0.0, "hit": 0.0, "goal": 5.0, "time": 0.5, "fall": 20.0}
    assert dict(heavy.env.reward_weights) == {"path_error": 0.0, "hit": 0.0, "goal": 9.0, "time": 0.9, "fall": 4.0}
    assert _scripted_return(default) != _scripted_return(heavy)


def test_the_hit_weight_reaches_the_reward_of_the_shooting_stages(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    trainer = Trainer(tmp_path / "a", TrainConfig(hidden=8, rollout_episodes=4, reward_hit=1.5))
    assert trainer.env.reward_weights["hit"] == 1.5


def test_default_reward_config_keeps_todays_weights() -> None:
    config = TrainConfig()
    assert (
        config.reward_goal,
        config.reward_fall,
        config.reward_time,
        config.reward_hit,
    ) == (
        5.0,
        20.0,
        0.5,
        1.0,
    )


def test_a_trial_with_a_reward_weight_runs_and_writes_it_to_its_config(tmp_path: Path) -> None:
    seen: list[TrainConfig] = []

    def make(config: TrainConfig, _dir: Path) -> Any:
        seen.append(config)
        return {STAGE: Tiny(config.seed)}

    space = {
        **load_space(),
        "reward_goal": load_space()["reward_goal"].__class__("reward_goal", "reward", "float", None, "goal", 2.0, 10.0),
    }
    run_trial(
        tmp_path / "t",
        stage=STAGE,
        base=BASE,
        values={"reward_goal": 7.5},
        seed=1,
        space=space,
        make_environments=make,
        declaration=_declaration(),
    )
    assert seen[0].reward_goal == 7.5
    assert json.loads(strip_human_limits((tmp_path / "t" / "config.yaml").read_text()))["reward_goal"] == 7.5


@pytest.mark.parametrize("name", ["exam_episodes", "checkpoint_every", "plateau_window"])
def test_a_space_that_tunes_how_a_trial_is_measured_is_refused(tmp_path: Path, name: str) -> None:
    path = tmp_path / "space.yaml"
    path.write_text(f"schema: 1\nsettings:\n  {name}: {{target: config, kind: int, low: 2, high: 8, stages: all}}\n")
    with pytest.raises(SweepError, match=name):
        load_space(path)


def test_the_shipped_space_leaves_measurement_to_the_base_config() -> None:
    assert not {"exam_episodes", "checkpoint_every", "plateau_window"} & set(load_space())


def test_only_the_movement_stage_leaves_the_target_out(tmp_path: Path) -> None:
    movement = _movement_trainer(tmp_path / "m")
    (tmp_path / "a").mkdir()
    aim = Trainer(tmp_path / "a", TrainConfig(hidden=8, rollout_episodes=4, episode_seconds=1.0))
    assert movement.env.with_target is False
    assert aim.env.with_target is True


def test_the_space_offers_the_network_shape_and_entropy_choices_in_every_stage() -> None:
    space = load_space()
    assert space["activation"].values == ("tanh", "silu")
    assert space["layer_norm"].values == (False, True)
    assert space["depth"].values == (2, 3)
    assert space["hidden"].values == (64, 128, 256)
    assert space["entropy_coef"].values == (0.0, 0.001, 0.01)
    for name in ("activation", "layer_norm", "depth", "hidden", "entropy_coef"):
        assert space[name].stages is None
        assert space[name].kind == "choice"


def test_a_real_trial_compiles_nothing_after_its_first_checkpoint(tmp_path: Path) -> None:
    base = {
        "hidden": 16,
        "ppo_iterations": 6,
        "rollout_episodes": 4,
        "exam_episodes": 8,
        "episode_seconds": 2.0,
        "checkpoint_every": 2,
        "log_every": 1,
        "continue_after_cap": True,
    }
    stage = "level0-1-movement"
    run_trial(tmp_path, stage=stage, base=base, values={"entropy_coef": 0.001}, seed=1, space=load_space())
    timing = [json.loads(line) for line in (tmp_path / "timing.jsonl").read_text().splitlines()]
    # The first checkpoint compiles the PPO loop and the exam; the checkpoints after it reuse them.
    first = base["checkpoint_every"]
    assert any(t.get("compiled", {}).get("jit(_jit_ppo_steps)") for t in timing if t.get("step", 0) <= first)
    assert max(t["step"] for t in timing if "step" in t) > first + 2, "the trial ran past its first checkpoint"
    again = {t["step"]: sorted(t["compiled"]) for t in timing if t.get("step", 0) > first and t.get("compiles")}
    assert again == {}


def test_a_trial_is_refused_when_the_human_limits_switch_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trainer, "HUMAN_TURN", True)
    monkeypatch.setattr(trainer, "HUMAN_AIM", True)
    _run(tmp_path / "t", 1, stop_after_checkpoints=1)
    run = json.loads((tmp_path / "t" / "run.json").read_text())
    assert run["human_limits"]["on"] is True
    assert (tmp_path / "t" / "config.yaml").read_text().endswith("# MAPGEN_HUMAN_LIMITS=all\n")
    monkeypatch.setattr(trainer, "HUMAN_TURN", False)
    monkeypatch.setattr(trainer, "HUMAN_AIM", False)
    with pytest.raises(TrainerError, match="cannot mix"):
        _run(tmp_path / "t", 1)
