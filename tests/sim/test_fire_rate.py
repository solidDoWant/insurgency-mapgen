"""The learner's fire rate in sight, and the alert for a stage whose learner has stopped firing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.curriculum import (
    CURRICULUM,
    FIRE_RATE_ALERT_SHARE,
    ExamRule,
    StageDeclaration,
    StageMetric,
    fires_too_little,
)
from mapgen.sim.curriculum_trainer import EXAM_KEY_PREFIX, CurriculumTrainer
from mapgen.sim.features import CurriculumStage
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, StepInfo, rollout, scores, scripted_policy, sight_scores


def _never_fire(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_policy(obs, key)._replace(fire=jnp.zeros(obs.time.shape[0], jnp.bool_))


def _exam(policy: float, scripted: float) -> dict[str, Any]:
    return {
        split: {"policy": {"fire_rate": policy}, "scripted": {"fire_rate": scripted}}
        for split in ("training", "holdout")
    }


def test_fire_rate_is_the_rounds_fired_in_sight_per_second_of_sight() -> None:
    # Two episodes of four steps at 0.5 s: 3 of the 4 counted steps in sight of episode 0 and 2 of episode 1.
    # Rounds fired in sight: 2 + 3 (a round fired out of sight or before the counted steps is not counted).
    yes, no = True, False
    in_sight = np.array([[yes, yes], [yes, yes], [no, no], [yes, no]])
    counted = np.array([[no, yes], [yes, yes], [yes, yes], [yes, yes]])
    fired = np.array([[9.0, 1.0], [2.0, 0.0], [7.0, 7.0], [0.0, 0.0]])
    info = StepInfo(
        path_error=np.zeros((4, 2)),
        hit=np.zeros((4, 2), bool),
        counted=counted,
        reached=None,
        fell=None,
        exposed=None,
        map_id=None,
        style=None,
        in_sight=in_sight,
        fired=fired,
    )
    # Steps in sight and counted: (1,0) (1,1) (3,0) (0,1) -> 4 steps = 2.0 s; rounds 2 + 0 + 0 + 1 = 3.
    assert sight_scores(info, 0.5)["fire_rate"] == pytest.approx(3 / 2.0)


def test_exam_scores_tell_a_policy_that_never_fires_from_the_scripted_shooter() -> None:
    config = Level0Config(batch=16, episode_seconds=6.0, guns="full")
    rates = {}
    for name, policy in (("silent", _never_fire), ("scripted", scripted_policy)):
        rates[name] = scores(rollout(jax.random.key(3), config, policy), config.dt)["fire_rate"]
    assert rates["silent"] == 0.0
    assert rates["scripted"] > 0.0
    assert fires_too_little(_exam(rates["silent"], rates["scripted"])) is True
    assert fires_too_little(_exam(rates["scripted"], rates["scripted"])) is False


def test_the_alert_threshold_is_a_share_of_the_scripted_rate_and_exactly_the_share_is_fine() -> None:
    assert FIRE_RATE_ALERT_SHARE == 0.25
    assert fires_too_little(_exam(0.25, 1.0)) is False
    assert fires_too_little(_exam(0.249, 1.0)) is True
    assert fires_too_little(_exam(0.4, 1.0), 0.5) is True


def test_no_alert_without_rates_to_compare() -> None:
    assert fires_too_little({}) is None
    assert fires_too_little(_exam(0.0, 0.0)) is None


class _Shooter:
    """A stage whose exam reports `rate` as the policy's fire rate against a scripted rate of 4."""

    def __init__(self, rate: float, wander: bool = False) -> None:
        self.rate = rate
        self.wander = wander

    def start(self, checkpoint: bytes | None) -> Any:
        return 0

    def step(self, state: Any, step: int) -> Any:
        return state + 1

    def save(self, state: Any) -> bytes:
        return json.dumps(state).encode()

    def exam(self, state: Any) -> dict[str, Any]:
        split = {
            "policy": {"score": 1.0, "fire_rate": self.rate * (1 + state) if self.wander else self.rate},
            "scripted": {"score": 0.5, "fire_rate": 4.0},
            "spread": {"score": 0.0},
        }
        return {"training": split, "holdout": split}


def _stage() -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage("shoot"),
        0,
        (StageMetric("score", "Score", "higher"),),
        (ExamRule("score", "value", 0.5),),
        ("position",),
        step_cap=4,
    )


def _run(folder: Path, rate: float, share: float | None = None) -> dict[str, Any]:
    share = FIRE_RATE_ALERT_SHARE if share is None else share
    CurriculumTrainer(
        folder,
        {"shoot": _Shooter(rate)},
        stages=(_stage(),),
        checkpoint_every=2,
        log_every=2,
        fire_rate_alert_share=share,
    ).run()
    document = json.loads((folder / "exams.json").read_text())
    stages = json.loads((folder / "stages.json").read_text())
    return {"exams": document["exams"], "passed": stages["stages"]["shoot"]["passed"]}


def test_a_stage_that_stops_firing_is_marked_and_warned_and_still_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    silent = _run(tmp_path / "silent", 0.5)  # 0.5 is under a quarter of 4
    capsys_out = capsys.readouterr().err
    assert "warning" in capsys_out
    assert "shoot" in capsys_out
    fine = _run(tmp_path / "fine", 1.0)  # exactly a quarter
    assert "warning" not in capsys.readouterr().err
    assert silent["exams"]
    assert all(e["fires_too_little"] is True for e in silent["exams"])
    assert all(e["fires_too_little"] is False for e in fine["exams"])
    assert silent["passed"] == fine["passed"] is True


def test_the_alert_share_is_a_run_setting(tmp_path: Path) -> None:
    exams = _run(tmp_path, 1.0, share=0.5)
    assert all(e["fires_too_little"] is True for e in exams["exams"])


def test_the_fire_rate_is_logged_in_the_metrics_lines(tmp_path: Path) -> None:
    _run(tmp_path, 0.5)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert rows
    assert {row[EXAM_KEY_PREFIX + "fire_rate"] for row in rows} == {0.5}


def test_a_wandering_fire_rate_does_not_change_when_the_stage_plateaus(tmp_path: Path) -> None:
    results = []
    for name, wander in (("steady", False), ("wandering", True)):
        stage = StageDeclaration(
            CurriculumStage("shoot"),
            0,
            (StageMetric("score", "Score", "higher"),),
            (ExamRule("score", "value", 0.5),),
            ("position",),
            plateau_window=3,
            step_cap=40,
        )
        folder = tmp_path / name
        CurriculumTrainer(folder, {"shoot": _Shooter(2.0, wander)}, stages=(stage,), checkpoint_every=2).run()
        entry = json.loads((folder / "stages.json").read_text())["stages"]["shoot"]
        results.append((entry["checkpoints"], entry["plateaued"], entry["result"]))
    assert results[0] == results[1]
    assert results[0][1] is True
    assert len(results[0][0]) < 20  # it ended on the plateau, not at the cap


def test_same_inputs_give_the_same_bytes(tmp_path: Path) -> None:
    for name in ("a", "b"):
        _run(tmp_path / name, 0.5)
    for name in ("exams.json", "metrics.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_no_curriculum_stage_declares_the_fire_rate() -> None:
    # A declared metric feeds the plateau check; the fire rate is an alert only.
    assert all(metric.key != "fire_rate" for stage in CURRICULUM for metric in stage.metrics)
