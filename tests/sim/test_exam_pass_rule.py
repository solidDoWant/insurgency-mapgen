"""A rule passes for a learner not significantly worse than the reference; a stage advances on two passing exams."""

from typing import Any

import pytest

from mapgen.sim.curriculum import LEVEL0_STAGE, ExamRule, StageDeclaration, StageMetric
from mapgen.sim.curriculum_trainer import _two_passes
from mapgen.sim.features import CurriculumStage


def _stage(rules: int = 1, resolution: float | None = None) -> StageDeclaration:
    keys = [f"reach_rate_{i}" for i in range(rules)]
    return StageDeclaration(
        CurriculumStage(name="s", features=LEVEL0_STAGE.features),
        0,
        tuple(StageMetric(k, k, "higher") for k in keys),
        tuple(ExamRule(k, "scripted", 0.0, count_key="episodes", resolution=resolution) for k in keys),
        (),
    )


def _exam(stage: StageDeclaration, policy: float, scripted: float, count: int, **extra: object) -> dict[str, Any]:
    keys = [m.key for m in stage.metrics]
    return {
        "step": 1,
        "holdout": {
            "policy": {**{k: round(policy, 4) for k in keys}, "episodes": float(count)},
            "scripted": dict.fromkeys(keys, scripted),
            "spread": {},
            **{k: v for k, v in extra.items() if k == "se"},
        },
    }


@pytest.mark.parametrize(("rules", "z"), [(16, 2.73), (3, 2.13)])
def test_z_follows_the_number_of_rules(rules: int, z: float) -> None:
    assert _stage(rules).z == pytest.approx(z, abs=0.01)


@pytest.mark.parametrize("misses", [1, 2])
def test_few_misses_against_a_perfect_reference_are_not_measured(misses: int) -> None:
    stage = _stage()
    exam = _exam(stage, (77 - misses) / 77, 1.0, 77)
    (result,) = stage.rule_results(exam, None)
    assert result["status"] == "not_measured"
    assert stage.not_measured(exam) == ["reach_rate_0"]


def test_many_misses_against_a_perfect_reference_fail() -> None:
    stage = _stage()
    exam = _exam(stage, 60 / 77, 1.0, 77)
    (result,) = stage.rule_results(exam, None)
    assert result["status"] == "measured"
    assert result["ok"] is False


def test_a_shortfall_under_the_resolution_passes() -> None:
    stage = _stage()
    exam = _exam(stage, 0.995, 1.0, 1000)
    (result,) = stage.rule_results(exam, None)
    assert result["ok"] is True


def test_a_declared_resolution_widens_the_pass_band() -> None:
    exam_stage = _stage(resolution=0.05)
    exam = _exam(exam_stage, 0.96, 1.0, 1000)
    (result,) = exam_stage.rule_results(exam, None)
    assert result["ok"] is True
    narrow = _stage(resolution=0.001)
    (result,) = narrow.rule_results(_exam(narrow, 0.96, 1.0, 1000), None)
    assert result["ok"] is False


def test_a_given_paired_error_replaces_the_binomial_one() -> None:
    stage = _stage()
    # 3 points short over 100 episodes: inside the binomial noise, but a tight paired error calls it real.
    loose = _exam(stage, 0.97, 1.0, 100)
    assert stage.rule_results(loose, None)[0]["status"] == "not_measured"
    tight = _exam(stage, 0.97, 1.0, 100, se={"reach_rate_0": 0.005})
    assert stage.rule_results(tight, None)[0]["ok"] is False


def test_an_undecided_required_rule_keeps_the_stage_from_passing() -> None:
    stage = _stage()
    stage = StageDeclaration(
        stage.stage,
        0,
        stage.metrics,
        tuple(ExamRule(r.metric, "scripted", 0.0, count_key="episodes", required=True) for r in stage.rules),
        (),
    )
    exam = _exam(stage, 76 / 77, 1.0, 77)
    assert stage.unmeasured_required(exam) == ["reach_rate_0"]
    assert not stage.passes(exam, exam)


def _passing(stage: StageDeclaration, step: int, seed: int | None) -> dict[str, Any]:
    exam = _exam(stage, 1.0, 1.0, 100)
    exam["step"] = step
    exam["exam_seed"] = seed
    return exam


def test_a_stage_advances_only_on_two_passing_exams_with_different_seeds() -> None:
    stage = _stage()
    failing = _exam(stage, 0.2, 1.0, 100)
    failing["step"] = 2
    first, second = _passing(stage, 1, 7), _passing(stage, 3, 1007)
    assert _two_passes(stage, [first]) is None
    assert _two_passes(stage, [first, failing]) is None
    assert _two_passes(stage, [failing, first]) is None
    assert _two_passes(stage, [first, second]) == (1, 3)
    assert _two_passes(stage, [first, _passing(stage, 3, 7)]) is None


def test_an_undecided_rule_that_is_not_required_does_not_block_the_pass() -> None:
    stage = _stage()
    exam = _exam(stage, 76 / 77, 1.0, 77)
    assert stage.rule_results(exam, None)[0]["status"] == "not_measured"
    assert stage.unmeasured_required(exam) == []
