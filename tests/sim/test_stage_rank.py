"""The rank of an exam: the number that picks the best checkpoint and scores a sweep trial."""

from __future__ import annotations

import math
from typing import Any
from unittest import mock

from mapgen.sim.curriculum import ExamRule, StageDeclaration, StageMetric
from mapgen.sim.curriculum_trainer import best_exam
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.sweep_driver import _rank

METRICS = (
    StageMetric("error", "Error", "lower", " units"),
    StageMetric("falls", "Falls", "lower"),
)


def _decl(main_metric: str | None = None, rules: tuple[ExamRule, ...] | None = None) -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage(name="t", features=mock.Mock(spec=Features)),
        0,
        METRICS,
        rules or (ExamRule("error", "scripted", 0.0), ExamRule("falls", "scripted", 0.0)),
        (),
        main_metric=main_metric,
    )


def _r(decl: StageDeclaration, exam: dict[str, Any], warm: dict[str, Any]) -> float:
    value = decl.rank(exam, warm)
    assert value is not None
    return value


def _exam(error: float, falls: float, scripted_error: float = 10.0) -> dict[str, Any]:
    return {
        "holdout": {
            "policy": {"error": error, "falls": falls},
            "scripted": {"error": scripted_error, "falls": 0.0},
            "spread": {},
        }
    }


def test_passed_exams_with_a_tied_rule_rank_by_the_measured_distance() -> None:
    decl = _decl()
    worse = _exam(9.0, 0.0)
    better = _exam(4.0, 0.0)
    assert _r(decl, better, worse) > _r(decl, worse, worse) > 0


def test_failed_exam_ranks_below_every_passed_exam() -> None:
    decl = _decl()
    failed = _exam(12.0, 0.0)
    assert _r(decl, failed, failed) < 0
    assert _r(decl, failed, failed) < _r(decl, _exam(9.9, 0.0), failed)
    assert _r(decl, _exam(13.0, 0.0), failed) < _r(decl, failed, failed)


def test_failing_a_true_or_false_rule_fails_the_exam() -> None:
    decl = _decl()
    assert _r(decl, _exam(4.0, 0.5), _exam(4.0, 0.0)) < 0


def test_exam_with_only_tied_rules_ranks_by_the_main_metric_above_failed_ones() -> None:
    decl = _decl(main_metric="error")
    slow, fast = _exam(10.0, 0.0), _exam(-50.0, 0.0)
    assert _r(decl, slow, slow) > 0
    assert _r(decl, _exam(10.0, 0.0), slow) == _r(decl, slow, slow)
    low_error = StageDeclaration(decl.stage, 0, METRICS, (ExamRule("falls", "scripted", 0.0),), (), main_metric="error")
    assert _r(low_error, _exam(3.0, 0.0), slow) > _r(low_error, _exam(8.0, 0.0), slow) > 0
    assert math.isfinite(_r(low_error, fast, slow))


def test_best_exam_picks_the_larger_distance_not_the_first_pass() -> None:
    decl = _decl()
    exams = [_exam(9.0, 0.0), _exam(2.0, 0.0), _exam(6.0, 0.0)]
    assert best_exam(decl, exams) is exams[1]


def test_sweep_trial_rank_follows_the_same_order(tmp_path: Any) -> None:
    decl = _decl()
    exams = [_exam(9.0, 0.0), _exam(5.0, 0.0)]
    assert _rank(decl, exams) == _r(decl, exams[1], exams[0]) > 0
    assert _rank(decl, [_exam(12.0, 0.0)]) < _rank(decl, exams)


def test_failed_exams_rank_by_the_main_metric_when_the_stage_has_one() -> None:
    decl = _decl(main_metric="error")
    first = _exam(12.0, 0.9)  # fails by a small margin on one rule
    later = _exam(11.0, 0.0, scripted_error=2.0)  # better main metric, fails by a far larger margin
    assert _r(decl, first, first) < 0
    assert _r(decl, later, first) < 0
    assert _r(decl, later, first) > _r(decl, first, first)
    assert _r(decl, _exam(9.0, 0.0), first) > _r(decl, later, first)


def test_best_exam_of_a_stage_that_never_passes_is_the_best_main_metric() -> None:
    decl = _decl(main_metric="error")
    exams = [_exam(12.0, 0.9), _exam(11.5, 0.0, scripted_error=2.0), _exam(11.0, 0.0, scripted_error=2.0)]
    assert best_exam(decl, exams) is exams[2]


def _held(main: float, spread: float = 0.01) -> dict[str, Any]:
    return {
        "holdout": {
            "policy": {"error": main, "falls": 0.0},
            "scripted": {"error": 10.0, "falls": 0.0},
            "spread": {"error": spread},
        }
    }


def test_stage_passes_when_its_warm_start_met_every_rule_and_it_holds_level() -> None:
    decl = _decl(main_metric="error")
    warm = _held(5.0)
    assert decl.passes(_held(5.0), warm)
    assert decl.passes(_held(5.005), warm)
    assert decl.not_passed_reason(_held(5.0), warm) is None


def test_stage_falling_below_a_warm_start_that_met_every_rule_does_not_pass() -> None:
    decl = _decl(main_metric="error")
    warm = _held(5.0)
    worse = _held(5.5)
    assert not decl.passes(worse, warm)
    reason = decl.not_passed_reason(worse, warm)
    assert reason is not None
    assert "fell below the warm start" in reason


def test_stage_whose_warm_start_failed_a_rule_still_has_to_beat_it() -> None:
    decl = _decl(main_metric="error")
    warm = _held(12.0)
    assert decl.passes(_held(5.0), warm)
    assert not decl.passes(_held(11.99), _held(12.0))
    assert not decl.learned_or_kept(_held(12.0), warm)


def test_stage_meeting_every_rule_does_not_pass_without_gain_when_its_warm_start_failed_one() -> None:
    decl = _decl(main_metric="error")
    warm = _held(5.0)
    warm["holdout"]["policy"]["falls"] = 1.0
    assert decl.meets_rules(_held(5.0), warm)
    assert not decl.passes(_held(5.0), warm)
    reason = decl.not_passed_reason(_held(5.0), warm)
    assert reason is not None
    assert "did not beat the warm start" in reason


def test_a_warm_start_failing_a_rule_at_one_urgency_did_not_meet_every_rule() -> None:
    decl = _decl(main_metric="error")
    warm = _held(5.0)
    warm["urgencies"] = {"high": _held(12.0)}
    assert not decl.warm_start_met_rules(warm)
    assert decl.warm_start_met_rules(_held(5.0))
