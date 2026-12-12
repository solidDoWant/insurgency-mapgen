"""A gating rule against a degenerate scripted benchmark is flagged and judged against the floor or ceiling."""

import pytest

from mapgen.sim.curriculum import (
    BENCHMARK_CEILING,
    BENCHMARK_FLOOR,
    LEVEL0_STAGE,
    ExamRule,
    StageDeclaration,
    StageMetric,
)
from mapgen.sim.features import CurriculumStage

METRICS = {
    "hit_rate": StageMetric("hit_rate", "Hit rate", "higher"),
    "fall_rate": StageMetric("fall_rate", "Fall rate", "lower"),
    "time": StageMetric("time", "Time", "lower"),
}


def _exam(**scripted: float) -> dict[str, dict[str, dict[str, float]]]:
    return {"holdout": {"policy": {}, "scripted": scripted}}


def test_a_higher_rule_is_flagged_below_the_floor_and_not_at_it() -> None:
    rule = ExamRule("hit_rate", "scripted", 0.0)
    assert rule.benchmark_flaw(METRICS, _exam(hit_rate=BENCHMARK_FLOOR - 0.01))
    assert rule.benchmark_flaw(METRICS, _exam(hit_rate=BENCHMARK_FLOOR)) is None


def test_a_lower_rule_is_flagged_above_the_ceiling_and_not_at_it() -> None:
    rule = ExamRule("fall_rate", "scripted", 0.0)
    assert rule.benchmark_flaw(METRICS, _exam(fall_rate=BENCHMARK_CEILING + 0.01))
    assert rule.benchmark_flaw(METRICS, _exam(fall_rate=BENCHMARK_CEILING)) is None
    assert rule.benchmark_flaw(METRICS, _exam(fall_rate=0.0)) is None  # never falling is a fine benchmark


def test_a_non_rate_metric_is_never_flagged() -> None:
    assert ExamRule("time", "scripted", 0.0).benchmark_flaw(METRICS, _exam(time=0.0)) is None


def _stage() -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage(name="s", features=LEVEL0_STAGE.features),
        0,
        (StageMetric("hit_rate", "Hit rate", "higher"),),
        (ExamRule("hit_rate", "scripted", 0.0),),
        (),
    )


def _full(policy: float, scripted: float) -> dict[str, dict[str, dict[str, float]]]:
    return {"holdout": {"policy": {"hit_rate": policy}, "scripted": {"hit_rate": scripted}, "spread": {}}}


def _lower_stage() -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage(name="s", features=LEVEL0_STAGE.features),
        0,
        (StageMetric("fall_rate", "Fall rate", "lower"),),
        (ExamRule("fall_rate", "scripted", 0.0),),
        (),
    )


def _lower(policy: float, scripted: float) -> dict[str, dict[str, dict[str, float]]]:
    return {"holdout": {"policy": {"fall_rate": policy}, "scripted": {"fall_rate": scripted}, "spread": {}}}


def test_a_higher_rule_with_a_flawed_benchmark_is_judged_against_the_floor() -> None:
    stage = _stage()
    clears, short = _full(BENCHMARK_FLOOR + 0.01, 0.01), _full(BENCHMARK_FLOOR - 0.01, 0.01)
    assert stage.benchmark_flaws(clears)
    assert stage.passes(clears, None)
    assert not stage.passes(short, None)
    assert stage.margin(clears, None) == pytest.approx(0.01)
    assert stage.margin(short, None) == pytest.approx(-0.01)
    (ok_rule,) = stage.rule_results(clears, None)
    (bad_rule,) = stage.rule_results(short, None)
    assert ok_rule["ok"] is True
    assert ok_rule["flaw"]
    assert bad_rule["ok"] is False
    assert bad_rule["flaw"]
    assert (stage.rank(clears, None) or 0.0) > 0.0 > (stage.rank(short, None) or 0.0)


def test_a_lower_rule_with_a_flawed_benchmark_is_judged_against_the_ceiling() -> None:
    stage = _lower_stage()
    clears, short = _lower(BENCHMARK_CEILING - 0.01, 0.99), _lower(BENCHMARK_CEILING + 0.01, 0.99)
    assert stage.benchmark_flaws(clears)
    assert stage.passes(clears, None)
    assert not stage.passes(short, None)
    assert stage.margin(clears, None) == pytest.approx(0.01)
    assert stage.margin(short, None) == pytest.approx(-0.01)
    (ok_rule,) = stage.rule_results(clears, None)
    assert ok_rule["ok"] is True
    assert ok_rule["flaw"]


def test_a_sound_benchmark_is_used_as_it_is() -> None:
    stage = _stage()
    assert stage.margin(_full(0.9, 0.5), None) == pytest.approx(0.4)
    assert not stage.benchmark_flaws(_full(0.9, 0.5))


def test_a_flawed_benchmark_with_no_policy_value_has_no_margin() -> None:
    stage = _stage()
    exam = {"holdout": {"policy": {}, "scripted": {"hit_rate": 0.01}, "spread": {}}}
    assert stage.benchmark_flaws(exam)
    assert stage.margin(exam, None) is None
    assert stage.rank(exam, None) is None


def test_a_flawed_benchmark_is_strict_even_with_a_wide_band() -> None:
    stage = StageDeclaration(
        CurriculumStage(name="s", features=LEVEL0_STAGE.features),
        0,
        (StageMetric("hit_rate", "Hit rate", "higher"),),
        (ExamRule("hit_rate", "scripted", 0.0, count_key="episodes"),),
        (),
    )
    exam = {
        "holdout": {
            "policy": {"hit_rate": BENCHMARK_FLOOR - 0.01, "episodes": 20.0},
            "scripted": {"hit_rate": 0.01},
            "spread": {"hit_rate": 0.2},
        }
    }
    (result,) = stage.rule_results(exam, None)
    assert result["tie"] is False
    assert result["ok"] is False
    assert not stage.passes(exam, None)


def test_the_rule_result_records_the_reference_used() -> None:
    stage = _stage()
    (flawed,) = stage.rule_results(_full(0.9, 0.01), None)
    (sound,) = stage.rule_results(_full(0.9, 0.5), None)
    assert flawed["reference"] == BENCHMARK_FLOOR
    assert flawed["benchmark"] == 0.01
    assert sound["reference"] == 0.5
    (ceiling,) = _lower_stage().rule_results(_lower(0.5, 0.99), None)
    assert ceiling["reference"] == BENCHMARK_CEILING
