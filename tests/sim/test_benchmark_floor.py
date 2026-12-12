"""A gating rule against a degenerate scripted benchmark is flagged and fails."""

from mapgen.sim.curriculum import (
    BENCHMARK_CEILING,
    BENCHMARK_FLOOR,
    FLAWED_BENCHMARK_MARGIN,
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


def test_a_flawed_benchmark_fails_in_rank_margin_and_rule_results_alike() -> None:
    stage = _stage()
    flawed, sound = _full(0.9, 0.01), _full(0.9, 0.5)
    assert stage.benchmark_flaws(flawed)
    assert not stage.benchmark_flaws(sound)
    assert stage.margin(flawed, None) == FLAWED_BENCHMARK_MARGIN
    assert (stage.rank(flawed, None) or 0.0) < 0.0 <= (stage.rank(sound, None) or -1.0)
    (flawed_rule,) = stage.rule_results(flawed, None)
    (sound_rule,) = stage.rule_results(sound, None)
    assert flawed_rule["ok"] is False
    assert flawed_rule["flaw"]
    assert sound_rule["ok"] is True
    assert sound_rule["flaw"] is None


def test_rank_and_margin_agree_on_a_flawed_benchmark_with_no_policy_value() -> None:
    stage = _stage()
    exam = {"holdout": {"policy": {}, "scripted": {"hit_rate": 0.01}, "spread": {}}}
    assert stage.benchmark_flaws(exam)
    assert stage.margin(exam, None) == FLAWED_BENCHMARK_MARGIN
    rank = stage.rank(exam, None)
    assert rank is not None
    assert rank < 0.0
