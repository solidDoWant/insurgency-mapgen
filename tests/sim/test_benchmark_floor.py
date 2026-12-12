"""A gating rule against a degenerate scripted benchmark is flagged and fails."""

from mapgen.sim.curriculum import BENCHMARK_CEILING, BENCHMARK_FLOOR, ExamRule, StageMetric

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
