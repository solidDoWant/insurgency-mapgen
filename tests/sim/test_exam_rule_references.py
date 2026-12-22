"""The level-0 rules compare with the scripted controller, and a rate rule needs enough episodes."""

from __future__ import annotations

from typing import Any

import pytest

from mapgen.sim.curriculum import (
    LEVEL0,
    LEVEL0_AIM,
    LEVEL0_MOVEMENT,
    LEVEL0_STATIC_FIRE,
    MIN_RATE_EPISODES,
    ExamRule,
    movement_stage,
)
from mapgen.sim.trainer import TrainConfig


def _exam(policy: float, scripted: float, extra: dict[str, float] | None = None) -> dict[str, Any]:
    return {
        "training": {"policy": {"return": policy}, "scripted": {"return": scripted}},
        "holdout": {"policy": dict(extra or {}), "scripted": {}},
    }


# Every rule that passes or fails a stage by a comparison with the scripted controller.
COMPARED = [(s, r) for s in LEVEL0 for r in s.rules if r.reference == "scripted" and r.gate and not r.unused]
EACH_RULE = pytest.mark.parametrize(("stage", "rule"), COMPARED, ids=[f"{s.name}/{r.metric}" for s, r in COMPARED])


def _comparison(stage: Any, rule: ExamRule, short: float) -> dict[str, Any]:
    """An exam with enough episodes in which the learner is `short` steps worse than the scripted bot in `rule`. A step
    is far more than the smallest difference that matters."""
    share = "rate" in rule.metric or rule.metric.startswith("success")
    good, step = (0.5, 0.2) if share else (100.0, 10.0 * max(rule.resolution_of(), 1.0))
    worse = -1.0 if next(m for m in stage.metrics if m.key == rule.metric).better == "higher" else 1.0
    counts = {} if rule.count_key is None else {rule.count_key: 10_000.0}
    policy = {rule.metric: good + worse * step * short, **counts}
    return {rule.split: {"policy": policy, "scripted": {rule.metric: good}}}


def _verdict(stage: Any, rule: ExamRule, exam: dict[str, Any], warm: dict[str, Any]) -> dict[str, Any]:
    return next(
        r
        for r in stage.rule_results(exam, warm)
        if (r["metric"], r["split"]) == (rule.metric, rule.split) and r["gate"]
    )


def test_every_level0_stage_is_judged_against_the_scripted_bot() -> None:
    assert {s.name for s, _ in COMPARED} == {s.name for s in LEVEL0}


@EACH_RULE
def test_a_rule_fails_a_learner_between_the_warm_start_and_the_scripted_bot(stage: Any, rule: ExamRule) -> None:
    verdict = _verdict(stage, rule, _comparison(stage, rule, 1.0), _comparison(stage, rule, 2.0))
    assert verdict["status"] == "measured"
    assert verdict["achieved"] < 0
    assert not verdict["ok"]


@EACH_RULE
@pytest.mark.parametrize("short", [0.0, -1.0], ids=["as good", "better"])
def test_a_rule_passes_a_learner_as_good_as_the_scripted_bot(stage: Any, rule: ExamRule, short: float) -> None:
    verdict = _verdict(stage, rule, _comparison(stage, rule, short), _comparison(stage, rule, 2.0))
    assert verdict["status"] == "measured"
    assert verdict["achieved"] >= 0
    assert verdict["ok"]


def test_rate_rule_with_fewer_episodes_than_the_minimum_is_reported_as_too_few() -> None:
    rule = next(r for r in movement_stage().rules if r.metric == "reach_rate_flat")
    few = {"reach_rate_flat": 0.5, "episodes_flat": float(MIN_RATE_EPISODES - 1)}
    assert not rule.measured(_exam(0, 0, few))
    assert rule.measured(_exam(0, 0, {**few, "episodes_flat": float(MIN_RATE_EPISODES)}))
    results = LEVEL0_MOVEMENT.rule_results(_exam(0, 0, few), None)
    assert next(r for r in results if r["metric"] == "reach_rate_flat")["status"] == "not_measured"


def test_every_rule_judging_a_share_of_episodes_has_the_minimum() -> None:
    for stage in LEVEL0:
        for rule in stage.rules:
            if rule.unused or rule.reference == "value":
                continue
            if "rate" in rule.metric or rule.metric.startswith("success_") or rule.metric == "fire_on_target":
                assert rule.count_key is not None, (stage.name, rule.metric)
                assert rule.min_count >= MIN_RATE_EPISODES, (stage.name, rule.metric)
            # Whatever the name, a rule with a count of its own kind (not a 0/1 flag) needs the minimum.
            counts_episodes = rule.count_key is not None and rule.count_key.startswith(("episodes_", "fire_"))
            if counts_episodes and "health" not in rule.metric and not rule.metric.startswith(("error", "dwell")):
                assert rule.min_count >= MIN_RATE_EPISODES, (stage.name, rule.metric)


def test_the_default_exam_size_meets_the_rate_minimum() -> None:
    assert TrainConfig().exam_episodes >= MIN_RATE_EPISODES


def test_aim_kind_rule_is_not_judged_on_too_few_episodes() -> None:
    rule = next(r for r in LEVEL0_AIM.rules if r.metric == "health_removed_static")
    assert rule.count_key == "episodes_static"
    assert not rule.measured(_exam(0, 0, {"health_removed_static": 100.0, "episodes_static": 7.0}))


def test_a_tie_band_widens_with_the_binomial_interval() -> None:
    rule = next(r for r in LEVEL0_STATIC_FIRE.rules if r.metric == "kill_rate_close")
    by_key = {m.key: m for m in LEVEL0_STATIC_FIRE.metrics}
    exam = {
        "holdout": {
            "policy": {"kill_rate_close": 0.80, "episodes_close": 100.0},
            "scripted": {"kill_rate_close": 0.85},
            "spread": {},
        }
    }
    # 0.05 short: inside two standard errors at n = 100 (0.04 each), a tie.
    assert rule.assess(by_key, exam, None) == (0.0, True)
    exam["holdout"]["policy"]["kill_rate_close"] = 0.60
    achieved, tie = rule.assess(by_key, exam, None)
    assert not tie
    assert achieved is not None
    assert achieved < 0


PROCESS_METRICS = ("path_error", "fire_on_target", "bad_reload_seconds")


def test_process_rules_are_diagnostics_and_never_gate_a_stage() -> None:
    for stage in LEVEL0:
        for rule in stage.rules:
            if rule.unused:
                continue
            is_process = rule.metric in PROCESS_METRICS or rule.metric.startswith("exposed_seconds")
            assert rule.gate is not is_process, (stage.name, rule.metric)


def test_a_stage_passes_with_a_bad_path_error_when_the_outcomes_hold() -> None:
    stage = next(s for s in LEVEL0 if s.name == "level0-3-move-and-shoot")
    exam: dict[str, Any] = {split: {"policy": {}, "scripted": {}} for split in ("training", "holdout")}
    for rule in (r for s, r in COMPARED if s is stage):
        for who, values in _comparison(stage, rule, 0.0)[rule.split].items():
            exam[rule.split][who] |= values
    exam["holdout"]["policy"]["path_error"] = 99.0
    exam["holdout"]["scripted"]["path_error"] = 1.0
    margin = stage.margin(exam, None)
    assert margin is not None
    assert margin >= 0
