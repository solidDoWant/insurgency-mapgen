"""The level-0 return rule compares with the scripted controller, and a rate rule needs enough episodes."""

from __future__ import annotations

from typing import Any

import pytest

from mapgen.sim.curriculum import (
    LEVEL0,
    LEVEL0_AIM,
    LEVEL0_MOVEMENT,
    MIN_RATE_EPISODES,
    movement_stage,
)
from mapgen.sim.trainer import TrainConfig


def _exam(policy: float, scripted: float, extra: dict[str, float] | None = None) -> dict[str, Any]:
    return {
        "training": {"policy": {"return": policy}, "scripted": {"return": scripted}},
        "holdout": {"policy": dict(extra or {}), "scripted": {}},
    }


@pytest.mark.parametrize("stage", LEVEL0, ids=lambda s: s.name)
def test_return_rule_fails_a_learner_between_the_warm_start_and_the_scripted_bot(stage: Any) -> None:
    rule = next(r for r in stage.rules if r.metric == "return")
    by_key = {m.key: m for m in stage.metrics}
    warm = _exam(-59.2, -23.2)
    exam = _exam(-43.8, -23.2)
    achieved, _ = rule.assess(by_key, exam, warm)
    assert achieved is not None
    assert achieved < 0


@pytest.mark.parametrize("stage", LEVEL0, ids=lambda s: s.name)
def test_return_rule_passes_a_learner_as_good_as_the_scripted_bot(stage: Any) -> None:
    rule = next(r for r in stage.rules if r.metric == "return")
    by_key = {m.key: m for m in stage.metrics}
    achieved, _ = rule.assess(by_key, _exam(-20.0, -23.2), _exam(-59.2, -23.2))
    assert achieved is not None
    assert achieved >= 0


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
    rule = next(r for r in LEVEL0_AIM.rules if r.metric == "hit_rate_in_sight_static")
    assert not rule.measured(_exam(0, 0, {"hit_rate_in_sight_static": 1.0, "episodes_static": 7.0}))


def test_a_tie_band_widens_with_the_binomial_interval() -> None:
    rule = next(r for r in LEVEL0_AIM.rules if r.metric == "hit_rate_in_sight_static")
    by_key = {m.key: m for m in LEVEL0_AIM.metrics}
    exam = {
        "holdout": {
            "policy": {"hit_rate_in_sight_static": 0.80, "episodes_static": 100.0},
            "scripted": {"hit_rate_in_sight_static": 0.85},
            "spread": {},
        }
    }
    # 0.05 short: inside two standard errors at n = 100 (0.04 each), a tie.
    assert rule.assess(by_key, exam, None) == (0.0, True)
    exam["holdout"]["policy"]["hit_rate_in_sight_static"] = 0.60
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
            is_process = rule.metric in PROCESS_METRICS or rule.metric.startswith(
                ("exposed_seconds", "sight_after_hold")
            )
            assert rule.gate is not is_process, (stage.name, rule.metric)


def test_a_stage_passes_with_a_bad_path_error_when_the_outcomes_hold() -> None:
    exam = {
        "training": {"policy": {"return": 0.0}, "scripted": {"return": -5.0}},
        "holdout": {
            "policy": {"path_error": 99.0, "hit_rate_in_sight": 0.9, "episodes": 64.0},
            "scripted": {"path_error": 1.0, "hit_rate_in_sight": 0.5},
        },
    }
    stage = next(s for s in LEVEL0 if s.name == "level0-3-move-and-shoot")
    results = {r["metric"]: r for r in stage.rule_results(exam, None)}
    assert results["path_error"]["ok"] is False
    assert results["path_error"]["gate"] is False
    margin = stage.margin(exam, None)
    assert margin is not None
    assert margin >= 0
