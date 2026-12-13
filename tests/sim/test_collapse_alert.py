"""A stage whose main metric falls below its warm start on two exams in a row raises the collapse alert."""

from __future__ import annotations

from typing import Any

import pytest

from mapgen.sim.curriculum import LEVEL0_AIM, below_warm_start

MAIN = LEVEL0_AIM.main_metric
assert MAIN is not None


def _exam(main: float, fire: float = 10.0) -> dict[str, Any]:
    return {
        "holdout": {
            "policy": {MAIN: main, "fire_rate": fire},
            "scripted": {"fire_rate": 10.0},
        }
    }


def test_two_exams_below_the_warm_start_are_a_collapse() -> None:
    reasons = below_warm_start(LEVEL0_AIM, [_exam(0.5), _exam(0.2), _exam(0.1)])
    assert len(reasons) == 1
    assert reasons[0].startswith(str(MAIN))


def test_one_exam_below_the_warm_start_is_not_yet_a_collapse() -> None:
    assert below_warm_start(LEVEL0_AIM, [_exam(0.5), _exam(0.6), _exam(0.1)]) == []


def test_an_exam_above_the_warm_start_after_a_dip_is_not_a_collapse() -> None:
    assert below_warm_start(LEVEL0_AIM, [_exam(0.5), _exam(0.1), _exam(0.7)]) == []


def test_the_warm_start_exam_alone_is_never_a_collapse() -> None:
    assert below_warm_start(LEVEL0_AIM, [_exam(0.5), _exam(0.1)]) == []


def test_a_policy_that_stopped_firing_is_a_collapse_even_with_a_better_main_metric() -> None:
    exams = [_exam(0.5), _exam(0.6, fire=1.0), _exam(0.6, fire=1.0)]
    reasons = below_warm_start(LEVEL0_AIM, exams)
    assert len(reasons) == 1
    assert "fire rate" in reasons[0]


@pytest.mark.parametrize("fire", [2.5, 2.6])
def test_a_fire_rate_at_the_alert_share_is_not_a_collapse(fire: float) -> None:
    # The alert share is 25% of the scripted 10 rounds a second: 2.5 is not below it.
    assert below_warm_start(LEVEL0_AIM, [_exam(0.5), _exam(0.6, fire), _exam(0.6, fire)]) == []
