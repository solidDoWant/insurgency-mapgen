"""The sounds of the parity guard (see `test_parity_guard.py` and `parity_cases_sounds.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from mapgen.sim import fireperception, stepperception
from mapgen.sim.movement import SPRINT_SPEED
from tests.sim import parity_cases_sounds as sounds
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(sounds.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_a_step_is_heard_down_to_its_gain_and_a_walker_never() -> None:
    walk, *others = np.asarray(guard._reference("step_heard"))
    assert walk == 0.0
    for speed, last in zip(sounds.GAITS[1:], others, strict=True):
        near, far = fireperception.gunshot_gain(stepperception.STEP_DB, np.asarray([last, last + 20.0]))
        share = speed / SPRINT_SPEED
        assert near * share >= stepperception.STEP_GAIN > far * share


def test_a_round_is_heard_inside_200_units() -> None:
    assert guard._reference("round_passes") == 195.0


def test_a_level_with_other_ranges_fails_the_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    for rule in sounds.RULES:
        guard._reference(rule)
    monkeypatch.setattr(fireperception, "PASS_DISTANCE", 150.0)
    monkeypatch.setattr(stepperception, "STEP_GAIN", 0.2)
    for rule in sounds.RULES:
        with pytest.raises(AssertionError, match=f"{rule}: level1"):
            guard.check(rule, "level2")
