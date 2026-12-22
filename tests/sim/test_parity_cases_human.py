"""The reaction and kit rules of the parity guard (see `test_parity_guard.py`).

Each case also has to notice a level that breaks its rule."""

from __future__ import annotations

from typing import Any

import pytest

from mapgen.sim import kit_table, live_classes
from tests.sim import parity_cases_human as kits
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(kits.RULES))
def test_a_level_plays_the_rule_as_the_level_below_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_a_level_1_with_another_reaction_time_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    guard._reference("reaction_time")  # level 0 plays the time as it is
    monkeypatch.setattr(kits, "MIN_REACTION", 0.4)
    with pytest.raises(AssertionError, match="reaction_time: level0"):
        guard.check("reaction_time", "level1")


@pytest.fixture
def other_level_2(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Level 1 is built with the rules as they are, then level 2 anew with the changes of the test."""
    built, build = kits._dealt("level1"), kits._dealt.__wrapped__
    monkeypatch.setattr(kits, "_dealt", lambda level: built if level == "level1" else build(level))
    return monkeypatch


def test_a_level_2_without_the_limit_of_supply_points_is_noticed(other_level_2: pytest.MonkeyPatch) -> None:
    plan: Any = kit_table.plan
    other_level_2.setattr(kit_table, "plan", lambda *args, **kw: plan(*args, **(kw | {"budget": 120})))
    with pytest.raises(AssertionError, match="level2 deals a kit for"):
        guard.check("kit_supply_points", "level2")


def test_a_level_2_where_every_class_buys_everything_is_noticed(other_level_2: pytest.MonkeyPatch) -> None:
    other_level_2.setattr(live_classes, "may_buy", lambda *_: True)
    with pytest.raises(AssertionError, match=r"level2: .* buys"):
        guard.check("kit_class_access", "level2")
