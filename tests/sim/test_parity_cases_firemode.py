"""The fire mode in the parity guard (see `test_parity_guard.py` and `parity_cases_firemode.py`)."""

from __future__ import annotations

import collections

import pytest

from mapgen.sim import jaxbatch, jaxguns
from tests.sim import parity_cases_firemode
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_firemode.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


@pytest.mark.parametrize("level", ["level0", "level1"])
def test_a_level_that_ignores_the_order_gives_another_number(level: str, monkeypatch: pytest.MonkeyPatch) -> None:
    right = parity_cases_firemode.fire_mode_order("level0")
    # The change to automatic fire keeps the gun quiet for more than half a second.
    assert right // 100 % 100 > 5
    # Level 1 keeps its compiled steps for later batches: the fault needs its own, and must not stay behind in them.
    monkeypatch.setattr(jaxbatch, "_steps", collections.OrderedDict())
    monkeypatch.setattr(jaxguns, "ordered_mode", lambda t, burst, semi: t.start_mode)
    ignored = parity_cases_firemode.fire_mode_order(level)
    assert ignored // 100 % 100 <= 1
    assert ignored != right
