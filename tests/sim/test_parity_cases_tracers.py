"""The tracer rule of the parity guard (see `test_parity_guard.py` and `parity_cases_tracers.py`)."""

from __future__ import annotations

from typing import Any

import pytest

from mapgen.sim import guns, jaxbatch, jaxguns
from tests.sim import parity_cases_tracers
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_tracers.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_the_lines_are_those_of_the_theater() -> None:
    every, last = guns.GUNS[parity_cases_tracers.GUN].tracer
    drawn = [int(n) for n in parity_cases_tracers.COUNTS if n % every == 0 or n <= last]
    assert guard._reference("tracer_line") // 1000 == sum(2 ** (n - 1) for n in drawn)


def test_a_level_that_counts_the_rounds_left_after_the_shot_fails_the_case(monkeypatch: pytest.MonkeyPatch) -> None:
    guard._reference("tracer_line")
    rule = jaxguns.draws_line

    def one_off(tracer: Any, left: Any, shots: Any) -> Any:
        return rule(tracer, left - 1, shots)

    monkeypatch.setattr(jaxbatch, "draws_line", one_off)
    with pytest.raises(AssertionError, match="tracer_line: level1"):
        guard.check("tracer_line", "level2")
