"""The recoil rule of the parity guard (see `test_parity_guard.py` and `parity_cases_recoil.py`)."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import jax.numpy as jnp
import pytest

from mapgen.sim import level0recoil
from mapgen.sim.jaxbatch import clear_loop_cache
from tests.sim import parity_cases_recoil
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_recoil.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_the_view_of_the_reference_does_not_come_back() -> None:
    assert guard._reference("view_return") == pytest.approx(0.0, abs=1e-3)


@pytest.fixture
def view_comes_back(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """The view of every bot comes back down by itself. The rule is compiled into the step, and worlds share a compiled
    step, so none from before is used and none of these is left."""
    guard._reference("view_return")
    rule = level0recoil.after_shots

    def back(table: Any, state: Any, shots: Any, *args: Any, **how: Any) -> tuple[Any, Any]:
        after, turned = rule(table, state, shots, *args, **how)
        return after, jnp.where(jnp.asarray(shots) == 0, turned - jnp.asarray([0.0, 0.1], jnp.float32), turned)

    with monkeypatch.context() as patch:
        patch.setattr(level0recoil, "after_shots", back)
        clear_loop_cache()
        yield
    clear_loop_cache()


@pytest.mark.usefixtures("view_comes_back")
def test_a_level_whose_view_comes_back_fails_the_case() -> None:
    with pytest.raises(AssertionError, match="view_return: level0"):
        guard.check("view_return", "level1")
