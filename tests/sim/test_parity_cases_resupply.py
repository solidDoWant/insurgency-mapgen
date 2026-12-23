"""The weapon cache and the resupply in the parity guard (see `test_parity_guard.py` and `parity_cases_resupply.py`)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from mapgen.sim import jaxbatch, jaxresupply
from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim import parity_cases_resupply as cases
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(cases.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


@pytest.fixture(scope="module")
def level_2_plays_other_rules() -> Iterator[None]:
    """At level 2 a frag does 2% more (with 5% it would kill the thrower), the long delay
    is 1 s shorter, and a life must be 1 s older to be healed. Level 1 has played before."""
    cases.play("level1")
    make = cases._env_level2

    def changed() -> Any:
        env = make()
        for hook in env.batch.hooks:
            if isinstance(hook, JaxExplosives):
                hook._damage = hook._damage * 1.02
            if isinstance(hook, jaxresupply.JaxResupply):
                # The delay's base and maximum.
                hook._times = hook._times.at[:2].add(-1.0)
        return env

    real = cases.play("level2")
    cases.play.cache_clear()
    jaxbatch.clear_loop_cache()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cases, "_env_level2", changed)
        patch.setattr(jaxresupply, "HEALTH_AFTER", jaxresupply.HEALTH_AFTER + 1.0)
        planted = cases.play("level2")
    assert (planted.cache != real.cache).any(), "the planted fault changes nothing"
    yield
    cases.play.cache_clear()
    jaxbatch.clear_loop_cache()


@pytest.mark.parametrize("rule", cases.RULES)
@pytest.mark.usefixtures("level_2_plays_other_rules")
def test_the_case_fails_when_level_2_plays_another_rule(rule: str) -> None:
    with pytest.raises(AssertionError, match=rule):
        guard.check(rule, "level2")
