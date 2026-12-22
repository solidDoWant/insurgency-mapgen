"""The Geballte Ladung in the parity guard (see `test_parity_guard.py` and `parity_cases_bundle.py`)."""

from __future__ import annotations

from typing import Any

import pytest

from mapgen.sim.explosive_use import BUNDLE
from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim import parity_cases_bundle
from tests.sim import parity_squads as squads
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_bundle.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_it_goes_off_a_second_later_than_a_frag_and_hurts_more() -> None:
    frag, bundle = (squads.of("level1")[name] for name in ("frag", "bundle"))
    assert bundle.went_off() == frag.went_off() + 10.0
    assert (bundle.lost()[[squads.MATE, squads.FOE]] > frag.lost()[[squads.MATE, squads.FOE]]).all()
    assert bundle.lost()[squads.THROWER] > 0.0


def test_a_level_2_whose_bundle_does_less_damage_fails_the_case(monkeypatch: pytest.MonkeyPatch) -> None:
    guard._reference("bundle")
    setup = JaxExplosives.setup

    def weaker(self: Any, batch: Any) -> Any:
        own = setup(self, batch)
        self._damage = self._damage.at[BUNDLE].multiply(0.9)
        return own

    monkeypatch.setattr(JaxExplosives, "setup", weaker)
    # Level 2 is built anew with the fault, and once more for the tests after this one.
    built = (squads.level2, squads._env_level2)
    for cached in built:
        cached.cache_clear()
    try:
        with pytest.raises(AssertionError, match="bundle: level1"):
            guard.check("bundle", "level2")
    finally:
        for cached in built:
            cached.cache_clear()
