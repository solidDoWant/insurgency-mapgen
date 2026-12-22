"""The weapon cache's blast in the parity guard (see `test_parity_guard.py` and `parity_cases_cache.py`)."""

from __future__ import annotations

from typing import Any

import pytest

from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim import parity_cases_cache
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_cache.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_the_blast_comes_one_step_later_and_hurts_a_teammate_a_quarter_as_much() -> None:
    steps, thrower, mate, enemy, far = guard._reference("cache_blast")  # ty: ignore[not-iterable]
    assert steps == 1.0
    assert (thrower, far) == (0.0, 0.0)
    # The teammate stands 100 units from the cache and the enemy 180: 1000 damage that falls to 0 over 256 units.
    assert 100.0 < mate < 0.25 * 1000.0 * (1.0 - 100.0 / 256.0)
    assert 200.0 < enemy < 1000.0 * (1.0 - 180.0 / 256.0)


def test_a_level_2_whose_cache_goes_off_30_units_away_fails_the_case(monkeypatch: pytest.MonkeyPatch) -> None:
    guard._reference("cache_blast")
    setup = JaxExplosives.setup

    def moved(self: Any, batch: Any) -> Any:
        own = setup(self, batch)
        self._cache_at = self._cache_at.at[:, 0].add(30.0)
        return own

    monkeypatch.setattr(JaxExplosives, "setup", moved)
    with pytest.raises(AssertionError, match="cache_blast: level1"):
        guard.check("cache_blast", "level2")
