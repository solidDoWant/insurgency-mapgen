"""The spawn protection in the parity guard (see `test_parity_guard.py` and `parity_cases_protection.py`)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mapgen.sim import level1env
from mapgen.sim.jaxprotection import JaxSpawnProtection
from mapgen.sim.settings import OWNER_SERVER, GameSettings
from tests.sim import parity_cases_protection
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_protection.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_the_protection_lasts_as_long_as_the_server_says() -> None:
    held = OWNER_SERVER.spawn_protect_time - OWNER_SERVER.preround_time
    step = float(parity_cases_protection.TIMES[1] - parity_cases_protection.TIMES[0])
    assert guard._reference("spawn_protection") == pytest.approx(held, abs=step)


def test_a_level_that_forgets_the_freeze_before_the_round_gives_another_time(monkeypatch: pytest.MonkeyPatch) -> None:
    def without_freeze(settings: GameSettings) -> JaxSpawnProtection:
        return JaxSpawnProtection(replace(settings, preround_time=0.0))

    level2 = parity_cases_protection.spawn_protection("level2")
    monkeypatch.setattr(level1env, "JaxSpawnProtection", without_freeze)
    assert parity_cases_protection.spawn_protection("level1") > level2 + 0.8 * OWNER_SERVER.preround_time
