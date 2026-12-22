"""The rules about what is fitted to a gun and about suppression, compared between the levels (see
`test_parity_guard.py`)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jaxsuppression, level0hook, level0weapons, weapon_stats
from tests.sim import parity_cases_engine as engine
from tests.sim import parity_squads as squads
from tests.sim import parity_world as world
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(engine.RULES))
def test_a_level_plays_the_rule_as_level_0_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_the_scenes_show_what_is_fitted() -> None:
    """The theater's fractions of the grip, and a choke that brings clearly more pellets on the target."""
    assert engine.grip_shares("level0") == pytest.approx(np.array([0.85, 0.70]), abs=0.002)
    bare = engine.shell_damage(engine.CHOKE_CASE._replace(upgrades=()), "level0").mean()
    assert engine.shell_damage(engine.CHOKE_CASE, "level0").mean() > 1.3 * bare > 0.0


@pytest.fixture
def level_1_ignores_what_is_fitted(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The guns that level 1 builds have the values of the bare weapon. Level 0 keeps its catalogue."""
    level0weapons.catalogue()

    def bare(doc: Any, configured: Any) -> dict[str, Any]:
        return {**doc["weapons"][configured.weapon]["values"], **configured.mods}

    caches = (level0hook._recoil_of, world.views_level1)
    for cache in caches:
        cache.cache_clear()
    with monkeypatch.context() as patch:
        patch.setattr(weapon_stats, "fitted_values", bare)
        yield
    for cache in caches:
        cache.cache_clear()


@pytest.mark.parametrize("rule", engine.FITTED)
@pytest.mark.usefixtures("level_1_ignores_what_is_fitted")
def test_the_case_fails_when_level_1_ignores_what_is_fitted(rule: str) -> None:
    with pytest.raises(AssertionError, match=rule):
        guard.check(rule, "level1")


@pytest.fixture(scope="module")
def level_2_has_no_hold_and_no_blasts() -> Iterator[None]:
    """At level 2 suppression falls from the first tick on, and a blast gives none. Level 1 has played before."""
    squads.level1()
    real, caches = jaxsuppression.step, (squads._env_level2, squads.level2)

    def step(level: Any, hold: Any, rise: Any, dt: float, blast: Any = None) -> tuple[Any, Any]:
        del blast
        return real(level, jnp.zeros_like(hold), rise, dt)

    for cache in caches:
        cache.cache_clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(jaxsuppression, "step", step)
        yield
    for cache in caches:
        cache.cache_clear()


@pytest.mark.parametrize("rule", engine.SUPPRESSION)
@pytest.mark.usefixtures("level_2_has_no_hold_and_no_blasts")
def test_the_case_fails_when_level_2_plays_another_suppression(rule: str) -> None:
    with pytest.raises(AssertionError):
        guard.check(rule, "level2")
