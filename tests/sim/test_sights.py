"""The raised sights of each weapon (`mapgen.sim.sights`), with the values of the theater."""

from __future__ import annotations

import pytest

from mapgen.sim import sights
from mapgen.sim.weapon_stats import bot_recoil


@pytest.mark.parametrize(
    ("weapon", "up", "down", "kick"),
    [
        ("weapon_m4a1", 0.25, 0.2, 0.6),
        ("weapon_m249", 0.4, 0.2, 0.6 * 0.8),
        ("weapon_mk46", 0.3, 0.2, 0.6 * 0.6),
        ("weapon_mg42", 0.45, 0.4, 1.5 * 0.5),
        ("weapon_m1918bar", 0.35, 0.3, 1.0),
        ("weapon_m45seriespistol", 0.1, 0.1, 0.8),
    ],
)
def test_the_sights_of_a_weapon_are_the_theaters(weapon: str, up: float, down: float, kick: float) -> None:
    assert sights.of(weapon) == pytest.approx((True, up, down, kick))


def test_a_grenade_has_no_sights() -> None:
    assert sights.of("weapon_m67") == sights.NO_SIGHTS


@pytest.mark.parametrize(("weapon", "kick"), [("weapon_aks74u", 0.6), ("weapon_m249", 0.48), ("weapon_m1918bar", 1.0)])
def test_a_stock_bots_kick_has_the_factor_of_its_weapons_sights(weapon: str, kick: float) -> None:
    assert float(bot_recoil(weapon).sights) == pytest.approx(kick)
