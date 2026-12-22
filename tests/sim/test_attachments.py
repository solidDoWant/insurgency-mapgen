"""What a drawn gun's attachments do to the tables level 0 plays, compared with the TUG 3.9 theater's fractions as the
engine applies them (static reads of `CINSWeapon::GetSpreadMod`, `GetReloadSpeedModifier`,
`GetBoltSpeedModifier` and the draw and holster modifiers). The numbers here are typed from the theater, not read from
the simulator's table."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0draw, level0weapons
from mapgen.sim import weapon_stats as ws
from mapgen.sim.guns import GUNS, Gun
from mapgen.sim.jaxguns import GunTables, gun_tables, switch_seconds

DOC = ws.load()
ONE = jnp.ones(len(level0draw.FACTOR_NAMES), jnp.float32)


def _rows(weapon: str, upgrade: str) -> tuple[int, int]:
    """The catalogue rows of the bare weapon and of the weapon with the upgrade, as level 0 draws them."""
    forms = list(zip(level0weapons.catalogue_weapons(), level0weapons.catalogue_upgrades(), strict=True))
    return forms.index((weapon, ())), forms.index((weapon, (upgrade,)))


def test_a_grip_a_barrel_and_a_stock_change_no_kick() -> None:
    # Measured with a puppet, bursts of 10 rounds of an m4a1: the climb with the foregrip is 0.98 (error 0.02) of the
    # bare gun's and with the aftermarket stock 1.00 (0.04), although the theater sets fractions of 0.50 to 0.85.
    doc = ws.load()
    for weapon, upgrade in (
        ("weapon_m4a1", "underbarrel_foregrip_sec1"),
        ("weapon_m4a1", "stock_aftermarketstock"),
        ("weapon_m4a1", "barrel_heavybarrel"),
    ):
        bare, fitted = (ws.fitted_values(doc, ws.configure(doc, weapon, u)) for u in ((), (upgrade,)))
        assert fitted == bare


@pytest.mark.parametrize(("upgrade", "spread"), [("shotgun_choke_full", 0.55), ("shotgun_choke_improved", 0.85)])
def test_a_choke_narrows_the_spread_of_a_drawn_gun_by_its_fraction(upgrade: str, spread: float) -> None:
    bare, fitted = (level0weapons.episode_recoil(i, ONE) for i in _rows("weapon_m500", upgrade))
    np.testing.assert_allclose(fitted.spread, float(bare.spread) * spread, rtol=1e-5)
    np.testing.assert_allclose(fitted.vertical, bare.vertical, rtol=1e-6)


@pytest.mark.parametrize(
    ("ability", "fitted"),
    [
        ("silencer", replace(GUNS["weapon_m4a1"], silenced=True)),
        ("flashlight", replace(GUNS["weapon_m4a1"], flashlight=True)),
        ("laser", replace(GUNS["weapon_m4a1"], laser=True)),
    ],
)
def test_the_kit_block_shows_an_accessory_of_the_played_gun(ability: str, fitted: Gun) -> None:
    doc, bare = ws.load(), GUNS["weapon_m4a1"]
    plain, shown = (ws.played_vector(doc, "weapon_m4a1", g, bullet_damage=True) for g in (bare, fitted))
    assert [n for n, a, b in zip(ws.LAYOUT, plain, shown, strict=True) if a != b] == [f"ability_{ability}"]
    column = ws.LAYOUT.index(f"ability_{ability}")
    assert (plain[column], shown[column]) == (0.0, 1.0)


# The time from the shot to the cocking step (the theater's fire_cycle) and the bolt speed of the perk.
@pytest.mark.parametrize(
    ("weapon", "upgrade", "fired", "rate"),
    [("weapon_m500", "perk_fast_pump_action", 0.1, 1.4), ("weapon_m40a1", "perk_fast_bolt_action", 0.2, 1.6)],
)
def test_a_fast_action_shortens_only_the_cocking_step(weapon: str, upgrade: str, fired: float, rate: float) -> None:
    bare, fitted = (float(level0weapons.episode_guns(i, ONE).cycle[0]) for i in _rows(weapon, upgrade))
    assert fitted == pytest.approx(fired + (bare - fired) / rate, rel=1e-4)


@pytest.mark.parametrize("upgrade", ["perk_fast_pump_action", "shotgun_choke_full"])
def test_a_fast_pump_and_a_full_choke_pump_as_fast_as_measured(upgrade: str) -> None:
    # Measured in game on the m590: 46 ticks of 1/64 s between two shots, with either of them.
    assert ws.gun(DOC, ws.configure(DOC, "weapon_m590", (upgrade,))).cycle == pytest.approx(46 / 64, abs=1 / 64)


def _table(weapon: str, *upgrades: str) -> GunTables:
    got: Any = gun_tables([ws.gun(DOC, ws.configure(DOC, weapon, upgrades))])
    return jax.tree.map(lambda a: jnp.asarray(a)[0], got)


def test_a_sling_speeds_up_both_halves_of_a_switch_in_both_directions() -> None:
    rifle, slung, pistol = (
        _table("weapon_m4a1"),
        _table("weapon_m4a1", "perk_tactical_sling"),
        _table("weapon_m9"),
    )
    off = jnp.asarray(False)
    for out, new, bare_out, bare_new in ((slung, pistol, rifle, pistol), (pistol, slung, pistol, rifle)):
        plain = float(switch_seconds(bare_out, bare_new, racked=off, racking=False))
        assert float(switch_seconds(out, new, racked=off, racking=False)) == pytest.approx(plain / 1.5, rel=1e-5)
