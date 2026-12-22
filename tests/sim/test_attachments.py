"""What a drawn gun's attachments do to the tables level 0 plays, compared with the TUG 3.9 theater's fractions as the
engine applies them (static reads of `CINSWeapon::CreateRecoil`, `GetSpreadMod`, `GetReloadSpeedModifier`,
`GetBoltSpeedModifier` and the draw and holster modifiers). The numbers here are typed from the theater, not read from
the simulator's table."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0draw, level0recoil, level0weapons
from mapgen.sim import weapon_stats as ws
from mapgen.sim.jaxguns import GunTables, gun_tables, switch_seconds

DOC = ws.load()
ONE = jnp.ones(len(level0draw.FACTOR_NAMES), jnp.float32)


def _rows(weapon: str, upgrade: str) -> tuple[int, int]:
    """The catalogue rows of the bare weapon and of the weapon with the upgrade, as level 0 draws them."""
    forms = list(zip(level0weapons.catalogue_weapons(), level0weapons.catalogue_upgrades(), strict=True))
    return forms.index((weapon, ())), forms.index((weapon, (upgrade,)))


@pytest.mark.parametrize(
    ("weapon", "upgrade", "vertical", "lateral", "spread"),
    [
        ("weapon_m4a1", "underbarrel_foregrip_sec1", 0.70, 0.85, 1.0),
        ("weapon_m4a1", "barrel_heavybarrel", 0.80, 0.70, 1.0),
        ("weapon_akm", "stock_akstock", 0.80, 0.50, 1.0),
        ("weapon_m500", "shotgun_choke_full", 1.0, 1.0, 0.55),
        ("weapon_m500", "shotgun_choke_improved", 1.0, 1.0, 0.85),
    ],
)
def test_a_drawn_gun_kicks_and_spreads_by_the_fractions_of_its_attachment(
    weapon: str, upgrade: str, vertical: float, lateral: float, spread: float
) -> None:
    bare, fitted = (level0weapons.episode_recoil(i, ONE) for i in _rows(weapon, upgrade))
    np.testing.assert_allclose(fitted.vertical, np.asarray(bare.vertical) * vertical, rtol=1e-5)
    np.testing.assert_allclose(fitted.lateral, np.asarray(bare.lateral) * lateral, rtol=1e-5)
    np.testing.assert_allclose(fitted.spread, float(bare.spread) * spread, rtol=1e-5)
    # The aim punch keeps its own range: the fractions scale the kick of the view.
    np.testing.assert_allclose(fitted.aim_punch, bare.aim_punch, rtol=1e-6)


def test_a_burst_climbs_less_with_a_foregrip_by_the_lateral_key() -> None:
    # The same burst with the same random draws. The theater sets recoil_lateral_frac 0.70 and recoil_vertical_frac 0.85
    # on this grip, and the engine gives the first to the climb and the second to the sideways kick.
    turned = []
    for row in _rows("weapon_m4a1", "underbarrel_foregrip_sec1"):
        table = level0weapons.episode_recoil(row, ONE)
        state = jax.tree.map(lambda a: a[0], level0recoil.initial(1))
        total = jnp.zeros(2)
        for step in range(5):
            state, kick = level0recoil.after_shots(table, state, jnp.int32(1), jax.random.key(step), 0.1)
            total = total + kick
        turned.append(np.asarray(total))
    bare, fitted = turned
    assert fitted[1] == pytest.approx(0.70 * bare[1], rel=1e-4)
    assert fitted[0] == pytest.approx(0.85 * bare[0], rel=1e-4)


# The time from the shot to the cocking step (the theater's fire_cycle) and the bolt speed of the perk.
@pytest.mark.parametrize(
    ("weapon", "upgrade", "fired", "rate"),
    [("weapon_m500", "perk_fast_pump_action", 0.1, 1.4), ("weapon_m40a1", "perk_fast_bolt_action", 0.2, 1.6)],
)
def test_a_fast_action_shortens_only_the_cocking_step(weapon: str, upgrade: str, fired: float, rate: float) -> None:
    bare, fitted = (float(level0weapons.episode_guns(i, ONE).cycle[0]) for i in _rows(weapon, upgrade))
    assert fitted == pytest.approx(fired + (bare - fired) / rate, rel=1e-4)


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
