"""What a drawn gun's attachments do to the tables level 0 plays, compared with the TUG 3.9 theater's fractions as the
engine applies them (static reads of `CINSWeapon::CreateRecoil`, `GetSpreadMod`, `GetReloadSpeedModifier`,
`GetBoltSpeedModifier` and the draw and holster modifiers). The numbers here are typed from the theater, not read from
the simulator's table."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0draw, level0recoil, level0weapons
from mapgen.sim import weapon_stats as ws
from mapgen.sim.guns import GUNS, Gun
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


@pytest.mark.parametrize(
    ("weapon", "upgrades", "level"),
    [
        ("weapon_m4a1", (), 94.0),
        ("weapon_m4a1", ("barrel_silencer_sec1",), 90.0),
        ("weapon_asval", (), 60.0),  # measured; it names the shot sound of a quiet pistol
        ("weapon_mp5a4", (), 94.0),
        ("weapon_mp5a4", ("weapon_mod_mp5sd6",), 60.0),  # names the same sound
    ],
)
def test_each_gun_has_the_sound_level_of_its_shot(weapon: str, upgrades: tuple[str, ...], level: float) -> None:
    assert float(_table(weapon, *upgrades).shot_db) == level


def _table(weapon: str, *upgrades: str) -> GunTables:
    got: Any = gun_tables([ws.gun(DOC, ws.configure(DOC, weapon, upgrades))])
    return jax.tree.map(lambda a: jnp.asarray(a)[0], got)


def test_a_sling_speeds_up_both_halves_of_a_switch_in_both_directions() -> None:
    rifle, slung, pistol = (
        _table("weapon_m4a1"),
        _table("weapon_m4a1", "perk_tactical_sling"),
        _table("weapon_m9"),
    )
    racked = jnp.asarray(True)
    for out, new, bare_out, bare_new in ((slung, pistol, rifle, pistol), (pistol, slung, pistol, rifle)):
        plain = float(switch_seconds(bare_out, bare_new, racked=racked))
        assert float(switch_seconds(out, new, racked=racked)) == pytest.approx(plain / 1.5, rel=1e-5)


def test_every_upgrade_slot_that_a_draw_can_fill_is_known() -> None:
    """A new slot of the theater fails here: then check that the tables play what its upgrades do to the gun."""
    slot = {name: row["upgrade_slot"] for name, row in DOC["upgrades"].items()}
    level0 = {slot[name] for form in level0weapons.catalogue_upgrades() for name in form}
    assert level0 == {"aesthetic", "ammo", "barrel", "magazine", "optics", "stock", "underbarrel"}
    # A drawn kit also buys what goes on a side rail: lasers and flashlights.
    assert set(slot.values()) == level0 | {"siderail"}
