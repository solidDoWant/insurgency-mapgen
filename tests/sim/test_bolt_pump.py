"""Bolt rifles and pump shotguns: the times the engine measured, and the draw's perturbation of a round-by-round gun."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0draw, level0weapons, weapon_stats
from mapgen.sim.guns import GUNS

# The cycle, first round, each round, chamber, interrupt and rack seconds the engine check measured for each weapon
# under the TUG theater, as the operator's table gives them. The shotguns' chamber and rack seconds are not of that
# table: it holds loads with a round in the chamber and draws outside a spawn zone. The chamber seconds are the longer
# start of a dry load (the m590's, or the model's), and the racks are the models' rack sequences. The ksg's 1.359 s from
# the press to the shot holds the round under way (0.7343 s), which the simulator loads first.
MEASURED = {
    "weapon_mosin": (1.7677, 1.312, 0.8437, 0.001, 1.343, 2.9687),
    "weapon_kar98": (1.6739, 1.312, 0.8437, 0.001, 1.343, 2.9687),
    "weapon_gol": (1.7677, 1.25, 0.8125, 0.0, 1.515, 2.9687),
    "weapon_remingtonmsr": (1.7406, 1.218, 0.8125, 0.0, 1.546, 3.0937),
    "weapon_toz": (0.92, 1.125, 0.7343, 2.187, 0.953, 2.1718),
    "weapon_nova": (0.9772, 1.093, 0.7343, 2.281, 0.953, 2.2031),
    "weapon_spas12": (0.8732, 1.125, 0.7343, 2.187, 0.953, 2.1718),
    "weapon_m500": (1.0156, 1.125, 0.7343, 2.187, 0.953, 2.1718),
    "weapon_ksg": (0.1875, 1.453, 0.7343, 0.914, 0.625, 2.1718),
    "weapon_m1014": (0.2455, 1.203, 0.8750, 2.187, 1.109, 2.2031),
    "weapon_doi2ins_m1897": (0.7794, 1.125, 0.7343, 2.187, 0.953, 2.1718),
}


@pytest.mark.parametrize(("weapon", "times"), sorted(MEASURED.items()))
def test_a_bolt_or_pump_weapon_plays_its_measured_times(weapon: str, times: tuple[float, ...]) -> None:
    gun = GUNS[weapon]
    got = (gun.cycle, gun.first_round, gun.per_round, gun.chamber_time, gun.interrupt, gun.rack)
    assert got == times
    assert gun.round_by_round
    assert not gun.no_interrupt
    assert gun.missing() == ()


def test_only_the_enfield_load_cannot_be_stopped_by_a_fire_press() -> None:
    assert GUNS["weapon_enfield"].no_interrupt
    assert (GUNS["weapon_enfield"].cycle, GUNS["weapon_enfield"].first_round) == (0.2312, 1.687)
    assert [w for w, g in GUNS.items() if g.no_interrupt] == ["weapon_enfield"]


def _factors(**by_name: float) -> jnp.ndarray:
    out = np.ones(len(level0draw.FACTOR_NAMES), np.float32)
    for name, value in by_name.items():
        out[level0draw.FACTOR_NAMES.index(name)] = value
    return jnp.asarray(out)


def _index(weapon: str) -> int:
    return level0weapons.pool().weapons.index(weapon)


def test_an_unperturbed_bolt_rifle_keeps_its_measured_loading_times() -> None:
    row = level0weapons.episode_guns(_index("weapon_mosin"), _factors())
    assert float(row.first_round[0]) == pytest.approx(1.312, rel=1e-5)
    assert float(row.per_round[0]) == pytest.approx(0.8437, rel=1e-5)
    assert float(row.interrupt[0]) == pytest.approx(1.343, rel=1e-5)
    assert float(row.chamber_time[0]) == pytest.approx(0.001, abs=1e-5)
    assert int(row.magazine[0]) == 5


def test_a_perturbed_tactical_reload_scales_the_whole_tube_load() -> None:
    row = level0weapons.episode_guns(_index("weapon_mosin"), _factors(reload_tactical=1.1))
    tube = float(row.first_round[0]) + float(row.per_round[0]) * 4
    assert tube == pytest.approx(1.1 * (1.312 + 0.8437 * 4), rel=1e-4)
    assert float(row.interrupt[0]) == pytest.approx(1.1 * 1.343, rel=1e-4)


def test_a_perturbed_magazine_loads_the_extra_rounds_at_the_scaled_pace() -> None:
    row = level0weapons.episode_guns(_index("weapon_gol"), _factors(magazine=1.1))
    assert int(row.magazine[0]) == 11
    # The whole load, with its end phase, keeps its time.
    tube = float(row.first_round[0]) + float(row.per_round[0]) * 10 + float(row.finish[0])
    assert tube == pytest.approx(1.25 + 0.8125 * 9 + 0.453, rel=1e-4)


def test_the_loose_rounds_of_a_bolt_rifle_stay_in_the_first_slot() -> None:
    row = level0weapons.episode_guns(_index("weapon_m40a1"), _factors(spare_magazines=1.1))
    # The theater's loose rounds plus the default kit gear's tubes of them.
    doc = weapon_stats.load()
    rounds = int(GUNS["weapon_m40a1"].spares or 0) + int(
        doc["gear"][weapon_stats.KIT_GEAR]["extra_ammo/primary"]
    ) * int(GUNS["weapon_m40a1"].magazine or 0)
    assert int(row.start_mags[0, 0]) == rounds
    assert int(row.start_mags[0].sum()) == rounds


def test_the_enfield_flag_reaches_the_episode_table() -> None:
    assert bool(level0weapons.episode_guns(_index("weapon_enfield"), _factors()).no_interrupt[0])
    assert not bool(level0weapons.episode_guns(_index("weapon_mosin"), _factors()).no_interrupt[0])


def test_the_two_new_shotguns_have_their_measured_redraw_and_tube() -> None:
    assert GUNS["weapon_m1014"].draw == 0.7655
    assert GUNS["weapon_doi2ins_m1897"].draw == 0.7499
    row = level0weapons.episode_guns(_index("weapon_m1014"), _factors())
    assert int(row.magazine[0]) == 4
    row = level0weapons.episode_guns(_index("weapon_doi2ins_m1897"), _factors())
    assert int(row.magazine[0]) == 5
