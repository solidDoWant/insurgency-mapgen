"""The 45 weapons that only the TUG theater defines play reloads and racks within a tick of the measured ones."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from mapgen.sim import weapon_stats as ws
from mapgen.sim import weapon_timings as wt
from mapgen.sim.guns import GUNS, Gun

# The operator's measurement of the TUG-only weapons (empty reload, tactical reload, rack ready of the first
# draw, redraw ready), copied from the measurement summary, not read from the gun table.
MEASURED_TIMES: Mapping[str, tuple[float, float, float, float]] = {
    "weapon_acr": (2.312, 2.312, 2.1406, 0.6093),
    "weapon_ak12u": (2.046, 2.046, 1.9687, 0.7187),
    "weapon_c96carbine": (2.265, 2.265, 0.8437, 1.0156),
    "weapon_car15": (2.281, 2.281, 1.5468, 0.7343),
    "weapon_cm901": (2.703, 2.703, 2.25, 0.7187),
    "weapon_colt9mm": (2.703, 2.703, 0.7187, 0.7187),
    "weapon_dragunovsvu": (2.343, 2.343, 2.2812, 0.7343),
    "weapon_f2000": (2.906, 2.906, 2.25, 0.7187),
    "weapon_m107": (2.734, 2.734, 1.5, 0.7187),
    "weapon_famas": (2.0, 2.0, 1.8281, 0.7187),
    "weapon_g33": (2.234, 2.234, 1.8125, 0.7187),
    "weapon_g36c": (2.312, 2.312, 2.1406, 0.6093),
    "weapon_hk417": (2.703, 2.703, 2.25, 0.7187),
    "weapon_honeybadger": (2.703, 2.703, 2.25, 0.7187),
    "weapon_krissvector": (2.109, 2.109, 0.625, 0.625),
    "weapon_l85a2": (2.843, 2.843, 2.25, 0.7187),
    "weapon_m16a1": (2.281, 2.281, 1.5468, 0.7343),
    "weapon_m1918bar": (4.921, 3.546, 2.4062, 0.8125),
    "weapon_m1asocom16": (2.14, 2.14, 1.5, 0.7343),
    "weapon_m1garand": (2.171, 3.593, 1.875, 1.2031),
    "weapon_m240": (9.281, 7.187, 2.6093, 0.9062),
    "weapon_m4a1sopmod": (2.703, 2.703, 2.25, 0.7187),
    "weapon_m60": (9.281, 7.187, 2.6093, 0.9062),
    "weapon_mac10": (4.203, 2.437, 0.75, 0.75),
    "weapon_mg42": (6.906, 6.156, 3.1406, 0.9062),
    "weapon_mk46": (4.765, 5.906, 2.6093, 0.9062),
    "weapon_mp5a4": (1.296, 1.296, 0.5468, 0.5468),
    "weapon_mp7": (2.015, 2.015, 0.8437, 0.8437),
    "weapon_ots33": (3.218, 2.453, 0.7343, 0.7343),
    "weapon_p90": (2.343, 2.343, 0.6562, 0.6562),
    "weapon_pecheneg": (9.281, 7.187, 2.6093, 0.9062),
    "weapon_ppsh41": (4.171, 3.078, 0.6875, 0.6875),
    "weapon_sandstorm_m110": (2.812, 2.812, 2.25, 1.2187),
    "weapon_sandstorm_sig_mcx": (2.89, 2.89, 2.1875, 1.2187),
    "weapon_scar": (2.703, 2.703, 2.25, 0.7187),
    "weapon_scarl": (3.296, 3.296, 2.25, 0.7187),
    "weapon_sig553": (2.171, 2.171, 2.0468, 0.7187),
    "weapon_spectre": (1.171, 1.171, 0.8437, 0.8437),
    "weapon_sr25": (3.015, 3.015, 1.9062, 0.7187),
    "weapon_sten": (2.437, 2.437, 0.6718, 0.8593),
    "weapon_steyraug": (2.328, 2.328, 1.5, 0.4843),
    "weapon_stg44": (2.234, 2.234, 1.8125, 0.7187),
    "weapon_svd": (2.281, 2.281, 1.6406, 0.6875),
    "weapon_thompson": (3.781, 2.453, 0.7187, 0.7187),
    "weapon_uzi": (4.203, 2.437, 0.75, 0.75),
}

# Ready after a resupply in the spawn zone, measured: the c96carbine takes its redraw there, so it does not rack. The
# sten racks. Both runs above gave the gun outside the zone.
NO_RACK = {"weapon_c96carbine"}
RACKS_IN_ZONE = {"weapon_c96carbine": 1.016, "weapon_sten": 1.531}


def _near(got: float | None, measured: float) -> bool:
    """`got` is the measured value or within one tick of it (the measured reloads are cut to 3 decimals): the gun
    plays the time the theater and the models give, and the measurement checks it."""
    return got is not None and abs(got - measured) <= wt.TICK + 1e-3


def _plays_as_measured(gun: Gun, weapon: str) -> None:
    empty, tactical, rack, redraw = MEASURED_TIMES[weapon]
    model = wt.load()[weapon]
    assert _near(gun.tactical, tactical)
    assert gun.empty is not None
    assert gun.rack is not None
    if _near(empty, tactical):
        # The runs left a round in the chamber of these guns, so they timed the tactical reload twice. The dry
        # reload is the model's.
        assert gun.empty == model["empty"]
    else:
        assert _near(gun.empty, empty)
    if _near(rack, redraw) and gun.rack_in_zone and weapon not in NO_RACK:
        # The runs gave the gun outside a spawn zone, where a gun of the secondary slot takes its redraw.
        assert gun.rack == model["rack"]
    elif weapon in RACKS_IN_ZONE:
        assert _near(gun.rack, RACKS_IN_ZONE[weapon])
    else:
        assert _near(gun.rack, rack)


def test_there_are_45_tug_only_weapons() -> None:
    assert len(MEASURED_TIMES) == 45


@pytest.mark.parametrize("weapon", sorted(MEASURED_TIMES))
def test_a_tug_only_weapon_plays_with_its_measured_reloads_and_rack(weapon: str) -> None:
    gun = GUNS[weapon]
    _plays_as_measured(gun, weapon)
    assert _near(gun.draw, MEASURED_TIMES[weapon][3])
    assert gun.missing() == ()


@pytest.mark.parametrize("weapon", sorted(MEASURED_TIMES))
def test_the_played_gun_of_a_tug_only_weapon_takes_no_stand_in_value(weapon: str) -> None:
    doc = ws.load()
    played, own = ws.gun(doc, ws.configure(doc, weapon)), GUNS[weapon]
    assert (played.empty, played.tactical, played.rack) == (own.empty, own.tactical, own.rack)
    _plays_as_measured(played, weapon)


@pytest.mark.parametrize("weapon", ["weapon_m1garand", "weapon_mk46"])
def test_a_tactical_reload_longer_than_the_empty_one_is_kept_as_measured(weapon: str) -> None:
    gun = GUNS[weapon]
    assert gun.empty is not None
    assert gun.tactical is not None
    assert gun.tactical > gun.empty


def test_a_negative_rack_extra_is_no_rack() -> None:
    for weapon in NO_RACK:
        assert GUNS[weapon].rack == GUNS[weapon].draw
