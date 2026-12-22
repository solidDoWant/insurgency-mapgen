"""The weapons each side carries in played rounds."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from mapgen.sim import guns, kits, weapon_stats
from mapgen.sim.guns import GUNS, Gun, stock_spreads
from mapgen.sim.kits import (
    attacker_weapons,
    defender_weapons,
    kit_guns,
    report_block,
    secondary_of,
    spares_differences,
    stand_ins,
)

GOLDEN = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"
RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=False, tactical=2.8, empty=3.1)
SMG = Gun(cycle=0.1, magazine=25, spares=3, chamber=True, tactical=2.5, empty=2.6)
LMG = Gun(cycle=0.077, magazine=200, spares=1, chamber=False, tactical=7.2, empty=9.3)
UNMEASURED = Gun(cycle=0.07, magazine=20, spares=4)
TABLE = {
    "weapon_m4a1": RIFLE,
    "weapon_ump45": SMG,
    "weapon_m249": LMG,
    "weapon_m14": UNMEASURED,
    "weapon_mp5": UNMEASURED,
    "weapon_rpk": UNMEASURED,
    "weapon_own": Gun(cycle=0.1, magazine=10, spares=2, chamber=True, tactical=1.0, empty=1.5),
}


def test_attackers_carry_the_puppet_kits_slot_by_slot() -> None:
    assert attacker_weapons(7) == [
        "weapon_mp5",
        "weapon_mk18",
        "weapon_m16a4",
        "weapon_m590",
        "weapon_m16a4",
        "weapon_m14",
        "weapon_mp5",
    ]


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, {}),
        (1, {"a": 1}),
        (4, {"a": 2, "b": 1, "c": 1}),
        (5, {"a": 3, "b": 1, "c": 1}),
        (10, {"a": 6, "b": 2, "c": 2}),
    ],
)
def test_defenders_are_spread_over_the_weapons_by_kill_share(count: int, expected: dict[str, int]) -> None:
    kills = (("a", 6), ("b", 2), ("c", 2))
    out = defender_weapons(count, kills)
    assert len(out) == count
    assert {w: out.count(w) for w in set(out)} == expected


def test_a_tied_remainder_goes_to_the_weapon_listed_first() -> None:
    assert defender_weapons(1, (("x", 1), ("y", 1))) == ["x"]
    assert defender_weapons(1, (("y", 1), ("x", 1))) == ["y"]


def test_the_stock_bots_carry_their_kill_shares() -> None:
    out = defender_weapons(10)
    assert {w: out.count(w) for w in set(out)} == {"weapon_rpk": 6, "weapon_akm": 2, "weapon_sterling": 2}


def test_an_unmeasured_weapon_takes_the_reloads_of_its_stand_in_and_keeps_its_own_ammunition() -> None:
    m14, mp5, rpk = kit_guns(["weapon_m14", "weapon_mp5", "weapon_rpk"], TABLE)
    assert (m14.chamber, m14.tactical, m14.empty) == (False, 2.8, 3.1)
    assert (mp5.chamber, mp5.tactical, mp5.empty) == (True, 2.5, 2.6)
    assert (rpk.chamber, rpk.tactical, rpk.empty) == (False, 7.2, 9.3)
    assert (m14.cycle, m14.magazine, m14.spares) == (0.07, 20, 4)
    assert not any(g.missing() for g in (m14, mp5, rpk))


def test_a_measured_weapon_keeps_its_own_reloads_and_is_no_stand_in() -> None:
    guns = kit_guns(["weapon_own", "weapon_m4a1"], TABLE)
    assert guns == [TABLE["weapon_own"], RIFLE]
    assert stand_ins(["weapon_own", "weapon_m4a1", "weapon_m14", "weapon_m14"], TABLE) == {"weapon_m14": "weapon_m4a1"}


def test_the_report_marks_each_stand_in_reload() -> None:
    block = report_block(
        TABLE
        | {"weapon_mk18": RIFLE, "weapon_m16a4": UNMEASURED, "weapon_m590": RIFLE}
        | {"weapon_akm": RIFLE, "weapon_sterling": UNMEASURED}
    )
    assert block["reloads"] == {
        "weapon_m14": {"fields": ["chamber", "tactical", "empty"], "from": "weapon_m4a1", "status": "stand-in"},
        "weapon_m16a4": {"fields": ["chamber", "tactical", "empty"], "from": "weapon_m4a1", "status": "stand-in"},
        "weapon_mp5": {"fields": ["chamber", "tactical", "empty"], "from": "weapon_ump45", "status": "stand-in"},
        "weapon_rpk": {"fields": ["chamber", "tactical", "empty"], "from": "weapon_m249", "status": "stand-in"},
        "weapon_sterling": {"fields": ["chamber", "tactical", "empty"], "from": "weapon_ump45", "status": "stand-in"},
    }
    assert block["attackers"] == list(attacker_weapons(6))
    assert "not a carry share" in str(block["defender_split"])


def test_a_partly_measured_weapon_keeps_its_measured_reload_and_takes_only_the_missing_ones() -> None:
    partly = Gun(cycle=0.07, magazine=20, spares=4, empty=3.0)
    (gun,) = kit_guns(["weapon_m14"], TABLE | {"weapon_m14": partly})
    assert (gun.chamber, gun.tactical, gun.empty) == (False, 2.8, 3.0)
    reloads = report_block(
        TABLE
        | {
            "weapon_m14": partly,
            "weapon_mk18": RIFLE,
            "weapon_m16a4": RIFLE,
            "weapon_m590": RIFLE,
            "weapon_akm": RIFLE,
            "weapon_sterling": RIFLE,
        }
    )["reloads"]
    assert isinstance(reloads, dict)
    assert reloads["weapon_m14"] == {"fields": ["chamber", "tactical"], "from": "weapon_m4a1", "status": "stand-in"}


def test_the_measured_empty_reloads_of_the_puppet_kits_are_in_the_gun_table() -> None:
    # Within one tick and the 3 decimals the measurement is cut to: the gun plays the time the models give.
    expected = {"weapon_m14": 3.015, "weapon_m16a4": 2.843, "weapon_mk18": 2.843, "weapon_mp5": 3.14}
    assert {w: GUNS[w].empty for w in expected} == pytest.approx(expected, abs=1 / 64 + 1e-3)


# The theater's ballistics/spread of the measured weapons, in degrees, as the game's values file holds them.
MEASURED_THEATER_DEGREES = {
    "weapon_m4a1": 0.22,
    "weapon_akm": 0.22,
    "weapon_m249": 0.24,
    "weapon_ump45": 0.4,
    "weapon_m40a1": 0.08,
    "weapon_m590": 2.0,
}


def test_the_measured_stock_spreads_are_the_theater_values_in_radians() -> None:
    table = stock_spreads(measured=True)
    for weapon, degrees in MEASURED_THEATER_DEGREES.items():
        assert table[weapon].spread == pytest.approx(degrees * math.pi / 180, rel=1e-12)
    assert table["weapon_m590"].pellets == 12
    assert all(table[w].pellets == 1 for w in MEASURED_THEATER_DEGREES if w != "weapon_m590")


def test_a_stock_calibration_plays_no_spread_for_a_weapon_nobody_measured() -> None:
    for measured in (False, True):
        table = stock_spreads(measured=measured)
        for weapon, gun in GUNS.items():
            if not measured or weapon not in MEASURED_THEATER_DEGREES:
                assert table[weapon] == replace(gun, spread=0.0, spread_pitch=1.0, pellets=1)


@pytest.mark.parametrize(
    ("weapon", "yaw", "pitch", "pellets"),
    [
        ("weapon_mp5", 0.4, 0.4, 1),
        ("weapon_m590", 2.0, 2.0, 25),
        ("weapon_doi2ins_m1897", 2.5, 2.5, 10),
        ("weapon_ksg", 4.2, 1.5, 25),
        ("weapon_uzi", 0.3, 0.2, 1),
    ],
)
def test_every_gun_has_the_tug_theaters_two_spread_angles_and_pellets(
    weapon: str, yaw: float, pitch: float, pellets: int
) -> None:
    gun = GUNS[weapon]
    assert math.degrees(gun.spread) == pytest.approx(yaw)
    assert math.degrees(gun.spread) * gun.spread_pitch == pytest.approx(pitch)
    assert gun.pellets == pellets


def test_no_firearm_of_the_gun_table_lacks_a_spread() -> None:
    assert [weapon for weapon, gun in GUNS.items() if gun.spread <= 0.0] == []


def test_the_report_names_each_weapon_whose_spares_differ_from_the_baselines() -> None:
    values = {
        "rows": [
            {"section": "weapons", "definition": w, "key": "ammo_clip/clip_default", "stock": s}
            for w, s in {
                "weapon_m4a1": {"state": "set", "value": 3},
                "weapon_m249": {"state": "set", "value": 1},
                "weapon_ump45": {"state": "set", "value": 3},
                "weapon_m14": {"state": "unset"},
            }.items()
        ]
    }
    # RIFLE has 3 spares (same as stock), LMG has 1 (same); change two of them.
    table = {
        "weapon_m4a1": replace(RIFLE, spares=4),
        "weapon_m249": replace(LMG, spares=3),
        "weapon_ump45": SMG,
        "weapon_m14": UNMEASURED,
    }
    assert spares_differences(list(table), table, values) == {
        "weapon_m249": {"baseline": 1, "simulator": 3},
        "weapon_m4a1": {"baseline": 3, "simulator": 4},
    }


def test_the_calibration_kits_block_lists_the_real_spares_differences() -> None:
    spares = report_block()["spares"]
    assert isinstance(spares, dict)
    assert spares["weapon_rpk"] == {"baseline": 1, "simulator": 3}


def test_a_primary_takes_the_secondary_its_class_buy_order_names() -> None:
    assert secondary_of("weapon_mk18") == "weapon_m9"
    assert secondary_of("weapon_akm") == "weapon_makarov"
    assert secondary_of("weapon_m249") is None
    assert secondary_of("weapon_not_in_any_class") is None


@pytest.mark.parametrize("weapon", ["weapon_m590", "weapon_toz", "weapon_m1014"])
def test_a_vest_gives_a_shotgun_the_shells_that_the_engine_gave(weapon: str) -> None:
    # The puppets of the engine check bought the chest rig and the gun.
    values = {v["name"]: v.get("expected") for v in json.loads(GOLDEN.read_text(encoding="utf-8"))["values"]}
    assert (
        kits.with_vest(guns.stat_row(weapon), weapon, "sec_chest_rig").spares == values[f"ammo_spares.{weapon}.reserve"]
    )


def test_each_level_gives_the_security_kit_its_full_spares() -> None:
    # The live server's default kit: 12 magazines for the m4a1 and 10 for the m9, both at the carry limit.
    (rifle,) = kits.kit_guns(["weapon_m4a1"], vests=[kits.SECURITY_VEST])
    pistol = kits.with_vest(guns.stat_row("weapon_m9"), "weapon_m9", kits.SECURITY_VEST)
    assert (rifle.spares, pistol.spares) == (12, 10)
    table = weapon_stats.load()
    assert weapon_stats.gun(table, weapon_stats.configure(table, "weapon_m4a1")).spares == 12


def test_the_insurgents_wear_the_vest_of_their_class() -> None:
    weapons = ["weapon_akm", "weapon_rpk"]
    worn = [kits.insurgent_vest(w) for w in weapons]
    assert worn == ["ins_chest_carrier", "ins_chest_rig"]
    # 4 and 3 of the weapons' own, plus 3 of the carrier and 2 of the rig.
    assert [g.spares for g in kits.kit_guns(weapons, vests=worn)] == [7, 5]
