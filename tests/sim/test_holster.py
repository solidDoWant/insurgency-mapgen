"""The holster times, the stand-in rules for them, and the pistols' own timings."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mapgen.sim import guns, kits, weapon_timings
from mapgen.sim.guns import Gun
from mapgen.sim.jaxguns import agent_tables, gun_tables, switch_seconds


def _switch(out: Gun, new: Gun) -> float:
    catalogue = gun_tables([out, new])
    return float(
        switch_seconds(
            agent_tables(catalogue, np.array([0])), agent_tables(catalogue, np.array([1])), racked=True, racking=False
        )[0]
    )


def _row(weapon: str) -> Gun:
    table = {**guns.GUNS, weapon: guns.stat_row(weapon)}
    return kits.kit_guns([weapon], table)[0]


@pytest.mark.parametrize(
    ("weapon", "seconds"),
    [
        ("weapon_m4a1", 0.5588),
        ("weapon_akm", 0.5588),
        ("weapon_mp5", 0.5588),
        ("weapon_m14", 0.5588),
        ("weapon_m590", 0.5588),
        ("weapon_rpk", 0.6875),
        ("weapon_m9", 0.4571),
        ("weapon_makarov", 0.4571),
    ],
)
def test_the_holster_read_from_the_model_is_the_measured_one(weapon: str, seconds: float) -> None:
    assert weapon_timings.load()[weapon]["holster"] == seconds
    assert guns.stat_row(weapon).holster == seconds


def test_every_gun_has_a_holster_time_from_its_model() -> None:
    assert [w for w, gun in guns.GUNS.items() if gun.holster is None] == []
    # Its own sequence, longer than the m4a1's.
    assert guns.GUNS["weapon_m1garand"].holster == 0.8484


def test_a_switch_from_a_rifle_to_a_pistol_takes_the_rifles_holster_plus_the_pistols_draw() -> None:
    rifle, pistol = _row("weapon_m4a1"), _row("weapon_m9")
    assert _switch(rifle, pistol) == pytest.approx(0.5588 + 0.4999, abs=1e-4)


def test_the_rpk_switch_is_longer_than_the_m4a1_switch() -> None:
    pistol = _row("weapon_m9")
    assert _switch(_row("weapon_rpk"), pistol) == pytest.approx(0.6875 + 0.4999, abs=1e-4)
    assert _switch(_row("weapon_rpk"), pistol) > _switch(_row("weapon_m4a1"), pistol)


def test_a_gun_with_no_measured_holster_holsters_for_its_draw_time() -> None:
    bare = Gun(cycle=0.1, magazine=10, spares=1, chamber=True, tactical=1.0, empty=1.0, draw=0.7)
    assert _switch(bare, bare) == pytest.approx(1.4)


def test_a_weapon_without_a_holster_takes_its_stand_in_holster() -> None:
    table = {**guns.GUNS, "weapon_m16a4": replace(guns.GUNS["weapon_m16a4"], holster=None)}
    assert kits.kit_guns(["weapon_m16a4"], table)[0].holster == 0.5588
    assert kits.holster_stand_ins(["weapon_m16a4", "weapon_m4a1"], table) == {"weapon_m16a4": "weapon_m4a1"}
    # No weapon of the class kits needs one.
    assert kits.report_block()["holsters"] == {}


@pytest.mark.parametrize(
    ("weapon", "magazine", "reload", "dry", "draw"),
    # `dry`, the reload with an empty chamber, is the model's: the measured runs left a round in the chamber.
    [("weapon_m9", 15, 1.968, 1.9687, 0.4999), ("weapon_makarov", 8, 2.140, 2.5156, 0.4687)],
)
def test_the_pistols_play_with_their_own_timings(
    weapon: str, magazine: int, reload: float, dry: float, draw: float
) -> None:
    row = _row(weapon)
    assert (row.magazine, row.tactical, row.empty, row.rack, row.draw, row.chamber) == (
        magazine,
        reload,
        dry,
        # In a spawn zone. The measured 0.48 s and 0.45 s are from outside one, where a pistol only redraws.
        1.2812,
        draw,
        True,
    )
    assert weapon not in kits.STAND_INS
    assert kits.stand_ins([weapon], {weapon: guns.stat_row(weapon)}) == {}
    assert kits.rack_stand_ins([weapon], {weapon: guns.stat_row(weapon)}) == {}
    assert kits.holster_stand_ins([weapon], {weapon: guns.stat_row(weapon)}) == {}
