"""The weapon stat table read from a theater, and the stat vector of a configured weapon."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.build import theater as theater_files
from mapgen.sim import weapon_stats as ws

THEATER = """
"theater"
{
    "weapons"
    {
        "weapon_base"
        {
            "IsBase" "1"
            "weapon_type" "ballistic"
            "recoil"
            {
                "recoil_vertical_range" "2 4"
                "recoil_lateral_range" "-1 1"
                "recoil_aim_punch" "0.4 0.6"
            }
        }
        "weapon_testrifle"
        {
            "import" "weapon_base"
            "weapon_class" "rifle_automatic_fire"
            "rounds_per_minute" "600"
            "weapon_weight" "0"
            "fov"
            {
                "fov_plr_ironsight" "-20"
            }
            "ballistics"
            {
                "spread" "0.2 0.3 0.2"
                "FireModes" "semi, full"
                "bulletcount" "1"
            }
            "ammo_clip"
            {
                "ammo_type" "test_ball"
                "clip_max_rounds" "30"
                "clip_default" "4"
            }
        }
        "weapon_testsmg"
        {
            "import" "weapon_base"
            "weapon_class" "smg"
            "rounds_per_minute" "900"
            "weapon_weight" "2"
            "fov"
            {
                "fov_plr_ironsight" "-10"
            }
            "ballistics"
            {
                "spread" "0.5 0.5"
                "FireModes" "full"
                "bulletcount" "1"
            }
            "ammo_clip"
            {
                "ammo_type" "test_ball"
                "clip_max_rounds" "20"
                "clip_default" "3"
            }
        }
    }
    "ammo"
    {
        "test_ball"
        {
            "damage"
            {
                "0" "100"
                "4000" "40"
            }
            "penetrationpower"
            {
                "0" "500"
                "8000" "50"
            }
            "damagehitgroups"
            {
                "HITGROUP_HEAD" "2"
                "HITGROUP_CHEST" "1"
                "HITGROUP_STOMACH" "1"
            }
        }
        "test_ap"
        {
            "import" "test_ball"
            "damage"
            {
                "0" "60"
                "4000" "50"
            }
        }
    }
    "weapon_upgrades"
    {
        "optic_test"
        {
            "optics_fov_override"
            {
                "fov_wpn_scope" "20"
            }
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "magazine_test"
        {
            "magsize_override" "45"
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "ammo_ap_test"
        {
            "ammo_type_override" "test_ap"
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "reload_test"
        {
            "reload_speed" "2"
            "allowed_weapons"
            {
                "weapon" "weapon_testsmg"
            }
        }
        "underbarrel_test"
        {
            "attach_weapon" "weapon_testlauncher"
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
    }
    "player_gear"
    {
        "sec_light_armor"
        {
            "penetration_power_loss" "100"
            "damagehitgroups"
            {
                "HITGROUP_CHEST" "0.5"
                "HITGROUP_STOMACH" "0.5"
                "HITGROUP_HEAD" "1"
            }
        }
        "sec_heavy_armor"
        {
            "penetration_power_loss" "300"
            "damagehitgroups"
            {
                "HITGROUP_CHEST" "0.2"
                "HITGROUP_STOMACH" "0.2"
                "HITGROUP_HEAD" "1"
            }
        }
    }
    "player_settings"
    {
        "damage"
        {
            "DamageHitgroups"
            {
                "HITGROUP_HEAD" "1"
                "HITGROUP_CHEST" "1"
                "HITGROUP_STOMACH" "1"
            }
        }
    }
}
"""


def _theater(text: str = THEATER) -> theater_files.Theater:
    files = {"default.theater": text.encode("latin-1")}
    return theater_files.load(files.get, "default.theater")


@pytest.fixture(scope="module")
def doc() -> dict[str, Any]:
    return ws.table(_theater())


def _at(vector: np.ndarray, name: str) -> float:
    return float(vector[ws.LAYOUT.index(name)])


def _log_scaled(x: float, lo: float, hi: float) -> float:
    return 2 * (math.log1p(x) - math.log1p(lo)) / (math.log1p(hi) - math.log1p(lo)) - 1


def test_an_upgrade_changes_the_magazine_and_the_aimed_zoom(doc: dict[str, Any]) -> None:
    bare = ws.raw_values(doc, ws.configure(doc, "weapon_testrifle"))
    upgraded = ws.raw_values(doc, ws.configure(doc, "weapon_testrifle", ["magazine_test", "optic_test"]))
    assert bare["magazine"] == 30
    assert upgraded["magazine"] == 45
    # Iron sights: 90 - 20 = 70 degrees aimed; the optic: its scope FOV of 20 degrees.
    assert bare["aimed_zoom"] == pytest.approx(1 / math.tan(math.radians(35)))
    assert upgraded["aimed_zoom"] == pytest.approx(1 / math.tan(math.radians(10)))
    # The magazine range over the table is the smg's 20 to the upgraded rifle's 45.
    plain = ws.vector(doc, "weapon_testrifle")
    both = ws.vector(doc, "weapon_testrifle", ["magazine_test", "optic_test"])
    assert _at(plain, "magazine") == pytest.approx(_log_scaled(30, 20, 45), abs=1e-6)
    assert _at(both, "magazine") == pytest.approx(1.0)
    assert _at(both, "aimed_zoom") == pytest.approx(1.0)
    assert _at(plain, "aimed_zoom") < _at(both, "aimed_zoom")


def test_an_ammo_override_changes_the_damage_samples(doc: dict[str, Any]) -> None:
    ball = ws.vector(doc, "weapon_testrifle")
    ap = ws.vector(doc, "weapon_testrifle", ["ammo_ap_test"])
    # 100 health at 10 units for the ball round, 60 (curve 60 at 0, 50 at 4000) for the AP round.
    assert _at(ball, "damage_chest_none_10") == pytest.approx(1.0)
    assert _at(ap, "damage_chest_none_10") == pytest.approx(60 / 100 * 2 - 1)
    assert _at(ball, "damage_chest_none_4000") == pytest.approx(40 / 100 * 2 - 1)
    assert _at(ap, "damage_chest_none_4000") == pytest.approx(50 / 100 * 2 - 1)
    # Head: twice the chest, capped at full health.
    assert _at(ap, "damage_head_4000") == pytest.approx(1.0)


def test_armour_scales_chest_damage_and_stops_a_bullet_without_the_power(doc: dict[str, Any]) -> None:
    ball = ws.vector(doc, "weapon_testrifle")
    # Light armour halves the chest hit: 40 at 4000 units becomes 20.
    assert _at(ball, "damage_chest_light_4000") == pytest.approx(20 / 100 * 2 - 1)
    # Penetration power 500 at 0 falls to 50 at 8000; heavy armour's loss of 300 stops it from about 5,000 units.
    assert _at(ball, "damage_chest_heavy_8000") == pytest.approx(-1.0)
    assert _at(ball, "damage_chest_heavy_10") > -1.0


def test_the_armour_vector_holds_the_factors_and_the_penetration_loss(doc: dict[str, Any]) -> None:
    np.testing.assert_allclose(ws.armour_vector(doc, "sec_light_armor"), [0.0, 0.0, 1.0, _log_scaled(100, 0, 300)])
    np.testing.assert_allclose(ws.armour_vector(doc, None), [1.0, 1.0, 1.0, -1.0])
    assert len(ws.ARMOUR_LAYOUT) == 4


def test_reload_times_are_the_interim_class_stand_in_over_reload_speed(doc: dict[str, Any]) -> None:
    # The smg takes the measured ump45 magazine reload, 2.546 s, halved by the upgrade.
    sped = ws.raw_values(doc, ws.configure(doc, "weapon_testsmg", ["reload_test"]))
    assert sped["reload_empty"] == pytest.approx(2.546 / 2)
    assert sped["reload_tactical"] == pytest.approx(2.546 / 2)
    assert ws.INTERIM_STAND_INS["smg"] == "weapon_ump45"


def test_the_class_one_hot_and_fire_flags_come_from_the_theater(doc: dict[str, Any]) -> None:
    smg = ws.vector(doc, "weapon_testsmg")
    hot = [name for name in ws.LAYOUT if name.startswith("class_") and _at(smg, name) == 1.0]
    assert hot == ["class_smg"]
    assert (_at(smg, "fire_semi"), _at(smg, "fire_full")) == (-1.0, 1.0)
    assert ws.raw_values(doc, ws.configure(doc, "weapon_testsmg"))["fire_cycle"] == pytest.approx(60 / 900)


def test_the_mechanic_descriptors_are_in_the_layout_and_zero(doc: dict[str, Any]) -> None:
    configured = ws.configure(doc, "weapon_testrifle", ["underbarrel_test"])
    assert configured.underbarrel == "weapon_testlauncher"
    vector = ws.vector(doc, "weapon_testrifle", ["underbarrel_test"])
    for block, names in ws.DESCRIPTOR_BLOCKS:
        for name in names:
            assert _at(vector, f"{block}_{name}") == 0.0
    assert len(vector) == len(ws.LAYOUT) == len(set(ws.LAYOUT))


def test_an_upgrade_that_does_not_fit_the_weapon_is_refused(doc: dict[str, Any]) -> None:
    with pytest.raises(ws.WeaponStatsError, match="does not fit"):
        ws.configure(doc, "weapon_testsmg", ["magazine_test"])
    with pytest.raises(ws.WeaponStatsError, match="no upgrade"):
        ws.configure(doc, "weapon_testrifle", ["optic_missing"])


def test_the_table_regenerates_byte_identically(tmp_path: Path) -> None:
    (tmp_path / "default.theater").write_text(THEATER, encoding="latin-1")
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    assert ws.main([str(tmp_path / "default.theater"), str(first)]) == 0
    assert ws.main([str(tmp_path / "default.theater"), str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    loaded = ws.load(first)
    assert loaded["schema_version"] == ws.SCHEMA_VERSION
    assert sorted(loaded["weapons"]) == ["weapon_testrifle", "weapon_testsmg"]


def test_the_table_holds_no_theater_text(doc: dict[str, Any]) -> None:
    def leaves(node: object) -> list[object]:
        if isinstance(node, dict):
            return [x for v in node.values() for x in leaves(v)]
        if isinstance(node, list):
            return [x for v in node for x in leaves(v)]
        return [node]

    text = [v for v in leaves({k: v for k, v in doc.items() if k != "theater"}) if isinstance(v, str)]
    assert all(" " not in v for v in text)
    assert "#weapon" not in "".join(text)


def test_every_vector_of_the_committed_table_is_within_bounds() -> None:
    doc = ws.load()
    count = 0
    for weapon in sorted(doc["weapons"]):
        fitting = [n for n, u in sorted(doc["upgrades"].items()) if weapon in u["allowed_weapons"]]
        for upgrades in [[], *([n] for n in fitting)]:
            vector = ws.vector(doc, weapon, upgrades)
            assert np.all(np.abs(vector) <= 1.5), (weapon, upgrades)
            count += 1
    for item in [None, *sorted(doc["gear"])]:
        assert np.all(np.abs(ws.armour_vector(doc, item)) <= 1.5)
    assert len(doc["weapons"]) == 126
    assert count > len(doc["weapons"])
