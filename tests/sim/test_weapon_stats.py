"""The weapon stat table read from a theater, and the stat vector of a configured weapon."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.build import theater as theater_files
from mapgen.sim import bullet_damage, guns, kits, theater_values, weapon_timings
from mapgen.sim import weapon_stats as ws

# The base file holds the ball round; the entry file imports it into the AP round, whose damage curve has other
# distances, so the AP curve must replace the imported one whole.
BASE = """
"theater"
{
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
    }
}
"""

THEATER = """
"#base" "base.theater"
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
                "recoil_lateral_range" "-1 1.5"
                "recoil_aim_punch" "0.4 0.6"
            }
        }
        "weapon_testrifle"
        {
            "import" "weapon_base"
            "weapon_class" "rifle_automatic_fire"
            "rounds_per_minute" "600"
            "fov"
            {
                "fov_plr_ironsight" "-20"
            }
            "ballistics"
            {
                "spread" "0.2 0.3 0.4"
                "FireModes" "semi, full"
            }
            "recoil"
            {
                "recoil_rest_rate" "6"
                "RecoilCrouchFracByWeight"
                {
                    "0" "1"
                    "400" "0.9"
                    "640" "0.8"
                }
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
            "fov"
            {
                "fov_plr_ironsight" "-10"
            }
            "ballistics"
            {
                "spread" "0.5 0.5"
                "FireModes"
                {
                    "0" "full"
                }
            }
            "ammo_clip"
            {
                "ammo_type" "test_ball"
                "clip_max_rounds" "20"
                "clip_default" "3"
            }
        }
        "weapon_testpump"
        {
            "import" "weapon_base"
            "weapon_class" "shotgun"
            "ballistics"
            {
                "spread" "2 2"
                "FireModes" "semi"
                "singleReload" "1"
            }
            "ammo_clip"
            {
                "ammo_type" "test_ball"
                "clip_max_rounds" "6"
                "clip_default" "24"
            }
        }
        "weapon_testauto"
        {
            "import" "weapon_base"
            "weapon_class" "shotgun"
            "rounds_per_minute" "300"
            "ballistics"
            {
                "spread" "2 2"
                "FireModes" "semi, full"
            }
            "ammo_clip"
            {
                "ammo_type" "test_ball"
                "clip_max_rounds" "8"
                "clip_default" "5"
            }
        }
        "weapon_m4a1"
        {
            "import" "weapon_base"
            "weapon_class" "rifle_automatic_fire"
            "rounds_per_minute" "750"
            "ballistics"
            {
                "spread" "0.2 0.2"
                "FireModes" "semi, full"
            }
            "ammo_clip"
            {
                "ammo_type" "test_ball"
                "clip_max_rounds" "30"
                "clip_default" "4"
            }
        }
        "weapon_testknife"
        {
            "weapon_class" "melee"
            "weapon_type" "melee"
            "ammo_clip"
            {
                "ammo_type" "test_unused"
                "clip_max_rounds" "-1"
            }
        }
        "weapon_m14"
        {
            "import" "weapon_base"
            "weapon_class" "rifle_controlled_fire"
            "rounds_per_minute" "710"
            "ballistics"
            {
                "spread" "0.1 0.1"
                "FireModes" "semi"
            }
            "ammo_clip"
            {
                "ammo_type" "test_ball"
                "clip_max_rounds" "20"
                "clip_default" "3"
            }
        }
        "weapon_m1a1"
        {
            "import" "weapon_base"
            "weapon_class" "rifle_controlled_fire"
            "rounds_per_minute" "600"
            "ballistics"
            {
                "spread" "0.3 0.3"
                "FireModes" "semi"
            }
            "ammo_clip"
            {
                "ammo_type" "test_ball"
                "clip_max_rounds" "15"
                "clip_default" "3"
            }
        }
    }
    "ammo"
    {
        "test_ap"
        {
            "import" "test_ball"
            "damage"
            {
                "0" "60"
                "2000" "50"
            }
        }
        "test_unused"
        {
            "damage"
            {
                "0" "10"
            }
        }
    }
    "weapon_upgrades"
    {
        "optic_test"
        {
            "upgrade_slot" "optics"
            "optics_fov_override"
            {
                "fov_wpn_scope" "30"
                "weapon_testrifle"
                {
                    "fov_wpn_scope" "20"
                }
            }
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
                "weapon" "weapon_testsmg"
            }
        }
        "magazine_test"
        {
            "upgrade_slot" "magazine"
            "magsize_override" "45"
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "ammo_ap_test"
        {
            "upgrade_slot" "ammo"
            "ammo_type_override" "test_ap"
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "ammo_slug_test"
        {
            "upgrade_slot" "ammo"
            "ammo_type_override" "test_ap"
            "excluded_upgrades"
            {
                "0" "magazine_test"
            }
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "perk_quick_reload"
        {
            "upgrade_slot" "aesthetic"
            "reload_speed" "1.5"
            "allowed_weapons"
            {
                "weapon" "weapon_testsmg"
                "weapon" "weapon_testpump"
            }
        }
        "weapon_mod_speed_reload"
        {
            "upgrade_slot" "aesthetic"
            "reload_speed" "2.0"
            "weapon_mods"
            {
                "weapon_testsmg"
                {
                    "ammo_clip"
                    {
                        "lose_rounds_reload" "1"
                    }
                }
            }
            "allowed_weapons"
            {
                "weapon" "weapon_testsmg"
            }
        }
        "skin_fast_test"
        {
            "upgrade_slot" "aesthetic"
            "reload_speed" "1.5"
            "allowed_weapons"
            {
                "weapon" "weapon_testsmg"
            }
        }
        "underbarrel_test"
        {
            "upgrade_slot" "underbarrel"
            "attach_weapon" "weapon_testlauncher"
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "compensator_test"
        {
            "upgrade_slot" "barrel"
            "lock_slot" "underbarrel"
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "grip_test"
        {
            "upgrade_slot" "underbarrel"
            "weight" "2"
            "recoil"
            {
                "recoil_lateral_frac" "0.7"
                "recoil_vertical_frac" "0.85"
            }
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "stock_test"
        {
            "upgrade_slot" "stock"
            "recoil"
            {
                "recoil_lateral_frac" "0.8"
                "recoil_vertical_frac" "0.5"
            }
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "silencer_test"
        {
            "upgrade_slot" "muzzle"
            "weapon_abilities" "silencer"
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "sling_test"
        {
            "upgrade_slot" "sling"
            "draw_speed" "1.5"
            "holster_speed" "1.5"
            "draw_speed_next_weapon" "1.25"
            "holster_speed_prev_weapon" "2"
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "rate_test"
        {
            "upgrade_slot" "trigger"
            "weapon_mods"
            {
                "weapon_testrifle"
                {
                    "rounds_per_minute" "1200"
                    "weapon_abilities" "ironsight, silencer"
                }
            }
            "allowed_weapons"
            {
                "weapon" "weapon_testrifle"
            }
        }
        "choke_test"
        {
            "upgrade_slot" "barrel"
            "spread_frac" "0.55"
            "bolt_speed" "1.4"
            "allowed_weapons"
            {
                "weapon" "weapon_testpump"
            }
        }
        "magazine_everywhere_test"
        {
            "upgrade_slot" "magazine"
            "magsize_override" "60"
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
                "HITGROUP_LEFTLEG" "0.5"
            }
        }
    }
}
"""

LAYOUT = (
    "class_rifle_automatic_fire",
    "class_rifle_controlled_fire",
    "class_smg",
    "class_lmg",
    "class_sniper_rifle",
    "class_shotgun",
    "class_pistol",
    "class_launcher",
    "class_melee",
    "damage_chest_none_10",
    "damage_chest_none_500",
    "damage_chest_none_1000",
    "damage_chest_none_2000",
    "damage_chest_none_4000",
    "damage_chest_none_8000",
    "damage_chest_light_10",
    "damage_chest_light_500",
    "damage_chest_light_1000",
    "damage_chest_light_2000",
    "damage_chest_light_4000",
    "damage_chest_light_8000",
    "damage_chest_heavy_10",
    "damage_chest_heavy_500",
    "damage_chest_heavy_1000",
    "damage_chest_heavy_2000",
    "damage_chest_heavy_4000",
    "damage_chest_heavy_8000",
    "damage_head_10",
    "damage_head_4000",
    "fire_cycle",
    "magazine",
    "spare_magazines",
    "reload_empty",
    "reload_tactical",
    "low_ammo",
    "reload_low_ammo",
    "reload_empty_bipod",
    "reload_tactical_bipod",
    "reload_low_ammo_bipod",
    "spread",
    "recoil_vertical_lo",
    "recoil_vertical_hi",
    "recoil_lateral_lo",
    "recoil_lateral_hi",
    "recoil_aim_punch_lo",
    "recoil_aim_punch_hi",
    "recoil_additive_factor",
    "recoil_rest_rate",
    "recoil_rest_per_shot",
    "recoil_rest_delay",
    "recoil_reset_time",
    "recoil_crouch_at_200",
    "recoil_crouch_at_400",
    "recoil_crouch_at_640",
    "aimed_zoom",
    "rack",
    "cycling_burst_count",
    "cycling_burst_delay",
    "melee_range",
    "melee_damage",
    "fire_semi",
    "fire_full",
    "chamber",
    "drop_partial",
    "projectile_travels",
    "projectile_muzzle_speed",
    "projectile_gravity",
    "projectile_pellets",
    "payload_blast",
    "payload_detonate_damage",
    "payload_detonate_radius",
    "payload_detonate_penetration_radius",
    "payload_arming_distance",
    "payload_dud",
    "payload_impact_damage",
    "payload_smoke",
    "payload_incendiary",
    "payload_flash",
    "carriage_underbarrel",
    "carriage_switch_to",
    "carriage_switch_back",
    "carriage_ammo_shared",
    "carriage_one_shot",
    "carriage_reloadable",
    "carriage_rounds_carried",
    "cycling_automatic",
    "cycling_semi",
    "cycling_burst",
    "cycling_bolt",
    "cycling_pump",
    "cycling_round_by_round",
    "cycling_closed_bolt",
    "ability_silencer",
    "ability_flashlight",
    "ability_laser",
)

# One server tick, and the 3 decimals the measured reloads are cut to.
_TICK = weapon_timings.TICK + 1e-3


def _theater(text: str = THEATER) -> theater_files.Theater:
    files = {"default.theater": text.encode("latin-1"), "base.theater": BASE.encode("latin-1")}
    return theater_files.load(files.get, "default.theater")


@pytest.fixture(scope="module")
def doc() -> dict[str, Any]:
    return ws.table(_theater())


def _at(vector: np.ndarray, name: str) -> float:
    return float(vector[ws.LAYOUT.index(name)])


def _raw(doc: dict[str, Any], weapon: str, upgrades: list[str] | None = None) -> dict[str, float]:
    return ws.raw_values(doc, ws.configure(doc, weapon, upgrades or []))


_SCALES = {name: dict(zip(("kind", "lo", "hi"), scale, strict=True)) for name, scale in ws.SCALES.items()}


def _log_scaled(x: float, lo: float, hi: float) -> float:
    return 2 * (math.log1p(x) - math.log1p(lo)) / (math.log1p(hi) - math.log1p(lo)) - 1


def test_the_layout_names_every_value_in_order() -> None:
    assert ws.LAYOUT == LAYOUT
    assert ws.ARMOUR_LAYOUT == ("armour_chest", "armour_stomach", "armour_head")


def test_an_upgrade_changes_the_magazine_and_the_aimed_zoom(doc: dict[str, Any]) -> None:
    bare = _raw(doc, "weapon_testrifle")
    upgraded = _raw(doc, "weapon_testrifle", ["magazine_test", "optic_test"])
    assert bare["magazine"] == 30
    assert upgraded["magazine"] == 45
    # Iron sights: 90 - 20 = 70 degrees aimed; the optic: its scope FOV of 20 degrees for this weapon.
    assert bare["aimed_zoom"] == pytest.approx(1 / math.tan(math.radians(35)))
    assert upgraded["aimed_zoom"] == pytest.approx(1 / math.tan(math.radians(10)))
    assert ws.SCALES["magazine"] == ("log1p", 0.0, 250.0)
    plain = ws.vector(doc, "weapon_testrifle")
    both = ws.vector(doc, "weapon_testrifle", ["magazine_test", "optic_test"])
    assert _at(plain, "magazine") == pytest.approx(_log_scaled(30, 0, 250), abs=1e-6)
    assert _at(both, "magazine") == pytest.approx(_log_scaled(45, 0, 250), abs=1e-6)
    assert _at(both, "aimed_zoom") == pytest.approx(_log_scaled(upgraded["aimed_zoom"], 1, 32), abs=1e-6)
    assert _at(plain, "aimed_zoom") < _at(both, "aimed_zoom")


def test_an_optic_takes_its_scope_for_the_weapon_or_else_its_own(doc: dict[str, Any]) -> None:
    assert _raw(doc, "weapon_testrifle", ["optic_test"])["aimed_zoom"] == pytest.approx(1 / math.tan(math.radians(10)))
    assert _raw(doc, "weapon_testsmg", ["optic_test"])["aimed_zoom"] == pytest.approx(1 / math.tan(math.radians(15)))


def test_an_ammo_override_changes_the_damage_samples(doc: dict[str, Any]) -> None:
    ball = ws.vector(doc, "weapon_testrifle")
    ap = ws.vector(doc, "weapon_testrifle", ["ammo_ap_test"])
    # The ball round from the base file: 100 health at 10 units, 40 at 4000.
    assert _at(ball, "damage_chest_none_10") == pytest.approx(1.0)
    assert _at(ball, "damage_chest_none_4000") == pytest.approx(40 / 100 * 2 - 1)
    # The AP round's own curve, 60 at 0 and 50 at 2000, replaces the imported one: 50 at 4000, not 40.
    assert _at(ap, "damage_chest_none_10") == pytest.approx(60 / 100 * 2 - 1)
    assert _at(ap, "damage_chest_none_2000") == pytest.approx(50 / 100 * 2 - 1)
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


def test_the_armour_vector_holds_the_hit_group_factors(doc: dict[str, Any]) -> None:
    np.testing.assert_allclose(ws.armour_vector(doc, "sec_light_armor"), [0.0, 0.0, 1.0])
    np.testing.assert_allclose(ws.armour_vector(doc, "sec_heavy_armor"), [-0.6, -0.6, 1.0], atol=1e-6)
    np.testing.assert_allclose(ws.armour_vector(doc, None), [1.0, 1.0, 1.0])


def test_a_weapon_without_its_own_reloads_takes_the_class_stand_in(doc: dict[str, Any]) -> None:
    # The smg is in no stand-in list: the interim table gives it the measured ump45's reloads and rack.
    assert ws.stand_in(doc, "weapon_testsmg") == ws.INTERIM_STAND_INS["smg"] == "weapon_ump45"
    smg = _raw(doc, "weapon_testsmg")
    assert (smg["reload_empty"], smg["reload_tactical"], smg["rack"]) == (3.3437, 2.5468, 1.1718)
    assert smg["spare_magazines"] == 3


def test_the_kit_stand_in_comes_before_the_class_one(doc: dict[str, Any]) -> None:
    # The m1a1's class would give the m4a1; the kits' stand-in is the ump45. The m1a1 has its own measured times.
    assert ws.stand_in(doc, "weapon_m1a1") == "weapon_ump45"
    m1a1 = _raw(doc, "weapon_m1a1")
    # Within a tick of the measured times: the gun plays the derived ones.
    assert (m1a1["reload_empty"], m1a1["reload_tactical"], m1a1["rack"]) == pytest.approx(
        (4.078, 2.468, 1.5), abs=_TICK
    )


def test_a_stand_in_fills_only_the_fields_a_weapon_lacks(doc: dict[str, Any]) -> None:
    # The testsmg has no measurement, so it takes the reload times and the rack from the ump45. The theater gives
    # the chamber: a closed bolt when the key is unset.
    played = ws.gun(doc, ws.configure(doc, "weapon_testsmg"))
    assert (played.empty, played.tactical, played.chamber, played.rack) == (3.3437, 2.5468, True, 1.1718)
    # The m14 has all its own times (the TUG measurement) and takes nothing from the m4a1.
    m14 = _raw(doc, "weapon_m14")
    assert (m14["reload_empty"], m14["reload_tactical"], m14["rack"]) == pytest.approx((3.015, 3.015, 1.5), abs=_TICK)
    assert _at(ws.vector(doc, "weapon_m14"), "chamber") == 1.0


def test_the_theater_gives_cycle_magazine_and_spares_and_the_measured_row_the_reloads(doc: dict[str, Any]) -> None:
    # The measured m4a1 row carries 3 spares at 740 rounds a minute; this theater gives 4 at 750.
    m4 = ws.gun(doc, ws.configure(doc, "weapon_m4a1"))
    assert (m4.cycle, m4.magazine, m4.spares) == (60 / 750, 30, 4)
    assert (m4.tactical, m4.empty, m4.rack) == pytest.approx((2.843, 2.843, 2.25), abs=_TICK)
    assert _raw(doc, "weapon_m4a1")["spare_magazines"] == 4.0


def test_a_theater_that_loads_a_measured_weapon_the_other_way_is_refused() -> None:
    text = THEATER.replace('"spread" "0.2 0.2"', '"spread" "0.2 0.2"\n                "singleReload" "1"')
    assert text != THEATER
    with pytest.raises(ws.WeaponStatsError, match="different ways"):
        ws.table(_theater(text))


def test_a_magazine_fed_shotgun_reloads_by_magazine(doc: dict[str, Any]) -> None:
    # Its class stand-in, the m590, loads round by round; without singleReload it takes a magazine stand-in.
    assert not ws.single_reload(doc, "weapon_testauto")
    assert ws.stand_in(doc, "weapon_testauto") == ws.INTERIM_BY_FEED[False] == "weapon_m4a1"
    played = ws.gun(doc, ws.configure(doc, "weapon_testauto"))
    assert (played.round_by_round, played.magazine, played.spares) == (False, 8, 5)
    auto = _raw(doc, "weapon_testauto")
    assert (auto["reload_empty"], auto["reload_tactical"], auto["spare_magazines"]) == (2.8437, 2.8437, 5.0)
    assert auto["fire_cycle"] == pytest.approx(60 / 300)


def test_a_round_by_round_weapon_takes_the_stand_in_cycle_and_loading_times(doc: dict[str, Any]) -> None:
    # The pump has no rounds_per_minute: the m590's measured cycle, loading times and rack.
    pump = _raw(doc, "weapon_testpump")
    assert pump["fire_cycle"] == 0.9201
    # Six rounds and the end phase. Only a gun with the theater's `tacticalreload` has a longer start when it is dry.
    assert pump["reload_empty"] == pytest.approx(1.125 + 0.7343 * 5 + 0.328)
    assert pump["reload_tactical"] == pytest.approx(1.125 + 0.7343 * 5 + 0.328)
    assert pump["rack"] == 2.1718
    # Its 24 spares are loose rounds, not magazines.
    assert pump["spare_magazines"] == 0.0
    # A reload upgrade speeds up each part of a round-by-round load too.
    quick = _raw(doc, "weapon_testpump", ["perk_quick_reload"])
    assert quick["reload_empty"] == pytest.approx(pump["reload_empty"] / 1.5)


def test_reload_upgrades_divide_the_reloads_and_speed_reload_drops_the_magazine(doc: dict[str, Any]) -> None:
    quick = _raw(doc, "weapon_testsmg", ["perk_quick_reload"])
    speed = _raw(doc, "weapon_testsmg", ["weapon_mod_speed_reload"])
    assert (quick["reload_empty"], quick["reload_tactical"]) == pytest.approx((3.3437 / 1.5, 2.5468 / 1.5))
    assert (speed["reload_empty"], speed["reload_tactical"]) == pytest.approx((3.3437 / 2, 2.5468 / 2))
    assert _at(ws.vector(doc, "weapon_testsmg", ["perk_quick_reload"]), "drop_partial") == -1.0
    assert _at(ws.vector(doc, "weapon_testsmg", ["weapon_mod_speed_reload"]), "drop_partial") == 1.0


def test_a_skin_with_a_reload_speed_loads_faster(doc: dict[str, Any]) -> None:
    fast = _raw(doc, "weapon_testsmg", ["skin_fast_test"])
    assert fast["reload_tactical"] == pytest.approx(_raw(doc, "weapon_testsmg")["reload_tactical"] / 1.5)


def test_grips_and_stocks_scale_the_kick_with_the_keys_the_engine_reads(doc: dict[str, Any]) -> None:
    # The engine multiplies the vertical kick by recoil_lateral_frac and the lateral kick by recoil_vertical_frac.
    both = _raw(doc, "weapon_testrifle", ["grip_test", "stock_test"])
    got = [both[f"recoil_{n}_{e}"] for n in ("vertical", "lateral") for e in ("lo", "hi")]
    assert got == pytest.approx([2 * 0.56, 4 * 0.56, -1 * 0.425, 1.5 * 0.425])
    assert ws.configure(doc, "weapon_testrifle", ["grip_test", "stock_test"]).weight == 2.0


def test_a_choke_narrows_the_spread_and_a_bolt_speed_shortens_only_the_cocking(doc: dict[str, Any]) -> None:
    bare, choked = _raw(doc, "weapon_testpump"), _raw(doc, "weapon_testpump", ["choke_test"])
    assert choked["spread"] == pytest.approx(0.55 * bare["spread"])
    slow = {**doc, "weapons": {**doc["weapons"]}}
    pump = doc["weapons"]["weapon_testpump"]
    slow["weapons"]["weapon_testpump"] = {**pump, "values": {**pump["values"], "fire_cycle": 0.2}}
    got = ws.raw_values(slow, ws.configure(slow, "weapon_testpump", ["choke_test"]))["fire_cycle"]
    assert got == pytest.approx(0.2 + (bare["fire_cycle"] - 0.2) / 1.4)


def test_a_sling_speeds_up_its_own_gun_and_the_other_gun_of_a_switch(doc: dict[str, Any]) -> None:
    bare = ws.gun(doc, ws.configure(doc, "weapon_testrifle"))
    slung = ws.gun(doc, ws.configure(doc, "weapon_testrifle", ["sling_test"]))
    assert bare.draw is not None
    assert slung.draw == pytest.approx(bare.draw / 1.5)
    assert slung.holster == pytest.approx((bare.draw if bare.holster is None else bare.holster) / 1.5)
    assert (slung.next_draw_rate, slung.previous_holster_rate) == (1.25, 2.0)


def test_weapon_mods_replace_the_values_of_the_named_weapon(doc: dict[str, Any]) -> None:
    configured = ws.configure(doc, "weapon_testrifle", ["rate_test"])
    assert ws.raw_values(doc, configured)["fire_cycle"] == pytest.approx(60 / 1200)
    assert configured.silenced


def test_a_silencer_changes_no_number_of_the_gun(doc: dict[str, Any]) -> None:
    configured = ws.configure(doc, "weapon_testrifle", ["silencer_test"])
    assert configured.silenced
    assert ws.raw_values(doc, configured) == _raw(doc, "weapon_testrifle")


def test_spread_and_recoil_come_from_the_simulator_recoil_table(doc: dict[str, Any]) -> None:
    rifle = _raw(doc, "weapon_testrifle")
    # The second of the three spread angles, the one to the side, as the simulator reads it.
    assert rifle["spread"] == pytest.approx(0.3)
    got = [rifle[f"recoil_{n}_{e}"] for n in ("vertical", "lateral", "aim_punch") for e in ("lo", "hi")]
    assert got == pytest.approx([2.0, 4.0, -1.0, 1.5, 0.4, 0.6])
    # The rest rate the theater sets, and the engine's defaults for the rest.
    assert rifle["recoil_rest_rate"] == 6.0
    assert rifle["recoil_additive_factor"] == 1.0
    assert rifle["recoil_reset_time"] == pytest.approx(0.2)


def test_recoil_curves_are_read_at_fixed_carried_weights(doc: dict[str, Any]) -> None:
    rifle = _raw(doc, "weapon_testrifle")
    assert [rifle[f"recoil_crouch_at_{w}"] for w in ws.RECOIL_WEIGHTS] == pytest.approx([0.95, 0.9, 0.8])
    # A curve the theater leaves empty is 1.
    smg = _raw(doc, "weapon_testsmg")
    assert [smg[f"recoil_crouch_at_{w}"] for w in ws.RECOIL_WEIGHTS] == [1.0, 1.0, 1.0]


def test_the_class_one_hot_and_fire_flags_come_from_the_theater(doc: dict[str, Any]) -> None:
    smg = ws.vector(doc, "weapon_testsmg")
    hot = [name for name in ws.LAYOUT if name.startswith("class_") and _at(smg, name) == 1.0]
    assert hot == ["class_smg"]
    assert (_at(smg, "fire_semi"), _at(smg, "fire_full")) == (-1.0, 1.0)
    rifle = ws.vector(doc, "weapon_testrifle")
    assert (_at(rifle, "fire_semi"), _at(rifle, "fire_full")) == (1.0, 1.0)
    assert _raw(doc, "weapon_testsmg")["fire_cycle"] == pytest.approx(60 / 900)


def test_the_mechanic_descriptors_are_in_the_layout_and_zero(doc: dict[str, Any]) -> None:
    configured = ws.configure(doc, "weapon_testrifle", ["underbarrel_test"])
    assert configured.underbarrel == "weapon_testlauncher"
    vector = ws.vector(doc, "weapon_testrifle", ["underbarrel_test"])
    for block, names in ws.DESCRIPTOR_BLOCKS:
        for name in names:
            # The burst flag is played, so it reads -1 for a weapon with no burst mode.
            assert _at(vector, f"{block}_{name}") == (-1.0 if (block, name) == ("cycling", "burst") else 0.0)
    assert len(vector) == len(ws.LAYOUT) == len(set(ws.LAYOUT))


def test_an_upgrade_without_vector_keys_changes_nothing(doc: dict[str, Any]) -> None:
    np.testing.assert_array_equal(
        ws.vector(doc, "weapon_testrifle", ["compensator_test"]), ws.vector(doc, "weapon_testrifle")
    )


def test_an_illegal_configuration_is_refused(doc: dict[str, Any]) -> None:
    with pytest.raises(ws.WeaponStatsError, match="does not fit"):
        ws.configure(doc, "weapon_testsmg", ["magazine_test"])
    # Only firearms are in the table.
    with pytest.raises(ws.WeaponStatsError, match="no firearm"):
        ws.configure(doc, "weapon_testknife")
    with pytest.raises(ws.WeaponStatsError, match="no upgrade"):
        ws.configure(doc, "weapon_testrifle", ["optic_missing"])
    # An empty allowed_weapons list fits no weapon.
    with pytest.raises(ws.WeaponStatsError, match="does not fit"):
        ws.configure(doc, "weapon_testrifle", ["magazine_everywhere_test"])
    with pytest.raises(ws.WeaponStatsError, match="same slot"):
        ws.configure(doc, "weapon_testsmg", ["perk_quick_reload", "weapon_mod_speed_reload"])
    with pytest.raises(ws.WeaponStatsError, match="locks the slot"):
        ws.configure(doc, "weapon_testrifle", ["underbarrel_test", "compensator_test"])
    with pytest.raises(ws.WeaponStatsError, match="excludes"):
        ws.configure(doc, "weapon_testrifle", ["magazine_test", "ammo_slug_test"])
    ws.configure(doc, "weapon_testrifle", ["magazine_test", "ammo_ap_test", "optic_test", "compensator_test"])


def test_the_scales_cover_legal_pairs_of_upgrades(doc: dict[str, Any]) -> None:
    configured = {(c.weapon, c.magazine, c.ammo, c.scope_fov) for c in ws.configurations(doc)}
    # The magazine and the AP round together, and the magazine and the optic together.
    assert ("weapon_testrifle", 45, "test_ap", 0.0) in configured
    assert ("weapon_testrifle", 45, "test_ball", 20.0) in configured
    # A silencer changes no number of the vector, so it adds no configuration.
    assert all("silencer_test" not in c.upgrades for c in ws.configurations(doc))


def test_the_table_regenerates_byte_identically(tmp_path: Path) -> None:
    assert ws.table_json(_theater()) == ws.table_json(_theater())
    loaded = ws.table(_theater())
    assert loaded["schema_version"] == ws.SCHEMA_VERSION
    # The firearms only: the knife is left out, and so is its round.
    assert sorted(loaded["weapons"]) == [
        "weapon_m14",
        "weapon_m1a1",
        "weapon_m4a1",
        "weapon_testauto",
        "weapon_testpump",
        "weapon_testrifle",
        "weapon_testsmg",
    ]
    # Only the rounds a weapon or an upgrade uses, and the player's factor of each hit group a round can land in
    # that the theater sets (the test theater sets these four).
    assert sorted(loaded["ammo"]) == ["test_ap", "test_ball"]
    groups = ("chest", "head", "leftleg", "stomach")
    assert sorted(loaded["player"]) == [f"damage/damagehitgroups/hitgroup_{g}" for g in groups]
    assert "compensator_test" in loaded["upgrades"]


def _reordered(text: str, sections: tuple[str, ...] = ("weapons", "ammo", "weapon_upgrades")) -> str:
    """`text` with the definitions of each of `sections`, and the weapons of each ``allowed_weapons`` list, in
    reverse order."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.strip() == '"allowed_weapons"':
            end = lines.index(line.replace('"allowed_weapons"', "}"), i)
            lines[i + 2 : end] = reversed(lines[i + 2 : end])
    for section in sections:
        start = lines.index(f'    "{section}"') + 2
        end = lines.index("    }", start)
        blocks: list[list[str]] = []
        for line in lines[start:end]:
            starts = line.startswith('        "') and not line.startswith("         ")
            if starts and (not blocks or blocks[-1][-1] == "        }"):
                blocks.append([])
            blocks[-1].append(line)
        lines[start:end] = [line for block in reversed(blocks) for line in block]
    return "\n".join(lines)


def test_a_reordered_theater_gives_the_same_bytes() -> None:
    reordered = _reordered(THEATER)
    assert reordered != THEATER
    assert sorted(reordered.split("\n")) == sorted(THEATER.split("\n"))

    # Only the hash of the merged theater, which names the source text, may differ.
    def stats(theater: theater_files.Theater) -> bytes:
        table = ws.table(theater)
        table["slots"].pop("theater")
        return dumps({k: v for k, v in table.items() if k != "theater"})

    assert stats(_theater(reordered)) == stats(_theater())


def _with_made_up_gun(doc: dict[str, Any], **values: Any) -> dict[str, Any]:
    """`doc` with one more gun, a copy of the test rifle under a new name with `values` in place of its own."""
    rifle = doc["weapons"]["weapon_testrifle"]
    made_up = {**rifle, "values": {**rifle["values"], **values}}
    slots = doc[ws.SLOTS_KEY]
    weapons = dict(slots["weapons"])
    if "weapon_testrifle" in weapons:
        weapons["weapon_madeup"] = weapons["weapon_testrifle"]
    return {
        **doc,
        "weapons": {**doc["weapons"], "weapon_madeup": made_up},
        ws.SLOTS_KEY: {**slots, "weapons": weapons},
    }


def test_a_new_gun_leaves_every_other_gun_bit_identical(doc: dict[str, Any]) -> None:
    # Faster, with a larger magazine and more spread than any gun of the table: a fitted scale would move.
    more = _with_made_up_gun(
        doc, **{"rounds_per_minute": 1500.0, "ammo_clip/clip_max_rounds": 200.0, "ballistics/spread": [9.0, 9.0, 9.0]}
    )
    assert not np.array_equal(ws.vector(more, "weapon_madeup"), ws.vector(more, "weapon_testrifle"))
    for weapon in doc["weapons"]:
        assert ws.vector(more, weapon).tobytes() == ws.vector(doc, weapon).tobytes(), weapon
    ws.check_ranges(more)
    assert ws.fingerprint() == ws.fingerprint()


def test_a_value_outside_its_range_names_the_item_and_the_value(doc: dict[str, Any]) -> None:
    over = _with_made_up_gun(doc, **{"ammo_clip/clip_max_rounds": 251.0})
    with pytest.raises(ws.WeaponStatsError, match=r"weapon_madeup.*magazine is 251, outside the range 0 to 250"):
        ws.check_ranges(over)
    with pytest.raises(ws.WeaponStatsError, match="weapon_madeup: magazine"):
        ws.vector(over, "weapon_madeup")
    ws.check_ranges(_with_made_up_gun(doc, **{"ammo_clip/clip_max_rounds": 250.0}))


def test_loading_refuses_a_table_with_a_value_outside_its_range(tmp_path: Path) -> None:
    doc = json.loads(ws.TABLE_FILE.read_text(encoding="utf-8"))
    # The magazine of the m4a1 is that of its ammunition, not its clip size: the gun's own size wins over both.
    doc["weapons"]["weapon_m4a1"]["values"]["ammo_clip/magsize_override"] = 1000.0
    path = tmp_path / "over.json"
    path.write_bytes(dumps(doc))
    (tmp_path / "over_slots.json").write_bytes(ws.weapon_slots.SLOTS_FILE.read_bytes())
    with pytest.raises(ws.WeaponStatsError, match=r"weapon_m4a1.*magazine is 1000"):
        ws.load(path)


def test_the_fingerprint_follows_the_layout_and_the_scales(
    doc: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    before, kit_before = ws.fingerprint(), ws.kit_fingerprint()
    with monkeypatch.context() as patched:
        patched.setattr(ws, "SCALES", {**ws.SCALES, "magazine": ("log1p", 0.0, 500.0)})
        assert ws.fingerprint() != before
        assert ws.kit_fingerprint() != kit_before
    with monkeypatch.context() as patched:
        patched.setattr(ws, "LAYOUT", (*ws.LAYOUT, "one_more"))
        assert ws.fingerprint() != before
    assert doc["layout"] == {"version": ws.LAYOUT_VERSION, "weapon": list(LAYOUT), "armour": list(ws.ARMOUR_LAYOUT)}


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
    ws.check_ranges(doc)
    count = 0
    for configured in ws.configurations(doc):
        vector = ws.vector(doc, configured.weapon, configured.upgrades)
        assert np.all(np.abs(vector) <= 1.5), configured
        count += 1
    for item in [None, *sorted(doc["gear"])]:
        assert np.all(np.abs(ws.armour_vector(doc, item)) <= 1.5)
    # The firearms of the TUG theater, the two knives and the defibrillator, which the theater classes as melee:
    # grenades, explosives and the healthkit are not.
    assert len(doc["weapons"]) == 113
    assert {w["class"] for w in doc["weapons"].values()} == set(ws.CLASSES)
    assert count > 2 * len(doc["weapons"])


def test_a_kit_with_an_underbarrel_differs_from_the_same_host_without_one() -> None:
    table = ws.load()
    bare = ws.kit_vector(table, "weapon_m4a1")
    under = ws.kit_vector(table, "weapon_m4a1", ["underbarrel_m203_he"])
    width = len(ws.LAYOUT)
    none_at = ws.KIT_LAYOUT.index("underbarrel_none")
    assert ws.KIT_LAYOUT.index("kit_known") == 0
    assert bare[0] == 1.0
    assert under[0] == 1.0
    assert np.array_equal(bare[1 : 1 + width], ws.vector(table, "weapon_m4a1"))
    # No underbarrel: the none flag on and a zero block.
    assert bare[none_at] == 1.0
    assert not bare[none_at + 1 : none_at + 1 + width].any()
    # With one: the flag off, the launcher's own stats and its carriage value set.
    assert under[none_at] == -1.0
    block = under[none_at + 1 : none_at + 1 + width]
    launcher = ws.vector(table, "weapon_m203_he")
    carriage = ws.LAYOUT.index("carriage_underbarrel")
    assert block[carriage] == 1.0
    assert launcher[carriage] == 0.0
    # The reload is the launcher's under this host, not the bare launcher's stand-in.
    reloads = [ws.LAYOUT.index("reload_empty"), ws.LAYOUT.index("reload_tactical")]
    own = [carriage, *reloads]
    assert np.array_equal(np.delete(block, own), np.delete(launcher, own))
    assert not np.array_equal(bare, under)


def test_the_secondary_block_holds_the_secondary_vector_or_the_none_row() -> None:
    table = ws.load()
    width = len(ws.LAYOUT)
    at = ws.KIT_LAYOUT.index("secondary_none")
    assert at + 1 + width == ws.KIT_WIDTH
    with_pistol = ws.kit_vector(table, "weapon_m4a1", secondary="weapon_m9")
    assert with_pistol[at] == -1.0
    assert np.array_equal(with_pistol[at + 1 :], ws.vector(table, "weapon_m9"))
    assert with_pistol[at + 1 :].any()
    without = ws.kit_vector(table, "weapon_m4a1")
    assert without[at] == 1.0
    assert not without[at + 1 :].any()


def test_a_played_kit_carries_the_secondary_of_each_weapon() -> None:
    table = ws.load()
    weapons = ["weapon_m16a4", "weapon_mk18"]
    guns = kits.kit_guns(weapons)
    blocks = ws.played_kit_vectors(table, weapons, guns, bullet_damage=False, secondaries=["weapon_m9", None])
    at = ws.KIT_LAYOUT.index("secondary_none")
    assert np.array_equal(blocks[0, at + 1 :], ws.vector(table, "weapon_m9"))
    assert blocks[1, at] == 1.0
    assert not blocks[1, at + 1 :].any()


def test_the_kit_fingerprint_depends_on_the_kit_layout_version(monkeypatch: pytest.MonkeyPatch) -> None:
    before = ws.kit_fingerprint()
    monkeypatch.setattr(ws, "KIT_LAYOUT_VERSION", ws.KIT_LAYOUT_VERSION + 1)
    assert ws.kit_fingerprint() != before


def test_an_unseen_kit_is_all_zero_with_the_not_known_flag() -> None:
    unknown = ws.unknown_kit()
    assert unknown.shape == (ws.KIT_WIDTH,)
    assert unknown[ws.KIT_LAYOUT.index("kit_known")] == -1.0
    assert np.count_nonzero(unknown) == 1


def test_a_kit_block_holds_no_weapon_name_or_index() -> None:
    names = " ".join(ws.KIT_LAYOUT)
    assert "weapon_" not in names
    assert not any(name.endswith(("_index", "_id")) for name in ws.KIT_LAYOUT)


def _played_scaled(scale: dict[str, Any], value: float | None) -> float:
    assert value is not None
    lo, hi = math.log1p(scale["lo"]), math.log1p(scale["hi"])
    return 2.0 * (math.log1p(value) - lo) / (hi - lo) - 1.0


@pytest.mark.parametrize("damage", [False, True])
def test_a_played_kit_block_fills_only_the_columns_the_simulator_plays(damage: bool) -> None:
    table = ws.load()
    weapons = list(kits.ATTACKER_KITS)
    guns = kits.kit_guns(weapons)
    blocks = ws.played_kit_vectors(table, weapons, guns, bullet_damage=damage)
    played = ws.played_columns(bullet_damage=damage)
    assert ("damage_chest_none_10" in played) == damage
    assert ("spread" in played) == damage
    assert not set(played) & {"rack", "aimed_zoom", "recoil_vertical_lo", "class_smg", "damage_chest_light_10"}
    width = len(ws.LAYOUT)
    for weapon, gun, block in zip(weapons, guns, blocks, strict=True):
        host = dict(zip(ws.LAYOUT, block[1 : 1 + width].tolist(), strict=True))
        assert block[0] == 1.0
        assert block[1 + width] == 1.0  # no underbarrel
        assert not block[2 + width : 2 + 2 * width].any()
        assert block[2 + 2 * width] == 1.0  # no secondary
        assert not block[3 + 2 * width :].any()
        assert all(value == 0.0 for name, value in host.items() if name not in played)
        scales = _SCALES
        assert host["fire_cycle"] == pytest.approx(_played_scaled(scales["fire_cycle"], gun.cycle), abs=1e-6)
        assert host["magazine"] == pytest.approx(_played_scaled(scales["magazine"], gun.magazine), abs=1e-6)
        assert host["chamber"] == (1.0 if gun.chamber else -1.0)
        assert host["drop_partial"] == -1.0
        if gun.round_by_round:
            assert host["spare_magazines"] == 0.0
        else:
            assert host["spare_magazines"] == pytest.approx(
                _played_scaled(scales["spare_magazines"], gun.spares), abs=1e-6
            )
            assert host["reload_empty"] == pytest.approx(_played_scaled(scales["reload_empty"], gun.empty), abs=1e-6)
            assert host["reload_tactical"] == pytest.approx(
                _played_scaled(scales["reload_tactical"], gun.tactical), abs=1e-6
            )
        if damage:
            lost = bullet_damage.health_lost(theater_values.load(), weapon, "chest", 10, "tug")
            assert host["damage_chest_none_10"] == pytest.approx(lost / 50 - 1, abs=1e-6)
            lost = bullet_damage.health_lost(theater_values.load(), weapon, "head", 4000, "tug")
            lost = lost if gun.cutoff is None or gun.cutoff >= 4000 else 0
            assert host["damage_head_4000"] == pytest.approx(lost / 50 - 1, abs=1e-6)
            want = _played_scaled(scales["spread"], math.degrees(gun.spread))
            assert host["spread"] == pytest.approx(want, abs=1e-6)
            assert host["projectile_pellets"] == pytest.approx(ws.pellet_descriptor(gun.pellets))
            assert (host["projectile_pellets"] > 0.0) == (weapon == "weapon_m590")


def test_the_played_spares_are_the_played_gun_not_the_table() -> None:
    table = ws.load()
    (gun,) = kits.kit_guns(["weapon_m16a4"])
    block = ws.played_vector(table, "weapon_m16a4", gun, bullet_damage=False)
    spares = block[ws.LAYOUT.index("spare_magazines")]
    assert spares == pytest.approx(_played_scaled(_SCALES["spare_magazines"], gun.spares), abs=1e-6)


@pytest.mark.parametrize("chamber_time", [None, 0.75])
def test_a_round_by_round_gun_reads_the_time_it_takes_to_load_its_whole_tube(chamber_time: float | None) -> None:
    table = ws.load()
    (measured,) = kits.kit_guns(["weapon_m590"])
    assert measured.round_by_round
    gun = measured if chamber_time is None else replace(measured, chamber_time=chamber_time)
    assert gun.first_round is not None
    assert gun.per_round is not None
    assert gun.magazine is not None
    block = ws.played_vector(table, "weapon_m590", gun, bullet_damage=False)
    host = dict(zip(ws.LAYOUT, block.tolist(), strict=True))
    assert gun.finish is not None
    dry = (gun.chamber_time or 0.0) + gun.first_round + gun.per_round * (gun.magazine - 1) + gun.finish
    # With a round in the chamber the start loads the first round, as the engine timed it: 5.859 s for 8 rounds.
    chambered = gun.first_round + gun.per_round * (gun.magazine - 2) + gun.finish
    assert chambered == pytest.approx(5.859, abs=0.01)
    scales = _SCALES
    assert host["reload_tactical"] == pytest.approx(_played_scaled(scales["reload_tactical"], chambered), abs=1e-6)
    assert host["reload_empty"] == pytest.approx(_played_scaled(scales["reload_empty"], dry), abs=1e-6)
    assert host["spare_magazines"] == 0.0


def test_every_gun_row_is_the_stat_table_row_before_the_stand_ins_fill_it() -> None:
    from mapgen.sim.guns import GUNS, MEASURED, magazine_of, measured_magazine  # noqa: PLC0415

    doc = ws.load()
    assert set(GUNS) == set(MEASURED)
    for weapon, row in GUNS.items():
        values = doc["weapons"][weapon]["values"]
        ammo = doc["ammo"][doc["weapons"][weapon]["ammo"].lower()]
        own = values.get("ammo_clip/magsize_override")
        clip = int(values["ammo_clip/clip_max_rounds"])
        own = measured_magazine(weapon, None if own is None else int(own))
        assert row.magazine == magazine_of(ammo, clip, own), weapon
        assert row.spares == int(values["ammo_clip/clip_default"]), weapon
        assert row.round_by_round == bool(values.get("ballistics/singlereload", 0.0)), weapon
        if "rounds_per_minute" in values and not row.round_by_round:
            assert row.cycle == pytest.approx(60.0 / values["rounds_per_minute"]), weapon
        if row.round_by_round:
            # A tube-fed gun fires at the cycle the engine measured, which the theater's rate does not give.
            assert row.cycle == MEASURED[weapon].cycle, weapon
        # The engine-measured fields are the ones of the measured table, untouched by the theater; the reloads
        # and the rack the models give are within a tick of it.
        for field in ("first_round", "per_round", "interrupt"):
            assert getattr(row, field) == getattr(MEASURED[weapon], field), (weapon, field)
        # (`test_weapon_timings` compares the empty reloads and the racks: an old run timed the tactical reload or the
        # redraw of some weapons.)
        tactical = MEASURED[weapon].tactical
        assert row.tactical == (tactical if tactical is None else pytest.approx(tactical, abs=_TICK)), weapon


def test_every_gun_row_plays_as_the_stat_table_gun_once_its_stand_in_fills_it() -> None:
    from mapgen.sim.guns import GUNS, MEASURED  # noqa: PLC0415

    doc = ws.load()
    for weapon, row in GUNS.items():
        source = ws.stand_in(doc, weapon)
        (filled,) = kits.kit_guns([weapon], GUNS, sources={weapon: source} if source != weapon else {})
        # The stand-in fills the rows' reloads and racks: that is what the vector reads.
        played = ws.gun(doc, ws.configure(doc, weapon))
        # A pump or bolt weapon with no rate in the theater and no measured cycle takes its stand-in's cycle.
        if row.cycle is None:
            assert played.cycle == MEASURED[source].cycle, weapon
            filled = replace(filled, cycle=played.cycle)
        # The played gun also carries the default kit gear's extra ammo, pinned in its own tests.
        assert replace(played, spares=row.spares) == filled, weapon
        assert (played.spares or 0) >= (row.spares or 0), weapon


def test_the_kit_rows_of_the_firearms_hold_the_stat_table_values() -> None:
    from mapgen.sim import kit_values  # noqa: PLC0415

    doc, kit = ws.load(), kit_values.load()
    rows = kit["weapons"]
    assert isinstance(rows, dict)
    for weapon, row in rows.items():
        table_row = doc["weapons"].get(weapon)
        if table_row is None:
            continue
        assert row["ammo_clip/ammo_type"]["value"] == table_row["ammo"], weapon
        for key, value in table_row["values"].items():
            if key in ws._KIT_TABLE_KEYS or key.startswith(ws._KIT_TABLE_PREFIXES):
                assert row[key]["value"] == value, (weapon, key)
    # Rebuilding from the table changes nothing in the committed document.
    assert kit_values.to_bytes(ws.kit_values_from_table(kit, doc)) == kit_values.to_bytes(kit)


def test_a_key_the_table_leaves_unset_is_dropped_from_the_kit_row() -> None:
    doc = {
        "theater": {"file": "t.theater"},
        "weapons": {"weapon_a": {"ammo": "ball", "values": {"rounds_per_minute": 600.0}}},
    }
    kit = {
        "weapons": {
            "weapon_a": {
                "rounds_per_minute": {"file": "old", "key": "k", "value": 500},
                "recoil/recoil_rest_rate": {"file": "old", "key": "k", "value": 9},
                "ballistics/maxrange": {"file": "old", "key": "k", "value": 100},
            },
            "weapon_b": {"rounds_per_minute": {"file": "old", "key": "k", "value": 1}},
        }
    }
    out = ws.kit_values_from_table(kit, doc)["weapons"]
    assert out["weapon_a"]["rounds_per_minute"] == {
        "file": "t.theater",
        "key": "theater/weapons/weapon_a/rounds_per_minute",
        "value": 600,
    }
    assert out["weapon_a"]["ammo_clip/ammo_type"]["value"] == "ball"
    assert "recoil/recoil_rest_rate" not in out["weapon_a"]
    assert out["weapon_a"]["ballistics/maxrange"]["value"] == 100
    assert out["weapon_b"] == kit["weapons"]["weapon_b"]


def test_the_kit_document_names_the_table_its_firearm_rows_came_from() -> None:
    import hashlib  # noqa: PLC0415

    from mapgen.sim import kit_values  # noqa: PLC0415

    assert kit_values.load()["weapon_table_sha256"] == hashlib.sha256(ws.TABLE_FILE.read_bytes()).hexdigest()


def test_a_measured_time_leaves_the_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    before, kit_before = ws.fingerprint(), ws.kit_fingerprint()
    monkeypatch.setattr(guns, "TUG_TIMES", {**guns.TUG_TIMES, "weapon_ak74": (2.282, 2.281, 2.1875)})
    assert (ws.fingerprint(), ws.kit_fingerprint()) == (before, kit_before)


def _geared_doc(rig: str, *, pistols_first: bool = False) -> dict[str, Any]:
    """The test table with a vest that carries extra ammo, a tube pump with no default spares and a pistol."""
    text = THEATER.replace('"clip_default" "24"', '"clip_default" "0"')
    text = text.replace('"weapon_class" "smg"', '"weapon_class" "pistol"')
    # The pistol sits in the secondary slot and the other guns in the primary slot, unless a test swaps them.
    text = text.replace('"import" "weapon_base"', '"import" "weapon_base"\n            "weapon_slot" "primary"')
    first, second = text.split('"weapon_testsmg"\n        {', 1)
    second = second.replace('"weapon_slot" "primary"', '"weapon_slot" "secondary"', 1)
    text = f'{first}"weapon_testsmg"\n        {{{second}'
    if pistols_first:
        text = text.replace('"weapon_slot" "primary"', '"weapon_slot" "x"')
        text = text.replace('"weapon_slot" "secondary"', '"weapon_slot" "primary"')
        text = text.replace('"weapon_slot" "x"', '"weapon_slot" "secondary"')
    vest = f'"player_gear"\n    {{\n        "{rig}"\n        {{\n            "gear_slot" "vest"\n'
    vest += '            "extra_ammo"\n            {\n'
    vest += '                "primary" "2"\n                "secondary" "3"\n'
    vest += '                "explosive"\n                {\n                    "6" "3"\n                }\n'
    vest += "            }\n        }\n"
    return ws.table(_theater(text.replace('"player_gear"\n    {\n', vest, 1)))


def test_the_table_holds_the_extra_ammo_counts_of_the_gear() -> None:
    doc = _geared_doc(ws.KIT_GEAR)
    assert doc["gear"][ws.KIT_GEAR] == {"extra_ammo/primary": 2.0, "extra_ammo/secondary": 3.0}


def test_a_gear_with_extra_ammo_adds_magazines_for_a_magazine_weapon_and_a_pistol() -> None:
    doc = _geared_doc(ws.KIT_GEAR)
    assert ws.gun(doc, ws.configure(doc, "weapon_testauto")).spares == 5 + 2
    assert ws.gun(doc, ws.configure(doc, "weapon_testsmg")).spares == 3 + 3


def test_the_extra_magazines_follow_the_slot_and_not_the_class_of_the_weapon() -> None:
    # Pistols in the primary slot and rifles in the secondary slot swap the two counts of the vest.
    doc = _geared_doc(ws.KIT_GEAR, pistols_first=True)
    assert doc["weapons"]["weapon_testsmg"]["class"] == "pistol"
    assert ws.gun(doc, ws.configure(doc, "weapon_testauto")).spares == 5 + 3
    assert ws.gun(doc, ws.configure(doc, "weapon_testsmg")).spares == 3 + 2


def test_a_launcher_in_the_explosive_slot_gets_no_magazines_from_the_vest() -> None:
    # The theater gives the M79 the class of a sniper rifle, puts it in the explosive slot, and gives it 6 rounds.
    doc = ws.load()
    assert doc["weapons"]["weapon_m79"]["class"] == "sniper_rifle"
    assert ws.gun(doc, ws.configure(doc, "weapon_m79")).spares == 6
    assert ws.gun(doc, ws.configure(doc, "weapon_pecheneg")).spares == 6  # 4 and the vest's 8, up to the carry limit


def test_a_table_and_slots_of_two_theaters_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim import weapon_slots  # noqa: PLC0415

    other = {**weapon_slots.load(), "theater": {"file": "other.theater", "merged_sha256": "0" * 64}}
    monkeypatch.setattr(weapon_slots, "load", lambda _path: other)
    with pytest.raises(ws.WeaponStatsError, match="different theaters"):
        ws.load()


def test_a_table_written_to_another_path_loads_with_its_own_slots(tmp_path: Path) -> None:
    (tmp_path / "default.theater").write_text(THEATER, encoding="latin-1")
    (tmp_path / "base.theater").write_text(BASE, encoding="latin-1")
    out = tmp_path / "out.json"
    assert ws.main([str(tmp_path / "default.theater"), str(out)]) == 0
    slots = ws.load(out)[ws.SLOTS_KEY]
    assert slots["theater"]["file"] == "default.theater"
    assert slots["theater"] != ws.load()[ws.SLOTS_KEY]["theater"]


def test_a_gear_with_extra_ammo_gives_a_round_by_round_weapon_loose_rounds_by_the_tube() -> None:
    doc = _geared_doc(ws.KIT_GEAR)
    tube = ws.gun(doc, ws.configure(doc, "weapon_testpump"))
    assert (tube.round_by_round, tube.magazine, tube.spares) == (True, 6, 2 * 6)
    assert _raw(doc, "weapon_testpump")["spare_magazines"] == 0.0


def test_a_theater_without_the_kit_gear_leaves_the_spares_as_the_weapon_says() -> None:
    doc = _geared_doc("sec_other_vest")
    assert ws.gun(doc, ws.configure(doc, "weapon_testauto")).spares == 5
    assert ws.gun(doc, ws.configure(doc, "weapon_testpump")).spares == 0


def test_a_drawn_weapon_that_starts_with_no_default_spares_reloads_from_the_gear_rounds() -> None:
    doc = _geared_doc(ws.KIT_GEAR)
    played = ws.gun(doc, ws.configure(doc, "weapon_testpump"))
    start = guns_tables_start(played)
    assert start == 12
    assert guns_tables_start(ws.gun(_geared_doc("sec_other_vest"), ws.configure(doc, "weapon_testpump"))) == 0


def guns_tables_start(played: guns.Gun) -> int:
    from mapgen.sim import jaxguns  # noqa: PLC0415

    return int(np.asarray(jaxguns.gun_tables([played]).start_mags)[0, 0])


def test_the_committed_table_pins_the_extra_ammo_of_the_gear_items_that_carry_some() -> None:
    gear = ws.load()["gear"]
    counts = {
        name: (item["extra_ammo/primary"], item["extra_ammo/secondary"])
        for name, item in gear.items()
        if "extra_ammo/primary" in item
    }
    assert counts == {
        "ins_chest_carrier": (3.0, 4.0),
        "ins_chest_rig": (2.0, 2.0),
        "sec_chest_carrier": (4.0, 4.0),
        "sec_chest_rig": (2.0, 2.0),
        "sec_medic_tactical_carrier": (8.0, 8.0),
        "sec_tactical_carrier": (8.0, 8.0),
    }


def test_a_drawn_ksg_starts_with_loose_rounds_from_the_gear_and_can_reload() -> None:
    doc = ws.load()
    assert doc["weapons"]["weapon_ksg"]["values"]["ammo_clip/clip_default"] == 0.0
    played = ws.gun(doc, ws.configure(doc, "weapon_ksg"))
    # The vest's tubes hold more shells than the ammunition's carry limit allows.
    assert (played.round_by_round, played.magazine, played.spares) == (True, 14, 72)


def test_every_gun_of_the_committed_table_has_times_of_its_own() -> None:
    ws.check_timings(ws.load())


def test_a_gun_with_no_times_is_an_error_that_names_it() -> None:
    table = ws.load()
    new = {**table["weapons"]["weapon_m4a1"]}
    with pytest.raises(ws.WeaponStatsError, match=r"weapon_new_gun \(.*tactical"):
        ws.check_timings({**table, "weapons": {**table["weapons"], "weapon_new_gun": new}})


def test_the_magazines_are_the_ones_the_game_fired_and_the_upgrades_bring_their_own() -> None:
    # An emptied full gun in the game. The ammunition of the glock17 says 15, of the mp40, sterling and c96 30.
    table = ws.load()
    fired = {"glock17": 17, "mp40": 32, "sterling": 34, "c96carbine": 20, "enfield": 10, "uzi": 30, "m16a1": 30}
    assert {w: ws.gun(table, ws.configure(table, f"weapon_{w}")).magazine for w in fired} == fired
    # M110: 10 rounds, 20 with the AP or HP ammunition (engine check of the magazine after a reload).
    m110 = "weapon_sandstorm_m110"
    assert ws.gun(table, ws.configure(table, m110)).magazine == 10
    assert ws.gun(table, ws.configure(table, m110, ["ammo_ap_m14"])).magazine == 20


def test_a_foregrip_changes_the_mode_change_of_the_gun_whose_model_has_its_own_sequence() -> None:
    doc = ws.load()
    bare = ws.gun(doc, ws.configure(doc, "weapon_mini14"))
    grip = ws.gun(doc, ws.configure(doc, "weapon_mini14", ("underbarrel_foregrip_sec2",)))
    # The model's two sequences: 22 and 23 frames at 30 a second.
    assert bare.played_mode_change == pytest.approx(0.7343)
    assert grip.played_mode_change == pytest.approx(0.7812)
