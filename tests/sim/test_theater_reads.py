"""The simulator's weight motion plays the numbers read from the theater (`mapgen.sim.theater_reads`)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mapgen.analyze.output import dumps
from mapgen.build import theater as theater_files
from mapgen.sim import theater_reads, weightmotion

THEATER = Path(
    "/workspace/ref/tug2/theaters/vendor/tug-scripts-3.9/theater_tug_39_medicbomber_12p_default_checkpoint.theater"
)
READS = theater_reads.load()
CURVES = READS["player"]["curves"]


def _points(name: str) -> list[tuple[float, float]]:
    return [(p["x"], p["y"]) for p in CURVES[name]]


def test_the_heaviest_kit_is_the_theaters_maximum_weight() -> None:
    assert READS["player"]["max_weight"]["value"] == weightmotion.MAX_WEIGHT
    assert READS["player"]["min_weight"]["value"] == weightmotion.ACCELERATION[0][0]


@pytest.mark.parametrize(
    ("curve", "points"),
    [
        ("speed/AccelerationByWeight", weightmotion.ACCELERATION),
        ("speed/DecelerationByWeight", weightmotion.DECELERATION),
        ("speed/FrictionByWeight", weightmotion.FRICTION),
    ],
)
def test_weight_motion_curves_match_the_theater_at_every_point(
    curve: str, points: tuple[tuple[float, float], ...]
) -> None:
    assert list(points) == _points(curve)


def test_every_melee_weapon_has_range_and_damage_with_a_source() -> None:
    melee = {n: w["melee"] for n, w in READS["weapons"].items() if "melee" in w}
    assert {"weapon_kabar", "weapon_gurkha"} <= set(melee)
    for stats in melee.values():
        assert stats["MeleeRange"]["value"] > 0
        assert stats["MeleeDamage"]["value"] > 0
        assert stats["MeleeRange"]["source"].startswith("theater_tug_39_")


def test_every_optic_gives_a_field_of_view_and_the_bipod_a_rule() -> None:
    assert READS["optics"]["optic_acog"]["fov"]["fov_wpn_scope"]["value"] == 14.0
    assert READS["optics"]["optic_scope_7x"]["fov"]["fov_wpn_scope"]["value"] == 10.0
    assert READS["bipod"]["template"]["bipod_height"]["value"] > 0
    assert READS["bipod"]["upgrades"]["underbarrel_bipod"]["allowed"]
    assert [p["x"] for p in READS["player"]["curves"]["focus/FocusTimeStamina"]] == [0.0, 100.0]


@pytest.mark.skipif(not THEATER.exists(), reason="the server theater is not on this machine")
def test_the_committed_reads_are_what_the_theater_gives_twice() -> None:
    first = dumps(theater_reads.document(theater_files.load_path(THEATER)))
    second = dumps(theater_reads.document(theater_files.load_path(THEATER)))
    assert first == second == theater_reads.READS_FILE.read_bytes()


@pytest.mark.skipif(not THEATER.exists(), reason="the server theater is not on this machine")
def test_the_committed_items_are_what_the_theater_gives() -> None:
    assert dumps(theater_reads.items(theater_files.load_path(THEATER))) == theater_reads.ITEMS_FILE.read_bytes()


_RAW = """
"theater"
{
  "weapons"
  {
    "weapon_base" { "IsBase" "1" "bipod_height" "11" "bipod_length" "20"
      "sway" { "sway_radius_bipod_frac" "0.3" }
      "recoil" { "RecoilBipodFracByWeight" { "640" "0.5" "0" "0.2" } } }
    "weapon_gun" { "import" "weapon_base" "weapon_weight" "33" "rounds_per_minute" "600"
      "ballistics" { "maxrange" "7000" } }
    "weapon_knife" { "import" "weapon_base" "melee" { "MeleeRange" "70" "MeleeDamage" "55" } }
    "weapon_plain" { "import" "weapon_base" }
    "weapon_mg" { "import" "weapon_base" "weapon_abilities" "ironsight, bipod" "weapon_weight" "5"
      "ironsights" { "in_time" "0.4" "out_time" "0.3" }
      "recoil" { "recoil_ironsight_frac" "0.7" "RecoilIronSightFracByWeight" { "0" "0.8" } } }
  }
  "player_gear"
  {
    "vest" { "gear_weight" "12" "explosive_damage_frac" "0.6" }
    "belt" { "gear_weight" "0" }
    "bare" { }
  }
  "weapon_upgrades"
  {
    "optic_a" { "upgrade_slot" "optics" "allowed_weapons" { "weapon" "weapon_z" "weapon" "weapon_a" }
      "optics" { "optic_reticle_size" "0.2" }
      "optics_fov_override" { "fov_wpn_scope" "9" "weapon_gun" "" } }
    "side_a" { "upgrade_slot" "sidemount" "optics_fov_override" { "fov_wpn_scope" "1" } }
    "heavy_mod" { "weight" "2" }
    "light_mod" { "weight" "0" }
    "pod" { "weapon_abilities" "bipod" "allowed_weapons" { "weapon" "weapon_gun" } }
  }
  "player_settings"
  {
    "weight" { "min_weight" "50" "max_weight" "700" }
    "speed" { "FrictionByWeight" { "640" "5" "60" "4" } }
  }
}
"""


# The keyvalues reader wants one pair per line.
_SYNTHETIC = re.sub(r'("[^"]*"\s+"[^"]*")[ \t]+(?=")', r"\1\n", _RAW)


def test_a_synthetic_theater_is_read_with_sources_and_in_order(tmp_path: Path) -> None:
    path = tmp_path / "theater_x.theater"
    path.write_text(_SYNTHETIC)
    doc = theater_reads.document(theater_files.load_path(path))
    gun = doc["weapons"]["weapon_gun"]
    assert gun["weapon_weight"] == {"value": 33.0, "source": "theater_x.theater:weapons/weapon_gun/weapon_weight"}
    assert gun["maxrange"]["value"] == 7000.0
    assert gun["rounds_per_minute"]["value"] == 600.0
    assert doc["weapons"]["weapon_knife"]["melee"]["MeleeDamage"]["value"] == 55.0
    assert "melee" not in gun
    assert "weapon_plain" not in doc["weapons"]
    assert "weapon_base" not in doc["weapons"]
    assert doc["bipod"]["template"]["bipod_height"]["value"] == 11.0
    assert doc["bipod"]["sway"]["sway_radius_bipod_frac"]["value"] == 0.3
    assert [p["x"] for p in doc["bipod"]["recoil_by_weight"]] == [0.0, 640.0]
    assert doc["weapons"]["weapon_mg"]["built_in_bipod"] is True
    assert "built_in_bipod" not in gun
    up = doc["weapons"]["weapon_mg"]["sights"]
    assert [up[k]["value"] for k in ("in_time", "out_time", "recoil_ironsight_frac")] == [0.4, 0.3, 0.7]
    assert [(p["x"], p["y"]) for p in up["recoil_by_weight"]] == [(0.0, 0.8)]
    assert "sights" not in gun
    assert doc["gear_weights"]["vest"]["value"] == 12.0
    assert doc["gear_weights"]["belt"]["value"] == 0.0
    assert "bare" not in doc["gear_weights"]
    assert {name: cell["value"] for name, cell in doc["gear_blast_factors"].items()} == {"vest": 0.6}
    assert list(doc["upgrade_weights"]) == ["heavy_mod"]
    assert doc["bipod"]["upgrades"] == {"pod": {"allowed": ["weapon_gun"]}}
    assert list(doc["optics"]) == ["optic_a"]
    assert doc["optics"]["optic_a"]["allowed"] == ["weapon_a", "weapon_z"]
    assert doc["optics"]["optic_a"]["fov"]["fov_wpn_scope"]["value"] == 9.0
    assert doc["optics"]["optic_a"]["optic_reticle_size"]["value"] == 0.2
    assert doc["player"]["min_weight"]["value"] == 50.0
    assert doc["player"]["max_weight"]["value"] == 700.0
    assert [p["x"] for p in doc["player"]["curves"]["speed/FrictionByWeight"]] == [60.0, 640.0]
    assert dumps(doc) == dumps(theater_reads.document(theater_files.load_path(path)))


def test_no_worn_item_of_the_theater_changes_blast_damage() -> None:
    # The game multiplies blast damage by this factor of each worn item. The blast code plays no such factor, so a
    # theater that sets one needs the rule there first (ledger row `armour.blasts`).
    assert READS["gear_weights"]  # the worn items were read
    assert {name: cell["value"] for name, cell in READS["gear_blast_factors"].items() if cell["value"] != 1.0} == {}


def test_the_theater_gives_three_heavy_upgrades_and_seven_built_in_bipods() -> None:
    assert set(READS["upgrade_weights"]) == {
        "barrel_compensator",
        "barrel_silencer_mk18_m0",
        "underbarrel_foregrip_mk18_m0",
    }
    assert {w for w, row in READS["weapons"].items() if row.get("built_in_bipod")} == {
        "weapon_m240",
        "weapon_m249",
        "weapon_m60",
        "weapon_mg42",
        "weapon_mk46",
        "weapon_pecheneg",
        "weapon_rpk",
    }
    assert {v["value"] for v in READS["gear_weights"].values()} == {0.0}
