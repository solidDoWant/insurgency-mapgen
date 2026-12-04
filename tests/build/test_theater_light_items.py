"""Flashlight, laser and night-vision items read from a theater: synthetic theaters, and the stock one."""

import json
from pathlib import Path

import pytest

from mapgen.build import theater as th
from tests.build.test_theater import reader

THEATER = """
"theater"
{
    "weapon_upgrades"
    {
        "base_flashlight" { "IsBase" "1" "upgrade_slot" "4" "light_range" "900" }
        "siderail_flashlight_rail"
        {
            "import" "base_flashlight"
            "upgrade_cost" "1"
            "display" "models/never/flashlight"
            "allowed_weapons" { "0" "weapon_m4a1" "1" "weapon_ak47" }
        }
        "siderail_lasersight_pistol" { "upgrade_slot" "4" "upgrade_cost" "2" "laser_spread" "0.5" }
        "optic_kobra" { "upgrade_cost" "1" }
    }
    "gear"
    {
        "sec_nightvision" { "weight" "0.5" "cost" "3" "battery_seconds" "60.5" "mesh" "models/never/nvg" }
        "ins_nightvision" { "cost" "4" }
        "armor" { "cost" "9" }
    }
}
"""


def items() -> list[th.LightItem]:
    return th.light_items(th.load(reader({"t.theater": THEATER}), "t.theater"))


def test_a_flashlight_a_laser_and_night_vision_read_into_typed_records_with_their_source_keys() -> None:
    found = {(i.kind, i.section, i.record.name): i.record for i in items()}
    assert set(found) == {
        ("flashlight", "weapon_upgrades", "siderail_flashlight_rail"),
        ("laser", "weapon_upgrades", "siderail_lasersight_pistol"),
        ("night_vision", "gear", "sec_nightvision"),
        ("night_vision", "gear", "ins_nightvision"),
    }
    flash = found[("flashlight", "weapon_upgrades", "siderail_flashlight_rail")]
    assert flash.values["upgrade_cost"] == th.Sourced(
        1, "t.theater", "theater/weapon_upgrades/siderail_flashlight_rail/upgrade_cost"
    )
    assert flash.values["light_range"] == th.Sourced(
        900, "t.theater", "theater/weapon_upgrades/base_flashlight/light_range"
    )
    assert [s.value for s in flash.lists["allowed_weapons"]] == ["0:weapon_m4a1", "1:weapon_ak47"]
    laser = found[("laser", "weapon_upgrades", "siderail_lasersight_pistol")]
    assert laser.values["laser_spread"].value == 0.5
    nvg = found[("night_vision", "gear", "sec_nightvision")]
    assert nvg.values["battery_seconds"] == th.Sourced(
        60.5, "t.theater", "theater/gear/sec_nightvision/battery_seconds"
    )
    assert "mesh" not in nvg.values


def test_the_report_lists_the_items_without_theater_text_and_the_same_bytes_twice() -> None:
    theater = th.load(reader({"t.theater": THEATER}), "t.theater")
    text = th.report_json(theater)
    assert text == th.report_json(theater)
    document = json.loads(text)
    names = [(r["kind"], r["name"]) for r in document["light_items"]]
    assert names == [
        ("flashlight", "siderail_flashlight_rail"),
        ("laser", "siderail_lasersight_pistol"),
        ("night_vision", "sec_nightvision"),
        ("night_vision", "ins_nightvision"),
    ]
    assert "models/never" not in text
    assert "optic_kobra" not in [r["name"] for r in document["light_items"]]


@pytest.mark.corpus
def test_the_stock_theater_report_lists_flashlights_lasers_and_night_vision(corpus_dir: Path) -> None:
    vpk = next(corpus_dir.rglob("insurgency_misc_dir.vpk"), None)
    if vpk is None:
        pytest.skip("the corpus holds no insurgency_misc_dir.vpk")
    kinds = {i["kind"] for i in th.report(th.load_path(vpk))["light_items"]}  # type: ignore[attr-defined]
    assert kinds == {"flashlight", "laser", "night_vision"}
