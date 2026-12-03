"""The engine measurement lines turn into one deterministic JSON document."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build.measure import MeasureError, main, read_measurements, to_json

LOG = Path(__file__).parent.parent / "fixtures" / "puppet" / "measure_log.txt"
CLASSES = {"weapon_rifle_a": "rifle", "weapon_shotgun_a": "shotgun", "weapon_lmg_a": "lmg"}
PREFIX = "L 12/03/2026 - 10:00:00: mapgen_puppet measure"


def read() -> dict[str, object]:
    return read_measurements(LOG.read_text(encoding="utf-8").splitlines(), CLASSES)


def test_jump_apex_is_the_highest_rise_of_the_tries() -> None:
    assert read()["jump_apex"] == {"value": 50.5, "tries": 2}


def test_mantle_reports_the_highest_cleared_height_of_each_variant() -> None:
    assert read()["mantle"] == [
        {"variant": "double", "highest_cleared": 40.0, "tries": 3},
        {"variant": "hold", "highest_cleared": 36.0, "tries": 3},
    ]


def test_reload_is_the_median_of_each_weapon_with_its_class() -> None:
    assert read()["reload"] == [
        {"weapon": "weapon_lmg_a", "class": "lmg", "seconds": 5.25, "tries": 1},
        {"weapon": "weapon_rifle_a", "class": "rifle", "seconds": 2.625, "tries": 3},
        {"weapon": "weapon_shotgun_a", "class": "shotgun", "seconds": 3.5, "tries": 1},
    ]


def test_document_names_the_map_and_schema_version() -> None:
    doc = read()
    assert doc["schema_version"] == 1
    assert doc["map"] == "fixture_measure"


def test_a_variant_with_no_cleared_try_has_no_height() -> None:
    line = f"{PREFIX} mantle map=m uid=1 variant=hold height=32 cleared=0"
    assert read_measurements([line], {})["mantle"] == [{"variant": "hold", "highest_cleared": None, "tries": 1}]


def test_lines_without_measurements_give_an_empty_document() -> None:
    doc = read_measurements(["L 12/03/2026 - 10:00:00: something else"], {})
    assert doc["jump_apex"] is None
    assert doc["mantle"] == []
    assert doc["reload"] == []


@pytest.mark.parametrize(
    "line",
    [
        f"{PREFIX} jump_apex map=m uid=1 apex=nan",
        f"{PREFIX} jump_apex map=m uid=1 apex=-1",
        f"{PREFIX} jump_apex map=m uid=1 apex=1001",
        f"{PREFIX} jump_apex map=m uid=1",
        f"{PREFIX} jump_apex map=m uid=1 apex=5 extra=1",
        f"{PREFIX} jump_apex map=m uid=1 apex=5 apex=6",
        f"{PREFIX} jump_apex map=m uid=1 apex",
        f"{PREFIX} mantle map=m uid=1 variant=hold height=32 cleared=2",
        f"{PREFIX} reload map=m uid=1 weapon=weapon_unknown seconds=2",
        f"{PREFIX} reload map=m uid=1 weapon=weapon_rifle_a seconds=601",
        f"{PREFIX} fly map=m uid=1 apex=5",
        f"{PREFIX} jump_apex map=m uid=1 apex=5" + " " * 600,
    ],
)
def test_a_malformed_measurement_line_is_rejected(line: str) -> None:
    with pytest.raises(MeasureError):
        read_measurements([line], CLASSES)


def test_the_limits_are_accepted_and_one_beyond_is_not() -> None:
    assert read_measurements([f"{PREFIX} jump_apex map=m uid=1 apex=1000"], {})["jump_apex"] == {
        "value": 1000.0,
        "tries": 1,
    }
    with pytest.raises(MeasureError):
        read_measurements([f"{PREFIX} jump_apex map=m uid=1 apex=1000.5"], {})


def test_lines_from_two_maps_are_rejected() -> None:
    lines = [f"{PREFIX} jump_apex map=a uid=1 apex=5", f"{PREFIX} jump_apex map=b uid=1 apex=5"]
    with pytest.raises(MeasureError):
        read_measurements(lines, {})


def test_a_class_outside_the_five_weapon_classes_is_rejected() -> None:
    with pytest.raises(MeasureError):
        read_measurements([], {"weapon_x": "pistol"})


def test_the_command_writes_the_same_bytes_twice(tmp_path: Path) -> None:
    table = tmp_path / "classes.json"
    table.write_text(json.dumps(CLASSES), encoding="utf-8")
    outs = [tmp_path / "a.json", tmp_path / "b.json"]
    for out in outs:
        assert main([str(LOG), str(table), "--out", str(out)]) == 0
    assert outs[0].read_bytes() == outs[1].read_bytes()
    assert outs[0].read_text(encoding="utf-8") == to_json(read())


def test_the_command_fails_on_a_bad_log(tmp_path: Path) -> None:
    bad = tmp_path / "bad.log"
    bad.write_text(f"{PREFIX} jump_apex map=m uid=1 apex=nan\n", encoding="utf-8")
    table = tmp_path / "classes.json"
    table.write_text("{}", encoding="utf-8")
    assert main([str(bad), str(table), "--out", str(tmp_path / "o.json")]) == 1


def test_the_plugin_diagnostic_lines_are_ignored() -> None:
    lines = [
        "L 12/03/2026 - 10:00:00: mapgen_puppet measure_tick uid=2 try=0 t=0.015 buttons=2 rise=0.00 vz=0.0"
        " on_ground=1 ducking=0 stamina=-1.0",
        "L 12/03/2026 - 10:00:00: mapgen_puppet measure_equip uid=2 weapon=weapon_m4a1 active=weapon_m4a1",
        "L 12/03/2026 - 10:00:00: mapgen_puppet measure_failed uid=2 kind=2 weapon=weapon_m4a1 active=none"
        " reason=equip",
        "L 12/03/2026 - 10:00:00: mapgen_puppet measure_wait uid=2 reason=round_not_running action=none alive=1"
        " weapon=weapon_m4a1 flags=65 frozen=1 movetype=0 game_state=3",
        "L 12/03/2026 - 10:00:00: mapgen_puppet measure_start uid=2 tries=60 alive=1 weapon=weapon_m4a1 flags=1"
        " frozen=0 on_ground=1 movetype=2 game_state=4",
        f"{PREFIX} jump_apex map=m uid=2 apex=40.25",
    ]
    assert read_measurements(lines, {})["jump_apex"] == {"value": 40.25, "tries": 1}
