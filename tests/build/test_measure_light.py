"""The light and flash lines of an engine measurement run turn into their sections of the measurement document."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build.golden import flatten
from mapgen.build.measure import STEP_NAMES, MeasureError, read_measurements, to_json

CLASSES = {"weapon_rifle_a": "rifle"}
PREFIX = "L 12/08/2026 - 22:00:00: mapgen_puppet measure"


def line(kind: str, **fields: str) -> str:
    return f"{PREFIX} {kind} " + " ".join(f"{key}={value}" for key, value in {"map": "m", "uid": "2", **fields}.items())


def light_line(**changes: str) -> str:
    return line("light", **{"area": "dark", "distance": "800", "watch": "10", "seconds": "2.5", **changes})


def flash_line(**changes: str) -> str:
    fields = {"distance": "200", "angle": "0", "sight": "1", "duration": "4.5", "alpha": "255", **changes}
    return line("flash", **fields)


def section(lines: list[str], key: str) -> list[dict[str, object]]:
    rows = read_measurements(lines, CLASSES)[key]
    assert isinstance(rows, list)
    return rows


def test_a_light_row_gives_the_median_time_to_the_first_shot_in_each_area() -> None:
    lines = [
        light_line(area="dark", seconds="3.0"),
        light_line(area="dark", seconds="5.0", distance="900"),
        light_line(area="dark", seconds="4.5", watch="12"),
        light_line(area="bright", seconds="0.5"),
    ]
    assert section(lines, "light") == [
        {
            "area": "bright",
            "station": "near",
            "tries": 1,
            "shot": "yes",
            "shot_share": 1.0,
            "first_shot": 0.5,
            "distance": 800.0,
            "watch": 10.0,
        },
        {
            "area": "dark",
            "station": "near",
            "tries": 3,
            "shot": "yes",
            "shot_share": 1.0,
            "first_shot": 4.5,
            "distance": 800.0,
            "watch": 12.0,
        },
    ]


def test_the_near_and_far_stations_of_an_area_give_their_own_rows() -> None:
    lines = [
        light_line(area="dark", station="far", distance="2400", seconds="-1"),
        light_line(area="dark", station="near", distance="768", seconds="2.0"),
        light_line(area="dark", station="far", distance="2400", seconds="6.0"),
    ]
    rows = section(lines, "light")
    assert [(r["area"], r["station"], r["tries"], r["shot"], r["first_shot"], r["distance"]) for r in rows] == [
        ("dark", "far", 2, "mixed", 6.0, 2400.0),
        ("dark", "near", 1, "yes", 2.0, 768.0),
    ]


def test_a_light_line_without_a_station_is_from_the_near_station() -> None:
    (row,) = section([light_line(area="medium")], "light")
    assert row["station"] == "near"


def test_the_first_shot_counts_only_the_tries_in_which_the_bot_fired() -> None:
    lines = [light_line(area="dark", seconds="-1"), light_line(area="dark", seconds="6.0")]
    (row,) = section(lines, "light")
    assert row["shot"] == "mixed"
    assert row["first_shot"] == 6.0


def test_the_shot_share_is_the_share_of_tries_in_which_the_bot_fired() -> None:
    seconds = ["-1", "2.0", "3.0", "-1", "4.0", "5.0", "6.0", "-1"]
    (row,) = section([light_line(area="dark", seconds=s) for s in seconds], "light")
    assert row["shot_share"] == 5 / 8


def test_an_area_where_the_bot_never_fired_has_no_first_shot() -> None:
    (row,) = section([light_line(area="medium", seconds="-1"), light_line(area="medium", seconds="-1")], "light")
    assert row["shot"] == "no"
    assert row["first_shot"] is None


def test_a_first_shot_at_the_end_of_the_watch_reads() -> None:
    (row,) = section([light_line(watch="10", seconds="10")], "light")
    assert row["first_shot"] == 10.0


@pytest.mark.parametrize(
    "changes",
    [
        {"area": "dusk"},
        {"station": "middle"},
        {"station": ""},
        {"seconds": "10.01"},
        {"seconds": "-2"},
        {"seconds": "-0.5"},
        {"seconds": "soon"},
        {"distance": "0"},
        {"distance": "40000"},
        {"watch": "0"},
        {"watch": "nan"},
    ],
)
def test_a_malformed_light_line_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([light_line(**changes)], CLASSES)


def test_a_flash_row_gives_the_median_duration_and_alpha_for_each_sight_distance_and_angle() -> None:
    lines = [
        flash_line(duration="4.0", alpha="250"),
        flash_line(duration="5.0", alpha="255"),
        flash_line(duration="3.0", alpha="200"),
        flash_line(distance="1200", angle="180", duration="0", alpha="0"),
        flash_line(sight="0", duration="0", alpha="0"),
    ]
    assert section(lines, "flash") == [
        {
            "sight": "blocked",
            "distance": 200.0,
            "angle": 0.0,
            "tries": 1,
            "blinded": "no",
            "duration": 0.0,
            "alpha": 0.0,
        },
        {
            "sight": "clear",
            "distance": 200.0,
            "angle": 0.0,
            "tries": 3,
            "blinded": "yes",
            "duration": 4.0,
            "alpha": 250.0,
        },
        {
            "sight": "clear",
            "distance": 1200.0,
            "angle": 180.0,
            "tries": 1,
            "blinded": "no",
            "duration": 0.0,
            "alpha": 0.0,
        },
    ]


def test_a_flash_is_blinding_only_when_the_duration_is_above_zero() -> None:
    lines = [flash_line(duration="0", alpha="0"), flash_line(duration="0.01", alpha="10")]
    (row,) = section(lines, "flash")
    assert row["blinded"] == "mixed"


@pytest.mark.parametrize(
    "changes",
    [
        {"sight": "2"},
        {"angle": "181"},
        {"angle": "-1"},
        {"alpha": "256"},
        {"alpha": "-1"},
        {"duration": "-0.5"},
        {"duration": "61"},
        {"distance": "0"},
        {"distance": "inf"},
    ],
)
def test_a_malformed_flash_line_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([flash_line(**changes)], CLASSES)


def test_the_bounds_of_a_flash_line_read() -> None:
    lines = [flash_line(angle="180", alpha="255", duration="60"), flash_line(angle="0", alpha="0", duration="0")]
    assert [row["angle"] for row in section(lines, "flash")] == [0.0, 180.0]


@pytest.mark.parametrize("name", ["light", "flash"])
def test_a_light_or_flash_step_reads(name: str) -> None:
    step = line("step", name=name, weapon="none", status="ok", reason="none", tries="3", failed="0")
    assert name in STEP_NAMES
    steps = read_measurements([step], CLASSES)["steps"]
    assert isinstance(steps, list)
    assert [s["name"] for s in steps] == [name]


def test_the_light_and_flash_values_are_golden_values() -> None:
    lines = [
        light_line(area="dark", seconds="4.0"),
        flash_line(distance="600", angle="45", sight="0", duration="1.5", alpha="128"),
    ]
    values = flatten(read_measurements(lines, CLASSES))
    assert values["light.dark.near.shot_share"] == 1.0
    assert values["light.dark.near.first_shot"] == 4.0
    assert values["flash.blocked.600.0.45.0.duration"] == 1.5
    assert values["flash.blocked.600.0.45.0.alpha"] == 128.0


def test_the_light_and_flash_sections_are_the_same_bytes_each_read() -> None:
    lines = [
        light_line(area="bright", seconds="1.0"),
        light_line(area="dark", seconds="-1"),
        flash_line(distance="1200", angle="90"),
        flash_line(distance="200", angle="45", sight="0"),
    ]
    first = to_json(read_measurements(lines, CLASSES))
    again = to_json(read_measurements(list(reversed(lines)), CLASSES))
    assert first == again == to_json(read_measurements(lines, CLASSES))
    assert '"schema_version"' in first


def test_the_light_and_flash_lines_of_the_fixture_log_read_into_their_sections() -> None:
    log = Path(__file__).parent.parent / "fixtures" / "puppet" / "measure_log.txt"
    classes = {"weapon_rifle_a": "rifle", "weapon_shotgun_a": "shotgun", "weapon_lmg_a": "lmg"}
    doc = read_measurements(log.read_text(encoding="utf-8").splitlines(), classes)
    light, flash = doc["light"], doc["flash"]
    assert isinstance(light, list)
    assert isinstance(flash, list)
    assert [(row["area"], row["station"], row["shot"], row["first_shot"]) for row in light] == [
        ("bright", "near", "yes", 0.75),
        ("dark", "far", "yes", 6.5),
        ("dark", "near", "no", None),
    ]
    assert [(row["sight"], row["blinded"]) for row in flash] == [("blocked", "no"), ("clear", "yes")]


def test_the_golden_file_sets_every_light_room_from_the_pooled_measurement() -> None:
    golden = Path(__file__).parent.parent / "fixtures" / "engine_golden.json"
    entries = {entry["name"]: entry for entry in json.loads(golden.read_text(encoding="utf-8"))["values"]}
    for area in ("dark", "medium", "bright"):
        for station in ("near", "far"):
            share = entries[f"light.{area}.{station}.shot_share"]
            first = entries[f"light.{area}.{station}.first_shot"]
            assert first["status"] == "measured"
            # The share stays pending until the deployed builder's reader gives it.
            assert share["status"] == "pending"
            assert "sha-5a05a30b2528" in share["reason"]
            assert "sha-5a05a30b2528" in first["reason"]
            # A check of 3 tries can show a share of 0 or 1, so the tolerance must reach both.
            assert share["tolerance"] >= max(share["expected"], 1 - share["expected"])
            assert 0 < first["expected"] < 20
            assert first["tolerance"] > 0
    assert "light.dark.near.shot" not in entries


def test_a_light_row_without_a_station_counts_as_the_near_station_in_the_golden_values() -> None:
    # A measure document from a build worker that predates the station field.
    document = {"light": [{"area": "dark", "tries": 2, "shot_share": 1.0, "first_shot": 4.0, "distance": 768.0}]}
    values = flatten(document)
    assert values["light.dark.near.shot_share"] == 1.0
    assert values["light.dark.near.first_shot"] == 4.0
