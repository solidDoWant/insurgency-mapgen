"""The drop_settle tries of the measurement puppet: the per-tick lines the plugin logs read as ``drop_settle``
rows, and the plugin runs the surfaces, speeds and tries the reader names."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mapgen.build.measure import STEP_NAMES, MeasureError, read_measurements, to_json
from mapgen.build.measure_drop_settle import SURFACES

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
CLASSES = {"weapon_rifle_a": "rifle"}
PREFIX = "L 12/14/2026 - 10:00:00: "


def _drop_source() -> str:
    return (SOURCEMOD / "mapgen_pickup.inc").read_text()


def _format() -> str:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure drop_settle [^"]*)"', _drop_source())
    assert len(formats) == 1
    return str(formats[0])


def _line(  # noqa: PLR0917
    item: str, surface: str, speed: int, attempt: int, tick: int, origin: tuple[float, float, float], settled: int
) -> str:
    """A line in the plugin's format."""
    return PREFIX + _format() % ("fixture_measure", 7, item, surface, speed, attempt, tick, *origin, settled)


def _track(
    item: str, surface: str, speed: int, attempt: int, path: list[tuple[float, float, float]], *, settled: bool = True
) -> list[str]:
    """The lines of one try whose item went through `path`, one origin per tick."""
    last = len(path) - 1
    return [
        _line(item, surface, speed, attempt, tick, origin, int(settled and tick == last))
        for tick, origin in enumerate(path)
    ]


def _section(lines: list[str], name: str) -> list[dict[str, object]]:
    rows = read_measurements(lines, CLASSES)[name]
    assert isinstance(rows, list)
    return rows


def test_a_try_reads_as_the_distance_and_drop_from_its_first_origin_to_its_last() -> None:
    path = [(0.0, 0.0, 50.0), (30.0, 0.0, 30.0), (60.0, 40.0, 8.0), (60.0, 40.0, 8.0)]
    (row,) = _section(_track("weapon_m4a1", "30_up", 200, 0, path), "drop_settle")
    assert row == {
        "item": "weapon_m4a1",
        "surface": "30_up",
        "speed": 200.0,
        "try": 0,
        "start": [0.0, 0.0, 50.0],
        "end": [60.0, 40.0, 8.0],
        "distance": 72.11102550927978,
        "drop": 42.0,
        "ticks": 3,
        "settled": True,
    }


def test_a_try_that_ends_without_a_settled_line_reads_as_not_settled() -> None:
    path = [(0.0, 0.0, 20.0), (10.0, 0.0, 20.0)]
    (row,) = _section(_track("weapon_m67", "flat", 0, 2, path, settled=False), "drop_settle")
    assert row["settled"] is False
    assert row["ticks"] == 1


def test_each_case_gives_the_median_lowest_and_highest_distance_of_its_tries() -> None:
    lines: list[str] = []
    for attempt, reach in enumerate((100.0, 40.0, 70.0)):
        lines += _track("weapon_m18", "40_down", 400, attempt, [(0.0, 0.0, 200.0), (-reach, 0.0, 8.0)])
    lines += _track("weapon_m18", "flat", 400, 0, [(0.0, 0.0, 8.0), (-5.0, 0.0, 8.0)])
    cases = _section(lines, "drop_settle_cases")
    assert cases == [
        {
            "item": "weapon_m18",
            "surface": "40_down",
            "speed": 400.0,
            "tries": 3,
            "distance": 70.0,
            "lowest": 40.0,
            "highest": 100.0,
        },
        {
            "item": "weapon_m18",
            "surface": "flat",
            "speed": 400.0,
            "tries": 1,
            "distance": 5.0,
            "lowest": 5.0,
            "highest": 5.0,
        },
    ]


def test_tries_of_one_case_stay_apart_by_try_number() -> None:
    lines = _track("weapon_m84", "flat", 0, 0, [(0.0, 0.0, 8.0), (10.0, 0.0, 8.0)])
    lines += _track("weapon_m84", "flat", 0, 1, [(0.0, 0.0, 8.0), (20.0, 0.0, 8.0)])
    rows = _section(lines, "drop_settle")
    assert [(r["try"], r["distance"]) for r in rows] == [(0, 10.0), (1, 20.0)]


def test_the_same_lines_in_another_order_give_the_same_bytes() -> None:
    lines = _track("weapon_m67", "30_down", 200, 0, [(0.0, 0.0, 200.0), (-50.0, 0.0, 100.0), (-90.0, 0.0, 8.0)])
    lines += _track("weapon_m4a1", "flat", 400, 1, [(0.0, 0.0, 8.0), (80.0, 0.0, 8.0)])
    first = to_json(read_measurements(lines, CLASSES))
    lines_by_try = lines[3:] + lines[:3]
    assert to_json(read_measurements(lines_by_try, CLASSES)) == first
    assert to_json(read_measurements(lines, CLASSES)) == first


def test_a_run_without_drop_settle_lines_has_no_drop_settle_sections() -> None:
    document = read_measurements([], CLASSES)
    assert "drop_settle" not in document
    assert "drop_settle_cases" not in document


@pytest.mark.parametrize(
    ("surface", "speed", "attempt", "tick", "settled"),
    [
        ("ramp", 0, 0, 0, 0),
        ("flat", -200, 0, 0, 0),
        ("flat", 0, -1, 0, 0),
        ("flat", 0, 0, -3, 0),
        ("flat", 0, 0, 0, 2),
    ],
)
def test_a_malformed_drop_settle_line_stops_the_read(
    surface: str, speed: int, attempt: int, tick: int, settled: int
) -> None:
    with pytest.raises(MeasureError):
        read_measurements([_line("weapon_m67", surface, speed, attempt, tick, (0.0, 0.0, 8.0), settled)], CLASSES)


def test_a_line_after_the_item_settled_stops_the_read() -> None:
    lines = _track("weapon_m67", "flat", 0, 0, [(0.0, 0.0, 8.0), (1.0, 0.0, 8.0)])
    lines.append(_line("weapon_m67", "flat", 0, 0, 2, (1.0, 0.0, 8.0), 0))
    with pytest.raises(MeasureError, match="after the item settled"):
        read_measurements(lines, CLASSES)


def test_the_drop_settle_step_names_an_item_the_class_table_need_not_list() -> None:
    step = (
        PREFIX + "mapgen_puppet measure step map=fixture_measure uid=7 name=drop_settle weapon=weapon_m67"
        " status=ok reason=none tries=45 failed=0"
    )
    steps = _section([step], "steps")
    assert steps[0]["name"] == "drop_settle"


def _strings(name: str) -> list[str]:
    found = re.search(
        rf"char {name}\[\]\[\] = \{{([^}}]*)\}};", _drop_source() + (SOURCEMOD / "mapgen_measure.inc").read_text()
    )
    assert found is not None
    return re.findall(r'"(\w+)"', found.group(1))


def test_the_plugin_runs_the_surfaces_speeds_and_tries_the_reader_names() -> None:
    assert "drop_settle" in _strings("MEASURE_STEP_NAMES")
    assert "drop_settle" in STEP_NAMES
    assert tuple(_strings("DROP_SURFACES")) == SURFACES
    assert "float DROP_SPEEDS[] = {0.0, 200.0, 400.0};" in _drop_source()
    assert "#define DROP_TRIES 3" in _drop_source()
    assert "#define DROP_WATCH 10.0" in _drop_source()


def test_the_plugin_takes_the_items_from_two_cvars_the_readme_names() -> None:
    source = _drop_source()
    assert 'CreateConVar("mapgen_puppet_measure_drop", ' in source
    assert 'CreateConVar("mapgen_puppet_measure_drop_throw", ' in source
    readme = (SOURCEMOD / "README.md").read_text()
    for cvar in ("mapgen_puppet_measure_drop", "mapgen_puppet_measure_drop_throw"):
        assert f"`{cvar}`" in readme
