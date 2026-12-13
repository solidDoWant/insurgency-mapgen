"""The off-aim pickup tries of the measurement puppet: the lines the plugin logs read as ``pickup_aim`` rows,
and the plugin plans the distances, offsets and kinds of try that the reader names."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mapgen.build.measure import STEP_NAMES, MeasureError, read_measurements, to_json
from mapgen.build.measure_pickup_aim import TRIES

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
CLASSES = {"weapon_rifle_a": "rifle"}
PREFIX = "L 12/13/2026 - 10:00:00: "


def _pickup_source() -> str:
    return (SOURCEMOD / "mapgen_pickup.inc").read_text()


def _format() -> str:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure pickup_aim [^"]*)"', _pickup_source())
    assert len(formats) == 1
    return str(formats[0])


def _line(kind: str, distance: float, view: tuple[float, float], blocked: int, picked: str) -> str:
    yaw, pitch = view
    return PREFIX + _format() % ("fixture_measure", 7, "weapon_m4a1", kind, distance, yaw, pitch, blocked, picked)


def _rows(lines: list[str]) -> list[dict[str, object]]:
    rows = read_measurements(lines, CLASSES)["pickup_aim"]
    assert isinstance(rows, list)
    return rows


def _floats(name: str) -> list[float]:
    found = re.search(rf"float {name}\[\] = \{{([^}}]*)\}};", _pickup_source())
    assert found is not None, name
    return [float(value) for value in found.group(1).split(",")]


def _plugin_lines() -> list[str]:
    return [
        *(_line("aim", 32.0, (0.0, 0.0), -1, "item") for _ in range(3)),
        *(_line("aim", 32.0, (90.0, 0.0), -1, "none") for _ in range(3)),
        _line("aim", 64.0, (0.0, -10.0), -1, "item"),
        _line("aim", 64.0, (0.0, -10.0), -1, "none"),
        _line("edge", 32.0, (3.1, 0.0), -1, "item"),
        _line("edge", 32.0, (3.3, 0.0), -1, "item"),
        _line("edge", 32.0, (3.2, 0.0), -1, "item"),
        _line("past", 32.0, (5.0, 0.0), -1, "none"),
        _line("wall", 32.0, (0.0, 0.0), 1, "none"),
        _line("wall", 32.0, (0.0, 0.0), 1, "item"),
        _line("second", 64.0, (0.0, 0.0), -1, "second"),
    ]


def test_the_plugin_s_off_aim_lines_read_as_one_row_per_try_and_view() -> None:
    rows = _rows(_plugin_lines())
    assert [
        (r["try"], r["distance"], r["yaw"], r["pitch"], r["tries"], r["picked"], r["item"], r["second"], r["none"])
        for r in rows
    ] == [
        ("aim", 32.0, 0.0, 0.0, 3, "yes", 3, 0, 0),
        ("aim", 32.0, 90.0, 0.0, 3, "no", 0, 0, 3),
        ("aim", 64.0, 0.0, -10.0, 2, "mixed", 1, 0, 1),
        ("edge", 32.0, 3.2, 0.0, 3, "yes", 3, 0, 0),
        ("past", 32.0, 5.0, 0.0, 1, "no", 0, 0, 1),
        ("second", 64.0, 0.0, 0.0, 1, "yes", 0, 1, 0),
        ("wall", 32.0, 0.0, 0.0, 2, "mixed", 1, 0, 1),
    ]
    assert {r["weapon"] for r in rows} == {"weapon_m4a1"}
    assert [r["blocked"] for r in rows] == [None, None, None, None, None, None, "yes"]


def test_the_off_aim_rows_are_the_same_bytes_in_any_line_order() -> None:
    lines = _plugin_lines()
    first = to_json(read_measurements(lines, CLASSES))
    assert to_json(read_measurements(list(reversed(lines)), CLASSES)) == first
    assert to_json(read_measurements(lines, CLASSES)) == first


@pytest.mark.parametrize(
    "fields",
    [
        ("look", 32.0, 0.0, 0.0, -1, "item"),
        ("aim", 32.0, 0.0, 0.0, -1, "both"),
        ("aim", 32.0, 0.0, 0.0, -1, "second"),
        ("aim", 32.0, 0.0, 0.0, 0, "item"),
        ("wall", 32.0, 0.0, 0.0, -1, "item"),
        ("aim", 0.0, 0.0, 0.0, -1, "item"),
        ("aim", 32.0, 180.5, 0.0, -1, "item"),
        ("aim", 32.0, 0.0, -180.5, -1, "item"),
    ],
)
def test_a_malformed_off_aim_line_stops_the_read(fields: tuple[str, float, float, float, int, str]) -> None:
    kind, distance, yaw, pitch, blocked, picked = fields
    with pytest.raises(MeasureError):
        read_measurements([_line(kind, distance, (yaw, pitch), blocked, picked)], CLASSES)


def test_the_off_aim_step_names_an_item_the_class_table_need_not_list() -> None:
    step = (
        PREFIX + "mapgen_puppet measure step map=fixture_measure uid=7 name=pickup_aim weapon=weapon_m67"
        " status=ok reason=none tries=174 failed=0"
    )
    steps = read_measurements([step], CLASSES)["steps"]
    assert isinstance(steps, list)
    assert steps[0]["name"] == "pickup_aim"


def test_the_plugin_plans_the_off_aim_distances_offsets_and_kinds_the_reader_names() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    assert "pickup_aim" in re.findall(r'"(\w+)"', names.group(1))
    assert "pickup_aim" in STEP_NAMES
    assert _floats("MEASURE_PICKUP_AIM_DISTANCES") == [32.0, 64.0]
    assert _floats("MEASURE_PICKUP_AIM_OFFSETS") == [0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 90.0]
    kinds = re.search(r"char PICKUP_AIM_NAMES\[\]\[\] = \{([^}]*)\};", _pickup_source())
    assert kinds is not None
    assert tuple(re.findall(r'"(\w+)"', kinds.group(1))) == TRIES
    # Each yaw offset, each pitch offset but 0 both ways, and the edge, past, wall and second-item tries.
    assert "#define PICKUP_AIM_PER_DISTANCE 29" in _pickup_source()
    assert "#define MEASURE_PICKUP_AIM_TRIES 3" in _pickup_source()
