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


def _line(
    kind: str,
    distance: float,
    view: tuple[float, float],
    blocked: int,
    picked: str,
    *,
    angles: tuple[float, float, float] = (-60.0, 0.0, -1.0),
    planned: float | None = None,
) -> str:
    """A line in the plugin's format; ``view`` is the yaw and the pitch offset the view got, ``planned`` the
    planned pitch offset (the same when None), ``angles`` the base pitch, the angle off the item and the
    angle off the second item (-1 without one)."""
    yaw, pitch = view
    base_pitch, angle, second_angle = angles
    return PREFIX + _format() % (
        "fixture_measure",
        7,
        "weapon_m4a1",
        kind,
        distance,
        base_pitch,
        yaw,
        pitch if planned is None else planned,
        pitch,
        angle,
        second_angle,
        blocked,
        picked,
    )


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
        _line("aim", 32.0, (90.0, 0.0), -1, "none", angles=(-62.0, 39.0, -1.0)),
        _line("aim", 32.0, (90.0, 0.0), -1, "none", angles=(-62.0, 39.4, -1.0)),
        _line("aim", 32.0, (90.0, 0.0), -1, "none", angles=(-61.0, 39.2, -1.0)),
        _line("aim", 64.0, (0.0, -10.0), -1, "item"),
        _line("aim", 64.0, (0.0, -10.0), -1, "none"),
        _line("edge", 32.0, (3.1, 0.0), -1, "item"),
        _line("edge", 32.0, (3.3, 0.0), -1, "item"),
        _line("edge", 32.0, (3.2, 0.0), -1, "item"),
        _line("past", 32.0, (5.0, 0.0), -1, "none"),
        _line("wall", 32.0, (0.0, 0.0), 1, "none"),
        _line("wall", 32.0, (0.0, 0.0), 1, "item"),
        _line("second", 64.0, (0.0, 0.0), -1, "second", angles=(-40.0, 0.5, 0.25)),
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
    assert [(r["base_pitch"], r["angle"], r["second_angle"]) for r in rows] == [
        (-60.0, 0.0, None),
        (-62.0, 39.2, None),
        (-60.0, 0.0, None),
        (-60.0, 0.0, None),
        (-60.0, 0.0, None),
        (-40.0, 0.5, 0.25),
        (-60.0, 0.0, None),
    ]


def test_the_off_aim_rows_are_the_same_bytes_in_any_line_order() -> None:
    lines = _plugin_lines()
    first = to_json(read_measurements(lines, CLASSES))
    assert to_json(read_measurements(list(reversed(lines)), CLASSES)) == first
    assert to_json(read_measurements(lines, CLASSES)) == first


def test_a_view_pitch_past_the_clamp_stops_the_read_and_one_at_it_reads() -> None:
    # Down 45 from a line 62 below the eye is 107 down, which the plugin clamps to 89: an offset of -27.
    at_clamp = _line("aim", 32.0, (0.0, -27.0), -1, "none", angles=(-62.0, 27.0, -1.0), planned=-45.0)
    assert (_rows([at_clamp])[0]["pitch"], _rows([at_clamp])[0]["applied_pitch"]) == (-45.0, -27.0)
    with pytest.raises(MeasureError):
        read_measurements([_line("aim", 32.0, (0.0, -45.0), -1, "none", angles=(-62.0, 45.0, -1.0))], CLASSES)
    with pytest.raises(MeasureError):
        read_measurements(
            [_line("aim", 32.0, (0.0, -27.1), -1, "none", angles=(-62.0, 27.1, -1.0), planned=-45.0)], CLASSES
        )
    # The applied offset lies between 0 and the planned one.
    with pytest.raises(MeasureError):
        read_measurements([_line("aim", 32.0, (0.0, -10.0), -1, "none", planned=10.0)], CLASSES)


def test_clamped_tries_of_one_planned_pitch_read_as_one_row() -> None:
    # Each drop comes to rest a little apart, so the line to the item and the clamped offset differ.
    lines = [
        _line("aim", 32.0, (0.0, -27.0), -1, "none", angles=(-62.0, 27.0, -1.0), planned=-45.0),
        _line("aim", 32.0, (0.0, -26.5), -1, "none", angles=(-62.5, 26.5, -1.0), planned=-45.0),
        _line("aim", 32.0, (0.0, -27.5), -1, "none", angles=(-61.5, 27.5, -1.0), planned=-45.0),
    ]
    rows = _rows(lines)
    assert [(r["pitch"], r["tries"], r["applied_pitch"], r["base_pitch"]) for r in rows] == [(-45.0, 3, -27.0, -62.0)]


def test_the_cone_summary_gives_the_largest_picked_and_smallest_missed_angle_per_distance() -> None:
    lines = [
        _line("aim", 32.0, (0.0, 0.0), -1, "item", angles=(-60.0, 0.5, -1.0)),
        _line("aim", 32.0, (10.0, 0.0), -1, "item", angles=(-60.0, 5.0, -1.0)),
        _line("aim", 32.0, (20.0, 0.0), -1, "none", angles=(-60.0, 9.0, -1.0)),
        _line("aim", 32.0, (30.0, 0.0), -1, "none", angles=(-60.0, 13.0, -1.0)),
        _line("past", 32.0, (6.0, 0.0), -1, "none", angles=(-60.0, 6.5, -1.0)),
        _line("edge", 32.0, (5.5, 0.0), -1, "item", angles=(-60.0, 5.9, -1.0)),
        # A wall or second-item try is not a view-only try and does not count.
        _line("wall", 32.0, (0.0, 0.0), 1, "none", angles=(-60.0, 0.1, -1.0)),
        _line("second", 32.0, (0.0, 0.0), -1, "item", angles=(-60.0, 40.0, 0.2)),
        _line("aim", 64.0, (90.0, 0.0), -1, "none", angles=(-40.0, 60.0, -1.0)),
    ]
    cone = read_measurements(lines, CLASSES)["pickup_aim_cone"]
    assert cone == [
        {"weapon": "weapon_m4a1", "distance": 32.0, "largest_picked": 5.9, "smallest_missed": 6.5},
        {"weapon": "weapon_m4a1", "distance": 64.0, "largest_picked": None, "smallest_missed": 60.0},
    ]


@pytest.mark.parametrize(
    "angles",
    [
        ("second", (-40.0, 0.0, -1.0)),
        ("aim", (-40.0, 0.0, 0.0)),
        ("aim", (-40.0, 180.5, -1.0)),
        ("aim", (-40.0, -0.5, -1.0)),
        ("aim", (-90.5, 0.0, -1.0)),
        ("second", (-40.0, 0.0, 180.5)),
    ],
)
def test_an_off_aim_line_with_a_bad_angle_stops_the_read(
    angles: tuple[str, tuple[float, float, float]],
) -> None:
    kind, values = angles
    picked = "second" if kind == "second" else "item"
    with pytest.raises(MeasureError):
        read_measurements([_line(kind, 32.0, (0.0, 0.0), -1, picked, angles=values)], CLASSES)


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


def test_the_plugin_clamps_the_view_freezes_the_second_item_and_fails_an_open_wall() -> None:
    source = _pickup_source()
    assert "#define PICKUP_AIM_PITCH_LIMIT 89.0" in source
    # The puppet's body box reaches 16 units from its origin; the wall stands clear of it.
    ahead = re.search(r"#define PICKUP_AIM_WALL_AHEAD ([\d.]+)", source)
    assert ahead is not None
    assert float(ahead.group(1)) >= 17.0
    assert 'MeasureFail(client, "wall_open")' in source
    second = re.search(r"bool PickupAimSecond\(.*?\n\}", source, re.S)
    assert second is not None
    assert "MOVETYPE_NONE" in second.group(0)
    assert '"DisableMotion"' in second.group(0)
    # The part of the second item's box behind its origin stays out of the puppet's body box.
    assert '"m_vecMins"' in second.group(0)
    assert "PICKUP_AIM_BODY_HALF + 1.0 - mins[0]" in second.group(0)
    assert "nearer = nearer < clear ? clear : nearer;" in second.group(0)
    assert '"second_no_room"' in second.group(0)


def test_the_plugin_keeps_the_angles_of_the_last_command_before_the_pickup() -> None:
    view = re.search(r"void PickupView\(.*?\n\}", _pickup_source(), re.S)
    assert view is not None
    body = view.group(0)
    item_guard = body.index("if (PickupOwnerless(item))")
    assert item_guard < body.index("g_pickupAimAngle = PickupAimAngle(")
    assert body.index("g_pickupAimBase = ") > item_guard
    assert "if (second != INVALID_ENT_REFERENCE && PickupOwnerless(second))" in body
    assert "bool PickupAimNotPuppet(int entity, int mask, any data)" in _pickup_source()
