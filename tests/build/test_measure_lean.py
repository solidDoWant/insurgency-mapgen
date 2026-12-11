"""The lean lines of an engine measurement run turn into the lean section of the measurement document."""

from __future__ import annotations

import pytest

from mapgen.build.measure import MeasureError, read_measurements, to_json

CLASSES = {"weapon_rifle_a": "rifle"}
PREFIX = "L 12/08/2026 - 09:00:00: mapgen_puppet measure"
STILL = {
    "eye_dx": "0.00",
    "eye_dy": "0.00",
    "eye_dz": "0.00",
    "shot": "1",
    "shot_dx": "0.00",
    "shot_dy": "0.00",
    "shot_dz": "0.00",
    "hull_dx": "0.00",
    "hull_dy": "0.00",
    "head_hit": "1",
    "head_dy": "0.00",
    "group": "1",
    "lean_type": "0",
    "desired": "0",
    "amount": "0.000",
}


def lean_line(**changes: str) -> str:
    fields = {"map": "m", "uid": "2", "stance": "0", "lean": "none", **STILL, **changes}
    return f"{PREFIX} lean " + " ".join(f"{key}={value}" for key, value in fields.items())


def rows(lines: list[str]) -> list[dict[str, object]]:
    section = read_measurements(lines, CLASSES)["lean"]
    assert isinstance(section, list)
    return section


def test_a_lean_that_moves_the_eye_sideways_reads_as_moved_against_the_still_row() -> None:
    lines = [
        lean_line(lean="left", eye_dy="18.50", eye_dz="-3.00", shot_dy="18.00", head_dy="17.25", lean_type="1"),
        lean_line(lean="left", eye_dy="19.50", eye_dz="-3.00", shot_dy="19.00", head_dy="18.75", lean_type="1"),
        lean_line(lean="none"),
    ]
    left, none = rows(lines)
    assert left == {
        "stance": 0,
        "lean": "left",
        "tries": 2,
        "moved": "yes",
        "eye_dx": 0.0,
        "eye_dy": 19.0,
        "eye_dz": -3.0,
        "shot_dx": 0.0,
        "shot_dy": 18.5,
        "shot_dz": 0.0,
        "hull_dx": 0.0,
        "hull_dy": 0.0,
        "head_dy": 18.0,
        "lean_type": [1],
        "desired": [0],
        "amount": 0.0,
        "ticks": None,
    }
    assert none["lean"] == "none"
    assert none["moved"] == "no"


@pytest.mark.parametrize(
    ("shift", "moved"),
    [("1.00", "no"), ("1.01", "yes"), ("-1.01", "yes")],
)
def test_the_eye_moved_only_past_one_unit(shift: str, moved: str) -> None:
    assert rows([lean_line(lean="right", eye_dy=shift)])[0]["moved"] == moved


def test_a_shift_along_the_view_also_counts_as_moved() -> None:
    assert rows([lean_line(lean="right", eye_dx="2.00")])[0]["moved"] == "yes"


def test_a_shot_origin_that_leans_while_the_eye_stays_reads_as_moved() -> None:
    # The game adds the lean to the shot start, not to the eye it reports.
    assert rows([lean_line(lean="left", shot_dy="15.00")])[0]["moved"] == "yes"
    assert rows([lean_line(lean="left", shot_dx="-1.50")])[0]["moved"] == "yes"


def test_a_head_hitbox_that_leans_while_the_eye_stays_reads_as_moved() -> None:
    assert rows([lean_line(lean="right", head_dy="-1.01")])[0]["moved"] == "yes"
    assert rows([lean_line(lean="right", head_dy="-1.00")])[0]["moved"] == "no"


def test_shifts_of_a_reading_that_failed_do_not_count_as_moved() -> None:
    line = lean_line(lean="left", shot="0", shot_dy="15.00", head_hit="0", head_dy="15.00", group="-1")
    assert rows([line])[0]["moved"] == "no"


def test_the_time_held_line_leaves_the_document_unchanged() -> None:
    held = "L 12/08/2026 - 09:00:00: mapgen_puppet lean_held map=m uid=2 stance=1 lean=left held=0.750"
    lines = [lean_line(lean="left", shot_dy="15.00")]
    assert to_json(read_measurements([held, *lines], CLASSES)) == to_json(read_measurements(lines, CLASSES))


def test_a_failed_stance_line_with_the_stances_leaves_the_document_unchanged() -> None:
    failed = (
        "L 12/08/2026 - 09:00:00: mapgen_puppet measure_failed uid=2 kind=22 weapon= active=weapon_mp5"
        " reason=stance want=0 current=2 desired=-1"
    )
    lines = [lean_line(lean="left", shot_dy="15.00")]
    assert to_json(read_measurements([failed, *lines], CLASSES)) == to_json(read_measurements(lines, CLASSES))


def test_a_lean_that_moved_in_some_tries_only_is_mixed() -> None:
    lines = [lean_line(lean="right", eye_dy="-18"), lean_line(lean="right")]
    assert rows(lines)[0]["moved"] == "mixed"


def test_tries_without_a_shot_origin_or_a_head_hit_leave_those_medians_out() -> None:
    lines = [
        lean_line(lean="left", shot="0", shot_dy="0.00", head_hit="0", head_dy="0.00", group="-1"),
        lean_line(lean="left", shot="1", shot_dy="12.00", head_hit="1", head_dy="9.00"),
    ]
    row = rows(lines)[0]
    assert row["shot_dy"] == 12.0
    assert row["head_dy"] == 9.0
    alone = rows([lines[0]])[0]
    assert [alone["shot_dx"], alone["shot_dy"], alone["shot_dz"]] == [None, None, None]
    assert alone["head_dy"] is None


def test_rows_are_sorted_by_stance_then_lean_and_the_document_is_byte_identical() -> None:
    lines = [
        lean_line(stance="2", lean="right"),
        lean_line(stance="0", lean="right"),
        lean_line(stance="2", lean="left"),
        lean_line(stance="0", lean="none"),
        lean_line(stance="1", lean="left"),
    ]
    keys = [(row["stance"], row["lean"]) for row in rows(lines)]
    assert keys == [(0, "none"), (0, "right"), (1, "left"), (2, "left"), (2, "right")]
    assert to_json(read_measurements(lines, CLASSES)) == to_json(read_measurements(list(reversed(lines)), CLASSES))


def test_a_run_without_lean_lines_has_an_empty_lean_section() -> None:
    assert rows([]) == []


def test_lean_is_a_step_that_names_no_weapon() -> None:
    step = f"{PREFIX} step map=m uid=2 name=lean weapon=none status=ok reason=none tries=9 failed=0"
    assert read_measurements([step], CLASSES)["steps"] == [
        {"name": "lean", "weapon": None, "status": "ok", "reason": None, "tries": 9, "failed": 0}
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"stance": "3"},
        {"lean": "up"},
        {"eye_dy": "nan"},
        {"eye_dy": "256.01"},
        {"shot": "2"},
        {"head_hit": "x"},
        {"group": "-2"},
        {"lean_type": "17"},
        {"amount": "1001"},
        {"held": "0.750"},
    ],
)
def test_a_malformed_lean_line_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([lean_line(**changes)], CLASSES)


def test_a_lean_line_without_a_field_stops_the_read() -> None:
    text = lean_line().replace(" amount=0.000", "")
    with pytest.raises(MeasureError):
        read_measurements([text], CLASSES)


@pytest.mark.parametrize(("value", "ok"), [("256.00", True), ("-256.00", True), ("256.01", False)])
def test_a_shift_is_bounded_at_256_units(value: str, ok: bool) -> None:
    text = lean_line(head_dy=value)
    if ok:
        assert rows([text])[0]["head_dy"] == float(value)
    else:
        with pytest.raises(MeasureError):
            rows([text])
