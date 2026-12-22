"""The slide lines of an engine measurement run turn into the slide section of the measurement document."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.build.golden import compare, flatten
from mapgen.build.measure import MeasureError, read_measurements, to_json

CLASSES = {"weapon_rifle_a": "rifle", "weapon_lmg_a": "lmg"}
PREFIX = "L 12/04/2026 - 10:00:00: mapgen_puppet measure"


def slide_line(**changes: str) -> str:
    fields = {
        "map": "m",
        "uid": "2",
        "weapon": "weapon_rifle_a",
        "variant": "hold",
        "ground": "flat",
        "sprint": "2.0",
        "gap": "-1",
        "slid": "1",
        "start_speed": "288",
        "end_speed": "108",
        "speeds": "288_300_250_200_150",
        "seconds": "0.8",
        "distance": "180",
        "eye": "40",
        "crouch_eye": "40",
        "stance_end": "1",
        "shots": "-1",
        "aim": "-1",
        "state": "none",
    }
    fields.update(changes)
    return PREFIX + " slide " + " ".join(f"{key}={value}" for key, value in fields.items())


def slide_rows(lines: list[str]) -> list[dict[str, object]]:
    rows = read_measurements(lines, CLASSES)["slide"]
    assert isinstance(rows, list)
    return rows


def test_a_log_without_slide_lines_has_no_slide_rows_and_open_thresholds() -> None:
    doc = read_measurements([], CLASSES)
    assert doc["slide"] == []
    assert doc["slide_thresholds"] == {
        "gap": {"shortest_slid": None, "longest_failed": None},
        "sprint": {"shortest_slid": None, "longest_failed": None},
    }


def test_the_slide_rows_give_the_medians_of_the_tries_that_slid() -> None:
    lines = [
        slide_line(distance="170", seconds="0.7", start_speed="280", end_speed="100", speeds="280_290_200"),
        slide_line(distance="190", seconds="0.9", start_speed="290", end_speed="110", speeds="290_310_220_150"),
        slide_line(distance="180", seconds="0.8", start_speed="288", end_speed="108", speeds="288_300"),
        # A try that did not slide does not count in the values.
        slide_line(slid="0", distance="20", seconds="0.1", sprint="0.5"),
    ]
    assert slide_rows(lines) == [
        {
            "variant": "hold",
            "ground": "flat",
            "weapon": "weapon_rifle_a",
            "class": "rifle",
            "tries": 4,
            "slid": 3,
            "distance": 180.0,
            "seconds": 0.8,
            "start_speed": 288.0,
            "end_speed": 108.0,
            # Each sample is the median over the tries that reached it.
            "speeds": [288.0, 300.0, 210.0, 150.0],
            "eye": 40.0,
            "crouch_eye": 40.0,
            "stance_end": 1,
            "fires": None,
            "aims": None,
            "state": None,
        }
    ]


def test_slide_rows_with_no_try_that_slid_have_null_values() -> None:
    (row,) = slide_rows([slide_line(slid="0")])
    assert row["tries"] == 1
    assert row["slid"] == 0
    for key in ("distance", "seconds", "start_speed", "end_speed", "eye", "crouch_eye", "stance_end", "state"):
        assert row[key] is None
    assert row["speeds"] == []


@pytest.mark.parametrize(
    ("shots", "aims", "fires", "aimed"),
    [
        (("3", "2"), ("1", "1"), "yes", "yes"),
        (("0", "0"), ("0", "0"), "no", "no"),
        (("3", "0"), ("1", "0"), "mixed", "mixed"),
        (("-1", "-1"), ("-1", "-1"), None, None),
    ],
)
def test_a_slide_row_tells_whether_the_player_fired_and_aimed_while_sliding(
    shots: tuple[str, str], aims: tuple[str, str], fires: str | None, aimed: str | None
) -> None:
    lines = [slide_line(variant="fire", shots=s, aim=a) for s, a in zip(shots, aims, strict=True)]
    # A try that did not slide fired while it did not slide: it says nothing about the slide.
    lines.append(slide_line(variant="fire", slid="0", shots="5", aim="1"))
    (row,) = slide_rows(lines)
    assert (row["fires"], row["aims"]) == (fires, aimed)


@pytest.mark.parametrize(
    ("values", "expected"),
    [(("1", "1"), 1), (("0", "1"), "mixed")],
)
def test_the_stance_at_the_end_of_a_slide_is_one_value_or_mixed(values: tuple[str, str], expected: object) -> None:
    (row,) = slide_rows([slide_line(stance_end=v) for v in values])
    assert row["stance_end"] == expected


def test_the_slide_state_is_the_netprop_that_every_slide_set() -> None:
    (row,) = slide_rows([slide_line(state="m_bSliding"), slide_line(state="m_bSliding"), slide_line(slid="0")])
    assert row["state"] == "m_bSliding"
    (row,) = slide_rows([slide_line(state="m_bSliding"), slide_line(state="none")])
    assert row["state"] == "mixed"


def test_slide_rows_are_sorted_by_variant_ground_class_and_weapon() -> None:
    lines = [
        slide_line(variant="tap"),
        slide_line(ground="up"),
        slide_line(weapon="weapon_rifle_a"),
        slide_line(weapon="weapon_lmg_a"),
        slide_line(ground="down"),
    ]
    keys = [(r["variant"], r["ground"], r["weapon"]) for r in slide_rows(lines)]
    assert keys == [
        ("hold", "down", "weapon_rifle_a"),
        ("hold", "flat", "weapon_lmg_a"),
        ("hold", "flat", "weapon_rifle_a"),
        ("hold", "up", "weapon_rifle_a"),
        ("tap", "flat", "weapon_rifle_a"),
    ]


def test_the_thresholds_bound_the_sprint_and_the_gap_a_slide_needs() -> None:
    lines = [
        slide_line(sprint="1.0", slid="0"),
        slide_line(sprint="1.1", slid="0"),
        slide_line(sprint="1.2"),
        slide_line(sprint="1.5"),
        slide_line(gap="0.2", slid="0"),
        slide_line(gap="0.5", slid="0"),
        slide_line(gap="1.0"),
        slide_line(gap="2.0"),
    ]
    assert read_measurements(lines, CLASSES)["slide_thresholds"] == {
        # The sprint bounds come only from first tries: a try after a recent slide may fail for the gap.
        "sprint": {"shortest_slid": 1.2, "longest_failed": 1.1},
        "gap": {"shortest_slid": 1.0, "longest_failed": 0.5},
    }


@pytest.mark.parametrize(
    "change",
    [
        {"ground": "steep"},
        {"slid": "2"},
        {"gap": "-2"},
        {"sprint": "-1"},
        {"seconds": "nan"},
        {"distance": "-5"},
        {"speeds": "288__300"},
        {"speeds": "1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_16"},
        {"speeds": "1000"},
        {"stance_end": "3"},
        {"shots": "-2"},
        {"aim": "2"},
        {"state": "m_b.Sliding"},
        {"weapon": "weapon_unknown"},
        {"eye": "1001"},
    ],
)
def test_a_malformed_slide_line_is_rejected(change: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([slide_line(**change)], CLASSES)


def test_a_slide_line_without_a_field_is_rejected() -> None:
    line = slide_line().replace(" state=none", "")
    with pytest.raises(MeasureError):
        read_measurements([line], CLASSES)


def test_a_slide_step_is_a_step_of_a_weapon() -> None:
    line = f"{PREFIX} step map=m uid=2 name=slide weapon=weapon_rifle_a status=ok reason=none tries=6 failed=0"
    steps = read_measurements([line], CLASSES)["steps"]
    assert steps == [
        {"name": "slide", "weapon": "weapon_rifle_a", "status": "ok", "reason": None, "tries": 6, "failed": 0}
    ]


def test_the_slide_section_is_the_same_bytes_each_read() -> None:
    lines = [
        slide_line(weapon="weapon_lmg_a", state="m_bSliding"),
        slide_line(variant="tap", gap="0.5", slid="0"),
        slide_line(ground="up", speeds="200_180"),
    ]
    assert to_json(read_measurements(lines, CLASSES)) == to_json(read_measurements(list(lines), CLASSES))


def test_the_slide_values_are_golden_values() -> None:
    doc = read_measurements([slide_line(variant="fire", shots="2", aim="1", state="m_bSliding")], CLASSES)
    values = flatten(doc)
    prefix = "slide.fire.flat.weapon_rifle_a"
    assert values[f"{prefix}.distance"] == 180.0
    assert values[f"{prefix}.seconds"] == 0.8
    assert values[f"{prefix}.start_speed"] == 288.0
    assert values[f"{prefix}.end_speed"] == 108.0
    assert values[f"{prefix}.eye"] == 40.0
    assert values[f"{prefix}.crouch_eye"] == 40.0
    assert values[f"{prefix}.stance_end"] == 1
    assert values[f"{prefix}.fires"] == "yes"
    assert values[f"{prefix}.aims"] == "yes"
    assert values[f"{prefix}.state"] == "m_bSliding"
    assert values["slide_thresholds.sprint.shortest_slid"] == 2.0
    golden = {
        "schema_version": 1,
        "values": [{"name": f"{prefix}.distance", "status": "measured", "expected": 200.0, "tolerance": 5.0}],
    }
    report = compare(golden, doc, None)
    assert report["pass"] is False


def test_the_slide_lines_of_the_fixture_log_read_into_the_slide_section() -> None:
    log = Path(__file__).parent.parent / "fixtures" / "puppet" / "measure_log.txt"
    classes = {"weapon_rifle_a": "rifle", "weapon_shotgun_a": "shotgun", "weapon_lmg_a": "lmg"}
    doc = read_measurements(log.read_text(encoding="utf-8").splitlines(), classes)
    rows = doc["slide"]
    assert isinstance(rows, list)
    (row,) = rows
    assert (row["tries"], row["slid"], row["distance"], row["seconds"]) == (2, 1, 120.5, 0.55)
    assert row["speeds"] == [288.0, 310.0, 260.0, 200.0, 150.0, 110.0]
    assert doc["slide_thresholds"]["sprint"] == {"shortest_slid": 2.0, "longest_failed": 0.5}  # ty: ignore[not-subscriptable]


def test_a_ground_where_no_try_slides_is_a_golden_value() -> None:
    doc = read_measurements([slide_line(ground="up", slid="0")], CLASSES)
    values = flatten(doc)
    assert values["slide.hold.up.weapon_rifle_a.slid"] == 0
    golden = {
        "schema_version": 1,
        "values": [{"name": "slide.hold.up.weapon_rifle_a.slid", "status": "measured", "expected": 0, "tolerance": 0}],
    }
    assert compare(golden, doc, None)["pass"] is True
    sliding = read_measurements([slide_line(ground="up")], CLASSES)
    assert compare(golden, sliding, None)["pass"] is False
