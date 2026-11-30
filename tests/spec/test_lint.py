"""Spec reader and linter, through the public functions and the command line."""

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from mapgen.cli import main
from mapgen.spec import lint_file, lint_text, parse_spec

FIRST = Path(__file__).resolve().parents[2] / "specs" / "examples" / "first.yaml"


def base() -> dict[str, Any]:
    return copy.deepcopy(yaml.safe_load(FIRST.read_text()))


def codes(data: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    return {f.code: f.ids for f in lint_text(yaml.safe_dump(data))}


def find(items: list[dict[str, Any]], ident: str) -> dict[str, Any]:
    return next(item for item in items if item["id"] == ident)


def test_first_example_has_no_findings_and_keeps_spec_ids() -> None:
    assert lint_file(FIRST) == []
    spec, findings = parse_spec(yaml.safe_load(FIRST.read_text()))
    assert findings == []
    assert spec is not None
    elements = spec.elements()
    assert {"start", "door_start_north", "crate_plaza", "stage_bunker"} <= set(elements)
    assert len(spec.stages) == 3


def test_command_line_exit_status(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert main(["spec", "lint", str(FIRST)]) == 0
    bad = base()
    bad["areas"][0]["bogus"] = 1
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad))
    assert main(["spec", "lint", str(path)]) == 1
    assert "unknown-key [start]" in capsys.readouterr().err


def test_unknown_key_names_the_element() -> None:
    data = base()
    find(data["openings"], "door_start_north")["colour"] = "red"
    assert codes(data)["unknown-key"] == ("door_start_north",)


def test_duplicate_and_missing_ids() -> None:
    data = base()
    data["areas"][1]["id"] = "start"
    del data["areas"][2]["id"]
    found = codes(data)
    assert found["duplicate-id"] == ("start",)
    assert "bad-id" in found


def test_reference_to_missing_id() -> None:
    data = base()
    find(data["cover"], "crate_start")["area"] = "nowhere"
    assert codes(data)["unknown-reference"] == ("crate_start", "nowhere")


@pytest.mark.parametrize(("value", "off"), [(1008, False), (1010, True)])
def test_grid_boundary(value: int, off: bool) -> None:
    data = base()
    find(data["cover"], "crate_plaza")["min"][0] = value
    assert ("off-grid" in codes(data)) is off


def test_overlapping_areas_but_touching_is_fine() -> None:
    data = base()
    find(data["areas"], "plaza")["min"][0] = 752
    overlaps = {f.ids for f in lint_text(yaml.safe_dump(data)) if f.code == "overlapping-areas"}
    assert overlaps == {("hall_north", "plaza"), ("hall_south", "plaza")}


def test_opening_on_wall_not_shared() -> None:
    data = base()
    find(data["openings"], "door_start_north")["between"] = ["start", "rear_yard"]
    assert codes(data)["opening-not-on-shared-wall"][0] == "door_start_north"


@pytest.mark.parametrize(("width", "bad"), [(192, False), (208, True)])
def test_opening_wider_than_wall(width: int, bad: bool) -> None:
    data = base()
    opening = find(data["openings"], "door_start_north")
    opening["width"] = width
    opening["offset"] = 0
    # the shared wall is 256 wide; push the offset so only the wider door overflows
    opening["offset"] = 256 - 192
    assert ("opening-too-wide" in codes(data)) is bad


@pytest.mark.parametrize(
    ("key", "value", "code"),
    [
        ("width", 32, "door-too-small"),
        ("height", 80, "door-too-small"),
    ],
)
def test_small_door(key: str, value: int, code: str) -> None:
    data = base()
    find(data["openings"], "door_start_north")[key] = value
    assert codes(data)[code] == ("door_start_north",)


def test_door_limits_are_inclusive() -> None:
    data = base()
    opening = find(data["openings"], "door_start_north")
    opening["width"], opening["height"] = 48, 96
    assert codes(data) == {}


def test_small_window_and_low_room() -> None:
    data = base()
    find(data["openings"], "window_plaza_armory")["height"] = 32
    find(data["areas"], "armory")["size"][2] = 80
    found = codes(data)
    assert found["window-too-small"] == ("window_plaza_armory",)
    assert found["room-too-low"] == ("armory",)


@pytest.mark.parametrize(("size", "bad"), [(128, False), (112, True)])
def test_capture_zone_size(size: int, bad: bool) -> None:
    data = base()
    find(data["stages"], "stage_plaza")["objective"]["zone"]["size"][0] = size
    assert ("capture-zone-too-small" in codes(data)) is bad


def test_stage_needs_objective_spawns_and_company() -> None:
    data = base()
    del data["stages"][0]["objective"]
    del data["stages"][1]["defenders"]
    found = codes(data)
    assert found["missing-objective"] == ("stage_plaza",)
    assert found["missing-spawn"] == ("stage_bunker",)
    assert "not-a-mapping" not in found
    data["stages"] = data["stages"][:1]
    assert codes(data)["too-few-stages"] == ("stage_plaza",)


def test_cache_outside_every_area() -> None:
    data = base()
    find(data["stages"], "stage_bunker")["objective"]["position"] = [4000, 4000, 16]
    assert codes(data)["objective-outside-area"] == ("stage_bunker",)


def test_objective_reachable_only_through_windows_is_reported() -> None:
    data = base()
    for opening in data["openings"]:
        if opening["id"].startswith("door_plaza_bunker"):
            opening.update(kind="window", sill=32, height=64)
    assert codes(data)["unreachable-objective"][0] == "stage_bunker"


@pytest.mark.parametrize(("points", "bad"), [(8, False), (7, True)])
def test_attacker_point_minimum(points: int, bad: bool) -> None:
    data = base()
    find(data["stages"], "stage_plaza")["attackers"]["points"] = points
    assert ("too-few-spawn-points" in codes(data)) is bad


def test_spawn_zone_must_have_room_at_spacing() -> None:
    data = base()
    # 96 x 96 fits only 2 x 2 points with 8 clearance and 48 spacing
    find(data["stages"], "stage_plaza")["defenders"]["zone"]["size"] = [96, 96, 128]
    assert codes(data)["spawn-zone-too-small"] == ("stage_plaza",)


@pytest.mark.parametrize(("run", "bad"), [(128, False), (112, True)])
def test_ramp_slope_limit(run: int, bad: bool) -> None:
    data = base()
    find(data["areas"], "hall_north")["min"][2] = 128
    find(data["areas"], "hall_north")["size"][2] = 192
    data["ramps"] = [{"id": "ramp_a", "opening": "door_start_north", "run": run}]
    assert ("ramp-too-steep" in codes(data)) is bad


def test_output_is_deterministic() -> None:
    data = base()
    data["areas"][0]["bogus"] = 1
    find(data["openings"], "door_start_north")["width"] = 32
    text = yaml.safe_dump(data)
    assert lint_text(text) == lint_text(text)
    assert lint_text(text) == sorted(lint_text(text))
