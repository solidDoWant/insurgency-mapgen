"""Spec reader and linter, through the public functions and the command line."""

import copy
import json
import math
import re
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from mapgen.cli import main
from mapgen.spec import lint_file, lint_text, parse_spec
from mapgen.spec.lint import (
    MIN_SPAWN_SPREAD,
    _not_flush,
    capture_zone_fit,
    clear_spawn_cells,
    is_beyond_objective,
    lint_data,
    load_yaml,
    spawn_cells,
    spawn_spread,
)
from mapgen.spec.model import Area, Box, Spec
from mapgen.spec.sightline import Zone, zone_points

FIRST = Path(__file__).resolve().parents[2] / "specs" / "examples" / "first.yaml"


def base() -> dict[str, Any]:
    return copy.deepcopy(load_yaml(FIRST.read_text()))


def all_ids(data: dict[str, Any], code: str) -> set[tuple[str, ...]]:
    return {f.ids for f in lint_data(data) if f.code == code}


def codes(data: dict[str, Any]) -> set[str]:
    return {f.code for f in lint_data(data)}


def find(items: list[dict[str, Any]], ident: str) -> dict[str, Any]:
    return next(item for item in items if item["id"] == ident)


def test_first_example_has_no_findings_and_keeps_spec_ids() -> None:
    assert lint_file(FIRST) == []
    spec, findings = parse_spec(load_yaml(FIRST.read_text()))
    assert findings == []
    assert spec is not None
    elements = spec.elements()
    assert {"start", "door_start_north", "crate_plaza", "stage_bunker"} <= set(elements)
    assert [stage.id for stage in spec.stages] == ["stage_plaza", "stage_bunker", "stage_rear"]


def test_command_line_exit_status(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert main(["spec", "lint", str(FIRST)]) == 0
    bad = base()
    bad["areas"][0]["bogus"] = 1
    path = tmp_path / "bad.yaml"
    path.write_text(json.dumps(bad))
    assert main(["spec", "lint", str(path)]) == 1
    assert "unknown-key [start]" in capsys.readouterr().err


def test_unknown_key_names_the_element() -> None:
    data = base()
    find(data["openings"], "door_start_north")["colour"] = "red"
    assert all_ids(data, "unknown-key") == {("door_start_north",)}


def test_duplicate_and_missing_ids() -> None:
    data = base()
    data["areas"][1]["id"] = "start"
    del data["areas"][2]["id"]
    assert all_ids(data, "duplicate-id") == {("start",)}
    assert "bad-id" in codes(data)


def test_duplicate_yaml_key_is_a_finding() -> None:
    assert [f.code for f in lint_text("mapspec: 1\nmapspec: 1\n")] == ["bad-yaml"]


def test_reference_to_missing_id() -> None:
    data = base()
    find(data["cover"], "crate_start")["area"] = "nowhere"
    assert all_ids(data, "unknown-reference") == {("crate_start", "nowhere")}


@pytest.mark.parametrize(("value", "off"), [(1040, False), (1042, True)])
def test_grid_boundary(value: int, off: bool) -> None:
    data = base()
    find(data["cover"], "crate_plaza")["min"][0] = value
    assert ("off-grid" in codes(data)) is off


@pytest.mark.parametrize(
    ("plaza_x", "code"),
    [(800, None), (784, "areas-too-close"), (768, "overlapping-areas")],
)
def test_areas_one_wall_apart(plaza_x: int, code: str | None) -> None:
    data = base()
    find(data["areas"], "plaza")["min"][0] = plaza_x
    found = all_ids(data, "areas-too-close") | all_ids(data, "overlapping-areas")
    if code is None:
        assert found == set()
    else:
        assert ("hall_north", "plaza") in all_ids(data, code)


def test_opening_on_wall_not_shared() -> None:
    data = base()
    find(data["openings"], "door_start_north")["between"] = ["start", "rear_yard"]
    assert all_ids(data, "opening-not-on-shared-wall") == {("door_start_north", "start", "rear_yard")}


@pytest.mark.parametrize(("offset", "bad"), [(192, False), (208, True)])
def test_opening_inside_shared_section(offset: int, bad: bool) -> None:
    data = base()
    # the shared section of start and hall_south is 240 wide
    find(data["openings"], "door_start_south")["offset"] = offset
    assert ("opening-outside-shared-section" in codes(data)) is bad


def test_openings_overlapping_on_one_wall() -> None:
    data = base()
    find(data["openings"], "door_plaza_bunker_b")["offset"] = 128
    assert all_ids(data, "openings-overlap") == {("door_plaza_bunker_a", "door_plaza_bunker_b")}


def test_window_needs_sill_and_fits_the_wall() -> None:
    data = base()
    window = find(data["openings"], "window_plaza_armory")
    window["sill"] = 144
    assert all_ids(data, "opening-too-tall") == {("window_plaza_armory", "plaza", "armory")}
    del window["sill"]
    assert all_ids(data, "window-without-sill") == {("window_plaza_armory",)}


@pytest.mark.parametrize(("key", "value"), [("width", 32), ("height", 80)])
def test_small_door(key: str, value: int) -> None:
    data = base()
    find(data["openings"], "door_start_north")[key] = value
    assert all_ids(data, "door-too-small") == {("door_start_north",)}


def test_door_limits_are_inclusive() -> None:
    data = base()
    opening = find(data["openings"], "door_start_north")
    opening["width"], opening["height"] = 48, 96
    assert lint_data(data) == []


def test_small_window_and_low_room() -> None:
    data = base()
    find(data["openings"], "window_plaza_armory")["height"] = 32
    find(data["areas"], "armory")["size"][2] = 80
    assert all_ids(data, "window-too-small") == {("window_plaza_armory",)}
    assert all_ids(data, "room-too-low") == {("armory",)}


@pytest.mark.parametrize(("size", "bad"), [(128, False), (112, True)])
def test_capture_zone_size(size: int, bad: bool) -> None:
    data = base()
    find(data["stages"], "stage_plaza")["objective"]["zone"]["size"][0] = size
    assert ("capture-zone-too-small" in codes(data)) is bad


@pytest.mark.parametrize(("sky", "bad"), [(272, False), (256, True)])
def test_sky_above_every_area(sky: int, bad: bool) -> None:
    data = base()
    data["map"]["sky_height"] = sky
    assert ("sky-too-low" in codes(data)) is bad


def raise_hall_north(data: dict[str, Any]) -> None:
    hall = find(data["areas"], "hall_north")
    hall["min"][2] = 64
    hall["size"][2] = 128


def test_floor_change_needs_a_ramp_and_blocks_reachability_without_one() -> None:
    data = base()
    raise_hall_north(data)
    data["openings"] = [o for o in data["openings"] if o["id"] != "door_north_plaza"]
    find(data["stages"], "stage_plaza")["attackers"]["area"] = "hall_north"
    find(data["stages"], "stage_plaza")["attackers"]["zone"] = {"min": [528, 256, 64], "size": [256, 256, 64]}
    # the 256 x 256 room holds 4 x 4 points at 64 units
    data["map"]["min_spawn_points"] = 16
    find(data["stages"], "stage_plaza")["attackers"]["points"] = 16
    find(data["areas"], "hall_north")["size"][2] = 192
    find(data["openings"], "door_start_north")["offset"] = 64
    data["openings"].append(
        {
            "id": "door_start_north_b",
            "between": ["start", "hall_north"],
            "kind": "door",
            "offset": 160,
            "width": 96,
            "height": 128,
        }
    )
    found = codes(data)
    assert "opening-needs-ramp" in found
    assert ("stage_plaza", "hall_north", "plaza") in all_ids(data, "unreachable-objective")
    data["ramps"] = [
        {"id": "ramp_north", "opening": "door_start_north", "run": 64},
        {"id": "ramp_north_b", "opening": "door_start_north_b", "run": 64},
    ]
    assert lint_data(data) == []


@pytest.mark.parametrize(("run", "code"), [(64, None), (48, "ramp-too-steep"), (528, "ramp-too-long")])
def test_ramp_slope_and_length(run: int, code: str | None) -> None:
    data = base()
    raise_hall_north(data)
    find(data["openings"], "door_north_plaza")["height"] = 64
    find(data["openings"], "door_start_north")["height"] = 64
    data["ramps"] = [
        {"id": "ramp_a", "opening": "door_start_north", "run": run},
        {"id": "ramp_b", "opening": "door_north_plaza", "run": 64},
    ]
    found = {f.code for f in lint_data(data) if f.code.startswith("ramp")}
    assert found == ({code} if code else set())


def test_cover_overlap_rules() -> None:
    data = base()
    data["cover"].append({"id": "crate_twin", "area": "plaza", "min": [1072, 208, 0], "size": [64, 64, 64]})
    data["cover"].append({"id": "crate_door", "area": "plaza", "min": [1248, 112, 0], "size": [32, 32, 32]})
    assert all_ids(data, "cover-overlaps-cover") == {("crate_plaza", "crate_twin")}
    assert all_ids(data, "cover-blocks-path") == {("crate_door", "door_plaza_bunker_a")}


def test_stage_needs_objective_and_spawns() -> None:
    data = base()
    del data["stages"][0]["objective"]
    del data["stages"][1]["defenders"]
    assert all_ids(data, "missing-objective") == {("stage_plaza",)}
    assert all_ids(data, "missing-spawn") == {("stage_bunker",)}
    data["stages"] = data["stages"][:1]
    assert all_ids(data, "too-few-stages") == {("stage_plaza",)}


def test_cache_outside_every_area() -> None:
    data = base()
    find(data["stages"], "stage_bunker")["objective"]["position"] = [4000, 4000, 16]
    assert all_ids(data, "objective-outside-area") == {("stage_bunker",)}


def test_objective_reachable_only_through_windows_is_reported() -> None:
    data = base()
    for opening in data["openings"]:
        if opening["id"].startswith("door_plaza_bunker"):
            opening.update(kind="window", sill=32, height=64)
    assert ("stage_bunker", "plaza", "bunker") in all_ids(data, "unreachable-objective")


def test_defender_spawn_may_not_share_the_objective_area() -> None:
    data = base()
    stage = find(data["stages"], "stage_plaza")
    stage["defenders"] = {"area": "plaza", "zone": {"min": [816, 16, 0], "size": [192, 192, 128]}, "points": 16}
    assert all_ids(data, "defender-spawn-in-objective-area") == {("stage_plaza", "plaza")}


def test_defender_spawn_may_not_sit_on_the_attackers_route() -> None:
    data = base()
    stage = find(data["stages"], "stage_plaza")
    stage["defenders"] = {"area": "hall_north", "zone": {"min": [544, 272, 0], "size": [192, 192, 128]}, "points": 16}
    assert all_ids(data, "defender-spawn-on-attacker-route") == {("stage_plaza", "hall_north")}
    assert not all_ids(data, "defender-spawn-in-objective-area")


@pytest.mark.parametrize(("points", "bad"), [(32, False), (31, True)])
def test_attacker_point_minimum(points: int, bad: bool) -> None:
    data = base()
    find(data["stages"], "stage_plaza")["attackers"]["points"] = points
    assert ("too-few-spawn-points" in codes(data)) is bad


@pytest.mark.parametrize(("width", "bad"), [(512, False), (496, True)])
def test_spawn_zone_must_have_room_at_spacing(width: int, bad: bool) -> None:
    data = base()
    # 32 defenders need 8 x 4 cells; cells start 32 in from the zone, end 32 before its far edge and are 64 apart
    find(data["stages"], "stage_plaza")["defenders"] = {
        "area": "armory",
        "points": 32,
        "zone": {"min": [800, 528, 0], "size": [width, 256, 128]},
    }
    assert ("spawn-zone-too-small" in codes(data)) is bad


def test_spawn_cells_keep_clear_of_cover() -> None:
    data = base()
    # the zone holds exactly 32 cells, so a pillar on one of them leaves too few
    find(data["stages"], "stage_plaza")["defenders"] = {
        "area": "armory",
        "points": 32,
        "zone": {"min": [800, 528, 0], "size": [512, 256, 128]},
    }
    data["cover"].append({"id": "pillar", "area": "armory", "min": [1008, 608, 0], "size": [16, 16, 64]})
    assert all_ids(data, "spawn-zone-too-small") == {("stage_plaza", "armory")}


def test_targets_name_existing_stages() -> None:
    data = base()
    data["targets"] = [{"metric": "routes.walk_distance", "stage": 3, "min": 1.0, "max": 2.0}]
    assert all_ids(data, "unknown-reference") == {("routes.walk_distance",)}
    data["targets"][0]["stage"] = 2
    assert lint_data(data) == []


def test_output_is_deterministic() -> None:
    data = base()
    data["areas"][0]["bogus"] = 1
    text = json.dumps(data)
    assert lint_text(text) == lint_text(text)
    assert lint_text(text) == sorted(lint_text(text))


def test_areas_two_walls_apart_share_no_wall() -> None:
    data = base()
    for ident in ("plaza", "armory"):
        find(data["areas"], ident)["min"][0] = 816
    assert ("door_north_plaza", "hall_north", "plaza") in all_ids(data, "opening-not-on-shared-wall")


def test_findings_are_json_with_a_schema_version_and_identical_across_runs(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    bad = base()
    bad["areas"][0]["bogus"] = 1
    path = tmp_path / "bad.yaml"
    path.write_text(json.dumps(bad))
    outputs = []
    for _ in range(2):
        assert main(["spec", "lint", str(path)]) == 1
        outputs.append(capsys.readouterr())
    assert outputs[0].out == outputs[1].out
    document = json.loads(outputs[0].out)
    assert document["schema_version"] == 1
    assert document["finding_count"] == 1
    assert document["findings"][0]["code"] == "unknown-key"
    assert document["findings"][0]["ids"] == ["start"]
    assert "unknown-key [start]" in outputs[0].err


def test_clean_spec_gives_an_empty_findings_document(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["spec", "lint", str(FIRST)]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document == {"schema_version": 1, "finding_count": 0, "findings": []}


@pytest.mark.parametrize(("low", "size", "bad"), [(0, 36, False), (0, 35, True), (36, 64, False), (37, 64, True)])
def test_capture_zone_spans_the_height_above_the_floor_that_the_nav_check_uses(low: int, size: int, bad: bool) -> None:
    data = base()
    zone = find(data["stages"], "stage_plaza")["objective"]["zone"]
    zone["min"][2], zone["size"][2] = low, size
    assert ("capture-zone-off-floor" in codes(data)) is bad


def test_capture_zone_over_a_wall_is_reported() -> None:
    data = base()
    zone = find(data["stages"], "stage_plaza")["objective"]["zone"]
    zone["min"][0] = 1200  # plaza ends at 1312 and the zone is 192 wide: it ends in the next wall
    assert all_ids(data, "capture-zone-crosses-wall") == {("stage_plaza",)}


def test_capture_zone_spilling_into_a_doorway_names_the_zone_and_the_wall() -> None:
    data = base()
    find(data["stages"], "stage_plaza")["objective"]["zone"] = {"min": [1056, 160, 0], "size": [256 + 16, 192, 128]}
    found = [f for f in lint_data(data) if f.code == "capture-zone-crosses-wall"]
    assert [f.ids for f in found] == [("stage_plaza",)]
    assert "plaza" in found[0].message


def _room_zone(data: dict[str, Any], low: int) -> None:
    """Put the first stage's capture zone in the armory (x 800..1312), starting at `low` on x."""
    stage = find(data["stages"], "stage_plaza")
    stage["objective"]["zone"] = {"min": [low, 536, 0], "size": [1304 - low, 240, 128]}
    stage["defenders"] = {"area": "hall_north", "zone": {"min": [528, 256, 0], "size": [256, 256, 128]}, "points": 32}


@pytest.mark.parametrize(("low", "bad"), [(808, False), (824, False), (825, True), (864, True), (801, True)])
def test_a_room_capture_zone_edge_must_be_near_its_wall(low: int, bad: bool) -> None:
    data = base()
    _room_zone(data, low)
    found = [f for f in lint_data(data) if f.code == "capture-zone-not-flush"]
    assert bool(found) is bad
    if bad:
        assert found[0].ids == ("stage_plaza",)
        assert "west edge" in found[0].message


@pytest.mark.parametrize(("low", "bad"), [(864, False), (865, True)])
def test_a_yard_capture_zone_edge_must_be_near_a_wall_or_cover_face(low: int, bad: bool) -> None:
    data = base()
    data["cover"] = [c for c in data["cover"] if c["id"] != "crate_plaza"]
    find(data["stages"], "stage_plaza")["objective"]["zone"] = {"min": [low, 8, 0], "size": [1304 - low, 496, 128]}
    assert ("capture-zone-not-flush" in codes(data)) is bad


def test_a_yard_capture_zone_edge_may_sit_near_a_cover_face() -> None:
    assert "capture-zone-not-flush" not in codes(base())  # the rear zone is boxed in by cover 16 units from each edge


def test_capture_zone_inside_its_area_is_not_reported_as_crossing_a_wall() -> None:
    assert "capture-zone-crosses-wall" not in codes(base())


def test_spawn_points_spread_over_the_zone() -> None:
    data = base()
    stage = find(data["stages"], "stage_plaza")
    stage["defenders"] = {"area": "armory", "points": 32, "zone": {"min": [800, 528, 0], "size": [512, 256, 128]}}
    spec = Spec.model_validate(data)
    defenders = spec.stages[0].defenders
    assert defenders is not None
    area = next(a for a in spec.areas if a.id == "armory")
    cells = spawn_cells(defenders.zone, area, [c.box for c in spec.cover], defenders.points)
    assert len(cells) == 32
    assert spawn_spread(cells) >= MIN_SPAWN_SPREAD["defenders"]
    assert max(c[0] for c in cells) - min(c[0] for c in cells) >= 400


def test_points_bunched_in_a_small_zone_are_reported() -> None:
    data = base()
    stage = find(data["stages"], "stage_plaza")
    stage["defenders"] = {"area": "armory", "points": 4, "zone": {"min": [816, 544, 0], "size": [192, 192, 128]}}
    assert all_ids(data, "spawn-points-bunched") == {("stage_plaza", "armory")}


def test_spawn_area_with_one_way_out_is_reported() -> None:
    data = base()
    assert all_ids(data, "spawn-area-few-exits") == set()
    data["openings"] = [o for o in data["openings"] if o["id"] != "door_start_south"]
    assert all_ids(data, "spawn-area-few-exits") == {("stage_plaza", "start")}


@pytest.mark.parametrize(
    ("gap", "reported"),
    [(0, False), (16, True), (32, True), (39, True), (40, False), (48, False)],
)
def test_gap_between_cover_blocks_is_closed_or_walkable(gap: int, reported: bool) -> None:
    data = base()
    first = {"id": "block_a", "area": "plaza", "min": [1200, 112, 0], "size": [32, 32, 64]}
    second = {"id": "block_b", "area": "plaza", "min": [1232 + gap, 112, 0], "size": [32, 32, 64]}
    data["cover"] += [first, second]
    assert (("block_a", "block_b") in all_ids(data, "cover-near-miss-gap")) is reported


def test_gap_between_cover_and_wall_is_a_near_miss() -> None:
    data = base()
    plaza = next(a for a in data["areas"] if a["id"] == "plaza")
    x = plaza["min"][0] + 32
    y = plaza["min"][1] + 256
    data["cover"].append({"id": "block_wall", "area": "plaza", "min": [x, y, 0], "size": [32, 32, 64]})
    assert ("block_wall", "plaza") in all_ids(data, "cover-near-miss-gap")
    data["cover"][-1]["min"][0] = plaza["min"][0]
    assert ("block_wall", "plaza") not in all_ids(data, "cover-near-miss-gap")


def test_spawn_cells_are_at_least_64_units_apart() -> None:
    spec = Spec.model_validate(base())
    stage = spec.stages[0]
    assert stage.defenders is not None
    area = next(a for a in spec.areas if a.id == stage.defenders.area)
    cells = clear_spawn_cells(stage.defenders.zone, area, [])
    assert len(cells) >= 32
    nearest = min(math.dist(a, b) for i, a in enumerate(cells) for b in cells[i + 1 :])
    assert nearest >= 64


def test_the_old_sixteen_point_defender_grid_is_reported() -> None:
    data = base()
    find(data["stages"], "stage_plaza")["defenders"]["points"] = 16
    assert all_ids(data, "too-few-spawn-points") == {("stage_plaza",)}


def test_the_minimum_spawn_points_can_be_set_in_the_spec() -> None:
    data = base()
    data["map"]["min_spawn_points"] = 33
    assert all_ids(data, "too-few-spawn-points") == {("stage_bunker",), ("stage_plaza",), ("stage_rear",)}


def test_few_exits_message_names_the_area_and_a_neighbour_to_join() -> None:
    data = base()
    data["openings"] = [o for o in data["openings"] if o["id"] != "door_start_south"]
    messages = [f.message for f in lint_data(data) if f.code == "spawn-area-few-exits"]
    assert messages
    message = messages[0]
    assert "give area start a second exit to " in message
    assert message.endswith("give area start a second exit to hall_south")


def test_cover_blocks_path_message_names_the_opening_and_a_move_that_clears_it() -> None:
    data = base()
    data["cover"].append({"id": "crate_door", "area": "plaza", "min": [1248, 112, 0], "size": [32, 32, 32]})
    (finding,) = [f for f in lint_data(data) if f.code == "cover-blocks-path"]
    match = re.search(
        r"blocks opening door_plaza_bunker_a; move it (\d+) units toward ([-+])([xy]) to clear it", finding.message
    )
    assert match is not None
    distance = int(match.group(1)) * (-1 if match.group(2) == "-" else 1)
    axis = "xy".index(match.group(3))
    moved = find(data["cover"], "crate_door")
    step = 1 if distance > 0 else -1
    moved["min"][axis] += distance - step
    assert [f for f in lint_data(data) if f.code == "cover-blocks-path"]
    moved["min"][axis] += step
    assert not [f for f in lint_data(data) if f.code == "cover-blocks-path"]


def test_deeply_nested_yaml_is_a_bad_yaml_finding() -> None:
    assert [f.code for f in lint_text("[" * 5000 + "]" * 5000 + "\n")] == ["bad-yaml"]


@pytest.mark.parametrize("section", ["areas", "cover"])
def test_huge_element_gets_a_finding_without_hanging(section: str) -> None:
    data = base()
    element = data[section][0]
    element["size"] = [100000000, 100000000, element["size"][2]]
    assert {(f.code, f.ids) for f in lint_data(data)} >= {("out-of-range", (element["id"],))}


def test_huge_spawn_zone_gets_a_finding_naming_the_stage() -> None:
    data = base()
    stage = data["stages"][0]
    stage["attackers"]["zone"]["size"] = [100000000, 100000000, 128]
    assert (stage["id"],) in all_ids(data, "out-of-range")


def test_range_limit_is_exact() -> None:
    data = base()
    stage = data["stages"][0]
    zone = stage["attackers"]["zone"]
    zone["min"] = [0, 0, 0]
    zone["size"] = [16384, 16384, 128]
    assert (stage["id"],) not in all_ids(data, "out-of-range")
    zone["size"] = [16400, 16384, 128]
    assert (stage["id"],) in all_ids(data, "out-of-range")


def test_spawn_zone_written_over_two_areas_is_reported() -> None:
    data = base()
    # A room that overlaps the start yard: the zone, kept inside the yard, also covers part of the room.
    data["areas"].append({"id": "annex", "kind": "room", "min": [256, 0, 0], "size": [256, 256, 192]})
    assert ("stage_plaza", "start") in all_ids(data, "spawn-zone-crosses-areas")
    message = next(f.message for f in lint_data(data) if f.code == "spawn-zone-crosses-areas")
    assert "annex" in message
    assert "start" in message


def test_spawn_zone_in_one_area_is_not_reported_as_crossing() -> None:
    assert all_ids(base(), "spawn-zone-crosses-areas") == set()


def test_defender_spawn_on_the_attackers_side_of_the_objective_is_reported() -> None:
    data = base()
    stage = find(data["stages"], "stage_bunker")
    # Attackers spawn in the plaza, the objective is in the bunker; the hall is behind the attackers.
    stage["defenders"] = {"area": "hall_south", "zone": {"min": [528, 0, 0], "size": [256, 240, 128]}, "points": 16}
    assert ("stage_bunker", "hall_south") in all_ids(data, "defender-spawn-behind-objective")


def test_defender_spawn_beyond_the_objective_is_not_behind() -> None:
    assert all_ids(base(), "defender-spawn-behind-objective") == set()


def test_defender_spawn_four_areas_from_the_objective_is_too_far() -> None:
    data = base()
    start = find(data["areas"], "start")
    # The last objective is in rear_yard; start is 4 areas away by walking, rear_room is 1.
    find(data["stages"], "stage_rear")["defenders"] = {
        "area": "start",
        "zone": {"min": start["min"], "size": [start["size"][0], start["size"][1], 128]},
        "points": 16,
    }
    assert ("stage_rear", "start") in all_ids(data, "defender-spawn-too-far")


def test_defender_spawn_three_areas_from_the_objective_is_near_enough() -> None:
    data = base()
    hall = find(data["areas"], "hall_south")
    # hall_south is 3 areas from rear_yard.
    find(data["stages"], "stage_rear")["defenders"] = {
        "area": "hall_south",
        "zone": {"min": hall["min"], "size": [hall["size"][0], hall["size"][1], 128]},
        "points": 16,
    }
    assert all_ids(data, "defender-spawn-too-far") == set()


def test_attacker_spawn_reached_only_through_its_objective_is_not_taken() -> None:
    data = base()
    stage = find(data["stages"], "stage_bunker")
    # The rear yard is reached only through the bunker, the objective of the last-but-one stage.
    stage["attackers"] = {"area": "rear_yard", "zone": {"min": [1600, 0, 0], "size": [512, 512, 128]}, "points": 32}
    assert ("stage_bunker", "rear_yard") in all_ids(data, "attacker-spawn-not-taken")


def test_attacker_spawn_in_ground_already_taken_is_accepted() -> None:
    assert all_ids(base(), "attacker-spawn-not-taken") == set()


def _loop_map_distances(attackers: str, goal: str) -> tuple[dict[str, int], dict[str, int]]:
    edges = [
        ("gatehouse", "rail_siding"),
        ("gatehouse", "warehouse_aisle"),
        ("rail_siding", "loading_dock"),
        ("warehouse_aisle", "loading_dock"),
        ("warehouse_aisle", "control_room"),
        ("loading_dock", "maintenance_corridor"),
        ("maintenance_corridor", "office_stairs"),
        ("control_room", "office_stairs"),
        ("office_stairs", "tunnel_underpass"),
    ]
    graph = nx.Graph(edges)
    return (
        dict(nx.single_source_shortest_path_length(graph, attackers)),
        dict(nx.single_source_shortest_path_length(graph, goal)),
    )


def test_an_area_reached_around_the_objective_is_not_beyond_it() -> None:
    from_attackers, from_goal = _loop_map_distances("gatehouse", "loading_dock")
    # The tunnel is further from the attackers than the objective, but the walk to it skips the objective.
    assert from_attackers["tunnel_underpass"] > from_attackers["loading_dock"]
    assert not is_beyond_objective(from_attackers, from_goal, "loading_dock", "tunnel_underpass")
    assert is_beyond_objective(from_attackers, from_goal, "loading_dock", "maintenance_corridor")
    assert not is_beyond_objective(from_attackers, from_goal, "loading_dock", "gatehouse")


def test_fitted_yard_zone_with_cover_on_one_side_is_flush_and_stable() -> None:
    yard = Area(id="yard", kind="yard", min=(656, 0, 0), size=(640, 1296, 384))
    cover = [Box(min=(1104, 304, 0), size=(96, 160, 64))]
    fitted = capture_zone_fit(Box(min=(900, 600, 0), size=(388, 400, 128)), yard, cover)
    assert _not_flush(fitted, yard, cover) == []
    assert capture_zone_fit(fitted, yard, cover) == fitted


def test_fitted_room_zone_fills_to_the_walls_past_cover() -> None:
    room = Area(id="hall", kind="room", min=(3280, 0, 0), size=(640, 1296, 384))
    cover = [Box(min=(3400, 100, 0), size=(96, 96, 64)), Box(min=(3400, 1000, 0), size=(96, 96, 64))]
    fitted = capture_zone_fit(Box(min=(3288, 336, 0), size=(624, 560, 128)), room, cover)
    assert (fitted.min[1], fitted.size[1]) == (8, 1280)
    assert _not_flush(fitted, room, cover) == []


def test_capture_zone_sightline_samples_the_zone_as_written() -> None:

    data = base()
    data["stages"][0]["objective"]["zone"] = {"min": [1200, 400, 0], "size": [64, 64, 128]}
    spec, _ = parse_spec(data)
    assert spec is not None
    points = zone_points(spec, Zone(spec.stages[0].id, "capture"))
    # The map grows this small zone toward the plaza walls, so the samples reach past the spec's own box.
    assert any(not (1200 <= p[0] <= 1264 and 400 <= p[1] <= 464) for p in points)
