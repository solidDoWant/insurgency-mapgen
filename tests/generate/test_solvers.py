"""Solvers, through `solve` and the lint they are meant to satisfy."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mapgen.generate.solvers import (
    SOLVER_ORDER,
    Change,
    change_log_document,
    lint_solved,
    round_to_grid,
    solve,
    spacing_findings,
)
from mapgen.spec import Spec, parse_spec
from mapgen.spec.lint import lint_data, lint_spec, load_yaml, spawn_cells

FIRST = Path(__file__).resolve().parents[2] / "specs" / "examples" / "first.yaml"


def base() -> dict[str, Any]:
    return copy.deepcopy(load_yaml(FIRST.read_text()))


def find(items: list[dict[str, Any]], ident: str) -> dict[str, Any]:
    return next(item for item in items if item["id"] == ident)


def spec_of(data: dict[str, Any]) -> Spec:
    spec, findings = parse_spec(data)
    assert spec is not None, findings
    return spec


def with_ramps(data: dict[str, Any]) -> None:
    find(data["areas"], "hall_south")["min"][2] = 64
    find(data["areas"], "hall_south")["size"][2] = 128
    data["ramps"] = [
        {"id": "ramp_start_south", "opening": "door_start_south", "run": 64},
        {"id": "ramp_south_plaza", "opening": "door_south_plaza", "run": 64},
    ]


def break_grid(data: dict[str, Any]) -> None:
    find(data["cover"], "crate_plaza")["min"][0] = 1042
    data["map"]["sky_height"] = 520


def break_opening(data: dict[str, Any]) -> None:
    find(data["openings"], "door_start_north")["width"] = 400


def break_ramp(data: dict[str, Any]) -> None:
    with_ramps(data)
    find(data["ramps"], "ramp_south_plaza")["run"] = 32


def break_capture(data: dict[str, Any]) -> None:
    find(data["stages"], "stage_plaza")["objective"]["zone"] = {"min": [816, 208, 0], "size": [64, 64, 128]}


def break_spawn(data: dict[str, Any]) -> None:
    find(data["stages"], "stage_plaza")["defenders"]["zone"]["min"][0] = 1200


def break_spawn_cover(data: dict[str, Any]) -> None:
    find(data["stages"], "stage_plaza")["attackers"]["zone"] = {"min": [64, 160, 0], "size": [192, 192, 128]}
    data["cover"].append({"id": "crate_in_spawn", "area": "start", "min": [64, 160, 0], "size": [192, 192, 64]})


BREAKERS = [break_grid, break_opening, break_ramp, break_capture, break_spawn, break_spawn_cover]


def broken(*breakers: Any) -> dict[str, Any]:
    data = base()
    for breaker in breakers:
        breaker(data)
    return data


def test_every_problem_is_fixed_and_logged() -> None:
    data = broken(*BREAKERS)
    assert lint_data(data)
    fixed, changes = solve(spec_of(data))
    # the grown capture zone can still see an attackers zone that no area change hides
    assert [f for f in lint_spec(fixed) if f.code != "spawn-sightline"] == []
    by_solver = {(c.solver, c.id) for c in changes}
    assert ("grid", "crate_plaza") in by_solver
    assert ("grid", "map") in by_solver
    assert ("openings", "door_start_north") in by_solver
    assert ("ramps", "ramp_south_plaza") in by_solver
    assert ("capture zones", "stage_plaza") in by_solver
    assert ("spawns", "stage_plaza") in by_solver
    assert ("spawns", "stage_plaza") in by_solver


def test_changes_record_before_and_after() -> None:
    _, changes = solve(spec_of(broken(break_grid)))
    assert changes == [
        Change("grid", "crate_plaza", "min[0]", 1042, 1040),
        Change("grid", "map", "sky_height", 520, 528),
    ]


def test_spawn_in_cover_moves_the_zone_and_keeps_points() -> None:
    data = broken(break_spawn_cover)
    assert any(f.code == "spawn-zone-too-small" for f in lint_data(data))
    fixed, changes = solve(spec_of(data))
    assert lint_spec(fixed) == []
    assert changes
    assert {c.solver for c in changes} - {"sightlines"} == {"spawns"}
    stage = next(s for s in fixed.stages if s.id == "stage_plaza")
    assert stage.attackers is not None
    assert stage.attackers.points == 32


def test_ramp_run_is_the_rise_rounded_up() -> None:
    fixed, changes = solve(spec_of(broken(break_ramp)))
    assert [c for c in changes if c.solver == "ramps"] == [Change("ramps", "ramp_south_plaza", "run", 32, 64)]
    assert lint_spec(fixed) == []


def test_opening_moves_before_it_shrinks() -> None:
    data = base()
    find(data["openings"], "door_start_north").update({"offset": 192, "width": 96})  # wall is 256
    fixed, changes = solve(spec_of(data))
    assert [c for c in changes if c.solver == "openings"] == [
        Change("openings", "door_start_north", "offset", 192, 160)
    ]
    assert [f for f in lint_spec(fixed) if f.code != "spawn-sightline"] == []


def test_opening_shrinks_but_never_below_the_door_minimum() -> None:
    data = base()
    find(data["openings"], "door_start_north").update({"offset": 0, "width": 304})
    fixed, changes = solve(spec_of(data))
    assert [(c.field, c.after) for c in changes if c.solver == "openings"] == [("width", 256)]
    opening = next(o for o in fixed.openings if o.id == "door_start_north")
    # the sight-line step may narrow it further afterwards, never below the door minimum
    assert 48 <= opening.width <= 256
    # A shared wall narrower than a door cannot be fixed: the finding stays.
    area = find(data["areas"], "hall_north")
    area["size"][1] = 32
    area["min"][1] = 256
    _, narrow = solve(spec_of(data))
    assert all(c.id != "door_start_north" for c in narrow)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(7, 0), (8, 16), (-8, -16), (-7, 0), (23, 16), (24, 32), (-24, -32), (1042, 1040)],
)
def test_grid_rounding_ties_go_away_from_zero(value: int, expected: int) -> None:
    assert round_to_grid(value) == expected


def test_capture_zone_in_a_yard_grows_to_the_wall_and_the_cover_around_it() -> None:
    data = base()
    # Area plaza spans x 800..1312, y 0..512; crate_plaza ends at x 1104 and the zone sits at the right edge.
    find(data["stages"], "stage_plaza")["objective"]["zone"] = {"min": [1248, 160, 0], "size": [64, 64, 128]}
    fixed, changes = solve(spec_of(data))
    zone = next(s for s in fixed.stages if s.id == "stage_plaza").objective.zone  # ty: ignore[missing-union-attribute]
    assert zone is not None
    assert zone.min[0] == 1104  # the crate's east face stops it
    assert zone.max[0] == 1312 - 8  # 8 units inside the east wall
    assert (zone.min[1], zone.max[1]) == (8, 512 - 8)
    # growing the zone to the walls lets it see the attackers, which the sight-line step then fixes
    assert {c.solver for c in changes} == {"capture zones", "sightlines"}
    assert not [f for f in lint_spec(fixed) if f.code.startswith("capture-zone")]


def test_capture_zone_in_a_room_fills_it_8_units_inside_the_walls() -> None:
    data = base()
    data["stages"][0]["objective"]["zone"] = {"min": [816, 544, 0], "size": [128, 128, 128]}
    data["stages"][0]["defenders"]["area"] = "hall_north"
    data["stages"][0]["defenders"]["zone"] = {"min": [528, 256, 0], "size": [256, 256, 128]}
    fixed, _ = solve(spec_of(data))
    zone = fixed.stages[0].objective.zone  # ty: ignore[missing-union-attribute]
    assert zone is not None
    assert (zone.min[:2], zone.max[:2]) == ((808, 536), (1304, 776))


def test_clean_spec_is_unchanged() -> None:
    spec = spec_of(base())
    fixed, changes = solve(spec)
    assert fixed == spec
    assert changes == []


def test_map_name_comes_from_the_brief() -> None:
    fixed, changes = solve(spec_of(base()), "gen0007")
    assert fixed.map.name == "gen0007"
    assert changes == [Change("map name", "map", "name", "first", "gen0007")]


def test_elements_ids_references_and_kinds_survive() -> None:
    spec = spec_of(broken(*BREAKERS))
    fixed, _ = solve(spec)
    assert [a.id for a in fixed.areas] == [a.id for a in spec.areas]
    assert [(o.id, o.between, o.kind) for o in fixed.openings] == [(o.id, o.between, o.kind) for o in spec.openings]
    assert [(r.id, r.opening) for r in fixed.ramps] == [(r.id, r.opening) for r in spec.ramps]
    assert [(c.id, c.area) for c in fixed.cover] == [(c.id, c.area) for c in spec.cover]
    assert [s.id for s in fixed.stages] == [s.id for s in spec.stages]


def test_log_is_sorted_by_solver_order_then_id() -> None:
    _, changes = solve(spec_of(broken(*BREAKERS)), "other")
    keys = [(SOLVER_ORDER.index(c.solver), c.id) for c in changes]
    assert keys == sorted(keys)


def test_same_input_gives_identical_bytes() -> None:
    def run() -> bytes:
        fixed, changes = solve(spec_of(broken(*BREAKERS)), "x")
        return json.dumps([fixed.model_dump(mode="json"), change_log_document(changes)], sort_keys=True).encode()

    assert run() == run()


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.sampled_from(BREAKERS), unique=True, max_size=len(BREAKERS)))
def test_solving_twice_equals_solving_once(breakers: list[Any]) -> None:
    spec = spec_of(broken(*breakers))
    once, _ = solve(spec)
    twice, again = solve(once)
    assert twice == once
    assert again == []


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(-3, 3), st.integers(-3, 3), st.booleans())
def test_a_clean_spec_never_changes(dx: int, dy: int, ramps: bool) -> None:
    data = base()
    if ramps:
        with_ramps(data)
    # Shifting the whole first stage's cache position by whole grid steps keeps it clean or not;
    # only clean specs are held to the rule.
    stage = find(data["stages"], "stage_bunker")
    stage["objective"]["position"] = [1456 + 16 * dx, 256 + 16 * dy, 16]
    spec = spec_of(data)
    if lint_spec(spec):
        return
    fixed, changes = solve(spec)
    assert fixed == spec
    assert changes == []


@pytest.mark.parametrize("points", [0, 1, 31])
def test_too_few_attacker_points_are_raised_to_the_minimum(points: int) -> None:
    data = base()
    find(data["stages"], "stage_plaza")["attackers"]["points"] = points
    assert any(f.code == "too-few-spawn-points" for f in lint_data(data))
    fixed, changes = solve(spec_of(data))
    assert lint_spec(fixed) == []
    stage = next(s for s in fixed.stages if s.id == "stage_plaza")
    assert stage.attackers is not None
    assert stage.attackers.points == 32
    assert next((c.solver, c.field, c.before, c.after) for c in changes if c.id == "stage_plaza") == (
        "spawns",
        "attackers.points",
        points,
        32,
    )


def test_defenders_are_raised_to_the_minimum_and_extra_points_are_kept() -> None:
    data = base()
    find(data["stages"], "stage_plaza")["defenders"]["points"] = 31
    find(data["stages"], "stage_plaza")["attackers"]["points"] = 33
    fixed, _ = solve(spec_of(data))
    stage = next(s for s in fixed.stages if s.id == "stage_plaza")
    assert stage.defenders is not None
    assert stage.attackers is not None
    assert (stage.defenders.points, stage.attackers.points) == (32, 33)
    assert lint_spec(fixed) == []


@pytest.mark.parametrize("size", [48, 96, 112])
def test_a_zone_too_small_for_its_points_grows(size: int) -> None:
    data = base()
    spawn = find(data["stages"], "stage_plaza")["defenders"]
    spawn["points"] = 2
    spawn["zone"]["size"][0] = size
    spawn["zone"]["size"][1] = size
    fixed, _ = solve(spec_of(data))
    assert lint_spec(fixed) == []
    stage = next(s for s in fixed.stages if s.id == "stage_plaza")
    assert stage.defenders is not None
    assert stage.defenders.points == 32


def test_spawn_solving_is_byte_identical() -> None:
    data = base()
    find(data["stages"], "stage_plaza")["defenders"]["points"] = 1
    find(data["stages"], "stage_plaza")["defenders"]["zone"]["size"] = [48, 48, 64]
    runs = [solve(spec_of(copy.deepcopy(data))) for _ in range(2)]
    assert runs[0][0].model_dump_json() == runs[1][0].model_dump_json()
    assert json.dumps(change_log_document(runs[0][1])) == json.dumps(change_log_document(runs[1][1]))


def test_a_raised_capture_zone_drops_to_the_floor() -> None:
    data = base()
    find(data["stages"], "stage_plaza")["objective"]["zone"] = {"min": [1056, 160, 64], "size": [192, 192, 64]}
    fixed, changes = solve(spec_of(data))
    zone = next(s for s in fixed.stages if s.id == "stage_plaza").objective.zone  # ty: ignore[missing-union-attribute]
    assert zone is not None
    assert (zone.min[2], zone.size[2]) == (0, 64)
    # growing the zone to the walls lets it see the attackers, which the sight-line step then fixes
    assert {c.solver for c in changes} == {"capture zones", "sightlines"}
    assert not [f for f in lint_spec(fixed) if f.code.startswith("capture-zone")]


@pytest.mark.parametrize("area", ["plaza", "hall_north"])
def test_defender_spawn_is_moved_out_of_the_objective_area_and_off_the_route(area: str) -> None:
    data = base()
    stage = find(data["stages"], "stage_plaza")
    stage["defenders"]["area"] = area
    stage["defenders"]["zone"] = {"min": [816, 16, 0], "size": [192, 192, 128]}
    assert lint_data(data)
    solved, changes = solve(spec_of(data))
    codes = {f.code for f in lint_spec(solved)}
    assert not codes & {"defender-spawn-in-objective-area", "defender-spawn-on-attacker-route"}
    assert lint_spec(solved) == []
    assert any(c.solver == "defender areas" and c.field == "defenders.area" for c in changes)


def test_near_miss_gaps_beside_cover_are_closed() -> None:
    data = base()
    plaza = find(data["areas"], "plaza")
    x, y = plaza["min"][0] + 160, plaza["min"][1] + 160
    data["cover"] += [
        {"id": "block_a", "area": "plaza", "min": [x, y, 0], "size": [32, 32, 64]},
        {"id": "block_b", "area": "plaza", "min": [x + 48, y, 0], "size": [32, 32, 64]},
        {"id": "block_c", "area": "plaza", "min": [plaza["min"][0] + 16, y, 0], "size": [32, 32, 64]},
    ]
    assert any(f.code == "cover-near-miss-gap" for f in lint_data(data))
    fixed, changes = solve(spec_of(data))
    assert not [f for f in lint_spec(fixed) if f.code == "cover-near-miss-gap"]
    assert {c.solver for c in changes} - {"sightlines"} == {"cover gaps"}
    assert {c.id for c in changes if c.solver == "cover gaps"} == {"block_b", "block_c"}


SPAWN_LINTS = {"spawn-zone-too-small", "spawn-points-bunched"}


def spawn_codes(spec: Spec) -> set[str]:
    return {f.code for f in lint_spec(spec)} & SPAWN_LINTS


def cramped_defenders(area: dict[str, Any], zone_size: list[int]) -> dict[str, Any]:
    """The first example with the plaza defenders squeezed into `area`, a bounded zone at its corner."""
    data = base()
    target = find(data["areas"], "armory")
    target.update(area)
    stage = find(data["stages"], "stage_plaza")
    stage["defenders"] = {"area": "armory", "zone": {"min": target["min"], "size": zone_size}, "points": 32}
    return data


def test_a_zone_too_small_for_its_points_is_moved_to_an_area_that_holds_them() -> None:
    # the armory is 256 x 256 here: 16 cells, a 32-point spawn cannot fit there
    data = cramped_defenders({"size": [256, 256, 192]}, [256, 256, 192])
    assert "spawn-zone-too-small" in {f.code for f in lint_data(data)}
    fixed, _ = solve(spec_of(data))
    assert spawn_codes(fixed) == set()
    stage = next(s for s in fixed.stages if s.id == "stage_plaza")
    assert stage.defenders is not None
    assert stage.defenders.points == 32


def test_points_bunched_in_a_narrow_area_are_spread_over_a_bigger_area() -> None:
    # 400 x 400 holds 32 cells but its longest side of points spans under the 420 the lint wants
    data = cramped_defenders({"size": [400, 400, 192]}, [400, 400, 192])
    assert "spawn-points-bunched" in {f.code for f in lint_data(data)}
    fixed, _ = solve(spec_of(data))
    assert spawn_codes(fixed) == set()


def test_a_move_for_room_keeps_the_other_spawn_lints_clean() -> None:
    data = cramped_defenders({"size": [256, 256, 192]}, [256, 256, 192])
    fixed, _ = solve(spec_of(data))
    codes = {f.code for f in lint_spec(fixed)}
    assert not codes & {"defender-spawn-in-objective-area", "defender-spawn-on-attacker-route", "unreachable-objective"}


def test_spawn_solving_gives_identical_bytes_on_two_runs() -> None:
    data = cramped_defenders({"size": [256, 256, 192]}, [256, 256, 192])
    runs = [solve(spec_of(data)) for _ in range(2)]
    dumps = [(s.model_dump_json(), [c.as_dict() for c in changes]) for s, changes in runs]
    assert dumps[0] == dumps[1]


def _spawn_cells_of(spec: Spec, stage_id: str, side: str) -> tuple[list[tuple[int, int]], Any, Any]:
    stage = next(s for s in spec.stages if s.id == stage_id)
    spawn = getattr(stage, side)
    area = next(a for a in spec.areas if a.id == spawn.area)
    return spawn_cells(spawn.zone, area, [c.box for c in spec.cover], spawn.points), spawn, area


def test_spawn_points_keep_a_hull_width_from_walls_cover_and_zone_edges() -> None:
    data = base()
    spawn = find(data["stages"], "stage_plaza")["defenders"]
    area = find(data["areas"], spawn["area"])
    spawn["zone"] = {"min": list(area["min"]), "size": list(area["size"])}  # a zone on the wall lines
    data["cover"].append(
        {
            "id": "block_spawn",
            "area": area["id"],
            "min": [area["min"][0] + 250, area["min"][1] + 250, 0],
            "size": [64, 64, 64],
        }
    )
    fixed, _ = solve(spec_of(data))
    cells, spawn_after, area_after = _spawn_cells_of(fixed, "stage_plaza", "defenders")
    assert len(cells) >= 32
    zone = spawn_after.zone
    cover = fixed.cover[-1].box
    for x, y in cells:
        for axis, value in ((0, x), (1, y)):
            assert value - area_after.min[axis] >= 32
            assert area_after.box.max[axis] - value >= 32
            assert value - zone.min[axis] >= 32
            assert zone.max[axis] - value >= 32
        gap_x = max(cover.min[0] - x, x - cover.max[0], 0)
        gap_y = max(cover.min[1] - y, y - cover.max[1], 0)
        assert max(gap_x, gap_y) >= 32


def test_a_zone_that_cannot_hold_the_points_stays_a_finding_naming_the_zone() -> None:
    data = base()
    find(data["stages"], "stage_plaza")["defenders"]["points"] = 1000  # no area has room for this many
    fixed, _ = solve(spec_of(data))
    found = [f for f in lint_spec(fixed) if f.code == "spawn-zone-too-small" and f.ids[0] == "stage_plaza"]
    assert found
    assert "defenders zone of stage stage_plaza holds" in found[0].message


def test_defender_spawn_moves_to_a_big_enough_area_off_the_route_and_the_move_is_logged() -> None:
    data = base()
    stage = find(data["stages"], "stage_plaza")
    stage["defenders"]["area"] = "hall_north"
    stage["defenders"]["zone"] = {"min": [816, 16, 0], "size": [192, 192, 128]}
    spec = spec_of(data)
    assert "defender-spawn-on-attacker-route" in {f.code for f in lint_spec(spec)}
    solved, changes = solve(spec)
    moved = next(s for s in solved.stages if s.id == "stage_plaza").defenders
    assert moved is not None
    assert moved.area != "hall_north"
    assert "defender-spawn-on-attacker-route" not in {f.code for f in lint_spec(solved)}
    assert any(c.solver == "defender areas" and c.field == "defenders.area" for c in changes)


def test_route_finding_names_the_candidates_when_none_fits() -> None:
    data = base()
    stage = find(data["stages"], "stage_plaza")
    stage["defenders"]["area"] = "hall_north"
    stage["defenders"]["points"] = 100000
    spec = spec_of(data)
    # the sight-line step may move the attackers off the route afterwards, so the finding is read before solving
    found = [f for f in lint_spec(spec) if f.code == "defender-spawn-on-attacker-route"]
    assert found
    assert "no area fits" in found[0].message
    assert all(area.id in found[0].message for area in spec.areas if area.id != "hall_north")


def test_bunched_points_the_solver_cannot_fix_are_reported_with_the_areas_tried() -> None:
    data = cramped_defenders({"size": [400, 400, 192]}, [400, 400, 192])
    spec = spec_of(data)
    found = spacing_findings(spec)
    assert [f.code for f in found] == ["spawn-spacing-unmet"]
    assert found[0].ids == ("stage_plaza", "armory")
    assert "armory" in found[0].message
    assert "tried areas armory," in found[0].message
    assert "spawn-points-bunched" not in found[0].code


def test_a_solved_spec_has_no_spacing_finding() -> None:
    fixed, _ = solve(spec_of(cramped_defenders({"size": [400, 400, 192]}, [400, 400, 192])))
    assert spacing_findings(fixed) == []


def test_solved_lint_never_carries_spawn_points_bunched() -> None:
    spec = spec_of(cramped_defenders({"size": [400, 400, 192]}, [400, 400, 192]))
    assert "spawn-points-bunched" in {f.code for f in lint_spec(spec)}
    codes = {f.code for f in lint_solved(spec)}
    assert "spawn-points-bunched" not in codes
    assert "spawn-spacing-unmet" in codes


def _cover_codes(spec: Spec) -> set[str]:
    return {f.code for f in lint_spec(spec)} & {"cover-blocks-path", "cover-overlaps-cover"}


def _in_area(spec: Spec) -> bool:
    areas = {a.id: a.box for a in spec.areas}
    return all(
        all(areas[c.area].min[i] <= c.box.min[i] and c.box.max[i] <= areas[c.area].max[i] for i in range(3))
        for c in spec.cover
    )


def test_cover_that_blocks_a_door_is_nudged_clear_inside_its_area() -> None:
    data = base()
    data["cover"].append({"id": "crate_door", "area": "plaza", "min": [800, 64, 0], "size": [32, 64, 64]})
    assert "cover-blocks-path" in _cover_codes(spec_of(data))
    fixed, changes = solve(spec_of(data))
    assert _cover_codes(fixed) == set()
    assert _in_area(fixed)
    assert lint_solved(fixed) == []
    assert {c.id for c in changes if c.solver == "cover blocks"} == {"crate_door"}


def test_overlapping_cover_is_separated_inside_the_area() -> None:
    data = base()
    data["cover"].append({"id": "crate_twin", "area": "plaza", "min": [1056, 224, 0], "size": [64, 64, 64]})
    assert "cover-overlaps-cover" in _cover_codes(spec_of(data))
    fixed, changes = solve(spec_of(data))
    assert _cover_codes(fixed) == set()
    assert _in_area(fixed)
    assert {c.id for c in changes if c.solver == "cover blocks"} == {"crate_twin"}


def test_cover_that_can_only_be_fixed_by_leaving_its_area_stays_and_is_reported() -> None:
    data = base()
    hall = find(data["areas"], "hall_south")
    hall["size"] = [256, 96, 192]
    data["cover"].append({"id": "crate_stuck", "area": "hall_south", "min": [528, 0, 0], "size": [256, 96, 64]})
    data["cover"].append({"id": "crate_stuck_b", "area": "hall_south", "min": [528, 0, 0], "size": [256, 96, 64]})
    spec = spec_of(data)
    fixed, _ = solve(spec)
    stuck = next(c for c in fixed.cover if c.id == "crate_stuck_b")
    assert _in_area(fixed)
    assert stuck.box.min == (528, 0, 0) or stuck.box.size != (256, 96, 64)
    unsolved = [f for f in lint_solved(fixed) if f.code == "cover-unsolved"]
    assert not {f.code for f in lint_solved(fixed)} & {"cover-blocks-path", "cover-overlaps-cover"}
    assert all(f.ids[1] == "hall_south" for f in unsolved)


def test_cover_solver_output_is_byte_identical() -> None:
    data = base()
    data["cover"].append({"id": "crate_twin", "area": "plaza", "min": [1056, 224, 0], "size": [64, 64, 64]})
    data["cover"].append({"id": "crate_door", "area": "plaza", "min": [800, 64, 0], "size": [32, 64, 64]})
    runs = [solve(spec_of(data)) for _ in range(2)]
    dumps = [json.dumps([runs[i][0].model_dump(mode="json"), change_log_document(runs[i][1])]) for i in range(2)]
    assert dumps[0] == dumps[1]


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.lists(
        st.tuples(st.integers(0, 28), st.integers(0, 28), st.integers(1, 8), st.integers(1, 8)),
        min_size=1,
        max_size=4,
    )
)
def test_solved_cover_never_blocks_or_overlaps_and_stays_in_its_area(boxes: list[tuple[int, int, int, int]]) -> None:
    data = base()
    plaza = find(data["areas"], "plaza")
    for index, (x, y, w, h) in enumerate(boxes):
        size = [min(w * 16, 512 - x * 16), min(h * 16, 512 - y * 16), 64]
        pos = [plaza["min"][0] + x * 16, plaza["min"][1] + y * 16, 0]
        data["cover"].append({"id": f"rand_{index}", "area": "plaza", "min": pos, "size": size})
    fixed, _ = solve(spec_of(data))
    assert _in_area(fixed)
    assert not {f.code for f in lint_solved(fixed)} & {"cover-blocks-path", "cover-overlaps-cover"}


def _outside_codes(spec: Spec) -> set[str]:
    return {f.code for f in lint_spec(spec)} & {"cover-outside-area"}


def test_cover_sticking_out_of_its_area_moves_inside() -> None:
    data = base()
    plaza = find(data["areas"], "plaza")
    far = plaza["min"][0] + plaza["size"][0] - 32
    data["cover"].append(
        {"id": "crate_out", "area": "plaza", "min": [far, plaza["min"][1] + 128, 0], "size": [64, 64, 64]}
    )
    assert _outside_codes(spec_of(data))
    fixed, changes = solve(spec_of(data))
    crate = next(c for c in fixed.cover if c.id == "crate_out")
    assert crate.box.size == (64, 64, 64)
    assert crate.box.min[0] == plaza["min"][0] + plaza["size"][0] - 64
    assert _in_area(fixed)
    assert not {f.code for f in lint_solved(fixed)} & {"cover-outside-area", "cover-unsolved"}
    assert {c.id for c in changes if c.solver == "cover blocks"} == {"crate_out"}


def test_cover_too_large_for_its_area_moves_inside_and_shrinks() -> None:
    data = base()
    hall = find(data["areas"], "hall_south")
    hall["size"] = [256, 96, 192]
    x, y = hall["min"][0], hall["min"][1]
    data["cover"].append({"id": "crate_big", "area": "hall_south", "min": [x + 64, y - 32, 0], "size": [64, 192, 64]})
    assert _outside_codes(spec_of(data))
    fixed, _ = solve(spec_of(data))
    crate = next(c for c in fixed.cover if c.id == "crate_big")
    assert crate.box.size[1] <= 96
    assert crate.box.size[0] == 64
    assert _in_area(fixed)
    assert "cover-outside-area" not in {f.code for f in lint_solved(fixed)}


def test_cover_outside_its_area_that_cannot_fit_is_reported_as_unsolved() -> None:
    data = base()
    hall = find(data["areas"], "hall_south")
    hall["size"] = [256, 96, 192]
    x, y = hall["min"][0], hall["min"][1]
    data["cover"].append({"id": "wall_a", "area": "hall_south", "min": [x, y, 0], "size": [256, 96, 64]})
    data["cover"].append({"id": "crate_lost", "area": "hall_south", "min": [x + 224, y, 0], "size": [64, 96, 64]})
    fixed, _ = solve(spec_of(data))
    lost = next(c for c in fixed.cover if c.id == "crate_lost")
    assert lost.box.min == (x + 224, y, 0)
    findings = {(f.code, f.ids) for f in lint_solved(fixed)}
    assert ("cover-unsolved", ("crate_lost", "hall_south")) in findings
    assert "cover-outside-area" not in {code for code, _ in findings}


def test_outside_fix_combines_with_blocking_and_overlap_fixes() -> None:
    data = base()
    plaza = find(data["areas"], "plaza")
    far = plaza["min"][0] + plaza["size"][0] - 32
    data["cover"].append(
        {"id": "crate_out", "area": "plaza", "min": [far, plaza["min"][1] + 128, 0], "size": [64, 64, 64]}
    )
    data["cover"].append({"id": "crate_twin", "area": "plaza", "min": [1056, 224, 0], "size": [64, 64, 64]})
    data["cover"].append({"id": "crate_door", "area": "plaza", "min": [800, 64, 0], "size": [32, 64, 64]})
    fixed, _ = solve(spec_of(data))
    assert _in_area(fixed)
    assert _cover_codes(fixed) == set()
    assert not _outside_codes(fixed)


def test_outside_cover_fix_is_byte_identical() -> None:
    data = base()
    plaza = find(data["areas"], "plaza")
    far = plaza["min"][0] + plaza["size"][0] - 32
    data["cover"].append(
        {"id": "crate_out", "area": "plaza", "min": [far, plaza["min"][1] + 128, 0], "size": [64, 64, 64]}
    )
    runs = [solve(spec_of(data)) for _ in range(2)]
    dumps = [json.dumps([r[0].model_dump(mode="json"), change_log_document(r[1])]) for r in runs]
    assert dumps[0] == dumps[1]


CRAMPED_BOTH = """
mapspec: 1
map: {name: repro, sky_height: 512, light: {pitch: -60, yaw: 45, brightness: 200}}
areas:
  - {id: a_small, kind: room, min: [0, 0, 0], size: [256, 256, 192]}
  - {id: b_big, kind: room, min: [0, 272, 0], size: [800, 512, 192]}
  - {id: o_obj, kind: room, min: [272, 0, 0], size: [256, 256, 192]}
  - {id: d_small, kind: room, min: [544, 0, 0], size: [256, 256, 192]}
openings:
  - {id: door_a_o, between: [a_small, o_obj], kind: door, offset: 64, width: 96, height: 128}
  - {id: door_a_b, between: [a_small, b_big], kind: door, offset: 64, width: 96, height: 128}
  - {id: door_b_d, between: [b_big, d_small], kind: door, offset: 64, width: 96, height: 128}
  - {id: door_d_o, between: [d_small, o_obj], kind: door, offset: 64, width: 96, height: 128}
cover: []
stages:
  - id: s1
    objective: {kind: capture, zone: {min: [304, 32, 0], size: [192, 192, 128]}}
    attackers: {area: a_small, zone: {min: [0, 0, 0], size: [256, 256, 128]}, points: 32}
    defenders: {area: d_small, zone: {min: [544, 0, 0], size: [256, 256, 128]}, points: 32}
targets: []
"""

ROUTE_FINDINGS = ("defender-spawn-on-attacker-route", "defender-spawn-in-objective-area")


def test_spacing_never_puts_both_spawns_in_one_area() -> None:
    fixed, _ = solve(spec_of(load_yaml(CRAMPED_BOTH)))
    stage = fixed.stages[0]
    assert stage.attackers is not None
    assert stage.defenders is not None
    assert stage.attackers.area != stage.defenders.area
    assert not [f for f in lint_solved(fixed) if f.code in ROUTE_FINDINGS]


def test_spacing_solve_is_idempotent_and_byte_identical() -> None:
    spec = spec_of(load_yaml(CRAMPED_BOTH))
    once, _ = solve(spec)
    twice, again = solve(once)
    assert once.model_dump(mode="json") == twice.model_dump(mode="json")
    assert again == []
    other, _ = solve(spec)
    assert json.dumps(once.model_dump(mode="json")) == json.dumps(other.model_dump(mode="json"))


def test_spacing_move_of_attackers_keeps_untouched_defenders_off_the_new_route() -> None:
    data = load_yaml(CRAMPED_BOTH)
    data["stages"][0]["defenders"]["points"] = 8
    spec = spec_of(data)
    assert not [f for f in lint_spec(spec) if f.code in ROUTE_FINDINGS]
    fixed, _ = solve(spec)
    assert not [f for f in lint_solved(fixed) if f.code in ROUTE_FINDINGS]
    again, changes = solve(fixed)
    assert again.model_dump(mode="json") == fixed.model_dump(mode="json")
    assert changes == []


def test_defenders_behind_the_objective_move_beyond_it() -> None:
    data = base()
    find(data["stages"], "stage_bunker")["defenders"] = {
        "area": "hall_south",
        "zone": {"min": [528, 0, 0], "size": [256, 240, 128]},
        "points": 16,
    }
    assert "defender-spawn-behind-objective" in {f.code for f in lint_data(data)}
    fixed, _ = solve(spec_of(data))
    assert [f.code for f in lint_spec(fixed) if f.code.startswith(("defender-spawn", "spawn-zone"))] == []


def test_defenders_too_far_from_the_objective_move_closer() -> None:
    data = base()
    start = find(data["areas"], "start")
    find(data["stages"], "stage_rear")["defenders"] = {
        "area": "start",
        "zone": {"min": start["min"], "size": [start["size"][0], start["size"][1], 128]},
        "points": 16,
    }
    assert "defender-spawn-too-far" in {f.code for f in lint_data(data)}
    fixed, changes = solve(spec_of(data))
    assert "defender-spawn-too-far" not in {f.code for f in lint_spec(fixed)}
    assert any(c.solver == "defender areas" for c in changes)


def test_attackers_in_ground_not_yet_taken_move_into_taken_ground() -> None:
    data = base()
    find(data["stages"], "stage_bunker")["attackers"] = {
        "area": "rear_yard",
        "zone": {"min": [1600, 0, 0], "size": [512, 512, 128]},
        "points": 32,
    }
    assert "attacker-spawn-not-taken" in {f.code for f in lint_data(data)}
    fixed, changes = solve(spec_of(data))
    assert [f.code for f in lint_spec(fixed) if f.code == "attacker-spawn-not-taken"] == []
    assert any(c.solver == "attacker areas" for c in changes)
