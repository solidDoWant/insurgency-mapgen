"""The ring of respawn points around each objective, and the check that finds a map without one."""

from __future__ import annotations

from pathlib import Path

from mapgen.spec import Spec, parse_spec
from mapgen.spec.lint import load_yaml, objective_area
from mapgen.spec.ring import (
    CAPPED_DISTANCE,
    RING_MAX_RADIUS,
    RING_MIN_POINTS,
    RING_MIN_RADIUS,
    RING_RADIUS,
    _contains,
    cross_stage_warnings,
    distance,
    in_capture_zone,
    objective_point,
    ring_problems,
    ring_shortages,
    spawn_rings,
)

FIRST = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"


def _spec() -> Spec:
    spec, findings = parse_spec(load_yaml(FIRST.read_text(encoding="utf-8")))
    assert spec is not None, findings
    return spec


def _ring_points(spec: Spec) -> list[tuple[tuple[int, int, int], str, bool]]:
    return [(p, stage, True) for stage, ring in spawn_rings(spec).items() for p in ring]


def test_each_objective_gets_a_ring_between_300_and_400_units_out_of_its_capture_zone() -> None:
    spec = _spec()
    rings = spawn_rings(spec)
    previous = None
    for stage in spec.stages:
        center = objective_point(stage)
        assert center is not None
        assert len(rings[stage.id]) >= RING_MIN_POINTS
        for point in rings[stage.id]:
            assert RING_MIN_RADIUS <= distance(point, center) <= RING_RADIUS
            assert not in_capture_zone(stage, point[0], point[1])
            if previous is not None:
                assert distance(point, previous) >= CAPPED_DISTANCE
        previous = center


def test_no_ring_point_stands_within_range_of_another_objective() -> None:
    spec = _spec()
    for stage_id, ring in spawn_rings(spec).items():
        for stage in spec.stages:
            if stage.id != stage_id:
                center = objective_point(stage)
                assert center is not None
                assert all(distance(p, center) > RING_RADIUS for p in ring)


def test_ring_points_are_the_same_on_every_run() -> None:
    assert spawn_rings(_spec()) == spawn_rings(_spec())


def test_a_map_with_only_ring_points_passes_the_ring_check() -> None:
    spec = _spec()
    assert ring_problems(spec, _ring_points(spec)) == []


def test_a_stage_with_no_ring_points_is_reported() -> None:
    spec = _spec()
    kept = [p for p in _ring_points(spec) if p[1] != spec.stages[0].id]
    assert any("0 usable ring spawn points" in text for text in ring_problems(spec, kept))


def test_a_ring_point_in_the_capture_zone_is_reported() -> None:
    spec = _spec()
    stage = spec.stages[0]
    center = objective_point(stage)
    assert center is not None
    inside = (center[0], center[1], 0)
    problems = ring_problems(spec, [*_ring_points(spec), (inside, stage.id, True)])
    assert any("inside the capture zone" in text for text in problems)


def test_a_ring_point_off_400_units_is_reported() -> None:
    spec = _spec()
    stage = spec.stages[0]
    center = objective_point(stage)
    assert center is not None
    far = (center[0] + RING_MAX_RADIUS + 1, center[1], 0)
    problems = ring_problems(spec, [*_ring_points(spec), (far, stage.id, True)])
    assert any("more than 750" in text for text in problems)


def test_a_ring_point_exactly_750_units_out_is_not_reported_for_distance() -> None:
    spec = _spec()
    stage = spec.stages[0]
    center = objective_point(stage)
    assert center is not None
    edge = (center[0] + RING_MAX_RADIUS, center[1], center[2])
    problems = ring_problems(spec, [*_ring_points(spec), (edge, stage.id, True)])
    assert not any("more than 750" in text for text in problems)


def test_a_point_of_another_stage_within_400_units_of_an_objective_is_reported() -> None:
    spec = _spec()
    stage, other = spec.stages[0], spec.stages[1]
    center = objective_point(stage)
    assert center is not None
    near = (center[0] + RING_RADIUS, center[1], center[2])
    points = [*_ring_points(spec), (near, other.id, False)]
    warnings = cross_stage_warnings(spec, points)
    assert any(text.startswith(f"stage {stage.id}: a spawn point of stage {other.id}") for text in warnings)
    assert ring_problems(spec, points) == []


def test_a_point_of_another_stage_just_beyond_400_units_is_not_reported() -> None:
    spec = _spec()
    stage, other = spec.stages[0], spec.stages[1]
    center = objective_point(stage)
    assert center is not None
    far = (center[0] + RING_RADIUS + 1, center[1], center[2])
    warnings = cross_stage_warnings(spec, [*_ring_points(spec), (far, other.id, False)])
    assert not any(f"stage {stage.id}: a spawn point" in text for text in warnings)


def test_a_ring_point_near_the_previous_objective_is_reported() -> None:
    spec = _spec()
    stage, previous = spec.stages[1], objective_point(spec.stages[0])
    assert previous is not None
    near = (previous[0], previous[1], 0)
    problems = ring_problems(spec, [*_ring_points(spec), (near, stage.id, True)])
    assert any("from the previous objective" in text for text in problems)


def test_ring_points_stand_in_areas_next_to_the_objective_area() -> None:
    spec = _spec()
    assert ring_shortages(spec) == []
    for stage in spec.stages:
        goal = objective_area(spec, stage)
        assert goal is not None
        areas = {a.id: a for a in spec.areas}
        homes = {next(n for n, a in areas.items() if _contains(a, p)) for p in spawn_rings(spec)[stage.id]}
        assert homes - {goal.id}


# One 768-unit yard with the objective in its middle and a neighbour a wall away: the yard has
# no cover, so every floor cell within 400 units is in sight, and the neighbour is out of reach.
CROWDED = """
mapspec: 1
map: {name: crowded, sky_height: 512, light: {pitch: -60, yaw: 45, brightness: 200}}
areas:
  - {id: start, kind: yard, min: [0, 0, 0], size: [768, 768, 256]}
  - {id: yard, kind: yard, min: [784, 0, 0], size: [768, 768, 256]}
openings:
  - {id: door, between: [start, yard], kind: door, offset: 64, width: 96, height: 128}
stages:
  - id: only
    objective: {kind: capture, zone: {min: [1072, 288, 0], size: [192, 192, 128]}}
    attackers: {area: start, zone: {min: [0, 0, 0], size: [768, 768, 128]}, points: 8}
    defenders: {area: yard, zone: {min: [784, 0, 0], size: [768, 768, 128]}, points: 8}
"""


def test_a_spec_with_no_hidden_floor_near_the_objective_gets_a_design_finding() -> None:
    spec, errors = parse_spec(load_yaml(CROWDED))
    assert spec is not None, errors
    assert spawn_rings(spec)["only"] == []
    [finding] = ring_shortages(spec)
    assert finding.code == "ring-points-short"
    assert finding.ids == ("only",)
    assert "0 floor cells" in finding.message
    assert "in sight" in finding.message


def test_ring_shortages_are_the_same_on_every_run() -> None:
    spec, _ = parse_spec(load_yaml(CROWDED))
    assert spec is not None
    assert ring_shortages(spec) == ring_shortages(spec)


# A walled yard holds the objective with no hidden floor 300 to 400 units out; a side corridor
# 200 units from the objective is off the attackers' route and has room.
SIDE_CORRIDOR = """
mapspec: 1
map: {name: side, sky_height: 512, light: {pitch: -60, yaw: 45, brightness: 200}}
areas:
  - {id: start, kind: yard, min: [0, 0, 0], size: [768, 768, 256]}
  - {id: yard, kind: yard, min: [784, 0, 0], size: [768, 768, 256]}
  - {id: side, kind: room, min: [1072, 784, 0], size: [192, 96, 256]}
openings:
  - {id: door, between: [start, yard], kind: door, offset: 64, width: 96, height: 128}
  - {id: gap, between: [yard, side], kind: door, offset: 64, width: 96, height: 128}
stages:
  - id: only
    objective: {kind: capture, zone: {min: [1072, 464, 0], size: [192, 192, 128]}}
    attackers: {area: start, zone: {min: [0, 0, 0], size: [768, 768, 128]}, points: 8}
    defenders: {area: yard, zone: {min: [784, 0, 0], size: [768, 768, 128]}, points: 8}
"""


def test_a_shortage_in_the_usual_ring_is_made_up_from_nearer_floor_on_the_defenders_side() -> None:
    spec, errors = parse_spec(load_yaml(SIDE_CORRIDOR))
    assert spec is not None, errors
    assert ring_shortages(spec) == []
    ring = spawn_rings(spec)["only"]
    center = objective_point(spec.stages[0])
    assert center is not None
    assert len(ring) >= RING_MIN_POINTS
    assert all(p[1] >= 784 and distance(p, center) <= RING_RADIUS for p in ring)
    assert any(distance(p, center) < RING_MIN_RADIUS for p in ring)


# The only hidden floor is a side room 400 to 750 units from the objective.
FAR_SIDE_ROOM = SIDE_CORRIDOR.replace("zone: {min: [1072, 464, 0]", "zone: {min: [1072, 0, 0]")


def test_a_ring_is_placed_from_floor_400_to_750_units_out_when_nearer_floor_is_short() -> None:
    spec, errors = parse_spec(load_yaml(FAR_SIDE_ROOM))
    assert spec is not None, errors
    assert ring_shortages(spec) == []
    ring = spawn_rings(spec)["only"]
    center = objective_point(spec.stages[0])
    assert center is not None
    assert len(ring) >= RING_MIN_POINTS
    assert all(RING_RADIUS < distance(p, center) <= RING_MAX_RADIUS for p in ring)
    points = [(p, "only", True) for p in ring]
    assert ring_problems(spec, points) == []


def test_floor_beyond_750_units_is_not_used_for_the_ring() -> None:
    moved = FAR_SIDE_ROOM.replace("min: [1072, 784, 0]", "min: [1072, 1100, 0]")
    spec, errors = parse_spec(load_yaml(moved))
    assert spec is not None, errors
    ring = spawn_rings(spec)["only"]
    center = objective_point(spec.stages[0])
    assert center is not None
    assert ring == []
    assert [f.code for f in ring_shortages(spec)] == ["ring-points-short"]
