"""The sight-line step ends a sight line by changing the opening, then the entry, and only then the spawn zone."""

from typing import Any

from mapgen.generate.solvers import HARD_SPAWN_CODES, Change, solve
from mapgen.spec import Spec, parse_spec
from mapgen.spec.lint import lint_spec
from mapgen.spec.sightline import Zone, sightline_findings, zone_points

LIGHT = {"pitch": -60, "yaw": 45, "brightness": 200}


def _door(ident: str, first: str, second: str, offset: int, width: int) -> dict[str, Any]:
    return {"id": ident, "between": [first, second], "kind": "door", "offset": offset, "width": width, "height": 96}


def _spec(data: dict[str, Any]) -> Spec:
    spec, findings = parse_spec(data)
    assert spec is not None, findings
    return spec


def two_ray_data() -> dict[str, Any]:
    """Stage s2: a capture room and the defenders' room see each other; stage s3: the same for the attackers."""
    return {
        "mapspec": 1,
        "map": {"name": "t", "sky_height": 512, "light": LIGHT},
        "areas": [
            {"id": "w2", "kind": "room", "min": [1616, -1360, 0], "size": [432, 528, 128]},
            {"id": "m2", "kind": "yard", "min": [2064, -1008, 0], "size": [496, 560, 128]},
            {"id": "c2", "kind": "room", "min": [2432, -432, 0], "size": [224, 208, 128]},
            {"id": "w3", "kind": "room", "min": [1792, 1312, 0], "size": [256, 256, 128]},
            {"id": "m3", "kind": "yard", "min": [2064, 1280, 0], "size": [496, 592, 128]},
            {"id": "c3", "kind": "room", "min": [2576, 1680, 0], "size": [192, 192, 128]},
        ],
        "openings": [
            _door("d2a", "w2", "m2", 80, 96),
            _door("d2b", "m2", "c2", 0, 64),
            _door("d3a", "w3", "m3", 96, 96),
            _door("d3b", "m3", "c3", 0, 96),
        ],
        "stages": [
            {
                "id": "s2",
                "objective": {"kind": "capture", "zone": {"min": [2464, -416, 0], "size": [128, 128, 64]}},
                "defenders": {"area": "w2", "zone": {"min": [1616, -1360, 0], "size": [432, 528, 128]}, "points": 8},
            },
            {
                "id": "s3",
                "objective": {"kind": "capture", "zone": {"min": [2584, 1688, 0], "size": [176, 176, 64]}},
                "attackers": {"area": "w3", "zone": {"min": [1792, 1312, 0], "size": [256, 256, 128]}, "points": 8},
            },
        ],
    }


def corridor_data() -> dict[str, Any]:
    """A spawn room two doors wide with the narrowest door, its spawn points on two rows, looking at a cache.

    One narrow door cannot hide both rows from the cache, whatever its offset, so only an L-entry ends the sight.
    """
    return {
        "mapspec": 1,
        "map": {"name": "t", "sky_height": 512, "light": LIGHT, "min_spawn_points": 0},
        "areas": [
            {"id": "w", "kind": "room", "min": [0, 96, 0], "size": [256, 128, 128]},
            {"id": "e", "kind": "room", "min": [272, 0, 0], "size": [528, 512, 128]},
        ],
        "openings": [_door("door", "w", "e", 0, 48)],
        "stages": [
            {
                "id": "s1",
                "objective": {"kind": "cache", "position": [704, 160, 0]},
                "attackers": {"area": "w", "zone": {"min": [0, 96, 0], "size": [256, 128, 128]}, "points": 4},
            }
        ],
    }


def spawn_changes(changes: list[Change]) -> list[Change]:
    return [c for c in changes if c.field.startswith(("attackers.", "defenders."))]


def test_the_two_reported_sight_lines_are_both_gone_after_solving() -> None:
    spec = _spec(two_ray_data())
    assert [f.message for f in sightline_findings(spec)] == [
        "in stage s2 the capture zone and the defenders spawn zone see each other: "
        "the ray from (2544, -328, 64) to (1648, -1328, 64) is not blocked",
        "in stage s3 the capture zone and the attackers spawn zone see each other: "
        "the ray from (2584, 1776, 64) to (1824, 1344, 64) is not blocked",
    ]
    fixed, _ = solve(spec)
    assert sightline_findings(fixed) == []


def test_a_narrower_or_moved_opening_is_taken_before_moving_a_spawn_zone() -> None:
    fixed, changes = solve(_spec(two_ray_data()))
    sightlines = [c for c in changes if c.solver == "sightlines"]
    assert sightlines
    assert {c.id for c in sightlines} <= {"d2a", "d3a"}
    assert spawn_changes(changes) == [c for c in changes if c.field.endswith("points")]
    assert fixed.cover == ()


def test_an_l_entry_is_added_when_no_opening_change_works_and_the_spawn_zone_stays() -> None:
    spec = _spec(corridor_data())
    assert [f.code for f in sightline_findings(spec)] == ["spawn-sightline"]
    fixed, changes = solve(spec)
    assert sightline_findings(fixed) == []
    assert [c.id for c in changes if c.solver == "sightlines"] == [c.id for c in fixed.cover]
    assert len(fixed.cover) == 1
    stub = fixed.cover[0]
    assert stub.box.max[2] == 128
    assert fixed.openings == spec.openings
    assert fixed.stages == spec.stages


def test_sight_line_solving_gives_identical_bytes_on_two_runs() -> None:
    for data in (two_ray_data(), corridor_data()):
        first, log_a = solve(_spec(data))
        second, log_b = solve(_spec(data))
        assert first.model_dump_json() == second.model_dump_json()
        assert [c.as_dict() for c in log_a] == [c.as_dict() for c in log_b]


def long_yard_data() -> dict[str, Any]:
    """A yard capture zone 1280 long, of which the build keeps a 768 window, and a room that sees only that window."""
    return {
        "mapspec": 1,
        "map": {"name": "t", "sky_height": 512, "light": LIGHT, "min_spawn_points": 0},
        "areas": [
            {"id": "yard", "kind": "yard", "min": [0, 0, 0], "size": [1280, 512, 256]},
            {"id": "room", "kind": "room", "min": [208, -528, 0], "size": [320, 512, 256]},
        ],
        "openings": [_door("door", "room", "yard", 160, 96)],
        "stages": [
            {
                "id": "s1",
                "objective": {"kind": "capture", "zone": {"min": [0, 0, 0], "size": [1280, 512, 128]}},
                "defenders": {"area": "room", "zone": {"min": [208, -528, 0], "size": [320, 512, 128]}, "points": 4},
            }
        ],
    }


def test_the_lint_samples_the_zone_the_map_is_written_with_and_the_solver_clears_it() -> None:
    spec = _spec(long_yard_data())
    assert [f.code for f in lint_spec(spec) if f.code == "spawn-sightline"] == ["spawn-sightline"]
    assert [p[0] for p in zone_points(spec, Zone("s1", "capture"))][::3] == [256, 640, 1024]
    fixed, _ = solve(spec)
    assert sightline_findings(fixed) == []


def doorway_reach_data() -> dict[str, Any]:
    """A capture room as wide as its door's whole wall run, and a defenders' room whose zone is flush with that wall.

    No door of any width or offset hides every capture point from every spawn point, and no stub in the spawn
    room can stand between points that lie in the doorway, so only a smaller spawn zone ends the sight.
    """
    return {
        "mapspec": 1,
        "map": {"name": "t", "sky_height": 512, "light": LIGHT},
        "areas": [
            {"id": "c", "kind": "room", "min": [1024, 1536, 0], "size": [128, 128, 128]},
            {"id": "w", "kind": "room", "min": [1024, 1680, 0], "size": [1024, 768, 128]},
        ],
        "openings": [_door("d", "c", "w", 32, 48)],
        "stages": [
            {
                "id": "s1",
                "objective": {"kind": "capture", "zone": {"min": [1024, 1536, 0], "size": [128, 128, 64]}},
                "defenders": {"area": "w", "zone": {"min": [1024, 1680, 0], "size": [1024, 768, 128]}, "points": 4},
            }
        ],
    }


def test_a_capture_zone_that_reaches_the_doorway_is_hidden_by_a_smaller_spawn_zone() -> None:
    spec = _spec(doorway_reach_data())
    assert [f.code for f in sightline_findings(spec)] == ["spawn-sightline"]
    base = {(f.code, f.ids) for f in lint_spec(spec)}
    fixed, changes = solve(spec)
    assert sightline_findings(fixed) == []
    assert fixed.openings == spec.openings
    assert fixed.cover == ()
    assert fixed.stages[0].defenders is not None
    assert spec.stages[0].defenders is not None
    assert fixed.stages[0].defenders.zone.size[0] < spec.stages[0].defenders.zone.size[0]
    new = {(f.code, f.ids) for f in lint_spec(fixed)} - base
    assert {code for code, _ in new if code in HARD_SPAWN_CODES or code == "spawn-sightline"} == set()
    logged = {c.field for c in changes if c.solver == "sightlines"}
    assert not [f for f in logged if f.startswith("objective")]
    assert {"defenders.zone.size[0]", "defenders.zone.size[1]"} <= logged
