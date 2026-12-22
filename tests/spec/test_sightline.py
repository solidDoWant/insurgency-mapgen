"""The spawn-sightline lint and solver, on specs built in code."""

import copy
from typing import Any

from mapgen.generate.solvers import solve
from mapgen.spec.lint import lint_data, lint_spec
from mapgen.spec.model import Spec, parse_spec
from mapgen.spec.sightline import Zone, sightlines, zone_points

ROOM = [512, 512, 192]


def _area(ident: str, x: int, y: int) -> dict[str, Any]:
    return {"id": ident, "kind": "room", "min": [x, y, 0], "size": ROOM}


def _door(ident: str, a: str, b: str, offset: int = 208, width: int = 96) -> dict[str, Any]:
    return {"id": ident, "between": [a, b], "kind": "door", "offset": offset, "width": width, "height": 128}


def _zone(x: int, y: int, w: int = 512, h: int = 512) -> dict[str, Any]:
    return {"min": [x, y, 0], "size": [w, h, 128]}


def _spec(**changes: Any) -> dict[str, Any]:
    """Attackers two turns from the capture room, defenders east of it, a side room north of them."""
    data: dict[str, Any] = {
        "mapspec": 1,
        "map": {"name": "sight", "sky_height": 512, "light": {"pitch": -60, "yaw": 45, "brightness": 200}},
        "areas": [
            _area("att", 0, -528),
            _area("hall", 528, -528),
            _area("cap", 528, 0),
            _area("def", 1056, 0),
            _area("side", 1056, 528),
        ],
        "openings": [
            _door("door_att_hall", "att", "hall", offset=0, width=48),
            _door("door_hall_cap", "hall", "cap", offset=0, width=48),
            _door("door_cap_def", "cap", "def", offset=0),
            _door("door_def_side", "def", "side", offset=0),
        ],
        "stages": [
            {
                "id": "s0",
                "objective": {"kind": "capture", "zone": _zone(880, 128, 128, 128)},
                "attackers": {"area": "att", "zone": _zone(0, -528), "points": 32},
                "defenders": {"area": "def", "zone": _zone(1056, 0), "points": 32},
            }
        ],
    }
    data.update(changes)
    return data


def _sight(data: dict[str, Any]) -> list[str]:
    return [str(f) for f in lint_data(data) if f.code == "spawn-sightline"]


def test_aligned_doorway_names_the_stage_both_zones_and_a_ray() -> None:
    found = _sight(_spec())
    assert len(found) == 1
    assert "in stage s0 the capture zone and the defenders spawn zone" in found[0]
    assert "ray from (" in found[0]


def test_a_wall_between_the_zones_gives_no_finding() -> None:
    data = _spec()
    data["openings"] = [o for o in data["openings"] if o["id"] != "door_cap_def"]
    assert _sight(data) == []


def test_ceiling_high_cover_blocks_the_ray_but_low_cover_does_not() -> None:
    data = _spec()
    data["openings"] = [data["openings"][2]]
    wall = {"id": "screen", "area": "def", "min": [1056, 0, 0], "size": [16, 512, 192]}
    data["cover"] = [wall]
    assert [m for m in _sight(data) if "defenders" in m and "capture" in m] == []
    data["cover"] = [{**wall, "size": [16, 512, 64]}]
    assert [m for m in _sight(data) if "defenders" in m and "capture" in m] != []


def test_counterattack_pairs_the_next_attackers_with_the_captured_stage() -> None:
    data = _spec()
    data["areas"] = [_area("a0", 0, 0), _area("d0", 528, 0), _area("x1", 1056, 0)]
    data["openings"] = [_door("door_d0_x1", "d0", "x1")]
    data["stages"] = [
        {
            "id": "s0",
            "attackers": {"area": "a0", "zone": _zone(0, 0), "points": 32},
            "defenders": {"area": "d0", "zone": _zone(528, 0), "points": 32},
        },
        {"id": "s1", "attackers": {"area": "x1", "zone": _zone(1056, 0), "points": 32}},
    ]
    found = _sight(data)
    assert len(found) == 1
    assert "the counterattack after stage s0" in found[0]
    assert "defenders spawn zone" in found[0]
    assert "attackers spawn zone of stage s1" in found[0]


def test_solver_turns_the_spawn_away_behind_a_wall() -> None:
    data = _spec()
    spec, findings = parse_spec(data)
    assert spec is not None
    assert findings == []
    fixed, changes = solve(spec)
    assert [f for f in lint_spec(fixed) if f.code == "spawn-sightline"] == []
    assert sightlines(fixed) == []
    moved = {c.field.split(".")[0] for c in changes if c.solver == "sightlines"}
    assert moved
    assert fixed.stages[0].defenders is not None
    assert fixed.stages[0].defenders.area == "side"


def test_solver_leaves_the_finding_when_no_place_works() -> None:
    data = _spec()
    data["areas"] = data["areas"][:4]
    data["openings"] = data["openings"][:3]
    spec, _ = parse_spec(data)
    assert spec is not None
    fixed, _ = solve(spec)
    assert any(f.code == "spawn-sightline" for f in lint_spec(fixed))


def test_linting_twice_gives_identical_output() -> None:
    data = _spec()
    first = [str(f) for f in lint_data(copy.deepcopy(data))]
    second = [str(f) for f in lint_data(copy.deepcopy(data))]
    assert first == second
    assert first
    spec = Spec.model_validate(data)
    assert sightlines(spec) == sightlines(spec)


def test_sample_points_of_a_zone_far_larger_than_its_area_stay_inside_the_area() -> None:
    data = _spec()
    data["stages"][0]["attackers"]["zone"] = _zone(0, -528, 100_000_000, 100_000_000)
    spec = Spec.model_validate(data)
    area = next(a for a in spec.areas if a.id == spec.stages[0].attackers.area)  # ty: ignore[missing-union-attribute]
    points = zone_points(spec, Zone(stage=spec.stages[0].id, role="attackers"))
    assert points
    assert all(area.min[i] <= p[i] <= area.box.max[i] for p in points for i in range(2))
