"""The objective profile on nav meshes and walls built in code, and on the checkpoint fixture."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from mapgen.analyze import registered, write
from mapgen.analyze.objective_profile import profile_stages
from mapgen.geometry import BrushPlanes, CollisionMesh, mesh_from_brushes
from mapgen.model.nav import VISIBLE_AREA_DTYPE, NavArea, NavMesh

FIXTURES = Path(__file__).parents[1] / "fixtures"


def area(area_id: int, x: float, y: float, links: dict[int, tuple[int, ...]]) -> NavArea:
    connections = tuple(links.get(direction, ()) for direction in range(4))
    return NavArea(
        id=area_id,
        attributes=0,
        north_west=(x, y, 0.0),
        south_east=(x + 100.0, y + 100.0, 0.0),
        north_east_z=0.0,
        south_west_z=0.0,
        connections=connections,  # type: ignore[arg-type]
        hiding_spots=(),
        encounter_paths=(),
        place_index=0,
        ladders_up=(),
        ladders_down=(),
        earliest_occupy_times=(0.0, 0.0),
        light_intensity=(0.0, 0.0, 0.0, 0.0),
        visible_areas=np.zeros(0, dtype=VISIBLE_AREA_DTYPE),
        inherit_visibility_from=0,
        insurgency_area_data=0,
    )


def row_mesh(extra: tuple[NavArea, ...] = ()) -> NavMesh:
    """Ten areas in a row, ids 1..10, area n spanning x in [100(n-1), 100n]; each links east and west."""
    areas = []
    for i in range(10):
        links: dict[int, tuple[int, ...]] = {}
        if i < 9:
            links[1] = (i + 2,)
        if i > 0:
            links[3] = (i,)
        areas.append(area(i + 1, 100.0 * i, 0.0, links))
    return NavMesh(16, 4, 0, True, (), False, (*areas, *extra), ())


def wall(x_lo: float, x_hi: float) -> BrushPlanes:
    normals = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    dists = np.array([x_hi, -x_lo, 500, 500, 500, 500], dtype=np.float64)
    return BrushPlanes(normals, dists, np.ones(6, dtype=np.bool_))


def box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> BrushPlanes:
    normals = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    dists = np.array([hi[0], -lo[0], hi[1], -lo[1], hi[2], -lo[2]], dtype=np.float64)
    return BrushPlanes(normals, dists, np.ones(6, dtype=np.bool_))


OPEN = mesh_from_brushes([])


def stage(objective: dict[str, Any] | None, attacker: list[int], defender: list[int]) -> dict[str, Any]:
    return {
        "stage": 0,
        "objective": objective,
        "attacker_spawn": {"nav_areas": attacker},
        "defender_spawn": {"nav_areas": defender},
        "problems": [],
    }


def zone(areas: list[int], lo: list[float], hi: list[float]) -> dict[str, Any]:
    return {
        "control_point": "cp",
        "kind": "capture_zone",
        "position": [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 36.0],
        "footprint": {"mins": lo, "maxs": hi},
        "nav_areas": areas,
    }


def cache(origin: list[float], areas: list[int]) -> dict[str, Any]:
    return {
        "control_point": "cp",
        "kind": "cache",
        "position": origin,
        "footprint": None,
        "nav_areas": areas,
    }


def profile(
    objective: dict[str, Any] | None, mesh: NavMesh, collision: CollisionMesh = OPEN, **spawns: list[int]
) -> Any:
    entry = stage(objective, spawns.get("attacker", [1]), spawns.get("defender", [10]))
    return profile_stages([entry], mesh, collision)[0]


def test_capture_zone_footprint_is_its_bounds_and_horizontal_area() -> None:
    result = profile(zone([5], [410.0, 20.0, 0.0], [490.0, 70.0, 90.0]), row_mesh())
    assert result["footprint"] == {"area": 80.0 * 50.0, "mins": [410.0, 20.0, 0.0], "maxs": [490.0, 70.0, 90.0]}


def test_cache_footprint_is_a_box_around_its_origin() -> None:
    result = profile(cache([450.0, 50.0, 8.0], [5]), row_mesh())
    assert result["footprint"] == {"area": 32.0 * 32.0, "mins": [434.0, 34.0, -8.0], "maxs": [466.0, 66.0, 24.0]}


def test_capture_zone_entrances_count_connections_into_its_areas() -> None:
    # Areas 5 and 6 are entered from 4 and 7; area 11 north of 5 adds a third way in.
    north = area(11, 400.0, -100.0, {2: (5,)})
    mesh = row_mesh((north,))
    mesh = replace(
        mesh,
        areas=tuple(replace(a, connections=(*(((11,) if a.id == 5 else ()),), *a.connections[1:])) for a in mesh.areas),
    )
    assert profile(zone([5, 6], [400.0, 0.0, 0.0], [600.0, 100.0, 90.0]), mesh)["entrances"] == 3
    assert profile(zone([5, 6, 7], [400.0, 0.0, 0.0], [700.0, 100.0, 90.0]), mesh)["entrances"] == 3
    assert profile(zone([1], [0.0, 0.0, 0.0], [100.0, 100.0, 90.0]), row_mesh())["entrances"] == 1


def test_cache_entrances_count_the_room_within_400_units_of_walking() -> None:
    # A cache in area 1: the room is areas 1 to 5 (100 units per step), entered from 6 and from 11 beside 5.
    beside = area(11, 400.0, -100.0, {2: (5,)})
    mesh = row_mesh((beside,))
    mesh = replace(
        mesh,
        areas=tuple(replace(a, connections=(*(((11,) if a.id == 5 else ()),), *a.connections[1:])) for a in mesh.areas),
    )
    assert profile(cache([50.0, 50.0, 0.0], [1]), mesh)["entrances"] == 2
    # From area 2 the room is 1 to 6 and 11, entered from 7 only.
    assert profile(cache([150.0, 50.0, 0.0], [2]), mesh)["entrances"] == 1
    # From area 5 the room is 1 to 9, entered from 10 only, and 11 is inside.
    assert profile(cache([450.0, 50.0, 0.0], [5]), mesh)["entrances"] == 1


def test_defenders_that_can_see_the_objective_exclude_attacker_side_and_walled_off_areas() -> None:
    # Objective in area 5; attackers start in area 1, defenders in area 10; a wall in area 6 blocks areas 7 to 10.
    objective = zone([5], [400.0, 0.0, 0.0], [500.0, 100.0, 90.0])
    walled = mesh_from_brushes([wall(590.0, 610.0)])
    view = profile(objective, row_mesh(), walled)["defender_view"]
    assert view["positions"] == 5  # areas 6 to 10 are closer to the defenders than to the attackers
    assert view["areas"] == [6]
    assert view["seeing"] == 1
    open_view = profile(objective, row_mesh(), OPEN)["defender_view"]
    assert open_view["areas"] == [6, 7, 8, 9, 10]
    assert open_view["nearest"] == np.hypot(100.0, 28.0)
    assert open_view["farthest"] > open_view["nearest"]


def test_zone_whose_control_point_is_inside_a_prop_is_still_seen_from_its_other_areas() -> None:
    # The prop encloses the control point in area 5 (x 450, y 50, z 36); area 6 is open.
    objective = zone([5, 6], [400.0, 0.0, 0.0], [500.0, 100.0, 90.0])
    objective["position"] = [450.0, 50.0, 36.0]
    prop = mesh_from_brushes([box((430.0, 30.0, 20.0), (470.0, 70.0, 60.0))])
    view = profile(objective, row_mesh(), prop)["defender_view"]
    assert view["seeing"] == 5
    assert view["areas"] == [6, 7, 8, 9, 10]
    assert view["nearest"] == 28.0


def test_a_stage_without_an_objective_has_only_its_problems() -> None:
    entry = stage(None, [1], [10])
    entry["problems"] = ["no cache"]
    assert profile_stages([entry], row_mesh(), OPEN) == [{"stage": 0, "problems": ["no cache"]}]


def test_objective_profile_runs_on_the_fixture_through_the_framework(tmp_path: Path) -> None:
    target = write(registered()["objective-profile"], FIXTURES, "fixture_checkpoint", tmp_path)
    document = json.loads(target.read_bytes())
    assert document["schema"] == {"name": "objective-profile", "version": 2}
    first, second = document["results"]["stages"]
    assert first["kind"] == "capture_zone"
    assert first["footprint"]["area"] > 0
    assert first["entrances"] >= 2
    assert second["entrances"] >= 1
    assert first["defender_view"]["positions"] > 0
    assert (tmp_path / "fixture_checkpoint" / "objectives.json").is_file()
    assert (
        target.read_bytes()
        == write(registered()["objective-profile"], FIXTURES, "fixture_checkpoint", tmp_path).read_bytes()
    )
