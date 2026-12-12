"""Door and breakable descriptions from key values, and their place on nav, objectives and routes."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from srctools.bsp import BSP
from srctools.const import BSPContents

from mapgen.analyze import registered, write
from mapgen.analyze.doors import (
    attach_context,
    crossing_connections,
    describe_breakable,
    describe_door,
    nav_areas_near,
    read_ladders,
)
from mapgen.model.nav import VISIBLE_AREA_DTYPE, NavArea, NavMesh

FIXTURES = Path(__file__).parents[1] / "fixtures"


def area(area_id: int, x: float, attributes: int = 0) -> NavArea:
    return NavArea(
        id=area_id,
        attributes=attributes,
        north_west=(x, 100.0, 0.0),
        south_east=(x + 100.0, 0.0, 0.0),
        north_east_z=0.0,
        south_west_z=0.0,
        connections=((), (), (), ()),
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


def mesh(*areas: NavArea) -> NavMesh:
    return NavMesh(16, 4, 0, True, (), False, tuple(areas), ())


@pytest.mark.parametrize(
    ("flags", "modes"),
    [(0, ["none"]), (256, ["use"]), (1024, ["touch"]), (1280, ["touch", "use"])],
)
def test_func_door_opening_modes_follow_the_use_and_touch_flags(flags: int, modes: list[str]) -> None:
    door = describe_door({"classname": "func_door", "spawnflags": str(flags)})
    assert door["opening_modes"] == modes


def test_prop_door_flags_are_not_the_func_door_flags() -> None:
    door = describe_door({"classname": "prop_door_rotating", "spawnflags": str(32768 | 2048)})
    assert door["locked"] is True
    # 32768 is the prop door's touch bit; for a func_door it means nothing.
    func = describe_door({"classname": "func_door", "spawnflags": str(32768)})
    assert func["opening_modes"] == ["none"]
    assert func["locked"] is False


def test_return_delay_minus_one_means_the_prop_door_never_closes() -> None:
    never = describe_door({"classname": "prop_door_rotating", "returndelay": "-1"})
    assert never["auto_close"] is False
    assert never["auto_close_delay"] is None
    later = describe_door({"classname": "prop_door_rotating", "returndelay": "3.5"})
    assert later["auto_close"] is True
    assert later["auto_close_delay"] == 3.5


def test_toggle_func_door_does_not_auto_close_whatever_its_wait() -> None:
    door = describe_door({"classname": "func_door", "wait": "4", "spawnflags": "32"})
    assert door["auto_close"] is False


def test_rotating_doors_report_the_angle_and_sliding_doors_none() -> None:
    rot = describe_door({"classname": "func_door_rotating", "distance": "90", "speed": "100"})
    assert rot["open_angle"] == 90.0
    assert rot["speed"] == 100.0
    assert describe_door({"classname": "func_door", "distance": "90"})["open_angle"] is None


def test_garbage_numbers_fall_back_to_defaults() -> None:
    door = describe_door({"classname": "func_door", "speed": "fast", "spawnflags": "x"})
    assert door["speed"] == 0.0
    assert door["spawnflags"] == 0


def breakable(**kv: str) -> dict[str, Any]:
    result = describe_breakable(kv)
    assert result is not None
    return dict(result)


def test_breakable_material_and_bullet_rules() -> None:
    wood = breakable(classname="func_breakable", health="20", material="1")
    assert wood["material"] == "wood"
    assert wood["broken_by"] == ["bullets", "explosives"]
    assert breakable(classname="func_breakable", health="20", material="7")["broken_by"] == []
    assert breakable(classname="func_breakable", health="20", spawnflags="1")["broken_by"] == ["trigger"]
    assert breakable(classname="func_breakable", health="0")["broken_by"] == ["explosives"]


def test_glass_surface_and_props_with_health_are_breakable_but_props_without_are_not() -> None:
    assert breakable(classname="func_breakable_surf", health="1")["kind"] == "glass_surface"
    assert describe_breakable({"classname": "prop_physics", "health": "0"}) is None
    prop = breakable(classname="prop_dynamic", health="50")
    assert prop["kind"] == "prop"
    assert prop["health"] == 50.0


def test_nav_areas_near_includes_the_margin_and_excludes_beyond() -> None:
    nav = mesh(area(1, 0.0), area(2, 200.0), area(3, 400.0))
    bounds = ((100.0, 10.0, 0.0), (110.0, 20.0, 50.0))
    assert [a.id for a in nav_areas_near(nav, bounds)] == [1]
    wide = ((100.0, 10.0, 0.0), (200.0, 20.0, 50.0))  # touches area 1 edge and area 2
    assert [a.id for a in nav_areas_near(nav, wide)] == [1, 2]
    gap = ((115.0, 10.0, 0.0), (185.0, 20.0, 50.0))  # 15 from both edges: inside the margin
    assert [a.id for a in nav_areas_near(nav, gap)] == [1, 2]
    far = ((117.0, 10.0, 0.0), (183.0, 20.0, 50.0))  # 17 from both edges: outside
    assert nav_areas_near(nav, far) == []


def test_context_lists_the_objectives_and_routes_through_the_door_areas() -> None:
    nav = mesh(area(1, 0.0, attributes=4), area(2, 200.0))
    item: dict[str, Any] = {"_bounds": ((95.0, 10.0, 0.0), (105.0, 20.0, 50.0))}
    stages = [{"stage": 0, "objective": {"nav_areas": [2]}}, {"stage": 1, "objective": {"nav_areas": [9]}}]
    routes: list[Any] = [
        {"stage": 0, "attacker": {"areas": [1, 2]}, "defender": {"areas": [2]}},
        {"stage": 1, "attacker": None, "defender": {"areas": [1]}},
    ]
    items = [item]
    attach_context(items, nav, stages, routes)
    assert item["nav_areas"] == [1]
    assert item["nav_attributes"] == [4]
    assert item["objectives"] == []
    assert item["routes"] == [{"stage": 0, "team": "attacker"}, {"stage": 1, "team": "defender"}]


def test_connection_through_a_glass_surface_is_listed_and_one_beside_it_is_not() -> None:
    joined = replace(area(1, 0.0), connections=((), (2,), (), ()))
    nav = mesh(joined, area(2, 200.0), area(3, 0.0))
    through = ((140.0, 40.0, -10.0), (142.0, 60.0, 50.0))
    beside = ((140.0, 80.0, -10.0), (142.0, 99.0, 50.0))
    assert crossing_connections(nav, through) == [[1, 2]]
    assert crossing_connections(nav, beside) == []
    past_the_end = ((300.0, 40.0, -10.0), (302.0, 60.0, 50.0))
    assert crossing_connections(nav, past_the_end) == []


def test_crossing_connections_are_listed_for_glass_but_not_for_doors() -> None:
    joined = replace(area(1, 0.0), connections=((), (2,), (), ()))
    nav = mesh(joined, area(2, 200.0))
    bounds = ((140.0, 40.0, -10.0), (142.0, 60.0, 50.0))
    glass: dict[str, Any] = {"_bounds": bounds, "group": "breakables", "kind": "glass_surface"}
    door: dict[str, Any] = {"_bounds": bounds, "group": "doors"}
    attach_context([glass, door], nav, [], [])
    assert glass["crossing_connections"] == [[1, 2]]
    assert door["crossing_connections"] == []


def test_doors_analyzer_on_a_fixture_is_byte_identical_across_runs(tmp_path: Path) -> None:
    analyzer = registered()["doors"]
    first = write(analyzer, FIXTURES, "fixture_checkpoint", tmp_path / "a").read_bytes()
    second = write(analyzer, FIXTURES, "fixture_checkpoint", tmp_path / "b").read_bytes()
    assert first == second
    document = json.loads(first)
    assert document["results"].keys() == {"doors", "breakables", "ladders", "surfaces_outside_nav"}
    assert document["schema"] == {"name": "doors", "version": 3}


def _ladder_brush_in_the_world(tmp_path: Path, keep_entity: bool) -> Path:
    """`fixture_ladder` with its ladder brush also placed in the world, and its ladder entity removed unless
    `keep_entity`."""
    bsp = BSP(FIXTURES / "fixture_ladder" / "fixture_ladder.bsp")
    (entity,) = bsp.ents.by_class["func_simpleladder"]
    brushes = [brush for leaf in bsp.bmodels[entity].node.iter_leafs() for brush in leaf.brushes]
    assert brushes
    assert all(brush.contents & BSPContents.LADDER for brush in brushes)
    if not keep_entity:
        del bsp.bmodels[entity]
        bsp.ents.remove_ent(entity)
    world = next(model for ent, model in bsp.bmodels.items() if ent["classname"] == "worldspawn")
    next(world.node.iter_leafs()).brushes.extend(brushes)
    path = tmp_path / "ladder_brush.bsp"
    bsp.save(str(path))
    return path


def test_a_world_brush_with_ladder_contents_is_read_as_a_ladder(tmp_path: Path) -> None:
    path = _ladder_brush_in_the_world(tmp_path, keep_entity=False)
    assert not BSP(path).ents.by_class["func_simpleladder"]
    (ladder,) = read_ladders(path)
    # The ladder brush of fixture_ladder.vmf spans x 112..128, y -32..32, z 0..128.
    assert ladder["classname"] == "ladder_brush"
    assert ladder["bounds"] == {"mins": [112.0, -32.0, 0.0], "maxs": [128.0, 32.0, 128.0]}
    assert ladder["bottom"] == [120.0, 0.0, 0.0]
    assert ladder["top"] == [120.0, 0.0, 128.0]
    assert ladder["length"] == 128.0


def test_a_ladder_brush_inside_a_ladder_entity_is_one_ladder(tmp_path: Path) -> None:
    (ladder,) = read_ladders(_ladder_brush_in_the_world(tmp_path, keep_entity=True))
    assert ladder["classname"] == "func_simpleladder"


def test_ladder_brush_ids_follow_the_entity_indices(tmp_path: Path) -> None:
    path = _ladder_brush_in_the_world(tmp_path, keep_entity=False)
    (ladder,) = read_ladders(path)
    assert ladder["id"] == len(BSP(path).ents.entities)
