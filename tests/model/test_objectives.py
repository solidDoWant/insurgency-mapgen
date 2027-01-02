"""The objective graph on entities, scripts and nav meshes built in code."""

import json
from pathlib import Path
from typing import Literal

import numpy as np

from mapgen.analyze import registered, write
from mapgen.analyze.objectives import graph_json
from mapgen.analyze.output import dumps
from mapgen.model.bsp_entities import CheckpointEntities, CheckpointEntity, Volume, assign_spawn_points
from mapgen.model.mapscript import parse_map_script
from mapgen.model.nav import VISIBLE_AREA_DTYPE, NavArea, NavMesh
from mapgen.model.navgraph import area_height_at
from mapgen.model.objectives import AreaLocator, ObjectiveGraph, build_objective_graph

FIXTURES = Path(__file__).parents[1] / "fixtures"


def area(area_id: int, x: float, y: float, z: float = 0.0, size: float = 100.0) -> NavArea:
    return NavArea(
        id=area_id,
        attributes=0,
        north_west=(x, y, z),
        south_east=(x + size, y + size, z),
        north_east_z=z,
        south_west_z=z,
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


# A row of ten 100x100 areas along x, ids 1..10, area n spanning x in [100(n-1), 100n].
MESH = NavMesh(16, 4, 0, True, (), False, tuple(area(i + 1, 100.0 * i, 0.0) for i in range(10)), ())


def box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Volume:
    rows = [
        [1, 0, 0, hi[0]],
        [-1, 0, 0, -lo[0]],
        [0, 1, 0, hi[1]],
        [0, -1, 0, -lo[1]],
        [0, 0, 1, hi[2]],
        [0, 0, -1, -lo[2]],
    ]
    return Volume((np.array(rows, dtype=np.float64),))


def brush(
    classname: str,
    name: str,
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    team: int | None = None,
    links: tuple[tuple[str, str], ...] = (),
) -> CheckpointEntity:
    centre = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
    return CheckpointEntity(classname, name, team, True, centre, (lo, hi), links=links, volume=box(lo, hi))


def point(
    classname: str,
    name: str | None,
    origin: tuple[float, float, float],
    *,
    team: int | None = None,
    links: tuple[tuple[str, str], ...] = (),
    source: Literal["bsp", "script"] = "bsp",
) -> CheckpointEntity:
    return CheckpointEntity(classname, name, team, True, origin, None, source=source, links=links)


SCRIPT = """
"cp"
{
  "checkpoint"
  {
    "AttackingTeam" "Security"
    "controlpoint" "cp_a"
    "controlpoint" "CP_B"
    "spawnzones"
    {
      "0" "SZ_1"
      "1" "sz_2"
    }
  }
}
"""


def two_stage_entities() -> list[CheckpointEntity]:
    return [
        # Stage 0: a cache the script places in area 5; stage 1: a capture zone over areas 9 and 10.
        point("point_controlpoint", "CP_A", (450.0, 50.0, 72.0)),
        point(
            "obj_weapon_cache",
            "cache_a",
            (450.0, 50.0, 0.0),
            team=3,
            links=(("controlpoint", "cp_A"),),
            source="script",
        ),
        point("point_controlpoint", "cp_b", (950.0, 50.0, 40.0)),
        brush(
            "trigger_capture_zone",
            "cap_b",
            (800.0, 0.0, -10.0),
            (1000.0, 100.0, 100.0),
            links=(("controlpoint", "cp_b"),),
        ),
        # Stage 0 zones: attackers (2) over area 1, defenders (3) over areas 6 and 7 in two entities.
        brush("ins_spawnzone", "sz_1", (0.0, 0.0, -10.0), (100.0, 100.0, 100.0), team=2),
        brush(
            "ins_spawnzone", "sz_1", (500.0, 0.0, -10.0), (600.0, 100.0, 100.0), team=3, links=(("blockzone", "bz_1"),)
        ),
        brush("ins_spawnzone", "Sz_1", (600.0, 0.0, -10.0), (700.0, 100.0, 100.0), team=3),
        # Stage 1 zones: attackers over area 2, defenders over area 10.
        brush("ins_spawnzone", "sz_2", (100.0, 0.0, -10.0), (200.0, 100.0, 100.0), team=2),
        brush("ins_spawnzone", "sz_2", (900.0, 0.0, -10.0), (1000.0, 100.0, 100.0), team=3),
        brush("ins_blockzone", "bz_1", (400.0, 0.0, -10.0), (700.0, 100.0, 100.0), team=3),
        # Objects the script doesn't use.
        point("point_controlpoint", "cp_other", (0.0, 0.0, 0.0)),
        brush("ins_spawnzone", "sz_other", (300.0, 0.0, -10.0), (400.0, 100.0, 100.0), team=2),
        brush("ins_blockzone", "bz_other", (300.0, 0.0, -10.0), (400.0, 100.0, 100.0), team=3),
        # A spawn point of the attackers' stage 0 zone, in area 1.
        point("ins_spawnpoint", None, (50.0, 50.0, 0.0), team=2),
    ]


def graph_of(entities: list[CheckpointEntity], script: str = SCRIPT, mesh: NavMesh = MESH) -> ObjectiveGraph:
    model = CheckpointEntities("test_map", tuple(assign_spawn_points(entities)))
    return build_objective_graph(model, parse_map_script(script, "test_map"), mesh)


def test_stages_follow_the_script_order_with_their_objectives() -> None:
    graph = graph_of(two_stage_entities())
    assert [s.index for s in graph.stages] == [0, 1]
    first, second = (s.objective for s in graph.stages)
    assert first is not None
    assert second is not None
    assert (first.control_point, first.kind, first.nav_areas) == ("cp_a", "cache", (5,))
    assert first.position == (450.0, 50.0, 0.0)
    assert first.footprint is None
    assert (second.control_point, second.kind, second.nav_areas) == ("CP_B", "capture_zone", (9, 10))
    assert second.footprint == ((800.0, 0.0, -10.0), (1000.0, 100.0, 100.0))
    assert all(not s.problems for s in graph.stages)


def test_spawn_zones_split_by_the_attacking_team_and_union_every_entity_of_the_name() -> None:
    graph = graph_of(two_stage_entities())
    assert graph.attacking_team == 2
    stage = graph.stages[0]
    assert stage.attacker_spawn is not None
    assert stage.defender_spawn is not None
    assert (stage.attacker_spawn.team, stage.attacker_spawn.nav_areas) == (2, (1,))
    assert stage.attacker_spawn.spawn_points == ((50.0, 50.0, 0.0),)
    assert (stage.defender_spawn.team, stage.defender_spawn.nav_areas) == (3, (6, 7))
    assert len(stage.defender_spawn.entities) == 2
    assert stage.defender_spawn.block_zones == ("bz_1",)
    later = graph.stages[1]
    assert later.attacker_spawn is not None
    assert later.attacker_spawn.nav_areas == (2,)
    assert later.defender_spawn is not None
    assert later.defender_spawn.nav_areas == (10,)


def test_insurgents_attacking_swaps_the_zones() -> None:
    graph = graph_of(two_stage_entities(), SCRIPT.replace("Security", "insurgents"))
    stage = graph.stages[0]
    assert graph.attacking_team == 3
    assert stage.attacker_spawn is not None
    assert stage.attacker_spawn.nav_areas == (6, 7)
    assert stage.defender_spawn is not None
    assert stage.defender_spawn.nav_areas == (1,)


def test_cache_position_and_source_come_from_the_entity_that_placed_it() -> None:
    for source in ("bsp", "script"):
        entities = [e for e in two_stage_entities() if e.classname != "obj_weapon_cache"]
        entities.append(
            point("obj_weapon_cache", "c", (250.0, 60.0, 8.0), team=3, links=(("controlpoint", "cp_a"),), source=source)
        )
        objective = graph_of(entities).stages[0].objective
        assert objective is not None
        assert (objective.kind, objective.position, objective.source) == ("cache", (250.0, 60.0, 8.0), source)
        assert objective.nav_areas == (3,)


def test_objects_the_script_does_not_use_are_listed_as_unused() -> None:
    graph = graph_of(two_stage_entities())
    assert sorted((e.classname, e.targetname) for e in graph.unused) == [
        ("ins_blockzone", "bz_other"),
        ("ins_spawnzone", "sz_other"),
        ("point_controlpoint", "cp_other"),
    ]


def test_an_unresolvable_stage_records_its_problems_and_keeps_the_others() -> None:
    entities = [e for e in two_stage_entities() if e.targetname not in ("cap_b",)]
    # Stage 1's defender zone floats far above every nav area.
    entities = [e for e in entities if not (e.targetname == "sz_2" and e.team == 3)]
    entities.append(brush("ins_spawnzone", "sz_2", (900.0, 0.0, 500.0), (1000.0, 100.0, 600.0), team=3))
    graph = graph_of(entities)
    assert graph.stages[0].problems == ()
    assert graph.stages[1].objective is None
    assert graph.stages[1].problems == (
        "control point 'CP_B' has no cache or capture zone",
        "defender spawn zone 'sz_2' covers no nav area",
    )


def test_missing_spawn_zones_and_objects_are_problems() -> None:
    script = SCRIPT.replace('"1" "sz_2"', "").replace('"CP_B"', '"cp_gone"')
    graph = graph_of(
        [e for e in two_stage_entities() if not ((e.targetname or "").lower() == "sz_1" and e.team == 3)], script
    )
    assert graph.stages[0].problems == ("spawn zone 'SZ_1' has no defender entity",)
    assert graph.stages[1].problems == (
        "no point_controlpoint is named 'cp_gone'",
        "the script names no spawn zone for stage 1",
    )


def test_a_point_lies_on_the_area_under_it_within_the_vertical_tolerance() -> None:
    mesh = NavMesh(16, 4, 0, True, (), False, (area(1, 0.0, 0.0, 0.0), area(2, 0.0, 0.0, 200.0)), ())
    script = SCRIPT.replace('"controlpoint" "CP_B"', "")
    for height, expected in ((64.0, (1,)), (65.0, ()), (136.0, (2,)), (150.0, (2,))):
        entities = [
            point("point_controlpoint", "cp_a", (50.0, 50.0, 0.0)),
            point("obj_weapon_cache", "c", (50.0, 50.0, height), links=(("controlpoint", "cp_a"),)),
        ]
        objective = graph_of(entities, script, mesh).stages[0].objective
        assert objective is not None
        assert objective.nav_areas == expected, height


def test_the_graph_json_is_the_same_bytes_every_time() -> None:
    first = dumps(graph_json(graph_of(two_stage_entities())))
    assert first == dumps(graph_json(graph_of(two_stage_entities())))
    assert b'"unused"' in first


def test_a_cache_beside_the_nav_takes_the_nearest_area_within_its_reach() -> None:
    # The nav generator leaves a hole under a solid cache prop: areas 1 and 2 end 40 and 60 units away.
    mesh = NavMesh(16, 4, 0, True, (), False, (area(1, 0.0, 0.0), area(2, 200.0, 0.0)), ())
    script = SCRIPT.replace('"controlpoint" "CP_B"', "")
    for x, expected in ((140.0, (1,)), (148.0, (1,)), (149.0, ()), (160.0, (2,))):
        entities = [
            point("point_controlpoint", "cp_a", (x, 50.0, 72.0)),
            point("obj_weapon_cache", "c", (x, 50.0, 0.0), links=(("controlpoint", "cp_a"),)),
        ]
        objective = graph_of(entities, script, mesh).stages[0].objective
        assert objective is not None
        assert objective.nav_areas == expected, x


def test_objectives_analyzer_writes_the_fixture_stages_through_the_framework(tmp_path: Path) -> None:
    # The checkpoint fixture has three rooms in a row: A (west) holds the first security spawn,
    # B (middle) holds cp1 and both the first insurgent and the second security spawn,
    # C (east) holds cp2 and the second insurgent spawn.
    target = write(registered()["objectives"], FIXTURES, "fixture_checkpoint", tmp_path)
    document = json.loads(target.read_bytes())
    assert target == tmp_path / "fixture_checkpoint" / "objectives.json"
    assert document["schema"] == {"name": "objectives", "version": 1}
    first, second = document["results"]["stages"]
    assert [s["stage"] for s in (first, second)] == [0, 1]
    assert (first["objective"]["control_point"], first["objective"]["kind"]) == ("cp1", "capture_zone")
    assert (second["objective"]["control_point"], second["objective"]["position"]) == ("cp2", [512.0, 0.0, 72.0])
    assert first["attacker_spawn"]["team"] == 2
    assert first["defender_spawn"]["team"] == 3
    room_a = first["attacker_spawn"]["nav_areas"]
    room_b = first["defender_spawn"]["nav_areas"]
    room_c = second["defender_spawn"]["nav_areas"]
    assert room_a
    assert room_b
    assert room_c
    assert not set(room_a) & set(room_b)
    assert not set(room_b) & set(room_c)
    assert first["objective"]["nav_areas"] == room_b == second["attacker_spawn"]["nav_areas"]
    assert second["objective"]["nav_areas"] == room_c
    assert first["problems"] == second["problems"] == []
    assert (
        target.read_bytes() == write(registered()["objectives"], FIXTURES, "fixture_checkpoint", tmp_path).read_bytes()
    )


def test_a_capture_zone_over_a_part_of_a_large_area_covers_that_area() -> None:
    # The zone lies between the centres of areas 9 and 10 and holds neither.
    entities = [
        point("point_controlpoint", "cp_a", (925.0, 50.0, 0.0)),
        brush(
            "trigger_capture_zone",
            "cap_a",
            (880.0, 20.0, -10.0),
            (940.0, 80.0, 100.0),
            links=(("controlpoint", "cp_a"),),
        ),
    ]
    script = SCRIPT.replace('"controlpoint" "CP_B"', "")
    stage = graph_of(entities, script).stages[0]
    assert stage.objective is not None
    assert stage.objective.nav_areas == (9, 10)
    assert not [p for p in stage.problems if "capture zone" in p]


def test_area_locator_under_matches_bruteforce_reference() -> None:
    areas = (
        area(1, 0.0, 0.0, 0.0, size=100.0),
        area(2, 0.0, 0.0, 50.0, size=100.0),
        area(3, 120.0, 0.0, 10.0, size=80.0),
        area(4, 250.0, 10.0, -20.0, size=50.0),
        area(5, 0.0, 130.0, 0.0, size=100.0),
    )
    mesh = NavMesh(16, 4, 0, True, (), False, areas, ())
    locator = AreaLocator(mesh)
    points = [
        (50.0, 50.0, 0.0),
        (50.0, 50.0, 25.0),
        (50.0, 50.0, 48.0),
        (50.0, 50.0, 200.0),
        (110.0, 50.0, 5.0),
        (225.0, 20.0, -10.0),
        (-30.0, -30.0, 0.0),
        (500.0, 500.0, 0.0),
    ]
    for reach in (0.0, 15.0, 48.0):
        for pt in points:
            x, y, z = pt
            best: tuple[float, float, int] | None = None
            for a in sorted(mesh.areas, key=lambda item: item.id):
                nw, se = a.north_west, a.south_east
                gap = float(np.hypot(max(nw[0] - x, 0.0, x - se[0]), max(nw[1] - y, 0.0, y - se[1])))
                if gap > reach:
                    continue
                dz = abs(z - area_height_at(a, x, y))
                if dz <= 64.0 and (best is None or (gap, dz, a.id) < best):
                    best = (gap, dz, a.id)
            expected = None if best is None else best[2]
            assert locator.under(pt, reach=reach) == expected, (pt, reach)
