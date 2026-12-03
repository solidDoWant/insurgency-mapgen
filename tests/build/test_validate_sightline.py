"""The compiled-map sight check, on meshes and graphs built here."""

import shutil
from pathlib import Path

import numpy as np

from mapgen.build.validate import Finding, check_sightlines, validate_map
from mapgen.geometry.collision import BrushPlanes, CollisionMesh, mesh_from_brushes
from mapgen.model.objectives import Objective, ObjectiveGraph, SpawnZone, Stage

FIXTURE = Path(__file__).parent.parent / "fixtures" / "fixture_checkpoint"
Vec = tuple[float, float, float]


def _brush(lo: Vec, hi: Vec) -> BrushPlanes:
    normals, dists = [], []
    for axis in range(3):
        for sign, bound in ((1.0, hi[axis]), (-1.0, -lo[axis])):
            n = [0.0, 0.0, 0.0]
            n[axis] = sign
            normals.append(n)
            dists.append(bound)
    return BrushPlanes(np.array(normals), np.array(dists), np.ones(6, dtype=np.bool_))


def _mesh(wall: bool) -> CollisionMesh:
    # Two rooms along x split by a wall at x=0 with a doorway (y -32..32) unless `wall` closes it.
    brushes = [_brush((-400, -400, 200), (400, 400, 216)), _brush((-400, -400, -16), (400, 400, 0))]
    brushes.append(_brush((-2000, 1000, 0), (2000, 1016, 200)))  # hides the capture zone
    brushes += [_brush((-8, -400, 0), (8, -32, 200)), _brush((-8, 32, 0), (8, 400, 200))]
    if wall:
        brushes.append(_brush((-8, -32, 0), (8, 32, 200)))
    return mesh_from_brushes(brushes)


def _zone(name: str, team: int, x: float) -> SpawnZone:
    return SpawnZone(name, team, (), ((x, 0.0, 0.0), (x, 8.0, 0.0)), (), ())


def _stage(index: int, name: str, att_x: float, def_x: float, objective_x: float = 1000) -> Stage:
    goal = Objective(name, "capture_zone", (objective_x, 3000.0, 0.0), "bsp", None, (), ())
    return Stage(index, goal, _zone(f"att{index}", 2, att_x), _zone(f"def{index}", 3, def_x), ())


def _graph(*stages: Stage) -> ObjectiveGraph:
    return ObjectiveGraph("m", 2, stages, ())


def test_doorway_between_the_spawn_zones_names_the_zones_and_a_ray() -> None:
    found = check_sightlines(_graph(_stage(0, "cp1", -300, 300)), _mesh(wall=False))
    assert [f.code for f in found] == ["spawn_sightline"]
    assert found[0].stage == "cp1"
    assert "attackers spawn zone att0" in found[0].message
    assert "defenders spawn zone def0" in found[0].message
    assert "ray from -300 0 64 to 300 0 64" in found[0].message


def test_solid_wall_between_the_zones_gives_no_finding() -> None:
    assert check_sightlines(_graph(_stage(0, "cp1", -300, 300)), _mesh(wall=True)) == []


def test_counterattack_zones_that_see_each_other_name_the_counterattack() -> None:
    # Stage 0 is split by the wall; stage 1's attackers stand in view of stage 0's defenders.
    first = _stage(0, "cp1", -300, 300)
    second = _stage(1, "cp2", 300, 3000)
    found = check_sightlines(_graph(first, second), _mesh(wall=True))
    counter = [f for f in found if "counterattack" in f.message]
    assert len(counter) == 1
    assert "after stage cp1" in counter[0].message
    assert "def0" in counter[0].message
    assert "att1" in counter[0].message


def test_the_last_stage_has_no_counterattack_pair() -> None:
    found = check_sightlines(_graph(_stage(0, "cp1", -300, 300)), _mesh(wall=True))
    assert not any("counterattack" in f.message for f in found)


def test_findings_are_identical_across_runs() -> None:
    graph = _graph(_stage(0, "cp1", -300, 300))
    runs = [check_sightlines(graph, _mesh(wall=False)) for _ in range(2)]
    assert runs[0] == runs[1]
    assert all(isinstance(f, Finding) for f in runs[0])


def test_validate_map_runs_the_sight_check_on_the_compiled_fixture(tmp_path: Path) -> None:
    for ext in ("bsp", "nav", "txt"):
        shutil.copyfile(FIXTURE / f"fixture_checkpoint.{ext}", tmp_path / f"fixture_checkpoint.{ext}")
    found = validate_map(tmp_path / "fixture_checkpoint.bsp")
    assert any(f.code == "spawn_sightline" for f in found)
