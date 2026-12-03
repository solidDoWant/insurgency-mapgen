"""The checkpoint validator: check logic on data built here, and the whole command on a fixture map."""

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from srctools.bsp import BSP

from mapgen.build.validate import (
    Box,
    Finding,
    RawEntity,
    check_entities,
    check_graph,
    check_limits,
    check_spawn_clearance,
    check_spawn_navigation,
    elements_at,
    validate_map,
    validate_warnings,
    validation_document,
)
from mapgen.cli import main
from mapgen.geometry.collision import BrushPlanes
from mapgen.model.bsp_entities import merge_script_entities, read_bsp_entities
from mapgen.model.mapscript import MapScript, read_map_script
from mapgen.model.nav import NavMesh, load_nav
from mapgen.model.objectives import ObjectiveGraph, Stage, build_objective_graph


@pytest.fixture(autouse=True)
def _open_fixture_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The compiled fixture is a small open box: its zones see each other. These tests check the other rules."""
    monkeypatch.setattr("mapgen.build.validate.check_sightlines", lambda graph, mesh: [])


FIXTURE = Path(__file__).parent.parent / "fixtures" / "fixture_checkpoint"
NAME = "fixture_checkpoint"


def _brush(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> BrushPlanes:
    normals, dists = [], []
    for axis in range(3):
        for sign, bound in ((1.0, hi[axis]), (-1.0, -lo[axis])):
            n = [0.0, 0.0, 0.0]
            n[axis] = sign
            normals.append(n)
            dists.append(bound)
    return BrushPlanes(np.array(normals), np.array(dists), np.ones(6, dtype=np.bool_))


FLOOR = _brush((-500, -500, -16), (500, 500, 0))


def _ent(
    classname: str, mapgen_id: str | None = None, origin: tuple[float, float, float] = (0, 0, 0), **keys: str
) -> RawEntity:
    return RawEntity(classname, origin, mapgen_id, keys)


SCRIPT = MapScript("m", "security", ("cp1", "cp2"))


def _graph(*problems: tuple[str, ...]) -> ObjectiveGraph:
    return ObjectiveGraph("m", 2, tuple(Stage(i, None, None, None, p) for i, p in enumerate(problems)), ())


def test_unresolved_stage_is_reported_under_its_stage_name() -> None:
    found = check_graph(_graph((), ("no point_controlpoint is named 'cp2'",)), SCRIPT)
    assert [(f.code, f.spec_ids, f.stage) for f in found] == [("stage_unresolved", ("cp2",), "cp2")]


def test_resolved_stages_give_no_finding() -> None:
    assert check_graph(_graph((), ()), SCRIPT) == []


def test_capture_zone_linked_to_no_control_point_names_its_spec_id_and_stage() -> None:
    ents = [
        _ent("point_controlpoint", targetname="cp1"),
        _ent("trigger_capture_zone", "cap_b", controlpoint="cp2"),
        _ent("ins_viewpoint"),
    ]
    found = check_entities(ents, _graph((), ()), SCRIPT)
    assert [(f.code, f.spec_ids, f.stage) for f in found] == [("capture_zone_unlinked", ("cap_b", "cp2"), "cp2")]


def test_capture_zone_link_ignores_case() -> None:
    ents = [
        _ent("point_controlpoint", targetname="CP1"),
        _ent("trigger_capture_zone", controlpoint="cp1"),
        _ent("ins_viewpoint"),
    ]
    assert check_entities(ents, _graph((), ()), SCRIPT) == []


@pytest.mark.parametrize("count", [0, 2])
def test_exactly_one_viewpoint_is_required(count: int) -> None:
    found = check_entities([_ent("ins_viewpoint")] * count, _graph(), SCRIPT)
    assert [f.code for f in found] == ["viewpoint_count"]


def test_one_viewpoint_passes() -> None:
    assert check_entities([_ent("ins_viewpoint")], _graph(), SCRIPT) == []


@pytest.mark.parametrize(("team", "bad"), [("2", False), ("3", False), ("1", True), ("4", True), ("", True)])
def test_spawn_zone_and_point_teams_must_be_security_or_insurgents(team: str, bad: bool) -> None:
    ents = [_ent("ins_viewpoint"), _ent("ins_spawnzone", "z", TeamNum=team), _ent("ins_spawnpoint", "p", TeamNum=team)]
    found = check_entities(ents, _graph(), SCRIPT)
    assert [f.code for f in found] == (["bad_team", "bad_team"] if bad else [])


def test_limit_at_exactly_80_percent_is_reported_and_below_is_not() -> None:
    def rows(percent: float) -> dict[str, object]:
        row = {"name": "faces", "used": 1, "limit": 2, "percent": percent}
        return {"lumps": [row], "edicts": {**row, "name": "edicts", "percent": 1.0}}

    assert [f.code for f in check_limits(rows(80.0))] == ["limit_near"]
    assert check_limits(rows(79.9)) == []


def test_edict_share_counts_as_a_limit() -> None:
    row = {"name": "x", "used": 1, "limit": 2, "percent": 1.0}
    found = check_limits({"lumps": [row], "edicts": {**row, "name": "edicts", "percent": 90.0}})
    assert "edicts" in found[0].message


def test_spawn_point_8_units_from_a_wall_passes_and_7_fails() -> None:
    # The hull is 16 either side of the point, so the wall face is 24 away at the clearance limit.
    ok = _brush((24, -100, 0), (40, 100, 200))
    near = _brush((23, -100, 0), (40, 100, 200))
    assert check_spawn_clearance([((0, 0, 0), "s")], [FLOOR, ok], {}) == []
    assert [f.code for f in check_spawn_clearance([((0, 0, 0), "s")], [FLOOR, near], {})] == ["spawn_clearance"]


def test_ceiling_within_8_units_of_the_hull_fails_and_8_passes() -> None:
    # The hull is lifted 1 and 72 high, so it tops out at 73.
    assert check_spawn_clearance([((0, 0, 0), None)], [FLOOR, _brush((-50, -50, 81), (50, 50, 90))], {}) == []
    found = check_spawn_clearance([((0, 0, 0), None)], [FLOOR, _brush((-50, -50, 80), (50, 50, 90))], {})
    assert len(found) == 1


def test_the_floor_does_not_count_against_clearance() -> None:
    assert check_spawn_clearance([((0, 0, 0), None)], [FLOOR], {}) == []


def test_spawn_point_inside_a_wall_names_the_element_around_it() -> None:
    elements: dict[str, Box] = {"big": ((-100, -100, 0), (100, 100, 100)), "wall_a": ((-5, -5, 0), (5, 5, 50))}
    found = check_spawn_clearance([((0, 0, 0), None)], [FLOOR, _brush((-5, -5, 0), (5, 5, 50))], elements)
    assert found[0].spec_ids == ("wall_a",)


def test_mapgen_id_wins_and_both_ids_are_named() -> None:
    elements: dict[str, Box] = {"wall_a": ((-5, -5, 0), (5, 5, 50))}
    found = check_spawn_clearance([((0, 0, 0), "sp_1")], [FLOOR, _brush((-5, -5, 0), (5, 5, 50))], elements)
    assert found[0].spec_ids == ("sp_1", "wall_a")


def test_element_lookup_takes_the_smallest_box_and_the_lowest_id_on_a_tie() -> None:
    boxes: dict[str, Box] = {
        "b": ((0, 0, 0), (10, 10, 10)),
        "a": ((0, 0, 0), (10, 10, 10)),
        "big": ((-50, -50, -50), (50, 50, 50)),
    }
    assert elements_at((5, 5, 5), boxes) == "a"
    assert elements_at((20, 5, 5), boxes) == "big"
    assert elements_at((99, 5, 5), boxes) is None


def _copy_fixture(tmp_path: Path) -> Path:
    for ext in ("bsp", "nav", "txt"):
        shutil.copyfile(FIXTURE / f"{NAME}.{ext}", tmp_path / f"{NAME}.{ext}")
    ids = {"schema_version": 1, "elements": {"room_b": {"mins": [-256, -256, 0], "maxs": [-100, 256, 192]}}}
    (tmp_path / f"{NAME}.ids.json").write_text(json.dumps(ids))
    return tmp_path / f"{NAME}.bsp"


def _plant(bsp_path: Path, classname: str, **keys: str) -> None:
    bsp = BSP(bsp_path)
    bsp.ents.create_ent(classname, **keys)
    bsp.save()


def test_fixture_map_passes_and_findings_are_byte_identical_across_runs(tmp_path: Path) -> None:
    bsp = _copy_fixture(tmp_path)
    first = json.dumps(validation_document(NAME, validate_map(bsp)), sort_keys=True)
    second = json.dumps(validation_document(NAME, validate_map(bsp)), sort_keys=True)
    assert first == second
    assert json.loads(first)["findings"] == []


def test_missing_sibling_files_are_reported(tmp_path: Path) -> None:
    bsp = _copy_fixture(tmp_path)
    (tmp_path / f"{NAME}.ids.json").unlink()
    (tmp_path / f"{NAME}.nav").unlink()
    found = validate_map(bsp)
    assert sorted(f.message.split(" ")[0] for f in found if f.code == "missing_file") == [
        f"{NAME}.ids.json",
        f"{NAME}.nav",
    ]


def test_planted_spawn_point_next_to_the_hull_wall_is_reported_by_spec_id(tmp_path: Path) -> None:
    bsp = _copy_fixture(tmp_path)
    _plant(bsp, "ins_spawnpoint", origin="-238 150 0", TeamNum="3", targetname="sp", mapgen_id="spawn_bad")
    found = validate_map(bsp)
    assert [(f.code, f.spec_ids) for f in found if f.code == "spawn_clearance"] == [
        ("spawn_clearance", ("room_b", "spawn_bad"))
    ]


def test_planted_spawn_point_outside_every_zone_is_reported(tmp_path: Path) -> None:
    bsp = _copy_fixture(tmp_path)
    _plant(bsp, "ins_spawnpoint", origin="400 0 0", TeamNum="2", mapgen_id="spawn_lost")
    found = validate_map(bsp)
    assert [(f.code, f.spec_ids) for f in found if f.code == "spawn_outside_zone"] == [
        ("spawn_outside_zone", ("spawn_lost",))
    ]


def test_planted_capture_zone_with_a_wrong_link_is_reported_by_spec_id(tmp_path: Path) -> None:
    bsp = _copy_fixture(tmp_path)
    _plant(bsp, "trigger_capture_zone", controlpoint="cp9", mapgen_id="cap_lost", targetname="capx")
    found = validate_map(bsp)
    assert [(f.code, f.spec_ids) for f in found if f.code == "capture_zone_unlinked"] == [
        ("capture_zone_unlinked", ("cap_lost",))
    ]


def test_cli_exits_1_with_findings_and_0_without(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bsp = _copy_fixture(tmp_path)
    assert main(["validate", str(bsp)]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    _plant(bsp, "ins_viewpoint", origin="0 0 0")
    assert main(["validate", str(bsp)]) == 1
    assert "viewpoint_count" in capsys.readouterr().err


def _fixture_graph(mesh: NavMesh, bsp: Path) -> tuple[Finding, ...]:
    script = read_map_script(FIXTURE / f"{NAME}.txt", NAME)
    graph = build_objective_graph(merge_script_entities(read_bsp_entities(bsp, NAME), script), script, mesh)
    return tuple(check_spawn_navigation(graph, mesh))


def test_fixture_spawn_points_are_on_connected_nav_areas() -> None:
    assert _fixture_graph(load_nav(FIXTURE / f"{NAME}.nav"), FIXTURE / f"{NAME}.bsp") == ()


def test_spawn_point_floating_above_the_nav_mesh_is_reported(tmp_path: Path) -> None:
    bsp = _copy_fixture(tmp_path)
    _plant(bsp, "ins_spawnpoint", origin="-500 0 100", TeamNum="2", targetname="sp", mapgen_id="spawn_high")
    found = [f for f in validate_map(bsp) if f.code == "spawn_off_nav"]
    assert len(found) == 1
    assert "-500 0 100" in found[0].message


def test_spawn_point_on_an_area_cut_off_from_the_objective_is_reported() -> None:
    mesh = load_nav(FIXTURE / f"{NAME}.nav")
    # Area 2 holds the Security spawn grid; cut it off from the rest of the mesh.
    cut = tuple(dataclasses.replace(a, connections=((), (), (), ())) if a.id == 2 else a for a in mesh.areas)
    found = _fixture_graph(dataclasses.replace(mesh, areas=cut), FIXTURE / f"{NAME}.bsp")
    assert {f.code for f in found} == {"spawn_unconnected"}
    assert len(found) == 4


def test_ring_spawn_point_outside_every_zone_is_not_reported(tmp_path: Path) -> None:
    bsp = _copy_fixture(tmp_path)
    _plant(bsp, "ins_spawnpoint", origin="400 0 0", TeamNum="2", mapgen_id="cp1", objective_ring="cp1")
    assert [f for f in validate_map(bsp) if f.code == "spawn_outside_zone"] == []


def test_spawn_point_of_one_stage_near_another_objective_is_a_warning_not_a_finding(tmp_path: Path) -> None:
    bsp = _copy_fixture(tmp_path)
    _plant(bsp, "ins_spawnpoint", origin="400 0 0", TeamNum="3", mapgen_id="cp1", objective_ring="cp1")
    warnings = validate_warnings(bsp)
    assert [w for w in warnings if w.startswith("objective cp2: a spawn point of cp1 at")] != []
    assert not any(w.startswith("objective cp1") for w in warnings)
    document = validation_document(NAME, validate_map(bsp), warnings)
    assert document["warnings"] == sorted(warnings)
    assert document["passed"] is True


def test_spawn_point_just_beyond_400_units_of_another_objective_gives_no_warning(tmp_path: Path) -> None:
    bsp = _copy_fixture(tmp_path)
    _plant(bsp, "ins_spawnpoint", origin="913 0 0", TeamNum="3", mapgen_id="cp1", objective_ring="cp1")
    assert validate_warnings(bsp) == []
