"""Every region export checks that the collision mesh holds the ground under the nav areas, and fails loudly if not."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from mapgen.cli import main
from mapgen.geometry.collision import CollisionMesh, load_collision_mesh
from mapgen.sim import export_check
from mapgen.sim.export_check import check_export, failures, processor_name
from mapgen.sim.map import SimArea, SimMap, visibility_matrix
from mapgen.sim.regions import CHECK_SUFFIX, RegionError, _export_one, export_sources

FIXTURES = Path(__file__).parents[1] / "fixtures"
NAME = "fixture_checkpoint"


def _floor(
    z: float, x0: float = 0.0, x1: float = 1000.0
) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    return [(x0, -50.0, z), (x1, -50.0, z), (x1, 50.0, z), (x0, 50.0, z)], [(0, 1, 2), (0, 2, 3)]


def _box(x0: float, x1: float, z0: float, z1: float) -> CollisionMesh:
    """A closed box over y in [-50, 50], faces wound counter-clockwise seen from outside."""
    v = [(x, y, z) for z in (z0, z1) for y in (-50.0, 50.0) for x in (x0, x1)]
    faces = [
        (0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
        (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5),
    ]  # fmt: skip
    return CollisionMesh(v, faces)


def _sim(*heights: tuple[float, float]) -> SimMap:
    """One area per (x, z), 40 units square."""
    areas = tuple(
        SimArea(i, (x, 0.0, z), 0, ((x - 20, -20, z), (x + 20, -20, z), (x + 20, 20, z), (x - 20, 20, z)), None)
        for i, (x, z) in enumerate(heights)
    )
    return SimMap("check_coop", None, areas, (), visibility_matrix([a.id for a in areas], {}), ())


def test_areas_on_the_floor_pass() -> None:
    report = check_export(_sim((100, 0), (200, 0), (300, 10)), CollisionMesh(*_floor(0.0)), {})
    assert report["schema"] == "sim_export_check"
    assert report["version"] == 4
    assert report["areas"] == 3
    assert {name: c["count"] for name, c in report["checks"].items()} == dict.fromkeys(export_check.CHECKS, 0)
    assert failures(report) == []


def test_an_area_with_no_floor_within_a_hull_height_is_counted_and_fails() -> None:
    # The floor is 72 units under the third area (just within a hull), 73 under the fourth.
    sim = _sim((100, 0), (200, 0), (300, 72), (400, 73))
    report = check_export(sim, CollisionMesh(*_floor(0.0)), {})
    assert report["checks"]["no_floor"]["count"] == 1
    assert report["checks"]["off_by_reach"]["count"] == 2
    assert report["checks"]["off_by_step"]["count"] == 2
    reasons = failures(report)
    assert any("no_floor in 1 of 4 nav areas" in r for r in reasons)


def test_an_area_whose_crouching_hull_is_inside_geometry_is_counted() -> None:
    # A box from z -10 to 17 holds no crouch middle (18 above the area); one to 19 does.
    low = check_export(_sim((100, 0)), _box(0, 200, -10, 17), {})
    high = check_export(_sim((100, 0)), _box(0, 200, -10, 19), {})
    assert low["checks"]["in_solid"]["count"] == 0
    assert high["checks"]["in_solid"]["count"] == 1


def test_the_in_solid_count_is_split_by_the_source_of_the_face_that_holds_the_point() -> None:
    # Two boxes with 12 faces each; the first is a world brush, the second a func_brush entity.
    v1 = _box(0, 100, -10, 30)
    v2 = _box(200, 300, -10, 30)
    vertices = [*v1.vertices.tolist(), *v2.vertices.tolist()]
    faces = [*v1.faces.tolist(), *(v2.faces + len(v1.vertices)).tolist()]
    mesh = CollisionMesh(vertices, faces)
    mesh.face_sources = np.array(["world"] * 12 + ["func_brush"] * 12)
    report = check_export(_sim((50, 0), (250, 0), (270, 0), (500, 0)), mesh, {})
    assert report["checks"]["in_solid"]["count"] == 3
    assert report["in_solid_sources"] == {"func_brush": 2, "world": 1}
    assert sum(report["in_solid_sources"].values()) == report["checks"]["in_solid"]["count"]


def _sheet(z: float, up: bool) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    """A square displacement-like sheet at height z; `up` says which way its winding faces."""
    v = [(-500.0, -500.0, z), (500.0, -500.0, z), (500.0, 500.0, z), (-500.0, 500.0, z)]
    return v, [(0, 1, 2), (0, 2, 3)] if up else [(0, 2, 1), (0, 3, 2)]


def test_open_displacement_sheets_wound_the_wrong_way_do_not_make_an_area_solid() -> None:
    # A floor sheet that faces down and a ceiling sheet that faces up, as a displacement's winding can be.
    (fv, ff), (cv, cf) = _sheet(0.0, up=False), _sheet(100.0, up=True)
    faces = [*ff, *(tuple(i + 4 for i in f) for f in cf)]
    flags = [True] * len(faces)
    open_mesh = CollisionMesh([*fv, *cv], faces, sheet_faces=flags)
    assert not open_mesh.inside_solid([(0, 0, 18)])[0]
    # The same faces as a closed brush's would count the point as inside.
    assert CollisionMesh([*fv, *cv], faces).inside_solid([(0, 0, 18)])[0]
    report = check_export(_sim((0, 0)), open_mesh, {})
    assert report["checks"]["in_solid"]["count"] == 0


def test_an_area_under_a_lone_displacement_sheet_is_caught_by_the_floor_checks_not_in_solid() -> None:
    vertices, faces = _sheet(100.0, up=True)
    mesh = CollisionMesh(vertices, faces, sheet_faces=[True] * len(faces))
    report = check_export(_sim((0, 0)), mesh, {})
    assert report["checks"]["no_floor"]["count"] == 1
    assert report["checks"]["off_by_reach"]["count"] == 0
    assert report["checks"]["in_solid"]["count"] == 0


def test_a_mesh_without_source_names_counts_every_point_as_unattributed() -> None:
    report = check_export(_sim((100, 0)), _box(0, 200, -10, 30), {})
    assert report["checks"]["in_solid"]["count"] == 1
    assert report["in_solid_sources"] == {"unattributed": 1}
    assert sum(report["in_solid_sources"].values()) == report["checks"]["in_solid"]["count"]


def test_the_in_solid_failure_line_names_the_sources_largest_first() -> None:
    report = {
        "map": "m",
        "areas": 10,
        "checks": {
            "in_solid": {"count": 5, "share": 0.5},
            "no_floor": {"count": 0, "share": 0.0},
            "off_by_reach": {"count": 0, "share": 0.0},
        },
        "in_solid_sources": {"world": 1, "func_brush": 4},
        "unknown_classes": {},
    }
    assert failures(report) == [
        "m: in_solid in 5 of 10 nav areas (50.00%), more than the limit of 18% (by source: func_brush 4, world 1)"
    ]


def test_the_exporter_names_the_source_of_every_face_it_loads() -> None:
    mesh = load_collision_mesh(FIXTURES / NAME / f"{NAME}.bsp")
    assert mesh.face_sources is not None
    assert len(mesh.face_sources) == len(mesh.faces)
    assert "world" in set(mesh.face_sources.tolist())


def test_a_share_at_the_limit_passes_and_past_it_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(export_check.LIMITS, "no_floor", 0.25)
    mesh = CollisionMesh(*_floor(0.0, 0.0, 350.0))
    at_limit = check_export(_sim((100, 0), (200, 0), (300, 0), (400, 0)), mesh, {})
    past = check_export(_sim((100, 0), (200, 0), (400, 0), (500, 0)), mesh, {})
    assert at_limit["checks"]["no_floor"]["share"] == 0.25
    assert failures(at_limit) == []
    assert failures(past) != []


def test_an_unknown_solid_class_fails_whatever_its_count() -> None:
    report = check_export(_sim((100, 0)), CollisionMesh(*_floor(0.0)), {"func_mystery_wall": 1})
    assert report["unknown_classes"] == {"func_mystery_wall": 1}
    assert failures(report) == [
        "check_coop: 1 brush entities of class 'func_mystery_wall', which the exporter does not know: add it to the "
        "solid or the left-out classes in mapgen.geometry.collision"
    ]


def test_a_prop_without_a_model_fails_unless_the_export_allows_it() -> None:
    props = {"missing": {"models/props/boat.mdl": 3}}
    report = check_export(_sim((100, 0)), CollisionMesh(*_floor(0.0)), {}, props)
    assert [line.split(",")[0] for line in failures(report)] == [
        "check_coop: no model 'models/props/boat.mdl' for 3 solid props"
    ]
    assert failures(report, missing_models=True) == []


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MAPGEN_SIM_CACHE", str(tmp_path / "cache"))
    folder = tmp_path / "corpus"
    shutil.copytree(FIXTURES / NAME, folder / NAME)
    return folder


def test_every_export_writes_the_check_report(tmp_path: Path, corpus: Path) -> None:
    written = export_sources(corpus, tmp_path / "out", [NAME])
    path = tmp_path / "out" / f"{NAME}{CHECK_SUFFIX}"
    assert path in written
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["map"] == NAME
    assert report["areas"] > 0
    assert report["built_on"] == processor_name() != ""
    assert failures(report) == []


def _lacks_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    missing = {"static": {}, "entity": {}, "missing": {"models/props/boat.mdl": 3}}
    monkeypatch.setattr("mapgen.geometry.collision.prop_shapes", lambda *_: missing)


def test_an_export_whose_corpus_lacks_a_model_stops_before_it_builds_a_map(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _lacks_a_model(monkeypatch)
    monkeypatch.setattr("mapgen.sim.regions.build_sim_map", lambda *_, **__: pytest.fail("a map was built"))
    out = tmp_path / "out"
    assert main(["sim", "export-regions", "--corpus", str(corpus), "--out", str(out), "--maps", NAME]) == 1
    error = capsys.readouterr().err
    assert f"{NAME}: models/props/boat.mdl (3 solid props)" in error
    assert str(corpus) in error
    assert not out.exists()


def test_the_export_of_one_map_refuses_a_missing_model_by_itself(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _lacks_a_model(monkeypatch)
    out = tmp_path / "out"
    bsp = corpus / NAME / f"{NAME}.bsp"
    with pytest.raises(RegionError, match=r"boat\.mdl"):
        _export_one(corpus, out, NAME, bsp, is_outside=False, hull_links=False, game_dir=None)
    assert not out.exists()


def test_an_export_that_allows_missing_models_writes_the_map_and_names_them(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _lacks_a_model(monkeypatch)
    export_sources(corpus, tmp_path / "out", [NAME], hull_links=False, missing_models=True)
    report = json.loads((tmp_path / "out" / f"{NAME}{CHECK_SUFFIX}").read_text(encoding="utf-8"))
    assert report["props"]["missing"] == {"models/props/boat.mdl": 3}


def test_a_failing_export_exits_non_zero_and_says_why(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(export_check.LIMITS, "off_by_step", -1.0)
    out = tmp_path / "out"
    assert main(["sim", "export-regions", "--corpus", str(corpus), "--out", str(out), "--maps", NAME]) == 1
    error = capsys.readouterr().err
    assert "the export check failed" in error
    assert f"{NAME}: off_by_step in" in error
    assert (out / f"{NAME}{CHECK_SUFFIX}").is_file()
