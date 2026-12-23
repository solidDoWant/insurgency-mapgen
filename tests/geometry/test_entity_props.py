"""Props that are entities: their shape, the ones that start without collision, and the windows of vehicles."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from srctools.bsp import BSP
from srctools.math import Vec

from mapgen.geometry import collision, load_collision_mesh
from tests.analyze.test_prop_collision import CRATE

BOX = Path(__file__).parent.parent / "fixtures" / "fixture_box" / "fixture_box.bsp"
MODEL = "models/props/crate.mdl"


def _map(tmp_path: Path, **keys: str) -> Path:
    """The fixture box room with one solid `prop_dynamic` at the origin."""
    bsp = BSP(BOX)
    bsp.ents.create_ent("prop_dynamic", model=MODEL, origin="0 0 40", angles="0 0 0", **{"solid": "6", **keys})
    path = tmp_path / "entity.bsp"
    bsp.save(str(path))
    return path


def _models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, surface: str = "metal") -> Path:
    root = tmp_path / "game"
    (root / "models" / "props").mkdir(parents=True)
    (root / "models" / "props" / "crate.mdl").write_bytes(b"IDST")
    (root / "models" / "props" / "crate.phy").write_bytes(CRATE)

    def model(_system: Any, _file: Any) -> Any:
        return SimpleNamespace(hull_min=Vec(-1, -1, -1), hull_max=Vec(1, 1, 1), surfaceprop=surface)

    monkeypatch.setattr(collision, "Model", model)
    return root


LINE = ([-200.0, 0.0, 41.0], [200.0, 0.0, 41.0])


def _open(mesh: collision.CollisionMesh) -> list[bool]:
    lines: list[collision.Stops] = ["view", "blast", "grenade"]
    return [bool(mesh.open_many([LINE], what)[0]) for what in lines]


def test_a_solid_entity_prop_stops_every_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = load_collision_mesh(_map(tmp_path), _models(tmp_path, monkeypatch))
    assert mesh.prop_faces.any()
    assert _open(mesh) == [False, False, False]


def test_the_windows_of_a_vehicle_stop_all_but_a_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = load_collision_mesh(_map(tmp_path), _models(tmp_path, monkeypatch, "VehicleGlass"))
    assert _open(mesh) == [True, False, False]
    assert (mesh.glass_faces == mesh.prop_faces).all()
    assert not mesh.pane_faces.any()


def test_a_prop_that_starts_with_its_collision_off_stops_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = load_collision_mesh(_map(tmp_path, spawnflags="256"), _models(tmp_path, monkeypatch))
    assert _open(mesh) == [True, True, True]


def test_the_report_names_a_solid_prop_whose_model_is_nowhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = _models(tmp_path, monkeypatch)
    bsp = BSP(_map(tmp_path))
    none = {"shape": 0, "no_shape": 0, "no_model": 0}
    assert collision.prop_shapes(bsp, models) == {"static": none, "entity": {**none, "shape": 1}, "missing": {}}
    (models / "models" / "props" / "crate.phy").unlink()
    assert collision.prop_shapes(bsp, models)["entity"] == {**none, "no_shape": 1}
    (models / "models" / "props" / "crate.mdl").unlink()
    assert collision.prop_shapes(bsp, models) == {
        "static": none,
        "entity": {**none, "no_model": 1},
        "missing": {MODEL: 1},
    }
