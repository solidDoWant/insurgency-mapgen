"""A static prop that collides as a bounding box goes into the mesh as the box of its model's hull."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from srctools.bsp import BSP, StaticProp, StaticPropVersion
from srctools.math import Angle, Vec

from mapgen.geometry import collision, load_collision_mesh

BOX = Path(__file__).parent.parent / "fixtures" / "fixture_box" / "fixture_box.bsp"
# Source's static prop solidity values: not solid, bounding box, physics model.
NOT_SOLID, BBOX, VPHYSICS = 0, 2, 6


def _map(tmp_path: Path, solidity: int) -> Path:
    """The fixture box room (open from x, y -240 to 240, z 0 to 192) with one prop at the origin, turned 90 degrees."""
    bsp = BSP(BOX)
    bsp.props = [StaticProp("models/props/barrier.mdl", Vec(0, 0, 0), Angle(0, 90, 0), solidity=solidity)]
    bsp.static_prop_version = StaticPropVersion.V10
    path = tmp_path / "props.bsp"
    bsp.save(str(path))
    return path


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A models folder holding `barrier.mdl` (no `.phy`) whose hull runs from (-10, -50, 0) to (10, 50, 60)."""
    root = tmp_path / "game"
    (root / "models" / "props").mkdir(parents=True)
    (root / "models" / "props" / "barrier.mdl").write_bytes(b"IDST")

    def model(_system: Any, _file: Any) -> Any:
        return SimpleNamespace(hull_min=Vec(-10, -50, 0), hull_max=Vec(10, 50, 60), surfaceprop="metal")

    monkeypatch.setattr(collision, "Model", model)
    return root


def test_a_bounding_box_prop_without_a_physics_model_blocks_as_its_hull_box(tmp_path: Path, models: Path) -> None:
    mesh = load_collision_mesh(_map(tmp_path, BBOX), models)
    # Turned 90 degrees, the 100-unit side runs along x and the 20-unit side along y.
    assert not mesh.visible([-200, 0, 30], [200, 0, 30])
    assert not mesh.visible([45, -200, 30], [45, 200, 30])
    assert mesh.visible([55, -200, 30], [55, 200, 30])
    assert mesh.visible([-200, 15, 30], [200, 15, 30])
    assert mesh.visible([-200, 0, 65], [200, 0, 65])
    assert mesh.inside_solid([[0, 0, 30]]).tolist() == [True]


@pytest.mark.parametrize("solidity", [NOT_SOLID, VPHYSICS])
def test_a_prop_that_is_not_a_bounding_box_needs_a_physics_model(tmp_path: Path, models: Path, solidity: int) -> None:
    assert load_collision_mesh(_map(tmp_path, solidity), models).visible([-200, 0, 30], [200, 0, 30])


def test_bounding_box_props_read_their_model_for_the_cache_key(tmp_path: Path, models: Path) -> None:
    bsp = BSP(_map(tmp_path, BBOX))
    assert collision.static_prop_models(bsp, models) == [models / "models" / "props" / "barrier.mdl"]
