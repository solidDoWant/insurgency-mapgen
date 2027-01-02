"""Each triangle of the collision mesh holds the game material of what it was made from."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from srctools.bsp import BSP, BSP_LUMPS, StaticProp, StaticPropVersion
from srctools.math import Angle, Vec
from srctools.vpk import VPK

from mapgen.geometry import collision, load_collision_mesh, materials
from mapgen.geometry.collision import CollisionMesh
from mapgen.geometry.materials import MaterialError, material_name
from mapgen.model.bsp_file import open_bsp
from mapgen.sim.lowcover import mesh_with_cover

FIXTURES = Path(__file__).parents[1] / "fixtures"
BOX = FIXTURES / "fixture_box" / "fixture_box.bsp"
SLOPE = FIXTURES / "fixture_slope" / "fixture_slope.bsp"

# One key on a line, as in the game's files.
SURFACES = "".join(
    f'"{name}"\n{{\n' + "".join(f'"{key}" "{value}"\n' for key, value in keys.items()) + "}\n"
    for name, keys in {
        "default": {"gamematerial": "C"},
        "wood": {"gamematerial": "w"},
        "crate": {"base": "wood", "density": "1"},
        "plaster": {"gamematerial": "2"},
        "sand": {"gamematerial": "N"},
        "metal": {"gamematerial": "M"},
        "oddity": {"gamematerial": "99"},
    }.items()
)


def _vmt(surface: str) -> str:
    return f'"LightmappedGeneric" {{ "$basetexture" "test/x" "$surfaceprop" "{surface}" }}'


@pytest.fixture
def game(tmp_path: Path) -> Path:
    """A game install: the surface properties, and a material file that names one that is not the default."""
    content = tmp_path / "install" / "insurgency"
    (content / "scripts").mkdir(parents=True)
    (content / "materials" / "test").mkdir(parents=True)
    (content / "scripts" / "surfaceproperties_manifest.txt").write_text(
        '"surfaceproperties_manifest" { "file" "scripts/surfaceproperties.txt" }'
    )
    (content / "scripts" / "surfaceproperties.txt").write_text(SURFACES)
    (content / "materials" / "test" / "crate.vmt").write_text(_vmt("crate"))
    return tmp_path / "install"


def _wood_box(tmp_path: Path) -> Path:
    """The fixture box room with a texture whose material file says wood on every brush side."""
    bsp = BSP(BOX)
    for side in (side for brush in bsp.brushes for side in brush.sides):
        side.texinfo = bsp.create_texinfo(
            "test/crate", copy_from=side.texinfo, reflectivity=(0, 0, 0), width=64, height=64
        )
    bsp.save(str(tmp_path / "wood.bsp"))
    return tmp_path / "wood.bsp"


def _names(mesh: CollisionMesh) -> list[str]:
    return [material_name(int(code)) for code in mesh.face_materials]


def test_a_brush_face_has_the_default_material_whatever_its_material_file_says(tmp_path: Path, game: Path) -> None:
    mesh = load_collision_mesh(_wood_box(tmp_path), game_dir=game)
    assert len(mesh.faces) > 0
    assert set(_names(mesh)) == {"char_tex_concrete"}


def test_loose_game_files_are_found_whatever_the_case_of_their_names(tmp_path: Path, game: Path) -> None:
    content = game / "insurgency"
    scripts = content / "scripts"
    (scripts / "surfaceproperties.txt").rename(scripts / "SurfaceProperties.txt")
    (scripts / "surfaceproperties_manifest.txt").rename(scripts / "SurfaceProperties_Manifest.txt")
    scripts.rename(content / "Scripts")
    assert set(_names(load_collision_mesh(_wood_box(tmp_path), game_dir=game))) == {"char_tex_concrete"}


def test_materials_do_not_rebuild_the_brush_polygons(
    tmp_path: Path, game: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _wood_box(tmp_path)
    built = collision._brush_polygons
    calls: list[int] = []

    def counted(brush: collision.BrushPlanes) -> list[tuple[int, Any]]:
        calls.append(1)
        return built(brush)

    monkeypatch.setattr(collision, "_brush_polygons", counted)
    collision._COLLISION_MESH_CACHE.clear()
    load_collision_mesh(path)
    without = len(calls)
    expected = len(list(collision.labelled_collision_brushes(open_bsp(path))))
    assert without == expected

    # Warm geometry cache: attaching materials reuses the cached geometry with 0 brush rebuilds.
    calls.clear()
    load_collision_mesh(path, game_dir=game)
    assert len(calls) == 0

    # Cold cache with game_dir: builds each brush polygon only once.
    collision._COLLISION_MESH_CACHE.clear()
    calls.clear()
    load_collision_mesh(path, game_dir=game)
    assert len(calls) == expected


def test_without_the_game_files_every_face_is_unknown(tmp_path: Path) -> None:
    mesh = load_collision_mesh(_wood_box(tmp_path))
    assert len(mesh.faces) > 0
    assert set(_names(mesh)) == {"unknown"}


@pytest.mark.parametrize("folder", ["nowhere", "empty"])
def test_a_folder_without_surface_properties_is_refused(tmp_path: Path, folder: str) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(MaterialError):
        load_collision_mesh(BOX, game_dir=tmp_path / folder)


def test_surface_properties_in_a_vpk_are_read(tmp_path: Path, game: Path) -> None:
    scripts = game / "insurgency" / "scripts"
    archive = VPK(game / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    for file in sorted(scripts.iterdir()):
        archive.add_file(f"scripts/{file.name}", file.read_bytes())
        file.unlink()
    archive.write_dirfile()
    assert set(_names(load_collision_mesh(_wood_box(tmp_path), game_dir=game))) == {"char_tex_concrete"}


def test_a_displacement_has_the_default_material_whatever_its_material_file_says(tmp_path: Path, game: Path) -> None:
    bsp = BSP(SLOPE)
    info = bsp.lumps[BSP_LUMPS.DISPINFO].data
    face = bsp.faces[int.from_bytes(info[36:38], "little")]
    assert face.texinfo is not None
    face.texinfo = bsp.create_texinfo("test/crate", copy_from=face.texinfo, reflectivity=(0, 0, 0), width=64, height=64)
    bsp.save(str(tmp_path / "slope.bsp"))
    mesh = load_collision_mesh(tmp_path / "slope.bsp", game_dir=game)
    assert mesh.face_sources is not None
    ground = mesh.face_sources == "displacement"
    assert ground.any()
    assert {name for name, is_ground in zip(_names(mesh), ground, strict=True) if is_ground} == {"char_tex_concrete"}


@pytest.mark.parametrize(
    ("surface", "expected"),
    [
        ("wood", "char_tex_wood"),
        ("CRATE", "char_tex_wood"),  # from its base
        ("plaster", "char_tex_plaster"),  # a number, not a letter
        ("oddity", "unknown"),
        ("no_such_surface", "unknown"),
    ],
)
def test_prop_triangles_hold_the_material_of_their_model(
    tmp_path: Path, game: Path, monkeypatch: pytest.MonkeyPatch, surface: str, expected: str
) -> None:
    models = tmp_path / "corpus"
    (models / "models" / "props").mkdir(parents=True)
    (models / "models" / "props" / "barrier.mdl").write_bytes(b"IDST")
    model = SimpleNamespace(hull_min=Vec(-10, -50, 0), hull_max=Vec(10, 50, 60), surfaceprop=surface)
    monkeypatch.setattr(collision, "Model", lambda _system, _file: model)
    monkeypatch.setattr(materials, "Model", lambda _system, _file: model)
    bsp = BSP(BOX)
    bsp.props = [StaticProp("models/props/barrier.mdl", Vec(0, 0, 0), Angle(0, 0, 0), solidity=2)]
    bsp.static_prop_version = StaticPropVersion.V10
    bsp.save(str(tmp_path / "prop.bsp"))
    mesh = load_collision_mesh(tmp_path / "prop.bsp", models, game_dir=game)
    assert mesh.prop_faces.sum() == 12
    assert {name for name, prop in zip(_names(mesh), mesh.prop_faces, strict=True) if prop} == {expected}


def test_added_cover_walls_are_unknown_and_the_rest_keep_their_material() -> None:
    wood = ord("W")
    mesh = CollisionMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], face_materials=[wood])
    covered = mesh_with_cover(mesh, np.array([[0.0, 0.0, 0.0, 8.0, 8.0, 8.0]]))
    assert covered.face_materials[0] == wood
    assert not covered.face_materials[1:].any()
    assert len(covered.face_materials) == len(covered.faces) > 1


@pytest.mark.parametrize("codes", [[ord("W"), ord("W")], [200]])
def test_a_mesh_refuses_codes_that_do_not_fit_it(codes: list[int]) -> None:
    with pytest.raises(ValueError, match="face_materials"):
        CollisionMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], face_materials=codes)
