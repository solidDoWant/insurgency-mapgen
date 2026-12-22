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
# By the outward direction of the face: the texture put on it, and the material the game would give it.
WALLS = {
    (1, 0, 0): ("Test/Crate", "char_tex_wood"),
    (-1, 0, 0): ("test/patched", "char_tex_plaster"),
    (0, 1, 0): ("test/missing", "unknown"),
    (0, -1, 0): ("test/bare", "char_tex_concrete"),
    (0, 0, 1): ("test/packed", "char_tex_sand"),
    (0, 0, -1): ("test/oddity", "unknown"),
}


def _vmt(surface: str | None) -> str:
    line = f'"$surfaceprop" "{surface}"' if surface else ""
    return f'"LightmappedGeneric" {{ "$basetexture" "test/x" {line} }}'


@pytest.fixture
def game(tmp_path: Path) -> Path:
    """A game install: the surface properties and most materials loose, one material in a VPK."""
    content = tmp_path / "install" / "insurgency"
    (content / "scripts").mkdir(parents=True)
    (content / "materials" / "test").mkdir(parents=True)
    (content / "scripts" / "surfaceproperties_manifest.txt").write_text(
        '"surfaceproperties_manifest" { "file" "scripts/surfaceproperties.txt" }'
    )
    (content / "scripts" / "surfaceproperties.txt").write_text(SURFACES)
    for name, surface in (("crate", "CRATE"), ("bare", None), ("oddity", "oddity"), ("wall", "plaster")):
        (content / "materials" / "test" / f"{name}.vmt").write_text(_vmt(surface))
    archive = VPK(content / "insurgency_materials_dir.vpk", mode="w")
    archive.add_file("materials/test/metal.vmt", _vmt("metal").encode())
    archive.write_dirfile()
    return tmp_path / "install"


def _direction(normal: Any) -> tuple[int, int, int]:
    x, y, z = (round(float(v)) for v in normal)
    return x, y, z


def _textured_box(tmp_path: Path) -> Path:
    """The fixture box room with a different texture by the direction each brush side faces."""
    bsp = BSP(BOX)
    for brush in bsp.brushes:
        for side in brush.sides:
            direction = _direction(side.plane.normal)
            side.texinfo = bsp.create_texinfo(
                WALLS[direction][0], copy_from=side.texinfo, reflectivity=(0, 0, 0), width=64, height=64
            )
    bsp.pakfile.writestr("materials/test/packed.vmt", _vmt("sand"))
    bsp.pakfile.writestr("materials/test/patched.vmt", '"patch" { "include" "materials/test/wall.vmt" }')
    path = tmp_path / "textured.bsp"
    bsp.save(str(path))
    return path


def _names(mesh: CollisionMesh) -> list[str]:
    return [material_name(int(code)) for code in mesh.face_materials]


def test_each_brush_face_triangle_holds_the_material_of_its_side(tmp_path: Path, game: Path) -> None:
    mesh = load_collision_mesh(_textured_box(tmp_path), game_dir=game)
    triangles = mesh.vertices[mesh.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    expected = [WALLS[_direction(normal)][1] for normal in normals]
    assert set(expected) == {name for _, name in WALLS.values()}
    assert _names(mesh) == expected


def test_a_hidden_side_holds_the_material_that_covers_most_of_its_brush(tmp_path: Path, game: Path) -> None:
    (game / "insurgency" / "materials" / "tools").mkdir()
    (game / "insurgency" / "materials" / "tools" / "toolsnodraw.vmt").write_text(_vmt(None))

    def names(seen: dict[tuple[int, int, int], str]) -> set[str]:
        bsp = BSP(BOX)
        for side in (side for brush in bsp.brushes for side in brush.sides):
            side.texinfo = bsp.create_texinfo(
                seen.get(_direction(side.plane.normal), "TOOLS/TOOLSNODRAW"),
                copy_from=side.texinfo,
                reflectivity=(0, 0, 0),
                width=64,
                height=64,
            )
        bsp.save(str(tmp_path / "hidden.bsp"))
        return set(_names(load_collision_mesh(tmp_path / "hidden.bsp", game_dir=game)))

    assert names({(1, 0, 0): "test/crate"}) == {"char_tex_wood"}
    # A brush with hidden sides only has the material that the game gives a material file without a surface.
    assert names({}) == {"char_tex_concrete"}


def test_loose_game_files_are_found_whatever_the_case_of_their_names(tmp_path: Path, game: Path) -> None:
    content = game / "insurgency"
    test = content / "materials" / "test"
    (test / "crate.vmt").rename(test / "Crate.VMT")
    (test / "wall.vmt").rename(test / "WALL.vmt")
    test.rename(content / "materials" / "Test")
    (content / "materials").rename(content / "Materials")
    scripts = content / "scripts"
    (scripts / "surfaceproperties.txt").rename(scripts / "SurfaceProperties.txt")
    (scripts / "surfaceproperties_manifest.txt").rename(scripts / "SurfaceProperties_Manifest.txt")
    scripts.rename(content / "Scripts")
    names = set(_names(load_collision_mesh(_textured_box(tmp_path), game_dir=game)))
    assert {"char_tex_wood", "char_tex_plaster"} <= names


def test_materials_do_not_rebuild_the_brush_polygons(
    tmp_path: Path, game: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _textured_box(tmp_path)
    built = collision._brush_polygons
    calls: list[int] = []

    def counted(brush: collision.BrushPlanes) -> list[tuple[int, Any]]:
        calls.append(1)
        return built(brush)

    monkeypatch.setattr(collision, "_brush_polygons", counted)
    load_collision_mesh(path)
    without = len(calls)
    calls.clear()
    load_collision_mesh(path, game_dir=game)
    assert len(calls) == without == len(list(collision.labelled_collision_brushes(open_bsp(path))))


def test_without_the_game_files_every_face_is_unknown(tmp_path: Path) -> None:
    mesh = load_collision_mesh(_textured_box(tmp_path))
    assert len(mesh.faces) > 0
    assert set(_names(mesh)) == {"unknown"}


@pytest.mark.parametrize("folder", ["nowhere", "empty"])
def test_a_folder_without_surface_properties_is_refused(tmp_path: Path, folder: str) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(MaterialError):
        load_collision_mesh(BOX, game_dir=tmp_path / folder)


def test_a_material_in_a_vpk_is_read(tmp_path: Path, game: Path) -> None:
    bsp = BSP(BOX)
    for brush in bsp.brushes:
        for side in brush.sides:
            side.texinfo = bsp.create_texinfo(
                "test/metal", copy_from=side.texinfo, reflectivity=(0, 0, 0), width=64, height=64
            )
    bsp.save(str(tmp_path / "metal.bsp"))
    assert set(_names(load_collision_mesh(tmp_path / "metal.bsp", game_dir=game))) == {"char_tex_metal"}


def test_displacement_triangles_hold_the_material_of_their_face(tmp_path: Path, game: Path) -> None:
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
    assert {name for name, is_ground in zip(_names(mesh), ground, strict=True) if is_ground} == {"char_tex_wood"}
    assert "char_tex_wood" not in {name for name, is_ground in zip(_names(mesh), ground, strict=True) if not is_ground}


@pytest.mark.parametrize(("surface", "expected"), [("wood", "char_tex_wood"), ("no_such_surface", "unknown")])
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
