"""`mapgen corpus import` on a small fake install built in a temporary
directory: VPKs written with srctools, BSPs with static props written from a
fixture map, and made-up model files."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from srctools.bsp import BSP, StaticProp, StaticPropVersion
from srctools.math import Angle, Vec
from srctools.vpk import VPK

from mapgen.analyze import analyze, registered
from mapgen.cli import main
from mapgen.corpus.manifest import MANIFEST_NAME, read_manifest
from mapgen.hashing import file_sha256
from tests.analyze.test_prop_collision import CRATE, corpus_with_crates

BOX = Path(__file__).parents[1] / "fixtures" / "fixture_box" / "fixture_box.bsp"


def _script(body: str, navfile: str | None = None) -> bytes:
    nav = f'\t"navfile" "{navfile}"\n' if navfile else ""
    return f'"cpsetup.txt"\n{{\n{nav}{body}}}\n'.encode()


_CHECKPOINT = '\t"checkpoint"\n\t{\n\t\t"AttackingTeam" "security"\n\t\t"controlpoint" "cp1"\n\t}\n'
_PUSH_ONLY = '\t"push"\n\t{\n\t\t"AttackingTeam" "security"\n\t\t"controlpoint" "cp1"\n\t}\n'


def _write_bsp(path: Path, models: list[str], *, source: Path = BOX) -> None:
    """A copy of a fixture map with one static prop per model name."""
    bsp = BSP(source)
    bsp.props = [StaticProp(model, Vec(0, 0, 0), Angle(0, 0, 0), solidity=6) for model in models]
    bsp.static_prop_version = StaticPropVersion.V10
    bsp.save(str(path))


# Made-up model files: the crate has a physics model, the sign has none.
_MODELS = {
    "models/props/crate.mdl": b"IDST crate",
    "models/props/crate.phy": b"physics crate",
    "models/props/sign.mdl": b"IDST sign",
    "models/props/pushonly.mdl": b"IDST pushonly",
    "models/props/pushonly.phy": b"physics pushonly",
    "models/props/unused.mdl": b"IDST unused",
}


def _fake_install(root: Path) -> Path:
    """An install with two checkpoint maps (one shipping only its base map's
    nav), a push-only map, and a checkpoint script whose BSP isn't installed.
    Their props' models are in a models VPK, except the sign, which is a
    loose file."""
    content = root / "insurgency"
    maps = content / "maps"
    maps.mkdir(parents=True)
    (content / "steam.inf").write_text("ClientVersion=2424\nPatchVersion=9.8.7.6\nProductName=insurgency\n")
    _write_bsp(maps / "alpha_coop.bsp", ["models/props/crate.mdl", "models\\Props\\Sign.mdl"])
    (maps / "alpha_coop.nav").write_bytes(b"\xce\xfa\xed\xfe alpha nav")
    _write_bsp(maps / "bravo_coop.bsp", ["models/props/crate.mdl"])
    (maps / "bravo.nav").write_bytes(b"\xce\xfa\xed\xfe bravo base nav")
    _write_bsp(maps / "pushonly.bsp", ["models/props/pushonly.mdl"])
    (maps / "pushonly.nav").write_bytes(b"\xce\xfa\xed\xfe push nav")
    (content / "models" / "props").mkdir(parents=True)
    (content / "models" / "props" / "sign.mdl").write_bytes(_MODELS["models/props/sign.mdl"])
    models = VPK(content / "insurgency_models_dir.vpk", mode="w")
    for name, data in _MODELS.items():
        if name != "models/props/sign.mdl":
            models.add_file(name, data)
    models.write_dirfile()

    vpk = VPK(content / "insurgency_misc_dir.vpk", mode="w")
    vpk.add_file("maps/alpha_coop.txt", _script(_CHECKPOINT))
    vpk.add_file("maps/bravo_coop.txt", _script(_CHECKPOINT, navfile="bravo"))
    vpk.add_file("maps/pushonly.txt", _script(_PUSH_ONLY))
    vpk.add_file("maps/nobsp_coop.txt", _script(_CHECKPOINT))
    vpk.add_file("resource/overviews/alpha_coop.txt", b'"alpha_coop"\n{\n\tscale 4.0\n}\n')
    vpk.write_dirfile()
    return root


def _tree(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()
    }


def test_import_writes_each_checkpoint_maps_files_and_a_manifest(tmp_path: Path) -> None:
    game = _fake_install(tmp_path / "game")
    out = tmp_path / "corpus"
    assert main(["corpus", "import", str(game), str(out)]) == 0

    assert sorted(_tree(out)) == [
        "MANIFEST.json",
        "alpha_coop/alpha_coop.bsp",
        "alpha_coop/alpha_coop.nav",
        "alpha_coop/alpha_coop.txt",
        "alpha_coop/overview.txt",
        "bravo_coop/bravo_coop.bsp",
        "bravo_coop/bravo_coop.nav",
        "bravo_coop/bravo_coop.txt",
        "models/props/crate.mdl",
        "models/props/crate.phy",
        "models/props/sign.mdl",
    ]
    source = game / "insurgency" / "maps" / "alpha_coop.bsp"
    assert (out / "alpha_coop" / "alpha_coop.bsp").read_bytes() == source.read_bytes()
    assert (out / "alpha_coop" / "alpha_coop.txt").read_bytes() == _script(_CHECKPOINT)
    assert (out / "alpha_coop" / "overview.txt").read_bytes() == b'"alpha_coop"\n{\n\tscale 4.0\n}\n'
    assert main(["corpus", "verify", str(out)]) == 0

    manifest = json.loads((out / MANIFEST_NAME).read_text())
    assert manifest["build"] == "PatchVersion 9.8.7.6"
    bsp = manifest["maps"]["alpha_coop"]["alpha_coop.bsp"]
    assert bsp == {"size": source.stat().st_size, "sha256": file_sha256(source)}
    assert {item.map_name for item in read_manifest(out)} == {"alpha_coop", "bravo_coop"}


def test_import_copies_the_static_prop_models_and_lists_them_in_the_manifest(tmp_path: Path) -> None:
    game = _fake_install(tmp_path / "game")
    out = tmp_path / "corpus"
    assert main(["corpus", "import", str(game), str(out)]) == 0

    copied = {name: data for name, data in _tree(out).items() if name.startswith("models/")}
    expected = ("models/props/crate.mdl", "models/props/crate.phy", "models/props/sign.mdl")
    assert copied == {name: _MODELS[name] for name in expected}
    manifest = json.loads((out / MANIFEST_NAME).read_text())
    assert manifest["models"] == {
        name: {"sha256": hashlib.sha256(_MODELS[name]).hexdigest(), "size": len(_MODELS[name])} for name in expected
    }
    assert "(1 of 2;" in manifest["models_note"]


@pytest.mark.parametrize("model", ["models/../../escape.mdl", "/etc/escape.mdl", "materials/props/crate.mdl"])
def test_import_refuses_a_prop_model_name_outside_the_models_tree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], model: str
) -> None:
    game = _fake_install(tmp_path / "game")
    _write_bsp(game / "insurgency" / "maps" / "bravo_coop.bsp", [model])
    # The install's archive has a file of that name too, so only the name check stops it.
    hostile = VPK(game / "insurgency" / "pak_dir.vpk", mode="w")
    hostile.add_file(model, b"IDST escape")
    hostile.write_dirfile()
    out = tmp_path / "out" / "corpus"
    assert main(["corpus", "import", str(game), str(out)]) == 1
    assert f"{model!r} is not a path under models/" in capsys.readouterr().err
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").rglob("*.mdl"))


def test_import_fails_when_a_prop_model_is_not_installed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    game = _fake_install(tmp_path / "game")
    (game / "insurgency" / "models" / "props" / "sign.mdl").unlink()
    out = tmp_path / "corpus"
    assert main(["corpus", "import", str(game), str(out)]) == 1
    assert "models/props/sign.mdl" in capsys.readouterr().err
    assert not out.exists()


def test_import_takes_the_models_of_solid_prop_entities(tmp_path: Path) -> None:
    game = _fake_install(tmp_path / "game")
    path = game / "insurgency" / "maps" / "bravo_coop.bsp"
    bsp = BSP(path)
    bsp.ents.create_ent("prop_dynamic", model="models/props/pushonly.mdl", origin="0 0 0", angles="0 0 0", solid="6")
    bsp.ents.create_ent("prop_dynamic", model="models/props/unused.mdl", origin="0 0 0", angles="0 0 0", solid="0")
    # A model that the install does not have can be packed in the map.
    bsp.ents.create_ent("prop_dynamic", model="models/props/packed.mdl", origin="0 0 0", angles="0 0 0", solid="6")
    bsp.save(str(path))
    out = tmp_path / "corpus"
    assert main(["corpus", "import", str(game), str(out)]) == 0
    names = {Path(name).name for name in _tree(out) if name.startswith("models/")}
    assert names == {"crate.mdl", "crate.phy", "sign.mdl", "pushonly.mdl", "pushonly.phy"}


def test_sightlines_on_an_imported_corpus_see_the_props_physics_models(tmp_path: Path) -> None:
    name = "fixture_checkpoint"
    reference = corpus_with_crates(tmp_path / "reference", models=True)
    content = tmp_path / "game" / "insurgency"
    (content / "maps").mkdir(parents=True)
    (content / "steam.inf").write_text("PatchVersion=1.0\n")
    shutil.copy(reference / name / f"{name}.bsp", content / "maps" / f"{name}.bsp")
    shutil.copy(reference / name / f"{name}.nav", content / "maps" / f"{name}.nav")
    misc = VPK(content / "insurgency_misc_dir.vpk", mode="w")
    misc.add_file(f"maps/{name}.txt", (reference / name / f"{name}.txt").read_bytes())
    misc.write_dirfile()
    models = VPK(content / "insurgency_models_dir.vpk", mode="w")
    models.add_file("models/props/crate.mdl", b"IDST crate")
    models.add_file("models/props/crate.phy", CRATE)
    models.write_dirfile()
    out = tmp_path / "corpus"
    assert main(["corpus", "import", str(tmp_path / "game"), str(out)]) == 0

    sightlines = registered()["sightlines"]
    imported = analyze(sightlines, out, name)
    without = analyze(sightlines, corpus_with_crates(tmp_path / "without", models=False), name)
    assert imported["results"] == analyze(sightlines, reference, name)["results"]
    assert imported["results"] != without["results"]


def test_a_map_without_its_own_nav_gets_the_base_maps_nav_and_the_manifest_says_so(tmp_path: Path) -> None:
    game = _fake_install(tmp_path / "game")
    out = tmp_path / "corpus"
    assert main(["corpus", "import", str(game), str(out)]) == 0

    assert (out / "bravo_coop" / "bravo_coop.nav").read_bytes() == b"\xce\xfa\xed\xfe bravo base nav"
    navs = json.loads((out / MANIFEST_NAME).read_text())["navs"]
    assert navs["alpha_coop"] == "shipped"
    assert "bravo.nav" in navs["bravo_coop"]


def test_a_second_import_of_the_same_install_is_byte_identical(tmp_path: Path) -> None:
    game = _fake_install(tmp_path / "game")
    assert main(["corpus", "import", str(game), str(tmp_path / "first")]) == 0
    assert main(["corpus", "import", str(game), str(tmp_path / "second")]) == 0
    assert main(["corpus", "import", str(game), str(tmp_path / "first")]) == 0
    assert _tree(tmp_path / "first") == _tree(tmp_path / "second")


def test_import_refuses_to_write_into_a_git_work_tree(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    game = _fake_install(tmp_path / "game")
    repository = tmp_path / "repository"
    (repository / ".git").mkdir(parents=True)
    assert main(["corpus", "import", str(game), str(repository / "corpus")]) == 1
    assert "git work tree" in capsys.readouterr().err
    assert not (repository / "corpus").exists()


def test_import_fails_when_a_checkpoint_map_has_no_nav(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    game = _fake_install(tmp_path / "game")
    (game / "insurgency" / "maps" / "bravo.nav").unlink()
    assert main(["corpus", "import", str(game), str(tmp_path / "corpus")]) == 1
    assert "bravo_coop" in capsys.readouterr().err
