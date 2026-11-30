"""`mapgen corpus import` on a small fake install built in a temporary
directory: a VPK written with srctools and dummy loose files."""

import json
from pathlib import Path

import pytest
from srctools.vpk import VPK

from mapgen.cli import main
from mapgen.corpus.manifest import MANIFEST_NAME, read_manifest, sha256_file


def _script(body: str, navfile: str | None = None) -> bytes:
    nav = f'\t"navfile" "{navfile}"\n' if navfile else ""
    return f'"cpsetup.txt"\n{{\n{nav}{body}}}\n'.encode()


_CHECKPOINT = '\t"checkpoint"\n\t{\n\t\t"AttackingTeam" "security"\n\t\t"controlpoint" "cp1"\n\t}\n'
_PUSH_ONLY = '\t"push"\n\t{\n\t\t"AttackingTeam" "security"\n\t\t"controlpoint" "cp1"\n\t}\n'


def _fake_install(root: Path) -> Path:
    """An install with two checkpoint maps (one shipping only its base map's
    nav), a push-only map, and a checkpoint script whose BSP isn't installed."""
    content = root / "insurgency"
    maps = content / "maps"
    maps.mkdir(parents=True)
    (content / "steam.inf").write_text("ClientVersion=2424\nPatchVersion=9.8.7.6\nProductName=insurgency\n")
    (maps / "alpha_coop.bsp").write_bytes(b"VBSP alpha")
    (maps / "alpha_coop.nav").write_bytes(b"\xce\xfa\xed\xfe alpha nav")
    (maps / "bravo_coop.bsp").write_bytes(b"VBSP bravo")
    (maps / "bravo.nav").write_bytes(b"\xce\xfa\xed\xfe bravo base nav")
    (maps / "pushonly.bsp").write_bytes(b"VBSP push")
    (maps / "pushonly.nav").write_bytes(b"\xce\xfa\xed\xfe push nav")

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
    ]
    assert (out / "alpha_coop" / "alpha_coop.bsp").read_bytes() == b"VBSP alpha"
    assert (out / "alpha_coop" / "alpha_coop.txt").read_bytes() == _script(_CHECKPOINT)
    assert (out / "alpha_coop" / "overview.txt").read_bytes() == b'"alpha_coop"\n{\n\tscale 4.0\n}\n'
    assert main(["corpus", "verify", str(out)]) == 0

    manifest = json.loads((out / MANIFEST_NAME).read_text())
    assert manifest["build"] == "PatchVersion 9.8.7.6"
    bsp = manifest["maps"]["alpha_coop"]["alpha_coop.bsp"]
    assert bsp == {"size": len(b"VBSP alpha"), "sha256": sha256_file(game / "insurgency" / "maps" / "alpha_coop.bsp")}
    assert {item.map_name for item in read_manifest(out)} == {"alpha_coop", "bravo_coop"}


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
