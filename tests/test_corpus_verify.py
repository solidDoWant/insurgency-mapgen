import hashlib
import json
from pathlib import Path

import pytest

from mapgen import __version__
from mapgen.cli import main

FILES = {
    "alpha_coop": {"alpha_coop.bsp": b"VBSP not a real map", "alpha_coop.txt": b'"CheckpointCoop" {}'},
    "beta_coop": {"overview.txt": b'"beta_coop" {}'},
}


def make_corpus(root: Path) -> Path:
    """Writes a small fake corpus with a manifest that matches it."""
    manifest: dict[str, dict[str, dict[str, object]]] = {}
    for map_name, files in FILES.items():
        (root / map_name).mkdir()
        for name, content in files.items():
            (root / map_name / name).write_bytes(content)
            manifest.setdefault(map_name, {})[name] = {
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
    (root / "MANIFEST.json").write_text(json.dumps({"build": "test", "maps": manifest}), encoding="utf-8")
    return root


def test_a_corpus_that_matches_its_manifest_verifies(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["corpus", "verify", str(make_corpus(tmp_path))]) == 0
    assert "all 3 files match" in capsys.readouterr().out


def test_every_mismatch_is_listed_and_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = make_corpus(tmp_path)
    (corpus / "alpha_coop" / "alpha_coop.bsp").write_bytes(b"VBSP not a real map, longer")
    (corpus / "alpha_coop" / "alpha_coop.txt").write_bytes(b'"CheckpointCoop" {X')
    (corpus / "beta_coop" / "overview.txt").unlink()

    assert main(["corpus", "verify", str(corpus)]) == 1

    err = capsys.readouterr().err
    assert "3 of 3 files" in err
    assert "alpha_coop/alpha_coop.bsp: size 27, manifest says 19" in err
    assert "alpha_coop/alpha_coop.txt: sha256 " in err
    assert "beta_coop/overview.txt: missing" in err


def test_a_missing_manifest_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["corpus", "verify", str(tmp_path)]) == 1
    assert "no manifest" in capsys.readouterr().err


def test_the_corpus_directory_defaults_to_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MAPGEN_CORPUS", str(make_corpus(tmp_path)))
    assert main(["corpus", "verify"]) == 0
    assert str(tmp_path) in capsys.readouterr().out


def test_version_prints_the_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"mapgen {__version__}"
