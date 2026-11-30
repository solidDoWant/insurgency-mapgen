import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from mapgen.analyze import AnalyzeError, MapFiles, Registry, analyze, write
from mapgen.analyze.reference import render
from mapgen.cli import main

SCRIPT = b'"CheckpointCoop"\n{\n  "a" "1"\n  "b" "2"\n}\n'
MAPS = {
    "alpha_coop": {"alpha_coop.txt": SCRIPT, "overview.txt": b'"alpha_coop" {}'},
    "beta_coop": {"beta_coop.txt": b'"CheckpointCoop" {}'},
}


def make_corpus(root: Path) -> Path:
    manifest: dict[str, dict[str, dict[str, object]]] = {}
    for map_name, files in MAPS.items():
        (root / map_name).mkdir(parents=True)
        for name, content in files.items():
            (root / map_name / name).write_bytes(content)
            manifest.setdefault(map_name, {})[name] = {
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
    (root / "MANIFEST.json").write_text(json.dumps({"maps": manifest}), encoding="utf-8")
    return root


def sample_registry() -> Registry:
    """Two analyzers over the map script, with floats and unordered input to normalize."""
    registry = Registry()

    @registry.register("script-lines", version=3, description="Lines in the map script.", inputs=["script"])
    def script_lines(files: MapFiles) -> Mapping[str, object]:
        lines = files.path("script").read_text(encoding="utf-8").splitlines()
        words = {line.strip() for line in lines if line.strip()}
        return {"lines": len(lines), "mean_length": sum(map(len, lines)) / 3, "words": sorted(words)}

    @registry.register("script-size", version=1, description="Bytes in the map script.", inputs=["script"])
    def script_size(files: MapFiles) -> Mapping[str, object]:
        return {"bytes": files.path("script").stat().st_size}

    return registry


def test_document_has_schema_map_inputs_and_results_only(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "corpus")
    registry = sample_registry()

    document = analyze(registry["script-lines"], corpus, "alpha_coop")

    assert sorted(document) == ["inputs", "map", "results", "schema"]
    assert document["schema"] == {"name": "script-lines", "version": 3}
    assert document["map"] == "alpha_coop"
    assert document["inputs"] == [{"file": "alpha_coop/alpha_coop.txt", "sha256": hashlib.sha256(SCRIPT).hexdigest()}]
    assert document["results"] == {
        "lines": 5,
        "mean_length": pytest.approx(sum(map(len, SCRIPT.splitlines())) / 3, abs=1e-6),
        "words": ['"CheckpointCoop"', '"a" "1"', '"b" "2"', "{", "}"],
    }


def test_analyzer_output_is_byte_identical_across_runs(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "corpus")
    registry = sample_registry()

    first = write(registry["script-lines"], corpus, "alpha_coop", tmp_path / "one").read_bytes()
    second = write(registry["script-lines"], corpus, "alpha_coop", tmp_path / "two").read_bytes()

    assert first == second
    assert str(tmp_path).encode() not in first
    assert json.loads(first)["map"] == "alpha_coop"


def test_missing_input_file_is_an_error(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "corpus")
    (corpus / "beta_coop" / "beta_coop.txt").unlink()

    with pytest.raises(AnalyzeError, match=r"beta_coop\.txt"):
        analyze(sample_registry()["script-size"], corpus, "beta_coop")


@pytest.mark.parametrize("map_name", ["..", "../alpha_coop", "a/b", ""])
def test_map_names_that_leave_the_output_directory_are_refused(tmp_path: Path, map_name: str) -> None:
    corpus = make_corpus(tmp_path / "corpus")

    with pytest.raises(AnalyzeError):
        analyze(sample_registry()["script-size"], corpus, map_name)


def test_registry_lists_name_version_and_description() -> None:
    registry = sample_registry()

    assert [(a.name, a.version, a.description) for a in registry] == [
        ("script-lines", 3, "Lines in the map script."),
        ("script-size", 1, "Bytes in the map script."),
    ]


@pytest.mark.parametrize(
    ("name", "version", "description", "inputs"),
    [
        ("all", 1, "x", ["bsp"]),
        ("Bad Name", 1, "x", ["bsp"]),
        ("ok", 0, "x", ["bsp"]),
        ("ok", True, "x", ["bsp"]),
        ("ok", 1, "two\nlines", ["bsp"]),
        ("ok", 1, "x", ["model"]),
        ("ok", 1, "x", []),
    ],
)
def test_registry_refuses_bad_registrations(name: str, version: int, description: str, inputs: list[str]) -> None:
    with pytest.raises(ValueError, match=r"analyzer"):
        Registry().register(name, version=version, description=description, inputs=inputs)


def test_registry_refuses_a_second_analyzer_with_the_same_name() -> None:
    registry = sample_registry()

    with pytest.raises(ValueError, match="already registered"):
        registry.register("script-size", version=1, description="Again.", inputs=["script"])


def test_cli_runs_one_analyzer_on_one_map(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = make_corpus(tmp_path / "corpus")
    out = tmp_path / "out"

    status = main(
        ["analyze", "script-size", "beta_coop", "--out", str(out), "--corpus", str(corpus)], sample_registry()
    )

    assert status == 0
    assert sorted(path.relative_to(out).as_posix() for path in out.rglob("*.json")) == ["beta_coop/script-size.json"]
    document = json.loads((out / "beta_coop" / "script-size.json").read_bytes())
    assert document["results"] == {"bytes": len(MAPS["beta_coop"]["beta_coop.txt"])}
    assert str(out / "beta_coop" / "script-size.json") in capsys.readouterr().out


def test_cli_all_runs_every_registered_analyzer(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "corpus")
    out = tmp_path / "out"

    status = main(["analyze", "all", "alpha_coop", "--out", str(out), "--corpus", str(corpus)], sample_registry())

    assert status == 0
    assert sorted(path.relative_to(out).as_posix() for path in out.rglob("*.json")) == [
        "alpha_coop/script-lines.json",
        "alpha_coop/script-size.json",
    ]


def test_cli_uses_the_corpus_environment_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = make_corpus(tmp_path / "corpus")
    monkeypatch.setenv("MAPGEN_CORPUS", str(corpus))
    out = tmp_path / "out"

    assert main(["analyze", "script-size", "alpha_coop", "--out", str(out)], sample_registry()) == 0
    assert (out / "alpha_coop" / "script-size.json").is_file()


def test_cli_unknown_map_exits_2_and_lists_known_maps(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = make_corpus(tmp_path / "corpus")
    out = tmp_path / "out"

    status = main(["analyze", "all", "gamma_coop", "--out", str(out), "--corpus", str(corpus)], sample_registry())

    assert status == 2
    error = capsys.readouterr().err
    assert "gamma_coop" in error
    assert "alpha_coop" in error
    assert "beta_coop" in error
    assert not out.exists()


def test_cli_unknown_analyzer_exits_2(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "corpus")

    with pytest.raises(SystemExit) as raised:
        main(["analyze", "nope", "alpha_coop", "--corpus", str(corpus)], sample_registry())
    assert raised.value.code == 2


def test_metrics_page_lists_every_registered_analyzer() -> None:
    page = render(sample_registry())

    assert "| `script-lines` | 3 | `<map>.txt` | Lines in the map script. |" in page
    assert "| `script-size` | 1 | `<map>.txt` | Bytes in the map script. |" in page
