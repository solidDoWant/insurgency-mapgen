import hashlib
import json
import shutil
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


NAV = b"not a real nav, only bytes to hash"
REPLACEMENT_NAV = b"a different nav"


def layered_registry(calls: list[str] | None = None) -> Registry:
    """script-size; nav-bytes over the nav; summary using both."""
    registry = sample_registry()
    seen = calls if calls is not None else []

    @registry.register("nav-bytes", version=2, description="Bytes in the nav.", inputs=["nav"])
    def nav_bytes(files: MapFiles) -> Mapping[str, object]:
        seen.append("nav-bytes")
        return {"bytes": files.path("nav").stat().st_size}

    @registry.register(
        "summary", version=4, description="Script and nav bytes.", inputs=["script"], uses=["nav-bytes", "script-size"]
    )
    def summary(files: MapFiles) -> Mapping[str, object]:
        seen.append("summary")
        nav = files.output("nav-bytes")
        script = files.output("script-size")
        return {"total": int(str(nav["bytes"])) + int(str(script["bytes"]))}

    registry.check()
    return registry


def corpus_with_nav(root: Path) -> Path:
    corpus = make_corpus(root)
    (corpus / "alpha_coop" / "alpha_coop.nav").write_bytes(NAV)
    return corpus


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_dependent_analyzer_gets_the_used_analyzers_output_and_records_it(tmp_path: Path) -> None:
    corpus = corpus_with_nav(tmp_path / "corpus")
    out = tmp_path / "out"
    registry = layered_registry()

    target = write(registry["summary"], corpus, "alpha_coop", out, registry=registry)

    document = json.loads(target.read_bytes())
    assert document["results"] == {"total": len(NAV) + len(SCRIPT)}
    nav_json = (out / "alpha_coop" / "nav-bytes.json").read_bytes()
    size_json = (out / "alpha_coop" / "script-size.json").read_bytes()
    assert json.loads(nav_json)["results"] == {"bytes": len(NAV)}
    assert document["inputs"] == [
        {"file": "alpha_coop/alpha_coop.txt", "sha256": sha(SCRIPT)},
        {"analyzer": "nav-bytes", "sha256": sha(nav_json), "version": 2},
        {"analyzer": "script-size", "sha256": sha(size_json), "version": 1},
    ]


def _edit_results(path: Path) -> None:
    document = json.loads(path.read_bytes())
    document["results"] = {"bytes": -1}
    path.write_text(json.dumps(document), encoding="utf-8")


def test_leftover_output_of_a_used_analyzer_is_never_read(tmp_path: Path) -> None:
    corpus = corpus_with_nav(tmp_path / "corpus")
    registry = layered_registry()
    clean = tmp_path / "clean"
    write(registry["summary"], corpus, "alpha_coop", clean, registry=registry)
    out = tmp_path / "out"
    shutil.copytree(clean, out)
    _edit_results(out / "alpha_coop" / "nav-bytes.json")

    write(registry["summary"], corpus, "alpha_coop", out, registry=registry)

    for name in ("nav-bytes", "script-size", "summary"):
        assert (out / "alpha_coop" / f"{name}.json").read_bytes() == (
            clean / "alpha_coop" / f"{name}.json"
        ).read_bytes()


def test_all_analyzers_in_name_order_match_a_clean_run_and_their_recorded_hashes(tmp_path: Path) -> None:
    corpus = corpus_with_nav(tmp_path / "corpus")
    calls: list[str] = []
    registry = layered_registry(calls)
    clean = tmp_path / "clean"
    documents: dict[str, bytes] = {}
    for analyzer in registry:
        write(analyzer, corpus, "alpha_coop", clean, registry=registry, documents=documents)
    assert calls.count("nav-bytes") == 1
    out = tmp_path / "out"
    shutil.copytree(clean, out)
    _edit_results(out / "alpha_coop" / "nav-bytes.json")
    documents = {}

    for analyzer in registry:
        write(analyzer, corpus, "alpha_coop", out, registry=registry, documents=documents)

    for analyzer in registry:
        name = analyzer.name
        assert (out / "alpha_coop" / f"{name}.json").read_bytes() == (
            clean / "alpha_coop" / f"{name}.json"
        ).read_bytes()
    summary = json.loads((out / "alpha_coop" / "summary.json").read_bytes())
    recorded = {entry["analyzer"]: entry["sha256"] for entry in summary["inputs"] if "analyzer" in entry}
    for used, digest in recorded.items():
        assert digest == sha((out / "alpha_coop" / f"{used}.json").read_bytes())


def test_analyzer_with_analyzer_inputs_is_byte_identical_across_runs(tmp_path: Path) -> None:
    corpus = corpus_with_nav(tmp_path / "corpus")
    registry = layered_registry()

    first = write(registry["summary"], corpus, "alpha_coop", tmp_path / "one", registry=registry).read_bytes()
    second = write(registry["summary"], corpus, "alpha_coop", tmp_path / "two", registry=registry).read_bytes()
    in_memory = analyze(registry["summary"], corpus, "alpha_coop", registry=registry)

    assert first == second
    assert json.loads(first) == in_memory


def test_dependency_cycle_fails_naming_the_cycle() -> None:
    registry = Registry()

    @registry.register("first", version=1, description="x", inputs=["bsp"], uses=["second"])
    @registry.register("second", version=1, description="x", inputs=["bsp"], uses=["third"])
    @registry.register("third", version=1, description="x", inputs=["bsp"], uses=["first"])
    def function(files: MapFiles) -> Mapping[str, object]:
        return {}

    with pytest.raises(ValueError, match=r"cycle: first -> second -> third -> first"):
        registry.check()


def test_analyzer_using_itself_is_a_cycle() -> None:
    registry = Registry()

    @registry.register("loop", version=1, description="x", inputs=["bsp"], uses=["loop"])
    def function(files: MapFiles) -> Mapping[str, object]:
        return {}

    with pytest.raises(ValueError, match=r"cycle: loop -> loop"):
        registry.check()


def test_using_an_unknown_analyzer_fails_the_check() -> None:
    registry = Registry()

    @registry.register("lonely", version=1, description="x", inputs=["bsp"], uses=["missing"])
    def function(files: MapFiles) -> Mapping[str, object]:
        return {}

    with pytest.raises(ValueError, match=r"lonely uses unknown analyzer 'missing'"):
        registry.check()


def test_packaged_registry_has_no_dependency_problems() -> None:
    from mapgen.analyze import registered  # noqa: PLC0415

    registered().check()


def test_undeclared_analyzer_output_is_an_error(tmp_path: Path) -> None:
    corpus = corpus_with_nav(tmp_path / "corpus")
    registry = sample_registry()

    @registry.register("greedy", version=1, description="x", inputs=["script"])
    def greedy(files: MapFiles) -> Mapping[str, object]:
        return dict(files.output("script-size"))

    with pytest.raises(AnalyzeError, match="script-size"):
        analyze(registry["greedy"], corpus, "alpha_coop", registry=registry)


def test_replacement_nav_is_read_and_recorded_by_name(tmp_path: Path) -> None:
    corpus = corpus_with_nav(tmp_path / "corpus")
    replacement = tmp_path / "elsewhere" / "generated.nav"
    replacement.parent.mkdir()
    replacement.write_bytes(REPLACEMENT_NAV)
    registry = layered_registry()

    document = analyze(registry["nav-bytes"], corpus, "alpha_coop", nav=replacement, registry=registry)

    assert document["results"] == {"bytes": len(REPLACEMENT_NAV)}
    assert document["inputs"] == [{"file": "generated.nav", "sha256": sha(REPLACEMENT_NAV)}]


def test_replacement_nav_reaches_used_analyzers(tmp_path: Path) -> None:
    corpus = corpus_with_nav(tmp_path / "corpus")
    replacement = tmp_path / "generated.nav"
    replacement.write_bytes(REPLACEMENT_NAV)
    registry = layered_registry()

    document = analyze(registry["summary"], corpus, "alpha_coop", nav=replacement, registry=registry)

    assert document["results"] == {"total": len(REPLACEMENT_NAV) + len(SCRIPT)}


def test_missing_replacement_nav_is_an_error(tmp_path: Path) -> None:
    corpus = corpus_with_nav(tmp_path / "corpus")
    registry = layered_registry()

    with pytest.raises(AnalyzeError, match=r"absent\.nav"):
        analyze(registry["nav-bytes"], corpus, "alpha_coop", nav=tmp_path / "absent.nav", registry=registry)


def test_cli_nav_replaces_the_nav_only_for_analyzers_that_read_it(tmp_path: Path) -> None:
    corpus = corpus_with_nav(tmp_path / "corpus")
    replacement = tmp_path / "generated.nav"
    replacement.write_bytes(REPLACEMENT_NAV)
    registry = layered_registry()
    plain, swapped = tmp_path / "plain", tmp_path / "swapped"

    assert main(["analyze", "all", "alpha_coop", "--out", str(plain), "--corpus", str(corpus)], registry) == 0
    assert (
        main(
            ["analyze", "all", "alpha_coop", "--out", str(swapped), "--corpus", str(corpus), "--nav", str(replacement)],
            registry,
        )
        == 0
    )

    nav_document = json.loads((swapped / "alpha_coop" / "nav-bytes.json").read_bytes())
    assert nav_document["results"] == {"bytes": len(REPLACEMENT_NAV)}
    assert nav_document["inputs"] == [{"file": "generated.nav", "sha256": sha(REPLACEMENT_NAV)}]
    for name in ["script-lines", "script-size"]:
        assert (swapped / "alpha_coop" / f"{name}.json").read_bytes() == (
            plain / "alpha_coop" / f"{name}.json"
        ).read_bytes()


def test_analyzer_runs_on_a_fixture_map_through_the_corpus_entry_point(tmp_path: Path) -> None:
    from mapgen.analyze import registered  # noqa: PLC0415

    fixtures = Path(__file__).parent.parent / "fixtures"
    bsp = (fixtures / "fixture_box" / "fixture_box.bsp").read_bytes()

    target = write(registered()["entity-counts"], fixtures, "fixture_box", tmp_path)

    document = json.loads(target.read_bytes())
    assert document["map"] == "fixture_box"
    assert document["inputs"] == [{"file": "fixture_box/fixture_box.bsp", "sha256": sha(bsp)}]
    assert isinstance(document["results"]["total"], int)
    assert document["results"]["total"] > 0


def test_metrics_page_lists_used_analyzers() -> None:
    page = render(layered_registry())

    assert "| `summary` | 4 | `<map>.txt`, `nav-bytes` output, `script-size` output | Script and nav bytes. |" in page
