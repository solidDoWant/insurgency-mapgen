"""The analyzer output cache: reuse on a hit, a new key when anything it depends on changes."""

import importlib.util
import sys
from collections.abc import Mapping
from itertools import count
from pathlib import Path

import pytest

from mapgen.analyze import MapFiles, Registry, analyze, cache, code_key, write
from tests.analyze.test_framework import make_corpus

SOURCE = """
from mapgen.analyze import Registry

def build(registry: Registry, tag: str) -> None:
    @registry.register("tagged", version=1, description="Tag.", inputs=["script"])
    def tagged(files):
        return {"tag": "%s"}
"""


def counting_registry(calls: "count[int]", version: int = 1) -> Registry:
    registry = Registry()

    @registry.register("base", version=version, description="Reads the script.", inputs=["script"])
    def base(files: MapFiles) -> Mapping[str, object]:
        next(calls)
        return {"size": len(files.path("script").read_bytes())}

    @registry.register("derived", version=1, description="Uses base.", inputs=["overview"], uses=["base"])
    def derived(files: MapFiles) -> Mapping[str, object]:
        next(calls)
        return {"double": 2 * int(files.output("base")["size"])}  # ty: ignore[invalid-argument-type]

    return registry


def run_all(registry: Registry, corpus: Path, store: Path | None) -> dict[str, bytes]:
    documents: dict[str, bytes] = {}
    for analyzer in registry:
        analyze(analyzer, corpus, "alpha_coop", registry=registry, cache=store)
        write(
            analyzer, corpus, "alpha_coop", corpus.parent / "out", registry=registry, documents=documents, cache=store
        )
    return documents


def prepare(tmp_path: Path) -> Path:
    corpus = make_corpus(tmp_path / "corpus")
    (corpus / "alpha_coop" / "overview.txt").write_bytes(b"overview")
    return corpus


def test_second_run_reuses_the_stored_output(tmp_path: Path) -> None:
    corpus = prepare(tmp_path)
    store = tmp_path / "cache"
    calls = count()
    first = run_all(counting_registry(calls), corpus, store)
    runs = next(calls)
    second = run_all(counting_registry(calls), corpus, store)

    assert next(calls) == runs + 1  # no analyzer ran on the second pass
    assert first == second
    assert list(store.rglob("*.json"))


def test_changed_input_file_runs_the_analyzer_again(tmp_path: Path) -> None:
    corpus = prepare(tmp_path)
    store = tmp_path / "cache"
    calls = count()
    registry = counting_registry(calls)
    run_all(registry, corpus, store)
    before = next(calls)
    script = corpus / "alpha_coop" / "alpha_coop.txt"
    script.write_bytes(script.read_bytes() + b"x")
    run_all(registry, corpus, store)

    assert next(calls) > before + 1


def test_changed_schema_version_runs_the_analyzer_again(tmp_path: Path) -> None:
    corpus = prepare(tmp_path)
    store = tmp_path / "cache"
    calls = count()
    run_all(counting_registry(calls, version=1), corpus, store)
    before = next(calls)
    run_all(counting_registry(calls, version=2), corpus, store)

    assert next(calls) > before + 1


def test_upstream_change_reaches_the_analyzer_that_uses_it(tmp_path: Path) -> None:
    corpus = prepare(tmp_path)
    store = tmp_path / "cache"
    calls = count()
    registry = counting_registry(calls)
    run_all(registry, corpus, store)
    before = next(calls)
    # Only base reads the script; derived reads the overview, so its own inputs and code are unchanged.
    script = corpus / "alpha_coop" / "alpha_coop.txt"
    script.write_bytes(script.read_bytes() + b"x")
    run_all(registry, corpus, store)

    assert next(calls) - before - 1 == 2  # base and derived both ran


def test_no_cache_neither_reads_nor_writes(tmp_path: Path) -> None:
    corpus = prepare(tmp_path)
    store = tmp_path / "cache"
    calls = count()
    registry = counting_registry(calls)
    run_all(registry, corpus, None)
    first = next(calls)
    run_all(registry, corpus, None)

    assert next(calls) - first - 1 == first  # every analyzer ran again
    assert not store.exists()


def test_environment_switches_the_cache_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(cache.CACHE_DIR_ENV, str(tmp_path / "here"))
    monkeypatch.delenv(cache.NO_CACHE_ENV, raising=False)
    assert cache.cache_from_environment(False) == tmp_path / "here"
    assert cache.cache_from_environment(True) is None
    monkeypatch.setenv(cache.NO_CACHE_ENV, "1")
    assert cache.cache_from_environment(False) is None
    monkeypatch.setenv(cache.NO_CACHE_ENV, "0")
    assert cache.cache_from_environment(False) == tmp_path / "here"


def load_module(path: Path) -> object:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def test_editing_an_analyzer_source_changes_its_key(tmp_path: Path) -> None:
    source = tmp_path / "edited_analyzer_module.py"
    keys = []
    for tag in ("one", "two"):
        source.write_text(SOURCE % tag, encoding="utf-8")
        registry = Registry()
        module = load_module(source)
        module.build(registry, tag)  # ty: ignore[missing-attribute]
        keys.append(code_key(registry["tagged"], registry))
    del sys.modules[source.stem]

    assert keys[0] != keys[1]


def test_editing_an_imported_mapgen_module_changes_the_code_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "mapgen"
    root.mkdir()
    (root / "__init__.py").write_text("", encoding="utf-8")
    (root / "top.py").write_text("from mapgen import middle\n", encoding="utf-8")
    (root / "middle.py").write_text("import mapgen.leaf\n", encoding="utf-8")
    (root / "leaf.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "unrelated.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(cache, "_PACKAGE_ROOT", root)

    before = cache.code_hash(root / "top.py")
    (root / "unrelated.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert cache.code_hash(root / "top.py") == before
    (root / "leaf.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert cache.code_hash(root / "top.py") != before


def test_imports_inside_the_registration_function_do_not_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "mapgen"
    root.mkdir()
    (root / "__init__.py").write_text("def registered():\n    import mapgen.other\n", encoding="utf-8")
    (root / "top.py").write_text("import mapgen\n", encoding="utf-8")
    (root / "other.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(cache, "_PACKAGE_ROOT", root)

    before = cache.code_hash(root / "top.py")
    (root / "other.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert cache.code_hash(root / "top.py") == before
