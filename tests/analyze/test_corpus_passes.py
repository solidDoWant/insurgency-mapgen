"""The helper the corpus determinism test uses to compare two passes."""

from collections.abc import Mapping
from itertools import count
from pathlib import Path

from mapgen.analyze import MapFiles, Registry
from tests.analyze.test_framework import make_corpus
from tests.corpus.passes import analyze_all, differing, read_record, stale_analyzers, write_record


def test_pass_helper_names_the_analyzer_whose_bytes_change_between_passes(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "corpus")
    calls = count()
    registry = Registry()

    @registry.register("steady", version=1, description="Same every time.", inputs=["script"])
    def steady(files: MapFiles) -> Mapping[str, object]:
        return {"value": 1}

    @registry.register("drifting", version=1, description="Different every call.", inputs=["script"])
    def drifting(files: MapFiles) -> Mapping[str, object]:
        return {"call": next(calls)}

    first = analyze_all(corpus, "alpha_coop", registry)
    second = analyze_all(corpus, "alpha_coop", registry)

    assert differing(first, second) == ["drifting"]
    assert differing(first, first) == []


def test_pass_helper_runs_a_shared_analyzer_once_per_pass(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "corpus")
    calls: list[str] = []
    registry = Registry()

    @registry.register("base", version=1, description="Used by two.", inputs=["script"])
    def base(files: MapFiles) -> Mapping[str, object]:
        calls.append("base")
        return {}

    for name in ("one", "two"):

        @registry.register(name, version=1, description="Uses base.", inputs=["script"], uses=["base"])
        def user(files: MapFiles) -> Mapping[str, object]:
            return {}

    analyze_all(corpus, "alpha_coop", registry)

    assert calls == ["base"]


def test_only_analyzers_with_a_changed_code_key_run_from_scratch() -> None:
    recorded = {"a": "1", "b": "2", "c": "3"}
    current = {"a": "1", "b": "9", "c": "3", "d": "4"}

    assert stale_analyzers(recorded, current) == ["b", "d"]
    assert stale_analyzers(recorded, current, full=True) == ["a", "b", "c", "d"]
    assert stale_analyzers({}, current) == ["a", "b", "c", "d"]


def test_recorded_code_keys_read_back_and_a_bad_record_reads_as_empty(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "record.json"
    assert read_record(path) == {}
    write_record(path, {"b": "2", "a": "1"})
    assert read_record(path) == {"a": "1", "b": "2"}
    path.write_text("[1]", encoding="utf-8")
    assert read_record(path) == {}
