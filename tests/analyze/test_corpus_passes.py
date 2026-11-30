"""The helper the corpus determinism test uses to compare two passes."""

from collections.abc import Mapping
from itertools import count
from pathlib import Path

from mapgen.analyze import MapFiles, Registry
from tests.analyze.test_framework import make_corpus
from tests.corpus.passes import analyze_all, differing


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
