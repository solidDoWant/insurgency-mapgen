import hashlib
import json
from pathlib import Path

import pytest

from mapgen.analyze.output import dumps
from mapgen.analyze.ranges import compute_ranges, map_percentiles, percentile
from mapgen.cli import main


def doc(analyzer: str, results: dict[str, object]) -> dict[str, object]:
    return {"schema": {"name": analyzer, "version": 1}, "map": "x", "inputs": [], "results": results}


def corpus(
    values: dict[str, float], stage_values: dict[str, list[float]] | None = None
) -> dict[str, list[dict[str, object]]]:
    out = {}
    for name, value in values.items():
        results: dict[str, object] = {"length": value, "nested": {"depth": 1}, "flag": True, "label": "text"}
        if stage_values:
            results["stages"] = [{"stage": i, "width": w} for i, w in enumerate(stage_values[name])]
        out[name] = [doc("geo", results)]
    return out


def metric(ranges: dict[str, object], name: str, scope: str = "map") -> dict[str, object]:
    metrics = ranges["metrics"]
    assert isinstance(metrics, list)
    return next(m for m in metrics if m["name"] == name and m["scope"] == scope)


def test_ranges_hold_min_quartiles_median_max_and_holders() -> None:
    ranges = compute_ranges(corpus({"a": 10, "b": 50, "c": 20, "d": 40, "e": 30}))
    length = metric(ranges, "geo.length")
    assert [length[k] for k in ("count", "min", "q1", "median", "q3", "max")] == [5, 10, 20, 30, 40, 50]
    assert length["min_at"] == {"map": "a", "stage": None}
    assert length["max_at"] == {"map": "b", "stage": None}


def test_only_numbers_become_metrics_and_nested_ones_are_found() -> None:
    ranges = compute_ranges(corpus({"a": 1, "b": 2}))
    names = [m["name"] for m in ranges["metrics"]]  # type: ignore[attr-defined]
    assert names == ["geo.length", "geo.nested.depth"]


def test_stage_values_pool_across_stages_and_are_labelled() -> None:
    ranges = compute_ranges(corpus({"a": 1, "b": 2}, {"a": [5, 7], "b": [9]}))
    width = metric(ranges, "geo.stages.width", "stage")
    assert width["count"] == 3
    assert (width["min"], width["max"]) == (5, 9)
    assert width["max_at"] == {"map": "b", "stage": "0"}
    assert width["min_at"] == {"map": "a", "stage": "0"}


def test_percentile_is_midrank_in_the_corpus() -> None:
    ranges = compute_ranges(corpus({"a": 10, "b": 20, "c": 30, "d": 40}))
    assert percentile(ranges, "geo.length", 10) == 12.5
    assert percentile(ranges, "geo.length", 25) == 50.0
    assert percentile(ranges, "geo.length", 40) == 87.5
    assert percentile(ranges, "geo.length", 99) == 100.0
    assert percentile(ranges, "geo.nothing", 1) is None


def test_map_percentiles_cover_each_metric_of_one_map() -> None:
    docs = corpus({"a": 10, "b": 20})
    ranges = compute_ranges(docs)
    assert map_percentiles(ranges, docs["b"]) == {"geo.length": 75.0, "geo.nested.depth": 50.0}


def test_ranges_bytes_are_identical_across_runs() -> None:
    docs = corpus({"a": 1, "b": 2}, {"a": [5], "b": [6]})
    assert dumps(compute_ranges(docs)) == dumps(compute_ranges(dict(reversed(docs.items()))))


@pytest.mark.parametrize("missing", [True, False])
def test_cli_writes_ranges_for_every_corpus_map(tmp_path: Path, missing: bool) -> None:
    root = tmp_path / "corpus"
    manifest = {}
    for name in ("alpha_coop", "beta_coop"):
        (root / name).mkdir(parents=True)
        (root / name / "overview.txt").write_bytes(b"x")
        manifest[name] = {"overview.txt": {"size": 1, "sha256": hashlib.sha256(b"x").hexdigest()}}
    (root / "MANIFEST.json").write_text(json.dumps({"maps": manifest}), encoding="utf-8")
    analyzed = tmp_path / "analyzed"
    for index, name in enumerate(("alpha_coop", "beta_coop")):
        if missing and name == "beta_coop":
            continue
        (analyzed / name).mkdir(parents=True)
        (analyzed / name / "geo.json").write_bytes(dumps(doc("geo", {"length": index * 10})))
    out = tmp_path / "metrics.json"
    status = main(["corpus", "metrics", "--corpus", str(root), "--analyzed", str(analyzed), "--out", str(out)])
    if missing:
        assert status == 1
        assert not out.exists()
        return
    assert status == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["schema"] == {"name": "corpus-metrics", "version": 1}
    assert written["maps"] == ["alpha_coop", "beta_coop"]
    assert metric(written, "geo.length")["max_at"] == {"map": "beta_coop", "stage": None}
