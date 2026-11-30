"""Corpus metric ranges: the spread of every numeric metric across the maps.

Metrics are discovered from the analyzer documents, so a new analyzer shows up
without a change here. Every number (not a bool) reached through nested objects
under `results` is one metric, named `<analyzer>.<path>`. Objects in a list
named `stages`, each with a `stage` key, are per-stage metrics: their values
pool over all stages of all maps, and the metric has scope `stage`. Other lists
are skipped, because their entries have no stable identity across maps.

Quartiles use numpy's linear interpolation. A value's percentile is its
mid-rank in the corpus values: the share of values below it plus half the
share equal to it, as 0 to 100.
"""

import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np

from mapgen.analyze import AnalyzeError, check_map_name

RANGES_SCHEMA = {"name": "corpus-metrics", "version": 1}
STAGES_KEY = "stages"
STAGE_LABEL = "stage"


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _walk(prefix: str, node: object) -> Iterator[tuple[str, float]]:
    if _is_number(node):
        assert isinstance(node, int | float)
        yield prefix, float(node)
    elif isinstance(node, Mapping):
        for key in sorted(node):
            yield from _walk(f"{prefix}.{key}", node[key])


def map_metrics(documents: Sequence[Mapping[str, object]]) -> dict[str, float]:
    """Every map-scope metric of one map's analyzer documents, by name."""
    found: dict[str, float] = {}
    for document in documents:
        schema = document["schema"]
        assert isinstance(schema, Mapping)
        results = document["results"]
        assert isinstance(results, Mapping)
        for key in sorted(results):
            if key != STAGES_KEY:
                found.update(_walk(f"{schema['name']}.{key}", results[key]))
    return found


def stage_metrics(documents: Sequence[Mapping[str, object]]) -> list[tuple[str, str, float]]:
    """Every per-stage value of one map as (metric name, stage label, value)."""
    found: list[tuple[str, str, float]] = []
    for document in documents:
        schema = document["schema"]
        assert isinstance(schema, Mapping)
        results = document["results"]
        assert isinstance(results, Mapping)
        stages = results.get(STAGES_KEY)
        if not isinstance(stages, list):
            continue
        for entry in stages:
            if not isinstance(entry, Mapping) or STAGE_LABEL not in entry:
                continue
            label = str(entry[STAGE_LABEL])
            for name, value in _walk(
                f"{schema['name']}.{STAGES_KEY}", {k: v for k, v in entry.items() if k != STAGE_LABEL}
            ):
                found.append((name, label, value))
    return found


def stage_problems(documents: Sequence[Mapping[str, object]]) -> list[tuple[str, str]]:
    """Every problem text an analyzer put in the `problems` list of a stage, as (stage label, text)."""
    found: list[tuple[str, str]] = []
    for document in documents:
        results = document["results"]
        assert isinstance(results, Mapping)
        stages = results.get(STAGES_KEY)
        if not isinstance(stages, list):
            continue
        for entry in stages:
            if not isinstance(entry, Mapping) or STAGE_LABEL not in entry:
                continue
            problems = entry.get("problems")
            if isinstance(problems, list):
                found.extend((str(entry[STAGE_LABEL]), str(text)) for text in problems)
    return sorted(found, key=lambda item: (item[0].zfill(8), item[1]))


def _summary(entries: list[tuple[float, str, str | None]]) -> dict[str, object]:
    ordered = sorted(entries, key=lambda entry: (entry[0], entry[1], entry[2] or ""))
    values = [entry[0] for entry in ordered]
    q1, median, q3 = (float(x) for x in np.percentile(values, [25, 50, 75]))
    low, high = ordered[0], ordered[-1]
    # Ties go to the first holder in map-name order.
    return {
        "count": len(values),
        "min": low[0],
        "q1": q1,
        "median": median,
        "q3": q3,
        "max": high[0],
        "min_at": {"map": low[1], "stage": low[2]},
        "max_at": {"map": high[1], "stage": high[2]},
        "values": values,
    }


def compute_ranges(documents_by_map: Mapping[str, Sequence[Mapping[str, object]]]) -> dict[str, object]:
    """The corpus-metrics document for analyzer documents grouped by map name."""
    grouped: dict[tuple[str, str], list[tuple[float, str, str | None]]] = {}
    for map_name in sorted(documents_by_map):
        documents = documents_by_map[map_name]
        for name, value in map_metrics(documents).items():
            grouped.setdefault((name, "map"), []).append((value, map_name, None))
        for name, label, value in stage_metrics(documents):
            grouped.setdefault((name, "stage"), []).append((value, map_name, label))
    metrics = [
        {"name": name, "scope": scope, **_summary(entries)} for (name, scope), entries in sorted(grouped.items())
    ]
    return {"schema": dict(RANGES_SCHEMA), "maps": sorted(documents_by_map), "metrics": metrics}


def percentile(ranges: Mapping[str, object], name: str, value: float, scope: str = "map") -> float | None:
    """Where value falls in the corpus values of metric `name` (0 to 100).

    None when the corpus has no such metric."""
    metrics = ranges["metrics"]
    assert isinstance(metrics, list)
    for metric in metrics:
        if metric["name"] == name and metric["scope"] == scope:
            values = np.asarray(metric["values"], dtype=float)
            below = float(np.sum(values < value))
            equal = float(np.sum(values == value))
            return 100.0 * (below + equal / 2) / len(values)
    return None


def map_percentiles(ranges: Mapping[str, object], documents: Sequence[Mapping[str, object]]) -> dict[str, float]:
    """The percentile of each map-scope metric of one map's documents."""
    result: dict[str, float] = {}
    for name, value in map_metrics(documents).items():
        rank = percentile(ranges, name, value)
        if rank is not None:
            result[name] = rank
    return result


def load_documents(analyzed: Path, map_name: str) -> list[dict[str, object]]:
    """Every analyzer document written for one map under `analyzed`."""
    check_map_name(map_name)
    files = sorted((analyzed / map_name).glob("*.json"))
    if not files:
        raise AnalyzeError(f"{analyzed / map_name} has no analyzer output; run `mapgen analyze all {map_name}`")
    documents = []
    for path in files:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or "schema" not in document or "results" not in document:
            raise AnalyzeError(f"{path} is not an analyzer document")
        documents.append(document)
    return documents
