"""The plan critics: metrics outside the corpus range become non-blocking findings.

The ranges are the committed `corpus_ranges.json` (the `corpus-metrics` v1 minimum and maximum of each metric).
A metric is named by its `<analyzer>.<path>` key with its scope, `map` or `stage`, as `analyze/ranges.py` names
it. A value below the minimum or above the maximum gives a `plan` finding; a value on the limit does not. Plan
findings never block.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from mapgen.analyze import ranges
from mapgen.critics.finding import CriticFinding
from mapgen.generate import corpus_ranges


def _number(value: float) -> str:
    return f"{value:.6g}"


def _finding(
    name: str, *, scope: str, label: str | None, value: float, low: float, high: float, ids: Sequence[str]
) -> CriticFinding:
    where = f"{scope} metric {name}" if label is None else f"stage {label} metric {name}"
    side = "below" if value < low else "above"
    message = f"{where} is {_number(value)}, {side} the corpus range {_number(low)} to {_number(high)}"
    return CriticFinding("plan", "metric_outside_corpus_range", message, tuple(ids))


def plan_findings(
    documents: Sequence[Mapping[str, Any]],
    stage_ids: Mapping[str, Sequence[str]] | None = None,
    map_ids: Sequence[str] = (),
    corpus: Mapping[str, Any] | None = None,
) -> list[CriticFinding]:
    """Plan findings for one map's analyzer documents.

    `stage_ids` maps a stage label (as the analyzers print it) to the spec IDs of that stage; `map_ids` are the
    IDs a map-scope metric concerns. `corpus` is a corpus-ranges document, default the committed one.
    """
    document: Mapping[str, Any] = corpus if corpus is not None else corpus_ranges.committed()
    limits: Mapping[str, Any] = document["metrics"]
    by_stage = stage_ids or {}
    found: list[CriticFinding] = []
    for name, value in ranges.map_metrics(documents).items():
        entry = limits["map"].get(name)
        if entry is not None and not entry["min"] <= value <= entry["max"]:
            found.append(
                _finding(name, scope="map", label=None, value=value, low=entry["min"], high=entry["max"], ids=map_ids)
            )
    for name, label, value in ranges.stage_metrics(documents):
        entry = limits["stage"].get(name)
        if entry is not None and not entry["min"] <= value <= entry["max"]:
            found.append(
                _finding(
                    name,
                    scope="stage",
                    label=label,
                    value=value,
                    low=entry["min"],
                    high=entry["max"],
                    ids=by_stage.get(label, ()),
                )
            )
    return sorted(found, key=lambda f: (f.spec_ids, f.message))
