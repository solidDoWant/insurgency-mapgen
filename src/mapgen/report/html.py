"""HTML pages: one report per map and an index of all maps.

The pages are drawn from the analyzer documents and the corpus ranges
(`mapgen corpus metrics`), never from a separate computation. Each page is one
file with its CSS inline and its plan views embedded as data URIs, so the folder
can be copied anywhere. Output is byte-identical for the same inputs: rows are
sorted and nothing depends on time or paths. Jinja2 escapes every value.
"""

import base64
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from mapgen.analyze.ranges import STAGE_LABEL, map_metrics, percentile, stage_metrics, stage_problems
from mapgen.report.built import FoundProblem, TargetRow

REPORT_FILE: Final = "report.html"
INDEX_FILE: Final = "index.html"

# Metrics shown side by side on the index, when the corpus has them.
HEADLINE_METRICS: Final = (
    "bsp-limits.edicts.used",
    "bsp-limits.edicts.percent",
    "entity-counts.total",
)

_ENVIRONMENT = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"),
    autoescape=select_autoescape(["html"]),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


def _number(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text if text != "-0" else "0"


def _ranges_by_key(ranges: Mapping[str, object]) -> dict[tuple[str, str], Mapping[str, object]]:
    metrics = ranges["metrics"]
    assert isinstance(metrics, list)
    return {(m["name"], m["scope"]): m for m in metrics}


def _explanation(name: str, descriptions: Mapping[str, str]) -> str:
    analyzer = name.split(".", 1)[0]
    return descriptions.get(analyzer, "")


def _row(
    name: str,
    value: float,
    stage: str | None,
    *,
    metric: Mapping[str, object] | None,
    descriptions: Mapping[str, str],
    ranges: Mapping[str, object],
) -> dict[str, str]:
    row = {
        "name": name,
        "stage": "" if stage is None else stage,
        "value": _number(value),
        "explanation": _explanation(name, descriptions),
        "min": "",
        "median": "",
        "max": "",
        "percentile": "",
    }
    if metric is not None:
        row.update(min=_number(metric["min"]), median=_number(metric["median"]), max=_number(metric["max"]))  # ty: ignore[invalid-argument-type]
        rank = percentile(ranges, name, value, "stage" if stage is not None else "map")
        if rank is not None:
            row["percentile"] = f"{rank:.0f}"
    return row


def _target_row(target: TargetRow) -> dict[str, str]:
    return {
        "metric": target.metric,
        "stage": "" if target.stage is None else str(target.stage),
        "value": "" if target.value is None else _number(target.value),
        "wanted": f"{_number(target.low)} to {_number(target.high)}",
        "corpus": ""
        if target.corpus_min is None or target.corpus_max is None
        else f"{_number(target.corpus_min)} to {_number(target.corpus_max)}",
        "status": target.status,
    }


def _finding_row(finding: FoundProblem) -> dict[str, str]:
    where = "" if finding.position is None else ", ".join(_number(v) for v in finding.position)
    return {
        "source": finding.source,
        "stage": finding.stage,
        "text": finding.text,
        "where": where,
        "around": ", ".join(finding.around),
    }


def render_report(
    map_name: str,
    documents: Sequence[Mapping[str, object]],
    ranges: Mapping[str, object],
    descriptions: Mapping[str, str],
    plans: Mapping[int, bytes],
    *,
    targets: Sequence[TargetRow] | None = None,
    findings: Sequence[FoundProblem] | None = None,
) -> str:
    """The report page of one map: plan views, every metric and its place in the corpus range.

    `plans` holds one PNG per stage, by stage number. A built map also passes `targets` (its spec's
    declared ranges, checked) and `findings` (each with the spec IDs around it); None leaves the section out."""
    known = _ranges_by_key(ranges)
    map_rows = [
        _row(name, value, None, metric=known.get((name, "map")), descriptions=descriptions, ranges=ranges)
        for name, value in sorted(map_metrics(documents).items())
    ]
    stage_rows = [
        _row(name, value, label, metric=known.get((name, "stage")), descriptions=descriptions, ranges=ranges)
        for name, label, value in sorted(stage_metrics(documents), key=lambda item: (item[0], item[1].zfill(8)))
    ]
    images = [
        {"stage": str(stage), "uri": "data:image/png;base64," + base64.b64encode(plans[stage]).decode("ascii")}
        for stage in sorted(plans)
    ]
    return _ENVIRONMENT.get_template("report.html").render(
        map_name=map_name,
        map_rows=map_rows,
        stage_rows=stage_rows,
        images=images,
        targets=None if targets is None else [_target_row(t) for t in targets],
        findings=None if findings is None else [_finding_row(f) for f in findings],
        problems=[{"stage": label, "text": text} for label, text in stage_problems(documents)],
        corpus_size=len(ranges["maps"]),  # ty: ignore[invalid-argument-type]
        stage_label=STAGE_LABEL,
        index_file=INDEX_FILE,
    )


def render_index(
    documents_by_map: Mapping[str, Sequence[Mapping[str, object]]],
    ranges: Mapping[str, object],
    descriptions: Mapping[str, str],
    headline: Sequence[str] = HEADLINE_METRICS,
) -> str:
    """The index page: every map's headline metrics side by side, each map linked to its report."""
    names = [name for name in headline if any(name in map_metrics(docs) for docs in documents_by_map.values())]
    values = {map_name: map_metrics(docs) for map_name, docs in documents_by_map.items()}
    rows = [
        {
            "map": map_name,
            "link": f"{map_name}/{REPORT_FILE}",
            "cells": [_number(values[map_name][n]) if n in values[map_name] else "" for n in names],
        }
        for map_name in sorted(documents_by_map)
    ]
    columns = [{"name": n, "explanation": _explanation(n, descriptions)} for n in names]
    return _ENVIRONMENT.get_template("index.html").render(columns=columns, rows=rows)
