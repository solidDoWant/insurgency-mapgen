"""What the report adds for a map this project built: the targets its spec declares and
the findings listed with the spec IDs of the elements around them.

The spec-ID map (`<map>.ids.json`) holds each spec element's world box. An element is
"around" a point when its box is within `AROUND` units of it. A stuck cluster is a
connected component of stuck events linked within `LINK` units, with at least
`MIN_CLUSTER` events. Every list is sorted, so the output is byte-identical for the same inputs.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import networkx as nx
import numpy as np
from ruamel.yaml.error import YAMLError

from mapgen.analyze.ranges import STAGE_LABEL, STAGES_KEY, map_metrics, stage_metrics, stage_problems
from mapgen.spec.lint import load_yaml
from mapgen.spec.model import Target, parse_spec

IDS_SCHEMA_NAME: Final = "spec-ids"
AROUND: Final = 256.0
LINK: Final = 128.0
MIN_CLUSTER: Final = 5

Point = tuple[float, float, float]


class BuiltReportError(ValueError):
    """An input of the built-map report is not usable."""


@dataclass(frozen=True)
class Element:
    """One spec element and its world bounding box."""

    id: str
    low: Point
    high: Point


@dataclass(frozen=True)
class TargetRow:
    """One declared target checked against the map's value and the corpus range."""

    metric: str
    stage: int | None
    low: float
    high: float
    value: float | None
    corpus_min: float | None
    corpus_max: float | None

    @property
    def status(self) -> str:
        if self.value is None:
            return "missing"
        return "inside" if self.low <= self.value <= self.high else "outside"


@dataclass(frozen=True)
class FoundProblem:
    """A finding with where it is and the spec IDs of the elements around that place."""

    source: str
    text: str
    stage: str
    position: Point | None
    around: tuple[str, ...]


def _point(value: object) -> Point:
    if not isinstance(value, list) or len(value) != 3 or not all(isinstance(v, int | float) for v in value):
        raise ValueError(f"not a point: {value!r}")
    point = (float(value[0]), float(value[1]), float(value[2]))
    if not all(math.isfinite(v) for v in point):
        raise ValueError(f"not a finite point: {value!r}")
    return point


def read_ids(path: Path) -> list[Element]:
    """The elements of an ids file: `{"schema": {"name": "spec-ids", ...}, "elements": [{"id", "min", "max"}]}`,
    or the form `mapgen build` writes: `"elements": {"<id>": {"mins": [...], "maxs": [...]}}`."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document["schema"]["name"] != IDS_SCHEMA_NAME:
            raise ValueError("wrong schema name")
        elements = document["elements"]
        if isinstance(elements, dict):  # the form `mapgen build` writes
            found = [Element(str(name), _point(box["mins"]), _point(box["maxs"])) for name, box in elements.items()]
        else:
            found = [Element(str(row["id"]), _point(row["min"]), _point(row["max"])) for row in elements]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise BuiltReportError(f"{path}: not a spec-id map ({error})") from error
    return sorted(found, key=lambda element: element.id)


def distance_to_box(point: Point, element: Element) -> float:
    """The straight-line distance from a point to a box; 0 inside it."""
    gaps = [max(low - p, 0.0, p - high) for p, low, high in zip(point, element.low, element.high, strict=True)]
    return math.sqrt(sum(g * g for g in gaps))


def elements_around(point: Point, elements: Sequence[Element], radius: float = AROUND) -> tuple[str, ...]:
    """Spec IDs of the elements whose box is within `radius` of the point, nearest first, ties by ID."""
    near = [(distance_to_box(point, e), e.id) for e in elements]
    return tuple(spec_id for distance, spec_id in sorted(near) if distance <= radius)


def stuck_clusters(positions: Sequence[Point], link: float = LINK, minimum: int = MIN_CLUSTER) -> list[Point]:
    """The centre of each cluster of stuck events, sorted.

    Events at most `link` apart are linked; a connected group of at least `minimum` is a cluster."""
    ordered = sorted(positions)
    if len(ordered) < minimum:
        return []
    points = np.asarray(ordered, dtype=float)
    gaps = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    graph: nx.Graph[int] = nx.Graph()
    graph.add_nodes_from(range(len(ordered)))
    for i, j in zip(*np.nonzero(np.triu(gaps <= link, k=1)), strict=True):
        graph.add_edge(int(i), int(j))
    centres = []
    for component in nx.connected_components(graph):
        if len(component) >= minimum:
            mean = points[sorted(component)].mean(axis=0)
            centres.append((float(mean[0]), float(mean[1]), float(mean[2])))
    return sorted(centres)


def _stage_label(stage: int | None) -> str | None:
    return None if stage is None else str(stage)


def check_targets(
    targets: Sequence[Target], documents: Sequence[Mapping[str, object]], ranges: Mapping[str, object]
) -> list[TargetRow]:
    """Each target's value on the map, set against the author's range and the corpus range.

    A stage target `<analyzer>.<path>` reads the stage metric `<analyzer>.stages.<path>`."""
    by_map = map_metrics(documents)
    by_stage = {(name, label): value for name, label, value in stage_metrics(documents)}
    known = {(m["name"], m["scope"]): m for m in ranges["metrics"]}  # type: ignore[attr-defined]
    rows = []
    for target in targets:
        if target.stage is None:
            name, scope, value = target.metric, "map", by_map.get(target.metric)
        else:
            analyzer, _, rest = target.metric.partition(".")
            name, scope = f"{analyzer}.{STAGES_KEY}.{rest}", "stage"
            value = by_stage.get((name, str(target.stage)))
        corpus = known.get((name, scope))
        rows.append(
            TargetRow(
                target.metric,
                target.stage,
                target.min,
                target.max,
                value,
                None if corpus is None else float(corpus["min"]),
                None if corpus is None else float(corpus["max"]),
            )
        )
    return sorted(rows, key=lambda r: (r.metric, -1 if r.stage is None else r.stage))


def _objective_positions(objectives: Mapping[str, object]) -> dict[str, Point]:
    found: dict[str, Point] = {}
    stages = objectives.get(STAGES_KEY)
    for entry in stages if isinstance(stages, list) else []:
        objective = entry.get("objective")
        if objective:
            found[str(entry[STAGE_LABEL])] = _point(objective["position"])
    return found


def collect_findings(
    documents: Sequence[Mapping[str, object]],
    elements: Sequence[Element],
    stuck: Sequence[Point] = (),
) -> list[FoundProblem]:
    """Analyzer problems (placed at their stage's objective) and stuck clusters, each with the elements around."""
    objectives = next((d["results"] for d in documents if d["schema"]["name"] == "objectives"), {})  # type: ignore[index]
    positions = _objective_positions(objectives)  # type: ignore[arg-type]
    found = []
    for label, text in stage_problems(documents):
        where = positions.get(label)
        around = () if where is None else elements_around(where, elements)
        found.append(FoundProblem("analyzer", text, label, where, around))
    for centre in stuck_clusters(stuck):
        found.append(FoundProblem("bot log", "bots got stuck here", "", centre, elements_around(centre, elements)))
    return found


def read_stuck_positions(path: Path) -> list[Point]:
    """Stuck-event positions from the JSON that `mapgen botlog` writes."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        return [_point(row["position"]) for row in document["stuck"]]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise BuiltReportError(f"{path}: not a bot-log document ({error})") from error


def read_targets(path: Path) -> list[Target]:
    """The `targets` of a spec file; any spec that does not read cleanly is an error."""
    try:
        spec, findings = parse_spec(load_yaml(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, YAMLError, RecursionError) as error:
        raise BuiltReportError(f"{path}: cannot read the spec ({error})") from error
    if spec is None:
        raise BuiltReportError(f"{path}: not a valid spec ({findings[0] if findings else 'unknown error'})")
    return list(spec.targets)
