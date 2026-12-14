"""The full corpus run: every analyzer on every corpus map, then the corpus
metrics, the plan views and the HTML reports, into one output folder.

Maps are independent, so each phase spreads its maps over worker processes
(no shared state). Output layout under `out`:

    analyze/<map>/<analyzer>.json   analyzer documents
    metrics.json                    corpus ranges
    plan/<map>/stage-<n>.png        plan views
    report/<map>/report.html, report/index.html

Only the JSON and HTML are deterministic; the timings the run returns are not
written to any file.
"""

import io
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from mapgen.analyze import AnalyzeError, registered, write
from mapgen.analyze.output import dumps
from mapgen.analyze.ranges import compute_ranges, load_documents
from mapgen.corpus.manifest import read_manifest
from mapgen.model.nav import load_nav
from mapgen.report.html import INDEX_FILE, REPORT_FILE, render_index, render_report
from mapgen.report.plan import render_plan, write_plans
from mapgen.workerpool import kill_workers_on_failure

ANALYZE_DIR = "analyze"
METRICS_FILE = "metrics.json"
PLAN_DIR = "plan"
REPORT_DIR = "report"

# Few processes by default: a full run must not starve a shared machine.
DEFAULT_JOBS = 2


@dataclass(frozen=True)
class RunTimings:
    """Seconds spent, summed over maps (CPU-side work, not wall clock)."""

    analyzers: Mapping[str, float]
    plans: float
    reports: float
    wall: float


def _analyze_map(corpus: Path, map_name: str, out: Path, cache: Path | None) -> dict[str, float]:
    registry = registered()
    seconds: dict[str, float] = {}
    documents: dict[str, bytes] = {}
    for analyzer in registry:
        start = time.perf_counter()
        write(analyzer, corpus, map_name, out, registry=registry, documents=documents, cache=cache)
        seconds[analyzer.name] = time.perf_counter() - start
    return seconds


def _descriptions() -> dict[str, str]:
    return {analyzer.name: analyzer.description for analyzer in registered()}


def _render_map(
    corpus: Path, map_name: str, analyzed: Path, ranges: dict[str, object], out: Path
) -> tuple[float, float]:
    """Writes the plan views and the report of one map; returns the seconds for each."""
    start = time.perf_counter()
    documents = load_documents(analyzed, map_name)
    objectives = next(document for document in documents if document["schema"]["name"] == "objectives")  # type: ignore[index]
    results = objectives["results"]
    assert isinstance(results, dict)
    mesh = load_nav(corpus / map_name / f"{map_name}.nav")
    write_plans(mesh, results, out / PLAN_DIR / map_name, title=map_name)
    plans_done = time.perf_counter()
    plans = {}
    for entry in results["stages"]:
        buffer = io.BytesIO()
        render_plan(mesh, results, entry["stage"], title=map_name).save(buffer, format="PNG", compress_level=6)
        plans[entry["stage"]] = buffer.getvalue()
    page = render_report(map_name, documents, ranges, _descriptions(), plans)
    target = out / REPORT_DIR / map_name / REPORT_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")
    return plans_done - start, time.perf_counter() - plans_done


def run_corpus(
    corpus: Path, out: Path, *, jobs: int, maps: Sequence[str] | None = None, cache: Path | None = None
) -> RunTimings:
    """Runs everything for `maps` (default: every map in the corpus manifest)."""
    if jobs < 1:
        raise AnalyzeError("--jobs must be at least 1")
    started = time.perf_counter()
    known = sorted({item.map_name for item in read_manifest(corpus)})
    names = known if maps is None else sorted(set(maps))
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise AnalyzeError(f"{corpus} has no map {unknown[0]!r}. Known maps: {' '.join(known)}")
    analyzed = out / ANALYZE_DIR
    totals: dict[str, float] = {}
    plan_seconds = report_seconds = 0.0
    with kill_workers_on_failure(ProcessPoolExecutor(max_workers=jobs)) as pool:
        for seconds in pool.map(
            _analyze_map, [corpus] * len(names), names, [analyzed] * len(names), [cache] * len(names)
        ):
            for name, value in seconds.items():
                totals[name] = totals.get(name, 0.0) + value
        documents = {name: load_documents(analyzed, name) for name in names}
        ranges = compute_ranges(documents)
        (out / METRICS_FILE).write_bytes(dumps(ranges))
        count = len(names)
        for plan, report in pool.map(
            _render_map, [corpus] * count, names, [analyzed] * count, [ranges] * count, [out] * count
        ):
            plan_seconds += plan
            report_seconds += report
    index = render_index(documents, ranges, _descriptions())
    (out / REPORT_DIR / INDEX_FILE).write_text(index, encoding="utf-8")
    return RunTimings(totals, plan_seconds, report_seconds, time.perf_counter() - started)


def format_timings(timings: RunTimings) -> str:
    lines = [f"{name:<24}{seconds:9.1f} s" for name, seconds in sorted(timings.analyzers.items())]
    lines.append(f"{'plan views':<24}{timings.plans:9.1f} s")
    lines.append(f"{'reports':<24}{timings.reports:9.1f} s")
    lines.append(f"{'wall clock':<24}{timings.wall:9.1f} s")
    return "\n".join(lines)
