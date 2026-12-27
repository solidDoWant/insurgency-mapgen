"""The sweep dashboard: the level above a run. Sweep, then trial, then that trial's run pages, unchanged.

A sweep folder holds `status.json` (schema `sweep_status`, written by the sweep driver after every change) and
`trials/trial-NNNN/seed-S`, each a normal run folder. This module draws four pages from the status file
(overview, trials, charts, comparison) and builds the ordinary run site of every seed folder below them, with a
breadcrumb back to the sweep. A folder that holds sweeps and runs gets a top page that lists them.

Every text from the folder is escaped. Paths from `status.json` are confined to the sweep folder. A trial
appears once, by its number, however often the sweep was stopped and resumed.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import statistics
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from html import escape
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

from mapgen.report import core_run, site, sweep_charts
from mapgen.report import dashboard as base
from mapgen.report.host_rule import HostRule
from mapgen.report.icons import ICON_LINKS, write_icons
from mapgen.sim import sweep_choice

SCHEMA: Final = "sweep_status"
STATUS_NAME: Final = "status.json"
ASSETS: Final = ("site.css", "site.js", "sweep.js")
STATUS_ORDER: Final = ("running", "done", "pruned", "failed")
STALL_TRIALS: Final = 6  # an alert needs this many finished trials in a row that did not beat the best
SAFE_NAME: Final = re.compile(r"[A-Za-z0-9_.-]+")
_TEMPLATES: Final = Path(site.__file__).parent / "templates" / "site"
NAV: Final = (
    ("index.html", "Overview"),
    ("trials.html", "Trials"),
    ("charts.html", "Charts"),
    ("compare.html", "Compare"),
)


def is_sweep(folder: Path) -> bool:
    path = folder / STATUS_NAME
    if not path.is_file():
        return False
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(document, dict) and document.get("schema") == SCHEMA


def is_run(folder: Path) -> bool:
    return core_run.is_core_run(folder) or any(
        (folder / name).exists() for name in ("metrics.jsonl", "curriculum.json", "config.yaml")
    )


def read_status(folder: Path) -> dict[str, Any]:
    """The status file with its trials unique by number (the last entry of a number wins) and sorted."""
    path = folder / STATUS_NAME
    try:
        document = json.loads(base._read_text(path))
    except (ValueError, base.DashboardError) as error:
        raise base.DashboardError(f"{path}: {error}") from error
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise base.DashboardError(f"{path} is not a sweep status file (schema {SCHEMA!r})")
    trials = document.get("trials")
    if not isinstance(trials, list) or not all(
        isinstance(t, dict) and isinstance(t.get("number"), int) and isinstance(t.get("settings"), dict) for t in trials
    ):
        raise base.DashboardError(f"{path}: `trials` must be a list of objects with a number and settings")
    unique = {t["number"]: t for t in trials}
    return {**document, "trials": [unique[n] for n in sorted(unique)]}


def _num(value: Any) -> float | None:
    return float(value) if base._is_number(value) else None


def _seed_dirs(folder: Path, trial: dict[str, Any]) -> list[tuple[int, Path]]:
    """The seed run folders of a trial that exist, confined to the sweep folder."""
    root = folder.resolve()
    run = trial.get("run")
    if not isinstance(run, str):
        return []
    base_dir = (root / run).resolve()
    found = []
    for seed in trial.get("seeds") or []:
        if not isinstance(seed, int):
            continue
        path = base_dir / f"seed-{seed}"
        if path.is_dir() and path.resolve().is_relative_to(root):
            found.append((seed, path))
    return sorted(found)


def _page_dir(number: int, seed: int) -> str:
    return f"trial-{number:04d}/seed-{seed}"


def _shell(title: str, active: str, body: str, stage: str, up: str | None) -> str:
    nav = "".join(
        f'<a href="{href}"{' aria-current="page"' if href == active else ""}>{label}</a>' for href, label in NAV
    )
    if up is not None:
        nav = f'<a href="{up}">All runs</a>' + nav
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title>{ICON_LINKS}{site.THEME_SCRIPT}"
        '<link rel="stylesheet" href="site.css"></head><body>'
        f'<header class="top"><span class="brand">Sweep {escape(stage)}</span><nav>{nav}</nav>'
        '<button class="theme-toggle" type="button">Theme: auto</button></header>'
        f"<main>{body}</main>"
        '<script src="site.js"></script><script src="sweep.js"></script></body></html>\n'
    )


PPO_LABELS: Final = {"entropy": "Entropy", "kl": "KL", "clip_fraction": "Clip fraction", "grad_norm": "Gradient norm"}


def _seconds(value: Any) -> str:
    seconds = _num(value)
    return "unknown" if seconds is None else site._duration(seconds)


def _score_text(value: Any) -> str:
    score = _num(value)
    return "none yet" if score is None else sweep_charts.number(score)


def _spread(trial: dict[str, Any]) -> tuple[float, float] | None:
    scores = [s for s in trial.get("seed_scores") or [] if base._is_number(s)]
    if not scores:
        return None
    return float(statistics.fmean(scores)), (max(scores) - min(scores)) / 2


def _spread_text(trial: dict[str, Any]) -> str:
    found = _spread(trial)
    if found is None:
        return "none yet"
    return f"{sweep_charts.number(found[0])} ± {sweep_charts.number(found[1])}"


def _stat_text(value: float) -> str:
    return f"{value:.4g}"


def _finished(status: dict[str, Any]) -> list[dict[str, Any]]:
    return [t for t in status["trials"] if t.get("status") == "done" and _num(t.get("score")) is not None]


def _best(status: dict[str, Any]) -> dict[str, Any] | None:
    """The chosen trial: the smallest model within the noise band of the top score."""
    chosen = sweep_choice.choose(status["trials"])["chosen"]
    return next((t for t in status["trials"] if t["number"] == chosen), None)


def _choice_html(status: dict[str, Any]) -> str:
    """Which trial was chosen and why, and each size setting's larger value against its smaller one."""
    choice = sweep_choice.choose(status["trials"])
    parts = [f'<p class="note"><strong>Chosen:</strong> {escape(str(choice["reason"]))}.</p>']
    found = sweep_choice.comparisons(status["trials"])
    if not found:
        return parts[0]
    rows = []
    for c in found:
        small, large = c["smaller"], c["larger"]
        verdict = {
            "larger won": "the larger won by more than the band",
            "smaller won": "the smaller won by more than the band",
            "tie": "a tie, so the smaller is kept",
        }[c["outcome"]]
        rows.append(
            f"<tr><td>{escape(c['setting'])}</td>"
            f"<td>{escape(str(small['value']))}</td>"
            f"<td>{sweep_charts.number(small['score'])} ± {sweep_charts.number(small['noise'])}</td>"
            f"<td>{escape(str(large['value']))}</td>"
            f"<td>{sweep_charts.number(large['score'])} ± {sweep_charts.number(large['noise'])}</td>"
            f"<td>{escape(verdict)}</td></tr>"
        )
    parts.append(
        '<table class="data" id="size-comparison"><thead><tr><th>Setting</th><th>Smaller</th><th>Score</th>'
        "<th>Larger</th><th>Score</th><th>Result</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    return "".join(parts)


def alert(status: dict[str, Any]) -> str | None:
    """The one alert of a sweep: the search stopped improving.

    It needs `STALL_TRIALS` finished trials in a row (sustained) none of which beats the best earlier trial by
    more than that trial's seed spread (beyond noise). It is None otherwise, and with few trials.
    """
    done = _finished(status)
    if len(done) <= STALL_TRIALS:
        return None
    earlier, recent = done[:-STALL_TRIALS], done[-STALL_TRIALS:]
    top = max(earlier, key=lambda t: (float(t["score"]), -t["number"]))
    found = _spread(top)
    noise = 0.0 if found is None else found[1]
    if max(float(t["score"]) for t in recent) <= float(top["score"]) + noise:
        return (
            f"The search is not improving: the last {STALL_TRIALS} finished trials did not beat trial "
            f"{top['number']} ({sweep_charts.number(float(top['score']))}) by more than its seed spread "
            f"({sweep_charts.number(noise)})."
        )
    return None


def _counts(status: dict[str, Any]) -> dict[str, int]:
    out = dict.fromkeys(STATUS_ORDER, 0)
    for t in status["trials"]:
        if t.get("status") in out:
            out[t["status"]] += 1
    return out


def _is_finished(status: dict[str, Any]) -> bool:
    """Every planned trial has ended and none is still running."""
    counts = _counts(status)
    planned = status.get("trials_planned")
    ended = counts["done"] + counts["pruned"] + counts["failed"]
    return bool(status["trials"]) and counts["running"] == 0 and isinstance(planned, int) and ended >= planned


def _ended_at(folder: Path) -> str:
    stamp = (folder / STATUS_NAME).stat().st_mtime
    return datetime.fromtimestamp(stamp, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")


def _overview(status: dict[str, Any], up: str | None, ended: str = "") -> str:
    counts = _counts(status)
    best = _best(status)
    planned = status.get("trials_planned")
    tiles = site._stat(
        "Trials",
        f"{len(status['trials'])} of {planned}" if isinstance(planned, int) else str(len(status["trials"])),
        f"{counts['done']} done · {counts['running']} running · {counts['pruned']} pruned · {counts['failed']} failed",
    )
    if best is None:
        tiles += site._stat("Chosen trial", "none yet")
    else:
        spread = best.get("seed_spread")
        detail = (
            f"seeds {sweep_charts.number(float(spread[0]))} to {sweep_charts.number(float(spread[1]))}"
            if isinstance(spread, list) and len(spread) == 2
            else ""
        )
        tiles += site._stat(
            "Chosen trial",
            f'trial <a href="trials.html#trial-{best["number"]}">{best["number"]}</a>, '
            f"score {_score_text(best.get('score'))}",
            escape(detail),
        )
    tiles += site._stat("Elapsed", _seconds(status.get("elapsed_seconds")))
    if _is_finished(status):
        tiles += site._stat("Status", "finished", f"<span data-when>{escape(f'ended {ended}')}</span>" if ended else "")
    else:
        tiles += site._stat("Left", _seconds(status.get("remaining_seconds")), "an estimate")
    raw_gpu = status.get("gpu")
    gpu: dict[str, Any] = raw_gpu if isinstance(raw_gpu, dict) else {}
    used, total = _num(gpu.get("memory_used_mb")), _num(gpu.get("memory_total_mb"))
    memory = "" if used is None or total is None else f"{used:.0f} of {total:.0f} MB"
    tiles += site._stat("GPU", escape(str(gpu.get("state", "unknown"))), escape(memory))
    stopped = status.get("stopped_because")
    note = (
        f'<p class="note smoke"><strong>Stopped:</strong> {escape(str(stopped))}. '
        "Run the same start command to continue.</p>"
        if stopped
        else ""
    )
    warning = alert(status)
    alerts = (
        f'<section class="alerts" aria-label="Alerts" role="list"><div class="alert" role="listitem">'
        f'<span class="ico">⚠ Search</span><div>{escape(warning)}</div></div></section>'
        if warning
        else ""
    )
    head = (
        f'<div class="page-head"><span class="eyebrow">Sweep</span><h1>{escape(str(status.get("stage", "")))}</h1>'
        '<p class="lede">Tuning one stage. Each trial is one setting run with '
        f"{_seeds_text(len(status.get('seeds') or []))}; "
        f"its score is the median over its seeds.</p>{note}</div>"
    )
    points = [(t["number"], float(t["score"])) for t in _finished(status)]
    chart = sweep_charts.best_over_trials(_best_title(points), points)
    return (
        head
        + f'<div class="stats">{tiles}</div>'
        + alerts
        + _choice_html(status)
        + f'<div class="charts wide">{chart}</div>'
    )


def _seeds_text(count: int) -> str:
    return f"{count} seed" if count == 1 else f"{count} seeds"


def _best_title(points: list[tuple[int, float]]) -> str:
    if not points:
        return "Best score over trials"
    first = max(s for _, s in points[: max(1, len(points) // 2)])
    last = max(s for _, s in points)
    verdict = "still rising" if last > first else "flat"
    return f"Best score over trials: {verdict} ({sweep_charts.number(last)} so far)"


def _setting_names(status: dict[str, Any]) -> list[str]:
    return sorted({k for t in status["trials"] for k in t["settings"]})


def _trials(folder: Path, status: dict[str, Any], seen: set[str]) -> str:
    names = _setting_names(status)
    head = "".join(
        f'<th><button type="button" class="sort" data-col="{i}">{escape(label)}</button></th>'
        for i, label in enumerate(
            [
                "",
                "Trial",
                "Status",
                "Score",
                "Seeds (mean ± spread)",
                "Time",
                *(f"{label} (last / worst)" for label in PPO_LABELS.values()),
                *names,
                "Why",
                "Run pages",
            ]
        )
        if label
    )
    rows = []
    for t in status["trials"]:
        n = t["number"]
        score = _num(t.get("score"))
        found = _spread(t)
        seconds = _num(t.get("seconds")) or 0.0
        cells = [
            f'<td><input type="checkbox" data-trial="{n}" aria-label="Compare trial {n}"></td>',
            f'<td data-v="{n}" id="trial-{n}">{n}</td>',
            f'<td data-v="{escape(str(t.get("status", "")))}">{escape(str(t.get("status", "")))}</td>',
            f'<td data-v="{"" if score is None else score}">{_score_text(score)}</td>',
            f'<td data-v="{"" if found is None else found[0]}">{escape(_spread_text(t))}</td>',
            f'<td data-v="{seconds}">{_seconds(seconds)}</td>',
        ]
        stats = t.get("ppo_stats") or {}
        for key in PPO_LABELS:
            pair = stats.get(key) if isinstance(stats, dict) else None
            last, worst = (_num(pair.get("last")), _num(pair.get("worst"))) if isinstance(pair, dict) else (None, None)
            text = "none yet" if last is None or worst is None else f"{_stat_text(last)} / {_stat_text(worst)}"
            cells.append(f'<td data-v="{"" if worst is None else worst}">{text}</td>')
        for name in names:
            present = name in t["settings"]
            value = t["settings"].get(name)
            number = _num(value)
            text = (
                ("off" if present else "")
                if value is None
                else sweep_charts.number(number)
                if number is not None
                else str(value)
            )
            cells.append(f'<td data-v="{"" if number is None else number}">{escape(text)}</td>')
        cells.append(f"<td>{escape(str(t.get('reason') or ''))}</td>")
        links = " ".join(
            f'<a href="{quote(_page_dir(n, seed))}/index.html">seed {seed}</a>'
            for seed, _ in _seed_dirs(folder, t)
            if _page_dir(n, seed) in seen
        )
        cells.append(f"<td>{links}</td>")
        rows.append(f'<tr data-trial="{n}">{"".join(cells)}</tr>')
    table = (
        '<div class="trial-scroll"><table class="data sortable" id="trial-table">'
        f"<thead><tr><th></th>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )
    return (
        '<div class="page-head"><span class="eyebrow">Trials</span><h1>Every trial</h1>'
        '<p class="lede">Click a column name to sort. Tick two or more trials and open the comparison. '
        "A seed link opens that run's own dashboard.</p></div>"
        '<p><a class="button" id="compare-link" href="compare.html">Compare the ticked trials</a></p>' + table
    )


def _charts(status: dict[str, Any]) -> str:
    done = _finished(status)
    chosen = _best(status)
    best = None if chosen is None else chosen["number"]
    parts = []
    names = _setting_names(status)
    for name in names:
        points = [(v, float(t["score"]), t["number"]) for t in done if (v := _num(t["settings"].get(name))) is not None]
        if points:
            parts.append(sweep_charts.score_against_setting(f"Score against {name}", name, points, best))
    raw = status.get("importance")
    importance: dict[str, Any] = raw if isinstance(raw, dict) else {}
    clean = {str(k): float(v) for k, v in importance.items() if base._is_number(v)}
    lead = ""
    if clean:
        top = max(clean.items(), key=lambda kv: (kv[1], kv[0]))
        lead = f"Parameter importance: {top[0]} matters most"
    else:
        lead = "Parameter importance"
    return (
        '<div class="page-head"><span class="eyebrow">Charts</span><h1>Which settings matter</h1>'
        '<p class="lede">Each dot is a finished trial; the ringed dot is the best. Importance is computed by Optuna '
        "(PED-ANOVA) and stored in the status file.</p></div>"
        f'<div class="charts wide">{sweep_charts.importance_bars(lead, clean)}</div>'
        f'<div class="charts" style="margin-top:1rem">{"".join(parts)}</div>'
    )


def _exam_numbers(run: Path, stage: str) -> tuple[dict[str, float], str | None, list[tuple[float, dict[str, float]]]]:
    """The last exam's hold-out policy numbers, the stage's main metric, and each exam's numbers by step."""
    exams = site._json(run / "exams.json", {})
    listed = exams.get("exams", []) if isinstance(exams, dict) else []
    listed = [e for e in listed if isinstance(e, dict) and base._is_number(e.get("step"))]
    mine = [e for e in listed if e.get("stage") in (None, stage)] or listed
    mine.sort(key=lambda e: e["step"])
    curriculum = site._json(run / "curriculum.json", {})
    key: str | None = None
    for decl in curriculum.get("stages", []) if isinstance(curriculum, dict) else []:
        if isinstance(decl, dict) and decl.get("name") == stage and decl.get("rules"):
            key = decl["rules"][0].get("metric")

    def numbers(exam: dict[str, Any]) -> dict[str, float]:
        policy = (exam.get("holdout") or {}).get("policy") or {}
        return {k: float(v) for k, v in policy.items() if base._is_number(v)}

    per_step = [(float(e["step"]), numbers(e)) for e in mine]
    return (per_step[-1][1] if per_step else {}), key if isinstance(key, str) else None, per_step


def _compare(folder: Path, status: dict[str, Any]) -> str:
    stage = str(status.get("stage", ""))
    trials = status["trials"]
    last: dict[int, dict[str, float]] = {}
    curve_rows: dict[int, list[list[tuple[float, dict[str, float]]]]] = {}
    key: str | None = None
    for t in trials:
        seeds = []
        curves = []
        for _, run in _seed_dirs(folder, t):
            final, main, per_step = _exam_numbers(run, stage)
            key = key or main
            if final:
                seeds.append(final)
            curves.append(per_step)
        names = sorted({k for s in seeds for k in s})
        last[t["number"]] = {k: statistics.fmean([s[k] for s in seeds if k in s]) for k in names}
        curve_rows[t["number"]] = curves
    metrics = sorted({k for v in last.values() for k in v})
    if key is None and metrics:
        key = metrics[0]
    series = []
    for t in trials:
        by_step: dict[float, list[float]] = {}
        for per_step in curve_rows[t["number"]]:
            for step, values in per_step:
                if key in values:
                    by_step.setdefault(step, []).append(values[key])
        series.append((t["number"], [(s, float(statistics.fmean(v))) for s, v in sorted(by_step.items())]))
    picks = "".join(
        f'<label class="pick"><input type="checkbox" data-trial="{t["number"]}"> trial {t["number"]}</label>'
        for t in trials
    )
    head = "".join(f'<th data-trial="{t["number"]}">trial {t["number"]}</th>' for t in trials)
    body = "".join(
        f"<tr><th>{escape(m)}</th>"
        + "".join(f'<td data-trial="{t["number"]}">{_metric_text(last[t["number"]], m)}</td>' for t in trials)
        + "</tr>"
        for m in metrics
    )
    settings = "".join(
        f"<tr><th>{escape(n)}</th>"
        + "".join(f'<td data-trial="{t["number"]}">{escape(_value_text(t["settings"].get(n)))}</td>' for t in trials)
        + "</tr>"
        for n in _setting_names(status)
    )
    score_row = (
        "<tr><th>score</th>"
        + "".join(f'<td data-trial="{t["number"]}">{_score_text(t.get("score"))}</td>' for t in trials)
        + "</tr>"
    )
    chart = sweep_charts.curves(f"Learning curves: {key or 'exam metric'} on the hold-out maps", series, key or "value")
    return (
        '<div class="page-head"><span class="eyebrow">Compare</span><h1>Trials side by side</h1>'
        '<p class="lede">Pick two or more trials. Exam numbers are the last exam on the hold-out maps, averaged '
        "over the trial's seeds. The curves are the same metric at each exam.</p></div>"
        f'<div class="picks" id="picks">{picks}</div>'
        f'<div class="charts wide" id="compare-chart">{chart}</div>'
        '<section class="section"><div class="section-head"><span class="qnum">EXAMS</span><h2>Exam results</h2></div>'
        f'<div class="scroll"><table class="data" id="compare-table"><thead><tr><th></th>{head}</tr></thead>'
        f"<tbody>{score_row}{body}{settings}</tbody></table></div></section>"
    )


def _metric_text(values: dict[str, float], name: str) -> str:
    return sweep_charts.number(values[name]) if name in values else ""


def _value_text(value: Any) -> str:
    number = _num(value)
    return "" if value is None else sweep_charts.number(number) if number is not None else str(value)


def pages(folder: Path, status: dict[str, Any], seen: set[str] | None = None, up: str | None = None) -> dict[str, str]:
    """The four sweep pages by file name. `seen` names the trial run pages that were built (page dirs)."""
    stage = str(status.get("stage", ""))
    built = {_page_dir(t["number"], s) for t in status["trials"] for s, _ in _seed_dirs(folder, t)}
    shown = built if seen is None else seen
    bodies = {
        "index.html": (
            "Overview",
            _overview(status, up, _ended_at(folder) if (folder / STATUS_NAME).is_file() else ""),
        ),
        "trials.html": ("Trials", _trials(folder, status, shown)),
        "charts.html": ("Charts", _charts(status)),
        "compare.html": ("Compare", _compare(folder, status)),
    }
    return {
        name: _shell(f"{title} · sweep {stage}", name, body, stage, up)
        for name, (title, body) in sorted(bodies.items())
    }


def _revision_of(folder: Path) -> str:
    return hashlib.sha256(
        b"".join(
            f"{p.name}:{s.st_size}:{s.st_mtime_ns};".encode()
            for p in (folder / "exams.json", folder / "metrics.jsonl", folder / "stages.json")
            if p.is_file()
            for s in (p.stat(),)
        )
    ).hexdigest()


def write_sweep_site(
    folder: Path,
    out: Path,
    up: str | None = None,
    cache: dict[Path, str] | None = None,
) -> list[Path]:
    """Write the sweep pages and every seed run's site below them into `out`; return the files written, sorted.

    `up` is the link to a page that lists all runs. `cache` maps a written run site to the revision of its
    folder; a run site whose folder did not change is not built again (the live server keeps one).
    """
    status = read_status(folder)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    seen: set[str] = set()
    for t in status["trials"]:
        for seed, run in _seed_dirs(folder, t):
            page_dir = _page_dir(t["number"], seed)
            target = out / page_dir
            revision = _revision_of(run)
            if cache is not None and cache.get(target) == revision and target.is_dir():
                seen.add(page_dir)
                continue
            try:
                written += site.write_site(
                    run, target, crumb=("../../index.html", f"Sweep {status.get('stage', '')}, trial {t['number']}")
                )
            except (base.DashboardError, OSError):
                continue  # a run folder the trainer is still writing; the next build picks it up
            seen.add(page_dir)
            if cache is not None:
                cache[target] = revision
    for name, text in pages(folder, status, seen, up).items():
        (out / name).write_text(text, encoding="utf-8")
        written.append(out / name)
    for asset in ASSETS:
        (out / asset).write_text((_TEMPLATES / asset).read_text(encoding="utf-8"), encoding="utf-8")
        written.append(out / asset)
    written.extend(write_icons(out))
    return sorted(written)


def _children(folder: Path) -> list[tuple[str, str, Path]]:
    found = []
    for child in sorted(folder.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or not SAFE_NAME.fullmatch(child.name):
            continue
        if is_sweep(child):
            found.append(("sweep", child.name, child))
        elif is_run(child):
            found.append(("run", child.name, child))
    return found


def is_root(folder: Path) -> bool:
    """A folder that is neither a sweep nor a run but holds sweeps or runs."""
    return folder.is_dir() and not is_sweep(folder) and not is_run(folder) and bool(_children(folder))


def _root_page(rows: list[tuple[str, str, str]]) -> str:
    body = "".join(
        f'<tr><td><a href="{quote(name)}/index.html">{escape(name)}</a></td><td>{kind}</td>'
        f"<td>{escape(detail)}</td></tr>"
        for kind, name, detail in rows
    )
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1"><title>All runs</title>'
        f"{ICON_LINKS}{site.THEME_SCRIPT}"
        '<link rel="stylesheet" href="site.css"></head><body>'
        '<header class="top"><span class="brand">Training</span><nav><a href="index.html" aria-current="page">'
        'Sweeps and runs</a></nav><button class="theme-toggle" type="button">Theme: auto</button></header>'
        '<main><div class="page-head"><span class="eyebrow">Top level</span><h1>Sweeps and runs</h1></div>'
        f'<div class="scroll"><table class="data"><tr><th>Name</th><th>Kind</th><th>State</th></tr>{body}</table></div>'
        '</main><script src="site.js"></script></body></html>\n'
    )


def _core_detail(folder: Path) -> str:
    return "; ".join(
        f"{s.name}: {s.state}" + ("" if s.step is None else f", step {s.step}")
        for s in core_run.stages(folder, time.time())
    )


def write_root_site(folder: Path, out: Path, cache: dict[Path, str] | None = None) -> list[Path]:
    """Write the top page and one site for each sweep and each standalone run below `folder`."""
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    rows = []
    for kind, name, child in _children(folder):
        target = out / name
        if kind == "sweep":
            status = read_status(child)
            counts = _counts(status)
            detail = f"{status.get('stage', '')}: {counts['done']} done, {counts['running']} running"
            written += write_sweep_site(child, target, up="../index.html", cache=cache)
        else:
            detail = _core_detail(child) if core_run.is_core_run(child) else ""
            written += site.write_site(child, target, crumb=("../index.html", "All runs"))
        rows.append((kind, name, detail))
    (out / "index.html").write_text(_root_page(rows), encoding="utf-8")
    written.append(out / "index.html")
    (out / "site.css").write_text((_TEMPLATES / "site.css").read_text(encoding="utf-8"), encoding="utf-8")
    (out / "site.js").write_text((_TEMPLATES / "site.js").read_text(encoding="utf-8"), encoding="utf-8")
    return sorted([*written, out / "site.css", out / "site.js", *write_icons(out)])


def write(folder: Path, out: Path, cache: dict[Path, str] | None = None) -> list[Path]:
    """The site of a sweep folder, or of a folder of sweeps and runs."""
    if is_sweep(folder):
        return write_sweep_site(folder, out, cache=cache)
    if not is_root(folder):
        raise base.DashboardError(f"{folder} is neither a sweep folder nor a folder of sweeps and runs")
    return write_root_site(folder, out, cache)


# -- the live server


def _folder_revision(folder: Path) -> str:
    parts = []
    for path in sorted(folder.rglob("status.json")):
        parts.append(f"{path}:{path.stat().st_mtime_ns}")
    for path in sorted([*folder.glob("**/exams.json"), *folder.glob("**/metrics.jsonl")]):
        stat = path.stat()
        parts.append(f"{path}:{stat.st_size}:{stat.st_mtime_ns}")
    # A core run also shows its other files and its checkpoints, and a stale heartbeat changes its state.
    for run in [folder, *sorted(p for p in folder.iterdir() if p.is_dir())]:
        if not core_run.is_core_run(run):
            continue
        for name in ("run.json", "stages.json", "heartbeat.json"):
            stat = (run / name).stat() if (run / name).is_file() else None
            parts.append(f"{run / name}:{stat and (stat.st_size, stat.st_mtime_ns)}")
        states = [s.state for s in core_run.stages(run, time.time())]
        parts.append(f"{run}:{states}:{core_run.checkpoints(run)}")
    return hashlib.sha256(";".join(parts).encode()).hexdigest()


class SweepServer(ThreadingHTTPServer):
    """Serves the built sweep site on 127.0.0.1 (or `host`), rebuilt in the background when the folder changes.

    The site is rebuilt into a new folder under a temporary one and swapped in, so a request reads a whole
    build. Only GET and HEAD are answered, and a request is answered only when `hosts` allows its Host header
    (by default the loopback address, `localhost` or `host`). `/api/revision` tells `sweep.js` when to reload.
    """

    daemon_threads = True

    def __init__(
        self, folder: Path, port: int, host: str = "127.0.0.1", interval: float = 2.0, hosts: HostRule | None = None
    ) -> None:
        self.hosts = hosts if hosts is not None else HostRule(host)
        self.folder = folder
        self.interval = interval
        self.temporary = Path(tempfile.mkdtemp(prefix="sweep-site-"))
        self.cache: dict[Path, str] = {}
        self.revision = ""
        self.current = self.temporary / "build-0"
        self.error: str | None = None
        self.builds = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.refresh()
        super().__init__((host, port), _SweepHandler)

    def refresh(self) -> None:
        try:
            revision = _folder_revision(self.folder)
            if revision == self.revision and self.builds:
                return
            self.builds += 1
            # a run site is kept between builds, so the new folder starts from a copy of the last one
            target = self.temporary / f"build-{self.builds}"
            if self.builds > 1 and self.current.is_dir():
                shutil.copytree(self.current, target)
                self.cache = {target / p.relative_to(self.current): r for p, r in self.cache.items()}
            write(self.folder, target, self.cache)
            for script in target.rglob("sweep.js"):  # only a served site has a revision to poll
                script.write_text(script.read_text(encoding="utf-8").replace("var LIVE = false;", "var LIVE = true;"))
            previous, self.current = self.current, target
            self.revision, self.error = revision, None
            shutil.rmtree(previous, ignore_errors=True)
        except (base.DashboardError, OSError) as error:
            self.error = str(error)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.refresh()

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        self._thread.start()
        try:
            super().serve_forever(poll_interval)
        finally:
            self._stop.set()
            self._thread.join()
            shutil.rmtree(self.temporary, ignore_errors=True)


class _SweepHandler(SimpleHTTPRequestHandler):
    server: SweepServer  # ty: ignore[incompatible-mutable-override]

    def __init__(self, request: Any, client_address: Any, server: SweepServer) -> None:
        super().__init__(request, client_address, server, directory=str(server.current))

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def list_directory(self, path: Any) -> Any:
        self.send_error(HTTPStatus.NOT_FOUND)
        return None

    def do_GET(self) -> None:
        if not self.server.hosts.allows(self.headers.get("Host")):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if self.path.split("?")[0] == "/api/revision":
            body = json.dumps({"revision": self.server.revision}).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        self.do_GET()


def serve(
    folder: Path,
    port: int,
    announce: Callable[[str], None],
    host: str = "127.0.0.1",
    hosts: HostRule | None = None,
) -> None:
    """Serve the sweep site until Ctrl-C."""
    if not folder.is_dir():
        raise base.DashboardError(f"{folder} is not a folder")
    server = SweepServer(folder, port, host, hosts=hosts)
    announce(f"http://{host}:{server.server_address[1]}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
