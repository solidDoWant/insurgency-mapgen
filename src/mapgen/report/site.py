"""The training dashboard as a static site: one page per question, drawn from a run folder.

Pages: `index.html` (the curriculum timeline and alerts), `stage-<name>.html` (one stage: its declared metrics
against its pass rule), `checkpoints.html` (the checkpoint explorer), `episode-<step>-<k>.html` (the replay
inspector mock-up) and `run.html` (config, commit, device, rate history, resume command), with `site.css` and
`site.js`. No server, no CDN and no network: plain JavaScript only drives the explorer, and the charts are
inline SVG. Every text from the run folder is escaped. The same folder gives the same bytes.

The stages and their metrics come from `curriculum.json` of the run folder (the trainer writes it from
`mapgen.sim.curriculum`), or from that module when the file is missing. `stages.json` holds each stage's
state, start, duration, passing checkpoint and margin; a stage not listed there has not started.
`exams.json` entries may carry `stage`, `elo` and `skills` (results by skill setting). See
`docs/dev/sim-dashboard.md` for the folder layout.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import statistics
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

from mapgen.report import dashboard as base
from mapgen.report import player
from mapgen.report.episode_schema import EpisodeSchemaError, validate_full, validate_light
from mapgen.report.site_charts import HLine, Series, bar_chart, line_chart, number
from mapgen.report.site_observations import observations_section
from mapgen.sim.curriculum import CURRICULUM, INSPECTOR_FIELDS, curriculum_json
from mapgen.sim.curriculum_trainer import best_exam
from mapgen.sim.metric_help import ARROW, help_for

STATES: Final = ("not started", "training", "exam pending", "passed", "failed", "capped")
STATE_MARK: Final = {
    "passed": "✔ passed",
    "failed": "✘ failed",
    "capped": "◼ capped",
    "training": "▶ training",
    "exam pending": "… exam pending",
    "not started": "○ not started",
}
REGRESSION_DROP: Final = 0.05  # a checkpoint whose main metric is worse than the previous one by this share
STALL_POINTS: Final = 3  # a metric with this many equal last values has stalled
WEAK_SHARE: Final = 0.8  # a skill setting under this share of the best one is weak
LEVEL_NAMES: Final = {0: "Level 0: movement and aim", 1: "Level 1: skills", 2: "Level 2: commander"}


DOWNTIME_FACTOR: Final = 5.0  # a log interval this many times longer than the usual one is a stop, not slow work
RATE_WINDOW: Final = 20


def timing(folder: Path) -> dict[int, float]:
    """Wall-clock time of each logged step, from `timing.jsonl` (a half-written last line is skipped)."""
    path = folder / "timing.jsonl"
    found: dict[int, float] = {}
    if not path.is_file():
        return found
    for line in base._read_text(path).splitlines():
        try:
            row = json.loads(line)
            if base._is_number(row["step"]) and base._is_number(row["time"]):
                found[int(row["step"])] = float(row["time"])
        except (ValueError, KeyError, TypeError):
            continue
    return found


def intervals(rows: list[dict[str, Any]], timing: dict[int, float]) -> list[tuple[float, float, float, float]]:
    """(step, steps, seconds, episodes) between consecutive timed log lines, without the stops."""
    timed = [r for r in rows if int(r["step"]) in timing]
    spans = []
    for a, b in itertools.pairwise(timed):
        seconds = timing[int(b["step"])] - timing[int(a["step"])]
        steps = float(b["step"]) - float(a["step"])
        if seconds > 0 and steps > 0:
            episodes = float(b.get("episodes", 0) or 0) - float(a.get("episodes", 0) or 0)
            spans.append((float(b["step"]), steps, seconds, max(episodes, 0.0)))
    if not spans:
        return []
    usual = statistics.median(s[2] / s[1] for s in spans)
    return [s for s in spans if s[2] / s[1] <= DOWNTIME_FACTOR * usual]


@dataclass(frozen=True)
class Run:
    folder: Path
    out: Path
    config: dict[str, Any]
    stages: list[dict[str, Any]]
    status: dict[str, Any]
    rows: list[dict[str, Any]]
    exams: list[dict[str, Any]]
    info: dict[str, Any]
    checkpoints: frozenset[int]
    replay_steps: frozenset[int]  # checkpoints with a usable trajectory file
    lights: dict[int, list[str]]  # light record names of each checkpoint, sorted


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "stage"


def _json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(base._read_text(path))
    except (ValueError, UnicodeDecodeError) as error:
        raise base.DashboardError(f"{path}: {error}") from error


_LIGHT_NAME: Final = re.compile(r"step-(\d+)\.episode-([A-Za-z0-9_-]+)\.light\.json$")


def _light_records(folder: Path) -> dict[int, list[str]]:
    """The light record file names of each checkpoint, from one listing of the replay folder."""
    found: dict[int, list[str]] = {}
    replays = folder / "replays"
    if replays.is_dir():
        for name in sorted((p.name for p in replays.iterdir()), key=base.natural_key):
            if m := _LIGHT_NAME.match(name):
                found.setdefault(int(m.group(1)), []).append(name)
    return found


def _load(folder: Path, out: Path, live: bool = False) -> Run:
    if not folder.is_dir():
        raise base.DashboardError(f"{folder} is not a folder")
    curriculum = _json(folder / "curriculum.json", curriculum_json(CURRICULUM))
    stages = curriculum.get("stages") if isinstance(curriculum, dict) else None
    if not isinstance(stages, list) or not all(isinstance(s, dict) and isinstance(s.get("name"), str) for s in stages):
        raise base.DashboardError(f"{folder / 'curriculum.json'} must hold a `stages` list of named objects")
    status = _json(folder / "stages.json", {})
    exams_doc = _json(folder / "exams.json", {})
    exams = exams_doc.get("exams", []) if isinstance(exams_doc, dict) else []
    if not isinstance(exams, list) or not all(isinstance(e, dict) and base._is_number(e.get("step")) for e in exams):
        raise base.DashboardError("exams.json must hold an `exams` list of objects with a numeric step")
    info = _json(folder / "run.json", {})
    found = (
        frozenset(
            int(m.group(1)) for p in (folder / "checkpoints").glob("step-*") if (m := re.match(r"step-(\d+)", p.name))
        )
        if (folder / "checkpoints").is_dir()
        else frozenset()
    )
    return Run(
        folder,
        out,
        base._read_config(folder),
        stages,
        status if isinstance(status, dict) else {},
        base._read_metrics(folder, partial_tail=live),
        sorted(exams, key=lambda e: e["step"]),
        info if isinstance(info, dict) else {},
        found,
        frozenset(player.replay_steps(folder)),
        _light_records(folder),
    )


def is_smoke(run: Run) -> bool:
    """A run that lets a capped stage hand on its checkpoint checks the plumbing, not the exams."""
    return run.config.get("continue_after_cap") is True


def _state(run: Run, name: str) -> dict[str, Any]:
    stages = run.status.get("stages", {})
    entry = stages.get(name) if isinstance(stages, dict) else None
    if not isinstance(entry, dict):
        return {"state": "not started"}
    if entry.get("state") == "failed" and entry.get("capped") and is_smoke(run):
        return {**entry, "state": "capped"}
    return entry


def _score(exam: dict[str, Any], split: str, who: str, key: str) -> float | None:
    value = (exam.get(split) or {}).get(who, {}).get(key)
    return float(value) if base._is_number(value) else None


def _exams_of(run: Run, name: str) -> list[dict[str, Any]]:
    return [e for e in run.exams if e.get("stage") == name]


def _check(decl: dict[str, Any], exam: dict[str, Any], warm: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Each rule of the stage against one exam: values, the achieved margin and whether it holds."""
    better = {m["key"]: m["better"] for m in decl["metrics"]}
    results = []
    for rule in decl["rules"]:
        key, split = rule["metric"], rule["split"]
        count_key = rule.get("count_key")
        if count_key is not None and not (_score(exam, split, "policy", count_key) or 0) > 0:
            results.append({"rule": rule, "got": None, "ref": None, "achieved": None, "ok": True, "not_measured": key})
            continue
        got = _score(exam, split, "policy", key)
        if rule["reference"] == "scripted":
            ref = _score(exam, split, "scripted", key)
        elif rule["reference"] == "warm_start":
            ref = _score(warm, split, "policy", key) if warm is not None else None
        else:
            ref = 0.0
        if got is None or ref is None:
            results.append({"rule": rule, "got": got, "ref": ref, "achieved": None, "ok": False})
            continue
        sign = 1.0 if better[key] == "higher" else -1.0
        achieved = sign * (got - ref)
        needed = sign * rule["margin"] if rule["reference"] == "value" else rule["margin"]
        if rule["reference"] == "value":
            achieved, needed = sign * got, sign * rule["margin"]
        results.append(
            {
                "rule": rule,
                "got": got,
                "ref": ref,
                "achieved": achieved - needed,
                "ok": achieved >= needed - 1e-9,
                "needed": needed,
            }
        )
    return results


@dataclass(frozen=True)
class Regression:
    """A metric of a stage that is worse at one exam than at the best earlier exam of the same stage."""

    stage: str
    key: str
    label: str
    better: str
    step: int
    value: float
    best: float
    best_step: int

    @property
    def text(self) -> str:
        arrow = ARROW[self.better]
        return (
            f"{self.label} is {number(self.value)} at step {self.step}, {number(abs(self.value - self.best))} "
            f"{'below' if self.better == 'higher' else 'above'} the best checkpoint "
            f"(step {self.best_step}, {number(self.best)}); better {arrow}"
        )


def regressions_of(series: list[tuple[int, float]], better: str) -> list[tuple[int, float, int, float]]:
    """(step, value, best step, best value) for each point worse than the best earlier point by more than
    `REGRESSION_DROP` of it. Worse is lower for a higher-is-better metric and higher for a lower-is-better one."""
    sign = 1.0 if better == "higher" else -1.0
    found = []
    best: tuple[int, float] | None = None
    for step, value in series:
        if best is not None and sign * (best[1] - value) > REGRESSION_DROP * max(abs(best[1]), 1e-9):
            found.append((step, value, best[0], best[1]))
        if best is None or sign * (value - best[1]) > 0:
            best = (step, value)
    return found


def _regressions(run: Run) -> list[Regression]:
    """Every regression, per stage and per metric, on the training exam of the policy."""
    found: list[Regression] = []
    for decl in run.stages:
        exams = _exams_of(run, decl["name"])
        for metric in decl["metrics"]:
            points = [
                (int(e["step"]), v) for e in exams if (v := _score(e, "training", "policy", metric["key"])) is not None
            ]
            help_ = help_for(metric["key"])
            label = help_.variant_label if help_ else str(metric["label"])
            for step, value, best_step, best in regressions_of(points, metric["better"]):
                found.append(
                    Regression(decl["name"], metric["key"], label, metric["better"], step, value, best, best_step)
                )
    return found


def _marks(run: Run, stage: str, key: str) -> list[Regression]:
    return [r for r in _regressions(run) if r.stage == stage and r.key == key]


def _bad(marks: list[Regression]) -> tuple[tuple[float, str], ...]:
    return tuple((float(r.step), r.text) for r in marks)


def _stalled(run: Run, stage: str) -> list[str]:
    rows = [r for r in run.rows if r.get("stage") == stage][-STALL_POINTS:]
    if len(rows) < STALL_POINTS:
        return []
    keys = sorted({k for r in rows for k, v in r.items() if k not in base._SPECIAL_METRICS and base._is_number(v)})
    return [k for k in keys if all(base._is_number(r.get(k)) for r in rows) and len({r[k] for r in rows}) == 1]


def stage_title(name: str) -> str:
    """A stage's id as a title: `level0-1-movement` is "Movement"."""
    words = re.sub(r"^level\d+-(\d+-)?", "", name).replace("-", " ")
    return words[:1].upper() + words[1:] if words else name


def _link(target: Path, run: Run) -> str:
    return quote(Path(os.path.relpath(target, run.out)).as_posix())


NAV: Final = (("index.html", "Overview"), ("checkpoints.html", "Checkpoints"), ("run.html", "Run info"))


THEME_SCRIPT: Final = (
    '<script>try{var t=localStorage.getItem("theme");if(t)document.documentElement.setAttribute("data-theme",t)}'
    "catch(e){}</script>"
)


def _page(run: Run, title: str, active: str, body: str) -> str:
    nav = "".join(
        f'<a href="{href}"{' aria-current="page"' if href == active else ""}>{label}</a>' for href, label in NAV
    )
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(title)}</title>{THEME_SCRIPT}<link rel="stylesheet" href="site.css"></head><body>'
        f'<header class="top"><span class="brand">{escape(str(run.config.get("name", run.folder.resolve().name)))}'
        f'</span><nav>{nav}</nav><button class="theme-toggle" type="button">Theme: auto</button></header>'
        f"<main>{body}</main>"
        '<script src="site.js"></script></body></html>\n'
    )


def _section(tag: str, title: str, inner: str) -> str:
    return (
        f'<section class="section"><div class="section-head"><span class="qnum">{escape(tag)}</span>'
        f"<h2>{escape(title)}</h2></div>{inner}</section>"
    )


def _badge(state: str) -> str:
    kind = "pending" if state == "exam pending" else slug(state)
    return f'<span class="badge {kind}">{STATE_MARK[state]}</span>'


def _stat(label: str, value: str, detail: str = "", cls: str = "") -> str:
    more = f'<div class="d">{detail}</div>' if detail else ""
    return f'<div class="stat {cls}"><div class="k">{escape(label)}</div><div class="v">{value}</div>{more}</div>'


NODE: Final = {"passed": "✔", "failed": "✘", "capped": "-", "training": "▶", "exam pending": "◷", "not started": ""}
TRACK_CLASS: Final = {
    "passed": "is-passed",
    "failed": "is-failed",
    "capped": "is-capped",
    "training": "is-current",
    "exam pending": "is-pending",
    "not started": "is-upcoming",
}


def _timeline(run: Run) -> str:
    parts = []
    for level in sorted({int(s.get("level", 0)) for s in run.stages}):
        cards = []
        for number_, decl in enumerate(run.stages, 1):
            if int(decl.get("level", 0)) != level:
                continue
            st = _state(run, decl["name"])
            state = st.get("state", "not started") if st.get("state") in STATES else "not started"
            facts = []
            if st.get("started"):
                facts.append(("Started:", escape(str(st["started"])), " wide"))
            if base._is_number(st.get("duration_seconds")):
                facts.append(("Took:", _duration(float(st["duration_seconds"])), ""))
            if base._is_number(st.get("checkpoint")):
                facts.append(("Exam checkpoint:", f"step {int(st['checkpoint'])}", ""))
            if base._is_number(st.get("margin")):
                margin = float(st["margin"])
                chip = f'<span class="margin-chip {"ok" if margin >= 0 else "no"}">{margin:+.2f}</span>'
                facts.append(("Pass margin:", chip, ""))
            listing = "".join(
                f"<div{' class=wide' if wide else ''}><dt>{label}</dt><dd>{value}</dd></div>"
                for label, value, wide in facts
            )
            facts_html = (
                f'<dl class="facts">{listing}</dl>'
                if listing
                else '<div class="muted small">Waiting for the stages before it.</div>'
            )
            cards.append(
                f'<li class="tstage {TRACK_CLASS[state]}"><div class="rail"><span class="node" aria-hidden="true">'
                f'{NODE[state]}</span></div><div class="tcard"><div class="tcard-top">'
                f'<span class="eyebrow">Stage {number_}</span></div>'
                f'<a class="tname" href="stage-{slug(decl["name"])}.html" title="{escape(decl["name"], quote=True)}">'
                f"{escape(stage_title(decl['name']))}</a>"
                f"{_badge(state)}{facts_html}</div></li>"
            )
        title = escape(LEVEL_NAMES.get(level, f"Level {level}"))
        parts.append(
            f'<div class="track-level" style="--cards:{len(cards)}"><header><span class="lvl-num">L{level}</span>'
            f'<h3 class="lvl-name">{title}</h3></header><ol class="track-stages">{"".join(cards)}</ol></div>'
        )
    return f'<section class="track" aria-label="Curriculum by level">{"".join(parts)}</section>'


def _duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def _trend(values: list[float], better: str) -> str:
    if len(values) < 4:
        return "has too few points yet"
    sign = 1.0 if better == "higher" else -1.0
    tail = values[-max(2, len(values) // 4) :]
    span = (max(values) - min(values)) or 1.0
    if span < REGRESSION_DROP * max(abs(v) for v in values):  # inside the noise of the exam: not a trend
        return "has levelled off"
    change = sign * (tail[-1] - tail[0]) / span
    if change > 0.02:
        return "is still improving"
    if change < -0.02:
        return "is getting worse"
    return "has levelled off"


def _delta(values: list[float], step_before: float | None) -> str:
    change = values[-1] - values[-2]
    cls = "up" if change >= 0 else "down"
    return f'<span class="{cls}">{number(abs(change))}</span> since step {number(step_before or 0)}'


def _progress(run: Run, current: str) -> tuple[float | None, float | None]:
    """(seconds left for the current stage, episodes per minute) from `timing.jsonl` and the logged rows."""
    spans = intervals(run.rows, timing(run.folder))
    recent = spans[-RATE_WINDOW:]
    if not recent:
        return None, None
    stages = run.status.get("stages", {})
    names = [d["name"] for d in run.stages]
    previous = stages.get(names[names.index(current) - 1]) if names.index(current) > 0 else None
    entry = stages.get(current, {})
    if isinstance(previous, dict) and previous.get("checkpoints"):
        began = int(previous["checkpoints"][-1])
    else:
        began = int(entry.get("starts_from_checkpoint") or 0) if isinstance(entry, dict) else 0
    cap = next(int(d["step_cap"]) for d in run.stages if d["name"] == current)
    step = float(run.rows[-1]["step"])
    steps_per_second = sum(s[1] for s in recent) / sum(s[2] for s in recent)
    left = began + cap - step
    eta = left / steps_per_second if left > 0 else None
    episodes = sum(s[3] for s in recent)
    rate = episodes / sum(s[2] for s in recent) * 60 if episodes > 0 else None
    return eta, rate


def overview(run: Run) -> str:
    current = run.status.get("current")
    names = [s["name"] for s in run.stages]
    where = ""
    stats = ""
    unbuilt = run.status.get("stopped_unbuilt")
    notes = ""
    if is_smoke(run):
        notes += (
            '<p class="note smoke"><strong>Smoke run.</strong> Stages stop at their step cap to check the plumbing, '
            "so a capped stage was not trained to a result. It is not an exam failure.</p>"
        )
    if unbuilt in names:
        unbuilt_level = next(int(s.get("level", 0)) for s in run.stages if s["name"] == unbuilt)
        where = f"Stopped: level {unbuilt_level} not built yet (no environment for {escape(str(unbuilt))})"
        stats = _stat("Stopped", f"level {unbuilt_level} not built yet", escape(str(unbuilt)), "now")
    elif current in names:
        where = (
            f"Stage {names.index(current) + 1} of {len(names)}: {escape(stage_title(str(current)))}"
            f" · step {int(run.status.get('step', 0))}"
        )
        stats = _stat(
            "Stage", f"{names.index(current) + 1} of {len(names)}", escape(stage_title(str(current))), "now"
        ) + _stat("Step", str(int(run.status.get("step", 0))))
        eta, rate = _progress(run, str(current)) if run.rows else (None, None)
        if base._is_number(run.status.get("eta_seconds")):
            eta = float(run.status["eta_seconds"])
        if eta is not None:
            left = _duration(eta)
            where += f" · about {left} left for this stage"
            stats += _stat("Left for this stage", f"≈ {left}")
        if rate is not None:
            stats += _stat("Rate", f"{rate:.0f} episodes per minute")
    alerts = []
    for reg in _regressions(run):
        alerts.append(
            f'<div class="alert bad" role="listitem"><span class="ico">✘ Regression</span><div>'
            f"Regression at step {reg.step}: {escape(reg.text)}. "
            f'<a href="checkpoints.html#ckpt-{reg.step}">See the checkpoint</a>{_watch(run, reg.step)}.</div></div>'
        )
    if current in names:
        for key in _stalled(run, str(current)):
            alerts.append(
                f'<div class="alert" role="listitem"><span class="ico">⚠ Stalled</span><div>Stalled metric: '
                f"<code>{escape(key)}</code> has not changed for the last {STALL_POINTS} points.</div></div>"
            )
    elo = [(float(e["step"]), float(e["elo"])) for e in run.exams if base._is_number(e.get("elo"))]
    chart = ""
    if len(elo) >= 2:
        verdict = "up" if elo[-1][1] > elo[0][1] else "not up"
        stats += _stat("Elo", number(elo[-1][1]), _delta([p[1] for p in elo], elo[-2][0]))
        chart = line_chart(
            f"Elo is {verdict}: {number(elo[0][1])} to {number(elo[-1][1])}",
            [Series("train", tuple(elo))],
            [],
        )
    return _page(
        run,
        "Overview",
        "index.html",
        '<div class="page-head"><span class="eyebrow">Overview</span><h1>Curriculum</h1>'
        f'<p class="lede">{where}</p>{notes}</div>'
        + (f'<div class="stats">{stats}</div>' if stats else "")
        + (f'<div class="alerts" role="list">{"".join(alerts)}</div>' if alerts else "")
        + _timeline(run)
        + (
            _section(
                "RATING",
                "Rating",
                '<p class="muted">Elo of the policy at each exam: a rating from games against earlier checkpoints. '
                f'It should go up.</p><div class="charts wide">{chart}</div>',
            )
            if chart
            else ""
        ),
    )


MARGIN_FULL: Final = 0.6  # a margin bar is full at this share of the pass threshold


def _margin_width(check: dict[str, Any]) -> float:
    """The bar length 0..1: the margin as a share of the pass threshold, full at `MARGIN_FULL`."""
    if check["achieved"] is None:
        return 0.0
    rule = check["rule"]
    threshold = abs(float(rule["margin"]))
    if threshold == 0:
        return 0.0 if check["achieved"] == 0 else 1.0
    return round(min(1.0, abs(float(check["achieved"])) / threshold / MARGIN_FULL), 3)


def _judged_exam(decl: dict[str, Any], exams: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The checkpoint the trainer judges the stage on (its own ranking code) and the stage's rules as the code has them.

    A run folder written by older code may lack a rule's `count_key`; the rules of the code's stage are used then, so
    the page agrees with what the trainer decides today.
    """
    code = next((s for s in CURRICULUM if s.name == decl["name"]), None)
    if code is None:
        return exams[-1], decl
    best = best_exam(code, exams)
    return (best if best is not None else exams[-1]), {**decl, "rules": code.as_json()["rules"]}


def _rules_table(checks: list[dict[str, Any]], step: int) -> str:
    holds = sum(1 for c in checks if c["ok"])
    rows = []
    for c in checks:
        if c.get("not_measured"):
            rows.append(
                f'<tr><td class="rule">{escape(c["rule"]["text"])}</td><td class="num"></td><td class="num"></td>'
                '<td class="mcell"></td><td><span class="pill">'
                f"not measured: {escape(c['not_measured'])}</span></td></tr>"
            )
            continue
        # A rule against a fixed value has no reference measurement: its reference is the value itself.
        ref = c["rule"]["margin"] if c["rule"]["reference"] == "value" else c["ref"]
        achieved = "" if c["achieved"] is None else f"{c['achieved']:+.3f}"
        width = _margin_width(c)
        rows.append(
            f'<tr><td class="rule">{escape(c["rule"]["text"])}</td>'
            f'<td class="num" data-label="Policy">{"" if c["got"] is None else number(c["got"])}</td>'
            f'<td class="num" data-label="Reference">{"" if ref is None else number(ref)}</td>'
            f'<td class="mcell"><div class="mwrap"><span class="mbar {"pos" if c["ok"] else "neg"}" '
            f'style="--w:{width:g}" aria-hidden="true"><i></i></span>'
            f'<span class="mval {"ok" if c["ok"] else "no"}">{achieved}</span></div></td>'
            f'<td><span class="pill {"ok" if c["ok"] else "no"}">{"✔ holds" if c["ok"] else "✘ fails"}</span></td></tr>'
        )
    return (
        f'<div class="panel"><div class="verdict"><span class="score {"ok" if holds == len(checks) else "no"}">'
        f"{holds} of {len(checks)}</span><span>rules hold.</span>"
        f'<span class="muted">Pass rule: every line below must hold on the best checkpoint (step {step}).</span></div>'
        '<div class="table-wrap"><table class="rules"><thead><tr><th>Rule</th><th class="num">Policy</th>'
        '<th class="num">Reference</th><th>Margin</th><th>Verdict</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        '<p class="scale-note">Margin bar: centred on zero (just passing); red to the left fails, green to the '
        "right holds. Bar length is the margin as a share of the pass threshold, full at ±60%.</p></div>"
    )


def _strip_of_stages(run: Run, current: str) -> str:
    items = []
    for number_, decl in enumerate(run.stages, 1):
        st = _state(run, decl["name"])
        state = st.get("state", "not started") if st.get("state") in STATES else "not started"
        kind = "pending" if state == "exam pending" else slug(state)
        aria = ' aria-current="page"' if decl["name"] == current else ""
        sep = '<li class="sep" aria-hidden="true"></li>' if number_ > 1 else ""
        items.append(
            f'{sep}<li class="{kind}"><a href="stage-{slug(decl["name"])}.html"{aria} title="{STATE_MARK[state]}">'
            f'<span class="dot"></span>{number_} · {escape(stage_title(decl["name"]))}</a></li>'
        )
    return f'<ol class="strip" aria-label="All stages">{"".join(items)}</ol>'


def _kpis(metrics: dict[str, dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    tiles = []
    for key, metric in metrics.items():
        points = [(float(r["step"]), float(r[key])) for r in rows if base._is_number(r.get(key))]
        if not points:
            continue
        detail = _trend([p[1] for p in points], metric["better"])
        if len(points) >= 2:
            detail = f"{_delta([p[1] for p in points], points[-2][0])} · {detail}"
        tiles.append(_stat(metric["label"], number(points[-1][1]), detail))
    return f'<div class="stats kpis">{"".join(tiles)}</div>' if tiles else ""


def _no_training_reason(run: Run, state: str, rows: list[dict[str, Any]]) -> str:
    """Why a training curve of a stage has no points."""
    if state == "not started":
        return "stage not started"
    if not run.rows:
        return "no training metrics: this run writes no metrics.jsonl"
    if not rows:
        return "no training metrics for this stage: metrics.jsonl has no row with this stage's name"
    return "no training metrics for this metric: no row of this stage holds it"


def _no_exam_reason(run: Run, name: str, state: str) -> str:
    """Why a stage has no exam to show."""
    if run.exams:
        return f"no exam for this stage yet: exams.json holds {len(run.exams)} exam(s), none for {name}"
    if state == "not started":
        return "stage not started"
    return "no exam for this stage yet: exams.json holds no exam"


def _empty_group(items: list[tuple[str, str]]) -> str:
    """The boxes with nothing to draw, folded into one list that says why each is empty."""
    if not items:
        return ""
    lines = "".join(f"<li><strong>{escape(label)}</strong>: {escape(why)}</li>" for label, why in items)
    return (
        f'<details class="empty-group"><summary>{len(items)} chart(s) have no data</summary>'
        f'<ul class="empty">{lines}</ul></details>'
    )


def _learning(run: Run, state: str, metrics: dict[str, Any], rows: list[dict[str, Any]], stage: str) -> str:
    """The key figures and the training curves of a stage, the per-kind variants grouped under their family;
    the empty curves are folded into one list that says why."""
    learn = [_kpis(metrics, rows)]
    groups: dict[str, list[str]] = {}
    unfilled: list[tuple[str, str]] = []
    for key, metric in metrics.items():
        info = help_for(key)
        name_ = info.variant_label if info else str(metric["label"])
        points = tuple((float(r["step"]), float(r[key])) for r in rows if base._is_number(r.get(key)))
        if not points:
            unfilled.append((name_, _no_training_reason(run, state, rows)))
            continue
        title = f"{name_} {_trend([p[1] for p in points], metric['better'])}"
        chart = line_chart(
            title, [Series("train", points, bad=_bad(_marks(run, stage, key)))], [], better=metric["better"]
        )
        groups.setdefault(info.family if info else key, []).append(chart)
    for family, charts_ in groups.items():
        info = help_for(family)
        head = (
            f'<h3 class="metric-head" title="{escape(info.description, quote=True)}">{escape(info.label)} '
            f'<span class="dir">better {info.arrow}</span></h3><p class="muted">{escape(info.description)}.</p>'
            if info
            else ""
        )
        learn.append(f'<div class="metric-group">{head}<div class="charts">{"".join(charts_)}</div></div>')
    learn.append(_empty_group(unfilled))
    return "".join(learn)


def _stage_page(run: Run, decl: dict[str, Any]) -> str:
    name = decl["name"]
    st = _state(run, name)
    state = st.get("state", "not started") if st.get("state") in STATES else "not started"
    metrics = {m["key"]: m for m in decl["metrics"]}
    rows = [r for r in run.rows if r.get("stage") == name]
    exams = _exams_of(run, name)
    level = LEVEL_NAMES.get(int(decl.get("level", 0)), "")
    number_ = [d["name"] for d in run.stages].index(name) + 1
    body = [
        f'<div class="page-head">{_strip_of_stages(run, name)}<span class="eyebrow">Stage {number_} · {escape(level)}'
        f'</span><div class="title-row"><h1>{escape(stage_title(name))}</h1>{_badge(state)}</div>'
        f'<p class="muted"><code>{escape(name)}</code> · {escape(level)} · {STATE_MARK[state]}</p></div>'
    ]
    learn = _learning(run, state, metrics, rows, name)
    body.append(_section("01", "Is it still learning?", learn))
    warm = exams[0] if exams else None
    if not exams:
        body.append(
            _section(
                "02",
                "Did this stage really pass, and by how much?",
                f'<p class="empty">{escape(_no_exam_reason(run, name, state))}</p>',
            )
        )
    else:
        last, rule_decl = _judged_exam(decl, exams)
        checks = _check(rule_decl, last, warm)
        charts = []
        empty_exam: list[tuple[str, str]] = []
        for rule in decl["rules"]:
            key, metric = rule["metric"], metrics[rule["metric"]]
            train = tuple(
                (float(e["step"]), v) for e in exams if (v := _score(e, "training", "policy", key)) is not None
            )
            hold = tuple((float(e["step"]), v) for e in exams if (v := _score(e, "holdout", "policy", key)) is not None)
            if not train and not hold:
                empty_exam.append(
                    (
                        metric["label"],
                        f"the {len(exams)} exam(s) of this stage hold no value for `{key}` "
                        "(the exam played no episode of this kind)",
                    )
                )
                continue
            lines: list[HLine] = []
            check = next(
                (c for c in checks if c["rule"]["metric"] == key and c["rule"]["split"] == rule["split"]),
                None,
            )
            if rule["reference"] == "scripted" and check and check["ref"] is not None:
                lines.append(HLine("bench", check["ref"], "scripted benchmark"))
            if rule["reference"] == "warm_start" and check and check["ref"] is not None:
                lines.append(HLine("warm", check["ref"], "warm start"))
            if rule["reference"] == "value":
                lines.append(HLine("thr", rule["margin"], f"needs {rule['margin']:g}"))
            elif check and check["ref"] is not None:
                sign = 1.0 if metric["better"] == "higher" else -1.0
                lines.append(HLine("thr", check["ref"] + sign * rule["margin"], "pass threshold"))
            verdict = "passes" if check and check["ok"] else "does not pass"
            gap = ""
            if train and hold:
                worse = (hold[-1][1] < train[-1][1]) == (metric["better"] == "higher")
                gap = f"; hold-out is {abs(train[-1][1] - hold[-1][1]):.3g} {'below' if worse else 'above'} training"
            series = [Series("train", train, bad=_bad(_marks(run, name, key))), Series("hold", hold)]
            info = help_for(key)
            shown = info.variant_label if info else str(metric["label"])
            charts.append(
                line_chart(
                    f"{shown}: {verdict} its rule{gap}",
                    series,
                    lines,
                    better=metric["better"],
                    sub=info.description if info else None,
                )
            )
        body.append(
            _section(
                "02",
                "Did this stage really pass, and by how much?",
                _rules_table(checks, int(last["step"]))
                + f'<div class="charts spaced">{"".join(charts)}</div>'
                + _empty_group(empty_exam),
            )
        )
        skills = _skills(exams[-1], decl)
        if skills:
            body.append(_section("03", "Which skill settings are weak?", skills))
    body.extend(
        [
            _section("04", "Replays", _replay_links(run, exams)),
            _observations_section(run, decl),
        ]
    )
    return _page(run, name, "index.html", "".join(body))


def _observations_section(run: Run, decl: dict[str, Any]) -> str:
    """The exam observations of a level-1 stage, when the run folder holds them."""
    table = observations_section(run.folder) if int(decl.get("level", 0)) == 1 else ""
    return _section("05", "What did the bots do? (exam observations)", table) if table else ""


def _skills(exam: dict[str, Any], decl: dict[str, Any]) -> str:
    skills = exam.get("skills")
    if not isinstance(skills, dict) or not skills:
        return ""
    key = decl["rules"][0]["metric"] if decl["rules"] else None
    values = {
        n: float(v[key]) for n, v in sorted(skills.items()) if isinstance(v, dict) and base._is_number(v.get(key))
    }
    if not values:
        return ""
    higher = next(m["better"] for m in decl["metrics"] if m["key"] == key) == "higher"
    best = max(values.values()) if higher else min(values.values())
    bars = [(n, v, v < WEAK_SHARE * best if higher else v > best / WEAK_SHARE) for n, v in values.items()]
    weakest = (min if higher else max)(bars, key=lambda b: b[1])
    title = f"Weakest skill setting: {weakest[0]} ({number(weakest[1])} against the best {number(best)})"
    return f'<div class="charts">{bar_chart(title, bars)}</div>'


def _replay_links(run: Run, exams: list[dict[str, Any]]) -> str:
    items = []
    for exam in exams:
        step = int(exam["step"])
        stem = f"step-{step:08d}"
        links = "".join(_replay_files(run, stem))
        items.append(f'<li><a class="ck" href="checkpoints.html#ckpt-{step}">checkpoint {step}</a>{links}</li>')
    return f'<ul class="replays">{"".join(items)}</ul>' if items else '<p class="empty">No replays yet.</p>'


def _watch(run: Run, step: int) -> str:
    """A link to the replay in the player, once the checkpoint has one."""
    if step not in run.replay_steps:
        return ""
    return f' · <a href="{player.link(step)}">watch the replay</a>'


def episode_ids(run: Run, stem: str) -> list[str]:
    """The episode names recorded for a checkpoint, in numeric order."""
    names = [m.group(2) for n in run.lights.get(int(stem[5:]), []) if (m := _LIGHT_NAME.match(n))]
    return sorted(names, key=base.natural_key)


def _episode_picker(run: Run, stem: str) -> str:
    """One compact control for all the episodes of a checkpoint: a dropdown, previous and next, and the ends."""
    ids = episode_ids(run, stem)
    if not ids:
        return ""
    step = int(stem[5:])
    href = {k: f"episode-{step}-{escape(k, quote=True)}.html" for k in ids}
    options = "".join(f'<option value="{href[k]}">Episode {escape(k)}</option>' for k in ids)
    notable = [("first", ids[0]), ("median", ids[len(ids) // 2]), ("last", ids[-1])]
    jumps = " ".join(f'<a href="{href[k]}">{name} ({escape(k)})</a>' for name, k in notable)
    return (
        f'<div class="ep-picker"><label>Inspect episode <select data-ep-go aria-label="Episode of step {step}">'
        f'<option value="">{len(ids)} episode{"" if len(ids) == 1 else "s"}</option>{options}</select></label>'
        '<button type="button" class="btn" data-ep-step="-1">◂ previous</button>'
        '<button type="button" class="btn" data-ep-step="1">next ▸</button>'
        f'<span class="ep-jumps">Jump to: {jumps}</span></div>'
    )


def _replay_files(run: Run, stem: str) -> list[str]:
    links = []
    step = int(stem[5:])
    if step in run.replay_steps:
        links.append(f'<a class="btn" href="{player.link(step)}">watch in the player</a>')
    for suffix in (".gif", ".mp4", ".json"):
        path = run.folder / "replays" / f"{stem}{suffix}"
        if path.is_file():
            links.append(f'<a class="btn" href="{_link(path, run)}">{escape(path.name)}</a>')
    links.append(_episode_picker(run, stem))
    return links


def _checkpoint_timeline(run: Run, bad: set[int]) -> str:
    """One column per checkpoint, with the stage bands spanning the columns of their checkpoints."""
    if not run.exams:
        return ""
    bands, nodes, i = [], [], 0
    while i < len(run.exams):
        stage = str(run.exams[i].get("stage", ""))
        j = i
        while j < len(run.exams) and str(run.exams[j].get("stage", "")) == stage:
            j += 1
        state = _state(run, stage).get("state", "not started")
        state = state if state in STATES else "not started"
        bands.append(
            f'<a class="tl-band" style="grid-column:{i + 1} / {j + 1}" href="stage-{slug(stage)}.html" '
            f'title="{escape(stage, quote=True)}">{escape(stage_title(stage))}{_badge(state)}</a>'
        )
        i = j
    for k, exam in enumerate(run.exams):
        step = int(exam["step"])
        cls = "tl-node" + (" regression" if step in bad else "") + (" latest" if k == len(run.exams) - 1 else "")
        label = f"{step} ✘" if step in bad else str(step)
        replay = "▸ replay" if step in run.replay_steps else "&nbsp;"
        nodes.append(
            f'<a class="{cls}" style="grid-column:{k + 1}" href="#ckpt-{step}"><span class="pt"></span>'
            f'<span class="lbl">{label}</span><span class="ep">{replay}</span></a>'
        )
    return (
        '<div class="panel"><div class="timeline-wrap">'
        f'<div class="timeline" style="--n:{len(run.exams)}">{"".join(bands)}{"".join(nodes)}</div></div></div>'
    )


def _checkpoints(run: Run) -> str:
    bad = {r.step for r in _regressions(run)}
    decls = {d["name"]: d for d in run.stages}
    cards = []
    for exam in run.exams:
        step = int(exam["step"])
        decl = decls.get(str(exam.get("stage")))
        rows = []
        for metric in decl["metrics"] if decl else []:
            key = metric["key"]
            cells = "".join(
                f'<td class="num">{"" if (v := _score(exam, split, who, key)) is None else number(v)}</td>'
                for split in ("training", "holdout")
                for who in ("policy", "scripted")
            )
            rows.append(f'<tr><td class="metric">{escape(metric["label"])}</td>{cells}</tr>')
        flag = '<span class="badge regression">✘ regression</span>' if step in bad else ""
        links = "".join(_replay_files(run, f"step-{step:08d}"))
        cards.append(
            f'<section class="ckpt{" regression" if step in bad else ""}" id="ckpt-{step}" data-step="{step}">'
            f'<div class="ckpt-head"><div><div class="ckpt-step"><small>Step</small>{step}</div>'
            f'<div class="stage-name" title="{escape(str(exam.get("stage", "")), quote=True)}">'
            f"{escape(stage_title(str(exam.get('stage', ''))))}</div></div>"
            '<div class="ckpt-tools"><label class="pick-wrap"><input type="checkbox" class="pick"> Compare</label>'
            f"{flag}</div></div>"
            '<div class="table-wrap"><table><thead><tr><th rowspan="2"></th><th colspan="2" class="grp train">'
            'Training</th><th colspan="2" class="grp hold">Hold-out</th></tr><tr><th class="num">policy</th>'
            '<th class="num">scripted</th><th class="num">policy</th><th class="num">scripted</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div><div class="foot">{links}</div></section>'
        )
    gaps: list[tuple[float, float]] = []
    gap_marks: list[tuple[float, str]] = []
    for decl in run.stages:
        if not decl["rules"]:
            continue
        key = decl["rules"][0]["metric"]
        stage_gaps = []
        for exam in _exams_of(run, decl["name"]):
            t, h = _score(exam, "training", "policy", key), _score(exam, "holdout", "policy", key)
            if t is not None and h is not None:
                stage_gaps.append((int(exam["step"]), abs(t - h) / max(abs(t), 1e-9) * 100))
        gaps.extend((float(step), gap) for step, gap in stage_gaps)
        for step, value, best_step, best in regressions_of(stage_gaps, "lower"):
            gap_marks.append(
                (
                    float(step),
                    f"Hold-out gap grew to {value:.1f}% at step {step}, from the best {best:.1f}% "
                    f"at step {best_step} ({decl['name']}); better ↓",
                )
            )
    gaps.sort()
    gap_section = ""
    if gaps:
        chart = line_chart(
            f"Hold-out trails training by {gaps[-1][1]:.1f}% at the latest checkpoint",
            [Series("hold", tuple(gaps), bad=tuple(sorted(gap_marks)))],
            [],
            "step (gap in %)",
            unit="%",
            better="lower",
            sub=(
                "Exam score on maps the bot trains on against maps it never sees, as the gap in % of the training "
                "score. If the training score rises and the hold-out score does not, the bot is memorising maps, "
                "not learning. A falling line is good: hold-out is keeping up with training."
            ),
            floor_zero=True,
        )
        gap_section = _section("GAP", "Is the bot memorising maps?", f'<div class="charts wide">{chart}</div>')
    body = (
        '<div class="page-head"><span class="eyebrow">Checkpoint explorer</span><h1>Checkpoints</h1>'
        '<p class="lede">Tick two or more checkpoints to compare them. A red mark is a regression.</p></div>'
        f"{_checkpoint_timeline(run, bad)}{gap_section}"
        '<div class="compare-bar"><span class="status">Showing all checkpoints.</span>'
        '<button id="clear-picks" class="btn" type="button">Show all</button></div>'
        f'<div class="ckpts">{"".join(cards)}</div>'
    )
    return _page(run, "Checkpoints", "checkpoints.html", body)


def _run_info(run: Run) -> str:
    rows = [(str(k), json.dumps(v, sort_keys=True, default=str)) for k, v in sorted(run.config.items())]
    info = [
        ("Commit", run.info.get("commit"), True),
        ("Device", run.info.get("device"), False),
        ("Resume command", run.info.get("resume_command"), True),
    ]
    facts = ""
    for k, v, copy in info:
        if not v:
            continue
        code = f"<code>{escape(str(v))}</code>"
        value = (
            f'<div class="codebox">{code}<button class="btn copy" type="button">Copy</button></div>' if copy else code
        )
        facts += f"<dt>{k}</dt><dd>{value}</dd>"
    rate = tuple(
        (float(r["step"]), float(r["rounds_per_minute"]))
        for r in run.rows
        if base._is_number(r.get("rounds_per_minute"))
    )
    chart = (
        line_chart(
            f"Rounds per minute: {number(rate[-1][1])} now" if rate else "Rounds per minute",
            [Series("train", rate)],
            [],
        )
        if rate
        else ""
    )
    stats = ""
    if rate:
        detail = _delta([p[1] for p in rate], rate[-2][0]) if len(rate) >= 2 else ""
        stats = _stat("Rounds per minute", number(rate[-1][1]), detail, "now")
    if run.rows and base._is_number(run.rows[-1].get("step")):
        stats += _stat("Step", str(int(run.rows[-1]["step"])))
    cfg = "".join(f"<tr><td>{escape(k)}</td><td><code>{escape(v)}</code></td></tr>" for k, v in rows)
    return _page(
        run,
        "Run info",
        "run.html",
        '<div class="page-head"><span class="eyebrow">Run</span><h1>Run info</h1></div>'
        f'<div class="grid-2"><div class="panel"><dl class="kv">{facts}</dl></div>'
        f'<div class="stats">{stats}</div></div>'
        + _section("RATE", "Rate history", f'<div class="charts wide">{chart}</div>')
        + _section("CFG", "Config", f'<div class="panel"><table class="config">{cfg}</table></div>'),
    )


MOCK_FLAG: Final = (
    '<div class="mockflag"><b>MOCK-UP</b><span>Mock-up: the player and its controls come later. '
    "The panels below show what one re-simulated tick holds.</span></div>"
)


def _head(step: int, k: str, extra: str = "") -> str:
    return (
        f'<div class="page-head"><span class="eyebrow">Replay inspector</span>'
        f"<h1>Replay inspector: step {step}, episode {escape(k)}</h1>{MOCK_FLAG}{extra}</div>"
    )


def _state_card(heading: str, text: str, links: list[tuple[str, str]], bad: bool = False, extra: str = "") -> str:
    actions = "".join(f'<a class="btn" href="{href}">{escape(label)}</a>' for href, label in links)
    return (
        f'<div class="state-card{" bad" if bad else ""}">'
        f'<div class="big" aria-hidden="true">{"↯" if bad else "⊘"}</div>'
        f'<div><h2>{heading}</h2><p>{text}</p>{extra}<div class="actions">{actions}</div></div></div>'
    )


def _fields(pairs: list[tuple[str, Any]]) -> str:
    cells = []
    for label, value in pairs:
        text = json.dumps(value, sort_keys=True)
        wide = ' class="wide"' if len(text) > 24 else ""
        cells.append(f"<div{wide}><dt>{escape(label)}</dt><dd>{escape(text)}</dd></div>")
    return f'<dl class="fields">{"".join(cells)}</dl>'


def _probs(value: Any) -> str:
    """The top action probabilities as bars, with the raw record under them."""
    bars = []
    if isinstance(value, list):
        for entry in value:
            if isinstance(entry, list) and len(entry) == 2 and base._is_number(entry[1]):
                share = min(1.0, max(0.0, float(entry[1])))
                bars.append(
                    f'<div class="prob" style="--p:{share:g}"><span>action {escape(str(entry[0]))}</span>'
                    f'<span class="track-bar"><i></i></span><span>{number(float(entry[1]))}</span></div>'
                )
    return f'<div class="probs">{"".join(bars)}</div><div class="raw">{escape(json.dumps(value, sort_keys=True))}</div>'


def _panels(full: dict[str, Any], tick: int) -> list[str]:
    """The inspector panels of one tick: bot state, the hierarchy and why the bot acted."""
    state = full["ticks"][tick][0]
    groups: dict[str, list[tuple[str, Any]]] = {}
    for name in full["fields"]:
        group, label = INSPECTOR_FIELDS.get(name, ("other", name))
        groups.setdefault(group, []).append((label, state[name]))
    panels = []
    if "state" in groups:
        panels.append(
            '<div class="ipanel"><header><span class="tag">STATE</span><h3>Bot state</h3></header>'
            f'<div class="body">{_fields(groups["state"])}</div></div>'
        )
    levels = [g for g in ("level 2", "level 1", "level 0") if g in groups]
    if levels:
        tag = "→".join(f"L{g[-1]}" for g in levels)
        lvls = "".join(
            f'<div class="lvl" data-l="L{g[-1]}"><h3>Hierarchy: {g}</h3><dl class="kvs">'
            + "".join(f"<dt>{escape(a)}</dt><dd>{escape(json.dumps(b, sort_keys=True))}</dd>" for a, b in groups[g])
            + "</dl></div>"
            for g in levels
        )
        panels.append(
            f'<div class="ipanel"><header><span class="tag">{tag}</span><h3>Hierarchy</h3></header>'
            f'<div class="hier">{lvls}</div></div>'
        )
    for group in ("why", "other"):
        if group not in groups:
            continue
        probs = ""
        rest = []
        for label, value in groups[group]:
            if label == INSPECTOR_FIELDS["policy_top_actions"][1]:
                probs = f'<div class="eyebrow tight">{escape(label)}</div>{_probs(value)}<div class="gap"></div>'
            else:
                rest.append((label, value))
        title = "Why it acted (policy and observation)" if group == "why" else "Other fields"
        panels.append(
            f'<div class="ipanel why"><header><span class="tag">{"WHY" if group == "why" else "MORE"}</span>'
            f'<h3>{title}</h3></header><div class="body">{probs}{_fields(rest)}</div></div>'
        )
    return panels


def _inspector(run: Run, light_path: Path, step: int, k: str) -> str:
    decls = {d["name"]: d for d in run.stages}
    try:
        light = json.loads(base._read_text(light_path))
        validate_light(light)
    except (ValueError, EpisodeSchemaError) as error:
        return _page(
            run,
            "Replay inspector",
            "index.html",
            _head(step, k) + f'<div class="note">This record is not valid: {escape(str(error))}</div>',
        )
    back = [(f"checkpoints.html#ckpt-{step}", f"Checkpoint {step}")]
    if step not in run.checkpoints:
        card = _state_card(
            "This replay can't be rebuilt.",
            f"Checkpoint {step} is no longer in the run folder, and the episode needs it.",
            back,
        )
        return _page(run, "Replay inspector", "index.html", _head(step, k) + card)
    full_path = light_path.with_name(light_path.name.replace(".light.", ".full."))
    if not full_path.is_file():
        note = '<div class="note">No instrumented output for this episode yet. It is built on demand.</div>'
        return _page(run, "Replay inspector", "index.html", _head(step, k) + note)
    full = json.loads(base._read_text(full_path))
    decl = decls.get(str(full.get("stage")))
    if decl:
        back.append((f"stage-{slug(decl['name'])}.html", decl["name"]))
    try:
        validate_full(full, tuple(decl["fields"]) if decl else ())
    except EpisodeSchemaError as error:
        note = f'<div class="note">This output is not valid: {escape(str(error))}</div>'
        return _page(run, "Replay inspector", "index.html", _head(step, k) + note)
    resim = full["resim"]
    if resim["status"] == "drifted":
        drift, limit = resim["max_keyframe_error"], resim["tolerance"]
        top = max(float(drift), float(limit)) * 1.25 or 1.0
        gauge = (
            f'<div class="gauge" style="--v:{number(drift)};--lim:{number(limit)};--max:{number(top)}" role="img" '
            f'aria-label="Drift {number(drift)} units against a limit of {number(limit)}">'
            '<div class="g-track"><span class="g-val"></span><span class="g-lim"></span></div>'
            f'<div class="g-axis"><span style="left:0;transform:none">0</span>'
            f'<span class="l" style="left:{limit / top * 100:.1f}%">limit {number(limit)}</span>'
            f'<span class="v" style="left:{min(drift / top * 100, 92):.1f}%">drift {number(drift)}</span></div></div>'
        )
        card = _state_card(
            "This re-run drifted.",
            f"It left the recorded path by {number(drift)} units, and the limit is {number(limit)}. "
            "The replay is not shown, because it would be wrong.",
            back,
            bad=True,
            extra=gauge,
        )
        return _page(run, "Replay inspector", "index.html", _head(step, k) + card)
    tick = len(full["ticks"]) * 3 // 5
    context = (
        f'<p class="muted flush">Stage <code>{escape(full["stage"])}</code> · tick {tick} · '
        f"bot 0 of {light['bots']}</p>"
        f'<div class="ctx"><span><b>Stage</b><code>{escape(full["stage"])}</code></span>'
        f'<span class="now"><b>Tick</b>{tick}</span><span><b>Bot</b>0 of {light["bots"]}</span></div>'
    )
    panels = _panels(full, tick)
    return _page(
        run,
        "Replay inspector",
        "index.html",
        _head(step, k, context)
        + f'<div class="inspector">{"".join(panels)}</div>'
        + _section("TIME", "Timeline", _strip(full, tick)),
    )


def _strip(full: dict[str, Any], tick: int) -> str:
    """The strip under the replay: health, ammo and event marks of bot 0 over time."""
    n = len(full["ticks"])
    last = max(n - 1, 1)
    series = []
    for field, cls in (("health", "health"), ("magazine", "ammo")):
        if field in full["fields"]:
            series.append(Series(cls, tuple((float(t), float(row[0][field])) for t, row in enumerate(full["ticks"]))))
    ordered = sorted(full["events"], key=lambda e: (e["tick"], e["type"], e["bot"]))
    text = ", ".join(f"{escape(e['type'])} at tick {e['tick']}" for e in ordered)
    marks = "".join(
        f'<div class="ev {escape(e["type"])}" style="--t:{int(e["tick"])};top:{8 + (int(e["bot"]) % 2) * 44}px">'
        f'<i class="m"></i><span>{escape(e["type"])}</span><span class="t">{int(e["tick"])}</span></div>'
        for e in ordered
    )
    axis = "".join(f'<span style="--t:{t}">{t}</span>' for t in range(0, last + 1, 10))
    events = (
        f'<div class="panel"><div class="events" style="--max:{last}" role="img" '
        f'aria-label="Events: {escape(text or "none", quote=True)}; selected tick {tick}">'
        '<div class="ruler"><div class="lane" style="top:15px"></div><div class="lane" style="top:59px"></div>'
        f'{marks}<div class="cursor" style="--t:{tick}" data-t="{tick}"></div></div>'
        f'<div class="axis">{axis}</div></div>'
        f'<p class="muted small">Events: {text or "none"}</p></div>'
    )
    title = f"Health and ammo of bot 0 over {n} ticks (selected tick {tick})"
    chart = (
        f'<div class="charts wide spaced">{line_chart(title, series, [], "tick", cursor=tick)}</div>' if series else ""
    )
    return f'{events}{chart}<p class="muted small">Colours here: teal is health, violet is magazine ammo.</p>'


def player_page(run: Run, live: bool = False) -> str:
    page = _page(run, "Replay player", "checkpoints.html", player.page_body(run.folder, live))
    return page.replace(
        '<script src="site.js"></script>', f'<script src="site.js"></script><script src="{player.SCRIPT}"></script>', 1
    )


ASSETS: Final = ("site.css", "site.js", player.SCRIPT)


def build_pages(run: Run) -> dict[str, str]:
    """Every page of the site by file name."""
    files: dict[str, str] = {
        "index.html": overview(run),
        "checkpoints.html": _checkpoints(run),
        "run.html": _run_info(run),
    }
    files[player.PAGE] = player_page(run)
    for decl in run.stages:
        files[f"stage-{slug(decl['name'])}.html"] = _stage_page(run, decl)
    for step, names in sorted(run.lights.items()):
        for name in names:
            m = _LIGHT_NAME.match(name)
            if m:
                files[f"episode-{step}-{m.group(2)}.html"] = _inspector(
                    run, run.folder / "replays" / name, step, m.group(2)
                )
    return files


def write_site(folder: Path, out: Path) -> list[Path]:
    """Write the site into `out`; return the files written, sorted."""
    run = _load(folder, out)
    out.mkdir(parents=True, exist_ok=True)
    files = build_pages(run)
    written = []
    for name, text in sorted(files.items()):
        (out / name).write_text(text, encoding="utf-8")
        written.append(out / name)
    for asset in ASSETS:
        (out / asset).write_text(
            (Path(__file__).parent / "templates" / "site" / asset).read_text(encoding="utf-8"), encoding="utf-8"
        )
        written.append(out / asset)
    return sorted(written)
