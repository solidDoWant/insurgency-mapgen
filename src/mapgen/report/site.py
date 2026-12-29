"""The training dashboard as a static site: one page per question, drawn from a run folder.

Pages: `index.html` (the curriculum timeline and alerts), `stage-<name>.html` (one stage: its declared metrics
against its pass rule), `checkpoints.html` (the checkpoint explorer), `episode-<step>-<k>.html` (a redirect to the
replay player with that episode open) and `run.html` (config, commit, device, rate history, resume command),
with `site.css` and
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
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

from mapgen.report import assets, map3d, player
from mapgen.report import dashboard as base
from mapgen.report.icons import ICON_LINKS, write_icons
from mapgen.report.site_charts import HLine, Series, bar_chart, line_chart, number
from mapgen.report.site_concentration import concentration_charts
from mapgen.report.site_league import league_section
from mapgen.report.site_observations import balance_section, observations_section
from mapgen.sim import heartbeat
from mapgen.sim.curriculum import (
    CURRICULUM,
    FALL_HEALTH_CASES,
    LEVEL0_MOVEMENT,
    NOISE_SHARE,
    PASS_TOLERANCE,
    TERRAIN_KINDS,
    UNUSED_TERRAIN_KINDS,
    curriculum_json,
    movement_stage,
    noise_band,
)
from mapgen.sim.curriculum_trainer import best_exam
from mapgen.sim.metric_help import ARROW, RANGE_SPANS, help_for
from mapgen.sim.ranges import RANGE_NAMES

STATES: Final = ("not started", "training", "paused", "exam pending", "passed", "failed", "capped")
STATE_MARK: Final = {
    "passed": "✔ passed",
    "failed": "✘ failed",
    "capped": "◼ capped",
    "training": "▶ training",
    "paused": "⏸ paused",
    "exam pending": "… exam pending",
    "not started": "○ not started",
}
REGRESSION_DROP: Final = NOISE_SHARE  # a checkpoint whose main metric is worse than the previous one by this share
WATCHED_METRICS: Final = frozenset({"return", "loss", "bc_loss", "policy_loss", "value_loss"})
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
            if row.get("phase") in {"setup", "checkpoint", "after_checkpoint", "memory", "first_exam"}:
                continue
            if base._is_number(row["step"]) and base._is_number(row["time"]):
                found[int(row["step"])] = float(row["time"])
        except (ValueError, KeyError, TypeError):
            continue
    return found


def compiles(folder: Path) -> list[tuple[int, int, float, dict[str, int]]]:
    """(step, compiles, seconds, function counts) of each timing line that compiled something."""
    path = folder / "timing.jsonl"
    found: list[tuple[int, int, float, dict[str, int]]] = []
    if not path.is_file():
        return found
    for line in base._read_text(path).splitlines():
        try:
            row = json.loads(line)
            count = row.get("compiles")
            if base._is_number(count) and int(count) > 0:
                names = {str(k): int(v) for k, v in dict(row.get("compiled", {})).items()}
                found.append((int(row["step"]), int(count), float(row.get("compile_seconds", 0.0)), names))
        except (ValueError, KeyError, TypeError):
            continue
    return found


def _compile_table(folder: Path) -> str:
    rows = compiles(folder)
    if not rows:
        return "<p>No compiles are recorded.</p>"
    body = "".join(
        f"<tr><td>{step}</td><td>{count}</td><td>{seconds:.1f}</td>"
        f"<td><code>{escape(', '.join(f'{n} x{c}' for n, c in names.items()))}</code></td></tr>"
        for step, count, seconds, names in rows
    )
    return f"<table><tr><th>Step</th><th>Compiles</th><th>Seconds</th><th>Functions</th></tr>{body}</table>"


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
    crumb: tuple[str, str] | None = None  # (link, text) back to the sweep this run is a trial of
    viewer: bool = False  # the site has a 3D map page: the nav links to it
    retention: tuple[dict[str, Any], ...] = ()  # the exams of earlier stages on this run's checkpoints
    lazy_replays: bool = False  # the player page asks the live server for the replays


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


def paused_status(folder: Path, status: dict[str, Any]) -> dict[str, Any]:
    """`status` (stages.json) with a stage that says `training` shown as `paused` while the trainer is not running."""
    now = time.time()
    state = heartbeat.run_state(folder, now)
    stages = status.get("stages")
    if state is not None and state["state"] == "training" and isinstance(stages, dict):
        # A running stage says what it does now: setting up, training or an exam.
        doing = heartbeat.current_phase(folder, now)
        entry = stages.get(doing["stage"]) if doing else None
        if doing and isinstance(entry, dict) and entry.get("state") == "training":
            return {
                **status,
                "stages": {**stages, doing["stage"]: {**entry, "activity": heartbeat.phase_text(doing, now)}},
            }
        return status
    if state is None or state["state"] != "paused" or not isinstance(stages, dict):
        return status
    return {
        **status,
        "stages": {
            k: {**v, "state": "paused"} if isinstance(v, dict) and v.get("state") == "training" else v
            for k, v in stages.items()
        },
    }


def _load(folder: Path, out: Path, live: bool = False, crumb: tuple[str, str] | None = None) -> Run:
    if not folder.is_dir():
        raise base.DashboardError(f"{folder} is not a folder")
    curriculum = _json(folder / "curriculum.json", curriculum_json(CURRICULUM))
    stages = curriculum.get("stages") if isinstance(curriculum, dict) else None
    if not isinstance(stages, list) or not all(isinstance(s, dict) and isinstance(s.get("name"), str) for s in stages):
        raise base.DashboardError(f"{folder / 'curriculum.json'} must hold a `stages` list of named objects")
    status = _json(folder / "stages.json", {})
    if live and isinstance(status, dict):
        status = paused_status(folder, status)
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
        crumb,
        retention=tuple(
            r
            for r in (exams_doc.get("retention", []) if isinstance(exams_doc, dict) else [])
            if isinstance(r, dict) and base._is_number(r.get("step")) and isinstance(r.get("stage"), str)
        ),
    )


def is_smoke(run: Run) -> bool:
    """A run that lets a capped stage hand on its checkpoint checks the plumbing, not the exams."""
    return run.config.get("continue_after_cap") is True


def _state(run: Run, name: str) -> dict[str, Any]:
    stages = run.status.get("stages", {})
    entry = stages.get(name) if isinstance(stages, dict) else None
    if not isinstance(entry, dict):
        return {"state": "not started"}
    if entry.get("state") == "failed" and entry.get("capped") and not entry.get("continued") and is_smoke(run):
        return {**entry, "state": "capped"}
    return entry


def _score(exam: dict[str, Any], split: str, who: str, key: str) -> float | None:
    value = (exam.get(split) or {}).get(who, {}).get(key)
    return float(value) if base._is_number(value) else None


def _exams_of(run: Run, name: str) -> list[dict[str, Any]]:
    return [e for e in run.exams if e.get("stage") == name]


def _check(
    decl: dict[str, Any],
    exam: dict[str, Any],
    warm: dict[str, Any] | None,
    recorded: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Each rule of the stage against one exam: values, the achieved margin and whether it holds."""
    better = {m["key"]: m["better"] for m in decl["metrics"]}
    units = {m["key"]: m.get("unit", "") for m in decl["metrics"]}
    results = []
    for index, rule in enumerate(decl["rules"]):
        key, split = rule["metric"], rule["split"]
        # The trainer's own verdict for this rule, when the run recorded it.
        said = recorded[index] if recorded and index < len(recorded) and recorded[index].get("metric") == key else None
        count_key = rule.get("count_key")
        if rule.get("unused"):
            results.append({"rule": rule, "got": None, "ref": None, "achieved": None, "ok": True, "not_used": key})
            continue
        floor = max(1, int(rule.get("min_count", 1)))
        if count_key is not None and not (_score(exam, split, "policy", count_key) or 0) >= floor:
            results.append(
                {
                    "rule": rule,
                    "got": None,
                    "ref": None,
                    "achieved": None,
                    "ok": not rule.get("required"),
                    "not_measured": key,
                }
            )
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
        # What a margin is measured against: the reference value, or the noise band when the reference is zero.
        band = noise_band(exam, split, key, got)
        scale = abs(rule["margin"]) if rule["reference"] == "value" else max(abs(ref), band)
        own = achieved - needed
        ok = achieved >= needed - 1e-9
        tie = False
        if said is not None and said.get("status") == "measured" and said.get("achieved") is not None:
            own, ok, tie = float(said["achieved"]), bool(said["ok"]), bool(said.get("tie"))
        flaw = said.get("flaw") if said is not None else None
        judged_at = said.get("reference") if said is not None and flaw else None
        results.append(
            {
                "rule": rule,
                "got": got,
                "ref": ref,
                "achieved": own,
                "ok": ok,
                "flaw": flaw,
                "small_sample": bool(said.get("small_sample")) if said is not None else False,
                "judged_at": judged_at,
                "tie": tie,
                "tie_band": _score(exam, split, "spread", key) or 0.0,
                "needed": needed,
                "better": better[key],
                "unit": units[key],
                "scale": scale,
                "band": band,
                "episodes": None if count_key is None else _score(exam, split, "policy", count_key),
                # Both at the best possible value of a "count of bad events" statistic: nothing left to gain.
                "ideal": better[key] == "lower" and rule["reference"] != "value" and got == 0.0 and ref == 0.0,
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


ALERT_EXAMS: Final = 3  # an alert needs this many exams in a row below the best


def _noise_band(exam: dict[str, Any], key: str, best: float) -> float:
    return noise_band(exam, "training", key, best)


def sustained_drop[T](
    points: Sequence[tuple[T, float]], better: str, band: Callable[[T, float], float]
) -> tuple[tuple[T, float], tuple[T, float], float] | None:
    """The best earlier point and the last one, when each of the last `ALERT_EXAMS` points is worse than that
    best by more than its noise `band(point, best)`. The third value is the smallest drop as a multiple of its
    band. None with too few points or when any of the last points is inside the noise."""
    if len(points) < ALERT_EXAMS + 1:
        return None
    sign = 1.0 if better == "higher" else -1.0
    best_point = max(points[:-ALERT_EXAMS], key=lambda p: sign * p[1])
    drops = [(sign * (best_point[1] - v), band(e, best_point[1])) for e, v in points[-ALERT_EXAMS:]]
    if not all(drop > noise for drop, noise in drops):
        return None
    return best_point, points[-1], min(drop / noise for drop, noise in drops)


def stage_alert(run: Run, decl: dict[str, Any]) -> Regression | None:
    """The one alert of a training stage: its worst main metric that is below its best, beyond the exam's noise,
    at each of the last `ALERT_EXAMS` exams of the PPO phase. None when nothing sustained, or the stage recovered."""
    exams = [e for e in _exams_of(run, decl["name"]) if e.get("phase", "ppo") == "ppo"]
    if len(exams) < ALERT_EXAMS + 1:
        return None
    declared = {m["key"]: m for m in decl["metrics"]}
    main = [k for k in (str(decl.get("main_metric")), "return") if k in declared] or sorted(declared)
    worst: tuple[float, Regression] | None = None
    for key in main:
        metric = declared[key]
        points = [(e, v) for e in exams if (v := _score(e, "training", "policy", key)) is not None]
        found = sustained_drop(points, metric["better"], lambda e, best, key=key: _noise_band(e, key, best))
        if found is None:
            continue
        (best_exam, best), (last_exam, last), ratio = found
        help_ = help_for(key)
        label = help_.variant_label if help_ else str(metric["label"])
        reg = Regression(
            decl["name"], key, label, metric["better"], int(last_exam["step"]), last, best, int(best_exam["step"])
        )
        if worst is None or ratio > worst[0]:
            worst = (ratio, reg)
    return worst[1] if worst else None


def _marks(run: Run, stage: str, key: str) -> list[Regression]:
    return [r for r in _regressions(run) if r.stage == stage and r.key == key]


def _bad(marks: list[Regression]) -> tuple[tuple[float, str], ...]:
    return tuple((float(r.step), r.text) for r in marks)


def _stalled(run: Run, stage: str) -> list[str]:
    """Watched metrics (the return, the losses and the stage's declared exam metrics) with equal last values.
    Settings, schedules and quantities a stage fixes are never watched, so a new logged field is not either."""
    rows = [r for r in run.rows if r.get("stage") == stage]
    decl = next((d for d in run.stages if d["name"] == stage), {})
    return unchanged_keys(rows, WATCHED_METRICS | {str(m["key"]) for m in decl.get("metrics", [])})


def unchanged_keys(rows: Sequence[dict[str, Any]], watched: frozenset[str]) -> list[str]:
    """The watched values that are the same in each of the last `STALL_POINTS` rows."""
    rows = rows[-STALL_POINTS:]
    if len(rows) < STALL_POINTS:
        return []
    keys = sorted({k for r in rows for k, v in r.items() if k in watched and base._is_number(v)})
    return [k for k in keys if all(base._is_number(r.get(k)) for r in rows) and len({r[k] for r in rows}) == 1]


def stalled_alert(key: str) -> str:
    return (
        f'<div class="alert" role="listitem"><span class="ico">⚠ Stalled</span><div>Stalled metric: '
        f"<code>{escape(key)}</code> has not changed for the last {STALL_POINTS} points.</div></div>"
    )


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


def _crumb(crumb: tuple[str, str] | None) -> str:
    if crumb is None:
        return ""
    link, text = crumb
    return f'<p class="crumb"><a href="{escape(link, quote=True)}">{escape(text)}</a> &rsaquo;</p>'


def shell(
    name: str,
    crumb: tuple[str, str] | None,
    title: str,
    active: str,
    body: str,
    *,
    viewer: bool = False,
    head: str = "",
) -> str:
    """A whole page: the header with the run's name and the links, then `body`."""
    links = NAV + ((("map3d.html", "3D map"),) if viewer else ())
    nav = "".join(
        f'<a href="{href}"{' aria-current="page"' if href == active else ""}>{label}</a>' for href, label in links
    )
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title>{head}{ICON_LINKS}{THEME_SCRIPT}"
        '<link rel="stylesheet" href="site.css"></head><body>'
        f'<header class="top"><span class="brand">{escape(name)}'
        f'</span><nav>{nav}</nav><button class="theme-toggle" type="button">Theme: auto</button></header>'
        f"<main>{_crumb(crumb)}{body}</main>"
        '<script src="site.js"></script></body></html>\n'
    )


def _page(run: Run, title: str, active: str, body: str, head: str = "") -> str:
    name = str(run.config.get("name", run.folder.resolve().name))
    return shell(name, run.crumb, title, active, body, viewer=run.viewer, head=head)


def _section(tag: str, title: str, inner: str) -> str:
    return (
        f'<section class="section"><div class="section-head"><span class="qnum">{escape(tag)}</span>'
        f"<h2>{escape(title)}</h2></div>{inner}</section>"
    )


def _badge(state: str, continued: bool = False, activity: object = None) -> str:
    kind = "pending" if state == "exam pending" else slug(state)
    mark = f"{STATE_MARK[state]} (continued)" if continued and state == "failed" else STATE_MARK[state]
    if state == "training" and isinstance(activity, str):
        mark = f"{mark}: {escape(activity)}"
    return f'<span class="badge {kind}">{mark}</span>'


def _stat(label: str, value: str, detail: str = "", cls: str = "") -> str:
    more = f'<div class="d">{detail}</div>' if detail else ""
    return f'<div class="stat {cls}"><div class="k">{escape(label)}</div><div class="v">{value}</div>{more}</div>'


NODE: Final = {
    "passed": "✔",
    "failed": "✘",
    "capped": "-",
    "training": "▶",
    "paused": "⏸",
    "exam pending": "◷",
    "not started": "",
}
TRACK_CLASS: Final = {
    "passed": "is-passed",
    "failed": "is-failed",
    "capped": "is-capped",
    "training": "is-current",
    "paused": "is-current",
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
            badge = _badge(state, st.get("continued") is True, st.get("activity"))
            cards.append(
                f'<li class="tstage {TRACK_CLASS[state]}"><div class="rail"><span class="node" aria-hidden="true">'
                f'{NODE[state]}</span></div><div class="tcard"><div class="tcard-top">'
                f'<span class="eyebrow">Stage {number_}</span></div>'
                f'<a class="tname" href="stage-{slug(decl["name"])}.html" title="{escape(decl["name"], quote=True)}">'
                f"{escape(stage_title(decl['name']))}</a>"
                f"{badge}{_started_note(run, decl['name'])}{facts_html}</div></li>"
            )
        title = escape(LEVEL_NAMES.get(level, f"Level {level}"))
        parts.append(
            f'<div class="track-level" style="--cards:{len(cards)}"><header><span class="lvl-num">L{level}</span>'
            f'<h3 class="lvl-name">{title}</h3></header><ol class="track-stages">{"".join(cards)}</ol></div>'
        )
    return f'<section class="track" aria-label="Curriculum by level">{"".join(parts)}</section>'


def _duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return "under 1 min"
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


def _stage_header(run: Run, current: str, names: list[str]) -> tuple[str, str]:
    """The header line and stat tiles of the run: the current stage, or the next one while it is being set up."""
    index = names.index(current)
    between = _state(run, str(current)).get("state") == "passed" and index + 1 < len(names)
    shown = names[index + 1] if between else str(current)
    n = names.index(shown) + 1
    if between:
        where = f"Setting up stage {n} of {len(names)}: {escape(stage_title(shown))}"
        stats = _stat("Setting up stage", f"{n} of {len(names)}", escape(stage_title(shown)), "now")
    else:
        where = f"Stage {n} of {len(names)}: {escape(stage_title(shown))} · step {int(run.status.get('step', 0))}"
        stats = _stat("Stage", f"{n} of {len(names)}", escape(stage_title(shown)), "now") + _stat(
            "Step", str(int(run.status.get("step", 0)))
        )
    if not between:
        eta, rate = _progress(run, str(current)) if run.rows else (None, None)
        if base._is_number(run.status.get("eta_seconds")):
            eta = float(run.status["eta_seconds"])
        if eta is not None and eta > 0:
            left = _duration(eta)
            where += f" · {left if left.startswith('under') else 'about ' + left} left for this stage"
            stats += _stat("Left for this stage", f"≈ {left}")
        else:
            stats += _stat("Left for this stage", "unknown")
        if rate is not None:
            stats += _stat("Rate", f"{rate:.0f} episodes per minute")
    return where, stats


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
    continued = _continued(run)
    if continued:
        notes += (
            '<p class="note continued"><strong>The run failed.</strong> It went on past these failed stages: '
            f"{escape(', '.join(continued))}. A later stage that passed does not undo the failure.</p>"
        )
    if unbuilt in names:
        unbuilt_level = next(int(s.get("level", 0)) for s in run.stages if s["name"] == unbuilt)
        where = f"Stopped: level {unbuilt_level} not built yet (no environment for {escape(str(unbuilt))})"
        stats = _stat("Stopped", f"level {unbuilt_level} not built yet", escape(str(unbuilt)), "now")
    elif current in names:
        where, stats = _stage_header(run, str(current), names)
    alerts = []
    if current in names:
        reg = stage_alert(run, next(d for d in run.stages if d["name"] == current))
        if reg is not None:
            alerts.append(
                f'<div class="alert bad" role="listitem"><span class="ico">✘ Regression</span><div>'
                f"{escape(reg.text)}, for the last {ALERT_EXAMS} exams. "
                f'<a href="stage-{slug(reg.stage)}.html">All regressions of this stage</a>.</div></div>'
            )
        alerts += [stalled_alert(key) for key in _stalled(run, str(current))]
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
        + _timeline(run)
        + (f'<section class="alerts" aria-label="Alerts" role="list">{"".join(alerts)}</section>' if alerts else "")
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
    threshold = float(check.get("scale") or abs(float(rule["margin"])))
    if threshold == 0:
        return 0.0 if check["achieved"] == 0 else 1.0
    return round(min(1.0, abs(float(check["achieved"])) / threshold / MARGIN_FULL), 3)


def _judged_exam(
    decl: dict[str, Any], exams: list[dict[str, Any]], status: dict[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The checkpoint the trainer judged the stage on and the stage's rules as the run declared them.

    The trainer's own best checkpoint wins when the run recorded one and its exam exists. Otherwise the checkpoint is
    ranked with the code's ranking code. The code's stage is built with the run's ladder setting (read from whether
    its declared ladder rules are in use), so a run with ladder training is not judged without the ladder rules. A run
    folder written by older code may lack a rule's `count_key`; the code's rules are used then.
    """
    code = next((s for s in CURRICULUM if s.name == decl["name"]), None)
    if code is None:
        return exams[-1], decl
    if code.name == LEVEL0_MOVEMENT.name:
        ladder_training = any(
            r["metric"].endswith(UNUSED_TERRAIN_KINDS) and not r.get("unused") for r in decl.get("rules", [])
        )
        falling = any(r["metric"].removeprefix("fall_health_") in FALL_HEALTH_CASES for r in decl.get("rules", []))
        code = movement_stage(ladder_training, falling)
    recorded = None if status is None else status.get("best_checkpoint", status.get("checkpoint"))
    best = next((e for e in exams if recorded is not None and int(e["step"]) == int(recorded)), None)
    if best is None:
        best = best_exam(code, exams)
    return (best if best is not None else exams[-1]), {**decl, "rules": code.as_json()["rules"]}


def _margin_text(c: dict[str, Any]) -> str:
    """The margin cell text: the signed margin with its unit, or a plain statement at the best possible value."""
    if c.get("ideal"):
        return "best possible"
    if c.get("tie"):
        return "tie"
    unit = c.get("unit", "")
    return f"{c['achieved']:+.3f}{escape(unit)}"


def _verdict_text(c: dict[str, Any]) -> str:
    text = _verdict_core(c)
    # The verdict stays what the rule gives; the mark says it rests on too few distinct ladders.
    return f"{text} (too small a sample: few distinct ladders)" if c.get("small_sample") else text


def _verdict_core(c: dict[str, Any]) -> str:
    if c.get("flaw"):
        # The rule is judged against the floor (or ceiling); the flaw stays visible so a weak benchmark is noticed.
        verdict = "✔ holds" if c["ok"] else "✘ fails"
        line = "ceiling" if c.get("better") == "lower" else "floor"
        return f"{verdict}: flawed benchmark, judged against its {line} {number(c['judged_at'])} ({escape(c['flaw'])})"
    if c.get("tie"):
        gap = c["got"] - c["ref"]
        return f"✓ tie within noise ({gap:+.3f}, band ±{number(c['tie_band'])})".replace("-", "\u2212")
    return "✔ holds" if c["ok"] else "✘ fails"


def _urgency_sections(st: dict[str, Any]) -> list[str]:
    margins = st.get("urgency_margins")
    return [_section("03", "Does it pass at every urgency?", _urgency_table(margins))] if margins else []


def _weapon_sections(st: dict[str, Any]) -> list[str]:
    rows = st.get("weapon_rows")
    return [_section("03b", "Does it pass on every held-out weapon?", _weapon_table(rows))] if rows else []


def _class_sections(st: dict[str, Any]) -> list[str]:
    rows = st.get("class_rows")
    return [_section("03c", "Does it pass on every weapon class?", _weapon_table(rows, "class"))] if rows else []


def _weapon_table(rows: list[dict[str, Any]], key: str = "weapon") -> str:
    """One row for each held-out weapon (or weapon class, with `key="class"`): the learner's score, the benchmark's
    score and the verdict."""
    body = []
    for row in rows:
        learner = "" if row["learner"] is None else number(row["learner"])
        benchmark = "" if row["benchmark"] is None else number(row["benchmark"])
        body.append(
            f'<tr><td>{escape(row[key])}</td><td class="num">{learner}</td><td class="num">{benchmark}</td>'
            f"<td>{'passes' if row['passed'] else 'does not pass'}</td></tr>"
        )
    return (
        f"<table><thead><tr><th>{'Class' if key == 'class' else 'Weapon'}</th><th>Learner</th><th>Benchmark</th>"
        "<th>Verdict</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>"
    )


def _urgency_table(margins: dict[str, float | None]) -> str:
    """One row for each fixed urgency the exam judged: the smallest margin over the stage's rules and the verdict."""
    rows = []
    for name, margin in margins.items():
        ok = margin is not None and margin >= -PASS_TOLERANCE
        shown = "" if margin is None else number(margin)
        rows.append(
            f'<tr><td>urgency {escape(name)}</td><td class="num">{shown}</td>'
            f"<td>{'passes' if ok else 'does not pass'}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Urgency</th><th>Smallest margin</th><th>Verdict</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _rule_count(checks: list[dict[str, Any]]) -> tuple[int, int]:
    """How many of the rules in use hold, and how many there are; a rule that was not measured does not hold."""
    counted = [c for c in checks if not c.get("not_used")]
    return sum(1 for c in counted if c["ok"] and not c.get("not_measured")), len(counted)


def _rules_table(checks: list[dict[str, Any]], step: int) -> str:
    counted = [c for c in checks if not c.get("not_used")]
    unmeasured = sum(1 for c in counted if c.get("not_measured"))
    holds, total = _rule_count(checks)
    rows = []
    for c in checks:
        if c.get("not_used"):
            continue
        if c.get("not_measured"):
            rows.append(
                f'<tr><td class="rule">{escape(c["rule"]["text"])}</td><td class="num"></td><td class="num"></td>'
                f'<td class="mcell"></td><td><span class="pill{"" if c["ok"] else " no"}">'
                f"{'' if c['ok'] else '✘ blocks the pass, '}not measured: {escape(c['not_measured'])}</span></td></tr>"
            )
            continue
        # A rule against a fixed value has no reference measurement: its reference is the value itself.
        ref = c["rule"]["margin"] if c["rule"]["reference"] == "value" else c["ref"]
        if c.get("judged_at") is not None:
            ref = c["judged_at"]
        achieved = "" if c["achieved"] is None else _margin_text(c)
        width = 1.0 if c.get("ideal") else _margin_width(c)
        notes = []
        if c.get("better") == "lower":
            notes.append("lower is better")
        if c.get("episodes") is not None:
            notes.append(f"on {int(c['episodes'])} episodes")
        if c.get("band"):
            notes.append(f"noise band {number(c['band'])}{escape(c.get('unit', ''))}")
        note = f'<div class="muted rule-note">{escape(", ".join(notes))}</div>' if notes else ""
        rows.append(
            f'<tr><td class="rule">{escape(c["rule"]["text"])}{note}</td>'
            f'<td class="num" data-label="Policy">{"" if c["got"] is None else number(c["got"])}</td>'
            f'<td class="num" data-label="Reference">{"" if ref is None else number(ref)}</td>'
            f'<td class="mcell"><div class="mwrap"><span class="mbar {"pos" if c["ok"] else "neg"}" '
            f'style="--w:{width:g}" aria-hidden="true"><i></i></span>'
            f'<span class="mval {"ok" if c["ok"] else "no"}">{achieved}</span></div></td>'
            f'<td><span class="pill {"ok" if c["ok"] else "no"}">{_verdict_text(c)}</span></td></tr>'
        )
    summary = f"{holds} of {total}"
    tail = f"rules pass, {unmeasured} not measured." if unmeasured else "rules pass."
    unused = [c for c in checks if c.get("not_used")]
    unused_html = ""
    if unused:
        items = "".join(f"<li>{escape(c['rule']['text'])}</li>" for c in unused)
        unused_html = (
            '<div class="unused"><p>Not used: this run has ladder training off. '
            f"These rules are not counted above.</p><ul>{items}</ul></div>"
        )
    blocked = any(c.get("not_measured") and not c["ok"] for c in counted)
    state = "no" if holds + unmeasured < total or blocked else ("warn" if unmeasured else "ok")
    return (
        f'<div class="panel"><div class="verdict"><span class="score {state}">'
        f"{summary}</span><span>{tail}</span>"
        f'<span class="muted">Pass rule: every measured line below must hold on the best checkpoint '
        f"(step {step}).</span></div>"
        '<div class="table-wrap"><table class="rules"><thead><tr><th>Rule</th><th class="num">Policy</th>'
        '<th class="num">Reference</th><th>Margin</th><th>Verdict</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>{unused_html}"
        '<p class="scale-note">Margin bar: centred on zero (just passing); red to the left fails, green to the '
        "right holds. Bar length is the margin as a share of the reference value (or of the noise band when the "
        "reference is zero), full at ±60%. A statistic that counts bad events and is zero in both shows "
        "&ldquo;best possible&rdquo; and a full bar. Margins carry their unit: seconds for time, a fraction "
        "for rates.</p></div>"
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
    # The scripted controller's return on the held-out exam episodes, from the latest exam that has one.
    scripted = next(
        (v for e in reversed(_exams_of(run, stage)) if (v := _score(e, "holdout", "scripted", "return")) is not None),
        None,
    )
    if scripted is not None and "return" in metrics:
        learn.append(
            '<p class="muted">The line "scripted controller (exam episodes)" on the return chart is the scripted '
            "controller's return on the held-out exam episodes, from the newest exam that has one. The "
            "training return is "
            "measured on training episodes, so the comparison is approximate.</p>"
        )
    # The last cloning row is where PPO takes over; a stage that does not clone has none.
    cloned = [float(r["step"]) for r in rows if r.get("phase") == "bc" and base._is_number(r.get("step"))]
    switch = max(cloned) if cloned else None
    if switch is not None:
        learn.append(
            '<p class="muted">Up to the dashed line the policy copies the scripted controller (behaviour cloning). '
            "The return there is measured, not optimised: it is the cloned policy's score, and PPO starts to "
            "raise it after the line.</p>"
        )
    groups: dict[str, list[str]] = {}
    unfilled: list[tuple[str, str]] = []
    for key, metric in metrics.items():
        info = help_for(key)
        name_ = info.variant_label if info else str(metric["label"])
        points = _train_points(rows, key)
        exam_points = tuple(
            (float(e["step"]), v)
            for e in _exams_of(run, stage)
            if (v := _score(e, "training", "policy", key)) is not None
        )
        if not points and not (rows and exam_points):
            unfilled.append((name_, _no_training_reason(run, state, rows)))
            continue
        title = f"{name_} {_trend([p[1] for p in (points or exam_points)], metric['better'])}"
        if key == "return" and points:
            title += (
                " (training: own-stage episodes, sampled actions)"
                if _has_own_return(rows)
                else " (training: whole batch, older run)"
            )
        chart = line_chart(
            title,
            [Series("train", points, bad=_bad(_marks(run, stage, key))), Series("exam", exam_points)],
            [HLine("bench", scripted, "scripted controller (exam episodes)")]
            if key == "return" and scripted is not None
            else [],
            better=metric["better"],
            switch=switch,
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


def _has_own_return(rows: list[dict[str, Any]]) -> bool:
    return any(base._is_number(r.get("own_return")) for r in rows)


def _train_points(rows: list[dict[str, Any]], key: str) -> tuple[tuple[float, float], ...]:
    """The training curve of `key`. The training return is drawn from `own_return` (the stage's own episodes, the
    exam's reward); a run that has none draws the whole-batch `return`."""
    column = "own_return" if key == "return" and _has_own_return(rows) else key
    return tuple((float(r["step"]), float(r[column])) for r in rows if base._is_number(r.get(column)))


def _regression_list(run: Run, name: str) -> str:
    """Every drop below the best checkpoint of one stage (the overview names only the worst sustained one)."""
    every = [r for r in _regressions(run) if r.stage == name]
    if not every:
        return ""
    items = "".join(
        f'<li>{escape(r.text)}. <a href="checkpoints.html#ckpt-{r.step}">See the checkpoint</a>'
        f"{_watch(run, r.step)}.</li>"
        for r in every
    )
    return (
        f'<details class="regression-list"><summary>All {len(every)} drops below the best checkpoint</summary>'
        f"<ul>{items}</ul></details>"
    )


def _retention_section(st: dict[str, Any]) -> str:
    """The exams of the earlier stages on this stage's best checkpoint: one row each, with the verdict."""
    kept = st.get("retention") or []
    rehearsal = st.get("rehearsal")
    note = ""
    if rehearsal:
        stages = ", ".join(f"{stage_title(n)} ({count} per batch)" for n, count in rehearsal["episodes"].items())
        note = f"<p>Each training batch holds episodes of the earlier stages: {escape(stages)}.</p>"
    if not kept:
        return _section("01b", "Did it forget the earlier stages?", note) if note else ""
    rows: list[str] = []
    for r in kept:
        verdict = "still passes" if r["passes"] else "within its noise band" if r["within_noise_band"] else "forgotten"
        if r["retained"] and r["passes"] is False and not r["within_noise_band"]:
            verdict = "kept"
        value = "" if r["value"] is None else number(r["value"])
        own = "" if r["own_best"] is None else number(r["own_best"])
        rows.append(
            f'<tr><td class="rule">{escape(stage_title(r["stage"]))}</td><td class="num">{value}</td>'
            f'<td class="num">{own}</td><td><span class="pill {"ok" if r["retained"] else "no"}">'
            f"{escape(verdict)}</span></td></tr>"
        )
        for rule in r.get("rules") or []:
            rv = "" if rule["value"] is None else number(rule["value"])
            ro = "" if rule["own_best"] is None else number(rule["own_best"])
            rv_text = "kept" if rule["retained"] else "forgotten"
            rows.append(
                f'<tr class="sub"><td class="rule">&nbsp;&nbsp;{escape(str(rule["metric"]))}</td>'
                f'<td class="num">{rv}</td><td class="num">{ro}</td><td><span class="pill '
                f'{"ok" if rule["retained"] else "no"}">{rv_text}</span></td></tr>'
            )
    table = (
        "<table><thead><tr><th>Earlier stage</th><th>Main metric now</th><th>Its own best</th><th>Verdict</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )
    return _section("01b", "Did it forget the earlier stages?", note + table)


def _retention_charts(run: Run, name: str) -> str:
    """One chart per earlier stage: its main metric on this stage's checkpoints, its own best as a reference line
    with the edge of the noise band, and a mark where a checkpoint forgot it."""
    charts: list[str] = []
    mine = [r for r in run.retention if r.get("during") == name]
    for stage in dict.fromkeys(str(r["stage"]) for r in mine):
        rows = sorted((r for r in mine if r["stage"] == stage), key=lambda r: r["step"])
        points = tuple((float(r["step"]), float(r["value"])) for r in rows if base._is_number(r.get("value")))
        own, band = rows[-1].get("own_best"), rows[-1].get("band")
        lines: list[HLine] = []
        if base._is_number(own):
            lines.append(HLine("bench", float(own or 0.0), "its own best"))
            if base._is_number(band):
                decl = next((d for d in run.stages if d["name"] == stage), {})
                main = next((m for m in decl.get("metrics", []) if m["key"] == rows[-1].get("metric")), None)
                sign = -1.0 if main is None or main["better"] == "higher" else 1.0
                lines.append(HLine("thr", float(own or 0.0) + sign * float(band or 0.0), "edge of the noise band"))
        forgot = tuple((float(r["step"]), "forgot") for r in rows if r.get("retained") is False)
        title = f"{stage_title(stage)}: " + (f"forgotten at {len(forgot)} checkpoint(s)" if forgot else "kept")
        charts.append(line_chart(title, [Series("hold", points, bad=forgot)], lines))
    if not charts:
        return ""
    return _section(
        "01c",
        "Earlier skills on this stage's checkpoints",
        f'<div class="charts spaced">{"".join(charts)}</div>',
    )


def failed_before(run: Run, name: str) -> str | None:
    """The nearest earlier failed stage when `name` has started (the run went on past that failure)."""
    names = [str(d["name"]) for d in run.stages]
    if name not in names or _state(run, name).get("state", "not started") == "not started":
        return None
    for earlier in reversed(names[: names.index(name)]):
        if _state(run, earlier).get("state") == "failed":
            return earlier
    return None


def _started_note(run: Run, name: str) -> str:
    text = _started_after(run, name)
    return f'<div class="muted small started-after">{escape(text)}</div>' if text else ""


def _started_after(run: Run, name: str) -> str:
    earlier = failed_before(run, name)
    return f"started after {stage_title(earlier)} failed" if earlier else ""


def _state_line(entry: dict[str, Any], state: str, after: str = "") -> str:
    """The state of a stage in words, then `after` when it is set."""
    line = _state_words(entry, state)
    return f"{line} · {after}" if after else line


def _state_text(run: Run, name: str, entry: dict[str, Any], state: str) -> str:
    return _state_line(entry, state, _started_after(run, name))


def _state_words(entry: dict[str, Any], state: str) -> str:
    """The state of a stage in words; a stage that passed but has not plateaued says it still trains."""
    if state == "training" and isinstance(entry.get("activity"), str):
        return f"{STATE_MARK[state]}: {entry['activity']}"
    if state == "training" and entry.get("passed") is True and entry.get("plateaued") is False:
        flat, window = entry.get("plateau_flat"), entry.get("plateau_window")
        if isinstance(flat, int) and isinstance(window, int) and not isinstance(flat, bool):
            return f"passed: training until it plateaus ({flat} of {window} checkpoints flat)"
        return "passed: training until it plateaus"
    if entry.get("ended_by_request") is True and state in ("passed", "failed"):
        return f"{STATE_MARK[state]} (ended by request)"
    if state == "failed" and entry.get("continued") is True:
        return f"{STATE_MARK[state]} (continued)"
    return STATE_MARK[state]


def _continued(run: Run) -> list[str]:
    """The stages the run went on past after they failed, in curriculum order."""
    return [
        str(s["name"])
        for s in run.stages
        if _state(run, str(s["name"])).get("state") == "failed" and _state(run, str(s["name"])).get("continued") is True
    ]


def _end_stage_command(run: Run, name: str, state: str) -> str:
    """The copyable command that ends a stage being trained at its next checkpoint."""
    if state != "training":
        return ""
    command = f"mapgen sim train end-stage --run-dir {run.folder} --stage {name}"
    return (
        '<p class="muted">End this stage at its next checkpoint and go on to the next one:</p>'
        f'<div class="codebox"><code>{escape(command)}</code><button class="btn copy" type="button">Copy</button></div>'
    )


def _pinned_section(run: Run) -> str:
    """The lower-level checkpoints the run pinned, with the badge the single-run dashboard shows; empty when none."""
    rows = []
    for pin in base.pins_of(run.info):
        kind = "regression" if pin["badge"] == "stale" else "pending"
        badge = f' <span class="badge {kind}">[{escape(pin["badge"])}]</span>' if pin["badge"] else ""
        what = f"sha256 <code>{escape(pin['sha256'])}</code>" if pin["sha256"] else escape(pin["source"] or "not known")
        detail = "".join(
            f"<dt>{title}</dt><dd>{escape(pin[key])}</dd>"
            for title, key in (
                ("Fingerprint", "fingerprint"),
                ("Fields that differ", "fields"),
                ("Reason", "reason"),
                ("Failing exam rules", "failing"),
            )
            if pin[key]
        )
        rows.append(f"<dt>{escape(pin['label'])}</dt><dd>{what}{badge}</dd>{detail}")
    if not rows:
        return ""
    return _section(
        "PIN", "Pinned lower-level checkpoint", f'<div class="panel"><dl class="kv">{"".join(rows)}</dl></div>'
    )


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
        f'</span><div class="title-row"><h1>{escape(stage_title(name))}</h1>'
        f"{_badge(state, activity=st.get('activity'))}</div>"
        f'<p class="muted"><code>{escape(name)}</code> · {escape(level)} · '
        f"{escape(_state_text(run, name, st, state))}</p></div>",
        _end_stage_command(run, name, state),
        _pinned_section(run),
    ]
    body.append(_section("01", "Is it still learning?", _learning(run, state, metrics, rows, name)))
    body.append(_regression_list(run, name))
    body.append(_retention_section(st))
    body.append(_retention_charts(run, name))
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
        last, rule_decl = _judged_exam(decl, exams, st)
        checks = _check(rule_decl, last, warm, st.get("rule_results"))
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
                (f'<p class="empty">{escape(str(st["not_passed_reason"]))}</p>' if st.get("not_passed_reason") else "")
                + _rules_table(checks, int(last["step"]))
                + f'<div class="charts spaced">{"".join(charts)}</div>'
                + _empty_group(empty_exam),
            )
        )
        body.extend(
            [*_urgency_sections(st), *_weapon_sections(st), *_class_sections(st), *_extra_sections(exams, decl)]
        )
    body.extend(
        [
            _section("05", "Replays", _replay_links(run, exams, name)),
            _observations_section(run, decl),
            _concentration_section(rows, decl),
            _balance_section(run, decl),
            *(
                [_section("07", "How does it do at each range?", table)]
                if exams and (table := _ranges(exams[-1]))
                else []
            ),
            _league_section(run, decl),
        ]
    )
    return _page(run, name, "index.html", "".join(body))


STOP_FAMILIES: Final = ("final_distance", "final_distance_p90", "closest_distance")


def _stopping(exams: list[dict[str, Any]]) -> str:
    """Charts of the distance to the goal that the exam records, per kind of ground, with the reach radius."""
    radius = next(
        (r for e in reversed(exams) if (r := _score(e, "holdout", "policy", "reach_radius")) is not None), None
    )
    groups = []
    for family in STOP_FAMILIES:
        info = help_for(family)
        assert info is not None
        charts = []
        for suffix in ("", *(f"_{k}" for k in TERRAIN_KINDS)):
            key = family + suffix
            series = []
            for cls, split, who in (("train", "training", "policy"), ("hold", "holdout", "policy")):
                points = tuple((float(e["step"]), v) for e in exams if (v := _score(e, split, who, key)) is not None)
                series.append(Series(cls, points))
            if not any(s.points for s in series):
                continue
            lines = [] if radius is None else [HLine("thr", radius, f"reach radius {radius:g}")]
            label = help_for(key)
            charts.append(
                line_chart(
                    label.variant_label if label else key,
                    series,
                    lines,
                    better="lower",
                    sub=label.description if label else None,
                )
            )
        if charts:
            groups.append(
                f'<div class="metric-group"><h3 class="metric-head">{escape(info.label)}</h3>'
                f'<p class="muted">{escape(info.description)}.</p><div class="charts">{"".join(charts)}</div></div>'
            )
    return "".join(groups)


RANGE_COLUMNS: Final = (
    ("hit_rate", "Hit rate", True),
    ("time_to_first_hit", "Time to first hit (s)", False),
    ("reach_rate", "Reach rate", True),
)


def _fallback_cells(exam: dict[str, Any], who: str, name: str) -> str:
    """The setup draws of a bucket and how many fell back to any area (the map held no area in the bucket). A
    bucket with draws that all or partly fell back is marked, never silent."""
    drawn = _score(exam, "holdout", who, f"range_episodes_drawn_{name}")
    fell = _score(exam, "holdout", who, f"range_fallbacks_{name}")
    if drawn is None or fell is None:
        return '<td class="num">not measured</td><td class="num">not measured</td>'
    flag = (
        f'<span class="badge regression">✘ {int(fell)} of {int(drawn)} fell back to another range</span>'
        if fell > 0
        else "none"
    )
    return f'<td class="num">{int(drawn)}</td><td class="num fell-back">{flag}</td>'


def _ranges(exam: dict[str, Any]) -> str:
    """A table of the exam results of each range bucket, with the episode count, for the policy and the scripted
    benchmark on the hold-out maps. A value that the exam did not measure reads "not measured", never 0."""
    rows = []
    for name in RANGE_NAMES:
        for who, label in (("policy", "policy"), ("scripted", "scripted benchmark")):
            count = _score(exam, "holdout", who, f"episodes_{name}")
            if count is None:
                continue
            cells = []
            for family, _, is_share in RANGE_COLUMNS:
                value = _score(exam, "holdout", who, f"{family}_{name}") if count > 0 else None
                text = "not measured" if value is None else (f"{value * 100:.1f}%" if is_share else number(value))
                cells.append(f'<td class="num">{text}</td>')
            cells.append(_fallback_cells(exam, who, name))
            rows.append(
                f"<tr><td>{escape(name)} ({escape(RANGE_SPANS[name])} units)</td><td>{label}</td>"
                f'<td class="num">{int(count)}</td>{"".join(cells)}</tr>'
            )
    if not rows:
        return ""
    head = "".join(f"<th>{escape(label)}</th>" for _, label, _ in RANGE_COLUMNS)
    return (
        '<p class="muted">The range is the distance from the bot to its target (or goal) when the episode began.</p>'
        f"<table><thead><tr><th>Range</th><th>Bot</th><th>Episodes</th>{head}"
        "<th>Drawn</th><th>Fell back</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _extra_sections(exams: list[dict[str, Any]], decl: dict[str, Any]) -> list[str]:
    stop, skills = _stopping(exams), _skills(exams[-1], decl)
    return [
        *([_section("03", "How near does the bot stop to its goal?", stop)] if stop else []),
        *([_section("04", "Which skill settings are weak?", skills)] if skills else []),
    ]


def _balance_section(run: Run, decl: dict[str, Any]) -> str:
    """How lopsided each level-1 setup is, when the run folder holds the exam's balance."""
    table = balance_section(run.folder) if int(decl.get("level", 0)) == 1 else ""
    return _section("09", "Which setups are lopsided? (scripted win share by side)", table) if table else ""


def _observations_section(run: Run, decl: dict[str, Any]) -> str:
    """The exam observations of a level-1 stage, when the run folder holds them."""
    table = observations_section(run.folder) if int(decl.get("level", 0)) == 1 else ""
    return _section("06", "What did the bots do? (exam observations)", table) if table else ""


def _concentration_section(rows: list[dict[str, Any]], decl: dict[str, Any]) -> str:
    """The damage-concentration charts of a level-1 stage, when its rows hold them."""
    charts = concentration_charts(rows) if int(decl.get("level", 0)) == 1 else ""
    return (
        _section("10", "Did the damage focus on the kill? (share of damage into enemies who died)", charts)
        if charts
        else ""
    )


def _league_section(run: Run, decl: dict[str, Any]) -> str:
    """The win rate against each league member of a level-1 stage, when the run folder holds it."""
    table = league_section(run.folder) if int(decl.get("level", 0)) == 1 else ""
    return _section("08", "Does the league cycle? (win rate against each pool member)", table) if table else ""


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


NO_REPLAY_STAGES: Final = frozenset({"level0-5-grenades"})  # an episode is one throw: no track for the player


def _best_step(run: Run, stage: str) -> int | None:
    """The checkpoint `stages.json` names as the stage's best now, or None when it names none."""
    value = _state(run, stage).get("best_checkpoint")
    return int(value) if isinstance(value, int | float) and base._is_number(value) else None


def _best_mark(run: Run, stage: str, step: int) -> str:
    """A badge on the stage's best checkpoint: "best so far" while it trains, the verdict once it has finished."""
    if _best_step(run, stage) != step:
        return ""
    state = str(_state(run, stage).get("state", ""))
    text = {"passed": "handed on", "failed": "failed at best", "capped": "handed on at the cap"}.get(
        state, "best so far"
    )
    if _state(run, stage).get("ended_by_request") is True and state in ("passed", "failed"):
        text = "ended by request"
    why = "The stage's best checkpoint."
    decl = next((d for d in run.stages if d.get("name") == stage), None)
    exams = _exams_of(run, stage)
    key = (decl.get("main_metric") if decl else None) or "return"
    if exams:
        now = next((e for e in exams if int(e["step"]) == step), None)
        got = None if now is None else _score(now, "holdout", "policy", str(key))
        first = _score(exams[0], "holdout", "policy", str(key))
        if got is not None:
            why = f"Best on {key}: {number(got)}" + (
                "." if first is None else f", {got - first:+.3f} from the first exam ({number(first)})."
            )
    return f'<span class="badge best" title="{escape(why, quote=True)}">{escape(text)}</span>'


def _replay_links(run: Run, exams: list[dict[str, Any]], stage: str = "") -> str:
    if stage in NO_REPLAY_STAGES:
        return '<p class="empty">Grenade episodes are single throws, so this stage has no replay.</p>'
    items = []
    best = _best_step(run, stage)
    for exam in exams:
        step = int(exam["step"])
        stem = f"step-{step:08d}"
        links = "".join(_replay_files(run, stem))
        mark = _best_mark(run, stage, step)
        cls = ' class="best"' if mark else ""
        ident = ' id="best-replays"' if mark else ""
        items.append(
            f'<li{cls}{ident}><a class="ck" href="checkpoints.html#ckpt-{step}">checkpoint {step}</a>{mark}{links}</li>'
        )
    if not items:
        return '<p class="empty">No replays yet.</p>'
    jump = ""
    if best is not None and any(int(e["step"]) == best for e in exams):
        jump = '<p><a href="#best-replays">best checkpoint\'s replays</a></p>'
    return f'{jump}<ul class="replays">{"".join(items)}</ul>'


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
    href = {k: escape(player.link(step, episode=int(k) if k.isdigit() else None), quote=True) for k in ids}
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
            label = "download replay data" if suffix == ".json" else path.name
            links.append(
                f'<a class="btn" href="{_link(path, run)}" title="{escape(path.name, quote=True)}">{escape(label)}</a>'
            )
    if step in run.replay_steps:  # the player opens only checkpoints that have a usable replay
        links.append(_episode_picker(run, stem))
    return links


def _main_metric(run: Run, stage: str) -> dict[str, Any] | None:
    """The metric of the stage's first pass rule."""
    decl = next((d for d in run.stages if d["name"] == stage), None)
    if decl is None or not decl["rules"]:
        return None
    key = decl["rules"][0]["metric"]
    return next((m for m in decl["metrics"] if m["key"] == key), None)


@dataclass(frozen=True)
class Standing:
    """The main metric of one checkpoint against the best earlier checkpoint of its stage."""

    value: float
    best: float | None  # None for the first checkpoint of the stage
    below: bool  # worse than the best by more than chance
    drop: bool  # the first checkpoint below this best: the only one that gets a red mark


def _standings(run: Run, stage: str) -> dict[int, Standing]:
    """The one regression rule of the checkpoint page: the stage's main metric falls out of the noise band of its best
    so far. Each best is lost once, so a stage that never gets back to it has one mark, not one for each checkpoint."""
    metric = _main_metric(run, stage)
    found: dict[int, Standing] = {}
    if metric is None:
        return found
    sign = 1.0 if metric["better"] == "higher" else -1.0
    best: float | None = None
    lost = False  # whether the current best already has its mark
    for exam in _exams_of(run, stage):
        value = _score(exam, "training", "policy", metric["key"])
        if value is None:
            continue
        below = best is not None and sign * (best - value) > _noise_band(exam, metric["key"], best)
        found[int(exam["step"])] = Standing(value, best, below, below and not lost)
        lost = lost or below
        if best is None or sign * (value - best) > 0:
            best, lost = value, False
    return found


def _replay_cell(run: Run, step: int) -> str:
    """A link to the replay, or the reason why there is none."""
    if step in run.replay_steps:
        return (
            f'<a class="play" href="{player.link(step)}" title="Watch this checkpoint\'s replay" '
            f'aria-label="Watch the replay of step {step}">▶</a>'
        )
    path = run.folder / "replays" / f"step-{step:08d}.json"
    size = path.stat().st_size if path.is_file() else 0
    if size > player.MAX_BYTES:
        mib = 1 << 20
        return (
            f'<span class="muted" title="The player opens files up to {player.MAX_BYTES // mib} MiB. '
            f'Tick the checkpoint to download the file.">too large ({size / mib:.0f} MiB)</span>'
        )
    return f'<span class="muted">{"not readable" if size else "none"}</span>'


def _stage_group(run: Run, stage: str, exams: list[dict[str, Any]], is_open: bool) -> str:
    """One stage of the checkpoint page: a line that sums it up, and a table with one row for each checkpoint."""
    state = _state(run, stage).get("state", "not started")
    state = state if state in STATES else "not started"
    decl = next((d for d in run.stages if d["name"] == stage), None)
    metric = _main_metric(run, stage)
    standings = _standings(run, stage)
    facts = [f"{len(exams)} checkpoint{'' if len(exams) == 1 else 's'}"]
    holds: dict[int, tuple[int, int]] = {}
    if decl is not None and decl["rules"]:
        st = _state(run, stage)
        judged, rule_decl = _judged_exam(decl, exams, st)
        best_step = int(judged["step"])
        holds = {int(e["step"]): _rule_count(_check(rule_decl, e, exams[0])) for e in exams}
        holds[best_step] = _rule_count(_check(rule_decl, judged, exams[0], st.get("rule_results")))
        facts.append(f"best: step {best_step}, {holds[best_step][0]} of {holds[best_step][1]} rules hold")
    drops = sum(1 for s in standings.values() if s.drop)
    if drops:
        facts.append(f"{drops} regression{'' if drops == 1 else 's'}")
    rows = []
    for exam in exams:
        step = int(exam["step"])
        standing = standings.get(step)
        gap = below = ""
        if standing is not None and standing.best is not None:
            below = " below" if standing.below else ""
            gap = f"{standing.value - standing.best:+.3g}"
        values = [_score(exam, s, "policy", metric["key"]) if metric else None for s in ("training", "holdout")]
        scores = "".join(f'<td class="num">{"" if v is None else number(v)}</td>' for v in values)
        mark = '<span class="badge regression">✘ regression</span>' if standing is not None and standing.drop else ""
        rule_text = f"{holds[step][0]} of {holds[step][1]}" if step in holds else ""
        rows.append(
            f'<tr{" class=regression" if mark else ""} data-row="{step}">'
            f'<td><label class="pick-wrap"><input type="checkbox" class="pick" value="{step}" '
            f'aria-label="Show step {step}"></label></td>'
            f'<td class="num step"><a href="#ckpt-{step}">{step}</a></td>{scores}'
            f'<td class="num">{rule_text}</td><td class="num{below}">'
            f"{gap}</td><td>{mark}{_best_mark(run, stage, step)}</td><td>{_replay_cell(run, step)}</td></tr>"
        )
    label = "Main metric" if metric is None else f"{escape(metric['label'])} {ARROW[metric['better']]}"
    return (
        f'<details class="stage-group" id="checkpoints-{slug(stage)}"{" open" if is_open else ""}>'
        f'<summary title="{escape(stage, quote=True)}"><b>{escape(stage_title(stage))}</b>{_badge(state)}'
        f'<span class="facts">{escape(" · ".join(facts))}</span></summary>'
        '<div class="table-wrap"><table><thead><tr><th>Show</th><th class="num">Step</th>'
        f'<th class="num">{label}<br>training</th><th class="num">{label}<br>hold-out</th>'
        '<th class="num">Rules that hold</th><th class="num">From best so far</th><th>Mark</th><th>Replay</th></tr>'
        f"</thead><tbody>{''.join(rows)}</tbody></table></div>"
        f'<p><a href="stage-{slug(stage)}.html">All charts of this stage</a></p></details>'
    )


def _stage_groups(run: Run) -> str:
    stages = list(dict.fromkeys(str(e.get("stage", "")) for e in run.exams))
    # The last stage is the one a reader comes for; the others open with a click.
    return "".join(_stage_group(run, s, _exams_of(run, s), s == stages[-1]) for s in stages)


def _hold_out_gaps(run: Run) -> tuple[list[tuple[float, float]], list[tuple[float, str]], int]:
    """The gap between the training and the hold-out score of each checkpoint in % of the training score, a mark where
    it grows, and how many checkpoints have no gap: their training score is zero, or too near to it for its noise."""
    gaps: list[tuple[float, float]] = []
    marks: list[tuple[float, str]] = []
    skipped = 0
    for decl in run.stages:
        if not decl["rules"]:
            continue
        key = decl["rules"][0]["metric"]
        best: tuple[int, float] | None = None
        lost = False  # as in `_standings`: one mark for each best
        for exam in _exams_of(run, decl["name"]):
            step = int(exam["step"])
            t, h = _score(exam, "training", "policy", key), _score(exam, "holdout", "policy", key)
            if t is None or h is None:
                continue
            noise = _noise_band(exam, key, t)
            if abs(t) <= noise:
                skipped += 1
                continue
            gap = abs(t - h) / abs(t) * 100
            gaps.append((float(step), gap))
            wide = best is not None and gap - best[1] > (noise + noise_band(exam, "holdout", key, h)) / abs(t) * 100
            if best is not None and wide and not lost:
                marks.append(
                    (
                        float(step),
                        f"Hold-out gap grew to {gap:.1f}% at step {step}, from the best {best[1]:.1f}% "
                        f"at step {best[0]} ({decl['name']}); better ↓",
                    )
                )
            lost = lost or wide
            if best is None or gap < best[1]:
                best, lost = (step, gap), False
    return sorted(gaps), sorted(marks), skipped


def _gap_section(run: Run) -> str:
    gaps, marks, skipped = _hold_out_gaps(run)
    left_out = (
        f"{skipped} checkpoint{' has' if skipped == 1 else 's have'} no gap (n/a): the training score is zero or "
        "within its noise of zero."
        if skipped
        else ""
    )
    if not gaps:
        return _section("GAP", "Is the bot memorising maps?", f'<p class="empty">{left_out}</p>') if skipped else ""
    chart = line_chart(
        f"Hold-out differs from training by {gaps[-1][1]:.1f}% at step {gaps[-1][0]:.0f}",
        [Series("hold", tuple(gaps), bad=tuple(marks))],
        [],
        "step (gap in %)",
        unit="%",
        better="lower",
        sub=(
            "Exam score on maps the bot trains on against maps it never sees, as the gap in % of the training "
            "score. If the training score rises and the hold-out score does not, the bot is memorising maps, "
            "not learning. A falling line is good: hold-out is keeping up with training. " + left_out
        ).strip(),
        floor_zero=True,
    )
    return _section("GAP", "Is the bot memorising maps?", f'<div class="charts wide">{chart}</div>')


def _checkpoint_card(run: Run, exam: dict[str, Any], decl: dict[str, Any] | None, regressed: bool) -> str:
    """Every exam score of one checkpoint; the page shows the cards of the checkpoints that are ticked."""
    step, stage = int(exam["step"]), str(exam.get("stage", ""))
    rows = []
    for metric in decl["metrics"] if decl else []:
        cells = "".join(
            f'<td class="num">{"" if (v := _score(exam, split, who, metric["key"])) is None else number(v)}</td>'
            for split in ("training", "holdout")
            for who in ("policy", "scripted")
        )
        rows.append(f'<tr><td class="metric">{escape(metric["label"])}</td>{cells}</tr>')
    best = _best_mark(run, stage, step)
    flag = ('<span class="badge regression">✘ regression</span>' if regressed else "") + best
    links = "".join(_replay_files(run, f"step-{step:08d}"))
    return (
        f'<section class="ckpt{" regression" if regressed else ""}{" best" if best else ""}" '
        f'id="ckpt-{step}" data-step="{step}">'
        f'<div class="ckpt-head"><div><div class="ckpt-step"><small>Step</small>{step}</div>'
        f'<div class="stage-name" title="{escape(stage, quote=True)}">{escape(stage_title(stage))}</div></div>'
        f'<div class="ckpt-tools">{flag}</div></div>'
        '<div class="table-wrap"><table><thead><tr><th rowspan="2"></th><th colspan="2" class="grp train">'
        'Training</th><th colspan="2" class="grp hold">Hold-out</th></tr><tr><th class="num">policy</th>'
        '<th class="num">scripted</th><th class="num">policy</th><th class="num">scripted</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div><div class="foot">{links}</div></section>'
    )


def _checkpoints(run: Run) -> str:
    decls = {d["name"]: d for d in run.stages}
    drops = {step for name in decls for step, s in _standings(run, name).items() if s.drop}
    cards = "".join(
        _checkpoint_card(run, exam, decls.get(str(exam.get("stage"))), int(exam["step"]) in drops) for exam in run.exams
    )
    body = (
        '<div class="page-head"><span class="eyebrow">Checkpoint explorer</span><h1>Checkpoints</h1>'
        '<p class="lede">Open a stage and tick checkpoints to see all their scores side by side. A red mark is a '
        "regression: the stage's main metric falls below its best so far by more than chance. The checkpoints after "
        "it have no mark until there is a new best.</p></div>"
        f"{_stage_groups(run)}"
        '<div class="compare-bar"><span class="status"></span>'
        '<button id="clear-picks" class="btn" type="button">Clear</button></div>'
        f'<div class="ckpts">{cards}</div>{_gap_section(run)}'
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
        + _section(
            "COMP",
            "Compiles per checkpoint",
            f'<div class="panel">{_compile_table(run.folder)}<p>After the first checkpoint of a stage this '
            "should show nothing: a later compile means a program is built again.</p></div>",
        )
        + _section("CFG", "Config", f'<div class="panel"><table class="config">{cfg}</table></div>'),
    )


def _episode_redirect(run: Run, step: int, k: str) -> str:
    """The page of an episode: it sends the reader to the player with that episode open."""
    target = escape(player.link(step, episode=int(k) if k.isdigit() else None), quote=True)
    body = (
        '<div class="page-head"><span class="eyebrow">Replay</span>'
        f"<h1>Step {step}, episode {escape(k)}</h1></div>"
        f'<p>This episode plays in the replay player. <a class="btn primary" href="{target}">Open the player</a></p>'
    )
    return _page(
        run, "Replay episode", "checkpoints.html", body, head=f'<meta http-equiv="refresh" content="0; url={target}">'
    )


def player_page(run: Run, live: bool = False) -> str:
    body = player.page_body(run.folder, live, has_3d=run.viewer, lazy=run.lazy_replays)
    page = _page(run, "Replay player", "checkpoints.html", body)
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
                files[f"episode-{step}-{m.group(2)}.html"] = _episode_redirect(run, step, m.group(2))
    return files


def write_site(
    folder: Path, out: Path, crumb: tuple[str, str] | None = None, maps_dir: Path | None = None
) -> list[Path]:
    """Write the site into `out`; return the files written, sorted. `crumb` adds a link back to a sweep.

    `maps_dir` is a folder of `sim export-regions`: the 3D viewer of those maps is written into `out` and the
    nav links to it. Its data files come from game content, so such a site stays on this machine."""
    from mapgen.report import core_run, core_site  # noqa: PLC0415  (core_site draws with this module)

    if core_run.is_core_run(folder):
        files = core_site.build_pages(folder, crumb, viewer=maps_dir is not None)
    else:
        files = build_pages(replace(_load(folder, out, crumb=crumb), viewer=maps_dir is not None))
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in sorted(files.items()):
        (out / name).write_text(assets.stamp(text), encoding="utf-8")
        written.append(out / name)
    for asset in ASSETS:
        (out / asset).write_text(
            (Path(__file__).parent / "templates" / "site" / asset).read_text(encoding="utf-8"), encoding="utf-8"
        )
        written.append(out / asset)
    written.extend(write_icons(out))
    if maps_dir is not None:
        written += map3d.write_viewer(maps_dir, out, dashboard=True, allow_stale=True)
    return sorted(set(written))
