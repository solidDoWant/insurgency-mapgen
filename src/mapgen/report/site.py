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

import json
import os
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

from mapgen.report import dashboard as base
from mapgen.report import player
from mapgen.report.episode_schema import EpisodeSchemaError, validate_full, validate_light
from mapgen.report.site_charts import HLine, Series, bar_chart, line_chart, number
from mapgen.sim.curriculum import CURRICULUM, INSPECTOR_FIELDS, curriculum_json

STATES: Final = ("not started", "training", "exam pending", "passed", "failed")
STATE_MARK: Final = {
    "passed": "✔ passed",
    "failed": "✘ failed",
    "training": "▶ training",
    "exam pending": "… exam pending",
    "not started": "○ not started",
}
REGRESSION_DROP: Final = 0.05  # a checkpoint whose main metric is worse than the previous one by this share
STALL_POINTS: Final = 3  # a metric with this many equal last values has stalled
WEAK_SHARE: Final = 0.8  # a skill setting under this share of the best one is weak
LEVEL_NAMES: Final = {0: "Level 0: movement and aim", 1: "Level 1: skills", 2: "Level 2: commander"}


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


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "stage"


def _json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(base._read_text(path))
    except (ValueError, UnicodeDecodeError) as error:
        raise base.DashboardError(f"{path}: {error}") from error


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
    )


def _state(run: Run, name: str) -> dict[str, Any]:
    stages = run.status.get("stages", {})
    entry = stages.get(name) if isinstance(stages, dict) else None
    return entry if isinstance(entry, dict) else {"state": "not started"}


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


def _regressions(run: Run) -> set[int]:
    """Steps whose exam is worse than the previous exam of the same stage on the stage's main metric."""
    found: set[int] = set()
    for decl in run.stages:
        if not decl.get("rules"):
            continue
        key = decl["rules"][0]["metric"]
        sign = 1.0 if next(m["better"] for m in decl["metrics"] if m["key"] == key) == "higher" else -1.0
        previous: float | None = None
        for exam in _exams_of(run, decl["name"]):
            value = _score(exam, "training", "policy", key)
            if value is None:
                continue
            if previous is not None and sign * (previous - value) > REGRESSION_DROP * max(abs(previous), 1e-9):
                found.add(int(exam["step"]))
            previous = value
    return found


def _stalled(run: Run, stage: str) -> list[str]:
    rows = [r for r in run.rows if r.get("stage") == stage][-STALL_POINTS:]
    if len(rows) < STALL_POINTS:
        return []
    keys = sorted({k for r in rows for k, v in r.items() if k not in base._SPECIAL_METRICS and base._is_number(v)})
    return [k for k in keys if all(base._is_number(r.get(k)) for r in rows) and len({r[k] for r in rows}) == 1]


def _link(target: Path, run: Run) -> str:
    return quote(Path(os.path.relpath(target, run.out)).as_posix())


NAV: Final = (("index.html", "Overview"), ("checkpoints.html", "Checkpoints"), ("run.html", "Run info"))


def _page(run: Run, title: str, active: str, body: str) -> str:
    nav = "".join(
        f'<a href="{href}"{' aria-current="page"' if href == active else ""}>{label}</a>' for href, label in NAV
    )
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(title)}</title><link rel="stylesheet" href="site.css"></head><body>'
        f'<header class="top"><strong>{escape(str(run.config.get("name", run.folder.resolve().name)))}</strong>'
        f"<nav>{nav}</nav></header><main>{body}</main>"
        '<script src="site.js"></script></body></html>\n'
    )


def _timeline(run: Run) -> str:
    current = run.status.get("current")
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
                facts.append(f"Started {escape(str(st['started']))}")
            if base._is_number(st.get("duration_seconds")):
                facts.append(f"Took {_duration(float(st['duration_seconds']))}")
            if base._is_number(st.get("checkpoint")):
                facts.append(f"Exam checkpoint: step {int(st['checkpoint'])}")
            if base._is_number(st.get("margin")):
                facts.append(f"Pass margin: {float(st['margin']):+.2f}")
            cards.append(
                f'<div class="stage{" current" if decl["name"] == current else ""}">'
                f'<div class="muted">Stage {number_}</div>'
                f'<a href="stage-{slug(decl["name"])}.html">{escape(decl["name"])}</a>'
                f'<div class="badge {slug(state)}">{STATE_MARK[state]}</div>'
                + "".join(f'<div class="muted">{f}</div>' for f in facts)
                + "</div>"
            )
        parts.append(
            f'<div class="level"><h3>{escape(LEVEL_NAMES.get(level, f"Level {level}"))}</h3>'
            f'<div class="stages">{"".join(cards)}</div></div>'
        )
    return "".join(parts)


def _duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def _trend(values: list[float], better: str) -> str:
    if len(values) < 4:
        return "has too few points yet"
    sign = 1.0 if better == "higher" else -1.0
    tail = values[-max(2, len(values) // 4) :]
    span = (max(values) - min(values)) or 1.0
    change = sign * (tail[-1] - tail[0]) / span
    if change > 0.02:
        return "is still improving"
    if change < -0.02:
        return "is getting worse"
    return "has levelled off"


def overview(run: Run) -> str:
    current = run.status.get("current")
    names = [s["name"] for s in run.stages]
    where = ""
    if current in names:
        where = (
            f"Stage {names.index(current) + 1} of {len(names)}: {escape(str(current))}"
            f" · step {int(run.status.get('step', 0))}"
        )
        if base._is_number(run.status.get("eta_seconds")):
            where += f" · about {_duration(float(run.status['eta_seconds']))} left for this stage"
    alerts = []
    for step in sorted(_regressions(run)):
        alerts.append(
            f'<div class="alert bad">Regression at step {step}: <a '
            f'href="checkpoints.html#ckpt-{step}">see the checkpoint</a>{_watch(run, step)}.</div>'
        )
    if current in names:
        for key in _stalled(run, str(current)):
            alerts.append(
                f'<div class="alert">Stalled metric: <code>{escape(key)}</code>'
                f" has not changed for the last {STALL_POINTS} points.</div>"
            )
    elo = [(float(e["step"]), float(e["elo"])) for e in run.exams if base._is_number(e.get("elo"))]
    chart = ""
    if len(elo) >= 2:
        verdict = "up" if elo[-1][1] > elo[0][1] else "not up"
        chart = line_chart(
            f"Elo is {verdict}: {number(elo[0][1])} to {number(elo[-1][1])}", [Series("train", tuple(elo))], []
        )
    return _page(
        run,
        "Overview",
        "index.html",
        f"<h1>Curriculum</h1><p>{where}</p>{''.join(alerts)}{_timeline(run)}<h2>"
        f'Rating</h2><div class="charts">{chart}</div>',
    )


def _stage_page(run: Run, decl: dict[str, Any]) -> str:
    name = decl["name"]
    st = _state(run, name)
    metrics = {m["key"]: m for m in decl["metrics"]}
    rows = [r for r in run.rows if r.get("stage") == name]
    exams = _exams_of(run, name)
    bad = _regressions(run)
    body = [
        f'<h1>{escape(name)}</h1><p class="muted">{escape(LEVEL_NAMES.get(int(decl.get("level", 0)), ""))} '
        f"· {STATE_MARK.get(str(st.get('state')), STATE_MARK['not started'])}</p>"
    ]
    body.append('<h2>Is it still learning?</h2><div class="charts">')
    for key, metric in metrics.items():
        points = tuple((float(r["step"]), float(r[key])) for r in rows if base._is_number(r.get(key)))
        title = f"{metric['label']} {_trend([p[1] for p in points], metric['better'])}"
        body.append(line_chart(title, [Series("train", points)], []) if points else line_chart(metric["label"], [], []))
    body.append("</div>")
    body.append("<h2>Did this stage really pass, and by how much?</h2>")
    warm = exams[0] if exams else None
    if not exams:
        body.append('<p class="muted">No exam yet.</p>')
    else:
        last = exams[-1]
        checks = _check(decl, last, warm)
        body.append(
            f"<p>Pass rule: every line below must hold on the latest exam (step {int(last['step'])}).</p>"
            f"<table><tr><th>Rule</th><th>Policy</th><th>Reference</th><th>Margin</th><th></th></tr>"
        )
        for c in checks:
            achieved = "" if c["achieved"] is None else f"{c['achieved']:+.3f}"
            body.append(
                f"<tr><td>{escape(c['rule']['text'])}</td><td>{'' if c['got'] is None else number(c['got'])}</td>"
                f"<td>{'' if c['ref'] is None else number(c['ref'])}</td><td>{achieved}</td>"
                f'<td class="{"ok" if c["ok"] else "no"}">{"✔ holds" if c["ok"] else "✘ fails"}</td></tr>'
            )
        body.append('</table><div class="charts">')
        for rule in decl["rules"]:
            key, metric = rule["metric"], metrics[rule["metric"]]
            train = tuple(
                (float(e["step"]), v) for e in exams if (v := _score(e, "training", "policy", key)) is not None
            )
            hold = tuple((float(e["step"]), v) for e in exams if (v := _score(e, "holdout", "policy", key)) is not None)
            lines: list[HLine] = []
            check = next(
                (
                    c
                    for c in _check(decl, last, warm)
                    if c["rule"] is not None and c["rule"]["metric"] == key and c["rule"]["split"] == rule["split"]
                ),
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
            series = [Series("train", train), Series("hold", hold, marker=True, bad=frozenset(float(b) for b in bad))]
            body.append(line_chart(f"{metric['label']} {verdict} its rule{gap}", series, lines))
        body.append("</div>")
        body.append(_skills(last, decl))
    body.append("<h2>Replays</h2>" + _replay_links(run, exams))
    return _page(run, name, "index.html", "".join(body))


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
    return f'<h2>Which skill settings are weak?</h2><div class="charts">{bar_chart(title, bars)}</div>'


def _replay_links(run: Run, exams: list[dict[str, Any]]) -> str:
    items = []
    for exam in exams:
        step = int(exam["step"])
        stem = f"step-{step:08d}"
        links = [f'<a href="checkpoints.html#ckpt-{step}">checkpoint {step}</a>']
        links += _replay_files(run, stem)
        items.append(f"<li>{' · '.join(links)}</li>")
    return f"<ul>{''.join(items)}</ul>" if items else '<p class="muted">No replays yet.</p>'


def _watch(run: Run, step: int) -> str:
    """A link to the replay in the player, once the checkpoint has one."""
    if step not in player.replay_steps(run.folder):
        return ""
    return f' · <a href="{player.link(step)}">watch the replay</a>'


def _replay_files(run: Run, stem: str) -> list[str]:
    links = []
    step = int(stem[5:])
    if step in player.replay_steps(run.folder):
        links.append(f'<a href="{player.link(step)}">watch in the player</a>')
    for suffix in (".gif", ".mp4", ".json"):
        path = run.folder / "replays" / f"{stem}{suffix}"
        if path.is_file():
            links.append(f'<a href="{_link(path, run)}">{escape(path.name)}</a>')
    for light in sorted((run.folder / "replays").glob(f"{stem}.episode-*.light.json")):
        k = light.name.split(".episode-")[1].split(".")[0]
        links.append(f'<a href="episode-{int(stem[5:])}-{escape(k)}.html">inspect episode {escape(k)}</a>')
    return links


def _checkpoints(run: Run) -> str:
    bad = _regressions(run)
    decls = {d["name"]: d for d in run.stages}
    dots, cards = [], []
    for exam in run.exams:
        step = int(exam["step"])
        decl = decls.get(str(exam.get("stage")))
        mark = "✘ regression" if step in bad else ""
        dots.append(
            f'<a href="#ckpt-{step}" class="{"no" if step in bad else ""}">{step}{" ✘" if step in bad else ""}</a>'
        )
        rows = []
        for metric in decl["metrics"] if decl else []:
            key = metric["key"]
            cells = "".join(
                f"<td>{'' if (v := _score(exam, split, who, key)) is None else number(v)}</td>"
                for split in ("training", "holdout")
                for who in ("policy", "scripted")
            )
            rows.append(f"<tr><td>{escape(metric['label'])}</td>{cells}</tr>")
        cards.append(
            f'<section class="ckpt{" regression" if step in bad else ""}" id="ckpt-{step}">'
            f'<label><input type="checkbox" class="pick"> Compare</label> <strong>Step {step}</strong> '
            f'<span class="no">{mark}</span><div class="muted">{escape(str(exam.get("stage", "")))}</div>'
            "<table><tr><th></th><th>Training policy</th><th>Training "
            "scripted</th><th>Hold-out policy</th><th>Hold-out scripted</th></tr>"
            f"{''.join(rows)}</table><div>{' · '.join(_replay_files(run, f'step-{step:08d}'))}</div></section>"
        )
    gaps = []
    for exam in run.exams:
        decl = decls.get(str(exam.get("stage")))
        if not decl or not decl["rules"]:
            continue
        key = decl["rules"][0]["metric"]
        t, h = _score(exam, "training", "policy", key), _score(exam, "holdout", "policy", key)
        if t is not None and h is not None:
            gaps.append((float(exam["step"]), abs(t - h) / max(abs(t), 1e-9) * 100))
    chart = ""
    if gaps:
        chart = line_chart(
            f"Hold-out trails training by {gaps[-1][1]:.1f}% at the latest checkpoint",
            [Series("hold", tuple(gaps), marker=True, bad=frozenset(float(b) for b in bad))],
            [],
            "step (gap in %)",
        )
    body = (
        "<h1>Checkpoints</h1><p>Tick two or more checkpoints to compare them. A red mark is a regression.</p>"
        f'<div class="legend">{" ".join(dots)}</div><div class="charts">{chart}</div>'
        '<p><button id="clear-picks" type="button">Show all</button></p>'
        f'<div class="ckpts">{"".join(cards)}</div>'
    )
    return _page(run, "Checkpoints", "checkpoints.html", body)


def _run_info(run: Run) -> str:
    rows = [(str(k), json.dumps(v, sort_keys=True, default=str)) for k, v in sorted(run.config.items())]
    info = [
        ("Commit", run.info.get("commit")),
        ("Device", run.info.get("device")),
        ("Resume command", run.info.get("resume_command")),
    ]
    facts = "".join(f"<dt>{k}</dt><dd><code>{escape(str(v))}</code></dd>" for k, v in info if v)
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
    cfg = "".join(f"<tr><td>{escape(k)}</td><td><code>{escape(v)}</code></td></tr>" for k, v in rows)
    return _page(
        run,
        "Run info",
        "run.html",
        f'<h1>Run info</h1><div class="panel"><dl>{facts}</dl></div><h2>Rate '
        f'history</h2><div class="charts">{chart}</div><h2>Config</h2><table>{cfg}</table>',
    )


def _inspector(run: Run, light_path: Path, step: int, k: str) -> str:
    decls = {d["name"]: d for d in run.stages}
    body = [
        f"<h1>Replay inspector: step {step}, episode {escape(k)}</h1>",
        '<p class="mock">Mock-up: the player and its controls come later. '
        "The panels below show what one re-simulated tick holds.</p>",
    ]
    try:
        light = json.loads(base._read_text(light_path))
        validate_light(light)
    except (ValueError, EpisodeSchemaError) as error:
        return _page(
            run,
            "Replay inspector",
            "index.html",
            "".join(body) + f'<div class="note">This record is not valid: {escape(str(error))}</div>',
        )
    if step not in run.checkpoints:
        body.append(
            f'<div class="note"><strong>This replay can\'t be rebuilt.</strong> Checkpoint '
            f"{step} is no longer in the run folder, and the episode needs it.</div>"
        )
        return _page(run, "Replay inspector", "index.html", "".join(body))
    full_path = light_path.with_name(light_path.name.replace(".light.", ".full."))
    if not full_path.is_file():
        body.append('<div class="note">No instrumented output for this episode yet. It is built on demand.</div>')
        return _page(run, "Replay inspector", "index.html", "".join(body))
    full = json.loads(base._read_text(full_path))
    decl = decls.get(str(full.get("stage")))
    try:
        validate_full(full, tuple(decl["fields"]) if decl else ())
    except EpisodeSchemaError as error:
        return _page(
            run,
            "Replay inspector",
            "index.html",
            "".join(body) + f'<div class="note">This output is not valid: {escape(str(error))}</div>',
        )
    resim = full["resim"]
    if resim["status"] == "drifted":
        body.append(
            f'<div class="note"><strong>This re-run drifted.</strong> It left the recorded path by '
            f"{number(resim['max_keyframe_error'])} "
            f"units, and the limit is {number(resim['tolerance'])}. "
            "The replay is not shown, because it would be wrong.</div>"
        )
        return _page(run, "Replay inspector", "index.html", "".join(body))
    tick = len(full["ticks"]) * 3 // 5
    body.append(f"<p>Stage <code>{escape(full['stage'])}</code> · tick {tick} · bot 0 of {light['bots']}</p>")
    state = full["ticks"][tick][0]
    groups: dict[str, list[str]] = {}
    for name in full["fields"]:
        group, label = INSPECTOR_FIELDS.get(name, ("other", name))
        groups.setdefault(group, []).append(
            f"<dt>{escape(label)}</dt><dd>{escape(json.dumps(state[name], sort_keys=True))}</dd>"
        )
    for group in ("state", "level 2", "level 1", "level 0", "why", "other"):
        if group in groups:
            title = {"state": "Bot state", "why": "Why it acted (policy and observation)"}.get(
                group, f"Hierarchy: {group}"
            )
            body.append(f'<div class="panel"><h3>{escape(title)}</h3><dl>{"".join(groups[group])}</dl></div>')
    body.append("<h2>Timeline</h2>" + _strip(full, tick))
    return _page(run, "Replay inspector", "index.html", "".join(body))


def _strip(full: dict[str, Any], tick: int) -> str:
    """The strip under the replay: health, ammo and event marks of bot 0 over time."""
    n = len(full["ticks"])
    series = []
    for field, cls in (("health", "train"), ("magazine", "hold")):
        if field in full["fields"]:
            series.append(Series(cls, tuple((float(t), float(row[0][field])) for t, row in enumerate(full["ticks"]))))
    events = ", ".join(
        f"{escape(e['type'])} at tick {e['tick']}"
        for e in sorted(full["events"], key=lambda e: (e["tick"], e["type"], e["bot"]))
    )
    chart = (
        line_chart(f"Health and ammo of bot 0 over {n} ticks (selected tick {tick})", series, [], "tick")
        if series
        else ""
    )
    return (
        f'<div class="charts">{chart}</div><p>Events: {events or "none"}</p>'
        '<p class="mock">Colours here: blue is health, orange is magazine ammo.</p>'
    )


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
    for light in (
        sorted((run.folder / "replays").glob("step-*.episode-*.light.json"))
        if (run.folder / "replays").is_dir()
        else []
    ):
        m = re.match(r"step-(\d+)\.episode-([A-Za-z0-9_-]+)\.light\.json$", light.name)
        if m:
            files[f"episode-{int(m.group(1))}-{m.group(2)}.html"] = _inspector(run, light, int(m.group(1)), m.group(2))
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
