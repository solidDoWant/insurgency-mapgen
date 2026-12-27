"""The site pages of a unified-core training run: stage overview, learning curves, exams and checkpoints."""

from __future__ import annotations

import time
from html import escape
from pathlib import Path
from typing import Any, Final

from mapgen.report import core_run, player, site
from mapgen.report.site_charts import Series, line_chart, number
from mapgen.sim.metric_help import help_for

# The curves shown first, in this order; every other logged value is in a folded group.
MAIN_CURVES: Final = (
    "mean_reward",
    "explained_variance",
    "pickup_completion_rate",
    "pfsp_opponent_win_rate",
    "her_mean_reward",
    "entropy",
    "approx_kl",
    "clip_fraction",
    "value_loss",
    "policy_loss",
)


# An exam's scores mean other things than the training values of the same name: a reward is per episode here.
EXAM_LABELS: Final = {
    "win_rate": "Round win rate",
    "mean_reward": "Mean reward per episode",
    "lives_ratio": "Lives ratio",
    "kills_per_episode": "Kills per episode",
    "deaths_per_episode": "Deaths per episode",
    "objectives_per_round": "Objectives per round",
    "damage_dealt_per_episode": "Damage dealt per episode",
}
# The two conditions a pass needs, as `run_core_exam` records them.
CONDITIONS: Final = (
    ("pass.beats_random", "Beats the random baseline"),
    ("pass.beats_scripted", "Beats the scripted baseline"),
)


def _when(stamp: float) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(stamp))
    except (ValueError, OverflowError, OSError):
        return "at an unreadable time"


def label_of(key: str) -> str:
    info = help_for(key)
    return info.variant_label if info else key


def badge(state: str) -> str:
    return f'<span class="badge {core_run.BADGES[state]}">{escape(state)}</span>'


def title_of(info: dict[str, Any]) -> str:
    level = core_run.LEVELS.get(str(info.get("level")))
    return "Core training run" if level is None else site.LEVEL_NAMES[level]


def seen_text(folder: Path) -> str:
    found = core_run.last_sign(folder)
    return "none" if found is None else f"{found[0]} {_when(found[1])}"


def _table(head: list[str], rows: list[list[str]], *, whole: bool = False) -> str:
    """A table from cells that are already HTML. `whole` keeps every column but the first on one line, so
    that a narrow screen does not break a number in two."""
    keep = ' style="white-space:nowrap"' if whole else ""
    top = "".join(f"<th{keep if i else ''}>{escape(h)}</th>" for i, h in enumerate(head))
    body = "".join(
        "<tr>" + "".join(f"<td{keep if i else ''}>{c}</td>" for i, c in enumerate(row)) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table class="data"><tr>{top}</tr>{body}</table></div>'


def _verdict(exam: core_run.Exam | None) -> str:
    if exam is None:
        return "no exam"
    words = {True: "passed", False: "not passed", None: "no verdict"}[exam.passed]
    return f"{words} at {exam.checkpoint}" if exam.checkpoint else words


def _stage_table(stages: list[core_run.Stage]) -> str:
    rows = []
    for stage in stages:
        step = "none yet" if stage.step is None else str(stage.step)
        if stage.step is not None and stage.target_steps is not None:
            step = f"{stage.step} of {stage.target_steps}"
        rows.append([escape(stage.name), badge(stage.state), step, escape(_verdict(stage.exam))])
    notes = "".join(
        f'<p class="muted">stages.json records "passed" for {escape(s.name)}. The exam result says not passed, '
        "and the exam decides.</p>"
        for s in stages
        if s.recorded == "passed" and s.exam is not None and s.exam.passed is False
    )
    return _table(["Stage", "State", "Step", "Exam"], rows) + notes


def _curve(rows: list[dict[str, Any]], key: str) -> str:
    points = tuple((float(r["step"]), float(r[key])) for r in rows if core_run.is_number(r.get(key)))
    info = help_for(key)
    better = info.better if info else ""
    title = label_of(key)  # no trend words: one row is one noisy iteration, so they would follow the last one
    left_out = sum(1 for r in rows if isinstance(r.get(key), float) and not core_run.is_number(r[key]))
    sub = [info.description + "."] if info else []
    if left_out:
        sub.append(f"{left_out} value(s) are NaN or infinity and are not drawn.")
    if not points:
        return (
            f'<figure class="chart"><figcaption>{escape(title)}</figcaption>'
            f'<p class="sub">{escape(" ".join(sub))}</p><div class="empty-chart">No finite value yet.</div></figure>'
        )
    return line_chart(title, [Series("train", points)], [], better=better or None, sub=" ".join(sub) or None)


def _tiles(rows: list[dict[str, Any]]) -> str:
    tiles = []
    for key in MAIN_CURVES[:4]:
        values = [(float(r["step"]), r[key]) for r in rows if key in r]
        if not values:
            continue
        step, value = values[-1]
        shown = number(float(value)) if core_run.is_number(value) else "not finite"
        tiles.append(site._stat(label_of(key), shown, f"at step {number(step)}"))
    return f'<div class="stats kpis">{"".join(tiles)}</div>' if tiles else ""


def _curves(folder: Path, metrics: core_run.Metrics) -> str:
    rows = metrics.rows
    notes = []
    maps = core_run.run_info(folder).get("maps")
    if len({r.get("map_idx") for r in rows}) > 1:
        count = len(maps) if isinstance(maps, list) else "several"
        notes.append(f"Each step ran on one of {count} maps, so a curve also jumps with the map.")
    if metrics.unreadable:
        notes.append(f"{metrics.unreadable} line(s) of metrics.jsonl could not be read and are left out.")
    note = "".join(f'<p class="muted">{escape(n)}</p>' for n in notes)
    if not rows:
        return note + '<p class="empty">No training metrics yet: metrics.jsonl holds no step.</p>'
    keys = core_run.metric_keys(rows)
    main = [k for k in MAIN_CURVES if k in keys]
    rest = [k for k in keys if k not in main]
    out = note + _tiles(rows) + f'<div class="charts">{"".join(_curve(rows, k) for k in main)}</div>'
    if rest:
        out += (
            f'<details class="empty-group" id="other-values"><summary>{len(rest)} other logged value(s)</summary>'
            f'<div class="charts spaced">{"".join(_curve(rows, k) for k in rest)}</div></details>'
        )
    return out


def _score(exam: core_run.Exam, key: str) -> str:
    value = exam.scores.get(key)
    if value is None:
        return "not recorded"
    return escape(number(float(value)) if core_run.is_number(value) else str(value))


def _condition(exam: core_run.Exam, key: str) -> str:
    value = exam.scores.get(key)
    if isinstance(value, int | float) and value in (0, 1):
        return "yes" if value else "no"
    return "not recorded"


def _one_exam(exam: core_run.Exam) -> str:
    elo = "" if exam.elo is None else f", Elo {number(exam.elo)}"
    failed = [label.lower() for key, label in CONDITIONS if _condition(exam, key) == "no"]
    why = f"<p><strong>Failed: {escape(' and '.join(failed))}.</strong></p>" if failed else ""
    compared = [k for k in EXAM_LABELS if f"baseline.scripted.{k}" in exam.scores]
    against = [
        [EXAM_LABELS[k], _score(exam, k), _score(exam, f"baseline.scripted.{k}"), _score(exam, f"baseline.random.{k}")]
        for k in compared
    ]
    shown = {*compared, *(f"baseline.{who}.{k}" for who in ("scripted", "random") for k in compared)}
    shown |= {key for key, _ in CONDITIONS}
    rest = [
        [escape(EXAM_LABELS.get(str(k), str(k))), _score(exam, k)] for k in sorted(exam.scores) if str(k) not in shown
    ]
    return (
        f"<h3>{escape(exam.stage or 'exam')}: {escape(_verdict(exam) + elo)}</h3>{why}"
        f"{_table(['Measure', 'Model', 'Scripted', 'Random'], against, whole=True) if against else ''}"
        f"{_table(['Condition', 'Met'], [[label, _condition(exam, key)] for key, label in CONDITIONS])}"
        f"{_table(['Other score of the model', 'Value'], rest) if rest else ''}"
    )


def _exam_tables(exams: list[core_run.Exam]) -> str:
    if not exams:
        return (
            '<p class="empty">No exam result (exams.json) in this run folder. A stage whose iterations are done '
            "is finished, not passed.</p>"
        )
    return "".join(_one_exam(exam) for exam in reversed(exams))


def _head(folder: Path, heading: str) -> str:
    info = core_run.run_info(folder)
    maps = info.get("maps")
    named = ", ".join(str(m) for m in maps) if isinstance(maps, list) else str(info.get("map_name", ""))
    what = f"Maps of the last chunk: {named}. " if named else ""
    return (
        f'<div class="page-head"><span class="eyebrow">{escape(title_of(info))}</span><h1>{escape(heading)}</h1>'
        f'<p class="muted">{escape(what)}Last sign of life: {escape(seen_text(folder))}.</p></div>'
    )


def _overview(folder: Path, metrics: core_run.Metrics, stages: list[core_run.Stage]) -> str:
    return (
        _head(folder, folder.resolve().name)
        + site._section("01", "Stages", _stage_table(stages))
        + site._section("02", "Learning curves", _curves(folder, metrics))
        + site._section("03", "Exams", _exam_tables(core_run.read_exams(folder)))
    )


def _checkpoint_page(folder: Path) -> str:
    exams = {e.checkpoint: e for e in core_run.read_exams(folder)}
    rows = [
        [escape(c.name), str(c.step), escape(_verdict(exams.get(c.name)))]
        for c in reversed(core_run.checkpoints(folder))
    ]
    body = _table(["Checkpoint", "Step", "Exam"], rows) if rows else '<p class="empty">No checkpoint yet.</p>'
    if "latest" in exams:
        body += f'<p class="muted">Exam of "latest": {escape(_verdict(exams["latest"]))}.</p>'
    return _head(folder, "Checkpoints") + body


def _run_page(folder: Path) -> str:
    info = core_run.run_info(folder)
    if not info:
        return _head(folder, "Run info") + '<p class="empty">run.json cannot be read yet.</p>'
    rows = "".join(
        f"<dt>{escape(str(k))}</dt><dd>{escape('none' if v is None else str(v))}</dd>" for k, v in sorted(info.items())
    )
    note = (
        '<p class="muted">run.json is rewritten by each chunk: maps and iterations are those of the last one, '
        "so the run records no total.</p>"
    )
    return _head(folder, "Run info") + note + f'<section class="panel"><dl class="kv">{rows}</dl></section>'


def build_pages(folder: Path, crumb: tuple[str, str] | None = None, viewer: bool = False) -> dict[str, str]:
    """Every page of the site by file name."""
    metrics = core_run.read_metrics(folder)
    stages = core_run.stages(folder, time.time(), metrics.rows)
    bodies = {
        "index.html": ("Overview", _overview(folder, metrics, stages)),
        "checkpoints.html": ("Checkpoints", _checkpoint_page(folder)),
        "run.html": ("Run info", _run_page(folder)),
    }
    replays = player.replay_steps(folder)
    if replays:
        link = f'<p><a href="{player.PAGE}">Replays of the exam episodes</a></p>'
        bodies["checkpoints.html"] = ("Checkpoints", _checkpoint_page(folder) + link)
    pages = {
        name: site.shell(folder.resolve().name, crumb, title, name, body, viewer=viewer)
        for name, (title, body) in bodies.items()
    }
    if replays:
        page = site.shell(
            folder.resolve().name,
            crumb,
            "Replay player",
            "checkpoints.html",
            player.page_body(folder, False),  # no re-simulation: a core replay already holds every field
            viewer=viewer,
        )
        script = f'<script src="site.js"></script><script src="{player.SCRIPT}"></script>'
        pages[player.PAGE] = page.replace('<script src="site.js"></script>', script, 1)
    return pages
