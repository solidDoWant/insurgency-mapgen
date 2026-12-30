"""The site pages of a unified-core training run: stages, how well the model plays, exams and checkpoints."""

from __future__ import annotations

import time
from html import escape
from pathlib import Path
from typing import Any, Final

from mapgen.report import copy as texts
from mapgen.report import core_alerts, core_play, core_run, player, site
from mapgen.report.site_charts import Series, line_chart, number
from mapgen.sim.metric_help import help_for

# The curves shown first, in this order; every other logged value is in a folded group.
MAIN_CURVES: Final = (
    "mean_reward",
    "explained_variance",
    "pickup_completion_rate",
    "train_cache_damage",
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
    key: texts.EXAM_SCORES[key]
    for key in (
        "win_rate",
        "mean_reward",
        "lives_ratio",
        "kills_per_episode",
        "deaths_per_episode",
        "objectives_per_round",
        "damage_dealt_per_episode",
        "team_kills_per_episode",
        "gate_score",
    )
}


def _when(stamp: float) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(stamp))
    except (ValueError, OverflowError, OSError):
        return texts.CORE["bad_time"]


def label_of(key: str) -> str:
    info = help_for(key)
    return info.variant_label if info else key


def badge(state: str) -> str:
    return f'<span class="badge {core_run.BADGES[state]}">{escape(state)}</span>'


def title_of(info: dict[str, Any]) -> str:
    level = core_run.LEVELS.get(str(info.get("level")))
    return texts.CORE["title"] if level is None else site.LEVEL_NAMES[level]


def seen_text(folder: Path) -> str:
    found = core_run.last_sign(folder)
    return texts.CORE["none"] if found is None else f"{found[0]} {_when(found[1])}"


def _verdict(exam: core_run.Exam | None) -> str:
    if exam is None:
        return texts.CORE["no_exam_short"]
    words = texts.EXAM_VERDICTS[exam.passed]
    return texts.CORE["verdict_at"].format(verdict=words, checkpoint=exam.checkpoint) if exam.checkpoint else words


def _stage_table(stages: list[core_run.Stage]) -> str:
    rows = []
    for stage in stages:
        step = texts.CORE["none_yet"] if stage.step is None else str(stage.step)
        if stage.step is not None and stage.target_steps is not None:
            step = texts.CORE["step_of"].format(step=stage.step, target=stage.target_steps)
        rows.append([escape(stage.name), badge(stage.state), step, escape(_verdict(stage.exam))])
    notes = "".join(
        f'<p class="muted">{texts.CORE["exam_decides"].format(stage=escape(s.name))}</p>'
        for s in stages
        if s.recorded == "passed" and s.exam is not None and s.exam.passed is False
    )
    return core_play.table([texts.CORE[f"head_{k}"] for k in ("stage", "state", "step", "exam")], rows) + notes


def _curve(rows: list[dict[str, Any]], key: str) -> str:
    points = tuple((float(r["step"]), float(r[key])) for r in rows if core_run.is_number(r.get(key)))
    info = help_for(key)
    better = info.better if info else ""
    title = label_of(key)  # no trend words: one row is one noisy iteration, so they would follow the last one
    left_out = sum(1 for r in rows if isinstance(r.get(key), float) and not core_run.is_number(r[key]))
    sub = [info.description + "."] if info else []
    if left_out:
        sub.append(texts.CORE["nan_values"].format(count=left_out))
    if not points:
        return (
            f'<figure class="chart"><figcaption>{escape(title)}</figcaption>'
            f'<p class="sub">{escape(" ".join(sub))}</p><div class="empty-chart">{texts.CORE["no_value"]}</div>'
            "</figure>"
        )
    return line_chart(title, [Series("train", points)], [], better=better or None, sub=" ".join(sub) or None)


def _tiles(rows: list[dict[str, Any]]) -> str:
    tiles = []
    for key in MAIN_CURVES[:4]:
        values = [(float(r["step"]), r[key]) for r in rows if key in r]
        if not values:
            continue
        step, value = values[-1]
        shown = number(float(value)) if core_run.is_number(value) else texts.CORE["not_finite"]
        tiles.append(site._stat(label_of(key), shown, texts.CORE["at_step"].format(step=number(step))))
    return f'<div class="stats kpis">{"".join(tiles)}</div>' if tiles else ""


def _curves(folder: Path, metrics: core_run.Metrics) -> str:
    rows = metrics.rows
    notes = []
    maps = core_run.run_info(folder).get("maps")
    if len({r.get("map_idx") for r in rows}) > 1:
        count = len(maps) if isinstance(maps, list) else texts.CORE["several"]
        notes.append(texts.CORE["many_maps"].format(count=count))
    if metrics.unreadable:
        notes.append(texts.CORE["lines_lost"].format(count=metrics.unreadable))
    note = "".join(f'<p class="muted">{escape(n)}</p>' for n in notes)
    if not rows:
        return note + f'<p class="state-card" data-state="empty">{texts.CORE["no_metrics"]}</p>'
    keys = core_run.metric_keys(rows)
    main = [k for k in MAIN_CURVES if k in keys]
    rest = [k for k in keys if k not in main]
    out = note + _tiles(rows) + f'<div class="charts">{"".join(_curve(rows, k) for k in main)}</div>'
    if rest:
        out += (
            '<details class="empty-group" id="other-values">'
            f"<summary>{texts.CORE['other_values'].format(count=len(rest))}</summary>"
            f'<div class="charts spaced">{"".join(_curve(rows, k) for k in rest)}</div></details>'
        )
    return out


def _score(exam: core_run.Exam, key: str) -> str:
    value = exam.scores.get(key)
    if value is None:
        return core_play.NOT_MEASURED
    return escape(number(float(value)) if core_run.is_number(value) else str(value))


def _one_exam(exam: core_run.Exam) -> str:
    said = _verdict(exam)
    if exam.elo is not None:
        said = texts.CORE["elo"].format(verdict=said, elo=number(exam.elo))
    gates = core_play.conditions([exam])
    failed = [label.lower() for key, label in gates if core_play.condition_met(exam, key) == texts.EXAMS["no"]]
    listed = " and ".join([", ".join(failed[:-1]), failed[-1]] if len(failed) > 1 else failed)
    why = f"<p><strong>{escape(texts.CORE['failed'].format(names=listed))}</strong></p>" if failed else ""
    compared = [k for k in EXAM_LABELS if f"baseline.scripted.{k}" in exam.scores]
    against = [
        [EXAM_LABELS[k], _score(exam, k), _score(exam, f"baseline.scripted.{k}"), _score(exam, f"baseline.random.{k}")]
        for k in compared
    ]
    shown = {*compared, *(f"baseline.{who}.{k}" for who in ("scripted", "random") for k in compared)}
    shown |= {key for key, _ in gates}
    if exam.elo is not None:
        shown.add("elo")  # in the heading
    rest = [
        [escape(texts.EXAM_SCORES.get(str(k), str(k))), _score(exam, k)]
        for k in sorted(exam.scores)
        if str(k) not in shown
    ]
    compared_head = [texts.CORE[f"head_{k}"] for k in ("measure", "model", "scripted", "random")]
    met = [[escape(label), core_play.condition_met(exam, key)] for key, label in gates]
    return (
        f"<h3>{escape(exam.stage or texts.EXAMS['exam'])}: {escape(said)}</h3>{why}"
        f"{core_play.table(compared_head, against, whole=True) if against else ''}"
        f"{core_play.table([texts.CORE['head_condition'], texts.CORE['head_met']], met)}"
        f"{core_play.table([texts.CORE['other_score'], texts.CORE['value']], rest) if rest else ''}"
    )


def _exam_tables(exams: list[core_run.Exam]) -> str:
    if not exams:
        return f'<p class="state-card" data-state="empty">{texts.CORE["no_exam"]}</p>'
    return "".join(_one_exam(exam) for exam in reversed(exams))


def _head(folder: Path, heading: str) -> str:
    info = core_run.run_info(folder)
    maps = info.get("maps")
    named = ", ".join(str(m) for m in maps) if isinstance(maps, list) else str(info.get("map_name", ""))
    what = texts.CORE["maps"].format(names=named) + " " if named else ""
    return (
        f'<div class="page-head"><span class="eyebrow">{escape(title_of(info))}</span><h1>{escape(heading)}</h1>'
        f'<p class="muted">{escape(what + texts.CORE["seen"].format(when=seen_text(folder)))}</p></div>'
    )


def _overview(folder: Path, metrics: core_run.Metrics, stages: list[core_run.Stage]) -> str:
    exams = core_run.read_exams(folder)
    return (
        _head(folder, folder.resolve().name)
        + core_alerts.alerts(folder, metrics.rows, exams)
        + site._section("01", texts.CORE["stages"], _stage_table(stages))
        + site._section("02", texts.CORE["how_well"], core_play.play(exams))
        + site._section("03", texts.CORE["exams"], _exam_tables(exams))
        + f'<details class="secondary" id="ppo-health"><summary>{texts.CORE["optimizer"]}</summary>'
        + f"{_curves(folder, metrics)}</details>"
    )


def _checkpoint_page(folder: Path) -> str:
    exams = {e.checkpoint: e for e in core_run.read_exams(folder)}
    rows = [
        [escape(c.name), str(c.step), escape(_verdict(exams.get(c.name)))]
        for c in reversed(core_run.checkpoints(folder))
    ]
    head = [texts.CORE[f"head_{k}"] for k in ("checkpoint", "step", "exam")]
    empty = f'<p class="state-card" data-state="empty">{texts.CORE["no_checkpoint"]}</p>'
    body = core_play.table(head, rows) if rows else empty
    if "latest" in exams:
        body += f'<p class="muted">{texts.CORE["latest_exam"].format(verdict=escape(_verdict(exams["latest"])))}</p>'
    return _head(folder, texts.CORE["checkpoints"]) + body


def _run_page(folder: Path) -> str:
    info = core_run.run_info(folder)
    if not info:
        return _head(folder, texts.CORE["run_info"]) + (
            f'<p class="state-card" data-state="error">{texts.CORE["no_run_info"]}</p>'
        )
    rows = "".join(
        f"<dt>{escape(str(k))}</dt><dd>{escape(texts.CORE['none'] if v is None else str(v))}</dd>"
        for k, v in sorted(info.items())
    )
    note = f'<p class="muted">{texts.CORE["run_note"]}</p>'
    return _head(folder, texts.CORE["run_info"]) + note + f'<section class="panel"><dl class="kv">{rows}</dl></section>'


def build_pages(
    folder: Path, crumb: tuple[str, str] | None = None, viewer: bool = False, lazy: bool = False
) -> dict[str, str]:
    """Every page of the site by file name. With `lazy` the player page embeds no replay (the live server)."""
    metrics = core_run.read_metrics(folder)
    stages = core_run.stages(folder, time.time(), metrics.rows)
    bodies = {
        "index.html": (texts.CORE["overview"], _overview(folder, metrics, stages)),
        "checkpoints.html": (texts.CORE["checkpoints"], _checkpoint_page(folder)),
        "run.html": (texts.CORE["run_info"], _run_page(folder)),
    }
    replays = player.replay_steps(folder)
    if replays:
        link = f'<p><a href="{player.PAGE}">{texts.CORE["replays"]}</a></p>'
        bodies["checkpoints.html"] = (texts.CORE["checkpoints"], _checkpoint_page(folder) + link)
    pages = {
        name: site.shell(folder.resolve().name, crumb, title, name, body, viewer=viewer)
        for name, (title, body) in bodies.items()
    }
    if replays:
        page = site.shell(
            folder.resolve().name,
            crumb,
            texts.PLAYER_TITLE,
            "checkpoints.html",
            # No re-simulation: a core replay holds every field.
            player.page_body(folder, False, has_3d=viewer, lazy=lazy),
            viewer=viewer,
        )
        script = player.SCRIPTS
        pages[player.PAGE] = page.replace('<script src="site.js"></script>', script, 1)
    return pages
