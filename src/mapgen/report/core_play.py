"""How well the model of a unified-core run plays: the exam scores over time, against the baselines.

Exams of different stages are never joined: each stage has its own cards, charts and table. A chart's x axis is
the training step, so an exam whose checkpoint names no step is left off the charts and said so.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from typing import Final

from mapgen.report import copy as texts
from mapgen.report import core_run, site
from mapgen.report.site_charts import HLine, Series, line_chart, number


@dataclass(frozen=True)
class Measure:
    key: str
    label: str
    better: str  # "higher" or "lower"
    unit: str | None = None
    from_zero: bool = True  # whether the chart's axis starts at zero


def _measure(key: str, better: str, unit: str | None = None, from_zero: bool = True) -> Measure:
    return Measure(key, texts.EXAM_SCORES[key], better, unit, from_zero)


# The groups of charts, in page order. Only the measures that an exam of the stage records are drawn.
GROUPS: Final = (
    (
        texts.EXAM_GROUPS["combat"],
        (
            _measure("kills_per_attacker", "higher"),
            _measure("kills_per_episode", "higher"),
            _measure("deaths_per_attacker", "lower"),
            _measure("deaths_per_episode", "lower"),
            _measure("damage_per_attacker", "higher"),
            _measure("damage_dealt_per_episode", "higher"),
            _measure("damage_taken_per_attacker", "lower"),
            _measure("team_kills_per_episode", "lower"),
            _measure("frags_thrown_per_episode", "higher"),
        ),
    ),
    (
        texts.EXAM_GROUPS["objectives"],
        (
            _measure("objectives_per_round", "higher"),
            _measure("win_rate", "higher"),
            _measure("cache_damage_per_episode", "higher"),
            _measure("directive_progress_u", "higher"),
            _measure("target_route_angle_deg", "lower", "°"),
        ),
    ),
    (
        texts.EXAM_GROUPS["obedience"],
        (
            _measure("directive_move_progress_u", "higher"),
            _measure("directive_move_angle_deg", "lower", "°"),
            _measure("directive_watch_yaw_error_deg", "lower", "°"),
            _measure("utility_exact_compliance_rate", "higher"),
            _measure("utility_wrong_kind_rate", "lower"),
            _measure("utility_uncommanded_rate", "lower"),
            _measure("pickup_completion_rate", "higher"),
            _measure("l2_order_target_angle_deg", "lower", "°"),
            _measure("l2_order_hold_within_200u_frac", "higher"),
            _measure("l2_order_leave_progress_u", "higher"),
        ),
    ),
    (
        texts.EXAM_GROUPS["aim"],
        (
            _measure("aim_yaw_deg", "lower", "°"),
            _measure("aim_pitch_deg", "lower", "°"),
        ),
    ),
    (
        texts.EXAM_GROUPS["habits"],
        (
            _measure("extreme_pitch_frac", "lower"),
            _measure("empty_mag_reload_frac", "higher"),
            _measure("stuck_walk_frac", "lower"),
        ),
    ),
    (
        texts.EXAM_GROUPS["rating"],
        (
            _measure("elo", "higher", from_zero=False),
            _measure("gate_score", "higher", from_zero=False),
        ),
    ),
)
# The measures that every stage shows, also when no exam records them. Where two names are given, they are two
# ways to count the same thing; the first one found is shown.
TRACKED: Final = (
    ("win_rate",),
    ("elo",),
    ("gate_score",),
    ("kills_per_attacker", "kills_per_episode"),
    ("team_kills_per_episode",),
    ("objectives_per_round",),
    ("directive_progress_u",),
    ("stuck_walk_frac",),
    ("empty_mag_reload_frac",),
    ("aim_yaw_deg",),
    ("aim_pitch_deg",),
)
# Stage-specific tracked metrics for dedicated obedience exam stages.
STAGE_TRACKED: Final[dict[str, tuple[tuple[str, ...], ...]]] = {
    "level0-obedience": (
        ("directive_move_progress_u",),
        ("directive_move_angle_deg",),
        ("directive_watch_yaw_error_deg",),
        ("utility_exact_compliance_rate",),
        ("utility_wrong_kind_rate",),
        ("utility_uncommanded_rate",),
        ("pickup_completion_rate",),
    ),
    "level1-obedience": (
        ("l2_order_target_angle_deg",),
        ("l2_order_hold_within_200u_frac",),
        ("l2_order_leave_progress_u",),
    ),
}


def tracked_for(stage: str) -> tuple[tuple[str, ...], ...]:
    """The tracked score groups for `stage`: stage-specific for obedience exams, else the default set."""
    return STAGE_TRACKED.get(stage, TRACKED)


# Cards that only show when the latest exam records them.
MORE_CARDS: Final = (
    "deaths_per_attacker",
    "deaths_per_episode",
    "extreme_pitch_frac",
    "frags_thrown_per_episode",
    "cache_damage_per_episode",
    "target_route_angle_deg",
)
# The conditions of a pass, as `run_core_exam` records them. Any other `pass.` key is shown under its own name.
CONDITIONS: Final = tuple(texts.EXAM_CONDITIONS.items())
NOT_MEASURED: Final = texts.NOT_MEASURED
# Who a model is compared with: the key prefix, the line's class on a chart and its name.
BASELINES: Final = (
    ("scripted", "bench", texts.EXAM_BASELINES["scripted"]),
    ("random", "random", texts.EXAM_BASELINES["random"]),
    ("idle", "idle", texts.EXAM_BASELINES["idle"]),
)
# A per-map score is `<map>_kills` or `<map>_obj`; the maps are whatever the keys name.
MAP_MEASURES: Final = texts.MAP_MEASURES
_STEP: Final = re.compile(r"step_(\d{1,15})")


def table(head: list[str], rows: list[list[str]], *, whole: bool = False) -> str:
    """A table from cells that are already HTML. `whole` keeps every column but the first on one line, so
    that a narrow screen does not break a number in two."""
    keep = ' style="white-space:nowrap"' if whole else ""
    top = "".join(f"<th{keep if i else ''}>{escape(h)}</th>" for i, h in enumerate(head))
    body = "".join(
        "<tr>" + "".join(f"<td{keep if i else ''}>{c}</td>" for i, c in enumerate(row)) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table class="data"><tr>{top}</tr>{body}</table></div>'


def _value(exam: core_run.Exam, key: str) -> float | None:
    value = exam.scores.get(key)
    return float(value) if isinstance(value, int | float) and core_run.is_number(value) else None


def _baseline(exam: core_run.Exam, who: str, key: str) -> float | None:
    found = _value(exam, f"{who}_{key}")
    return _value(exam, f"baseline.{who}.{key}") if found is None else found


def conditions(exams: Sequence[core_run.Exam]) -> list[tuple[str, str]]:
    """The pass conditions, as key and label: the known ones, then any other that one of the exams records."""
    known = {key for key, _ in CONDITIONS}
    others = sorted({str(k) for e in exams for k in e.scores if str(k).startswith("pass.")} - known)
    return [*CONDITIONS, *((k, k.removeprefix("pass.").replace("_", " ").capitalize()) for k in others)]


def condition_met(exam: core_run.Exam, key: str) -> str:
    value = exam.scores.get(key)
    if isinstance(value, int | float) and value in (0, 1):
        return texts.EXAMS["yes" if value else "no"]
    return NOT_MEASURED


def _step(exam: core_run.Exam) -> int | None:
    match = _STEP.fullmatch(exam.checkpoint)
    return int(match.group(1)) if match else None


def by_stage(exams: list[core_run.Exam]) -> list[tuple[str, list[core_run.Exam]]]:
    """The exams of each stage, oldest first; the stage with the newest exam comes first. A checkpoint that was
    examined again counts once, with its later result."""
    stages: dict[str, dict[object, core_run.Exam]] = {}
    newest: dict[str, int] = {}
    for i, exam in enumerate(exams):
        found = stages.setdefault(exam.stage, {})
        key = exam.checkpoint if _step(exam) is not None else i
        found.pop(key, None)
        found[key] = exam
        newest[exam.stage] = i
    return [(name, list(stages[name].values())) for name in sorted(stages, key=lambda n: -newest[n])]


def _change(now: float | None, before: float | None, better: str) -> str:
    """The difference to the previous exam, with a sign and a word, so that the colour is not the only mark."""
    if now is None or before is None:
        return ""
    text = number(now - before)
    if text == "0":
        return texts.EXAMS["no_change"]
    good = (now > before) == (better == "higher")
    sign = "+" if now > before else ""
    said = texts.EXAMS["better" if good else "worse"].format(change=sign + text)
    return f'<span class="{"ok" if good else "no"}">{said}</span>'


def _shown_key(exams: list[core_run.Exam], names: tuple[str, ...]) -> str:
    """Which of the names of a measure to show: one the latest exam records, else one that any exam records."""
    for found in (exams[-1:], exams):
        for name in names:
            if any(_value(e, name) is not None for e in found):
                return name
    return names[-1]


def _cards(exams: list[core_run.Exam], measures: dict[str, Measure], stage: str = "") -> str:
    latest = exams[-1]
    previous = exams[-2] if len(exams) > 1 else None
    cards = []
    tracked = tracked_for(stage)
    keys = [_shown_key(exams, names) for names in tracked]
    if stage not in STAGE_TRACKED:
        keys += [k for k in MORE_CARDS if _value(latest, k) is not None]
    for key in keys:
        value = _value(latest, key)
        measure = measures[key]
        unit = measure.unit or ""
        detail = []
        if previous is not None and (change := _change(value, _value(previous, key), measure.better)):
            detail.append(
                texts.EXAMS["since"].format(
                    change=change, checkpoint=escape(previous.checkpoint or texts.EXAMS["previous"])
                )
            )
        for who, _, _name in BASELINES:
            baseline = _baseline(latest, who, key)
            if baseline is not None:
                detail.append(f"{texts.EXAM_BASELINES_SHORT[who]} {number(baseline)}{unit}")
        pick = max if measure.better == "higher" else min
        found = [(v, e) for e in exams if (v := _value(e, key)) is not None]
        if found:
            best = pick(found, key=lambda f: f[0])
            if best[0] != value:
                detail.append(
                    texts.EXAMS["best"].format(
                        value=number(best[0]) + unit, checkpoint=escape(best[1].checkpoint or texts.EXAMS["earlier"])
                    )
                )
        shown = NOT_MEASURED if value is None else number(value) + unit
        cards.append(site._stat(measure.label, shown, "<br>".join(detail), "none" if value is None else ""))
    return f'<div class="stats kpis play">{"".join(cards)}</div>'


def _comparison(exams: list[core_run.Exam], measures: dict[str, Measure], stage: str = "") -> str:
    """One row for each tracked measure and pass condition, one column for each exam, oldest first."""
    many = len(exams) > 1
    head = [
        texts.EXAMS["measure"],
        *(e.checkpoint or texts.EXAMS["unnamed"] for e in exams),
        *([texts.EXAMS["head_change"]] if many else []),
    ]
    rows = []
    tracked = tracked_for(stage)
    extra = (
        tuple((k,) for k in MORE_CARDS if any(_value(e, k) is not None for e in exams))
        if stage not in STAGE_TRACKED
        else ()
    )
    for names in (*tracked, *extra):
        for key in [n for n in names if any(_value(e, n) is not None for e in exams)] or [names[-1]]:
            measure = measures[key]
            unit = measure.unit or ""
            values = [_value(e, key) for e in exams]
            row = [escape(measure.label), *(NOT_MEASURED if v is None else number(v) + unit for v in values)]
            if many:
                row.append(_change(values[-1], values[-2], measure.better) or NOT_MEASURED)
            rows.append(row)
    for key, label in conditions(exams):
        met = [condition_met(e, key) for e in exams]
        change = []
        if many:
            both = NOT_MEASURED not in met[-2:]
            change = [NOT_MEASURED]
            if both:
                moved = texts.EXAMS["from_to"].format(before=met[-2], after=met[-1])
                change = [texts.EXAMS["no_change"] if met[-1] == met[-2] else moved]
        rows.append([escape(label), *met, *change])
    verdicts = [texts.EXAM_VERDICTS[e.passed] for e in exams]
    rows.append([texts.EXAMS["verdict"], *verdicts, *([""] if many else [])])
    note = texts.EXAMS["change" if many else "one"]
    title = texts.EXAMS["side_by_side"]
    return f'<h3 class="play">{title}</h3><p class="muted">{note}</p>' + table(head, rows, whole=True)


def _chart(exams: list[core_run.Exam], measure: Measure, stage: str) -> str:
    stepped = {step: e for e in exams if (step := _step(e)) is not None}
    points = tuple((float(s), v) for s, e in sorted(stepped.items()) if (v := _value(e, measure.key)) is not None)
    if not points:
        return ""
    series = [Series("model", points)]
    lines = []
    for who, cls, name in BASELINES:
        found = tuple(
            (float(s), v) for s, e in sorted(stepped.items()) if (v := _baseline(e, who, measure.key)) is not None
        )
        if not found:
            continue
        if len({number(v) for _, v in found}) == 1:
            lines.append(HLine(cls, found[-1][1], name))
        else:  # a baseline that changed between exams is a line of its own, not one level
            series.append(Series(cls, found))
    sub = texts.EXAMS["lower" if measure.better == "lower" else "higher"]
    if len(points) == 1:
        sub += f" {texts.EXAMS['no_trend']}"
    title = f"{measure.label} ({stage})" if stage else measure.label
    return line_chart(
        title, series, lines, better=measure.better, unit=measure.unit, sub=sub, floor_zero=measure.from_zero
    )


def map_names(scores: Sequence[object]) -> list[str]:
    others = tuple(f"{who}_" for who, _, _ in BASELINES)
    suffixes = tuple(f"_{suffix}" for suffix, _ in MAP_MEASURES)
    return sorted(
        {
            key.rsplit("_", 1)[0]
            for key in scores
            if isinstance(key, str) and key.endswith(suffixes) and not key.startswith(others)
        }
    )


def _map_table(exams: list[core_run.Exam]) -> str:
    latest = exams[-1]
    previous = exams[-2] if len(exams) > 1 else None
    maps = map_names(list(latest.scores))
    if not maps:
        return ""
    columns: list[tuple[str, str, str | None]] = []  # suffix, heading, baseline prefix (None: the model)
    for suffix, label in MAP_MEASURES:
        if not any(_value(latest, f"{m}_{suffix}") is not None for m in maps):
            continue
        columns.append((suffix, label, None))
        columns += [
            (suffix, f"{label}, {who}", who)
            for who, _, _ in BASELINES
            if any(_baseline(latest, who, f"{m}_{suffix}") is not None for m in maps)
        ]
    if not columns:
        return ""
    rows = []
    for name in maps:
        row = [escape(name)]
        for suffix, _, who in columns:
            key = f"{name}_{suffix}"
            value = _value(latest, key) if who is None else _baseline(latest, who, key)
            cell = NOT_MEASURED if value is None else number(value)
            if who is None and previous is not None:
                change = _change(value, _value(previous, key), "higher")
                cell += f" {change}" if change else ""
            row.append(cell)
        rows.append(row)
    said = texts.EXAMS["of" if previous is None else "of_change"].format(
        checkpoint=latest.checkpoint or texts.EXAMS["unknown_checkpoint"],
        previous=(previous.checkpoint if previous else "") or texts.EXAMS["previous"],
    )
    note = f'<p class="muted">{escape(said)}</p>'
    return f'<h3 class="play">{texts.EXAMS["each_map"]}</h3>{note}' + table(
        [texts.EXAMS["map"], *(c[1] for c in columns)], rows, whole=True
    )


def _stage(name: str, exams: list[core_run.Exam], many: bool) -> str:
    measures = {m.key: m for _, group in GROUPS for m in group}
    latest = exams[-1]
    heading = f'<h3 class="play">{escape(name or texts.EXAMS["exam"])}</h3>' if many else ""
    said = texts.EXAMS["latest"].format(checkpoint=latest.checkpoint or texts.EXAMS["unknown_checkpoint"])
    out = heading + f'<p class="muted">{escape(said)}</p>'
    out += _cards(exams, measures, name) + _comparison(exams, measures, name)
    off = [e.checkpoint or texts.EXAMS["unnamed"] for e in exams if _step(e) is None]
    if off:
        said = texts.EXAMS["no_step"].format(count=len(off), names=", ".join(off))
        out += f'<p class="muted">{escape(said)}</p>'
    for title, group in GROUPS:
        charts = "".join(_chart(exams, m, name if many else "") for m in group)
        if charts:
            out += f'<h3 class="play">{escape(title)}</h3><div class="charts">{charts}</div>'
    return out + _map_table(exams)


def play(exams: list[core_run.Exam]) -> str:
    """The section body: every stage that has an exam."""
    if not exams:
        return f'<p class="state-card" data-state="empty">{texts.EXAMS["none"]}</p>'
    stages = by_stage(exams)
    return "".join(_stage(name, found, len(stages) > 1) for name, found in stages)
