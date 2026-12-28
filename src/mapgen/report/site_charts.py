"""Inline SVG charts of the training dashboard site.

A chart is a figure with a caption that states its answer and a table of its values (the single source of
truth). `site.js` reads the table and draws the SVG at the real width; without JavaScript the table still
shows. A series keeps its key on every page: `train`, `hold`, `model`, `health` and
`ammo` for lines, and `bench`,
`random`, `idle`, `warm` and `thr` for the reference lines (the colours are in `site.css`, with a dark variant).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from html import escape
from typing import Final

LEGEND: Final = {
    "train": "Training maps",
    "hold": "Hold-out maps",
    "exam": "Exam, greedy policy",
    "model": "Model",
    "bench": "Scripted benchmark",
    "random": "Random baseline",
    "idle": "Idle baseline",
    "warm": "Warm start",
    "thr": "Pass threshold",
    "health": "Health",
    "ammo": "Magazine ammo",
    "ours": "Learner's damage",
    "theirs": "Opponents' damage",
}
DEFAULT_LABELS: Final = frozenset(
    {"scripted benchmark", "random baseline", "idle baseline", "warm start", "pass threshold"}
)


def number(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


@dataclass(frozen=True)
class Series:
    cls: str  # one of the LEGEND keys
    points: tuple[tuple[float, float], ...]
    bad: tuple[tuple[float, str], ...] = ()  # (x, what regressed) of each regression mark of this chart


@dataclass(frozen=True)
class HLine:
    cls: str
    y: float
    label: str


def line_chart(
    title: str,
    series: list[Series],
    lines: list[HLine],
    x_label: str = "step",
    *,
    better: str | None = None,
    unit: str | None = None,
    cursor: int | None = None,
    sub: str | None = None,
    floor_zero: bool = False,
    switch: float | None = None,
) -> str:
    """One figure: a caption, an empty plot that `site.js` draws, and the table of values it reads."""
    if not any(s.points for s in series):
        return (
            f'<figure class="chart"><figcaption>{escape(title)}</figcaption>'
            '<div class="empty-chart">No data yet.</div></figure>'
        )
    attrs = ['data-kind="line"']
    for h in lines:
        attrs.append(f'data-ref-{h.cls}="{number(h.y)}"')
        if h.label.lower() not in DEFAULT_LABELS:
            attrs.append(f'data-ref-{h.cls}-label="{escape(h.label, quote=True)}"')
    if better:
        attrs.append(f'data-better="{better}"')
    regress = sorted({(x, text) for s in series for x, text in s.bad})
    if regress:
        marks = json.dumps([{"x": x, "text": text} for x, text in regress], ensure_ascii=False)
        attrs.append(f'data-regress="{escape(marks, quote=True)}"')
    if floor_zero:
        attrs.append('data-floor-zero="1"')
    if unit:
        attrs.append(f'data-unit="{escape(unit, quote=True)}"')
    if switch is not None:
        attrs.append(f'data-switch="{number(switch)}"')
    if cursor is not None:
        attrs.append(f'data-cursor="{cursor}"')
    rows = sorted({p[0] for s in series for p in s.points})
    lookup = [dict(s.points) for s in series]
    head = "".join(f'<th data-s="{s.cls}">{escape(LEGEND[s.cls])}</th>' for s in series)
    body = "".join(
        f"<tr><td>{number(x)}</td>" + "".join(f"<td>{number(d[x]) if x in d else ''}</td>" for d in lookup) + "</tr>"
        for x in rows
    )
    sub_html = f'<p class="sub">{escape(sub)}</p>' if sub else ""
    return (
        f'<figure class="chart" {" ".join(attrs)}><figcaption>{escape(title)}</figcaption>{sub_html}'
        '<div class="plot"></div><details class="values"><summary>Values</summary><div class="scroll">'
        f'<table class="data"><tr><th>{escape(x_label)}</th>{head}</tr>{body}</table></div></details></figure>'
    )


def bar_chart(title: str, bars: list[tuple[str, float, bool]]) -> str:
    """Bars, one per label, drawn by `site.js` from the table. A weak bar says so in words too."""
    if not bars:
        return (
            f'<figure class="chart"><figcaption>{escape(title)}</figcaption>'
            '<div class="empty-chart">No data yet.</div></figure>'
        )
    rows = "".join(
        f"<tr{' data-weak' if weak else ''}><td>{escape(label)}</td>"
        f"<td>{number(value)}{' (weak)' if weak else ''}</td></tr>"
        for label, value, weak in bars
    )
    return (
        f'<figure class="chart" data-kind="bars"><figcaption>{escape(title)}</figcaption><div class="plot"></div>'
        '<details class="values"><summary>Values</summary><div class="scroll"><table class="data">'
        f"<tr><th>skill setting</th><th>value</th></tr>{rows}</table></div></details></figure>"
    )
