"""Inline SVG charts of the sweep pages, drawn on the server so the page needs no script to show them.

Each chart is a figure with a caption that states its answer, the SVG, and a table of the values it draws.
The same inputs give the same bytes: every coordinate is rounded to one decimal.
"""

from __future__ import annotations

import math
from html import escape
from typing import Final

WIDTH: Final = 640
HEIGHT: Final = 300
LEFT: Final = 56  # the least room left of the plot; the real gutter grows with the tick labels
CHAR_WIDTH: Final = 8.6  # one monospace character at the 14 px the page draws chart text in
RIGHT: Final = 30
TOP: Final = 26
BOTTOM: Final = 38
LOG_SPAN: Final = 20.0  # a positive axis spanning more than this factor is drawn on a log scale
TICKS: Final = 5


def number(value: float) -> str:
    return "0" if value == 0 else f"{value:.4g}"


def _svg(inner: str, label: str) -> str:
    return (
        f'<svg class="sweep-svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{escape(label, quote=True)}">'
        f"{inner}</svg>"
    )


def _span(values: list[float], log: bool) -> tuple[float, float]:
    low, high = min(values), max(values)
    if log:
        return math.log(low), math.log(high)
    pad = (high - low) * 0.06 or abs(high) * 0.1 or 1.0
    return low - pad, high + pad


class Axis:
    """A numeric axis mapped to a pixel range; log when every value is positive and the span is wide."""

    def __init__(self, values: list[float], start: float, end: float, allow_log: bool = True) -> None:
        self.log = allow_log and min(values) > 0 and max(values) / min(values) > LOG_SPAN
        self.low, self.high = _span(values, self.log)
        if self.high == self.low:
            self.low, self.high = self.low - 1.0, self.high + 1.0
        self.start, self.end = start, end
        self.whole = False
        self.values = values

    def at(self, value: float) -> float:
        v = math.log(value) if self.log else value
        return self.start + (self.end - self.start) * (v - self.low) / (self.high - self.low)

    def ticks(self) -> list[float]:
        if self.whole:
            first, last = math.ceil(self.low), math.floor(self.high)
            step = max(1, math.ceil((last - first) / (TICKS - 1)))
            return [float(t) for t in range(first, last + 1, step)]
        steps = [self.low + (self.high - self.low) * i / (TICKS - 1) for i in range(TICKS)]
        return [math.exp(s) for s in steps] if self.log else steps


def gutter(y: Axis) -> float:
    """The room left of the plot: the widest y tick label as drawn, plus its margin."""
    widest = max(len(number(t)) for t in y.ticks())
    return max(float(LEFT), round(widest * CHAR_WIDTH + 14, 1))


def _frame(x: Axis, y: Axis, x_label: str, y_label: str) -> str:
    left = x.start
    parts = []
    for t in y.ticks():
        py = y.at(t)
        parts.append(f'<line class="gridline" x1="{left}" x2="{WIDTH - RIGHT}" y1="{py:.1f}" y2="{py:.1f}"/>')
        parts.append(f'<text x="{left - 6}" y="{py + 4:.1f}" text-anchor="end">{number(t)}</text>')
    for t in x.ticks():
        px = x.at(t)
        parts.append(
            f'<line class="tickmark" x1="{px:.1f}" x2="{px:.1f}" y1="{HEIGHT - BOTTOM}" y2="{HEIGHT - BOTTOM + 4}"/>'
        )
        parts.append(f'<text x="{px:.1f}" y="{HEIGHT - BOTTOM + 16}" text-anchor="middle">{number(t)}</text>')
    parts.append(
        f'<line class="axisline" x1="{left}" x2="{WIDTH - RIGHT}" y1="{HEIGHT - BOTTOM}" y2="{HEIGHT - BOTTOM}"/>'
    )
    parts.append(
        f'<text x="{(left + WIDTH - RIGHT) / 2:.1f}" y="{HEIGHT - 4}" text-anchor="middle">{escape(x_label)}</text>'
    )
    parts.append(f'<text x="4" y="12">{escape(y_label)}</text>')
    return "".join(parts)


def _figure(title: str, svg: str, headers: list[str], rows: list[list[str]], sub: str = "") -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in row) + "</tr>" for row in rows)
    sub_html = f'<p class="sub">{escape(sub)}</p>' if sub else ""
    return (
        f'<figure class="chart sweep-chart"><figcaption>{escape(title)}</figcaption>{sub_html}{svg}'
        f'<details class="values"><summary>Values</summary><div class="scroll"><table class="data">'
        f"<tr>{head}</tr>{body}</table></div></details></figure>"
    )


def empty(title: str, why: str = "No data yet.") -> str:
    return (
        f'<figure class="chart"><figcaption>{escape(title)}</figcaption>'
        f'<div class="empty-chart">{escape(why)}</div></figure>'
    )


def best_over_trials(title: str, points: list[tuple[int, float]]) -> str:
    """Each finished trial's score as a dot, and the best score so far as a step line."""
    if not points:
        return empty(title)
    xs = [float(n) for n, _ in points]
    ys = [s for _, s in points]
    y = Axis(ys, HEIGHT - BOTTOM, TOP, allow_log=False)
    x = Axis(xs, gutter(y), WIDTH - RIGHT, allow_log=False)
    x.low, x.high = (min(xs) - 0.5, max(xs) + 0.5)
    x.whole = True
    best = -math.inf
    steps: list[str] = []
    rows = []
    for n, s in points:
        best = max(best, s)
        steps.append(f"{x.at(n):.1f},{y.at(best):.1f}")
        rows.append([str(n), number(s), number(best)])
    dots = "".join(f'<circle class="dot" cx="{x.at(n):.1f}" cy="{y.at(s):.1f}" r="3.5"/>' for n, s in points)
    svg = _svg(
        _frame(x, y, "trial number", "score") + f'<polyline class="ln best" points="{" ".join(steps)}"/>' + dots,
        title,
    )
    return _figure(title, svg, ["trial", "score", "best so far"], rows)


def score_against_setting(title: str, name: str, points: list[tuple[float, float, int]], best: int | None) -> str:
    """Score against one setting; one dot per trial, the best trial marked."""
    if not points:
        return empty(title)
    y = Axis([p[1] for p in points], HEIGHT - BOTTOM, TOP, allow_log=False)
    x = Axis([p[0] for p in points], gutter(y), WIDTH - RIGHT)
    dots = "".join(
        f'<circle class="dot{" chosen" if n == best else ""}" cx="{x.at(v):.1f}" cy="{y.at(s):.1f}" '
        f'r="{5 if n == best else 3.5}"><title>trial {n}: {number(s)}</title></circle>'
        for v, s, n in points
    )
    svg = _svg(_frame(x, y, name + (" (log scale)" if x.log else ""), "score") + dots, title)
    return _figure(title, svg, ["trial", name, "score"], [[str(n), number(v), number(s)] for v, s, n in points])


def importance_bars(title: str, importance: dict[str, float]) -> str:
    """Horizontal bars of how much each setting explains the score, the largest first."""
    if not importance:
        return empty(title, "Not enough completed trials yet.")
    items = sorted(importance.items(), key=lambda kv: (-kv[1], kv[0]))
    peak = max(v for _, v in items) or 1.0
    row_h = 24
    label_w = 190
    height = len(items) * row_h + 8
    parts = []
    for i, (name, value) in enumerate(items):
        top = 4 + i * row_h
        width = (WIDTH - label_w - 70) * value / peak
        parts.append(f'<text x="{label_w - 8}" y="{top + 15}" text-anchor="end">{escape(name)}</text>')
        parts.append(f'<rect class="bar" x="{label_w}" y="{top + 3}" width="{width:.1f}" height="{row_h - 8}"/>')
        parts.append(f'<text x="{label_w + width + 6:.1f}" y="{top + 15}">{number(value)}</text>')
    svg = (
        f'<svg class="sweep-svg" viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{escape(title, quote=True)}">'
        + "".join(parts)
        + "</svg>"
    )
    return _figure(title, svg, ["setting", "importance"], [[n, number(v)] for n, v in items])


def curves(title: str, series: list[tuple[int, list[tuple[float, float]]]], y_label: str) -> str:
    """One line per trial over the exam steps; each line carries `data-trial` so the page can hide it."""
    drawn = [(n, pts) for n, pts in series if pts]
    if not drawn:
        return empty(title)
    xs = [p[0] for _, pts in drawn for p in pts]
    ys = [p[1] for _, pts in drawn for p in pts]
    y = Axis(ys, HEIGHT - BOTTOM, TOP, allow_log=False)
    x = Axis(xs, gutter(y), WIDTH - RIGHT, allow_log=False)
    lines = "".join(
        f'<polyline class="ln trial-line c{n % 8}" data-trial="{n}" '
        f'points="{" ".join(f"{x.at(a):.1f},{y.at(b):.1f}" for a, b in pts)}"><title>trial {n}</title></polyline>'
        for n, pts in drawn
    )
    svg = _svg(_frame(x, y, "step", y_label) + lines, title)
    svg += (
        '<p class="legend">'
        + "".join(f'<span class="key c{n % 8}" data-trial="{n}">trial {n}</span>' for n, _ in drawn)
        + "</p>"
    )
    rows = [[str(n), number(a), number(b)] for n, pts in drawn for a, b in pts]
    return _figure(title, svg, ["trial", "step", y_label], rows)
