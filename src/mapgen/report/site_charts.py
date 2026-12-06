"""Inline SVG charts of the training dashboard site.

Every chart has a title that states its answer, a role and a label for screen readers, a legend when it
has two series or more, and a table of its values. A series keeps its colour class on every page:
`train`, `hold`, `bench`, `warm` and `thr` (the colours are in `site.css`, with a dark variant).
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Final

LEGEND: Final = {
    "train": "Training maps",
    "hold": "Hold-out maps",
    "bench": "Scripted benchmark",
    "warm": "Warm start",
    "thr": "Pass threshold",
}
WIDTH, HEIGHT = 420.0, 190.0
LEFT, RIGHT, TOP, BOTTOM = 44.0, 12.0, 10.0, 24.0


def number(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


@dataclass(frozen=True)
class Series:
    cls: str  # one of the LEGEND keys
    points: tuple[tuple[float, float], ...]
    marker: bool = False
    bad: frozenset[float] = frozenset()  # x values drawn as a regression mark


@dataclass(frozen=True)
class HLine:
    cls: str
    y: float
    label: str


def _span(low: float, high: float) -> tuple[float, float]:
    if high == low:
        return low - 0.5, high + 0.5
    pad = (high - low) * 0.08
    return low - pad, high + pad


def line_chart(title: str, series: list[Series], lines: list[HLine], x_label: str = "step") -> str:
    """One figure: the lines, the dashed reference lines, a legend and a table of values."""
    xs = [p[0] for s in series for p in s.points]
    ys = [p[1] for s in series for p in s.points] + [h.y for h in lines]
    if not xs:
        return (
            f'<figure class="chart"><figcaption>{escape(title)}</figcaption><p class="muted">No data yet.</p></figure>'
        )
    x_low, x_high = min(xs), max(xs)
    if x_high == x_low:
        x_high = x_low + 1
    y_low, y_high = _span(min(ys), max(ys))

    def px(x: float) -> float:
        return LEFT + (WIDTH - LEFT - RIGHT) * (x - x_low) / (x_high - x_low)

    def py(y: float) -> float:
        return HEIGHT - BOTTOM - (HEIGHT - TOP - BOTTOM) * (y - y_low) / (y_high - y_low)

    parts = [
        f'<svg viewBox="0 0 {number(WIDTH)} {number(HEIGHT)}" role="img" aria-label="{escape(title, quote=True)}">'
    ]
    for i in range(5):
        value = y_low + (y_high - y_low) * i / 4
        parts.append(
            f'<line class="grid" x1="{LEFT:g}" x2="{WIDTH - RIGHT:g}" y1="{py(value):.1f}" y2="{py(value):.1f}"/>'
            f'<text x="{LEFT - 4:g}" y="{py(value) + 3:.1f}" text-anchor="end">{number(value)}</text>'
        )
    parts.append(
        f'<line class="axis" x1="{LEFT:g}" x2="{WIDTH - RIGHT:g}" y1="{HEIGHT - BOTTOM:g}" y2="{HEIGHT - BOTTOM:g}"/>'
        f'<text x="{LEFT:g}" y="{HEIGHT - 6:g}">{number(x_low)}</text>'
        f'<text x="{WIDTH - RIGHT:g}" y="{HEIGHT - 6:g}" text-anchor="end">{number(x_high)} {escape(x_label)}</text>'
    )
    for h in lines:
        parts.append(
            f'<polyline class="s-{h.cls}" points="{LEFT:g},{py(h.y):.1f} {WIDTH - RIGHT:g},{py(h.y):.1f}"/>'
            f'<text x="{WIDTH - RIGHT - 2:g}" y="{py(h.y) - 3:.1f}" text-anchor="end">{escape(h.label)}</text>'
        )
    for s in series:
        path = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in s.points)
        parts.append(f'<polyline class="s-{s.cls}" points="{path}"/>')
        if s.marker:
            for x, y in s.points:
                parts.append(
                    f'<circle class="m-{s.cls}" cx="{px(x):.1f}" cy="{py(y):.1f}" r="4">'
                    f"<title>{escape(LEGEND[s.cls])}, {number(x)}: {number(y)}</title></circle>"
                )
        for x, y in s.points:
            if x in s.bad:
                parts.append(
                    f'<circle class="m-bad" cx="{px(x):.1f}" cy="{py(y):.1f}" r="5">'
                    f"<title>Regression at {number(x)}</title></circle>"
                )
    parts.append("</svg>")
    used = [s.cls for s in series] + [h.cls for h in lines]
    legend = ""
    if len(used) >= 2:
        legend = (
            '<div class="legend">'
            + "".join(f'<span><i class="sw {c}"></i>{escape(LEGEND[c])}</span>' for c in dict.fromkeys(used))
            + "</div>"
        )
    rows = sorted({p[0] for s in series for p in s.points})
    lookup = [dict(s.points) for s in series]
    head = "".join(f"<th>{escape(LEGEND[s.cls])}</th>" for s in series)
    body = "".join(
        f"<tr><td>{number(x)}</td>" + "".join(f"<td>{number(d[x]) if x in d else ''}</td>" for d in lookup) + "</tr>"
        for x in rows
    )
    table = (
        f"<details><summary>Values</summary><table><tr><th>{escape(x_label)}</th>{head}</tr>{body}</table></details>"
    )
    return f'<figure class="chart"><figcaption>{escape(title)}</figcaption>{"".join(parts)}{legend}{table}</figure>'


def bar_chart(title: str, bars: list[tuple[str, float, bool]]) -> str:
    """Horizontal bars, one per label. A bar flagged weak uses the second colour and says so in words."""
    if not bars:
        return (
            f'<figure class="chart"><figcaption>{escape(title)}</figcaption><p class="muted">No data yet.</p></figure>'
        )
    top = max(1e-9, *(v for _, v, _ in bars))
    row = 24
    label_w = 170.0
    height = row * len(bars) + 6
    parts = [f'<svg viewBox="0 0 420 {height}" role="img" aria-label="{escape(title, quote=True)}">']
    for i, (label, value, weak) in enumerate(bars):
        y = 3 + i * row
        width = max(0.0, (420 - label_w - 70) * value / top)
        parts.append(
            f'<text x="{label_w - 6:g}" y="{y + 14}" text-anchor="end">{escape(label)}</text>'
            f'<rect class="bar{" weak" if weak else ""}" x="{label_w:g}" y="{y + 3}" '
            f'width="{width:.1f}" height="14" rx="3">'
            f"<title>{escape(label)}: {number(value)}</title></rect>"
            f'<text x="{label_w + width + 5:.1f}" y="{y + 14}">{number(value)}{" (weak)" if weak else ""}</text>'
        )
    parts.append("</svg>")
    return f'<figure class="chart"><figcaption>{escape(title)}</figcaption>{"".join(parts)}</figure>'
