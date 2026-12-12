"""The league view of a level-1 stage: the win rate of the current policy against each pool member at each step,
so cycling shows as a rate that rises and falls in turn. Every text from the run folder is escaped."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any, Final

RESULTS: Final = Path("exams") / "league.json"


def league_section(folder: Path) -> str:
    """The table for the run folder, or "" when it holds no league record or the file is not usable."""
    path = folder / RESULTS
    try:
        document = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return ""
    history = document.get("history") if isinstance(document, dict) else None
    if not isinstance(history, list):
        return ""
    rows: list[tuple[Any, dict[str, Any]]] = [
        (h.get("step"), h["win_rate"]) for h in history if isinstance(h, dict) and isinstance(h.get("win_rate"), dict)
    ]
    members = sorted({str(m) for _, rates in rows for m in rates})
    if not rows or not members:
        return ""
    head = "".join(f"<th>{escape(m)}</th>" for m in members)
    body = []
    for step, rates in rows:
        cells = "".join(
            f"<td>{rates[m] * 100:.0f}%</td>" if isinstance(rates.get(m), (int, float)) else "<td></td>"
            for m in members
        )
        body.append(f"<tr><td>{escape(str(step))}</td>{cells}</tr>")
    return (
        '<p class="muted">The win rate of the current policy against each pool member, by training step.</p>'
        f'<div class="table-wrap"><table class="rules"><thead><tr><th>Step</th>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )
