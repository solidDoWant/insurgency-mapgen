"""The exam observations of a level-1 stage on the dashboard: a table of what the exam counted at each skill
setting. They are information only; the pass rules do not read them. Every text from the run folder is escaped.
An observation that has no value says why (`not measured`, with the missing field), never 0."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any, Final

RESULTS: Final = Path("exams") / "level1_exam.json"
NAMES: Final = {
    "engage": "Engage",
    "take_cover": "Take cover",
    "reload_timing": "Reload timing",
    "grenades": "Grenades",
    "suppression_response": "Suppression response",
    "clear_a_room": "Clear a room",
    "hold_an_angle": "Hold an angle",
    "peeks": "Peeks",
    "exposure": "Exposure",
    "misses": "Missed rounds",
    "grenade_landing": "Grenade landing",
    "intent_error": "Intent error",
    "blast_damage": "Blast damage",
}


def _value(value: Any) -> str:
    if isinstance(value, dict):
        return f"not measured: {value.get('not_measured')}"
    if value is None:
        return "no cases"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def _cell(entry: Any) -> str:
    if not isinstance(entry, dict):
        return escape(_value(entry))
    if "not_measured" in entry:
        return f'<span class="pill">{escape(_value(entry))}</span>'
    return "<br>".join(f"{escape(str(k).replace('_', ' '))}: {escape(_value(v))}" for k, v in entry.items())


def observations_section(folder: Path) -> str:
    """The table for the run folder, or "" when it holds no level-1 exam or the file is not usable."""
    path = folder / RESULTS
    try:
        document = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return ""
    found = document.get("observations") if isinstance(document, dict) else None
    if not isinstance(found, dict) or not found:
        return ""
    skills = sorted(
        found, key=lambda s: ("low", "mid", "high", "mixed").index(s) if s in ("low", "mid", "high", "mixed") else 9
    )
    head = "".join(f"<th>{escape(str(s))}</th>" for s in skills)
    rows = []
    for key, name in NAMES.items():
        cells = "".join(f"<td>{_cell(found[s].get(key)) if isinstance(found[s], dict) else ''}</td>" for s in skills)
        rows.append(f"<tr><td>{escape(name)}</td>{cells}</tr>")
    return (
        '<p class="muted">What the exam counted at each skill setting. Information only: no pass rule reads it.</p>'
        f'<div class="table-wrap"><table class="rules"><thead><tr><th>Observation</th>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def balance_section(folder: Path) -> str:
    """The setup balance table (scripted against scripted, share of rounds each goal's side won), or "" when the
    run folder holds none. Lopsided setups are shown, never hidden."""
    path = folder / RESULTS
    try:
        document = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return ""
    found = document.get("setup_balance") if isinstance(document, dict) else None
    if not isinstance(found, dict) or not found:
        return ""
    rows = []
    for region in sorted(found):
        pairs = found[region]
        if not isinstance(pairs, dict):
            continue
        for pair in sorted(pairs):
            cell = pairs[pair]
            if not isinstance(cell, dict):
                continue
            shares = ", ".join(f"{escape(str(k))} {_share(v)}" for k, v in cell.items() if k not in ("rounds", "draw"))
            rows.append(
                f"<tr><td>{escape(str(region))}</td><td>{escape(str(pair))}</td><td>{shares}</td>"
                f"<td>{_share(cell.get('draw'))}</td><td>{escape(_value(cell.get('rounds')))}</td></tr>"
            )
    if not rows:
        return ""
    return (
        '<p class="muted">The scripted bot on both sides: the share of rounds each side won. A share far from an even '
        "split marks a lopsided setup. Information only: nothing is filtered out.</p>"
        '<div class="table-wrap"><table class="rules"><thead><tr><th>Region</th><th>Goals</th>'
        "<th>Win share of each side</th><th>Draws</th><th>Rounds</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _share(value: Any) -> str:
    return escape(f"{value * 100:.0f}%") if isinstance(value, (int, float)) else "n/a"
