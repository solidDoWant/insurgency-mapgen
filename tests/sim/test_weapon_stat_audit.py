"""The audit table of the weapon stat-vector columns in the mechanics page lists every column of the layout."""

from __future__ import annotations

import re
from pathlib import Path

from mapgen.sim import weapon_stats

PAGE = Path(__file__).resolve().parents[2] / "docs" / "design" / "game-mechanics.md"
HEADING = "### Audit of the weapon stat-vector columns"
STATUSES = {"theater as is", "derived", "measured (interim)", "placeholder"}


def _audited() -> dict[str, set[str]]:
    """The status of each column named in the audit table, by column name."""
    text = PAGE.read_text(encoding="utf-8")
    section = text.split(HEADING, 1)[1].split("\n## ", 1)[0]
    found: dict[str, set[str]] = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == 2 and cells[0] in STATUSES:
            # Text in parentheses explains the row; the columns are the backticked names before it.
            names = re.findall(r"`([a-z0-9_]+)`", re.sub(r"\([^)]*\)", "", cells[1]))
            for name in names:
                found.setdefault(name, set()).add(cells[0])
    return found


def test_every_layout_column_is_in_the_audit() -> None:
    missing = [name for name in weapon_stats.LAYOUT if name not in _audited()]
    assert missing == []


def test_the_audit_lists_no_column_the_layout_lacks() -> None:
    extra = [name for name in _audited() if name not in weapon_stats.LAYOUT]
    assert extra == []
