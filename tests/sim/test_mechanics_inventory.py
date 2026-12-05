"""The mechanics inventory page names a source and a decision for each row, and the settings profiles follow it."""

from __future__ import annotations

import re
from pathlib import Path

from mapgen.sim.settings import profile

PAGE = Path(__file__).resolve().parents[2] / "docs" / "design" / "game-mechanics.md"
INVENTORY_HEADERS = ("| Mechanic |", "| Plugin |")
DECISION = re.compile(r"\*\*(In|Later|Out)\b")


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _inventory_rows() -> list[list[str]]:
    rows: list[list[str]] = []
    in_table = False
    for line in PAGE.read_text().splitlines():
        if line.startswith(INVENTORY_HEADERS):
            in_table = True
        elif in_table and line.startswith("|---"):
            continue
        elif in_table and line.startswith("|"):
            rows.append(_cells(line))
        else:
            in_table = False
    return rows


def _profile_table() -> dict[str, tuple[str, str]]:
    lines = PAGE.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| Setting | `round-server`"))
    table: dict[str, tuple[str, str]] = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = _cells(line)
        table[cells[0]] = (cells[1], cells[2])
    return table


def test_every_mechanic_row_has_a_source_and_a_decision() -> None:
    rows = _inventory_rows()
    assert len(rows) > 40
    bad = [row[0] for row in rows if not row[-3] or not DECISION.search(row[-1])]
    assert bad == []


def test_profiles_follow_the_settings_profile_table() -> None:
    table = _profile_table()
    on_off = {"off": False, "on": True}
    round_server, owner_server = profile("round-server"), profile("owner-server")

    counter = table["Counterattacks"]
    assert (round_server.counterattack_disable, owner_server.counterattack_disable) == (
        counter[0] == "off",
        counter[1] == "off",
    )
    placement = table["`bm2_respawn` placement"]
    assert (round_server.bm2_respawn, owner_server.bm2_respawn) == (on_off[placement[0]], on_off[placement[1]])
