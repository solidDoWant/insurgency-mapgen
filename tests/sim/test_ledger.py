"""The mechanics ledger obeys its rules, and its page is up to date."""

from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import ledger

ROOT = Path(__file__).parent.parent.parent


def _row(**change: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "x",
        "rule": "r",
        "source": "theater",
        "value": "1",
        "implemented_at": ["mapgen.sim.movement.RUN_SPEED"],
        "engine_check": "none",
        "used_by": [],
        "owner": "#50",
    }
    return {**row, **change}


def test_the_seeded_rows_pass_every_check() -> None:
    assert ledger.problems(ledger.load(), ROOT) == []


def test_a_known_duplicate_whose_copy_is_gone_is_reported() -> None:
    assert ledger.stale_duplicates(ledger.load()) == []
    stale = ledger.stale_duplicates([_row(id="ladder.mount_dismount")])
    assert set(stale) == set(ledger.KNOWN_DUPLICATES)


def test_the_page_matches_the_data_file() -> None:
    page = ROOT / "docs" / "dev" / "mechanics-ledger.md"
    assert page.read_text(encoding="utf-8") == ledger.render(ledger.load())


@pytest.mark.parametrize(
    ("change", "word"),
    [
        ({"source": "guess"}, "source"),
        ({"source": "placeholder", "owner": "someone"}, "names no issue"),
        ({"source": "model_choice", "owner": ""}, "names no issue"),
        ({"source": "not_modelled", "owner": "none"}, "names no issue"),
        ({"implemented_at": ["mapgen.sim.movement.NOT_THERE"]}, "does not exist"),
        ({"engine_check": "tests/sim/test_ledger.py::test_not_there"}, "engine_check"),
        ({"implemented_at": ["mapgen.sim.movement.RUN_SPEED", "mapgen.sim.movement.WALK_SPEED"]}, "KNOWN_DUPLICATES"),
    ],
)
def test_a_broken_row_is_reported(change: dict[str, Any], word: str) -> None:
    found = ledger.problems([_row(**change)], ROOT)
    assert len(found) == 1
    assert word in found[0]


def test_a_row_with_a_missing_column_is_reported() -> None:
    row = _row()
    del row["source"]
    assert "missing columns" in ledger.problems([row], ROOT)[0]


def test_every_weapon_rule_of_the_inventory_has_a_row() -> None:
    ids = {str(r["id"]).split(".")[0] for r in ledger.load()}
    assert {f"w{n}" for n in range(1, 67)} <= ids


def test_the_spread_factor_is_an_engine_value_of_one() -> None:
    row = next(r for r in ledger.load() if r["id"] == "w6.spread_factor")
    assert row["source"] == "engine"
    assert row["value"].startswith("1.")
