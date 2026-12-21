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
        "parity_case": "none",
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
        ({"used_by": ["level0", "level1"]}, "no parity_case"),
        ({"used_by": ["level0", "level1"], "parity_case": "not_a_case"}, "not a case of the parity guard"),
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


def test_a_shared_rule_may_name_a_guard_case_or_say_it_is_unguarded() -> None:
    shared = {"used_by": ["level0", "level1"]}
    assert ledger.problems([_row(**shared, parity_case="drop_damage")], ROOT) == []
    assert ledger.problems([_row(**shared, parity_case="unguarded")], ROOT) == []


def test_a_rule_no_level_plays_may_say_it_is_not_modelled() -> None:
    shared = {"used_by": ["level0", "level1"], "parity_case": "not_modelled"}
    open_row = {"source": "not_modelled", "implemented_at": [], "value": "the grenade stops at first contact"}
    assert ledger.problems([_row(**shared, **open_row)], ROOT) == []
    assert "reason" in ledger.problems([_row(**shared, **{**open_row, "value": " "})], ROOT)[0]
    # A rule some level plays needs a case, whatever the row says.
    played = ledger.problems([_row(**shared, source="engine")], ROOT)
    assert len(played) == 1
    assert "nothing implements" in played[0]
    implemented = ledger.problems([_row(**shared, source="not_modelled", owner="#50")], ROOT)
    assert len(implemented) == 1
    assert "nothing implements" in implemented[0]


def test_every_guard_case_a_row_names_is_a_case_of_the_guard() -> None:
    cases = ledger.guard_cases(ROOT)
    assert "ladder_climb_steps" in cases
    assert {r["parity_case"] for r in ledger.load()} - {"none", "unguarded", "not_modelled"} <= set(cases)


def test_the_guard_disagreements_are_read_with_their_reasons() -> None:
    found = ledger.guard_disagreements(ROOT)
    assert ("shot_damage_far", "level1", "at 3000 units level 1 takes 39.6 health where level 0 takes 40") in found
    assert ("shot_damage_far", "level2", "at 3000 units level 2 takes 39.6 health where level 0 takes 40") in found


def test_the_page_lists_the_rows_that_have_no_engine_check_and_the_guard_disagreements() -> None:
    rows = [
        _row(id="a.b", source="measured"),
        _row(
            id="c.d",
            source="engine",
            engine_check="tests/sim/test_ledger.py::test_a_row_with_a_missing_column_is_reported",
        ),
    ]
    assert ledger.unchecked(rows) == ["a.b"]
    page = ledger.render(rows, ROOT)
    assert "1 rows come from the engine or a measurement and have no engine check:\n\n- `a.b`\n" in page
    assert "- `shot_damage_far`, level2:" in page


def test_the_measured_rows_of_level_zero_that_the_golden_file_covers_have_an_engine_check() -> None:
    checked = {str(r["id"]) for r in ledger.load() if r["engine_check"] != "none"}
    assert {"stance.eye.change", "stance.lean.time", "stance.slide", "w17.racking", "w57.suppression"} <= checked


def test_every_row_that_needs_an_owner_names_the_decision_or_the_issue_that_settles_it() -> None:
    unsigned = [str(r["id"]) for r in ledger.load() if r["source"] in ledger.NEEDS_OWNER and r["owner"] == "#3921"]
    assert unsigned == []
