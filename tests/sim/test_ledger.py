"""The mechanics ledger obeys its rules, and its page is up to date."""

import functools
import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import finalconfigs, ledger

ROOT = Path(__file__).parent.parent.parent
DECISIONS = 50  # the decision log


def _row(**change: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "x",
        "rule": "r",
        "source": "theater",
        "value": "1",
        "implemented_at": ["mapgen.sim.fogsight.see_chance"],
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


def test_an_engine_check_that_reads_the_games_numbers_through_a_helper_is_accepted() -> None:
    assert ledger.uses_game_data("tests/sim/test_ladder_values.py::test_crouch_eye_height_is_the_measured_one", ROOT)


def test_a_level_that_imports_a_rule_it_cannot_play_is_left_out_by_name() -> None:
    row = next(r for r in ledger.load() if r["id"] == "round.cache_destroy")
    assert ledger.problems([row], ROOT) == []
    assert "does not list level1" in ledger.problems([{**row, "id": "another"}], ROOT)[0]
    assert {i for i, _ in ledger.IMPORTED_NOT_PLAYED} <= {r["id"] for r in ledger.load()}


def test_a_row_names_code_that_the_simulator_uses() -> None:
    assert sorted(ledger.not_played(ledger.load())) == sorted(ledger.WRITTEN_NOT_PLAYED)


def test_a_row_that_names_unused_code_is_found() -> None:
    assert ledger.not_played([_row(implemented_at=["mapgen.sim.jaxsuppression.sway_degrees"])]) == ["x"]
    assert ledger.not_played([_row(implemented_at=["mapgen.sim.fogsight.see_chance"])]) == []


def test_a_measured_no_effect_names_its_control() -> None:
    assert ledger.without_control(ledger.load()) == []


@pytest.mark.parametrize(
    ("change", "found"),
    [
        ({"source": "measured", "value": "a grip has no effect"}, True),
        ({"source": "measured", "value": "a grip changes no kick. Static read: it should."}, True),
        ({"source": "engine", "value": "the kick does not change"}, True),
        ({"source": "engine", "value": "Static read: a laser changes no shot"}, False),
        ({"source": "measured", "value": "no effect. Control: the log names the grip in each burst"}, False),
        ({"source": "measured", "value": "no effect. Control: "}, True),
        ({"source": "measured", "value": "the kick is 0.8"}, False),
        ({"source": "theater", "value": "no effect"}, False),
    ],
)
def test_a_no_effect_without_a_control_is_found(change: dict[str, Any], found: bool) -> None:
    assert ledger.without_control([_row(**change)]) == (["x"] if found else [])


def test_every_quoted_check_is_named_by_a_row() -> None:
    assert ledger.stale_quotes(ledger.load()) == []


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
        ({"source": "not_modelled", "owner": "#50"}, "says what #50 decided"),
        ({"source": "not_modelled", "owner": "#50: "}, "says what #50 decided"),
        ({"implemented_at": ["mapgen.sim.movement.NOT_THERE"]}, "does not exist"),
        ({"engine_check": "tests/sim/test_ledger.py::test_not_there"}, "engine_check"),
        ({"engine_check": "tests/sim/test_ledger.py::test_the_page_matches_the_data_file"}, "uses no game data"),
        ({"used_by": ["level0", "level1"]}, "no parity_case"),
        ({"used_by": ["level0", "level1"], "parity_case": "not_a_case"}, "not a case of the parity guard"),
        ({"implemented_at": ["mapgen.sim.fogsight.see_chance", "mapgen.sim.motor.Command"]}, "KNOWN_DUPLICATES"),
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
    # Number 28 was the disc around the aim point that a reward measures the aim with: no rule of the game.
    assert {f"w{n}" for n in range(1, 67)} - {"w28"} <= ids


def test_the_spread_factor_is_an_engine_value_of_one() -> None:
    row = next(r for r in ledger.load() if r["id"] == "w6.spread_factor")
    assert row["source"] == "engine"
    assert row["value"].startswith("1.")


@pytest.mark.parametrize("source", ["engine", "measured"])
def test_a_row_from_the_game_without_a_test_is_refused(source: str) -> None:
    assert "names no engine_check" in ledger.problems([_row(source=source)], ROOT)[0]
    check = "tests/sim/test_ladder_values.py::test_crouch_eye_height_is_the_measured_one"
    assert ledger.problems([_row(source=source, engine_check=check)], ROOT) == []


def test_a_shared_rule_names_a_guard_case() -> None:
    shared = {"used_by": ["level0", "level1"]}
    assert ledger.problems([_row(**shared, parity_case="drop_damage")], ROOT) == []
    assert "Add a case to `RULES`" in ledger.problems([_row(**shared, parity_case="unguarded")], ROOT)[0]
    assert "has no parity_case" in ledger.problems([_row(**shared, parity_case="none")], ROOT)[0]


def test_an_open_row_may_say_unguarded_or_name_its_case() -> None:
    row = _row(id=min(ledger.OPEN_CASES), used_by=["level0", "level1"])
    assert ledger.problems([{**row, "parity_case": "unguarded"}], ROOT) == []
    assert ledger.problems([{**row, "parity_case": "drop_damage"}], ROOT) == []


def test_a_rule_no_level_plays_may_say_it_is_not_modelled() -> None:
    shared = {"used_by": ["level0", "level1"], "parity_case": "not_modelled"}
    open_row = {
        "source": "not_modelled",
        "implemented_at": [],
        "value": "the grenade stops at first contact",
        "owner": "#50: signed as later",
    }
    assert ledger.problems([_row(**shared, **open_row)], ROOT) == []
    assert "reason" in ledger.problems([_row(**shared, **{**open_row, "value": " "})], ROOT)[0]
    # A rule some level plays needs a case, whatever the row says.
    played = ledger.problems([_row(**shared, source="theater")], ROOT)
    assert len(played) == 1
    assert "nothing implements" in played[0]
    implemented = ledger.problems([_row(**shared, source="not_modelled", owner="#50: signed as later")], ROOT)
    assert len(implemented) == 1
    assert "nothing implements" in implemented[0]


def test_every_guard_case_a_row_names_is_a_case_of_the_guard() -> None:
    cases = ledger.guard_cases(ROOT)
    assert "ladder_climb_steps" in cases
    assert {r["parity_case"] for r in ledger.load()} - {"none", "unguarded", "not_modelled"} <= set(cases)


def _guard_that_disagrees(root: Path) -> None:
    """Writes a guard with one disagreement in `root`: the real guard has none."""
    path = root / ledger.PARITY_GUARD
    path.parent.mkdir(parents=True)
    path.write_text('WHY = "level 1 takes less"\nDISAGREE = {("far", "level1"): WHY, ("far", "level2"): "too"}\n')


def test_the_guard_disagreements_are_read_with_their_reasons(tmp_path: Path) -> None:
    _guard_that_disagrees(tmp_path)
    assert ledger.guard_disagreements(tmp_path) == [("far", "level1", "level 1 takes less"), ("far", "level2", "too")]


def test_the_page_lists_the_rows_that_have_no_engine_check_and_the_guard_disagreements(tmp_path: Path) -> None:
    _guard_that_disagrees(tmp_path)
    rows = [
        _row(id="a.b", source="measured"),
        _row(
            id="c.d",
            source="engine",
            engine_check="tests/sim/test_ledger.py::test_a_row_with_a_missing_column_is_reported",
        ),
    ]
    assert ledger.unchecked(rows) == ["a.b"]
    page = ledger.render(rows, tmp_path)
    assert "1 rows come from the engine or a measurement and have no engine check:\n\n- `a.b`\n" in page
    assert "- `far`, level2: too" in page


def test_the_measured_rows_of_level_zero_that_the_golden_file_covers_have_an_engine_check() -> None:
    checked = {str(r["id"]) for r in ledger.load() if r["engine_check"] != "none"}
    assert {"stance.eye.change", "stance.lean.time", "stance.slide", "w17.racking", "w57.suppression"} <= checked


def test_every_row_that_needs_an_owner_names_the_decision_or_the_issue_that_settles_it() -> None:
    unsigned = [str(r["id"]) for r in ledger.load() if r["source"] in ledger.NEEDS_OWNER and r["owner"] == "#3921"]
    assert unsigned == []


@pytest.mark.parametrize(
    ("code", "levels"),
    [
        # Named in an import of the environment, or read from a module it imports.
        ("mapgen.sim.jaxbatch.JaxCheckpointRules", {"level1", "level2"}),
        ("mapgen.sim.curriculum.LEVEL0_STAGE", {"level0"}),
        ("mapgen.sim.kit_values.load", {"level0", "level2"}),
        # The environment's own code.
        ("mapgen.sim.level1env.MARK_SECONDS", {"level1"}),
        # The hull field of every level holds the collision mesh, and the features of every level hold the doors.
        ("mapgen.geometry.collision.SOLID_BRUSH_ENTITIES", {"level0", "level1", "level2"}),
        ("mapgen.geometry.collision.DOOR_BRUSH_ENTITIES", {"level0", "level1", "level2"}),
        ("mapgen.sim.hullfield.mesh_triangles", {"level0", "level1", "level2"}),
        ("mapgen.sim.doors.DOOR_TIMES", {"level0", "level1", "level2"}),
        # Every environment imports something else from this module.
        ("mapgen.sim.jaxmotor.PRONE_EYE_HEIGHT", set()),
    ],
)
def test_a_row_lists_every_level_whose_environment_imports_its_code(code: str, levels: set[str]) -> None:
    found = ledger.problems([_row(implemented_at=[code])], ROOT)
    assert {
        level for level in sorted(ledger.LEVELS) if any(f"does not list {level}" in line for line in found)
    } == levels
    assert len(found) == len(levels)
    listed = _row(implemented_at=[code], used_by=sorted(levels), parity_case="drop_damage")
    assert ledger.problems([listed], ROOT) == []


def test_a_not_modelled_row_needs_an_open_issue_or_a_decision() -> None:
    def ownerless(owner: str, source: str = "not_modelled") -> list[str]:
        return ledger.ownerless([_row(id="a.b", source=source, owner=owner)], {7, DECISIONS}.__contains__)

    assert ownerless("#7") == []
    assert ownerless("#8, #7") == []
    assert ownerless("#8, #50: signed as later") == []
    # The decision log is an open issue too, but its bare number names no decision.
    for owner in ("#8", "#8, #9", "#50", "none"):
        assert [line.split(":")[0] for line in ownerless(owner)] == ["a.b"]
    assert ownerless("#8", source="measured") == []


def test_the_owner_command_fails_when_an_owner_issue_is_closed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [_row(id="a.b", source="not_modelled", owner="#8"), _row(id="c.d", source="not_modelled", owner="#7")]
    monkeypatch.setattr(ledger, "load", lambda: rows)
    monkeypatch.setattr(ledger, "_open_on_github", lambda number: number == 7)
    assert ledger.main(["ledger", "--owners"]) == 1
    out = capsys.readouterr().out
    assert "a.b" in out
    assert "c.d" not in out
    monkeypatch.setattr(ledger, "_open_on_github", lambda _: True)
    assert ledger.main(["ledger", "--owners"]) == 0


def test_the_door_times_are_the_four_measured_doors() -> None:
    document = json.loads((ROOT / "tests" / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
    golden = {v["name"]: v.get("expected") for v in document["values"]}
    row = next(r for r in ledger.load() if r["id"] == "door.times")
    for door, cause in (
        ("door_sliding_touch", "bump"),
        ("door_sliding_near", "near"),
        ("door_rotating_touch", "bump"),
        ("door_rotating_use", "use"),
    ):
        opened, passed = (golden[f"door.{door}.{cause}.{key}"] for key in ("open_seconds", "pass_seconds"))
        assert f"open {opened:.2f} s, pass {passed:.2f} s" in row["value"], door


def test_a_rule_whose_switch_is_off_in_a_final_configuration_is_listed_with_the_reason() -> None:
    on = functools.cache(finalconfigs.switch_is_on)
    assert ledger.switch_problems(ledger.load(), on) == []


def test_a_switch_that_is_turned_off_is_reported_by_the_id_of_its_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ledger, "SWITCHED_OFF", {})
    row = _row(id="mine", used_by=["level1"], switch={"level1": ["here", "there"]})
    assert ledger.switch_problems([row], lambda level, name: True) == []
    found = ledger.switch_problems([row], lambda level, name: name == "here")
    assert found == ["mine: 'there' is off in the final configuration of level1"]
    monkeypatch.setattr(ledger, "SWITCHED_OFF", {("mine", "level1"): "open"})
    assert ledger.switch_problems([row], lambda level, name: name == "here") == []
    assert "where it is on" in ledger.switch_problems([row], lambda level, name: True)[0]


def test_a_switch_that_does_not_exist_is_reported() -> None:
    row = _row(id="mine", used_by=["level1"], switch={"level1": "no_such_setting"})
    assert "mine: level1 has no setting 'no_such_setting'" in ledger.switch_problems([row], finalconfigs.switch_is_on)


def test_a_switch_of_a_level_that_does_not_play_the_rule_is_reported() -> None:
    assert "switch names level2" in "".join(ledger.problems([_row(switch={"level2": "drops"})], ROOT))
