"""Weapon timing columns from model sequences."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.sim import mdl_sequences as M
from mapgen.sim import weapon_timings as T
from mapgen.sim.guns import GUNS, MEASURED
from tests.sim.mdl_builder import build_mdl, reader


def _files() -> dict[str, bytes]:
    return {
        "v_a.mdl": build_mdl(
            [
                ("ready", "ACT_VM_READY", 30.0, 61, [(0.1, 46)]),
                ("draw", "ACT_VM_DRAW", 30.0, 22, []),
                ("rl", "ACT_VM_RELOAD", 30.0, 91, [(0.1, 5004), (0.5, 46)]),
            ],
            ["v_a_anims.mdl"],
        ),
        "v_a_anims.mdl": build_mdl(
            [("rle", "ACT_VM_RELOADEMPTY", 20.0, 61, [(0.7, 46)]), ("d2", "ACT_VM_DRAW", 30.0, 2, [])]
        ),
    }


def test_columns_come_from_the_activities_with_the_first_sequence_winning() -> None:
    derived = T.derive(M.load(reader(_files()), "v_a.mdl"))
    # ready: 2.0 s; draw: 0.7 s; tactical: event at 0.5 of 3.0 s; empty: 0.7 of 3.0 s (included model)
    assert derived == {
        "tactical": 1.5,
        "empty": pytest.approx(2.1, abs=T.TICK),
        "rack": 2.0,
        "draw": pytest.approx(0.7, abs=T.TICK),
    }
    assert (derived["empty"] or 0) >= 2.1
    assert (derived["draw"] or 0) >= 0.7


def test_a_value_the_models_do_not_hold_is_none() -> None:
    files = {"v_b.mdl": build_mdl([("ready", "ACT_VM_READY", 30.0, 61, [])])}
    derived = T.derive(M.load(reader(files), "v_b.mdl"))
    assert derived == {"tactical": None, "empty": None, "rack": 2.0, "draw": None}


@pytest.mark.parametrize(
    ("seconds", "tick"), [(1.0, 1.0), (1.0 + 1e-9, 1.0), (1.001, 1.0156), (0.71875, 0.7187), (0.0, 0.0)]
)
def test_times_round_up_to_the_next_tick(seconds: float, tick: float) -> None:
    assert T.to_tick(seconds) == tick


def test_the_table_is_byte_identical_across_runs() -> None:
    files = _files()
    views = {"weapon_b": "v_a.mdl", "weapon_a": "v_a.mdl"}
    first = T.table_json(T.derive_all(views, reader(files)))
    second = T.table_json(T.derive_all(views, reader(files)))
    assert first == second
    doc = json.loads(first)
    assert list(doc["weapons"]) == ["weapon_a", "weapon_b"]
    assert doc["schema_version"] == T.SCHEMA_VERSION


def test_theater_rates_divide_the_reload_and_draw_times() -> None:
    models = M.load(reader(_files()), "v_a.mdl")
    derived = T.derive(models, {"reload_speed": 1.5, "draw_speed": 2.0})
    assert derived["tactical"] == 1.0
    assert derived["rack"] == 1.0
    assert derived["draw"] == pytest.approx(0.35, abs=T.TICK)
    assert (derived["draw"] or 0) >= 0.35


@pytest.mark.parametrize("rate", [0, -1.0, "fast"])
def test_a_rate_that_is_not_positive_is_refused(rate: object) -> None:
    with pytest.raises(ValueError, match="not a positive rate"):
        T.derive(M.load(reader(_files()), "v_a.mdl"), {"reload_speed": rate})


def test_include_paths_with_backslashes_and_capitals_resolve() -> None:
    files = {
        "models/v_a.mdl": build_mdl([], ["models\\V_A_Anims.mdl"]),
        "models/v_a_anims.mdl": build_mdl([("rl", "ACT_VM_RELOAD", 30.0, 31, [(0.5, 46)])]),
    }
    assert T.derive(M.load(reader(files), "models/v_a.mdl"))["tactical"] == 0.5


def test_the_directory_reader_stays_inside_its_directory(tmp_path: Path) -> None:
    (tmp_path / "game").mkdir()
    (tmp_path / "game" / "a.mdl").write_bytes(b"x")
    (tmp_path / "secret.mdl").write_bytes(b"y")
    read = T.directory_reader(tmp_path / "game")
    assert read("a.mdl") == b"x"
    assert read("../secret.mdl") is None
    assert read("missing.mdl") is None


@pytest.mark.parametrize(("column", "count"), [("tactical", 64), ("empty", 36), ("rack", 50), ("draw", 71)])
def test_every_derived_cell_is_within_a_tick_of_the_measured_weapon(column: str, count: int) -> None:
    table = T.load()
    checked = 0
    for weapon, gun in MEASURED.items():
        measured = getattr(gun, column)
        if measured is None or column in T.MEASURED_CELLS.get(weapon, frozenset()):
            continue
        derived = table[weapon][column]
        assert derived is not None, weapon
        # The measured reloads are cut to 3 decimals, the racks and draws to 4.
        assert abs(derived - measured) <= T.TICK + 1e-3, (weapon, derived, measured)
        checked += 1
    # The measured weapons less the cells the derivation does not settle.
    assert checked == count


def test_a_measured_cell_is_one_the_derivation_does_not_settle() -> None:
    table = T.load()
    for weapon, columns in T.MEASURED_CELLS.items():
        for column in columns:
            measured = getattr(MEASURED[weapon], column)
            derived = table.get(weapon, {}).get(column)
            assert measured is not None, (weapon, column)
            assert derived is None or abs(derived - measured) > T.TICK + 1e-3, (weapon, column)


def test_the_gun_table_plays_the_derived_value_except_in_a_measured_cell() -> None:
    # The m4a1's tactical reload: measured 2.843 s (cut to 3 decimals), the fill event's tick is 2.84375 s.
    assert GUNS["weapon_m4a1"].tactical == 2.8437
    # The acr's empty reload is a measured cell: the gun plays the measured 2.312 s, not the later fill event.
    assert GUNS["weapon_acr"].empty == 2.312
    # A weapon the model data has no view model for keeps every measured column.
    assert GUNS["weapon_m1014"].draw == 0.7655


def test_apply_takes_the_measured_value_only_where_the_derivation_does_not_settle_it() -> None:
    measured = {"tactical": 2.0, "empty": 3.0, "rack": 1.0, "draw": None}
    table = {"weapon_a": {"tactical": 2.01, "empty": 2.5, "rack": None, "draw": 0.7}}
    got = T.apply("weapon_a", measured, table, round_by_round=False, measured_cells={"weapon_a": frozenset({"empty"})})
    assert got == {"tactical": 2.01, "empty": 3.0, "rack": 1.0, "draw": 0.7}
    assert T.apply("weapon_b", measured, table, round_by_round=False, measured_cells={}) == measured
    rounds = T.apply("weapon_a", measured, table, round_by_round=True, measured_cells={})
    assert rounds == {"tactical": None, "empty": None, "rack": 1.0, "draw": 0.7}


@pytest.mark.corpus
def test_the_committed_table_is_what_the_game_models_give(corpus_dir: Path, tmp_path: Path) -> None:
    views = json.loads((corpus_dir / "MANIFEST.json").read_text())["weapon_models_by_weapon"]
    (tmp_path / "views.json").write_text(json.dumps(views))
    for name in ("one.json", "two.json"):
        assert T.main([str(corpus_dir), str(tmp_path / "views.json"), str(tmp_path / name)]) == 0
    assert (tmp_path / "one.json").read_bytes() == (tmp_path / "two.json").read_bytes()
    assert (tmp_path / "one.json").read_bytes() == T.TABLE_FILE.read_bytes()
