"""Weapon timing columns from model sequences."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.sim import mdl_sequences as M
from mapgen.sim import weapon_timings as T
from mapgen.sim.guns import MEASURED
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


@pytest.mark.parametrize(("seconds", "tick"), [(1.0, 1.0), (1.0 + 1e-9, 1.0), (1.001, 1.0156), (0.0, 0.0)])
def test_times_round_up_to_the_next_tick(seconds: float, tick: float) -> None:
    assert T.to_tick(seconds) == tick


def test_the_table_is_byte_identical_across_runs() -> None:
    files = _files()
    views = {"weapon_b": "v_a.mdl", "weapon_a": "v_a.mdl"}
    first = T.table_json(T.derive_all(views, reader(files)))
    second = T.table_json(T.derive_all(views, reader(files)))
    assert first == second
    assert list(json.loads(first)["weapons"]) == ["weapon_a", "weapon_b"]


@pytest.mark.corpus
def test_derived_times_match_the_measured_ones_within_a_tick(corpus_dir: Path) -> None:
    manifest = json.loads((corpus_dir / "MANIFEST.json").read_text())["weapon_models_by_weapon"]

    def read(name: str) -> bytes | None:
        path = corpus_dir / name
        return path.read_bytes() if path.is_file() else None

    derived = T.derive_all({w: v["view_model"] for w, v in manifest.items()}, read)
    wrong = []
    for weapon, gun in MEASURED.items():
        for column in T.COLUMNS:
            measured = getattr(gun, column)
            if measured is not None and (
                derived[weapon][column] is None or abs(derived[weapon][column] - measured) > T.TICK + 1e-3
            ):
                wrong.append((weapon, column))
    assert wrong == []
