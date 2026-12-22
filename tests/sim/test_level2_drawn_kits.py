"""Level 2 with drawn kits: the commander reads the kits of the lives that are played, and the exam plays them apart."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim import kit_table, level2exam
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.kit_draw import EXAM_BUDGETS
from mapgen.sim.level0loadout import ARMOUR_CLASSES
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, Level2EnvError
from mapgen.sim.policy import ENGAGEMENT_CLASSES
from tests.sim import test_level2_cache
from tests.sim.test_level2env import _sim

CONFIG = Level2Config(
    stage=LEVEL2_STAGES[1], attackers=3, defenders=3, rounds=2, time_limit=5.0, kit_stats=True, drawn_kits=True
)


def _check_life(env: Level2Env) -> None:
    dealt = env.kits
    assert dealt is not None
    players = env._players("attack")
    lives = np.asarray(env.batch.state["respawns"])[:, players]
    rows = np.take_along_axis(dealt.lives[:, players], lives[..., None], axis=2)[..., 0]
    assert (np.asarray(env.batch.state["kit_row"])[:, players] == rows).all()
    assert (np.asarray(env.observation().kit) == kit_table.kit_blocks(dealt)[rows]).all()
    guns, armour = env._kit_classes()
    assert (armour[:, players] == kit_table.armour_classes(dealt)[rows]).all()
    assert (guns[:, players] == env._engagement[dealt.kit_guns[rows, 0]]).all()
    reports = env._sides["attack"].kit_reports
    assert reports is not None
    sent = np.asarray(reports.kit)
    assert (sent[..., -len(ARMOUR_CLASSES) :].argmax(axis=-1) == armour[:, players]).all()
    named = sent[..., len(ALL_KINDS) : len(ALL_KINDS) + len(ENGAGEMENT_CLASSES)]
    assert (named.sum(axis=-1) == (guns[:, players] >= 0)).all()


def test_the_kit_block_and_the_kit_report_follow_the_kit_of_each_life() -> None:
    env = Level2Env(_sim(), CONFIG, 5)
    _check_life(env)
    before = np.asarray(env.batch.state["kit_row"]).copy()
    env.batch.state["respawns"] = np.asarray(env.batch.state["respawns"]) + 1
    env.batch.step()
    env._send_kit_reports()
    assert (np.asarray(env.batch.state["kit_row"]) != before).any()
    _check_life(env)


def test_two_environments_of_one_seed_play_the_same_kits_and_stock_defenders_those_of_the_server() -> None:
    one, two = Level2Env(_sim(), CONFIG, 5), Level2Env(_sim(), CONFIG, 5)
    assert one.kits is not None
    assert two.kits is not None
    assert one.kits.kits == two.kits.kits
    assert (one.kits.lives == two.kits.lives).all()
    assert (one.kits.budgets == one.kits.budgets[:, :1]).all()
    stock = Level2Env(_sim(), replace(CONFIG, kit_budget=120, stock_defenders=True), 5)
    assert stock.kits is not None
    theirs = stock.batch.team == stock.defend_team
    assert (stock.kits.budgets[:, theirs] == 0).all()
    assert (stock.kits.budgets[:, ~theirs] == 120).all()


def test_the_exam_has_a_cell_for_each_budget_and_the_stock_bots_keep_their_kits() -> None:
    names = [n for n in level2exam.cells(CONFIG) if n.startswith(level2exam.KITS_PREFIX)]
    assert names == [f"{level2exam.KITS_PREFIX}{b}" for b in EXAM_BUDGETS]
    played = {n: level2exam.cell_config(CONFIG, n) for n in level2exam.cells(CONFIG)}
    assert [played[n].kit_budget for n in names] == [*EXAM_BUDGETS]
    stock = [f"{level2exam.STOCK_CELL}{settings}" for settings in ("server", "default")]
    assert [n for n, c in played.items() if c.stock_defenders and c.drawn_kits] == stock
    assert {c.kit_budget for n, c in played.items() if n not in names} == {level2exam.EXAM_BUDGET}
    # Without drawn kits the exam keeps its cells and its config.
    fixed = replace(CONFIG, drawn_kits=False)
    assert not [n for n in level2exam.cells(fixed) if n.startswith(level2exam.KITS_PREFIX)]
    assert level2exam.cell_config(fixed, "cross/mid/mid") == fixed


def test_no_pass_rule_reads_the_kit_cells() -> None:
    cells: dict[str, Any] = {n: {"objective_success": 0.5} for n in level2exam.cells(CONFIG)}
    other = {n: {"objective_success": 0.0 if n.startswith(level2exam.KITS_PREFIX) else 0.5} for n in cells}
    assert level2exam.pass_rules(other, cells, 0.1, 1.0) == level2exam.pass_rules(cells, cells, 0.1, 1.0)


def test_the_drawn_kits_refuse_what_they_cannot_play() -> None:
    for wrong in ({"armour_classes": True}, {"drawn_kits": False, "kit_budget": 35}, {"kit_budget": -1}):
        with pytest.raises(Level2EnvError):
            replace(CONFIG, **wrong)


def test_a_team_that_must_destroy_a_cache_always_has_an_explosive_for_it() -> None:
    caches = next(s for s in LEVEL2_STAGES if s.name == "level2-caches")
    config = replace(CONFIG, stage=caches, rounds=16, kit_budget=2)
    env = Level2Env(test_level2_cache._sim(), config, 5, explosive_tables=test_level2_cache._tables())
    assert env.kits is not None
    kinds = [ALL_KINDS.index(k) for k in ("frag", "launcher", "fire", "incendiary")]
    held = env.kits.explosives[env.kits.lives][..., kinds].any(axis=-1).all(axis=2)
    attack = env._players("attack")
    assert held[:, attack].any(axis=1).all()
    assert not np.delete(held, attack, axis=1).any(axis=1).all()
