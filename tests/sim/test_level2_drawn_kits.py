"""Level 2 with drawn kits: the commander reads the kits of the lives that are played, and the exam plays them apart."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import jaxbatch, kit_table, level1guns, level2env, level2exam, utilityorder
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.jaxbatch import DeviceState, JaxBatch, peek
from mapgen.sim.jaxstock import COMBAT, HOLD, HOLDER, LOOK, StockState
from mapgen.sim.kit_draw import EXAM_BUDGETS, Pool
from mapgen.sim.level0loadout import ARMOUR_CLASSES
from mapgen.sim.level2env import (
    LEVEL2_STAGES,
    Level2Config,
    Level2Env,
    Level2EnvError,
    RoundState,
    scripted_commander,
)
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
    guns, armour = env._engagement[dealt.kit_guns[rows, 0]], kit_table.armour_classes(dealt)[rows]
    sent = env.side_state("attack", "kit")
    assert (sent[..., -len(ARMOUR_CLASSES) :].argmax(axis=-1) == armour).all()
    named = sent[..., len(ALL_KINDS) : len(ALL_KINDS) + len(ENGAGEMENT_CLASSES)]
    assert (named.sum(axis=-1) == (guns >= 0)).all()
    assert (named.argmax(axis=-1) == guns)[guns >= 0].all()


def test_the_kit_block_and_the_kit_report_follow_the_kit_of_each_life() -> None:
    env = Level2Env(_sim(), CONFIG, 5)
    _check_life(env)
    before = np.asarray(env.batch.state["kit_row"]).copy()
    env.batch.state["respawns"] = np.asarray(env.batch.state["respawns"]) + 1
    env.batch.step()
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


def test_only_the_sharpshooters_of_the_servers_bots_hold_a_hiding_spot() -> None:
    sim = _sim()
    hidden = tuple(replace(a, hiding_spots=(a.center,), hiding_spot_flags=(0,)) for a in sim.areas)
    # Nobody sees anybody, so no fight calls the defenders away.
    blind = np.zeros_like(sim.visibility)
    calm_map = replace(sim, areas=hidden, visibility=blind, ray_visibility=blind)
    env = Level2Env(calm_map, replace(CONFIG, rounds=16, stock_defenders=True), 5)
    assert env.kits is not None
    kits = env.kits
    team = env.defend_team
    env.step(scripted_commander(env.sim_map, tables=env.tables))
    held = next(own for own in env.batch.hook_state if f"state.{team}.0" in own)
    mode = np.asarray(held[f"state.{team}.{StockState._fields.index('mode')}"])
    first = kits.lives[:, env.batch.team == team, 0]
    sharp = np.asarray([[kits.kits[k].template == HOLDER for k in row] for row in first], dtype=bool)
    assert sharp.any()
    assert not sharp.all()
    assert (mode[~sharp] != HOLD).all()
    calm = (mode != COMBAT) & (mode != LOOK)
    assert (sharp & calm).any()
    assert (mode[sharp & calm] == HOLD).all()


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
    rounds = {"fixture": [[0.5, 1.0]] * 4}
    cells: dict[str, Any] = {n: {"measure": 0.5, "rounds": rounds} for n in level2exam.cells(CONFIG)}
    other = {n: {**c, "measure": 0.0 if n.startswith(level2exam.KITS_PREFIX) else 0.5} for n, c in cells.items()}
    assert level2exam.pass_rules(other, cells, 0.1, 1.0) == level2exam.pass_rules(cells, cells, 0.1, 1.0)


def test_the_drawn_kits_refuse_what_they_cannot_play() -> None:
    for wrong in ({"armour_classes": True}, {"drawn_kits": False, "kit_budget": 35}, {"kit_budget": -1}):
        with pytest.raises(Level2EnvError):
            replace(CONFIG, **wrong)


def test_no_team_that_must_destroy_a_cache_is_made_to_hold_an_explosive() -> None:
    caches = next(s for s in LEVEL2_STAGES if s.name == "level2-caches")
    config = replace(CONFIG, stage=caches, rounds=16, kit_budget=2)
    env = Level2Env(test_level2_cache._sim(), config, 5, explosive_tables=test_level2_cache._tables())
    assert env.kits is not None
    attack = env._players("attack")
    sides = [int(i not in attack) for i in range(env.batch.team.size)]
    drawn = kit_table.plan(Pool.live(), 5, 16, sides, budget=2, least=config.kit_rows)
    held = env.kits.explosives[env.kits.lives]
    assert (held == drawn.explosives[drawn.lives]).all()
    kinds = [ALL_KINDS.index(k) for k in ("frag", "launcher", "fire", "incendiary")]
    assert not held[:, attack][..., kinds].any(axis=(1, 2, 3)).all()


def _read_one_by_one(state: Any, name: str) -> np.ndarray[Any, Any]:
    """An entry read as before: a copy of its own, which takes the place of the entry on the device."""
    return np.asarray(state[name])


def _plain(obs: Any) -> Any:
    """`obs` with its random keys as numbers."""
    return obs._replace(key=jax.random.key_data(obs.key), round_key=jax.random.key_data(obs.round_key))


def _all_that_a_round_gives(config: Level2Config) -> list[Any]:
    """Every observation and reward of a round, its state in the middle, and those of the round that goes on from it."""
    env, out = Level2Env(_sim(), config, 7), []
    commander = scripted_commander(env.sim_map, tables=env.tables)

    def watch(obs: Any) -> Any:
        out.extend(np.asarray(x) for x in jax.tree.leaves(_plain(obs)))
        return commander(obs)

    def play(world: Level2Env, seconds: int) -> None:
        for _ in range(seconds):
            reward = world.step(watch)
            out.extend((reward.attack, reward.defend, world.spirit_credit(0.5)))

    def keep(world: Level2Env) -> RoundState:
        saved = world.save()
        out.extend(saved.arrays[k] for k in sorted(saved.arrays))
        return saved

    play(env, 8)
    saved = keep(env)
    play(env, 6)
    keep(env)
    again = Level2Env(_sim(), config, 7)
    again.load(saved)
    play(again, 6)
    keep(again)
    return out


def test_one_transfer_a_tick_gives_the_same_round_as_a_transfer_for_each_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    config = replace(CONFIG, stage=LEVEL2_STAGES[-1], time_limit=30.0)
    together = _all_that_a_round_gives(config)
    monkeypatch.setattr(JaxBatch, "read_each_tick", lambda *_, **__: None)
    for module in (jaxbatch, level1guns, level2env, utilityorder):
        monkeypatch.setattr(module, "peek", _read_one_by_one)
    alone = _all_that_a_round_gives(config)
    assert len(together) == len(alone) > 100
    for one, other in zip(together, alone, strict=True):
        assert one.dtype == other.dtype
        np.testing.assert_array_equal(one, other)


def test_the_entries_read_each_tick_stay_on_the_device_and_a_write_replaces_the_copy() -> None:
    env = Level2Env(_sim(), CONFIG, 5)
    env.tick()
    state = env.batch.state
    assert isinstance(state, DeviceState)
    read = {n for n in level2env.CORE_READ if n in state}
    assert set(state.views) == read
    assert read <= set(state.on_device())
    for name in read:
        np.testing.assert_array_equal(state.views[name], np.asarray(state.raw(name)), err_msg=name)
    state["alive"][0, 0] = False
    assert not peek(state, "alive")[0, 0]
    state["stage"] = np.full_like(peek(state, "stage"), 1)
    assert (peek(state, "stage") == 1).all()
