"""The commander of level 2 chooses kits: the running batch plays them, at the next life or the next resupply."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import kit_draw, kit_table, level2exam
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.jaxbatch import JaxEngagement, _device_inputs
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.kit_draw import Pool
from mapgen.sim.level2env import (
    KIT_STAGE,
    KNOB_RANGES,
    LEVEL2_STAGES,
    Level2Config,
    Level2Env,
    Level2EnvError,
    RoundState,
    saved_scripted_round,
    scripted_commander,
)
from mapgen.sim.level2kits import KitCommander, KitPolicy, fixed_kits
from mapgen.sim.weapon_slots import MAX_GUNS
from tests.sim.test_level2_cache import SPAWN, _sim, _tables

PLAYERS, FOES, ROUNDS = 3, 2, 2
KNOBS = {
    **KNOB_RANGES,
    "report_delay": (0.0, 0.0),
    "report_drop": (0.0, 0.0),
    "latency": (0.0, 0.0),
    "replan_interval": (1.0, 1.0),
}
CONFIG = Level2Config(
    stage=LEVEL2_STAGES[-1],
    attackers=PLAYERS,
    defenders=FOES,
    rounds=ROUNDS,
    knob_ranges=KNOBS,
    kit_stats=True,
    drawn_kits=True,
    kit_budget=120,
    choose_kits=True,
    time_limit=120.0,
)


def _env(config: Level2Config = CONFIG) -> Level2Env:
    return Level2Env(_sim(), config, 4, explosive_tables=_tables())


@functools.cache
def _names() -> tuple[int, str, str]:
    """The class that has a launcher, a primary gun of it and the launcher."""
    env = _env()
    shop = env.shop
    assert shop is not None
    for klass, (team, _) in enumerate(shop.classes):
        legal = np.flatnonzero(np.asarray(shop.items.legal[klass]))
        launchers = [shop.names[i] for i in legal if kit_table.KIND_OF.get(shop.names[i]) == "launcher"]
        guns = [shop.names[i] for i in legal if shop.kinds[i] == "gun" and float(shop.items.slot[i]) == 0]
        if team == "security" and launchers and guns:
            return klass, guns[0], launchers[0]
    raise AssertionError("no Security class buys a launcher")


def _policy(env: Level2Env, *names: str) -> KitPolicy:
    assert env.shop is not None
    return fixed_kits(env.shop, _names()[0], names)


def _commander(env: Level2Env, *names: str) -> KitCommander:
    return KitCommander(scripted_commander(env.sim_map, tables=env.tables), _policy(env, *names))


def _holder(env: Level2Env, *names: str) -> KitCommander:
    """Its bots keep the orders they have, so none is sent to a resupply."""
    return KitCommander(lambda _: env.standing_orders(), _policy(env, *names))


def _worn(env: Level2Env, player: int = 0) -> tuple[list[str], dict[str, int]]:
    """The guns (without the knife) and the explosives of a bot's kit, from the state that the batch plays."""
    state, kits = env.batch.state, env.kits
    assert kits is not None
    guns = [kits.names[int(i)].weapon for i in np.asarray(state["kit_guns"])[0, player, :MAX_GUNS] if i >= 0]
    counts = np.asarray(state["explosive_count"])[0, player]
    return guns, {ALL_KINDS[k]: int(n) for k, n in enumerate(counts) if n}


def _kill(env: Level2Env, player: int) -> None:
    alive = np.array(env.batch.state["alive"])
    alive[:, player] = False
    env.batch.state["alive"] = alive


def test_the_last_stage_is_the_one_before_it_with_chosen_kits() -> None:
    assert LEVEL2_STAGES[-1].name == KIT_STAGE
    assert LEVEL2_STAGES[-1].features == LEVEL2_STAGES[-2].features
    with pytest.raises(Level2EnvError, match="choose_kits"):
        replace(CONFIG, stage=LEVEL2_STAGES[1])
    with pytest.raises(Level2EnvError, match="choose_kits"):
        replace(CONFIG, drawn_kits=False, kit_budget=None)


def test_a_chosen_kit_is_worn_from_the_start_then_after_a_death_and_at_a_resupply() -> None:
    env = _env()
    _, gun, launcher = _names()
    env._choose_kits("attack", _holder(env, gun))
    assert _worn(env)[1] == {}
    before = np.asarray(env.batch.state["kit_row"])[:, PLAYERS:].copy()
    env.step(_holder(env, gun))
    for player in range(PLAYERS):
        assert _worn(env, player) == ([gun], {})
    # The other side has no commander, so it keeps its drawn kits.
    assert (np.asarray(env.batch.state["kit_row"])[:, PLAYERS:] == before).all()
    # A dead bot gets its next kit. A living one keeps what it has.
    _kill(env, 0)
    env.step(_holder(env, gun, launcher))
    assert (np.asarray(env.batch.state["kit_next"])[:, 0] >= 0).all()
    assert (np.asarray(env.batch.state["kit_next"])[:, 1:] == -1).all()
    respawns, alive = np.array(env.batch.state["respawns"]), np.array(env.batch.state["alive"])
    respawns[:, 0], alive[:, 0] = respawns[:, 0] + 1, True
    env.batch.state["respawns"], env.batch.state["alive"] = respawns, alive
    env.tick()
    assert _worn(env, 0) == ([gun], {"launcher": 1})
    assert (np.asarray(env.batch.state["kit_next"]) == -1).all()
    assert _worn(env, 1) == ([gun], {})
    # A bot sent back to its spawn zone gets a new kit there, and only there.
    orders = env.standing_orders()
    area = np.array(orders.area)
    env.batch.place(np.array([[False, True, False, *[False] * FOES]] * ROUNDS), np.full((ROUNDS, PLAYERS + FOES), 9))
    area[:, 1] = SPAWN
    env.set_orders(orders._replace(area=area))
    env._choose_kits("attack", _holder(env, gun, launcher))
    env.tick()
    assert _worn(env, 1) == ([gun], {})
    own = env.batch.hook_state[next(i for i, h in enumerate(env.batch.hooks) if type(h).__name__ == "JaxResupply")]
    own["last_tick"] = np.full_like(own["last_tick"], -(10**6))
    env.batch.place(
        np.array([[False, True, False, *[False] * FOES]] * ROUNDS), np.full((ROUNDS, PLAYERS + FOES), SPAWN)
    )
    env.tick()
    env.tick()
    # Nobody changes its kit in front of an enemy.
    assert np.asarray(env.batch.sight)[0, 1].any()
    assert _worn(env, 1) == ([gun], {})
    for foe in range(PLAYERS, PLAYERS + FOES):
        _kill(env, foe)
    env.tick()
    env.tick()
    assert _worn(env, 1) == ([gun], {"launcher": 1})


def _same(one: Any, two: Any) -> None:
    left, right = _device_inputs(one), _device_inputs(two)
    assert left.keys() == right.keys()
    for name in left:
        for a, b in zip(jax.tree.leaves(left[name]), jax.tree.leaves(right[name]), strict=True):
            assert a.shape == b.shape, name
            assert a.dtype == b.dtype, name
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=name)


@pytest.mark.parametrize(("room", "count"), [(None, 40), (1, 120)])
def test_kits_written_into_a_running_batch_give_the_tables_of_a_new_one(
    room: int | None, count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if room is not None:
        # Too small for the kits, so that the tables grow.
        monkeypatch.setattr(Level2Env, "_kit_room", lambda self, agents: room)
    config = replace(CONFIG, stock_defenders=True)
    env = _env(config)
    pool = Pool.live()
    drawn = tuple(dict.fromkeys(kit_table.plan(pool, 77, 4, [0] * 6 + [1] * 6).kits))
    assert len(drawn) >= count
    assert env.shop is not None
    assert env._wardrobe is not None
    size = len(env._wardrobe.table.kits)
    rows: list[int] = []
    # Drawn kits stand for chosen ones, a few at a time as in a round.
    monkeypatch.setattr(type(env.shop), "kit", lambda self, klass, choices: drawn[choices[0]])
    for picks in np.arange(count).reshape(8, -1, 1):
        rows += env._add_kits(np.zeros(len(picks), np.int32), picks)
    assert env.kits is not None
    assert (len(env.kits.kits) > size) == (room is not None)
    alone = kit_table.table(pool, drawn[:count], np.zeros((1, 1, 1), np.int32), np.zeros((1, 1), np.int32))
    for k, row in enumerate(rows):
        assert env.kits.kits[row] == drawn[k]
        for name in ("explosives", "launchers", "armour", "weights", "night_vision", "kit_class", "capacity"):
            np.testing.assert_array_equal(getattr(env.kits, name)[row], getattr(alone, name)[k])
        for mine, theirs in zip(env.kits.kit_guns[row], alone.kit_guns[k], strict=True):
            assert (mine < 0) == (theirs < 0)
            if theirs >= 0:
                a, b = kit_table.of_guns(env.kits, [mine]), kit_table.of_guns(alone, [theirs])
                assert (a.guns, a.names, a.ammo) == (b.guns, b.names, b.ammo)
                np.testing.assert_array_equal(a.slots, b.slots)
                np.testing.assert_array_equal(a.bullets.damage.damages, b.bullets.damage.damages)
                np.testing.assert_array_equal(a.bullets.pierce.power_y, b.bullets.pierce.power_y)
                assert a.bullets.suppression == b.bullets.suppression
    engage = env.batch.hooks[env._engage]
    assert isinstance(engage, JaxEngagement)
    whole = JaxEngagement(
        ["rifle"] * (PLAYERS + FOES),
        kit_table=env.kits,
        team_kill_credit=True,
        drops=True,
        aim_punch=[False] * PLAYERS + [True] * FOES,
        suppression=True,
    )
    # Every table of the engagement, so that a new one that `refill` forgets shows here.
    mine = _device_inputs(engage)
    for name, table in _device_inputs(whole).items():
        for a, b in zip(jax.tree.leaves(mine[name]), jax.tree.leaves(table), strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=name)
    assert engage.gun_names == whole.gun_names
    assert engage._bullets is not None
    assert whole._bullets is not None
    for a, b in zip(engage._bullets.inner_owners(), whole._bullets.inner_owners(), strict=True):
        _same(a, b)
    assert env._kit_hook is not None
    fresh = JaxKits(env.kits, changes=True)
    fresh._curves = {}
    fresh._load(env.kits)
    _same(env._kit_hook, fresh)
    assert env._kits is not None
    np.testing.assert_array_equal(env._kits[rows], kit_table.kit_blocks(env.kits)[rows])


def test_a_saved_round_goes_on_with_the_chosen_kits() -> None:
    _, gun, launcher = _names()
    env = _env()
    env.step(_commander(env, gun))
    _kill(env, 1)
    env.step(_commander(env, gun, launcher))
    saved = RoundState.from_bytes(env.save().to_bytes())
    again = Level2Env.from_state(_sim(), CONFIG, saved, explosive_tables=_tables())
    for one in (env, again):
        one.play(_commander(one, gun), seconds=3.0)
    assert env.batch.state.keys() == again.batch.state.keys()
    for name, value in env.batch.state.items():
        np.testing.assert_array_equal(np.asarray(value), np.asarray(again.batch.state[name]), err_msg=name)


def test_a_round_that_starts_midway_asks_for_a_kit_at_the_next_death() -> None:
    saved = saved_scripted_round(_sim(), CONFIG, 4, 2.0, [_sim().map_name], explosive_tables=_tables())
    env = Level2Env.from_state(_sim(), CONFIG, saved, explosive_tables=_tables())
    assert env.shop is not None
    assert env.kits is not None
    _, gun, _ = _names()
    _kill(env, 0)
    alive = np.asarray(env.batch.state["alive"])[:, :PLAYERS]
    assert alive.any()
    # Nobody is sent to a resupply.
    orders = env.standing_orders()
    env.set_orders(orders._replace(area=np.full(np.shape(orders.area), 9)))
    asked: list[Any] = []
    choose = _policy(env, gun)

    def kits(request: Any) -> Any:
        asked.append(request)
        return choose(request)

    env._choose_kits("attack", KitCommander(lambda _: env.standing_orders(), kits))
    # A round that was over at the saved second asks for nothing.
    over = np.asarray(env.batch.state["round_over"])[:, None]
    assert not over.all()
    np.testing.assert_array_equal(asked[0].ask, ~alive & ~over)
    # The drawn classes of the living hold their squad slots. A drawn kit can be of a class of the other team, which
    # this side's commander never gets.
    rows = np.asarray(env.batch.state["kit_row"])[:, :PLAYERS]
    seats = np.asarray(env.shop.items.seats)
    for r in range(ROUNDS):
        for k in {env.shop.class_of(env.kits.kits[int(i)]) for i in rows[r][alive[r]]} - {-1}:
            held = sum(env.shop.class_of(env.kits.kits[int(i)]) == k for i in rows[r][alive[r]])
            mine = env.shop.classes[k][0] == "security"
            assert asked[0].free[r, k] == (max(seats[k] - held, 0) if mine else 0)
    env._choose_kits("attack", KitCommander(lambda _: env.standing_orders(), kits))
    assert len(asked) == 1


def test_a_defender_that_the_round_plays_without_gets_no_kit() -> None:
    env = _env(replace(CONFIG, learner="defend", defender_range=(1, 1)))
    assert env.shop is not None
    asked: list[Any] = []
    kits = fixed_kits(env.shop, next(i for i, (team, _) in enumerate(env.shop.classes) if team == "insurgents"), ())

    def policy(request: Any) -> Any:
        asked.append(request)
        return kits(request)

    env._choose_kits("defend", KitCommander(lambda _: env.standing_orders("defend"), policy))
    assert asked[0].ask.sum(axis=1).tolist() == [1] * ROUNDS
    np.testing.assert_array_equal(asked[0].ask, np.asarray(env.batch.state["alive"])[:, PLAYERS:])


def test_the_commander_gets_the_points_that_a_team_at_a_cache_plays_with(monkeypatch: pytest.MonkeyPatch) -> None:
    # Too few points for any explosive that destroys a cache: the round has more, and the choice sees them.
    monkeypatch.setattr(kit_draw, "draw_budgets", lambda *_: (0, 0))
    env = _env(replace(CONFIG, kit_budget=None))
    _, gun, _ = _names()
    asked: list[Any] = []
    choose = _policy(env, gun)

    def kits(request: Any) -> Any:
        asked.append(request)
        return choose(request)

    env.step(KitCommander(scripted_commander(env.sim_map, tables=env.tables), kits))
    assert env.kits is not None
    points = env.kits.budgets[:, :PLAYERS]
    assert (points > 0).all()
    np.testing.assert_array_equal(asked[0].budget, points)


def test_a_good_kit_beats_a_bad_one_where_the_team_must_destroy_a_cache() -> None:
    _, gun, launcher = _names()
    stage = replace(LEVEL2_STAGES[-1], features=replace(LEVEL2_STAGES[-1].features, counterattacks=False))
    config = replace(CONFIG, stage=stage)
    taken, without = {}, {}
    for kit in ((gun, launcher), (gun,)):
        env = _env(config)
        alive = np.array(env.batch.state["alive"])
        alive[:, PLAYERS:] = False
        env.batch.state["alive"] = alive
        look = level2exam._CacheKits(env)
        commander = _commander(env, *kit)
        while not env.done and env.time < 60.0:
            env.step(commander)
            look.look()
        taken[kit] = float(np.mean(np.asarray(env.batch.state["stages_done"])))
        without[kit] = look.result()["cache_seconds_without_explosive"] / look.result()["cache_seconds"]
    assert taken == {(gun, launcher): 1.0, (gun,): 0.0}
    assert without == {(gun, launcher): 0.0, (gun,): 1.0}


def test_the_exam_plays_the_commanders_own_kits_beside_drawn_ones() -> None:
    names = list(level2exam.cells(CONFIG))
    own = [n for n in names if n.startswith(level2exam.KITS_PREFIX)]
    drawn = [n for n in names if n.startswith(level2exam.DRAWN_PREFIX)]
    assert len(own) == len(drawn) > 0
    for a, b in zip(own, drawn, strict=True):
        one, two = level2exam.cell_config(CONFIG, a), level2exam.cell_config(CONFIG, b)
        assert one.choose_kits
        assert replace(one, choose_kits=False) == two
    assert not [n for n in level2exam.cells(replace(CONFIG, choose_kits=False)) if n in drawn]
    cell = {"measure": 0.75, "cache_seconds": 10.0, "cache_seconds_without_explosive": 4.0}
    results = {n: cell if n in own else {**cell, "measure": 0.5, "cache_seconds_without_explosive": 0.0} for n in names}
    effect = level2exam.kit_effect(results)
    assert len(effect) == len(own)
    for row in effect.values():
        assert row["gain"] == 0.25
        assert row["no_cache_explosive_chosen"] == 0.4
        assert row["no_cache_explosive_drawn"] == 0.0
