"""The commander of level 2 chooses kits: the running batch plays them, at the next life or the next resupply."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any, cast

import jax
import numpy as np
import pytest

from mapgen.sim import kit_catalogue, kit_device, kit_draw, kit_table, level2exam, thrown, weapon_stats
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.jaxbatch import JaxEngagement, _device_inputs
from mapgen.sim.kit_draw import DrawnGun
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level2commanders import SECOND_TICKS, play_whole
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
from mapgen.sim.level2kits import KIT_HEAD, KitCommander, KitNet, KitPolicy, fixed_kits, initial, policy_of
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
        launchers = [shop.names[i] for i in legal if thrown.kind_of(shop.names[i]) == "launcher"]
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
    # No resupply is due until the bot has the enemy in view: the head of a bot that was just placed takes a tick to
    # take in the enemies there.
    own["last_tick"] = np.full_like(own["last_tick"], 10**8)
    env.batch.place(
        np.array([[False, True, False, *[False] * FOES]] * ROUNDS), np.full((ROUNDS, PLAYERS + FOES), SPAWN)
    )
    env.tick()
    env.tick()
    own = env.batch.hook_state[next(i for i, h in enumerate(env.batch.hooks) if type(h).__name__ == "JaxResupply")]
    own["last_tick"] = np.full_like(own["last_tick"], -(10**6))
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


def _fitted_gun(env: Level2Env) -> tuple[str, tuple[str, str]]:
    """A gun of the class of `_names` with a foregrip and an optic that change its recoil and its zoom, and nothing that
    it plays. Of those, one
    whose upgrades weigh something, where there is one: the theater gives most of them no weight."""
    shop = env.shop
    assert shop is not None
    guns = kit_catalogue.Guns(shop)
    klass = _names()[0]
    doc = shop.pool.stats
    columns = list(weapon_stats.LAYOUT)
    recoil = [i for i, c in enumerate(columns) if c.startswith("recoil_")]
    zoom = columns.index("aimed_zoom")
    weights = kit_table.theater_reads.load()["upgrade_weights"]
    found: list[tuple[str, tuple[str, str]]] = []
    for g, name in enumerate(guns.names):
        if not np.asarray(shop.items.legal[klass])[shop.names.index(name)]:
            continue
        bare = weapon_stats.vector(doc, name, ())
        for chosen in guns.sets(g, ("underbarrel", "optics")):
            fitted = guns.part(chosen, ("underbarrel", "optics"))
            may = np.asarray(shop.items.upgrade_legal[klass])
            if len(fitted) != 2 or not all(may[shop.upgrades.index(u)] for u in fitted):
                continue
            if kit_table._played(shop.pool, DrawnGun(name, fitted), 0) != kit_table._played(
                shop.pool, DrawnGun(name), 0
            ):
                continue  # a foregrip with a reload sequence of its own on this gun
            vector = weapon_stats.vector(doc, name, fitted)
            if (vector[recoil] != bare[recoil]).any() and vector[zoom] != bare[zoom]:
                found.append((name, (fitted[0], fitted[1])))
    if not found:
        raise AssertionError("no gun of the class takes a foregrip and an optic")
    return max(found, key=lambda one: sum(float(weights[u]["value"]) for u in one[1] if u in weights))


def test_scripted_play_reads_nothing_of_a_gun_that_its_catalogue_row_lacks() -> None:
    """A catalogue row has no optics, and no underbarrel that changes nothing the gun plays. Scripted bots read neither:
    between the same gun with and without them only the weight can differ, which comes from the kit of the bot."""
    env = _env(replace(CONFIG, kit_budget=1000))
    shop = env.shop
    assert shop is not None
    gun, fitted = _fitted_gun(env)
    bare, full = _policy(env, gun), _policy(env, gun, *fitted)

    def kits(request: Any) -> Any:
        one, two = full(request), bare(request)
        first = np.arange(PLAYERS)[None] == 0
        return two._replace(choices=np.where(first[..., None], np.asarray(one.choices), np.asarray(two.choices)))

    env._choose_kits("attack", KitCommander(lambda _: env.standing_orders(), kits))
    env.step(KitCommander(lambda _: env.standing_orders(), kits))
    state = env.batch.state
    with_both, without = (int(np.asarray(state["gun_row"])[0, p]) for p in (0, 1))

    # The theater gives the two bots another recoil and another zoom. The commander's block holds neither, because it
    # holds only what is played (`weapon_stats.played_columns`).
    doc = shop.pool.stats
    one, two = (weapon_stats.vector(doc, gun, upgrades) for upgrades in (fitted, ()))
    assert (one != two).any()
    blocks = np.asarray(state["kit_block"])[0]
    played = np.isin(np.asarray(weapon_stats.LAYOUT), weapon_stats.played_columns(bullet_damage=True))
    for player, vector in ((0, one), (1, two)):
        block = weapon_stats.kit_block(np.where(played, vector, 0.0).astype(np.float32), None, None)
        np.testing.assert_array_equal(blocks[player], block)

    # The weight is the bot's own, with what the theater gives each upgrade. It gives most of them none.
    weight = np.asarray(state["kit_weight"])[0]
    reads = kit_table.theater_reads.load()["upgrade_weights"]
    heavier = sum(float(reads[u]["value"]) for u in fitted if u in reads)
    assert heavier > 0
    assert weight[0] - weight[1] == heavier

    # What plays: one row for both, and it is the gun that a drawn kit with these upgrades plays without kit choice.
    assert with_both == without
    assert kit_table._played(shop.pool, DrawnGun(gun, fitted), 0) == kit_table._played(shop.pool, DrawnGun(gun), 0)
    engagement = next(h for h in env.batch.hooks if isinstance(h, JaxEngagement))
    assert engagement.gun_names[with_both] == gun
    # No scripted bot that stands for a player has a recoil that reads the gun: only the server's bots punch.
    assert engagement._recoils is None
    motor = next(h for h in env.batch.hooks if isinstance(h, Level0Hook))
    assert motor.recoil_tables is None
    assert motor.gun_vectors is None


def _same(one: Any, two: Any) -> None:
    left, right = _device_inputs(one), _device_inputs(two)
    assert left.keys() == right.keys()
    for name in left:
        for a, b in zip(jax.tree.leaves(left[name]), jax.tree.leaves(right[name]), strict=True):
            assert a.shape == b.shape, name
            assert a.dtype == b.dtype, name
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=name)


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


def test_a_team_at_a_cache_gets_no_points_on_top_of_its_draw(monkeypatch: pytest.MonkeyPatch) -> None:
    # Too few points for any explosive that destroys a cache: the round has no more, and the choice sees them.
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
    assert (points == 0).all()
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


def _states(env: Level2Env) -> dict[str, np.ndarray[Any, Any]]:
    batch = env.batch
    states = {"core": batch.state, **{f"hook{i}": own for i, own in enumerate(batch.hook_state)}}
    return {f"{at}.{name}": np.asarray(own[name]) for at, own in states.items() for name in own}


def test_the_catalogue_is_one_for_all_environments() -> None:
    """One copy of it on the device for a process: its size costs a further environment nothing."""
    one, two = _env(), Level2Env(_sim(), CONFIG, 5, explosive_tables=_tables())
    assert one.kits is not None
    assert two.kits is not None
    assert one.shop is not None
    # The kits are each environment's own, and their guns are rows of the shared catalogue.
    assert one.kits.kits != two.kits.kits
    assert one.kits.names is two.kits.names
    assert one.kits.bullets is two.kits.bullets
    assert one.kit_inputs()["tables"] is two.kit_inputs()["tables"]
    held = [[_device_inputs(owner) for owner in env.batch._owners()] for env in (one, two)]
    rows = len(one.kits.guns)
    shared = own = 0
    for a, b in zip(*held, strict=True):
        for name in a:
            for x, y in zip(jax.tree.leaves(a[name]), jax.tree.leaves(b[name]), strict=True):
                if np.ndim(x) and len(x) == rows:
                    shared, own = shared + (x is y), own + (x is not y)
    assert shared > 30
    assert not own
    # Every gun that either side's classes can be dealt has its row.
    for seed in range(12):
        drawn = kit_table.plan(one.shop.pool, seed, 2, (0, 0, 1, 1), stock_sides=(1,))
        table = kit_device.build(one.shop, drawn).table
        for old, new in zip(drawn.kit_guns.ravel(), table.kit_guns.ravel(), strict=True):
            assert (old < 0) == (new < 0)
            if old >= 0:
                assert (drawn.names[old].weapon, drawn.guns[old]) == (table.names[new].weapon, table.guns[new])


@pytest.mark.parametrize("head", [False, True], ids=["always the same", "the network"])
def test_a_play_in_one_call_chooses_the_kits_that_the_seconds_choose(head: bool) -> None:
    seconds = 30
    _, gun, launcher = _names()

    def lead(env: Level2Env) -> KitCommander:
        assert env.shop is not None
        kits: Any = _policy(env, gun, launcher)
        if head:
            net = KitNet()
            weights = initial(net, env.shop.items, jax.random.key(1), kit_stats=True)
            kits = policy_of(net, {"params": {KIT_HEAD: weights}}, env.shop, 120.0, jax.random.key(7))
        return KitCommander(scripted_commander(env.sim_map, tables=env.tables), kits)

    env = _env()
    one = lead(env)
    for _ in range(seconds):
        env.step(one)
    old = _states(env)

    env = _env()
    two = lead(env)
    play_whole(env, two, count=seconds * SECOND_TICKS)
    new = _states(env)

    # Asked before the first spawn and again later: after a death or on the way to a resupply.
    counts = [cast(Any, c.kits).count for c in (two, one)]
    assert counts[0] == counts[1] > 1
    assert sorted(old) == sorted(new)
    differ = [name for name in old if old[name].tobytes() != new[name].tobytes()]
    assert not differ, {name: int((old[name] != new[name]).sum()) for name in differ}
