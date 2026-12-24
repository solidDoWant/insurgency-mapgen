"""Level 2 takes a cache with the attackers' explosives, by orders alone, and gets new ones when they are used up."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, grenadetable, level2env
from mapgen.sim.cacheattack import (
    cache_aim,
    cache_plan,
    cache_reach,
    lethal_distance,
    shelter_areas,
    stands_near,
)
from mapgen.sim.explosive_use import C4, FIRE, FLASH, FRAG, KINDS, LAUNCHER, SMOKE
from mapgen.sim.jaxbatch import CACHE_HEALTH, JaxEngagement, _axes_of, _side_by_side
from mapgen.sim.jaxdrops import GRENADE, ITEM
from mapgen.sim.jaxexplosives import LYING, NO_CHARGE, JaxExplosives
from mapgen.sim.joined import Joined
from mapgen.sim.kitreport import REPORTED_KINDS
from mapgen.sim.level2env import (
    KNOB_RANGES,
    LEVEL2_STAGES,
    Level2Config,
    Level2Env,
    Orders,
    no_orders,
    scripted_commander,
)
from mapgen.sim.level2policy import RESUPPLY_SLOT, decode_orders, encode_orders, head_columns, masks_of
from mapgen.sim.map import SimMap
from mapgen.sim.screen import load_sim_map
from tests.sim.jax_support import without_resupply
from tests.sim.test_hull_clip import _box_mesh

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
CACHE_STAGE = LEVEL2_STAGES[3]
CACHE, SPAWN = 1, 2  # nav areas 512 units apart
PLAYERS = 3
NO_MESH = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


@functools.cache
def _sim() -> SimMap:
    """The fixture with a cache in place of its first capture zone."""
    sim = load_sim_map(BSP)
    first = sim.stages[0]
    assert first.objective is not None
    return replace(sim, stages=(replace(first, objective=replace(first.objective, kind="cache")),))


@functools.cache
def _tables() -> explosives.ExplosiveTables:
    return explosives.build_tables(_sim(), NO_MESH)


@functools.cache
def _tables_with_a_floor() -> explosives.ExplosiveTables:
    """A charge lies where it lands, so its world needs a ground: a flat one, at the height of the lowest area."""
    low = min(area.center[2] for area in _sim().areas)
    return explosives.build_tables(_sim(), _box_mesh([(-9000.0, -9000.0, low - 20.0, 9000.0, 9000.0, low)]))


def _env(
    *, guarded: bool = False, seconds: float | None = None, rounds: int = 1, floor: bool = False, **settings: Any
) -> Level2Env:
    knobs = {**KNOB_RANGES, "report_delay": (0.0, 0.0), "report_drop": (0.0, 0.0), "latency": (0.0, 0.0)}
    knobs["replan_interval"] = (1.0, 1.0)
    config = Level2Config(
        stage=CACHE_STAGE,
        attackers=PLAYERS,
        defenders=1,
        rounds=rounds,
        knob_ranges=knobs,
        time_limit=seconds,
        **settings,
    )
    env = Level2Env(_sim(), config, 4, explosive_tables=_tables_with_a_floor() if floor else _tables())
    if not guarded:
        alive = np.array(env.batch.state["alive"])
        alive[:, PLAYERS:] = False
        env.batch.state["alive"] = alive
    return env


def _throw(env: Level2Env, kind: int, throwers: int) -> None:
    """Order the first `throwers` attackers to throw an item of `kind` at the cache's area."""
    orders = no_orders(PLAYERS)
    here = np.arange(PLAYERS) < throwers
    orders = orders._replace(
        utility=jnp.asarray(np.where(here, kind + 1, orders.utility), jnp.int32),
        utility_area=jnp.asarray(np.where(here, CACHE, -1), jnp.int32),
    )
    rounds = len(env.batch.state["alive"])
    env.set_orders(Orders(*(None if v is None else jnp.broadcast_to(v, (rounds, *v.shape)) for v in orders)))


def _health(env: Level2Env) -> float:
    return float(np.asarray(env.batch.hook_state[env.batch.hooks.index(env.rules)]["cache_health"])[0])


def _play(env: Level2Env, seconds: float) -> None:
    for _ in range(round(seconds * 10)):
        if env.done:
            return
        env.tick()


def _won(env: Level2Env) -> bool:
    return int(np.asarray(env.batch.hook_state[env.batch.hooks.index(env.rules)]["outcome"])[0]) == 1


def test_ordered_frags_take_the_health_of_the_cache_and_the_second_one_destroys_it() -> None:
    env = _env()
    _throw(env, FRAG, 1)
    _play(env, 8.0)
    assert not env.done
    assert 0.0 < _health(env) < CACHE_HEALTH
    # The commander hears which kind each bot threw; its kit report still shows it.
    thrown = np.asarray(env.observation().thrown)[0]
    assert thrown.tolist() == [1 << FRAG, 0, 0]
    _throw(env, FRAG, PLAYERS)
    _play(env, 8.0)
    assert _won(env)


def test_one_ordered_launcher_round_at_the_cache_destroys_it() -> None:
    # One bot fires its only round in each game, so no second hit helps; a round may fly past.
    env = _env(rounds=32)
    without_resupply(env)
    _throw(env, LAUNCHER, 1)
    for _ in range(80):
        env.tick()
    assert not np.asarray(env.batch.state["explosive_count"])[:, 0, LAUNCHER].any()
    rules = env.batch.hook_state[env.batch.hooks.index(env.rules)]
    # Measured: 32 of 64 rounds hit the cache itself, and most others go off near enough to take a part of its health.
    won = np.asarray(rules["outcome"]) == 1
    assert won.mean() >= 0.25
    assert (np.asarray(rules["cache_health"])[~won] < CACHE_HEALTH).mean() >= 0.5


def test_a_bot_of_the_cache_stage_throws_its_flash_with_fuse_timing_on() -> None:
    env = _env()
    without_resupply(env)
    _throw(env, FLASH, 1)
    _play(env, 6.0)
    assert np.asarray(env.batch.state["explosive_count"])[0, :PLAYERS, FLASH].tolist() == [0, 1, 1]
    assert _health(env) == CACHE_HEALTH
    assert env.explosives.fuse_timing


def test_smoke_and_a_stay_at_the_cache_do_not_destroy_it_in_a_stage_with_explosives() -> None:
    env = _env()
    _throw(env, SMOKE, 1)
    env.batch.place(np.array([[False, True, True, False]]), np.full((1, PLAYERS + 1), CACHE))
    _play(env, 1.5 * env.settings.cache_destroy_time)
    assert not env.done
    assert _health(env) == CACHE_HEALTH
    assert float(np.asarray(env.batch.state["objective_progress"])[0]) == 0.0


@pytest.mark.parametrize("used_up", [False, True])
def test_the_scripted_commander_destroys_the_cache_also_after_its_team_used_up_its_explosives(used_up: bool) -> None:
    env = _env(seconds=120.0)
    if used_up:
        # The team stands away from its spawn zone, with nothing left and as its orders used it.
        env.batch.place(np.array([[True] * PLAYERS + [False]]), np.full((1, PLAYERS + 1), 9))
        own = env.batch.hook_state[1]
        own["count"] = np.zeros_like(own["count"])
        env.batch.state["explosive_count"] = np.zeros_like(env.batch.state["explosive_count"])
        env._set_side_state("attack", "thrown", np.full((1, PLAYERS), (1 << len(REPORTED_KINDS)) - 1))
        env._snapshot()
    commander = scripted_commander(env.sim_map, tables=env.tables)
    first = commander(env.observation())
    if used_up:
        assert (np.asarray(first.area) == SPAWN).all()
    env.play(commander, seconds=100.0)
    assert _won(env)


def test_the_scripted_commander_destroys_the_cache_with_charges_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every area of the fixture is in the blast, so the bots do not wait here until they are out of it. The switch is
    # off before the environment is built: a compiled step is kept under the settings that its hooks have then.
    monkeypatch.setattr(JaxExplosives, "charge_hold", property(lambda _: False, lambda *_: None), raising=False)
    env = _env(seconds=60.0, floor=True, kit=(("c4", 1),))
    env.play(scripted_commander(env.sim_map, tables=env.tables), seconds=60.0)
    rules = env.batch.hook_state[env.batch.hooks.index(env.rules)]
    assert _won(env), (int(rules["outcome"][0]), _health(env), np.asarray(env.batch.alive)[0].tolist(), env.time)


def test_a_bot_that_laid_a_charge_goes_away_and_throws_nothing_more() -> None:
    held = np.zeros((1, 3, len(REPORTED_KINDS)), bool)
    held[0, :, [FRAG, C4]] = True
    reach = held.copy()
    reach[0, 1, FRAG] = False  # the second bot reaches the cache with its charge alone
    laid = np.asarray([[False, False, True]])
    plan = cache_plan(held, reach, np.ones((1, 3), bool), np.asarray([[False, False, True]]), laid=laid)
    assert np.asarray(plan.throws).tolist() == [[True, True, False]]
    assert np.asarray(plan.kind)[0, :2].tolist() == [FRAG, C4]
    assert np.asarray(plan.stops).tolist() == [[True, True, False]]
    assert not np.asarray(plan.goes_back).any()
    assert np.asarray(plan.leaves).tolist() == [[False, False, True]]


@pytest.mark.parametrize(("lies", "area"), [(True, 9), (False, SPAWN)])
def test_a_bot_leaves_its_shelter_for_a_new_kit_once_its_charge_went_off(lies: bool, area: int) -> None:
    env = _env()
    # The blast reaches the spawn zone of this map, so the bots shelter in another area.
    tables = env.tables._replace(shelter=jnp.full_like(env.tables.shelter, 9))
    env.batch.place(np.array([[True] * PLAYERS + [False]]), np.full((1, PLAYERS + 1), 9))
    own = env.batch.hook_state[1]
    own["count"] = np.zeros_like(own["count"])
    env.batch.state["explosive_count"] = np.zeros_like(env.batch.state["explosive_count"])
    env._set_side_state("attack", "thrown", np.full((1, PLAYERS), (1 << len(REPORTED_KINDS)) - 1))
    own["charge_state"] = np.full_like(own["charge_state"], LYING if lies else NO_CHARGE)
    env._snapshot()
    orders = scripted_commander(env.sim_map, tables=tables)(env.observation())
    assert (np.asarray(orders.area) == area).all()


def test_a_bot_goes_from_its_charge_to_the_nearest_area_that_the_blast_does_not_reach() -> None:
    sim = _sim()
    sight = np.full_like(np.asarray(sim.ray_visibility), 0xFF)
    # Every area sees the cache and is in the blast: there is only the spawn zone to go to.
    assert shelter_areas(replace(sim, ray_visibility=sight)).tolist() == [SPAWN]
    ids = [a.id for a in sim.areas]
    cache = ids.index(CACHE)
    sight[ids.index(9), cache >> 3] &= 0xFF ^ (0x80 >> (cache & 7))
    assert shelter_areas(replace(sim, ray_visibility=sight)).tolist() == [9]
    sight[ids.index(SPAWN), cache >> 3] &= 0xFF ^ (0x80 >> (cache & 7))
    assert shelter_areas(replace(sim, ray_visibility=sight)).tolist() == [SPAWN]


def test_a_charge_takes_the_cache_from_nearer_than_a_frag_and_from_its_own_area() -> None:
    ids = sorted(a.id for a in _sim().areas)
    on = [True] * len(KINDS)
    reach = dict(zip(ids, cache_reach(_sim(), _tables(), on)[0], strict=True))
    near = 5  # 262 units from the cache
    assert reach[near][C4]
    assert not reach[near][FRAG]
    assert reach[CACHE][C4]
    assert not reach[CACHE][FRAG]
    assert not cache_reach(_sim(), _tables(), [k != "c4" for k in KINDS])[..., C4].any()


def _other_map(tables: Any, more: str) -> Any:
    """`tables` as those of a map with one more route, or with one more area: the last one again."""
    if more == "routes":
        return tables._replace(
            waypoints=jnp.concatenate([tables.waypoints, tables.waypoints[:, :1]], axis=1),
            lengths=jnp.concatenate([tables.lengths, tables.lengths[:, :1]], axis=1),
        )
    return tables._replace(
        area_ids=jnp.append(tables.area_ids, tables.area_ids[-1] + 1),
        cache_reach=jnp.concatenate([tables.cache_reach, tables.cache_reach[:, -1:]], axis=1),
    )


@pytest.mark.parametrize("more", ["routes", "areas"])
def test_the_scripted_commander_orders_alike_beside_a_map_with_other_counts(more: str) -> None:
    """Environments on different maps that play in one loop read their tables joined (`jaxbatch._side_by_side`)."""
    env = _env(rounds=4)
    params = env.config.scripted
    maps = [env.tables, _other_map(env.tables, more)]
    obs = env.observation()
    joined = jax.tree.map(lambda a, b: _side_by_side([a, b]), *maps)
    axes = jax.tree.map(lambda x: _axes_of(x, True), joined, is_leaf=lambda x: isinstance(x, Joined))
    both = jax.tree.map(lambda x: jnp.stack([x, x]), obs)
    together = jax.vmap(lambda t, o: level2env._scripted_orders(t, o, params), in_axes=(axes, 0))(joined, both)
    for k, tables in enumerate(maps):
        alone = level2env._scripted_orders(tables, obs, params)
        for mine, theirs in zip(jax.tree.leaves(together), jax.tree.leaves(alone), strict=True):
            np.testing.assert_array_equal(mine[k], theirs)


def test_the_network_can_order_the_way_back_for_a_new_kit_and_a_fire_grenade() -> None:
    env = _env()
    stage, side = jnp.zeros(1, jnp.int32), jnp.zeros(1)
    orders = no_orders(PLAYERS)._replace(area=jnp.asarray([SPAWN, CACHE, -1], jnp.int32))
    batch = Orders(*(None if v is None else v[None] for v in orders))
    batch = batch._replace(utility=jnp.full((1, PLAYERS), FIRE + 1), utility_area=jnp.full((1, PLAYERS), CACHE))
    obs = env.observation()._replace(stage=stage, side=side)
    actions = encode_orders(batch, env.tables, obs)
    assert np.asarray(actions)[0, :, head_columns()["area"]].tolist() == [RESUPPLY_SLOT, 1, 0]
    back = decode_orders(actions, env.tables, obs)
    assert np.asarray(back.area)[0].tolist() == [SPAWN, CACHE, -1]
    assert bool(masks_of(env.tables, obs).area_head()[0, 0, RESUPPLY_SLOT])
    env.set_orders(back)
    assert (np.asarray(env.standing_orders().utility) == FIRE + 1).all()


def test_a_throw_table_of_some_targets_holds_the_columns_of_the_whole_table() -> None:
    centers = [a.center for a in _sim().areas]
    whole, some = grenadetable.build(centers, NO_MESH), grenadetable.build(centers, NO_MESH, targets=[4, 0])
    # A map without panes has no throws through them, so that list is empty in both.
    assert len(whole.through.here) == len(some.through.here) == 0
    for name in (n for n in whole._fields if n != "through"):
        np.testing.assert_array_equal(getattr(whole, name)[:, [4, 0]], getattr(some, name), err_msg=name)


def test_an_environment_builds_throw_tables_for_the_areas_that_an_order_can_name() -> None:
    config = Level2Config(stage=CACHE_STAGE, attackers=PLAYERS, defenders=1, rounds=1)
    env: Any = Level2Env(_sim(), config, 4)
    assert env._throw_areas.tolist() == [CACHE]
    assert np.asarray(env.batch.hooks[1]._land_valid).shape[2] == 2


@pytest.mark.parametrize("commanded", [False, True])
def test_only_the_bots_of_a_commander_resupply_and_only_when_they_miss_something(commanded: bool) -> None:
    config = Level2Config(
        stage=CACHE_STAGE, attackers=1, defenders=1, rounds=2, learner="attack", opponent_commanded=commanded
    )
    env = Level2Env(_sim(), config, 4, explosive_tables=_tables())
    # Nobody asks with an enemy in sight, so each bot is alone in one of the two rounds.
    env.batch.state["alive"] = np.eye(2, dtype=bool)
    own = env.batch.hook_state[1]
    own["count"] = np.zeros_like(own["count"])
    # The explosives hook tells the resupply of the same tick.
    env.tick()
    assert np.asarray(env.batch.state["resupplied"]).tolist() == [[True, False], [False, commanded]]
    env.tick()
    assert not np.asarray(env.batch.state["resupplied"]).any()


def test_a_bot_that_a_frag_at_the_cache_would_kill_backs_off_instead_of_throwing() -> None:
    held = np.zeros((1, 3, len(REPORTED_KINDS)), bool)
    held[0, :, FRAG] = True
    held[0, 2, LAUNCHER] = True
    off = [lethal_distance() - 1.0, lethal_distance() + 1.0, 0.0]
    near = stands_near(np.asarray([[[x, 0.0, 0.0] for x in off]]), np.zeros(3))
    plan = cache_plan(held, held.copy(), np.ones((1, 3), bool), np.zeros((1, 3), bool), near=near)
    assert np.asarray(plan.throws).tolist() == [[False, True, True]]
    assert np.asarray(plan.backs_off).tolist() == [[True, False, False]]
    assert np.asarray(plan.kind)[0, 2] == LAUNCHER  # not thrown, so its place does not matter here


def test_the_scripted_throw_goes_at_the_area_whose_middle_is_nearest_the_cache() -> None:
    sim = _sim()
    stage = sim.stages[0]
    assert stage.objective is not None
    assert cache_aim(sim, _tables())[0] == CACHE
    moved = replace(stage.objective, position=(200.0, 0.0, stage.objective.position[2]))
    assert cache_aim(replace(sim, stages=(replace(stage, objective=moved),)), _tables())[0] == 5


def test_a_lone_scripted_attacker_takes_the_cache_with_frags_and_lives() -> None:
    # Alone: with teammates, one on the line of a throw stops the grenade at its body.
    env = _env(seconds=120.0, floor=True, kit=(("frag", 4),))
    alive = np.array(env.batch.state["alive"])
    alive[:, 1:PLAYERS] = False
    env.batch.state["alive"] = alive
    env.play(scripted_commander(env.sim_map, tables=env.tables), seconds=100.0)
    assert _won(env), (_health(env), env.time)
    assert np.asarray(env.batch.alive)[0, 0]


@pytest.mark.parametrize("ordered", [True, False])
def test_a_frag_picked_up_from_the_ground_can_be_thrown_at_the_cache(ordered: bool) -> None:
    # The pickup is a caller's order (`order_pickups`): neither a commander nor the scripted skills give one.
    env = _env(floor=True, kit=(("frag", 0),))
    alive = np.array(env.batch.state["alive"])
    alive[:, 1:PLAYERS] = False
    env.batch.state["alive"] = alive
    hook = next(i for i, h in enumerate(env.batch.hooks) if isinstance(h, JaxEngagement))
    at = np.asarray(env.observation().position)[0, 0]
    items = env.batch.hook_state[hook]
    for name, value in (("kind", GRENADE), ("grenade_kind", FRAG), ("count", 1), ("pos", at)):
        leaf = np.array(items[ITEM + name])
        leaf[0, 0] = value
        items[ITEM + name] = leaf
    if ordered:
        env.order_pickups([[True, False, False]], [[at, at, at]], [[GRENADE] * PLAYERS])
    _play(env, 3.0)
    _throw(env, FRAG, 1)
    _play(env, 10.0)
    assert (_health(env) < CACHE_HEALTH) == ordered, _health(env)
