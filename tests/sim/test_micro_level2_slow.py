"""Consolidated micro-tests: level2 slow."""

from __future__ import annotations

import functools
import json
import math
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import pytest

from mapgen.sim import level2env, level2exam, level2held
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum_run import environments
from mapgen.sim.explosives import build_tables
from mapgen.sim.jaxbatch import _axes_of, _side_by_side
from mapgen.sim.jaxscripted import AttackTables, choice_tables
from mapgen.sim.joined import Joined
from mapgen.sim.level1areas import NONE
from mapgen.sim.level1held import HeldRows
from mapgen.sim.level2env import (
    KIT_STAGE,
    KNOB_NAMES,
    KNOB_RANGES,
    LEVEL2_STAGES,
    CommanderObs,
    Level2Config,
    Level2Env,
    Side,
    _commander_tables,
    _scripted_orders,
    scripted_commander,
)
from mapgen.sim.level2env import Orders as _level2_scripted_round_trip_Orders
from mapgen.sim.level2kits import KIT_HEAD
from mapgen.sim.level2orders import Orders as _level2held_Orders
from mapgen.sim.level2orders import no_orders
from mapgen.sim.level2pin import LowerLevels
from mapgen.sim.level2policy import (
    AREA_CHOICES,
    CACHE_AIM_SLOT,
    HEADS,
    HERE_SLOT,
    SHELTER_SLOT,
    Inputs,
    Net,
    decode_orders,
    encode_orders,
    features,
    head_columns,
    masks_of,
)
from mapgen.sim.level2stage import (
    LEVEL2,
    Level2Environment,
    _defend_orders,
    _ExamCommanders,
    commander_of,
    defend_tables,
    scripted_defend_commander,
)
from mapgen.sim.map import SimMap, SimObjective
from mapgen.sim.ordercontract import GOAL_HOLD, GOAL_TAKE, UTILITY_NONE
from mapgen.sim.regions import RegionSource
from mapgen.sim.settings import GameSettings
from tests.sim import parity_world as world
from tests.sim.level2_orders_by_hand import start_due_orders
from tests.sim.lower_levels import level1_checkpoint
from tests.sim.parity_world import Point
from tests.sim.test_checkpoint import GOLDEN
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level2_cache import CACHE, CACHE_STAGE, NO_MESH, SPAWN
from tests.sim.test_level2_cache import _env as _level2_scripted_round_trip_env
from tests.sim.test_level2_cache import _env as _reference_inputs_level2_env
from tests.sim.test_level2_cache import _sim as _level2_scripted_round_trip_sim
from tests.sim.test_level2_cache import _sim as _reference_inputs_level2_sim
from tests.sim.test_level2_cache import _sim as cache_sim
from tests.sim.test_level2env import CONFIG
from tests.sim.test_level2env import _sim as _level2_round_rules_sim
from tests.sim.test_level2env import _sim as _level2_team_sizes_sim
from tests.sim.test_level2env import _sim as _level2held_sim
from tests.sim.test_level2stage import _config
from tests.sim.test_reference_inputs import _read_beyond_the_inputs

# --- test_level2_climbs ---

FLOOR: Point = (192.0, 0.0, 0.0)

PLATEAU: Point = (96.0, 0.0, world.PLATEAU)


def _yard() -> RegionSource:
    """The yard with a ladder, which its nav mesh does not have: a map file keeps it as a climb."""
    source = world.yard(ladder=True)
    ladders = tuple(e for e in source.sim.edges if e.kind == "ladder")
    edges = tuple(
        e for e in source.sim.edges if e.kind != "ladder" and (not _joins_plateau(source, e.source, e.target))
    )
    return RegionSource(replace(source.sim, edges=edges, climb_edges=ladders), source.mesh)


def _joins_plateau(source: RegionSource, first: int, second: int) -> bool:
    heights = {a.id: a.center[2] for a in source.sim.areas}
    return heights[first] != heights[second]


def test_every_stage_plays_the_ladders_and_surfaces() -> None:
    assert all(s.features.climbs.ladders and s.features.climbs.surfaces for s in LEVEL2_STAGES)


@pytest.mark.parametrize("on", [True, False])
def test_a_bot_ordered_up_to_a_place_that_only_a_ladder_reaches_climbs_it(on: bool) -> None:
    stage = LEVEL2_STAGES[1]
    if not on:
        stage = replace(stage, features=replace(stage.features, climbs=type(stage.features.climbs)()))
    env = world.level2_env(_yard(), FLOOR, PLATEAU, stage=stage)
    heights = []
    for _ in range(40):
        env.tick()
        heights.append(float(np.asarray(env.batch.positions)[0, 0, 2]))
    if on:
        assert max(heights) >= world.PLATEAU - 1.0
    else:
        assert max(heights) < 1.0


# --- test_level2_end_to_end ---


@pytest.mark.parametrize("opponent", ["scripted", "stock", "model"])
def test_a_training_step_and_an_exam_run_against_each_opponent(
    opponent: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(level2exam, "SWEEP_NUMERIC", ())
    monkeypatch.setattr(level2exam, "SETTING_SWITCHES", ())
    monkeypatch.setattr(Level2Environment, "_kind", lambda *_: opponent)
    run = tmp_path / opponent
    env = environments(_config(tmp_path), run)[LEVEL2[0].name]
    before = env.start(None)
    after = env.step(before, 0)
    old, new = (jax.tree.leaves(before.params), jax.tree.leaves(after.params))
    assert any((not np.array_equal(a, b) for a, b in zip(old, new, strict=True)))
    assert all(np.isfinite(np.asarray(x)).all() for x in new)
    row = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    assert all(math.isfinite(v) for v in row.values() if isinstance(v, float))
    if opponent != "model":
        return
    env.exam(after)
    report = json.loads((run / "exams" / "level2_exam.json").read_text())
    assert all(of_count["results"]["policy"] for of_count in report["defenders"].values())


# --- test_level2_kit_stage ---


def _parts(params: Any) -> tuple[list[Any], list[Any]]:
    """The leaves of the commander's own network and those of its kit head."""
    tree = dict(params["params"])
    head = tree.pop(KIT_HEAD)
    return (jax.tree.leaves(tree), jax.tree.leaves(head))


def _equal(one: list[Any], two: list[Any]) -> bool:
    return all(((np.asarray(a) == np.asarray(b)).all() for a, b in zip(one, two, strict=True)))


def test_the_kit_head_waits_untrained_until_its_stage_and_then_learns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("mapgen.sim.level2stage.MID_SHARE", 0.0)
    last = len(LEVEL2_STAGES) - 1
    assert LEVEL2[last].name == KIT_STAGE
    assert LEVEL2[last].starts_from == LEVEL2_STAGES[last - 1].name
    config = _config(tmp_path)
    before, kits = (Level2Environment(config, tmp_path / str(i), i) for i in (last - 1, last))
    assert (before.env.choose_kits, kits.env.choose_kits) == (False, True)
    start = before.start(None)
    trained = before.step(start, 0)
    own, head = _parts(trained.params)
    assert not _equal(own, _parts(start.params)[0])
    assert _equal(head, _parts(start.params)[1])
    carried = kits.start(before.save(trained))
    assert _equal(jax.tree.leaves(carried.params), jax.tree.leaves(trained.params))
    after = kits.step(carried, 0)
    assert not _equal(_parts(after.params)[0], own)
    assert not _equal(_parts(after.params)[1], head)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(after.params))
    row = json.loads((tmp_path / str(last) / "metrics.jsonl").read_text().splitlines()[-1])
    assert row["kit_choices"] >= config.level2_rounds * config.level2_attackers
    assert np.isfinite(row["kit_value_loss"])
    off = Level2Environment(_config(tmp_path, level2={"choose_kits": False}), tmp_path / "off", last)
    assert not off.env.choose_kits
    host = jax.device_get(after.params)
    sim = next(iter(kits.maps()[1].values()))
    name = f"{level2exam.KITS_PREFIX}{level2exam.EXAM_BUDGET}"
    commander = _ExamCommanders("learned", kits.env, kits.net, host, 4.0)(sim)
    cell = level2exam.play_cell(
        sim, level2exam.cell_config(kits.env, name), commander, level2exam.cells(kits.env)[name], 1
    )
    assert np.isfinite(cell["measure"])


# --- test_level2_round_rules ---

SIZE = 3

ALONE = np.array([[True] + [False] * (2 * SIZE - 1)])

DEFENDERS = slice(SIZE, 2 * SIZE)


def _level2_round_rules_env(stage: int, monkeypatch: pytest.MonkeyPatch, **settings: Any) -> Level2Env:
    """The stage with the server's own settings (and `settings`), and its first attacker in the first zone. Everyone
    else is dead."""

    def servers_own(seed: int, base: GameSettings) -> GameSettings:
        return replace(base, **settings)

    monkeypatch.setattr(level2env, "sample_settings", servers_own)
    env = Level2Env(
        _level2_round_rules_sim(), Level2Config(stage=LEVEL2_STAGES[stage], attackers=SIZE, defenders=SIZE, rounds=1), 1
    )
    objective = env.sim_map.stages[0].objective
    assert objective is not None
    env.batch.place(ALONE, np.full(ALONE.shape, objective.nav_areas[0]))
    env.batch.state["alive"] = ALONE.copy()
    return env


def _set_health(env: Level2Env, health: float) -> None:
    left = np.array(env.batch.state["health"])
    left[0, 0] = health
    env.batch.state["health"] = left


def _seconds_until(env: Level2Env, name: str, value: int, most: float) -> float:
    """Ticks until the state `name` of the round is `value`, in game seconds."""
    for tick in range(1, round(most / TICK) + 1):
        env.tick()
        if int(np.asarray(env.batch.state[name])[0]) == value:
            return tick * TICK
    pytest.fail(f"{name} is not {value} after {most} s")


def test_one_attacker_takes_a_point_as_in_the_game(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _level2_round_rules_env(2, monkeypatch)
    _set_health(env, 40.0)
    before = np.array(env.batch.state["respawns"])
    env.tick()
    assert int((np.asarray(env.batch.state["respawns"]) - before).sum()) == GOLDEN["respawn.spawns_before_capture"]
    assert TICK + _seconds_until(env, "stage", 1, 40.0) == pytest.approx(GOLDEN["solo.captured"], abs=0.2)
    came_back = np.asarray(env.batch.state["respawns"]) - before
    assert came_back.tolist() == [[0] + [1] * (2 * SIZE - 1)]
    assert np.asarray(env.batch.state["alive"]).all()
    assert float(np.asarray(env.batch.state["health"])[0, 0]) == GOLDEN["heal.health_after"]


def test_a_counterattack_sends_its_wave_and_ends_as_in_the_game(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _level2_round_rules_env(4, monkeypatch, counterattack_always=True)
    env.batch.hook_state[env.batch.hooks.index(env.rules)]["progress"] = np.full(1, 0.9999, np.float32)
    _seconds_until(env, "counterattack", 1, 1.0)
    assert np.asarray(env.batch.state["alive"]).tolist() == ALONE.tolist()
    waited = 0
    while not np.asarray(env.batch.state["alive"])[0, DEFENDERS].any():
        _set_health(env, 100.0)
        env.tick()
        waited += 1
        assert waited * TICK < 20.0, "no wave came"
    assert waited * TICK == pytest.approx(GOLDEN["counter_held.wave"], abs=0.2)
    assert np.asarray(env.batch.state["alive"])[0].sum() == 1 + 1
    env.batch.state["alive"] = ALONE.copy()
    ended = waited * TICK + _seconds_until(env, "counterattack", 0, 30.0)
    assert ended == pytest.approx(GOLDEN["counter_killed.ends"], abs=0.2)
    assert int(np.asarray(env.batch.state["stage"])[0]) == 1
    assert np.asarray(env.batch.state["alive"]).all()


# --- test_level2_scripted_round_trip ---

_level2_scripted_round_trip_ROUNDS = 3000

BOTS = 16


def _many(env: Level2Env, side: int, seed: int = 0) -> CommanderObs:
    """Observations of many rounds, with everything that the scripted commanders read drawn anew in each."""
    base = env.observation("attack")
    assert base.kit_report is not None
    rng = np.random.default_rng(seed)
    ids = np.asarray([-1, *(a.id for a in env.sim_map.areas)])
    shape = (_level2_scripted_round_trip_ROUNDS, BOTS)
    knobs = np.stack([rng.uniform(*KNOB_RANGES[n], _level2_scripted_round_trip_ROUNDS) for n in KNOB_NAMES], axis=-1)
    report = rng.integers(0, 2, (*shape, base.kit_report.shape[-1])) * (rng.random(shape) < 0.8)[..., None]
    stage = rng.integers(0, len(env.sim_map.stages), _level2_scripted_round_trip_ROUNDS)
    return base._replace(
        time=jnp.asarray(rng.uniform(0.0, 600.0, _level2_scripted_round_trip_ROUNDS), jnp.float32),
        stage=jnp.asarray(stage, jnp.int32),
        alive=jnp.asarray(rng.random(shape) < 0.8),
        area=jnp.asarray(rng.choice(ids, shape), jnp.int32),
        position=jnp.asarray(rng.uniform(-2000.0, 2000.0, (*shape, 3)), jnp.float32),
        counterattack=jnp.asarray(rng.random(_level2_scripted_round_trip_ROUNDS) < 0.3),
        side=jnp.full(_level2_scripted_round_trip_ROUNDS, side, jnp.float32),
        knobs=jnp.asarray(knobs, jnp.float32),
        settings=jnp.asarray(rng.random((_level2_scripted_round_trip_ROUNDS, base.settings.shape[-1])), jnp.float32),
        key=jax.random.split(jax.random.key(seed), _level2_scripted_round_trip_ROUNDS),
        round_key=jax.random.split(jax.random.key(seed), _level2_scripted_round_trip_ROUNDS),
        kit_report=jnp.asarray(report, base.kit_report.dtype),
        thrown=jnp.asarray(rng.integers(0, 64, shape) * (rng.random(shape) < 0.5), jnp.int32),
        utility_status=jnp.asarray(rng.integers(0, 4, shape) * (rng.random(shape) < 0.1), jnp.int32),
        takes_cache=jnp.asarray(env._is_cache[stage]),
    )


def _lost(
    env: Level2Env, obs: CommanderObs, orders: _level2_scripted_round_trip_Orders, tables: AttackTables
) -> dict[str, int]:
    """For each field of the orders, how many of them encode and decode changes."""
    back = decode_orders(encode_orders(orders, tables, obs), tables, obs)
    lost = {
        n: int((np.asarray(getattr(back, n)) != np.asarray(getattr(orders, n))).sum())
        for n in _level2_scripted_round_trip_Orders._fields
    }
    return {name: count for name, count in lost.items() if count}


def _away(env: Level2Env) -> AttackTables:
    """Tables in which every branch of the attackers' script names an area of its own kind: a bot reaches the cache from
    any area (so it stops where it stands, far from the objective too), the choices have no hold positions, and the
    place away from a charge is neither a place of the stage nor the one for a new kit, and neither is the area that
    a throw at the cache goes to."""
    tables = env.tables
    assert tables.choices is not None
    assert tables.shelter is not None
    assert tables.cache_reach is not None
    near = choice_tables(env.sim_map, replace(env.config.scripted, hold_radius=0.0), tables)
    named = {int(a) for t in (near.places, tables.resupply) for a in np.asarray(t).ravel()}
    far = next(a.id for a in env.sim_map.areas if a.id not in named)
    tables = tables._replace(
        shelter=jnp.full_like(tables.shelter, far),
        cache_reach=jnp.ones_like(tables.cache_reach),
        cache_aim=jnp.full_like(tables.shelter, far),
    )
    return tables._replace(choices=choice_tables(env.sim_map, replace(env.config.scripted, hold_radius=0.0), tables))


def test_every_order_of_the_scripted_attackers_can_be_said() -> None:
    env = _level2_scripted_round_trip_env()
    tables = _away(env)
    obs = _many(env, 0)
    orders = scripted_commander(env.sim_map, tables=tables)(obs)
    assert _lost(env, obs, orders, tables) == {}
    area = np.asarray(orders.area)
    assert (np.asarray(orders.goal_kind) == GOAL_TAKE).any()
    assert (np.asarray(orders.utility) != UTILITY_NONE).any()
    assert ((np.asarray(orders.goal_kind) == GOAL_HOLD) & (area == np.asarray(obs.area))).any()
    assert (area == np.asarray(tables.resupply)[np.asarray(obs.stage), 0][:, None]).any()
    classes = np.asarray(encode_orders(orders, tables, obs))[..., head_columns()["area"]]
    assert (classes == SHELTER_SLOT).any()
    assert (classes == HERE_SLOT).any()
    throws = np.asarray(encode_orders(orders, tables, obs))[..., head_columns()["utility_area"]]
    assert (throws == CACHE_AIM_SLOT).any()


def test_every_order_of_the_scripted_defenders_can_be_said() -> None:
    env = _level2_scripted_round_trip_env()
    obs = _many(env, 1, seed=1)
    orders = scripted_defend_commander(env.sim_map)(obs)
    assert _lost(env, obs, orders, env.tables) == {}
    goal = np.asarray(orders.goal_kind)
    assert (goal == GOAL_HOLD).any()
    assert (goal == GOAL_TAKE).any()
    assert env.tables.choices is not None
    zone = np.asarray(env.tables.zone)
    places = np.full(env.tables.choices.places.shape, -1)
    places[:, : zone.shape[1]] = zone
    without = env.tables._replace(choices=env.tables.choices._replace(places=jnp.asarray(places, jnp.int32)))
    assert _lost(env, obs, orders, without).get("area", 0) > 0


def _two_stages() -> SimMap:
    """The fixture's map with a second stage, whose objective has two areas."""
    sim = _level2_scripted_round_trip_sim()
    first = sim.stages[0]
    assert first.objective is not None
    second = replace(first, index=1, objective=SimObjective("cache", first.objective.position, (CACHE, SPAWN)))
    return replace(sim, stages=(first, second))


def test_joined_tables_of_maps_of_other_sizes_give_each_map_its_own_choices() -> None:
    """Environments on different maps that play in one loop read their tables joined (`jaxbatch._side_by_side`): the
    maps here differ in their stages and in the areas of an objective."""
    env = _level2_scripted_round_trip_env()
    sims = [env.sim_map, _two_stages()]
    maps = [_commander_tables(sim, env.config.scripted) for sim in sims]
    maps = [m._replace(cache_aim=jnp.full(len(sim.stages), SPAWN)) for m, sim in zip(maps, sims, strict=True)]
    assert maps[0].zone.shape != maps[1].zone.shape
    base = _many(env, 0)
    rng = np.random.default_rng(3)
    seen = [
        base._replace(
            stage=jnp.asarray(rng.integers(0, len(sim.stages), _level2_scripted_round_trip_ROUNDS), jnp.int32),
            key=None,
            round_key=None,
        )
        for sim in sims
    ]
    drawn = [
        rng.integers(0, AREA_CHOICES if name == "area" else size, (2, _level2_scripted_round_trip_ROUNDS, BOTS))
        for name, size in HEADS
    ]
    actions = jnp.asarray(np.stack(drawn, axis=-1), jnp.int32)

    def said(tables: AttackTables, obs: CommanderObs, classes: jax.Array) -> tuple[object, ...]:
        orders = decode_orders(classes, tables, obs)
        return (masks_of(tables, obs), orders, encode_orders(orders, tables, obs))

    joined = jax.tree.map(lambda a, b: _side_by_side([a, b]), *maps)
    both = jax.tree.map(lambda *x: jnp.stack(x), *seen)
    axes = jax.tree.map(lambda x: _axes_of(x, True), joined, is_leaf=lambda x: isinstance(x, Joined))
    together = jax.vmap(said, in_axes=(axes, 0, 0))(joined, both, actions)
    for k, (tables, obs) in enumerate(zip(maps, seen, strict=True)):
        alone = jax.tree.leaves(said(tables, obs, actions[k]))
        for mine, theirs in zip(jax.tree.leaves(together), alone, strict=True):
            np.testing.assert_array_equal(mine[k], theirs)


# --- test_level2_team_sizes ---

LIMIT = 60.0

NET = Net(width=16)


def _level2_team_sizes_env(attackers: int, defenders: int) -> Level2Env:
    return Level2Env(
        _level2_team_sizes_sim(), replace(CONFIG, attackers=attackers, defenders=defenders, opponent_commanded=True), 3
    )


@pytest.mark.parametrize("defenders", [5, 24])
def test_a_network_that_began_with_three_against_three_commands_both_sides(defenders: int) -> None:
    small, large = (_level2_team_sizes_env(3, 3), _level2_team_sizes_env(6, defenders))
    obs = small.observation("attack")
    params = NET.init(jax.random.key(1), features(obs, LIMIT), obs.alive, masks_of(small.tables, obs))
    sides: tuple[tuple[Side, int], ...] = (("attack", 6), ("defend", defenders))
    for side, bots in sides:
        seen = large.observation(side)
        orders = commander_of(NET, params, large.tables, LIMIT)(seen)
        assert seen.alive.shape == (CONFIG.rounds, bots)
        assert np.shape(orders.area) == (CONFIG.rounds, bots)
        inputs, masks = (features(seen, LIMIT), masks_of(large.tables, seen))
        logits, value = NET.apply(params, inputs, seen.alive, masks)
        filled = Inputs(np.pad(inputs.tokens, ((0, 0), (0, 4), (0, 0)), constant_values=7.0), *inputs[1:])
        wide = masks._replace(
            here=np.pad(masks.here, ((0, 0), (0, 4))),
            here_features=np.pad(masks.here_features, ((0, 0), (0, 4), (0, 0))),
        )
        more, more_value = NET.apply(params, filled, np.pad(seen.alive, ((0, 0), (0, 4))), wide)
        for a, b in zip((*logits, value), (*more, more_value), strict=True):
            np.testing.assert_allclose(np.asarray(b)[:, :bots], np.asarray(a), rtol=1e-05, atol=1e-05)


# --- test_level2held ---


def _length(graph: Any, path: Any) -> float:
    return sum((graph[a][b]["distance"] for a, b in pairwise(path)))


def test_the_paths_are_shortest_paths() -> None:
    graph = _level2held_sim().graph()
    ids = np.asarray(sorted(graph))
    following = level2held.next_on_paths(graph, ids, ids)
    longest = 0
    for g, goal in enumerate(ids):
        best = nx.single_source_dijkstra_path_length(graph.reverse(), int(goal), weight="distance")
        for a, area in enumerate(ids):
            path, at = ([int(area)], a)
            while following[at, g] != NONE:
                at = following[at, g]
                path.append(int(ids[at]))
            assert (path[-1] == goal) == (int(area) in best)
            if path[-1] == goal:
                assert _length(graph, path) == pytest.approx(best[int(area)], rel=1e-12)
            longest = max(longest, len(path))
    assert level2held.longest_path(following) == longest > 3


def _drawn(env: Level2Env, rng: np.random.Generator) -> _level2held_Orders:
    shape = (env.config.rounds, len(env._players("attack")))
    areas = np.asarray([*sorted(env._goals), -1])
    routes = np.asarray(env.tables.waypoints).shape[1]
    blank = [np.broadcast_to(leaf, (shape[0], *np.shape(leaf))) for leaf in no_orders(shape[1])]
    return _level2held_Orders(*blank)._replace(
        group=rng.integers(0, 2, shape),
        area=rng.choice(areas, shape),
        route=rng.integers(-1, routes, shape),
        start_delay=rng.choice([0.0, 0.0, 0.3, 1.2], shape).astype(np.float32),
        utility=rng.integers(0, len(env.explosives.kinds()) + 1, shape),
        utility_area=rng.choice(areas, shape),
        goal_kind=rng.integers(0, 5, shape),
        urgency=rng.choice(np.asarray([0.0, 0.5, 1.0], np.float32), shape),
        watch_group=rng.integers(-1, 2, shape),
        watch_area=rng.choice(areas, shape),
    )


def _rows(held: Any) -> dict[str, np.ndarray[Any, Any]]:
    """What the rows of orders say: a field that means nothing is blank."""
    rows = {name: np.asarray(getattr(held, name)) for name in HeldRows._fields}
    has, watches, throws = (rows["kind"] != NONE, rows["has_watch"], rows["utility"] != NONE)
    for name in ("area", "urgency"):
        rows[name] = np.where(has, rows[name], 0)
    rows["watch"] = np.where(watches[..., None], rows["watch"], 0.0)
    rows["utility_area"] = np.where(throws, rows["utility_area"], 0)
    return rows


def _same_routes(env: Level2Env, new: dict[str, Any], old: dict[str, Any]) -> tuple[int, int]:
    """How many routes there are, and how many of them take another path of the same length."""
    assert env.level1 is not None
    assert env.level1._areas is not None
    graph, ids = (env.level1._nav_graph, np.asarray(env.level1._areas.ids))
    count = other = 0
    for at in np.ndindex(new["kind"].shape):
        if new["kind"][at] == NONE:
            continue
        a, b = (ids[r["route"][at][: r["length"][at]]].tolist() for r in (new, old))
        count += 1
        if a != b:
            other += 1
            assert (a[0], a[-1]) == (b[0], b[-1])
            assert _length(graph, a) == pytest.approx(_length(graph, b), rel=1e-09)
    return (count, other)


def test_orders_come_into_force_as_order_by_order(tmp_path: Path) -> None:  # noqa: PLR0915
    lower = LowerLevels(level1=level1_checkpoint(tmp_path))
    features = CACHE_STAGE.features
    charges = replace(features, explosives=replace(features.explosives, c4=True))
    config = replace(CONFIG, stage=replace(CACHE_STAGE, features=charges), lower=lower, rounds=4)
    tables = build_tables(cache_sim(), NO_MESH)
    new, old = (
        Level2Env(cache_sim(), config, 5, hull_field=_fixture_field(), explosive_tables=tables) for _ in range(2)
    )
    team, rng = (new.attack_team, np.random.default_rng(7))
    assert new.level1 is not None
    assert old.level1 is not None
    old.level1.remembers = {
        name: value
        for name, value in old.level1.remembers.items()
        if name.split(".")[0] not in ("held", "told", "share", "asked")
    }
    assert f"held.{team}.kind" in new.level1.remembers
    for env in (new, old):
        assert env.level1 is not None
        env.level1._grenade_hook()[1].setdefault("charge_order", np.full((4, len(env.batch.agents)), -1, np.int32))
    before = None
    seen = {
        "routes": 0,
        "other": 0,
        "throws": 0,
        "charges": 0,
        "watches": 0,
        "waypoints": 0,
        "none": 0,
        "told": 0,
        "kept": 0,
    }
    arrived = None
    for tick in range(60):
        area = rng.integers(0, len(new.sim_map.areas), np.shape(new.batch.state["area_index"])).astype(np.int32)
        alive = rng.random(area.shape) < 0.8
        orders = _drawn(new, rng) if tick % 6 == 0 else None
        for env in (new, old):
            env.batch.tick = tick
            env.batch.state["area_index"], env.batch.state["alive"] = (area.copy(), alive.copy())
            if orders is not None:
                own = env.batch.hook_state[env._memory]
                for k, name in enumerate(level2held.ORDER_FIELDS):
                    key = f"state.{team}.{k}"
                    own[key] = np.asarray(getattr(orders, name)).astype(np.asarray(own[key]).dtype)
                count = len(level2held.ORDER_FIELDS)
                own[f"state.{team}.{count}"] = (np.asarray(orders.start_delay) + np.float32(env.time)).astype(
                    np.float32
                )
        new._start_due_orders(new.level1, new._sides["attack"])
        before = start_due_orders(old, old._sides["attack"], before)
        a, b = (new.batch.hook_state[new._memory], old.batch.hook_state[old._memory])
        for name in (n for n in a if n.startswith(f"state.{team}.")):
            np.testing.assert_array_equal(np.asarray(a[name]), np.asarray(b[name]), err_msg=f"{tick} {name}")
        for name in ("kind", "area", "since", "done", "failed"):
            key = f"utility.{team}.{name}"
            np.testing.assert_array_equal(new.level1.remembers[key], old.level1.remembers[key], err_msg=f"{tick} {key}")
        at = new.charge_hook
        assert at is not None
        laid = [np.asarray(env.batch.hook_state[at]["charge_order"]) for env in (new, old)]
        np.testing.assert_array_equal(laid[0], laid[1])
        x, y = (_rows(new.level1._held_now(team)), _rows(old.level1._held_now(team)))
        for name in set(HeldRows._fields) - {"route", "length"}:
            np.testing.assert_array_equal(x[name], y[name], err_msg=f"{tick} {name}")
        count, other = _same_routes(new, x, y)
        told, was = (new.level1._told_orders(team), old.level1._told_orders(team))
        assert told is not None
        told_rows = _rows(told)
        if was is None:
            assert (told_rows["kind"] == NONE).all()
        else:
            was_rows = _rows(was)
            for name in ("kind", "area"):
                np.testing.assert_array_equal(told_rows[name], was_rows[name], err_msg=f"{tick} told {name}")
            seen["told"] += _same_routes(new, told_rows, was_rows)[0]
        seen["routes"] += count
        seen["other"] += other
        seen["charges"] += int((laid[0] >= 0).sum())
        seen["throws"] += int((x["utility"] != NONE).sum())
        seen["watches"] += int(x["has_watch"].sum())
        seen["none"] += int((x["kind"] == NONE).sum())
        asked = np.asarray(new.level1.remembers[f"asked.{team}.route"])
        seen["waypoints"] += int((asked[..., 0] != NONE).sum())
        seen["kept"] += 0 if arrived is None else int((x["arrived"] == arrived).sum())
        arrived = x["arrived"]
    print("SEEN", seen)
    assert min((count for name, count in seen.items() if name != "other")) > 20


def test_a_route_that_is_longer_than_the_room_is_refused_by_no_map() -> None:
    graph = _level2held_sim().graph()
    ids = np.asarray(sorted(graph))
    none = np.full((1, 1, 1), -1)
    tables = level2held.route_tables(graph, ids, ids, [int(a) for a in ids], none, np.zeros((1, 1), int), (True,))
    longest = level2held.longest_path(np.asarray(tables.next))
    assert longest <= tables.room.shape[0]
    path, length = level2held._walked(tables, jnp.int32(0), jnp.int32(len(ids) - 1), jnp.int32(len(ids) - 1))
    assert int(path[int(length) - 1]) == len(ids) - 1


# --- test_reference_inputs_level2 ---

_reference_inputs_level2_ROUNDS = 64

ELSEWHERE = next(a.id for a in _reference_inputs_level2_sim().areas if a.id not in (CACHE, SPAWN))


@functools.cache
def _known() -> tuple[CommanderObs, Any]:
    """Rounds of the cache stage with bots in either place, with and without items, throws and charges, and the key."""
    env = _reference_inputs_level2_env()
    obs = env.observation()
    draw = np.random.default_rng(5)
    many = jax.tree.map(lambda x: jnp.repeat(x[:1], _reference_inputs_level2_ROUNDS, axis=0), obs._replace(key=None))
    bots = many.alive.shape

    def pick(shape: tuple[int, ...], *values: int) -> Any:
        return jnp.asarray(draw.choice(values, shape), jnp.int32)

    many = many._replace(
        alive=jnp.asarray(draw.random(bots) < 0.8),
        area=pick(bots, CACHE, SPAWN, ELSEWHERE),
        position=jnp.asarray(draw.normal(size=(*bots, 3)) * 500.0, jnp.float32),
        kit_report=jnp.asarray(draw.integers(0, 2, many.kit_report.shape), many.kit_report.dtype),
        thrown=pick(bots, 0, 0, 0, *(1 << k for k in range(8))),
        utility_status=pick(bots, 0, 1, 2),
        counterattack=jnp.asarray(draw.random(_reference_inputs_level2_ROUNDS) < 0.5),
        time=jnp.asarray(draw.random(_reference_inputs_level2_ROUNDS) * 300.0, jnp.float32),
    )
    return (many, jax.random.split(jax.random.key(2), _reference_inputs_level2_ROUNDS))


def _scripted(side: str) -> Any:
    env = _reference_inputs_level2_env()
    if side == "attack":
        return lambda obs: _scripted_orders(env.tables, obs, env.config.scripted)
    held = defend_tables(env.sim_map, env.config.scripted)
    return lambda obs: _defend_orders(held, obs, env.config.scripted.rotate_seconds)


@pytest.mark.parametrize("side", ["attack", "defend"])
def test_a_scripted_commander_reads_only_what_the_network_reads(side: str) -> None:
    obs, keys = _known()
    play = _scripted(side)
    read = _read_beyond_the_inputs(
        lambda o: play(o._replace(key=keys)), lambda o: features(o, 100.0), obs, hidden_leaves=1
    )
    assert set(read) <= {".area"}


@pytest.mark.parametrize("side", ["attack", "defend"])
def test_the_network_can_give_every_order_of_the_scripted_commander(side: str) -> None:
    env = _reference_inputs_level2_env()
    obs, keys = _known()
    orders = _scripted(side)(obs._replace(key=keys))
    said = decode_orders(encode_orders(orders, env.tables, obs), env.tables, obs)
    if side == "attack":
        stands = (orders.goal_kind == GOAL_HOLD) & (orders.area == obs.area) & (obs.area == ELSEWHERE)
        assert stands.any()
    wrong = [
        name
        for name, mine, theirs in zip(orders._fields, orders, said, strict=True)
        if not np.array_equal(mine, theirs)
    ]
    assert wrong == []
