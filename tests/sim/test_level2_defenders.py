"""The defenders level 2 trains against: scripted ones that change places, and stock ones with one set of values."""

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
from mapgen.sim import explosives, jaxbatch, level2env, level2exam, level2stage
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import FRAG, ExplosiveFeatures
from mapgen.sim.features import CurriculumStage
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, clear_loop_cache
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxscripted import defend_tables
from mapgen.sim.jaxstock import GUARD, VIEW_YAW, StockState, named_areas, stock_params, stock_tables
from mapgen.sim.level0tables import map_world
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, draw_defenders, sample_episode
from mapgen.sim.level2stage import Level2Environment, scripted_defend_commander
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.ordercontract import GOAL_HOLD, GOAL_TAKE
from mapgen.sim.routes import DEFAULT_PARAMS
from mapgen.sim.settings import OWNER_SERVER, ROUND_SERVER
from mapgen.sim.sidebyside import play_alone
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import load_world, with_rays_like_nav
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_level2_sightings import CONFIG, SEED, _sim
from tests.sim.test_level2env import BSP
from tests.sim.test_level2stage import _config


@functools.cache
def _env() -> Level2Env:
    return Level2Env(_sim(), replace(CONFIG, attackers=6, defenders=6), SEED)


def _areas(time: float, **changes: Any) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    env = _env()
    obs = env.observation()._replace(time=jnp.full(1, time), **changes)
    orders = scripted_defend_commander(env.sim_map)(obs)
    return np.asarray(orders.area)[0], np.asarray(orders.goal_kind)[0]


def test_six_scripted_defenders_hold_several_places_near_the_objective_and_change_them_within_a_minute() -> None:
    env = _env()
    first, kind = _areas(0.0)
    assert (kind == GOAL_HOLD).all()
    assert len(set(first.tolist())) > 1
    later = np.stack([_areas(float(t))[0] for t in range(61)])
    assert (later != first).any(axis=0).all()
    assert set(later.ravel().tolist()) <= set(env.policies.targets)
    objective = env.sim_map.stages[0].objective
    assert objective is not None
    centers = {a.id: np.asarray(a.center) for a in env.sim_map.areas}
    for area in set(later.ravel().tolist()):
        assert np.linalg.norm(centers[area] - np.asarray(objective.position)) <= DEFAULT_PARAMS.hold_radius


def test_a_scripted_defender_keeps_its_place_between_its_changes() -> None:
    later = np.stack([_areas(float(t))[0] for t in range(100)])
    # A change every 25 s, each bot at its own second: at most four in 100 s.
    assert ((later[1:] != later[:-1]).sum(axis=0) <= 4).all()


def test_every_scripted_defender_takes_the_objective_in_a_counterattack() -> None:
    area, kind = _areas(5.0, counterattack=jnp.ones(1, bool))
    assert (kind == GOAL_TAKE).all()
    assert len(set(area.tolist())) == 1


def test_a_learned_attacker_trains_against_the_scripted_defenders_of_the_exam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = Level2Environment(_config(tmp_path), tmp_path, 1)
    monkeypatch.setattr(Level2Environment, "_kind", lambda *_: "scripted")
    monkeypatch.setattr(level2stage, "MID_SHARE", 0.0)
    env, opponent = play_alone(stage._episode(load_world(BSP), "attack", 3, stage.start(None), 0, 0))
    assert opponent is None
    assert not env.config.opponent_commanded
    assert not env.config.stock_defenders


def test_training_draws_the_stock_bots_settings_and_an_environment_has_our_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An episode draws the settings of its server, and the stock bots play those: here it is given ours.
    config = replace(CONFIG, stock_defenders=True)
    ours = replace(sample_episode(config, SEED), settings=OWNER_SERVER)
    env = Level2Env(_sim(), config, SEED, episode=ours)
    params: Any = env.policies.teams[env.defend_team].params
    assert jax.tree.all(jax.tree.map(lambda a, b: (a == b).all(), params, stock_params("server")))
    stage = Level2Environment(_config(tmp_path), tmp_path, 1)
    monkeypatch.setattr(Level2Environment, "_kind", lambda *_: "stock")
    monkeypatch.setattr(level2stage, "MID_SHARE", 0.0)
    env, _ = play_alone(stage._episode(load_world(BSP), "attack", 3, stage.start(None), 0, 0))
    assert env.config.stock_settings == "drawn"


def test_the_attack_exam_plays_the_stock_bots_with_our_servers_and_the_games_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    played: list[Level2Config] = []

    def cell(_sim: Any, config: Level2Config, commander: Any, *_: Any, **__: Any) -> dict[str, Any]:
        played.append(config)
        # The policy beats the benchmark, but not against the stock bots of our servers.
        ours = config.stock_defenders and config.stock_settings == "server"
        value = 0.4 if commander == "policy" and ours else 0.8 if commander == "policy" else 0.5
        return {
            "objective_success": value,
            "win_rate": 0.0,
            "lives_ratio": 0.0,
            "measure": value,
            "ignored_goals": 0.0,
            "rounds": [[value, 1.0]] * config.rounds,
        }

    monkeypatch.setattr(level2exam, "play_cell", cell)
    run: Any = level2exam.run
    report = run(
        "policy", maps={"fixture": _sim()}, inference_p99_ms=0.5, config=CONFIG, benchmark=lambda _: "benchmark"
    )
    assert {c.stock_settings for c in played if c.stock_defenders} == {"server", "default"}
    assert not all(c.stock_defenders for c in played)
    assert report["rules"]["beats_benchmark"]
    assert not report["rules"]["beats_benchmark_against_stock_bots"]
    assert sum("stock" in line for line in level2exam.card_lines(report)) == 2


def test_stock_defenders_turn_to_an_enemy_that_is_suddenly_behind_them() -> None:
    config = replace(CONFIG, attackers=4, defenders=4, rounds=8, stock_defenders=True)
    env = Level2Env(_sim(), config, SEED)
    attacks = np.arange(8) < 4
    env.batch.state["health"] = np.full((8, 8), 1e6, np.float32)
    off: list[float] = []
    for tick in range(20):
        if tick == 10:
            env.batch.place(np.tile(attacks, (8, 1)), np.full((8, 8), 3))
        env.tick()
        yaw = np.asarray(env.batch.state["view"])[:, ~attacks, 0]
        places = np.asarray(env.batch.state["positions"])
        to = places[:, None, attacks, :2] - places[:, ~attacks, None, :2]
        angle = np.degrees(np.arctan2(to[..., 1], to[..., 0])) - yaw[..., None]
        off.append(float(np.median(np.abs((angle + 180.0) % 360.0 - 180.0).min(axis=-1))))
    assert off[9] < 20.0, off
    assert off[10] > 60.0, off
    assert off[-1] < 20.0, off


def _far_spawns() -> SimMap:
    """A row of areas, 200 units each, with the objective in area 2 at one end. The defenders' spawn points are in the
    areas 7 and 10, beyond the places that the scripted defenders hold, and the attackers are far away in area 1. No
    area sees another."""
    at = {1: -3000.0} | {i: (i - 2) * 200.0 for i in range(2, 11)}
    areas = tuple(
        SimArea(
            i, (x, 0.0, 0.0), 0, ((x - 100, -100, 0), (x + 100, -100, 0), (x + 100, 100, 0), (x - 100, 100, 0)), None
        )
        for i, x in at.items()
    )
    ways = [(i, i + 1, at[i + 1] - at[i]) for i in range(1, 10)]
    edges = tuple(SimEdge(a, b, d, d / 220.0, "walk") for s, t, d in ways for a, b in ((s, t), (t, s)))
    stage = SimStage(
        0,
        SimObjective("capture_zone", (0.0, 0.0, 0.0), (2,)),
        SimZone("a", ATTACK, ((at[1], 0.0, 0.0),), (1,)),
        SimZone("d", DEFEND, ((at[7], 0.0, 0.0), (at[10], 0.0, 0.0)), (7, 10)),
    )
    sees = visibility_matrix(list(at), {i: [] for i in at})
    return with_rays_like_nav(SimMap("far_spawns", ATTACK, areas, edges, sees, (stage,)))


def test_a_stock_defender_of_level_2_walks_to_the_place_it_chose() -> None:
    config = replace(CONFIG, attackers=1, defenders=6, rounds=4, stock_defenders=True)
    env = Level2Env(_far_spawns(), config, SEED)
    own = next(i for i, state in enumerate(env.batch.hook_state) if f"state.{env.defend_team}.0" in state)

    def kept(name: str) -> np.ndarray[Any, Any]:
        field = f"state.{env.defend_team}.{StockState._fields.index(name)}"
        return np.asarray(env.batch.hook_state[own][field]).reshape(4, 6)

    ids = np.array([area.id for area in env.sim_map.areas])
    away = np.zeros((4, 6), bool)
    arrived = np.zeros((4, 6), bool)
    # The attacker has no orders and stays in its spawn.
    for _ in range(400):
        env.tick()
        guards = kept("mode") == GUARD
        there = ids[np.asarray(env.batch.state["area_index"])[:, 1:]] == kept("area")
        arrived |= away & guards & there
        away |= guards & ~there
    assert away.sum() >= 6
    assert arrived[away].mean() > 0.8
    assert env.ignored_goals == {"attack": 0, "defend": 0}


def _square() -> SimMap:
    """Nine times nine areas of 150 units. The defenders spawn in the middle and in a corner, the attacker far away."""
    side, at = 9, {}
    for i in range(side * side):
        at[i + 1] = ((i % side) * 150.0, (i // side) * 150.0)
    at[100] = (-4000.0, 0.0)
    areas = tuple(
        SimArea(
            i,
            (x, y, 0.0),
            0,
            ((x - 75, y - 75, 0), (x + 75, y - 75, 0), (x + 75, y + 75, 0), (x - 75, y + 75, 0)),
            None,
        )
        for i, (x, y) in at.items()
    )
    ways = [(a, b) for a in at for b in at if a < b < 100 and np.hypot(*np.subtract(at[a], at[b])) < 151.0]
    edges = tuple(SimEdge(a, b, 150.0, 150.0 / 220.0, "walk") for s, t in ways for a, b in ((s, t), (t, s)))
    stage = SimStage(
        0,
        SimObjective("capture_zone", (0.0, 0.0, 0.0), (1,)),
        SimZone("a", ATTACK, ((*at[100], 0.0),), (100,)),
        SimZone("d", DEFEND, ((*at[41], 0.0), (*at[81], 0.0)), (41, 81)),
    )
    sees = visibility_matrix(list(at), {i: [] for i in at})
    return with_rays_like_nav(SimMap("square", ATTACK, areas, edges, sees, (stage,)))


def test_a_stock_defender_of_level_2_that_stands_before_a_wall_turns_away_from_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A floor, so that the world has a sight grid, and a wall that hides the attacker. Every ray from an eye along a
    # view is made to meet a wall.
    floor = (-4300.0, -200.0, -40.0, 1400.0, 1400.0, -20.0)
    ground = _box_mesh([floor, (-2100.0, -1000.0, -20.0, -1900.0, 1000.0, 600.0)])
    monkeypatch.setattr(jaxbatch, "walled_ahead", lambda grid, eyes, views, reach: jnp.ones(eyes.shape[0], bool))
    clear_loop_cache()
    config = replace(CONFIG, attackers=1, defenders=6, rounds=2, stock_defenders=True)
    env = Level2Env(map_world(_square(), ground), config, SEED)
    turned = np.zeros((2, 6), bool)
    for _ in range(400):
        env.tick()
        off = (np.asarray(env.batch.state["view"])[:, 1:, 0] - VIEW_YAW + 180.0) % 360.0 - 180.0
        turned |= np.abs(off) < 0.5
    # A step compiled with the patch would play on in later tests.
    clear_loop_cache()
    assert turned.sum() >= 6


def test_each_guard_of_level_2_goes_its_own_way_to_the_same_place() -> None:
    config = replace(CONFIG, attackers=1, defenders=6, rounds=4, stock_defenders=True)
    env = Level2Env(_square(), config, SEED)
    own = next(i for i, state in enumerate(env.batch.hook_state) if f"state.{env.defend_team}.0" in state)

    def kept(name: str) -> np.ndarray[Any, Any]:
        field = f"state.{env.defend_team}.{StockState._fields.index(name)}"
        return np.asarray(env.batch.hook_state[own][field]).reshape(4, 6)

    ids = np.array([area.id for area in env.sim_map.areas])
    source, target = (np.asarray(getattr(env.batch, name)) for name in ("_source", "_target"))
    ways, before, follows = [set() for _ in range(6)], None, []
    arrived = 0
    for _ in range(600):
        env.tick()
        guards = kept("mode") == GUARD
        here = np.asarray(env.batch.state["area_index"])[:, 1:]
        arrived += int((guards & (ids[here] == kept("area"))).sum())
        paths = np.asarray(env.batch.state["path_edges"])[:, 1:]
        for r, p in zip(*np.nonzero(guards), strict=True):
            chosen = {int(source[e]): int(target[e]) for e in paths[r, p] if e >= 0}
            if before is not None and before[0][r, p] and here[r, p] != before[1][r, p]:
                planned = before[2].get((r, p), {}).get(int(before[1][r, p]))
                if planned is not None:
                    follows.append(planned == here[r, p])
            if ids[here[r, p]] == 41 and kept("area")[r, p] == 81 and int(here[r, p]) in chosen:
                ways[p].add(chosen[int(here[r, p])])
        plans = {
            (r, p): {int(source[e]): int(target[e]) for e in paths[r, p] if e >= 0}
            for r, p in zip(*np.nonzero(guards), strict=True)
        }
        before = guards, here, plans
    assert arrived > 0
    # The walk tables know one way out of the middle, the guards take several, and they go the way they chose.
    assert len(set().union(*ways)) >= 3
    assert len(follows) > 20
    assert np.mean(follows) > 0.9


def test_every_place_a_bot_of_an_exam_cell_or_a_training_round_can_choose_has_a_walk(tmp_path: Path) -> None:
    # The map has no cache, and one level-2 stage plays caches only.
    sim = _sim()
    first = sim.stages[0]
    assert first.objective is not None
    cached = replace(sim, stages=(replace(first, objective=replace(first.objective, kind="cache")), *sim.stages[1:]))
    sides: list[dict[str, Any]] = [{}, {"learner": "defend"}, {"opponent_commanded": True}]
    for index in range(len(LEVEL2_STAGES)):
        config = replace(Level2Environment(_config(tmp_path), tmp_path, index)._exam_config(3), rounds=1)
        cells = [level2exam.cell_config(config, name) for name in level2exam.cells(config)]
        assert any(cell.stock_defenders for cell in cells)
        # The supply points of a cell change no place.
        played: list[Level2Config] = []
        for cell in [replace(c, kit_budget=config.kit_budget) for c in cells] + [replace(config, **s) for s in sides]:
            if cell not in played:
                played.append(cell)
        for cell in played:
            env = Level2Env(cached if cell.stage.features.objectives == "cache" else sim, cell, SEED)
            goals = set(env.policies.targets)
            routes, holds = env.tables, defend_tables(env.sim_map, cell.scripted)
            named = [routes.waypoints, routes.zone, holds.holds, holds.objective]
            named += [] if routes.resupply is None else [routes.resupply]
            assert {int(a) for t in named for a in np.asarray(t).ravel() if a >= 0} <= goals
            if cell.stock_defenders:
                assert set(named_areas(stock_tables(env.sim_map))) <= goals


def _playing(counts: tuple[int, ...], first_round: int = 0) -> np.ndarray[Any, Any]:
    """Who plays each round (R x A), of 2 attackers and 8 defenders of whom `counts` play."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),))] * 2 + [AgentSpec(DEFEND, ((3,),))] * 8
    rules = JaxCheckpointRules(sim, ROUND_SERVER, defender_counts=counts)
    batch = JaxBatch(
        sim,
        agents,
        seed=5,
        rounds=len(counts),
        first_round=first_round,
        time_limit=30.0,
        hooks=(rules,),
        ends_on_arrival=False,
    )
    return np.asarray(batch.state["alive"])


def test_which_defenders_a_round_plays_without_does_not_depend_on_the_rounds_beside_it() -> None:
    counts = (3, 5, 4, 2)
    whole = _playing(counts)
    assert whole[:, :2].all()
    assert tuple(whole[:, 2:].sum(axis=1)) == counts
    for r in range(4):
        assert (_playing(counts[r : r + 1], r)[0] == whole[r]).all()
        assert (_playing(counts[r:], r) == whole[r:]).all()
    # Rounds with as many defenders play different ones.
    assert len(set(map(bytes, _playing((4,) * 6)))) > 1


def test_how_many_defenders_a_round_plays_does_not_depend_on_the_rounds_beside_it() -> None:
    config = replace(CONFIG, defenders=25, defender_range=(5, 25), rounds=8)
    many = draw_defenders(config, 1)
    assert many is not None
    assert draw_defenders(replace(config, rounds=2), 1) == many[:2]


def test_a_stock_defender_throws_at_the_place_where_it_lost_an_enemy(monkeypatch: pytest.MonkeyPatch) -> None:
    features = replace(LEVEL2_STAGES[1].features, explosives=ExplosiveFeatures(frag=True, smoke=True))
    config = Level2Config(
        stage=CurriculumStage("test", features),
        attackers=4,
        defenders=4,
        rounds=8,
        kit=(("frag", 1),),
        stock_defenders=True,
    )
    tables = explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    given: list[Any] = []
    build = level2env.stock_tables
    monkeypatch.setattr(level2env, "stock_tables", lambda sim, throw=None: given.append(throw) or build(sim, throw))
    env = Level2Env(_sim(), config, SEED, explosive_tables=tables)
    assert given[0] is tables.throw  # a bot throws only where its throw lands
    hook = next(i for i, h in enumerate(env.batch.hooks) if isinstance(h, JaxExplosives))
    attacks = np.arange(8) < 4
    thrown = np.zeros(8, np.int64)
    held = np.asarray(env.batch.hook_state[hook]["count"])[..., FRAG]
    for tick in range(100):
        if tick == 10:
            # From now on the attackers stand in a cloud of smoke, which no stock bot sees into.
            state = env.batch.state
            centre = next(a.center for a in env.sim_map.areas if a.id == 5)
            clouds, until = np.array(state["smoke_center"]), np.array(state["smoke_until"])
            clouds[:, 0], until[:, 0] = centre, tick + 150
            state["smoke_center"], state["smoke_until"] = jnp.asarray(clouds), jnp.asarray(until)
        if tick >= 10:
            env.batch.place(np.tile(attacks, (8, 1)), np.full((8, 8), 5))
        # Nobody dies: the attackers would kill the defenders before anyone is out of sight for long enough.
        env.batch.state["health"] = jnp.full((8, 8), 1e6, jnp.float32)
        env.tick()
        left = np.asarray(env.batch.hook_state[hook]["count"])[..., FRAG]
        thrown += (left < held).sum(axis=0)
        assert tick > 10 or thrown.sum() == 0
        held = left
    # The attackers have no order to throw, so only the stock bots' own rule throws.
    assert thrown[attacks].sum() == 0
    assert thrown[~attacks].sum() > 0
