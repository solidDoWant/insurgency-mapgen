"""A commander's orders reach the learned level 1 as they did order by order on the host (`level2_orders_by_hand`)."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import networkx as nx
import numpy as np
import pytest

from mapgen.sim import level2held
from mapgen.sim.explosives import build_tables
from mapgen.sim.level1areas import NONE
from mapgen.sim.level1held import HeldRows
from mapgen.sim.level2env import Level2Env
from mapgen.sim.level2orders import Orders, no_orders
from mapgen.sim.level2pin import LowerLevels
from tests.sim.level2_orders_by_hand import start_due_orders
from tests.sim.lower_levels import level1_checkpoint
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level2_cache import CACHE_STAGE, NO_MESH
from tests.sim.test_level2_cache import _sim as cache_sim
from tests.sim.test_level2env import CONFIG, _sim


def _length(graph: Any, path: Any) -> float:
    return sum(graph[a][b]["distance"] for a, b in pairwise(path))


def test_the_paths_are_shortest_paths() -> None:
    graph = _sim().graph()
    ids = np.asarray(sorted(graph))
    following = level2held.next_on_paths(graph, ids, ids)
    longest = 0
    for g, goal in enumerate(ids):
        best = nx.single_source_dijkstra_path_length(graph.reverse(), int(goal), weight="distance")
        for a, area in enumerate(ids):
            path, at = [int(area)], a
            while following[at, g] != NONE:
                at = following[at, g]
                path.append(int(ids[at]))
            assert (path[-1] == goal) == (int(area) in best)
            if path[-1] == goal:
                assert _length(graph, path) == pytest.approx(best[int(area)], rel=1e-12)
            longest = max(longest, len(path))
    assert level2held.longest_path(following) == longest > 3


def _drawn(env: Level2Env, rng: np.random.Generator) -> Orders:
    shape = env.config.rounds, len(env._players("attack"))
    areas = np.asarray([*sorted(env._goals), -1])
    routes = np.asarray(env.tables.waypoints).shape[1]
    blank = [np.broadcast_to(leaf, (shape[0], *np.shape(leaf))) for leaf in no_orders(shape[1])]
    return Orders(*blank)._replace(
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
    has, watches, throws = rows["kind"] != NONE, rows["has_watch"], rows["utility"] != NONE
    for name in ("area", "urgency"):
        rows[name] = np.where(has, rows[name], 0)
    rows["watch"] = np.where(watches[..., None], rows["watch"], 0.0)
    rows["utility_area"] = np.where(throws, rows["utility_area"], 0)
    return rows


def _same_routes(env: Level2Env, new: dict[str, Any], old: dict[str, Any]) -> tuple[int, int]:
    """How many routes there are, and how many of them take another path of the same length."""
    assert env.level1 is not None
    assert env.level1._areas is not None
    graph, ids = env.level1._nav_graph, np.asarray(env.level1._areas.ids)
    count = other = 0
    for at in np.ndindex(new["kind"].shape):
        if new["kind"][at] == NONE:
            continue
        a, b = (ids[r["route"][at][: r["length"][at]]].tolist() for r in (new, old))
        count += 1
        if a != b:
            other += 1
            assert (a[0], a[-1]) == (b[0], b[-1])
            assert _length(graph, a) == pytest.approx(_length(graph, b), rel=1e-9)
    return count, other


def test_orders_come_into_force_as_order_by_order(tmp_path: Path) -> None:  # noqa: PLR0915 - all that a tick changes
    lower = LowerLevels(level1=level1_checkpoint(tmp_path))
    # No stage has charges on, but an order for one goes to the explosives too.
    features = CACHE_STAGE.features
    charges = replace(features, explosives=replace(features.explosives, c4=True))
    config = replace(CONFIG, stage=replace(CACHE_STAGE, features=charges), lower=lower, rounds=4)
    tables = build_tables(cache_sim(), NO_MESH)
    new, old = (
        Level2Env(cache_sim(), config, 5, hull_field=_fixture_field(), explosive_tables=tables) for _ in range(2)
    )
    team, rng = new.attack_team, np.random.default_rng(7)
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
        # The explosives keep no order for a charge by themselves yet; one that is there has to be brought up to date.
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
            env.batch.state["area_index"], env.batch.state["alive"] = area.copy(), alive.copy()
            if orders is not None:
                own = env.batch.hook_state[env._memory]
                # As a commander gives them, without what level 2 itself masks off.
                for k, name in enumerate(level2held.ORDER_FIELDS):
                    key = f"state.{team}.{k}"
                    own[key] = np.asarray(getattr(orders, name)).astype(np.asarray(own[key]).dtype)
                count = len(level2held.ORDER_FIELDS)
                own[f"state.{team}.{count}"] = (np.asarray(orders.start_delay) + np.float32(env.time)).astype(
                    np.float32
                )
        new._start_due_orders(new.level1, new._sides["attack"])
        before = start_due_orders(old, old._sides["attack"], before)

        a, b = new.batch.hook_state[new._memory], old.batch.hook_state[old._memory]
        for name in (n for n in a if n.startswith(f"state.{team}.")):
            np.testing.assert_array_equal(np.asarray(a[name]), np.asarray(b[name]), err_msg=f"{tick} {name}")
        for name in ("kind", "area", "since", "done", "failed"):
            key = f"utility.{team}.{name}"
            np.testing.assert_array_equal(new.level1.remembers[key], old.level1.remembers[key], err_msg=f"{tick} {key}")
        at = new.charge_hook
        assert at is not None
        laid = [np.asarray(env.batch.hook_state[at]["charge_order"]) for env in (new, old)]
        np.testing.assert_array_equal(laid[0], laid[1])
        x, y = _rows(new.level1._held_now(team)), _rows(old.level1._held_now(team))
        for name in set(HeldRows._fields) - {"route", "length"}:
            np.testing.assert_array_equal(x[name], y[name], err_msg=f"{tick} {name}")
        count, other = _same_routes(new, x, y)
        told, was = new.level1._told_orders(team), old.level1._told_orders(team)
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
    assert min(count for name, count in seen.items() if name != "other") > 20


def test_a_route_that_is_longer_than_the_room_is_refused_by_no_map() -> None:
    graph = _sim().graph()
    ids = np.asarray(sorted(graph))
    none = np.full((1, 1, 1), -1)
    tables = level2held.route_tables(graph, ids, ids, [int(a) for a in ids], none, np.zeros((1, 1), int), (True,))
    longest = level2held.longest_path(np.asarray(tables.next))
    assert longest <= tables.room.shape[0]
    path, length = level2held._walked(tables, jnp.int32(0), jnp.int32(len(ids) - 1), jnp.int32(len(ids) - 1))
    assert int(path[int(length) - 1]) == len(ids) - 1
