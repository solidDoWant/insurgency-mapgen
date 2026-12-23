"""What level 1's network reads with the contract switch: the goal, utility and reserved rows, and the area set."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import fingerprint, level1contract, level1order
from mapgen.sim.areafeatures import area_features
from mapgen.sim.level1areanet import WIDTH, AreaNet
from mapgen.sim.level1env import Level1Env
from mapgen.sim.level1exam import play_cell, scripted_benchmark
from mapgen.sim.level1learned import flat_input, network_input, order_input
from mapgen.sim.level1order import GoalOrder, shortest_path
from mapgen.sim.level1trainer import load_params, policy_factory, save_params, train
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.test_areafeatures import _map
from tests.sim.test_level1env import _env
from tests.sim.test_level1trainer import CONFIG, LEVEL1, _sim, _tables

ROWS = 8
ONE_HOT = {goal: [int(i == k) for i in range(len(level1order.GOALS))] for k, goal in enumerate(level1order.GOALS)}


def _width(obs: Any) -> int:
    return int(np.asarray(network_input(obs)).shape[-1])


def test_the_input_width_is_the_same_with_the_reserved_fields_at_zero_or_filled() -> None:
    env = _env(1, contract=True, area_rows=ROWS)
    empty = env.observation()
    filled = empty._replace(
        **{name: np.ones_like(np.asarray(getattr(empty, name))) for name in level1contract.FIELDS},
    )
    assert _width(filled) == _width(empty)
    # The filled values reach the input: the network reads the reserved columns.
    assert not np.array_equal(np.asarray(network_input(filled)), np.asarray(network_input(empty)))
    area = int(np.asarray(empty.area)[0, 0])
    env.set_order(GoalOrder("take", area, 1.0, watch=(1.0, 2.0, 3.0), utility_kind="frag", utility_area=area))
    ordered = env.observation()
    assert _width(ordered) == _width(empty)
    assert not np.array_equal(np.asarray(network_input(ordered)), np.asarray(network_input(empty)))


@pytest.mark.parametrize("kind", sorted(ONE_HOT))
def test_the_goal_row_follows_the_flat_input_with_its_kind_over_the_four_goals(kind: str) -> None:
    env = _env(1, contract=True, area_rows=ROWS)
    env.set_order(GoalOrder(kind, int(np.asarray(env.observation().area)[0, 0]), 0.5))
    obs = env.observation()
    flat, full = np.asarray(flat_input(obs)), np.asarray(network_input(obs))
    assert full[..., : flat.shape[-1]].tobytes() == flat.tobytes()
    assert full[0, 0, flat.shape[-1] : flat.shape[-1] + 4].tolist() == ONE_HOT[kind]
    assert full[0, 0, flat.shape[-1] + 4 + 3] == 0.5  # the urgency, after the centre of X


def test_the_order_input_holds_each_field_at_its_offset_scaled() -> None:
    obs = _env(1, contract=True, area_rows=ROWS).observation()
    shape = np.asarray(obs.alive).shape

    def filled(name: str, values: list[float]) -> Any:
        return np.broadcast_to(np.asarray(values, np.float32), (*shape, len(values))).reshape(
            np.asarray(getattr(obs, name)).shape
        )

    obs = obs._replace(
        order_kind=filled("order_kind", [0, 0, 1, 0]),
        order_center=filled("order_center", [4096, -2048, 1024]),
        order_urgency=filled("order_urgency", [0.25]),
        order_waypoints=filled("order_waypoints", [409.6 * i for i in range(1, 10)]),
        watch_point=filled("watch_point", [-4096, 8192, 2048]),
        has_watch=filled("has_watch", [1]),
        order_age=filled("order_age", [60]),
        utility_kind=filled("utility_kind", [0.1 * i for i in range(1, 9)]),
        utility_center=filled("utility_center", [1024, 0, -1024]),
        utility_age=filled("utility_age", [240]),
    )
    row = np.asarray(order_input(obs))[0, 0]
    expected = [0, 0, 1, 0, 1, -0.5, 0.25, 0.25, *(0.1 * i for i in range(1, 10)), -1, 2, 0.5, 1, 0.5]
    expected += [0.1 * i for i in range(1, 9)]  # a column for each utility kind
    expected += [0.25, 0, -0.25, 1]  # the utility centre, then its age stopped at the cap
    assert row.shape == (34,)
    np.testing.assert_allclose(row, expected, rtol=1e-6, atol=1e-6)


def test_with_the_switch_off_the_network_input_is_the_flat_input_and_the_layout_adds_nothing() -> None:
    obs = _env(1, area_rows=ROWS).observation()
    assert order_input(obs) is None
    assert np.asarray(network_input(obs)).tobytes() == np.asarray(flat_input(obs)).tobytes()
    observation = fingerprint.level1_fingerprint(LEVEL1)["layout"]["observation"]
    assert "order_input" not in observation
    assert "area_set" not in observation
    on = fingerprint.level1_fingerprint(dataclasses.replace(LEVEL1, contract=True))["layout"]["observation"]
    assert on["area_set"] == {"waypoints": level1order.WAYPOINTS, "goal": "order"}
    assert set(on["order_input"]) == {"age_cap", "parts_sha256"}


def test_the_area_set_is_the_nearest_areas_then_the_goal_and_the_waypoints() -> None:
    cache = area_features(_map())
    # The bot's area, the nearest areas in the rows the goal and the two kept waypoints leave, then the goal and
    # the waypoints in order.
    view = cache.view(bot_area=70, goal_area=91, rows=6, waypoints=(45, 8, 91))
    assert view.ids.tolist() == [70, 12, 33, 91, 45, 8]
    assert view.mask.tolist() == [True] * 6


def test_the_area_set_removes_duplicates_and_keeps_at_most_its_rows() -> None:
    cache = area_features(_map())
    view = cache.view(bot_area=70, goal_area=91, rows=6, waypoints=(12, 91, 91))
    assert view.ids.tolist() == [70, 33, 45, 8, 91, 12]
    tight = cache.view(bot_area=70, goal_area=91, rows=2, waypoints=(45, 8, 91))
    assert tight.ids.tolist() == [70, 91]
    # A waypoint on the bot's own area or off the map takes no row.
    own = cache.view(bot_area=70, goal_area=91, rows=4, waypoints=(70, 9999, 45))
    assert own.ids.tolist() == [70, 12, 91, 45]


def test_an_ordered_bot_reads_its_goal_area_and_waypoints_in_the_area_set() -> None:
    # Five rows: its own area, X, and up to three waypoints. The nearest areas take the rows that a short path leaves.
    env = _env(1, contract=True, area_rows=5)
    obs = env.observation()
    start = int(np.asarray(obs.area)[0, 0])
    graph = env.sim_map.graph()
    paths = {x: shortest_path(graph, start, x) for x in sorted(graph.nodes)}
    # Without an order the row set holds the nearest areas, so an area outside them shows that the order adds it.
    near = np.asarray(obs.area_ids)[0, 0].tolist()
    goal = max((x for x in paths if paths[x] and x not in near), key=lambda x: (len(paths[x]), x))
    env.set_order(GoalOrder("move", goal, 0.0))
    ids = [a for a in np.asarray(env.observation().area_ids)[0, 0].tolist() if a >= 0]
    # The bot's area, then the nearest areas in the rows that are left, then X and the waypoints of the path to it.
    ordered = list(dict.fromkeys([goal, *paths[goal][1 : 1 + level1order.WAYPOINTS]]))
    assert ids[0] == start
    assert ids[-len(ordered) :] == ordered
    assert len(ids) == len(set(ids)) <= 5


@pytest.mark.parametrize("contract", [False, True])
def test_a_saved_checkpoint_loads_and_plays_under_its_switch(contract: bool, tmp_path: Path) -> None:
    level1 = dataclasses.replace(LEVEL1, contract=contract)
    obs = Level1Env(_sim(), level1, 0, explosive_tables=_tables()).observation()
    params = AreaNet().init(jax.random.key(0), obs.area_features, obs.area_mask, network_input(obs))
    path = tmp_path / "level1-00001.msgpack"
    save_params(path, params)
    fingerprint.write_sidecar(path, fingerprint.level1_fingerprint(level1, params=params))
    loaded = load_params(path)
    stored = fingerprint.read_sidecar(path)
    assert stored is not None
    assert fingerprint.compare(stored, fingerprint.level1_fingerprint(level1, params=loaded)).action == "ok"
    cell = play_cell(
        [_sim()],
        level1,
        policy_factory(loaded),
        scripted_benchmark,
        skill="mid",
        settings=ROUND_SERVER,
        games=2,
        seed=1,
        tables_for=lambda _m: _tables(),
    )
    assert cell["games"] == 2.0 * level1.rounds


def test_a_short_training_run_with_the_switch_on_saves_a_network_that_reads_the_order_rows(tmp_path: Path) -> None:
    level1 = dataclasses.replace(LEVEL1, contract=True)
    config = dataclasses.replace(CONFIG, iterations=1)
    train([_sim()], level1, config, tmp_path, tables_for=lambda _m: _tables())
    checkpoint = sorted((tmp_path / "checkpoints").glob("level1-*.msgpack"))[-1]
    params = load_params(checkpoint)
    obs = Level1Env(_sim(), level1, 0, explosive_tables=_tables()).observation()
    stored = fingerprint.read_sidecar(checkpoint)
    assert stored is not None
    assert stored["layout"]["input_widths"]["pooled_and_flat"] == WIDTH + int(np.asarray(network_input(obs)).shape[-1])
    assert fingerprint.level1_input_widths(params) == stored["layout"]["input_widths"]
