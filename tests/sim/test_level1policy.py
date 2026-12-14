"""The scripted level-1 policy: a short run of each stage, and the swap with another policy."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import networkx as nx
import numpy as np
import pytest

from mapgen.sim import level1order
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.jaxskills import CLEAR_ROOM, FALL_BACK, FOLLOW_ROUTE, HOLD_ANGLE, MOVE_TO
from mapgen.sim.level1env import Action, Level1Env, Level1EnvError, Observation, no_action
from mapgen.sim.level1order import GoalOrder
from mapgen.sim.level1policy import Level1Policy, ScriptedLevel1Policy
from tests.sim.test_level1env import _config, _env, _region_map, _tables


def _run(index: int, policy: Level1Policy | None = None, seed: int = 3) -> tuple[bytes, Level1Env]:
    env = _env(index, seed)
    env.play(policy or ScriptedLevel1Policy(env), seconds=1.0)
    obs = env.observation()
    return b"".join(np.asarray(leaf).tobytes() for leaf in (*obs, env.batch.positions)), env


@pytest.mark.parametrize("index", range(len(LEVEL1)))
def test_scripted_policy_plays_each_stage_with_the_same_bytes_twice(index: int) -> None:
    first, env = _run(index)
    assert first == _run(index)[0]
    assert env.time == pytest.approx(1.0, abs=0.11)
    assert (np.asarray(env.observation().goal_kind) == MOVE_TO).all()


def test_scripted_policy_moves_the_learners() -> None:
    env = _env(1)
    start = np.asarray(env.batch.positions)[:, :2].copy()
    env.play(ScriptedLevel1Policy(env), seconds=2.0)
    assert (np.linalg.norm(np.asarray(env.batch.positions)[:, :2] - start, axis=-1) > 1.0).any()


def test_a_learned_policy_replaces_the_scripted_one_without_other_changes() -> None:
    def learned(obs: Observation) -> Action:
        rounds, learners = np.asarray(obs.alive).shape
        base = no_action(learners)
        kind = jnp.full((rounds, learners), HOLD_ANGLE, jnp.int32)
        return Action(kind, *(jnp.broadcast_to(x, (rounds, *x.shape)) for x in base[1:] if x is not None))

    for index in range(len(LEVEL1)):
        scripted_env, learned_env = _env(index), _env(index)
        scripted_env.play(ScriptedLevel1Policy(scripted_env), seconds=0.5)
        learned_env.play(learned, seconds=0.5)
        assert (np.asarray(scripted_env.observation().goal_kind) == MOVE_TO).all()
        assert (np.asarray(learned_env.observation().goal_kind) == HOLD_ANGLE).all()
        assert scripted_env.time == pytest.approx(learned_env.time)


def test_a_target_outside_the_region_is_refused() -> None:
    env = _env(0)
    with pytest.raises(Level1EnvError, match="not in the region"):
        ScriptedLevel1Policy(env, max(a.id for a in env.sim_map.areas) + 1)


def _ordered(order: GoalOrder) -> tuple[Action, Level1Env, int]:
    env = Level1Env(_region_map(), _config(0, contract=True), 3, explosive_tables=_tables())
    env.set_order(order)
    return ScriptedLevel1Policy(env)(env.observation()), env, int(np.asarray(env.observation().area)[0, 0])


def _two_away(env: Level1Env, start: int) -> int:
    graph = env.sim_map.graph()
    return next(n for n in sorted(graph.nodes) if nx.shortest_path_length(graph, start, n) == 2)


def _any_area(order_kind: str, **kw: Any) -> tuple[Action, Level1Env, int, int]:
    probe = Level1Env(_region_map(), _config(0, contract=True), 3, explosive_tables=_tables())
    start = int(np.asarray(probe.observation().area)[0, 0])
    goal = _two_away(probe, start)
    action, env, _ = _ordered(GoalOrder(order_kind, goal, **kw))
    return action, env, start, goal


def test_a_move_order_plays_move_to_on_its_area() -> None:
    action, _, _, goal = _any_area("move")
    assert (np.asarray(action.kind) == MOVE_TO).all()
    assert (np.asarray(action.area) == goal).all()


def test_a_take_order_plays_follow_route_on_the_order_route() -> None:
    action, env, start, goal = _any_area("take")
    middle = nx.shortest_path(env.sim_map.graph(), start, goal, weight="distance")[1]
    assert (np.asarray(action.kind) == FOLLOW_ROUTE).all()
    assert np.asarray(action.waypoints)[0, 0].tolist() == [middle, goal, -1, -1]


def test_a_hold_order_plays_hold_angle_looking_at_the_watch_point() -> None:
    watch = (111.0, -222.0, 33.0)
    action, _, _, goal = _any_area("hold", watch=watch)
    assert (np.asarray(action.kind) == HOLD_ANGLE).all()
    assert (np.asarray(action.area) == goal).all()
    np.testing.assert_allclose(np.asarray(action.point)[0, 0], watch, atol=1e-2)


def test_a_hold_order_without_a_watch_looks_the_default_way() -> None:
    action, _, _, _ = _any_area("hold")
    assert (np.asarray(action.kind) == HOLD_ANGLE).all()
    assert (np.asarray(action.point) == 0).all()


def test_a_leave_order_plays_fall_back() -> None:
    action, _, _, goal = _any_area("leave")
    assert (np.asarray(action.kind) == FALL_BACK).all()
    assert (np.asarray(action.area) == goal).all()


@pytest.mark.parametrize("kind", level1order.GOALS)
@pytest.mark.parametrize("urgency", [0.0, 0.5, 1.0])
def test_no_order_plays_clear_room_and_urgency_changes_nothing(kind: str, urgency: float) -> None:
    action, _, _, _ = _any_area(kind, urgency=urgency, watch=(1.0, 2.0, 3.0))
    assert (np.asarray(action.kind) != CLEAR_ROOM).all()
    same, _, _, _ = _any_area(kind, urgency=0.0, watch=(1.0, 2.0, 3.0))
    assert [np.asarray(x).tolist() for x in action[:4]] == [np.asarray(x).tolist() for x in same[:4]]


def test_a_utility_order_leaves_the_throw_to_the_skills() -> None:
    plain, _, _, _ = _any_area("move")
    with_utility, env, start, goal = _any_area("move")
    env.set_order(GoalOrder("move", goal, utility_kind="smoke", utility_area=start))
    with_utility = ScriptedLevel1Policy(env)(env.observation())
    assert [np.asarray(x).tolist() for x in plain[:4]] == [np.asarray(x).tolist() for x in with_utility[:4]]
