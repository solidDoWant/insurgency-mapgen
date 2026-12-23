"""Level 1's ally velocity, next waypoint and goal-area columns: the called-out velocity and the order the team knows
of, each only after its share delay."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim.areafeatures import FEATURES
from mapgen.sim.constants import TICK
from mapgen.sim.level1contract import AREA_COLUMNS
from mapgen.sim.level1env import Level1Env
from mapgen.sim.level1order import GoalOrder, shortest_path
from mapgen.sim.limits import SHARE_DELAY
from mapgen.sim.policy import DECISION_STEP
from mapgen.sim.skillknobs import TeamSkills
from mapgen.sim.teamchannels import CHANNELS
from tests.sim.level1_mind import held
from tests.sim.test_level1env import _env, _goto, no_action_batch

STEPS_BEFORE_DELIVERY = 4  # 0.4 s of play, less than the share delay
STEPS_AFTER_DELIVERY = 6  # 0.6 s of play, more than the share delay
GOAL_COLUMN = len(FEATURES) + AREA_COLUMNS.index("ally_goal_here")


def _play(env: Level1Env, steps: int) -> None:
    for _ in range(steps):
        env.step(no_action_batch(env))


def _walk(env: Level1Env, seconds: float, target: int | None = None) -> None:
    if target is None:
        target = max(a.id for a in env.sim_map.areas)
    env.play(lambda obs: _goto(env, target), seconds=seconds)


def _middle_area(env: Level1Env) -> int:
    """The area at the middle of the map: the standing opponents are never on the way, so a learner is still
    walking at the called-out tick."""
    return min(env.sim_map.areas, key=lambda a: float(np.linalg.norm(np.asarray(a.center)))).id


def _ordered_env() -> tuple[Level1Env, int]:
    env = _env(1, contract=True, area_rows=6)
    goal = max(a.id for a in env.sim_map.areas)
    env.set_order(GoalOrder("take", goal, 0.5, route=(goal,)))
    return env, goal


def test_an_ally_plan_is_unknown_until_the_share_delay_has_passed() -> None:
    assert STEPS_BEFORE_DELIVERY * DECISION_STEP < SHARE_DELAY < STEPS_AFTER_DELIVERY * DECISION_STEP
    env, _ = _ordered_env()
    _play(env, STEPS_BEFORE_DELIVERY)
    obs = env.observation()
    assert not np.asarray(obs.ally_next_waypoint).any()
    assert not np.asarray(obs.area_features)[..., GOAL_COLUMN].any()


def test_an_ally_plan_shows_the_next_waypoint_and_goal_area_after_the_share_delay() -> None:
    env, goal = _ordered_env()
    _play(env, STEPS_BEFORE_DELIVERY + STEPS_AFTER_DELIVERY)
    obs = env.observation()
    position = np.asarray(obs.position)
    waypoint = np.asarray(obs.ally_next_waypoint)
    area = np.asarray(obs.area)
    graph = env.sim_map.graph()

    def centre_of(a: int) -> np.ndarray[Any, Any]:
        return np.asarray(next(x.center for x in env.sim_map.areas if x.id == a), np.float32)

    # Each learner sees the other one's next waypoint relative to itself, never its own. A bot that stands more than
    # the rejoin distance off its route is shown the next area of the shortest path back to it.
    for r, seen_by, ally in ((r, a, 1 - a) for r in range(area.shape[0]) for a in (0, 1)):
        path = shortest_path(graph, int(area[r, ally]), goal)
        ahead = goal if len(path) < 2 else path[1]
        np.testing.assert_allclose(waypoint[r, seen_by, ally], centre_of(ahead) - position[r, seen_by], atol=1e-3)
    assert not waypoint[:, 0, 0].any()
    assert waypoint[:, 0, 1].any()
    column = np.asarray(obs.area_features)[..., GOAL_COLUMN]
    ids = np.asarray(obs.area_ids)
    assert column[ids == goal].min() == 1.0
    assert column[ids != goal].max() == 0.0


def test_a_new_order_shows_after_the_delay_and_the_old_plan_stays_until_then() -> None:
    env, goal = _ordered_env()
    _play(env, STEPS_BEFORE_DELIVERY + STEPS_AFTER_DELIVERY)
    other = min(a.id for a in env.sim_map.areas)
    assert other != goal
    env.set_order(GoalOrder("take", other, 0.5, route=(other,)))
    ids = np.asarray(env.observation().area_ids)
    column = np.asarray(env.observation().area_features)[..., GOAL_COLUMN]
    assert column[ids == goal].min() == 1.0
    assert not column[ids == other].any()
    _play(env, STEPS_AFTER_DELIVERY)
    column = np.asarray(env.observation().area_features)[..., GOAL_COLUMN]
    assert column[ids == other].min() == 1.0


def _moved(env: Level1Env, tick: int) -> np.ndarray[Any, Any]:
    """The velocity of each player at `tick`, from its places at that tick and the snapshot before."""
    ticks, places = held(env, "past.tick")[0], held(env, "past.positions")
    at = int(np.flatnonzero(ticks == tick)[0])
    before = int(np.argmax(np.where(ticks < tick, ticks, -1)))
    return np.asarray((places[:, at] - places[:, before]) / ((ticks[at] - ticks[before]) * TICK))


def _by_callouts_only() -> Level1Env:
    """Learners that never see each other and never look at the map, so only a callout tells of a teammate."""
    env = _env(1, contract=True, team_skills=TeamSkills(map_period=0.0))
    take_in = env._remember
    name = "_remember"
    setattr(env, name, lambda tick, _, grenade: take_in(tick, None, grenade))
    return env


def test_an_ally_velocity_is_the_called_out_one_and_stays_until_the_next_call() -> None:
    env = _by_callouts_only()
    assert not np.asarray(env.observation().ally_velocity).any()
    _walk(env, CHANNELS.position_period + CHANNELS.position_delay + DECISION_STEP)
    first = np.asarray(env.observation().ally_velocity)
    assert np.linalg.norm(first, axis=-1).max() > 0.0
    assert not first[:, 0, 0].any()
    assert not first[:, 1, 1].any()
    # Out of sight, the row holds the last report: stopping changes nothing until the next call.
    _play(env, 5)
    np.testing.assert_array_equal(np.asarray(env.observation().ally_velocity), first)


def test_an_ally_velocity_matches_the_snapshots_of_the_called_out_tick() -> None:
    env = _by_callouts_only()
    _walk(env, CHANNELS.position_period + CHANNELS.position_delay + DECISION_STEP, _middle_area(env))
    moved = _moved(env, round(CHANNELS.position_period / TICK))
    seen = np.asarray(env.observation().ally_velocity)
    assert np.linalg.norm(moved[:, 0]) > 0.0
    np.testing.assert_allclose(seen[:, 1, 0], moved[:, 0], atol=1e-3)
    np.testing.assert_allclose(seen[:, 0, 1], moved[:, 1], atol=1e-3)


def test_the_velocity_of_an_ally_in_sight_is_the_one_it_has_now() -> None:
    env = _env(1, contract=True, team_skills=TeamSkills(map_period=0.0))
    # Past the first callout, so the row of a teammate in sight could still hold that older report.
    _walk(env, CHANNELS.position_period + CHANNELS.position_delay + DECISION_STEP, _middle_area(env))
    obs = env.observation()
    sees = np.asarray(obs.ally_in_sight)[:, 0, 1]
    now = _moved(env, int(env.batch.tick))[:, 1]
    called = _moved(env, round(CHANNELS.position_period / TICK))[:, 1]
    assert (sees & (np.linalg.norm(now - called, axis=-1) > 0.1)).any()
    np.testing.assert_allclose(np.asarray(obs.ally_velocity)[sees, 0, 1], now[sees], atol=1e-3)


def test_the_ally_plan_and_velocity_columns_give_the_same_bytes_twice() -> None:
    def run() -> bytes:
        env, _ = _ordered_env()
        _walk(env, 3.0)
        obs = env.observation()
        return b"".join(np.asarray(x).tobytes() for x in (obs.ally_velocity, obs.ally_next_waypoint, obs.area_features))

    assert run() == run()


def test_without_the_switch_the_plan_columns_do_not_exist() -> None:
    env: Any = _env(1)
    _play(env, STEPS_AFTER_DELIVERY)
    assert env.observation().ally_velocity is None
    assert env.observation().ally_next_waypoint is None
