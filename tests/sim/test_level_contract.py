"""The level contract end to end, with both switches on: the order that level 2 gives reaches level 1's observation,
the status that level 1's bots report reaches level 2 after the report delay, and a report outlives its sender."""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import KINDS
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level1env import Level1Env, scripted_commands
from mapgen.sim.level1order import GoalOrder
from mapgen.sim.level2env import Level2Env
from mapgen.sim.ordercontract import (
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_STATUS_BLOCKED,
    GOAL_STATUS_DONE,
    GOAL_STATUS_IN_PROGRESS,
    GOAL_STATUS_NONE,
    GOAL_TAKE,
    UTILITY_DEADLINE,
    UTILITY_STATUS_DONE,
    UTILITY_STATUS_FAILED,
    UTILITY_STATUS_NONE,
    UTILITY_STATUS_PENDING,
)
from tests.sim.test_level1env import _config as _level1_config
from tests.sim.test_level1env import _goto, _region_map
from tests.sim.test_level1env import _tables as _level1_tables
from tests.sim.test_level1order import ONE_HOT, _bot, _center, _goal_two_links_away
from tests.sim.test_level2_contract_orders import CONFIG as SWITCHES_OFF
from tests.sim.test_level2_contract_orders import SWITCH_OFF_DIGEST, _digest
from tests.sim.test_level2_sightings import _env as _sighting_env
from tests.sim.test_level2_sightings import _first_sighting, _play_until, _tokens
from tests.sim.test_level2_status import (
    NOWHERE,
    SMOKE_ORDER,
    _env,
    _explosive_config,
    _goal_status,
    _hold_with_utility,
    _neighbour,
    _orders,
    _throwable,
    _utility_status,
)


def _level1_env(**kw: Any) -> Level1Env:
    return Level1Env(_region_map(), _level1_config(0, contract=True, **kw), 3, explosive_tables=_level1_tables())


# 1. The order reaches level 1 exactly, and level 0 gets no urgency.


@pytest.mark.parametrize(
    ("kind", "urgency", "with_route", "with_watch"),
    list(itertools.product(("move", "take", "hold", "leave"), (0.0, 1.0), (False, True), (False, True))),
)
def test_level_one_observes_exactly_the_order_it_was_given(
    kind: str, urgency: float, with_route: bool, with_watch: bool
) -> None:
    env = _level1_env()
    area, here = _bot(env)
    goal, middle = _goal_two_links_away(env, area)
    watch = (here[0] + 100.0, here[1] - 50.0, here[2] + 10.0) if with_watch else None
    route = (middle, goal) if with_route else ()
    env.set_order(GoalOrder(kind, goal, urgency, route=route, watch=watch))
    obs = env.observation()
    expected = (goal, goal, goal) if with_route else (middle, goal, goal)
    assert np.asarray(obs.order_kind)[0, 0].tolist() == ONE_HOT[kind]
    np.testing.assert_allclose(np.asarray(obs.order_center)[0, 0], _center(env, goal) - here, atol=1e-3)
    assert float(np.asarray(obs.order_urgency)[0, 0]) == urgency
    want = np.stack([_center(env, a) - here for a in expected])
    np.testing.assert_allclose(np.asarray(obs.order_waypoints)[0, 0], want, atol=1e-3)
    assert float(np.asarray(obs.has_watch)[0, 0]) == float(with_watch)
    if with_watch:
        np.testing.assert_allclose(np.asarray(obs.watch_point)[0, 0], [100.0, -50.0, 10.0], atol=1e-3)
    else:
        assert not np.asarray(obs.watch_point)[0, 0].any()


def test_level_zero_gets_no_urgency_from_a_full_urgency_order() -> None:
    seen: list[Any] = []

    def level0(intents: IntentArrays) -> Any:
        jax.debug.callback(lambda u: seen.append(None if u is None else np.asarray(u).copy()), intents.urgency)
        return scripted_commands(intents)

    env = Level1Env(
        _region_map(), _level1_config(0, contract=True), 3, explosive_tables=_level1_tables(), commands=level0
    )
    area, _ = _bot(env)
    env.set_order(GoalOrder("take", area, 1.0))
    env.step(_goto(env, area))
    assert seen
    assert all(u is None for u in seen)


# 2. The goal status comes back after exactly the report delay.


def _status_series(delay: float, ticks: int) -> np.ndarray[Any, Any]:
    env = _env(delay=delay)
    here = int(env.batch.area_ids[0, 0])
    other = _neighbour(env, here)
    env.set_orders(
        _orders(
            [[GOAL_MOVE, GOAL_TAKE, GOAL_LEAVE], [GOAL_HOLD, GOAL_MOVE, GOAL_TAKE]],
            [[other, other, here], [here, NOWHERE, here]],
        )
    )
    rows = []
    for _ in range(ticks):
        env.tick()
        rows.append(_goal_status(env).copy())
    return np.stack(rows)


def test_the_goal_status_arrives_after_exactly_the_report_delay_and_a_hold_stays_in_progress() -> None:
    delay = 1.0
    lag = round(delay / TICK)
    now, late = _status_series(0.0, 160), _status_series(delay, 160 + lag)
    # Every status the bots hold at tick k is the commander's at tick k + lag, and nothing arrives before.
    assert (late[lag:] == now).all()
    assert (late[:lag] == GOAL_STATUS_NONE).all()
    # Move, take and leave go from in progress to done; the hold never does; the unreachable order is blocked.
    # The status says where the bot is now and combat moves and respawns bots, so only the first arrival is fixed.
    for bot in (0, 1, 2):
        column = now[:, 0, bot]
        arrived = int(np.argmax(column == GOAL_STATUS_DONE))
        assert column[arrived] == GOAL_STATUS_DONE
        assert arrived > 0
        assert (column[:arrived] == GOAL_STATUS_IN_PROGRESS).all()
    assert (now[:, 1, 0] == GOAL_STATUS_IN_PROGRESS).all()
    assert (now[:, 1, 1] == GOAL_STATUS_BLOCKED).all()


# 3. A utility order is thrown and reported.


def test_a_utility_order_reaches_level_one_and_is_thrown_and_reported_done() -> None:
    row = _level1_env()
    area, _ = _bot(row)
    row.set_order(GoalOrder("hold", area, 0.5, utility_kind="smoke", utility_area=area))
    assert np.asarray(row.observation().utility_kind)[0, 0].tolist() == [0, 1, 0, 0]

    env = _env(_explosive_config((("frag", 1), ("smoke", 1))))
    smokes = KINDS.index("smoke")
    before = np.asarray(env.batch.hook_state[1]["count"])[:, :3, smokes].copy()
    env.set_orders(_hold_with_utility(env, _throwable(env, reach=True)))
    env.tick()
    assert (_utility_status(env) == UTILITY_STATUS_PENDING).all()
    for _ in range(round(UTILITY_DEADLINE / TICK)):
        env.tick()
    assert (_utility_status(env) == UTILITY_STATUS_DONE).all()
    assert (np.asarray(env.batch.hook_state[1]["count"])[:, :3, smokes] == before - 1).all()


def test_a_utility_order_with_no_item_held_fails() -> None:
    env = _env(_explosive_config((("frag", 1),)))
    assert (_utility_status(env) == UTILITY_STATUS_NONE).all()
    env.set_orders(_hold_with_utility(env, _throwable(env, reach=True)))
    env.tick()
    assert (_utility_status(env) == UTILITY_STATUS_FAILED).all()


# 4. The utility mask reads the reported kit, not the true one.


def _smoke_allowed(env: Level2Env) -> np.ndarray[Any, Any]:
    env.set_orders(_hold_with_utility(env, _throwable(env, reach=True)))
    allowed: np.ndarray[Any, Any] = np.asarray(env.standing_orders().utility) == SMOKE_ORDER
    return allowed


def test_a_smoke_the_report_never_delivered_gets_no_smoke_order() -> None:
    env = _env(_explosive_config((("smoke", 1),)), drop=1.0)
    env.tick()
    assert (np.asarray(env.batch.hook_state[1]["count"])[:, :3, KINDS.index("smoke")] == 1).all()
    assert not _smoke_allowed(env).any()


def test_a_reported_smoke_the_bot_no_longer_holds_still_gets_a_smoke_order() -> None:
    env = _env(_explosive_config((("smoke", 1),)))
    env.tick()
    count = np.array(env.batch.hook_state[1]["count"])
    count[:, :, KINDS.index("smoke")] = 0
    env.batch.hook_state[1]["count"] = count
    assert _smoke_allowed(env).all()


# 5. A report survives the death of its sender.


def test_a_sighting_outlives_its_reporter_and_a_lost_report_never_arrives() -> None:
    env = _sighting_env(report_delay=2.0, report_drop=0.0)
    seen: list[Any] = []
    t0, a, e = _first_sighting(env, seen)
    defender = int(np.flatnonzero(env.batch.team != env.attack_team)[e])
    where = tuple(np.asarray(env.batch.state["positions"])[0, defender].tolist())
    attacker = int(np.flatnonzero(env.batch.team == env.attack_team)[a])
    seen.clear()
    _play_until(env, t0 + 2.0, seen, dead=(t0 + 0.5, attacker))
    hits = [t for t in _tokens(seen[-1]) if t[0] == a and t[1] == pytest.approx(where)]
    assert hits
    assert max(h[2] for h in hits) == pytest.approx(float(seen[-1].time[0]) - t0, abs=1e-4)
    assert max(h[2] for h in hits) == pytest.approx(2.0, abs=1.0)

    lost = _sighting_env(report_delay=2.0, report_drop=1.0)
    seen = []
    _play_until(lost, 6.0, seen)
    assert not any(_tokens(obs) for obs in seen)


# 6. With both switches off, the run is the one from before the contract.


def test_with_both_switches_off_orders_goals_and_rewards_are_those_from_before_the_contract() -> None:
    assert not SWITCHES_OFF.contract
    assert _digest(SWITCHES_OFF) == SWITCH_OFF_DIGEST
    assert _digest(replace(SWITCHES_OFF, contract=False)) == SWITCH_OFF_DIGEST
    off = Level1Env(_region_map(), _level1_config(0), 3, explosive_tables=_level1_tables()).observation()
    assert off.order_kind is None
    assert off.utility_kind is None
