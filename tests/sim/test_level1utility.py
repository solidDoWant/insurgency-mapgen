"""Utility orders in level 1: done when the ordered item goes off in nav area Y in time, paid once, and reported by
the exam."""

from __future__ import annotations

import copy
import functools
import json
import math
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1exam, level1progress, level1route, level1utility, level1watch
from mapgen.sim.explosive_use import GONE_OFF, KINDS
from mapgen.sim.jaxbatch import clear_loop_cache
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxskills import MOVE_TO
from mapgen.sim.level1env import (
    OPPONENT_TEAM,
    UTILITY_LATE,
    UTILITY_NO_KIT,
    UTILITY_NOT_FAILED,
    Action,
    Level1Env,
    Level1Episode,
    Observation,
)
from mapgen.sim.level1exam import UTILITY_KEY, Task, scripted_benchmark, skill_knobs
from mapgen.sim.level1order import GoalOrder, OrderError
from mapgen.sim.level1policy import Level1Policy, ScriptedLevel1Policy
from mapgen.sim.level1trainer import Rewards, play_recorded
from mapgen.sim.level1utility import NO_UTILITY, utility_orders
from mapgen.sim.ordercontract import UTILITY_DEADLINE
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.changed_policy import Changed
from tests.sim.level1_learners import Demonstrator
from tests.sim.test_level1env import _config, _region_map, _tables
from tests.sim.test_level1trainer import LEVEL1, _sim
from tests.sim.test_level1trainer import _tables as _trainer_tables

pytestmark = pytest.mark.xdist_group("level1trainer")

SMOKE, FRAG = KINDS.index("smoke"), KINDS.index("frag")
UTILITY_ONLY = Rewards(dealt=0.0, taken=0.0, teammates=0.0, goal=0.0, time=0.0, team_share=0.0)


def _throw_area(env: Level1Env, start: int) -> int:
    """An area next to `start` where no learner of any round starts, so that every one of them has to throw."""
    starts = set(np.asarray(env.observation().area).ravel().tolist())
    return next(n for n in sorted(env.sim_map.graph().successors(start)) if n not in starts)


def _ordered(seconds: float = 6.0) -> tuple[Level1Env, int, int]:
    config = replace(_config(0, contract=True, heads=True, area_rows=6), episode_seconds=seconds)
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    start = int(np.asarray(env.observation().area)[0, 0])
    y = _throw_area(env, start)
    env.set_order(GoalOrder("hold", start, utility_kind="smoke", utility_area=y))
    return env, start, y


def _thrower(env: Level1Env, kind: int, area: int, at_tick: int = 0) -> Callable[[Observation], Action]:
    """The scripted policy, but its only throw is `kind` at `area` at the first decision from `at_tick`."""
    scripted = ScriptedLevel1Policy(env)
    thrown = [False]

    def policy(obs: Observation) -> Action:
        action = scripted(obs)
        fire = not thrown[0] and int(env.batch.tick) >= at_tick
        thrown[0] |= fire
        shape = np.asarray(obs.alive).shape
        orders = action.orders._replace(
            throw_kind=jnp.full(shape, kind if fire else -1, jnp.int32),
            throw_area=jnp.full(shape, area if fire else -1, jnp.int32),
            throw_only=jnp.full(shape, fire, jnp.bool_),
        )
        return action._replace(orders=orders)

    return policy


def _blast_tick(env: Level1Env) -> int:
    """The tick the learner's own command went off, read from the explosives hook."""
    own = next(o for h, o in zip(env.batch.hooks, env.batch.hook_state, strict=True) if isinstance(h, JaxExplosives))
    slot = np.asarray(own["command_state"]).shape[1] - len(env.batch.team) + int(env._players[0])
    return int(np.asarray(own["blast_tick"])[0, slot])


def _throws(env: Level1Env, area: int) -> tuple[int, int]:
    """In how many rounds the learner's own item left its hand and went off, and in how many of them it did so in
    `area`, read from the explosives hook. An item that a dead learner dropped is not in it."""
    own = next(o for h, o in zip(env.batch.hooks, env.batch.hook_state, strict=True) if isinstance(h, JaxExplosives))
    slot = np.asarray(own["command_state"]).shape[1] - len(env.batch.team) + int(env._players[0])
    where = np.asarray(own["command_target"])[:, slot] == [a.id for a in env.sim_map.areas].index(area)
    flew = (np.asarray(own["command_state"])[:, slot] == GONE_OFF) & ~np.asarray(own["local"])[:, slot]
    return int(np.count_nonzero(flew)), int(np.count_nonzero(flew & where))


def test_a_scripted_utility_order_is_done_when_its_smoke_goes_off_in_y() -> None:
    env, _, _ = _ordered()
    env.play(ScriptedLevel1Policy(env), seconds=1.0)
    assert np.isnan(env.utility_done_seconds()).all()
    env.play(ScriptedLevel1Policy(env), seconds=5.0)
    done = env.utility_done_seconds()
    assert env.has_utility_order().all()
    assert np.isfinite(done).all()
    np.testing.assert_allclose(done, _blast_tick(env) * 0.1)
    assert (done <= UTILITY_DEADLINE).all()


def test_an_item_that_goes_off_outside_y_does_not_do_the_order() -> None:
    env, start, y = _ordered()
    graph = env.sim_map.graph()
    other = next(n for n in sorted(graph.successors(start)) if n not in (start, y))
    env.play(_thrower(env, SMOKE, other), seconds=5.0)
    assert _blast_tick(env) > 0
    assert np.isnan(env.utility_done_seconds()).all()


def test_an_item_of_another_kind_does_not_do_the_order() -> None:
    env, _, y = _ordered()
    env.play(_thrower(env, FRAG, y), seconds=5.0)
    assert _blast_tick(env) > 0
    assert np.isnan(env.utility_done_seconds()).all()


@functools.cache
def _landing() -> tuple[int, int]:
    """The tick at which a smoke thrown at the ordered area lands under the default deadline, and that area."""
    probe, _, y = _ordered()
    probe.play(_thrower(probe, SMOKE, y), seconds=5.0)
    return _blast_tick(probe), y


@pytest.mark.parametrize("ticks_short", [0, 1])
def test_an_item_that_goes_off_after_the_deadline_does_not_do_the_order(
    ticks_short: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    landed, y = _landing()  # the order arrived at tick 0
    # The deadline is a starting value; setting it to the landing tick, or one tick less, tests the boundary.
    monkeypatch.setattr(level1watch, "UTILITY_DEADLINE", (landed - ticks_short) * 0.1)
    env, _, _ = _ordered()
    env.play(_thrower(env, SMOKE, y), seconds=5.0)
    assert _blast_tick(env) == landed
    done = env.utility_done_seconds()
    if ticks_short:
        assert np.isnan(done).all()
    else:
        np.testing.assert_allclose(done, landed * 0.1)


def _recorded(rewards: Rewards, utility: str | None) -> np.ndarray[Any, Any]:
    """The rewards of a game (T x R x L)."""
    sim = _sim()
    areas = sorted(a.id for a in sim.areas)
    area = areas[0]
    tasks = (Task("take", area, 0.0, utility_kind=utility, utility_area=area), Task("hold", area, 0.0))
    episode = Level1Episode(skill_knobs("mid", 1, 0) + skill_knobs("mid", 1, 1), ROUND_SERVER)
    config = replace(LEVEL1, contract=True, heads=True, combat=False, rounds=2, episode_seconds=5.0)

    def other(env: object, task: Task) -> Level1Policy:
        return ScriptedLevel1Policy(env, task.area)  # type: ignore[arg-type]

    return np.asarray(
        play_recorded(sim, config, Demonstrator, other, tasks, episode, 5, _trainer_tables(), rewards).reward
    )


def test_a_done_utility_order_pays_utility_done_once_at_its_step() -> None:
    reward = _recorded(UTILITY_ONLY, "smoke")
    # A bot killed before its smoke goes off is not paid, so not every round pays; a paying round pays once.
    paid = np.count_nonzero(reward, axis=0)
    assert paid.sum() >= 1
    assert paid.max() == 1
    np.testing.assert_allclose(reward[reward != 0], 0.5)
    none = _recorded(UTILITY_ONLY, None)
    assert not none.any()
    zero = _recorded(replace(UTILITY_ONLY, utility_done=0.0), "smoke")
    assert not zero.any()


# A thrown frag is cooked to go off as it lands, about 5.4 s after the press on this map: the round must outlast it.
CONTRACT = replace(LEVEL1, contract=True, heads=True, rounds=2, episode_seconds=6.0)


def _outlast(env: Level1Env) -> None:
    """A thrower holds a cooked item for about five seconds, and the scripted holders shoot it before that. These tests
    are about the orders, so nobody dies."""
    env.batch.state["health"] = np.full_like(np.asarray(env.batch.state["health"]), 1e6)


def _clear_the_throws(env: Level1Env) -> None:
    """The holders of X are ordered to hold the area that the items go to, and one that stands there is in the way of a
    throw, which would fly off them (`mapgen.sim.directhit`) and go off elsewhere. They start beside the lines."""
    foe = np.asarray(env.batch.team) == OPPONENT_TEAM
    places = np.asarray(env.batch.state["positions"]).copy()
    places[:, foe, :2] = (-512.0, 200.0)
    env.batch.state["positions"] = places


def _benchmark(env: Level1Env, task: Task) -> Level1Policy:
    _outlast(env)
    _clear_the_throws(env)
    return scripted_benchmark(env, task)


def _stay(obs: Observation, action: Action) -> Action:
    stay = jnp.full_like(action.kind, MOVE_TO)
    return action._replace(kind=stay, area=obs.area, waypoints=jnp.full_like(action.waypoints, -1))


def _hide_throws(obs: Observation) -> Observation:
    return obs._replace(utility_kind=jnp.zeros_like(obs.utility_kind))


def _never_throws(env: Level1Env, task: Task) -> Level1Policy:
    """The scripted policy throws a held utility order, so hiding it leaves the move alone."""
    return Changed(ScriptedLevel1Policy(env, task.area), before=_hide_throws)


def _report(config: Any = CONTRACT, policy: Any = _benchmark) -> dict[str, Any]:
    return utility_orders(
        policy, [_sim()], config, settings=ROUND_SERVER, games=4, seed=11, tables_for=lambda _m: _trainer_tables()
    )


@functools.cache
def _kept_report() -> dict[str, Any]:
    return _report()


def _scripted_report() -> dict[str, Any]:
    """`_report()`, played once (about 5 s) for the tests that only read it."""
    return copy.deepcopy(_kept_report())


@pytest.fixture(autouse=True, scope="module")
def _forget_kept() -> Iterator[None]:
    yield
    _kept_report.cache_clear()
    _landing.cache_clear()


def test_the_exam_reports_the_share_of_utility_orders_done_and_the_time_to_done() -> None:
    # A thrower who runs gives the item its speed, and its aim leads for that: each item that leaves the hand does its
    # order. The hook that flies the items says in which area each went off.
    # By environment: the program of the other seat holds this policy too, and asks for it again.
    went_off: dict[int, Callable[[], tuple[int, int]]] = {}

    def watched(env: Level1Env, task: Task) -> Level1Policy:
        went_off[id(env)] = functools.partial(_throws, env, task.area)
        return _benchmark(env, task)

    report = _report(policy=watched)
    flew, done = np.sum([count() for count in went_off.values()], axis=0).tolist()
    assert report["orders"] == 4
    assert report["done"] == done
    assert report["share_done"] == done / 4
    assert done == flew == 4
    assert report["deadline"] == UTILITY_DEADLINE
    seconds = report["seconds_to_done"]
    assert 0.0 < seconds["median"] <= UTILITY_DEADLINE
    assert math.isfinite(seconds["mean"])
    assert json.dumps(report, sort_keys=True) == json.dumps(_scripted_report(), sort_keys=True)


def test_every_utility_order_is_done_when_the_throwers_stand_still() -> None:
    def standing(env: Level1Env, task: Task) -> Level1Policy:
        _outlast(env)
        _clear_the_throws(env)
        return Changed(ScriptedLevel1Policy(env, task.area), after=_stay)

    report = _report(policy=standing)
    assert report["orders"] == 4
    assert report["done"] == 4
    assert report["share_done"] == 1.0


def test_a_policy_that_never_throws_does_none_of_its_utility_orders() -> None:
    report = _report(policy=_never_throws)
    assert report["orders"] == 4
    assert report["done"] == 0
    assert report["share_done"] == 0.0
    assert report["seconds_to_done"] is None


def test_a_stage_without_utility_explosives_reports_not_measured() -> None:
    stage = CONTRACT.stage
    features = stage.features
    none = replace(features.explosives, frag=False, smoke=False, flash=False, c4=False)
    off = replace(features, explosives=none, flash=False)
    assert _report(replace(CONTRACT, stage=replace(stage, features=off))) == {"not_measured": NO_UTILITY}


class _Scripted:
    """The scripted benchmark with a strength, so the exam's stand-in games can tell the seats apart."""

    def __init__(self, strength: float) -> None:
        self.strength = strength

    def __call__(self, env: Level1Env, task: Task) -> Level1Policy:
        return _benchmark(env, task)


def _stand_in_games(sim_map: Any, config: Any, learner: Any, other: Any, *args: Any, **kw: Any) -> Any:
    """The cells' games without a simulation: the stronger seat wins every round."""
    ours, theirs = (getattr(factory, "player", factory).strength for factory in (learner, other))
    win = np.full(config.rounds, float(ours > theirs))
    return win, win * 2, 1.0 - win


_ROUTE_RULES = {"safe_drop_is_taken": True, "damaging_drop_is_avoided": True, "ordered_drop_is_taken": True}


def _exam(config: Any, monkeypatch: pytest.MonkeyPatch, route_rules: dict[str, bool] | None = None) -> dict[str, Any]:
    """The exam's report, with every cell but the utility orders played by cheap stand-ins."""
    monkeypatch.setattr(level1exam, "play_group", _stand_in_games)
    monkeypatch.setattr(level1exam, "play_setup", lambda *a, **k: (np.ones(config.rounds), np.ones(config.rounds)))
    monkeypatch.setattr(level1progress, "progress_under_fire", lambda *a, **k: {})
    cell = {"cases": {}, "rules": route_rules or _ROUTE_RULES}
    monkeypatch.setattr(level1route, "route_choice", lambda *a, **k: cell)
    return level1exam.run(
        _Scripted(1.0),
        warm_start=_Scripted(0.0),
        benchmark=_Scripted(0.0),
        regions=[_sim()],
        inference_p99_ms=0.5,
        config=config,
        episodes=4,
        elo_games=2,
        seed=11,
        tables_for=lambda _m: _trainer_tables(),
    )


def test_the_exam_reports_utility_orders_only_with_the_contract_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    on = _exam(CONTRACT, monkeypatch)
    assert on[UTILITY_KEY]["done"] > 0
    assert on[UTILITY_KEY] == _scripted_report()
    off = _exam(replace(CONTRACT, contract=False, heads=False), monkeypatch)
    assert UTILITY_KEY not in off


def test_the_exam_carries_the_route_rules_with_the_contract_switch_and_fails_on_one_that_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The utility orders of this exam are `_report()`'s; the test above plays them inside the exam.
    monkeypatch.setattr(level1utility, "utility_orders", lambda *a, **k: _scripted_report())
    on = _exam(CONTRACT, monkeypatch)
    assert {k: on["rules"][k] for k in _ROUTE_RULES} == _ROUTE_RULES
    assert level1exam.ROUTE_KEY in on
    failing = _exam(CONTRACT, monkeypatch, {**_ROUTE_RULES, "damaging_drop_is_avoided": False})
    assert not failing["rules"]["damaging_drop_is_avoided"]
    assert not failing["passed"]
    off = _exam(replace(CONTRACT, contract=False, heads=False), monkeypatch)
    assert level1exam.ROUTE_KEY not in off
    assert "safe_drop_is_taken" not in off["rules"]


def test_an_order_for_smoke_fails_at_once_for_a_bot_that_carries_none() -> None:
    config = replace(_config(0, contract=True, heads=True, area_rows=6), episode_seconds=2.0)
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    start = int(np.asarray(env.observation().area)[0, 0])
    counts = np.asarray(env.batch.state["explosive_count"]).copy()
    first = int(env._players[0])
    assert (counts[:, first, SMOKE] > 0).all()
    # Only the first round's bot loses its smoke; the second round's bot is the same bot with its smoke.
    counts[0, first, SMOKE] = 0
    env.batch.state["explosive_count"] = counts
    env.set_order(GoalOrder("hold", start, utility_kind="smoke", utility_area=_throw_area(env, start)))
    assert env.utility_failed()[:, 0].tolist() == [UTILITY_NO_KIT, UTILITY_NOT_FAILED]


def test_an_order_for_a_kind_the_stage_has_off_fails_at_once() -> None:
    stage = _config(0).stage
    features = stage.features
    off = replace(features, explosives=replace(features.explosives, smoke=False))
    config = replace(
        _config(0, contract=True, heads=True, area_rows=6), stage=replace(stage, features=off), episode_seconds=2.0
    )
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    start = int(np.asarray(env.observation().area)[0, 0])
    assert not env.explosives.fire
    for kind in ("smoke", "fire"):
        env.set_order(GoalOrder("hold", start, utility_kind=kind, utility_area=_throw_area(env, start)))
        assert (env.utility_failed() == UTILITY_NO_KIT).all()


@pytest.mark.parametrize("ticks_past", [0, 1])
def test_an_order_not_done_fails_as_late_once_the_deadline_passes(
    ticks_past: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def play(steps: int) -> Level1Env:
        env, start, y = _ordered()
        graph = env.sim_map.graph()
        other = next(n for n in sorted(graph.successors(start)) if n not in (start, y))
        thrower = _thrower(env, SMOKE, other)
        for _ in range(steps):
            env.step(thrower(env.observation()))
        return env

    reached = int(play(3).batch.tick)  # the order arrived at tick 0
    # The deadline is a starting value; ending it at the tick reached, or one tick before, tests the boundary.
    monkeypatch.setattr(level1watch, "UTILITY_DEADLINE", (reached - ticks_past) * 0.1)
    env = play(3)
    assert np.isnan(env.utility_done_seconds()).all()
    expected = UTILITY_LATE if ticks_past else UTILITY_NOT_FAILED
    assert (env.utility_failed() == expected).all()


def test_the_exam_counts_failed_orders_by_why() -> None:
    assert _scripted_report()["failed"] == {"no_kit": 0, "late": 0}
    # The deadline is a starting value; a short one passes inside the exam's rounds.
    clear_loop_cache()  # a compiled play holds the deadline
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level1watch, "UTILITY_DEADLINE", 2.0)
        assert _report(policy=_never_throws)["failed"] == {"no_kit": 0, "late": 4}
    clear_loop_cache()


def _two_bot_env(seconds: float = 6.0) -> tuple[Level1Env, int, int]:
    base = _config(0, contract=True, heads=True, area_rows=6)
    features = replace(base.stage.features, teammates=True)
    config = replace(base, stage=replace(base.stage, features=features), episode_seconds=seconds)
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    start = int(np.asarray(env.observation().area)[0, 0])
    return env, start, _throw_area(env, start)


def test_only_the_bot_with_a_utility_order_is_done() -> None:
    env, start, y = _two_bot_env()
    _outlast(env)
    # A thrown grenade falls down at the player it touches. In the first round an enemy stands between the thrower and
    # Y, so it goes to the other enemy behind Y, and the teammate, who starts there too, stays.
    first = np.asarray(env.observation().area)[0]
    index = [a.id for a in env.sim_map.areas]
    enemies = np.flatnonzero(env.batch.team != env.batch.team[int(env._players[0])])
    positions, areas = (np.array(env.batch.state[k]) for k in ("positions", "area_index"))
    x = positions[0, :, 0]
    thrower, target = x[int(env._players[0])], env.sim_map.areas[index.index(y)].center[0]
    between = [e for e in enemies if min(thrower, target) < x[e] < max(thrower, target)]
    beyond = [e for e in enemies if e not in between]
    assert len(between) == len(beyond) == 1
    positions[0, between[0]], areas[0, between[0]] = positions[0, beyond[0]], areas[0, beyond[0]]
    positions[0, between[0], 1] -= 50.0
    env.batch.state["positions"], env.batch.state["area_index"] = positions, areas
    smoke = GoalOrder("hold", start, utility_kind="smoke", utility_area=y)
    env.set_order([[smoke, GoalOrder("hold", int(first[1]))], [smoke, GoalOrder("hold", start)]])
    env.play(ScriptedLevel1Policy(env), seconds=6.0)
    assert env.has_utility_order().tolist() == [[True, False], [True, False]]
    done = env.utility_done_seconds()
    assert np.isfinite(done[:, 0]).all()
    assert np.isnan(done[:, 1]).all()
    assert (env.utility_failed() == UTILITY_NOT_FAILED).all()


def test_a_bot_without_the_item_fails_alone_and_a_bot_without_an_order_never_fails() -> None:
    env, start, y = _two_bot_env()
    counts = np.asarray(env.batch.state["explosive_count"]).copy()
    counts[:, int(env._players[1]), SMOKE] = 0
    counts[:, int(env._players[0]), FRAG] = 0  # a bot with no order reads kind 0 (frag): the mask must hold
    counts[:, int(env._players[1]), FRAG] = 0
    env.batch.state["explosive_count"] = counts
    order = GoalOrder("hold", start, utility_kind="smoke", utility_area=y)
    env.set_order([order, order])
    assert (env.utility_failed() == [[UTILITY_NOT_FAILED, UTILITY_NO_KIT]] * 2).all()
    env.set_order([GoalOrder("hold", start), order])
    assert (env.utility_failed() == [[UTILITY_NOT_FAILED, UTILITY_NO_KIT]] * 2).all()
    env.set_order([order, GoalOrder("hold", start)])
    assert (env.utility_failed() == UTILITY_NOT_FAILED).all()


def test_only_the_bot_with_an_unfinished_utility_order_is_late(monkeypatch: pytest.MonkeyPatch) -> None:
    def play(steps: int) -> Level1Env:
        env, start, y = _two_bot_env()
        env.set_order([GoalOrder("hold", start, utility_kind="smoke", utility_area=y), GoalOrder("hold", start)])
        other = next(n for n in sorted(env.sim_map.graph().successors(start)) if n not in (start, y))
        thrower = _thrower(env, SMOKE, other)
        for _ in range(steps):
            env.step(thrower(env.observation()))
        return env

    reached = int(play(3).batch.tick)
    monkeypatch.setattr(level1watch, "UTILITY_DEADLINE", (reached - 1) * 0.1)
    assert (play(3).utility_failed() == [[UTILITY_LATE, UTILITY_NOT_FAILED]] * 2).all()


def test_orders_can_differ_by_round_and_by_bot() -> None:
    env, start, y = _two_bot_env()
    move, hold, none = GoalOrder("move", y), GoalOrder("hold", start), GoalOrder(None)
    env.set_order([[move, hold], [none, move]])
    kind = np.asarray(env.observation().order_kind).argmax(-1) + np.asarray(env.observation().order_kind).any(-1)
    assert kind.tolist() == [[1, 3], [0, 1]]


def test_orders_that_mix_single_orders_and_rows_are_refused() -> None:
    env, start, _ = _two_bot_env()
    one = GoalOrder("hold", start)
    for bad in ([one, [one, one]], [[one, one]], [[one], [one]], [[one, one]] * 3):
        with pytest.raises(OrderError, match="orders must be"):
            env.set_order(bad)  # type: ignore[arg-type]
