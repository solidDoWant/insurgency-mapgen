"""The repeated-pickup count of the exam: pickup orders at a spot where the same bot's pickup just ended `not found`,
and the stage tables that play drops."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1items, level1pickup
from mapgen.sim.curriculum import LEVEL1, LEVEL1_RESPAWNS
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.level0order import PICKUP_NONE, PICKUP_NOT_FOUND
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1Env
from mapgen.sim.level1exam import scripted_benchmark
from mapgen.sim.level1learned import action_with_heads
from mapgen.sim.level1pickup import NO_DROPS, repeated_pickups
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.items_by_hand import CompiledSpots
from tests.sim.test_drops_engine import _kill_learner_1_and_step, _level1_env
from tests.sim.test_level1_pickup_head import (  # noqa: F401 (pickups_played is a fixture)
    ITEM,
    _decide,
    _env,
    _logits,
    _seen_by_all,
    pickups_played,
)
from tests.sim.test_level1env import _region_map, _tables
from tests.sim.test_level1trainer import _sim
from tests.sim.test_level1trainer import _tables as _trainer_tables
from tests.sim.test_level1utility import CONTRACT
from tests.sim.test_level2env import _sim as _level2_sim

KEY = (0, 0, 0)
SPOT = (100.0, 0.0, 0.0)


def _tracker() -> CompiledSpots:
    return CompiledSpots(learners=2)


def test_an_order_at_the_spot_of_a_not_found_within_the_window_is_repeated() -> None:
    t = _tracker()
    t.order(KEY, (0, 1), SPOT, 0.0)
    t.not_found(KEY, SPOT, 2.0)
    t.order(KEY, (0, 2), (130.0, 0.0, 0.0), 10.0)
    assert (t.orders, t.repeated) == (2, 1)


@pytest.mark.parametrize(("gap", "counted"), [(CompiledSpots.radius, 1), (CompiledSpots.radius + 0.5, 0)])
def test_the_radius_edge_is_inclusive(gap: float, counted: int) -> None:
    t = _tracker()
    t.not_found(KEY, SPOT, 0.0)
    t.order(KEY, (0, 1), (SPOT[0] + gap, 0.0, 0.0), 1.0)
    assert t.repeated == counted


@pytest.mark.parametrize(("later", "counted"), [(32.0, 1), (32.5, 0)])
def test_the_window_edge_is_thirty_seconds_after_the_not_found(later: float, counted: int) -> None:
    t = _tracker()
    t.not_found(KEY, SPOT, 2.0)
    t.order(KEY, (0, 1), SPOT, later)
    assert t.repeated == counted


def test_a_sighting_near_the_spot_ends_it() -> None:
    t = _tracker()
    t.not_found(KEY, SPOT, 0.0)
    t.saw(KEY, [(500.0, 0.0, 0.0)])
    t.saw(KEY, [(120.0, 0.0, 0.0)])
    t.order(KEY, (0, 1), SPOT, 1.0)
    assert t.repeated == 0


def test_another_bots_not_found_does_not_count_and_a_held_order_is_counted_once() -> None:
    t = _tracker()
    t.not_found((0, 0, 1), SPOT, 0.0)
    for now in (1.0, 2.0, 3.0):
        t.order(KEY, (0, 1), SPOT, now)
    assert (t.orders, t.repeated) == (1, 0)


@pytest.mark.usefixtures("pickups_played")
def test_the_env_counts_the_orders_and_the_not_found_spots_of_its_bots() -> None:
    env = _env(contract=True)
    tracker = CompiledSpots(env=env)
    _decide(env, _seen_by_all(env), pickup=1)
    count = np.asarray(env.pickup_orders()[0]).size
    assert tracker.orders == count
    status = np.full(env.pickup_orders()[0].shape, PICKUP_NONE, np.int32)
    status[0, 0] = PICKUP_NOT_FOUND
    env.report_pickup_status(status)
    # The slot is gone, so the bot has no item to order again at the spot; the others' orders are unchanged.
    _decide(env, _seen_by_all(env), pickup=1)
    assert tracker.repeated == 1
    assert tracker.orders == count + 1
    assert env.repeated_pickups == (tracker.orders, tracker.repeated)


@pytest.mark.usefixtures("pickups_played")
def test_a_sighting_of_the_item_before_the_next_order_makes_it_no_repeat() -> None:
    env = _env(contract=True)
    obs = _seen_by_all(env)
    _decide(env, obs, pickup=1)
    status = np.full(env.pickup_orders()[0].shape, PICKUP_NONE, np.int32)
    status[0, 0] = PICKUP_NOT_FOUND
    env.report_pickup_status(status)
    tracker = CompiledSpots(env=env)
    tracker.saw((LEARNER_TEAM, 0, 0), [ITEM])
    before = tracker.orders
    _decide(env, _seen_by_all(env), pickup=1)
    assert tracker.orders == before + 1
    assert tracker.repeated == 0


def test_every_level_1_and_level_2_stage_turns_drops_on() -> None:
    assert LEVEL1_RESPAWNS.stage.features.drops
    assert all(s.stage.features.drops for s in LEVEL1)
    assert all(s.features.drops for s in LEVEL2_STAGES)


def _plays_drops(contract: bool) -> bool:

    config = Level1Config(
        stage=LEVEL1_RESPAWNS.stage,
        learners=2,
        opponents_count=2,
        rounds=1,
        episode_seconds=2.0,
        contract=contract,
        area_rows=6 if contract else 0,
    )
    env = Level1Env(_region_map(), replace(config), 3, explosive_tables=_tables())
    return bool(env._engagement.drops)


def test_the_respawn_stage_plays_drops_only_with_the_contract() -> None:
    assert _plays_drops(True)
    assert not _plays_drops(False)


def test_a_dropped_item_in_a_smoke_or_flash_blocked_sight_is_not_seen(monkeypatch: pytest.MonkeyPatch) -> None:

    env = _level1_env(drops=True)
    env.step()
    monkeypatch.setattr(
        level1items,
        "sees_items",
        lambda rules, tables, *, items, core, who, tick: jnp.zeros((*core["alive"].shape, items["pos"].shape[1]), bool),
    )
    # The compiled tick holds the rule it was traced with.
    jax.clear_caches()
    try:
        _kill_learner_1_and_step(env)
    finally:
        jax.clear_caches()
    assert not np.asarray(env.observation().item_known).any()


def _report(stage: object) -> dict[str, object]:

    config = replace(CONTRACT, stage=stage)  # type: ignore[arg-type]
    return repeated_pickups(
        scripted_benchmark,
        [_sim()],
        config,
        settings=ROUND_SERVER,
        games=2,
        seed=11,
        tables_for=lambda _m: _trainer_tables(),
    )


def test_the_exam_reports_the_pickup_orders_and_the_repeated_ones_only_for_a_stage_with_drops() -> None:

    on = _report(LEVEL1_RESPAWNS.stage)
    assert on == {"orders": 0, "repeated": 0}  # the scripted stand-in gives no pickup order
    assert json.dumps(on) == json.dumps(_report(LEVEL1_RESPAWNS.stage))
    stage = LEVEL1[1].stage  # every stage has drops; the report must still say so where one has none
    without = replace(stage, features=replace(stage.features, drops=False))
    assert _report(without) == {"not_measured": NO_DROPS}


def test_a_level_2_stage_plays_drops_only_with_the_contract() -> None:
    def _drops_of(env: Level2Env) -> bool:
        return any(isinstance(h, JaxEngagement) and h.drops for h in env.batch.hooks)

    config = Level2Config(stage=LEVEL2_STAGES[1], attackers=2, defenders=2, rounds=1)
    assert _drops_of(Level2Env(_level2_sim(), config, 1))


def _by_steps(env: Level1Env, policies: tuple[Any, Any], *, blasts: int = LEARNER_TEAM) -> None:
    """The play of the report a decision at a time: `_DeathAndSearch` acts on the host, which the exam's play in one
    call on the device cannot hold. `blasts` follows a log, which nothing reads here."""
    own, enemy = policies
    while not env.done:
        env.step(own(env.observation()), enemy(env.observation(OPPONENT_TEAM)))


class _DeathAndSearch:
    """A level-1 policy that makes two learners fall in the first tick, then orders the pickup of the second item
    in bot 0's memory and, as level 0 would, reports `not found` for each order a decision later. The first slot's
    spot is then empty, and the next order goes to the item beside it."""

    def __init__(self, env: Level1Env, _task: object) -> None:
        self.env = env
        self.fallen = False

    def __call__(self, obs: Any) -> Any:
        env = self.env
        if not self.fallen:
            self.fallen = True
            for k in (1, 2):
                p = int(env._players[k])
                env.batch.state["alive"][:, p] = False
                env.batch.state["health"][:, p] = 0.0
        held = env.pickup_orders()[0]
        if held.any():
            status = np.full(held.shape, PICKUP_NONE, np.int32)
            status[held] = PICKUP_NOT_FOUND
            env.report_pickup_status(status)
        shape = np.asarray(obs.alive).shape
        logits = _logits(shape, 1, env.config.urgency)
        return action_with_heads(obs, jnp.zeros(shape, jnp.int32), logits)


@pytest.mark.usefixtures("pickups_played")
def test_a_repeated_pickup_reaches_the_exam_report_through_the_smoke_and_flash_sight_feed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(level1pickup, "in_one_program", lambda policy: (policy, None, scripted_benchmark))
    monkeypatch.setattr(level1pickup, "film", _by_steps)
    config = replace(
        CONTRACT, stage=LEVEL1_RESPAWNS.stage, learners=3, opponents_count=1, heads=True, rounds=2, episode_seconds=6.0
    )
    report = repeated_pickups(
        _DeathAndSearch,
        [_sim()],
        config,
        settings=ROUND_SERVER,
        games=2,
        seed=11,
        tables_for=lambda _m: _trainer_tables(),
    )
    assert report["orders"] > report["repeated"] > 0


def test_a_batched_sighting_clears_only_the_spots_of_the_bots_that_saw_an_item_there() -> None:
    t = _tracker()
    seer, blind = (0, 0, 0), (0, 0, 1)
    t.not_found(seer, SPOT, 0.0)
    t.not_found(blind, SPOT, 0.0)
    positions = np.zeros((1, 2, 3))
    positions[0, 0] = SPOT  # slot 0 lies at the spot; slot 1 lies far away
    positions[0, 1] = (900.0, 0.0, 0.0)
    visible = np.zeros((1, 2, 2), bool)
    visible[0, 0, 0] = True  # the first bot sees the item at the spot
    visible[0, 1, 1] = True  # the second bot sees only the far item
    t.saw_items(0, visible, positions)
    t.order(seer, (0, 1), SPOT, 1.0)
    t.order(blind, (0, 2), SPOT, 1.0)
    assert t.repeated == 1


def test_an_item_a_bot_sees_at_a_not_found_spot_through_the_env_step_ends_that_spot_only() -> None:
    env = _level1_env(drops=True)
    env.step()
    p = int(env._players[1])
    where = np.asarray(env.batch.state["positions"])[:, p].copy()
    far = where[0] + np.array([900.0, 0.0, 0.0])
    seer, tracker = (LEARNER_TEAM, 0, 0), CompiledSpots(env=env)
    tracker.not_found(seer, where[0], env.time)
    tracker.not_found(seer, far, env.time)
    # A free slot lies at the origin, away from the death; seeing a free slot is not seeing an item.
    origin = np.zeros(3)
    assert np.linalg.norm(where[0] - origin) > tracker.radius
    tracker.not_found(seer, origin, env.time)
    _kill_learner_1_and_step(env)
    # The drop lies at the first spot in sight of the bot; the far spot is untouched.
    tracker.order(seer, (0, 1), where[0], env.time)
    tracker.order(seer, (0, 2), far, env.time)
    tracker.order(seer, (0, 3), origin, env.time)
    assert (tracker.orders, tracker.repeated) == (3, 2)
