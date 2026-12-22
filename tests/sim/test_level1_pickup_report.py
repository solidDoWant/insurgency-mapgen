"""Level 1 reads the pickup status that level 0 keeps in the hook's carry after each step, and reports it."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim import level1heads
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import EYE_HEIGHT
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxdrops import FIREARM, ITEM_CENTRE_HEIGHT, ItemTables
from mapgen.sim.level0hook import scripted_level0
from mapgen.sim.level1env import OPPONENT_TEAM, Level0Plug, Level1Config, Level1Env
from mapgen.sim.level1heads import head_masks
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level1_pickup_head import CAPACITY, ROWS, _decide, pickups_played
from tests.sim.test_level1env import _region_map, _tables

__all__ = ["pickups_played"]  # the fixture
pytestmark = pytest.mark.usefixtures("pickups_played")


@pytest.fixture
def pickups_played(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the pickup head pick an item, as it will once a level presses use."""
    monkeypatch.setattr(level1heads, "PICKUPS_PLAYED", True)


def _env() -> Level1Env:
    stage = LEVEL1[1].stage
    config = Level1Config(
        stage=replace(stage, features=replace(stage.features, drops=True)),
        learners=2,
        opponents_count=2,
        rounds=1,
        episode_seconds=10.0,
        contract=True,
        heads=True,
        area_rows=ROWS,
    )
    return Level1Env(
        _region_map(),
        config,
        3,
        explosive_tables=_tables(),
        level0=Level0Plug(scripted_level0),
        hull_field=_fixture_field(),
    )


def _learner_positions(env: Level1Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.batch.state["positions"])[:, env._players].copy()


def _remember_item_at(env: Level1Env, where: np.ndarray[Any, Any]) -> None:
    """Every learner has seen a firearm at `where` (R x 3), which is no item of the world."""
    rounds, learners = env.config.rounds, env.learners
    kind = np.zeros((rounds, CAPACITY), np.int32)
    pos = np.zeros((rounds, CAPACITY, 3), np.float32)
    kind[:, 0] = FIREARM
    pos[:, 0] = where
    zeros = np.zeros((rounds, CAPACITY), np.int32)
    items = ItemTables(kind=kind, pos=pos, gun=zeros, rounds=zeros, count=zeros, grenade_kind=zeros)
    visible = np.zeros((rounds, learners, CAPACITY), bool)
    visible[:, :, 0] = True
    env.known_items().see_items(items, visible, _learner_positions(env), env.time)


def _lay_item_in_front_of_learner_0(env: Level1Env) -> None:
    """A firearm of the world on the line of sight of learner 0 (its use search finds it), seen by every learner."""
    own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    state = env.batch.state
    p = int(env._players[0])
    for r in range(env.config.rounds):
        yaw, pitch = np.radians(np.asarray(state["view"])[r, p])
        ahead = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        eye = np.asarray(state["positions"])[r, p] + np.array([0.0, 0.0, EYE_HEIGHT])
        own["item_kind"][r, 0] = FIREARM
        own["item_pos"][r, 0] = eye + 40.0 * ahead - np.array([0.0, 0.0, ITEM_CENTRE_HEIGHT])
        own["item_area"][r, 0] = np.asarray(state["area_index"])[r, p]
    visible = np.zeros((env.config.rounds, env.learners, CAPACITY), bool)
    visible[:, :, 0] = True
    env.known_items().see_items(
        ItemTables(**{f: np.asarray(own["item_" + f]) for f in ItemTables._fields}),
        visible,
        _learner_positions(env),
        env.time,
    )


@pytest.mark.usefixtures("pickups_played")
def test_a_pickup_order_ends_done_when_the_bot_takes_the_ordered_item() -> None:
    env = _env()
    env.step()
    _lay_item_in_front_of_learner_0(env)
    _decide(env, env.observation(), pickup=1)
    assert env.pickup_orders()[0].all()
    # The order reaches level 0 after its latency.
    for _ in range(5):
        env.step()
    held, _ = env.pickup_orders()
    # Learner 0 looks at the item, so its press of use takes it: its order is done. Learner 1 took nothing and is
    # still under way.
    assert not held[:, 0].any()
    assert held[:, 1].all()
    # A done order keeps the slot: the item is still in the bot's memory.
    assert np.asarray(head_masks(env.observation())["pickup"])[:, 0, 1].all()


def test_a_level_1_bot_draws_the_gun_it_picked_up_before_the_gun_can_fire() -> None:
    env = _env()
    env.step()
    _lay_item_in_front_of_learner_0(env)
    learner, opponent = int(env._players[0]), int(np.flatnonzero(env.batch.team == OPPONENT_TEAM)[0])
    own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    own["item_gun"][:, 0] = opponent
    assert np.asarray(own["gun_kit"])[:, learner].tolist() == [learner]
    _decide(env, env.observation(), pickup=1)
    # The order reaches level 0 after its latency; the wait starts in the tick that takes the gun.
    for _ in range(20):
        env.batch.step()
        own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
        if np.asarray(own["gun_kit"])[0, learner] == opponent:
            break
    assert np.asarray(own["gun_kit"])[:, learner].tolist() == [opponent]
    draw = GUNS[env._weapons[opponent]].draw
    assert draw is not None
    # The 0.0312 s until the gun is in the inventory, then its draw.
    np.testing.assert_allclose(np.asarray(own["gun_wait"])[:, learner], 0.0312 + draw, atol=1e-4)


@pytest.mark.usefixtures("pickups_played")
def test_a_pickup_order_ends_not_found_two_seconds_after_the_bot_reaches_an_empty_point() -> None:
    env = _env()
    env.step()
    _remember_item_at(env, _learner_positions(env)[:, 0])
    _decide(env, env.observation(), pickup=1)
    assert env.pickup_orders()[0].all()
    env.play(None, seconds=1.9)
    assert env.pickup_orders()[0][:, 0].all()
    env.play(None, seconds=0.4)
    held, _ = env.pickup_orders()
    assert not held[:, 0].any()
    # `not found` marked the item in the bot's memory: the next decision removes the slot.
    _decide(env, env.observation(), pickup=1)
    assert not env.pickup_orders()[0][:, 0].any()
    assert not np.asarray(env.observation().item_known)[:, 0].any()


def test_a_bot_walks_to_the_gun_of_its_pickup_order_takes_it_and_keeps_it() -> None:
    env = _env()
    env.step()
    learner, opponent = int(env._players[0]), int(np.flatnonzero(env.batch.team == OPPONENT_TEAM)[0])
    _lay_item_in_front_of_learner_0(env)
    own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    own["item_gun"][:, 0] = opponent
    # On the floor, 150 units from the bot on the way to the other learner: out of the reach of a use press.
    here, mate = _learner_positions(env)[:, 0], _learner_positions(env)[:, 1]
    way = mate - here
    own["item_pos"][:, 0] = here + 150.0 * way / np.linalg.norm(way, axis=-1, keepdims=True)
    _remember_item_at(env, np.asarray(own["item_pos"])[:, 0].copy())
    _decide(env, env.observation(), pickup=1)

    def held() -> int:
        own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
        return int(np.asarray(own["gun_kit"])[0, learner])

    guns = []
    for _ in range(40):
        env.step()
        guns.append(held())
    assert guns[0] == learner
    assert guns[-1] == opponent
    # It takes the gun once: its own gun lies at its feet then, and it does not take that back.
    assert int(np.count_nonzero(np.diff(guns))) == 1
    assert not env.pickup_orders()[0][0, 0]
