"""Level 1's pickup order through the level-0 hook: the bot uses on the world items, level 0 reports the order done
when it took the ordered item and not found when the point holds none, and level 1 hears both."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.jaxdrops import FREE, GRENADE, ITEM, ITEM_CENTRE_HEIGHT, ItemTables
from mapgen.sim.jaxmotor import STAND_EYE_HEIGHT
from mapgen.sim.level0hook import scripted_level0
from mapgen.sim.level0order import PICKUP_DONE, PICKUP_NOT_FOUND
from mapgen.sim.level1env import Level0Plug, Level1Env
from mapgen.sim.level1heads import HEAD_SIZES
from mapgen.sim.level1learned import action_with_heads
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level1env import _config, _region_map, _tables

CAPACITY = 20


def _env() -> Level1Env:
    stage = LEVEL1[1].stage
    stage = dataclasses.replace(stage, features=dataclasses.replace(stage.features, drops=True))
    config = dataclasses.replace(_config(1, contract=True, heads=True, area_rows=6, bullet_damage=True), stage=stage)
    return Level1Env(
        _region_map(),
        config,
        3,
        explosive_tables=_tables(),
        level0=Level0Plug(scripted_level0),
        hull_field=_fixture_field(),
    )


def _spy(env: Level1Env) -> list[np.ndarray[Any, Any]]:
    """The statuses level 1 is told, one entry per report."""
    told: list[np.ndarray[Any, Any]] = []
    real = env.report_pickup_status

    def report(status: Any, team: int = 0) -> None:
        told.append(np.asarray(status).copy())
        real(status, team)

    env.report_pickup_status = report  # type: ignore[method-assign]
    return told


def _world(env: Level1Env) -> dict[str, Any]:
    return env.batch.hook_state[env.batch.hooks.index(env._engagement)]


def _ahead(env: Level1Env, distance: float) -> np.ndarray[Any, Any]:
    """R x L x 3: the point `distance` ahead of each learner's eye along its view, on the floor of an item."""
    state = env.batch.state
    view = np.radians(np.asarray(state["view"])[:, env._players])
    yaw, pitch = view[..., 0], view[..., 1]
    direction = np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], axis=-1)
    eye = np.asarray(state["positions"])[:, env._players] + [0.0, 0.0, STAND_EYE_HEIGHT]
    return (eye + distance * direction - [0.0, 0.0, ITEM_CENTRE_HEIGHT]).astype(np.float32)


def _lay(env: Level1Env, kind: int, point: np.ndarray[Any, Any]) -> None:
    """One item of `kind` at `point[:, 0]` in every round, where the first learner's order will name it."""
    own = _world(env)
    for name, value in (("kind", kind), ("count", 1)):
        leaf = np.asarray(own[ITEM + name]).copy()
        leaf[:, 0] = value
        own[ITEM + name] = leaf
    pos = np.asarray(own[ITEM + "pos"]).copy()
    pos[:, 0] = point[:, 0]
    own[ITEM + "pos"] = pos
    area = np.asarray(own[ITEM + "area"]).copy()
    area[:, 0] = np.asarray(env.batch.state["area_index"])[:, env._players[0]]
    own[ITEM + "area"] = area


def _order_it(env: Level1Env) -> None:
    """The learners remember the item at `point` and order it."""
    rounds, learners = np.asarray(env.observation().alive).shape
    known = env.known_items()
    items = _world(env)
    table = ItemTables(*(np.asarray(items[ITEM + n]) for n in ItemTables._fields))
    visible = np.zeros((rounds, learners, CAPACITY), bool)
    visible[:, :, 0] = True
    known.see_items(table, visible, np.asarray(env.batch.state["positions"])[:, env._players], env.time)
    obs = env.observation()
    shape = (rounds, learners)
    logits = {n: jnp.zeros((*shape, k), jnp.float32) for n, k in HEAD_SIZES.items() if n != "urgency"}
    logits["pickup"] = jnp.zeros((*shape, HEAD_SIZES["pickup"])).at[..., 1].set(10.0)
    env.set_action(action_with_heads(obs, jnp.zeros(shape, jnp.int32), logits))
    assert env.pickup_orders()[0].all()


def test_a_bot_that_takes_the_ordered_item_ends_the_order_done() -> None:
    env = _env()
    env.step()
    point = _ahead(env, 40.0)
    _lay(env, GRENADE, point)
    _order_it(env)
    told = _spy(env)
    env.step()
    # The use takes the item in the step's last tick; level 0 sees what it took at the next step.
    assert env.pickup_orders()[0][:, 0].all()
    env.step()
    held, _ = env.pickup_orders()
    assert not held[:, 0].any()
    assert (np.asarray(_world(env)[ITEM + "kind"])[:, 0] == FREE).all()
    assert (told[-1][:, 0] == PICKUP_DONE).all()


def test_a_bot_that_finds_no_item_at_the_point_ends_the_order_not_found_after_two_seconds() -> None:
    env = _env()
    env.step()
    point = np.asarray(env.batch.state["positions"])[:, env._players] + np.asarray([20.0, 0.0, 0.0], np.float32)
    _lay(env, GRENADE, point)
    _order_it(env)
    own = _world(env)
    kind = np.asarray(own[ITEM + "kind"]).copy()
    kind[:, 0] = FREE
    own[ITEM + "kind"] = kind
    told = _spy(env)
    for _ in range(19):
        env.step()
    assert env.pickup_orders()[0][:, 0].all()
    for _ in range(4):
        env.step()
    assert not env.pickup_orders()[0][:, 0].any()
    assert any((t[:, 0] == PICKUP_NOT_FOUND).all() for t in told)
