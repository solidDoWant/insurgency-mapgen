"""Level-2 orders under the level contract: goal kind, urgency and watch replace the posture, and the switch off
leaves every output as it was."""

from __future__ import annotations

import functools
import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.jaxskills import FALL_BACK, FOLLOW_ROUTE, HOLD_ANGLE, MOVE_TO, NO_GOAL, Goals
from mapgen.sim.level2env import (
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_NONE,
    GOAL_TAKE,
    LEVEL2_STAGES,
    POSTURE_NONE,
    UTILITY_NONE,
    Level2Config,
    Level2Env,
    Level2EnvError,
    Orders,
    area_centers,
    contract_goals_of,
    no_orders,
    scripted_commander,
)
from mapgen.sim.level2policy import (
    CONTRACT_HEAD_NAMES,
    CONTRACT_HEAD_SIZES,
    GROUPS,
    SLOTS,
    WATCHES,
    Masks,
    Net,
    decode_orders,
    encode_orders,
    head_columns,
    head_shares,
    masks_of,
    watch_mask,
)
from mapgen.sim.level2stage import contract_defend_commander
from mapgen.sim.map import SimMap
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
CONFIG = Level2Config(stage=LEVEL2_STAGES[1], attackers=3, defenders=3, rounds=2)
CONTRACT = replace(CONFIG, contract=True)
LOOK = (1.0, 2.0, 3.0)


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


def _ids() -> list[int]:
    return sorted(a.id for a in _sim().areas)


def _centers() -> dict[int, Any]:
    return {a.id: np.asarray(a.center, np.float32) for a in _sim().areas}


def _row(values: list[Any], dtype: Any) -> Any:
    return jnp.asarray(values, dtype)


def _contract_orders(
    goal: list[int],
    area: list[int],
    *,
    route: int = -1,
    group: tuple[int, int, int] = (0, 1, 2),
    watch_group: tuple[int, int, int] = (-1, -1, -1),
    watch_area: tuple[int, int, int] = (-1, -1, -1),
) -> Orders:
    """One round's contract orders for three bots."""
    return Orders(
        _row(list(group), jnp.int32),
        _row(area, jnp.int32),
        jnp.full(3, route, jnp.int32),
        jnp.full(3, POSTURE_NONE, jnp.int32),
        jnp.zeros(3, jnp.float32),
        jnp.full(3, -1, jnp.int32),
        jnp.full(3, UTILITY_NONE, jnp.int32),
        jnp.full(3, -1, jnp.int32),
        goal_kind=_row(goal, jnp.int32),
        urgency=jnp.ones(3, jnp.float32),
        watch_group=_row(list(watch_group), jnp.int32),
        watch_area=_row(list(watch_area), jnp.int32),
    )


@functools.cache
def _env() -> Level2Env:
    return Level2Env(_sim(), CONTRACT, 4)


def _goals(orders: Orders) -> Goals:
    env = _env()
    width = env.tables.waypoints.shape[2]
    looks = jnp.asarray([LOOK] * len(env.sim_map.stages), jnp.float32)
    return contract_goals_of(orders, jnp.zeros(3), env.tables, looks, area_centers(env.sim_map), 0, width)


def test_each_goal_kind_maps_to_the_stand_ins_level_one_goal() -> None:
    x = _ids()[1]
    goals = _goals(_contract_orders([GOAL_MOVE, GOAL_HOLD, GOAL_LEAVE], [x, x, x]))
    assert [int(k) for k in goals.kind] == [MOVE_TO, HOLD_ANGLE, FALL_BACK]
    # Move and hold go to X itself: no hold spreads over the areas near X.
    assert [int(a) for a in goals.area[:2]] == [x, x]
    # A leave falls back to an area that is not X.
    assert int(goals.area[2]) not in (x, -1)
    taken = _goals(_contract_orders([GOAL_TAKE, GOAL_TAKE, GOAL_NONE], [x, x, x], route=0))
    assert [int(k) for k in taken.kind] == [FOLLOW_ROUTE, FOLLOW_ROUTE, NO_GOAL]
    assert int(taken.count[0]) > 0
    # With no route, a take walks to X by the shortest path.
    walked = _goals(_contract_orders([GOAL_TAKE, GOAL_TAKE, GOAL_TAKE], [x, x, x]))
    assert [int(k) for k in walked.kind] == [MOVE_TO] * 3
    assert [int(a) for a in walked.area] == [x] * 3


def test_three_holds_of_one_group_on_one_area_all_hold_that_area() -> None:
    x = _ids()[1]
    goals = _goals(_contract_orders([GOAL_HOLD] * 3, [x, x, x], group=(0, 0, 0)))
    assert [int(a) for a in goals.area] == [x, x, x]


def test_a_hold_watches_the_group_or_area_its_order_names() -> None:
    ids, centers = _ids(), _centers()
    orders = _contract_orders(
        [GOAL_HOLD, GOAL_MOVE, GOAL_HOLD],
        [ids[0], ids[3], ids[5]],
        watch_group=(1, -1, -1),
        watch_area=(-1, -1, ids[2]),
    )
    goals = _goals(orders)
    np.testing.assert_allclose(np.asarray(goals.point[0]), centers[ids[3]], atol=1e-4)
    np.testing.assert_allclose(np.asarray(goals.point[2]), centers[ids[2]], atol=1e-4)


def test_a_hold_with_no_watch_or_a_watch_on_a_group_without_an_order_has_no_watch_filled_in() -> None:
    ids = _ids()
    # Bot 0 names group 1, whose only bot has no order; bot 2 names nothing. Neither watches another group's goal.
    orders = _contract_orders([GOAL_HOLD, GOAL_NONE, GOAL_HOLD], [ids[0], ids[3], ids[5]], watch_group=(1, -1, -1))
    goals = _goals(orders)
    for bot in (0, 2):
        np.testing.assert_allclose(np.asarray(goals.point[bot]), LOOK)


def test_a_contract_environment_refuses_orders_without_the_contract_fields() -> None:
    env = Level2Env(_sim(), CONTRACT, 4)
    with pytest.raises(Level2EnvError, match="fields"):
        env.set_orders(jax.tree.map(lambda v: jnp.broadcast_to(v, (2, *v.shape)), no_orders(3)))


def test_the_contract_warm_start_attack_is_take_with_urgency_one_and_no_watch() -> None:
    env = Level2Env(_sim(), CONTRACT, 4)
    orders = scripted_commander(env.sim_map, tables=env.tables, contract=True)(env.observation())
    assert (np.asarray(orders.goal_kind) == GOAL_TAKE).all()
    assert (np.asarray(orders.urgency) == 1.0).all()
    assert (np.asarray(orders.watch_group) == -1).all()
    assert (np.asarray(orders.watch_area) == -1).all()
    # The bots walk the route of the order, as the posture orders did.
    plain = scripted_commander(env.sim_map, tables=env.tables)(env.observation())
    assert (np.asarray(orders.route) == np.asarray(plain.route)).all()
    env.set_orders(orders)
    env.tick()
    assert (env.move_areas() != env.batch.area_ids[:, :3]).any()


def test_the_contract_warm_start_defence_holds_with_urgency_half_and_takes_back_in_a_counterattack() -> None:
    env = Level2Env(_sim(), CONTRACT, 4)
    obs = env.observation()
    defend = contract_defend_commander(env.tables)
    held = defend(obs)
    assert (np.asarray(held.goal_kind) == GOAL_HOLD).all()
    assert (np.asarray(held.urgency) == 0.5).all()
    assert (np.asarray(held.watch_group) == -1).all()
    assert (np.asarray(held.watch_area) == -1).all()
    countered = defend(obs._replace(counterattack=jnp.ones_like(obs.counterattack)))
    assert (np.asarray(countered.goal_kind) == GOAL_TAKE).all()
    assert (np.asarray(countered.urgency) == 1.0).all()


def test_contract_orders_survive_the_policy_heads_and_back() -> None:
    env = _env()
    ids = sorted(int(a) for a in np.asarray(env.tables.zone[0]) if a >= 0)
    first, second = ids[0], ids[min(1, len(ids) - 1)]
    one = _contract_orders(
        [GOAL_HOLD, GOAL_LEAVE, GOAL_TAKE],
        [first, second, first],
        route=0,
        watch_group=(2, -1, -1),
        watch_area=(-1, second, -1),
    )
    one = one._replace(urgency=jnp.asarray([0.0, 0.5, 1.0], jnp.float32))
    batch = jax.tree.map(lambda v: v[None], one)
    stage = jnp.zeros(1, jnp.int32)
    actions = encode_orders(batch, env.tables, stage)
    assert actions.shape[-1] == len(CONTRACT_HEAD_NAMES)
    # Every class fits the head it sits in, so a field written into another field's column shows.
    assert (np.asarray(actions) < np.asarray(CONTRACT_HEAD_SIZES)).all()
    column = head_columns(contract=True)
    written = {name: np.asarray(actions[0, :, column[name]]).tolist() for name in column}
    slot = 1 + ids.index(second)
    assert written["goal_kind"] == [GOAL_HOLD, GOAL_LEAVE, GOAL_TAKE]
    assert written["urgency"] == [0, 1, 2]
    assert written["watch"] == [1 + 2, 1 + GROUPS + ids.index(second), 0]
    assert written["area"] == [1 + ids.index(first), slot, 1 + ids.index(first)]
    assert written["route"] == [1, 1, 1]
    assert written["group"] == [0, 1, 2]
    back = decode_orders(actions, env.tables, stage, contract=True)
    for name in ("goal_kind", "urgency", "watch_group", "watch_area", "area", "route", "group"):
        np.testing.assert_array_equal(np.asarray(getattr(back, name)), np.asarray(getattr(batch, name)), err_msg=name)


def test_the_order_metrics_read_the_sync_and_utility_heads_by_name() -> None:
    env = _env()
    ids = sorted(int(a) for a in np.asarray(env.tables.zone[0]) if a >= 0)
    one = _contract_orders([GOAL_TAKE] * 3, [ids[0]] * 3, group=(0, 1, 1))
    # One sync, two utilities and no start delay: each share differs from those of the heads next to it.
    one = one._replace(
        sync_with=jnp.asarray([1, -1, -1], jnp.int32),
        utility=jnp.asarray([1, 1, UTILITY_NONE], jnp.int32),
        utility_area=jnp.asarray([ids[0]] * 3, jnp.int32),
    )
    batch = jax.tree.map(lambda v: v[None], one)
    stage = jnp.zeros(1, jnp.int32)
    actions = encode_orders(batch, env.tables, stage)
    assert head_shares(actions, contract=True) == {
        "groups_mean": 2.0,
        "sync_share": 0.333333,
        "utility_share": 0.666667,
    }


def test_the_contract_network_has_goal_urgency_and_watch_heads_and_no_posture_head() -> None:
    net = Net(width=8, heads=2, contract=True)
    masks = Masks(jnp.ones((1, SLOTS + 1), bool), jnp.ones((1, 9), bool))
    params = net.init(
        jax.random.key(0), jnp.zeros((1, 2, 7)), jnp.zeros((1, 6 + 11 + 7)), jnp.ones((1, 2), bool), masks
    )
    names = set(params["params"])
    assert {"head_goal_kind", "head_urgency", "head_watch"} <= names
    assert "head_posture" not in names


def test_the_watch_head_allows_none_every_group_and_only_the_area_slots_that_exist() -> None:
    env = _env()
    masks = masks_of(env.tables, jnp.zeros(1, jnp.int32))
    allowed = np.asarray(watch_mask(masks))[0]
    assert allowed.shape == (WATCHES,)
    assert allowed[: 1 + GROUPS].all()
    slots = int(np.asarray(env.tables.zone_counts[0]))
    assert allowed[1 + GROUPS : 1 + GROUPS + slots].all()
    assert not allowed[1 + GROUPS + slots :].any()


def _digest(config: Level2Config) -> str:
    """A digest of the orders, the level-1 goal areas and the rewards of a short scripted run."""
    env = Level2Env(_sim(), config, 4)
    commander = scripted_commander(env.sim_map, tables=env.tables)
    sha = hashlib.sha256()
    for _ in range(5):
        reward = env.step(commander)
        orders = env.standing_orders()
        for name in ("group", "area", "route", "posture", "sync_with", "utility", "utility_area"):
            sha.update(np.asarray(getattr(orders, name), np.int64).tobytes())
        sha.update(np.round(np.asarray(orders.start_delay, np.float64), 4).tobytes())
        sha.update(np.asarray(env.move_areas(), np.int64).tobytes())
        sha.update(np.round(np.asarray(reward.attack, np.float64), 4).tobytes())
    return sha.hexdigest()


# The digest of the same run before the contract existed, worked out again once every bot moved through the motor,
# again once every bot fired bullets that hit by hit group, and again once the motor slowed side and back walking.
# It was pinned again when checkpoint lost its reinforcement waves and a capture began to bring back the dead.
SWITCH_OFF_DIGEST = "4797fc976a980ee9ff2c0ddb59faf617ee66aeffe04d6254d931beeacb61a8b0"


def test_with_the_contract_off_orders_goals_and_rewards_are_those_from_before_the_contract() -> None:
    assert _digest(CONFIG) == SWITCH_OFF_DIGEST
    assert _digest(CONFIG) == SWITCH_OFF_DIGEST


def test_a_learned_contract_commander_drives_a_contract_environment() -> None:
    from mapgen.sim.level2policy import CONTEXT, token_width  # noqa: PLC0415
    from mapgen.sim.level2stage import commander_of  # noqa: PLC0415

    env = Level2Env(_sim(), CONTRACT, 4)
    net = Net(width=8, heads=2, contract=True)
    masks = Masks(jnp.ones((1, SLOTS + 1), bool), jnp.ones((1, 9), bool))
    params = net.init(
        jax.random.key(0),
        jnp.zeros((1, 2, token_width(kit_stats=False, contract=True))),
        jnp.zeros((1, CONTEXT)),
        jnp.ones((1, 2), bool),
        masks,
    )
    commander = commander_of(net, params, env.tables, 10.0)
    env.step(commander)
    env.step(commander)
    standing = env.standing_orders()
    assert standing.goal_kind is not None
    assert (np.asarray(standing.posture) == POSTURE_NONE).all()
    assert set(np.unique(np.asarray(standing.urgency)).tolist()) <= {0.0, 0.5, 1.0}


def test_the_contract_heads_are_in_the_checkpoint_layout_only_with_the_switch_on() -> None:
    from mapgen.sim import fingerprint  # noqa: PLC0415

    off = fingerprint.level2_fingerprint(CONFIG)
    on = fingerprint.level2_fingerprint(CONTRACT)
    assert "heads" not in off["layout"]
    assert on["layout"]["heads"] == list(CONTRACT_HEAD_NAMES)
    assert fingerprint.compare(off, on).action == "retrain"


def test_the_contract_token_width_is_in_the_layout_and_an_older_width_reads_retrain() -> None:
    import copy  # noqa: PLC0415

    from mapgen.sim import fingerprint  # noqa: PLC0415
    from mapgen.sim.level2policy import TOKEN, token_width  # noqa: PLC0415

    on = fingerprint.level2_fingerprint(CONTRACT)
    assert on["layout"]["observation"]["token"] == token_width(kit_stats=False, contract=True)
    assert on["layout"]["observation"]["token"] > TOKEN
    assert fingerprint.level2_fingerprint(CONFIG)["layout"]["observation"]["token"] == TOKEN
    # The same contract checkpoint except for the old 7-wide token.
    older = copy.deepcopy(on)
    older["layout"]["observation"]["token"] = TOKEN
    verdict = fingerprint.compare(older, on)
    assert verdict.action == "retrain"
    assert fingerprint.compare(on, on).action == "ok"


def test_one_contract_training_step_logs_the_shares_of_its_decoded_orders(tmp_path: Path) -> None:
    import json  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    from mapgen.sim.curriculum_run import environments  # noqa: PLC0415
    from mapgen.sim.level2stage import LEVEL2, Level2Environment  # noqa: PLC0415
    from mapgen.sim.trainer import TrainConfig  # noqa: PLC0415

    hold = tmp_path / "holdout_copy" / "holdout_copy.bsp"
    hold.parent.mkdir()
    for suffix in (".bsp", ".nav", ".txt"):
        shutil.copy(BSP.with_suffix(suffix), hold.with_suffix(suffix))
    config = TrainConfig(
        curriculum="level2",
        level2_train_maps=(str(BSP),),
        level2_holdout_maps=(str(hold),),
        level2_attackers=3,
        level2_defenders=3,
        level2_rounds=2,
        level2_seconds=8.0,
        level2_contract=True,
        rollout_episodes=1,
        ppo_epochs=1,
        hidden=16,
    )
    run = tmp_path / "run"
    stage = environments(config, run)[LEVEL2[0].name]
    assert isinstance(stage, Level2Environment)
    seen: list[Any] = []
    update = stage._update

    def recording(params: Any, opt_state: Any, batch: Any) -> Any:
        seen.append(np.asarray(batch["actions"]))
        return update(params, opt_state, batch)

    stage._update = recording  # ty: ignore[invalid-assignment]
    stage.step(stage.start(None), 0)
    actions = seen[-1]
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    logged = next(r for r in reversed(rows) if r["phase"] == "ppo")
    tables = _env().tables
    orders = decode_orders(jnp.asarray(actions), tables, jnp.zeros(actions.shape[0], jnp.int32), contract=True)
    assert orders.goal_kind is not None
    sync = float(np.mean(np.asarray(orders.sync_with) >= 0))
    utility = float(np.mean(np.asarray(orders.utility) != UTILITY_NONE))
    groups = float(np.mean([len(set(row)) for row in np.asarray(orders.group).tolist()]))
    assert logged["sync_share"] == round(sync, 6)
    assert logged["utility_share"] == round(utility, 6)
    assert logged["groups_mean"] == round(groups, 6)
