"""What level 2's bots report up under the level contract: the goal status and the utility status, delivered after
`report_delay` and lost with `report_drop` like the other reports."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, level2env
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import C4, GONE_OFF, SMOKE, ExplosiveFeatures
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.features import CurriculumStage
from mapgen.sim.level0tables import map_world
from mapgen.sim.level2env import (
    LEVEL2_STAGES,
    UTILITY_NONE,
    Level2Config,
    Level2Env,
    Orders,
    sample_episode,
)
from mapgen.sim.map import SimMap, SimObjective
from mapgen.sim.ordercontract import (
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_NONE,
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
from mapgen.sim.screen import load_sim_map
from tests.sim.test_world_sight import SIDE, _level2_map, _source

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
# One defender: the attackers outlive it, so a round goes on for longer than the utility deadline.
CONTRACT = Level2Config(stage=LEVEL2_STAGES[1], attackers=3, defenders=1, rounds=2)
SMOKE_ORDER = SMOKE + 1
# A nav area id that is not on the fixture map, so no nav path leads to it.
NOWHERE = 99999


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


@functools.cache
def _tables() -> ExplosiveTables:
    """The tables of the fixture map, with its last area out of reach of every throw: without walls a throw reaches all
    of this small map."""
    tables = explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    assert tables.landing is not None
    valid = tables.landing.valid.copy()
    valid[:, -1] = False
    throw = np.unpackbits(tables.throw, axis=1, count=len(valid))
    throw[:, -1] = 0
    return replace(tables, landing=tables.landing._replace(valid=valid), throw=np.packbits(throw, axis=1))


def _env(
    config: Level2Config = CONTRACT, *, delay: float = 0.0, drop: float = 0.0, seed: int = 4, sim: SimMap | None = None
) -> Level2Env:
    episode = sample_episode(config, seed)
    episode = replace(episode, knobs=replace(episode.knobs, report_delay=delay, report_drop=drop))
    throws = any(config.stage.features.explosives.enabled())
    return Level2Env(sim or _sim(), config, seed, episode=episode, explosive_tables=_tables() if throws else None)


def _orders(
    goal: list[list[int]], area: list[list[int]], utility: int = UTILITY_NONE, utility_area: int = -1
) -> Orders:
    """Contract orders for two rounds of three bots."""
    shape = (2, 3)
    return Orders(
        jnp.asarray([[0, 1, 2]] * 2, jnp.int32),
        jnp.asarray(area, jnp.int32),
        jnp.full(shape, -1, jnp.int32),
        jnp.zeros(shape, jnp.float32),
        jnp.full(shape, -1, jnp.int32),
        jnp.full(shape, utility, jnp.int32),
        jnp.full(shape, utility_area, jnp.int32),
        goal_kind=jnp.asarray(goal, jnp.int32),
        urgency=jnp.ones(shape, jnp.float32),
        watch_group=jnp.full(shape, -1, jnp.int32),
        watch_area=jnp.full(shape, -1, jnp.int32),
    )


def _goal_status(env: Level2Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.observation().goal_status)


def _utility_status(env: Level2Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.observation().utility_status)


def _neighbour(env: Level2Env, here: int) -> int:
    """The nearest other area to `here` by walking time, as an id."""
    return min(
        (a.id for a in env.sim_map.areas if a.id != here), key=lambda a: float(env._walk_to(a)[env._area_index[here]])
    )


def _first_done(env: Level2Env, ticks: int) -> list[float]:
    """The game times at which each round's first bot is first reported done, within `ticks` ticks."""
    seen: list[float] = [np.inf, np.inf]
    for _ in range(ticks):
        env.tick()
        status = _goal_status(env)
        for r in range(2):
            if status[r, 0] == GOAL_STATUS_DONE and not np.isfinite(seen[r]):
                seen[r] = env.time
    return seen


def test_move_take_leave_and_hold_report_their_status_and_none_before_an_order() -> None:
    env = _env()
    here = int(env.batch.area_ids[0, 0])
    other = _neighbour(env, here)
    assert (_goal_status(env) == GOAL_STATUS_NONE).all()
    # Round 0: move to and take the area the bots stand in (no defender there), and leave another area.
    # Round 1: hold where they stand, move elsewhere, no order.
    env.set_orders(
        _orders(
            [[GOAL_MOVE, GOAL_TAKE, GOAL_LEAVE], [GOAL_HOLD, GOAL_MOVE, GOAL_NONE]],
            [[here, here, other], [here, other, -1]],
        )
    )
    env.tick()
    status = _goal_status(env)
    assert status[0].tolist() == [GOAL_STATUS_DONE] * 3
    assert status[1].tolist() == [GOAL_STATUS_IN_PROGRESS, GOAL_STATUS_IN_PROGRESS, GOAL_STATUS_NONE]
    # A hold is never done, however long the bot holds.
    for _ in range(30):
        env.tick()
    assert _goal_status(env)[1, 0] == GOAL_STATUS_IN_PROGRESS


def test_a_take_is_done_only_in_the_area_with_no_enemy_the_bot_knows_of() -> None:
    env = _env(replace(CONTRACT, defenders=3))
    enemy_area = int(env.batch.area_ids[0, 3])
    env.set_orders(_orders([[GOAL_TAKE] * 3] * 2, [[enemy_area] * 3] * 2))
    # Bot 0 fights alone: a bot sees only what it looks at, and it would go on knowing of an enemy that a teammate shot
    # behind its back.
    alive = np.asarray(env.batch.state["alive"]).copy()
    alive[:, 1:3] = False
    env.batch.state["alive"] = alive
    # Where bot 0 of each round last saw each defender alive, -1 for one it never saw or saw die.
    known = np.full((2, 3), -1)
    contested = cleared = 0
    for _ in range(300):
        env.tick()
        status = _goal_status(env)
        alive_now = np.asarray(env.batch.state["alive"])
        seen = np.asarray(env.batch.sight)[:, 0, 3:]
        alive = np.asarray(env.batch.state["alive"])[:, 3:]
        areas = env.batch.area_ids
        known = np.where(seen, areas[:, 3:], known)
        known = np.where(seen & ~alive, -1, known)
        for r in range(2):
            in_x = areas[r, 0] == enemy_area
            knows_enemy_in_x = bool((known[r] == enemy_area).any())
            if in_x and knows_enemy_in_x:
                contested += 1
                assert status[r, 0] == GOAL_STATUS_IN_PROGRESS
            elif in_x:
                cleared += 1
                assert status[r, 0] == GOAL_STATUS_DONE
            else:
                assert status[r, 0] == GOAL_STATUS_IN_PROGRESS
        # Enemies block each other, so bot 0 would not walk into the defenders' area while they stand in it. The test
        # keeps it in that area, where it sees them and fights them, and keeps it alive until the last one has died.
        into = np.zeros((2, 6), bool)
        into[:, 0] = alive_now[:, 0]
        env.batch.place(into, np.full((2, 6), enemy_area))
        health = np.asarray(env.batch.state["health"]).copy()
        health[into] = 1e6
        env.batch.state["health"] = health
    # The rounds saw both cases: the take in the area while the bot knew of a defender there, and after.
    assert contested > 0
    assert cleared > 0


def test_a_take_is_done_with_a_living_enemy_in_the_area_that_the_bot_has_not_seen() -> None:
    # A wall splits area 0. In both rounds the attackers stand on one side of it and the defender on the other.
    source = _source((-SIDE, -8.0, 0.0, SIDE, 8.0, 200.0))
    assert source.mesh is not None
    strip = _level2_map(source)
    objective = SimObjective("capture_zone", strip.areas[-1].center, (strip.areas[-1].id,))
    strip = replace(strip, stages=(replace(strip.stages[0], objective=objective),))
    env = _env(sim=map_world(strip, source.mesh))
    here = 0
    env.batch.place(np.ones((2, 4), bool), np.full((2, 4), here))
    places = np.asarray(env.batch.state["positions"]).copy()
    places[:, :, :2] = [(-55.0, -40.0), (-35.0, -40.0), (-10.0, -40.0), (-10.0, 40.0)]
    env.batch.state["positions"] = places
    env.set_orders(_orders([[GOAL_TAKE] * 3] * 2, [[here] * 3] * 2))
    for _ in range(5):
        env.tick()
        assert np.asarray(env.batch.state["alive"])[:, 3].all()
        assert (env.batch.area_ids == here).all()
        assert not np.asarray(env.batch.sight)[:, :3, 3].any()
        assert (_goal_status(env)[:, 0] == GOAL_STATUS_DONE).all()


def test_a_take_is_done_in_the_area_where_the_bot_saw_its_enemy_die() -> None:
    env = _env()
    # Bot 0 outlives the fight. Play until it sees the defender in the tick it dies.
    health = np.asarray(env.batch.state["health"]).copy()
    health[:, 0] = 1e6
    env.batch.state["health"] = health
    for _ in range(300):
        env.tick()
        seen_dying = np.asarray(env.batch.sight)[:, 0, 3] & ~np.asarray(env.batch.state["alive"])[:, 3]
        if seen_dying.any():
            break
    assert seen_dying.any()
    r = int(np.flatnonzero(seen_dying)[0])
    died_in = int(env.batch.area_ids[r, 3])
    env.set_orders(_orders([[GOAL_TAKE] * 3] * 2, [[died_in] * 3] * 2))
    for _ in range(300):
        env.tick()
        if env.batch.area_ids[r, 0] == died_in:
            break
    assert env.batch.area_ids[r, 0] == died_in
    # No new life of the defender has been seen since.
    assert not np.asarray(env.batch.sight)[r, 0, 3]
    assert _goal_status(env)[r, 0] == GOAL_STATUS_DONE


def test_the_goal_status_reaches_the_commander_after_exactly_the_report_delay() -> None:
    now, late = _env(), _env(delay=2.0)
    here = int(now.batch.area_ids[0, 0])
    other = _neighbour(now, here)
    orders = _orders([[GOAL_MOVE] * 3, [GOAL_MOVE] * 3], [[other] * 3, [other] * 3])
    for env in (now, late):
        env.set_orders(orders)
    # The move is first in progress, then done once the bot walks into the area.
    now.tick()
    assert (_goal_status(now)[:, 0] == GOAL_STATUS_IN_PROGRESS).all()
    done_at = _first_done(now, 120)
    assert np.isfinite(done_at).all()
    late_done = _first_done(late, 150)
    assert np.allclose(np.asarray(late_done), np.asarray(done_at) + 2.0, atol=1e-4)


def test_an_order_to_an_area_with_no_nav_path_reports_blocked_until_another_order() -> None:
    env = _env()
    here = int(env.batch.area_ids[0, 0])
    env.set_orders(_orders([[GOAL_MOVE] * 3, [GOAL_MOVE] * 3], [[NOWHERE] * 3, [here] * 3]))
    # The mark stays on every tick until another order. The bots keep to the area for these ticks: after that the
    # motor walks them on past the centre of a one-area order.
    for _ in range(10):
        env.tick()
        status = _goal_status(env)
        assert (status[0] == GOAL_STATUS_BLOCKED).all()
        assert (status[1] == GOAL_STATUS_DONE).all()
    env.set_orders(_orders([[GOAL_HOLD] * 3, [GOAL_MOVE] * 3], [[here] * 3, [here] * 3]))
    env.tick()
    assert (_goal_status(env)[0] == GOAL_STATUS_IN_PROGRESS).all()


def test_a_lost_status_report_leaves_the_commander_with_the_older_one() -> None:
    env = _env(drop=1.0)
    here = int(env.batch.area_ids[0, 0])
    env.set_orders(_orders([[GOAL_MOVE] * 3, [GOAL_MOVE] * 3], [[here] * 3, [here] * 3]))
    env.tick()
    assert (_goal_status(env) == GOAL_STATUS_NONE).all()


def _explosive_config(kit: tuple[tuple[str, int], ...]) -> Level2Config:
    stage = CurriculumStage(
        "test", replace(LEVEL2_STAGES[1].features, explosives=ExplosiveFeatures(frag=True, smoke=True))
    )
    return replace(CONTRACT, stage=stage, kit=kit)


def _throwable(env: Level2Env, reach: bool) -> int:
    """An area every attacker's throw reaches (`reach`), or one none reaches, as an id."""
    ids = [a.id for a in env.sim_map.areas]
    here = [ids.index(int(a)) for a in env.batch.area_ids[0, :3]]
    for i, area in enumerate(ids):
        if all(_tables().throw_reaches(h, i) == reach for h in here):
            return area
    raise AssertionError("no such area on the fixture map")


def _clear_the_throws(env: Level2Env) -> None:
    """No player is in the way of a throw, which would fly off them (`mapgen.sim.directhit`): the attackers stand side
    by side in their area, and the enemy, who walks into the line, is dead."""
    places = np.asarray(env.batch.state["positions"]).copy()
    places[:, :3, 0] = -448.0
    places[:, :3, 1] = (-72.0, 0.0, 72.0)
    env.batch.state["positions"] = places
    alive = np.asarray(env.batch.state["alive"]).copy()
    alive[:, 3] = False
    env.batch.state["alive"] = alive


def _hold_with_utility(env: Level2Env, area: int) -> Orders:
    here = int(env.batch.area_ids[0, 0])
    return _orders([[GOAL_HOLD] * 3] * 2, [[here] * 3] * 2, SMOKE_ORDER, area)


def test_a_utility_order_is_pending_then_done_when_the_item_lands_in_the_ordered_area() -> None:
    env = _env(_explosive_config((("frag", 1), ("smoke", 1))))
    assert (_utility_status(env) == UTILITY_STATUS_NONE).all()
    _clear_the_throws(env)
    env.set_orders(_hold_with_utility(env, _throwable(env, reach=True)))
    env.tick()
    assert (_utility_status(env) == UTILITY_STATUS_PENDING).all()
    for _ in range(int(UTILITY_DEADLINE / TICK) - 2):
        env.tick()
    assert (_utility_status(env) == UTILITY_STATUS_DONE).all()


@pytest.mark.parametrize("kind", [C4, SMOKE])
def test_the_explosives_learn_which_area_a_charge_order_names(kind: int) -> None:
    """What the blast of a charge is judged by (`JaxExplosives._order_near`): the ordered area of the owner's side."""
    stage = CurriculumStage(
        "test", replace(LEVEL2_STAGES[1].features, explosives=ExplosiveFeatures(smoke=True, c4=True))
    )
    env = _env(replace(CONTRACT, stage=stage, kit=(("c4", 1), ("smoke", 1))))
    here = int(env.batch.area_ids[0, 0])
    area = _throwable(env, reach=False)
    env.set_orders(_orders([[GOAL_HOLD] * 3] * 2, [[here] * 3] * 2, kind + 1, area))
    env.tick()
    (wanted,) = [np.asarray(o["charge_order"]) for o in env.batch.hook_state if "charge_order" in o]
    assert wanted.tolist() == [[area if kind == C4 else -1] * 3 + [-1]] * 2


def test_a_utility_order_fails_when_the_bot_holds_no_such_item() -> None:
    env = _env(_explosive_config((("frag", 1),)))
    env.set_orders(_hold_with_utility(env, _throwable(env, reach=True)))
    env.tick()
    assert (_utility_status(env) == UTILITY_STATUS_FAILED).all()


def test_a_utility_order_whose_item_never_lands_in_the_area_fails_at_the_deadline() -> None:
    env = _env(_explosive_config((("frag", 1), ("smoke", 1))))
    env.set_orders(_hold_with_utility(env, _throwable(env, reach=False)))
    deadline = round(UTILITY_DEADLINE / TICK)
    for _ in range(deadline - 1):
        env.tick()
        assert (_utility_status(env) == UTILITY_STATUS_PENDING).all()
    env.tick()
    assert (_utility_status(env) == UTILITY_STATUS_FAILED).all()


def test_a_saved_and_loaded_round_keeps_its_statuses_and_their_delay() -> None:
    env = _env(delay=1.0)
    here = int(env.batch.area_ids[0, 0])
    env.set_orders(_orders([[GOAL_MOVE] * 3, [GOAL_MOVE] * 3], [[NOWHERE] * 3, [here] * 3]))
    for _ in range(5):
        env.tick()
    copy = Level2Env.from_state(_sim(), CONTRACT, env.save(), episode=env.episode)
    for _ in range(8):
        env.tick()
        copy.tick()
        assert _goal_status(copy).tolist() == _goal_status(env).tolist()
    assert (_goal_status(copy)[0] == GOAL_STATUS_BLOCKED).all()
    assert (_goal_status(copy)[1] == GOAL_STATUS_DONE).all()


def test_an_item_that_goes_off_outside_the_ordered_area_does_not_do_the_order() -> None:
    env = _env(_explosive_config((("frag", 1), ("smoke", 2))))
    _clear_the_throws(env)
    env.set_orders(_hold_with_utility(env, _throwable(env, reach=True)))
    slots = np.asarray(env.batch.hook_state[1]["command_state"]).shape[1] - 4 + np.arange(3)
    for _ in range(20):
        env.tick()
        if (np.asarray(env.batch.hook_state[1]["command_state"])[:, slots] >= 0).all():
            break
    # The first smoke is on its way to the first area. A new order now names an area no throw reaches, so only
    # that first smoke can go off, outside the new order's area.
    env.set_orders(_hold_with_utility(env, _throwable(env, reach=False)))
    for _ in range(round(UTILITY_DEADLINE / TICK) - 1):
        env.tick()
        assert (_utility_status(env) == UTILITY_STATUS_PENDING).all()
    went_off = np.asarray(env.batch.hook_state[1]["command_state"])[:, slots]
    assert (went_off == GONE_OFF).all()


def test_an_item_that_flies_off_an_enemy_into_another_area_does_not_do_the_order() -> None:
    env = _env(_explosive_config((("frag", 1), ("smoke", 1))))
    _clear_the_throws(env)
    area = _throwable(env, reach=True)
    env.set_orders(_hold_with_utility(env, area))
    env.tick()
    slots = np.asarray(env.batch.hook_state[1]["command_state"]).shape[1] - 4 + np.arange(3)
    release = np.asarray(env.batch.hook_state[1]["land_release"])[:, slots]
    while int(env.batch.tick) < release.min() - 1:
        env.tick()
    # Just before the release an enemy who outlives the round stands half-way in the line of the second bot alone.
    state = env.batch.state
    for name, value in (("alive", True), ("positions", (-300.0, 0.0, 0.0))):
        rows = np.asarray(state[name]).copy()
        rows[:, 3] = value
        state[name] = rows
    state["health"] = np.full_like(np.asarray(state["health"]), 10000.0)
    while int(env.batch.tick) <= round(UTILITY_DEADLINE / TICK):
        env.tick()
    own = env.batch.hook_state[1]
    assert (np.asarray(own["command_state"])[:, slots] == GONE_OFF).all()
    ids = np.asarray([a.id for a in env.sim_map.areas])
    there = ids[np.asarray(own["command_target"])[:, slots]] == area
    assert there.tolist() == [[True, False, True]] * 2
    assert _utility_status(env).tolist() == np.where(there, UTILITY_STATUS_DONE, UTILITY_STATUS_FAILED).tolist()


@pytest.mark.parametrize("ticks_short", [0, 1])
def test_an_item_that_goes_off_after_the_deadline_between_snapshots_does_not_do_the_order(
    ticks_short: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ordered() -> tuple[Level2Env, np.ndarray[Any, Any]]:
        env = _env(_explosive_config((("frag", 1), ("smoke", 1))))
        _clear_the_throws(env)
        env.set_orders(_hold_with_utility(env, _throwable(env, reach=True)))
        env.tick()
        slots = np.asarray(env.batch.hook_state[1]["command_state"]).shape[1] - 4 + np.arange(3)
        return env, slots

    probe, slots = ordered()
    for _ in range(round(UTILITY_DEADLINE / TICK)):
        probe.tick()
    assert (np.asarray(probe.batch.hook_state[1]["command_state"])[:, slots] == GONE_OFF).all()
    since = probe.side_state("attack", "utility_since")
    took = np.asarray(probe.batch.hook_state[1]["blast_tick"])[:, slots] - since
    # The deadline is a starting value; setting it to the latest landing tick, or one tick less, tests the boundary.
    deadline = int(took.max()) - ticks_short
    monkeypatch.setattr(level2env, "UTILITY_DEADLINE", deadline * TICK)
    env, _ = ordered()
    # Every item goes off with no snapshot in between: only its own blast tick tells whether it was in time.
    for _ in range(int(took.max())):
        env.batch.step()
    env._snapshot()
    status = env.side_state("attack", "utility_status")
    expected = np.where(took <= deadline, UTILITY_STATUS_DONE, UTILITY_STATUS_FAILED)
    assert status.tolist() == expected.tolist()
    assert (status == UTILITY_STATUS_FAILED).any() == bool(ticks_short)
