"""The compiled item memory of level 1 (`mapgen.sim.level1items`) against the rules as the host played them
(`tests.sim.items_by_hand`): over disturbed moments and over a play with deaths."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1heads, level1items
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.jaxbatch import as_held
from mapgen.sim.jaxdrops import FREE, GRENADE, ITEM
from mapgen.sim.level0order import PICKUP_DONE, PICKUP_NONE, PICKUP_NOT_FOUND
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1Env
from mapgen.sim.level1learned import action_with_heads
from tests.sim.items_by_hand import ByHand, Compiled
from tests.sim.test_level1_pickup_head import _logits
from tests.sim.test_level1env import _region_map, _tables

MOMENTS = 80
# Items of each round that the disturbances move about; few, so that bots see one again and lists stay full.
STIRRED = 14


def _env() -> Level1Env:
    stage = LEVEL1[1].stage
    config = Level1Config(
        stage=replace(stage, features=replace(stage.features, drops=True)),
        learners=3,
        opponents_count=3,
        rounds=2,
        episode_seconds=20.0,
        opponents="goals",
        contract=True,
        heads=True,
        area_rows=6,
        low_light=None,
    )
    return Level1Env(_region_map(), config, 3, explosive_tables=_tables())


def _beside(env: Level1Env) -> tuple[ByHand, Counter[str]]:
    """The host's memory, fed with the same ticks, decisions and reports as `env`'s own."""
    hand, seen = ByHand(env), Counter()
    feed, hold, report, set_action = env._feed_items, env._hold_pickups, env.report_pickup_status, env.set_action

    def fed(before: Any) -> None:
        was = {k: np.array(v) for k, v in before.items()}
        feed(before)
        hand.feed(was)

    def held(team: int, slot: Any, has_pickup: Any, point: Any) -> None:
        hold(team, slot, has_pickup, point)
        hand.hold(team, slot, has_pickup, point)
        seen["held"] += int(env.pickup_orders(team)[0].sum())

    def reported(status: Any, team: int = LEARNER_TEAM) -> None:
        status = np.array(status)
        seen["not found"] += int(((status == PICKUP_NOT_FOUND) & env.pickup_orders(team)[0]).sum())
        report(status, team)
        hand.report(team, status)

    def acted(action: Any, team: int = LEARNER_TEAM) -> None:
        hand.decide(team)
        set_action(action, team)

    env._feed_items, env._hold_pickups, env.report_pickup_status, env.set_action = fed, held, reported, acted
    return hand, seen


def _same(env: Level1Env, hand: ByHand, moment: int) -> Counter[str]:
    seen: Counter[str] = Counter()
    for team, players in hand.teams.items():
        memory, compiled = hand.memory[team], Compiled(env=env, team=team)
        for r, row in enumerate(compiled.slots):
            for i, mine in enumerate(row):
                theirs = memory.slots[r][i]
                at = (moment, team, r, i)
                assert len(mine) == len(theirs), at
                seen["full"] += len(mine) == level1items.SLOTS
                for a, b in zip(mine, theirs, strict=True):
                    exact = ("item", "kind", "gun", "grenade_kind", "count", "not_found")
                    assert [getattr(a, n) for n in exact] == [getattr(b, n) for n in exact], (
                        f"{at} {env.batch.state['positions'][r, players[i]]}\n{mine}\n{theirs}"
                    )
                    np.testing.assert_allclose(a.position, b.position, atol=1e-4, err_msg=str(at))
                    # 32 bits where the host had 64.
                    np.testing.assert_allclose([a.fill, a.seen_at], [b.fill, b.seen_at], atol=1e-5, err_msg=str(at))
        places = np.asarray(env.batch.state["positions"])[:, players]
        rows = env._item_reading(team, places)
        want = memory.rows(places, env.time, memory.seen_since(env.time - 0.05))
        for name in level1items.FIELDS:
            np.testing.assert_allclose(np.asarray(rows[name]), want[name], atol=1e-5, err_msg=f"{moment} {name}")
        has, point = env.pickup_orders(team)
        if team in hand.held:
            handles, spots = hand.held[team]
            assert has.tolist() == [[h is not None for h in row] for row in handles], (moment, team)
            np.testing.assert_allclose(point, spots, atol=1e-4)
    assert env.repeated_pickups == (hand.spots.orders, hand.spots.repeated), moment
    return seen


def _lie(env: Level1Env, rng: np.random.Generator) -> None:
    """Items appear, move, change and go around the players of each round."""
    own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    positions = np.asarray(env.batch.state["positions"])
    areas = np.asarray(env.batch.state["area_index"])
    leaves = {
        k: np.array(as_held(own, ITEM + k)) for k in ("kind", "pos", "gun", "rounds", "count", "grenade_kind", "area")
    }
    rounds, agents = areas.shape
    for r in range(rounds):
        for n in rng.choice(STIRRED, 5, replace=False):
            who = rng.integers(agents)
            kind = rng.choice([FREE, 1, GRENADE])
            # At an agent's feet (its own drop), near it, or far off.
            step = rng.choice([0.0, 40.0, 100.0, 300.0]) * rng.choice([-1.0, 1.0], 2)
            leaves["kind"][r, n] = kind
            # Off the exact diagonals: an item on the edge of the field of view is seen in 32 bits and not in 64.
            step = step + rng.uniform(-0.3, 0.3, 2) * (step != 0.0)
            leaves["pos"][r, n] = positions[r, who] + np.array([*step, 0.0])
            leaves["area"][r, n] = areas[r, who]
            leaves["gun"][r, n] = rng.integers(3)
            leaves["rounds"][r, n] = rng.integers(20)
            leaves["count"][r, n] = rng.integers(1, 4)
            leaves["grenade_kind"][r, n] = rng.integers(3)
    for name, value in leaves.items():
        own[ITEM + name] = jnp.asarray(value)


def _stir(env: Level1Env, rng: np.random.Generator) -> None:
    state = env.batch.state
    positions = np.array(state["positions"])
    moves = rng.choice([0.0, 0.0, 30.0, -30.0], positions[..., :2].shape)
    # Not as far along y as along x: a bot that leaves an item at its feet doesn't have it on an exact diagonal.
    positions[..., :2] += (moves * [1.0, 1.013]).astype(positions.dtype)
    state["positions"] = jnp.asarray(positions)
    shape = positions.shape[:2]
    state["alive"] = jnp.asarray(rng.random(shape) < 0.9)
    own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    if "gun_shots" in own:
        own["gun_shots"] = jnp.asarray(rng.choice([0, 0, 1, 3], shape).astype(np.int32))
    if "reloading" in state:
        state["reloading"] = jnp.asarray(rng.random(shape) < 0.05)


def _act(env: Level1Env, rng: np.random.Generator) -> None:
    """A decision that asks for a random slot's item, and level 0's answers to the orders held."""
    for team in (LEARNER_TEAM, OPPONENT_TEAM):
        has = env.pickup_orders(team)[0]
        if rng.random() < 0.5:
            status = rng.choice([PICKUP_NONE, PICKUP_NOT_FOUND, PICKUP_DONE], has.shape, p=[0.4, 0.5, 0.1])
            env.report_pickup_status(status.astype(np.int32), team)
        obs = env.observation(team)
        shape = np.asarray(obs.alive).shape
        choice = int(rng.integers(1, level1items.SLOTS + 1))
        action = action_with_heads(obs, jnp.zeros(shape, jnp.int32), _logits(shape, choice, env.config.urgency))
        env.set_action(action, team)


def _moments(env: Level1Env) -> tuple[ByHand, Counter[str]]:
    """`MOMENTS` disturbed moments, each a tick of drops and then a decision, compared after both."""
    hand, seen = _beside(env)
    rng = np.random.default_rng(7)
    for moment in range(MOMENTS):
        _stir(env, rng)
        before = env._world_items()
        _lie(env, rng)
        env.batch.tick += 1
        env._feed_items(before)
        seen.update(_same(env, hand, moment))
        _act(env, rng)
        seen.update(_same(env, hand, moment))
    return hand, seen


def test_the_compiled_memory_holds_what_the_host_rules_hold_over_disturbed_moments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(level1heads, "PICKUPS_PLAYED", True)
    env = _env()
    env.step(None)
    hand, seen = _moments(env)
    # The moments reached what the rules are about.
    assert seen["full"] > MOMENTS, seen
    assert seen["held"] > 20, seen
    assert seen["not found"] > 10, seen
    assert hand.drops_seen > 20
    assert hand.spots.repeated > 0, (hand.spots.orders, seen)


def test_a_play_with_deaths_leaves_the_same_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(level1heads, "PICKUPS_PLAYED", True)
    env = _env()
    hand, seen = _beside(env)
    rng = np.random.default_rng(11)
    moment = 0
    while not env.done:
        if moment % 12 == 5:
            alive = np.array(env.batch.state["alive"])
            health = np.array(env.batch.state["health"])
            for r in range(alive.shape[0]):
                living = np.flatnonzero(alive[r])
                if living.size > 1:
                    victim = rng.choice(living)
                    alive[r, victim], health[r, victim] = False, 0.0
            env.batch.state["alive"], env.batch.state["health"] = jnp.asarray(alive), jnp.asarray(health)
        _act(env, rng)
        env.step(None)
        seen.update(_same(env, hand, moment))
        moment += 1
    assert moment >= 60
    assert hand.drops_seen > 0, seen
    assert seen["held"] > 0, seen


@pytest.mark.parametrize("fault", ["a slot's distance", "a drop's fill"])
def test_a_planted_fault_shows(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    monkeypatch.setattr(level1heads, "PICKUPS_PLAYED", True)
    if fault == "a slot's distance":
        # Farthest first instead of nearest.
        real = level1items._worse
        monkeypatch.setattr(level1items, "_worse", lambda a, b: real({**a, "gap": -a["gap"]}, {**b, "gap": -b["gap"]}))
    else:
        real_fallen = level1items.fallen
        monkeypatch.setattr(
            level1items,
            "fallen",
            lambda *args, fired, **kw: real_fallen(*args, fired=fired * 0, **kw),
        )
    # The compiled functions hold the rules they were traced with.
    jax.clear_caches()
    try:
        env = _env()
        env.step(None)
        with pytest.raises(AssertionError):
            _moments(env)
    finally:
        jax.clear_caches()
