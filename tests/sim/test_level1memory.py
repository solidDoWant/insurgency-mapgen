"""The memory of level 1 on the device against the NumPy one of `Level1Env`, on random worlds."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import level1memory as memory
from mapgen.sim.level1device import tracker_draws
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Env, sample_episode
from mapgen.sim.settings import HABITS, Concealment, PositionNoise
from mapgen.sim.skillknobs import TeamSkills
from tests.sim.host_trackers import EnemyEvents
from tests.sim.memory_by_hand import MemoryByHand
from tests.sim.test_level1env import _config, _region_map, _tables

ROUNDS = 2  # as `_config` plays
SKILLS = TeamSkills(
    callout_chance=0.7,
    callout_delay=0.5,
    callout_jitter=0.3,
    mark_noise=80.0,
    mark_chance=0.8,
    map_period=2.0,
    map_look=0.4,
)


def _shake(env: Level1Env, rng: np.random.Generator) -> dict[str, Any]:
    """The next tick of `env`, with a random world: many live, most sightings go on for some ticks."""
    batch, state = env.batch, env.batch.state
    batch.tick += 1
    flat = np.asarray(state["alive"]).shape
    own = batch.hook_state[batch.hooks.index(env._memory)]
    before = np.asarray(own["last_tick"]) == batch.tick - 1
    sees = np.where(rng.random(before.shape) < 0.8, before, rng.random(before.shape) < 0.1)
    own["last_tick"] = np.where(sees, batch.tick, own["last_tick"]).astype(np.asarray(own["last_tick"]).dtype)
    state["alive"] = rng.random(flat) < 0.9
    state["positions"] = np.asarray(state["positions"] + rng.normal(0.0, 30.0, (*flat, 3)), np.float32)
    state["respawns"] = state["respawns"] + (rng.random(flat) < 0.03)
    env.death_counts += rng.random(flat) < 0.03
    return {
        "alive": state["alive"].copy(),
        "positions": state["positions"].copy(),
        "respawns": state["respawns"].copy(),
        "deaths": env.death_counts.copy(),
        "sees": np.asarray(own["last_tick"]) == batch.tick,
        "sees_mate": rng.random(before.shape) < 0.3,
        "held": np.asarray(env._guns_in_hand()),
        "sees_grenade": np.zeros(flat, bool),
        "habits": np.asarray(state["habits"]).copy(),
    }


def test_the_slowness_of_the_callers_changes_no_shape() -> None:
    def shapes(slowness: float) -> dict[str, Any]:
        habits = np.ones((4, len(HABITS)), np.float32)
        habits[:, HABITS.index("callout_delay")] = slowness
        kept = memory.setup(ROUNDS, 4, skills=SKILLS, seed=3, step=1, habits=habits)
        return {name: np.shape(value) for name, value in kept.items() if name.startswith("call.")}

    assert shapes(0.4) == shapes(1.0) == shapes(1.6)


def _unequal(seconds: float = 3.0, **kw: Any) -> Level1Env:
    """`_env` with habits that differ from bot to bot."""
    config = replace(_config(1, **kw), episode_seconds=seconds)
    episode = sample_episode(config, 3, 32)
    rng = np.random.default_rng(3)
    knobs = tuple(replace(k, **{h: float(rng.uniform(0.5, 1.5)) for h in HABITS}) for k in episode.knobs)
    return Level1Env(_region_map(), config, 3, explosive_tables=_tables(), episode=replace(episode, knobs=knobs))


def _kept(env: MemoryByHand) -> dict[str, Any]:
    """What the memory by hand holds, by the names of the device memory; the ring of looks as it is."""
    mates, glances, last = env._mates, env._glances, env._history[-1]
    return {
        "call.due": np.moveaxis(env._callouts, 0, 1),
        "call.look": np.moveaxis(env._called_look, 0, 1),
        "call.error": np.moveaxis(env._called_error, 0, 1),
        "told.tick": env._told_tick,
        "told.position": env._told_position,
        "mark.tick": env._marked_tick,
        "mark.position": env._marked_position,
        "mark.due": env._mark_due,
        "mark.last": env._last_mark,
        "mark.of": env._last_marked,
        "mates.place": mates.place,
        "mates.velocity": mates.velocity,
        "mates.error": mates.error,
        "mates.tick": mates.tick,
        "mates.in_sight": mates.in_sight,
        "mates.next_look": mates._next_look,
        "mates.looking": mates._looking,
        "glance.in_sight": glances.in_sight,
        "glance.held": glances.held,
        "glance.armour": glances.armour_shift,
        "glance.weapon": glances.weapon_shift,
        "last.sees": last.sees,
        "last.call": np.moveaxis(last.call, 0, 1),
    }


@pytest.mark.parametrize("noise", [None, PositionNoise()])
def test_the_memory_on_the_device_is_the_one_of_the_host(noise: PositionNoise | None) -> None:
    env = _unequal(team_skills=SKILLS, position_noise=noise)
    env.batch.one_program = False
    hand = MemoryByHand(env)
    hand.record()
    rng = np.random.default_rng(5)
    team, agents = np.asarray(env.batch.team), len(env.batch.team)
    rules = memory.Rules(team, hand._mates.on_map, SKILLS, noise, env.config.armour_misread, env.config.weapon_misread)
    record = jax.jit(
        jax.vmap(
            lambda m, w, d, *at: memory.record(rules, m, w, d, tick=at[0], arrives=at[1], arrives_of=at[2]),
            (0, 0, 0, None, None, None),
        )
    )
    # The host has seen the first world when it was built: the device begins with the same.
    mine = memory.setup(ROUNDS, agents, skills=SKILLS, seed=env.seed, step=1, habits=env._habits)
    first = hand._history[0]
    for name in ("tick", "alive", "positions", "sees", "deaths", "respawns"):
        mine[f"past.{name}"][:, 0] = getattr(first, name)
    mine["past.call"][:, 0] = np.moveaxis(first.call, 0, 1)
    changed: set[str] = set()
    for name, value in _kept(hand).items():
        if name in mine:
            mine[name] = np.asarray(value, mine[name].dtype)
    types = {k: (v.shape, v.dtype) for k, v in mine.items()}
    for _ in range(90):
        world = _shake(env, rng)
        hand.record(world["sees_mate"])
        tick, before = int(env.batch.tick), mine
        call = memory.arriving_call(tick)
        draws = memory.host_draws(env.seed, tick, ROUNDS, agents)
        mine = record(mine, memory.World(**world), draws, tick, call, memory.call_tick(call))
        assert {k: (v.shape, v.dtype) for k, v in mine.items()} == types
        newest = memory.snapshot(jax.tree.map(lambda x: x[0], mine), tick)
        got = {**mine, "last.sees": newest["sees"][None], "last.call": newest["call"][None]}
        for name, value in _kept(hand).items():
            have, want = np.asarray(got[name]), value[:1] if name.startswith("last.") else value
            if have.dtype.kind == "f":
                assert np.allclose(have, want, atol=0.02, rtol=1e-5), (tick, name)
            else:
                assert np.array_equal(have, want), (tick, name)
        changed |= {k for k in mine if not np.array_equal(np.asarray(mine[k]), np.asarray(before[k]))}
    # Every part was played.
    assert set(mine) - changed <= {"past.sees_grenade", "glance.held"}


def test_a_play_recalls_what_the_memory_by_hand_recalls() -> None:
    """Whole decisions with fights, deaths and callouts: what the players of both teams recall is what the NumPy memory
    beside the env gives. Ids, flags and ticks are equal; numbers differ by the rounding of 32 bits alone."""
    noise = PositionNoise(concealment=Concealment(foliage=((150.0, 0.0, 40.0, 60.0, 1.0),)))
    env = _unequal(
        20.0,
        team_skills=SKILLS,
        position_noise=noise,
        live_grenades=True,
        armour_classes=True,
        combat=True,
        kit_stats=True,
        opponents="shooting",
    )
    hand = MemoryByHand(env)
    hand.record(None, np.zeros(env.death_counts.shape, bool))
    worst: dict[str, float] = {}
    seen: set[str] = set()
    before: Any = None
    start, end, record = env._before_tick, env._notice, env._remember

    def tick_starts() -> Any:
        nonlocal before
        before = hand.before_tick()
        return start()

    def tick_ends(state: Any) -> Any:
        died = end(state)
        assert np.array_equal(hand.notice(before), died)
        if died.any():
            seen.add("death")
        return died

    def remember(tick: int, sees_mate: Any, sees_grenade: Any) -> None:
        record(tick, sees_mate, sees_grenade)
        hand.record(sees_mate, sees_grenade)

    for name, call in (("_before_tick", tick_starts), ("_notice", tick_ends), ("_remember", remember)):
        setattr(env, name, call)
    learners = np.flatnonzero(np.asarray(env.batch.team) == LEARNER_TEAM)
    others = np.flatnonzero(np.asarray(env.batch.team) != LEARNER_TEAM)
    for _ in range(160):
        if env.done:
            break
        env.step(None)
        for team, players, enemies in ((LEARNER_TEAM, learners, others), (OPPONENT_TEAM, others, learners)):
            got = {k: np.asarray(v) for k, v in env._remembered(team).items()}
            want = hand.recalled(team, players, enemies)
            for name, value in want.items():
                have = got[name]
                assert have.shape == value.shape, name
                if have.dtype.kind == "f":
                    worst[name] = max(worst.get(name, 0.0), float(np.abs(have - value).max(initial=0.0)))
                    assert np.allclose(have, value, atol=0.01, rtol=1e-4), (int(env.batch.tick), team, name)
                else:
                    assert np.array_equal(have, value), (int(env.batch.tick), team, name)
                if value.any():
                    seen.add(name)
    print("largest differences:", {k: f"{v:.2g}" for k, v in sorted(worst.items())})
    print("never set:", sorted(set(want) - seen))
    assert {"death", "ally_sees_enemy", "enemy_event_known", "enemy_known", "enemy_armour", "fed_alive"} <= seen


@pytest.mark.parametrize("team", [0, 1])
def test_the_events_on_the_device_are_those_of_the_host(team: int) -> None:
    rng = np.random.default_rng(7 + team)
    agents, observers, targets = 6, np.array([0, 1, 2]), np.array([3, 4, 5])
    habit = rng.uniform(0.4, 2.5, len(observers)).astype(np.float32)
    host = EnemyEvents(ROUNDS, observers, targets, 9, stream=team, notice=habit)
    mine = memory.events_setup(ROUNDS, team, len(observers), len(targets))
    step = jax.jit(lambda m, tick, seen: memory.noticed(m, team, tick, observers=observers, targets=targets, **seen))
    pair = (ROUNDS, len(observers), len(targets))
    for tick in range(1, 120):
        seen = {
            "shots": rng.integers(0, 3, (ROUNDS, agents)).astype(np.int32) * (rng.random((ROUNDS, agents)) < 0.3),
            "reloading": rng.random((ROUNDS, agents)) < 0.2,
            "hurt": rng.random((ROUNDS, agents)) < 0.3,
            "died": rng.random((ROUNDS, agents)) < 0.1,
            "sight": rng.random(pair) < 0.6,
            "positions": rng.uniform(-3000.0, 3000.0, (ROUNDS, agents, 3)).astype(np.float32),
            "covered": rng.random(pair) < 0.3,
            "reached": rng.random((ROUNDS, agents, agents)) < 0.8,
        }
        host.update(tick, **seen)
        draws = tracker_draws(host.seed, team, tick, pair).astype(np.float32)
        mine = step(mine, tick, {**seen, "draws": draws, "factor": habit})
        assert np.array_equal(mine[f"event.{team}.at"], host.at), tick
        assert np.array_equal(mine[f"event.{team}.rounds_in_burst"], host.rounds_in_burst), tick
    assert (host.at >= 0).any(axis=(0, 1, 2)).all()
