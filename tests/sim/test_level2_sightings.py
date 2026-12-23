"""Sighting events under the level contract: a bot's sighting reaches its commander a report delay later as a
known-enemy token, whatever happens to the bot after it, and the switch off leaves the latch and every output as
they were."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import level2reports
from mapgen.sim.level2env import (
    KNOB_NAMES,
    LEVEL2_STAGES,
    CommanderKnobs,
    CommanderObs,
    Level2Config,
    Level2Env,
    Orders,
    scripted_commander,
)
from mapgen.sim.map import SimMap
from mapgen.sim.screen import load_sim_map
from mapgen.sim.sightings import KNOWN_ENEMY_MAX_AGE, KNOWN_ENEMY_SLOTS

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
CONFIG = Level2Config(stage=LEVEL2_STAGES[1], attackers=6, defenders=1, rounds=1)
SEED = 4


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


def _env(config: Level2Config = CONFIG, **knobs: float) -> Level2Env:
    base = CommanderKnobs()
    ranges = {name: (getattr(base, name),) * 2 for name in KNOB_NAMES}
    ranges.update({name: (value, value) for name, value in knobs.items()})
    return Level2Env(_sim(), replace(config, knob_ranges=ranges), SEED)


def _commander(env: Level2Env) -> Any:
    return scripted_commander(env.sim_map, tables=env.tables)


def _decide(env: Level2Env, seen: list[CommanderObs]) -> None:
    """One decision of the attackers' commander, as `Level2Env.step` takes it, keeping the observation."""
    play = _commander(env)

    def commander(obs: CommanderObs) -> Orders:
        seen.append(obs)
        orders: Orders = play(obs)
        return orders

    env._ask("attack", commander)
    env._decisions += 1


def _kill(env: Level2Env, agent: int) -> None:
    alive = np.array(env.batch.state["alive"])
    alive[0, agent] = False
    env.batch.state["alive"] = alive


def _first_sighting(env: Level2Env, seen: list[CommanderObs], seconds: float = 60.0) -> tuple[float, int, int]:
    """Play decisions and ticks until an attacker sees a defender at a tick between two decisions; the time, the
    attacker's index among the attackers and the defender's index among the defenders."""
    attackers = np.flatnonzero(env.batch.team == env.attack_team)
    defenders = np.flatnonzero(env.batch.team != env.attack_team)
    last = np.zeros((len(attackers), len(defenders)), bool)
    while env.time < seconds and not env.done:
        if env.time + 1e-6 >= env._sides["attack"].next_replan:
            _decide(env, seen)
        env.tick()
        sight = np.asarray(env.batch.state["sight"])[0][np.ix_(attackers, defenders)]
        new, last = sight & ~last, sight
        off_decision = abs(env.time - round(env.time)) > 0.05
        if new.any() and off_decision:
            a, e = (int(i) for i in np.argwhere(new)[0])
            return env.time, a, e
    raise AssertionError("no attacker saw a defender")


def _play_until(env: Level2Env, until: float, seen: list[CommanderObs], dead: tuple[float, int] | None = None) -> None:
    """Decide and tick until the first decision at or after `until`; `dead` kills (time, agent) on the way."""
    while True:
        assert not env.done, "the round ended before the decision"
        if env.time + 1e-6 >= env._sides["attack"].next_replan:
            _decide(env, seen)
            if env.time + 1e-6 >= until:
                return
        if dead is not None and env.time + 1e-6 >= dead[0]:
            _kill(env, dead[1])
            dead = None
        env.tick()


def _tokens(obs: CommanderObs) -> list[tuple[int, tuple[float, ...], float]]:
    known = np.asarray(obs.known_enemy)[0]
    reporter = np.asarray(obs.known_enemy_reporter)[0]
    position = np.asarray(obs.known_enemy_position)[0]
    age = np.asarray(obs.known_enemy_age)[0]
    return [(int(reporter[k]), tuple(position[k].tolist()), float(age[k])) for k in np.flatnonzero(known)]


def test_a_sighting_reaches_the_commander_a_report_delay_later_after_the_reporter_died() -> None:
    env = _env(report_delay=2.0, report_drop=0.0)
    seen: list[CommanderObs] = []
    t0, a, e = _first_sighting(env, seen)
    defender = int(np.flatnonzero(env.batch.team != env.attack_team)[e])
    where = tuple(np.asarray(env.batch.state["positions"])[0, defender].tolist())
    attacker = int(np.flatnonzero(env.batch.team == env.attack_team)[a])
    lives = int(np.asarray(env.batch.state["respawns"])[0, attacker])
    seen.clear()
    _play_until(env, t0 + 2.0, seen, dead=(t0 + 0.5, attacker))
    # The reporter died: it is dead now, or a respawn wave brought it back.
    died = not bool(np.asarray(env.batch.state["alive"])[0, attacker])
    assert died or int(np.asarray(env.batch.state["respawns"])[0, attacker]) > lives
    *before, at = seen
    # Before the delay has passed the sighting is not known.
    assert not any(t[0] == a and t[1] == pytest.approx(where) for obs in before for t in _tokens(obs))
    hits = [t for t in _tokens(at) if t[0] == a and t[1] == pytest.approx(where)]
    assert hits, "the sighting did not reach the commander"
    ages = [h[2] for h in hits]
    assert float(at.time[0]) - t0 == pytest.approx(max(ages), abs=1e-4)
    assert 2.0 - 1e-4 <= max(ages) < 2.0 + 1.0
    assert bool(np.asarray(at.sees_enemy)[0, a])


def test_with_a_report_loss_of_one_no_sighting_arrives() -> None:
    lost, open_ = _env(report_drop=1.0), _env(report_drop=0.0)
    for env in (lost, open_):
        env.play(_commander(env), seconds=30.0)
    sees = [np.asarray(env.observation().sees_enemy) for env in (lost, open_)]
    tokens = [np.asarray(env.observation().known_enemy) for env in (lost, open_)]
    assert tokens[1].any(), "the run must have sightings to lose"
    assert not tokens[0].any()
    assert not sees[0].any()
    assert np.asarray(lost.observation().known_enemy).shape == (1, KNOWN_ENEMY_SLOTS)


def test_a_sighting_that_starts_and_ends_between_two_decisions_is_delivered() -> None:
    env = _env(report_delay=0.0, report_drop=0.0)
    seen: list[CommanderObs] = []
    t0, a, e = _first_sighting(env, seen)
    defender = int(np.flatnonzero(env.batch.team != env.attack_team)[e])
    # The enemy dies at the next tick, so the sighting ends before the next decision.
    _kill(env, defender)
    env.tick()
    assert not np.asarray(env.batch.state["sight"])[0, :, defender].any()
    seen.clear()
    _play_until(env, t0, seen)
    obs = seen[-1]
    assert float(obs.time[0]) > t0
    assert bool(np.asarray(obs.sees_enemy)[0, a])
    # The token is the sighting of t0 itself, not a later one.
    age = float(obs.time[0]) - t0
    assert any(t[0] == a and t[2] == pytest.approx(age, abs=1e-4) for t in _tokens(obs))


def test_sees_enemy_marks_only_sightings_delivered_since_the_last_decision() -> None:
    env = _env(report_delay=0.0, report_drop=0.0)
    seen: list[CommanderObs] = []
    _t0, a, _e = _first_sighting(env, seen)
    # A dead reporter queues nothing more.
    _kill(env, int(np.flatnonzero(env.batch.team == env.attack_team)[a]))
    seen.clear()
    _play_until(env, env.time + 1.5, seen)
    first, *later = seen
    assert bool(np.asarray(first.sees_enemy)[0, a])
    assert later
    assert not any(bool(np.asarray(obs.sees_enemy)[0, a]) for obs in later)
    # The token stays: longer memory is the tokens' job.
    assert any(t[0] == a for t in _tokens(later[-1]))


def test_the_queue_survives_a_save_and_load() -> None:
    env = _env(report_delay=2.0)
    env.play(_commander(env), seconds=20.0)
    saved = env.save()
    other = _env(report_delay=2.0)
    other.load(saved)
    for a, b in ((env, other),):
        a.play(_commander(a), seconds=3.0)
        b.play(_commander(b), seconds=3.0)
        for name in ("known_enemy", "known_enemy_reporter", "known_enemy_position", "known_enemy_age", "sees_enemy"):
            assert (
                np.asarray(getattr(a.observation(), name)).tobytes()
                == np.asarray(getattr(b.observation(), name)).tobytes()
            )


def _reference(
    seen: np.ndarray[Any, Any], places: np.ndarray[Any, Any], lost: np.ndarray[Any, Any]
) -> list[tuple[int, int, list[float]]]:
    """The events that got through, oldest first: (tick, bot, place), with `seen` ticks x bots x enemies."""
    events, number = [], 0
    for tick, now in enumerate(seen):
        for bot, enemy in np.argwhere(now & ~(seen[tick - 1] if tick else np.zeros_like(now))):
            if not lost[number]:
                events.append((tick, int(bot), places[tick, enemy].tolist()))
            number += 1
    return events


@pytest.mark.parametrize("chance", [0.05, 0.5])
def test_the_newest_events_that_got_through_are_kept_newest_first(chance: float) -> None:
    rng = np.random.default_rng(3)
    ticks, bots, enemies = 40, 4, 9
    seen, lost = rng.random((ticks, bots, enemies)) < chance, rng.random(4096) < 0.3
    places = rng.uniform(-900.0, 900.0, (ticks, enemies, 3)).astype(np.float32)
    state = {
        "seen": np.zeros((bots, enemies), bool),
        "events": np.int32(0),
        "event_tick": np.full(bots, -1, np.int32),
        "token_tick": np.full(KNOWN_ENEMY_SLOTS, -1, np.int32),
        "token_who": np.zeros(KNOWN_ENEMY_SLOTS, np.int32),
        "token_place": np.zeros((KNOWN_ENEMY_SLOTS, 3), np.float32),
    }
    step = jax.jit(level2reports._sightings)
    most = 0
    for tick in range(ticks):
        state = step(lost, state, seen[tick], places[tick], tick)
        events = _reference(seen[: tick + 1], places, lost)
        newest = events[::-1][:KNOWN_ENEMY_SLOTS]
        most = max(most, sum(event[0] == tick for event in events))
        assert np.asarray(state["token_tick"]).tolist() == [e[0] for e in newest] + [-1] * (16 - len(newest))
        assert np.asarray(state["token_who"])[: len(newest)].tolist() == [e[1] for e in newest]
        assert np.asarray(state["token_place"])[: len(newest)].tolist() == [e[2] for e in newest]
        last = [max((e[0] for e in events if e[1] == bot), default=-1) for bot in range(bots)]
        assert np.asarray(state["event_tick"]).tolist() == last
    # With many sightings one tick alone brings more than there is room for a commander to see.
    assert KNOWN_ENEMY_SLOTS == 16
    assert (most > 8) == (chance == 0.5)


@pytest.mark.parametrize(("history", "last"), [(30.0, 300), (5.0, 50)])
def test_an_event_leaves_the_tokens_once_it_is_older_than_the_maximum_age(history: float, last: int) -> None:
    env = _env(report_delay=0.0, history=history)
    own = env.batch.hook_state[env._memory]
    own[f"report.{env.attack_team}.token_tick"] = np.zeros_like(own[f"report.{env.attack_team}.token_tick"])
    assert KNOWN_ENEMY_MAX_AGE == 30.0
    for tick, known in ((last, True), (last + 1, False)):
        env.batch.tick = tick
        found = env.memory.delivered(env.batch, env.attack_team, 0)
        assert np.asarray(found.known_enemy).all() == known
        assert np.asarray(found.known_enemy).any() == known
        assert np.asarray(found.known_enemy_age).max() == (history if known else 0.0)
