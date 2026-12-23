"""The jitted event trackers, kill credit and killer log against the NumPy ones, on states built here."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from mapgen.sim import level1device as dev
from mapgen.sim.level1env import Level1Env
from tests.sim.host_trackers import EnemyEvents

GAMES, ROUNDS, AGENTS = 2, 3, 6
TEAM = np.array([0, 0, 0, 1, 1, 1])
OBSERVERS, TARGETS = np.array([0, 1, 2]), np.array([3, 4, 5])


def _stub(kills: Any, mates: Any, victims: Any, thrower: Any, *, killers: Any = None) -> Any:
    return SimpleNamespace(
        batch=SimpleNamespace(team=TEAM),
        _credit_counts=lambda: (kills, mates),
        _command_state=lambda: None if victims is None else (victims, thrower),
        config=SimpleNamespace(combat=True),
        killers=killers,
    )


def _ticks(seed: int, count: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        shape = (GAMES, ROUNDS, AGENTS)
        out.append(
            {
                "shots": rng.integers(0, 4, shape) * (rng.random(shape) < 0.5),
                "reloading": rng.random(shape) < 0.4,
                "hurt": rng.random(shape) < 0.4,
                "died": rng.random(shape) < 0.2,
                "sight": rng.random((GAMES, ROUNDS, 3, 3)) < 0.8,
                "positions": rng.random((GAMES, ROUNDS, AGENTS, 3)) * 4000.0,
                "covered": rng.random((GAMES, ROUNDS, 3, 3)) < 0.5,
                "reached": rng.random((GAMES, ROUNDS, AGENTS, AGENTS)) < 0.7,
            }
        )
    return out


def _run_both(seed: int, count: int = 40) -> tuple[list[EnemyEvents], Any, list[Any]]:
    host = [EnemyEvents(ROUNDS, OBSERVERS, TARGETS, seed + g, 1) for g in range(GAMES)]
    tracker = dev.new_tracker((GAMES, ROUNDS), 3, 3)
    readings = []
    for tick, t in enumerate(_ticks(seed, count), start=1):
        for g, events in enumerate(host):
            events.update(tick, **{k: v[g] for k, v in t.items()})
        draws = np.stack([dev.tracker_draws(seed + g, 1, tick, (ROUNDS, 3, 3)) for g in range(GAMES)])
        tracker = dev.update_tracker(tracker, tick, observers=OBSERVERS, targets=TARGETS, draws=draws, **t)
        readings.append(dev.reading(tracker, tick))
    return host, tracker, readings


def test_the_device_tracker_keeps_the_events_the_numpy_tracker_keeps() -> None:
    host, tracker, readings = _run_both(3)
    for g, events in enumerate(host):
        np.testing.assert_array_equal(np.asarray(tracker.at)[g], events.at)
        np.testing.assert_array_equal(np.asarray(tracker.rounds_in_burst)[g], events.rounds_in_burst)
        ago, known, count = events.reading(40)
        np.testing.assert_allclose(np.asarray(readings[-1][0])[g], ago, rtol=1e-6, atol=1e-4)
        np.testing.assert_array_equal(np.asarray(readings[-1][1])[g], known)
        np.testing.assert_allclose(np.asarray(readings[-1][2])[g], count, rtol=1e-6, atol=1e-4)
    assert (np.asarray(tracker.at) >= 0).any(axis=(0, 1, 2, 3)).all()


def test_the_device_tracker_repeats_byte_for_byte() -> None:
    first = np.asarray(_run_both(4)[1].at).tobytes()
    assert first == np.asarray(_run_both(4)[1].at).tobytes()
    assert first != np.asarray(_run_both(5)[1].at).tobytes()


def test_the_sight_and_the_deaths_match_the_host_reading() -> None:
    rng = np.random.default_rng(1)
    last = rng.integers(0, 4, (GAMES, ROUNDS, AGENTS, AGENTS))
    seen = np.asarray(dev.sight_now(last, OBSERVERS, TARGETS, 2))
    np.testing.assert_array_equal(seen, last[..., OBSERVERS, :][..., TARGETS] == 2)
    alive = rng.random((ROUNDS, AGENTS)) < 0.7
    health = rng.random((ROUNDS, AGENTS)) * 100
    respawns = rng.integers(0, 2, (ROUNDS, AGENTS))
    now_alive = alive & (rng.random(alive.shape) < 0.7)
    now_health = health - rng.random(alive.shape) * 10
    now_respawns = respawns + (rng.random(alive.shape) < 0.2)
    hurt, died = (
        np.asarray(x)
        for x in dev.deaths_and_hurt(
            alive,
            health_before=health,
            respawns_before=respawns,
            alive=now_alive,
            health=now_health,
            respawns=now_respawns,
        )
    )
    np.testing.assert_array_equal(hurt, alive & (now_health < health))
    np.testing.assert_array_equal(died, alive & (~now_alive | (now_respawns > respawns)))


def _blasts(seed: int) -> tuple[Any, ...]:
    rng = np.random.default_rng(seed)
    commands = 4
    victims = rng.random((ROUNDS, commands, AGENTS)) < 0.4
    thrower = rng.integers(0, AGENTS, (ROUNDS, commands))
    kills, mates = (rng.integers(0, 3, (ROUNDS, AGENTS)).astype(np.int64) for _ in range(2))
    return victims, thrower, kills, mates


def test_credit_for_gunfire_and_blasts_matches_the_env() -> None:
    for seed in range(20):
        victims, thrower, kills, mates = _blasts(seed)
        now_kills, now_mates = kills + seed % 3, mates + seed % 2
        credit = np.zeros((2, ROUNDS, AGENTS), np.int64)
        stub = _stub(now_kills, now_mates, victims, thrower)
        Level1Env._credit_tick(stub, credit, kills, mates)
        got = dev.credit_tick(
            np.zeros((2, ROUNDS, AGENTS), np.int32),
            kills=kills,
            mates=mates,
            now_kills=now_kills,
            now_mates=now_mates,
            victims=victims,
            thrower=thrower,
            team=TEAM,
        )
        np.testing.assert_array_equal(np.asarray(got), credit)
        assert credit.sum() > 0


def test_killers_match_the_env_including_the_last_command_winning() -> None:
    for seed in range(20):
        victims, thrower, _, _ = _blasts(seed)
        rng = np.random.default_rng(100 + seed)
        died = rng.random((ROUNDS, AGENTS)) < 0.6
        gun = rng.integers(-1, AGENTS, (ROUNDS, AGENTS))
        before = rng.integers(-1, AGENTS, (ROUNDS, AGENTS))
        stub = _stub(None, None, victims, thrower, killers=before.copy())
        stub.batch.hooks, stub.batch.hook_state = ["g"], [{"killer": gun}]
        stub._engagement = "g"
        Level1Env._log_killers(stub, died)
        got = dev.log_killers(before, died=died, gun_killer=gun, victims=victims, thrower=thrower, team=TEAM)
        np.testing.assert_array_equal(np.asarray(got), stub.killers)
