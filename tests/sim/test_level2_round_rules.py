"""Level 2's own environment plays the round rules with the numbers that puppets measured in the running game."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim import level2env
from mapgen.sim.constants import TICK
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env
from mapgen.sim.settings import GameSettings
from tests.sim.test_checkpoint import GOLDEN
from tests.sim.test_level2env import _sim

SIZE = 3
ALONE = np.array([[True] + [False] * (2 * SIZE - 1)])
DEFENDERS = slice(SIZE, 2 * SIZE)


def _env(stage: int, monkeypatch: pytest.MonkeyPatch, **settings: Any) -> Level2Env:
    """The stage with the server's own settings (and `settings`), and its first attacker in the first zone. Everyone
    else is dead."""

    def servers_own(seed: int, base: GameSettings) -> GameSettings:
        return replace(base, **settings)

    monkeypatch.setattr(level2env, "sample_settings", servers_own)
    env = Level2Env(_sim(), Level2Config(stage=LEVEL2_STAGES[stage], attackers=SIZE, defenders=SIZE, rounds=1), 1)
    objective = env.sim_map.stages[0].objective
    assert objective is not None
    env.batch.place(ALONE, np.full(ALONE.shape, objective.nav_areas[0]))
    env.batch.state["alive"] = ALONE.copy()
    return env


def _set_health(env: Level2Env, health: float) -> None:
    left = np.array(env.batch.state["health"])
    left[0, 0] = health
    env.batch.state["health"] = left


def _seconds_until(env: Level2Env, name: str, value: int, most: float) -> float:
    """Ticks until the state `name` of the round is `value`, in game seconds."""
    for tick in range(1, round(most / TICK) + 1):
        env.tick()
        if int(np.asarray(env.batch.state[name])[0]) == value:
            return tick * TICK
    pytest.fail(f"{name} is not {value} after {most} s")


def test_one_attacker_takes_a_point_as_in_the_game(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _env(2, monkeypatch)
    _set_health(env, 40.0)
    before = np.array(env.batch.state["respawns"])
    env.tick()
    assert int((np.asarray(env.batch.state["respawns"]) - before).sum()) == GOLDEN["respawn.spawns_before_capture"]
    assert TICK + _seconds_until(env, "stage", 1, 40.0) == pytest.approx(GOLDEN["solo.captured"], abs=0.2)
    # The capture brings back the dead of both teams, each once, and heals half of what the attacker had lost.
    came_back = np.asarray(env.batch.state["respawns"]) - before
    assert came_back.tolist() == [[0] + [1] * (2 * SIZE - 1)]
    assert np.asarray(env.batch.state["alive"]).all()
    assert float(np.asarray(env.batch.state["health"])[0, 0]) == GOLDEN["heal.health_after"]


def test_a_counterattack_sends_its_wave_and_ends_as_in_the_game(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _env(4, monkeypatch, counterattack_always=True)
    env.batch.hook_state[env.batch.hooks.index(env.rules)]["progress"] = np.full(1, 0.9999, np.float32)
    _seconds_until(env, "counterattack", 1, 1.0)
    # Nobody comes back at the capture: the defenders wait for the wave, the attackers for the end.
    assert np.asarray(env.batch.state["alive"]).tolist() == ALONE.tolist()
    waited = 0
    while not np.asarray(env.batch.state["alive"])[0, DEFENDERS].any():
        _set_health(env, 100.0)
        env.tick()
        waited += 1
        assert waited * TICK < 20.0, "no wave came"
    assert waited * TICK == pytest.approx(GOLDEN["counter_held.wave"], abs=0.2)
    # One of three attackers is alive, so the wave is 3 x (0.45 + 0.55 / 3), rounded down.
    assert np.asarray(env.batch.state["alive"])[0].sum() == 1 + 1
    env.batch.state["alive"] = ALONE.copy()
    ended = waited * TICK + _seconds_until(env, "counterattack", 0, 30.0)
    assert ended == pytest.approx(GOLDEN["counter_killed.ends"], abs=0.2)
    assert int(np.asarray(env.batch.state["stage"])[0]) == 1
    assert np.asarray(env.batch.state["alive"]).all()
