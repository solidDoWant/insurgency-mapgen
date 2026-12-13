"""The lives respawn mode of the checkpoint rules: the defenders' shared pool of the bm2_respawn plugin."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim.core import TickHook
from mapgen.sim.features import Features
from mapgen.sim.jaxbatch import JaxCheckpointRules
from mapgen.sim.settings import ROUND_SERVER, GameSettings, SettingsError
from tests.sim.support import BACKENDS
from tests.sim.test_checkpoint import _agents, _kill_at, _map, _play

# One attacker away from the objective (area 2, the zone is area 3), two defenders; defender 1 is the one killed.
VICTIM = 2


def _lives(**changes: Any) -> GameSettings:
    return replace(ROUND_SERVER, respawn_mode="lives", **changes)


def _run(
    settings: GameSettings, kills: tuple[float, ...], limit: float, backend: str = "numpy"
) -> tuple[Any, dict[str, np.ndarray]]:
    hooks: tuple[TickHook, ...] = tuple(_kill_at(t, VICTIM) for t in kills)
    batch, rules = _play(_map(), _agents(1, 2, attack_at=2), settings, hooks=hooks, limit=limit, backend=backend)
    return batch, rules.respawn_state(batch)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_defender_respawns_one_second_after_death_while_the_pool_has_lives(backend: str) -> None:
    settings = _lives(lives_per_player=3)
    before, state = _run(settings, (5.0,), 5.9, backend)
    assert not before.alive[0, VICTIM]
    assert state["defenders_pool"][0] == 3
    after, state = _run(settings, (5.0,), 6.1, backend)
    assert after.alive[0, VICTIM]
    assert after.area_ids[0, VICTIM] == 8
    assert state["defenders_pool"][0] == 2
    assert state["defenders_alive"][0] == 2
    assert state["attackers_alive"][0] == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_defender_stays_dead_once_the_pool_is_empty(backend: str) -> None:
    settings = _lives(lives_per_player=1)
    batch, state = _run(settings, (5.0, 10.0), 20.0, backend)
    assert not batch.alive[0, VICTIM]
    assert state["defenders_pool"][0] == 0
    assert state["defenders_alive"][0] == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_empty_pool_gains_a_quarter_of_its_size_when_the_countdown_ends(backend: str) -> None:
    # A pool of 4 is spent by the respawns at 3, 5, 7 and 9 s; the death at 12 s finds it empty. The countdown
    # runs from the start (4 is below 4 // 3 + 18), so at 30 s the pool gains 4 // 4 lives and the dead
    # defender respawns a second later with one of them.
    settings = _lives(lives_per_player=4, reinforce_time=30.0, reinforce_time_subsequent=50.0)
    kills = (2.0, 4.0, 6.0, 8.0, 12.0)
    before, state = _run(settings, kills, 29.9, backend)
    assert not before.alive[0, VICTIM]
    assert state["defenders_pool"][0] == 0
    assert state["defenders_countdown_running"][0]
    assert state["defenders_countdown"][0] == pytest.approx(0.1, abs=0.15)
    after, state = _run(settings, kills, 31.1, backend)
    assert after.alive[0, VICTIM]
    assert state["defenders_pool"][0] == 1
    assert state["defenders_countdown"][0] == pytest.approx(50.0 - 1.1, abs=0.15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_pool_above_the_low_line_runs_no_countdown(backend: str) -> None:
    # 60 lives with one attacker: the low line is 60 // 3 + 18 = 38, so the countdown waits.
    settings = _lives(lives_per_player=60, reinforce_time=5.0)
    _, state = _run(settings, (), 10.0, backend)
    assert not state["defenders_countdown_running"][0]
    assert state["defenders_countdown"][0] == pytest.approx(5.0)
    assert state["defenders_pool"][0] == 60


def test_the_cpu_and_batched_rules_agree_in_lives_mode() -> None:
    settings = _lives(lives_per_player=4, reinforce_time=30.0, reinforce_time_subsequent=50.0)
    kills = (2.0, 4.0, 6.0, 8.0, 12.0, 33.0)
    for limit in (5.9, 12.5, 31.1, 35.0):
        cpu, cpu_state = _run(settings, kills, limit, "numpy")
        jax, jax_state = _run(settings, kills, limit, "jax")
        np.testing.assert_array_equal(np.asarray(cpu.alive), np.asarray(jax.alive))
        np.testing.assert_array_equal(np.asarray(cpu.area_ids), np.asarray(jax.area_ids))
        assert sorted(cpu_state) == sorted(jax_state)
        for name, value in cpu_state.items():
            np.testing.assert_allclose(value, jax_state[name], rtol=1e-6, atol=1e-4)


def test_waves_stay_the_default_and_the_batched_state_has_no_lives_keys() -> None:
    assert ROUND_SERVER.respawn_mode == "waves"
    rules = JaxCheckpointRules(_map(), ROUND_SERVER)
    assert rules.trace_key() == "checkpoint-rules"
    batch, _ = _play(_map(), _agents(1, 2, attack_at=2), ROUND_SERVER, limit=1.0, backend="jax")
    own = batch.hook_state[-1]
    assert not {"pool", "countdown", "respawn_at", "was_alive"} & set(own)


def test_a_dead_defender_in_waves_mode_waits_for_a_wave_not_the_respawn_delay() -> None:
    # Waves mode: one of two defenders dead is a ratio of 0.5, which calls a wave the same tick.
    batch, rules = _play(_map(), _agents(1, 2, attack_at=2), ROUND_SERVER, hooks=(_kill_at(5.0, VICTIM),), limit=5.5)
    assert batch.alive[0, VICTIM]
    assert [w["team"] for w in rules.document(batch)["rounds"][0]["waves"]] == ["defenders"]
    assert "defenders_pool" not in rules.respawn_state(batch)


def test_respawns_switched_off_also_switch_off_the_lives_pool() -> None:
    assert Features(respawns=False).game_settings(_lives()).respawn_mode == "waves"


def test_an_unknown_respawn_mode_is_refused() -> None:
    with pytest.raises(SettingsError):
        replace(ROUND_SERVER, respawn_mode="tickets")
