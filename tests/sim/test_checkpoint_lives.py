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
    settings: GameSettings,
    kills: tuple[float, ...],
    limit: float,
    backend: str = "numpy",
    *,
    attackers: int = 1,
    attack_at: int = 2,
    agent_kills: tuple[tuple[float, int], ...] = (),
) -> tuple[Any, dict[str, np.ndarray]]:
    """Play with `attackers` attackers and two defenders; `kills` are times the second defender dies."""
    victim = attackers + 1
    hooks: tuple[TickHook, ...] = tuple(_kill_at(t, victim) for t in kills) + tuple(
        _kill_at(t, a) for t, a in agent_kills
    )
    agents = _agents(attackers, 2, attack_at=attack_at)
    batch, rules = _play(_map(), agents, settings, hooks=hooks, limit=limit, backend=backend)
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


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_pool_holds_its_lives_for_each_attacker_and_the_countdown_waits_above_the_low_line(backend: str) -> None:
    # Three attackers with 4 lives each: a pool of 12, low at 12 // 3 + 0 = 4 lives. The defender killed every
    # 2 s from 2 s respawns a second later; the seventh respawn (15 s) leaves 5 lives, the eighth (17 s) leaves 4.
    settings = _lives(lives_per_player=4, reinforce_multiplier_base=0, reinforce_time=100.0)
    kills = tuple(2.0 * k for k in range(1, 9))
    _, start = _run(settings, (), 1.0, backend, attackers=3)
    assert start["defenders_pool"][0] == 12
    _, above = _run(settings, kills, 16.5, backend, attackers=3)
    assert above["defenders_pool"][0] == 5
    assert above["defenders_countdown"][0] == pytest.approx(100.0)
    _, on_line = _run(settings, kills, 20.0, backend, attackers=3)
    assert on_line["defenders_pool"][0] == 4
    assert 95.0 < on_line["defenders_countdown"][0] < 100.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_default_low_line_is_a_third_of_the_pool_plus_eighteen(backend: str) -> None:
    # Three attackers with 20 lives each: a pool of 60, low at 60 // 3 + 18 = 38 lives. 22 lives spent leaves 38.
    settings = _lives(lives_per_player=20, reinforce_time=100.0)
    kills = tuple(2.0 * k for k in range(1, 23))
    _, above = _run(settings, kills[:-1], 44.5, backend, attackers=3)
    assert above["defenders_pool"][0] == 39
    assert above["defenders_countdown"][0] == pytest.approx(100.0)
    _, on_line = _run(settings, kills, 47.0, backend, attackers=3)
    assert on_line["defenders_pool"][0] == 38
    assert 95.0 < on_line["defenders_countdown"][0] < 100.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_each_defender_respawns_one_second_after_its_own_death(backend: str) -> None:
    settings = _lives(lives_per_player=5)
    kills = ((5.0, 1), (5.5, 2))
    for limit, alive in ((5.9, (False, False)), (6.1, (True, False)), (6.4, (True, False)), (6.6, (True, True))):
        batch, _ = _run(settings, (), limit, backend, agent_kills=kills)
        assert (bool(batch.alive[0, 1]), bool(batch.alive[0, 2])) == alive, limit


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_capture_refills_the_spent_pool_and_restarts_the_countdown(backend: str) -> None:
    # The attacker stands in the zone and takes it at 30 s; the pool of 2 is spent by 5 s.
    settings = _lives(lives_per_player=2, reinforce_time=100.0)
    _, before = _run(settings, (2.0, 4.0), 29.5, backend, attack_at=3)
    assert before["defenders_pool"][0] == 0
    assert before["defenders_countdown"][0] == pytest.approx(100.0 - 29.5, abs=0.15)
    _, after = _run(settings, (2.0, 4.0), 31.0, backend, attack_at=3)
    assert after["defenders_pool"][0] == 2
    assert after["defenders_countdown"][0] == pytest.approx(99.0, abs=0.15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_end_of_a_held_counterattack_refills_the_spent_pool(backend: str) -> None:
    # Capture at 30 s; the counterattack waits 12 s and lasts 65 s, so the attacker holds the zone until 107 s.
    # The pool, filled at the capture, is spent during the counterattack.
    settings = _lives(lives_per_player=2, reinforce_time=100.0, counterattack_disable=False, counterattack_always=True)
    _, before = _run(settings, (50.0, 52.0), 106.0, backend, attack_at=3)
    assert before["defenders_pool"][0] == 0
    _, after = _run(settings, (50.0, 52.0), 108.0, backend, attack_at=3)
    assert after["defenders_pool"][0] == 2
    assert after["defenders_countdown"][0] == pytest.approx(99.0, abs=0.15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_pool_on_the_low_line_holds_the_reinforcement_until_the_next_loss(backend: str) -> None:
    # As the bm2_respawn plugin's Timer_EnemyReinforce does: the countdown runs while the pool is at or below the
    # line and keeps counting below zero, but reinforces only when the pool is below the line (or empty). A pool
    # of 4 with its line at 4 // 3 + 2 = 3: the respawn at 2 s puts it on the line, the countdown ends at 12 s
    # with no reinforcement, and the respawn at 21 s takes it below, which reinforces on the next tick.
    settings = _lives(
        lives_per_player=4, reinforce_multiplier_base=2, reinforce_time=10.0, reinforce_time_subsequent=50.0
    )
    _, held = _run(settings, (1.0, 20.0), 19.9, backend)
    assert held["defenders_pool"][0] == 3
    assert held["defenders_countdown"][0] < -7.0
    _, reinforced = _run(settings, (1.0, 20.0), 21.5, backend)
    assert reinforced["defenders_pool"][0] == 2 + 4 // 4
    assert reinforced["defenders_countdown"][0] == pytest.approx(50.0 - 0.4, abs=0.15)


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


def _counter(**changes: Any) -> GameSettings:
    return _lives(
        lives_per_player=2, reinforce_time=500.0, counterattack_disable=False, counterattack_always=True, **changes
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_infinite_counterattack_pool_respawns_every_death_and_keeps_the_pool(backend: str) -> None:
    # Capture at 30 s, the counterattack runs from 42 s to 107 s. Three deaths in it would empty a pool of 2.
    kills = (50.0, 52.0, 54.0)
    batch, state = _run(_counter(counterattack_infinite_pool=True), kills, 55.5, backend, attack_at=3)
    assert batch.alive[0, VICTIM]
    assert state["defenders_pool"][0] == 2
    assert state["defenders_pool_infinite"][0]
    batch, state = _run(_counter(), kills, 55.5, backend, attack_at=3)
    assert not batch.alive[0, VICTIM]
    assert state["defenders_pool"][0] == 0
    assert not state["defenders_pool_infinite"][0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_infinite_pool_ends_with_the_counterattack(backend: str) -> None:
    settings = _counter(counterattack_infinite_pool=True)
    _, before = _run(settings, (), 29.0, backend, attack_at=3)
    assert not before["defenders_pool_infinite"][0]
    _, waiting = _run(settings, (), 31.0, backend, attack_at=3)
    assert waiting["defenders_pool_infinite"][0]
    _, after = _run(settings, (), 108.0, backend, attack_at=3)
    assert not after["defenders_pool_infinite"][0]
    # Outside a counterattack the pool is spent as usual.
    batch, state = _run(settings, (2.0, 4.0, 6.0), 8.0, backend)
    assert not batch.alive[0, VICTIM]
    assert state["defenders_pool"][0] == 0


def test_the_cpu_and_batched_rules_agree_with_an_infinite_counterattack_pool() -> None:
    settings = _counter(counterattack_infinite_pool=True)
    kills = (50.0, 52.0, 54.0, 60.0)
    for limit in (45.0, 55.5, 61.5, 110.0):
        cpu, cpu_state = _run(settings, kills, limit, "numpy", attack_at=3)
        jax, jax_state = _run(settings, kills, limit, "jax", attack_at=3)
        np.testing.assert_array_equal(np.asarray(cpu.alive), np.asarray(jax.alive))
        assert sorted(cpu_state) == sorted(jax_state)
        for name, value in cpu_state.items():
            np.testing.assert_allclose(value, jax_state[name], rtol=1e-6, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_death_in_the_counterattack_delay_refills_a_pool_spent_after_the_capture(backend: str) -> None:
    # Capture at 30 s, the delay lasts to 42 s. The pool of 2 is spent by the respawns at 32 s and 34 s; the death
    # at 36 s finds it empty, refills it to 3, and the respawn at 37 s takes one life off.
    kills = (31.0, 33.0, 36.0)
    batch, state = _run(_counter(counterattack_infinite_pool=True), kills, 38.0, backend, attack_at=3)
    assert batch.alive[0, VICTIM]
    assert state["defenders_pool"][0] == 2
    batch, state = _run(_counter(), kills, 38.0, backend, attack_at=3)
    assert not batch.alive[0, VICTIM]
    assert state["defenders_pool"][0] == 0
