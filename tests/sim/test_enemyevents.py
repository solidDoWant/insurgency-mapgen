"""What a player notices of an enemy: the chance of noticing, the events kept and how they reach the observation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim.core import TICK
from mapgen.sim.enemyevents import DEATH, HIT, RELOAD, SHOT, EnemyEvents, notice_chance, roughly
from mapgen.sim.level1env import LEARNER_TEAM
from tests.sim.test_level1_combat import _env
from tests.sim.test_observation_sources import _bytes, _hide_changes

# It builds the heavy level-1 combat environment, like test_level1_combat.
pytestmark = pytest.mark.xdist_group("heavy-sim-files")

UNITS_PER_METRE = 1 / 0.01905


@pytest.mark.parametrize(
    ("metres", "covered", "chance"),
    [
        (0.0, False, 0.9),
        (10.0, False, 0.9),
        (35.0, False, 0.6),
        (60.0, False, 0.3),
        (200.0, False, 0.3),
        (10.0, True, 0.45),
        (60.0, True, 0.15),
    ],
)
def test_the_chance_of_noticing_falls_with_distance_and_halves_behind_cover(
    metres: float, covered: bool, chance: float
) -> None:
    assert float(notice_chance(metres * UNITS_PER_METRE, covered)) == pytest.approx(chance)


def test_the_chance_is_one_tick_short_of_the_near_edge_still_the_near_value_and_past_it_lower() -> None:
    assert float(notice_chance(10.0 * UNITS_PER_METRE, False)) > float(notice_chance(10.5 * UNITS_PER_METRE, False))


@pytest.mark.parametrize(("count", "told"), [(1, 1), (5, 5), (6, 5), (8, 10), (12, 10), (13, 15), (99, 30)])
def test_a_burst_is_counted_exactly_up_to_five_rounds_and_roughly_above(count: int, told: int) -> None:
    assert int(roughly(count)) == told


def _events(seed: int = 1) -> EnemyEvents:
    return EnemyEvents(2, [0], [1], seed)


def _tick(events: EnemyEvents, tick: int, *, sight: bool = True, metres: float = 5.0, **kw: Any) -> None:
    """One tick of agent 0 (the observer) and agent 1 (its enemy), `metres` apart; kw sets the agents' arrays."""
    positions = np.zeros((2, 2, 3))
    positions[:, 1, 0] = metres * UNITS_PER_METRE
    arrays = {k: np.zeros((2, 2), bool) for k in ("reloading", "hurt", "died")}
    arrays["shots"] = np.zeros((2, 2), np.int32)
    arrays.update(kw)
    events.update(tick, sight=np.full((2, 1, 1), sight), positions=positions, covered=None, **arrays)


def _shots(who: int, rounds: int = 1) -> np.ndarray[Any, Any]:
    out = np.zeros((2, 2), np.int32)
    out[:, who] = rounds
    return out


def test_a_hit_the_observer_landed_in_sight_is_kept_with_its_time_and_never_a_health() -> None:
    events = _events()
    _tick(events, 10, shots=_shots(0), hurt=np.ones((2, 2), bool))
    ago, known, _ = events.reading(14)
    assert known[:, 0, 0, HIT].all()
    assert np.allclose(ago[:, 0, 0, HIT], 4 * TICK)
    assert not known[..., [SHOT, RELOAD, DEATH]].any()


def test_a_hit_on_an_enemy_the_observer_does_not_see_is_not_noticed() -> None:
    events = _events()
    _tick(events, 10, sight=False, shots=_shots(0), hurt=np.ones((2, 2), bool))
    assert not events.reading(10)[1].any()


def test_a_hit_by_someone_else_is_not_the_observers_hit() -> None:
    events = _events()
    _tick(events, 10, hurt=np.ones((2, 2), bool))
    assert not events.reading(10)[1][..., HIT].any()


def test_a_hit_at_long_range_is_noticed_as_often_as_its_chance_and_less_than_a_near_one() -> None:
    def rate(metres: float) -> float:
        total = 0
        for seed in range(400):
            events = EnemyEvents(2, [0], [1], seed)
            _tick(events, 3, metres=metres, shots=_shots(0), hurt=np.ones((2, 2), bool))
            total += int(events.reading(3)[1][..., HIT].sum())
        return total / (400 * 2)

    assert rate(5.0) == pytest.approx(0.9, abs=0.05)
    assert rate(60.0) == pytest.approx(0.3, abs=0.05)


def test_the_same_seed_notices_the_same_hits() -> None:
    def run(seed: int) -> bytes:
        events = EnemyEvents(2, [0], [1], seed)
        for tick in range(30):
            _tick(events, tick, metres=40.0, shots=_shots(0), hurt=np.ones((2, 2), bool))
        return events.at.tobytes()

    assert run(3) == run(3)
    assert run(3) != run(4)


def test_the_enemys_shots_in_sight_make_a_burst_that_a_pause_ends() -> None:
    events = _events()
    for tick in (10, 11, 12):
        _tick(events, tick, shots=_shots(1, 2))
    ago, known, count = events.reading(13)
    assert known[:, 0, 0, SHOT].all()
    assert np.allclose(ago[:, 0, 0, SHOT], TICK)
    assert (count == 5).all()
    _tick(events, 40, shots=_shots(1, 1))
    assert (events.reading(40)[2] == 1).all()


def test_an_enemys_shots_out_of_sight_are_not_attached_to_it() -> None:
    events = _events()
    _tick(events, 10, sight=False, shots=_shots(1))
    assert not events.reading(10)[1].any()


def test_a_reload_is_noticed_once_when_it_starts_and_not_while_it_goes_on() -> None:
    events = _events()
    started = np.zeros((2, 2), bool)
    started[:, 1] = True
    _tick(events, 10, reloading=started)
    assert events.reading(10)[1][..., RELOAD].all()
    before = events.at.copy()
    _tick(events, 11, reloading=started)
    assert (events.at == before).all()


def test_a_death_in_sight_is_always_noticed_and_one_out_of_sight_never() -> None:
    died = np.zeros((2, 2), bool)
    died[:, 1] = True
    for seed in range(20):
        seen = EnemyEvents(2, [0], [1], seed)
        _tick(seen, 5, metres=100.0, died=died)
        assert seen.reading(5)[1][..., DEATH].all()
    unseen = _events()
    _tick(unseen, 5, sight=False, died=died)
    assert not unseen.reading(5)[1].any()


def test_the_environment_gives_the_events_in_the_slots_of_the_enemies_it_remembers() -> None:
    env = _env(1)
    obs = env.observation()
    assert np.asarray(obs.enemy_event_ago).shape == (*np.asarray(obs.enemy_position).shape[:3], 4)
    assert not np.asarray(obs.enemy_event_known).any()
    tracker = env._events[LEARNER_TEAM]
    tracker.at[:, 0, 1, HIT] = int(env.batch.tick)
    after = env.observation()
    known = np.asarray(after.enemy_event_known)[:, 0, :, HIT]
    assert known.sum() == known.shape[0]  # one slot of learner 0 per round


def test_what_a_player_noticed_does_not_change_when_the_enemys_hidden_health_and_ammo_change() -> None:
    plain, changed = _env(1), _env(1)
    for env in (plain, changed):
        env._events[LEARNER_TEAM].at[:, 0, 0, HIT] = 0
    before = _bytes(plain.observation())
    _hide_changes(changed)
    assert _bytes(changed.observation()) == before
