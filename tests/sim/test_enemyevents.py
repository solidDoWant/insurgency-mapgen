"""What a player notices of an enemy: the chance of noticing, the events kept and how they reach the observation."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.enemyevents import DEATH, HIT, RELOAD, SHOT, TRACKER_STREAM, notice_chance, roughly
from mapgen.sim.level1env import LEARNER_TEAM, Level1Env
from tests.sim.host_trackers import EnemyEvents
from tests.sim.level1_mind import held, put
from tests.sim.test_level1_combat import _env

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


def _noticed_in_both_rounds(update: Any, kind: int, tick: int) -> EnemyEvents:
    """The first tracker seed whose draw notices the event in both rounds (a 0.9 chance each at 5 m)."""
    for seed in range(50):
        events = _events(seed)
        update(events)
        if events.reading(tick)[1][:, 0, 0, kind].all():
            return events
    raise AssertionError("no seed noticed the event in both rounds")


def test_a_hit_the_observer_landed_in_sight_is_kept_with_its_time_and_never_a_health() -> None:
    events = _noticed_in_both_rounds(lambda e: _tick(e, 10, shots=_shots(0), hurt=np.ones((2, 2), bool)), HIT, 14)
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
    first_burst = after_pause = 0
    for seed in range(30):
        events = _events(seed)
        for tick in (10, 11, 12):
            _tick(events, tick, shots=_shots(1, 2))
        first_burst += int(events.reading(13)[1][0, 0, 0, SHOT])
        _tick(events, 40, shots=_shots(1, 1))
        if events.at[0, 0, 0, SHOT] == 40:
            # The pause ended the burst, so only the round of this tick is counted.
            assert events.reading(40)[2][0, 0, 0] == 1
            after_pause += 1
    assert first_burst > 0
    assert after_pause > 0


def test_an_enemys_shots_out_of_sight_are_not_attached_to_it() -> None:
    events = _events()
    _tick(events, 10, sight=False, shots=_shots(1))
    assert not events.reading(10)[1].any()


def test_a_reload_is_noticed_once_when_it_starts_and_not_while_it_goes_on() -> None:
    started = np.zeros((2, 2), bool)
    started[:, 1] = True
    events = _noticed_in_both_rounds(lambda e: _tick(e, 10, reloading=started), RELOAD, 10)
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
    put(env, f"event.{LEARNER_TEAM}.at", int(env.batch.tick), (slice(None), 0, 1, HIT))
    after = env.observation()
    known = np.asarray(after.enemy_event_known)[:, 0, :, HIT]
    assert known.sum() == known.shape[0]  # one slot of learner 0 per round


def _hides_values(env: Level1Env) -> None:
    """From now on everything outside the tick reads another health, ammunition and kit of the enemies. The tick itself
    plays with the real ones: a bot that believes its gun empty reloads, and a player may see that."""
    state, enemies = env.batch.state, np.asarray(env.batch.team) != LEARNER_TEAM
    # A share of the health, so that a wound still lowers it.
    shares = {"health": 0.01, "explosive_count": 0.0, "magazines": 0.0, "ammo_estimate": 0.0}
    real: dict[str, Any] = {}

    def hide() -> None:
        for key, share in shares.items():
            real[key] = env.batch.state[key]
            leaf = np.array(real[key])
            leaf[:, enemies] = leaf[:, enemies] * share
            env.batch.state[key] = leaf

    play = env.batch.step

    def step() -> None:
        env.batch.state.update(real)
        play()
        hide()

    assert all(np.asarray(state[key])[:, enemies].any() for key in ("health", "ammo_estimate"))
    hide()
    env.batch.step = step  # type: ignore[method-assign]


def _differing(one: Any, other: Any) -> dict[str, list[list[int]]]:
    """Every field in which two observations differ, with the first places where it does."""
    found = {}
    for name, a, b in zip(one._fields, one, other, strict=True):
        assert jax.tree.structure(a) == jax.tree.structure(b), name
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            if np.asarray(x).tobytes() != np.asarray(y).tobytes():
                found[name] = found.get(name, []) + np.argwhere(np.asarray(x) != np.asarray(y))[:8].tolist()
    return found


def _seen_with_and_without_hidden_changes() -> tuple[Any, Any]:
    plain, changed = (_env(1, opponents="shooting") for _ in range(2))
    # Before the first tick no gun has a count yet.
    for env in (plain, changed):
        env.step(None)
        put(env, f"event.{LEARNER_TEAM}.at", 0, (slice(None), 0, 0, HIT))
    _hides_values(changed)
    for env in (plain, changed):
        for _ in range(45):
            env.step(None)
    return plain.observation(), changed.observation()


def test_what_a_player_noticed_does_not_change_when_the_enemys_hidden_health_and_ammo_change() -> None:
    plain, changed = _seen_with_and_without_hidden_changes()
    # The players noticed more than the hit that the test set.
    assert np.asarray(plain.enemy_event_known)[..., [SHOT, RELOAD, DEATH]].any()
    differing = _differing(changed, plain)
    assert not differing, "\n".join(f"{name}: {places}" for name, places in differing.items())


def test_a_leak_of_the_enemys_health_into_the_events_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    notice = Level1Env._notice

    def leaks(self: Level1Env, before: Any) -> Any:
        died = notice(self, before)
        enemies = np.asarray(self.batch.team) != LEARNER_TEAM
        weak = np.asarray(self.batch.state["health"])[:, enemies] < 10.0
        name = f"event.{LEARNER_TEAM}.at"
        before_it = held(self, name)[..., RELOAD]
        put(self, name, np.where(weak[:, None, :], int(self.batch.tick), before_it), (..., RELOAD))
        return died

    monkeypatch.setattr(Level1Env, "_notice", leaks)
    plain, changed = _seen_with_and_without_hidden_changes()
    assert "enemy_event_known" in _differing(changed, plain)


def test_a_seen_shot_is_noticed_by_chance_that_falls_with_range_and_halves_behind_cover() -> None:
    def rate(metres: float, covered: bool) -> float:
        total = 0
        for seed in range(600):
            events = EnemyEvents(2, [0], [1], seed)
            positions = np.zeros((2, 2, 3))
            positions[:, 1, 0] = metres * UNITS_PER_METRE
            events.update(
                3,
                shots=_shots(1),
                reloading=np.zeros((2, 2), bool),
                hurt=np.zeros((2, 2), bool),
                died=np.zeros((2, 2), bool),
                sight=np.ones((2, 1, 1), bool),
                positions=positions,
                covered=np.full((2, 1, 1), covered),
            )
            total += int(events.reading(3)[1][..., SHOT].sum())
        return total / (600 * 2)

    assert rate(5.0, False) == pytest.approx(0.95, abs=0.04)
    assert rate(60.0, False) == pytest.approx(0.6, abs=0.04)
    assert rate(5.0, True) == pytest.approx(0.475, abs=0.04)


def test_a_teammates_hit_on_a_tick_the_observer_also_fired_is_not_the_observers_hit() -> None:
    reached = np.zeros((2, 2, 2), bool)  # agent 0 (the observer) missed; nobody else of its team is in the batch
    events = _events()
    _tick(events, 10, shots=_shots(0), hurt=np.ones((2, 2), bool), reached=reached)
    assert not events.reading(10)[1][..., HIT].any()
    reached[:, 0, 1] = True
    noticed = 0
    for seed in range(20):
        events = EnemyEvents(2, [0], [1], seed)
        _tick(events, 10, shots=_shots(0), hurt=np.ones((2, 2), bool), reached=reached)
        noticed += int(events.reading(10)[1][..., HIT].sum())
    assert noticed > 0


def test_the_trackers_and_the_team_channel_draw_from_different_streams_for_one_seed_and_tick() -> None:
    def draw(entropy: list[int]) -> Any:
        return np.random.default_rng(np.random.SeedSequence(entropy)).random(8)

    seed, tick = 5, 7
    team_channel = draw([seed, 3, LEARNER_TEAM, tick])
    first, second = draw([seed, TRACKER_STREAM, 0, tick]), draw([seed, TRACKER_STREAM, 1, tick])
    assert not np.allclose(team_channel, first)
    assert not np.allclose(first, second)
    a, b = EnemyEvents(2, [0], [1], 5, stream=0), EnemyEvents(2, [0], [1], 5, stream=1)
    for events in (a, b):
        for tick in range(40):
            _tick(events, tick, metres=40.0, shots=_shots(0), hurt=np.ones((2, 2), bool))
    assert a.at.tobytes() != b.at.tobytes()
