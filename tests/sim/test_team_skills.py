"""The team skill knobs (the noise on a marked position, whether and how late a sighting is called out) and the
one-bit own health, read through level 1's observation."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import ledger, level1memory, level1recall
from mapgen.sim.constants import TICK
from mapgen.sim.healthbit import HURT, UNHURT
from mapgen.sim.jaxsightmemory import NEVER
from mapgen.sim.level1env import LEARNER_TEAM, Level1Env, _call_draws
from mapgen.sim.settings import HealthNoise, PositionNoise, SettingsError
from mapgen.sim.skillknobs import KNOB_BY_NAME, MARK_RANGE, MARK_WAIT, TeamSkills
from tests.sim.level1_mind import held, put, record, sees_an_enemy
from tests.sim.test_level1_combat import MANY, _env, _set_health, only_callouts

# The exact channel: every sighting arrives after exactly the delay.
EXACT = TeamSkills(callout_chance=1.0, callout_delay=0.5, callout_jitter=0.0)
_APART = 45  # ticks from one scripted sighting to the next: more than the longest delay and the sighting


def _called(skills: TeamSkills, after: int) -> np.ndarray:
    """Make learner 0 see an enemy for one tick only; return what learner 1 hears of it `after` ticks later."""
    env = _env(MANY, habits=False, team_skills=skills)
    seen_at = 10
    speaker = int(np.flatnonzero(env.batch.team == LEARNER_TEAM)[0])

    def sighted(shape: tuple[int, int], tick: int) -> np.ndarray:
        sees = np.zeros(shape, bool)
        sees[:, speaker] = tick == seen_at
        return sees

    sees_an_enemy(env, sighted)
    while int(env.batch.tick) < seen_at + after:
        env.step(None)
    return np.asarray(env.observation().ally_sees_enemy)[:, 1, 0]


def _played(skills: TeamSkills, *, callouts_only: bool = False) -> Level1Env:
    env = _env(MANY, habits=False, team_skills=skills)
    if callouts_only:
        only_callouts(env)
    env.play(None, seconds=3.0)
    return env


def _sighting(env: Level1Env, seen: Callable[[int], bool]) -> None:
    """From now on, every player sees an enemy on exactly the ticks `seen` holds for."""
    sees_an_enemy(env, lambda shape, tick: np.full(shape, seen(tick)))


def _nobody_dies(env: Level1Env) -> None:
    """In the next tick no wound kills a player."""
    env.batch.state["health"] = np.full(np.shape(env.batch.state["health"]), 1e6, np.float32)


def _heard_after(skills: TeamSkills, lasting: int) -> list[list[int]]:
    """Play four sightings by every learner, each `lasting` ticks long and clear of the others. For each sighting,
    round and speaker, return the ticks after its start at which a teammate hears it. The opponents shoot meanwhile, and
    the dead call nothing out, so nobody dies here."""
    env = _env(MANY, habits=False, team_skills=skills)
    starts = [10 + _APART * n for n in range(4)]
    _sighting(env, lambda tick: any(start <= tick < start + lasting for start in starts))
    heard: dict[tuple[int, int, int], list[int]] = {}
    while int(env.batch.tick) < starts[-1] + _APART - 1:
        _nobody_dies(env)
        env.step(None)
        now = int(env.batch.tick)
        told = np.asarray(env.observation().ally_sees_enemy)
        rounds, learners = told.shape[:2]
        for start in starts:
            if not 0 <= now - start < _APART:
                continue
            for r in range(rounds):
                for speaker in range(learners):
                    cell = heard.setdefault((start, r, speaker), [])
                    if told[r, (speaker + 1) % learners, speaker]:
                        cell.append(now - start)
    return list(heard.values())


def test_by_default_a_sighting_is_sometimes_never_told_and_otherwise_arrives_within_three_seconds() -> None:
    heard = _heard_after(TeamSkills(), lasting=10)
    assert len(heard) == 48
    told = [ticks for ticks in heard if ticks]
    assert 0 < len(told) < len(heard)  # some are told, some never
    # A told sighting arrives whole, once, and as late as it was told.
    assert all(ticks == list(range(ticks[0], ticks[0] + 10)) for ticks in told)
    first = [ticks[0] for ticks in told]
    assert max(first) <= 30
    assert min(first) < 10
    assert max(first) > 20


def test_every_sighting_is_told_within_three_seconds_when_the_call_is_certain() -> None:
    heard = _heard_after(replace(TeamSkills(), callout_chance=1.0), lasting=10)
    assert len(heard) == 48
    assert all(len(ticks) == 10 and ticks[0] <= 30 for ticks in heard)


def test_with_a_certain_call_and_no_jitter_a_sighting_arrives_after_exactly_the_delay() -> None:
    skills = TeamSkills(callout_chance=1.0, callout_delay=1.5, callout_jitter=0.0)
    assert _heard_after(skills, lasting=1) == [[15]] * 48
    # Still in sight when its first call arrives: the new calls do not replace the ones that arrive now.
    assert _heard_after(skills, lasting=20) == [list(range(15, 35))] * 48


def test_a_dead_player_calls_nothing_out() -> None:
    env = _env(MANY, habits=False, team_skills=EXACT)
    learners = np.flatnonzero(env.batch.team == LEARNER_TEAM)
    env.step(None)
    alive = np.array(env.batch.state["alive"])
    alive[:, learners[0]] = False
    env.batch.state["alive"] = alive
    _sighting(env, lambda tick: True)
    for _ in range(8):  # past the delay of 0.5 s
        _nobody_dies(env)
        env.step(None)
    heard = np.asarray(env.observation().ally_sees_enemy)
    assert not np.asarray(env.batch.state["alive"])[:, learners[0]].any()
    assert not heard[:, 1, 0].any()
    assert heard[:, 1, 2].all()


def test_a_sighting_that_is_never_called_out_reaches_nobody() -> None:
    assert not any(_heard_after(TeamSkills(callout_chance=0.0), lasting=10))


def test_a_longer_callout_delay_holds_the_sighting_back() -> None:
    assert _called(EXACT, 5).all()
    assert not _called(replace(EXACT, callout_delay=1.5), 5).any()
    assert _called(replace(EXACT, callout_delay=1.5), 15).all()


def test_a_callout_jitter_spreads_the_delay_between_rounds() -> None:
    assert _called(replace(EXACT, callout_delay=1.5), 15).all()
    assert not _called(replace(EXACT, callout_delay=1.5, callout_jitter=1.5), 15).all()


def _mark_error(sigma: float) -> float:
    env = _played(TeamSkills(mark_noise=sigma, map_period=0.0), callouts_only=True)
    obs = env.observation()
    heard = np.asarray(obs.ally_position)[:, 0, 1]
    called = np.flatnonzero(held(env, "past.tick")[0] == 20)  # the call of second 2 (it has arrived by second 3)
    assert len(called) == 1
    mate = int(np.flatnonzero(env.batch.team == LEARNER_TEAM)[1])
    exact = held(env, "past.positions")[:, called[0], mate] - np.asarray(obs.position)[:, 0]
    return float(np.abs(heard - exact).max())


def test_the_mark_noise_knob_scales_the_error_on_a_marked_position() -> None:
    assert _mark_error(0.0) == pytest.approx(0.0, abs=1e-3)
    assert _mark_error(500.0) > 100.0


def test_bad_team_knob_values_are_refused() -> None:
    refused: tuple[dict[str, Any], ...] = (
        {"mark_noise": -1.0},
        {"callout_chance": 1.1},
        {"callout_delay": -0.1},
        {"callout_delay": 1.0, "callout_jitter": 1.5},
        {"map_period": -1.0},
        {"map_look": -1.0},
        {"map_shows": "enemies"},
        {"callout_chance": float("nan")},
    )
    for bad in refused:
        with pytest.raises(SettingsError):
            TeamSkills(**bad)


def test_the_team_knobs_are_registered_with_sourced_ledger_rows() -> None:
    rows = {r["id"]: r for r in ledger.load()}
    for name in ("team.mark_noise", "team.callout_chance", "team.callout_delay", "team.callout_jitter"):
        assert rows[KNOB_BY_NAME[name].ledger_id]["source"] in ledger.SOURCES
    assert rows["perception.own_health_bit"]["implemented_at"]


@pytest.mark.parametrize("noise", [None, HealthNoise()])
def test_a_bots_own_health_reads_only_unhurt_or_hurt(noise: HealthNoise | None) -> None:
    env = _env(MANY, habits=False, health_noise=noise)
    # The two teams see each other and their guns are ready: with empty ones nobody is hurt before the test says so.
    guns = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    for name in ("gun_clip", "gun_mags"):
        guns[name] = np.zeros_like(np.asarray(guns[name]))
    env.play(None, seconds=1.0)
    seen = {float(v) for v in np.asarray(env.observation().health)[:, 0]}
    assert seen == {UNHURT}
    for value in (99.0, 95.0, 60.0, 30.0, 1.0):
        _set_health(env, 0, value)
        env.step(None)
        assert {float(v) for v in np.asarray(env.observation().health)[:, 0]} == {HURT}, value
    _set_health(env, 0, 100.0)
    env.step(None)
    assert {float(v) for v in np.asarray(env.observation().health)[:, 0]} == {UNHURT}


def test_replacing_the_skills_in_the_config_is_what_the_env_reads() -> None:
    base = _env(MANY, habits=False)
    assert base.config.team_skills == TeamSkills()
    assert replace(base.config, team_skills=TeamSkills(mark_noise=1.0)).team_skills.mark_noise == 1.0


def test_a_held_sighting_is_not_drawn_again_while_it_lasts() -> None:
    env = _env(MANY, habits=False, team_skills=TeamSkills())
    _sighting(env, lambda tick: True)
    env.play(None, seconds=3.5)  # past the longest delay
    seen = []
    for _ in range(40):
        env.step(None)
        seen.append(np.asarray(env.observation().ally_sees_enemy)[:, 1, 0])
    assert all(np.array_equal(row, seen[0]) for row in seen)
    assert int(np.stack([np.asarray(env.observation().ally_sees_enemy)[:, (j + 1) % 4, j] for j in range(4)]).sum()) > 0


def _slot_filled_after(skills: TeamSkills) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Learner 0 alone sees one enemy, for one tick. R: the ticks until the enemy slot of learner 1 holds it (-1 for
    never) and until the callout is heard, and the ages that the slot then gives."""
    env = _env(MANY, habits=False, team_skills=skills)
    team = np.asarray(env.batch.team)
    speaker, enemy = int(np.flatnonzero(team == LEARNER_TEAM)[0]), int(np.flatnonzero(team != LEARNER_TEAM)[0])
    memory = env.batch.hook_state[env.batch.hooks.index(env._memory)]
    look = np.full_like(np.asarray(memory["last_tick"]), NEVER)

    def record(sees_mate: Any = None) -> None:
        # The players of this stage may see each other: the memory holds the one look only.
        kept = env.batch.hook_state[env.batch.hooks.index(env._memory)]
        env.batch.hook_state[env.batch.hooks.index(env._memory)] = {**kept, "last_tick": look.copy()}
        real(sees_mate)

    real, env._record = env._record, record  # type: ignore[method-assign]
    env.step(None)
    seen_at = int(env.batch.tick) + 1
    look[:, speaker, enemy] = seen_at
    filled, heard = (np.full(env.config.rounds, -1) for _ in range(2))
    ages: list[float] = []
    for after in range(35):
        env.step(None)
        obs = env.observation()
        known = np.asarray(obs.enemy_known)[:, 1].any(axis=-1)
        ages += [round(float(age), 3) for age in np.asarray(obs.enemy_seen_ago)[known & (filled < 0), 1].max(axis=-1)]
        filled = np.where(known & (filled < 0), after, filled)
        told = np.asarray(obs.ally_sees_enemy)[:, 1, 0]
        heard = np.where(told & (heard < 0), after, heard)
    return filled, heard, ages


def test_a_missed_callout_does_not_fill_a_teammates_enemy_slot() -> None:
    filled, heard, ages = _slot_filled_after(TeamSkills(callout_chance=0.0, mark_chance=0.0))
    assert (filled == -1).all()
    assert (heard == -1).all()
    assert not ages


def test_a_callout_fills_the_enemy_slot_when_it_arrives_with_the_age_of_the_look() -> None:
    skills = TeamSkills(callout_chance=1.0, callout_delay=1.5, callout_jitter=1.0, mark_chance=0.0)
    filled, heard, ages = _slot_filled_after(skills)
    assert np.array_equal(filled, heard)
    assert (filled >= 5).all()
    assert ages == pytest.approx(sorted(filled * 0.1), abs=0.01)


def test_the_places_of_one_sighting_are_off_by_one_error_and_the_bot_knows_its_size() -> None:
    skills = TeamSkills(callout_chance=1.0, callout_delay=0.5, callout_jitter=0.0, mark_noise=100.0)
    env = _env(MANY, habits=False, team_skills=skills, position_noise=PositionNoise())
    team = np.asarray(env.batch.team)
    players, enemies = np.flatnonzero(team == LEARNER_TEAM), np.flatnonzero(team != LEARNER_TEAM)
    rounds, start = env.config.rounds, 20
    call = _call_draws(3, start, (rounds, len(team)))
    sees = np.zeros((rounds, len(team), len(team)), bool)
    sees[:, players[0], enemies[0]] = True
    errors = []
    put(env, "told.tick", NEVER)
    put(env, "past.tick", NEVER)
    for look in (start, start + 1):  # the enemy walks 20 units between the two looks
        record(env, look, call=call, sees=sees, positions=np.full((*sees.shape[:2], 3), 20.0 * look, np.float32))
        taken = env.remembers
        record(env, look + 5)  # when it arrives
        assert (held(env, "told.tick")[:, players[0], enemies[0]] == look).all()
        errors.append(held(env, "told.position")[:, players[0], enemies[0]] - 20.0 * look)
        env.remembers = taken
    assert np.allclose(errors[0], errors[1], atol=1e-3)
    assert np.allclose(errors[0], 100.0 * call[2:5, :, players[0]].T, atol=1e-3)
    assert np.std(_call_draws(3, start, (4000,))[2:5], axis=1) == pytest.approx(1.0, abs=0.05)
    # The one who saw it goes by its own eyes; the other was told, so its place is at least that uncertain.
    memory = env.batch.hook_state[env.batch.hooks.index(env._memory)]
    own_look = np.full_like(np.asarray(memory["last_tick"]), NEVER)
    own_look[:, players[0], enemies[0]] = int(env.batch.tick)
    env.batch.hook_state[env.batch.hooks.index(env._memory)] = {**memory, "last_tick": own_look}
    put(env, "told.tick", int(env.batch.tick), (slice(None), players[0], enemies[0]))
    known = np.asarray(env.observation().enemy_uncertainty)
    assert (known[:, 1, 0] >= 100.0).all()
    assert (known[:, 0, 0] < 100.0).all()


def _marking(env: Level1Env, sighting: range, *, away: float = 500.0) -> tuple[np.ndarray, np.ndarray]:
    """Learner 0 sees one enemy that walks, on the ticks of `sighting` and no other, and learner 1 stands `away` units
    beside learner 0. Returns the ticks at which the enemy was marked for learner 1 in each round, and the place it got
    less the enemy's place then."""
    team = np.asarray(env.batch.team)
    players, enemy = np.flatnonzero(team == LEARNER_TEAM), int(np.flatnonzero(team != LEARNER_TEAM)[0])
    places = np.zeros((*held(env, "mark.tick").shape[:2], 3), np.float32)
    places[:, players[1:], 0] = away
    put(env, "mark.tick", NEVER)
    put(env, "past.tick", NEVER)
    ticks, off = [], []
    call = np.zeros((6, *places.shape[:2]))
    call[1] = 0.5  # no jitter
    for tick in range(sighting.start, sighting.stop + 40):
        places[:, enemy, 1] = 10.0 * tick
        env.batch.state["positions"] = places.copy()
        sees = np.zeros(held(env, "mark.tick").shape, bool)
        sees[:, players[0], enemy] = tick in sighting
        record(env, tick, call=call, sees=sees)
        if (held(env, "mark.tick")[:, players[1], enemy] == tick).all():
            ticks.append(tick)
            off.append(held(env, "mark.position")[:, players[1], enemy] - places[:, enemy])
    assert (held(env, "mark.tick")[:, players[0]] == NEVER).all()
    return np.asarray(ticks), np.asarray(off)


def test_a_mark_gives_the_exact_place_once_in_a_sighting_after_the_time_of_a_callout() -> None:
    env = _env(MANY, habits=False, team_skills=TeamSkills(mark_chance=1.0))
    ticks, off = _marking(env, range(100, 130))
    assert ticks.tolist() == [115]  # 1.5 s after the sighting began
    assert not off.any()
    # A sighting that is over by then gives no mark, and the same enemy gets none within 8 s.
    assert _marking(env, range(400, 410))[0].size == 0
    assert _marking(env, range(500, 530))[0].tolist() == [515]
    assert _marking(env, range(570, 600))[0].size == 0  # at 585, 7 s after 515
    assert _marking(env, range(585, 615))[0].tolist() == [600]


def test_a_mark_has_the_range_and_the_waits_of_the_game() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
    read = next(r["expected"] for r in golden["static_reads"] if r["name"] == "team.enemy_mark")
    env = _env(MANY, habits=False, team_skills=TeamSkills(mark_chance=1.0))
    assert _marking(env, range(100, 130), away=read["range"] - 1.0)[0].tolist() == [115]
    assert _marking(env, range(300, 330), away=read["range"] + 1.0)[0].size == 0
    # The mark at 315 reached nobody, and still the enemy can be marked again only after the wait.
    again = round(read["again_seconds"] / TICK)
    assert _marking(env, range(315 + again - 16, 345 + again))[0].size == 0
    assert _marking(env, range(1000, 1030))[0].tolist() == [1015]
    assert _marking(env, range(1000 + again, 1030 + again))[0].tolist() == [1015 + again]
    assert read["wait_seconds"] == MARK_WAIT


def test_a_mark_reaches_only_teammates_within_950_units() -> None:
    env = _env(MANY, habits=False, team_skills=TeamSkills(mark_chance=1.0))
    assert _marking(env, range(100, 130), away=MARK_RANGE - 1.0)[0].size == 1
    assert _marking(env, range(300, 330), away=MARK_RANGE + 1.0)[0].size == 0


def test_a_mark_fills_the_enemy_slot_of_a_teammate(monkeypatch: pytest.MonkeyPatch) -> None:
    # The learners of this map stand up to its whole length apart, and the range has a test of its own.
    monkeypatch.setattr(level1memory, "MARK_RANGE", 1e6)
    skills = TeamSkills(callout_chance=0.0, callout_delay=0.0, callout_jitter=0.0, mark_chance=1.0)
    # The range is compiled in: neither an older program may play here, nor this one later.
    level1recall.record.clear_cache()  # ty: ignore[missing-attribute]
    try:
        filled, _, ages = _slot_filled_after(skills)
    finally:
        level1recall.record.clear_cache()  # ty: ignore[missing-attribute]
    assert (filled == 0).all()
    assert ages == pytest.approx([0.0] * len(ages))
