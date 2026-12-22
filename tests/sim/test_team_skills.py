"""The team skill knobs (the noise on a marked position, whether and how late a sighting is called out) and the
one-bit own health, read through level 1's observation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from mapgen.sim import ledger
from mapgen.sim.healthbit import HURT, UNHURT
from mapgen.sim.level1env import LEARNER_TEAM, Level1Env
from mapgen.sim.settings import HealthNoise, SettingsError
from mapgen.sim.skillknobs import KNOB_BY_NAME, TeamSkills
from tests.sim.test_level1_combat import MANY, _env, _set_health

# The exact channel: every sighting arrives after exactly the delay.
EXACT = TeamSkills(callout_chance=1.0, callout_delay=0.5, callout_jitter=0.0)
_APART = 45  # ticks from one scripted sighting to the next: more than the longest delay and the sighting


def _called(env: Level1Env, lo: int, hi: int) -> np.ndarray:
    """Make learner 0's sighting true in the snapshots from `lo` to `hi` ticks ago only; return what learner 1 hears."""
    now = int(env.batch.tick)
    for snapshot in env._history:
        snapshot.sees[:, 0] = lo <= now - snapshot.tick <= hi
    return np.asarray(env.observation().ally_sees_enemy)[:, 1, 0]


def _played(skills: TeamSkills) -> Level1Env:
    env = _env(MANY, team_skills=skills)
    env.play(None, seconds=3.0)
    return env


def _sighting(env: Level1Env, seen: Callable[[int], bool]) -> None:
    """From now on, every player sees an enemy on exactly the ticks `seen` holds for."""
    env._sighted = lambda last_seen, team, tick: np.full(last_seen.shape[:2], seen(tick))  # type: ignore[method-assign]


def _heard_after(skills: TeamSkills, lasting: int) -> list[list[int]]:
    """Play four sightings by every learner, each `lasting` ticks long and clear of the others. For each sighting,
    round and speaker, return the ticks after its start at which a teammate hears it."""
    env = _env(MANY, team_skills=skills)
    starts = [10 + _APART * n for n in range(4)]
    _sighting(env, lambda tick: any(start <= tick < start + lasting for start in starts))
    heard: dict[tuple[int, int, int], list[int]] = {}
    while int(env.batch.tick) < starts[-1] + _APART - 1:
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


def test_a_sighting_that_is_never_called_out_reaches_nobody() -> None:
    env = _played(TeamSkills(callout_chance=0.0))
    delay = round(KNOB_BY_NAME["team.callout_delay"].default / 0.1)
    assert not _called(env, delay, delay).any()


def test_a_longer_callout_delay_holds_the_sighting_back() -> None:
    env = _played(replace(EXACT, callout_delay=1.5))
    assert not _called(env, 5, 5).any()
    assert _called(env, 15, 15).all()


def test_a_callout_jitter_spreads_the_delay_between_rounds() -> None:
    steady = _played(replace(EXACT, callout_delay=1.5))
    jittered = _played(replace(EXACT, callout_delay=1.5, callout_jitter=1.5))
    assert _called(steady, 15, 15).all()
    got = _called(jittered, 15, 15)
    assert not got.all()


def _mark_error(sigma: float) -> float:
    env = _played(TeamSkills(mark_noise=sigma))
    obs = env.observation()
    heard = np.asarray(obs.ally_position)[:, 0, 1]
    snapshot = env._snapshot_at(20)  # the call of second 2 (it has arrived by second 3)
    assert snapshot is not None
    mate = int(np.flatnonzero(env.batch.team == LEARNER_TEAM)[1])
    exact = np.asarray(snapshot.positions)[:, mate] - np.asarray(obs.position)[:, 0]
    return float(np.abs(heard - exact).max())


def test_the_mark_noise_knob_scales_the_error_on_a_marked_position() -> None:
    assert _mark_error(0.0) == pytest.approx(0.0, abs=1e-3)
    assert _mark_error(500.0) > 100.0


def test_bad_team_knob_values_are_refused() -> None:
    for bad in (
        {"mark_noise": -1.0},
        {"callout_chance": 1.1},
        {"callout_delay": -0.1},
        {"callout_delay": 1.0, "callout_jitter": 1.5},
        {"callout_chance": float("nan")},
    ):
        with pytest.raises(SettingsError):
            TeamSkills(**bad)


def test_the_team_knobs_are_registered_with_sourced_ledger_rows() -> None:
    rows = {r["id"]: r for r in ledger.load()}
    for name in ("team.mark_noise", "team.callout_chance", "team.callout_delay", "team.callout_jitter"):
        assert rows[KNOB_BY_NAME[name].ledger_id]["source"] in ledger.SOURCES
    assert rows["perception.own_health_bit"]["implemented_at"]


@pytest.mark.parametrize("noise", [None, HealthNoise()])
def test_a_bots_own_health_reads_only_unhurt_or_hurt(noise: HealthNoise | None) -> None:
    env = _env(MANY, health_noise=noise)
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
    base = _env(MANY)
    assert base.config.team_skills == TeamSkills()
    assert replace(base.config, team_skills=TeamSkills(mark_noise=1.0)).team_skills.mark_noise == 1.0


def test_a_held_sighting_is_not_drawn_again_while_it_lasts() -> None:
    env = _env(MANY, team_skills=TeamSkills())
    _sighting(env, lambda tick: True)
    env.play(None, seconds=3.5)  # past the longest delay
    seen = []
    for _ in range(40):
        env.step(None)
        seen.append(np.asarray(env.observation().ally_sees_enemy)[:, 1, 0])
    assert all(np.array_equal(row, seen[0]) for row in seen)
    assert int(np.stack([np.asarray(env.observation().ally_sees_enemy)[:, (j + 1) % 4, j] for j in range(4)]).sum()) > 0
