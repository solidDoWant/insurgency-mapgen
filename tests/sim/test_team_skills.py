"""The team skill knobs (the noise on a marked position, whether and how late a sighting is called out) and the
one-bit own health, read through level 1's observation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mapgen.sim import ledger
from mapgen.sim.healthbit import HURT, UNHURT
from mapgen.sim.level1env import LEARNER_TEAM, Level1Env
from mapgen.sim.settings import HealthNoise, SettingsError
from mapgen.sim.skillknobs import KNOB_BY_NAME, TeamSkills
from tests.sim.test_level1_combat import MANY, _env, _set_health

_TICKS = 10  # a callout of the other learner, read by learner 1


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


def test_a_called_sighting_reaches_a_teammate_after_the_default_delay() -> None:
    env = _played(TeamSkills())
    delay = round(KNOB_BY_NAME["team.callout_delay"].default / 0.1)
    assert _called(env, delay, delay).all()
    assert not _called(env, delay + 3, delay + 6).any()


def test_a_sighting_that_is_never_called_out_reaches_nobody() -> None:
    env = _played(TeamSkills(callout_chance=0.0))
    delay = round(KNOB_BY_NAME["team.callout_delay"].default / 0.1)
    assert not _called(env, delay, delay).any()


def test_a_longer_callout_delay_holds_the_sighting_back() -> None:
    env = _played(TeamSkills(callout_delay=1.5))
    assert not _called(env, 5, 5).any()
    assert _called(env, 15, 15).all()


def test_a_callout_jitter_spreads_the_delay_between_rounds() -> None:
    steady = _played(TeamSkills(callout_delay=1.5))
    jittered = _played(TeamSkills(callout_delay=1.5, callout_jitter=1.5))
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


def test_a_held_sighting_is_told_the_same_way_all_through_a_call_window() -> None:
    skills = TeamSkills(callout_chance=0.5, callout_delay=1.0, callout_jitter=0.5)
    env = _env(MANY, team_skills=skills)
    env.play(None, seconds=1.0)
    while int(env.batch.tick) % 20 != 0:  # the start of a 2 s call window
        env.step(None)
    seen = []
    for _ in range(19):
        env.step(None)
        for snapshot in env._history:
            snapshot.sees[:, 0] = True
        seen.append(np.asarray(env.observation().ally_sees_enemy)[:, 1, 0].tobytes())
    assert len(set(seen)) == 1
