"""A character's shout is a sound the players inside its range hear, and nobody outside it."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim import voiceperception
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import FRAG
from mapgen.sim.fireperception import hearing_range
from mapgen.sim.level1env import Level1Env
from mapgen.sim.voiceperception import GRENADE, RELOAD
from tests.sim.hearing_by_hand import VoiceLog
from tests.sim.test_level1env import _config, _region_map, _tables
from tests.sim.test_live_grenades import _offset, _own, _set_state, _stand, _throw

SECOND = round(1 / TICK)
SPEAKER = 2


def _env() -> Level1Env:
    return Level1Env(_region_map(), _config(1, live_grenades=True, voice_lines=True), 3, explosive_tables=_tables())


def _speaker_at(env: Level1Env) -> np.ndarray[Any, Any]:
    spot = np.asarray([10000.0, 0.0, 0.0])
    _stand(env, SPEAKER, spot, 0.0, 0)
    return spot


def _listeners(env: Level1Env, spot: Any, near: float, far: float) -> None:
    # Both look away so only the hearing can tell them of the shout.
    _stand(env, 0, _offset(spot, near), 180.0, 0)
    _stand(env, 1, _offset(spot, far), 180.0, 0)


def _heard(env: Level1Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.observation().grenade_heard_known)[:, :2].any(axis=-1)


def test_a_voice_carries_as_far_as_the_engines_sound_filter_lets_a_60_db_sound() -> None:
    # The engine's filter drops a player farther than 2000 / attenuation, and 60 dB has the attenuation 20 / (60 - 50).
    assert voiceperception.VOICE_DB == 60.0
    assert float(hearing_range(voiceperception.VOICE_DB)) == voiceperception.CLOSE_VOICE_RANGE == 1000.0


def test_an_enemy_inside_the_voice_range_hears_a_reload_and_one_outside_does_not() -> None:
    env = _env()
    spot = _speaker_at(env)
    _listeners(env, spot, near=999.0, far=1001.0)
    _set_state(env, "reloading", {SPEAKER: True})
    env._record()
    heard = _heard(env)
    assert heard[:, 0].all()
    assert not heard[:, 1].any()


def test_an_enemy_inside_the_voice_range_hears_a_grenade_shout_and_one_outside_does_not() -> None:
    env = _env()
    spot = _speaker_at(env)
    _listeners(env, spot, near=999.0, far=1001.0)
    _throw(env, thrower=SPEAKER, target=0, kind=FRAG, landed_ago=0)
    # The grenade leaves the hand now and flies for a second, so only the shout can reach the listeners.
    _own(env)["land_air"][:] = 1.0
    env._record()
    heard = _heard(env)
    assert heard[:, 0].all()
    assert not heard[:, 1].any()


def test_a_character_hears_nothing_from_itself() -> None:
    env = _env()
    spot = _speaker_at(env)
    _stand(env, 0, _offset(spot, 5000.0), 180.0, 0)
    _stand(env, 1, _offset(spot, 5000.0), 180.0, 0)
    _set_state(env, "reloading", {0: True})
    env._record()
    assert not np.asarray(env.observation().grenade_heard_known)[:, 0].any()


def _log() -> tuple[VoiceLog, Any, Any]:
    return VoiceLog(1, 2), np.zeros((1, 2, 3)), np.ones((1, 2), bool)


def test_a_reload_shout_waits_thirty_seconds_before_the_next() -> None:
    log, where, alive = _log()
    wants = np.array([[True, False]])
    gate = 30 * SECOND
    assert log.speak(RELOAD, wants, tick=100, positions=where, alive=alive)[0, 0]
    assert not log.speak(RELOAD, wants, tick=100 + gate - 1, positions=where, alive=alive)[0, 0]
    assert log.speak(RELOAD, wants, tick=100 + gate, positions=where, alive=alive)[0, 0]


def test_a_grenade_shout_waits_seven_seconds_and_its_gate_is_its_own() -> None:
    log, where, alive = _log()
    wants = np.array([[True, False]])
    gate = 7 * SECOND
    assert log.speak(GRENADE, wants, tick=50, positions=where, alive=alive)[0, 0]
    assert log.speak(RELOAD, wants, tick=51, positions=where, alive=alive)[0, 0]
    assert not log.speak(GRENADE, wants, tick=50 + gate - 1, positions=where, alive=alive)[0, 0]
    assert log.speak(GRENADE, wants, tick=50 + gate, positions=where, alive=alive)[0, 0]


def test_a_dead_character_does_not_shout_and_a_reload_in_progress_shouts_once() -> None:
    log, where, alive = _log()
    dead = np.array([[False, True]])
    assert not log.reload_state(np.array([[True, False]]), tick=1, positions=where, alive=dead)[0, 0]
    log = VoiceLog(1, 2)
    first = log.reload_state(np.array([[True, False]]), tick=1, positions=where, alive=alive)
    again = log.reload_state(np.array([[True, False]]), tick=2, positions=where, alive=alive)
    assert first[0, 0]
    assert not again.any()


def test_a_death_is_heard_where_it_happened_to_about_1025_units() -> None:
    env = _env()
    spot = _speaker_at(env)
    _listeners(env, spot, near=1000.0, far=1050.0)
    env._record()
    assert not _heard(env).any()
    env.death_counts[:, SPEAKER] += 1
    _set_state(env, "alive", {SPEAKER: False})
    env._record()
    heard = _heard(env)
    assert heard[:, 0].all()
    assert not heard[:, 1].any()
