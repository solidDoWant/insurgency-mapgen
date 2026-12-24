"""The server's values of the movement rules (`mapgen.sim.settings.MotionRules`): each reaches the motor, and the
game's values give the play of before."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim import jaxmotor, server_settings, settings, weightmotion
from mapgen.sim.movement import RUN_SPEED
from tests.sim.test_motor_prone import DT, _step, _walk

GAME = settings.MotionRules()


def test_a_servers_values_become_the_movement_rules() -> None:
    server = server_settings.load()
    values = dict.fromkeys(server_settings.MOTION_FIELDS, "3")
    changed = replace(server, settings={**server.settings, **values})
    assert settings.motion_rules(changed) == settings.MotionRules(3.0, 3.0, 3.0, 3.0, 3.0)
    assert settings.motion_rules(replace(server, settings={})) == GAME
    assert settings.MOTION == GAME


def test_a_crouched_player_stops_with_the_prone_stop_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    def speed_after_a_stop(crouched: bool) -> float:
        walk = weightmotion.at_rest(RUN_SPEED)
        motion = jnp.asarray(weightmotion.curves_at(0.0), jnp.float32)
        start = jaxmotor.motor_state(jnp.zeros(3))._replace(walk=walk, motion=motion)
        state = _walk(1.0, start, crouch=jnp.bool_(crouched))
        for i in range(8):
            state = _step(state, 1.0 + i * DT, idle_stop(crouched))
        return float(jnp.linalg.norm(state.walk.velocity))

    standing, crouched = speed_after_a_stop(False), speed_after_a_stop(True)
    monkeypatch.setattr(settings, "MOTION", replace(GAME, stop_speed_low=200.0))
    assert speed_after_a_stop(False) == standing
    assert speed_after_a_stop(True) < crouched


def idle_stop(crouched: bool) -> jaxmotor.IntentArrays:
    first: jaxmotor.IntentArrays = jax.tree.map(lambda a: a[0], jaxmotor.idle_intents(1))
    return first._replace(crouch=jnp.bool_(crouched))


def test_the_slide_takes_the_servers_fractions() -> None:
    fast, end, tail = jaxmotor.slide_course(GAME)
    assert (fast, end, tail) == (jaxmotor.SLIDE_FAST_SPEED, jaxmotor.SLIDE_END_SPEED, jaxmotor.SLIDE_END_SECONDS)
    faster = jaxmotor.slide_course(replace(GAME, slide_speedfrac_max=3.0))
    assert (faster[0], faster[2]) == (2.0 * fast, tail)
    assert faster[1] == pytest.approx(end * 4.0 / 2.5)
    assert jaxmotor.slide_course(replace(GAME, slide_warmup_interval=0.3))[2] == pytest.approx(2.0 * tail)


def test_a_servers_slide_covers_another_distance(monkeypatch: pytest.MonkeyPatch) -> None:
    game = float(jaxmotor.slide_distance(10.0))
    assert game == pytest.approx(jaxmotor.SLIDE_DISTANCE)
    monkeypatch.setattr(jaxmotor, "SLIDE_COURSE", jaxmotor.slide_course(replace(GAME, slide_speedfrac_max=3.0)))
    assert float(jaxmotor.slide_distance(10.0)) > 1.5 * game
