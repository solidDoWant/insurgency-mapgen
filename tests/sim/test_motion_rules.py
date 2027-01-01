"""The server's values of the movement rules (`mapgen.sim.settings.PlayValues`): each reaches the motor, and the
game's values give the play of before."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim import _jaxmotor_kinematics as jaxmotor
from mapgen.sim import server_settings, settings, weightmotion
from mapgen.sim.movement import RUN_SPEED
from tests.sim.test_motor_prone import DT, _step, _walk

GAME = settings.GAME_VALUES
MOTION = ("stop_speed_low", "crawl_grace", "slide_speedfrac_max", "slide_speedfrac_warmup", "slide_warmup_interval")


def test_a_servers_values_become_the_values_of_a_play() -> None:
    server = server_settings.load()
    cvars = [name for name, field in server_settings.GAME_FIELDS.items() if field in MOTION]
    changed = replace(server, settings={**server.settings, **dict.fromkeys(cvars, "3")})
    values = settings.play_values(replace(settings.ROUND_SERVER, **changed.game_fields()))
    assert [getattr(values, name) for name in MOTION] == [3.0] * len(MOTION)
    assert settings.play_values(settings.OWNER_SERVER) == GAME


def test_a_crouched_player_stops_with_the_prone_stop_speed() -> None:
    def speed_after_a_stop(crouched: bool, values: settings.PlayValues = GAME) -> float:
        walk = weightmotion.at_rest(RUN_SPEED)
        motion = jnp.asarray(weightmotion.curves_at(0.0), jnp.float32)
        start = jaxmotor.motor_state(jnp.zeros(3))._replace(walk=walk, motion=motion)
        state = _walk(1.0, start, crouch=jnp.bool_(crouched))
        for i in range(8):
            state = _step(state, 1.0 + i * DT, idle_stop(crouched), values=values)
        return float(jnp.linalg.norm(state.walk.velocity))

    standing, crouched = speed_after_a_stop(False), speed_after_a_stop(True)
    harder = GAME._replace(stop_speed_low=200.0)
    assert speed_after_a_stop(False, harder) == standing
    assert speed_after_a_stop(True, harder) < crouched


def idle_stop(crouched: bool) -> jaxmotor.IntentArrays:
    first: jaxmotor.IntentArrays = jax.tree.map(lambda a: a[0], jaxmotor.idle_intents(1))
    return first._replace(crouch=jnp.bool_(crouched))


def test_the_slide_takes_the_servers_fractions() -> None:
    fast, end, tail = (float(v) for v in jaxmotor.slide_course(GAME))
    assert (fast, end, tail) == pytest.approx(
        (jaxmotor.SLIDE_FAST_SPEED, jaxmotor.SLIDE_END_SPEED, jaxmotor.SLIDE_END_SECONDS)
    )
    faster = jaxmotor.slide_course(GAME._replace(slide_speedfrac_max=3.0))
    assert (float(faster[0]), float(faster[2])) == pytest.approx((2.0 * fast, tail))
    assert float(faster[1]) == pytest.approx(end * 4.0 / 2.5)
    assert float(jaxmotor.slide_course(GAME._replace(slide_warmup_interval=0.3))[2]) == pytest.approx(2.0 * tail)


def test_a_servers_slide_covers_another_distance() -> None:
    game = float(jaxmotor.slide_distance(10.0))
    assert game == pytest.approx(jaxmotor.SLIDE_DISTANCE)
    assert float(jaxmotor.slide_distance(10.0, values=GAME._replace(slide_speedfrac_max=3.0))) > 1.5 * game
