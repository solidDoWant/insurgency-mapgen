"""The positional exam's peek orders a hold, and the time in the target's sight after the hold has a fixed limit."""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import positionalexam
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.kinematics import PEEK_OFFSET
from mapgen.sim.level0env import Observation
from mapgen.sim.level0orderinput import PRIMITIVE_HOLDS
from mapgen.sim.movement import CROUCH_RUN_SPEED, CROUCH_WALK_SPEED, RUN_SPEED, WALK_SPEED
from mapgen.sim.positionalexam import scripted_positional
from tests.sim.test_positionalexam import _fast_knobs, _training

pytestmark = [pytest.mark.usefixtures("free_compiled_loops_each_test"), pytest.mark.xdist_group("positionalexam")]


@functools.cache
def _sight(hold: float, speed: float, crouch: bool) -> dict[str, Any]:
    training = _training(knob_ranges=_fast_knobs())
    return positionalexam.sight_after_hold(
        scripted_positional, training, hold=hold, speed=speed, crouch=crouch, batch=16, seed=3
    )


@pytest.mark.parametrize(
    ("speed", "limit"),
    [
        (WALK_SPEED, PEEK_OFFSET / WALK_SPEED + 0.1),
        (RUN_SPEED, PEEK_OFFSET / RUN_SPEED + 0.1),
        (CROUCH_WALK_SPEED, PEEK_OFFSET / CROUCH_WALK_SPEED + 0.1),
        (CROUCH_RUN_SPEED, PEEK_OFFSET / CROUCH_RUN_SPEED + 0.1),
    ],
)
def test_the_limit_is_the_way_back_at_the_gait_speed_plus_one_step(speed: float, limit: float) -> None:
    assert positionalexam.sight_limit(speed) == pytest.approx(limit)


def test_a_longer_hold_keeps_the_peeking_bot_in_the_open_longer() -> None:
    def total(hold: float) -> float:
        return float(_sight(hold, RUN_SPEED, False)["total_seconds"])

    assert total(PRIMITIVE_HOLDS[-1]) > total(PRIMITIVE_HOLDS[0]) + 2.0


@pytest.mark.parametrize(("name", "speed", "crouch"), positionalexam.GAITS)
@pytest.mark.parametrize("hold", PRIMITIVE_HOLDS)
def test_time_in_sight_after_the_hold_stays_within_the_limit(
    name: str, speed: float, crouch: bool, hold: float
) -> None:
    row = _sight(hold, speed, crouch)
    assert row["episodes"] > 0
    assert row["max_seconds"] <= positionalexam.sight_limit(speed)


def test_a_bot_that_stays_out_after_its_hold_exceeds_the_limit() -> None:
    training = _training(knob_ranges=_fast_knobs())

    def stays(obs: Observation, key: jax.Array) -> IntentArrays:
        # A move point in the opening and no primitive: the bot goes there and stays in sight.
        return scripted_positional(obs, key)._replace(primitive=jnp.zeros(obs.time.shape[0], jnp.int32))

    row = positionalexam.sight_after_hold(
        stays, training, hold=PRIMITIVE_HOLDS[0], speed=RUN_SPEED, crouch=False, batch=16, seed=3
    )
    assert row["max_seconds"] > positionalexam.sight_limit(RUN_SPEED)
    assert np.isfinite(row["mean_seconds"])
