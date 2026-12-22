"""The raised sights of the bots of levels 1 and 2 (`Level0Hook(sights=True)`)."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxmotor import CROUCH_EYE_HEIGHT, RUN_SPEED, SIGHTED_CROUCH_EYE_HEIGHT, idle_intents
from mapgen.sim.level0order import sights_wanted
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env
from mapgen.sim.movement import SPRINT_SPEED, WALK_SPEED
from tests.sim import parity_world as world
from tests.sim.test_stock_fire import _line

POINT = {"has_aim_point": jnp.bool_(True)}
MOVES = {"move_to": jnp.int32(4)}


@pytest.mark.parametrize(
    ("order", "wanted"),
    [
        ({}, False),
        ({"fire": jnp.bool_(True)}, True),
        ({"fire": jnp.bool_(True), "speed": jnp.float32(SPRINT_SPEED), **MOVES}, False),
        ({"fire": jnp.bool_(True), "speed": jnp.float32(RUN_SPEED), **MOVES}, True),
        (POINT, True),
        ({**POINT, "speed": jnp.float32(RUN_SPEED), **MOVES}, False),
        ({**POINT, "speed": jnp.float32(WALK_SPEED), **MOVES}, True),
        ({"speed": jnp.float32(WALK_SPEED), **MOVES}, False),
    ],
)
def test_a_bot_raises_its_sights_to_fire_and_to_hold_an_angle(order: dict[str, Any], wanted: bool) -> None:
    idle = idle_intents(1)
    intents = idle._replace(**{name: jnp.broadcast_to(value, (1,)) for name, value in order.items()})
    assert sights_wanted(intents).tolist() == [wanted]


def test_a_learner_of_level_1_runs_at_the_measured_speed_with_its_sights_up() -> None:
    walks = [
        world.run_level1_gait(
            world.yard(), (192.0, 0.0, 0.0), (192.0, 384.0, 0.0), 20, world.Gait(RUN_SPEED, sights=up)
        )
        for up in (False, True)
    ]
    hip, sighted = (float(np.linalg.norm(w.positions[-1, :2] - w.positions[-6, :2])) / 0.5 for w in walks)
    assert hip > 150.0
    # Measured in the game: 102 with a load that runs at 170 from the hip.
    assert sighted / hip == pytest.approx(102.0 / 170.0, rel=0.01)


def test_a_stock_bot_of_level_2_fires_with_its_sights_up_from_the_higher_crouched_eye() -> None:
    config = Level2Config(
        stage=LEVEL2_STAGES[1],
        attackers=1,
        defenders=1,
        rounds=8,
        stock_defenders=True,
        time_limit=60.0,
        sights=True,
    )
    batch = Level2Env(_line(300.0, 1.0), config, 5).batch
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), 1e6)
    engagement = next(i for i, hook in enumerate(batch.hooks) if isinstance(hook, JaxEngagement))
    shots, aimed, eyes = [], [], []
    for _ in range(60):
        # The attacker has no rounds: a bot under fire does not crouch.
        guns = batch.hook_state[engagement]
        for name in ("gun_clip", "gun_estimate"):
            rounds = np.array(guns[name])
            rounds[:, 0] = 0
            guns[name] = rounds
        batch.step()
        shots.append(np.asarray(batch.state["shots_fired"])[:, 1])
        aimed.append(np.asarray(batch.state["sights"])[:, 1])
        # A bot that lies down keeps `crouched` set, and `prone` counts before it.
        crouches = np.asarray(batch.state["crouched"])[:, 1] & ~np.asarray(batch.state["prone"])[:, 1]
        eyes.append(np.where(crouches, np.asarray(batch.state["eye_offset"])[:, 1, 2], 0))
    fired, up, eye = np.stack(shots) > 0, np.stack(aimed), np.stack(eyes)
    assert fired.sum() > 20
    assert (up[fired] == 1.0).mean() > 0.8
    assert up.min() == 0.0
    settled = (eye[:-1] > 0) & (eye[1:] == eye[:-1])
    high = settled & (up[1:] == 1.0)
    assert high.any()
    assert eye[1:][high] == pytest.approx(SIGHTED_CROUCH_EYE_HEIGHT)
    assert (eye[1:][settled & (up[1:] == 0.0)] <= CROUCH_EYE_HEIGHT + 1e-3).all()
