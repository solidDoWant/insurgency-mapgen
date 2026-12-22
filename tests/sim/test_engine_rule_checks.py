"""Rules whose number the theater, the server library or a measurement gives, played through the simulator.

The speeds come from `theater_values.json`, the eye height from `engine_golden.json` and the health from a read of the
server library, the view limit from a read of the client library. The mechanics ledger names each test as the engine
check of its row."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimed_zoom, theater_values
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.hullfield import HULL_HALF_WIDTH
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxmotor import MotorState, idle_intents, motor_state, motor_step, standing_on_ladder
from mapgen.sim.level0order import gait_fields, ordered_speed
from mapgen.sim.movement import WALK_SPEED
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import new_batch
from tests.sim.test_hull_players import _walk
from tests.sim.test_level0order import _order as order_of

GOLDEN = json.loads((Path(__file__).parent.parent / "fixtures" / "engine_golden.json").read_text())
VALUES = {v["name"]: v.get("expected") for v in GOLDEN["values"]}
FAR = 10000.0


def _theater(key: str) -> float:
    """The value of a player key in the TUG theater, which our servers run."""
    rows: Any = theater_values.load()["rows"]
    row = next(r for r in rows if (r["section"], r["key"]) == ("player", key))
    return float(row["tug"]["value"])


def _stepped(state: MotorState, dt: float = 1.0, *, climbing: bool = False, **intent: Any) -> MotorState:
    one = jax.tree.map(lambda x: x[0], idle_intents(1))._replace(**intent)
    nowhere = jnp.zeros(3, jnp.float32)
    return motor_step(
        state, one, 0.0, dt, np.zeros((1, 3), np.float32), np.zeros(1, bool), nowhere, False, jax.random.key(0),
        climbing=climbing,
    )  # fmt: skip


def _pace(speed: float, *, crouch: bool = False) -> float:
    """The units a bot covers in one second straight ahead, when its order names `speed` and a stance."""
    order = order_of(speed=jnp.float32(speed), crouch=jnp.bool_(crouch))
    fields = {**gait_fields(order), "speed": ordered_speed(order)}
    ahead = jnp.asarray([FAR, 0.0, 0.0], jnp.float32)
    moved = _stepped(motor_state((0.0, 0.0, 0.0)), has_move_point=jnp.bool_(True), move_point=ahead, **fields)
    return float(np.linalg.norm(np.asarray(moved.position)[:2]))


@pytest.mark.parametrize(
    ("asked", "crouch", "key"),
    [
        # A named speed above every stance's top speed, no named speed (NaN), and the walk that the levels order.
        (1000.0, False, "speed/speed_sprint"),
        (float("nan"), False, "speed/speed_run"),
        (WALK_SPEED, False, "speed/speed_walk"),
        (float("nan"), True, "speed/speed_crouch_run"),
        (WALK_SPEED, True, "speed/speed_crouch_walk"),
    ],
)
def test_a_bot_goes_at_the_theater_speed_of_its_gait_and_stance(asked: float, crouch: bool, key: str) -> None:
    assert _pace(asked, crouch=crouch) == pytest.approx(_theater(key), abs=0.01)


@pytest.mark.parametrize("way", [1.0, -1.0])
def test_the_view_stops_89_degrees_up_and_down_and_the_yaw_wraps(way: float) -> None:
    # 89 is the default of `cl_pitchup` and `cl_pitchdown`. Both have the cheat flag, so a player cannot change them.
    state = motor_state((0.0, 0.0, 0.0), yaw=179.0)
    change = jnp.asarray([2.0, way * 90.0], jnp.float32)
    for _ in range(3):
        state = _stepped(state, view_change=change)
    assert float(state.pitch) == pytest.approx(way * 89.0)
    assert float(state.yaw) == pytest.approx(-175.0)


@pytest.mark.parametrize(
    "name", ["ladder.up.eye_low", "ladder.up.eye_high", "ladder.down.eye_low", "ladder_crouch.up.eye_low"]
)
def test_the_eye_of_a_climbing_bot_is_at_the_measured_height(name: str) -> None:
    state = motor_state((0.0, 0.0, 0.0))._replace(eye=jnp.float32(69.0))
    pressed = idle_intents(1)._replace(crouch=jnp.asarray([name.startswith("ladder_crouch")]))
    crouch = standing_on_ladder(pressed, jnp.asarray([True])).crouch[0]
    for _ in range(4):
        state = _stepped(state, 0.1, climbing=True, crouch=crouch)
    assert float(state.eye) == pytest.approx(VALUES[name], abs=0.5)


def test_a_bot_spawns_with_the_engines_100_health_and_does_not_heal_by_itself() -> None:
    # `CINSPlayer::SharedSpawn` sets health and full health to 100; the theater has no key for it.
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = new_batch("jax", corridor_map(), agents, seed=1, rounds=1, time_limit=30.0, ends_on_arrival=False)
    assert np.asarray(batch.health).tolist() == [[100.0, 100.0]]
    batch.state["health"] = np.array([[40.0, 100.0]], np.float32)
    for _ in range(50):
        batch.step()
    assert np.asarray(batch.health).tolist() == [[40.0, 100.0]]


def test_a_player_blocks_a_player_of_the_other_team_and_not_a_teammate() -> None:
    # `CINSPlayer::PlayerSolidMask` gives a mover the contents bit of the other team, and `CINSPlayer::ShouldCollide`
    # lets a player collide only with a mover that has the bit of its own team.
    enemies, mates = _walk(200.0, (2, 3), 40)[-1], _walk(200.0, (2, 2), 40)[-1]
    assert enemies[1, 0] - enemies[0, 0] >= 2 * HULL_HALF_WIDTH
    assert mates[0, 0] > mates[1, 0]


def test_sights_up_make_the_half_distance_longer_by_the_theater_field_of_view() -> None:
    weapons: Any = aimed_zoom.load()["weapons"]
    # The view is 90 degrees wide, and the theater key takes this many degrees off with the sights up.
    aimed = 90.0 + float(weapons["weapon_m4a1"]["value"])
    zoom = aimed_zoom.zoom_factor("weapon_m4a1")
    half = []
    for zooms in (None, [zoom, 1.0]):
        engagement = JaxEngagement(["rifle", "rifle"], aimed_zoom=zooms)
        agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
        new_batch("jax", corridor_map(), agents, seed=1, rounds=1, time_limit=5.0, hooks=(engagement,))
        half.append(np.asarray(engagement._half))
    longer = math.tan(math.radians(45.0)) / math.tan(math.radians(aimed / 2))
    np.testing.assert_allclose(half[1] / half[0], [longer, 1.0], rtol=1e-4)
