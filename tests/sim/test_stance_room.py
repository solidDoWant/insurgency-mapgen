"""A body needs room: a bot stands up, or gets up, only where its taller body fits, and each stance passes the
gaps that the engine measured."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import hullfield
from mapgen.sim.hullfield import HullField, build_field
from mapgen.sim.jaxmotor import NEVER, STAND_EYE_HEIGHT, idle_intents, motor_state, motor_step
from mapgen.sim.level0env import Level0Config, reset, step
from mapgen.sim.level0hook import Level0Switches
from mapgen.sim.level0order import to_intents
from mapgen.sim.level1env import Level0Plug, Level1Env
from tests.sim.test_hullfield import _boxes
from tests.sim.test_level0hook import _config, _region_map, no_action_batch
from tests.sim.test_level1env import _tables

DT = 0.1
STAND, CROUCH, PRONE = 0, 1, 2
# The lane runs along +x; its ceiling covers this stretch.
UNDER = (200.0, 400.0)


def _lane(gap: float) -> HullField:
    ground = (-300.0, -200.0, -20.0, 900.0, 200.0, 0.0)
    roof = (UNDER[0], -200.0, gap, UNDER[1], 200.0, gap + 40.0)
    return build_field(_boxes(ground, roof), np.array([-280.0, -180.0, 880.0, 180.0]), (-100.0, 300.0))


@jax.jit
def _run(grid: Any, state: Any, orders: Any, times: Any) -> Any:
    """Walk along +x in the ordered stances: the (x, stance, speed) of each step."""
    blank = jax.tree.map(lambda a: a[0], idle_intents(1))
    nowhere = jnp.zeros((1, 3), jnp.float32)

    def one(state: Any, item: Any) -> Any:
        order, now = item
        intent = blank._replace(
            has_move_point=jnp.bool_(True),
            move_point=jnp.asarray([10000.0, 0.0, 0.0], jnp.float32),
            crouch=order == CROUCH,
            prone=order == PRONE,
        )
        new = motor_step(
            state, intent, now, DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False), jax.random.key(0),
            body_fits=hullfield.body_fits(grid, state.position),
        )  # fmt: skip
        height = jnp.asarray(hullfield.STANCE_HEIGHTS)[new.stance]
        place = hullfield.hull_move_substeps(grid, state.position, new.position, height)
        return new._replace(position=place), (place[0], new.stance, (place[0] - state.position[0]) / DT)

    return jax.lax.scan(one, state, (orders, times))[1]


def _walk(gap: float, x: float, stance: int, orders: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    field = _lane(gap)
    state = motor_state([x, 0.0, 0.0])._replace(
        eye=jnp.float32(STAND_EYE_HEIGHT),
        stance=jnp.int32(stance),
        stance_until=jnp.float32(NEVER),
        stance_from=jnp.int32(stance),
        prone_ready_at=jnp.float32(NEVER),
        crawl_time=jnp.float32(0.0),
    )
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    times = jnp.arange(len(orders), dtype=jnp.float32) * DT + 5.0
    out = _run(grid, state, jnp.asarray(orders, jnp.int32), times)
    x_, stances, speeds = (np.asarray(leaf) for leaf in out)
    return x_, stances, speeds


# The engine check: the lowest gap each stance passes, and the highest one that stops it.
@pytest.mark.parametrize(
    ("stance", "passes", "stops"), [(STAND, 76.0, 72.0), (CROUCH, 52.0, 48.0), (PRONE, 28.0, 24.0 - 1.0)]
)
def test_a_body_passes_the_measured_gap_of_its_stance_and_not_a_lower_one(
    stance: int, passes: float, stops: float
) -> None:
    far = _walk(passes, 150.0, stance, [stance] * 60)[0][-1]
    assert far > UNDER[1]
    held = _walk(stops, 150.0, stance, [stance] * 60)[0][-1]
    assert held < UNDER[0]


def test_a_crouched_bot_stands_up_only_once_it_is_out_from_under_a_low_ceiling() -> None:
    x, stances, speeds = _walk(60.0, 150.0, CROUCH, [CROUCH] * 10 + [STAND] * 40)
    under = (x > UNDER[0]) & (x < UNDER[1])
    assert under[10]
    assert (stances[under] == CROUCH).all()
    np.testing.assert_allclose(speeds[under], 108.0, atol=0.1)
    assert stances[-1] == STAND
    assert speeds[-1] == pytest.approx(170.0, abs=0.1)
    # Under a ceiling that a standing body passes, it stands at once.
    _, stances, _ = _walk(76.0, 150.0, CROUCH, [CROUCH] * 10 + [STAND] * 10)
    assert stances[10] == STAND


def test_a_prone_bot_gets_up_as_far_as_the_ceiling_lets_it() -> None:
    at = 300.0
    assert _walk(60.0, at, PRONE, [STAND])[1][0] == CROUCH
    assert _walk(40.0, at, PRONE, [STAND])[1][0] == PRONE
    assert _walk(40.0, at, PRONE, [CROUCH])[1][0] == PRONE
    assert _walk(100.0, at, PRONE, [STAND])[1][0] == STAND


def test_level0_keeps_a_crouched_learner_down_under_a_low_ceiling() -> None:
    config = Level0Config(batch=2, episode_seconds=2.0, map_seeds=2, crouch=True)
    state, _ = reset(jax.random.key(0), config)
    field = _lane(60.0)
    maps = state.hull_heights.shape[0]
    heights, origin = hullfield.pack_fields(
        *(np.stack([np.asarray(leaf)] * maps) for leaf in (field.floors, field.free, field.origin))
    )
    # The first learner is under the ceiling, the second in the open.
    learners = jnp.asarray([[300.0, 0.0, 0.0], [600.0, 0.0, 0.0]], jnp.float32)
    state = state._replace(
        hull_heights=jnp.asarray(heights),
        hull_origin=jnp.asarray(np.asarray(origin))[state.map_id],
        has_hull=jnp.ones(2, jnp.bool_),
        motors=state.motors._replace(
            position=state.motors.position.at[:, 0].set(learners), stance=state.motors.stance.at[:, 0].set(CROUCH)
        ),
    )
    out = step(state, idle_intents(2)).state
    assert np.asarray(out.motors.stance)[:, 0].tolist() == [CROUCH, STAND]


def _crawls_then_stands(params: Any, carry: Any, own: Any, order: Any) -> Any:
    """Run east; prone until 1.5 s, then an order to stand."""
    del params
    east = own.position + jnp.asarray([1000.0, 0.0, 0.0])
    order = order._replace(has_move_point=jnp.bool_(True), move_point=east, prone=own.now < 1.5)
    return to_intents(order), carry


def test_level1_crawls_under_a_ceiling_and_stays_down_until_it_is_out() -> None:
    ground = (-800.0, -300.0, -20.0, 800.0, 300.0, 0.0)
    # The first learner of the first round starts at x 512.5 and crawls under a ceiling that only a prone body passes.
    roof = (532.0, -300.0, 30.0, 700.0, 300.0, 200.0)
    field = build_field(_boxes(ground, roof), np.array([-780.0, -280.0, 780.0, 280.0]), (-100.0, 300.0))
    plug = Level0Plug(_crawls_then_stands, switches=Level0Switches(crouch=True))
    env = Level1Env(_region_map(), _config(1), 3, explosive_tables=_tables(), level0=plug, hull_field=field)
    for _ in range(26):
        env.step(no_action_batch(env))
    state = env.batch.state
    assert np.asarray(env.batch.alive)[0, 0]
    assert np.asarray(state["positions"])[0, 0, 0] > 532.0
    prone = np.asarray(state["prone"])[:, : env.learners]
    assert prone[0, 0]
    assert not prone[0, 1]
