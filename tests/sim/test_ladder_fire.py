"""A player on a ladder fires no round, and a standing eye is 69 units above the feet."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze import objective_profile
from mapgen.model import sightlines
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import explosive_use, jaxbatch, level0env, level1env, level1recall
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxmotor import STAND_EYE_HEIGHT, idle_intents, motor_state, motor_step
from mapgen.sim.level0env import scripted_policy
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.map import eye_height as area_eye_height
from mapgen.sim.settings import Level0Knobs
from mapgen.sim.sightfield import grid_of
from mapgen.spec import rays
from tests.sim.support import BACKENDS, engagement, new_batch, with_rays_like_nav
from tests.sim.test_hullfield import _field
from tests.sim.test_level0_ladders import _config, _reset

DT = 1 / 16


def _fires(climbing: bool) -> bool:
    state = motor_state((0.0, 0.0, 0.0), knobs=Level0Knobs(reaction_time=0.0, aim_spread=0.0, tracking_lag=0.0))
    one = jax.tree.map(lambda x: x[0], idle_intents(1))
    one = one._replace(aim_at=jnp.int32(1), fire=jnp.bool_(True), view_change=jnp.zeros(2, jnp.float32))
    agents = np.array([[0.0, 0.0, 0.0], [400.0, 0.0, 0.0]], np.float32)
    out = motor_step(
        state, one, 0.0, DT, agents, np.ones(2, bool), jnp.zeros(3, jnp.float32), False, jax.random.key(3),
        climbing=climbing,
    )  # fmt: skip
    return bool(out.fired)


def test_a_motor_on_a_ladder_fires_no_round_and_off_it_fires() -> None:
    assert _fires(False)
    assert not _fires(True)


def test_the_learner_fires_no_round_on_a_ladder_in_level_0() -> None:
    config = replace(_config(True), with_target=True)
    state, obs = _reset(config)
    on_ladder, off_ladder = 0, 0
    for k in jax.random.split(jax.random.key(9), config.steps):
        action = scripted_policy(obs, k)._replace(fire=jnp.ones(config.batch, jnp.bool_))
        climbing = np.asarray(state.climb_link)[:, 0] >= 0
        result = level0env.step(state, action)
        state, obs = result.state, result.observation
        fired = np.asarray(state.motors.fired)[:, 0]
        assert not fired[climbing].any()
        on_ladder += int(climbing.sum())
        off_ladder += int(fired[~climbing].sum())
    assert on_ladder > 0
    assert off_ladder > 0


def test_a_crouch_held_on_a_ladder_lowers_the_eye_only_after_the_ladder() -> None:
    config = replace(_config(True), crouch=True)
    state, obs = _reset(config)
    on_ladder = low_after = 0
    was_climbing = np.zeros(config.batch, bool)
    for k in jax.random.split(jax.random.key(9), config.steps):
        action = scripted_policy(obs, k)
        climbing = np.asarray(state.climb_link)[:, 0] >= 0
        # The crouch goes down on the ladder and stays down. A crouched player does not get onto one.
        was_climbing |= climbing
        result = level0env.step(state, action._replace(crouch=action.crouch | was_climbing))
        state, obs = result.state, result.observation
        eye = np.asarray(state.motors.eye)[:, 0]
        still = climbing & (np.asarray(state.climb_link)[:, 0] >= 0)
        assert (eye[still] == STAND_EYE_HEIGHT).all()
        on_ladder += int(still.sum())
        low_after += int((eye[was_climbing & ~climbing] < STAND_EYE_HEIGHT).sum())
    assert on_ladder > 0
    assert low_after > 0


def test_a_standing_eye_is_69_above_the_feet_in_every_model() -> None:
    assert EYE_HEIGHT == 69.0
    assert STAND_EYE_HEIGHT == 69.0
    area = SimArea(0, (0.0, 0.0, 0.0), 0, ((0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0)), None)
    assert area_eye_height(area) == 69.0
    assert float(level0env.eye_height(motor_state([0.0, 0.0, 0.0]))) == 69.0


def _map() -> SimMap:
    """A wide ramp (area 5) and a roof above it (area 7), joined by a ladder, the two in sight of each other."""
    ramp_corners = ((100, 100, 0), (300, 100, 0), (300, 260, 40), (100, 260, 40))
    roof_corners = ((150, 300, 200), (250, 300, 200), (250, 400, 200), (150, 400, 200))
    areas = (
        SimArea(5, (200.0, 180.0, 20.0), 0, ramp_corners, None),
        SimArea(7, (200.0, 350.0, 200.0), 0, roof_corners, None),
    )
    edges = (SimEdge(5, 7, 200.0, 2.0, "ladder"), SimEdge(7, 5, 200.0, 2.0, "ladder"))
    sees = {5: [7], 7: [5]}
    return with_rays_like_nav(SimMap("ladder_map", 2, areas, edges, visibility_matrix([5, 7], sees), ()))


def _deaths(backend: str) -> tuple[int, int]:
    """In rounds where an attacker climbs a ladder towards a defender in sight: the rounds the defender died in while
    the attacker was on the ladder, and the rounds the attacker died in. An attacker that reaches the roof may shoot."""
    batch = new_batch(
        backend,
        _map(),
        [AgentSpec(team=2, routes=((5, 7),)), AgentSpec(team=3, routes=((7,),))],
        seed=0,
        rounds=200,
        time_limit=20.0,
        hooks=(engagement(backend, ["rifle", "rifle"]),),
    )
    shot_from_ladder = np.zeros(200, bool)
    alive = np.asarray(batch.alive).copy()
    while not batch.finished:
        batch.step()
        now = np.asarray(batch.alive).copy()
        # A bot moves first and shoots after, so this is the ladder state its round was fired in.
        shot_from_ladder |= np.asarray(batch.state["climbing"])[:, 0] & alive[:, 1] & ~now[:, 1]
        alive = now
    return int(shot_from_ladder.sum()), int((~alive[:, 0]).sum())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_climber_in_a_level_1_round_is_shot_at_and_shoots_nothing(backend: str) -> None:
    defender, attacker = _deaths(backend)
    assert attacker > 0, "the defender does fire, so the engagement is live"
    assert defender == 0


def test_a_standing_eye_sees_over_a_66_unit_wall_in_level_0() -> None:
    field = _field((-10.0, -200.0, 0.0, 10.0, 200.0, 66.0))
    grid = grid_of(field)
    standing = jnp.array([100.0, 0.0, 69.0])
    other = jnp.array([-100.0, 0.0, 69.0])
    assert bool(level0env.sight_clear(grid, standing, other))
    assert not bool(level0env.sight_clear(grid, standing, jnp.array([-100.0, 0.0, 44.0])))


def test_the_level_1_and_analyzer_eyes_are_the_same_69() -> None:

    modules = (jaxbatch, level1recall, explosive_use, objective_profile, sightlines)
    assert [getattr(m, "EYE_HEIGHT") for m in modules] == [69.0] * len(modules)  # noqa: B009
    assert rays.EYE_STANDING == 69
