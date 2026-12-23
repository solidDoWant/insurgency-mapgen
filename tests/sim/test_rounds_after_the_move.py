"""At level 0 all bots move first, and then the rounds of the step meet each other bot at its new place."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_damage
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import Level0State, sight_clear, step
from tests.sim.test_level0_walls import APART, CONFIG, _scene

BATCH = CONFIG.batch
WALK = 16.0  # half the width of a body, less than what a bot walks in a step


def _walking(state: Level0State, first: Any, last: Any) -> Level0State:
    """`state` with a target that walks from `first` to `last` and never fires."""
    passive = state.target_gun_table._replace(cutoff=jnp.zeros_like(state.target_gun_table.cutoff))
    return state._replace(
        motors=state.motors._replace(position=state.motors.position.at[:, 1].set(first)),
        target_route=jnp.broadcast_to(last, state.target_route.shape),
        target_gun_table=passive,
    )


def _hold(**more: Any) -> Any:
    """The learner holds its trigger on the target and leaves its view alone."""
    return idle_intents(BATCH)._replace(
        fire=jnp.ones(BATCH, jnp.bool_),
        aim_at=jnp.ones(BATCH, jnp.int32),
        view_change=jnp.zeros((BATCH, 2), jnp.float32),
        **more,
    )


def _toward(state: Level0State, places: Any) -> Level0State:
    """`state` with the learner's view on the target, as the two stand at `places` (batch x 2 x 3)."""
    way = places[:, 1] - places[:, 0]
    yaw = jnp.degrees(jnp.arctan2(way[:, 1], way[:, 0]))
    return state._replace(motors=state.motors._replace(yaw=state.motors.yaw.at[:, 0].set(yaw)))


def _step_at_new_place(state: Level0State, held: Any) -> tuple[Level0State, np.ndarray[Any, Any]]:
    """The state after a step that starts with the learner's view on the place that the target reaches in it, and the
    health the target loses. The walk does not depend on the view, so a first try gives the place."""
    after = step(_toward(state, step(state, held).state.motors.position), held).state
    return after, np.asarray(state.target_health - after.target_health)


def _by_distance(state: Level0State) -> Level0State:
    """`state` with guns that lose so much damage on the way that one step of a bot changes it by some points."""
    far = jnp.linspace(0.0, 400.0, state.hit_model.distances.shape[-1])
    learners, targets = (
        model._replace(
            distances=jnp.broadcast_to(far, model.distances.shape),
            damages=jnp.broadcast_to(40.0 - far / 16.0, model.damages.shape),
        )
        for model in (state.hit_model, state.target_hit_model)
    )
    return state._replace(hit_model=learners, target_hit_model=targets)


def _damage_at(state: Level0State) -> float:
    """The health that a round of `_by_distance` in the chest takes, as far as the two bots stand apart."""
    apart = float(jnp.linalg.norm(state.motors.position[0, 0] - state.motors.position[0, 1]))
    factor = float(state.hit_model.factors[0, bullet_damage.HIT_GROUPS.index("chest")])
    return float(bullet_damage.health_taken(np.float32((40.0 - apart / 16.0) * factor)))


def peek(out: bool) -> tuple[np.ndarray[Any, Any], ...]:
    """The learner holds its trigger on a target that steps out from behind the end of a wall, or back behind it. For
    each step (12, the first one draws the gun) and episode: whether a round hits, whether a round leaves, and whether
    the line at the new places is open."""
    # A wall that stops every round ends beside the line of fire. The target walks past its end.
    state, _ = _scene((-40.0, -200.0, 0.0, 40.0, 20.0, 200.0), material=None)
    hidden, shown = (jnp.array([-APART / 2, y, 0.0]) for y in (0.0, 160.0))
    first, last = (hidden, shown) if out else (shown, hidden)
    # Each episode starts a little further on, so that the walks pass the end of the wall at other parts of a step.
    begin = first + (last - first) * jnp.arange(BATCH)[:, None] / (32.0 * BATCH)
    state, held = _walking(state, begin, last), _hold()
    grid = (state.sight_solid, state.sight_origin[0], jnp.int32(0))
    chest = jnp.array([0.0, 0.0, float(state.hit_model.aim_height)])
    open_line = jax.vmap(lambda a, b: sight_clear(grid, a + jnp.array([0.0, 0.0, 64.0]), b + chest))
    hits, free, fired = [], [], []
    for _ in range(12):
        full = state.gun["clip"][:, 0]
        state, lost = _step_at_new_place(state, held)
        hits.append(lost > 0.0)
        fired.append(np.asarray(state.gun["clip"][:, 0] < full))
        free.append(np.asarray(open_line(state.motors.position[:, 0], state.motors.position[:, 1])))
    return np.array(hits), np.array(fired), np.array(free)


@pytest.mark.parametrize("out", [True, False], ids=["steps_out", "steps_back"])
def test_a_hit_needs_an_open_line_at_the_places_after_the_move(out: bool) -> None:
    hit, shot, clear = peek(out)
    # The gun's cycle is a little longer than a step, so a step now and then has no round.
    assert shot[1:].mean() > 0.8
    assert (clear[1:] != clear[:-1]).sum() == BATCH
    # The line of the new places decides at once, also in the step in which it opens or closes.
    assert np.array_equal(hit[1:], clear[1:] & shot[1:])


@pytest.mark.parametrize("way", [(0.0, 1.0), (1.0, 1.0), (-1.0, 1.0)], ids=["across", "nearer", "away"])
def test_only_a_view_on_the_new_place_hits_a_target_that_walks(way: tuple[float, float]) -> None:
    start = jnp.array([-APART / 2, 0.0, 0.0])
    goal = start + jnp.array([*way, 0.0]) * 80.0
    state, held = _walking(_scene()[0], start, goal), _hold()
    # A round that hits slows the target, so the learner draws its gun and holds its fire until the step that counts.
    for _ in range(2):
        state, _ = _step_at_new_place(state, held._replace(fire=jnp.zeros(BATCH, jnp.bool_)))
    old = state.motors.position
    ahead, lost = _step_at_new_place(state, held)
    moved = np.asarray(jnp.linalg.norm(ahead.motors.position[:, 1] - old[:, 1], axis=1))
    assert (moved > WALK).all()
    assert (lost > 0.0).all()
    behind = step(_toward(state, old), held).state
    # A target that walks away at a slant moves less than half its width across the line of fire.
    assert ((state.target_health - behind.target_health > 0.0) == (way[0] < 0.0)).all()


@pytest.mark.parametrize("nearer", [True, False])
def test_a_round_has_the_damage_of_the_distance_after_the_move(nearer: bool) -> None:
    start = jnp.array([-APART / 2, 0.0, 0.0])
    state = _walking(_scene()[0], start, start + jnp.array([80.0 if nearer else -80.0, 0.0, 0.0]))
    state, held = _by_distance(state), _hold()
    for _ in range(3):
        before = _damage_at(state)
        state, lost = _step_at_new_place(state, held)
        expected = _damage_at(state)
        assert lost.tolist() == [expected] * BATCH
    assert before != expected


@pytest.mark.parametrize("nearer", [True, False])
def test_the_targets_rounds_have_the_damage_of_the_distance_after_the_learners_move(nearer: bool) -> None:
    state, held = _by_distance(_scene()[0]), _hold()
    start = state.motors.position[:, 0]
    point = start + jnp.array([-90.0 if nearer else 90.0, 0.0, 0.0])
    held = held._replace(has_move_point=jnp.ones(BATCH, jnp.bool_), move_point=point)
    compared = 0
    for _ in range(12):
        result = step(state, held)
        before, expected = _damage_at(state), _damage_at(result.state)
        state, taken = result.state, np.asarray(result.info.taken)
        if (taken > 0.0).any() and before != expected:
            compared += 1
            assert taken.tolist() == [expected] * BATCH
    assert compared >= 2
