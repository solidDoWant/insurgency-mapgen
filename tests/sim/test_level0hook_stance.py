"""The stance, lean and slide of a level 0 in level 1: what the batch sees and hits, and what level 0 reads back."""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.hullfield import build_field
from mapgen.sim.jaxmotor import (
    CROUCH_EYE_HEIGHT,
    CROUCH_SECONDS,
    STAND_EYE_HEIGHT,
    IntentArrays,
)
from mapgen.sim.level0hook import (
    Level0Input,
    Level0Switches,
)
from mapgen.sim.level0order import (
    Order,
    to_intents,
)
from mapgen.sim.level1env import (
    Level0Plug,
    Level1Env,
)
from mapgen.sim.movement import SPRINT_SPEED
from tests.sim.test_hullfield import _boxes
from tests.sim.test_level0hook import LEAN_AND_CROUCH, _dealt_by_step, _env_of, _motor, _order, _play, _plug
from tests.sim.test_level1env import _config, _region_map, _tables, no_action_batch


def _read_crouched(env: Level1Env) -> np.ndarray[Any, Any]:
    """Whether each learner's level 0 read itself crouched at its last decision (the carry of `_crouches`)."""
    hook = env._level0_hook
    assert hook is not None
    state = env.batch.hook_state[0]
    tree = jax.tree_util.tree_unflatten(hook._tree, [state[n] for n in hook._names])
    read: np.ndarray[Any, Any] = np.asarray(tree["carry"].net.crouched)
    return read


def _sprints_and_slides(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """Sprints east and asks for a slide every step."""
    del params, order
    out = to_intents(_order())._replace(
        move_to=jnp.int32(-1),
        has_move_point=jnp.bool_(True),
        move_point=own.position + jnp.asarray([2000.0, 0.0, 0.0]),
        speed=jnp.float32(SPRINT_SPEED),
        slide=jnp.bool_(True),
    )
    return out, carry


def test_level0s_stance_goes_into_the_batch_and_back_into_its_input() -> None:
    env = _play(_plug("crouches", Level0Switches(crouch=False)), ticks=2)
    learners = env.learners
    alive = np.asarray(env.batch.alive)[:, :learners]
    assert alive.any()
    assert (np.asarray(env.batch.state["crouched"])[:, :learners] == alive).all()
    # Without the crouch switch the motor has no eye state, and level 0 reads itself standing, as in its own
    # environment (`level0env.is_crouched`).
    assert not _read_crouched(env)[alive].any()
    low = _env_of(_plug("crouches", LEAN_AND_CROUCH))
    for _ in range(math.ceil(CROUCH_SECONDS / TICK) + 1):
        low.step(no_action_batch(low))
    # With it, once the eye has gone down, level 0 reads the motor's low stance.
    alive = np.asarray(low.batch.alive)[:, :learners]
    assert alive.any()
    assert _read_crouched(low)[alive].all()
    standing = _play(_plug("scripted"), ticks=2)
    assert not np.asarray(standing.batch.state["crouched"])[:, :learners].any()


def test_the_batch_sees_from_the_eye_the_motor_lowered() -> None:
    low = _env_of(_plug("crouches", LEAN_AND_CROUCH))
    for _ in range(math.ceil(CROUCH_SECONDS / TICK) + 1):
        low.step(no_action_batch(low))
    learners = low.learners
    alive = np.asarray(low.batch.alive)[:, :learners]
    assert alive.any()
    # The batch's sight looks from where the hook says each eye is: the learners' crouched eyes, the others' standing.
    offset = np.asarray(low.batch.state["eye_offset"])
    assert offset[:, :learners, 2][alive] == pytest.approx(CROUCH_EYE_HEIGHT)
    assert offset[:, learners:, 2] == pytest.approx(STAND_EYE_HEIGHT)
    standing = _play(_plug("scripted"), ticks=2)
    assert np.asarray(standing.batch.state["eye_offset"])[:, :learners, 2] == pytest.approx(STAND_EYE_HEIGHT)


def _shot_from(plug: Level0Plug, ticks: int = 10) -> np.ndarray[Any, Any]:
    """How far each living learner's shot start is from its position after `ticks` steps."""
    env = _play(plug, ticks)
    learners = env.learners
    state = env.batch.state
    alive = np.asarray(env.batch.alive)[:, :learners]
    offset: np.ndarray[Any, Any] = (
        np.asarray(state["shot_from"])[:, :learners] - np.asarray(state["positions"])[:, :learners]
    )
    return offset[alive]


def test_a_level0_lean_moves_the_learners_shot_start_and_the_rounds_that_land() -> None:
    lean = LEAN_AND_CROUCH
    # The opponents only stand there, so that every learner lives to fire, in enough rounds for some to hit.
    # The lean puts the shot start off the line to the opponent, so the two learners land different rounds. Both kill
    # it in the end, so compare step by step.
    leaning = _dealt_by_step(_plug("leans right", lean), opponents="passive", rounds=8)
    upright = _dealt_by_step(_plug("scripted", lean), opponents="passive", rounds=8)
    assert sum(leaning) > 0.0
    assert sum(upright) > 0.0
    assert leaning != upright, (leaning, upright)
    # With the lean switch off, the same order to lean changes no round. Both play without the pillar.
    off = _dealt_by_step(_plug("scripted"), opponents="passive", rounds=8)
    assert sum(off) > 0.0
    assert _dealt_by_step(_plug("leans right"), opponents="passive", rounds=8) == off
    # The shot start moves to the side of a leaning learner only, and only with the lean switch.
    assert (np.linalg.norm(_shot_from(_plug("leans right", lean)), axis=-1) > 5.0).all()
    assert (_shot_from(_plug("leans right")) == 0.0).all()
    assert (_shot_from(_plug("scripted", lean)) == 0.0).all()


def _hits_taken_behind_the_pillar(plug: Level0Plug, ticks: int = 80) -> float:
    """The health that the first learner of the first round loses to the opponent on the other side of the pillar."""
    env = _env_of(plug, episode_seconds=9.0)
    # The two are alone in their round: the second opponent stands where it shoots past the pillar.
    alive = np.array(env.batch.state["alive"])
    alive[0, [1, 3]] = False
    env.batch.state["alive"] = alive
    return float(sum(np.asarray(env.step(no_action_batch(env)).taken)[0, 0] for _ in range(ticks)))


def test_a_pillar_hides_an_upright_learner_and_not_a_leaning_one() -> None:
    # The learners hold their fire, so the opponent lives, and the round is long enough for it to draw its gun.
    lean = LEAN_AND_CROUCH
    assert _hits_taken_behind_the_pillar(_plug("holds fire", lean)) == 0.0
    assert _hits_taken_behind_the_pillar(_plug("leans right, holds fire", lean)) > 0.0


def _learners_crouched(env: Level1Env) -> np.ndarray[Any, Any]:
    crouched: np.ndarray[Any, Any] = np.asarray(env.batch.state["crouched"])[:, : env.learners]
    return crouched


def test_with_the_crouch_switch_a_learner_counts_as_crouched_only_once_its_eye_has_gone_down() -> None:
    env = _env_of(_plug("crouches", LEAN_AND_CROUCH))
    env.step(no_action_batch(env))
    # One step is less than half of the crouch time: the eye is still nearer the standing height.
    assert TICK < CROUCH_SECONDS / 2
    assert not _learners_crouched(env).any()
    for _ in range(math.ceil(CROUCH_SECONDS / TICK) - 1):
        env.step(no_action_batch(env))
    alive = np.asarray(env.batch.alive)[:, : env.learners]
    assert alive.any()
    assert (_learners_crouched(env) == alive).all()


@functools.cache
def _slide_run(slide: bool) -> tuple[bool, bool]:
    """Learners that sprint east on open ground and ask for a slide every step, with the stage's slide switch and level
    0's crouch switch: whether any learner slid, and whether the first learner of the first round counted as crouched
    at some step."""
    stage = LEVEL1[1].stage
    stage = dataclasses.replace(stage, features=dataclasses.replace(stage.features, slide=slide))
    ground = (-3000.0, -300.0, -20.0, 3000.0, 300.0, 0.0)
    # A wall between the first learner of the first round (x 512.5, running east) and the opponent at x 262.5
    # hides it, so it lives through its sprint and the slide after it.
    wall = (380.0, -300.0, 0.0, 400.0, 300.0, 300.0)
    field = build_field(_boxes(ground, wall), np.array([-2980.0, -280.0, 2980.0, 280.0]), (-100.0, 300.0))
    config = dataclasses.replace(_config(1), stage=stage)
    plug = Level0Plug(_sprints_and_slides, switches=Level0Switches(crouch=True))
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables(), level0=plug, hull_field=field)
    crouched = False
    for _ in range(25):
        env.step(no_action_batch(env))
        crouched |= bool(_learners_crouched(env)[0, 0])
    assert np.asarray(env.batch.alive)[0, 0]
    return bool((~np.isnan(np.asarray(_motor(env).slide_since))).any()), crouched


def test_a_slide_intent_slides_only_with_the_stage_slide_switch() -> None:
    assert _slide_run(True)[0]
    assert not _slide_run(False)[0]


def test_with_the_crouch_switch_a_slide_counts_as_crouched_without_a_crouch_intent() -> None:
    assert _slide_run(True)[1]
    assert not _slide_run(False)[1]
