"""The movement exam compares a slide with the measured one: its distance and its seconds."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import movementexam, weightmotion
from mapgen.sim.curriculum import LEVEL0_STAGE
from mapgen.sim.features import CurriculumStage
from mapgen.sim.jaxmotor import SLIDE_DISTANCE, SLIDE_SECONDS, IntentArrays, slide_distance, slide_seconds
from mapgen.sim.level0env import Level0Config, Observation, Policy, scripted_policy
from mapgen.sim.movement import SPRINT_SPEED
from mapgen.sim.regions import Region

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

STEP = 0.1
CONFIG = Level0Config(
    batch=16,
    episode_seconds=6.0,
    dt=STEP,
    stage=CurriculumStage("slide", replace(LEVEL0_STAGE.features, slide=True)),
    crouch=True,
    holdout=False,
)


def _long_flat_line() -> Region:
    n = 200
    centers = np.array([[100.0 * i, 0.0, 0.0] for i in range(n)], np.float32)
    neighbors = tuple(tuple(j for j in (i - 1, i + 1) if 0 <= j < n) for i in range(n))
    kinds = {(i, i + 1): "walk" for i in range(n - 1)} | {(i + 1, i): "walk" for i in range(n - 1)}
    return Region("long", 0, tuple(range(n)), centers, neighbors, np.ones((n, n), np.bool_), kinds)


def _sprints_then_crouches(after: float, *, turns: bool = True) -> Policy:
    """A sprint along the route, and crouch `after` seconds. Without `turns` the bot has no view of its own."""

    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        base = scripted_policy(obs, key)
        ahead = obs.waypoint - obs.position
        # The bot looks along its walk: a sprint goes forward only.
        turn = (jnp.degrees(jnp.arctan2(ahead[:, 1], ahead[:, 0])) - obs.yaw + 180.0) % 360.0 - 180.0
        ahead = ahead / jnp.maximum(jnp.linalg.norm(ahead, axis=-1, keepdims=True), 1e-6)
        if not turns:
            base = base._replace(
                aim_at=jnp.full_like(base.aim_at, -1), has_aim_point=jnp.zeros_like(base.has_aim_point)
            )
        return base._replace(
            move_point=obs.position + 3000.0 * ahead,
            speed=jnp.full_like(obs.time, SPRINT_SPEED),
            # A held trigger ends a sprint.
            fire=jnp.zeros_like(base.fire),
            view_change=jnp.stack([turn, jnp.zeros_like(turn)], axis=-1) if turns else None,
            crouch=obs.time >= after,
            slide=obs.time >= after,
        )

    return policy


def _scores(policy: object) -> dict[str, float]:
    config = replace(CONFIG, fixed_maps=(_long_flat_line(),))
    return movementexam.slide_scores(policy, config, 3)  # type: ignore[arg-type]


def test_a_sprint_then_crouch_slides_the_games_distance_in_the_games_time() -> None:
    # The bots turn along their run and speed up from a stand first, then sprint long enough for a slide.
    scores = _scores(_sprints_then_crouches(2.6))
    assert scores["slide_started"] >= 0.8  # a start near the end of the line has no room to sprint
    # The kits have no weight in the theater, so they slide faster and longer than the measured slide.
    *_, speed, time = weightmotion.curves_at(0.0)
    seconds = slide_seconds(time)
    distance = float(slide_distance(seconds, speed, time))
    assert distance > 1.5 * SLIDE_DISTANCE
    assert seconds == pytest.approx(SLIDE_SECONDS + 0.1)
    assert scores["slide_distance"] == pytest.approx(distance, rel=0.02)
    assert abs(scores["slide_seconds"] - seconds) <= STEP
    assert movementexam.slide_matches_measured(scores)


def test_without_the_weight_the_slide_is_the_measured_one() -> None:
    config = replace(CONFIG, weight_motion=False, fixed_maps=(_long_flat_line(),))
    # Without weight a bot changes its direction at once, and this policy's turns, which come late, make it zigzag.
    scores = movementexam.slide_scores(_sprints_then_crouches(2.6, turns=False), config, 3)
    assert scores["slide_distance"] == pytest.approx(SLIDE_DISTANCE, rel=0.02)
    assert abs(scores["slide_seconds"] - SLIDE_SECONDS) <= STEP


def test_a_crouch_before_the_sprint_is_long_enough_makes_no_slide() -> None:
    scores = _scores(_sprints_then_crouches(0.9))
    assert scores["slide_started"] == 0.0
    assert not movementexam.slide_matches_measured(scores)


def test_a_policy_that_never_crouches_makes_no_slide() -> None:
    scores = _scores(_sprints_then_crouches(1e9))
    assert scores == {"slide_started": 0.0}
    assert not movementexam.slide_matches_measured(scores)


def test_slide_scores_that_stray_from_the_measured_slide_do_not_match() -> None:
    near = {"slide_distance_error": 0.1, "slide_seconds_error": 0.1}
    assert movementexam.slide_matches_measured(near)
    assert not movementexam.slide_matches_measured({**near, "slide_distance_error": 0.11})
    assert not movementexam.slide_matches_measured({**near, "slide_seconds_error": 0.11})


def test_the_slide_scores_are_the_same_for_a_seed() -> None:
    assert _scores(_sprints_then_crouches(2.6)) == _scores(_sprints_then_crouches(2.6))
