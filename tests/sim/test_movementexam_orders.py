"""The movement exam grades the ordered speed, stance and path of each episode."""

from __future__ import annotations

import functools
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import movementexam
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, scripted_policy, walking_policy
from mapgen.sim.movement import CROUCH_RUN_SPEED, CROUCH_WALK_SPEED, RUN_SPEED, WALK_SPEED
from tests.sim.test_movementexam import SEED, _maps

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

TRAINING = Level0Config(episode_seconds=5.0, orders=True, order_stage="movement", crouch=True)


def _follows_the_order(obs: Observation, key: jax.Array) -> IntentArrays:
    """The walking controller at the ordered speed and in the ordered stance."""
    assert obs.order is not None
    return walking_policy(obs, key)._replace(speed=obs.order.speed, crouch=obs.order.crouch)


def _ignores_the_order(obs: Observation, key: jax.Array) -> IntentArrays:
    """The walking controller at the run speed, standing, whatever the order says."""
    batch = obs.time.shape[0]
    return walking_policy(obs, key)._replace(
        speed=jnp.full(batch, RUN_SPEED, jnp.float32), crouch=jnp.zeros(batch, jnp.bool_)
    )


@functools.cache
def _sit(policy: object) -> dict[str, float]:
    return movementexam.sit(policy, replace(TRAINING, batch=64), SEED, _maps())  # type: ignore[arg-type]


def test_a_policy_that_follows_the_order_holds_its_speed_and_stance() -> None:
    scores = _sit(_follows_the_order)
    assert scores["speed_held"] >= 0.8
    assert scores["stance_held"] >= 0.9


def test_a_policy_that_ignores_the_ordered_speed_and_stance_is_graded_down() -> None:
    followed, ignored = _sit(_follows_the_order), _sit(_ignores_the_order)
    for gait in ("stand_walk", "crouch_walk", "crouch_run"):
        assert ignored[f"speed_held_{gait}"] < 0.2 < followed[f"speed_held_{gait}"]
    assert ignored["stance_held_crouch_walk"] < 0.2 < followed["stance_held_crouch_walk"]
    assert ignored["speed_held"] < followed["speed_held"] - 0.3


def test_the_time_ratio_is_the_time_over_the_time_of_the_ordered_gait_along_the_path() -> None:
    scores = _sit(_follows_the_order)
    # A bot that goes as ordered takes about the time the path needs at the ordered speed.
    assert 0.8 <= scores["time_ratio"] <= 1.6
    # A walk order met with a run takes under the walk's time.
    assert _sit(_ignores_the_order)["time_ratio_stand_walk"] < 0.75 * scores["time_ratio_stand_walk"]


@pytest.mark.parametrize(
    ("speed", "crouch", "label"),
    [
        (WALK_SPEED, False, "stand_walk"),
        (RUN_SPEED, False, "stand_run"),
        (CROUCH_WALK_SPEED, True, "crouch_walk"),
        (CROUCH_RUN_SPEED, True, "crouch_run"),
    ],
)
def test_each_ordered_gait_has_its_label(speed: float, crouch: bool, label: str) -> None:
    assert movementexam.gait_label(speed, crouch) == label


def test_the_scores_of_a_run_without_orders_have_no_order_numbers() -> None:
    scores = movementexam.sit(scripted_policy, replace(TRAINING, orders=False), SEED, _maps())
    assert not [k for k in scores if k.startswith(("speed_held", "stance_held", "time_ratio"))]


def test_the_order_scores_are_the_same_bytes_for_a_seed() -> None:
    first = movementexam.sit(_follows_the_order, TRAINING, SEED, _maps())
    assert movementexam.sit(_follows_the_order, TRAINING, SEED, _maps()) == first
    assert np.isfinite(first["speed_held"])
