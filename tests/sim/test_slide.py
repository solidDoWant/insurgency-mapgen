"""The slide as a level-0 movement skill: the measured profile, its conditions and its feature switch."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import trainer
from mapgen.sim.curriculum import LEVEL0_STAGE
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.jaxmotor import MotorState, idle_intents, motor_state, motor_step
from mapgen.sim.level0env import Level0Config, _taught, reset, rollout, scripted_policy
from mapgen.sim.limits import MAX_SPEED

DT = 1 / 64
FAR = 1e6  # a move target the bot never reaches
# The measured slide (flat ground and down a 15 degree slope): 136.7 units in 0.531 s.
MEASURED_DISTANCE = 136.7
MEASURED_SECONDS = 0.531


def _step(
    state: MotorState,
    now: float,
    *,
    slide: bool = False,
    crouch: bool = False,
    move: bool = True,
    off: bool | None = None,
) -> MotorState:
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(
        has_move_point=jnp.bool_(move), move_point=jnp.array([FAR, 0.0, 0.0], jnp.float32), slide=jnp.bool_(slide),
        crouch=jnp.bool_(crouch), speed=jnp.float32(MAX_SPEED),
    )  # fmt: skip
    if off is not None:
        intent = intent._replace(slide_off=jnp.bool_(off))
    nowhere = jnp.zeros((1, 3), jnp.float32)
    return motor_step(
        state, intent, jnp.float32(now), DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False),
        jax.random.key(0),
    )  # fmt: skip


def _sprint(seconds: float) -> tuple[MotorState, float]:
    state, now = motor_state([0.0, 0.0, 0.0]), 0.0
    for _ in range(round(seconds / DT)):
        state = _step(state, now)
        now += DT
    return state, now


def _slid_at(elapsed_ticks: int) -> float:
    """How far a bot that stands after its press has gone `elapsed_ticks` ticks after the press of the slide."""
    state, now = _sprint(1.6)
    begin = float(state.position[0])
    state = _step(state, now, slide=True, move=False)
    for i in range(1, elapsed_ticks):
        state = _step(state, now + i * DT, move=False)
    return float(state.position[0]) - begin


def test_a_slide_from_a_sprint_covers_the_measured_distance_in_the_measured_time() -> None:
    ticks = int(MEASURED_SECONDS / DT)  # the last whole tick that ends before the slide does
    # 0.4 s in, the slide has gone 0.4 s at the measured 270 units per second.
    assert abs(_slid_at(round(0.4 / DT)) - 270.0 * 0.4) < 270.0 * DT
    # One tick before the end it has not yet covered the distance; one tick after, it has covered all of it.
    assert MEASURED_DISTANCE - 270.0 * DT < _slid_at(ticks) < MEASURED_DISTANCE
    assert abs(_slid_at(ticks + 2) - MEASURED_DISTANCE) < 1e-3
    # Then the bot stands where the slide left it.
    assert abs(_slid_at(ticks + 20) - MEASURED_DISTANCE) < 1e-3


def test_a_crouch_without_a_sprint_does_not_slide() -> None:
    state, now = _sprint(0.6)
    before = float(state.position[0])
    after = _step(state, now, slide=True, crouch=True, move=False)
    assert float(after.position[0]) == before


def test_a_crouch_after_a_long_enough_sprint_gives_the_slide() -> None:
    state, now = _sprint(1.6)
    begin = float(state.position[0])
    state = _step(state, now, crouch=True, move=False)
    for i in range(1, round(MEASURED_SECONDS / DT) + 4):
        state = _step(state, now + i * DT, crouch=True, move=False)
    assert abs(float(state.position[0]) - begin - MEASURED_DISTANCE) < 1e-3


def test_a_crouch_after_a_long_sprint_does_not_slide_when_the_switch_is_off() -> None:
    state, now = _sprint(1.6)
    before = float(state.position[0])
    assert float(_step(state, now, crouch=True, move=False, off=False).position[0]) > before
    assert float(_step(state, now, crouch=True, move=False, off=True).position[0]) == before
    assert float(_step(state, now, slide=True, move=False, off=True).position[0]) == before


def test_a_crouch_after_a_short_sprint_only_crouches() -> None:
    state, now = _sprint(1.0)
    before = float(state.position[0])
    assert float(_step(state, now, crouch=True, move=False).position[0]) == before


def test_a_sprint_just_short_of_the_least_sliding_sprint_does_not_slide() -> None:
    short, now = _sprint(1.5 - 2 * DT)
    assert float(_step(short, now, slide=True, move=False).position[0]) == float(short.position[0])
    long, now = _sprint(1.5)
    assert float(_step(long, now, slide=True, move=False).position[0]) > float(long.position[0])


def test_a_second_slide_waits_for_the_pause_after_the_first() -> None:
    state, now = _sprint(1.6)
    start = now
    state = _step(state, now, slide=True)
    now += DT
    while now - start < MEASURED_SECONDS + DT:
        state = _step(state, now)
        now += DT
    # Sprint again for the least sprint, but not yet the pause after the slide's end.
    while now - (start + MEASURED_SECONDS) < 1.5 - 3 * DT:
        state = _step(state, now)
        now += DT
    held = float(state.position[0])
    assert float(_step(state, now, slide=True, move=False).position[0]) == held
    while now - (start + MEASURED_SECONDS) < 1.5 + DT:
        state = _step(state, now)
        now += DT
    assert float(_step(state, now, slide=True, move=False).position[0]) > float(state.position[0])


def test_a_sliding_bot_cannot_fire() -> None:
    state, now = _sprint(1.6)
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(
        slide=jnp.bool_(True), fire=jnp.bool_(True), aim_at=jnp.int32(0)
    )
    agents = jnp.array([[1000.0, 0.0, 0.0]], jnp.float32)
    args: Any = (
        jnp.float32(now),
        DT,
        agents,
        jnp.ones(1, jnp.bool_),
        jnp.zeros(3),
        jnp.bool_(False),
        jax.random.key(0),
    )
    state = replace_reaction(state)
    sliding = motor_step(state, intent, *args)
    walking = motor_step(state, intent._replace(slide=jnp.bool_(False)), *args)
    assert not bool(sliding.fired)
    assert bool(walking.fired)


def replace_reaction(state: MotorState) -> MotorState:
    """The bot aims at once, with no error, along the line to the target."""
    return state._replace(reaction_time=jnp.float32(0.0), aim_spread=jnp.float32(0.0), tracking_lag=jnp.float32(0.0),
                          turn_rate=jnp.float32(1e5))  # fmt: skip


SMALL = Level0Config(batch=8, episode_seconds=1.0, map_seeds=2)


def _bytes(tree: object) -> bytes:
    return b"".join(np.asarray(leaf).tobytes() for leaf in jax.tree.leaves(tree))


def _sprint_always(obs: Any, key: jax.Array) -> Any:
    intent = scripted_policy(obs, key)._replace(speed=jnp.full(obs.time.shape[0], MAX_SPEED, jnp.float32))
    # The bot looks along its walk: a walk across the view is slower, and a sprint needs the speed.
    heading = jnp.degrees(jnp.arctan2(*(obs.waypoint - obs.position)[:, 1::-1].T))
    turn = (heading - obs.yaw + 180.0) % 360.0 - 180.0
    return intent._replace(view_change=jnp.stack([turn, jnp.zeros_like(turn)], axis=-1))


def _slide_always(obs: Any, key: jax.Array) -> Any:
    return _sprint_always(obs, key)._replace(slide=jnp.ones(obs.time.shape[0], jnp.bool_))


def test_with_the_switch_off_a_slide_intent_changes_nothing() -> None:
    # Long enough for a bot to sprint as long as a slide needs.
    config = replace(SMALL, episode_seconds=3.0)
    plain = rollout(jax.random.key(7), config, _sprint_always)
    asked = rollout(jax.random.key(7), config, _slide_always)
    assert _bytes(plain.observations) == _bytes(asked.observations)
    assert _bytes(plain.rewards) == _bytes(asked.rewards)
    assert _bytes(plain.info) == _bytes(asked.info)


def test_the_environment_forbids_every_slide_with_the_switch_off() -> None:
    intents = idle_intents(2)
    for allowed in (False, True):
        taught = _taught(intents, jnp.bool_(True), jnp.bool_(allowed))
        assert bool(np.asarray(taught.slide_off).all()) is (not allowed)


def test_with_the_switch_on_a_sprinting_bot_slides_in_the_level0_environment() -> None:
    stage = CurriculumStage("slide", replace(LEVEL0_STAGE.features, slide=True))
    config = replace(SMALL, stage=stage, episode_seconds=5.0, dt=0.1)
    plain = rollout(jax.random.key(7), config, _sprint_always)
    asked = rollout(jax.random.key(7), config, _slide_always)
    assert _bytes(plain.observations) != _bytes(asked.observations)


def test_the_switch_is_off_by_default_and_in_the_level0_stage() -> None:
    assert Features().slide is False
    assert LEVEL0_STAGE.features.slide is False
    state, _ = reset(jax.random.key(0), SMALL)
    assert not bool(np.asarray(state.slides).any())


def test_the_action_layout_is_unchanged_and_an_extra_column_asks_for_a_slide() -> None:
    _, obs = reset(jax.random.key(0), SMALL)
    plain = jnp.zeros((8, trainer.ACTION), jnp.float32)
    assert trainer.ACTION == 9  # move (3), view change (2), fire, peek, pie corner, side; the reload is the order's
    assert not bool(trainer.to_intent(obs, plain).slide.any())
    asked = jnp.concatenate([plain, jnp.ones((8, 1), jnp.float32)], axis=1)
    assert bool(trainer.to_intent(obs, asked).slide.all())
