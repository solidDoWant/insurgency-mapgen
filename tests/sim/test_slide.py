"""The slide as a level-0 movement skill: the measured profile, its conditions and its feature switch."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import trainer
from mapgen.sim.curriculum import LEVEL0_STAGE
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.jaxmotor import MotorState, idle_intents, motor_state, motor_step
from mapgen.sim.level0env import Level0Config, _taught, reset, scripted_policy, step
from mapgen.sim.limits import MAX_SPEED
from tests.sim.level0_shared import SMALL
from tests.sim.level0_shared import tree_bytes as _bytes

DT = 1 / 64
FAR = 1e6  # a move target the bot never reaches
# The measured slide (flat ground and down a 15 degree slope): 136.7 units in 0.531 s.
MEASURED_DISTANCE = 136.7
MEASURED_SECONDS = 0.531


@jax.jit
def _ticks(state: MotorState, now: Any, count: Any, keys: tuple[Any, ...]) -> MotorState:
    """`count` ticks of the motor with the same keys held, from the time `now`: one program for every test's walk."""
    slide, crouch, move, off = keys
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(
        has_move_point=move, move_point=jnp.array([FAR, 0.0, 0.0], jnp.float32), slide=slide, crouch=crouch,
        speed=jnp.float32(MAX_SPEED), slide_off=off,
    )  # fmt: skip
    nowhere = jnp.zeros((1, 3), jnp.float32)

    def tick(i: Any, held: MotorState) -> MotorState:
        return motor_step(
            held, intent, now + i * jnp.float32(DT), DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0],
            jnp.bool_(False), jax.random.key(0),
        )  # fmt: skip

    return jax.lax.fori_loop(0, count, tick, state)  # type: ignore[no-any-return]


def _step(
    state: MotorState,
    now: float,
    *,
    count: int = 1,
    slide: bool = False,
    crouch: bool = False,
    move: bool = True,
    off: bool | None = None,
) -> MotorState:
    keys = (jnp.bool_(slide), jnp.bool_(crouch), jnp.bool_(move), None if off is None else jnp.bool_(off))
    return _ticks(state, jnp.float32(now), jnp.int32(count), keys)  # type: ignore[no-any-return]


def _x(state: MotorState) -> float:
    return float(state.position[0])


def _sprint(seconds: float) -> tuple[MotorState, float]:
    count = round(seconds / DT)
    return _step(motor_state([0.0, 0.0, 0.0]), 0.0, count=count), count * DT


def _slid_at(elapsed_ticks: int) -> float:
    """How far a bot that stands after its press has gone `elapsed_ticks` ticks after the press of the slide."""
    state, now = _sprint(1.6)
    pressed = _step(state, now, slide=True, move=False)
    return _x(_step(pressed, now + DT, count=elapsed_ticks - 1, move=False)) - _x(state)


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
    before = _x(state)
    after = _step(state, now, slide=True, crouch=True, move=False)
    assert _x(after) == before


def test_a_crouch_after_a_long_enough_sprint_gives_the_slide() -> None:
    state, now = _sprint(1.6)
    begin = _x(state)
    state = _step(state, now, crouch=True, move=False)
    state = _step(state, now + DT, count=round(MEASURED_SECONDS / DT) + 3, crouch=True, move=False)
    assert abs(_x(state) - begin - MEASURED_DISTANCE) < 1e-3


def test_a_crouch_after_a_long_sprint_does_not_slide_when_the_switch_is_off() -> None:
    state, now = _sprint(1.6)
    before = _x(state)
    assert float(_step(state, now, crouch=True, move=False, off=False).position[0]) > before
    assert float(_step(state, now, crouch=True, move=False, off=True).position[0]) == before
    assert float(_step(state, now, slide=True, move=False, off=True).position[0]) == before


def test_a_crouch_after_a_short_sprint_only_crouches() -> None:
    state, now = _sprint(1.0)
    before = _x(state)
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

    def walk_until(state: MotorState, now: float, end: float) -> tuple[MotorState, float]:
        count = math.ceil((end - now) / DT)
        return _step(state, now, count=count), now + count * DT

    state, now = walk_until(state, now + DT, start + MEASURED_SECONDS + DT)
    # Sprint again for the least sprint, but not yet the pause after the slide's end.
    state, now = walk_until(state, now, start + MEASURED_SECONDS + 1.5 - 3 * DT)
    assert _x(_step(state, now, slide=True, move=False)) == _x(state)
    state, now = walk_until(state, now, start + MEASURED_SECONDS + 1.5 + DT)
    assert _x(_step(state, now, slide=True, move=False)) > _x(state)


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


# Long enough for a bot to sprint as long as a slide needs: with the switch on, the slides change these episodes.
LONG = replace(SMALL, episode_seconds=5.0)


def _sprint_always(obs: Any, key: jax.Array) -> Any:
    # A held trigger ends a sprint.
    count = obs.time.shape[0]
    intent = scripted_policy(obs, key)._replace(
        speed=jnp.full(count, MAX_SPEED, jnp.float32), fire=jnp.zeros(count, jnp.bool_)
    )
    # The bot looks along its walk: a walk across the view is slower, and a sprint needs the speed.
    heading = jnp.degrees(jnp.arctan2(*(obs.waypoint - obs.position)[:, 1::-1].T))
    turn = (heading - obs.yaw + 180.0) % 360.0 - 180.0
    return intent._replace(view_change=jnp.stack([turn, jnp.zeros_like(turn)], axis=-1))


@jax.jit
def _scan(state: Any, obs: Any, keys: jax.Array, slides: jax.Array) -> tuple[Any, Any, Any]:
    def body(carry: Any, key: jax.Array) -> Any:
        intent = _sprint_always(carry[1], key)
        result = step(carry[0], intent._replace(slide=jnp.full(intent.slide.shape, slides)))
        return (result.state, result.observation), (carry[1], result.reward, result.info)

    return jax.lax.scan(body, (state, obs), keys)[1]  # type: ignore[no-any-return]


def _played(config: Level0Config, slides: bool) -> tuple[Any, Any, Any]:
    """The observations, rewards and infos of episodes whose bots sprint and, with `slides`, ask for a slide on every
    step: one program whatever they ask for."""
    k_reset, k_policy = jax.random.split(jax.random.key(7))
    state, obs = reset(k_reset, config)
    keys = jax.random.split(k_policy, config.steps)
    return _scan(state, obs, keys, jnp.bool_(slides))  # type: ignore[no-any-return]


def test_with_the_switch_off_a_slide_intent_changes_nothing() -> None:
    plain, asked = _played(LONG, False), _played(LONG, True)
    for one, other in zip(plain, asked, strict=True):
        assert _bytes(one) == _bytes(other)


def test_the_environment_forbids_every_slide_with_the_switch_off() -> None:
    intents = idle_intents(2)
    for allowed in (False, True):
        taught = _taught(intents, jnp.bool_(True), jnp.bool_(allowed))
        assert bool(np.asarray(taught.slide_off).all()) is (not allowed)


def test_with_the_switch_on_a_sprinting_bot_slides_in_the_level0_environment() -> None:
    stage = CurriculumStage("slide", replace(LEVEL0_STAGE.features, slide=True))
    config = replace(LONG, stage=stage)
    plain, asked = _played(config, False)[0], _played(config, True)[0]
    # Without a sprint there is no slide, so every bot must go well above the run speed.
    speeds = np.linalg.norm(np.diff(np.asarray(plain.position), axis=0)[..., :2], axis=-1) / config.dt
    assert (speeds.max(axis=0) > 220.0).all(), speeds.max(axis=0)
    assert _bytes(plain) != _bytes(asked)


def test_the_switch_is_off_by_default_and_in_the_level0_stage() -> None:
    assert Features().slide is False
    assert LEVEL0_STAGE.features.slide is False
    state, _ = reset(jax.random.key(0), SMALL)
    assert not bool(np.asarray(state.slides).any())


def test_the_action_layout_is_unchanged_and_an_extra_column_asks_for_a_slide() -> None:
    _, obs = reset(jax.random.key(0), SMALL)
    plain = jnp.zeros((8, trainer.ACTION), jnp.float32)
    assert trainer.ACTION == 11  # move (3), view change (2), fire, peek, pie corner, side, jump, use
    assert not bool(trainer.to_intent(obs, plain).slide.any())
    asked = jnp.concatenate([plain, jnp.ones((8, 1), jnp.float32)], axis=1)
    assert bool(trainer.to_intent(obs, asked).slide.all())
