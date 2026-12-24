"""Forced weapon lowering in the level-0 motor: a sprint, a slide or a wall near the eye lowers the weapon, and it
fires again the raise time after the cause ends. With the switch off nothing changes."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim.jaxmotor import (
    RAISE_SECONDS,
    WALL_CHECK_SECONDS,
    MotorState,
    idle_intents,
    motor_state,
    motor_step,
)
from mapgen.sim.level0env import Level0Config, _wall_ahead, _with_weapon_lowering, episode_leaves, reset
from mapgen.sim.limits import MAX_SPEED, RUN_SPEED
from mapgen.sim.settings import DEFAULT_KNOBS

DT = 1 / 64
SMALL = Level0Config(batch=2, episode_seconds=1.0, map_seeds=2)
FAR = 1e6
AHEAD = jnp.array([1000.0, 0.0, 0.0], jnp.float32)


def _bot(lowering: bool) -> MotorState:
    state = motor_state([0.0, 0.0, 0.0], knobs=replace(DEFAULT_KNOBS, reaction_time=0.0, aim_spread=0.0))
    return _with_weapon_lowering(state._replace(), lowering) if lowering else state


def _step(
    state: MotorState,
    now: float,
    *,
    move: bool,
    wall: bool = False,
    sprint_shoot: bool = False,
    speed: float = MAX_SPEED,
    fire: bool = True,
    queued: bool = False,
) -> MotorState:
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(
        has_move_point=jnp.bool_(move),
        move_point=jnp.array([FAR, 0.0, 0.0], jnp.float32),
        has_aim_point=jnp.bool_(True),
        aim_point=AHEAD,
        fire=jnp.bool_(fire),
        speed=jnp.float32(speed),
    )
    nowhere = jnp.zeros((1, 3), jnp.float32)
    return motor_step(
        state, intent, jnp.float32(now), DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False),
        jax.random.key(0), wall_ahead=jnp.bool_(wall), sprint_shoot=sprint_shoot,
        gun_queued=jnp.bool_(queued),
    )  # fmt: skip


def _warm(state: MotorState, steps: int, **kwargs: Any) -> tuple[MotorState, float]:
    now = 0.0
    for _ in range(steps):
        state = _step(state, now, **kwargs)
        now += DT
    return state, now


def _until_a_round(state: MotorState, now: float, *, move: bool) -> tuple[float, float]:
    """The seconds from `now`, when the trigger goes down, to the first round, and the way made until then."""
    start, pressed = float(state.position[0]), now
    while True:
        state, now = _step(state, now, move=move), now + DT
        if bool(state.fired):
            return now - pressed, float(state.position[0]) - start
        assert now - pressed < 1.0


@pytest.mark.parametrize("lowering", [True, False])
def test_the_attack_ends_a_sprint_and_the_first_round_leaves_once_the_weapon_is_up(lowering: bool) -> None:
    state, now = _warm(_bot(lowering), 30, move=True, fire=False)
    before = float(state.position[0])
    sprints = _step(state, now, move=True, fire=False)
    assert float(sprints.position[0]) - before == pytest.approx(MAX_SPEED * DT, rel=1e-2)
    # The order still asks for a sprint: the trigger alone ends it.
    waited, way = _until_a_round(state, now, move=True)
    assert way == pytest.approx(RUN_SPEED * waited, rel=1e-2)
    if lowering:
        assert RAISE_SECONDS <= waited < RAISE_SECONDS + DT + 1e-3
    else:
        assert waited == pytest.approx(DT)


def test_queued_rounds_of_a_burst_keep_a_bot_from_sprinting() -> None:
    state, now = _warm(_bot(False), 30, move=True, fire=False)
    before = float(state.position[0])
    held = _step(state, now, move=True, fire=False, queued=True)
    assert float(held.position[0]) - before == pytest.approx(RUN_SPEED * DT, rel=1e-2)


def test_a_sprint_that_the_weapon_can_fire_in_does_not_lower_it() -> None:
    state, now = _warm(_bot(True), 30, move=True, sprint_shoot=True)
    assert bool(_step(state, now, move=True, sprint_shoot=True).fired)


def test_the_weapon_fires_the_raise_time_after_a_sprint_that_ends_with_the_way() -> None:
    state, now = _warm(_bot(True), 30, move=True, fire=False)
    waited, _ = _until_a_round(state, now, move=False)
    assert RAISE_SECONDS <= waited < RAISE_SECONDS + DT + 1e-3
    # The sprint is what holds the round back: after a run it leaves at once.
    ran, now = _warm(_bot(True), 30, move=True, fire=False, speed=RUN_SPEED)
    assert _until_a_round(ran, now, move=False)[0] == pytest.approx(DT)


def test_a_wall_near_the_eye_lowers_the_weapon_until_a_check_after_it_clears_and_the_raise_time_passes() -> None:
    state, now = _warm(_bot(True), 20, move=False, wall=True)
    assert not bool(_step(state, now, move=False, wall=True).fired)
    gone = now
    while not bool((after := _step(state, now, move=False)).fired):
        state, now = after, now + DT
        assert now - gone < 1.0
    waited = now + DT - gone
    # The block clears at the next check (at most `WALL_CHECK_SECONDS` later), then the weapon rises.
    assert RAISE_SECONDS <= waited < WALL_CHECK_SECONDS + RAISE_SECONDS + 2 * DT


def test_with_the_switch_off_the_motor_state_has_no_lowering_fields() -> None:
    state = _bot(False)
    assert state.weapon_ready_at is None
    after = _step(state, 0.0, move=True)
    assert after.weapon_ready_at is None
    assert after.wall_blocked is None
    assert after.wall_check_at is None
    assert Level0Config().weapon_lowering is False
    episodes, _ = reset(jax.random.key(0), replace(SMALL))
    assert episodes.wall_reach is None
    assert episodes.motors.weapon_ready_at is None


@pytest.mark.parametrize("reach", [0.0, 12.0])
def test_the_switch_on_gives_each_bot_a_ready_weapon_and_the_wall_reach(reach: float) -> None:
    episodes, _ = reset(jax.random.key(0), replace(SMALL, weapon_lowering=True, weapon_reach=reach))
    assert episodes.motors.weapon_ready_at.shape == episodes.motors.yaw.shape
    assert float(episodes.wall_reach[0]) == reach


def test_the_length_of_the_held_guns_upgrades_adds_to_the_wall_reach() -> None:
    from tests.sim.test_hullfield import _field  # noqa: PLC0415

    # A wall stands 50 units ahead of the bot: past the bare gun, within the reach of 80 units of upgrades.
    field = _field((-10.0, -200.0, 0.0, 10.0, 200.0, 200.0))
    assert field.sight is not None
    episodes, _ = reset(jax.random.key(0), replace(SMALL, guns="aim", weapon_lowering=True))
    state = episode_leaves(lambda a: a[0], episodes)._replace(
        sight_solid=jnp.asarray(field.sight.solid[None]),
        sight_origin=jnp.asarray(field.sight.origin),
        has_hull=jnp.bool_(True),
        map_id=jnp.int32(0),
    )
    motor = jax.tree.map(lambda a: a[0], state.motors)
    motor = motor._replace(position=jnp.array([-60.0, 0.0, 0.0]), yaw=jnp.float32(0.0), pitch=jnp.float32(0.0))
    longer = state.gun_table._replace(length=jnp.full_like(state.gun_table.length, 80.0))
    assert not bool(_wall_ahead(state, motor))
    assert bool(_wall_ahead(state._replace(gun_table=longer), motor))


def _fire_always(obs: Any, key: jax.Array) -> Any:
    from mapgen.sim.level0env import scripted_policy  # noqa: PLC0415

    return scripted_policy(obs, key)._replace(fire=jnp.ones(obs.time.shape[0], jnp.bool_))


def test_a_level0_rollout_with_the_switch_on_hits_no_more_than_without_it() -> None:
    from mapgen.sim.level0env import rollout  # noqa: PLC0415

    config = replace(SMALL, episode_seconds=3.0)
    free = rollout(jax.random.key(7), config, _fire_always)
    lowered = rollout(jax.random.key(7), replace(config, weapon_lowering=True, weapon_reach=12.0), _fire_always)
    assert int(lowered.info.hit.sum()) <= int(free.info.hit.sum())


def test_a_run_order_does_not_lower_the_weapon() -> None:
    state, now = _warm(_bot(True), 30, move=True, speed=RUN_SPEED)
    assert bool(_step(state, now, move=True, speed=RUN_SPEED).fired)


def test_a_run_order_is_capped_at_the_run_speed_and_a_sprint_order_goes_faster() -> None:
    run, _ = _warm(_bot(False), 30, move=True, speed=RUN_SPEED)
    sprint, _ = _warm(_bot(False), 30, move=True, speed=MAX_SPEED, fire=False)
    assert float(run.position[0]) == pytest.approx(RUN_SPEED * 30 * DT, rel=1e-3)
    assert float(sprint.position[0]) == pytest.approx(MAX_SPEED * 30 * DT, rel=1e-3)
