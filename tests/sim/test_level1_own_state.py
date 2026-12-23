"""Level 0's state of the learner's own bot in level 1's observation."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.jaxmotor import CROUCH_SECONDS, SPRINT_ABOVE, idle_intents
from mapgen.sim.level0hook import level0_carry, scripted_level0, under_order_rules
from mapgen.sim.level0order import (
    CHANGED,
    PICKUP_DONE,
    PICKUP_NONE,
    PICKUP_NOT_FOUND,
    PICKUP_UNDER_WAY,
    ROW_WIDTH,
    order_from_intents,
)
from mapgen.sim.level1env import OPPONENT_TEAM, Level1Env, Level1EnvError, Observation
from mapgen.sim.level1heads import AIM_MOVE, Choices, orders_from_choices
from mapgen.sim.level1learned import flat_input
from mapgen.sim.level1own import PRIMITIVE_DONE, PRIMITIVE_NONE, PRIMITIVE_UNDER_WAY
from mapgen.sim.movement import SPRINT_SPEED
from tests.sim.own_by_hand import Compiled as OwnTrack
from tests.sim.test_level0hook import _own
from tests.sim.test_level1_heads import _choices
from tests.sim.test_level1env import _config, _goto, _region_map, _tables
from tests.sim.test_slide import LIGHT, _sprint

ROWS = 6


def _env(**kw: Any) -> Level1Env:
    return Level1Env(
        _region_map(), _config(0, heads=True, level0_state=True, area_rows=ROWS, **kw), 3, explosive_tables=_tables()
    )


def _step(env: Level1Env, choices: Choices, steps: int = 1) -> Observation:
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    orders = orders_from_choices(obs, choices, jnp.zeros(shape, jnp.int32))
    for _ in range(steps):
        env.step(_goto(env, 0)._replace(orders=orders))
    return env.observation()


def test_the_state_fields_are_absent_with_the_switch_off_and_the_switch_needs_the_heads() -> None:
    off = Level1Env(_region_map(), _config(0, heads=True, area_rows=ROWS), 3, explosive_tables=_tables()).observation()
    assert off.own_speed is None
    assert off.conflict_rows is None
    with pytest.raises(Level1EnvError, match="heads"):
        _config(0, level0_state=True)


def test_a_crouch_order_shows_the_stance_changing_until_it_is_done() -> None:
    env = _env()
    shape = np.asarray(env.observation().alive).shape
    first = _step(env, _choices(shape, stance=1))
    assert np.asarray(first.own_crouch).all()
    assert np.asarray(first.stance_changing).all()
    settled = _step(env, _choices(shape, stance=1), steps=int(CROUCH_SECONDS / 0.1) + 2)
    assert np.asarray(settled.own_crouch).all()
    assert not np.asarray(settled.stance_changing).any()


def test_a_primitive_shows_its_hold_running_down_and_done() -> None:
    env = _env()
    shape = np.asarray(env.observation().alive).shape
    choices = _choices(shape, aim=AIM_MOVE, primitive=1, primitive_hold=1)  # a hold of 1 s
    early = _step(env, choices, steps=2)
    assert (np.asarray(early.primitive_state) == PRIMITIVE_UNDER_WAY).all()
    assert np.allclose(np.asarray(early.hold_left), 1.0 - 0.2, atol=0.11)
    late = _step(env, choices, steps=10)
    survived = np.asarray(late.alive)  # a bot that died starts its next life without the primitive
    assert (np.asarray(late.primitive_state)[survived] == PRIMITIVE_DONE).all()
    assert (np.asarray(late.hold_left)[survived] == 0).all()
    none = _step(env, _choices(shape))
    assert (np.asarray(none.primitive_state) == PRIMITIVE_NONE).all()


def test_a_repeated_primitive_order_does_not_restart_its_hold() -> None:
    env = _env()
    shape = np.asarray(env.observation().alive).shape
    choices = _choices(shape, aim=AIM_MOVE, primitive=1, primitive_hold=1)
    two = np.asarray(_step(env, choices, steps=2).hold_left)
    four = np.asarray(_step(env, choices, steps=2).hold_left)
    assert (four < two).all()


def test_a_sprint_with_fire_flags_the_row_that_ends_the_sprint() -> None:
    env = _env()
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    orders = orders_from_choices(obs, _choices(shape, speed=1, fire=1), jnp.zeros(shape, jnp.int32))
    orders = orders._replace(speed=jnp.full(shape, SPRINT_SPEED, jnp.float32), fire=jnp.ones(shape, jnp.bool_))
    env.step(_goto(env, 0)._replace(orders=orders))
    seen = env.observation()
    rows = np.asarray(seen.conflict_rows)
    assert rows.shape == (*shape, ROW_WIDTH)
    assert rows[..., 16].all()
    assert not rows[..., 0].any()
    assert (np.asarray(seen.conflict_flag) == CHANGED).all()
    quiet = np.asarray(_step(_env(), _choices(shape)).conflict_rows)
    assert quiet[..., 0].all()
    assert not quiet[..., 1:].any()


def test_the_flat_input_holds_the_level_0_state_only_with_the_switch() -> None:
    on = _env().observation()
    off = Level1Env(_region_map(), _config(0, heads=True, area_rows=ROWS), 3, explosive_tables=_tables()).observation()
    # speed, crouch, prone, changing, lowered, raise_in, reloading, reload_left, kind (3), state (3), hold, throwing,
    # pickup (4), flag (3), rows, round in play, zone
    extra = 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 3 + 3 + 1 + 1 + 4 + 3 + ROW_WIDTH + 1 + 1
    assert flat_input(on).shape[-1] == flat_input(off).shape[-1] + extra


def test_a_respawn_in_the_step_is_not_movement() -> None:
    env = _env()
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    track = OwnTrack(*shape)
    orders = orders_from_choices(obs, _choices(shape, speed=1), jnp.zeros(shape, jnp.int32))
    jump = np.full(shape, 5000.0, np.float32)
    died = np.zeros(shape, bool)
    died[0] = True
    track.advance(orders, jump, 0.1, 0.1, died)
    assert track.speed[0, 0] == 0.0
    assert track.speed[1, 0] > 0.0
    assert track.sprint_time[0, 0] == 0.0
    assert track.lowered_until[0, 0] == 0.0


def test_a_throw_after_a_sprint_shows_the_row_level_0_gives_it() -> None:
    """The bot sprints for three steps of 0.1 s, stops, and asks for a throw all the time: level 0 refuses it in the
    sprint and 0.1 s after it, and takes it 0.2 s after it."""
    env = _env()
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    asked = orders_from_choices(obs, _choices(shape), jnp.zeros(shape, jnp.int32))
    asked = asked._replace(throw_kind=jnp.zeros(shape, jnp.int32), throw_area=jnp.ones(shape, jnp.int32))
    track = OwnTrack(*shape)
    level0, carry = under_order_rules(scripted_level0), level0_carry()
    refused = []
    for step, speed in enumerate([SPRINT_SPEED] * 3 + [0.0] * 2, start=1):
        now = 0.1 * step
        orders = asked._replace(speed=jnp.full(shape, speed, jnp.float32))
        track.advance(orders, np.full(shape, 0.1 * speed, np.float32), now, 0.1)
        seen = track.read(now, np.zeros((*shape, 3)), np.zeros(shape), np.ones(shape, bool))
        intents = jax.tree.map(lambda leaf: leaf[0], idle_intents(1))._replace(
            speed=jnp.float32(speed), throw_kind=jnp.int32(0), throw_area=jnp.int32(1)
        )
        order = order_from_intents(
            intents,
            primitive_hold=jnp.float32(0.0),
            has_pickup=jnp.bool_(False),
            pickup_point=jnp.zeros(3, jnp.float32),
            pickup_status=jnp.int32(PICKUP_NONE),
        )
        own = _own()._replace(
            now=jnp.float32(now),
            sprint_time=jnp.float32(track.sprint_time[0, 0]),
            weapon_ready=jnp.asarray(not np.asarray(seen.weapon_lowered)[0, 0]),
        )
        _, carry = level0(None, carry, own, order)
        rows = np.asarray(seen.conflict_rows)
        assert (rows == np.asarray(carry.row)).all(), step
        assert (np.asarray(seen.conflict_flag) == int(carry.flag)).all(), step
        refused.append(bool(rows[0, 0, 20]))
    assert refused == [True, True, True, True, False]


def test_a_sprint_counts_from_its_order_as_in_the_motor() -> None:
    """The first step of a sprint from a standstill: the bot moves, but not yet faster than a run."""
    env = _env()
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    orders = orders_from_choices(obs, _choices(shape), jnp.zeros(shape, jnp.int32))
    orders = orders._replace(speed=jnp.full(shape, SPRINT_SPEED, jnp.float32))
    track = OwnTrack(*shape)
    track.advance(orders, np.full(shape, 6.0, np.float32), 0.1, 0.1)
    motor, _ = _sprint(0.1, weight=LIGHT)
    assert 0.0 < float(np.linalg.norm(np.asarray(motor.position)[:2])) < SPRINT_ABOVE * 0.1
    assert float(motor.sprint_time) > 0.0
    assert (track.sprint_time > 0.0).all()
    assert (track.sprinted_at == np.float32(0.1)).all()  # a throw waits after it, as level 0's hook has it


def test_a_respawn_ends_the_wait_for_a_throw_after_a_sprint() -> None:
    env = _env()
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    orders = orders_from_choices(obs, _choices(shape), jnp.zeros(shape, jnp.int32))
    orders = orders._replace(throw_kind=jnp.zeros(shape, jnp.int32), throw_area=jnp.ones(shape, jnp.int32))
    track = OwnTrack(*shape)
    track.advance(orders, np.full(shape, 0.1 * SPRINT_SPEED, np.float32), 0.1, 0.1)
    died = np.zeros(shape, bool)
    died[0] = True
    track.advance(orders, np.zeros(shape, np.float32), 0.2, 0.1, died)
    read = track.read(0.2, np.zeros((*shape, 3)), np.zeros(shape), np.ones(shape, bool))
    rows = np.asarray(read.conflict_rows)[..., 20]
    assert not rows[0].any()
    assert rows[1:].all()


def test_a_round_by_round_gun_keeps_the_reload_under_fire_off_the_reload_rule() -> None:
    env = _env()
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    orders = orders_from_choices(obs, _choices(shape, fire=1), jnp.zeros(shape, jnp.int32))
    rules = []
    for by_round in (False, True):
        track = OwnTrack(*shape)
        track.advance(orders, np.zeros(shape, np.float32), 0.1, 0.1)
        read = track.read(0.1, obs.position, np.ones(shape, np.float32), np.ones(shape, bool), np.full(shape, by_round))
        rules.append(np.asarray(read.conflict_rows)[..., 29])
    assert rules[0].all()
    assert not rules[1].any()


def test_the_own_rows_show_the_pickup_status_level0_reported_last() -> None:
    env = _env()
    shape = np.asarray(env.observation().alive).shape
    assert (np.asarray(env.observation().pickup_status) == PICKUP_NONE).all()
    status = np.full(shape, PICKUP_UNDER_WAY, np.int32)
    status[0, 0] = PICKUP_NOT_FOUND
    env.report_pickup_status(status)
    seen = np.asarray(env.observation().pickup_status)
    assert seen[0, 0] == PICKUP_NOT_FOUND
    assert (seen.reshape(-1)[1:] == PICKUP_UNDER_WAY).all()
    env.report_pickup_status(np.full(shape, PICKUP_DONE, np.int32))
    assert (np.asarray(env.observation().pickup_status) == PICKUP_DONE).all()


def test_the_other_seat_of_a_game_reads_its_own_state() -> None:
    env = _env(opponents="goals")
    obs = env.observation(OPPONENT_TEAM)
    shape = np.asarray(obs.alive).shape
    stand, crouch = (
        _goto(env, 0)._replace(orders=orders_from_choices(obs, _choices(shape, stance=s), jnp.zeros(shape, jnp.int32)))
        for s in (0, 1)
    )
    env.step(stand, crouch)
    mine, theirs = env.observation(), env.observation(OPPONENT_TEAM)
    assert np.asarray(theirs.own_crouch).all()
    assert not np.asarray(mine.own_crouch).any()
    assert flat_input(theirs).shape == flat_input(mine).shape
