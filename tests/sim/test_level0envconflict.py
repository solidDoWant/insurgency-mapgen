"""The conflict rows applied to level 0's order inside its environment: what the observation holds each step."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, level0guns, level0order
from mapgen.sim.jaxmotor import PEEK, SLIDE_MIN_SPRINT, idle_intents
from mapgen.sim.level0env import Level0Config, Level0State, Observation
from mapgen.sim.level0hook import Level0Input, level0_carry, under_order_rules
from mapgen.sim.level0orderinput import _blank
from mapgen.sim.limits import MAX_SPEED
from mapgen.sim.movement import CROUCH_RUN_SPEED, RUN_SPEED

CONFIG = Level0Config(batch=4, episode_seconds=1.0, map_seeds=2, orders=True, guns="full")


def _with_order(state: Level0State, **fields: Any) -> Level0State:
    """`state` with every episode ordered the blank order plus `fields`."""
    one = _blank(jnp.zeros(3, jnp.float32), None)._replace(**fields)
    batch = state.time.shape[0]
    order = jax.tree.map(lambda leaf: jnp.stack([jnp.asarray(leaf)] * batch), one)
    return level0env.with_order(state, order)


def _observe(state: Level0State) -> Observation:
    obs: Observation = level0env.map_episodes(lambda one: level0env._observe(one, False), state)
    return obs


def _after_a_step(state: Level0State) -> Observation:
    return level0env.step(state, idle_intents(state.time.shape[0])).observation


def _reset() -> Level0State:
    return level0env.reset(jax.random.key(3), CONFIG)[0]


def test_an_order_with_no_conflict_is_kept_and_marks_no_row() -> None:
    obs = _after_a_step(_with_order(_reset(), has_move_point=jnp.bool_(True)))
    assert np.asarray(obs.conflict_flag).tolist() == [level0order.KEPT] * 4
    assert np.asarray(obs.conflict_rows)[:, 0].all()
    assert np.asarray(obs.conflict_rows)[:, 1:].sum() == 0
    assert np.asarray(obs.order.has_move_point).all()


def test_sprint_with_fire_becomes_a_run_before_the_net_sees_it() -> None:
    obs = _after_a_step(_with_order(_reset(), fire=jnp.bool_(True), speed=jnp.float32(MAX_SPEED)))
    assert np.asarray(obs.conflict_flag).tolist() == [level0order.CHANGED] * 4
    assert np.asarray(obs.order.fire).all()
    np.testing.assert_allclose(np.asarray(obs.order.speed), RUN_SPEED)
    rows = np.asarray(obs.conflict_rows)
    assert rows[:, 16].all()
    assert rows.sum() == 4


def _by_round(state: Level0State, by_round: bool) -> Level0State:
    table = state.gun_table
    return state._replace(gun_table=table._replace(by_round=jnp.full_like(table.by_round, by_round)))


def test_fire_with_a_magazine_reload_drops_the_fire_and_keeps_the_reload() -> None:
    state = _with_order(_by_round(_reset(), False), fire=jnp.bool_(True), reload=jnp.bool_(True))
    obs = _after_a_step(state)
    assert np.asarray(obs.conflict_flag).tolist() == [level0order.CHANGED] * 4
    assert np.asarray(obs.conflict_rows)[:, 3].all()
    assert not np.asarray(obs.order.fire).any()
    assert np.asarray(obs.order.reload).all()


def test_fire_with_a_round_by_round_reload_drops_the_reload_and_keeps_the_fire() -> None:
    state = _with_order(_by_round(_reset(), True), fire=jnp.bool_(True), reload=jnp.bool_(True))
    obs = _after_a_step(state)
    assert np.asarray(obs.conflict_rows)[:, 3].all()
    assert np.asarray(obs.order.fire).all()
    assert not np.asarray(obs.order.reload).any()


def _lowered(state: Level0State) -> Level0State:
    """`state` with every bot's weapon lowered for another 10 s."""
    ready = state.motors.weapon_ready_at
    return state._replace(motors=state.motors._replace(weapon_ready_at=jnp.full_like(ready, 10.0)))


def test_a_lowered_weapon_drops_the_fire_of_the_order() -> None:
    state = _lowered(level0env.reset(jax.random.key(3), replace(CONFIG, weapon_lowering=True))[0])
    seen = _observe(_with_order(state, fire=jnp.bool_(True)))
    assert not np.asarray(seen.order.fire).any()
    assert np.asarray(seen.conflict_rows)[:, 15].all()
    ready = state._replace(motors=state.motors._replace(weapon_ready_at=jnp.zeros_like(state.motors.weapon_ready_at)))
    assert np.asarray(_observe(_with_order(ready, fire=jnp.bool_(True))).order.fire).all()


def _sprinting(seconds: float) -> Level0State:
    state = _reset()
    motors = state.motors._replace(sprint_time=jnp.full_like(state.motors.sprint_time, seconds))
    return _with_order(state._replace(motors=motors), crouch=jnp.bool_(True), speed=jnp.float32(MAX_SPEED))


def test_a_sprint_with_crouch_slides_only_after_the_least_sprint_that_slides() -> None:
    long = _observe(_sprinting(SLIDE_MIN_SPRINT))
    assert np.asarray(long.order.slide).all()
    short = _observe(_sprinting(SLIDE_MIN_SPRINT - 0.05))
    assert not np.asarray(short.order.slide).any()
    np.testing.assert_allclose(short.order.speed, CROUCH_RUN_SPEED)
    assert np.asarray(short.conflict_rows)[:, 18].all()


def test_the_environment_and_the_hook_apply_the_rows_alike() -> None:
    base = _with_order(_lowered(level0env.reset(jax.random.key(3), replace(CONFIG, weapon_lowering=True))[0]))
    cases = {
        "lowered fire": {"fire": jnp.bool_(True)},
        "fire reload": {"fire": jnp.bool_(True), "reload": jnp.bool_(True)},
        "sprint crouch": {"crouch": jnp.bool_(True), "speed": jnp.float32(MAX_SPEED)},
        "sprint fire": {"fire": jnp.bool_(True), "speed": jnp.float32(MAX_SPEED)},
        # Row 11 writes the context's throw point into the aim point, so the two contexts must agree on it.
        "primitive throw": {
            "primitive": jnp.int32(PEEK),
            "primitive_hold": jnp.float32(1.0),
            "throw_kind": jnp.int32(0),
        },
    }
    for fields in cases.values():
        state = _with_order(base, **fields)
        obs = _observe(state)
        learner = jax.tree.map(lambda a: a[0, level0env.LEARNER], state.motors)
        own = Level0Input(
            position=learner.position,
            view=jnp.zeros(2, jnp.float32),
            velocity=jnp.zeros(3, jnp.float32),
            crouched=jnp.bool_(False),
            ammo_estimate=jnp.float32(0.0),
            reloading=level0guns.observe(state.gun_table, jax.tree.map(lambda a: a[0], state.gun))[1],
            weapon_ready=jnp.bool_(False),
            rays=jnp.zeros((1, 3), jnp.float32),
            now=state.time[0],
            sprint_time=learner.sprint_time,
            round_by_round=state.gun_table.by_round[state.gun["kit"][0, 0]],
            throw_point=learner.position,
        )
        order = jax.tree.map(lambda a: a[0], state.order)
        _, carry = under_order_rules(lambda params, net, o, applied: (idle_intents(1), net))(
            None, level0_carry(), own, order
        )
        for got, want in zip(
            jax.tree.leaves(jax.tree.map(lambda a: a[0], obs.order)), jax.tree.leaves(carry.last_order), strict=True
        ):
            np.testing.assert_array_equal(got, want)
        assert int(obs.conflict_flag[0]) == int(carry.flag)
        np.testing.assert_array_equal(obs.conflict_rows[0], carry.row)


def test_a_reload_under_way_stays_in_the_order_the_net_sees() -> None:
    state = _reset()
    gun = dict(state.gun)
    gun["kind"] = gun["kind"].at[:, 0].set(1)
    state = _with_order(state._replace(gun=gun))
    seen = _observe(state)
    assert np.asarray(seen.order.reload).all()
    assert np.asarray(seen.conflict_flag).tolist() == [level0order.CHANGED] * 4
    assert np.asarray(seen.conflict_rows)[:, 29].all()


def test_without_orders_the_observation_has_no_order_or_conflict_fields() -> None:
    state, obs = level0env.reset(jax.random.key(3), replace(CONFIG, orders=False))
    stepped = level0env.step(state, idle_intents(CONFIG.batch)).observation
    for seen in (obs, stepped):
        assert seen.order is None
        assert seen.conflict_flag is None
        assert seen.conflict_rows is None
