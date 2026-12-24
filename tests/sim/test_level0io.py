"""Level 0 reads and writes the same under level 1 as in its own trainer with orders on."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import fingerprint, level0env, level0io, level0order, level0recoil, rays, trainer, weapon_stats
from mapgen.sim.jaxmotor import clamp_view
from mapgen.sim.level0env import Level0Config, Observation, reset, scripted_policy, step
from mapgen.sim.level0hook import Level0Hook, Level0Input, learned_intents, learner_input, level0_features
from mapgen.sim.level0io import (
    ACTION,
    CHOICES,
    GAUSSIAN,
    HIT_BOX_CAP,
    JUMP,
    LEAN_CHOICES,
    LOOKAHEAD_FEATURES,
    MOVE_SCALE,
    OWN_FEATURES,
    SIGHTINGS,
    TARGET_FEATURES,
    USE,
    VIEW_ERROR_FEATURES,
    VIEW_SCALE,
    view_error,
)
from mapgen.sim.level0orderinput import ORDER_FEATURES
from mapgen.sim.trainer import (
    TrainConfig,
    feature_count,
    features,
    initial_params,
    level0_net,
    teacher_actions,
    to_intent,
)

ORDERED = Level0Config(batch=4, episode_seconds=1.0, map_seeds=2, orders=True, rays=8, guns="full", crouch=True)
PLAIN = Level0Config(batch=4, episode_seconds=1.0, map_seeds=2, rays=8)


def _moving(config: Level0Config) -> tuple[level0env.Level0State, Observation]:
    """Episodes a few steps in, so the bot has a velocity and a view of its own, and with the crouch switch the
    even bots have crouched."""
    state, obs = reset(jax.random.key(5), config)
    low = jnp.arange(config.batch) % 2 == 0
    for key in jax.random.split(jax.random.key(6), 6):
        intents = scripted_policy(obs, key)
        if config.crouch:
            intents = intents._replace(crouch=low)
        result = step(state, intents)
        state, obs = result.state, result.observation
    return state, obs


def _hook_input(state: level0env.Level0State, obs: Observation) -> Level0Input:
    """The learners' input as the level-1 hook fills it, from the learners' motors, velocity, gun and ray ring."""
    learner = jax.tree.map(lambda a: a[:, level0env.LEARNER], state.motors)
    return learner_input(
        learner,
        state.velocity,
        jnp.stack([obs.ray_dist, obs.ray_floor, obs.ray_low], axis=-1),
        obs.time,
        ammo_estimate=obs.ammo_estimate,
        reloading=obs.reloading,
        round_by_round=jnp.zeros(obs.time.shape, jnp.bool_),
        throw_point=learner.position,
        draw_seconds=jnp.zeros(obs.time.shape, jnp.float32),
    )._replace(
        # The hook lifts the view by the aim punch of the bot's own gun.
        view=jnp.stack(clamp_view(learner.yaw, learner.pitch + level0recoil.screen_punch(state.recoil)), axis=-1),
        target_in_sight=~obs.target_never_seen & (obs.target_age <= 0.0),
        target_seen=obs.target_seen,
        # The hook takes the point after the next one from level 1's order (`Level0Hook._lookaheads`), which these
        # episodes do not have.
        lookahead=obs.lookahead,
        fire_mode=obs.fire_mode,
        skill=level0io.skill_input(learner, state.habits),
    )


def _bot(tree: Any, bot: int) -> Any:
    return jax.tree.map(lambda leaf: leaf[bot], tree)


def test_with_orders_the_trainer_reads_the_input_the_hook_builds_from_the_same_state_and_order() -> None:
    state, obs = _moving(ORDERED)
    trained = np.asarray(features(obs, False))
    assert float(np.abs(np.asarray(state.velocity)).max()) > 0.0
    assert np.asarray(obs.crouched).any()
    assert not np.asarray(obs.crouched).all()
    own = _hook_input(state, obs)
    for bot in range(ORDERED.batch):
        hooked = np.asarray(level0_features(_bot(own, bot), _bot(obs.order, bot)))
        # The view above adds the punch by itself, so its last bit may differ from the trainer's.
        np.testing.assert_array_max_ulp(trained[bot], hooked, maxulp=1)


def test_the_order_input_drops_the_route_the_knobs_and_the_targets_velocity() -> None:
    _, obs = _moving(ORDERED)
    shifted = obs._replace(
        waypoint=obs.waypoint + 500.0,
        route_point=obs.route_point + 500.0,
        target_velocity=obs.target_velocity + 50.0,
        knobs=obs.knobs + 1.0,
    )
    assert np.asarray(features(obs, False)).tobytes() == np.asarray(features(shifted, False)).tobytes()


# The columns of the ordered target and of the order's aim point: the last of the bot's own columns.
_AIM = OWN_FEATURES - VIEW_ERROR_FEATURES
TARGET_COLUMNS = slice(_AIM - TARGET_FEATURES, _AIM)
AIM_COLUMNS = slice(_AIM, OWN_FEATURES)


def test_the_input_shows_the_ordered_target_only_while_the_bot_sees_it() -> None:
    _, obs = _moving(ORDERED)
    seen = obs._replace(target_never_seen=jnp.zeros(4, jnp.bool_), target_age=jnp.zeros(4, jnp.float32))
    x = np.asarray(features(seen, False))[:, TARGET_COLUMNS]
    assert (x[:, 0] == 1.0).all()
    np.testing.assert_allclose(x[:, 1:4], np.asarray(seen.target_seen - seen.position) / MOVE_SCALE, rtol=1e-5)
    # Out of sight, whether it was seen before or not, and with an order that names no target: nothing of it, wherever
    # it is.
    gone = seen._replace(target_age=jnp.full(4, 0.1, jnp.float32))
    never = seen._replace(target_never_seen=jnp.ones(4, jnp.bool_))
    unnamed = seen._replace(order=seen.order._replace(aim_at=jnp.full(4, -1, jnp.int32)))
    for hidden in (gone, never, unnamed):
        assert not np.asarray(features(hidden, False))[:, TARGET_COLUMNS].any()
    no_point = seen._replace(order=seen.order._replace(has_aim_point=jnp.zeros(4, jnp.bool_)))
    assert np.asarray(features(seen, False))[:, AIM_COLUMNS].any(axis=1).all()
    assert not np.asarray(features(no_point, False))[:, AIM_COLUMNS].any()


def test_the_view_error_columns_give_the_turn_onto_a_point_and_the_angle_that_hits() -> None:
    here = jnp.asarray([10.0, 20.0, 0.0])
    # On the point: no error, whichever way the bot looks at it from.
    for yaw in (0.0, 90.0, 179.0, -135.0):
        ahead = here + 400.0 * jnp.asarray([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0])
        np.testing.assert_allclose(
            np.asarray(view_error(here, jnp.asarray([yaw, 0.0]), ahead)), [0.0, 1.0, 0.0, 0.0, 0.0, 0.0], atol=1e-3
        )
    # The point 5 degrees to the left, seen across the half turn: the short way, half a view output.
    left = here + 400.0 * jnp.asarray([np.cos(np.radians(-178.0)), np.sin(np.radians(-178.0)), 0.0])
    x = np.asarray(view_error(here, jnp.asarray([177.0, 0.0]), left))
    np.testing.assert_allclose(x[3], 5.0 / VIEW_SCALE, atol=1e-3)
    # The same angle is further off a far point's hit box than off a near one's.
    near, far = (
        float(view_error(here, jnp.asarray([2.0, 0.0]), here + jnp.asarray([d, 0.0, 0.0]))[5]) for d in (200.0, 1500.0)
    )
    assert near < 1.0 / HIT_BOX_CAP < far


def test_the_hook_shows_a_moving_target_as_the_trainer_does() -> None:
    """The hook's own sightings, fed the places and the sight of the target over the steps of the trainer's episodes,
    give the target columns the trainer reads, step by step, for targets that move, come into sight and leave it."""
    config = dataclasses.replace(ORDERED, batch=16)
    state, obs = reset(jax.random.key(5), config)
    count = config.batch
    # The hook's agents: the learners, then their targets.
    hook = cast("Level0Hook", SimpleNamespace(_players=np.arange(count), _learners=count))
    named = jnp.arange(count) + count
    kept: Any = (
        jnp.full(count, -1, jnp.int32),
        jnp.full((count, SIGHTINGS), jnp.nan, jnp.float32),
        jnp.zeros((count, SIGHTINGS, 3), jnp.float32),
    )
    flags = []
    for tick, key in enumerate(jax.random.split(jax.random.key(6), 9)):
        seen = np.asarray(level0env.map_episodes(level0env._in_sight, state))
        sight = np.zeros((2 * count, 2 * count), bool)
        sight[np.arange(count), np.asarray(named)] = seen
        core = {
            "alive": jnp.ones(2 * count, jnp.bool_),
            "positions": jnp.concatenate([state.motors.position[:, 0], state.motors.position[:, 1]]),
        }
        lag = state.motors.tracking_lag[:, level0env.LEARNER]
        own, kept = Level0Hook._sightings(hook, _hook_input(state, obs), kept, core, jnp.asarray(sight), named, lag)
        trained = np.asarray(features(obs, False))[:, TARGET_COLUMNS]
        hooked = np.asarray(level0_features(own, obs.order))[:, TARGET_COLUMNS]
        np.testing.assert_allclose(hooked, trained, rtol=1e-5, atol=1e-5)
        flags.append(seen)
        # The small maps hide nothing, so every second target is taken out for three steps.
        gone = (np.arange(count) % 2 == 1) & (3 <= tick < 6)
        state = state._replace(has_target=jnp.asarray(~gone))
        result = step(state, scripted_policy(obs, key))
        state, obs = result.state, result.observation
    came = np.stack(flags)
    assert (came[1:] & ~came[:-1]).any()
    assert (~came[1:] & came[:-1]).any()
    # An order that names another agent, or none, starts with nothing seen of it.
    own, kept = Level0Hook._sightings(
        hook, _hook_input(state, obs), kept, core, jnp.zeros_like(jnp.asarray(sight)), named - count, lag
    )
    assert not np.asarray(own.target_in_sight).any()
    assert np.isnan(np.asarray(kept[1])).all()


def test_with_orders_the_teacher_labels_decode_back_to_the_teacher_move_point_and_view() -> None:
    state, obs = _moving(ORDERED)
    intents = scripted_policy(obs, jax.random.key(11))
    decoded = to_intent(obs, teacher_actions(state, obs, intents))
    np.testing.assert_allclose(np.asarray(decoded.move_point), np.asarray(intents.move_point), rtol=1e-5, atol=1e-3)
    teacher_view = np.asarray(level0env.teacher_view(state, intents))
    np.testing.assert_allclose(np.asarray(decoded.view_change), teacher_view, rtol=1e-5, atol=1e-4)


def test_the_trainer_and_the_hook_decode_an_action_to_the_same_intents() -> None:
    state, obs = _moving(ORDERED)
    width = ACTION + LEAN_CHOICES
    action = jax.random.uniform(jax.random.key(9), (ORDERED.batch, width), minval=-1.0, maxval=1.5)
    trained = to_intent(obs, action)
    own = _hook_input(state, obs)
    for bot in range(ORDERED.batch):
        hooked = learned_intents(action[bot], _bot(own, bot), _bot(obs.order, bot))
        for name in (
            "move_point",
            "view_change",
            "fire",
            "primitive",
            "primitive_point",
            "primitive_side",
            "reload",
            "slide",
            "lean",
        ):
            expected = np.asarray(getattr(trained, name)[bot])
            assert np.asarray(getattr(hooked, name)).tobytes() == expected.tobytes(), (bot, name)


def test_the_hook_carries_the_orders_gait_stance_and_fire_mode_to_the_motor() -> None:
    state, obs = _moving(ORDERED)
    own = _hook_input(state, obs)
    action = jax.random.uniform(jax.random.key(12), (ORDERED.batch, ACTION + LEAN_CHOICES), minval=-1.0, maxval=1.5)
    for bot in range(ORDERED.batch):
        order = _bot(obs.order, bot)
        hooked = learned_intents(action[bot], _bot(own, bot), order)
        for name, fields in level0order.gait_fields(order).items():
            assert np.asarray(getattr(hooked, name)).tobytes() == np.asarray(fields).tobytes(), (bot, name)


def test_orders_take_every_switch_whose_input_level1_can_give() -> None:
    TrainConfig.model_validate({"episode_loadout": True, "target_fires": True, "own_armour": True})
    for switch in ("own_armour", "own_weight"):
        TrainConfig.model_validate({"orders": True, "episode_loadout": True, "target_fires": True, switch: True})
    # Level 0 reads the target's armour class itself with orders, so this switch is allowed.
    TrainConfig.model_validate({"orders": True, "episode_loadout": True, "armour_seen": True})


def test_with_orders_the_drawn_weapon_loads_and_the_input_holds_its_own_stat_vector_and_no_armour() -> None:
    config = TrainConfig(orders=True, episode_loadout=True, weapon_draw=True, rays=8, hidden=8)
    with pytest.raises(ValueError, match="armour_seen needs episode_loadout"):
        TrainConfig(armour_seen=True)
    env = dataclasses.replace(ORDERED, target_health=True, episode_loadout=True, weapon_draw=True, batch=8)
    assert env.draws_weapon
    state, obs = reset(jax.random.key(3), env)
    assert obs.armour_seen is None
    assert state.armour_read is None
    x = np.asarray(features(obs, False))
    own = np.asarray(obs.own_weapon)
    assert x.shape[-1] == feature_count(episode_loadout=True, orders=True) + rays.ray_features(8)
    assert x.shape[-1] == feature_count(orders=True) + rays.ray_features(8) + len(weapon_stats.LAYOUT)
    # The own weapon's vector sits just before the lookahead and the order, and the episodes' drawn weapons differ.
    tail = LOOKAHEAD_FEATURES + ORDER_FEATURES
    assert x[:, -tail - own.shape[-1] : -tail].tolist() == own.tolist()
    assert len({row.tobytes() for row in own}) > 1
    # The hook builds the same input from the same state and the bot's own weapon.
    hooked = level0_features(_hook_input(state, obs)._replace(own_weapon=obs.own_weapon), obs.order)
    np.testing.assert_allclose(np.asarray(hooked), x, rtol=1e-6, atol=1e-6)
    params = initial_params(level0_net(config), config)
    assert np.isfinite(np.asarray(level0_net(config).apply(params, jnp.asarray(x))[0])).all()


def test_orders_accept_senses_and_falling_and_give_them_no_input() -> None:
    plain = TrainConfig(orders=True, hidden=8)
    both = TrainConfig(orders=True, senses=True, falling=True, hidden=8)
    width = fingerprint.level0_fingerprint(plain)["layout"]["observation"]["features"]
    assert fingerprint.level0_fingerprint(both)["layout"]["observation"]["features"] == width
    assert "falling" not in fingerprint.level0_fingerprint(both)["layout"]["observation"]
    net_in = initial_params(level0_net(both), both)
    assert jax.tree.map(jnp.shape, net_in) == jax.tree.map(jnp.shape, initial_params(level0_net(plain), plain))


def test_orders_keep_the_switches_the_level1_hook_plays() -> None:
    config = TrainConfig(orders=True, lean=True, weapon_lowering=True, ladder_training=True)
    assert (config.orders, config.lean, config.weapon_lowering, config.ladder_training) == (True,) * 4


def test_an_order_checkpoint_of_the_old_layout_reads_retrain(tmp_path: Path) -> None:
    config = TrainConfig(orders=True)
    old = fingerprint.level0_fingerprint(config)
    old["layout"]["order_interface"] = fingerprint.ORDER_INTERFACE_VERSION - 1
    checkpoint = tmp_path / "step-00000001.msgpack"
    fingerprint.write_sidecar(checkpoint, old)
    assert fingerprint.order_interface_refusal(checkpoint, config) is not None
    verdict = fingerprint.compare(old, fingerprint.level0_fingerprint(config))
    assert verdict == fingerprint.Verdict("retrain", ("order_interface",))


def test_the_reserved_jump_is_never_chosen_and_costs_the_policy_nothing() -> None:
    config = TrainConfig(orders=True, hidden=8)
    net, params = level0_net(config), initial_params(level0_net(config), config)
    x = jax.random.normal(jax.random.key(3), (16, trainer.feature_count(orders=True)))

    def choices(p: Any) -> Any:
        out: Any = net.apply(p, x)
        return out[1]

    logits = choices(params)
    others = jnp.delete(logits, JUMP, axis=-1)
    drawn = jax.random.bernoulli(jax.random.key(4), jax.nn.sigmoid(logits), (500, *logits.shape))
    assert not bool(drawn[..., JUMP].any())
    zeros = jnp.zeros((16, GAUSSIAN + CHOICES))
    without = jnp.zeros((16, GAUSSIAN + CHOICES - 1))
    mean, log_std = jnp.zeros((16, GAUSSIAN)), jnp.zeros(GAUSSIAN)
    np.testing.assert_array_equal(
        trainer._log_prob(mean, logits, log_std, zeros), trainer._log_prob(mean, others, log_std, without)
    )
    assert float(trainer._entropy(logits, log_std)) == pytest.approx(float(trainer._entropy(others, log_std)), abs=1e-6)
    grads = jax.grad(lambda p: choices(p).sum() + trainer._entropy(choices(p), log_std))(params)
    # The layer of the move and the view may have as many outputs, but the choices give it no gradient.
    kernels = [leaf for leaf in jax.tree.leaves(grads) if leaf.ndim == 2 and leaf.shape[1] == CHOICES and leaf.any()]
    assert len(kernels) == 1
    assert not np.asarray(kernels[0])[:, JUMP].any()
    assert np.isfinite(np.asarray(kernels[0])).all()
    assert np.asarray(kernels[0])[:, 0].any()


def test_with_the_jump_on_the_network_chooses_it_and_the_intent_carries_it() -> None:
    config = TrainConfig(orders=True, hidden=8, falling=True, jumping=True)
    net, params = level0_net(config), initial_params(level0_net(config), config)
    out: Any = net.apply(params, jnp.zeros((2, trainer.feature_count(orders=True))))
    assert bool((out[1][:, JUMP] > -100.0).all())
    action = jnp.zeros((2, GAUSSIAN + CHOICES)).at[1, GAUSSIAN + JUMP].set(1.0)
    asked = level0io.action_intents(jnp.zeros((2, 3)), action, lambda: jnp.zeros((2, 3)), jumps=True)
    assert asked.jump is not None
    assert np.asarray(asked.jump).tolist() == [False, True]
    assert np.asarray(trainer.positional_bits(asked))[:, JUMP].tolist() == [0.0, 1.0]
    assert level0io.action_intents(jnp.zeros((2, 3)), action, lambda: jnp.zeros((2, 3))).jump is None
    prints = [fingerprint.level0_fingerprint(c) for c in (config, config.model_copy(update={"jumping": False}))]
    assert fingerprint.compare(*prints).action == "retrain"


def test_the_input_says_in_both_worlds_that_the_bot_lies_down() -> None:
    state, _ = _moving(ORDERED)
    order = state.order._replace(prone=jnp.arange(ORDERED.batch) % 2 == 0, crouch=jnp.zeros(ORDERED.batch, jnp.bool_))
    result = step(state._replace(order=order), level0env.idle_intents(ORDERED.batch))
    own = _hook_input(result.state, result.observation)
    assert np.asarray(result.observation.prone).tolist() == [True, False] * 2
    np.testing.assert_array_equal(np.asarray(own.prone), np.asarray(result.observation.prone))
    read = np.asarray(level0_features(own, result.state.order))
    upright = np.asarray(level0_features(own._replace(prone=jnp.zeros(4, jnp.bool_)), result.state.order))
    assert np.argwhere(read != upright).tolist() == [[0, 6], [2, 6]]


def test_the_use_output_alone_is_a_press_of_use() -> None:
    _, obs = _moving(PLAIN)
    action = jnp.zeros((PLAIN.batch, ACTION), jnp.float32)
    for column, pressed in ((USE, True), (JUMP, False)):
        assert bool(to_intent(obs, action.at[:, GAUSSIAN + column].set(1.0)).use.all()) == pressed


def _input_and_decode(config: Level0Config) -> bytes:
    """What the trainer reads of moving bots, and the intents it decodes from one fixed set of actions."""
    _, obs = _moving(config)
    action = jax.random.uniform(jax.random.key(9), (config.batch, ACTION), minval=-1.0, maxval=1.5)
    # Choice values on both sides of the decode's threshold, and close to it.
    action = action.at[:, GAUSSIAN:].set(jnp.linspace(0.3, 0.7, config.batch * CHOICES).reshape(-1, CHOICES))
    leaves = [features(obs, True), *jax.tree.leaves(to_intent(obs, action))]
    return b"".join(np.asarray(leaf).tobytes() for leaf in leaves)


def test_only_with_orders_does_the_order_stage_change_the_trainer_input_and_decode() -> None:
    def with_stage(config: Level0Config, stage: str) -> bytes:
        return _input_and_decode(dataclasses.replace(config, order_stage=stage))

    assert with_stage(PLAIN, "aim") == with_stage(PLAIN, "movement")
    assert with_stage(ORDERED, "aim") != with_stage(ORDERED, "movement")
