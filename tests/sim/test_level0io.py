"""Level 0 reads and writes the same under level 1 as in its own trainer with orders on."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import fingerprint, level0env, rays, weapon_stats
from mapgen.sim.level0env import Level0Config, Observation, reset, scripted_policy, step
from mapgen.sim.level0hook import Level0Input, learned_intents, learner_input, level0_features
from mapgen.sim.level0io import (
    ACTION,
    CROUCH_CHOICES,
    FIRE_MODE_CHOICES,
    FIRE_MODE_FEATURES,
    GAUSSIAN,
    LEAN_CHOICES,
    LOOKAHEAD_FEATURES,
    SWITCH_CHOICES,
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
        assert trained[bot].tobytes() == hooked.tobytes(), bot


def test_the_order_input_drops_the_route_and_target_columns() -> None:
    _, obs = _moving(ORDERED)
    shifted = obs._replace(
        waypoint=obs.waypoint + 500.0,
        route_point=obs.route_point + 500.0,
        target_seen=obs.target_seen + 500.0,
        target_velocity=obs.target_velocity + 50.0,
        knobs=obs.knobs + 1.0,
    )
    assert np.asarray(features(obs, False)).tobytes() == np.asarray(features(shifted, False)).tobytes()


def test_with_orders_the_teacher_labels_decode_back_to_the_teacher_move_point_and_view() -> None:
    state, obs = _moving(ORDERED)
    intents = scripted_policy(obs, jax.random.key(11))
    decoded = to_intent(obs, teacher_actions(state, obs, intents))
    np.testing.assert_allclose(np.asarray(decoded.move_point), np.asarray(intents.move_point), rtol=1e-5, atol=1e-3)
    teacher_view = np.asarray(level0env.teacher_view(state, intents))
    np.testing.assert_allclose(np.asarray(decoded.view_change), teacher_view, rtol=1e-5, atol=1e-4)


def test_the_trainer_and_the_hook_decode_an_action_to_the_same_intents() -> None:
    state, obs = _moving(ORDERED)
    width = ACTION + LEAN_CHOICES + CROUCH_CHOICES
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
            "crouch",
        ):
            expected = np.asarray(getattr(trained, name)[bot])
            assert np.asarray(getattr(hooked, name)).tobytes() == expected.tobytes(), (bot, name)


def test_with_orders_and_the_fire_mode_the_input_carries_the_mode_and_both_decode_the_burst() -> None:
    config = dataclasses.replace(ORDERED, fire_mode=True)
    state, obs = _moving(config)
    trained = np.asarray(features(obs, False))
    plain = np.asarray(features(_moving(ORDERED)[1], False))
    assert trained.shape[-1] == plain.shape[-1] + FIRE_MODE_FEATURES
    assert trained.shape[-1] == feature_count(orders=True, fire_mode=True) + rays.ray_features(config.rays)
    own = _hook_input(state, obs)._replace(fire_burst=obs.fire_burst, burst_left=obs.burst_left)
    for bot in range(config.batch):
        hooked = np.asarray(level0_features(_bot(own, bot), _bot(obs.order, bot)))
        assert trained[bot].tobytes() == hooked.tobytes(), bot
    width = ACTION + LEAN_CHOICES + CROUCH_CHOICES + SWITCH_CHOICES + FIRE_MODE_CHOICES
    action = jax.random.uniform(jax.random.key(12), (config.batch, width), minval=-1.0, maxval=1.5)
    decoded = to_intent(obs, action)
    assert decoded.burst is not None
    np.testing.assert_array_equal(np.asarray(decoded.burst), np.asarray(action[:, -1] > 0.5))
    for bot in range(config.batch):
        hooked_intents = learned_intents(action[bot], _bot(own, bot), _bot(obs.order, bot))
        assert np.asarray(hooked_intents.burst).tobytes() == np.asarray(decoded.burst[bot]).tobytes(), bot


def test_orders_refuse_a_switch_whose_input_level1_cannot_give() -> None:
    TrainConfig.model_validate({"episode_loadout": True, "target_fires": True, "own_armour": True})
    for switch in ("own_armour", "own_weight"):
        with pytest.raises(ValueError, match=rf"orders is on and \['{switch}'\]"):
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
    config = TrainConfig(orders=True, lean=True, crouch=True, weapon_lowering=True, ladder_training=True)
    assert (config.orders, config.lean, config.crouch, config.weapon_lowering, config.ladder_training) == (True,) * 5


def test_an_order_checkpoint_of_the_old_layout_reads_retrain(tmp_path: Path) -> None:
    config = TrainConfig(orders=True)
    old = fingerprint.level0_fingerprint(config)
    old["layout"]["order_interface"] = fingerprint.ORDER_INTERFACE_VERSION - 1
    checkpoint = tmp_path / "step-00000001.msgpack"
    fingerprint.write_sidecar(checkpoint, old)
    assert fingerprint.order_interface_refusal(checkpoint, config) is not None
    verdict = fingerprint.compare(old, fingerprint.level0_fingerprint(config))
    assert verdict == fingerprint.Verdict("retrain", ("order_interface",))


def _digest(*arrays: Any) -> str:
    """Floats rounded to 4 places (they come from a separately compiled program), the rest as they are."""
    hasher = hashlib.sha256()
    for array in arrays:
        value = np.asarray(array)
        hasher.update(np.round(value, 4).tobytes() if value.dtype.kind == "f" else value.tobytes())
    return hasher.hexdigest()


# What the trainer reads and decodes without orders. The input gained the "aim punch has settled" feature (790ac96d7),
# so the digest was refreshed.
PLAIN_DIGEST = "3c4502723349c77eda84bf947d02e0c0742dd97e997cab7f6c8c4c6863f36ab4"


def test_without_orders_the_trainer_input_and_decode_are_unchanged() -> None:
    _, obs = _moving(PLAIN)
    action = jax.random.uniform(jax.random.key(9), (PLAIN.batch, ACTION), minval=-1.0, maxval=1.5)
    # Choice values on both sides of the decode's threshold, and close to it.
    action = action.at[:, GAUSSIAN:].set(jnp.linspace(0.3, 0.7, PLAIN.batch * 5).reshape(PLAIN.batch, 5))
    intents = to_intent(obs, action)
    leaves = [leaf for leaf in jax.tree.leaves(intents) if leaf is not None]
    assert _digest(features(obs, True), *leaves) == PLAIN_DIGEST
