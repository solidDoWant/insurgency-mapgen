"""With `orders` on, the level-0 trainer reads and writes what level 0 reads and writes under level 1."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import fingerprint
from mapgen.sim.level0env import Level0Config, reset
from mapgen.sim.level0hook import Level0Input, learned_level0, level0_features
from mapgen.sim.level0order import Order
from mapgen.sim.trainer import ACTION, TrainConfig, features, to_intent

SMALL = Level0Config(batch=8, episode_seconds=1.0, map_seeds=2, orders=True, guns="aim")


def _bot(tree: object, index: int) -> object:
    return jax.tree.map(lambda leaf: leaf[index], tree)


def test_the_trainer_input_equals_the_input_the_hook_builds_from_the_same_bot_and_order() -> None:
    _, obs = reset(jax.random.key(2), SMALL)
    assert obs.order is not None
    # A fresh reset has no velocity and an upright bot: give them values so each input column is read.
    obs = obs._replace(velocity=jnp.full_like(obs.velocity, 120.0), crouched=jnp.ones_like(obs.crouched))
    trained = np.asarray(features(obs, False))
    for i in range(SMALL.batch):
        # What `Level0Hook` knows of the bot, read field by field off the observation.
        own = Level0Input(
            position=obs.position[i],
            view=jnp.stack([obs.yaw[i], obs.pitch[i]]),
            velocity=obs.velocity[i],
            crouched=obs.crouched[i],
            ammo_estimate=obs.ammo_estimate[i],
            reloading=obs.reloading[i],
            weapon_ready=jnp.asarray(True),
            rays=jnp.stack([obs.ray_dist[i], obs.ray_floor[i], obs.ray_low[i]], axis=-1),
            now=obs.time[i],
            sprint_time=jnp.float32(0.0),
            round_by_round=jnp.asarray(False),
            throw_point=obs.position[i],
        )
        built = np.asarray(level0_features(own, _bot(obs.order, i)))  # type: ignore[arg-type]
        np.testing.assert_array_equal(trained[i], built)


def test_the_order_input_drops_the_route_and_target_columns() -> None:
    _, obs = reset(jax.random.key(2), SMALL)
    shifted = obs._replace(
        waypoint=obs.waypoint + 500.0,
        route_point=obs.route_point + 500.0,
        target_seen=obs.target_seen + 500.0,
        target_velocity=obs.target_velocity + 50.0,
        knobs=obs.knobs + 1.0,
    )
    np.testing.assert_array_equal(np.asarray(features(obs, False)), np.asarray(features(shifted, False)))


def test_the_trainer_and_the_learned_level0_decode_the_same_output_into_the_same_intents() -> None:
    _, obs = reset(jax.random.key(3), SMALL)
    action = jax.random.normal(jax.random.key(4), (SMALL.batch, ACTION))
    trained = to_intent(obs, action)
    for i in range(SMALL.batch):
        order: Order = _bot(obs.order, i)  # type: ignore[assignment]
        own = Level0Input(
            position=obs.position[i],
            view=jnp.zeros(2),
            velocity=jnp.zeros(3),
            crouched=jnp.asarray(False),
            ammo_estimate=jnp.float32(0.0),
            reloading=jnp.asarray(False),
            weapon_ready=jnp.asarray(True),
            rays=jnp.zeros((0, 3)),
            now=jnp.float32(0.0),
            sprint_time=jnp.float32(0.0),
            round_by_round=jnp.asarray(False),
            throw_point=obs.position[i],
        )

        def network(_params: object, _own: Level0Input, _order: Order, out: jax.Array = action[i]) -> jax.Array:
            return out

        intents, _ = learned_level0(network)(None, (), own, order)
        np.testing.assert_array_equal(np.asarray(intents.move_point), np.asarray(trained.move_point[i]))
        np.testing.assert_array_equal(np.asarray(intents.view_change), np.asarray(trained.view_change[i]))
        assert bool(intents.fire) == bool(trained.fire[i])


@pytest.mark.parametrize("switch", ["senses", "episode_loadout", "urgency", "ladder_training"])
def test_orders_refuses_a_switch_level_1_cannot_supply_and_names_it(switch: str) -> None:
    with pytest.raises(ValueError, match=switch):
        TrainConfig(orders=True, **{switch: True})  # type: ignore[arg-type]
    assert getattr(TrainConfig(**{switch: True}), switch)  # type: ignore[arg-type]


def test_a_checkpoint_of_the_previous_order_layout_reads_retrain_at_the_level_1_pin(tmp_path: Path) -> None:
    config = TrainConfig(orders=True)
    current = fingerprint.level0_fingerprint(config)
    previous = fingerprint.level0_fingerprint(config)
    previous["layout"]["order_interface"] = fingerprint.ORDER_INTERFACE_VERSION - 1
    assert fingerprint.compare(previous, current).action == "retrain"
    checkpoint = tmp_path / "step-00000001.msgpack"
    fingerprint.write_sidecar(checkpoint, previous)
    assert fingerprint.order_interface_refusal(checkpoint, config) is not None
    assert fingerprint.ORDER_INTERFACE_VERSION == 2


def test_the_input_width_without_orders_is_the_old_width() -> None:
    _, obs = reset(jax.random.key(1), replace(SMALL, orders=False))
    assert features(obs, False).shape[-1] == 28 + obs.ray_dist.shape[-1] * 3
