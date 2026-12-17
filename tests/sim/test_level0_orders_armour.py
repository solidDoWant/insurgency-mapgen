"""A level 0 that takes orders reads the target's armour class itself, only while the target is in sight."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0io, level0loadout, trainer, weapon_stats
from mapgen.sim.level0env import _observe, map_episodes, reset
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_level0_episode_loadout import _open_corridor_config, _remembered, _with_wall


def test_a_run_with_orders_loads_the_armour_switch_and_still_refuses_the_bots_own_armour() -> None:
    config = TrainConfig(orders=True, episode_loadout=True, armour_seen=True)
    assert config.armour_seen
    with pytest.raises(ValueError, match=r"orders is on and \['own_armour'\]"):
        TrainConfig(orders=True, own_armour=True)


def test_the_orders_input_is_wider_by_the_armour_vector_only_with_the_switch() -> None:
    both = trainer.feature_count(orders=True, episode_loadout=True, armour_seen=True)
    assert both - trainer.feature_count(orders=True, episode_loadout=True) == len(weapon_stats.ARMOUR_LAYOUT)
    assert level0io.feature_width(0, armour_seen=True) - level0io.feature_width(0) == len(weapon_stats.ARMOUR_LAYOUT)


def _orders_input(state: Any) -> Any:
    obs = map_episodes(_observe, state._replace(armour_read=_remembered(state)))
    own = trainer.level0_input(obs)
    return own._replace(lookahead=jnp.zeros((*own.position.shape[:-1], level0io.LOOKAHEAD_FEATURES)))


def _placed(wall: bool, apart: float) -> Any:
    state, _ = reset(jax.random.key(4), _open_corridor_config())
    motors = state.motors
    position = motors.position.at[:, 0, :].set(jnp.array([0.0, 0.0, 0.0])).at[:, 1, :].set(jnp.array([apart, 0.0, 0.0]))
    state = state._replace(motors=motors._replace(position=position), has_target=jnp.ones_like(state.has_target))
    return _with_wall(state, wall)


def test_the_orders_input_shows_the_true_class_of_a_target_in_sight() -> None:
    state = _placed(False, 300.0)
    own = _orders_input(state)
    expected = np.asarray(level0loadout.armour_seen(state.loadout_armour))
    assert len(set(np.asarray(state.loadout_armour).tolist())) == len(level0loadout.ARMOUR_CLASSES)
    assert np.asarray(own.armour_seen).tolist() == expected.tolist()


def test_the_orders_input_reads_unknown_for_a_target_behind_a_wall_even_after_a_sighting() -> None:
    seen = _placed(False, 300.0)
    kept = seen._replace(armour_read=_remembered(seen))
    hidden = _with_wall(kept, True)
    own = _orders_input(hidden)
    assert (np.asarray(own.armour_seen) == 0.0).all()
    assert (np.asarray(_remembered(hidden)) == level0loadout.NOT_SEEN).all()


def test_the_conv_ring_net_of_an_orders_run_with_the_armour_input_cuts_the_ring_where_the_input_has_it() -> None:
    rays = 8
    config = TrainConfig(
        orders=True, episode_loadout=True, armour_seen=True, ring_encoder="conv", rays=rays, hidden=8, depth=1
    )
    net = trainer.level0_net(config)
    params = trainer.initial_params(net, config)
    assert params is not None
    width = 3 * rays + trainer.feature_count(orders=True, episode_loadout=True, armour_seen=True)
    x = jnp.arange(width, dtype=jnp.float32)
    rest, ring = trainer.split_ring(x, rays, net.after_rays)
    first = level0io.OWN_FEATURES
    runs = np.asarray(x[first : first + 3 * rays]).reshape(3, rays).T
    assert np.asarray(ring).tolist() == runs.tolist()
    assert rest.shape[-1] == width - 3 * rays
