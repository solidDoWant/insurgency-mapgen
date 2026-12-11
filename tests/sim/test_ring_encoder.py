"""The ring (1-D convolution) encoder of the level-0 network."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from mapgen.sim import trainer
from mapgen.sim.trainer import Level0Net, RingEncoder, TrainConfig

RAYS = 8
FLAT = 6


def _ring(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(3, RAYS, 3)).astype(np.float32)


def _input(seed: int = 0) -> np.ndarray:
    flat = np.random.default_rng(seed + 1).normal(size=(3, FLAT)).astype(np.float32)
    return np.concatenate([flat, np.swapaxes(_ring(seed), 1, 2).reshape(3, -1)], axis=-1)


def test_turning_the_ring_one_slot_turns_the_encoding_one_slot() -> None:
    encoder: Any = RingEncoder()
    ring = jnp.asarray(_ring())
    params = encoder.init(jax.random.key(0), ring)
    base = encoder.apply(params, ring)
    for shift in (1, 3, -1):
        assert np.allclose(
            encoder.apply(params, jnp.roll(ring, shift, axis=1)), jnp.roll(base, shift, axis=1), atol=1e-6
        )
    assert not np.allclose(encoder.apply(params, jnp.roll(ring, 1, axis=1)), base, atol=1e-3)


def test_conv_net_trains_one_step() -> None:
    net: Any = Level0Net(hidden=8, rays=RAYS, ring_encoder="conv")
    x = jnp.asarray(_input())
    params = net.init(jax.random.key(0), x)
    assert "RingEncoder_0" in params["params"]

    def loss(p: Any) -> jax.Array:
        mean, logits, _, value = net.apply(p, x)
        return jnp.sum(mean**2) + jnp.sum(logits**2) + jnp.sum(value**2)

    grads = jax.grad(loss)(params)
    optimizer = optax.adam(1e-2)
    updates, _ = optimizer.update(grads, optimizer.init(params), params)
    new = optax.apply_updates(params, updates)
    assert float(loss(new)) < float(loss(params))


@pytest.mark.parametrize("encoder", ["concat", "conv"])
def test_output_is_byte_identical_across_two_runs(encoder: str) -> None:
    def run() -> bytes:
        net: Any = Level0Net(hidden=8, rays=RAYS, ring_encoder=encoder)
        x = jnp.asarray(_input())
        out = net.apply(net.init(jax.random.key(4), x), x)
        return b"".join(np.asarray(o).tobytes() for o in out)

    assert run() == run()


def test_no_rays_means_conv_changes_nothing() -> None:
    x = jnp.zeros((2, trainer.FEATURES)) + 0.3
    plain: Any = Level0Net(hidden=8)
    conv: Any = Level0Net(hidden=8, rays=0, ring_encoder="conv")
    params = plain.init(jax.random.key(0), x)
    assert str(jax.tree_util.tree_structure(params)) == str(
        jax.tree_util.tree_structure(conv.init(jax.random.key(0), x))
    )
    for a, b in zip(plain.apply(params, x), conv.apply(params, x), strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_config_defaults_to_concat_and_rejects_unknown_encoders() -> None:
    assert TrainConfig().ring_encoder == "concat"
    with pytest.raises(ValueError, match="ring_encoder"):
        TrainConfig(ring_encoder="lstm")  # type: ignore[arg-type]


def test_trainer_builds_its_conv_network_over_the_configured_rays(tmp_path: Any) -> None:
    config = TrainConfig(hidden=8, rays=4, ring_encoder="conv", rollout_episodes=2, bc_episodes=2)
    run = trainer.Trainer(tmp_path, config)
    params = run._initial().params
    assert "RingEncoder_0" in params["params"]
    assert params["params"]["Dense_0"]["kernel"].shape[0] == trainer.FEATURES + 4 * trainer.RING_CHANNELS
