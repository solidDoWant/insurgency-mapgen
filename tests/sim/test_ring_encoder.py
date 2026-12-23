"""The ring (1-D convolution) encoder of the level-0 network."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen

from mapgen.sim import hlocount, level0env, rays, trainer
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0io import NEVER_CHOSEN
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


class _ConvRing(linen.Module):
    """The ring encoder as two `linen.Conv` layers with circular padding: the reference the encoder must match."""

    @linen.compact
    def __call__(self, ring: Any) -> Any:
        for _ in range(2):
            ring = linen.tanh(linen.Conv(trainer.RING_CHANNELS, (trainer.RING_KERNEL,), padding="CIRCULAR")(ring))
        return ring


@pytest.mark.parametrize("rays_in_ring", [4, RAYS, 32])
def test_the_encoder_matches_a_circular_convolution_with_the_same_weights(rays_in_ring: int) -> None:
    ring = jnp.asarray(np.random.default_rng(rays_in_ring).normal(size=(2, 5, rays_in_ring, 3)).astype(np.float32))
    reference: Any = _ConvRing()
    params = reference.init(jax.random.key(7), ring)
    encoder: Any = RingEncoder()
    # The convolution's parameters load into the encoder as they are, and the encoder makes the same ones.
    assert jax.tree_util.tree_map(np.shape, encoder.init(jax.random.key(7), ring)) == jax.tree_util.tree_map(
        np.shape, params
    )
    expected = np.asarray(reference.apply(params, ring))
    got = np.asarray(encoder.apply(params, ring))
    assert got.shape == expected.shape
    assert np.allclose(got, expected, atol=1e-5)

    def loss(module: Any) -> Any:
        return lambda p, r: jnp.sum(jnp.sin(module.apply(p, r)))

    want_p, want_r = jax.grad(loss(reference), argnums=(0, 1))(params, ring)
    got_p, got_r = jax.grad(loss(encoder), argnums=(0, 1))(params, ring)
    assert np.allclose(np.asarray(got_r), np.asarray(want_r), atol=1e-5)
    for got_leaf, want_leaf in zip(jax.tree_util.tree_leaves(got_p), jax.tree_util.tree_leaves(want_p), strict=True):
        assert np.allclose(np.asarray(got_leaf), np.asarray(want_leaf), atol=1e-4)


def test_the_encoder_starts_from_the_same_weights_as_the_convolution() -> None:
    ring = jnp.asarray(_ring())
    a = RingEncoder().init(jax.random.key(3), ring)
    b = _ConvRing().init(jax.random.key(3), ring)
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


class _GatherLayer(linen.Module):
    """A ring layer whose window is a gather of each slot's neighbours: the form the rolls must match."""

    features: int

    @linen.compact
    def __call__(self, ring: Any) -> Any:
        rays_in_ring, channels = ring.shape[-2:]
        kernel = self.param("kernel", linen.initializers.lecun_normal(), (3, channels, self.features), jnp.float32)
        bias = self.param("bias", linen.initializers.zeros_init(), (self.features,), jnp.float32)
        slots = np.arange(rays_in_ring)
        neighbours = np.stack([(slots - 1) % rays_in_ring, slots, (slots + 1) % rays_in_ring], axis=-1)
        window = jnp.take(ring, jnp.asarray(neighbours), axis=-2).reshape(*ring.shape[:-1], 3 * channels)
        return window @ kernel.reshape(3 * channels, self.features) + bias


class _GatherRing(linen.Module):
    @linen.compact
    def __call__(self, ring: Any) -> Any:
        for layer in range(2):
            ring = linen.tanh(_GatherLayer(trainer.RING_CHANNELS, name=f"Conv_{layer}")(ring))
        return ring


@pytest.mark.parametrize("rays_in_ring", [4, 32])
def test_the_encoder_gives_the_bytes_of_a_neighbour_gather(rays_in_ring: int) -> None:
    ring = jnp.asarray(np.random.default_rng(rays_in_ring).normal(size=(4, 9, rays_in_ring, 3)).astype(np.float32))
    reference: Any = _GatherRing()
    params = jax.tree_util.tree_map(
        lambda p: p + 0.1, reference.init(jax.random.key(rays_in_ring), ring)
    )  # a bias that is not zero
    encoder: Any = RingEncoder()
    assert np.asarray(encoder.apply(params, ring)).tobytes() == np.asarray(reference.apply(params, ring)).tobytes()


def test_the_encoders_update_compiles_without_a_convolution_gather_or_scatter() -> None:
    net: Any = Level0Net(hidden=8, rays=RAYS, ring_encoder="conv")
    x = jnp.zeros((4, FLAT + 3 * RAYS), jnp.float32)
    params = net.init(jax.random.key(0), x)

    def loss(p: Any, x: Any) -> jax.Array:
        mean, logits, _, value = net.apply(p, x)
        return jnp.sum(mean**2) + jnp.sum(logits**2) + jnp.sum(value**2)

    ops = hlocount.count_ops(jax.value_and_grad(loss), params, x)
    assert ops.get("dot", 0) > 0
    for op in ("convolution", "gather", "scatter"):
        assert op not in ops


def test_conv_net_trains_one_step() -> None:
    net: Any = Level0Net(hidden=8, rays=RAYS, ring_encoder="conv")
    x = jnp.asarray(_input())
    params = net.init(jax.random.key(0), x)
    assert "RingEncoder_0" in params["params"]

    def loss(p: Any) -> jax.Array:
        mean, logits, _, value = net.apply(p, x)
        # A choice that the input shuts has a logit far below every other one, which no weight moves.
        return jnp.sum(mean**2) + jnp.sum(jnp.where(logits > NEVER_CHOSEN, logits, 0.0) ** 2) + jnp.sum(value**2)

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
    config = TrainConfig(hidden=8, rays=4, ray_refresh=2, ring_encoder="conv", rollout_episodes=2)
    run = trainer.Trainer(tmp_path, config)
    params = run._initial().params
    assert "RingEncoder_0" in params["params"]
    assert params["params"]["Dense_0"]["kernel"].shape[0] == trainer.FEATURES + 4 * trainer.RING_CHANNELS


@pytest.mark.parametrize("senses", [False, True])
def test_the_ring_is_read_from_where_the_features_put_it(senses: bool) -> None:
    config = level0env.Level0Config(batch=2, rays=RAYS, ray_refresh=1)
    state, _ = level0env.reset(jax.random.key(0), config)
    obs = level0env.step(state, idle_intents(2)).observation
    x = trainer.features(obs, senses)
    assert x.shape[-1] == trainer.feature_count(senses) + rays.ray_features(RAYS)
    flat, ring = trainer.split_ring(x, RAYS, trainer.SENSE_FEATURES if senses else 0)
    expected = np.stack([obs.ray_dist, obs.ray_floor, obs.ray_low], axis=-1)
    assert np.array_equal(np.asarray(ring), expected)
    assert flat.shape[-1] == trainer.feature_count(senses)
    assert np.array_equal(np.asarray(flat[..., :FLAT]), np.asarray(x[..., :FLAT]))
    if senses:
        assert np.array_equal(
            np.asarray(flat[..., -trainer.SENSE_FEATURES :]), np.asarray(x[..., -trainer.SENSE_FEATURES :])
        )
        assert np.array_equal(np.asarray(flat[..., -1]), np.asarray(x[..., -1]))

    net: Any = Level0Net(hidden=8, rays=RAYS, ring_encoder="conv", after_rays=trainer.SENSE_FEATURES if senses else 0)
    params = net.init(jax.random.key(0), x)
    assert (
        params["params"]["Dense_0"]["kernel"].shape[0] == trainer.feature_count(senses) + RAYS * trainer.RING_CHANNELS
    )
    assert np.isfinite(np.asarray(net.apply(params, x)[0])).all()
