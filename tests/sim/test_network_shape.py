"""The level-0 network shape: each depth, activation and layer norm builds and trains; the default is the original."""

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen

from mapgen.sim import level0env, level0io, trainer
from mapgen.sim.grenadestage import THROW_FEATURES, GrenadeEnvironment
from mapgen.sim.sweep import checkpoint_shape


class _OriginalNet(linen.Module):
    """The network before its shape was configurable: two tanh layers in each head."""

    hidden: int

    @linen.compact
    def __call__(self, x: Any) -> tuple[Any, Any, Any, Any]:
        actor = linen.tanh(linen.Dense(self.hidden)(x))
        actor = linen.tanh(linen.Dense(self.hidden)(actor))
        mean, logits = linen.Dense(trainer.GAUSSIAN)(actor), linen.Dense(trainer.CHOICES)(actor)
        critic = linen.tanh(linen.Dense(self.hidden)(x))
        critic = linen.tanh(linen.Dense(self.hidden)(critic))
        log_std = self.param("log_std", linen.initializers.constant(-1.5), (trainer.GAUSSIAN,))
        return mean, logits, log_std, linen.Dense(1)(critic)[..., 0]


def _config(**extra: Any) -> trainer.TrainConfig:
    return trainer.TrainConfig(
        seed=3,
        hidden=8,
        ppo_iterations=1,
        rollout_episodes=2,
        ppo_epochs=1,
        episode_seconds=0.5,
        exam_episodes=2,
        checkpoint_every=1,
        **extra,
    )


def test_the_default_network_has_the_parameters_and_outputs_of_the_original() -> None:
    """Apart from the value layer, which has one output per reward term and starts at zero, and the jump choice,
    which a network without jumping never chooses."""
    x = jax.random.normal(jax.random.key(1), (4, trainer.FEATURES))
    new = trainer.Level0Net(hidden=8)
    old = _OriginalNet(hidden=8)
    new_params = new.init(jax.random.key(0), x)
    old_params = old.init(jax.random.key(0), x)
    assert str(jax.tree_util.tree_structure(new_params)) == str(jax.tree_util.tree_structure(old_params))
    value = "Dense_6"
    for name, layer in new_params["params"].items():
        if name == value:
            assert np.shape(layer["kernel"]) == (8, len(level0env.REWARD_TERMS))
            assert not any(np.asarray(leaf).any() for leaf in layer.values())
            continue
        for got, want in zip(jax.tree.leaves(layer), jax.tree.leaves(old_params["params"][name]), strict=True):
            assert np.array_equal(np.asarray(got), np.asarray(want))
    *outputs, values = new.apply(new_params, x)
    original: Any = old.apply(old_params, x)
    wanted = (original[0], level0io.with_reserved_off(original[1]), original[2])
    for got, want in zip(outputs, wanted, strict=True):
        assert np.array_equal(np.asarray(got), np.asarray(want))
    assert not np.asarray(values).any()


@pytest.mark.parametrize(
    ("depth", "activation", "layer_norm"), [(3, "tanh", False), (2, "silu", False), (2, "tanh", True)]
)
def test_each_network_choice_builds_with_its_own_layers(depth: int, activation: str, layer_norm: bool) -> None:
    net = trainer.Level0Net(hidden=8, depth=depth, activation=activation, layer_norm=layer_norm)
    params = net.init(jax.random.key(0), jnp.zeros((2, trainer.FEATURES)))["params"]
    assert sum(k.startswith("Dense_") for k in params) == 2 * depth + 3
    assert sum(k.startswith("LayerNorm_") for k in params) == (2 * depth if layer_norm else 0)
    plain = trainer.Level0Net(hidden=8, depth=depth).init(jax.random.key(0), jnp.zeros((2, trainer.FEATURES)))
    x = jax.random.normal(jax.random.key(2), (2, trainer.FEATURES))
    other = net.apply({"params": params}, x)[0]
    if activation == "silu" or layer_norm:
        assert not np.allclose(
            np.asarray(other), np.asarray(trainer.Level0Net(hidden=8, depth=depth).apply(plain, x)[0])
        )


@pytest.mark.parametrize("extra", [{"depth": 3}, {"activation": "silu", "layer_norm": True}])
def test_a_run_of_each_network_choice_trains_one_step_and_its_checkpoint_shows_the_shape(
    tmp_path: Path, extra: dict[str, Any]
) -> None:
    config = _config(**extra)
    (tmp_path / "config.yaml").write_text(config.model_dump_json(), encoding="utf-8")
    assert trainer.train(tmp_path) == 1
    last = sorted((tmp_path / trainer.CHECKPOINT_DIR).glob("step-*.msgpack"))[-1]
    assert checkpoint_shape(last.read_bytes()) == (8, extra.get("depth", 2), extra.get("layer_norm", False))


def test_a_checkpoint_trained_with_the_defaults_loads_into_the_default_network_and_not_a_deeper_one(
    tmp_path: Path,
) -> None:
    (tmp_path / "config.yaml").write_text(_config().model_dump_json(), encoding="utf-8")
    trainer.train(tmp_path)
    data = sorted((tmp_path / trainer.CHECKPOINT_DIR).glob("step-*.msgpack"))[-1].read_bytes()
    run = tmp_path / "again"
    run.mkdir()
    (run / "config.yaml").write_text(_config().model_dump_json(), encoding="utf-8")
    trainer.Trainer(run).params_from_bytes(data)
    deeper = tmp_path / "deeper"
    deeper.mkdir()
    (deeper / "config.yaml").write_text(_config(depth=3).model_dump_json(), encoding="utf-8")
    with pytest.raises(trainer.TrainerError):
        trainer.Trainer(deeper).params_from_bytes(data)


def test_the_grenade_stage_reads_a_deeper_normalised_silu_trunk() -> None:
    config = _config(depth=3, activation="silu", layer_norm=True)
    env = GrenadeEnvironment(config)
    level0 = env.trainer._initial().params
    x = jnp.zeros((2, THROW_FEATURES))
    trunk = env._trunk({"params": level0["params"]}, x)
    assert trunk.shape == (2, 8)
