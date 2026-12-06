"""The environment of the grenade sub-stage in the curriculum trainer (`mapgen.sim.curriculum_trainer`).

One throw is one decision, so the stage is a bandit: the policy reads the throw (`mapgen.sim.grenadeenv.Episode`:
the distance and rise to the target, the geometry and the size and place of the cover) and gives the yaw, the
pitch, the throw mode and the cook time. The reward counts outcomes only (the blast's damage at the target, less
the seconds the grenade lay on the ground). A new policy is warmed up by behaviour cloning on the scripted
throwers; training is then a policy gradient with the mean reward of the batch as the baseline. Episodes of the
three geometries come in turn.

A checkpoint holds the network weights only (the optimiser starts again). The weights of the earlier sub-stages
belong to another network, so a checkpoint of this stage's own format is the only one it reads.

The exam throws the greedy policy (the mean action) and the scripted throwers on the training and hold-out maps.
`spread` is the difference between two exams of the same policy with different seeds.
"""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen, serialization

from mapgen.sim import grenadeenv, grenadeexam
from mapgen.sim.grenadeenv import GEOMETRIES, Action, Episode, scripted_policy
from mapgen.sim.level0env import Level0Config
from mapgen.sim.trainer import TrainConfig, Trainer, _State

ACTIONS = 4
YAW_SCALE, PITCH_SCALE, PITCH_OFFSET = 0.5, 0.5, 0.3
COOK_SCALE, COOK_OFFSET = 2.5, 2.5
LOG_STD = -1.5


def features(ep: Episode) -> Any:
    """The throw as the network reads it: lengths in thousands of units, the geometry as one-hot."""
    kind = jax.nn.one_hot(ep.kind, len(GEOMETRIES))
    cover = ep.kind != grenadeenv.OPEN
    return jnp.concatenate(
        [
            jnp.stack(
                [
                    ep.distance / 1000.0,
                    ep.rise / 200.0,
                    jnp.where(cover, ep.wall_along / jnp.maximum(ep.distance, 1.0), 0.0),
                    ep.wall_height / 200.0,
                    ep.wall_half / 150.0,
                    jnp.where(ep.kind == grenadeenv.AROUND, ep.side / 400.0, 0.0),
                ],
                axis=-1,
            ),
            kind,
        ],
        axis=-1,
    ).astype(jnp.float32)


def to_action(raw: Any) -> Action:
    """The throw of a network output (a leading batch axis)."""
    return Action(
        yaw=raw[:, 0] * YAW_SCALE,
        pitch=jnp.clip(raw[:, 1] * PITCH_SCALE + PITCH_OFFSET, -1.2, 1.45),
        underhand=raw[:, 3] > 0.5,
        cook=jnp.clip(raw[:, 2] * COOK_SCALE + COOK_OFFSET, 0.0, grenadeenv.MAX_COOK),
    )


def from_action(action: Action) -> Any:
    """The network output that gives `action` (the target of behaviour cloning)."""
    return jnp.stack(
        [
            action.yaw / YAW_SCALE,
            (action.pitch - PITCH_OFFSET) / PITCH_SCALE,
            (action.cook - COOK_OFFSET) / COOK_SCALE,
            action.underhand.astype(jnp.float32),
        ],
        axis=-1,
    )


class ThrowNet(linen.Module):
    """The thrower: features in, the mean of each action output and its log-std out."""

    hidden: int

    @linen.compact
    def __call__(self, x: Any) -> tuple[Any, Any]:
        h = linen.tanh(linen.Dense(self.hidden)(x))
        h = linen.tanh(linen.Dense(self.hidden)(h))
        mean = linen.Dense(ACTIONS)(h)
        log_std = self.param("log_std", linen.initializers.constant(LOG_STD), (ACTIONS,))
        return mean, log_std


class GrenadeEnvironment:
    """A `StageEnvironment` for the grenade sub-stage."""

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "config.yaml").write_text(config.model_dump_json(), encoding="utf-8")
            self.trainer = Trainer(Path(folder))
        self.train_config: Level0Config = replace(self.trainer.env, batch=config.rollout_episodes, holdout=False)
        self.net = ThrowNet(config.hidden)
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm), optax.adam(config.ppo_learning_rate)
        )
        self.base = jax.random.key(config.seed + 2)
        self.warm_start_key = jax.random.key(config.seed + 3)
        self._update = jax.jit(self._gradient_step)
        self._clone = jax.jit(self._clone_step)
        self._greedy = jax.jit(lambda params, ep: to_action(self._apply(params, ep)[0]))

    def _apply(self, params: Any, ep: Episode) -> tuple[Any, Any]:
        mean, log_std = self.net.apply({"params": params}, features(ep))
        return mean, log_std

    def _episodes(self, key: jax.Array, config: Level0Config) -> Episode:
        kinds = jnp.arange(config.batch) % len(GEOMETRIES)
        return grenadeenv.reset(key, config, kinds)

    def _clone_step(self, params: Any, opt_state: Any, ep: Episode) -> tuple[Any, Any]:
        target = from_action(scripted_policy(ep, jax.random.key(0)))

        def loss(p: Any) -> Any:
            mean, _ = self._apply(p, ep)
            return jnp.mean((mean - target) ** 2)

        grads = jax.grad(loss)(params)
        updates, opt_state = self.optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state

    def _gradient_step(self, params: Any, opt_state: Any, ep: Episode, key: jax.Array) -> tuple[Any, Any]:
        mean, log_std = self._apply(params, ep)
        raw = jax.lax.stop_gradient(mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape))
        reward = grenadeenv.throw(ep, to_action(raw)).reward
        advantage = (reward - reward.mean()) / (reward.std() + 1e-6)

        def loss(p: Any) -> Any:
            m, s = self._apply(p, ep)
            logp = -0.5 * (((raw - m) / jnp.exp(s)) ** 2 + 2 * s)
            return -jnp.mean(jnp.sum(logp, axis=-1) * advantage)

        grads = jax.grad(loss)(params)
        updates, opt_state = self.optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state

    def start(self, checkpoint: bytes | None) -> _State:
        key = jax.random.key(self.config.seed)
        params = self.net.init(key, jnp.zeros((1, len(GEOMETRIES) + 6)))["params"]
        if checkpoint is not None:
            params = serialization.from_bytes({"params": params}, checkpoint)["params"]
            return _State(params, self.optimizer.init(params), 0)
        opt_state = self.optimizer.init(params)
        for index in range(self.config.bc_steps):
            ep = self._episodes(jax.random.fold_in(self.warm_start_key, index), self.train_config)
            params, opt_state = self._clone(params, opt_state, ep)
        return _State(params, self.optimizer.init(params), 0)

    def step(self, state: _State, step: int) -> _State:
        k_reset, k_play = jax.random.split(jax.random.fold_in(self.base, step))
        ep = self._episodes(k_reset, self.train_config)
        params, opt_state = self._update(state.params, state.opt_state, ep, k_play)
        return _State(params, opt_state, state.step + 1)

    def save(self, state: _State) -> bytes:
        return bytes(serialization.to_bytes({"params": state.params}))

    def _scores(self, policy: grenadeenv.Policy, holdout: bool, seed: int) -> dict[str, float]:
        config = replace(self.train_config, batch=self.config.exam_episodes, holdout=holdout)
        result: dict[str, float] = {}
        returns = []
        for geometry in GEOMETRIES:
            scores = grenadeexam.geometry_scores(policy, config, seed, geometry)
            for name in ("success", "error", "dwell"):
                result[f"{name}_{geometry}"] = round(scores[name], 4)
            returns.append(scores["return"])
        result["return"] = round(float(np.mean(returns)), 4)
        return result

    def exam(self, state: _State) -> dict[str, Any]:
        def policy(ep: Episode, _key: Any) -> Action:
            action: Action = self._greedy(state.params, ep)
            return action

        seed = self.config.exam_seed
        out: dict[str, Any] = {}
        for split in ("training", "holdout"):
            holdout = split == "holdout"
            first = self._scores(policy, holdout, seed)
            second = self._scores(policy, holdout, seed + 1)
            out[split] = {
                "policy": first,
                "scripted": self._scores(scripted_policy, holdout, seed),
                "spread": {k: round(abs(first[k] - second[k]), 4) for k in first},
            }
        return out


__all__ = ["GrenadeEnvironment"]
