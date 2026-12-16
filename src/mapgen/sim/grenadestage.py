"""The environment of the grenade sub-stage in the curriculum trainer (`mapgen.sim.curriculum_trainer`).

One throw is one decision, so the stage is a bandit: the policy reads the throw (`mapgen.sim.grenadeenv.Episode`:
the distance and rise to the target, the thrown kind and the geometry between the two areas) and gives the yaw, the
pitch, the throw mode and the cook time.

It is the level-0 network, with throw outputs added. The throw is written into the input of the level-0 trunk (the
first layers of its actor, the weights of the earlier sub-stages, frozen), and a throw head reads the trunk's
hidden layer and the throw: yaw, pitch, cook and underhand. A checkpoint of an earlier sub-stage (a plain level-0
network) loads for every weight it has and the head starts from the seed, so the stage continues a run that has
trained the earlier sub-stages; the checkpoint of this stage holds the trunk and the head. The weights of the earlier
sub-stages never change here.

The reward counts outcomes only (the blast's damage at the target, less the seconds the grenade lay on the ground).
A head that starts new is warmed up by behaviour cloning on the scripted throwers; training is then a policy
gradient with the mean reward of the batch as the baseline. Throws of the four kinds (frag and smoke, open and over
cover) come in turn.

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

from mapgen.sim import fingerprint, grenadeenv, grenadeexam, level0orderinput, rays
from mapgen.sim.curriculum import LEVEL0_GRENADES, THROW_KINDS
from mapgen.sim.examcache import ScriptedReference, stage_context
from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS
from mapgen.sim.grenadeenv import GEOMETRIES, GRENADES, Action, Episode, scripted_policy
from mapgen.sim.level0env import Level0Config
from mapgen.sim.trainer import (
    ORDER_FEATURES,
    STAGE_CLONING,
    TrainConfig,
    Trainer,
    _State,
    activation_function,
    feature_count,
    restore_checked,
)

ACTIONS = 4
THROW_FEATURES = 3 + len(GRENADES) + len(GEOMETRIES)
YAW_SCALE, PITCH_SCALE, PITCH_OFFSET = 0.5, 0.5, 0.3
COOK_SCALE, COOK_OFFSET = 2.5, 2.5
LOG_STD = -1.5
FUSE_SCALE = 4.0


def throw_orders(ep: Episode) -> Any:
    """The order of each throw of `ep` (a batch): standing at the hand, a throw of the episode's kind to its aim
    point."""
    kinds = np.asarray([EXPLOSIVE_KINDS.index(name) for name in GRENADES])[np.asarray(ep.grenade)]
    return jax.vmap(level0orderinput.grenade_order)(jnp.asarray(kinds), jnp.asarray(ep.origin), jnp.asarray(ep.target))


def features(ep: Episode, orders: bool = False) -> np.ndarray:
    """The throw as the network reads it: lengths in thousands of units, the kind and the geometry as one-hot. With
    `orders`, the throw's order (`level0orderinput.order_features`) follows, `ORDER_FEATURES` more numbers."""
    fuse = np.asarray(grenadeenv.FUSES)[ep.grenade] / FUSE_SCALE
    parts = [
        np.stack([ep.distance / 1000.0, ep.rise / 200.0, fuse], axis=-1),
        np.eye(len(GRENADES))[ep.grenade],
        np.eye(len(GEOMETRIES))[ep.geometry],
    ]
    if orders:
        parts.append(np.asarray(level0orderinput.order_features(throw_orders(ep), jnp.asarray(ep.origin))))
    return np.concatenate(parts, axis=-1).astype(np.float32)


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
            jnp.asarray(action.yaw) / YAW_SCALE,
            (jnp.asarray(action.pitch) - PITCH_OFFSET) / PITCH_SCALE,
            (jnp.asarray(action.cook) - COOK_OFFSET) / COOK_SCALE,
            jnp.asarray(action.underhand).astype(jnp.float32),
        ],
        axis=-1,
    )


class ThrowHead(linen.Module):
    """The throw outputs: the trunk's hidden layer and the throw in, the mean of each output and its log-std out."""

    hidden: int

    @linen.compact
    def __call__(self, trunk: Any, x: Any) -> tuple[Any, Any]:
        h = linen.tanh(linen.Dense(self.hidden)(jnp.concatenate([trunk, x], axis=-1)))
        mean = linen.Dense(ACTIONS)(h)
        log_std = self.param("log_std", linen.initializers.constant(LOG_STD), (ACTIONS,))
        return mean, log_std


class GrenadeEnvironment:
    """A `StageEnvironment` for the grenade sub-stage."""

    # The throw environment and its features do not read urgency, so an exam at a fixed urgency repeats the same exam.
    judged_at_urgencies = False

    def __init__(self, config: TrainConfig) -> None:
        self._scripted = ScriptedReference()
        self.config = config
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "config.yaml").write_text(config.model_dump_json(), encoding="utf-8")
            self.trainer = Trainer(
                Path(folder),
                lr_decay=config.grenade_lr_decay_iterations,
                stage_name=LEVEL0_GRENADES.name,
                cloning=STAGE_CLONING,
            )
        self.train_config: Level0Config = replace(self.trainer.env, batch=config.rollout_episodes, holdout=False)
        self.head = ThrowHead(config.hidden)
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm), optax.adam(config.ppo_learning_rate)
        )
        # Cloning keeps the constant rate; the policy updates follow the stage's decay from their first iteration.
        self.update_optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(self.trainer.ppo_schedule),
        )
        self.base = config.seed + 2
        self.warm_start_seed = config.seed + 3
        self._sample = jax.jit(self._sampled)
        self._update = jax.jit(self._gradient_step)
        self._clone = jax.jit(self._clone_step)
        self._greedy = jax.jit(lambda params, x: to_action(self._apply(params, x)[0]))

    def _trunk(self, level0: Any, x: Any) -> Any:
        """The hidden layer of the level-0 actor for the throw `x` written into the start of its input."""
        width = feature_count(
            self.config.senses,
            self.config.weapon_lowering,
            self.config.episode_loadout,
            self.config.urgency,
            self.config.ladder_training,
            orders=self.config.orders,
            health=self.config.falling,
        )
        padded = jnp.zeros((x.shape[0], width + rays.ray_features(self.config.rays)), jnp.float32)
        padded = padded.at[:, :THROW_FEATURES].set(x[:, :THROW_FEATURES])
        if self.config.orders:
            # The order is the last block of the level-0 input (`level0io.level0_features`), after the ray ring.
            padded = padded.at[:, padded.shape[1] - ORDER_FEATURES :].set(x[:, THROW_FEATURES:])
        layers = level0["params"]
        act = activation_function(self.config.activation)
        h: Any = padded
        for i in range(self.config.depth):
            h = linen.Dense(self.config.hidden).apply({"params": layers[f"Dense_{i}"]}, h)
            if self.config.layer_norm:
                h = linen.LayerNorm().apply({"params": layers[f"LayerNorm_{i}"]}, h)
            h = act(h)
        return h

    def _apply(self, params: Any, x: Any) -> tuple[Any, Any]:
        trunk = jax.lax.stop_gradient(self._trunk(params["level0"], x))
        mean, log_std = self.head.apply({"params": params["throw"]}, trunk, x[:, :THROW_FEATURES])
        return mean, log_std

    def _episodes(self, seed: int, config: Level0Config) -> Episode:
        count = np.arange(config.batch)
        geometries = (count // len(GRENADES)) % len(GEOMETRIES)
        return grenadeenv.reset(seed, config, geometries.astype(np.int64), (count % len(GRENADES)).astype(np.int64))

    def _clone_step(self, params: Any, opt_state: Any, x: Any, target: Any) -> tuple[Any, Any]:
        def loss(p: Any) -> Any:
            mean, _ = self._apply({"level0": params["level0"], "throw": p}, x)
            return jnp.mean((mean - target) ** 2)

        grads = jax.grad(loss)(params["throw"])
        updates, opt_state = self.optimizer.update(grads, opt_state, params["throw"])
        return {"level0": params["level0"], "throw": optax.apply_updates(params["throw"], updates)}, opt_state

    def _sampled(self, params: Any, x: Any, key: jax.Array) -> Any:
        mean, log_std = self._apply(params, x)
        return mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)

    def _gradient_step(self, params: Any, opt_state: Any, x: Any, raw: Any, reward: Any) -> tuple[Any, Any]:
        advantage = (reward - reward.mean()) / (reward.std() + 1e-6)

        def loss(p: Any) -> Any:
            m, s = self._apply({"level0": params["level0"], "throw": p}, x)
            logp = -0.5 * (((raw - m) / jnp.exp(s)) ** 2 + 2 * s)
            return -jnp.mean(jnp.sum(logp, axis=-1) * advantage)

        grads = jax.grad(loss)(params["throw"])
        updates, opt_state = self.update_optimizer.update(grads, opt_state, params["throw"])
        return {"level0": params["level0"], "throw": optax.apply_updates(params["throw"], updates)}, opt_state

    def _fresh_head(self) -> Any:
        key = jax.random.key(self.config.seed)
        trunk = jnp.zeros((1, self.config.hidden))
        return self.head.init(key, trunk, jnp.zeros((1, THROW_FEATURES)))["params"]

    def _resume(self, level0: Any, checkpoint: bytes) -> _State:
        """The state this stage saved: weights, optimiser state and iteration, so the learning-rate schedule and
        Adam's moments continue where the run stopped."""
        head = self._fresh_head()
        fresh = self.update_optimizer.init(head)
        target = {
            "params": {"level0": level0, "throw": head},
            "resume": {"stage": "grenade", "opt_state": fresh, "iteration": 0},
        }
        loaded = restore_checked(target, checkpoint)
        return _State(loaded["params"], loaded["resume"]["opt_state"], int(loaded["resume"]["iteration"]))

    def start(self, checkpoint: bytes | None) -> _State:
        level0 = self.trainer._initial().params
        if checkpoint is not None:
            restored = serialization.msgpack_restore(checkpoint)
            stored = restored["params"]
            saved = restored.get("resume")
            if isinstance(saved, dict) and saved.get("stage") == "grenade" and "throw" in stored:
                return self._resume(level0, checkpoint)
            if "throw" in stored:
                params = restore_checked({"params": {"level0": level0, "throw": self._fresh_head()}}, checkpoint)
                params = params["params"]
                return _State(params, self.update_optimizer.init(params["throw"]), 0)
            level0 = self.trainer.params_from_bytes(checkpoint)
        params = {"level0": level0, "throw": self._fresh_head()}
        opt_state = self.optimizer.init(params["throw"])
        for index in range(self.trainer.cloning.steps):
            ep = self._episodes(self.warm_start_seed + index, self.train_config)
            target = from_action(scripted_policy(ep, 0))
            params, opt_state = self._clone(params, opt_state, jnp.asarray(features(ep, self.config.orders)), target)
        return _State(params, self.update_optimizer.init(params["throw"]), 0)

    def step(self, state: _State, step: int) -> _State:
        ep = self._episodes(self.base + step, self.train_config)
        x = jnp.asarray(features(ep, self.config.orders))
        raw = self._sample(state.params, x, jax.random.fold_in(jax.random.key(self.base), step))
        action = to_action(raw)
        action = Action(*(np.asarray(a) for a in action))
        reward = grenadeenv.throw(ep, action, self.train_config).reward
        params, opt_state = self._update(state.params, state.opt_state, x, raw, jnp.asarray(reward, jnp.float32))
        self.episodes = self.train_config.batch
        self.samples = self.train_config.batch  # one throw per episode
        return _State(params, opt_state, state.step + 1)

    def fingerprint(self, state: _State) -> dict[str, Any]:
        """What this stage's checkpoint was trained against, for the sidecar `CurriculumTrainer` writes."""
        return fingerprint.level0_fingerprint(self.config, state.params, throw_head=True)

    def save(self, state: _State) -> bytes:
        resume = {"stage": "grenade", "opt_state": state.opt_state, "iteration": state.step}
        return bytes(serialization.to_bytes({"params": state.params, "resume": resume}))

    def _scores(self, policy: grenadeenv.Policy, holdout: bool, seed: int) -> dict[str, float]:
        config = replace(self.train_config, batch=self.config.exam_episodes, holdout=holdout)
        result: dict[str, float] = {}
        returns = []
        for kind in THROW_KINDS:
            scores = grenadeexam.kind_scores(policy, config, seed, kind)
            result[f"episodes_{kind}"] = float(config.batch)
            for name in ("success", "error", "dwell"):
                result[f"{name}_{kind}"] = round(scores[name], 4)
            returns.append(scores["return"])
        result["return"] = round(float(np.mean(returns)), 4)
        return result

    def exam(self, state: _State) -> dict[str, Any]:
        def policy(ep: Episode, _seed: int) -> Action:
            action = self._greedy(state.params, jnp.asarray(features(ep, self.config.orders)))
            return Action(*(np.asarray(a) for a in action))

        seed = self.config.exam_seed
        out: dict[str, Any] = {}
        for split in ("training", "holdout"):
            holdout = split == "holdout"
            first = self._scores(policy, holdout, seed)
            second = self._scores(policy, holdout, seed + 1)
            out[split] = {
                "policy": first,
                "scripted": self._scripted.get(
                    split, self._scores, scripted_policy, holdout, seed, context=stage_context(self)
                ),
                "spread": {k: round(abs(first[k] - second[k]), 4) for k in first},
            }
        return out


__all__ = ["GrenadeEnvironment"]
