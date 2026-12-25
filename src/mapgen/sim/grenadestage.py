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

The reward counts outcomes only: the share of a frag's damage or a flash's blindness that reaches the target, and how
near a smoke or a fire goes off and a charge comes to lie. The seconds the grenade lies
on the ground cost nothing themselves. A target that has the time runs off, so the blast then reaches it less.
Training is a policy gradient with the mean reward of the batch as the baseline. Throws of every kind that a hand
throws (`grenadeenv.ENTITIES`), open and over cover, come in turn.

The exam throws the greedy policy (the mean action) and the scripted thrower on the same throws of the training and
hold-out maps. For each kind it gates the share of throws that reach the target and the mean distance of the
blast, with the standard error of the paired difference (`se`).
`spread` is the difference between two exams of the same policy with different seeds.
"""

from __future__ import annotations

import functools
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen, serialization

from mapgen.sim import episodetable, fingerprint, grenadeenv, grenadeexam, level0orderinput, rays
from mapgen.sim.curriculum import LEVEL0_GRENADES
from mapgen.sim.episodetable import Table
from mapgen.sim.examcache import ScriptedReference, stage_context
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.grenadeenv import GEOMETRIES, GRENADES, Action, Episode, scripted_policy
from mapgen.sim.level0env import Level0Config
from mapgen.sim.movement import RUN_SPEED, WALK_SPEED
from mapgen.sim.settings import EXAM_LIGHT
from mapgen.sim.trainer import (
    ORDER_FEATURES,
    TrainConfig,
    Trainer,
    _State,
    activation_function,
    feature_count,
    restore_checked,
)

ACTIONS = 4
# The kind of the order (`explosive_use.ALL_KINDS`) for each of `GRENADES`: the one with the same explosive.
ORDER_KINDS = tuple(ALL_KINDS.index("fire" if name == "molotov" else name) for name in GRENADES)
THROW_FEATURES = 3 + len(GRENADES) + len(GEOMETRIES)
YAW_SCALE, PITCH_SCALE, PITCH_OFFSET = 0.5, 0.5, 0.3
COOK_SCALE, COOK_OFFSET = 2.5, 2.5
LOG_STD = -1.5
FUSE_SCALE = 4.0
# How far from the hand a throw's order aims, when it aims (units).
AIM_NEAREST, AIM_SPAN = 200.0, 1300.0


def throw_orders(ep: Episode) -> Any:
    """The order of each throw of `ep` (a batch): standing at the hand, a throw of the episode's kind to an area, whose
    centre is the episode's target (`features` gives it, as the order holds only the area). Level 1 aims apart from its
    throw, so half of the throws have no aim point and half one somewhere else: a network that throws at the aim point
    misses. Half come with a walk and half with a run. All of it follows from the distance, so the same throw always
    has the same order."""
    kinds = np.asarray(ORDER_KINDS)[np.asarray(ep.grenade)]
    distance = np.asarray(ep.distance)
    runs, aims = np.floor(distance) % 2 == 1, np.floor(distance / 2.0) % 2 == 1
    away, around = AIM_NEAREST + distance * 7.3 % AIM_SPAN, distance * 2.4
    aside = np.stack([away * np.cos(around), away * np.sin(around), np.zeros_like(away)], axis=-1)
    orders = jax.vmap(level0orderinput.grenade_order)(
        jnp.asarray(kinds), jnp.asarray(ep.origin), jnp.asarray(ep.target), jnp.where(runs, RUN_SPEED, WALK_SPEED)
    )
    return orders._replace(
        throw_area=jnp.zeros(len(distance), jnp.int32),
        has_aim_point=jnp.asarray(aims),
        aim_point=jnp.asarray(np.where(aims[:, None], np.asarray(ep.origin) + aside, 0.0), jnp.float32),
    )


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
        origin, target = jnp.asarray(ep.origin), jnp.asarray(ep.target)
        parts.append(np.asarray(level0orderinput.order_features(throw_orders(ep), origin, target)))
    return np.concatenate(parts, axis=-1).astype(np.float32)


def to_action(raw: Any) -> Action:
    """The throw of a network output (a leading batch axis)."""
    return Action(
        yaw=raw[:, 0] * YAW_SCALE,
        pitch=jnp.clip(raw[:, 1] * PITCH_SCALE + PITCH_OFFSET, -1.2, 1.45),
        underhand=raw[:, 3] > 0.5,
        cook=jnp.clip(raw[:, 2] * COOK_SCALE + COOK_OFFSET, 0.0, grenadeenv.MAX_COOK),
    )


def reference_thrower(ep: Episode, seed: int) -> Action:
    """The scripted thrower of the exam. It takes every throw as one from a stand, as the network must: the inputs
    (`features`) do not say whether the thrower lies prone or moves, and the stage's throwers do neither."""
    return scripted_policy(ep._replace(prone=False, velocity=0.0), seed)


class ThrowHead(linen.Module):
    """The throw outputs: the trunk's hidden layer and the throw in, the mean of each output and its log-std out."""

    hidden: int

    @linen.compact
    def __call__(self, trunk: Any, x: Any) -> tuple[Any, Any]:
        h = linen.tanh(linen.Dense(self.hidden)(jnp.concatenate([trunk, x], axis=-1)))
        mean = linen.Dense(ACTIONS)(h)
        log_std = self.param("log_std", linen.initializers.constant(LOG_STD), (ACTIONS,))
        return mean, log_std


@dataclass(frozen=True)
class _GrenadeSpec:
    """Immutable static specification for the module-level grenade stage `jax.jit` functions."""

    width: int
    ray_width: int
    orders: bool
    depth: int
    hidden: int
    layer_norm: bool
    activation: str
    head: ThrowHead
    optimizer: optax.GradientTransformation


def _trunk_forward(spec: _GrenadeSpec, level0: Any, x: Any) -> Any:
    """The hidden layer of the level-0 actor for the throw `x` written into the start of its input."""
    padded = jnp.zeros((x.shape[0], spec.width + spec.ray_width), jnp.float32)
    padded = padded.at[:, :THROW_FEATURES].set(x[:, :THROW_FEATURES])
    if spec.orders:
        # The order is the last block of the level-0 input (`level0io.level0_features`), after the ray ring.
        padded = padded.at[:, padded.shape[1] - ORDER_FEATURES :].set(x[:, THROW_FEATURES:])
    layers = level0["params"]
    act = activation_function(spec.activation)
    h: Any = padded
    for i in range(spec.depth):
        h = linen.Dense(spec.hidden).apply({"params": layers[f"Dense_{i}"]}, h)
        if spec.layer_norm:
            h = linen.LayerNorm().apply({"params": layers[f"LayerNorm_{i}"]}, h)
        h = act(h)
    return h


def _apply_forward(spec: _GrenadeSpec, params: Any, x: Any) -> tuple[Any, Any]:
    trunk = jax.lax.stop_gradient(_trunk_forward(spec, params["level0"], x))
    mean, log_std = spec.head.apply({"params": params["throw"]}, trunk, x[:, :THROW_FEATURES])
    return mean, log_std


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_sampled(spec: _GrenadeSpec, params: Any, x: Any, key: jax.Array) -> Any:
    mean, log_std = _apply_forward(spec, params, x)
    return mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_gradient_step(  # noqa: PLR0917 - positional, so `jax.jit` can mark the spec static
    spec: _GrenadeSpec, params: Any, opt_state: Any, x: Any, raw: Any, reward: Any
) -> tuple[Any, Any]:
    advantage = (reward - reward.mean()) / (reward.std() + 1e-6)

    def loss(p: Any) -> Any:
        m, s = _apply_forward(spec, {"level0": params["level0"], "throw": p}, x)
        logp = -0.5 * (((raw - m) / jnp.exp(s)) ** 2 + 2 * s)
        return -jnp.mean(jnp.sum(logp, axis=-1) * advantage)

    grads = jax.grad(loss)(params["throw"])
    updates, opt_state = spec.optimizer.update(grads, opt_state, params["throw"])
    return {"level0": params["level0"], "throw": optax.apply_updates(params["throw"], updates)}, opt_state


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_greedy(spec: _GrenadeSpec, params: Any, x: Any) -> Action:
    return to_action(_apply_forward(spec, params, x)[0])


class _BoundJit:
    """Binds a static spec to a module-level `jax.jit` function while forwarding `lower` and `trace`."""

    __slots__ = ("_fn", "_prefix")

    def __init__(self, fn: Any, *prefix: Any) -> None:
        self._fn = fn
        self._prefix = prefix

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*self._prefix, *args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.lower(*self._prefix, *args, **kwargs)

    def trace(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.trace(*self._prefix, *args, **kwargs)


class GrenadeEnvironment:
    """A `StageEnvironment` for the grenade sub-stage."""

    # The throw environment and its features do not read urgency, so an exam at a fixed urgency repeats the same exam.
    judged_at_urgencies = False

    def __init__(self, config: TrainConfig) -> None:
        self._scripted = ScriptedReference()
        self.config = config
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "config.yaml").write_text(
                config.model_copy(update={"launcher_share": 0.0}).model_dump_json(), encoding="utf-8"
            )
            self.trainer = Trainer(
                Path(folder),
                lr_decay=config.grenade_lr_decay_iterations,
                stage_name=LEVEL0_GRENADES.name,
            )
        self.train_config: Level0Config = replace(self.trainer.env, batch=config.rollout_episodes, holdout=False)
        self.head = ThrowHead(config.hidden)
        self.update_optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(self.trainer.ppo_schedule),
        )
        self.base = config.seed + 2
        self._spec = _GrenadeSpec(
            width=feature_count(
                config.senses,
                config.weapon_lowering,
                config.episode_loadout,
                config.urgency,
                config.ladder_training,
                orders=config.orders,
                launcher=config.launcher is not None or bool(config.launcher_mix),
                health=config.falling,
                armour_seen=config.armour_seen,
                own_armour=config.own_armour,
                own_weight=config.own_weight,
            ),
            ray_width=rays.ray_features(config.rays),
            orders=config.orders,
            depth=config.depth,
            hidden=config.hidden,
            layer_norm=config.layer_norm,
            activation=config.activation,
            head=self.head,
            optimizer=self.update_optimizer,
        )
        self._sample = _BoundJit(_jit_sampled, self._spec)
        self._update = _BoundJit(_jit_gradient_step, self._spec)
        self._greedy = _BoundJit(_jit_greedy, self._spec)

    def _trunk(self, level0: Any, x: Any) -> Any:
        """The hidden layer of the level-0 actor for the throw `x` written into the start of its input."""
        return _trunk_forward(self._spec, level0, x)

    def _apply(self, params: Any, x: Any) -> tuple[Any, Any]:
        return _apply_forward(self._spec, params, x)

    def _episodes(self, seed: int, config: Level0Config) -> Episode:
        count = np.arange(config.batch)
        geometries = (count // len(GRENADES)) % len(GEOMETRIES)
        return grenadeenv.reset(seed, config, geometries.astype(np.int64), (count % len(GRENADES)).astype(np.int64))

    def _pooled(self, step: int) -> Episode:
        """The throws of training step `step`, picked at random from a pool of drawn batches. The pool holds
        `grenade_pool_batches` of them, and every `grenade_pool_steps` steps a new one takes the place of the oldest.
        Which batches those are, and the pick, follow from the seed and the step alone, so a resumed run trains on the
        same throws. Each place of a batch keeps its kind and geometry, so their shares are those of one draw."""
        first = step // self.config.grenade_pool_steps
        size = self.config.grenade_pool_batches
        batches = [self._episodes(self.base + first + i, self.train_config) for i in range(size)]
        kind = np.asarray(batches[0].grenade) * len(GEOMETRIES) + np.asarray(batches[0].geometry)
        rng = np.random.default_rng((self.base, step))
        batch, place = np.empty(len(kind), np.int64), np.empty(len(kind), np.int64)
        for one in np.unique(kind):
            places = np.flatnonzero(kind == one)
            picked = rng.choice(size * len(places), len(places), replace=False)
            batch[places], place[places] = picked // len(places), places[picked % len(places)]
        return Episode(*(np.stack(fields)[batch, place] for fields in zip(*batches, strict=True)))

    def _sampled(self, params: Any, x: Any, key: jax.Array) -> Any:
        return _jit_sampled(self._spec, params, x, key)

    def _gradient_step(self, params: Any, opt_state: Any, x: Any, raw: Any, reward: Any) -> tuple[Any, Any]:
        return _jit_gradient_step(self._spec, params, opt_state, x, raw, reward)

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
        return _State(params, self.update_optimizer.init(params["throw"]), 0)

    def step(self, state: _State, step: int) -> _State:
        ep = self._pooled(step)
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

    def _table(self, policy: grenadeenv.Policy, holdout: bool, seed: int) -> Table:
        config = replace(
            self.train_config, batch=self.config.exam_episodes, holdout=holdout, low_light_strength=EXAM_LIGHT
        )
        return grenadeexam.exam_table(policy, config, seed)

    def _reference(self, holdout: bool, seed: int) -> dict[str, Any]:
        numbers, groups = self._table(reference_thrower, holdout, seed)
        return {"numbers": numbers, "groups": groups}

    def exam(self, state: _State) -> dict[str, Any]:
        def policy(ep: Episode, _seed: int) -> Action:
            action = self._greedy(state.params, jnp.asarray(features(ep, self.config.orders)))
            return Action(*(np.asarray(a) for a in action))

        seed = self.config.exam_seed
        out: dict[str, Any] = {}
        for split in ("training", "holdout"):
            holdout = split == "holdout"
            # The learner and the reference throw the same throws, so the error of their difference is a paired one.
            learner = self._table(policy, holdout, seed)
            again = episodetable.scores(self._table(policy, holdout, seed + 1))
            kept = self._scripted.get(split, self._reference, holdout, seed, context=stage_context(self))
            out[split] = episodetable.entry(learner, (kept["numbers"], kept["groups"]), again)
        return out


__all__ = ["GrenadeEnvironment", "reference_thrower"]
