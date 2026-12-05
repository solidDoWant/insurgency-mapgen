"""The trainer: a level-0 network warm-started by behaviour cloning, in a self-contained run folder.

The payload is deliberately small so that a run is real but fast. The micro-scenario is a point agent that
must reach a target in the plane. The scripted level-0 controller (`_scripted_jax`) steers it with a
speed-limited proportional rule. The network (Flax, a small MLP) is trained with Optax (Adam) to give the
same command from the target vector.

Libraries: Flax for the network because it is the maintained, plain-pytree JAX network library and its
`serialization` module writes the checkpoints; Optax for the optimiser, the standard JAX one. The device
is whatever `jax.default_backend()` picks.

The run folder holds everything needed to read the run, and the trainer writes nothing outside it:

    config.yaml            the run settings (the trainer never changes it)
    checkpoints/step-N.msgpack   parameters, optimiser state and step; resume starts from the last one
    metrics.jsonl          one line per logged step: its loss
    exams.json             the exam of each checkpoint, against the scripted controller and the start
    replays/step-N.json    trajectories of the exam targets at each checkpoint

Every draw is a function of the seed and the step, and a checkpoint is written every `checkpoint_every`
steps. A stopped run (SIGTERM, or `stop_after_steps`) saves a checkpoint first, and a resumed run gives the
same files as an uninterrupted one.
"""

from __future__ import annotations

import json
import signal
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen, serialization
from pydantic import BaseModel, ConfigDict, Field
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from mapgen.analyze.output import dumps

CHECKPOINT_DIR: Final = "checkpoints"
REPLAY_DIR: Final = "replays"
CONFIG_NAME: Final = "config.yaml"
METRICS_NAME: Final = "metrics.jsonl"
EXAMS_NAME: Final = "exams.json"
EXAMS_SCHEMA: Final = "trainer_exams"
EXAMS_VERSION: Final = 1
REPLAY_SCHEMA: Final = "trainer_replay"
REPLAY_VERSION: Final = 1

SPEED: Final = 2.0  # distance units per second at full command
SOFT_RADIUS: Final = 0.25  # the scripted controller slows down inside this distance
TIME_STEP: Final = 0.05
EPISODE_STEPS: Final = 40
REACH_RADIUS: Final = 0.1
MIN_TARGET: Final = 0.3
MAX_TARGET: Final = 1.0
EXAM_TARGETS: Final = 32


class TrainerError(Exception):
    """The run folder or its configuration is not usable."""


class TrainConfig(BaseModel):
    """`config.yaml`: every setting of a run. Unknown keys are an error."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 1
    steps: int = Field(default=300, ge=1)
    batch_size: int = Field(default=256, ge=1)
    learning_rate: float = Field(default=3e-3, gt=0)
    hidden: int = Field(default=32, ge=1)
    checkpoint_every: int = Field(default=50, ge=1)
    log_every: int = Field(default=10, ge=1)
    exam_seed: int = 7


def read_config(path: Path) -> TrainConfig:
    """Read and validate a config file (safe YAML)."""
    try:
        data = YAML(typ="safe", pure=True).load(path.read_text(encoding="utf-8"))
        return TrainConfig.model_validate(data if data is not None else {})
    except (OSError, YAMLError, ValueError) as error:
        raise TrainerError(f"{path}: {error}") from error


def _clip_command(command: Any) -> Any:
    norm = jnp.linalg.norm(command, axis=-1, keepdims=True)
    return command / jnp.maximum(norm, 1.0)


class Level0Net(linen.Module):
    """The level-0 network: target vector in, move command out."""

    hidden: int

    @linen.compact
    def __call__(self, x: Any) -> Any:
        x = linen.tanh(linen.Dense(self.hidden)(x))
        x = linen.tanh(linen.Dense(self.hidden)(x))
        return linen.Dense(2)(x)


def _targets(key: Any, count: int) -> Any:
    angle_key, radius_key = jax.random.split(key)
    angle = jax.random.uniform(angle_key, (count,), minval=0.0, maxval=2 * jnp.pi)
    radius = jax.random.uniform(radius_key, (count,), minval=MIN_TARGET, maxval=MAX_TARGET)
    return jnp.stack([radius * jnp.cos(angle), radius * jnp.sin(angle)], axis=-1)


def _scripted_jax(target: Any) -> Any:
    """The scripted level-0 controller: head for the target, slowing down within `SOFT_RADIUS`."""
    return target / jnp.maximum(jnp.linalg.norm(target, axis=-1, keepdims=True), SOFT_RADIUS)


@dataclass
class _State:
    params: Any
    opt_state: Any
    step: int


def _rollout(controller: Callable[[Any], Any], targets: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Positions of agents that follow `controller` to their targets: EPISODE_STEPS + 1 by N by 2."""
    position = jnp.zeros_like(jnp.asarray(targets))
    goal = jnp.asarray(targets)
    path = [position]
    for _ in range(EPISODE_STEPS):
        position = position + SPEED * TIME_STEP * _clip_command(controller(goal - position))
        path.append(position)
    return np.asarray(jnp.stack(path), dtype=np.float64)


def _score(path: np.ndarray[Any, Any], targets: np.ndarray[Any, Any]) -> dict[str, float]:
    distance = np.linalg.norm(path - targets[None], axis=-1)
    return {
        "final_distance": round(float(distance[-1].mean()), 4),
        "reach_rate": round(float((distance[-1] <= REACH_RADIUS).mean()), 4),
    }


def _exam_targets(config: TrainConfig) -> np.ndarray[Any, Any]:
    return np.asarray(_targets(jax.random.key(config.exam_seed), EXAM_TARGETS), dtype=np.float64)


class Trainer:
    """One run in one folder. `run` trains from the last checkpoint (or the start) up to `config.steps`."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.config = read_config(run_dir / CONFIG_NAME)
        self.net = Level0Net(hidden=self.config.hidden)
        self.optimizer = optax.adam(self.config.learning_rate)
        self.stop = threading.Event()
        self._train_step = jax.jit(self._step)

    def _step(self, params: Any, opt_state: Any, key: Any) -> tuple[Any, Any, Any]:
        target = _targets(key, self.config.batch_size)
        wanted = _scripted_jax(target)

        def loss_fn(p: Any) -> Any:
            return jnp.mean(jnp.sum((self.net.apply(p, target) - wanted) ** 2, axis=-1))

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = self.optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    def _initial(self) -> _State:
        params = self.net.init(jax.random.key(self.config.seed), jnp.zeros((1, 2)))
        return _State(params, self.optimizer.init(params), 0)

    def _checkpoint_path(self, step: int) -> Path:
        return self.run_dir / CHECKPOINT_DIR / f"step-{step:08d}.msgpack"

    def checkpoints(self) -> list[Path]:
        return sorted((self.run_dir / CHECKPOINT_DIR).glob("step-*.msgpack"))

    def _save(self, state: _State) -> None:
        path = self._checkpoint_path(state.step)
        path.parent.mkdir(exist_ok=True)
        data = serialization.to_bytes({"params": state.params, "opt_state": state.opt_state, "step": state.step})
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)

    def _load(self, path: Path) -> _State:
        template = self._initial()
        target = {"params": template.params, "opt_state": template.opt_state, "step": 0}
        try:
            loaded = serialization.from_bytes(target, path.read_bytes())
        except (OSError, ValueError, KeyError) as error:
            raise TrainerError(f"{path}: not a usable checkpoint: {error}") from error
        return _State(loaded["params"], loaded["opt_state"], int(loaded["step"]))

    def _trim(self, step: int) -> list[dict[str, Any]]:
        """Drop the metrics and exams after `step` (left by a stopped run); return the kept exams."""
        metrics = self.run_dir / METRICS_NAME
        if metrics.exists():
            kept = [
                line for line in metrics.read_text(encoding="utf-8").splitlines() if json.loads(line)["step"] <= step
            ]
            metrics.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
        exams = self.run_dir / EXAMS_NAME
        if not exams.exists():
            return []
        document = json.loads(exams.read_text(encoding="utf-8"))
        return [e for e in document["exams"] if e["step"] <= step]

    def _write_exams(self, exams: list[dict[str, Any]]) -> None:
        document = {"schema": EXAMS_SCHEMA, "version": EXAMS_VERSION, "exams": exams}
        (self.run_dir / EXAMS_NAME).write_bytes(dumps(document))

    def _exam(self, state: _State, first: dict[str, Any] | None) -> tuple[dict[str, Any], np.ndarray[Any, Any]]:
        targets = _exam_targets(self.config)
        path = _rollout(lambda d: self.net.apply(state.params, d), targets)
        scores = _score(path, targets)
        scripted = _score(_rollout(_scripted_jax, targets), targets)
        entry: dict[str, Any] = {"step": state.step, "network": scores, "scripted": scripted}
        start = scores if first is None else first["network"]
        entry["improved_over_start"] = scores["final_distance"] < start["final_distance"] or state.step == 0
        return entry, path

    def _write_replay(self, state: _State, path: np.ndarray[Any, Any]) -> None:
        folder = self.run_dir / REPLAY_DIR
        folder.mkdir(exist_ok=True)
        document = {
            "schema": REPLAY_SCHEMA,
            "version": REPLAY_VERSION,
            "step": state.step,
            "time_step": TIME_STEP,
            "targets": np.round(_exam_targets(self.config), 4).tolist(),
            "positions": np.round(path.transpose(1, 0, 2), 4).tolist(),
        }
        (folder / f"step-{state.step:08d}.json").write_bytes(dumps(document))

    def _checkpoint(self, state: _State, exams: list[dict[str, Any]]) -> None:
        self._save(state)
        entry, path = self._exam(state, exams[0] if exams else None)
        exams.append(entry)
        self._write_exams(exams)
        self._write_replay(state, path)

    def run(self, stop_after_steps: int | None = None) -> int:
        """Train to `config.steps`, or stop with a checkpoint after `stop_after_steps` steps. Return the step."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        existing = self.checkpoints()
        if existing:
            state = self._load(existing[-1])
            exams = self._trim(state.step)
        else:
            state = self._initial()
            (self.run_dir / METRICS_NAME).write_text("", encoding="utf-8")
            exams = []
            self._checkpoint(state, exams)
        base = jax.random.key(self.config.seed + 1)
        done = 0
        while state.step < self.config.steps:
            if self.stop.is_set() or (stop_after_steps is not None and done >= stop_after_steps):
                break
            params, opt_state, loss = self._train_step(
                state.params, state.opt_state, jax.random.fold_in(base, state.step)
            )
            state = _State(params, opt_state, state.step + 1)
            done += 1
            if state.step % self.config.log_every == 0 or state.step == self.config.steps:
                line = json.dumps({"step": state.step, "loss": round(float(loss), 6)}, sort_keys=True)
                with (self.run_dir / METRICS_NAME).open("a", encoding="utf-8") as metrics:
                    metrics.write(line + "\n")
            if state.step % self.config.checkpoint_every == 0 or state.step == self.config.steps:
                self._checkpoint(state, exams)
        stopped = self.stop.is_set() or (stop_after_steps is not None and done >= stop_after_steps)
        if stopped and not self._checkpoint_path(state.step).exists():
            self._save(state)  # no exam or replay off the schedule, so a resumed run writes the same files
        return state.step


def train(run_dir: Path, *, config: Path | None = None) -> int:
    """Train in `run_dir` (a given config file is copied there as `config.yaml`); SIGTERM stops with a checkpoint."""
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / CONFIG_NAME
    if config is not None and config.resolve() != target.resolve():
        text = config.read_text(encoding="utf-8")
        if target.exists() and target.read_text(encoding="utf-8") != text:
            raise TrainerError(f"{target} exists and differs from {config}; a run keeps its config")
        target.write_text(text, encoding="utf-8")
    trainer = Trainer(run_dir)
    previous = signal.signal(signal.SIGTERM, lambda *_: trainer.stop.set())
    try:
        return trainer.run()
    finally:
        signal.signal(signal.SIGTERM, previous)
