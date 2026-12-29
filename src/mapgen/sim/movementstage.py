"""The environment of the movement sub-stage for the curriculum trainer.

It implements `mapgen.sim.curriculum_trainer.StageEnvironment` on the level-0 trainer (`mapgen.sim.trainer`)
with `stage: movement`: the reward counts reaching the goal, time and falls (`curriculum.MOVEMENT_REWARD`),
the steps play regions of the stock maps when the
configuration has a corpus. Each exam gives the numbers of `mapgen.sim.movementexam` for the policy and the
scripted mover on the training and the hold-out maps. The hold-out part also has a `spread` for each metric: the
difference between two exams of the same policy with different seeds, which the plateau rule uses as the
exam's own run-to-run spread.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
from flax import serialization

from mapgen.sim import fingerprint, level0env, movementexam
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Level0State, Observation
from mapgen.sim.level0exam import exam_config
from mapgen.sim.rehearsal import Rehearsing, ppo_on_mix, warm_pending_critic
from mapgen.sim.trainer import TrainConfig, Trainer, _State, add_counts, level0_checkpoint, stage_start


class _ConfigArg:
    """Hashable static wrapper around a `Level0Config` for module-level `jax.jit` functions."""

    __slots__ = ("config", "key")

    def __init__(self, config: Level0Config) -> None:
        self.config = config
        self.key = level0env.draw_program_key(config)

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ConfigArg) and self.key == other.key


class _BoundReset:
    """Binds a static prefix (resolved on each call) to a module-level `jax.jit` reset while forwarding `lower` and
    `trace`."""

    __slots__ = ("_fn", "_prefix")

    def __init__(self, fn: Any, prefix: Callable[[], tuple[Any, ...]]) -> None:
        self._fn = fn
        self._prefix = prefix

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*self._prefix(), *args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.lower(*self._prefix(), *args, **kwargs)

    def trace(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.trace(*self._prefix(), *args, **kwargs)


@functools.partial(jax.jit, static_argnums=(0, 3, 4, 5, 6), static_argnames=("guns", "cells"))
def _jit_draw(  # noqa: PLR0917 - positional, so `jax.jit` can mark them static or traced
    cfg: _ConfigArg,
    key: jax.Array,
    tables: level0env.MapTables,
    count: int,
    points: int | None,
    areas: int | None,
    degree: int | None,
    *,
    guns: str,
    cells: tuple[int, int] | None,
) -> tuple[Level0State, Observation]:
    state, obs = level0env.reset(
        key,
        replace(
            cfg.config,
            batch=count,
            min_route_points=points,
            min_areas=areas,
            min_degree=degree,
            min_hull_cells=cells,
            guns=guns,
        ),
        tables,
    )
    return level0env.without_tables(state), obs


class MovementEnvironment(Rehearsing):
    """One movement stage of a curriculum run. A step is a PPO iteration."""

    name = LEVEL0_MOVEMENT.name
    # The state came from another stage's checkpoint, and its critic has not been warmed yet.
    carried = False

    def __init__(self, config: TrainConfig, run_dir: Path) -> None:
        self.trainer = Trainer(
            run_dir, config.model_copy(update={"stage": "movement", "launcher_share": 0.0, "critic_context": True})
        )
        self.base = jax.random.key(self.trainer.config.seed + 1)
        self._played: level0env.Rollout | None = None
        self._reset = _BoundReset(_jit_draw, lambda: (_ConfigArg(self.trainer.env),))

    @property
    def config(self) -> TrainConfig:
        """The level-0 configuration of the stage, which the checkpoint's fingerprint records."""
        return self.trainer.config

    def episode_config(self) -> Level0Config:
        """The configuration of the stage's PPO episodes, which a later stage rehearses."""
        return self.trainer.env

    def draw_episodes(self, key: jax.Array, config: Level0Config) -> tuple[Level0State, Observation]:
        # The maps' tables are an argument of the compiled reset, so it holds no copy of them.
        tables = level0env.map_tables(
            replace(
                self.trainer.env,
                batch=config.batch,
                min_route_points=config.min_route_points,
                min_areas=config.min_areas,
                min_degree=config.min_degree,
                min_hull_cells=config.min_hull_cells,
                guns=config.guns,
            )
        )
        drawn: tuple[Level0State, Observation] = self._reset(
            key,
            tables,
            config.batch,
            config.min_route_points,
            config.min_areas,
            config.min_degree,
            guns=config.guns,
            cells=config.min_hull_cells,
        )
        return level0env.with_tables(drawn[0], tables), drawn[1]

    def start(self, checkpoint: bytes | None) -> Any:
        if checkpoint is None:
            return self.trainer._initial()
        if "resume" not in serialization.msgpack_restore(checkpoint):  # this stage's own
            return self.trainer.state_from_bytes(checkpoint)
        self.carried = True
        return stage_start(self.trainer, "movement", checkpoint)

    def step(self, state: Any, step: int) -> Any:
        return self.steps(state, step, 1)

    def steps(self, state: Any, step: int, count: int) -> Any:
        """The state after `count` steps, in one device call per part (the same as `count` single steps). A step on a
        mix with the finished skills' episodes is a call of its own."""
        if self.rehearsed or self.carried:
            return self._mixed_steps(state, step, count)
        new, self.logged, self.episodes = self.trainer.train_steps(state, self.base, count)
        self.samples = self.trainer.samples_played
        return new

    def _mixed_steps(self, state: _State, step: int, count: int) -> _State:
        self.samples: Any = 0
        for i in range(count):
            key = jax.random.fold_in(self.base, step + i)
            state = warm_pending_critic(self, state, key)
            params, opt_state, self.logged = ppo_on_mix(
                self, self.trainer, state.params, state.opt_state, key, iteration=state.step
            )
            self.samples = add_counts(self.samples, self.logged["samples"])
            state = _State(params, opt_state, state.step + 1)
        self.episodes = count * self.trainer.env.batch
        return state

    def fingerprint(self, state: _State) -> dict[str, Any]:
        """What this stage's checkpoint was trained against, for the sidecar `CurriculumTrainer` writes."""
        return fingerprint.level0_fingerprint(self.config, state.params)

    def save(self, state: Any) -> bytes:
        return self.trainer.state_bytes(state)

    def record(self, state: Any, step: int, run_dir: Path) -> None:
        """The replay and light records of the training-map exam just run, named by the step of the run."""
        assert self._played is not None
        self.trainer.write_played(run_dir, step, self._played)

    def examine(self, checkpoint: bytes) -> dict[str, Any]:
        """This stage's exam of the network in any stage's checkpoint, without training it."""
        params = self.trainer.params_from_bytes(level0_checkpoint(checkpoint))
        return self.exam(_State(params, self.trainer.ppo_optimizer.init(params), 1))

    def exam(self, state: Any) -> dict[str, Any]:
        trainer = self.trainer
        entry, self._played = trainer._exam(state, [])

        def policy(obs: Observation, _key: Any) -> IntentArrays:
            return trainer._intent(state.params, obs)

        # The same policy on the same hold-out maps with another seed: how far an exam moves by chance.
        config = trainer.config
        env = replace(trainer._env(config.exam_episodes), holdout=True)
        other_seed = config.exam_seed + 1
        again = {
            **trainer._score(
                level0env.rollout(jax.random.key(other_seed), exam_config(env, "mixed", config.exam_episodes), policy)
            ),
            **movementexam.sit(policy, env, other_seed),
        }
        first = entry["holdout"]["policy"]
        spread = {k: round(abs(first[k] - again[k]), 4) for k in sorted(first) if k in again}
        entry["holdout"]["spread"] = spread
        return {split: entry[split] for split in ("training", "holdout")} | {"phase": entry["phase"]}
