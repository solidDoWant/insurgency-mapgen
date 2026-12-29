"""The environment of the move-and-shoot sub-stage in the curriculum trainer (`mapgen.sim.curriculum_trainer`).

It trains the level-0 actor-critic of `mapgen.sim.trainer` with PPO on episodes where the bot follows its
route and fires at a walking target (`mapgen.sim.shootexam`). The reward counts what the exam judges:
the health removed, reaching the goal and the time to it. Nothing names a move. It starts from the checkpoint of the aim
sub-stage (the network weights);
with none it starts from a new network. A checkpoint holds the weights only: the optimiser starts again with
each stage.

Its exam plays the greedy policy and the scripted controller on the training and the hold-out maps, with the
knobs sampled over their whole range, and reports the path error, the hit rate and the return. `spread` is the
difference between two exams of the same policy with different seeds. Every result depends on its inputs and
the seeds only.
"""

from __future__ import annotations

import functools
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax

from mapgen.sim import episodetable, fingerprint, level0env, level0guns, level0reference, shootexam
from mapgen.sim.curriculum import LEVEL0_MOVE_AND_SHOOT
from mapgen.sim.examcache import ScriptedReference, stage_context
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Level0State, Observation, scripted_policy
from mapgen.sim.level0exam import exam_config
from mapgen.sim.rehearsal import Rehearsing, ppo_on_mix, warm_pending_critic
from mapgen.sim.settings import EXAM_LIGHT
from mapgen.sim.trainer import (
    TrainConfig,
    Trainer,
    _State,
    level0_checkpoint,
    stage_checkpoint,
    stage_reward_weights,
    stage_start,
)

# The share of the training episodes whose bot carries a second gun and is ordered to switch to it. The exams play none.
SWITCH_SHARE: Final = 0.25
# The share of episodes that start with a part clip, when the config sets none.
START_ROUNDS: Final = 0.5


def shooting_gun(config: TrainConfig) -> dict[str, Any]:
    """The settings the stage adds to a config: the full gun model, a share of episodes that start with a part
    clip, and an episode long enough to empty a magazine at the fire cycle and reload it."""
    gun = level0guns.learner_gun(level0guns.DEFAULT_WEAPON, None)
    return {
        "guns": "full",
        "start_rounds": config.start_rounds or START_ROUNDS,
        "episode_seconds": max(config.seconds, level0guns.run_dry_seconds(gun)),
    }


def switch_share(env: Level0Config) -> float:
    """`SWITCH_SHARE` for a stage that can order a switch: with orders, drawn guns and the full gun."""
    return SWITCH_SHARE if env.orders and env.weapon_draw and env.guns == "full" else 0.0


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
    shares: jax.Array | None = None,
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
        shares,
    )
    return level0env.without_tables(state), obs


class MoveAndShootEnvironment(Rehearsing):
    """A `StageEnvironment` for the move-and-shoot sub-stage."""

    def __init__(self, config: TrainConfig) -> None:
        self._scripted = ScriptedReference()
        self.config = config
        with tempfile.TemporaryDirectory() as folder:
            own = config.model_copy(update=shooting_gun(config))
            (Path(folder) / "config.yaml").write_text(own.model_dump_json(), encoding="utf-8")
            self.trainer = Trainer(
                Path(folder), lr_decay=config.shoot_lr_decay_iterations, stage_name=LEVEL0_MOVE_AND_SHOOT.name
            )
        self.train_config = replace(
            self.trainer.env,
            stage=LEVEL0_MOVE_AND_SHOOT.stage,
            min_sight_share=level0env.MIN_SIGHT_SHARE,
            order_stage="move-and-shoot",
            reward_weights=stage_reward_weights(config, LEVEL0_MOVE_AND_SHOOT.name),
            switch_share=switch_share(self.trainer.env),
        )
        # One compiled reset per iteration: run eagerly, the setup's draws dispatch op by op on the host.
        self._reset = _BoundReset(_jit_draw, lambda: (_ConfigArg(self.train_config),))
        self.base = jax.random.key(config.seed + 2)

    def episode_config(self) -> Level0Config:
        return self.train_config

    def draw_episodes(self, key: jax.Array, config: Level0Config) -> tuple[Level0State, Observation]:
        # The maps' tables are an argument of the compiled reset, so it holds no copy of them.
        tables = level0env.map_tables(
            replace(
                self.train_config,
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
            shares=self.shares_argument(),
        )
        return level0env.with_tables(drawn[0], tables), drawn[1]

    def start(self, checkpoint: bytes | None) -> _State:
        state = stage_start(self.trainer, "shoot", checkpoint)
        self.carried = checkpoint is not None and state.step == 0
        return state

    def step(self, state: _State, step: int) -> _State:
        key = jax.random.fold_in(self.base, step)
        state = warm_pending_critic(self, state, key)
        params, opt_state, self.logged = ppo_on_mix(
            self, self.trainer, state.params, state.opt_state, key, iteration=state.step
        )
        self.episodes = self.train_config.batch
        self.samples = self.logged["samples"]  # this iteration only, still on the device
        return _State(params, opt_state, state.step + 1)

    def fingerprint(self, state: _State) -> dict[str, Any]:
        """What this stage's checkpoint was trained against, for the sidecar `CurriculumTrainer` writes."""
        return fingerprint.level0_fingerprint(self.config, state.params)

    def save(self, state: _State) -> bytes:
        return stage_checkpoint("shoot", state)

    def _policy(self, state: _State) -> Any:
        trainer = self.trainer

        def policy(obs: Observation, _key: Any) -> IntentArrays:
            return trainer._intent(state.params, obs)

        return policy

    def record(self, state: _State, step: int, run_dir: Path) -> None:
        """The replay and light records of the training-map exam: the greedy policy."""
        env = replace(
            self.train_config,
            batch=self.config.exam_episodes,
            holdout=False,
            low_light_strength=EXAM_LIGHT,
            switch_share=0.0,
        )
        seed, policy = self.config.exam_seed, self._policy(state)
        self.trainer.write_records(run_dir, step, lambda: level0env.rollout(jax.random.key(seed), env, policy))

    def _score(self, policy: Any, holdout: bool, seed: int) -> dict[str, Any]:
        c = self.config
        env = replace(
            self.train_config, batch=c.exam_episodes, holdout=holdout, low_light_strength=EXAM_LIGHT, switch_share=0.0
        )
        if holdout:
            env = exam_config(env, "mixed", c.exam_episodes)
        table: dict[str, Any] = {**shootexam.play_table(policy, env, seed), "episodes": float(env.batch)}
        if holdout and switch_share(env):
            switches = shootexam.switch_scores(policy, env, seed)
            table.update({k: round(v, 4) for k, v in switches.items()})
        return table

    def examine(self, checkpoint: bytes) -> dict[str, Any]:
        """This stage's exam of the network in any stage's checkpoint, without training it."""
        params = self.trainer.params_from_bytes(level0_checkpoint(checkpoint))
        return self.exam(_State(params, self.trainer.ppo_optimizer.init(params), 1))

    def exam(self, state: _State) -> dict[str, Any]:
        policy = self._policy(state)
        seed = self.config.exam_seed
        # With orders the reference reads only what the learner reads.
        reference = level0reference.walks_and_shoots if self.config.orders else scripted_policy
        out: dict[str, Any] = {}
        for split in ("training", "holdout"):
            holdout = split == "holdout"
            first = self._score(policy, holdout, seed)
            second = self._score(policy, holdout, seed + 1)
            bench = self._scripted.get(split, self._score, reference, holdout, seed, context=stage_context(self))
            out[split] = episodetable.split_entry(first, bench, second)
        return out


__all__ = ["MoveAndShootEnvironment"]
