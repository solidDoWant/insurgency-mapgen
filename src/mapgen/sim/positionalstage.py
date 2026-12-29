"""The environment of the positional sub-stage in the curriculum trainer (`mapgen.sim.curriculum_trainer`).

It trains the level-0 actor-critic of `mapgen.sim.trainer` on the peek and corner scenarios of
`mapgen.sim.positionalexam`, one kind in two episodes. It starts from the checkpoint of the move-and-shoot
sub-stage (the weights; with none, a new network) and trains with PPO on what came of the episode. The health the
bot's rounds take from the target pays. With orders, a peek or a pie corner that was carried out pays once, the first
round fired against an order not to fire costs once, and the target fires back (when `falling` gives the bot a health
to lose): the health its rounds take costs. The seconds in the target's sight are measured and cost nothing
themselves. A checkpoint holds the weights only.

Its exam plays the greedy policy and the scripted controller on the same episodes of the training and the hold-out
maps, with the knobs sampled over their whole range. With orders it gates, for each kind, the share of orders carried
out, the rounds fired against an order, the health removed and the health lost (`positionalexam.outcome_table`), with
the standard error of the paired difference (`se`). `spread` is the difference between two exams of the same policy
with different seeds.
Every result depends on its inputs and the seeds only.
"""

from __future__ import annotations

import functools
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import episodetable, fingerprint, level0env, level0reference, positionalexam, ranges
from mapgen.sim.curriculum import LEVEL0_POSITIONAL
from mapgen.sim.examcache import ScriptedReference, stage_context
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Level0State, Observation
from mapgen.sim.level0exam import exam_config
from mapgen.sim.positionalexam import scripted_positional
from mapgen.sim.rehearsal import Rehearsing, ppo_on_mix, warm_pending_critic
from mapgen.sim.settings import EXAM_LIGHT
from mapgen.sim.shootstage import shooting_gun, switch_share
from mapgen.sim.trainer import (
    TrainConfig,
    Trainer,
    _State,
    level0_checkpoint,
    stage_checkpoint,
    stage_reward_weights,
    stage_start,
)

# An episode with orders lasts long enough for the longest ordered hold (`level0orderinput.PRIMITIVE_HOLDS`), the way
# out and back at the slowest gait and a moment to see the target. In 5 s nobody could carry out a hold of 4 s.
ORDER_EPISODE_SECONDS: Final = 7.0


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
    config = replace(
        cfg.config,
        batch=count,
        min_route_points=points,
        min_areas=areas,
        min_degree=degree,
        min_hull_cells=cells,
        guns=guns,
    )
    state, obs = positionalexam.reset_kinds(
        key, config, jnp.arange(count) % len(positionalexam.kinds_for(cfg.config)), tables, shares
    )
    return level0env.without_tables(state), obs


class PositionalEnvironment(Rehearsing):
    """A `StageEnvironment` for the positional sub-stage."""

    def __init__(self, config: TrainConfig) -> None:
        self._scripted = ScriptedReference()
        self.config = config
        with tempfile.TemporaryDirectory() as folder:
            own = config.model_copy(update={"launcher_share": 0.0})
            if config.orders and config.episode_seconds is None:
                own = own.model_copy(update={"episode_seconds": ORDER_EPISODE_SECONDS})
            if config.orders and config.falling:
                # The target fires back, which needs the health of `falling` and a gun: the bot plays the full gun of
                # the stage before this one.
                own = own.model_copy(update={**shooting_gun(config), "target_fires": True})
            (Path(folder) / "config.yaml").write_text(own.model_dump_json(), encoding="utf-8")
            self.trainer = Trainer(
                Path(folder),
                lr_decay=config.positional_lr_decay_iterations,
                stage_name=LEVEL0_POSITIONAL.name,
            )
        self.train_config = positionalexam.positional_config(
            replace(
                self.trainer.env,
                stage=LEVEL0_POSITIONAL.stage,
                reward_weights=stage_reward_weights(own, LEVEL0_POSITIONAL.name),
                order_stage="positional",
                switch_share=switch_share(self.trainer.env),
            )
        )
        # One compiled reset per iteration: run eagerly, the setup's draws dispatch op by op on the host.
        self._reset = _BoundReset(_jit_draw, lambda: (_ConfigArg(self.train_config),))
        self.base = jax.random.key(config.seed + 1)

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

    def _kinds(self) -> jax.Array:
        return jnp.arange(self.train_config.batch) % len(positionalexam.kinds_for(self.train_config))

    def start(self, checkpoint: bytes | None) -> _State:
        state = stage_start(self.trainer, "positional", checkpoint)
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
        return stage_checkpoint("positional", state)

    def record(self, state: _State, step: int, run_dir: Path) -> None:
        """The replay and light records of the training-map exam: one episode kind in two, the greedy policy."""
        trainer = self.trainer

        def policy(obs: Observation, _key: Any) -> IntentArrays:
            return trainer._intent(state.params, obs)

        env = replace(
            self.train_config,
            batch=self.config.exam_episodes,
            holdout=False,
            low_light_strength=EXAM_LIGHT,
            switch_share=0.0,
        )
        kinds = jnp.arange(env.batch) % len(positionalexam.kinds_for(self.train_config))
        seed = self.config.exam_seed
        trainer.write_records(run_dir, step, lambda: positionalexam.rollout(jax.random.key(seed), env, policy, kinds))

    def _score(self, policy: Any, holdout: bool, seed: int) -> dict[str, Any]:
        c = self.config
        env = replace(
            self.train_config, batch=c.exam_episodes, holdout=holdout, low_light_strength=EXAM_LIGHT, switch_share=0.0
        )
        if holdout:
            env = positionalexam.positional_config(exam_config(env, "mixed", c.exam_episodes))
        result: dict[str, float] = {}
        returns = []
        fire_rates: list[float] = []
        pool: list[ranges.RangeEpisode] = []
        tables: dict[str, episodetable.Table] | None = {} if env.orders else None
        for kind in positionalexam.kinds_for(env):
            scores = positionalexam.kind_scores(policy, env, seed, kind, pool, tables)
            result[f"episodes_{kind}"] = float(env.batch)
            result[f"hit_rate_{kind}"] = round(scores["hit_rate"], 4)
            result[f"hit_rate_in_sight_{kind}"] = round(scores["hit_rate_in_sight"], 4)
            result[f"hits_per_visible_second_{kind}"] = round(scores["hits_per_visible_second"], 4)
            result[f"setups_rejected_{kind}"] = scores.get("setups_rejected", 0.0)
            result[f"exposed_seconds_{kind}"] = round(scores["exposed_seconds"], 4)
            fire_rates.append(scores["fire_rate"])
            returns.append(scores["return"])
        result["fire_rate"] = round(float(np.mean(fire_rates)), 4)
        result["return"] = round(float(np.mean(returns)), 4)
        measured = ranges.summarise(pool, env.steps * env.dt)
        result |= {k: v for k, v in measured.items() if v is not None}
        return result if tables is None else episodetable.with_table(result, episodetable.joined(tables))

    def examine(self, checkpoint: bytes) -> dict[str, Any]:
        """This stage's exam of the network in any stage's checkpoint, without training it."""
        params = self.trainer.params_from_bytes(level0_checkpoint(checkpoint))
        return self.exam(_State(params, self.trainer.ppo_optimizer.init(params), 1))

    def exam(self, state: _State) -> dict[str, Any]:
        trainer = self.trainer

        def policy(obs: Observation, _key: Any) -> IntentArrays:
            return trainer._intent(state.params, obs)

        seed = self.config.exam_seed
        # With orders the reference reads only what the learner reads.
        reference = level0reference.walks_and_shoots if self.config.orders else scripted_positional
        out: dict[str, Any] = {}
        for split in ("training", "holdout"):
            holdout = split == "holdout"
            first = self._score(policy, holdout, seed)
            second = self._score(policy, holdout, seed + 1)
            scripted = self._scripted.get(split, self._score, reference, holdout, seed, context=stage_context(self))
            if self.config.orders:
                out[split] = episodetable.split_entry(first, scripted, second)
            else:
                spread = {k: round(abs(first[k] - second[k]), 4) for k in first if k in second}
                out[split] = {"policy": first, "scripted": scripted, "spread": spread}
        return out


__all__ = ["PositionalEnvironment"]
