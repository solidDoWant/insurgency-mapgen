"""The environment of the aim sub-stage in the curriculum trainer (`mapgen.sim.curriculum_trainer`).

It trains the level-0 actor-critic of `mapgen.sim.trainer` with PPO on episodes of every target kind
(`mapgen.sim.aimexam`: static, moving, above, below), one kind in four episodes, and rewards hits only.
It starts from the checkpoint of the movement sub-stage (the network weights); with none it starts from a
new network. A checkpoint holds the weights (what a later stage starts from) and the stage's optimiser state and
iteration, so a resumed stage continues its learning-rate schedule and Adam moments exactly.

Its exam plays the greedy policy and the benchmark (the better hit rate in sight of the stop-and-aim policy
and the scripted walker) on the training and the hold-out maps, with
the knobs sampled over their whole range, and reports for each the hit rate of each kind, the return
and the lead on the moving target
(`lead`, in degrees; absent, with `lead_measured` 0, when no step qualifies).
`spread` is the difference between two exams of the same policy with different seeds, the exam's own
run-to-run noise. Every result depends on its inputs and the seeds only.
"""

from __future__ import annotations

import functools
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import aimexam, episodetable, fingerprint, level0env, level0reference, ranges
from mapgen.sim.curriculum import LEVEL0_AIM
from mapgen.sim.examcache import ScriptedReference, stage_context
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Level0State, Observation, scripted_policy
from mapgen.sim.level0exam import exam_config
from mapgen.sim.rehearsal import Rehearsing, ppo_on_mix, warm_pending_critic
from mapgen.sim.settings import EXAM_LIGHT
from mapgen.sim.shootstage import shooting_gun
from mapgen.sim.trainer import (
    TrainConfig,
    Trainer,
    _State,
    level0_checkpoint,
    stage_checkpoint,
    stage_start,
)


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
    state, obs = aimexam.reset_kinds(key, config, jnp.arange(count) % len(aimexam.KINDS), tables, shares)
    return level0env.without_tables(state), obs


class AimEnvironment(Rehearsing):
    """A `StageEnvironment` for the aim sub-stage."""

    def __init__(self, config: TrainConfig) -> None:
        self._scripted = ScriptedReference()
        self.config = config
        own = config.model_copy(
            update={
                # The full gun, but the configured episode length: a longer one would cost every aim rollout and
                # exam more steps, and a magazine still runs dry within it.
                **{k: v for k, v in shooting_gun(config).items() if k != "episode_seconds"},
            }
        )
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "config.yaml").write_text(own.model_dump_json(), encoding="utf-8")
            self.trainer = Trainer(Path(folder), lr_decay=config.aim_lr_decay_iterations, stage_name=LEVEL0_AIM.name)
        self.train_config = aimexam.aim_config(self.trainer.env)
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

    def _act(self, params: Any, obs: Observation, _key: Any) -> IntentArrays:
        """The greedy policy of `params`: one stable bound method, so the exam's compiled rollout is reused."""
        return self.trainer._intent(params, obs)

    def start(self, checkpoint: bytes | None) -> _State:
        state = stage_start(self.trainer, "aim", checkpoint)
        self.carried = checkpoint is not None and state.step == 0
        return state

    def step(self, state: _State, step: int) -> _State:
        key = jax.random.fold_in(self.base, step)
        state = warm_pending_critic(self, state, key)
        skill = jnp.float32(-1.0) if state.aim_skill is None else state.aim_skill
        params, opt_state, self.logged = ppo_on_mix(
            self, self.trainer, state.params, state.opt_state, key, iteration=state.step, skill=skill
        )
        self.episodes = self.train_config.batch
        self.samples = self.logged["samples"]  # this iteration only, still on the device
        return _State(params, opt_state, state.step + 1, self.logged["aim_skill"])

    def fingerprint(self, state: _State) -> dict[str, Any]:
        """What this stage's checkpoint was trained against, for the sidecar `CurriculumTrainer` writes."""
        return fingerprint.level0_fingerprint(self.config, state.params)

    def save(self, state: _State) -> bytes:
        return stage_checkpoint("aim", state)

    def record(self, state: _State, step: int, run_dir: Path) -> None:
        """The replay and light records of the training-map exam: one episode kind in four, the greedy policy."""
        trainer = self.trainer

        def policy(obs: Observation, _key: Any) -> IntentArrays:
            return trainer._intent(state.params, obs)

        env = replace(self.train_config, batch=self.config.exam_episodes, holdout=False, low_light_strength=EXAM_LIGHT)
        kinds = jnp.arange(env.batch) % len(aimexam.KINDS)
        seed = self.config.exam_seed
        trainer.write_records(run_dir, step, lambda: aimexam.rollout(jax.random.key(seed), env, policy, kinds))

    def _moving_scores(
        self,
        policy: Any,
        env: Any,
        seed: int,
        *,
        result: dict[str, float],
        pool: list[ranges.RangeEpisode],
        tables: dict[str, episodetable.Table],
    ) -> dict[str, float]:
        """The scores of the moving kind, and into `result` its lead (`aimexam.lead_angle`) and its share of
        shots on target (`aimexam.fire_on_target`) when a step qualifies.

        One rollout gives all of them, so they cost no extra episodes."""
        kinds = jnp.full(env.batch, aimexam.KINDS.index("moving"), jnp.int32)
        played, trace = aimexam.rollout_with_views(jax.random.key(seed), env, policy, kinds)
        setups = aimexam.reset_counted(jax.random.split(jax.random.key(seed))[0], env, kinds)[2]
        pool.extend(ranges.from_rollout(played, env.dt, setups.fell))
        tables["moving"] = aimexam.outcome_table(played, env.dt, "moving")
        lead = aimexam.lead_angle(trace)
        result["lead_measured"] = 0.0 if lead is None else 1.0
        if lead is not None:
            result["lead"] = round(lead, 4)
        on_target = aimexam.fire_on_target(trace)
        result["fire_measured"] = 0.0 if on_target is None else 1.0
        result["fire_attempts"] = float(aimexam.fire_attempts(trace))
        if on_target is not None:
            result["fire_on_target"] = round(on_target, 4)
        return {**aimexam.aim_scores(played, env), **level0env.setup_totals(setups)}

    def _score(self, policy: Any, holdout: bool, seed: int) -> dict[str, Any]:
        c = self.config
        env = replace(self.train_config, batch=c.exam_episodes, holdout=holdout, low_light_strength=EXAM_LIGHT)
        if holdout:
            env = aimexam.aim_config(exam_config(env, "mixed", c.exam_episodes))
        result: dict[str, float] = {}
        returns, path_errors = [], []
        fire_rates: list[float] = []
        ordered: dict[str, list[float]] = {name: [] for name in level0env.ORDER_FIRE_KEYS}
        pool: list[ranges.RangeEpisode] = []
        tables: dict[str, episodetable.Table] = {}
        for kind in aimexam.KINDS:
            if kind == "moving":
                scores = self._moving_scores(policy, env, seed, result=result, pool=pool, tables=tables)
            else:
                scores = aimexam.kind_scores(policy, env, seed, kind, pool, tables=tables)
            # An episode asked to be above or below on a map with no such floor is none of its kind.
            result[f"episodes_{kind}"] = scores.get("episodes", float(env.batch))
            result[f"hit_rate_{kind}"] = round(scores["hit_rate"], 4)
            result[f"hit_rate_in_sight_{kind}"] = round(scores["hit_rate_in_sight"], 4)
            result[f"hits_per_visible_second_{kind}"] = round(scores["hits_per_visible_second"], 4)
            result[f"setups_rejected_{kind}"] = scores.get("setups_rejected", 0.0)
            fire_rates.append(scores["fire_rate"])
            for name, values in ordered.items():
                if name in scores:
                    values.append(scores[name])
            returns.append(scores["return"])
            path_errors.append(scores["path_error"])
        result["fire_rate"] = round(float(np.mean(fire_rates)), 4)
        for name, values in ordered.items():
            if values:
                result[name] = round(float(np.mean(values)), 4)
        result["return"] = round(float(np.mean(returns)), 4)
        result["path_error"] = round(float(np.mean(path_errors)), 4)
        result.update(aimexam.range_setup_counts(seed, env))
        result.update(aimexam.map_fallback_counts(seed, env))
        measured = ranges.summarise(pool, env.steps * env.dt, reach=True)
        found = {**result, **{k: v for k, v in measured.items() if v is not None}}
        return episodetable.with_table(found, episodetable.joined(tables))

    def examine(self, checkpoint: bytes) -> dict[str, Any]:
        """This stage's exam of the network in any stage's checkpoint, without training it."""
        params = self.trainer.params_from_bytes(level0_checkpoint(checkpoint))
        return self.exam(_State(params, self.trainer.ppo_optimizer.init(params), 1))

    def _benchmark(self, holdout: bool, seed: int) -> dict[str, Any]:
        stops, walks = aimexam.stop_and_aim_policy, scripted_policy
        if self.config.orders:  # with orders the references read only what the learner reads
            stops, walks = level0reference.stops_and_shoots, level0reference.walks_and_shoots
        return aimexam.benchmark(self._score(stops, holdout, seed), self._score(walks, holdout, seed))

    def exam(self, state: _State) -> dict[str, Any]:
        policy = aimexam.BoundPolicy(self._act, state.params)
        seed = self.config.exam_seed
        out: dict[str, Any] = {}
        for split in ("training", "holdout"):
            holdout = split == "holdout"
            first = self._score(policy, holdout, seed)
            second = self._score(policy, holdout, seed + 1)
            bench = self._scripted.get(split, self._benchmark, holdout, seed, context=stage_context(self))
            out[split] = episodetable.split_entry(first, bench, second)
        return out


__all__ = ["AimEnvironment"]
