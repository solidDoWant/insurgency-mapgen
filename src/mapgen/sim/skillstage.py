"""The environment of a level-0 skill stage for the curriculum trainer: one skill of `mapgen.sim.level0skills`.

It trains the level-0 actor-critic of `mapgen.sim.trainer` with PPO on the skill's own episodes, with the outcomes the
skill pays, and rehearses the finished stages the trainer gives it (`mapgen.sim.rehearsal`). A stage starts from the
checkpoint of the stage before it with a critic warmed on the new episodes. Its exam (`mapgen.sim.skillexam`) plays
the greedy policy and the skill's scripted reference on the same episodes of the training and the hold-out maps; an
exam has no easy episode.
"""

from __future__ import annotations

import functools
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax

from mapgen.sim import episodetable, fingerprint, level0env, skillexam
from mapgen.sim.examcache import ScriptedReference, stage_context
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Level0State, Observation
from mapgen.sim.level0skills import SKILLS
from mapgen.sim.rehearsal import Rehearsing, ppo_on_mix, warm_pending_critic
from mapgen.sim.skillsources import source_named
from mapgen.sim.trainer import TrainConfig, Trainer, _State, level0_checkpoint, stage_checkpoint, stage_start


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


@functools.partial(jax.jit, static_argnums=(0, 1, 4, 5, 6, 7), static_argnames=("guns", "cells"))
def _jit_draw(  # noqa: PLR0917 - positional, so `jax.jit` can mark them static or traced
    cfg: _ConfigArg,
    skill_name: str,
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
    skill = SKILLS[skill_name]
    config = replace(
        cfg.config,
        batch=count,
        min_route_points=points,
        min_areas=areas,
        min_degree=degree,
        min_hull_cells=cells,
        guns=guns,
    )
    state, obs, _ = level0env.reset_counted(key, config, skill.setup, skill.valid, tables, draw_shares=shares)
    return level0env.without_tables(state), obs


class SkillEnvironment(Rehearsing):
    """A `StageEnvironment` that trains and examines the skill `name`."""

    def __init__(self, config: TrainConfig, name: str) -> None:
        self.config = config
        self.skill = SKILLS[name]
        self._scripted = ScriptedReference()
        moves = source_named(name).group == "movement"
        own = config.model_copy(
            update={
                "stage": "movement" if moves else "aim",
                "critic_context": True,
                **({"launcher_share": 0.0} if moves else {}),
            }
        )
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "config.yaml").write_text(own.model_dump_json(), encoding="utf-8")
            self.trainer = Trainer(Path(folder), stage_name=source_named(name).stage)
        self.train_config = self.skill.stage_environment(self.trainer.env)
        # One compiled reset per batch shape: run eagerly, the setup's draws dispatch op by op on the host.
        self._reset = _BoundReset(_jit_draw, lambda: (_ConfigArg(self.train_config), self.skill.name))
        self.base = jax.random.key(config.seed + 1)

    def _drawn_config(self, config: Level0Config) -> Level0Config:
        """The stage's training configuration with the sizes and the gun mode the mix asks for."""
        names = ("batch", "min_route_points", "min_areas", "min_degree", "min_hull_cells", "guns")
        return replace(self.train_config, **{name: getattr(config, name) for name in names})

    def episode_config(self) -> Level0Config:
        return self.train_config

    def draw_episodes(self, key: jax.Array, config: Level0Config) -> tuple[Level0State, Observation]:
        # The maps' tables are an argument of the compiled reset, so it holds no copy of them.
        tables = level0env.map_tables(self._drawn_config(config))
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

    def _act(self, params: Any, obs: Observation) -> IntentArrays:
        """The greedy policy of `params`: one stable bound method, so every exam reuses its compiled rollout."""
        return self.trainer._intent(params, obs)

    def start(self, checkpoint: bytes | None) -> _State:
        state = stage_start(self.trainer, self.skill.name, checkpoint)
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
        return stage_checkpoint(self.skill.name, state)

    def _exam_config(self, holdout: bool) -> Level0Config:
        return self.skill.exam_environment(self.train_config, self.config.exam_episodes, holdout=holdout)

    def _reference(self, holdout: bool, seed: int) -> dict[str, Any]:
        """The reference's table of one exam, in the shape `ScriptedReference` keeps."""
        numbers, groups = skillexam.play(
            self.skill, self._exam_config(holdout), seed, skillexam.reference_act(self.skill.reference)
        )
        return {"numbers": numbers, "groups": groups}

    def exam(self, state: _State) -> dict[str, Any]:
        seed = self.config.exam_seed
        out: dict[str, Any] = {}
        for split in ("training", "holdout"):
            holdout = split == "holdout"
            env = self._exam_config(holdout)
            learner = skillexam.play(self.skill, env, seed, self._act, state.params)
            again = skillexam.play(self.skill, env, seed + 1, self._act, state.params)
            kept = self._scripted.get(split, self._reference, holdout, seed, context=stage_context(self))
            out[split] = episodetable.entry(learner, (kept["numbers"], kept["groups"]), episodetable.scores(again))
        return out

    def examine(self, checkpoint: bytes) -> dict[str, Any]:
        """This stage's exam of the network in any stage's checkpoint, without training it."""
        params = self.trainer.params_from_bytes(level0_checkpoint(checkpoint))
        return self.exam(_State(params, self.trainer.ppo_optimizer.init(params), 1))

    def record(self, state: _State, step: int, run_dir: Path) -> None:
        """The replay and light records of the training-map exam: the greedy policy."""
        config = self._exam_config(holdout=False)

        def play() -> level0env.Rollout:
            return skillexam.rollout(self.skill, config, self.config.exam_seed, self._act, state.params)

        self.trainer.write_records(run_dir, step, play)


__all__ = ["SkillEnvironment"]
