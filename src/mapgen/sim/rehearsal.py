"""Rehearsal: a later curriculum stage trains on a mix of its own episodes and episodes of the earlier stages.

Each rehearsed episode is drawn by the stage it comes from: that stage's scenarios, switches (`Features`) and
reward, which the episode carries in its state. So one rollout plays the whole mix and every episode is scored with
its own stage's reward. The number of episodes per earlier stage is fixed for a batch (`rehearsal_counts`), the
batch size does not change, and no second rollout pass is added.

Episodes of stages with different lengths stack because every part gets the longest part's route length, and the
rollout runs the longest part's steps (`mix_episodes` returns that count; `Trainer._ppo` counts only the first
steps of each episode). When every part has the same length, the batch is the same as an ordinary one.

With the trainer's `rehearsal_own_lengths` switch, each run of parts of one length is rolled out on its own, for
its own steps (`rollout_parts`), so a short stage's episodes do not play the long stage's extra steps. The update
still sees one batch of the longest part's steps, with the steps after each episode's end counting for nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Protocol

import jax
import jax.numpy as jnp

from mapgen.sim import level0env, level0tables
from mapgen.sim.level0env import Level0Config, Level0State, Observation


class EpisodeSource(Protocol):
    """A stage environment that can draw episodes of its own training scenarios."""

    def episode_config(self) -> Level0Config:
        """The configuration of this stage's training episodes (its `batch` is the stage's batch)."""

    def draw_episodes(self, key: jax.Array, config: Level0Config) -> tuple[Level0State, Observation]:
        """`config.batch` new episodes of this stage, drawn from `key` with `config` (this stage's own
        configuration, with another batch size and route length)."""


class Rehearsing:
    """What a stage environment keeps to train on a mix: the share and the earlier stages' environments."""

    rehearsal_share: float = 0.0
    rehearsed: tuple[EpisodeSource, ...] = ()
    # The weapon draw's group shares (`level0draw.GROUPS` order) of this stage's training episodes, which the
    # curriculum trainer moves after each per-class exam (`level0draw.adapted_shares`). None: the pool's own shares.
    # The exams never read them.
    draw_shares: tuple[float, ...] | None = None

    def shares_argument(self) -> jax.Array | None:
        """`draw_shares` as the traced argument of the stage's compiled reset."""
        return None if self.draw_shares is None else jnp.asarray(self.draw_shares, jnp.float32)

    def rehearse_with(self, share: float, earlier: Sequence[EpisodeSource]) -> None:
        """Train on `share` of the batch from `earlier` stages, split evenly (none: no rehearsal)."""
        self.rehearsal_share, self.rehearsed = share, tuple(earlier)

    def episode_counts(self, batch: int) -> list[int]:
        """The episodes of each rehearsed stage in a batch of `batch`."""
        return rehearsal_counts(batch, self.rehearsal_share, len(self.rehearsed))


def rehearsal_counts(batch: int, share: float, stages: int) -> list[int]:
    """The episodes of each earlier stage in a batch of `batch`: `share` of the batch in total, split evenly
    (a fixed count per stage, rounded down), at most all but one episode of the batch."""
    if stages == 0 or share <= 0.0:
        return []
    each = min(int(share * batch / stages), (batch - 1) // stages)
    return [each] * stages if each > 0 else []


def rollout_parts(
    own: EpisodeSource, earlier: Sequence[EpisodeSource], share: float
) -> tuple[tuple[int, int], ...] | None:
    """The runs of `mix_episodes`'s batch that have one length: (episodes, steps) for each, in the batch's order,
    with neighbouring parts of the same length joined. None when every episode has the same length."""
    config = own.episode_config()
    counts = rehearsal_counts(config.batch, share, len(earlier))
    if not counts:
        return None
    sizes = [config.batch - sum(counts), *counts]
    lengths = [config.steps, *(s.episode_config().steps for s in earlier)]
    if len(set(lengths)) == 1:
        return None
    runs: list[tuple[int, int]] = []
    for size, steps in zip(sizes, lengths, strict=True):
        if runs and runs[-1][1] == steps:
            runs[-1] = (runs[-1][0] + size, steps)
        else:
            runs.append((size, steps))
    return tuple(runs)


class _PPOTrainer(Protocol):
    config: Any

    def _ppo_step(self, *args: Any, **kwargs: Any) -> Any: ...


def ppo_on_mix(
    stage: Any, trainer: _PPOTrainer, params: Any, opt_state: Any, key: jax.Array, *, iteration: int, skill: Any = None
) -> tuple[Any, Any, Any]:
    """One PPO iteration of `trainer` on a batch that `mix_episodes` draws for `stage` (a `Rehearsing`
    `EpisodeSource`) with its rehearsal: the new parameters, optimiser state and logged values. `key` is the
    stage's key of this iteration, and `iteration` counts the stage's PPO iterations. `skill` is the aim stage's
    running estimate (`Trainer._ppo`); the logged values then carry the moved one."""
    k_reset, k_play = jax.random.split(key)
    env_state, obs, steps = mix_episodes(stage, stage.rehearsed, stage.rehearsal_share, k_reset)
    parts = None
    if steps is not None and trainer.config.rehearsal_own_lengths:
        parts = rollout_parts(stage, stage.rehearsed, stage.rehearsal_share)
    own = stage.episode_config().batch - sum(
        rehearsal_counts(stage.episode_config().batch, stage.rehearsal_share, len(stage.rehearsed))
    )
    result: tuple[Any, Any, Any] = trainer._ppo_step(
        params,
        opt_state,
        env_state,
        obs,
        k_play,
        iteration=iteration,
        steps=steps,
        parts=parts,
        own_episodes=own,
        # Only the aim stage passes its estimate; the other stages call as before.
        **({} if skill is None else {"skill": skill}),
    )
    return result


def _stack(parts: Sequence[Any]) -> Any:
    return jax.tree.map(lambda *leaves: jnp.concatenate(leaves), *parts)


def _layout(table: Any) -> tuple[Any, tuple[tuple[int, ...], ...]]:
    leaves, structure = jax.tree.flatten(table)
    return structure, tuple(tuple(jnp.shape(leaf)) for leaf in leaves)


def mix_episodes(
    own: EpisodeSource, earlier: Sequence[EpisodeSource], share: float, key: jax.Array
) -> tuple[Level0State, Observation, int | None]:
    """A batch of `own`'s batch size: `own`'s episodes and each earlier stage's `rehearsal_counts`.

    Returns the states, the observations and the steps the rollout must run (None: every episode has the
    batch's usual length, so the rollout runs as it always did)."""
    config = own.episode_config()
    counts = rehearsal_counts(config.batch, share, len(earlier))
    if not counts:
        state, obs = own.draw_episodes(key, config)
        return state, obs, None
    sources = [own, *earlier]
    configs = [config, *(s.episode_config() for s in earlier)]
    sizes = [config.batch - sum(counts), *counts]
    points = max(level0env.route_points(c) for c in configs)
    steps = max(c.steps for c in configs)
    tables = [level0tables.table_shape(c) for c in configs]
    areas, degree = max(a for a, _ in tables), max(d for _, d in tables)
    cells = [level0tables.hull_cells(c) for c in configs]
    cells_x, cells_y = max(x for x, _ in cells), max(y for _, y in cells)
    keys = jax.random.split(key, len(sources))
    # Every part is drawn with the mixing stage's gun mode, so the parts have the same gun fields and stack.
    parts = [
        source.draw_episodes(
            k,
            replace(
                c,
                batch=n,
                min_route_points=points,
                min_areas=areas,
                min_degree=degree,
                min_hull_cells=(cells_x, cells_y),
                guns=config.guns,
            ),
        )
        for source, c, n, k in zip(sources, configs, sizes, keys, strict=True)
    ]
    states = [p[0] for p in parts]
    for name in level0env.SHARED_FIELDS:  # the stages must play the same maps: their tables are shared
        # A table a setting leaves off is None in every stage that leaves it off.
        # A table can be a pytree (the gun tables), so compare its structure and the shape of every leaf.
        shapes = {_layout(getattr(s, name)) for s in states}
        if len(shapes) != 1:
            raise ValueError(f"the stages do not play the same maps (the shapes of {name} differ)")
    for name in Level0State._fields:  # a per-episode field that is None in one stage and an array in another
        if name not in level0env.SHARED_FIELDS and len({_layout(getattr(s, name))[0] for s in states}) != 1:
            raise ValueError(f"the stages do not draw the same fields (the structure of {name} differs)")
    state = level0env.episode_leaves(lambda *leaves: jnp.concatenate(leaves), *states)
    obs = _stack([p[1] for p in parts])
    return state, obs, None if all(c.steps == steps for c in configs) else steps
