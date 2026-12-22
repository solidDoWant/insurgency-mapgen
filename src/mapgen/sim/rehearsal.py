"""Rehearsal: a later curriculum stage trains on a mix of its own episodes and episodes of the earlier stages.

Each rehearsed episode is drawn by the stage it comes from: that stage's scenarios, switches (`Features`) and
reward, which the episode carries in its state. So one rollout plays the whole mix and every episode is scored with
its own stage's reward. The number of episodes per earlier stage is fixed for a batch (`rehearsal_counts`), the
batch size does not change, and no second rollout pass is added.

Episodes of stages with different lengths stack because every part gets the longest part's route length, and the
rollout runs the longest part's steps (`mix_episodes` returns that count; `Trainer._ppo` counts only the first
steps of each episode). A part's length is that of its configuration as it is drawn, with the mixing stage's gun
mode (`drawn_configs`): a drawn weapon adds its rack time. When every part has the same length, the batch is the
same as an ordinary one.

With the trainer's `rehearsal_own_lengths` switch, each run of parts of one length is rolled out on its own, for
its own steps (`rollout_parts`), so a short stage's episodes do not play the long stage's extra steps. The update
still sees one batch of the longest part's steps, with the steps after each episode's end counting for nothing.

The stages need not play the same maps: the movement stage plays smaller regions than the later stages, and with
ladder training more of them. When the parts' map tables differ, the batch holds each distinct set of tables once,
one after the other along the map axis, and each episode's `map_id` is moved to its own maps there
(`_shared_maps`). Each part has drawn its maps from its own tables before the mix, and a rollout draws no new maps,
so an episode only ever reads its own stage's maps.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Protocol

import jax
import jax.core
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
    # The stage started from another stage's checkpoint and its critic has not warmed yet (`warm_pending_critic`).
    carried: bool = False
    # The explained variance of each source at each iteration of the last warm-up (`warm_critic_on_mix`).
    warm_history: Sequence[Sequence[float]] = ()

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


def drawn_configs(own: EpisodeSource, earlier: Sequence[EpisodeSource]) -> list[Level0Config]:
    """Each part's configuration as `mix_episodes` draws it: its stage's own, with the mixing stage's gun mode.
    The gun mode can change the episode's length (a drawn weapon adds its rack time), so a part's route points
    and steps are those of this configuration, not of its stage's own."""
    config = own.episode_config()
    return [config, *(replace(s.episode_config(), guns=config.guns) for s in earlier)]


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
    lengths = [c.steps for c in drawn_configs(own, earlier)]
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

    @property
    def _ppo_step(self) -> Callable[..., Any]: ...


def ppo_on_mix(
    stage: Any,
    trainer: _PPOTrainer,
    params: Any,
    opt_state: Any,
    key: jax.Array,
    *,
    iteration: int,
    skill: Any = None,
    critic_only: bool = False,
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
    counts = rehearsal_counts(stage.episode_config().batch, stage.rehearsal_share, len(stage.rehearsed))
    own = stage.episode_config().batch - sum(counts)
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
        sources=(own, *counts),
        critic_only=critic_only,  # always given: a call without it would compile a second program
        # Only the aim stage passes its estimate; the other stages call as before.
        **({} if skill is None else {"skill": skill}),
    )
    return result


def stopped_rising(history: Sequence[float], min_gain: float, patience: int) -> bool:
    """Whether the best of the last `patience` values is less than `min_gain` above the best one before them. Each
    iteration plays new episodes, so one value can dip while the critic still learns: a single dip is no stop."""
    if len(history) <= patience:
        return False
    return max(history[-patience:]) - max(history[:-patience]) < min_gain


def warm_critic_on_mix(stage: Any, trainer: Any, params: Any, key: jax.Array) -> tuple[Any, list[list[float]]]:
    """`params` with the critic trained alone on rollouts of the actor in `params`, on the batches `stage` draws
    (its own episodes and its rehearsal): the new parameters and, for each source of the mix, the explained variance
    at each iteration, on episodes the critic has not trained on yet (`unseen_explained_<i>`). The actor does not
    move. It stops when no source's explained variance rises any more (`stopped_rising`), or after
    `critic_warmup_iterations`. One number for the whole mix would hide a source that pays little behind one that
    pays much."""
    c = trainer.config
    opt_state = trainer.ppo_optimizer.init(params)
    count = 1 + len(stage.episode_counts(stage.episode_config().batch))
    history: list[list[float]] = [[] for _ in range(count)]
    for iteration in range(c.critic_warmup_iterations):
        params, opt_state, logged = ppo_on_mix(
            stage, trainer, params, opt_state, jax.random.fold_in(key, iteration), iteration=0, critic_only=True
        )
        for i, values in enumerate(history):
            values.append(float(logged[f"unseen_explained_{i}"]))
        if all(stopped_rising(values, c.critic_warmup_min_gain, c.critic_warmup_patience) for values in history):
            break
    return params, history


def warm_pending_critic(stage: Any, state: Any, key: jax.Array) -> Any:
    """`state` after the critic warm-up, when `stage` started from a carried checkpoint and has not warmed yet (the
    stage's `start` sets `carried`); the same state otherwise. The optimiser state is new."""
    if not getattr(stage, "carried", False) or state.step != 0:
        return state
    stage.carried = False
    params, stage.warm_history = warm_critic_on_mix(
        stage, stage.trainer, state.params, jax.random.fold_in(key, 1 << 20)
    )
    return replace(state, params=params, opt_state=stage.trainer.ppo_optimizer.init(params))


def _stack(parts: Sequence[Any]) -> Any:
    return jax.tree.map(lambda *leaves: jnp.concatenate(leaves), *parts)


def _layout(table: Any) -> tuple[Any, tuple[tuple[int, ...], ...]]:
    leaves, structure = jax.tree.flatten(table)
    return structure, tuple(tuple(jnp.shape(leaf)) for leaf in leaves)


# The last joined tables (`_shared_maps`): the inputs, kept so that their ids stay theirs, and the joined tables. A
# stage draws its mix from the same cached tables (`level0tables.map_tables`) every iteration, so they are joined
# once per stage, and only one joined copy is ever held.
_JOINED: list[tuple[tuple[Any, ...], dict[str, Any]]] = []


def _per_map(states: Sequence[Level0State], name: str) -> bool:
    """Whether the table `name` has one entry per map: the ladder ends are a one-value placeholder without ladder
    training, the same in every part. Without a door that a player opens there is no way through doors, and without a
    breakable nothing breaks."""
    if name in {"passage", "breaking"}:
        return any(getattr(s, name) is not None for s in states)
    return name != "ladder_ends" or any(jnp.ndim(s.ladder_ends) > 1 for s in states)


def _rows(table: Any) -> tuple[Any, ...]:
    """The structure of a map table and the shape of each of its arrays beyond the maps."""
    leaves, structure = jax.tree.flatten(table)
    return structure, *(tuple(jnp.shape(leaf))[1:] for leaf in leaves)


def _shared_maps(states: Sequence[Level0State]) -> tuple[dict[str, Any], list[int]]:
    """The map tables of the mixed batch and, for each part, where its maps start in them.

    Parts that hold the same tables (the same cached arrays) share them; distinct sets are joined along the map axis
    in the order they first appear. When every part holds the same tables, they are the batch's unchanged."""
    fields = [n for n in level0env.TABLE_FIELDS if _per_map(states, n)]
    sets: list[Level0State] = []
    offsets: list[int] = []
    for state in states:
        index = next(
            (i for i, kept in enumerate(sets) if all(getattr(state, n) is getattr(kept, n) for n in fields)), None
        )
        if index is None:
            index = len(sets)
            sets.append(state)
        offsets.append(sum(int(jnp.shape(s.centers)[0]) for s in sets[:index]))
    first = {n: getattr(states[0], n) for n in level0env.TABLE_FIELDS}
    if len(sets) == 1:
        return first, offsets
    for name in fields:
        if len({_rows(getattr(s, name)) for s in sets}) != 1:
            raise ValueError(f"the stages' map tables do not stack (the shapes of {name} differ beyond the maps)")
    inputs = tuple(getattr(s, n) for s in sets for n in fields)
    traced = any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(inputs))
    kept = _JOINED[0][0] if _JOINED else ()
    if not traced and len(kept) == len(inputs) and all(a is b for a, b in zip(kept, inputs, strict=True)):
        return _JOINED[0][1], offsets
    joined = {
        **first,
        **{n: jax.tree.map(lambda *t: jnp.concatenate(t), *(getattr(s, n) for s in sets)) for n in fields},
    }
    if not traced:
        _JOINED[:] = [(inputs, joined)]
    return joined, offsets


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
    # Every part is drawn with the mixing stage's gun mode, so the parts have the same gun fields and stack. The gun
    # mode changes the played time (the rack time), so the padding is measured on the configs as they are drawn.
    configs = drawn_configs(own, earlier)
    sizes = [config.batch - sum(counts), *counts]
    points = max(level0env.route_points(c) for c in configs)
    steps = max(c.steps for c in configs)
    tables = [level0tables.table_shape(c) for c in configs]
    areas, degree = max(a for a, _ in tables), max(d for _, d in tables)
    cells = [level0tables.hull_cells(c) for c in configs]
    cells_x, cells_y = max(x for x, _ in cells), max(y for _, y in cells)
    keys = jax.random.split(key, len(sources))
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
            ),
        )
        for source, c, n, k in zip(sources, configs, sizes, keys, strict=True)
    ]
    states = [p[0] for p in parts]
    armed = next((s for s in states if s.target_gun is not None), None)
    if armed is not None:  # only some stages' targets fire back
        states = [s if s.target_gun is not None else level0env.passive_target(s, armed) for s in states]
    if any(s.guns_ammo is not None for s in states):  # only some stages order switches between two guns
        states = [
            level0env.with_empty_second_place(s) if s.guns_ammo is None and s.gun is not None else s for s in states
        ]
    for name in level0env.SHARED_FIELDS:  # the tables that are not per map are the same for every stage
        if name in level0env.TABLE_FIELDS:
            continue
        # A table a setting leaves off is None in every stage that leaves it off.
        # A table can be a pytree (the gun tables), so compare its structure and the shape of every leaf.
        shapes = {_layout(getattr(s, name)) for s in states}
        if len(shapes) != 1:
            raise ValueError(f"the stages do not share their tables (the shapes of {name} differ)")
    for name in Level0State._fields:  # a per-episode field that is None in one stage and an array in another
        if name not in level0env.SHARED_FIELDS and len({_layout(getattr(s, name))[0] for s in states}) != 1:
            raise ValueError(f"the stages do not draw the same fields (the structure of {name} differs)")
    maps, offsets = _shared_maps(states)
    states = [s._replace(map_id=s.map_id + offset) if offset else s for s, offset in zip(states, offsets, strict=True)]
    state = level0env.episode_leaves(lambda *leaves: jnp.concatenate(leaves), *states)._replace(**maps)
    obs = _stack([p[1] for p in parts])
    return state, obs, None if all(c.steps == steps for c in configs) else steps
