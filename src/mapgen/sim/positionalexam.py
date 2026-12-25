"""The positional sub-stage of level 0: peeking and corner slicing around the corners of a stock-map region.

A scenario puts the bot where a static target cannot see it. The target stands in an area `b`. No ray from its
eye reaches the bot's eye at the start. The bot's route ends at the opening: an area `n` whose centre the
target's eye sees, which the observation gives as the waypoint. The kinds differ in the start:

- `peek`: the bot stands `PEEK_OFFSET` units to the side of the opening, so a peek toward it puts the bot
  in the opening for `PEEK_HOLD` seconds and then back;
- `corner`: the bot stands `CORNER_RADIUS` units from the opening, a quarter turn from the target's line,
  so a pie corner around the opening sweeps its view from the cover to the target's direction.

The target fires back only with `Level0Config.target_fires`; then the bot's cost of being seen is the health the
target's rounds take, charged through `taken`. `exposed` is measured, never charged: the seconds the target's eye
sees the bot's eye. On a micro-map every area
sees every other, so the scenarios have no cover there; they are a warm-up. A region with no opening gives
the best pair it has.

The reward counts outcomes only: a hit pays, and the health lost to the target's rounds costs. It names no
primitive and no tactic: the policy may peek, slice, walk, or stand.

The exam plays both kinds at the four skill settings of `level0exam` on the hold-out maps against the
frozen scripted controller (`scripted_positional`) and the warm start, and reports the hit rate and the
exposed seconds. The stage passes when all of these hold:

- for every kind and setting, the hit rate is no more than `HIT_MARGIN` below the benchmark's;
- for every kind and setting, the exposed seconds are at most `EXPOSURE_MARGIN` above the benchmark's;
- for every kind, the mixed-setting hit rate beats the warm start's (not the curriculum's return rule);
- for every kind, the hit rate never falls from low to mid to high skill;
- for every gait and ordered hold, the seconds the target sees the bot after the hold ends are at most `sight_limit`
  (no comparison to a benchmark).
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax
import jax.core
import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import bullet_damage, hullfield, level0env, ranges
from mapgen.sim.curriculum import POSITIONAL_KINDS
from mapgen.sim.episodetable import Table
from mapgen.sim.jaxmotor import PEEK, PIE_CORNER, IntentArrays, idle_intents
from mapgen.sim.level0env import (
    TARGET,
    Level0Config,
    Level0State,
    Observation,
    Policy,
    Rollout,
    scripted_reload,
    seen_from,
    sight_scores,
    step,
    with_order,
)
from mapgen.sim.level0env import _observe as _observe_one
from mapgen.sim.level0exam import ORDERED_SETTINGS, SETTINGS, ExamError, exam_config
from mapgen.sim.level0orderinput import PRIMITIVE_HOLDS
from mapgen.sim.motorconstants import CORNER_RADIUS, PEEK_OFFSET
from mapgen.sim.movement import CROUCH_RUN_SPEED, CROUCH_WALK_SPEED, RUN_SPEED, WALK_SPEED

SCHEMA_NAME: Final = "positional_exam"
SCHEMA_VERSION: Final = 8
RESULTS_NAME: Final = "positional_exam.json"
KINDS: Final = POSITIONAL_KINDS
EXAM_SEED: Final = 20264
DEFAULT_BATCH: Final = 64
# The most the hit rate may fall below the benchmark's, and the most the exposed seconds may exceed it.
HIT_MARGIN: Final = 0.05
EXPOSURE_MARGIN: Final = 0.25
# The target stands at least this far from the opening.
MIN_RANGE: Final = 100.0
CANDIDATES: Final = 256  # (opening, target) pairs tried for each episode
_PEEK, _CORNER = range(2)
# With `Level0Config.urgency`, the setups also include two route scenarios: the bot runs to a goal across the map
# while the target cannot see any point of the route (`route_hidden`), or sees all of it (`route_seen`). Whether
# to run or to pie is then a choice that depends on the urgency, which the policy learns.
ROUTE_KINDS: Final = ("route_hidden", "route_seen")
_HIDDEN, _SEEN = len(KINDS), len(KINDS) + 1
# The route's length, start to goal, and the points along it the target's sight is judged at (shares of its length).
ROUTE_MIN: Final = 150.0
ROUTE_MAX: Final = 800.0
# The arc length given to every point of a route scenario's route, which is one point: the goal counts as walked
# to the moment the bot is near it.
ROUTE_ARC: Final = 1.0e6
ROUTE_SAMPLES: Final = tuple(k / 8.0 for k in range(9))


def kinds_for(config: Level0Config) -> tuple[str, ...]:
    """The scenario kinds of a configuration: the peek and the corner, and with the urgency switch the two routes."""
    return (*KINDS, *ROUTE_KINDS) if config.urgency else KINDS


def positional_config(training: Level0Config) -> Level0Config:
    """The training configuration with the reward of the positional stage (hits, the health the target's rounds took,
    the order carried out and a round fired against it, as the training weights give them; with `Level0Config.urgency`
    also their time weight, which orders refuse) and primitives allowed. The seconds in the target's sight are
    measured, never charged: they grade how the bot played, not what came of it."""
    given = training.reward_weights
    weights = {"path_error": 0.0, "hit": given["hit"]}
    # The target's rounds cost health when it fires back: an outcome of standing in its sight.
    weights |= {name: given[name] for name in ("taken", "against_order", "carried_out") if name in given}
    if training.urgency and "time" in given:
        # With urgency (never with orders, which refuse it) the stage also pays for time, weighted by each
        # episode's urgency.
        weights["time"] = given["time"]
    return replace(training, reward_weights=weights, primitives=True)


def peekable(state: Level0State) -> jax.Array:
    """Which episodes can show the target by peeking: the target's eye sees the opening (the route's first point,
    where the peek or the pie corner ends), from at least `MIN_RANGE` away, and the learner's start is ground
    the mover stands on. A setup with no such opening or start is drawn again."""
    opening = state.route[:, 0]
    target = state.motors.position[:, TARGET]
    axes = level0env.EPISODE_AXES
    areas = jax.vmap(level0env.area_of, in_axes=(axes, 0))(state, target)
    in_view = per_episode_group(seen_from, state, areas, opening)
    far: jax.Array = jnp.linalg.norm((opening - target)[:, :2], axis=-1) >= MIN_RANGE
    result: jax.Array = in_view & far & standing(state, state.motors.position[:, 0])
    return result


NAV_GROUP: Final = level0env.NAV_GROUP


def per_episode_group(fn: Callable[..., jax.Array], state: Level0State, *args: jax.Array) -> jax.Array:
    """`fn(episode, *rows)` for every episode, `NAV_GROUP` episodes at a time: the map tables an episode reads
    (its areas' centres, sight grids, links) are copied for every point it asks about, so all episodes at once
    that is batch x points x areas, far past the device."""

    def one(index: jax.Array) -> jax.Array:
        episode = level0env.episode_leaves(lambda a: a[index], state)
        return fn(episode, *(a[index] for a in args))

    result: jax.Array = jax.lax.map(one, jnp.arange(args[0].shape[0]), batch_size=NAV_GROUP)
    return result


def standing(state: Level0State, points: jax.Array) -> jax.Array:
    """Whether the mover, put at each of `points` (batch x ... x 3), stays there standing: its own ground rule
    (the hull against the mesh, or the nav ground) puts it within one step of the point's height. A point over a
    drop or inside a wall is not."""

    flat = points.reshape(points.shape[0], -1, 3)

    def on_mesh(episode: Level0State, point: jax.Array) -> jax.Array:
        grid = (episode.hull_heights, None, episode.hull_origin, episode.map_id)
        return hullfield.stands_at(grid, point, hullfield.STANCE_HEIGHTS[0])

    def on_nav(episode: Level0State, point: jax.Array) -> jax.Array:
        return jnp.abs(level0env.on_ground(episode, point)[2] - point[2]) <= level0env.STEP_HEIGHT

    def over(fn: Callable[[Level0State, jax.Array], jax.Array]) -> jax.Array:
        # Each point reads a column of its map's tables: a group of episodes at a time keeps that bounded.
        return per_episode_group(lambda ep, pts: jax.vmap(lambda p: fn(ep, p))(pts), state, flat)

    def with_nav() -> jax.Array:
        return jnp.where(state.has_hull[:, None], mesh, over(on_nav))

    mesh = over(on_mesh)

    # The nav ground reads every link of the map for each point; a batch of mesh maps throws it all away.
    ok: jax.Array = jax.lax.cond(jnp.all(state.has_hull), lambda: mesh, with_nav)
    result: jax.Array = ok.reshape(points.shape[:-1])
    return result


def _line_seen(state: Level0State, areas: jax.Array, starts: jax.Array, goals: jax.Array) -> jax.Array:
    """Whether the eye of a player in each of `areas` sees the eye at each `ROUTE_SAMPLES` point of the line from
    each start to each goal: batch x n x samples. `areas` is batch x n, `starts` and `goals` batch x n x 3."""
    shares = jnp.asarray(ROUTE_SAMPLES, jnp.float32)

    def one(episode: Level0State, area: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
        points = a + shares[:, None] * (b - a)
        return jax.vmap(lambda p: seen_from(episode, area, p))(points)

    seen = per_episode_group(
        lambda ep, ar, a, b: jax.vmap(lambda ar_, a_, b_: one(ep, ar_, a_, b_))(ar, a, b), state, areas, starts, goals
    )
    return seen


def _route_fits(seen: jax.Array, kinds: jax.Array) -> jax.Array:
    """Whether a route's sight (batch x n x samples) is that of its kind: no sample seen (hidden) or all (seen)."""
    want = (kinds == _SEEN)[:, None]
    return jnp.where(want, seen.all(axis=-1), ~seen.any(axis=-1))


def acceptable(state: Level0State, kinds: jax.Array) -> jax.Array:
    """Which episodes are playable: a peek or a corner by `peekable`; a route with the target seeing none (hidden)
    or all (seen) of it, a goal at least `MIN_RANGE` from the target, and a standing start."""
    result = peekable(state)
    if state.urgency is None:
        return result
    start = state.motors.position[:, 0]
    target = state.motors.position[:, TARGET]
    areas = jax.vmap(level0env.area_of, in_axes=(level0env.EPISODE_AXES, 0))(state, target)
    seen = _line_seen(state, areas[:, None], start[:, None], state.goal[:, None])[:, 0]
    far = jnp.linalg.norm((state.goal - target)[:, :2], axis=-1) >= MIN_RANGE
    run = jnp.linalg.norm((state.goal - start)[:, :2], axis=-1)
    route = _route_fits(seen[:, None], kinds)[:, 0] & far & (run >= ROUTE_MIN) & (run <= ROUTE_MAX)
    ends = jax.vmap(level0env.area_of, in_axes=(level0env.EPISODE_AXES, 0))
    open_run = state.visible[state.map_id, ends(state, start), ends(state, state.goal)]
    route = route & standing(state, start) & open_run
    ok: jax.Array = jnp.where(kinds >= len(KINDS), route, result)
    return ok


def _unit(v: jax.Array) -> jax.Array:
    return v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def with_kinds(state: Level0State, kinds: jax.Array, key: jax.Array) -> Level0State:
    """`state` with each episode made a scenario of its kind (`kinds`: an index of `KINDS` per episode)."""
    centers = state.centers[state.map_id]  # batch x A x 3
    batch = centers.shape[0]
    k_pairs, k_side = jax.random.split(key)
    count = state.area_count
    side = jnp.where(jax.random.bernoulli(k_side, 0.5, (batch,)), 1.0, -1.0)
    corner = kinds == _CORNER

    def start_of(n_center: jax.Array, b_center: jax.Array, kind_corner: jax.Array, s: jax.Array) -> jax.Array:
        line = _unit((b_center - n_center)[..., :2])
        right = jnp.stack([line[..., 1], -line[..., 0]], axis=-1)
        peek = n_center[..., :2] - (s * PEEK_OFFSET)[..., None] * right
        # The pie corner starts a quarter turn before the line, so its sweep ends on it.
        turn = jnp.stack([-line[..., 1], line[..., 0]], axis=-1) * s[..., None]
        pie = n_center[..., :2] - CORNER_RADIUS * turn
        xy = jnp.where(kind_corner[..., None], pie, peek)
        return jnp.concatenate([xy, n_center[..., 2:]], axis=-1)

    # Candidate (opening n, target b) pairs: the first of them that is a real opening with a hidden start,
    # else the first real opening, else any.
    ends = jax.random.randint(k_pairs, (2, batch, CANDIDATES), 0, jnp.maximum(count, 1)[None, :, None])
    n, b = ends[0], ends[1]
    n_c = jnp.take_along_axis(centers, n[:, :, None], axis=1)
    b_c = jnp.take_along_axis(centers, b[:, :, None], axis=1)
    starts = start_of(n_c, b_c, corner[:, None], side[:, None])

    def sight(areas: jax.Array, points: jax.Array) -> jax.Array:
        """Whether the eye of a player in each of `areas` (batch x candidates) sees the eye at each of `points`."""
        seen = per_episode_group(
            lambda one, a, p: jax.vmap(lambda a_, p_: seen_from(one, a_, p_))(a, p), state, areas, points
        )
        return seen

    sees = sight(b, n_c)
    start_sees = sight(b, starts)
    far = jnp.linalg.norm((n_c - b_c)[..., :2], axis=-1) >= MIN_RANGE
    standable = standing(state, starts)
    score = jnp.where(sees & far & standable, 1.0, 0.0) + jnp.where(sees & far & standable & ~start_sees, 2.0, 0.0)
    best = jnp.argmax(score, axis=1)[:, None]
    n_center = jnp.take_along_axis(n_c, best[:, :, None], axis=1)[:, 0]
    b_center = jnp.take_along_axis(b_c, best[:, :, None], axis=1)[:, 0]
    start = start_of(n_center, b_center, corner, side)
    held_target = jnp.broadcast_to(b_center[:, None, :], state.target_route.shape)
    at_opening = jnp.broadcast_to(n_center[:, None, :], state.route.shape)
    changes: dict[str, Any] = {"route_arc": jnp.zeros_like(state.route_arc)}
    if state.urgency is not None:
        # The route kinds start at one area and run to another's centre, the target held in a third.
        is_route = kinds >= len(KINDS)
        r_start, r_goal, r_target = _route_setup(state, kinds, jax.random.fold_in(key, 0x5A))
        start = jnp.where(is_route[:, None], r_start, start)
        b_center = jnp.where(is_route[:, None], r_target, b_center)
        held_target = jnp.broadcast_to(b_center[:, None, :], state.target_route.shape)
        at_opening = jnp.broadcast_to(jnp.where(is_route[:, None], r_goal, n_center)[:, None, :], state.route.shape)
        changes["goal"] = jnp.where(is_route[:, None], r_goal, state.goal)
        # A route's goal ends the episode, once reached, however far its length is: the bot is paid for time only
        # until then and stays out of the rest of the target's sight.
        changes["ends_at_goal"] = state.ends_at_goal | is_route
        changes["route_arc"] = jnp.where(is_route[:, None], ROUTE_ARC, jnp.zeros_like(state.route_arc))
    if state.placed_side is not None:
        # The order sampler reads the kind and side this scenario drew; a route has no pie or peek.
        changes["placed_corner"] = corner & (kinds < len(KINDS))
        changes["placed_side"] = side
    return level0env.placed(
        state._replace(
            motors=state.motors._replace(position=state.motors.position.at[:, 0].set(start).at[:, 1].set(b_center)),
            target_route=held_target,
            route=at_opening,
            progress=jnp.zeros_like(state.progress),
            **changes,
        )
    )


def _route_setup(state: Level0State, kinds: jax.Array, key: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The start, the goal and the target's place of each episode as a route scenario of its kind (`kinds`): the
    first of `CANDIDATES` drawn (start, goal, target) area triples whose route has the sight of its kind and a
    length in range, else the first with the route in range, else any."""
    centers = state.centers[state.map_id]
    batch = centers.shape[0]
    count = jnp.maximum(state.area_count, 1)
    ends = jax.random.randint(key, (3, batch, CANDIDATES), 0, count[None, :, None])

    def at(index: jax.Array) -> jax.Array:
        return jnp.take_along_axis(centers, index[:, :, None], axis=1)

    s_c, g_c, b_c = (at(ends[i]) for i in range(3))
    seen = _line_seen(state, ends[2], s_c, g_c)
    fits = _route_fits(seen.reshape(batch * CANDIDATES, 1, -1), jnp.repeat(kinds, CANDIDATES)).reshape(batch, -1)
    run = jnp.linalg.norm((g_c - s_c)[..., :2], axis=-1)
    in_range = (run >= ROUTE_MIN) & (run <= ROUTE_MAX)
    far = jnp.linalg.norm((g_c - b_c)[..., :2], axis=-1) >= MIN_RANGE
    # The start sees the goal, so the straight run between them is open ground.
    open_run = state.visible[state.map_id[:, None], ends[0], ends[1]]
    standable = standing(state, s_c) & open_run
    score = jnp.where(in_range & standable, 1.0, 0.0) + jnp.where(in_range & standable & far & fits, 2.0, 0.0)
    best = jnp.argmax(score, axis=1)[:, None]

    def pick(points: jax.Array) -> jax.Array:
        picked: jax.Array = jnp.take_along_axis(points, best[:, :, None], axis=1)[:, 0]
        return picked

    return pick(s_c), pick(g_c), pick(b_c)


def _observe(state: Level0State) -> Observation:
    observation: Observation = level0env.map_episodes(_observe_one, state)
    return observation


_play_step = jax.jit(step)  # compiled once: run eagerly, every step of every rollout dispatches its operations alone


# One compiled reset for each configuration, kept for the life of the process: run eagerly,
# a reset dispatches every draw op by op from the host, and each op compiles on its own in every process.
_RESETS: dict[
    str,
    Callable[
        [jax.Array, jax.Array, level0env.MapTables | None, jax.Array | None],
        tuple[Level0State, Observation, level0env.Setups],
    ],
] = {}


def reset_counted(
    key: jax.Array,
    config: Level0Config,
    kinds: jax.Array,
    tables: level0env.MapTables | None = None,
    draw_shares: jax.Array | None = None,
) -> tuple[Level0State, Observation, level0env.Setups]:
    """`config.batch` new episodes of the scenarios `kinds`, and the setups kept and rejected for each map.
    `draw_shares` (a compiled caller's only) replaces the weapon draw's group shares (`level0env.reset_counted`).

    A setup whose target cannot be shown by a peek at the opening (`peekable`) is drawn again."""

    if isinstance(key, jax.core.Tracer):
        return _reset(config, key, kinds, tables, draw_shares=draw_shares)
    if draw_shares is not None:
        raise ValueError("draw_shares are an argument of a compiled caller's reset only")
    tables = level0env.map_tables(config) if tables is None else tables
    state, obs, setups = compiled_reset(config)(key, kinds, tables, level0env.knob_range_array(config))
    return level0env.with_tables(state, tables), obs, setups


def _reset(
    config: Level0Config,
    k: jax.Array,
    kind_of: jax.Array,
    tables: level0env.MapTables | None,
    ranges: jax.Array | None = None,
    *,
    draw_shares: jax.Array | None = None,
) -> tuple[Level0State, Observation, level0env.Setups]:
    state, _, setups = level0env.reset_counted(
        k,
        config,
        lambda s, key_: with_kinds(s, kind_of, key_),
        lambda s: acceptable(s, kind_of),
        tables=tables,
        knob_ranges=ranges,
        draw_shares=draw_shares,
    )
    return state, _observe(state), setups


def _stripped_reset(
    config: Level0Config,
    k: jax.Array,
    kind_of: jax.Array,
    tables: level0env.MapTables | None,
    ranges: jax.Array | None,
) -> tuple[Level0State, Observation, level0env.Setups]:
    state, obs, setups = _reset(config, k, kind_of, tables, ranges)
    return level0env.without_tables(state), obs, setups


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
    """Binds a static config wrapper to a module-level `jax.jit` reset while forwarding `lower` and `trace`."""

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


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_stripped_reset(
    cfg: _ConfigArg,
    k: jax.Array,
    kind_of: jax.Array,
    tables: level0env.MapTables | None,
    ranges: jax.Array | None,
) -> tuple[Level0State, Observation, level0env.Setups]:
    return _stripped_reset(cfg.config, k, kind_of, tables, ranges)


def compiled_reset(
    config: Level0Config,
) -> Callable[
    [jax.Array, jax.Array, level0env.MapTables | None, jax.Array | None],
    tuple[Level0State, Observation, level0env.Setups],
]:
    """`reset_counted` for `config` as one compiled program taking the key, the scenarios, the maps' tables
    (`level0env.map_tables`) and the knob ranges (`level0env.knob_range_array`): arguments, so the program holds
    no copy of the tables and the skill settings, which differ only in their ranges, share it. The state comes
    back without the tables (`level0env.without_tables`)."""
    cache_key = level0env.draw_program_key(config)
    if cache_key not in _RESETS:
        _RESETS[cache_key] = _BoundReset(_jit_stripped_reset, _ConfigArg(config))
    return _RESETS[cache_key]


def reset_kinds(
    key: jax.Array,
    config: Level0Config,
    kinds: jax.Array,
    tables: level0env.MapTables | None = None,
    draw_shares: jax.Array | None = None,
) -> tuple[Level0State, Observation]:
    """`config.batch` new episodes of the scenarios `kinds`. A compiled caller passes `tables`
    (`level0env.map_tables(config)`) as one of its arguments, so its program holds no copy of them, and may pass
    the weapon draw's group shares (`draw_shares`)."""
    state, obs, _ = reset_counted(key, config, kinds, tables, draw_shares)
    return state, obs


def rollout(key: jax.Array, config: Level0Config, policy: Policy, kinds: jax.Array) -> Rollout:
    """Play `config.batch` whole episodes of the scenarios `kinds`."""
    k_reset, k_policy = jax.random.split(key)
    state, obs = reset_kinds(k_reset, config, kinds)
    observations, actions, rewards, infos = [], [], [], []
    for k in jax.random.split(k_policy, config.steps):
        action = policy(obs, k)
        result = _play_step(state, action)
        observations.append(obs)
        actions.append(action)
        rewards.append(result.reward)
        infos.append(result.info)
        state, obs = result.state, result.observation

    def stack(items: list[Any]) -> Any:
        return jax.tree.map(lambda *xs: jnp.stack(xs), *items)

    return Rollout(stack(observations), stack(actions), jnp.stack(rewards), stack(infos))


# Before the target has been seen, the scripted controller tries the sides in turn: each side for this many seconds.
SIDE_SECONDS: Final = 1.0


def scripted_positional(obs: Observation, key: jax.Array) -> IntentArrays:
    """The scripted controller: from the cover, peek or pie-corner toward the opening (the waypoint) with the
    target in aim, firing. It reads only what the bot has seen of the target. The line to the target is the
    last place it was in sight; before that, the line across the way to the opening (the cover lies to one side
    of the line), with the side of a pie corner tried in turn."""
    batch = obs.time.shape[0]
    never = obs.target_never_seen
    to_open = (obs.waypoint - obs.position)[:, :2]
    seen_line = (obs.target_seen - obs.waypoint)[:, :2]
    line_point = level0env.peek_line_point(obs)
    direction = (line_point - obs.waypoint)[:, :2] / level0env.LINE_RANGE
    distance = jnp.linalg.norm(to_open, axis=-1)
    corner = distance > (PEEK_OFFSET + CORNER_RADIUS) / 2.0
    right = jnp.stack([direction[:, 1], -direction[:, 0]], axis=-1)
    peek_side = jnp.sign(jnp.sum(right * to_open, axis=-1))
    # The pie sweep turns from the bot's side of the opening toward the target.
    in_turn = jnp.where(jnp.floor(obs.time / SIDE_SECONDS) % 2 == 0, 1.0, -1.0)
    away = -to_open
    pie_seen = jnp.sign(away[:, 0] * seen_line[:, 1] - away[:, 1] * seen_line[:, 0])
    pie_side = jnp.where(never, in_turn, pie_seen)
    side = jnp.where(corner, pie_side, peek_side)
    primitive = jnp.where(corner, PIE_CORNER, PEEK).astype(jnp.int32)
    point = jnp.where(corner[:, None], obs.waypoint, line_point)
    side_out = jnp.where(side >= 0.0, 1, -1).astype(jnp.int32)
    # With an order, the controller carries it out: its kind, point and side of primitive, its gait and its stance.
    ordered: dict[str, Any] = {}
    if obs.order is not None:
        order = obs.order
        primitive, side_out = order.primitive, order.primitive_side
        # A corner goes round the opening, which is the order's move point; a peek is at the order's point.
        point = jnp.where((primitive == PIE_CORNER)[:, None], order.move_point, order.primitive_point)
        ordered = {"speed": order.speed, "crouch": order.crouch}
    return idle_intents(batch)._replace(
        **ordered,
        has_move_point=jnp.ones(batch, jnp.bool_),
        move_point=obs.waypoint,
        aim_at=jnp.full(batch, TARGET, jnp.int32),
        fire=jnp.ones(batch, jnp.bool_),
        reload=scripted_reload(obs),
        primitive=primitive,
        primitive_point=point,
        primitive_side=side_out,
    )


def fast_controller(obs: Observation, key: jax.Array) -> IntentArrays:
    """Runs straight to the waypoint at full speed, holding fire. It is a fixed controller for the exam of the urgency
    weighting only: no rule in the stage says when to move fast."""
    batch = obs.time.shape[0]
    return idle_intents(batch)._replace(has_move_point=jnp.ones(batch, jnp.bool_), move_point=obs.waypoint)


def positional_scores(played: Rollout, config: Level0Config) -> dict[str, float]:
    """The hit rate (over the steps after the reaction time), the exposed seconds per episode and the return."""
    counted = np.asarray(played.info.counted)
    hits = np.asarray(played.info.hit) & counted
    exposed = np.asarray(played.info.exposed)
    return {
        "hit_rate": float(hits.sum() / max(int(counted.sum()), 1)),
        **sight_scores(played.info, config.dt),
        "exposed_seconds": float(exposed.sum(axis=0).mean() * config.dt),
        "return": float(np.mean(np.asarray(played.rewards).sum(axis=0))),
    }


def outcome_table(played: Rollout) -> dict[str, np.ndarray]:
    """What came of each episode of `played`, a run with orders. The pass rule reads these (`curriculum.ExamRule`).

    - `carried_out_rate`: 1 when the bot carried its order out (`level0env._carries_out`), else 0;
    - `health_removed`: what the rounds fired on the order took from the target; it does not count (NaN) for an order
      that never says fire, so a bot that ignores such an order gains nothing here;
    - `fired_against_order_rate`: 1 when the bot fired while its order said not to; it does not count for an order that
      says fire at every step;
    - `health_lost`: what the target's rounds took from the bot, where the target fires back."""
    info = played.info
    asked = np.asarray(info.order_fire, bool)
    fired = np.asarray(info.fired, float) > 0
    removed = np.asarray(info.hit, float) * bullet_damage.FULL_HEALTH if info.damage is None else info.damage
    out = {
        "carried_out_rate": np.asarray(info.carried_out, bool)[-1].astype(float),
        "health_removed": np.where(asked.any(axis=0), (np.asarray(removed, float) * asked).sum(axis=0), np.nan),
        "fired_against_order_rate": np.where(asked.all(axis=0), np.nan, (fired & ~asked).any(axis=0).astype(float)),
        "return": np.asarray(played.rewards, float).sum(axis=0),
    }
    if info.taken is not None:
        out["health_lost"] = np.asarray(info.taken, float).sum(axis=0)
    return out


def kind_scores(  # noqa: PLR0917
    policy: Policy,
    config: Level0Config,
    seed: int,
    kind: str | None = None,
    episodes: list[ranges.RangeEpisode] | None = None,
    tables: dict[str, Table] | None = None,
) -> dict[str, Any]:
    """`positional_scores` of one kind, or the mean over the kinds when `kind` is None. With `tables`, each kind's
    `outcome_table` is put there under its name."""
    names = kinds_for(config) if kind is None else (kind,)
    each, pooled = [], episodes if episodes is not None else []
    for name in names:
        kinds = jnp.full(config.batch, (*KINDS, *ROUTE_KINDS).index(name), jnp.int32)
        played = rollout(jax.random.key(seed), config, policy, kinds)
        pooled.extend(ranges.from_rollout(played, config.dt))
        if tables is not None:
            tables[name] = outcome_table(played), {}
        setups = reset_counted(jax.random.split(jax.random.key(seed))[0], config, kinds)[2]
        each.append({**positional_scores(played, config), **level0env.setup_totals(setups)})
    mean = {key: float(np.mean([e[key] for e in each])) for key in each[0]}
    return {**mean, **ranges.summarise(pooled, config.steps * config.dt)}


def _scores(policy: Policy, training: Level0Config, batch: int, seed: int) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for kind in KINDS:
        out[kind] = {
            s: kind_scores(policy, positional_config(exam_config(training, s, batch)), seed, kind) for s in SETTINGS
        }
    return out


# The speed and stance each gait of the hold exam orders: (name, speed in units a second, crouched). They are the speeds
# with the sights down, so the exam orders the sights down.
GAITS: Final = (
    ("walk", WALK_SPEED, False),
    ("run", RUN_SPEED, False),
    ("crouch_walk", CROUCH_WALK_SPEED, True),
    ("crouch_run", CROUCH_RUN_SPEED, True),
)
# The slack on the time in sight after a hold: one level-0 step.
HOLD_STEP_SLACK: Final = 0.1
HOLD_EPISODE_SECONDS: Final = 9.0


def sight_limit(speed: float) -> float:
    """The most seconds a peek may stay in the target's sight after its hold: the way back to cover (`PEEK_OFFSET`
    units) at the speed of the ordered stance and gait, plus one level-0 step."""
    return PEEK_OFFSET / speed + HOLD_STEP_SLACK


def sight_after_hold(
    policy: Policy, training: Level0Config, *, hold: float, speed: float, crouch: bool, batch: int, seed: int
) -> dict[str, float]:
    """Order a peek that holds `hold` seconds at `speed` and stance, let `policy` carry it out, and grade it.

    The order is the only thing set: the policy's actions are its own. `training` needs `orders` on. An episode is
    carried out when its first peek is of the ordered side and hold and keeps its hold (it is not restarted before
    the hold ends). One that never peeks, peeks the wrong side or hold, or restarts the peek early, is a failure
    (`done_rate` below 1), not 0 seconds. The seconds in the target's eye after each peek's hold, up to the next
    peek or the episode's end, are the time in sight: the most over the peeks of the episodes (`max_seconds`) and
    their mean. `over_limit_share` is the share of episodes that failed or went over `sight_limit`."""
    if not training.orders:
        raise ExamError("the hold exam needs orders on")
    config = replace(
        positional_config(exam_config(training, "mixed", batch)),
        order_stage="positional",
        crouch=True,
        episode_seconds=HOLD_EPISODE_SECONDS,
    )
    kinds = jnp.full(batch, KINDS.index("peek"), jnp.int32)
    k_reset, k_policy = jax.random.split(jax.random.key(seed))
    state, _ = reset_kinds(k_reset, config, kinds)
    # The order is set before the first observation, so the policy reads it from step 0.
    state = with_order(
        state,
        state.order._replace(
            sights=None if state.order.sights is None else jnp.zeros(batch, jnp.bool_),
            primitive_hold=jnp.full(batch, hold, jnp.float32),
            speed=jnp.full(batch, speed, jnp.float32),
            crouch=jnp.full(batch, crouch, jnp.bool_),
        ),
    )
    obs = _observe(state)
    ordered_side = np.asarray(state.order.primitive_side)
    exposed, kind, since, side, held = [], [], [], [], []
    for k in jax.random.split(k_policy, config.steps):
        result = _play_step(state, policy(obs, k))
        motor = result.state.motors
        exposed.append(result.info.exposed)
        kind.append(motor.primitive[:, 0])
        since.append(motor.primitive_since[:, 0])
        side.append(motor.primitive_side[:, 0])
        held.append(motor.primitive_hold[:, 0])
        state, obs = result.state, result.observation
    seen, kind_, since_, side_, held_ = (np.asarray(jnp.stack(a)) for a in (exposed, kind, since, side, held))
    out = PEEK_OFFSET / speed
    seconds, done = _graded(seen, kind_, since_, side_, held_, ordered_side, hold, out, config.dt)
    peeks = [s for s in seconds if s]
    worst = np.array([max(s) if s else 0.0 for s in seconds])
    limit = sight_limit(speed)
    failed = ~done | (worst > limit)
    return {
        "episodes": int(batch),
        "done_rate": float(done.mean()),
        "max_seconds": float(worst.max()),
        "mean_seconds": float(np.mean([x for s in peeks for x in s])) if peeks else 0.0,
        "total_seconds": float(seen.sum(axis=0).mean() * config.dt),
        "limit_seconds": limit,
        "over_limit_share": float(failed.mean()),
    }


def _graded(  # noqa: PLR0917
    seen: np.ndarray,
    kind: np.ndarray,
    since: np.ndarray,
    side: np.ndarray,
    held: np.ndarray,
    ordered_side: np.ndarray,
    hold: float,
    out: float,
    dt: float,
) -> tuple[list[list[float]], np.ndarray]:
    """Each episode's seconds in sight after each of its finished peeks, and whether it carried out the order."""
    steps, batch = seen.shape
    times = (np.arange(steps) + 1) * dt
    seconds: list[list[float]] = []
    done = np.zeros(batch, np.bool_)
    for e in range(batch):
        peeking = kind[:, e] == PEEK
        # A peek starts on a step whose start time differs from the step before (or is the first with a peek).
        starts = [
            i for i in range(steps) if peeking[i] and (i == 0 or not peeking[i - 1] or since[i, e] != since[i - 1, e])
        ]
        rows: list[float] = []
        cut_short = False
        for n, i in enumerate(starts):
            begin = float(since[i, e])
            end = begin + out + float(held[i, e])
            until = float(since[starts[n + 1], e]) if n + 1 < len(starts) else steps * dt
            # The peek ends where the next one starts or where the primitive is switched off, whichever is first.
            dropped = next((j for j in range(i, steps) if not peeking[j]), None)
            stopped = min(until, dropped * dt) if dropped is not None and dropped * dt > begin else until
            if stopped < end - 1e-6:
                cut_short = True  # restarted or dropped before its hold ended: the order is not carried out
                continue
            window = (times > end + 1e-6) & (times <= until + 1e-6)
            rows.append(float((seen[window, e]).sum() * dt))
        seconds.append(rows)
        if starts:
            first = starts[0]
            done[e] = (
                bool(side[first, e] == ordered_side[e]) and abs(float(held[first, e]) - hold) < 1e-6 and not cut_short
            )
    return seconds, done


def hold_scores(policy: Policy, training: Level0Config, batch: int, seed: int) -> dict[str, dict[str, Any]]:
    """`sight_after_hold` at every ordered hold, in each gait of `GAITS`, with no benchmark to compare to."""
    return {
        name: {
            f"{hold:g}": sight_after_hold(
                policy, training, hold=hold, speed=speed, crouch=crouch, batch=batch, seed=seed
            )
            for hold in PRIMITIVE_HOLDS
        }
        for name, speed, crouch in GAITS
    }


def gait_scores(policy: Policy, training: Level0Config, batch: int, seed: int) -> dict[str, float]:
    """For each gait, the share of its episodes (over every hold) that failed or went over the limit
    (`sight_after_hold_over_limit_<gait>`), and the episodes judged (`sight_after_hold_episodes`)."""
    scores = hold_scores(policy, training, batch, seed)
    out = {
        f"sight_after_hold_over_limit_{name}": round(float(np.mean([r["over_limit_share"] for r in holds.values()])), 4)
        for name, holds in scores.items()
    }
    return {**out, "sight_after_hold_episodes": float(batch * len(PRIMITIVE_HOLDS) * len(GAITS))}


def _within_limit(scores: dict[str, dict[str, Any]]) -> dict[str, bool]:
    """Per gait: every episode at every hold carried out its order and its worst time in sight is within the limit."""
    return {
        name: all(row["done_rate"] == 1.0 and row["max_seconds"] <= row["limit_seconds"] for row in holds.values())
        for name, holds in scores.items()
    }


def _rules(results: dict[str, Any]) -> dict[str, Any]:
    policy, bench, warm = results["policy"], results["benchmark"], results["warm_start"]
    near_benchmark = {
        k: all(
            policy[k][s]["hit_rate_in_sight"] >= bench[k][s]["hit_rate_in_sight"] - HIT_MARGIN
            and policy[k][s]["exposed_seconds"] <= bench[k][s]["exposed_seconds"] + EXPOSURE_MARGIN
            for s in SETTINGS
        )
        for k in KINDS
    }
    beats_warm_start = {
        k: policy[k]["mixed"]["hit_rate_in_sight"] > warm[k]["mixed"]["hit_rate_in_sight"] for k in KINDS
    }
    monotone = {
        k: all(a <= b for a, b in itertools.pairwise(policy[k][s]["hit_rate_in_sight"] for s in ORDERED_SETTINGS))
        for k in KINDS
    }
    return {"near_benchmark": near_benchmark, "beats_warm_start": beats_warm_start, "monotone": monotone}


def run(
    policy: Policy,
    *,
    benchmark: Policy,
    warm_start: Policy,
    training: Level0Config | None = None,
    batch: int = DEFAULT_BATCH,
    seed: int = EXAM_SEED,
) -> dict[str, Any]:
    """Sit `policy` at every kind and skill setting against the frozen `benchmark` and the `warm_start` policy."""
    if batch < 1:
        raise ExamError("batch must be at least 1")
    training = training or Level0Config()
    results = {
        "policy": _scores(policy, training, batch, seed),
        "benchmark": _scores(benchmark, training, batch, seed),
        "warm_start": _scores(warm_start, training, batch, seed),
    }
    rules = _rules(results)
    hold: Any = "not measured"
    if training.orders:
        hold = hold_scores(policy, training, batch, seed)
        rules["within_hold_limit"] = _within_limit(hold)
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "stage": "level0-4-positional-primitives",
        "seed": seed,
        "batch": batch,
        "kinds": list(KINDS),
        "settings": list(SETTINGS),
        "rules": {"hit_margin": HIT_MARGIN, "exposure_margin_seconds": EXPOSURE_MARGIN},
        "results": results,
        "time_in_sight_after_hold": hold,
        **rules,
        "passed": all(all(v.values()) for v in rules.values()),
    }


def write(report: dict[str, Any], run_dir: Path) -> Path:
    """Write the exam results into the run folder."""
    path = run_dir / RESULTS_NAME
    path.write_bytes(dumps(report))
    return path


__all__ = [
    "KINDS",
    "RESULTS_NAME",
    "ROUTE_KINDS",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "fast_controller",
    "kinds_for",
    "positional_config",
    "reset_kinds",
    "run",
    "scripted_positional",
    "with_kinds",
    "write",
]
