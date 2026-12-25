"""The aim sub-stage of level 0: target kinds, the episodes they play and the exam.

A target kind says what the target does: `static` stands still where it starts, `moving` walks the seeded
walk of the level-0 environment, `above` and `below` stand still on another floor, at least
`level0env.VERTICAL_GAP` units higher or lower than the bot. A region with no such floor gives the area with
the largest height difference of the right sign (a micro-map is flat, so there the four kinds differ only
in motion). Every other rule is the level-0 environment's: the same motor, the same reaction time, aim
spread and tracking lag, the same speed limit and the same sight.

The reward is the health each round removes from the target, so more hits and an earlier first hit pay more. Where the
bot walks costs nothing.

The exam plays every kind at the four skill settings of `level0exam` on the hold-out maps and reports
the hit rate and the time to first hit (the episode length for an episode with no hit). The stage passes
when all of these hold:

- for every kind and setting, the hit rate is no more than `HIT_MARGIN` below the scripted benchmark's;
- for every kind and setting, the time to first hit is at most `TIME_MARGIN` seconds above the benchmark's;
- for every kind, the mixed-setting hit rate beats the warm start's (not the curriculum's return rule);
- for every kind, the hit rate never falls from low to mid to high skill;
- for every kind, setting and range bucket, the reach rate is at least the benchmark's;
- for every kind and setting, the mean path error is at most `PATH_MARGIN` units above the benchmark's.

The lead is reported only and never decides the pass: bullets are hitscan, so no lead is needed, and the right
aim is on the target. What matters is the aim offset at the moment of each shot (`fire_on_target`).

The lead measure is the mean signed angle between the bot's view (yaw and pitch) and the line to the
target's current position, taken along the direction the target moves across the bot's view. It uses only
the steps that count for the hit rate where the target moves and is in sight. A view that points at the
current position scores 0 and one that lags behind scores below 0. It is reported for the `moving` kind only.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import level0env, ranges
from mapgen.sim.curriculum import AIM_KINDS, LEVEL0_AIM, STAGE_REWARD_TERMS
from mapgen.sim.episodetable import Table, by_range, outcomes, with_better
from mapgen.sim.jaxguns import BODY_RADIUS
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import (
    MIN_SIGHT_SHARE,
    VERTICAL_GAP,
    Level0Config,
    Level0State,
    Observation,
    Policy,
    Rollout,
    scripted_policy,
    sight_scores,
    step,
)
from mapgen.sim.level0exam import ORDERED_SETTINGS, SETTINGS, ExamError, exam_config
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.settings import HUMAN_LIMITS_VERSION_OFFSET
from mapgen.sim.target_styles import STYLES

SCHEMA_NAME: Final = "aim_exam"
SCHEMA_VERSION: Final = 10
RESULTS_NAME: Final = "aim_exam.json"
KINDS: Final = AIM_KINDS
EXAM_SEED: Final = 20262
DEFAULT_BATCH: Final = 64
# The most a hit rate may fall below the benchmark's, and the most a time to first hit may exceed it (seconds).
HIT_MARGIN: Final = 0.05
TIME_MARGIN: Final = 0.5
# With a target that can die: the most a time to kill may exceed the benchmark's (seconds), and the most a damage
# per round may fall below it (health).
KILL_TIME_MARGIN: Final = 0.5
DAMAGE_MARGIN: Final = 2.0
# The most the mean path error (units) may exceed the benchmark's.
PATH_MARGIN: Final = 5.0
# A target whose bearing changes by less than this per step (degrees) is not moving across the view.
MIN_BEARING_CHANGE: Final = 0.05
# Larger bearing changes are the bot and the target passing through each other, not a target crossing the view.
MAX_BEARING_CHANGE: Final = 45.0
# A view farther than this from the target (degrees) is still turning toward it, or has lost it: its offset is
# the turn, not a lead.
MAX_TRACKING_OFFSET: Final = 10.0
# The target's hit box, as a radius around the point the bot aims at (units): the body of a player.
HIT_BOX_RADIUS: Final = BODY_RADIUS
# The benchmark stops to aim only while it is at most this many seconds of walking behind the route's point. The
# goal leaves `1 - GOAL_FRACTION` of the episode spare (a second of the 5-second aim episode). The slack is a quarter
# of that: the distance to the route's point is a straight line, shorter than the route round a corner, and a bot
# that stopped needs time to speed up again. With half of it the benchmark missed the goal in half of the episodes.
STOP_SLACK: Final = 0.25
_STATIC, _MOVING, _ABOVE, _BELOW = range(4)


def stop_and_aim_policy(obs: Observation, key: jax.Array) -> IntentArrays:
    """The aim benchmark: walk the route while the target is out of sight; with it in sight, stop and aim while
    the bot is no more than `STOP_SLACK` seconds of walking behind the route's point of the moment, and walk on
    once it is; fire only once the view is within the angle the hit box covers at that distance
    (with the trigger let go between rounds where the gun needs it, as the scripted controller does).

    The slack keeps the benchmark able to reach its goal: the goal is where the route's point is after
    `GOAL_FRACTION` of the episode, so a bot that stops without limit while the target stays in sight never gets
    there. A benchmark for the hit-rate and reach rules, not a tactic the learner must copy."""
    base = scripted_policy(obs, key)
    behind = jnp.linalg.norm((obs.route_point - obs.position)[:, :2], axis=-1)
    seen = jnp.asarray(obs.target_visible, jnp.bool_)
    delta = obs.target_seen - obs.position
    flat = jnp.hypot(delta[:, 0], delta[:, 1])
    wanted_yaw = jnp.degrees(jnp.arctan2(delta[:, 1], delta[:, 0]))
    wanted_pitch = jnp.degrees(jnp.arctan2(delta[:, 2], flat))
    yaw_error = (wanted_yaw - obs.yaw + 180.0) % 360.0 - 180.0
    error = jnp.hypot(yaw_error * jnp.cos(jnp.radians(wanted_pitch)), wanted_pitch - obs.pitch)
    cone = jnp.degrees(jnp.arctan2(HIT_BOX_RADIUS, jnp.maximum(jnp.hypot(flat, delta[:, 2]), 1.0)))
    stop = seen & (behind <= RUN_SPEED * STOP_SLACK)
    return base._replace(has_move_point=~stop, fire=base.fire & seen & (error <= cone))


def benchmark(stopping: dict[str, Any], walking: dict[str, Any]) -> dict[str, Any]:
    """The bar of the aim exam: the stop-and-aim benchmark, and for the health removed the better of it and the
    walk-and-fire controller, for each target kind and range (`episodetable.with_better`). The benchmark stops only
    within its slack, so the walker (which holds the trigger and never stops to aim) can remove more; a bar below it
    would be no bar. The other numbers keep the stop-and-aim scores."""
    return with_better(stopping, walking, "health_removed")


def aim_config(training: Level0Config) -> Level0Config:
    """The training configuration with the reward of the aim stage (the training weights of its terms,
    `curriculum.STAGE_REWARD_TERMS`: outcomes only, so the distance from the route is measured, never charged) and
    the sight rule of its setups.

    With `Level0Config.require_ranges`, raises `ExamError` when a range bucket with a share has no setup at all
    on the maps: the exam would silently measure another range."""
    missing = level0env.unmet_range_shares(training) if training.require_ranges else []
    if missing:
        raise ExamError(f"no setup of the maps puts the target in the range bucket(s) {missing}: widen the regions")
    return replace(
        training,
        reward_weights={
            "path_error": 0.0,
            **{t: w for t, w in training.reward_weights.items() if t in STAGE_REWARD_TERMS[LEVEL0_AIM.name]},
        },
        min_sight_share=MIN_SIGHT_SHARE,
    )


def with_kinds(state: Level0State, kinds: jax.Array, key: jax.Array) -> Level0State:
    """`state` with the target of each episode made of its kind (`kinds`: one index of `KINDS` per episode).

    A bot with no area above (or below) it on its map stands where it is told instead: it and its route move
    to the lower (or higher) end of a pair of areas that has the height difference.
    """
    centers = state.centers[state.map_id]  # batch x A x 3
    batch, areas = centers.shape[0], centers.shape[1]
    sign = jnp.where(kinds == _ABOVE, 1.0, jnp.where(kinds == _BELOW, -1.0, 0.0))
    z = centers[:, :, 2]
    on_map = jnp.arange(areas)[None, :] < state.area_count[:, None]
    k_pair, k_target = jax.random.split(key)

    def pick(gap: jax.Array, allowed: jax.Array, noise_key: jax.Array) -> tuple[jax.Array, jax.Array]:
        valid = allowed & (gap >= VERTICAL_GAP)
        noise = jax.random.uniform(noise_key, gap.shape)
        score = jnp.where(allowed, valid * 1e6 + jnp.where(valid, noise, gap), -jnp.inf)
        return jnp.argmax(score.reshape(batch, -1), axis=1), jnp.any(valid.reshape(batch, -1), axis=1)

    learner = state.motors.position[:, 0]
    to_target, reachable = pick(sign[:, None] * (z - learner[:, None, 2]), on_map, k_target)
    pair_gap = sign[:, None, None] * (z[:, None, :] - z[:, :, None])
    pair, has_pair = pick(pair_gap, on_map[:, :, None] & on_map[:, None, :], k_pair)
    # A map with no height difference has no vertical episode: it plays the static kind, not a target on the bot.
    relocate = (sign != 0.0) & ~reachable & has_pair
    low, high = pair // areas, pair % areas
    bot = jnp.take_along_axis(centers, low[:, None, None], axis=1)[:, 0]
    far = jnp.take_along_axis(centers, high[:, None, None], axis=1)[:, 0]
    near = jnp.take_along_axis(centers, to_target[:, None, None], axis=1)[:, 0]
    start = jnp.where(relocate[:, None], bot, learner)
    goal = jnp.where(relocate[:, None], far, near)
    vertical = (sign != 0.0) & (reachable | has_pair)
    target_start = jnp.where(vertical[:, None], goal, state.motors.position[:, 1])
    still = kinds != _MOVING
    held = jnp.broadcast_to(target_start[:, None, :], state.target_route.shape)
    stays = jnp.broadcast_to(start[:, None, :], state.route.shape)
    return level0env.placed(
        state._replace(
            motors=state.motors._replace(position=state.motors.position.at[:, 0].set(start).at[:, 1].set(target_start)),
            target_route=jnp.where(still[:, None, None], held, state.target_route),
            route=jnp.where(relocate[:, None, None], stays, state.route),
            route_arc=jnp.where(relocate[:, None], 0.0, state.route_arc),
        )
    )


def _observe(state: Level0State) -> Observation:
    from mapgen.sim import level0env  # noqa: PLC0415

    observation: Observation = level0env.map_episodes(level0env._observe, state)
    return observation


# One compiled reset for each distinct configuration, kept for the life of the process: an exam plays the same
# few configurations at every checkpoint, so it compiles them once. Run eagerly, a reset dispatches every draw op
# by op from the host and costs far more than the episodes it sets up.
_RESETS: dict[
    str,
    Callable[
        [jax.Array, jax.Array, level0env.MapTables, jax.Array, jax.Array | None],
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
    """`config.batch` new episodes whose targets are of `kinds`, and the setups kept and rejected for each map.
    `draw_shares` replaces the weapon draw's group shares (`level0env.reset_counted`).

    A setup whose target is out of sight for most of the episode (`Level0Config.min_sight_share`) is drawn again."""
    tables = level0env.map_tables(config) if tables is None else tables
    state, obs, setups = compiled_reset(config)(key, kinds, tables, level0env.knob_range_array(config), draw_shares)
    return level0env.with_tables(state, tables), obs, setups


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
def _jit_reset(  # noqa: PLR0917 - positional, so `jax.jit` can mark the config static
    cfg: _ConfigArg,
    k: jax.Array,
    kind_of: jax.Array,
    tables: level0env.MapTables,
    ranges: jax.Array,
    shares: jax.Array | None = None,
) -> tuple[Level0State, Observation, level0env.Setups]:
    state, _, setups = level0env.reset_counted(
        k,
        cfg.config,
        lambda s, key_: with_kinds(s, kind_of, key_),
        tables=tables,
        knob_ranges=ranges,
        draw_shares=shares,
    )
    return level0env.without_tables(state), _observe(state), setups


def compiled_reset(
    config: Level0Config,
) -> Callable[
    [jax.Array, jax.Array, level0env.MapTables, jax.Array, jax.Array | None],
    tuple[Level0State, Observation, level0env.Setups],
]:
    """`reset_counted` for `config` as one compiled program taking the key, the kinds and the maps' tables
    (`level0env.map_tables`): an argument, so the program holds no copy of them. The state comes back without
    them (`level0env.without_tables`). The knob ranges (`level0env.knob_range_array`) are its last argument, so
    configurations that differ only in them, such as the skill settings, share it. The weapon draw's group shares
    follow them (None: the pool's own)."""
    name = level0env.draw_program_key(config)
    if name not in _RESETS:
        _RESETS[name] = _BoundReset(_jit_reset, _ConfigArg(config))
    return _RESETS[name]


def reset_kinds(
    key: jax.Array,
    config: Level0Config,
    kinds: jax.Array,
    tables: level0env.MapTables | None = None,
    draw_shares: jax.Array | None = None,
) -> tuple[Level0State, Observation]:
    """`config.batch` new episodes whose targets are of `kinds`. A compiled caller passes `tables`
    (`level0env.map_tables(config)`) as one of its arguments, so its program holds no copy of them, and may pass
    the weapon draw's group shares (`draw_shares`)."""
    state, obs, _ = reset_counted(key, config, kinds, tables, draw_shares)
    return state, obs


class ViewTrace(NamedTuple):
    """What the exam records of the view in each step (arrays of shape steps x episodes)."""

    yaw: Any  # the bot's view, degrees
    pitch: Any
    bot: Any  # steps x episodes x 3: the bot's position
    target: Any  # steps x episodes x 3: the target's position
    in_sight: Any  # the target's eye sees the bot's eye
    counted: Any  # the step began after the reaction time
    fire: Any = None  # the bot fired a round in this step (held the trigger, with no gun); None when not recorded
    # The simulator's own decision for the step: the round fired was on target and the target was in sight. None
    # when not recorded.
    hit: Any = None
    sight: Any = None  # the bot's eye sees the target at the end of the step (what a hit needs); None when not recorded


def _view(state: Level0State, info: Any, fire: Any) -> ViewTrace:
    motors = state.motors
    return ViewTrace(
        motors.yaw[:, 0],
        motors.pitch[:, 0],
        motors.position[:, 0],
        motors.position[:, 1],
        info.exposed,
        info.counted,
        fire,
        info.hit,
        info.in_sight,
    )


class BoundPolicy(NamedTuple):
    """A policy `act(params, obs, key)` and the `params` it plays with. `params` goes to the compiled rollout as an
    argument, so an exam of a new checkpoint reuses the program of the last one; a closure over the params would
    compile again for every checkpoint. `act` must be one stable object (not a new closure per call)."""

    act: Callable[[Any, Observation, jax.Array], IntentArrays]
    params: Any


def rollout(key: jax.Array, config: Level0Config, policy: Policy | BoundPolicy, kinds: jax.Array) -> Rollout:
    """Play `config.batch` whole episodes with targets of `kinds` (a copy of `level0env.rollout`)."""
    return rollout_with_views(key, config, policy, kinds)[0]


def rollout_with_views(
    key: jax.Array, config: Level0Config, policy: Policy | BoundPolicy, kinds: jax.Array
) -> tuple[Rollout, ViewTrace]:
    """`rollout`, and the view of the bot in every step."""
    k_reset, k_policy = jax.random.split(key)
    state, obs = reset_kinds(k_reset, config, kinds)
    # Every held-out weapon's and class's episode is scanned to the longest one's length, so that they share one
    # program; the first `config.steps` steps are the same as in a scan of exactly that length (a split of keys
    # keeps its prefix), and the rest are dropped.
    keys = jax.random.split(k_policy, config.step_bound)
    if isinstance(policy, BoundPolicy):
        played, views = _scan_views(policy.act, policy.params, state, obs, keys)
    else:
        played, views = _scan_views(policy, None, state, obs, keys)
    if config.step_bound != config.steps:
        played, views = jax.tree.map(lambda leaf: leaf[: config.steps], (played, views))
    return played, views


@functools.partial(jax.jit, static_argnums=(0,))
def _scan_views(
    policy: Callable[..., IntentArrays],
    params: Any,
    state: Level0State,
    obs: Observation,
    keys: jax.Array,
) -> tuple[Rollout, ViewTrace]:
    """Every step of a rollout as one compiled `lax.scan`: one launch per rollout, not one per step and op. The
    program is cached for each policy object (`params`, when given, is an argument, not part of the key), so many
    rollouts with one policy compile once."""

    def body(carry: tuple[Level0State, Observation], k: jax.Array) -> Any:
        state, obs = carry
        action = policy(obs, k) if params is None else policy(params, obs, k)
        result = step(state, action)
        # With a gun, a shot attempt is a round actually fired (the same `shots > 0` as the hit test); without
        # one, the held trigger.
        fired = action.fire if result.info.shots is None else result.info.shots > 0
        return (result.state, result.observation), (
            obs,
            action,
            result.reward,
            result.info,
            _view(state, result.info, fired),
        )

    _, (observations, actions, rewards, infos, views) = jax.lax.scan(body, (state, obs), keys)
    return Rollout(observations, actions, rewards, infos), views


def _bearing(origin: np.ndarray[Any, Any], target: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """The yaw and pitch in degrees from `origin` to `target` (last axis 3), as the motor measures them."""
    d = target - origin
    return np.stack(
        [
            np.degrees(np.arctan2(d[..., 1], d[..., 0])),
            np.degrees(np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1]))),
        ],
        axis=-1,
    )


def _wrap(angle: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    return (angle + 180.0) % 360.0 - 180.0


def lead_angle(trace: ViewTrace) -> float | None:
    """The mean signed angle (degrees) by which the view is ahead of the line to the target's current
    position, along the direction the target's bearing is changing. None when no step qualifies."""
    bot, target = np.asarray(trace.bot, np.float64), np.asarray(trace.target, np.float64)
    bearing = _bearing(bot, target)
    change = bearing[1:] - bearing[:-1]
    change[..., 0] = _wrap(change[..., 0])
    speed = np.hypot(change[..., 0], change[..., 1])
    offset = np.stack(
        [
            _wrap(np.asarray(trace.yaw, np.float64) - bearing[..., 0]),
            np.asarray(trace.pitch, np.float64) - bearing[..., 1],
        ],
        axis=-1,
    )[1:]
    tracking = np.hypot(offset[..., 0], offset[..., 1]) <= MAX_TRACKING_OFFSET
    chosen = (
        tracking
        & (speed > MIN_BEARING_CHANGE)
        & (speed <= MAX_BEARING_CHANGE)
        & np.asarray(trace.in_sight)[1:]
        & np.asarray(trace.counted)[1:]
    )
    if not chosen.any():
        return None
    along = (offset * change).sum(axis=-1)[chosen] / speed[chosen]
    return float(along.mean())


def fire_on_target(trace: ViewTrace) -> float | None:
    """The share of shot attempts that the simulator scored as on target when they fired: of the steps where the
    bot held the trigger, after its reaction time and with the target in sight, the steps with a hit. The
    decision is the simulator's (the view before the step's recoil, the target's aim error and the bullets'
    offset), so this cannot drift from it. None when there is no such step."""
    if trace.fire is None or trace.hit is None or trace.sight is None:
        return None
    chosen = np.asarray(trace.fire) & np.asarray(trace.sight) & np.asarray(trace.counted)
    if not chosen.any():
        return None
    return float(np.asarray(trace.hit)[chosen].mean())


def fire_attempts(trace: ViewTrace) -> int:
    """The shot attempts `fire_on_target` is the share of: the number that share is judged on."""
    if trace.fire is None or trace.sight is None:
        return 0
    return int((np.asarray(trace.fire) & np.asarray(trace.sight) & np.asarray(trace.counted)).sum())


def aim_scores(played: Rollout, config: Level0Config) -> dict[str, float]:
    """The hit rate (over the steps after the reaction time), the mean time to first hit in seconds (the
    episode length when there is none) and the mean return."""
    counted = np.asarray(played.info.counted)
    hits = np.asarray(played.info.hit) & counted
    first = np.where(hits.any(axis=0), hits.argmax(axis=0) * config.dt, config.steps * config.dt)
    return {
        "path_error": level0env.mean_path_error(played.info),
        "hit_rate": float(hits.sum() / max(int(counted.sum()), 1)),
        **sight_scores(played.info, config.dt),
        "time_to_first_hit": float(first.mean()),
        **level0env.kill_scores(played, config.dt),
        **level0env.launcher_counts(played, config),
        "return": float(np.mean(np.asarray(played.rewards).sum(axis=0))),
    }


def style_hit_rates(played: Rollout) -> dict[str, float | None]:
    """The hit rate of the steps played in each target movement style (after the reaction time, and only
    while the target is in sight of the bot's area: a hit needs sight), None for a style that never played."""
    counted = np.asarray(played.info.counted)
    hits = np.asarray(played.info.hit) & counted
    style = np.asarray(played.info.style)
    rates: dict[str, float | None] = {}
    for index, name in enumerate(STYLES):
        steps = counted & (style == index)
        rates[name] = float(hits[steps].sum() / steps.sum()) if steps.any() else None
    return rates


def _style_scores(policy: Policy, training: Level0Config, batch: int, seed: int) -> dict[str, Any]:
    """`style_hit_rates` of the moving kind at each skill setting."""
    out: dict[str, Any] = {}
    for setting in SETTINGS:
        config = aim_config(exam_config(training, setting, batch))
        kinds = jnp.full(config.batch, KINDS.index("moving"), jnp.int32)
        out[setting] = style_hit_rates(rollout(jax.random.key(seed), config, policy, kinds))
    return out


def setup_counts(seed: int, config: Level0Config, kinds: jax.Array) -> dict[str, float]:
    """How many setups the exam drew again (`rejected`), kept and could not make valid (`unmet`), for the
    episodes `rollout` plays from `seed`."""
    key = jax.random.split(jax.random.key(seed))[0]
    setups = reset_counted(key, config, kinds)[2]
    return level0env.setup_totals(setups)


def range_setup_counts(seed: int, config: Level0Config) -> dict[str, float]:
    """The episodes drawn for each range bucket and those that found no area in it (`range_episodes_drawn_<bucket>`,
    `range_fallbacks_<bucket>`), summed over the target kinds the exam plays."""
    total: dict[str, float] = {}
    for name in KINDS:
        kinds = jnp.full(config.batch, KINDS.index(name), jnp.int32)
        counts = setup_counts(seed, config, kinds)
        for key, value in counts.items():
            if key.startswith(("range_episodes_drawn_", "range_fallbacks_")):
                total[key] = total.get(key, 0.0) + value
    return dict(sorted(total.items()))


def map_fallback_counts(seed: int, config: Level0Config) -> dict[str, float]:
    """`map_fallbacks_<map>_<bucket>` summed over the target kinds the exam plays (`level0env.fallbacks_by_map`)."""
    total: dict[str, float] = {}
    for name in KINDS:
        kinds = jnp.full(config.batch, KINDS.index(name), jnp.int32)
        key = jax.random.split(jax.random.key(seed))[0]
        for k, v in level0env.fallbacks_by_map(reset_counted(key, config, kinds)[2], config).items():
            total[k] = total.get(k, 0.0) + v
    return dict(sorted(total.items()))


def of_kind(played: Rollout, kind: str) -> np.ndarray:
    """Which episodes of `played` have a target of `kind`: a map with no floor high or low enough plays an episode
    asked to be above or below with a target on the bot's level (`with_kinds`)."""
    seen = played.observations
    height = np.asarray(seen.target_position[0] - seen.position[0])[:, 2]
    if kind == "above":
        return height >= VERTICAL_GAP
    if kind == "below":
        return height <= -VERTICAL_GAP
    return np.ones(len(height), np.bool_)


def kind_only(played: Rollout, kind: str) -> Rollout:
    """The episodes of `played` with a target of `kind`; all of them when there is none, so that the scores are
    numbers (a rule on them then has 0 episodes and judges nothing)."""
    chosen = of_kind(played, kind)
    if chosen.all() or not chosen.any():
        return played
    return jax.tree.map(lambda leaf: leaf[:, chosen], played)


def outcome_table(played: Rollout, dt: float, kind: str) -> Table:
    """What came of each episode of `played`, a batch asked to have targets of `kind`, with its range and its kind."""
    return outcomes(played, dt), {**by_range(played), kind: of_kind(played, kind)}


def kind_scores(
    policy: Policy,
    config: Level0Config,
    seed: int,
    kind: str | None = None,
    episodes: list[ranges.RangeEpisode] | None = None,
    *,
    tables: dict[str, Table] | None = None,
) -> dict[str, Any]:
    """`aim_scores` of one kind, or of every kind in turn when `kind` is None (the mean over kinds, the per-map
    fallback counts included). `tables` takes each kind's table of episodes (`outcome_table`)."""
    names = KINDS if kind is None else (kind,)
    each, pooled = [], episodes if episodes is not None else []
    by_map: dict[str, float] = {}
    for name in names:
        kinds = jnp.full(config.batch, KINDS.index(name), jnp.int32)
        played = rollout(jax.random.key(seed), config, policy, kinds)
        setups = reset_counted(jax.random.split(jax.random.key(seed))[0], config, kinds)[2]
        pooled.extend(ranges.from_rollout(played, config.dt, setups.fell))
        if tables is not None:
            tables[name] = outcome_table(played, config.dt, name)
        counted = {"episodes": float(of_kind(played, name).sum())}
        each.append({**aim_scores(kind_only(played, name), config), **level0env.setup_totals(setups), **counted})
        for key, count in level0env.fallbacks_by_map(setups, config).items():
            by_map[key] = by_map.get(key, 0.0) + count
    mean = {key: float(np.mean([e[key] for e in each])) for key in each[0]}
    return {
        **mean,
        **level0env.launcher_rates({k: v for k, v in mean.items() if k.startswith("launcher_")}),
        **{key: count / len(names) for key, count in sorted(by_map.items())},
        **ranges.summarise(pooled, config.steps * config.dt, reach=True),
    }


def _scores(policy: Policy, training: Level0Config, batch: int, seed: int) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for kind in KINDS:
        out[kind] = {s: kind_scores(policy, aim_config(exam_config(training, s, batch)), seed, kind) for s in SETTINGS}
    return out


def _leads(policy: Policy, training: Level0Config, batch: int, seed: int) -> dict[str, float | None]:
    """`lead_angle` of the policy against the moving target at each setting."""
    leads: dict[str, float | None] = {}
    for setting in SETTINGS:
        config = aim_config(exam_config(training, setting, batch))
        kinds = jnp.full(config.batch, KINDS.index("moving"), jnp.int32)
        leads[setting] = lead_angle(rollout_with_views(jax.random.key(seed), config, policy, kinds)[1])
    return leads


def _reaches_goal(policy: dict[str, Any], bench: dict[str, Any]) -> dict[str, bool]:
    """For each kind, whether the policy reaches its goal at least as often as the benchmark in every range
    bucket and setting that has episodes."""
    return {
        k: all(
            policy[k][s][f"reach_rate_{b}"] >= bench[k][s][f"reach_rate_{b}"]
            for s in SETTINGS
            for b in ranges.RANGE_NAMES
            if policy[k][s].get(f"reach_rate_{b}") is not None and bench[k][s].get(f"reach_rate_{b}") is not None
        )
        for k in KINDS
    }


def kill_rules(policy: dict[str, Any], bench: dict[str, Any], kinds: tuple[str, ...]) -> dict[str, Any]:
    """The rules of a target that can die: for each kind, at every setting the time to kill is at most
    `KILL_TIME_MARGIN` above the benchmark's (`kills_fast`) and the damage per round at least `DAMAGE_MARGIN`
    below it (`damage_per_round`). Left out (not failed) when the exam did not measure them."""
    out: dict[str, Any] = {}
    measured = all("time_to_kill" in policy[k][s] and "time_to_kill" in bench[k][s] for k in kinds for s in SETTINGS)
    if measured:
        out["kills_fast"] = {
            k: all(policy[k][s]["time_to_kill"] <= bench[k][s]["time_to_kill"] + KILL_TIME_MARGIN for s in SETTINGS)
            for k in kinds
        }
        out["damage_per_round"] = {
            k: all(
                policy[k][s]["damage_per_round"] >= bench[k][s]["damage_per_round"] - DAMAGE_MARGIN for s in SETTINGS
            )
            for k in kinds
        }
    return out


def _rules(results: dict[str, Any]) -> dict[str, Any]:
    """The pass rules. The hit-rate bar of `near_benchmark` is the higher of the benchmark's hit rate and the
    walker's (`results["walker"]`, when present) at each kind and setting; the other rules use the benchmark."""
    policy, bench, warm = results["policy"], results["benchmark"], results["warm_start"]
    walker = results.get("walker")

    def bar(k: str, s: str) -> float:
        rate: float = bench[k][s]["hit_rate_in_sight"]
        return max(rate, walker[k][s]["hit_rate_in_sight"]) if walker else rate

    near_benchmark = {
        k: all(
            policy[k][s]["hit_rate_in_sight"] >= bar(k, s) - HIT_MARGIN
            and policy[k][s]["time_to_first_hit"] <= bench[k][s]["time_to_first_hit"] + TIME_MARGIN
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
    keeps_route = {
        k: all(policy[k][s]["path_error"] <= bench[k][s]["path_error"] + PATH_MARGIN for s in SETTINGS) for k in KINDS
    }
    return {
        **kill_rules(policy, bench, KINDS),
        "near_benchmark": near_benchmark,
        "beats_warm_start": beats_warm_start,
        "monotone": monotone,
        "reaches_goal": _reaches_goal(policy, bench),
        "keeps_route": keeps_route,
    }


def run(
    policy: Policy,
    *,
    benchmark: Policy,
    warm_start: Policy,
    walker: Policy = scripted_policy,
    training: Level0Config | None = None,
    batch: int = DEFAULT_BATCH,
    seed: int = EXAM_SEED,
) -> dict[str, Any]:
    """Sit `policy` at every kind and skill setting against the frozen `benchmark` and the `warm_start` policy.

    The hit-rate bar is the higher of the `benchmark`'s hit rate in sight and the `walker`'s (the walk-and-fire
    controller, which can hit more than a benchmark that stops to aim). Reach and the other rules use the
    benchmark alone."""
    if batch < 1:
        raise ExamError("batch must be at least 1")
    training = training or Level0Config()
    policy_leads = _leads(policy, training, batch, seed)
    results = {
        "policy": _scores(policy, training, batch, seed),
        "benchmark": _scores(benchmark, training, batch, seed),
        "warm_start": _scores(warm_start, training, batch, seed),
        **({} if walker is benchmark else {"walker": _scores(walker, training, batch, seed)}),
        "style_hit_rates": {
            "policy": _style_scores(policy, training, batch, seed),
            "benchmark": _style_scores(benchmark, training, batch, seed),
        },
        "lead": {
            "policy": policy_leads,
            "benchmark": _leads(benchmark, training, batch, seed),
        },
    }
    rules = _rules(results)
    mixed_lead = policy_leads["mixed"]
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION + HUMAN_LIMITS_VERSION_OFFSET,
        "stage": "level0-2-aim",
        "seed": seed,
        "batch": batch,
        "kinds": list(KINDS),
        "styles": list(STYLES),
        "settings": list(SETTINGS),
        "rules": {"hit_margin": HIT_MARGIN, "time_margin_seconds": TIME_MARGIN, "path_margin_units": PATH_MARGIN},
        "results": results,
        **rules,
        "leads_moving_target": mixed_lead is not None and mixed_lead > 0.0,  # reported, not a pass rule
        "passed": all(all(v.values()) if isinstance(v, dict) else v for v in rules.values()),
    }


def write(report: dict[str, Any], run_dir: Path) -> Path:
    """Write the exam results into the run folder."""
    path = run_dir / RESULTS_NAME
    path.write_bytes(dumps(report))
    return path


__all__ = [
    "KINDS",
    "RESULTS_NAME",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "ViewTrace",
    "aim_config",
    "benchmark",
    "fire_on_target",
    "lead_angle",
    "rollout_with_views",
    "run",
    "style_hit_rates",
    "with_kinds",
    "write",
]
