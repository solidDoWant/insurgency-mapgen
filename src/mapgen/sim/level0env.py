"""The level-0 training environment: short micro-scenarios on micro-maps, with skill knobs sampled per episode.

Each episode puts one learning agent (id 0) and one passive target (id 1) on a micro-map of
`mapgen.sim.micromaps`, or on a region of a stock map (`mapgen.sim.regions`) when the configuration
has `region_sources`: the areas have their own heights, so routes climb stairs and ladders. The agent
has a route, a seeded walk over the map's areas, and is scored on how close it stays to where the route
says it should be at each moment (the route walked at `RUN_SPEED`). The target walks its own seeded
walk with no reversals at `RUN_SPEED` and never shoots. The agent is also scored on hits: a step where
it fires and its view is on the target while the target is in sight. On a micro-map the target is
always in sight; on a region the sight matrix of the region decides. Both bots move and aim through
`mapgen.sim.jaxmotor.motor_step`, so the speed limits and the
aim rules are those of the played rounds.

The level-0 knobs are sampled per episode from the ranges of the stage configuration, and are inputs to
the policy (`Observation.knobs`). They are limits on top of the policy's decisions: reaction time, aim
spread and the turn rate work inside the motor, tracking lag delays what the policy sees of the target
(`Observation.target_seen` and `target_velocity` are the target's position and velocity `tracking_lag`
seconds ago), and decision-timing noise holds the policy's intent back by 0 to `decision_noise` seconds,
drawn at every step (never going back to an older intent). An intent with no view change is held back too:
the motor aims at the target as it was at the decision the noise picked.

An intent may carry a `view_change` (the learned aim: the motor turns the view by it within its limits) or
none (the motor's own aim at the target, as the scripted controller plays). `teacher_view` gives the scripted
aim of an intent as a view change.

The stage teaches movement and aim only. Everything else is absent: the stage's feature switches turn
off respawns, counterattacks, objectives and teammates; the level-0 primitives (pie corner, peek, strafe
and shoot) are taken out of every intent unless the configuration sets `primitives` (the positional stage
 sets it; `mapgen.sim.positionalexam`), and the target never fires unless `Level0Config.target_fires` is set.

`reset(key, config)` and `step(state, action)` work on a batch of episodes; `scripted_policy` is the
scripted level-0 controller with the signature of a policy, `policy(obs, key) -> action`.
"""

from __future__ import annotations

import functools
from collections.abc import (
    Callable,
    Mapping,
)
from typing import (
    Any,
    Final,
    NamedTuple,
)

import jax
import jax.core
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    gunaim,
    hullfield,
    jaxguns,
    level0guns,
    level0loadout,
    level0order,
    level0orderinput,
    rays,
    target_styles,
    viewpunch,
)
from mapgen.sim import (
    sight as sightrule,
)
from mapgen.sim._level0env_fields import (
    _NO_PIERCE,  # noqa: F401
    _OPEN_LINE,  # noqa: F401
    _WALL_USE,  # noqa: F401
    NAV_BUDGET_BYTES,  # noqa: F401
    NAV_BYTES_PER_LINK,  # noqa: F401
    NAV_GROUP,  # noqa: F401
    WEAPON_HALF_WIDTH,  # noqa: F401
    _after_flight,  # noqa: F401
    _after_hits,  # noqa: F401
    _after_slides,  # noqa: F401
    _applied,  # noqa: F401
    _at_doors,  # noqa: F401
    _bad_gun_seconds,  # noqa: F401
    _beside_bots,  # noqa: F401
    _beside_view,  # noqa: F401
    _bipod_in_play,
    _bipod_order,  # noqa: F401
    _bipod_surface,  # noqa: F401
    _body_fits,  # noqa: F401
    _body_stances,  # noqa: F401
    _broken,  # noqa: F401
    _can_fire,  # noqa: F401
    _carried_weights,  # noqa: F401
    _dead,  # noqa: F401
    _drawn_gun_fields,  # noqa: F401
    _drawn_health_fields,  # noqa: F401
    _drawn_mixed_gun_fields,  # noqa: F401
    _episode_hits,  # noqa: F401
    _eyes_of,  # noqa: F401
    _falls,  # noqa: F401
    _flight,  # noqa: F401
    _ground_batch,  # noqa: F401
    _grounded,  # noqa: F401
    _gun_aim_in_play,
    _gun_fields,
    _health_fields,
    _held_back,  # noqa: F401
    _in_air,  # noqa: F401
    _in_order,  # noqa: F401
    _kick_key,  # noqa: F401
    _landed,  # noqa: F401
    _lean_room,  # noqa: F401
    _met,  # noqa: F401
    _mixed_gun_fields,  # noqa: F401
    _Motion,  # noqa: F401
    _motor_phase,  # noqa: F401
    _needless_reload,  # noqa: F401
    _no_flight,  # noqa: F401
    _over,  # noqa: F401
    _pad_slots,  # noqa: F401
    _pellet_slots,  # noqa: F401
    _per_episode,  # noqa: F401
    _pierce_rows,  # noqa: F401
    _recoil_table,  # noqa: F401
    _round_ticks,  # noqa: F401
    _second_draw,
    _sees_along,  # noqa: F401
    _sights_fields,  # noqa: F401
    _sights_in_play,
    _sights_ready,  # noqa: F401
    _slows,  # noqa: F401
    _take_offs,  # noqa: F401
    _target_fire_fields,
    _target_fires,  # noqa: F401
    _target_hits,  # noqa: F401
    _TargetRounds,  # noqa: F401
    _taught,  # noqa: F401
    _teacher_one,  # noqa: F401
    _through,  # noqa: F401
    _through_broken,  # noqa: F401
    _under_order,  # noqa: F401
    _wall_ahead,  # noqa: F401
    _wall_costs,  # noqa: F401
    _walls_along,  # noqa: F401
    _weight_fields,
    _with_bipod,
    _with_crouch,
    _with_gun_and_bar,
    _with_jump,
    _with_lean,
    _with_pellets,  # noqa: F401
    _with_sights,
    _with_switch_history,
    _with_weapon_lowering,
    nav_read_is_grouped,  # noqa: F401
    teacher_view,
    waypoint_reached,  # noqa: F401
    weapon_tables,
)
from mapgen.sim._level0env_observe import (
    EXPOSURE_HEIGHTS,  # noqa: F401
    HEIGHT_TIE,  # noqa: F401
    LINE_DIRECTIONS,
    LINE_RANGE,
    MOUNT_COSINE,  # noqa: F401
    ROUTE_WINDOW,  # noqa: F401
    STEP_HEIGHT,  # noqa: F401
    EpisodeLadders,  # noqa: F401
    HostView,  # noqa: F401
    Knowledge,  # noqa: F401
    MapKnowledge,  # noqa: F401
    Memory,  # noqa: F401
    OwnState,  # noqa: F401
    Perception,  # noqa: F401
    _arc,
    _area_floor,  # noqa: F401
    _area_of,
    _armour_read,  # noqa: F401
    _buffer_high,  # noqa: F401
    _exposure,  # noqa: F401
    _goal_by_range,  # noqa: F401
    _goal_distance,
    _goal_end,  # noqa: F401
    _gun_observation,  # noqa: F401
    _gun_table,
    _health,  # noqa: F401
    _history_length,
    _in_sight,  # noqa: F401
    _known_agents,  # noqa: F401
    _lookahead,  # noqa: F401
    _melee_of,  # noqa: F401
    _next_link,  # noqa: F401
    _observe,
    _past_boards,  # noqa: F401
    _reachable,  # noqa: F401
    _recoil_table_of,
    _remember,
    _reset_one,  # noqa: F401
    _route_ahead_at,  # noqa: F401
    _route_ordered,
    _route_point,
    _route_points,
    _route_window,  # noqa: F401
    _seen_length,
    _short_of_goal,  # noqa: F401
    _sweep,
    _timed_arc,  # noqa: F401
    _walk,  # noqa: F401
    _weapon_draws,
    _with_swing,  # noqa: F401
    _wrap,  # noqa: F401
    area_of,
    climb_ladders,  # noqa: F401
    climb_on_ladders,  # noqa: F401
    draw_program_key,
    episode_centers,  # noqa: F401
    eye_height,  # noqa: F401
    goal_distance,
    grounded,  # noqa: F401
    host_view,  # noqa: F401
    is_crouched,  # noqa: F401
    is_prone,  # noqa: F401
    knob_range_array,
    knowledge,  # noqa: F401
    ladder_face_directions,  # noqa: F401
    ladder_faces,  # noqa: F401
    ladder_seconds,  # noqa: F401
    ladder_steps,  # noqa: F401
    leaned_points,  # noqa: F401
    link_floor_at,  # noqa: F401
    observe,  # noqa: F401
    on_ground,  # noqa: F401
    on_the_ladder,  # noqa: F401
    order_in_force,  # noqa: F401
    ordered_pace,  # noqa: F401
    ordered_switch,  # noqa: F401
    peek_line_point,
    placed,
    practice_reload,
    program_key,  # noqa: F401
    resolved_order,  # noqa: F401
    route_ahead,  # noqa: F401
    route_index,  # noqa: F401
    route_lookahead,  # noqa: F401
    route_points,  # noqa: F401
    seen_from,
    sight_clear,  # noqa: F401
    with_order,  # noqa: F401
)
from mapgen.sim._level0env_step import (
    TURN_SECONDS,  # noqa: F401
    WATCH_SLACK,  # noqa: F401
    _after_bullets,  # noqa: F401
    _after_shots,  # noqa: F401
    _bipod_of_gun,  # noqa: F401
    _carries_out,  # noqa: F401
    _episode_values,
    _follow_up,  # noqa: F401
    _FollowUp,  # noqa: F401
    _hurt_by_place,  # noqa: F401
    _in_triggers,  # noqa: F401
    _jump_punch,  # noqa: F401
    _last_group,  # noqa: F401
    _on_ladder,  # noqa: F401
    _path_paid,  # noqa: F401
    _path_reward,  # noqa: F401
    _picks_up,  # noqa: F401
    _play_step,  # noqa: F401
    _reset_batch,
    _shot_cost,  # noqa: F401
    _speed_back,  # noqa: F401
    _step_batch,
    _step_one,  # noqa: F401
    _target_round,  # noqa: F401
    _time_paid,  # noqa: F401
    _under_water,  # noqa: F401
    _unfired,  # noqa: F401
    ideal_seconds,
    passive_target,  # noqa: F401
    peek_seconds,  # noqa: F401
    view_on_point,  # noqa: F401
    with_empty_second_place,  # noqa: F401
)
from mapgen.sim._level0env_types import (
    _NOTHING_WHEN_OVER,  # noqa: F401
    BIPOD_SHARE,
    BIPOD_STREAM,
    BLOCKED_REACH,  # noqa: F401
    BLOCKED_SLACK,  # noqa: F401
    DEFAULT_KNOB_RANGES,  # noqa: F401
    DEFAULT_RAY_REFRESH,  # noqa: F401
    DEFAULT_RAY_STEP,  # noqa: F401
    DEFAULT_TERRAIN_SHARES,  # noqa: F401
    EASY_GOAL,  # noqa: F401
    EASY_STREAM,
    EPISODE_AXES,
    FIRST_GOAL_SHARES,
    FOLLOW_MID_ROUTE,
    FOLLOW_NONE,
    FOLLOW_ON_ARRIVAL,
    FOLLOW_STREAM,
    GOAL_CANDIDATES,
    GOAL_FRACTION,
    GOAL_ROUTE_SHARE,
    KNOBS,
    LADDER_TRAINING_SHARES,  # noqa: F401
    LATENCY_STREAM,
    LEARNER,
    MIN_ROUTE_SPACING,  # noqa: F401
    MIN_SIGHT_SHARE,  # noqa: F401
    MIN_START_SEPARATION,
    MODE_CHANGE_SHARE,
    MODE_STREAM,
    NEEDLESS_RELOAD_SHARE,  # noqa: F401
    NEEDLESS_RELOAD_WEIGHT,  # noqa: F401
    ORDER_STREAM,
    RANGE_STREAM,
    RAY_STEP,  # noqa: F401
    REACH_RADIUS,  # noqa: F401
    REACHED,  # noqa: F401
    REACHED_WALKING,  # noqa: F401
    RELOAD_STREAM,
    REWARD_TERMS,
    SERVER_STREAM,  # noqa: F401
    SETUP_ATTEMPTS,
    SHARED_FIELDS,  # noqa: F401
    SIGHTS_SHARE,
    SIGHTS_STREAM,
    SKILL_RANGES,
    SKILL_STREAM,
    STYLE_STREAM,
    SWITCH_BACK_SHARE,
    SWITCH_STREAM,
    TACTICAL_RELOAD_BELOW,
    TACTICAL_RELOAD_SHARE,
    TARGET,
    URGENCY_STREAM,
    VERTICAL_GAP,  # noqa: F401
    WEAPON_STREAM,  # noqa: F401
    Level0Config,
    Level0EnvError,
    Level0State,
    Observation,
    StepInfo,
    StepResult,
    episode_leaves,
    level0_input,
    logger,  # noqa: F401
    map_episodes,
    within_reach,
)
from mapgen.sim.curriculum import (
    LEVEL0_STAGE,
    TERRAIN_KINDS,
)
from mapgen.sim.jaxmotor import (
    IntentArrays,
    idle_intents,
    land_rounds,  # noqa: F401
)
from mapgen.sim.level0tables import (
    MapTables,
    map_tables,
)
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.movement import WALK_SPEED
from mapgen.sim.ranges import (
    RANGE_BUCKETS,
    RANGE_NAMES,
    fire_asked,
)
from mapgen.sim.regions import Region

# The fields of `Level0State` that hold a map table, and the `MapTables` field each one is.
TABLE_FIELDS: Final = {
    "centers": "centers",
    "visible": "visible",
    "bounds": "bounds",
    "floors": "floors",
    "links": "links",
    "link_floors": "link_floors",
    "sight": "sight",
    "hull_heights": "hull_heights",
    "sight_solid": "sight_solid",
    "round_heights": "round_heights",
    "round_materials": "round_materials",
    "ladder_ends": "ladder_ends",
    "passage": "passage",
    "breaking": "breaking",
    "water": "water",
    "dark": "dark",
}


def without_tables(state: Level0State) -> Level0State:
    """`state` without its map tables: a compiled reset returns this, so it does not write a copy of every table
    for each batch it draws (`with_tables` puts the shared ones back)."""
    empty: dict[str, Any] = dict.fromkeys(TABLE_FIELDS)
    return state._replace(**empty)


def with_tables(state: Level0State, tables: MapTables) -> Level0State:
    """`state` holding `tables` (the one device copy) in its map table fields."""
    shared: dict[str, Any] = {name: getattr(tables, table) for name, table in TABLE_FIELDS.items()}
    return state._replace(**shared)


def reset(
    key: jax.Array, config: Level0Config, tables: MapTables | None = None, draw_shares: jax.Array | None = None
) -> tuple[Level0State, Observation]:
    """`config.batch` new episodes from `key`: maps of the configured side of the split, routes, targets
    and knobs. With `min_sight_share` set, a setup whose target is rarely in sight is drawn again. A compiled
    caller passes `tables` (`map_tables(config)`) as one of its arguments, and may pass the weapon draw's group
    shares (`draw_shares`, see `reset_counted`)."""
    if isinstance(key, jax.core.Tracer):
        state, obs, _ = reset_counted(key, config, tables=tables, draw_shares=draw_shares)
        return state, obs
    if draw_shares is not None:
        raise Level0EnvError("draw_shares are an argument of a compiled caller's reset only")
    tables = map_tables(config) if tables is None else tables
    state, obs, _ = _compiled_reset(config)(key, tables, knob_range_array(config), weapon_tables(config))
    return with_tables(state, tables), obs


_RESETS: dict[str, Callable[..., tuple[Level0State, Observation, Setups]]] = {}


def reset_setups(key: jax.Array, config: Level0Config) -> Setups:
    """How many setups `reset(key, config)` kept and rejected for each map, from the same compiled program."""
    return _compiled_reset(config)(key, map_tables(config), knob_range_array(config), weapon_tables(config))[2]


class _ConfigArg:
    """Hashable static wrapper around a `Level0Config` for module-level `jax.jit` functions."""

    __slots__ = ("config", "key")

    def __init__(self, config: Level0Config) -> None:
        self.config = config
        self.key = draw_program_key(config)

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
def _jit_draw(
    cfg: _ConfigArg,
    k: jax.Array,
    tables: MapTables,
    ranges: jax.Array,
    weapon: dict[str, Any] | None = None,
) -> tuple[Level0State, Observation, Setups]:
    state, obs, setups = reset_counted(k, cfg.config, tables=tables, knob_ranges=ranges, weapon=weapon)
    return without_tables(state), obs, setups


def _compiled_reset(
    config: Level0Config,
) -> Callable[..., tuple[Level0State, Observation, Setups]]:
    """`reset` for `config` as one compiled program taking the key and the maps' tables and returning the state
    without them (`without_tables`), kept by the config text: called eagerly, the draw dispatches a few hundred
    small programs, each compiled on first use. A new key gives the same episodes as the eager draw. The knob
    ranges (`knob_range_array`) are an argument, so configurations that differ only in them share it. The weapon's
    tables (`weapon_tables`) are one too: another weapon is another entry here, but the same
    program text if its tables have the same sizes."""
    cache_key = draw_program_key(config)
    kept = _RESETS.get(cache_key)
    if kept is not None:
        return kept
    fn = _BoundReset(_jit_draw, _ConfigArg(config))
    _RESETS[cache_key] = fn
    return fn


class Setups(NamedTuple):
    """How many setups were kept and rejected for each map of `Level0Config.maps()`, over all the draws."""

    kept: Any
    rejected: Any
    unmet: Any  # episodes still invalid after the last draw (kept as drawn)
    range_fallbacks: Any  # episodes whose range bucket the map did not hold (the target was drawn from any area)
    separation_redraws: Any  # setups drawn again because the target started within `MIN_START_SEPARATION`
    bucket_episodes: Any = None  # per range bucket (`RANGE_NAMES` order): the episodes drawn for it
    bucket_fallbacks: Any = None  # per range bucket: those of them that found no area in the bucket
    fell: Any = None  # per episode: its range bucket was not held (the episode is not a sample of the bucket)
    map_bucket_fallbacks: Any = None  # maps x range buckets: the fallbacks of each bucket on each map


def fallbacks_by_map(setups: Setups, config: Level0Config) -> dict[str, float]:
    """The range fallbacks of each bucket on each map as `map_fallbacks_<map name>_<bucket>` (the regions of one
    stock map add up), sorted by key; a map with none still appears with zeros. Empty when `setups` does not
    count them by map."""
    if setups.map_bucket_fallbacks is None:
        return {}
    counts = np.asarray(setups.map_bucket_fallbacks)
    out: dict[str, float] = {}
    for index, m in enumerate(config.maps()):
        name = m.map_name if isinstance(m, Region) else f"{m.shape}-{m.size}-{m.seed}"
        for b, bucket in enumerate(RANGE_NAMES):
            key = f"map_fallbacks_{name}_{bucket}"
            out[key] = out.get(key, 0.0) + float(counts[index, b])
    return dict(sorted(out.items()))


def setup_totals(setups: Setups) -> dict[str, float]:
    """The counts of `setups` summed over the maps."""
    per_bucket = {}
    if setups.bucket_episodes is not None:
        for index, name in enumerate(RANGE_NAMES):
            per_bucket[f"range_episodes_drawn_{name}"] = float(setups.bucket_episodes[index])
            per_bucket[f"range_fallbacks_{name}"] = float(setups.bucket_fallbacks[index])
    return {
        **per_bucket,
        "setups_kept": float(np.sum(setups.kept)),
        "setups_rejected": float(np.sum(setups.rejected)),
        "setups_unmet": float(np.sum(setups.unmet)),
        "range_fallbacks": float(np.sum(setups.range_fallbacks)),
        "separation_redraws": float(np.sum(setups.separation_redraws)),
    }


def sight_share(state: Level0State, steps: int | None = None, limit: jax.Array | None = None) -> jax.Array:
    """For each episode, the share of its steps in which the target (walking its route at `RUN_SPEED`, or
    standing) is in sight of the agent walking its route at `RUN_SPEED`: the setup's chance to score a hit."""

    steps = int(state.steps[0]) if steps is None else steps
    moments = jnp.arange(steps, dtype=jnp.float32) * state.dt[0]
    # `steps` may be an upper bound (a program shared by episodes of different lengths): with `limit`, only the
    # first `limit` steps count.
    count = jnp.float32(steps) if limit is None else limit.astype(jnp.float32)
    counted = jnp.arange(steps) < (steps if limit is None else limit)

    def seen(s: Level0State, target_arc: jax.Array, t: jax.Array) -> jax.Array:
        me = _route_point(s.route, s.route_arc, RUN_SPEED * t)
        target = _route_point(s.target_route, target_arc, RUN_SPEED * t)
        return seen_from(s, area_of(s, me), target)

    def share(s: Level0State) -> jax.Array:
        target_arc = _arc(s.target_route)
        seen_at = jax.vmap(lambda t: seen(s, target_arc, t))(moments)
        return (seen_at & counted).sum() / count

    shares: jax.Array = map_episodes(share, state)
    return shares


def route_whole(state: Level0State) -> jax.Array:
    """For each episode, whether its route and the target's route move at every point: a walk that found no
    link out of an area (all removed because the hull cannot pass them, or the hull does not fit there) stays
    there, and the bot could never finish it or stands inside solid space."""

    def moves(route: jax.Array) -> jax.Array:
        return jnp.all(jnp.any(route[:, 1:] != route[:, :-1], axis=-1), axis=-1)

    result: jax.Array = moves(state.route) & (moves(state.target_route) | ~state.has_target)
    return result


def _choose(take: jax.Array, new: Level0State, old: Level0State) -> Level0State:
    """`new` where `take` (one flag per episode) is set, else `old`."""
    return episode_leaves(lambda n, o: jnp.where(take.reshape((-1,) + (1,) * (o.ndim - 1)), n, o), new, old)


def _arrived_at_start(state: Level0State) -> Level0State:
    """`state` with the episodes whose bot starts within reach of its goal (no draw made them valid) marked as
    arrived: they are paid no goal and charged no time, rather than paid a goal for standing still."""
    arrived = within_reach(state.motors.position[:, LEARNER], state.goal)
    if state.follow_up is not None:
        # A first goal within reach gives its follow-up on the first step instead.
        arrived = arrived & (state.follow_up == FOLLOW_NONE)
    if state.turns is not None:
        # A turn order is done at the view it asks for, wherever the bot stands.
        arrived = arrived & ~state.turns
    return state._replace(reached=arrived)


def _own_steps(config: Level0Config, knob_ranges: jax.Array | None) -> jax.Array:
    """The steps of the episodes a reset draws: an argument of the compiled reset (`knob_range_array`), else the
    config's own."""
    if knob_ranges is None or knob_ranges.shape[0] <= len(KNOBS) + 1:
        return jnp.int32(config.steps)
    return knob_ranges[len(KNOBS) + 1, 1].astype(jnp.int32)


def reset_counted(
    key: jax.Array,
    config: Level0Config,
    setup: Callable[[Level0State, jax.Array], Level0State] | None = None,
    valid: Callable[[Level0State], jax.Array] | None = None,
    tables: MapTables | None = None,
    *,
    knob_ranges: jax.Array | None = None,
    draw_shares: jax.Array | None = None,
    weapon: dict[str, Any] | None = None,
) -> tuple[Level0State, Observation, Setups]:
    """`reset`, with the number of setups kept and rejected per map. `tables` are the maps' tables (default:
    `map_tables(config)`); a compiled caller passes them as an argument, so its program holds no copy of them.
    `knob_ranges` (default: `knob_range_array(config)`) likewise, so configurations that differ only in their
    ranges share one program (`program_key`). `draw_shares` replaces the weapon draw's group shares
    (`level0draw.adapted_shares`); a traced argument, so a compiled caller serves every value of them. `weapon`
    (default: `weapon_tables(config)`) likewise.

    `setup` changes each drawn state (an exam's scenario) before it is judged. `valid` says which episodes are
    playable (default: the target is in sight for `config.min_sight_share` of the steps, or all when that is 0).
    A drawn walk that stops short (`route_whole`), whose goal is within reach of its start or whose target starts
    within `MIN_START_SEPARATION` of the bot is never valid; all
    are judged before `setup`.
    An episode whose setup is not valid is drawn again, up to `SETUP_ATTEMPTS` draws; the last draw stays if
    none was valid."""
    maps = len(config.maps())
    tables = map_tables(config) if tables is None else tables
    custom_valid = valid
    if valid is None:

        def valid(s: Level0State) -> jax.Array:
            if config.min_sight_share <= 0.0:
                return jnp.ones(s.step.shape, jnp.bool_)
            return sight_share(s, config.step_bound, _own_steps(config, knob_ranges)) >= config.min_sight_share

    # With no setup to move the bots and the default judge (which reads no ray), the ring is cast once, on the
    # episodes kept, not on every draw.
    defer_ring = setup is None and custom_valid is None and config.rays > 0
    draws = SETUP_ATTEMPTS
    buckets = _buckets(key, config)
    kind_draws = _kind_draws(key, config.batch)
    # The first draw uses `key` itself, so an episode that is valid at once is the one a single draw gives.
    draw_keys = jnp.concatenate([key[None], jax.random.split(key, draws)[1:]])

    def draw_at(attempt: jax.Array) -> tuple[Level0State, jax.Array, jax.Array, jax.Array]:
        """The setups of one draw: the state, the range fallbacks, and which are playable and far enough apart."""
        k = draw_keys[attempt]
        drawn, drawn_fell = _draw(
            k,
            config,
            buckets,
            whole_ring=not defer_ring,
            tables=tables,
            kind_draws=kind_draws,
            knob_ranges=knob_ranges,
            draw_shares=draw_shares,
            weapon=weapon,
            launcher_key=_launcher_key(key),
        )
        # The route check judges the drawn walk: a setup may hold a bot or target still on purpose.
        walks = route_whole(drawn) & ~within_reach(drawn.route[:, 0], drawn.goal)
        apart = _apart(drawn)
        walks = walks & apart
        # Every episode carries the placement fields with `orders`, set up or not, so stages stack in one batch.
        drawn = _with_placed_defaults(drawn, config, k)
        drawn = drawn if setup is None else setup(drawn, jax.random.fold_in(k, 1))
        drawn, busy = _ordered_setup(drawn, config, k)
        return drawn, drawn_fell, valid(drawn) & walks & busy, apart

    def more(carry: tuple[Any, ...]) -> jax.Array:
        attempt, _, _, ok, *_ = carry
        more_draws: jax.Array = (attempt < draws) & ~ok.all()
        return more_draws

    def advance(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        attempt, state, fell, ok, kept, rejected, near = carry
        drawn, drawn_fell, good, apart = draw_at(attempt)
        pending = ~ok
        take = pending & ((attempt == 0) | (attempt == draws - 1) | good)
        state = _choose(take, without_tables(drawn), state)
        fell = jnp.where(take, drawn_fell, fell)
        kept = kept.at[drawn.map_id].add((pending & good).astype(jnp.int32))
        rejected = rejected.at[drawn.map_id].add((pending & ~good).astype(jnp.int32))
        near = near.at[drawn.map_id].add((pending & ~apart).astype(jnp.int32))
        return attempt + 1, state, fell, ok | good, kept, rejected, near

    # One loop body serves every draw, the first too, so the compiled program holds the code and buffers of one draw.
    # It stops at the first draw that made every episode valid: the draws after it would take nothing.
    shapes = jax.eval_shape(draw_at, jnp.int32(0))
    empty = (without_tables(shapes[0]), *shapes[1:3])
    state, fell, ok = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), empty)
    count = jnp.zeros(maps, jnp.int32)
    start = (jnp.int32(0), state, fell, ok, count, count, count)
    _, state, fell, ok, kept, rejected, near = jax.lax.while_loop(more, advance, start)
    state = with_tables(state, tables)
    if defer_ring:
        state = jax.vmap(lambda e: _sweep(e, True), in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)(state)
    # A bot that starts within reach of its goal (an episode no draw made valid) has already arrived: it is paid no
    # goal and charged no time, rather than paid a goal for standing still.
    unmet = jnp.zeros(maps, jnp.int32).at[state.map_id].add((~ok).astype(jnp.int32))
    fallbacks = jnp.zeros(maps, jnp.int32).at[state.map_id].add(fell.astype(jnp.int32))
    drawn_for = jnp.stack([(buckets == i).sum() for i in range(len(RANGE_NAMES))])
    fell_for = jnp.stack([((buckets == i) & fell).sum() for i in range(len(RANGE_NAMES))])
    by_map = jnp.zeros((maps, len(RANGE_NAMES)), jnp.int32)
    for i in range(len(RANGE_NAMES)):
        by_map = by_map.at[state.map_id, i].add(((buckets == i) & fell).astype(jnp.int32))
    return (
        _arrived_at_start(state),
        map_episodes(_observe, state),
        Setups(kept, rejected, unmet, fallbacks, near, drawn_for, fell_for, fell, by_map),
    )


def _ordered_setup(drawn: Level0State, config: Level0Config, key: jax.Array) -> tuple[Level0State, jax.Array]:
    """The drawn setups with their orders, and which of them leave the bot something to do. The order moves the goal to
    where its gait reaches: on a route that turns back, or at a crawl, that can be within reach of the start."""
    there = _arrived_at_start(drawn).reached
    drawn = with_orders(drawn, config, key)
    return drawn, there | ~_arrived_at_start(drawn).reached


def unmet_range_shares(config: Level0Config) -> list[str]:
    """The range buckets with a share above 0 that no map of `config` can serve: no area is that far from
    another area (at least `MIN_START_SEPARATION` away), so every episode drawn for it would fall back."""
    reach = np.zeros(len(RANGE_NAMES), np.bool_)
    for m in config.maps():
        centers = np.asarray(m.centers, np.float64)
        away = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
        away = away[away >= MIN_START_SEPARATION]
        for i, (_, low, high) in enumerate(RANGE_BUCKETS):
            reach[i] |= bool(((away >= low) & (away < high)).any())
    return [n for i, n in enumerate(RANGE_NAMES) if config.range_shares.get(n, 0.0) > 0.0 and not reach[i]]


def _apart(state: Level0State) -> jax.Array:
    """For each episode, whether the target starts at least `MIN_START_SEPARATION` from the bot (always true
    without a target)."""
    gap = jnp.linalg.norm(state.target_route[:, 0, :2] - state.route[:, 0, :2], axis=-1)
    apart: jax.Array = (gap >= MIN_START_SEPARATION) | ~state.has_target
    return apart


def _buckets(key: jax.Array, config: Level0Config) -> jax.Array:
    """The range bucket index of each episode (-1: no range rule), drawn from `key` alone so that an episode
    keeps its bucket when its setup is drawn again."""
    shares = jnp.asarray([config.range_shares.get(name, 0.0) for name in RANGE_NAMES], jnp.float32)
    u = jax.random.uniform(jax.random.fold_in(key, RANGE_STREAM), (config.batch,))
    below = u[:, None] < jnp.cumsum(shares)[None, :]
    return jnp.where(below.any(axis=1), jnp.argmax(below, axis=1), -1).astype(jnp.int32)


def _kind_draws(key: jax.Array, batch: int) -> jax.Array:
    """The uniform draw of each episode that picks its terrain kind, from `key` alone: the draw a first setup of the
    episode makes, kept when the setup is drawn again (a rejected ladder setup stays a ladder setup)."""
    keys = jax.random.split(key, batch)
    return jax.vmap(lambda k: jax.random.uniform(jax.random.split(jax.random.fold_in(k, 1))[0], ()))(keys)


def _launcher_key(key: jax.Array) -> jax.Array:
    """The key that picks the launchers of a batch from its `key`: the one a first draw makes itself. An episode keeps
    its launcher, or its gun, when its setup is drawn again. A rule that refuses the setups of one more often would
    otherwise change `launcher_share`."""
    return jax.random.split(jax.random.fold_in(key, 9))[0]


def _draw(
    key: jax.Array,
    config: Level0Config,
    buckets: jax.Array,
    whole_ring: bool = True,
    tables: MapTables | None = None,
    *,
    kind_draws: jax.Array | None = None,
    knob_ranges: jax.Array | None = None,
    draw_shares: jax.Array | None = None,
    weapon: dict[str, Any] | None = None,
    launcher_key: jax.Array | None = None,
) -> tuple[Level0State, jax.Array]:
    """`config.batch` new episodes from `key` with the range bucket of each, and which of them found no area in
    their bucket. No validity rule. Without `whole_ring` the ring is left empty for the caller to cast. `tables`
    are the maps' tables (default: `map_tables(config)`), `weapon` the weapon's (default: `weapon_tables(config)`).
    `launcher_key` picks the episodes of a launcher mix that play a launcher, and which one (default: from `key`)."""
    t = map_tables(config) if tables is None else tables
    centers, neighbors, counts, visible, bounds, sight = t.centers, t.links, t.counts, t.visible, t.bounds, t.sight
    half_width, terrain, floors, link_floors = t.half_width, t.terrain, t.floors, t.link_floors
    hull_heights, hull_origin, has_hull = t.hull_heights, t.hull_origin, t.has_hull
    shares = jnp.asarray([config.terrain_shares.get(k, 0.0) for k in TERRAIN_KINDS], jnp.float32)
    ranges = knob_range_array(config) if knob_ranges is None else knob_ranges
    if ranges.shape[0] <= len(KNOBS) and config.urgency and config.urgency_value is not None:
        raise Level0EnvError("the knob ranges lack the urgency row: pass `knob_range_array(config)`")
    fixed_urgency = ranges[len(KNOBS), 0] if ranges.shape[0] > len(KNOBS) else None
    exam_row, exam_goal, exam_group = (
        (ranges[len(KNOBS) + 1], ranges[len(KNOBS) + 2, 0], ranges[len(KNOBS) + 2, 1])
        if ranges.shape[0] > len(KNOBS) + 2
        else (None, None, None)
    )
    strengths = ranges[len(KNOBS) + 3] if ranges.shape[0] > len(KNOBS) + 3 else jnp.asarray(config.low_light_strength)
    skill_rows = (
        ranges[len(KNOBS) + 4 :]
        if ranges.shape[0] > len(KNOBS) + 4
        else jnp.asarray([config.skill_range(name) for name in SKILL_RANGES], jnp.float32)
    )
    ranges = ranges[: len(KNOBS)]
    point_count, history = _route_points(config), _history_length(config)
    seen = _seen_length(config)

    keys = jax.random.split(key, config.batch)
    (
        k_next,
        map_id,
        motors,
        route,
        arc,
        target_route,
        noise,
        past,
        _,
        episode_count,
        fell_back,
        episode_steps,
    ) = _reset_batch(
        keys,
        buckets,
        jnp.asarray([(low, high) for _, low, high in RANGE_BUCKETS], jnp.float32),
        centers,
        t.routes,
        counts,
        ranges,
        jnp.float32(config.turn_rate),
        point_count,
        history,
        jnp.bool_(config.vertical_targets),
        terrain,
        shares,
        t.edge_table,
        t.edge_counts,
        jnp.float32(RUN_SPEED * config.dt * GOAL_ROUTE_SHARE),
        jnp.int32(config.steps) if exam_row is None else exam_row[1].astype(jnp.int32),
        GOAL_CANDIDATES if config.goal_ranges else 1,
        t.ladder_ends,
        config.dt if config.ladder_training else 0.0,
        _kind_draws(key, config.batch) if kind_draws is None else kind_draws,
    )
    batch = config.batch
    # The learner's other knobs have a stream of their own, so they leave the draws above as they were.
    share = jax.random.uniform(jax.random.fold_in(key, SKILL_STREAM), (batch, len(SKILL_RANGES)))
    drawn_skill = skill_rows[:, 0] + share * (skill_rows[:, 1] - skill_rows[:, 0])
    skill = {name: drawn_skill[:, column] for column, name in enumerate(SKILL_RANGES)}
    motors = motors._replace(turn_rate=motors.turn_rate.at[:, LEARNER].set(skill.pop("turn_rate")))
    styles, timing = target_styles.draw(jax.random.fold_in(key, STYLE_STREAM), batch)
    if not config.with_target:
        # The draws above stay as they are, so the learner's episode is the same with or without a target.
        parked = motors.position[:, LEARNER]
        motors = motors._replace(position=motors.position.at[:, TARGET].set(parked))
        target_route = jnp.broadcast_to(parked[:, None], target_route.shape)
    second = _second_draw(config, key)
    guns = _gun_fields(
        config,
        jax.random.fold_in(key, 9),
        drawn := _weapon_draws(config, key, exam_row, draw_shares, exam_group),
        weapon=weapon,
        second=second,
        launcher_key=launcher_key,
    )
    state = Level0State(
        key=k_next,
        step=jnp.zeros(batch, jnp.int32),
        time=jnp.zeros(batch, jnp.float32),
        steps=episode_steps,
        dt=jnp.full(batch, config.dt, jnp.float32),
        weights=jnp.tile(
            jnp.asarray([config.reward_weights.get(t, 0.0) for t in REWARD_TERMS], jnp.float32), (batch, 1)
        ),
        goal=jax.vmap(_route_point)(
            route,
            arc,
            episode_steps.astype(jnp.float32) * jnp.float32(RUN_SPEED * config.dt * GOAL_FRACTION)
            if config.goal_ranges
            else jnp.full(batch, _goal_distance(config) if exam_goal is None else exam_goal, jnp.float32),
        ),
        reached=jnp.zeros(batch, jnp.bool_),
        ends_at_goal=jnp.full(batch, config.end_at_goal and config.reward_weights.get("goal", 0.0) > 0.0, jnp.bool_),
        primitives=jnp.full(batch, config.primitives, jnp.bool_),
        slides=jnp.full(batch, config.stage.features.slide, jnp.bool_),
        wall_reach=jnp.full(batch, config.weapon_reach, jnp.float32) if config.weapon_lowering else None,
        map_id=map_id,
        motors=_with_sights(
            _with_bipod(
                _with_crouch(
                    _with_lean(
                        _with_weapon_lowering(
                            _with_jump(_with_gun_and_bar(motors, config, drawn), config.jumping),
                            config.weapon_lowering,
                        ),
                        config.lean,
                    ),
                    config.crouch or config.orders,
                ),
                _bipod_in_play(config),
            ),
            _sights_in_play(config),
        )._replace(gun=gunaim.initial(motors.yaw.shape) if _gun_aim_in_play(config) else None),
        route=route,
        route_arc=arc,
        progress=jnp.zeros(batch, jnp.int32),
        target_route=target_route,
        target_next=jnp.zeros(batch, jnp.int32),
        decision_noise=noise,
        habits=skill,
        history=_with_switch_history(
            past._replace(
                lean=jnp.zeros(past.fire.shape, jnp.int32) if config.lean else None,
                use=jnp.zeros(past.fire.shape, jnp.bool_) if config.orders else None,
            ),
            config,
        ),
        lag=jnp.zeros(batch, jnp.int32),
        centers=centers,
        area_count=episode_count,
        visible=visible,
        bounds=bounds,
        floors=floors,
        links=neighbors,
        link_floors=link_floors,
        half_width=half_width[map_id],
        sight=sight,
        seen_times=jnp.full((batch, seen), jnp.nan, jnp.float32),
        seen_points=jnp.repeat(motors.position[:, TARGET][:, None], seen, axis=1),
        velocity=jnp.zeros((batch, 3), jnp.float32),
        view_rate=jnp.zeros((batch, 2), jnp.float32),
        target_styles=styles,
        style_timing=timing,
        hull_heights=hull_heights,
        round_heights=t.round_heights,
        round_origin=None if t.round_origin is None else t.round_origin[map_id],
        round_materials=t.round_materials,
        round_clear=None if t.round_clear is None else t.round_clear[map_id],
        hull_origin=hull_origin[map_id],
        sight_solid=t.sight_solid,
        sight_origin=t.sight_origin[map_id],
        has_hull=has_hull[map_id],
        has_target=jnp.full(batch, config.with_target, jnp.bool_),
        ray_dist=jnp.zeros((batch, config.rays), jnp.float32),
        ray_floor=jnp.zeros((batch, config.rays), jnp.float32),
        ray_low=jnp.zeros((batch, config.rays), jnp.float32),
        ray_refresh=jnp.full(batch, config.ray_refresh, jnp.int32),
        ray_stride=rays.stride(config.rays, config.ray_refresh),
        ray_reach=rays.reach_samples(config.ray_step),
        ray_heights=rays.stance_heights(config.ray_crouch),
        **guns,
        **_health_fields(
            config, jax.random.fold_in(key, 10), drawn, guns.get("launcher_kind"), weapon=weapon, second=second
        ),
        **_target_fire_fields(config, drawn),
        **(
            {"own_armour_class": level0loadout.draw(jax.random.fold_in(key, 12), batch, 1)[1]}
            if config.own_armour
            else {}
        ),
        **_weight_fields(config, batch, drawn),
        **_climb_fields(config, t),
        **_trigger_fields(config, t),
        urgency=_episode_urgency(config, key, batch, fixed_urgency),
        bot_collision=jnp.ones(batch, jnp.bool_) if config.bot_collision else None,
        fall_speed=jnp.zeros((batch, 2), jnp.float32) if config.falling else None,
        **_low_light_fields(config, t, k_next, strengths, skill["poor_light"]),
        passage=t.passage,
        doors_open=None
        if t.passage is None
        else jnp.full((batch, t.passage.gates.opens.shape[1]), -jnp.inf, jnp.float32),
        breaking=t.breaking,
        breaking_taken=None if t.breaking is None else jnp.zeros((batch, t.breaking.health.shape[1]), jnp.float32),
        fall_lost=jnp.zeros((batch, 2), jnp.float32) if config.falling else None,
        play_values=_episode_values(config, k_next),
        under_water=jnp.zeros((batch, 2), jnp.float32) if config.falling else None,
        view_punch=viewpunch.initial((batch,)) if config.falling else None,
        bot_scale=jnp.full(batch, config.skills.bot_scale, jnp.float32) if config.falling else None,
        picked=jnp.zeros(batch, jnp.bool_) if config.orders else None,
        pickup_search=jnp.full(batch, config.pickup_search, jnp.float32) if config.orders else None,
        path_paid=jnp.zeros(batch, jnp.float32),
    )
    if state.hit_model is not None or state.target_hit_model is not None:
        state = state._replace(slowed=jnp.ones((batch, 2), jnp.float32))
    result: Level0State = jax.vmap(
        lambda s: _remember(s, None, True if whole_ring else None), in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES
    )(state)
    return result, fell_back


def _low_light_fields(
    config: Level0Config, tables: MapTables, keys: jax.Array, strengths: jax.Array, poor_light: jax.Array
) -> dict[str, Any]:
    """The fields of low light for the episodes of `keys`, with a strength for each from the range `strengths`.
    `poor_light` is the learner's habit, a factor on its chance to miss a target in the dark."""
    if config.low_light is None or tables.dark is None:
        return {}
    look = jax.vmap(lambda k: jax.random.fold_in(k, sightrule.LOW_LIGHT_SEED))(keys)
    strength = strengths[0] + jax.vmap(jax.random.uniform)(look) * (strengths[1] - strengths[0])
    return {
        "dark": tables.dark,
        "miss_dark": strength * jnp.minimum(config.low_light.miss_dark * poor_light, 1.0),
        "look_key": look,
    }


def _episode_urgency(config: Level0Config, key: jax.Array, batch: int, fixed: Any = None) -> Any:
    """Each episode's urgency: none without the switch, the fixed value when the config has one, else a draw."""
    if not config.urgency:
        return None
    if config.urgency_value is not None:
        return jnp.full((batch,), config.urgency_value if fixed is None else fixed, jnp.float32)
    return jax.random.uniform(jax.random.fold_in(key, URGENCY_STREAM), (batch,), jnp.float32)


def _placed(state: Level0State, config: Level0Config) -> level0orderinput.Placed:
    """What the order sampler reads of the placed episodes of `state` (a batch)."""
    centers = state.centers[state.map_id]
    target = state.motors.position[:, TARGET]
    area = jax.vmap(_area_of)(centers, state.area_count, target)
    obs = map_episodes(lambda one: _observe(one, False), state) if config.order_stage == "positional" else None
    position = state.motors.position[:, LEARNER]
    batch = position.shape[0]
    if obs is None:
        waypoint = state.goal
        corner, side = jnp.zeros(batch, jnp.bool_), jnp.ones(batch, jnp.float32)
    else:
        waypoint = obs.waypoint
        corner, side = state.placed_corner, state.placed_side  # drawn by the scenario setup
    if state.gun is None:
        loadable, by_round = jnp.zeros(batch, jnp.bool_), jnp.zeros(batch, jnp.bool_)
    else:
        if state.drawn_gun_table is None:
            capacity = jaxguns.capacity(state.gun_table)[state.gun["kit"][:, 0]]
            spare = jax.vmap(lambda g: level0guns.observe(state.gun_table, g)[2])(state.gun)
            by_round = state.gun_table.by_round[state.gun["kit"][:, 0]]
        else:
            drawn = state.drawn_gun_table
            capacity, by_round = jaxguns.capacity(drawn)[:, 0], drawn.by_round[:, 0]
            spare = jax.vmap(lambda t, g: level0guns.observe(t, g)[2])(drawn, state.gun)
        loadable = (state.gun["estimate"][:, 0] < capacity) & (spare > 0)
    return level0orderinput.Placed(
        position=position,
        goal=state.goal,
        waypoint=waypoint,
        aim_point=centers[jnp.arange(batch), area],
        throw_area=area,
        corner=corner,
        side=side,
        can_load=loadable,
        round_by_round=by_round,
        yaw=state.motors.yaw[:, LEARNER],
        easy=state.easy,
    )


def _with_placed_defaults(state: Level0State, config: Level0Config, key: jax.Array) -> Level0State:
    """With `orders`, `state` marked as a peek on side +1 until a scenario setup draws its own kind and side."""
    if not config.orders:
        return state
    return state._replace(
        placed_corner=jnp.zeros(config.batch, jnp.bool_),
        placed_side=jnp.ones(config.batch, jnp.float32),
        easy=easy_episodes(state, config, key),
        turns=jnp.zeros(config.batch, jnp.bool_),
        disobeyed=jnp.zeros(config.batch, jnp.bool_),
        watched=jnp.zeros(config.batch, jnp.float32),
        carried_out=jnp.zeros(config.batch, jnp.bool_),
    )


def _ordered_now(state: Level0State) -> Any:
    """The orders of a batch issued again from where each learner stands now (`_route_ordered`)."""
    return jax.vmap(
        lambda ep: _route_ordered(ep, ep.progress, ep.route_at, ep.motors.position[LEARNER]), in_axes=(EPISODE_AXES,)
    )(state)


def easy_episodes(state: Level0State, config: Level0Config, key: jax.Array) -> jax.Array:
    """Which episodes start easy (`Level0Config.easy_share`), drawn from `key` alone."""
    drawn = jax.random.uniform(jax.random.fold_in(key, EASY_STREAM), (state.step.shape[0],))
    easy: jax.Array = drawn < config.easy_share
    return easy


def with_orders(state: Level0State, config: Level0Config, key: jax.Array) -> Level0State:
    """`state` with each episode's order from the sampler of the config's stage, drawn from the placed bots, target
    and route: after an exam has moved them. Without `config.orders` the state is returned as it is."""
    if not config.orders:
        return state
    keys = jax.random.split(jax.random.fold_in(key, ORDER_STREAM), state.step.shape[0])
    aims = jnp.zeros(state.step.shape[0], jnp.bool_)
    if _sights_in_play(config) and config.order_stage != "movement":
        aims = jax.random.uniform(jax.random.fold_in(key, SIGHTS_STREAM), aims.shape) < SIGHTS_SHARE
        first = jax.vmap(_recoil_table_of, in_axes=(EPISODE_AXES,))(state)
        aims = aims & jnp.asarray(first.has_sights, jnp.bool_)

    def ordered(state: Level0State) -> Any:
        order = level0orderinput.sample_orders(config.order_stage, keys, _placed(state, config))
        # A sprint keeps the sights down.
        sprints = level0orderinput.speed_class(order.speed) == len(level0orderinput.SPEEDS)
        return order._replace(sights=aims & ~sprints) if _sights_in_play(config) else order

    order = ordered(state)
    # The goal lies where the ordered gait reaches in the episode (a walk's is nearer than a run's), and the order
    # that moves to the goal is drawn again for it: the draws are the same, so the speed and stance do not change.
    state = state._replace(order=order, allow_reload_sprint=jnp.full(state.step.shape[0], config.allow_reload_sprint))
    state = state._replace(goal=jax.vmap(_route_point)(state.route, state.route_arc, goal_distance(state)))
    order = ordered(state)
    if _bipod_in_play(config):
        asked = jax.random.uniform(jax.random.fold_in(key, BIPOD_STREAM), (state.step.shape[0],)) < BIPOD_SHARE
        fires = config.order_stage != "movement"
        own = jax.vmap(_recoil_table_of, in_axes=(EPISODE_AXES,))(state)
        order = order._replace(bipod=asked & fires & jnp.asarray(own.has_bipod, jnp.bool_))
    # An order to walk a route points at its next area, as level 1's do, not at the far goal: the bot sees the order and
    # no route, and walks straight to its move point, so a far goal behind a wall would leave it no way round. Arrival
    # and time are still graded at the goal.
    follows = jnp.full(state.step.shape[0], config.order_stage in {"movement", "aim", "move-and-shoot"})
    turns = jnp.full(state.step.shape[0], config.order_stage == "turn")
    state = state._replace(order=order, route_order=follows, turns=turns)
    state = _with_follow_ups(state, config, jax.random.fold_in(key, FOLLOW_STREAM))
    drawn = jax.random.uniform(jax.random.fold_in(key, RELOAD_STREAM), (state.step.shape[0],))
    below = jnp.where(drawn < TACTICAL_RELOAD_SHARE, TACTICAL_RELOAD_BELOW, 0.0).astype(jnp.float32)
    state = state._replace(tactical_reload_below=below)
    if state.gun is not None:
        there = jax.random.uniform(jax.random.fold_in(key, MODE_STREAM), (state.step.shape[0],)) >= MODE_CHANGE_SHARE
        asked = jax.vmap(_asked_mode, in_axes=(EPISODE_AXES,))(state)
        mode = jnp.where(there[:, None], asked, state.gun["fire_mode"])
        state = state._replace(gun={**state.gun, "fire_mode": mode})
    if state.guns_ammo is not None:
        state = state._replace(switch_times=_switch_times(state, jax.random.fold_in(key, SWITCH_STREAM)))
    order = _ordered_now(state)
    # The bot has its first order when the episode starts; only the changes after it are on their way.
    waits = jax.random.uniform(jax.random.fold_in(key, LATENCY_STREAM), (state.step.shape[0],))
    return state._replace(order=order, order_before=order, order_late=waits * state.dt < config.order_latency)


def _asked_mode(state: Level0State) -> Any:
    """The fire mode that the order of one episode asks for, of the gun in hand."""
    assert state.gun is not None
    return jaxguns.ordered_mode(
        jaxguns.agent_tables(_gun_table(state), state.gun["kit"]), *level0order.fire_flags(state.order.fire_mode)
    )


def _switch_times(state: Level0State, key: jax.Array) -> Any:
    """When each episode's order asks for the other gun (batch x 2): once at a uniform time of the first half, and in
    half of the episodes once more in the second half. Infinite for a bot with one gun and for a second switch that does
    not come."""
    batch = state.step.shape[0]
    k_first, k_second, k_back = jax.random.split(key, 3)
    # Whole steps, so that each time is the start of a step.
    half = state.steps // 2
    first = jnp.floor(jax.random.uniform(k_first, (batch,)) * half)
    second = half + jnp.floor(jax.random.uniform(k_second, (batch,)) * half)
    back = jax.random.uniform(k_back, (batch,)) < SWITCH_BACK_SHARE
    steps = jnp.stack([first, jnp.where(back, second, jnp.inf)], axis=1)
    carried = state.gun["list_kit"][:, 0, 1] >= 0
    return jnp.where(carried[:, None], steps * state.dt[:, None], jnp.inf).astype(jnp.float32)


def _with_follow_ups(state: Level0State, config: Level0Config, key: jax.Array) -> Level0State:
    """`state` with each episode's follow-up order drawn (`Level0Config.follow_up_share`, movement orders only): half
    the share on arrival and half mid-route. An episode with one has its first goal at a drawn share
    (`FIRST_GOAL_SHARES`) of the usual goal distance, and the follow-up goal at the usual goal. A mid-route follow-up
    is given at a uniform time within the first leg's `ideal_seconds`."""
    batch = state.step.shape[0]
    total = goal_distance(state)
    share = config.follow_up_share if config.order_stage == "movement" else 0.0
    k_kind, k_share, k_time = jax.random.split(key, 3)
    u = jax.random.uniform(k_kind, (batch,))
    kind = jnp.where(u < share / 2.0, FOLLOW_ON_ARRIVAL, jnp.where(u < share, FOLLOW_MID_ROUTE, FOLLOW_NONE)).astype(
        jnp.int32
    )
    low, high = FIRST_GOAL_SHARES
    first = jnp.where(
        kind != FOLLOW_NONE, total * jax.random.uniform(k_share, (batch,), minval=low, maxval=high), total
    )
    state = state._replace(
        follow_up=kind,
        follow_goal=state.goal,
        goal=jax.vmap(_route_point)(state.route, state.route_arc, first),
        leg_start=jnp.zeros(batch, jnp.float32),
        leg_distance=jnp.where(kind != FOLLOW_NONE, first, jnp.nan).astype(jnp.float32),
    )
    return state._replace(follow_time=jax.random.uniform(k_time, (batch,)) * ideal_seconds(state))


def _trigger_fields(config: Level0Config, tables: MapTables) -> dict[str, Any]:
    """The triggers that hurt, for a new batch in which nobody has touched one yet."""
    if not config.falling or tables.hurts is None:
        return {}
    count = tables.hurts[2].shape[1]
    touched = jnp.zeros((config.batch, 2, count), jnp.bool_)
    return {"hurts": tables.hurts, "hurting": (jnp.zeros((config.batch, count), jnp.int32), touched, touched)}


def _climb_fields(config: Level0Config, tables: MapTables) -> dict[str, Any]:
    """The ladder fields of a new batch: only the shared ladder table without `ladder_training`, else also no bot
    on a ladder, and each learner at the route's start. With `orders` the learner's place on the route is kept
    without ladders too: a movement order's move point is searched from it (`_route_ordered`)."""
    if not config.ladder_training:
        start = {"route_at": jnp.zeros(config.batch, jnp.int32)} if config.orders else {}
        return {"ladder_ends": tables.ladder_ends, "water": tables.water, **start}
    return {
        "ladder_ends": tables.ladder_ends,
        "water": tables.water,
        "climb_link": jnp.full((config.batch, 2), -1, jnp.int32),
        "climb_time": jnp.zeros((config.batch, 2), jnp.int32),
        "route_at": jnp.zeros(config.batch, jnp.int32),
    }


def step(state: Level0State, action: IntentArrays) -> StepResult:
    """Play one step of every episode with the policy's intents `action` (leading batch axis)."""
    result: StepResult = _step_batch(state, action)
    return result


Policy = Callable[[Observation, jax.Array], IntentArrays]


def scripted_policy(obs: Observation, key: jax.Array) -> IntentArrays:
    """The scripted level-0 controller: walk to the route's next waypoint, aim at the target and keep
    firing. The gun model limits the rounds; the motor turns the view back from each kick."""
    batch = obs.time.shape[0]
    return idle_intents(batch)._replace(
        has_move_point=jnp.ones(batch, jnp.bool_),
        move_point=obs.waypoint,
        aim_at=jnp.full(batch, TARGET, jnp.int32),
        fire=jnp.ones(batch, jnp.bool_),
        # It reloads only when its order says so (level 1 decides when).
        reload=scripted_reload(obs),
    )


def scripted_reload(obs: Observation) -> jax.Array:
    """The scripted bot's reload request: its order's reload (after the conflict rows), never one of its own, as level
    0 reloads only when level 1 orders it. False without an order."""
    if obs.order is None:
        return jnp.zeros(obs.time.shape[0], jnp.bool_)
    return jnp.asarray(obs.order.reload, jnp.bool_)


def walking_policy(obs: Observation, key: jax.Array) -> IntentArrays:
    """The scripted controller of the movement stage: walk to the route's next waypoint (with orders, the order's
    move point: the scripted bot and the learner follow the same orders) and look nowhere in
    particular, so a target on the map never pulls the view and nothing is fired."""
    intents = scripted_policy(obs, key)._replace(
        aim_at=jnp.full(obs.time.shape[0], -1, jnp.int32), fire=jnp.zeros(obs.time.shape[0], jnp.bool_)
    )
    return intents if obs.order is None else intents._replace(move_point=obs.order.move_point)


# The policies that hold no state and close over nothing, so `rollout` can compile them into one scan (a policy
# built per call, such as a trained network's, would compile again on every call).
_SCANNABLE_POLICIES: Final[set[Any]] = {scripted_policy, walking_policy}


def scannable(policy: Policy) -> Policy:
    """Marks a module's own `policy` as one that `rollout` may compile into its scan."""
    _SCANNABLE_POLICIES.add(policy)
    return policy


class Rollout(NamedTuple):
    """Every step of a batch of episodes: leading axes steps, then batch."""

    observations: Observation
    actions: IntentArrays
    rewards: Any
    info: StepInfo
    # Each episode's own step limit (None: every episode runs the whole rollout).
    lengths: Any = None
    # Each episode's goal point (batch x 3, Hammer units), for a rollout that knows it (None: not recorded).
    goal: Any = None
    # How many ticks of full-speed walking along the route the goal lies at (batch; fractional).
    goal_tick: Any = None


def rollout(key: jax.Array, config: Level0Config, policy: Policy) -> Rollout:
    """Play `config.batch` whole episodes with `policy`. The observations are those the actions saw."""
    k_reset, k_policy = jax.random.split(key)
    state, obs = reset(k_reset, config)
    # An episode with a follow-up order ends at the follow-up's goal, the usual goal along the route.
    lengths, goal = state.steps, state.goal if state.follow_goal is None else state.follow_goal
    goal_tick = (
        lengths.astype(jnp.float32) * jnp.float32(GOAL_FRACTION)
        if config.goal_ranges or config.orders  # with orders the goal lies 0.8 of the episode at the ordered pace
        else jnp.full(lengths.shape, _goal_distance(config) / (RUN_SPEED * config.dt), jnp.float32)
    )
    # Scan to the bound the programs are sized for, then keep the episode's own steps: the first `config.steps` of a
    # longer scan are those of a scan of exactly that length (a split of keys keeps its first keys), so every
    # held-out weapon and class shares one compiled scan.
    keys = jax.random.split(k_policy, config.step_bound)
    if policy in _SCANNABLE_POLICIES:
        observations, actions, rewards, infos = _scan_steps(policy, state, obs, keys)
        if config.step_bound != config.steps:
            observations, actions, rewards, infos = jax.tree.map(
                lambda leaf: leaf[: config.steps], (observations, actions, rewards, infos)
            )
        return Rollout(observations, actions, rewards, infos, lengths, goal, goal_tick)
    keys = keys[: config.steps]
    observations, actions, rewards, infos = [], [], [], []
    for k in keys:
        action = policy(obs, k)
        result = step(state, action)
        observations.append(obs)
        actions.append(action)
        rewards.append(result.reward)
        infos.append(result.info)
        state, obs = result.state, result.observation

    def stack(items: list[Any]) -> Any:
        return jax.tree.map(lambda *xs: jnp.stack(xs), *items)

    return Rollout(stack(observations), stack(actions), jnp.stack(rewards), stack(infos), lengths, goal, goal_tick)


@functools.partial(jax.jit, static_argnums=(0,))
def _scan_steps(
    policy: Policy, state: Level0State, obs: Observation, keys: jax.Array
) -> tuple[Observation, IntentArrays, jax.Array, StepInfo]:
    """Every step of a rollout as one compiled `lax.scan`, so a GPU pays one launch per rollout, not one per step."""

    def body(carry: tuple[Level0State, Observation], k: jax.Array) -> Any:
        state, obs = carry
        action = policy(obs, k)
        result = _step_batch(state, action)
        return (result.state, result.observation), (obs, action, result.reward, result.info)

    _, out = jax.lax.scan(body, (state, obs), keys)
    return out


# The ground speed (units per second) from which a step counts as a run: halfway between the walk and the run speed.
RUN_FLOOR: Final = (WALK_SPEED + RUN_SPEED) / 2


# The keys `order_fire_scores` can report.
ORDER_FIRE_KEYS: Final = ("fire_on_target_run", "ordered_fire_rate", "rounds_against_order")


def order_fire_scores(info: StepInfo, dt: float) -> dict[str, float]:
    """How the fire matches the order (empty without `orders`; steps are the first axis).

    `rounds_against_order` is the mean rounds per episode fired while the order, after the conflict rows, says
    fire = no. `ordered_fire_rate` is the rounds per second over the counted steps in
    sight where the order says fire = yes, leaving out the steps with the weapon lowered: a lowered weapon fires
    nothing whatever the bot does, so those steps say nothing of it (left out when no step qualifies).
    `fire_on_target_run` is the share of the rounds fired in sight at a ground speed of at least `RUN_FLOOR` that the
    simulator scored as hits (left out when there is none): a bot may shoot at the ordered run speed."""
    if info.order_fire is None or info.fired is None:
        return {}
    fired = np.asarray(info.fired, np.float64)
    ordered = np.asarray(info.order_fire, np.bool_)
    out = {"rounds_against_order": float((fired * ~ordered).sum() / max(fired.shape[1], 1))}
    lowered = np.zeros_like(ordered) if info.lowered is None else np.asarray(info.lowered, np.bool_)
    steps = np.asarray(info.counted) & np.asarray(info.in_sight) & ordered & ~lowered
    running = (
        np.asarray(info.counted)
        & np.asarray(info.in_sight)
        & (fired > 0)
        & (np.asarray(info.speed, np.float64) >= RUN_FLOOR)
    )
    if running.any():
        out["fire_on_target_run"] = float(np.asarray(info.hit)[running].mean())
    if steps.any():
        out["ordered_fire_rate"] = float((fired * steps).sum() / (steps.sum() * dt))
    return out


def sight_scores(info: StepInfo, dt: float) -> dict[str, float]:
    """The hit measures that leave out the steps with the target out of sight (steps are the first axis).

    `hit_rate_in_sight` is the hits over the counted steps in sight that ask for fire (`fire_asked`);
    `hits_per_visible_second` is the hits over the seconds of those steps; `sight_share` is the share of counted
    steps with the target in sight; `fire_rate` is the rounds fired in the counted steps in sight per second of them
    (left out when the info has no count); `reload_share` is the share of those steps with a reload under way (left
    out without a gun)."""
    counted = np.asarray(info.counted)
    seen = counted & np.asarray(info.in_sight)
    asked = fire_asked(info) & np.asarray(info.in_sight)
    hits, chances = int((np.asarray(info.hit) & asked).sum()), int(asked.sum())
    visible = int(seen.sum())
    fire = {}
    if info.reloading is not None:
        fire["reload_share"] = float((np.asarray(info.reloading) & seen).sum() / max(visible, 1))
    if info.fired is not None:
        fire["fire_rate"] = float((np.asarray(info.fired, np.float64) * seen).sum() / max(visible * dt, 1e-9))
    return {
        **fire,
        **order_fire_scores(info, dt),
        "hit_rate_in_sight": float(hits / max(chances, 1)),
        "hits_per_visible_second": float(hits / max(chances * dt, 1e-9)),
        "sight_share": float(visible / max(int(counted.sum()), 1)),
    }


def kill_scores(played: Rollout, dt: float) -> dict[str, float]:
    """The measures of a target that can die (`Level0Config.target_health`); empty without it.

    `time_to_kill` is the mean seconds until the target is dead (the episode length for an episode that does not
    kill it); lower is better. `damage_per_round` is the health removed over the rounds fired, summed over the
    episodes (0 with no round fired); higher is better."""
    info = played.info
    if info.damage is None:
        return {}
    killed = np.asarray(info.killed)
    steps = killed.shape[0]
    first = np.where(killed.any(axis=0), (killed.argmax(axis=0) + 1) * dt, steps * dt)
    return {
        "time_to_kill": float(first.mean()),
        "damage_per_round": float(np.asarray(info.damage).sum() / max(float(np.asarray(info.rounds).sum()), 1.0)),
    }


def reward_breakdown(played: Rollout, weights: Mapping[str, float]) -> dict[str, float]:
    """The mean over the episodes of what the goal and fall terms paid and what the rest of the return is.

    `goal` is the goal weight on the step the bot first reached its goal, `fall` minus the fall weight times
    the share of a full health its falls cost, both over each episode's own steps. `rest` is the mean return less those
    two: the time cost, plus the hit term when the stage weights it. The three sum to the mean return of
    `trainer.episode_returns`."""
    info = played.info
    rewards = np.asarray(played.rewards, np.float64)
    reached = np.asarray(info.reached)
    lost = np.asarray(info.fall_health, np.float64) / hullfield.FALL_FULL_HEALTH
    if played.lengths is not None:
        inside = np.arange(rewards.shape[0])[:, None] < np.asarray(played.lengths)[None, :]
    else:
        inside = np.ones(rewards.shape, bool)
    first = reached & ~np.concatenate([np.zeros_like(reached[:1]), reached[:-1]]) & inside
    goal = float(weights.get("goal", 0.0)) * first.sum(axis=0)
    fall = -float(weights.get("fall", 0.0)) * (lost * inside).sum(axis=0)
    total = np.where(inside, rewards, 0.0).sum(axis=0)
    return {
        "reward_goal": float(goal.mean()),
        "reward_fall": float(fall.mean()),
        "reward_rest": float((total - goal - fall).mean()),
    }


def launcher_counts(played: Rollout, config: Level0Config) -> dict[str, float]:
    """The launcher diagnostics of a rollout of a stage with a launcher mix (none without one), as counts: for each
    range bucket (`mapgen.sim.ranges`, by the distance at the shot) the launcher rounds fired and the hits among them
    (`launcher_rounds_<bucket>`, `launcher_hits_<bucket>`), and the launcher rounds fired inside their arming
    distance (`launcher_rounds_inside_arming`)."""
    info = played.info
    if info.launcher_kind is None or not config.mixes_launcher:
        return {}
    kind = np.asarray(info.launcher_kind)
    distance = np.asarray(info.launcher_range)
    rounds = (np.asarray(info.fired) > 0) & (kind > 0)
    hits = rounds & np.asarray(info.hit)
    arming = np.asarray([0.0, *(level0guns.launcher_values(row)["arming_distance"] for row in config.launcher_mix)])
    out = {"launcher_rounds_inside_arming": float((rounds & (distance < arming[kind])).sum())}
    for name, low, high in RANGE_BUCKETS:
        chosen = rounds & (distance >= low) & (distance < high)
        out[f"launcher_rounds_{name}"] = float(chosen.sum())
        out[f"launcher_hits_{name}"] = float((hits & chosen).sum())
    return dict(sorted(out.items()))


def launcher_rates(counts: Mapping[str, float]) -> dict[str, float | None]:
    """`launcher_hit_rate_<bucket>` from the counts of `launcher_counts`: the hits over the rounds fired in the
    bucket, None when no round was fired there (not measured, never 0)."""
    if not counts:
        return {}
    return {
        f"launcher_hit_rate_{name}": (
            round(counts[f"launcher_hits_{name}"] / counts[f"launcher_rounds_{name}"], 4)
            if counts[f"launcher_rounds_{name}"]
            else None
        )
        for name, _, _ in RANGE_BUCKETS
    }


def launcher_scores(played: Rollout, config: Level0Config) -> dict[str, float | None]:
    """The counts and the hit rates of the launcher diagnostics of a rollout (`launcher_counts`, `launcher_rates`).
    They are diagnostics, not rules: the stage still scores a shot by the gun's hit-box test, which a real round's
    flight and arming do not follow."""
    counts = launcher_counts(played, config)
    return dict(sorted({**counts, **launcher_rates(counts)}.items()))


def mean_path_error(info: StepInfo) -> float:
    """The mean path-following error (units) over the steps the episodes were running."""
    error = np.asarray(info.path_error, np.float64)
    if info.running is None:
        return float(error.mean())
    running = np.asarray(info.running, np.bool_)
    return float((error * running).sum() / max(int(running.sum()), 1))


def scores(played: Rollout, dt: float = 0.1) -> dict[str, float]:
    """The mean path-following error (units), the hit rate over the counted steps of a rollout and the hit
    measures of the steps in sight (`sight_scores`)."""
    info = played.info
    counted = np.asarray(info.counted)
    hits = np.asarray(info.hit) & counted
    return {
        "path_error": mean_path_error(info),
        "hit_rate": float(hits.sum() / max(int(counted.sum()), 1)),
        **sight_scores(info, dt),
        **kill_scores(played, dt),
    }


__all__ = [
    "KNOBS",
    "LEARNER",
    "LEVEL0_STAGE",
    "LINE_DIRECTIONS",
    "LINE_RANGE",
    "ORDER_FIRE_KEYS",
    "TARGET",
    "Level0Config",
    "Level0EnvError",
    "Level0State",
    "MapTables",
    "Observation",
    "Policy",
    "Rollout",
    "Setups",
    "StepInfo",
    "StepResult",
    "kill_scores",
    "launcher_counts",
    "launcher_rates",
    "launcher_scores",
    "level0_input",
    "map_tables",
    "mean_path_error",
    "order_fire_scores",
    "peek_line_point",
    "placed",
    "practice_reload",
    "reset",
    "reset_counted",
    "reset_setups",
    "reward_breakdown",
    "rollout",
    "scannable",
    "scores",
    "scripted_policy",
    "scripted_reload",
    "setup_totals",
    "sight_scores",
    "sight_share",
    "step",
    "teacher_view",
    "with_tables",
    "within_reach",
    "without_tables",
]
