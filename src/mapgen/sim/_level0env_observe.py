"""Route geometry, perception, memory, order resolution and observation builders for `mapgen.sim.level0env`."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import (
    Any,
    Final,
    NamedTuple,
)

import jax
import jax.numpy as jnp

from mapgen.model.navgraph import LADDER_SPEED
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import (
    breakage,
    gunaim,
    hullfield,
    jaxguns,
    ladders,
    level0draw,
    level0guns,
    level0io,
    level0loadout,
    level0order,
    level0recoil,
    level0weapons,
    rays,
    settings,
    sightfield,
    wallslide,
)
from mapgen.sim import (
    sight as sightrule,
)
from mapgen.sim._level0env_types import (
    DEFAULT_KNOB_RANGES,
    EASY_GOAL,
    EPISODE_AXES,
    FOLLOW_NONE,
    GOAL_FRACTION,
    KNOBS,
    LEARNER,
    MIN_ROUTE_SPACING,
    MIN_START_SEPARATION,
    REACH_RADIUS,
    SKILL_RANGES,
    TARGET,
    VERTICAL_GAP,
    WEAPON_STREAM,
    Level0Config,
    Level0State,
    Observation,
    _l0_attr,
)
from mapgen.sim.healthbit import (
    UNHURT,
    health_bit,
)
from mapgen.sim.jaxmotor import (
    PEEK,
    PIE_CORNER,
    SLACK,
    STANCES,
    IntentArrays,
    MotorState,
    clamp_view,
    idle_intents,
    is_behind,
    lagged_point,
    low_stance,
    motor_state,
    to_world,
)
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.map import LADDER_REACH
from mapgen.sim.micromaps import (
    JITTER,
    SPACING,
)
from mapgen.sim.regions import SIGHT_GRID


def _route_points(config: Level0Config) -> int:
    """Route points enough for an episode at `RUN_SPEED` on the shortest possible area spacing."""
    spacing = SPACING - 2 * JITTER if config.region_sources is None and config.fixed_maps is None else MIN_ROUTE_SPACING
    return max(math.ceil(RUN_SPEED * config.bound_seconds / spacing) + 2, config.min_route_points or 0)


def route_points(config: Level0Config) -> int:
    """How many points each route of the configuration has."""
    return _route_points(config)


def _goal_distance(config: Level0Config) -> float:
    return RUN_SPEED * config.played_seconds * GOAL_FRACTION


def _buffer_high(config: Level0Config, name: str) -> float:
    """The highest value of knob `name` the state's buffers are sized for: the configured one, and at least the
    default's. Every range inside the default range (an exam's skill settings) then gives the same shapes, so they
    share compiled programs; a longer buffer never changes what is read from it."""
    return max(config.knob_ranges[name][1], DEFAULT_KNOB_RANGES[name][1])


def _history_length(config: Level0Config) -> int:
    return math.floor(_buffer_high(config, "decision_noise") / config.dt + 1e-6) + 1


def _seen_length(config: Level0Config) -> int:
    """Target positions enough to look back the longest tracking lag and one step before it."""
    return math.ceil(_buffer_high(config, "tracking_lag") / config.dt - 1e-6) + 3


def knob_range_array(config: Level0Config) -> jax.Array:
    """`config.knob_ranges` as a `len(KNOBS)` x 2 array (lowest, highest), the order of `KNOBS`, and one more row
    that holds the config's fixed urgency (`urgency_value`, else 0) in its first column: the value is an argument of
    the compiled reset, so the urgencies an exam runs at share one program."""
    # The next two rows hold the held-out weapon's catalogue row (-1 for none) with the episode's steps, and its
    # goal distance: arguments of the compiled reset, so the weapons of an exam share one program.
    weapon = -1 if config.exam_weapon is None else level0weapons.catalogue_index(config.exam_weapon)
    # The goal row's second column holds the weapon class's index in `level0draw.GROUPS` (-1 for none): the class
    # an exam draws from is an argument too.
    group = -1 if config.exam_class is None else level0draw.GROUPS.index(config.exam_class)
    rows = [config.knob_ranges[name] for name in KNOBS] + [
        (config.urgency_value or 0.0, 0.0),
        (float(weapon), float(config.steps)),
        (_goal_distance(config), float(group)),
        # The range of the strength of low light: training and its exams share a program.
        config.low_light_strength,
        # The ranges of the other skill knobs, in the order of `SKILL_RANGES`.
        *(config.skill_range(name) for name in SKILL_RANGES),
    ]
    return jnp.asarray(rows, jnp.float32)


def program_key(config: Level0Config) -> str:
    """The text that names the compiled reset of `config` when its knob ranges are passed as an argument
    (`knob_ranges` of `reset_counted`): the configuration with only the buffer sizes left of its ranges."""
    sizes = {name: (0.0, _buffer_high(config, name)) for name in KNOBS}
    # The fixed urgency is an argument (`knob_range_array`): only whether there is one changes the program.
    fixed = None if config.urgency_value is None else 0.0
    # The exam weapon is an argument too (`knob_range_array`): only whether there is one changes the program.
    held = None if config.exam_weapon is None else level0weapons.held_out()[0]
    # So is the exam class.
    named = replace(
        config,
        knob_ranges=sizes,
        skill_ranges={},
        urgency_value=fixed,
        exam_weapon=held,
        exam_class=None if config.exam_class is None else level0draw.GROUPS[0],
        low_light_strength=(0.0, 0.0),
    )
    # `gun` is left out of the config's repr and comparison, so name it here: two configs that differ only in
    # the gun override must not share a compiled program.
    return repr(named) + f"|gun={config.gun!r}"


def draw_program_key(config: Level0Config) -> str:
    """`program_key` for the compiled episode draws: the same program serves the training and the hold-out split
    when both hold as many maps. The split only picks which maps' tables are passed in (`map_tables`); the program
    itself reads the number of maps, so that count stands in for the flag."""
    return program_key(replace(config, holdout=False)) + f"|maps={len(config.maps())}"


def _wrap(degrees: Any) -> Any:
    return (degrees + 180.0) % 360.0 - 180.0


def grounded(state: Level0State, start: jax.Array, end: jax.Array, crouched: jax.Array) -> jax.Array:
    """Where a bot standing at `start` that the motor moved to `end` ends the step. On a map with a hull field,
    its hull (crouched or standing) moves against the collision mesh (`wallslide.move`): it cannot
    end inside solid space, climbs at most a stair step and falls down a drop. Without a field it is put on the
    nav ground (`on_ground`)."""
    height = jnp.where(crouched, hullfield.STANCE_HEIGHTS[1], hullfield.STANCE_HEIGHTS[0])
    hull = wallslide.move((state.hull_heights, None, state.hull_origin, state.map_id), start, end, height)
    result: jax.Array = jnp.where(state.has_hull, hull, _l0_attr("on_ground", on_ground)(state, end))
    return result


# Units of ground distance one unit of height difference is worth when two strips are equally near.
HEIGHT_TIE: Final = 1e-3


def on_ground(state: Level0State, point: jax.Array) -> jax.Array:
    """`point` moved to the nearest place of the walkable ground (the strips along the links and the discs at
    the area centres); a point on the ground stays where it is in x and y. Its height is the ground's height
    under it: over an area, its floor grid; on a strip, the floor read along the link (`link_floor_at`), so a
    bot never hangs in the air over a drop or sinks into a stair. Where strips overlap (a stair over a landing)
    the one nearest the bot's own height is used."""
    count = state.area_count
    centers, links = episode_centers(state), state.links[state.map_id]
    here = jnp.arange(centers.shape[0]) < count
    start = centers[:, None, :2]
    end = jnp.where(links[..., None] >= 0, centers[jnp.maximum(links, 0)][..., :2], start)
    along = end - start
    length = jnp.maximum((along**2).sum(-1), 1e-6)
    t = jnp.clip(((point[:2] - start) * along).sum(-1) / length, 0.0, 1.0)
    ladder = None
    if state.climb_link is not None:
        # A ladder is climbed (`climb_ladders`), not walked: its strip ends halfway, where a map without area
        # rectangles has the ladder's foot (`level0tables.ladder_ends`), on the floor of the area it starts from.
        ladder = ~jnp.isnan(state.ladder_ends[state.map_id][..., 0, 0])
        t = jnp.where(ladder, jnp.minimum(t, 0.5), t)
    nearest = start + along * t[..., None]
    offset = point[:2] - nearest
    distance = jnp.linalg.norm(offset, axis=-1)
    pulled = nearest + offset * (jnp.minimum(state.half_width, distance) / jnp.maximum(distance, 1e-6))[..., None]
    floor = jnp.where(links >= 0, link_floor_at(state.link_floors[state.map_id], t), centers[:, None, 2])
    if ladder is not None:
        floor = jnp.where(ladder, state.link_floors[state.map_id][..., 0], floor)
    cost = jnp.where(here[:, None], jnp.maximum(distance - state.half_width, 0.0), jnp.inf)
    if ladder is not None:
        # The ground of the two areas of a ladder meets at the ladder, each at its own floor. On the ground of an
        # area at a ladder, and on the strips into one, only ground within a stair step of the bot's height is
        # ground to it, so walking past the ladder never puts it on the far end's floor: it gets there by
        # climbing. A strip with a ledge on it (a drop) keeps the floor it reads where the bot stands
        # (`link_floor_at`), as everywhere.
        samples = state.link_floors[state.map_id]
        ledge = jnp.any(jnp.abs(jnp.diff(samples, axis=-1)) > STEP_HEIGHT, axis=-1) & (links >= 0) & ~ladder
        ladder_area = jnp.any(ladder, axis=1)
        into_ladder_area = (links >= 0) & ladder_area[jnp.maximum(links, 0)]
        at_ladder = (ladder_area[:, None] | into_ladder_area) & ~ledge
        cost = jnp.where(at_ladder & (jnp.abs(floor - point[2]) > STEP_HEIGHT), jnp.inf, cost)
    best = jnp.argmin(cost + HEIGHT_TIE * jnp.abs(floor - point[2]))
    chosen = pulled.reshape(-1, 2)[best]
    moved = point.at[:2].set(jnp.where(cost.reshape(-1)[best] > 0.0, chosen, point[:2]))
    inside, grid_z = _area_floor(state, moved)
    return moved.at[2].set(jnp.where(inside, grid_z, floor.reshape(-1)[best]))


# A rise between two floor samples of a link up to this many units is a slope or a stair, and the floor is blended
# between them; a bigger one is a ledge, and a point between them stands on the nearer sample's floor.
STEP_HEIGHT: Final = 18.0


def link_floor_at(samples: Any, t: Any) -> Any:
    """The floor height at fraction `t` (0 at the area, 1 at its neighbour) of each link, from its samples
    (`... x LINK_SAMPLES`, evenly spaced, ends included)."""
    last = samples.shape[-1] - 1
    u = t * last
    k = jnp.minimum(jnp.floor(u).astype(jnp.int32), last - 1)
    f = u - k
    z0 = jnp.take_along_axis(samples, k[..., None], axis=-1)[..., 0]
    z1 = jnp.take_along_axis(samples, k[..., None] + 1, axis=-1)[..., 0]
    blended = z0 + (z1 - z0) * f
    return jnp.where(jnp.abs(z1 - z0) <= STEP_HEIGHT, blended, jnp.where(f < 0.5, z0, z1))


def _area_floor(state: Level0State, point: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Whether `point` is over the rectangle of an area, and the floor height there from the area's grid (blended
    between the four nearest grid points). Of several areas over the point, the one whose floor is nearest its
    height."""
    bounds = state.bounds[state.map_id]
    x0, y0, x1, y1 = bounds[:, 0], bounds[:, 1], bounds[:, 2], bounds[:, 3]
    gap = jnp.hypot(
        jnp.maximum(jnp.maximum(x0 - point[0], point[0] - x1), 0.0),
        jnp.maximum(jnp.maximum(y0 - point[1], point[1] - y1), 0.0),
    )
    has_rect = (jnp.arange(bounds.shape[0]) < state.area_count) & (x1 > x0) & (y1 > y0)
    last = SIGHT_GRID - 1
    u = jnp.clip((point[0] - x0) / jnp.maximum(x1 - x0, 1e-3), 0.0, 1.0) * last
    v = jnp.clip((point[1] - y0) / jnp.maximum(y1 - y0, 1e-3), 0.0, 1.0) * last
    i0 = jnp.minimum(jnp.floor(u).astype(jnp.int32), last - 1)
    j0 = jnp.minimum(jnp.floor(v).astype(jnp.int32), last - 1)
    fu, fv = u - i0, v - j0
    g = state.floors[state.map_id]
    rows = jnp.arange(g.shape[0])
    z = (
        g[rows, i0, j0] * (1 - fu) * (1 - fv)
        + g[rows, i0 + 1, j0] * fu * (1 - fv)
        + g[rows, i0, j0 + 1] * (1 - fu) * fv
        + g[rows, i0 + 1, j0 + 1] * fu * fv
    )
    area = jnp.argmin(jnp.where(has_rect, gap + HEIGHT_TIE * jnp.abs(z - point[2]), jnp.inf))
    return has_rect[area] & (gap[area] <= 0.0), z[area]


def seen_from(state: Level0State, target_area: jax.Array, point: jax.Array) -> jax.Array:
    """Whether the eye of a player in area `target_area` sees the eye of a player standing at `point`.

    The point picks the grid point of its nearest area that is nearest to it, so a player behind cover in a
    large area is not seen as the whole area is."""
    area = area_of(state, point)
    return sightrule.grid_seen(state.sight, state.bounds, target_area, area, point, map_id=state.map_id)


def area_of(state: Level0State, point: jax.Array) -> jax.Array:
    """The index of the area of `state`'s map nearest `point`."""
    return _area_of(episode_centers(state), state.area_count, point)


def episode_centers(state: Level0State) -> jax.Array:
    """A x 3: the area centres of the episode's map (`state` is one episode, inside `map_episodes`)."""
    return jnp.asarray(state.centers[state.map_id])


def _area_of(centers: jax.Array, count: jax.Array, point: jax.Array, height_weight: float = 1.0) -> jax.Array:
    """The index of the area whose centre is nearest `point` in 3D, among the first `count` areas. A
    `height_weight` under 1 scales the height difference down, so the area is found mostly by x and y."""
    distance = jnp.linalg.norm((centers - point) * jnp.asarray([1.0, 1.0, height_weight]), axis=-1)
    return jnp.argmin(jnp.where(jnp.arange(centers.shape[0]) < count, distance, jnp.inf))


# How many route points from the bot's last route index `route_index` and `route_ahead` look at. Route points are
# at least `MIN_ROUTE_SPACING` apart and a step moves a bot less than that (or one ladder), so a bot that stays on
# its route is within the first few of them; finding the area of every route point on every step cost about 20
# times as much as the rest of the route read on a CPU batch of 1,024 episodes on a map of 512 areas.
ROUTE_WINDOW: Final = 8


def _route_window(centers: jax.Array, count: jax.Array, route: jax.Array, index: jax.Array) -> tuple[Any, Any, Any]:
    """`ROUTE_WINDOW` points of `route` from `index` on (from the window's own start when `index` is too near the
    end): their indices into `route`, the points and their areas."""
    size = min(ROUTE_WINDOW, route.shape[0])
    first = jnp.minimum(index, route.shape[0] - size)
    points = jax.lax.dynamic_slice_in_dim(route, first, size)
    areas = jax.vmap(lambda point: _area_of(centers, count, point))(points)
    return first + jnp.arange(size), points, areas


def _reachable(order: jax.Array, areas: jax.Array, index: jax.Array) -> Any:
    """Which points of a route window a bot at route place `index` can have reached: those from `index` on up to the
    end of the route's next area after the area of `index`. A later point in an area the route visits again after
    a loop is not one of them: stepping into that area gives the bot's place there only once it has walked the
    loop, so the place never runs past route points the bot has not passed."""
    start = jnp.argmax(order >= index)
    changed = jnp.concatenate([jnp.zeros(1, jnp.int32), (areas[1:] != areas[:-1]).astype(jnp.int32)])
    runs = jnp.cumsum(jnp.where(jnp.arange(areas.shape[0]) > start, changed, 0))
    return (order >= index) & (runs <= 1)


def route_index(centers: jax.Array, count: jax.Array, route: jax.Array, index: jax.Array, position: jax.Array) -> Any:
    """The index of the first point of `route` (the area centres a bot walks, one episode), from `index` on, in the
    area of the bot at `position`; `index` when none of the next `ROUTE_WINDOW` points is. Kept from step to step it
    says where on the route the bot is, also for a bot that does not walk through the area centres (the learner,
    whose move points never land on them): it passes a waypoint only near it (`waypoint_reached`). Searched from the
    last index and only up to the end of the route's next area (`_reachable`), a route that turns back through an area
    it crossed before gives the later visit, and one that loops away and comes back is not skipped."""
    here = _area_of(centers, count, position)
    order, _, areas = _route_window(centers, count, route, index)
    inside = _reachable(order, areas, index) & (areas == here)
    return jnp.where(jnp.any(inside), order[jnp.argmax(inside)], index).astype(jnp.int32)


def route_ahead(centers: jax.Array, count: jax.Array, route: jax.Array, index: jax.Array, position: jax.Array) -> Any:
    """The point of `route` (one episode) in the next area after the one the bot at `position` is in: the first
    point after the bot's own area, searched from `index` on (`route_index`), whose area is another; the last point
    of the window (`ROUTE_WINDOW`) when the window ends in the bot's area. A bot in none of the reachable areas
    (`_reachable`) gets the first point after the area of `index`."""
    return _route_ahead_at(centers, count, route, index, position)[1]


def _route_ahead_at(
    centers: jax.Array, count: jax.Array, route: jax.Array, index: jax.Array, position: jax.Array
) -> tuple[Any, Any]:
    """`route_ahead` with the point's index into `route`."""
    here = _area_of(centers, count, position)
    order, points, areas = _route_window(centers, count, route, index)
    inside = _reachable(order, areas, index) & (areas == here)
    # A bot in none of the reachable areas (it cut through a later area of the route, or stands off it) is led to the
    # next area after the area of `index`, as one in that area is: pulled back to the point `index` it would turn
    # round at the border of the two areas and never leave.
    start = jnp.argmax(order >= index)
    anchor = jnp.where(jnp.any(inside), jnp.argmax(inside), start)
    onward = (order > order[anchor]) & (areas != areas[anchor])
    at = jnp.where(jnp.any(onward), jnp.argmax(onward), order.shape[0] - 1)
    return order[at], points[at]


def _walk(
    key: jax.Array, start: jax.Array, neighbors: jax.Array, length: int, previous: jax.Array | int = -1
) -> jax.Array:
    """A seeded walk of `length` areas from `start` that turns back only at a dead end (`previous` is the area
    it came from, -1 for none), and stays where no link leads out."""

    # A GPU gets the walk unrolled: each pass of a device loop is a launch of its own there, and a reset walks three
    # routes for each of its setup draws. A CPU gets a loop: XLA repeats the steps so far in the code of every later
    # one, so an unrolled walk of a hundred steps takes a minute to compile. The draws of `jax.random.categorical`
    # (Gumbel noise and an argmax) are made before the walk, so an unrolled step holds no random generator.
    noise = jax.vmap(lambda k: jax.random.gumbel(k, neighbors.shape[-1:]))(jax.random.split(key, length - 1))

    def one(carry: tuple[jax.Array, jax.Array, jax.Array], g: jax.Array) -> tuple[Any, jax.Array]:
        here, previous, _ = carry
        near = neighbors[here]
        valid = near >= 0
        onward = valid & (near != previous)
        allowed = jnp.where(jnp.any(onward), onward, valid)
        choice = jnp.argmax(g + jnp.where(allowed, 0.0, -jnp.inf))
        # An area with no link out (every one removed for the hull) holds the walk: the route is not whole.
        nxt = jnp.where(jnp.any(valid), near[choice], here)
        return (nxt, here, nxt), nxt

    unrolled = jax.default_backend() != "cpu"
    _, rest = jax.lax.scan(one, (start, jnp.int32(previous), start), noise, unroll=unrolled)
    return jnp.concatenate([start[None], rest])


def _arc(points: jax.Array) -> jax.Array:
    lengths = jnp.linalg.norm(points[1:] - points[:-1], axis=-1)
    return jnp.concatenate([jnp.zeros(1, points.dtype), jnp.cumsum(lengths)])


def _timed_arc(points: jax.Array, centers: jax.Array, links: jax.Array, ends: jax.Array, dt: float) -> jax.Array:
    """`_arc` of the route `points` (the centres of areas of one map) where a ladder link counts the distance
    the bot walks at full speed in the time the climb takes: the ground it walks to and from the ladder, plus the
    time on the ladder at `RUN_SPEED`. That time is the mount, climb and dismount seconds `T` rounded up to whole
    steps, `dt * ceil(T / dt)`: `climb_ladders` starts its clock on the mount step and puts the bot at the far end
    on the step the clock reaches `T`, so the bot spends `ceil(T / dt)` steps on the ladder and walks on the step
    after. Without it a route over a ladder is too short for the episode that is meant to cover it.
    `links` is the map's A x D neighbour table, `ends` its A x D x 2 x 3 ladder ends (NaN off ladders) and
    `dt` the step in seconds."""
    area = jnp.argmin(jnp.linalg.norm(centers[None] - points[:, None], axis=-1), axis=-1)
    here, there = area[:-1], area[1:]
    slots = (links[here] == there[:, None]) & ~jnp.isnan(ends[here, :, 0, 0])
    slot = jnp.argmax(slots, axis=-1)
    bottom, top = ends[here, slot, 0], ends[here, slot, 1]
    on_ladder = dt * ladder_steps(bottom, top, dt)
    ground = jnp.linalg.norm(points[1:, :2] - points[:-1, :2], axis=-1)
    walked = jnp.linalg.norm(points[1:] - points[:-1], axis=-1)
    lengths = jnp.where(jnp.any(slots, axis=-1), ground + RUN_SPEED * on_ladder, walked)
    return jnp.concatenate([jnp.zeros(1, points.dtype), jnp.cumsum(lengths)])


def _route_point(route: jax.Array, arc: jax.Array, distance: jax.Array) -> jax.Array:
    """The point `distance` along the route, or its end."""
    d = jnp.clip(distance, 0.0, arc[-1])
    # Compared with every arc point at once: the default search is a loop on the device, and on a GPU each
    # pass of a loop sends its condition to the host, several times in every step.
    i = jnp.clip(jnp.searchsorted(arc, d, side="right", method="compare_all") - 1, 0, route.shape[0] - 2)
    span = arc[i + 1] - arc[i]
    w = jnp.where(span > 0.0, (d - arc[i]) / jnp.where(span > 0.0, span, 1.0), 0.0)
    result: jax.Array = route[i] + (route[i + 1] - route[i]) * w
    return result


def _reset_one(  # noqa: PLR0917
    key: jax.Array,
    centers: jax.Array,
    neighbors: jax.Array,
    counts: jax.Array,
    ranges: jax.Array,
    turn_rate: jax.Array,
    route_points: int,
    history: int,
    vertical: jax.Array,
    terrain: jax.Array,
    shares: jax.Array,
    edge_table: jax.Array,
    edge_count: jax.Array,
    bucket: jax.Array,
    edges: jax.Array,
    goal_step: jax.Array,
    max_steps: jax.Array,
    candidates: int,
    ends: jax.Array,
    ladder_dt: float,
    kind_draw: jax.Array,
) -> tuple[Any, ...]:
    k_map, k_start, k_route, k_tstart, k_troute, k_knobs, k_yaw, k_next = jax.random.split(key, 8)
    map_id = jax.random.randint(k_map, (), 0, centers.shape[0])
    start = jax.random.randint(k_start, (), 0, counts[map_id])
    # Stratify by terrain: a share of the episodes starts on an edge of a drawn kind, picked among all such edges
    # of all maps. The kind flat (or one no map has) leaves the map and start as drawn above.
    # `kind_draw` is the episode's own uniform draw (`_kind_draws`), so the kind survives a redraw of the setup.
    _, k_edge = jax.random.split(jax.random.fold_in(key, 1))
    kind = kind_draw < jnp.cumsum(shares)
    wanted = jnp.argmax(kind)
    available = edge_count[wanted]
    forced = jnp.any(kind) & (available > 0)
    pick = jax.random.randint(k_edge, (), 0, jnp.maximum(available, 1))
    flat_edge = edge_table[wanted, pick]
    f_map, f_start, f_slot = jnp.unravel_index(flat_edge, terrain.shape)
    map_id = jnp.where(forced, f_map, map_id)
    start = jnp.where(forced, f_start, start).astype(jnp.int32)
    count = counts[map_id]
    on_map = jnp.arange(centers.shape[1]) < count
    gap = jnp.abs(centers[map_id][:, 2] - centers[map_id][start, 2])
    # The bucket was drawn first (-1: none). A map with no area in it keeps every area.
    away = jnp.linalg.norm(centers[map_id] - centers[map_id][start], axis=-1)
    low, high = edges[jnp.maximum(bucket, 0), 0], edges[jnp.maximum(bucket, 0), 1]
    # Areas too near the bot's start never hold the target, in any branch. When none is far enough, the
    # setup keeps the near areas and is drawn again (`reset_counted` judges the separation).
    apart = away >= MIN_START_SEPARATION
    spread = jnp.where(jnp.any(on_map & apart), on_map & apart, on_map)
    in_range = spread & (away >= low) & (away < high)
    held = (bucket >= 0) & jnp.any(in_range)
    fallback = (bucket >= 0) & ~held
    pool = jnp.where(held, in_range, spread)
    gap_ok = pool & (gap >= VERTICAL_GAP)
    allowed = jnp.where(vertical & jnp.any(gap_ok), gap_ok, pool)
    k_distance = jax.random.fold_in(k_tstart, 1)
    target_start = jax.random.categorical(k_tstart, jnp.where(allowed, 0.0, -jnp.inf))
    plain = _walk(k_route, start, neighbors[map_id], route_points)
    first = neighbors[map_id][start, f_slot]
    onward = _walk(k_route, first, neighbors[map_id], route_points - 1, start)

    def route_of(k: jax.Array) -> jax.Array:
        walk = _walk(k, start, neighbors[map_id], route_points)
        onward_walk = _walk(k, first, neighbors[map_id], route_points - 1, start)
        return centers[map_id][jnp.where(forced, jnp.concatenate([start[None], onward_walk]), walk)]

    route = centers[map_id][jnp.where(forced, jnp.concatenate([start[None], onward]), plain)]
    steps = max_steps

    def arc_of(points: jax.Array) -> jax.Array:
        if ladder_dt > 0.0:
            return _timed_arc(points, centers[map_id], neighbors[map_id], ends[map_id], ladder_dt)
        return _arc(points)

    goal_fell = jnp.bool_(False)
    if candidates > 1:
        route, steps, goal_fell = _goal_by_range(
            route, route_of, k_route, k_distance, bucket, edges, goal_step, max_steps, candidates, arc_of
        )
        fallback = goal_fell
    target_route = centers[map_id][_walk(k_troute, target_start, neighbors[map_id], route_points)]
    knobs = ranges[:, 0] + jax.random.uniform(k_knobs, (len(KNOBS),)) * (ranges[:, 1] - ranges[:, 0])
    learner = motor_state(route[0], jax.random.uniform(k_yaw, (), minval=-180.0, maxval=180.0))
    learner = learner._replace(
        reaction_time=knobs[0], aim_spread=knobs[1], tracking_lag=knobs[2], turn_rate=turn_rate.astype(jnp.float32)
    )
    target = motor_state(target_route[0])
    motors = jax.tree.map(lambda a, b: jnp.stack([a, b]), learner, target)
    # The history always holds a view change, so intents with one and intents without one step alike.
    idle = jax.tree.map(lambda a: a[0], idle_intents(1)._replace(view_change=jnp.zeros((1, 2), jnp.float32)))
    past = jax.tree.map(lambda a: jnp.stack([a] * history), idle)
    return (
        k_next,
        map_id,
        motors,
        route,
        arc_of(route),
        target_route,
        knobs[3],
        past,
        centers[map_id],
        count,
        fallback,
        steps,
    )


def _goal_by_range(  # noqa: PLR0917
    first_route: jax.Array,
    route_of: Callable[[jax.Array], jax.Array],
    k_route: jax.Array,
    k_distance: jax.Array,
    bucket: jax.Array,
    edges: jax.Array,
    goal_step: jax.Array,
    max_steps: jax.Array,
    candidates: int,
    arc_of: Callable[[jax.Array], jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The route, the episode's step count and whether the bucket was missed, for an episode whose goal is drawn
    by range. A straight distance is drawn inside the bucket; the first candidate route that reaches it within
    the episode's longest goal is used, and the episode lasts `GOAL_ROUTE_SHARE` of the time its route to that
    point takes at full speed. No candidate: the first route and the longest episode."""
    low, high = edges[jnp.maximum(bucket, 0), 0], edges[jnp.maximum(bucket, 0), 1]
    longest = goal_step * max_steps
    low = jnp.maximum(low, 2.0 * REACH_RADIUS)
    wanted = low + jax.random.uniform(k_distance, ()) * jnp.maximum(jnp.minimum(high, longest) - low, 0.0)
    keys = jnp.concatenate([k_route[None], jax.random.split(k_route, candidates)[1:]])
    routes = jnp.concatenate([first_route[None], jax.vmap(route_of)(keys[1:])])

    def reach(route: jax.Array) -> tuple[jax.Array, jax.Array]:
        arc = arc_of(route)
        straight = jnp.linalg.norm(route - route[0], axis=-1)
        index = jnp.argmax(straight >= wanted)
        return arc[index], (straight[index] >= wanted) & (arc[index] <= longest)

    lengths, found = jax.vmap(reach)(routes)
    pick = jnp.argmax(found)
    hit = jnp.any(found) & (bucket >= 0) & (wanted < longest)
    chosen = jnp.where(hit, pick, 0)
    steps = jnp.where(hit, jnp.ceil(lengths[chosen] / goal_step), max_steps)
    steps = jnp.clip(steps, 1, max_steps).astype(jnp.int32)
    return routes[chosen], steps, (bucket >= 0) & ~hit


def placed(state: Level0State) -> Level0State:
    """`state` with the bots' positions set anew (a scenario's start): the agent's memory of the target starts
    again, and holds the target only if it is in sight at its new place."""
    target = state.motors.position[:, TARGET]
    empty = state._replace(
        seen_times=jnp.full_like(state.seen_times, jnp.nan),
        seen_points=jnp.repeat(target[:, None], state.seen_points.shape[1], axis=1),
    )
    result: Level0State = jax.vmap(_remember, in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)(empty)
    return result


def is_crouched(motor: MotorState) -> jax.Array:
    """Whether a bot's stance is low: its eye is below halfway between the standing and the crouched eye (so a
    crouch takes its time and a slide counts), and never without an eye state (the crouch switch off)."""
    if motor.eye is None:
        return jnp.bool_(False)
    return low_stance(motor)


def is_prone(motor: MotorState) -> jax.Array:
    """Whether the stance a bot last asked for is prone; never for a motor without prone."""
    if motor.stance is None:
        return jnp.bool_(False)
    prone: jax.Array = motor.stance == STANCES.index("prone")
    return prone


def eye_height(motor: MotorState) -> jax.Array:
    """The height of a bot's eye above its origin: its stance's, or the standing one without an eye state."""
    return jnp.float32(EYE_HEIGHT) if motor.eye is None else motor.eye


def sight_clear(grid: tuple[Any, ...], from_eye: jax.Array, to_eye: jax.Array) -> jax.Array:
    """Whether the line between two eyes stays in open space of the sight field `grid`: a bot that crouches
    behind low cover is hidden from an eye that sees over it standing."""
    return sightrule.eye_line_clear(grid, from_eye, to_eye)


# The peek's line is snapped to this many directions in half a turn. A primitive restarts when its point changes,
# so the point may not move with the bot or when the target is first seen.
LINE_DIRECTIONS: Final = 8


# How far past the opening the point that gives a peek its direction is, units.
LINE_RANGE: Final = 400.0


def peek_line_point(obs: Observation) -> jax.Array:
    """The point that gives a peek its direction, for a batch of observations: on the line from the opening (the
    waypoint) to where the target was last in sight, snapped to `LINE_DIRECTIONS` directions. Before the target
    has been seen, the line across the way to the opening (the cover lies to one side of it), which moves a peek
    toward the opening."""
    to_open = (obs.waypoint - obs.position)[:, :2]
    seen_line = (obs.target_seen - obs.waypoint)[:, :2]
    across = jnp.stack([-to_open[:, 1], to_open[:, 0]], axis=-1)
    line = jnp.where(obs.target_never_seen[:, None], across, seen_line)
    step = jnp.pi / LINE_DIRECTIONS
    index = jnp.round(jnp.arctan2(line[:, 1], line[:, 0]) / step).astype(jnp.int32) % LINE_DIRECTIONS
    angle = index * step
    direction = jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=-1)
    point: jax.Array = obs.waypoint.at[:, :2].add(LINE_RANGE * direction)
    return point


def _past_boards(state: Level0State, start: Any, end: Any, needed: Any = True) -> jax.Array:
    """Whether a line is open because a board on it broke (`breakage.past_boards`)."""
    field = (state.sight_solid, state.sight_origin)
    past: jax.Array = breakage.past_boards(
        state.breaking, state.map_id, state.breaking_taken, start, end, field, needed
    )
    return past


def _in_sight(state: Level0State, obscurants: sightrule.Obscurants | None = None, tick: Any = 0) -> jax.Array:
    """Whether the learner's eye sees the target now. A leaning learner looks from where its shots start, and a
    crouched one from its lower eye. Level 0's world has no smoke, fires, fog or flash, so it passes no
    `obscurants`; given some, they filter the pair at `tick` as they do in the match simulator. Darkness hides the
    target by the light of its area, with a look that holds, as there."""
    mine = jax.tree.map(lambda a: a[LEARNER], state.motors)
    learner, _ = leaned_points(mine)
    target = state.motors.position[TARGET]
    by_area = seen_from(state, area_of(state, learner), target)
    if state.dark is not None:
        # The chance of the lit strength (`miss_dark`) is not above 1 for any habit (`_low_light_fields`).
        miss = state.miss_dark * state.dark[state.map_id][area_of(state, target)]
        viewers = sightrule.Viewers(key=state.look_key, miss=jnp.broadcast_to(miss, (2, 2)))
        obscurants, tick = (obscurants or sightrule.Obscurants())._replace(viewers=viewers), state.step
    up = jnp.array([0.0, 0.0, 1.0])
    eyes = learner + up * eye_height(mine), target + up * EYE_HEIGHT
    seen = sightrule.sees(
        by_area,
        (state.sight_solid, state.sight_origin, state.map_id),
        *eyes,
        state.has_hull,
        obscurants,
        feet=jnp.stack([mine.position, target]),
        tick=tick,
        opened=_past_boards(state, *eyes),
    )
    result: jax.Array = state.has_target & seen
    return result


def _remember(state: Level0State, seen: jax.Array | None = None, ring: bool | None = False) -> Level0State:
    """`state` with the target's position added to the agent's memory when it is in sight (`seen`, else
    `_in_sight`), and unchanged when it is not: the agent knows only what it sees. `ring`: False casts this
    decision's share of the ring, True the whole ring (a reset), None none (the caller casts it later)."""
    if seen is None:
        seen = _in_sight(state)
    times, points = level0io.see(state.seen_times, state.seen_points, seen, state.time, state.motors.position[TARGET])
    state = state._replace(seen_times=times, seen_points=points)
    if state.armour_read is not None:
        state = state._replace(armour_read=_armour_read(state, seen))
    return state if ring is None else _sweep(state, ring)


def _armour_read(state: Level0State, seen: jax.Array) -> jax.Array:
    """The armour class the learner reads off the target after this step. The glance is drawn once, when the target
    comes into sight after being out of it, at that range; it is kept while the target stays in sight, and the
    learner reads nothing (`level0loadout.NOT_SEEN`) while it is out of sight."""
    distance = jnp.linalg.norm(state.motors.position[TARGET] - state.motors.position[LEARNER])
    key = jax.random.fold_in(jax.random.fold_in(state.key, 11), state.step)
    most = jnp.minimum(state.misread_most * state.habits["misread"], 1.0)
    fresh = level0loadout.glance(key, state.loadout_armour, distance, seen, most)
    kept = jnp.where(state.armour_read != level0loadout.NOT_SEEN, state.armour_read, fresh)
    return jnp.where(seen, kept, level0loadout.NOT_SEEN).astype(jnp.int32)


def _sweep(state: Level0State, whole_ring: bool = False) -> Level0State:
    """`state` with this decision's share of the ring's rays cast anew from the bot's place (all of them with
    `whole_ring`, as at a reset); the other rays keep their values."""
    count = state.ray_dist.shape[-1]
    if count == 0:
        return state
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    grid = (state.hull_heights, None, state.hull_origin, state.map_id)
    slots = jnp.arange(count) if whole_ring else rays.due(state.ray_stride, state.ray_refresh, state.step)
    dist, floor, low = rays.recast(
        (state.ray_dist, state.ray_floor, state.ray_low),
        grid,
        learner.position,
        slots,
        reach=state.ray_reach,
        heights=state.ray_heights,
    )
    # A map with no hull field reads open space.
    return state._replace(
        ray_dist=jnp.where(state.has_hull, dist, 1.0),
        ray_floor=jnp.where(state.has_hull, floor, 0.0),
        ray_low=jnp.where(state.has_hull, low, 0.0),
    )


def _known_agents(state: Level0State) -> tuple[jax.Array, jax.Array]:
    """The positions the learner's own aim may use, and which agents it knows of: the target is where it was
    last in sight, and unknown until it has been."""
    never = ~jnp.isfinite(state.seen_times[0])
    agents = state.motors.position.at[TARGET].set(state.seen_points[0])
    present = jnp.ones(2, jnp.bool_).at[TARGET].set(~never)
    return agents, present


# Heights, as shares of the standing hull, of the points of the target's body that the exposure reads.
EXPOSURE_HEIGHTS: Final = (0.1, 0.3, 0.5, 0.7, 0.9)


def _exposure(state: Level0State) -> jax.Array:
    """The share of the target's body points the learner's eye sees now: those whose line stays in open space of the
    map's sight field. On a map without one the area table decides, so the share is 0 or 1. A leaning learner looks
    from where its shots start."""
    mine = jax.tree.map(lambda a: a[LEARNER], state.motors)
    learner, _ = leaned_points(mine)
    target = state.motors.position[TARGET]
    by_area = seen_from(state, area_of(state, learner), target)
    eye = jnp.array([0.0, 0.0, 1.0]) * eye_height(mine)
    heights = jnp.asarray(EXPOSURE_HEIGHTS, jnp.float32) * hullfield.STANCE_HEIGHTS[0]
    grid = (state.sight_solid, state.sight_origin, state.map_id)
    # The body points stand on one vertical, so their lines cross the same cells: one read serves them all.
    points = target + jnp.array([0.0, 0.0, 1.0]) * heights[:, None]
    clear = sightfield.lines_clear(grid, learner + eye, points)
    clear = clear | jax.vmap(lambda point: _past_boards(state, learner + eye, point))(points)
    share = jnp.where(state.has_hull, clear.mean(), by_area)
    result: jax.Array = jnp.where(state.has_target, share, 0.0).astype(jnp.float32)
    return result


class OwnState(NamedTuple):
    """The learner's own state; the fields mean what `Observation`'s do. `velocity` is its velocity over the last
    step, `tracking_lag` its own lag, and `gun` its gun's fields (empty with no gun)."""

    position: Any
    yaw: Any
    pitch: Any
    knobs: Any
    skill: Any
    view_rate: Any
    velocity: Any
    tracking_lag: Any
    last_choices: Any
    gun: dict[str, Any]
    weapon_wait: Any = None
    weapon: Any = None  # the stat vector of its own weapon (None without `episode_loadout`)
    crouched: Any = None  # its stance is low (None without `orders`)
    prone: Any = None  # it lies down (None without `orders`)
    armour_class: Any = None  # its own armour class (an index; None without `own_armour`)
    weight: Any = None  # its carried weight over the maximum (None without `Level0Config.own_weight`)
    server: Any = None  # the server's values it plays under (`level0io.server_input`)


class Perception(NamedTuple):
    """What the learner senses now: the ring of rays and the share of the target in sight (`exposure`)."""

    ray_dist: Any
    ray_floor: Any
    ray_low: Any
    exposure: Any
    armour: Any = None  # the armour vector of the class read off the target now (None without `episode_loadout`)


class Memory(NamedTuple):
    """The target's places in sight, newest first (`Level0State.seen_times`, `seen_points`)."""

    seen_times: Any
    seen_points: Any


class MapKnowledge(NamedTuple):
    """What the learner knows before the episode, and the clock: its route and whether there is a target."""

    time: Any
    dt: Any
    waypoint: Any
    route_point: Any
    has_target: Any
    urgency: Any = None  # the command's weight of time against risk (None without `Level0Config.urgency`)
    order: Any = None  # the episode's order (None without `Level0Config.orders`)
    conflict_flag: Any = None  # the flag of the rows applied to `order` (None without `orders`)
    conflict_rows: Any = None  # the row one-hot of the rows applied to `order` (None without `orders`)
    next_link: Any = None  # 4: the route's next link is a ladder, its horizontal direction and up (+1) or down (-1)
    lookahead: Any = None  # the route point after the order's move point (None without `orders`)


class Knowledge(NamedTuple):
    """Everything the learner knows or remembers. `observe` builds the policy's fields from this alone."""

    own: OwnState
    perception: Perception
    memory: Memory
    map: MapKnowledge


class HostView(NamedTuple):
    """The observation fields only the host reads (replays, scores); no policy input comes from them."""

    target_position: Any
    target_visible: Any


def with_order(state: Level0State, order: level0order.Order) -> Level0State:
    """`state` with `order` in force in every episode from the next step on, as if it had always been given."""
    return state._replace(order=order, order_before=None if state.order_late is None else order)


def order_in_force(state: Level0State) -> Any:
    """The order that has reached one episode's bot: `state.order`, or the one before it while the new one is on its
    way (`order_late`). The rewards grade `state.order`, the order as given."""
    if state.order_late is None:
        return state.order
    return jax.tree.map(lambda old, new: jnp.where(state.order_late, old, new), state.order_before, state.order)


def resolved_order(state: Level0State) -> tuple[Any, Any, Any]:
    """One episode's order after the conflict rows (`level0order.resolve`), its flag and its row one-hot: what the
    net is shown and the motor plays. `state.order` stays the order as drawn. The bot's gun and motor give the state
    the rows read; no throw is under way, as the environment has no throws. The sampler already resolved the order
    once for a bot with nothing under way, so the rows that fire at the start of an episode show `KEPT` here: the
    flag and rows report what the state of this step changes. The order's reload is the drawn one or the practice
    reload of this step (`practice_reload`), which holds the fire."""
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    if state.gun is None:
        reloading = by_round = jnp.bool_(False)
    else:
        # The episode's own table: with `weapon_draw` the shared one holds the first pool weapon's rows.
        reloading = level0guns.observe(_gun_table(state), state.gun)[1]
        by_round = _gun_table(state).by_round[state.gun["kit"][0]]
    ready = jnp.bool_(True) if learner.weapon_ready_at is None else learner.weapon_ready_at <= state.time
    context = level0order.order_context(
        now=jnp.asarray(state.time, jnp.float32),
        position=learner.position,
        round_by_round=by_round,
        weapon_ready=ready,
        sprint_time=learner.sprint_time,
        reloading=reloading,
        throw_point=learner.position,
        draw_ready_at=jnp.float32(-1.0),
        throwing=jnp.bool_(False),
        throw_kind=jnp.int32(-1),
        throw_area=jnp.int32(-1),
        carried_throw_point=learner.position,
        allow_reload_sprint=level0order.RELOAD_IN_SPRINT
        if state.allow_reload_sprint is None
        else state.allow_reload_sprint,
        sprint_released=False,  # it only refuses throws
        ladder_ahead=None if state.climb_link is None else _next_link(state)[0] > 0,
    )
    # A practice reload comes without fire, as level 1 orders it: fire would interrupt a round-by-round reload.
    practice = practice_reload(state)
    order = order_in_force(state)
    order = order._replace(reload=order.reload | practice, fire=order.fire & ~practice)
    if state.guns_ammo is not None and order.bipod is not None:
        # Level 1 asks for no bipod with a gun in hand that has none (`level1heads.head_masks`).
        order = order._replace(bipod=order.bipod & _recoil_table_of(state).has_bipod.astype(jnp.bool_))
    if state.picked is not None:
        # What level 0 reports of the pickup, as the hook under level 1 keeps it (`level0hook.pickup_progress`).
        over = jnp.where(
            state.time > state.pickup_search + SLACK, level0order.PICKUP_NOT_FOUND, level0order.PICKUP_UNDER_WAY
        )
        status = jnp.where(state.picked, level0order.PICKUP_DONE, over)
        status = jnp.where(order.has_pickup, status, level0order.PICKUP_NONE).astype(jnp.int32)
        # A pickup that is over asks for nothing more, as in the fight (`level0hook.under_order_rules`).
        asks = status == level0order.PICKUP_UNDER_WAY
        order = order._replace(pickup_status=status, has_pickup=order.has_pickup & asks)
    return level0order.resolve(order, context)


def practice_reload(state: Level0State) -> Any:
    """Whether one episode's order asks for a reload now: the gun is not unlimited, a spare can load it, and it is
    dry, or the episode asks for tactical reloads (`tactical_reload_below`), the target is out of sight and the clip
    holds fewer than that share of the magazine. Level 1 decides when to reload; level 0's practice orders stand in for
    it, so level 0 learns to carry a reload order out (`TACTICAL_RELOAD_SHARE`). Always False without `orders` or a
    gun."""
    if state.gun is None or state.tactical_reload_below is None:
        return jnp.bool_(False)
    gun, table = state.gun, _gun_table(state)
    clip = gun["clip"][0]
    spare = level0guns.observe(table, gun)[2] > 0
    if "out" in gun:
        # A launcher put away reloads nothing: the gun's step drops the reload (`level0guns.tick`).
        spare = spare & gun["out"][0]
    learner, target = state.motors.position[LEARNER], state.motors.position[TARGET]
    sees = state.has_target & state.visible[state.map_id, area_of(state, learner), area_of(state, target)]
    low = clip.astype(jnp.float32) < state.tactical_reload_below * table.magazine[gun["kit"][0]]
    return ~state.gun_unlimited & spare & ((clip == 0) | (low & ~sees))


def knowledge(state: Level0State, exposed: bool = True) -> Knowledge:
    """What the learner of `state` knows now: the one place that reads the world for its observation. With
    `exposed` false the exposure is left 0, for a caller that fills it in for the whole batch at once."""
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    order, flag, rows = (None, None, None) if state.order is None else resolved_order(state)
    # A hit, a landing and the aim punch of its own rounds throw the view the bot sees off, not the line of its bullets.
    yaw, pitch = learner.yaw, learner.pitch
    if state.view_punch is not None or state.recoil is not None:
        punch = jnp.zeros(2, jnp.float32) if state.view_punch is None else state.view_punch
        lift = 0.0 if state.recoil is None else level0recoil.screen_punch(state.recoil)
        yaw, pitch = clamp_view(yaw + punch[0], pitch + punch[1] + lift)
    return Knowledge(
        own=OwnState(
            position=learner.position,
            yaw=yaw,
            pitch=pitch,
            knobs=jnp.stack([learner.reaction_time, learner.aim_spread, learner.tracking_lag, state.decision_noise]),
            skill=level0io.skill_input(learner, state.habits),
            server=level0io.server_input(settings.GAME_VALUES if state.play_values is None else state.play_values, ()),
            view_rate=state.view_rate,
            velocity=state.velocity,
            tracking_lag=learner.tracking_lag,
            last_choices=jnp.stack(
                [
                    state.history.fire[0],
                    state.history.primitive[0] == PEEK,
                    state.history.primitive[0] == PIE_CORNER,
                    state.history.primitive_side[0] > 0,
                ]
            ).astype(jnp.float32),
            gun=_gun_observation(state),
            weapon_wait=None
            if learner.weapon_ready_at is None
            else jnp.maximum(learner.weapon_ready_at - state.time, 0.0).astype(jnp.float32),
            weapon=state.loadout_weapon,
            crouched=None if state.order is None else is_crouched(learner),
            prone=None if state.order is None else is_prone(learner),
            armour_class=None
            if state.own_armour_class is None
            else jax.nn.one_hot(state.own_armour_class, len(level0loadout.ARMOUR_CLASSES), dtype=jnp.float32),
            weight=state.weight_input,
        ),
        perception=Perception(
            ray_dist=rays.turned(state.ray_dist, learner.yaw),
            ray_floor=rays.turned(state.ray_floor, learner.yaw),
            ray_low=rays.turned(state.ray_low, learner.yaw),
            exposure=_exposure(state) if exposed else jnp.zeros((), jnp.float32),
            armour=None if state.armour_read is None else level0loadout.armour_seen(state.armour_read),
        ),
        memory=Memory(seen_times=state.seen_times, seen_points=state.seen_points),
        map=MapKnowledge(
            time=state.time,
            dt=state.dt,
            waypoint=state.route[state.progress],
            route_point=_route_point(state.route, state.route_arc, ordered_pace(state) * state.time),
            has_target=state.has_target,
            urgency=state.urgency,
            order=order,
            conflict_flag=flag,
            conflict_rows=rows,
            next_link=None if state.climb_link is None else _next_link(state),
            lookahead=None if state.order is None else _lookahead(state),
        ),
    )


def route_lookahead(
    centers: jax.Array, count: jax.Array, route: jax.Array, index: jax.Array, move_point: jax.Array
) -> tuple[Any, Any]:
    """The route point after a move point on `route` (one episode), and whether there is one: the point in the next
    area after the move point's own (`route_ahead` from the move point, searched from the route place `index`). There
    is none when the route has no area after the move point's."""
    point = route_ahead(centers, count, route, index, move_point)
    return point, _area_of(centers, count, point) != _area_of(centers, count, move_point)


def _lookahead(state: Level0State) -> jax.Array:
    """The `Observation.lookahead` of the learner: the route point after its order's move point when the episode
    issues its order along the route (`route_order`, `route_lookahead`), else none."""
    position = state.motors.position[LEARNER]
    if state.route_order is None or state.route_at is None:
        return level0io.lookahead_input(position, position, jnp.bool_(False))
    centers, count, move_point = episode_centers(state), state.area_count, order_in_force(state).move_point
    at, point = _route_ahead_at(centers, count, state.route, state.route_at, move_point)
    has_next = _area_of(centers, count, point) != _area_of(centers, count, move_point)
    # The order ends at the end of the goal's route segment (`_short_of_goal`), or at the goal itself in the goal's
    # area (`_route_ordered`): no point lies past either.
    point, last = _short_of_goal(state, at, point)
    ended = jnp.all(move_point == state.route[_goal_end(state)]) | jnp.all(move_point == state.goal)
    has_next = (has_next | last) & ~ended
    return level0io.lookahead_input(position, point, has_next & state.route_order)


def _next_link(state: Level0State) -> jax.Array:
    """The `Observation.next_link` of the learner: whether the route's next link, from the bot's area to the area of
    the next waypoint, is a ladder, and the way it runs. With `orders` it is level 0's own next-link input
    (`level0io.next_link_input`), the one the level-1 hook builds from the order's route."""
    centers, count = episode_centers(state), state.area_count
    here = _area_of(centers, count, state.motors.position[LEARNER])
    there = _area_of(
        centers, count, route_ahead(centers, count, state.route, state.route_at, state.motors.position[LEARNER])
    )
    ends = state.ladder_ends[state.map_id][here]
    slots = (state.links[state.map_id][here] == there) & ~jnp.isnan(ends[:, 0, 0])
    ladder = jnp.any(slots) & (here != there)
    if state.order is not None:
        link_ends = jnp.where(ladder, ends[jnp.argmax(slots)], jnp.nan)
        return level0io.next_link_input(
            state.motors.position[LEARNER], centers[here], centers[there], link_ends, here != there
        )
    run = (centers[there] - centers[here])[:2]
    unit = run / jnp.maximum(jnp.linalg.norm(run), 1e-6)
    up = jnp.sign(centers[there][2] - centers[here][2])
    return jnp.where(ladder, jnp.concatenate([jnp.ones(1), unit, up[None]]), jnp.zeros(4)).astype(jnp.float32)


def host_view(state: Level0State) -> HostView:
    """The host-only fields of `state`'s observation."""
    learner_area = area_of(state, state.motors.position[LEARNER])
    target = state.motors.position[TARGET]
    target_area = area_of(state, target)
    return HostView(
        target_position=target,
        target_visible=state.has_target & state.visible[state.map_id, learner_area, target_area],
    )


def observe(known: Knowledge, host: HostView) -> Observation:
    """The observation of `known`, with the host's fields from `host`. The policy's fields read only `known`."""
    own, memory, seen, ground = known.own, known.memory, known.perception, known.map
    when = ground.time - own.tracking_lag
    never = ~jnp.isfinite(memory.seen_times[0])
    target_seen = jnp.where(never, own.position, lagged_point(memory.seen_times, memory.seen_points, when))
    before = jnp.where(never, own.position, lagged_point(memory.seen_times, memory.seen_points, when - ground.dt))
    return Observation(
        time=ground.time,
        position=own.position,
        yaw=own.yaw,
        pitch=own.pitch,
        knobs=own.knobs,
        skill=own.skill,
        server=own.server,
        waypoint=ground.waypoint,
        route_point=ground.route_point,
        target_position=host.target_position,
        target_visible=host.target_visible,
        target_seen=target_seen,
        target_velocity=jnp.where(ground.has_target, (target_seen - before) / ground.dt - own.velocity, 0.0),
        target_age=jnp.where(never, 0.0, ground.time - memory.seen_times[0]).astype(jnp.float32),
        target_never_seen=never,
        view_rate=own.view_rate,
        speed=jnp.linalg.norm(own.velocity[:2]),
        # A fall of more than a stair step in one step is the air: a descent of stairs stays within it.
        on_ground=own.velocity[2] * ground.dt > -hullfield.STEP_HEIGHT,
        exposure=seen.exposure,
        last_choices=own.last_choices,
        ray_dist=seen.ray_dist,
        ray_floor=seen.ray_floor,
        ray_low=seen.ray_low,
        own_weapon=own.weapon,
        armour_seen=seen.armour,
        own_armour=own.armour_class,
        own_weight=None if own.weight is None else jnp.asarray(own.weight, jnp.float32)[None],
        **own.gun,
        weapon_wait=own.weapon_wait,
        urgency=ground.urgency,
        order=ground.order,
        conflict_flag=ground.conflict_flag,
        conflict_rows=ground.conflict_rows,
        next_link=ground.next_link,
        lookahead=ground.lookahead,
        velocity=None if ground.order is None else own.velocity,
        crouched=own.crouched,
        prone=own.prone,
    )


def _observe(state: Level0State, exposed: bool = True) -> Observation:
    """What the agent sees: its knowledge, and the host's fields (`host_view`)."""
    seen = observe(knowledge(state, exposed), host_view(state))
    if state.fall_lost is None:
        return seen
    # The reset's observation holds the health too, so the first action reads the same inputs as every other.
    return seen._replace(health=_health(state.fall_lost))


def _gun_observation(state: Level0State) -> dict[str, Any]:
    if state.gun is None:
        if state.launcher_zero is None:
            return {}
        return {"launcher_out": state.launcher_zero, "launcher_switching": state.launcher_zero}
    estimate, reloading, magazines = level0guns.observe(_gun_table(state), state.gun)
    launcher = {}
    if "out" in state.gun:
        out, switching = level0guns.observe_launcher(state.gun)
        launcher = {"launcher_out": out, "launcher_switching": switching}
    return {
        **launcher,
        "ammo_estimate": estimate,
        "reloading": reloading,
        "magazines": magazines,
        "shot_wait": level0guns.shot_wait(state.gun),
        "fire_mode": level0guns.observe_mode(state.gun),
        "recoil_settled": level0recoil.settled(_recoil_table_of(state), state.recoil),
        "bipod_down": None if state.motors.bipod_stance is None else state.motors.bipod_stance[LEARNER] >= 0,
        "sights": None if state.motors.sights is None else state.motors.sights[LEARNER],
        "gun_off": None if state.motors.gun is None else state.motors.gun.off[LEARNER],
        "breath": None
        if state.motors.gun is None
        else gunaim.breath_seen(jax.tree.map(lambda a: a[LEARNER], state.motors.gun)),
    }


def _gun_table(state: Level0State) -> Any:
    """The gun table one episode plays: its drawn table with `weapon_draw`, else the shared one."""
    return state.gun_table if state.drawn_gun_table is None else state.drawn_gun_table


def _with_swing(state: Level0State, applied: IntentArrays) -> IntentArrays:
    """The intent that the motor plays: a swing under way meets its target, also when the bot let go of the trigger."""
    if state.gun is None or _melee_of(state) is None:
        return applied
    return applied._replace(fire=applied.fire | jaxguns.swing_lands(state.gun)[0])


def _melee_of(state: Level0State) -> Any:
    """The reach and damage of the learner's melee weapon (2); None when its gun table holds only firearms. A swing
    from behind the target has the bonus of the weapon in its damage."""
    if state.gun is None or _gun_table(state).melee is None:
        return None
    reach, damage, bonus = _gun_table(state).melee[state.gun["kit"][0]]
    at, yaw = state.motors.position, state.motors.yaw
    behind = is_behind(at[LEARNER], yaw[LEARNER], at[TARGET], yaw[TARGET])
    return jnp.stack([reach, damage + jnp.where(behind, bonus, 0.0)])


def _recoil_table_of(state: Level0State) -> Any:
    """The recoil table one episode plays: its drawn table with `weapon_draw`, else the shared one."""
    if state.drawn_recoil_table is None:
        return state.recoil_table
    if state.guns_ammo is None:
        return state.drawn_recoil_table
    # One row for each gun the bot carries.
    return jax.tree.map(lambda rows: rows[state.gun["kit"][0]], state.drawn_recoil_table)


def ordered_switch(state: Level0State) -> Any:
    """Whether one episode's order asks for the other gun in this step (`Level0Config.switch_share`); None for a batch
    in which no bot carries a second gun."""
    if state.switch_times is None:
        return None
    return jnp.any(jnp.abs(state.switch_times - state.time) < state.dt / 2)


def _weapon_draws(
    config: Level0Config,
    key: jax.Array,
    exam_row: jax.Array | None = None,
    draw_shares: jax.Array | None = None,
    exam_group: jax.Array | None = None,
) -> tuple[tuple[Any, Any], tuple[Any, Any]] | None:
    """Each episode's learner and target (weapon index, factors) with `weapon_draw`, else None. `draw_shares`
    (`level0draw.GROUPS` order) replaces the pool's group shares for the learner's draw."""
    if not config.draws_weapon:
        return None
    stream = jax.random.fold_in(key, WEAPON_STREAM)
    if config.exam_class is not None:
        # The class is an argument of the compiled reset: its group takes the whole share, so the draw is the
        # pool's draw with every other weapon at zero chance.
        group = level0draw.GROUPS.index(config.exam_class) if exam_group is None else exam_group.astype(jnp.int32)
        draw_shares = jax.nn.one_hot(group, len(level0draw.GROUPS), dtype=jnp.float32)
    own, target = level0weapons.draws(stream, config.batch, draw_shares)
    if config.exam_weapon is not None:
        # The compiled reset passes the weapon as an argument; a direct call names it in the config.
        row = level0weapons.catalogue_index(config.exam_weapon) if exam_row is None else exam_row[0].astype(jnp.int32)
        index = jnp.full_like(own[0], row)
        own = (index, own[1])
    return own, target


def leaned_points(motor: MotorState) -> tuple[jax.Array, jax.Array]:
    """Where a bot's shot starts and where its head is: its position moved by its lean (its position as it is
    without a lean state, so the switch-off path computes exactly what it did before lean)."""
    if motor.lean_offsets is None:
        return motor.position, motor.position
    shot = motor.position + to_world(motor.yaw, motor.lean_offsets[:2])
    head = motor.position + to_world(motor.yaw, motor.lean_offsets[2])
    return shot, head


def _health(fall_lost: jax.Array) -> jax.Array:
    """The learner's health, a share of a full health in [0, 1], after the health its falls have cost it
    (`fall_lost`, batch x 2: the learner's column is the first)."""
    left = hullfield.FALL_FULL_HEALTH - fall_lost[..., 0]
    share: jax.Array = health_bit(jnp, left, left > 0.0) / UNHURT
    return share


def ordered_pace(state: Level0State) -> Any:
    """The speed the episode's goal is placed for: that of the order's stance and gait, else `RUN_SPEED`."""
    return RUN_SPEED if state.order is None else level0order.ordered_speed(state.order)


def goal_distance(state: Level0State) -> Any:
    """The route length from the start to the goal (the goal lies this far along the route): what the episode's
    seconds cover at the goal's share of the pace, so an obedient bot can reach it. An easy episode's goal lies nearer
    (`EASY_GOAL`)."""
    near = 1.0 if state.easy is None else jnp.where(state.easy, EASY_GOAL, 1.0)
    return ordered_pace(state) * state.steps * state.dt * GOAL_FRACTION * near


def _goal_end(state: Level0State) -> Any:
    """The index into the route (one episode) of the point that ends the route segment the current order's goal
    lies on, as `_route_point` placed the goal: the goal distance along the route, or the first leg's distance while a
    follow-up is still to come."""
    distance = jnp.minimum(goal_distance(state), state.route_arc[-1])
    if state.follow_up is not None:
        distance = jnp.where(state.follow_up != FOLLOW_NONE, state.leg_distance, distance)
    arc = state.route_arc
    d = jnp.clip(distance, 0.0, arc[-1])
    return jnp.clip(jnp.searchsorted(arc, d, side="right", method="compare_all"), 1, state.route.shape[0] - 1)


def _short_of_goal(state: Level0State, index: Any, point: Any) -> tuple[Any, Any]:
    """`point`, the route point `index`, or the route point that ends the goal's segment (`_goal_end`) when `index`
    lies past it, and whether the point is that end. The order is a destination order: the bot does not see the goal,
    so a move point further on would lead a bot that cuts toward it past a goal at a bend. The order stops at the end
    of the goal's segment, not at the goal itself: a goal on a drop or a ladder lies in the air between two floors,
    and the bot passes it on its way down to, or up to, the end of the segment."""
    end = _goal_end(state)
    return jnp.where(index >= end, state.route[end], point), index >= end


def _route_ordered(state: Level0State, progress: Any, route_at: Any, position: Any) -> Any:
    """One episode's order, when the episode issues its order along the route (`route_order`), with its move point
    in the route's next area after the one the bot at `position` stands in (`route_ahead`, searched from the route
    place `route_at`, and no further than the end of the goal's segment, `_short_of_goal`), else as it is. The
    point moves on as soon as the bot enters that area, not when it comes within `REACHED` of a centre: a bot steered
    to each centre in turn would brake at every one, and one heading for the foot area's centre would not face the
    ladder it is to mount. The search does not start at the waypoint `progress`: on a route into a dead end and back,
    the waypoint at the start's centre is already in the dead end, and a search from it would find the start area's
    later visit and skip the dead end, where the goal can lie."""
    if state.route_order is None:
        return state.order
    index = progress if route_at is None else route_at
    centers = episode_centers(state)
    at, ahead = _route_ahead_at(centers, state.area_count, state.route, index, position)
    ahead, _ = _short_of_goal(state, at, ahead)
    # In the area that holds the goal the point is the goal: a route that turns back there (a ladder's top and the
    # way down again) would otherwise point away from the goal as soon as the bot enters the area.
    # A goal out of vertical reach of the bot's floor is not one the bot can walk to from here.
    same_area = _area_of(centers, state.area_count, position) == _area_of(centers, state.area_count, state.goal)
    in_goal_area = same_area & (jnp.abs(position[2] - state.goal[2]) <= VERTICAL_GAP)
    ahead = jnp.where(in_goal_area, state.goal, ahead)
    point = jnp.where(state.route_order, ahead, state.order.move_point)
    return state.order._replace(move_point=point)


def ladder_seconds(foot: Any, top: Any) -> tuple[Any, Any, Any]:
    """The mount, climb and dismount seconds of a ladder from `foot` to `top` (the measured values of
    `mapgen.sim.ladders`, by direction, and the climb at `LADDER_SPEED`)."""
    up = top[..., 2] > foot[..., 2]
    mount = jnp.where(up, ladders.MOUNT_UP_SECONDS, ladders.MOUNT_DOWN_SECONDS)
    dismount = jnp.where(up, ladders.DISMOUNT_UP_SECONDS, ladders.DISMOUNT_DOWN_SECONDS)
    return mount, jnp.abs(top[..., 2] - foot[..., 2]) / LADDER_SPEED, dismount


def on_the_ladder(ends: Any, link: Any, steps: Any, dt: Any) -> Any:
    """Whether each bot's move type is the ladder's: from the end of its mount to the end of its climb. `ends` is
    K x 2 x 3 (foot and top of each slot), `link` and `steps` are `climb_link` and `climb_time`. The dismount seconds
    are the fall to the floor after the bot has left the ladder."""
    foot_top = ends[jnp.maximum(link, 0)]
    mount, climb, _ = ladder_seconds(foot_top[..., 0, :], foot_top[..., 1, :])
    seconds = steps * dt
    return (link >= 0) & (seconds >= mount) & (seconds < mount + climb)


def ladder_steps(foot: Any, top: Any, dt: Any) -> Any:
    """The whole steps a bot spends on a ladder from `foot` to `top`: its mount, climb and dismount seconds rounded
    up to steps of `dt`. `climb_ladders` counts steps and `_timed_arc` allows the same number."""
    mount, climb, dismount = ladder_seconds(foot, top)
    return jnp.ceil((mount + climb + dismount) / dt).astype(jnp.int32)


# The least dot product between a bot's horizontal direction and the ladder's direction for a mount by facing: the
# server's `ladder_mountdot` (default 0.5, read from `server_srv.so`: the `ConVar` built at offset 0x11ffc9 of
# its global initialiser has the default string "0.5"). `CINSGameMovement::OnLadder` (0x2232a0) lets a player on the
# ground in the standing stance (stance 0) mount only when the horizontal view direction dotted with the ladder
# face's normal is at least this value (60 degrees). The bot's move direction stands in for the view direction.
MOUNT_COSINE: Final = 0.5


def ladder_faces(state: Level0State, here: jax.Array, far: jax.Array, centers: jax.Array) -> jax.Array:
    """`ladder_face_directions` on one episode's map."""
    return ladder_face_directions(state.bounds[state.map_id], here, far, centers)


def ladder_face_directions(bounds: jax.Array, here: jax.Array, far: jax.Array, centers: jax.Array) -> jax.Array:
    """The horizontal unit direction into the face of each ladder of area `here` (its neighbour slots `far`): the
    axis along which the two areas' rectangles are apart (the nav ladder's face is on that border), pointing to the
    far area. An area without a rectangle, or a zero gap on both axes, falls back to the centre-to-centre direction."""
    src, dst = bounds[here][None, :], bounds[jnp.maximum(far, 0)]
    gap_x = jnp.maximum(src[:, 0] - dst[:, 2], dst[:, 0] - src[:, 2])
    gap_y = jnp.maximum(src[:, 1] - dst[:, 3], dst[:, 1] - src[:, 3])
    run = (centers[jnp.maximum(far, 0)] - centers[here])[:, :2]
    side = jnp.stack(
        [dst[:, 0] + dst[:, 2] - src[:, 0] - src[:, 2], dst[:, 1] + dst[:, 3] - src[:, 1] - src[:, 3]], axis=-1
    )
    along_x = gap_x >= gap_y
    face = jnp.where(
        along_x[:, None],
        jnp.stack([jnp.sign(side[:, 0]), jnp.zeros_like(side[:, 0])], axis=-1),
        jnp.stack([jnp.zeros_like(side[:, 1]), jnp.sign(side[:, 1])], axis=-1),
    )
    has_rect = (src[:, 2] > src[:, 0]) & (src[:, 3] > src[:, 1]) & (dst[:, 2] > dst[:, 0]) & (dst[:, 3] > dst[:, 1])
    usable = has_rect & (jnp.maximum(gap_x, gap_y) >= 0.0) & (jnp.linalg.norm(face, axis=-1) > 0.0)
    unit_run = run / jnp.maximum(jnp.linalg.norm(run, axis=-1, keepdims=True), 1e-6)
    out: jax.Array = jnp.where(usable[:, None], face, unit_run)
    return out


class EpisodeLadders(NamedTuple):
    """The ladders of one map as `climb_on_ladders` reads them: `ends` R x D x 2 x 3 (each row is one area's ladder
    slots: foot and top, NaN for an unused slot), `links` R x D (the area at each slot's other end), `areas` R (each
    row's area), `bounds` A x 4, `centers` A x 3, `area_count` (the areas in use) and `dt` (the step in seconds)."""

    ends: jax.Array
    links: jax.Array
    areas: jax.Array
    bounds: jax.Array
    centers: jax.Array
    area_count: jax.Array
    dt: Any


def climb_ladders(  # noqa: PLR0917 - mapped over the bots by position
    state: Level0State,
    positions: jax.Array,
    heading: jax.Array,
    going: jax.Array,
    ahead: jax.Array,
    crouched: jax.Array,
    view: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`climb_on_ladders` on one episode's ladders and its two bots' `climb_link` and `climb_time`."""
    ladders = EpisodeLadders(
        state.ladder_ends[state.map_id],
        state.links[state.map_id],
        jnp.arange(state.links.shape[1]),
        state.bounds[state.map_id],
        episode_centers(state),
        state.area_count,
        state.dt,
    )
    link, time = state.climb_link, state.climb_time
    return climb_on_ladders(ladders, positions, heading, going, ahead, crouched, view, link, time)


def climb_on_ladders(  # noqa: PLR0917 - mapped over the bots by position
    state: EpisodeLadders,
    positions: jax.Array,
    heading: jax.Array,
    going: jax.Array,
    ahead: jax.Array,
    crouched: jax.Array,
    view: jax.Array,
    climb_link: jax.Array,
    climb_time: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The bots (N x 3 `positions`, where the mover put them this step) with the ladders of one map (`state`)
    applied, and their new `climb_link` and `climb_time`.

    A bot not on a ladder mounts a ladder link when it is within `LADDER_REACH` of the link's foot (in x and y, and
    less than a stair step above or below it; the nearest such foot counts), its route takes it (`ahead`, the point of
    its route it heads for) to the area at the link's other end, it moves (`going`, toward `heading`) into the ladder,
    and it looks (`view`, the yaw in degrees, or NaN for a bot that looks where it goes) within `MOUNT_COSINE` of the
    ladder's face (`ladder_faces`), from the near side of the foot or within the hull's half width past it (its hull
    still touches the ladder), and only standing (`crouched` False). It then stands at the foot for the mount time,
    moves straight up or down at `LADDER_SPEED`, stands at the far end for the dismount time, and steps off there: the
    next step the motor moves it from the far end. The step it steps off counts the time it has been on the ladder."""
    links = state.links.reshape(-1)
    degree = state.links.shape[1]
    centers, count = state.centers, state.area_count
    flat_ends = state.ends.reshape(-1, 2, 3)

    def one(  # noqa: PLR0917 - mapped over the bots by position
        position: jax.Array,
        point: jax.Array,
        wants: jax.Array,
        link: jax.Array,
        time: jax.Array,
        route_point: jax.Array,
        crouch: jax.Array,
        yaw: jax.Array,
    ) -> Any:
        # The ladder whose foot the bot is at and whose far area its route goes to. The bot's own area does not count:
        # at the edge of a large area the nearest centre is that of a small area beside it.
        offsets = position - flat_ends[:, 0]
        reach = jnp.linalg.norm(offsets[:, :2], axis=-1)
        near = (reach <= LADDER_REACH) & (jnp.abs(offsets[:, 2]) <= STEP_HEIGHT)  # False for a NaN foot
        takes = (links >= 0) & (links == _area_of(centers, count, route_point))
        found = near & takes
        slot = jnp.argmin(jnp.where(found, reach, jnp.inf))
        # It moves into the ladder and looks at it, on the near side of the foot, as the game mounts it. Where the move
        # point's nearest area lies does not matter.
        face = ladder_face_directions(state.bounds, state.areas[slot // degree], links[slot][None], centers)[0]
        heading_xy = (point - position)[:2]
        looks = jnp.stack([jnp.cos(jnp.radians(yaw)), jnp.sin(jnp.radians(yaw))])
        looks = jnp.where(jnp.isnan(yaw), heading_xy / jnp.maximum(jnp.linalg.norm(heading_xy), 1e-6), looks)
        facing = (face @ looks >= MOUNT_COSINE) & (face @ heading_xy > 0.0) & ~crouch
        approaching = offsets[slot, :2] @ face <= hullfield.HULL_HALF_WIDTH
        mounts = found[slot] & facing & approaching & wants & (link < 0)
        link = jnp.where(mounts, slot, link)
        on = link >= 0
        bottom, top = flat_ends[jnp.maximum(link, 0), 0], flat_ends[jnp.maximum(link, 0), 1]
        # The step it mounts starts its time on the ladder; each later step adds one step's time.
        # Steps are counted whole, so the step it leaves on is `ladder_steps`, the count `_timed_arc` allows.
        steps = jnp.where(on & mounts, 0, jnp.where(on, time + 1, 0)).astype(jnp.int32)
        mount, climb, _ = ladder_seconds(bottom, top)
        share = jnp.clip((steps * state.dt - mount) / jnp.maximum(climb, 1e-6), 0.0, 1.0)
        at = bottom + (top - bottom) * share
        off = on & (steps >= ladder_steps(bottom, top, state.dt))
        new_position = jnp.where(on, at, position)
        return new_position, jnp.where(off, -1, link).astype(jnp.int32), steps

    result: tuple[jax.Array, jax.Array, jax.Array] = jax.vmap(one)(
        positions, heading, going, climb_link, climb_time, ahead, crouched, view
    )
    return result
